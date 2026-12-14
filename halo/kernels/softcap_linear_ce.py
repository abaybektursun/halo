"""Zero-sync active-row softcapped linear cross-entropy with in-register token accuracy.

Compacts active tokens (`targets != ignore_index`) on device and predicates all GEMM and CE CTAs on a device
active-row scalar (`n_act_dev`), skipping masked prompt/padding rows with zero host syncs."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@functools.lru_cache(maxsize=16)
def _device_caps(device_index: int) -> tuple[int, tuple[int, int]]:
    props = torch.cuda.get_device_properties(device_index)
    return props.multi_processor_count, (props.major, props.minor)


@triton.jit
def _triton_tanh(x):
    """Overflow-free odd fp32 tanh(x) accurate across (-inf, +inf)."""
    ax = tl.abs(x)
    e = tl.math.exp2((-2.8853900817779268) * ax)
    x2 = x * x
    poly = x * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0)))
    t_far = tl.where(x >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
    return tl.where(ax < 0.05, poly, t_far)


@triton.jit
def _triton_softcap_fwd_jac(u, softcap, inv_softcap):
    """Returns (softcap * tanh(u / softcap), sech^2(u / softcap)) from pre-cap u."""
    x = u * inv_softcap
    ax = tl.abs(x)
    e = tl.math.exp2((-2.8853900817779268) * ax)
    x2 = x * x
    poly = x * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0)))
    t_far = tl.where(x >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
    tanh_x = tl.where(ax < 0.05, poly, t_far)
    sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
    return softcap * tanh_x, sech2


@triton.jit
def _triton_log1p(x):
    ax = tl.abs(x)
    poly = x * (1.0 - x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x))))
    return tl.where(ax < 1e-3, poly, tl.log(1.0 + x))


@triton.jit
def _triton_expm1(x):
    ax = tl.abs(x)
    poly = x * (1.0 + x * (0.5 + x * ((1.0 / 6.0) + x * (1.0 / 24.0))))
    return tl.where(ax < 1e-3, poly, tl.exp(x) - 1.0)


@triton.jit(do_not_specialize=["N"])
def _compact_rows_kernel(
    h_ptr,
    targets_ptr,
    mask_ptr,
    pos_ptr,
    h_act_ptr,
    y_act_ptr,
    N,
    H: tl.constexpr,
    stride_h,
    stride_ha,
    BLOCK_H: tl.constexpr,
):
    """Compact active hidden rows and target labels into dense leading slots with zero host sync."""
    row = tl.program_id(0)
    pid_h = tl.program_id(1)
    if row >= N or tl.load(mask_ptr + row) == 0:
        return
    slot = tl.load(pos_ptr + row) - 1
    if pid_h == 0:
        tl.store(y_act_ptr + slot, tl.load(targets_ptr + row))
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    m = h_offs < H
    val = tl.load(h_ptr + row.to(tl.int64) * stride_h + h_offs, mask=m, other=0.0)
    tl.store(h_act_ptr + slot.to(tl.int64) * stride_ha + h_offs, val, mask=m)


@triton.jit(do_not_specialize=["N"])
def _scatter_rows_kernel(
    src_act_ptr,
    mask_ptr,
    pos_ptr,
    dst_ptr,
    N,
    H: tl.constexpr,
    stride_s,
    stride_d,
    BLOCK_H: tl.constexpr,
):
    """Scatter compacted gradients back to full token layout, zeroing masked rows."""
    row = tl.program_id(0)
    pid_h = tl.program_id(1)
    if row >= N:
        return
    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    m = h_offs < H
    dst = dst_ptr + row.to(tl.int64) * stride_d + h_offs
    if tl.load(mask_ptr + row) == 0:
        tl.store(dst, tl.zeros([BLOCK_H], dtype=dst_ptr.dtype.element_ty), mask=m)
        return
    slot = tl.load(pos_ptr + row) - 1
    val = tl.load(src_act_ptr + slot.to(tl.int64) * stride_s + h_offs, mask=m, other=0.0)
    tl.store(dst, val.to(dst_ptr.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=["m_offset", "M_chunk", "V"])
def _pred_gemm_fwd_u_kernel(
    h_ptr,
    w_ptr,
    b_ptr,
    u_ptr,
    n_act_ptr,
    m_offset,
    M_chunk,
    V,
    H: tl.constexpr,
    stride_hm,
    stride_hh,
    stride_wv,
    stride_wh,
    stride_um,
    stride_un,
    HAS_BIAS: tl.constexpr,
    EVEN_K: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Predicated forward GEMM: ``u = h_act @ W.T + bias``, skipping inactive rows without host sync."""
    n_active = tl.load(n_act_ptr)
    n_act_chunk = tl.minimum(m_offset + M_chunk, n_active) - m_offset
    if n_act_chunk <= 0:
        return
    grid_m = tl.program_id(0)
    grid_n = tl.program_id(1)
    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    linear = grid_m * num_pid_n + grid_n
    group_size = GROUP_M * num_pid_n
    group_id = linear // group_size
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((linear % group_size) % group_size_m)
    pid_n = (linear % group_size) // group_size_m

    row0 = pid_m * BM
    if row0 >= n_act_chunk:
        return
    col0 = pid_n * BN
    if col0 >= V:
        return

    offs_m = row0 + tl.arange(0, BM)
    abs_m = m_offset + offs_m
    mask_m = offs_m < n_act_chunk
    offs_n = col0 + tl.arange(0, BN)
    mask_n = offs_n < V
    offs_k_init = tl.arange(0, BK)

    a_ptrs = h_ptr + abs_m[:, None].to(tl.int64) * stride_hm + offs_k_init[None, :] * stride_hh
    b_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * stride_wv + offs_k_init[:, None] * stride_wh
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, H, BK):
        if EVEN_K:
            a_tile = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b_tile = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            mk = (k0 + offs_k_init) < H
            a_tile = tl.load(a_ptrs, mask=mask_m[:, None] & mk[None, :], other=0.0)
            b_tile = tl.load(b_ptrs, mask=mk[:, None] & mask_n[None, :], other=0.0)
        if USE_IEEE:
            acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc, input_precision="ieee")
        else:
            acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc)
        a_ptrs += BK * stride_hh
        b_ptrs += BK * stride_wh

    if HAS_BIAS:
        b_tile = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + b_tile[None, :]

    u_ptrs = u_ptr + offs_m[:, None].to(tl.int64) * stride_um + offs_n[None, :] * stride_un
    tl.store(u_ptrs, acc.to(u_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=["m_offset", "M_chunk", "V"])
def _softcap_ce_row_fused_kernel(
    u_ptr,
    y_ptr,
    n_act_ptr,
    m_offset,
    M_chunk,
    stride_um,
    loss_ptr,
    corr_ptr,
    V,
    softcap,
    inv_softcap,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_ACC: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Persistent-CTA online softmax + softcap + analytical dZ over compacted active rows."""
    n_active = tl.load(n_act_ptr)
    n_act_chunk = tl.minimum(m_offset + M_chunk, n_active) - m_offset
    if n_act_chunk <= 0:
        return
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    for rel_row in range(pid, n_act_chunk, grid):
        abs_row = m_offset + rel_row
        row_ptr = u_ptr + tl.cast(rel_row, tl.int64) * stride_um
        target = tl.load(y_ptr + abs_row).to(tl.int64)
        tgt_valid = (target >= 0) & (target < V)
        y_val = tl.load(row_ptr + target, mask=tgt_valid, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            y_val = tl.where(tgt_valid, softcap * _triton_tanh(y_val * inv_softcap), 0.0)

        m = tl.full([], -float("inf"), dtype=tl.float32)
        s_exp = tl.full([], 0.0, dtype=tl.float32)
        best_val = tl.full([], -float("inf"), dtype=tl.float32)
        best_idx = tl.full([], 0, dtype=tl.int32)

        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            u = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            z = (softcap * _triton_tanh(u * inv_softcap)) if HAS_SOFTCAP else u
            z_masked = tl.where(mask, z, -float("inf"))
            mb = tl.max(z_masked, axis=0)
            if COMPUTE_ACC:  # noqa: SIM102 - static constexpr branch pruning for Triton JIT
                if mb > best_val:
                    blk_arg = tl.min(tl.where((z_masked == mb) & mask, cols, V), axis=0)
                    best_idx = blk_arg
                    best_val = mb
            new_m = tl.maximum(m, mb)
            exp_scale = tl.where(m == -float("inf"), 0.0, tl.exp(m - new_m))
            s_exp = s_exp * exp_scale + tl.sum(tl.where(mask, tl.exp(z_masked - new_m), 0.0), axis=0)
            m = new_m

        lse = m + tl.log(s_exp)
        tl.store(loss_ptr + abs_row, lse - y_val)
        if COMPUTE_ACC:
            tl.store(corr_ptr + abs_row, tl.where(best_idx.to(tl.int64) == target, 1.0, 0.0))

        if COMPUTE_GRAD:
            for off in range(0, V, BLOCK_V):
                cols = off + tl.arange(0, BLOCK_V)
                mask = cols < V
                u = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_SOFTCAP:
                    z, sech2 = _triton_softcap_fwd_jac(u, softcap, inv_softcap)
                else:
                    z = u
                    sech2 = 1.0
                e = z - lse
                is_tgt = (cols.to(tl.int64) == target) & mask
                dz = tl.where(is_tgt, _triton_expm1(e), tl.where(mask, tl.exp(e), 0.0))
                du = tl.where(mask, dz * sech2, 0.0)
                tl.store(row_ptr + cols, du.to(row_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["m_offset", "M_chunk", "V"])
def _reduce_du_colsum_kernel(
    du_ptr,
    db_ptr,
    n_act_ptr,
    m_offset,
    M_chunk,
    stride_um,
    V,
    BV: tl.constexpr,
    BM: tl.constexpr,
):
    """Atomic-free column reduction of dU into bias gradient over active rows."""
    n_active = tl.load(n_act_ptr)
    n_act_chunk = tl.minimum(m_offset + M_chunk, n_active) - m_offset
    if n_act_chunk <= 0:
        return
    v0 = tl.program_id(0) * BV
    if v0 >= V:
        return
    offs_v = v0 + tl.arange(0, BV)
    mask_v = offs_v < V
    acc = tl.zeros([BV], dtype=tl.float32)
    for r0 in range(0, n_act_chunk, BM):
        offs_r = r0 + tl.arange(0, BM)
        mr = offs_r < n_act_chunk
        vals = tl.load(
            du_ptr + offs_r[:, None].to(tl.int64) * stride_um + offs_v[None, :],
            mask=mr[:, None] & mask_v[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(vals, axis=0)
    prev = tl.load(db_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
    tl.store(db_ptr + offs_v, prev + acc, mask=mask_v)


@triton.jit(do_not_specialize=["m_offset", "M_chunk", "K_in"])
def _pred_gemm_dh_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    n_act_ptr,
    m_offset,
    M_chunk,
    K_in,
    N_out: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    USE_IEEE: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Predicated backward activation GEMM ``dh = du @ W`` with THM-B9 FP32 promotion and atomic-free split-K."""
    n_active = tl.load(n_act_ptr)
    n_act_chunk = tl.minimum(m_offset + M_chunk, n_active) - m_offset
    if n_act_chunk <= 0:
        return

    grid_m = tl.program_id(0)
    grid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    linear = grid_m * num_pid_n + grid_n
    group_size = GROUP_M * num_pid_n
    group_id = linear // group_size
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((linear % group_size) % group_size_m)
    pid_n = (linear % group_size) // group_size_m

    row0 = pid_m * BM
    if row0 >= n_act_chunk:
        return
    col0 = pid_n * BN
    if col0 >= N_out:
        return

    if SPLIT_K == 1:
        k_start = 0
        k_end = K_in
    else:
        k_per_split = tl.cdiv(K_in, SPLIT_K)
        k_per_split = tl.cdiv(k_per_split, BK) * BK
        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K_in)

    offs_m = row0 + tl.arange(0, BM)
    offs_n = col0 + tl.arange(0, BN)
    mask_m = offs_m < n_act_chunk
    mask_n = offs_n < N_out
    offs_k_init = tl.arange(0, BK)
    EVEN_N: tl.constexpr = N_out % BN == 0

    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * stride_am + (k_start + offs_k_init)[None, :] * stride_ak
    b_ptrs = b_ptr + (k_start + offs_k_init)[:, None].to(tl.int64) * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(k_start, k_end, BK):
        mask_k = (k0 + offs_k_init) < k_end
        a_tile = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        if EVEN_N:
            b_tile = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
        else:
            b_tile = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        if USE_IEEE:
            acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc, input_precision="ieee")
        else:
            # THM-B9: promote tensor-core BFMA partial sum to FP32 CUDA-core accumulator every BK<=64 steps.
            acc += tl.dot(a_tile, b_tile.to(a_tile.dtype), out_dtype=tl.float32)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    c_mask = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K > 1:
        c_ptrs = (
            c_ptr
            + pid_k.to(tl.int64) * stride_ck
            + offs_m[:, None].to(tl.int64) * stride_cm
            + offs_n[None, :] * stride_cn
        )
        tl.store(c_ptrs, acc, mask=c_mask)
    else:
        c_ptrs = c_ptr + (m_offset + offs_m)[:, None].to(tl.int64) * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


@triton.jit(do_not_specialize=["m_offset", "M_chunk"])
def _reduce_dh_splitk_kernel(
    part_ptr,
    out_ptr,
    n_act_ptr,
    m_offset,
    M_chunk,
    H: tl.constexpr,
    stride_pk,
    stride_pm,
    stride_om,
    SPLIT_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Atomic-free deterministic reduction across split-K partials of ``dh_act``."""
    n_active = tl.load(n_act_ptr)
    n_act_chunk = tl.minimum(m_offset + M_chunk, n_active) - m_offset
    row = tl.program_id(0)
    if row >= n_act_chunk:
        return
    offs_h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    row_base = row.to(tl.int64) * stride_pm + offs_h
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + k * stride_pk + row_base, mask=mask_h, other=0.0)
    out_ptrs = out_ptr + (m_offset + row).to(tl.int64) * stride_om + offs_h
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_h)


@triton.jit(do_not_specialize=["m_offset", "M_chunk", "V_out"])
def _pred_gemm_dw_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    n_act_ptr,
    m_offset,
    M_chunk,
    V_out,
    H_out: tl.constexpr,
    stride_am,
    stride_av,
    stride_bm,
    stride_bh,
    stride_cv,
    stride_ch,
    ACCUMULATE: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BV: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    GROUP_V: tl.constexpr,
):
    """Predicated weight gradient ``dW (+)= du.T @ h_act`` over active rows, keeping ``V_out`` unspecialized."""
    n_active = tl.load(n_act_ptr)
    n_act_chunk = tl.minimum(m_offset + M_chunk, n_active) - m_offset
    grid_v = tl.program_id(0)
    grid_h = tl.program_id(1)
    num_pid_v = tl.num_programs(0)
    num_pid_h = tl.num_programs(1)
    linear = grid_v * num_pid_h + grid_h
    group_size = GROUP_V * num_pid_h
    group_id = linear // group_size
    first_pid_v = group_id * GROUP_V
    group_size_v = tl.minimum(num_pid_v - first_pid_v, GROUP_V)
    pid_v = first_pid_v + ((linear % group_size) % group_size_v)
    pid_h = (linear % group_size) // group_size_v

    v0 = pid_v * BV
    h0 = pid_h * BH
    if v0 >= V_out or h0 >= H_out:
        return

    offs_v = v0 + tl.arange(0, BV)
    offs_h = h0 + tl.arange(0, BH)
    mask_v = offs_v < V_out
    mask_h = offs_h < H_out
    c_ptrs = c_ptr + offs_v[:, None].to(tl.int64) * stride_cv + offs_h[None, :] * stride_ch
    c_mask = mask_v[:, None] & mask_h[None, :]

    if n_act_chunk <= 0:
        if not ACCUMULATE:
            tl.store(c_ptrs, tl.zeros([BV, BH], dtype=c_ptr.dtype.element_ty), mask=c_mask)
        return

    offs_k_init = tl.arange(0, BK)
    a_ptrs = a_ptr + offs_k_init[:, None].to(tl.int64) * stride_am + offs_v[None, :] * stride_av
    b_ptrs = b_ptr + (m_offset + offs_k_init)[:, None].to(tl.int64) * stride_bm + offs_h[None, :] * stride_bh
    acc = tl.zeros([BV, BH], dtype=tl.float32)
    for k0 in range(0, n_act_chunk, BK):
        mask_k = (k0 + offs_k_init) < n_act_chunk
        a_tile = tl.load(a_ptrs, mask=mask_k[:, None] & mask_v[None, :], other=0.0)
        b_tile = tl.load(b_ptrs, mask=mask_k[:, None] & mask_h[None, :], other=0.0)
        if USE_IEEE:
            acc = tl.dot(tl.trans(a_tile), b_tile.to(a_tile.dtype), acc, input_precision="ieee")
        else:
            acc = tl.dot(tl.trans(a_tile), b_tile.to(a_tile.dtype), acc)
        a_ptrs += BK * stride_am
        b_ptrs += BK * stride_bm

    if ACCUMULATE:
        prev = tl.load(c_ptrs, mask=c_mask, other=0.0).to(tl.float32)
        acc = prev + acc
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def _resolve_denom(
    n_valid: torch.Tensor, num_items_in_batch: torch.Tensor | int | None, device: torch.device
) -> torch.Tensor:
    """Zero-sync GPU scalar denominator: ``num_items_in_batch`` if given, else ``max(n_valid, 1)``."""
    if num_items_in_batch is None:
        return n_valid.clamp_min(1.0)
    if isinstance(num_items_in_batch, torch.Tensor):
        return num_items_in_batch.to(device=device, dtype=torch.float32).reshape(()).clamp_min(1.0)
    return torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32).clamp_min(1.0)


def _eager_softcap_linear_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    softcap: float | None,
    ignore_index: int,
    num_items_in_batch: torch.Tensor | int | None,
    return_token_accuracy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact fp32 PyTorch fallback for CPU tests."""
    logits = F.linear(hidden, weight.to(hidden.dtype), None if bias is None else bias.to(hidden.dtype)).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    valid = targets != ignore_index
    n_valid = valid.sum().to(torch.float32)
    loss = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum") / _resolve_denom(
        n_valid, num_items_in_batch, hidden.device
    )
    if not return_token_accuracy:
        return loss, None
    with torch.no_grad():
        acc = ((logits.argmax(dim=-1) == targets) & valid).sum().to(torch.float32) / n_valid.clamp_min(1.0)
    return loss, acc


# Datacenter Hopper / Blackwell GPUs with 228 KiB SMEM per SM (SM120 consumer Blackwell caps at 99 KiB).
_LARGE_SMEM_CCS = ((9, 0), (10, 0), (10, 3))


def _fwd_tile_config(n_rows: int, vocab_size: int, hidden_dim: int, cc: tuple[int, int], use_ieee: bool):
    if use_ieee:
        return 64, 64, 32, 4, 2
    if cc in _LARGE_SMEM_CCS and hidden_dim >= 1024 and vocab_size >= 32768:
        return (64, 256, 64, 8, 3) if n_rows <= 1024 else (128, 128, 64, 8, 3)
    if cc in _LARGE_SMEM_CCS:
        return 64, 128, 64, 4, 3
    if cc >= (9, 0):
        return 64, 128, 64, 4, 2
    return 64, 128, 32, 4, 3


def _dh_tile_config(m_rows: int, vocab_size: int, hidden_dim: int, cc: tuple[int, int], use_ieee: bool):
    if use_ieee:
        bm, bn, bk, nw, ns = 64, max(16, min(64, triton.next_power_of_2(hidden_dim))), 32, 4, 2
    elif cc in _LARGE_SMEM_CCS and hidden_dim >= 256:
        bm, bn, bk, nw, ns = 64, 128, 64, 8, 3
    elif cc >= (9, 0) and hidden_dim >= 256:
        bm, bn, bk, nw, ns = 64, 128, 64, 8, 2
    else:
        bm, bn, bk, nw, ns = 64, max(16, min(128, triton.next_power_of_2(hidden_dim))), 32, 4, 2
    if vocab_size >= 65536 and m_rows <= 1024 and hidden_dim <= 4096:
        split_k = 4
    elif vocab_size >= 32768 and hidden_dim >= 256:
        split_k = 2
    else:
        split_k = 1
    return bm, bn, bk, nw, ns, split_k


def _dw_tile_config(vocab_size: int, hidden_dim: int, cc: tuple[int, int], use_ieee: bool):
    if use_ieee:
        return 64, max(16, min(64, triton.next_power_of_2(hidden_dim))), 32, 4, 2
    if cc in _LARGE_SMEM_CCS and vocab_size >= 128 and hidden_dim >= 256:
        return 64, 128, 64, 8, 3
    if cc >= (9, 0) and vocab_size >= 128 and hidden_dim >= 256:
        return 64, 64, 64, 8, 2
    return 64, 128, 32, 4, 3


class _ZeroSyncSoftcapLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        targets,
        bias,
        softcap,
        ignore_index,
        num_items_in_batch,
        chunk_size,
        return_token_accuracy,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(hidden.device.type, enabled=False):
            hidden, weight = hidden.contiguous(), weight.contiguous()
            targets = targets.contiguous().to(torch.int64)
            bias_c = None if bias is None else bias.contiguous()

            n_tokens, hidden_dim = hidden.shape
            vocab_size = weight.shape[0]
            device = hidden.device
            dtype = hidden.dtype if hidden.dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.bfloat16
            use_ieee = dtype == torch.float32

            h_in = hidden if hidden.dtype == dtype else hidden.to(dtype)
            w_gemm = weight if weight.dtype == dtype else weight.to(dtype)
            b_gemm = None if bias_c is None else (bias_c if bias_c.dtype == torch.float32 else bias_c.float())

            req_h, req_w, _, req_b = ctx.needs_input_grad[:4]
            req_b = bool(req_b and bias_c is not None)
            compute_grad = bool(req_h or req_w or req_b)

            active_mask = targets != ignore_index
            pos = active_mask.to(torch.int32).cumsum(0)
            n_act_dev = pos[-1:].contiguous()
            n_valid = n_act_dev.squeeze().to(torch.float32)
            denom = _resolve_denom(n_valid, num_items_in_batch, device).reshape(())

            h_act = torch.empty((n_tokens, hidden_dim), device=device, dtype=dtype)
            y_act = torch.empty((n_tokens,), device=device, dtype=torch.int64)
            block_h = 1024
            _compact_rows_kernel[(n_tokens, triton.cdiv(hidden_dim, block_h))](
                h_in,
                targets,
                active_mask,
                pos,
                h_act,
                y_act,
                n_tokens,
                H=hidden_dim,
                stride_h=h_in.stride(0),
                stride_ha=h_act.stride(0),
                BLOCK_H=block_h,
                num_warps=4,
            )

            dh_act = torch.zeros((n_tokens, hidden_dim), device=device, dtype=torch.float32) if req_h else None
            d_weight = torch.empty((vocab_size, hidden_dim), device=device, dtype=torch.float32) if req_w else None
            d_bias = torch.zeros((vocab_size,), device=device, dtype=torch.float32) if req_b else None

            buf_rows = min(chunk_size, n_tokens)
            # P1-3: pad trailing vocab stride to 8-element (16-byte vec4/TMA) alignment (e.g. 200058 -> 200064).
            vocab_stride = triton.cdiv(vocab_size, 8) * 8
            logits_buf = torch.empty((buf_rows, vocab_stride), device=device, dtype=dtype)
            loss_rows = torch.zeros((n_tokens,), device=device, dtype=torch.float32)
            correct_rows = (
                torch.zeros((n_tokens,), device=device, dtype=torch.float32) if return_token_accuracy else loss_rows
            )
            dummy = h_act.new_empty(1, dtype=torch.float32)

            has_softcap = softcap is not None
            cap_val = float(softcap) if has_softcap else 1.0
            inv_cap = (1.0 / cap_val) if has_softcap else 1.0
            block_v = min(4096, max(128, triton.next_power_of_2(vocab_size)))
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            num_sms, cc = _device_caps(dev_idx)

            bm_f, bn_f, bk_f, nw_f, ns_f = _fwd_tile_config(buf_rows, vocab_size, hidden_dim, cc, use_ieee)
            bm_h, bn_h, bk_h, nw_h, ns_h, split_k = _dh_tile_config(buf_rows, vocab_size, hidden_dim, cc, use_ieee)
            bv_w, bh_w, bk_w, nw_w, ns_w = _dw_tile_config(vocab_size, hidden_dim, cc, use_ieee)
            dh_part = (
                torch.empty((split_k, buf_rows, hidden_dim), device=device, dtype=torch.float32)
                if (dh_act is not None and split_k > 1)
                else None
            )

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                n = end - start
                l_view = logits_buf[:n, :vocab_size]
                _pred_gemm_fwd_u_kernel[(triton.cdiv(n, bm_f), triton.cdiv(vocab_size, bn_f))](
                    h_act,
                    w_gemm,
                    b_gemm if b_gemm is not None else dummy,
                    l_view,
                    n_act_dev,
                    start,
                    n,
                    vocab_size,
                    H=hidden_dim,
                    stride_hm=h_act.stride(0),
                    stride_hh=h_act.stride(1),
                    stride_wv=w_gemm.stride(0),
                    stride_wh=w_gemm.stride(1),
                    stride_um=l_view.stride(0),
                    stride_un=l_view.stride(1),
                    HAS_BIAS=b_gemm is not None,
                    EVEN_K=(hidden_dim % bk_f == 0),
                    USE_IEEE=use_ieee,
                    BM=bm_f,
                    BN=bn_f,
                    BK=bk_f,
                    GROUP_M=8,
                    num_warps=nw_f,
                    num_stages=ns_f,
                )
                grid_row = min(n, 4 * num_sms)
                _softcap_ce_row_fused_kernel[(grid_row,)](
                    l_view,
                    y_act,
                    n_act_dev,
                    start,
                    n,
                    l_view.stride(0),
                    loss_rows,
                    correct_rows,
                    vocab_size,
                    cap_val,
                    inv_cap,
                    HAS_SOFTCAP=has_softcap,
                    COMPUTE_ACC=return_token_accuracy,
                    COMPUTE_GRAD=compute_grad,
                    BLOCK_V=block_v,
                    num_warps=8,
                )
                if dh_act is not None:
                    dh_dst = dh_part if dh_part is not None else dh_act
                    _pred_gemm_dh_kernel[(triton.cdiv(n, bm_h), triton.cdiv(hidden_dim, bn_h), split_k)](
                        l_view,
                        w_gemm,
                        dh_dst,
                        n_act_dev,
                        start,
                        n,
                        vocab_size,
                        N_out=hidden_dim,
                        stride_am=l_view.stride(0),
                        stride_ak=l_view.stride(1),
                        stride_bk=w_gemm.stride(0),
                        stride_bn=w_gemm.stride(1),
                        stride_ck=dh_part.stride(0) if dh_part is not None else 0,
                        stride_cm=dh_part.stride(1) if dh_part is not None else dh_act.stride(0),
                        stride_cn=dh_part.stride(2) if dh_part is not None else dh_act.stride(1),
                        USE_IEEE=use_ieee,
                        SPLIT_K=split_k,
                        BM=bm_h,
                        BN=bn_h,
                        BK=bk_h,
                        GROUP_M=8,
                        num_warps=nw_h,
                        num_stages=ns_h,
                    )
                    if dh_part is not None:
                        _reduce_dh_splitk_kernel[(n, triton.cdiv(hidden_dim, block_h))](
                            dh_part,
                            dh_act,
                            n_act_dev,
                            start,
                            n,
                            H=hidden_dim,
                            stride_pk=dh_part.stride(0),
                            stride_pm=dh_part.stride(1),
                            stride_om=dh_act.stride(0),
                            SPLIT_K=split_k,
                            BLOCK_H=block_h,
                            num_warps=4,
                        )
                if d_weight is not None:
                    _pred_gemm_dw_kernel[(triton.cdiv(vocab_size, bv_w), triton.cdiv(hidden_dim, bh_w))](
                        l_view,
                        h_act,
                        d_weight,
                        n_act_dev,
                        start,
                        n,
                        vocab_size,
                        H_out=hidden_dim,
                        stride_am=l_view.stride(0),
                        stride_av=l_view.stride(1),
                        stride_bm=h_act.stride(0),
                        stride_bh=h_act.stride(1),
                        stride_cv=d_weight.stride(0),
                        stride_ch=d_weight.stride(1),
                        ACCUMULATE=(start > 0),
                        USE_IEEE=use_ieee,
                        BV=bv_w,
                        BH=bh_w,
                        BK=bk_w,
                        GROUP_V=8,
                        num_warps=nw_w,
                        num_stages=ns_w,
                    )
                if d_bias is not None:
                    _reduce_du_colsum_kernel[(triton.cdiv(vocab_size, 128),)](
                        l_view,
                        d_bias,
                        n_act_dev,
                        start,
                        n,
                        l_view.stride(0),
                        vocab_size,
                        BV=128,
                        BM=32,
                        num_warps=4,
                    )

            del logits_buf, dh_part
            d_hidden = None
            if dh_act is not None:
                d_hidden = torch.empty((n_tokens, hidden_dim), device=device, dtype=hidden.dtype)
                _scatter_rows_kernel[(n_tokens, triton.cdiv(hidden_dim, block_h))](
                    dh_act,
                    active_mask,
                    pos,
                    d_hidden,
                    n_tokens,
                    H=hidden_dim,
                    stride_s=dh_act.stride(0),
                    stride_d=d_hidden.stride(0),
                    BLOCK_H=block_h,
                    num_warps=4,
                )
            loss = loss_rows.sum() / denom
            token_accuracy = (
                correct_rows.sum() / n_valid.clamp_min(1.0)
                if return_token_accuracy
                else torch.empty(0, device=device, dtype=torch.float32)
            )
            if d_weight is not None:
                d_weight = d_weight.div_(denom).to(weight.dtype)
            if d_bias is not None:
                d_bias = d_bias.div_(denom).to(bias_c.dtype)

        empty = hidden.new_empty(0)
        ctx.save_for_backward(
            d_hidden if d_hidden is not None else empty,
            d_weight if d_weight is not None else empty,
            d_bias if d_bias is not None else empty,
            denom,
        )
        ctx.flags = (req_h, req_w, req_b)
        ctx.mark_non_differentiable(token_accuracy)
        return loss, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor):
        d_hidden, d_weight, d_bias, denom = ctx.saved_tensors
        req_h, req_w, req_b = ctx.flags
        with torch.autocast(grad_loss.device.type, enabled=False):
            g_out = grad_loss.float().reshape(())
            scale_h = g_out / denom.reshape(())
            gh = d_hidden.float().mul(scale_h).to(d_hidden.dtype) if req_h else None
            gw = d_weight.float().mul(g_out).to(d_weight.dtype) if req_w else None
            gb = d_bias.float().mul(g_out).to(d_bias.dtype) if req_b else None
        return gh, gw, None, gb, None, None, None, None, None


def zero_sync_softcap_linear_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    chunk_size: int | None = None,
    return_token_accuracy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Chunked fused linear + optional logit softcap + cross-entropy with zero host syncs."""
    if softcap is not None and softcap <= 0:
        raise ValueError(f"softcap must be positive, got {softcap}")
    full_v = weight.shape[0]
    cut_v = vocab_size is not None and vocab_size < full_v
    if cut_v:
        weight_eff = weight[:vocab_size]
        bias_eff = None if bias is None else bias[:vocab_size]
    else:
        weight_eff, bias_eff = weight, bias

    hidden_2d, targets_1d = hidden.reshape(-1, hidden.shape[-1]), targets.reshape(-1)
    if hidden_2d.shape[0] != targets_1d.shape[0]:
        raise ValueError(f"hidden rows {hidden_2d.shape[0]} != targets count {targets_1d.shape[0]}")
    if hidden_2d.shape[1] != weight_eff.shape[1]:
        raise ValueError(f"hidden dim {hidden_2d.shape[1]} != weight in_features {weight_eff.shape[1]}")
    if bias_eff is not None and bias_eff.shape[0] != weight_eff.shape[0]:
        raise ValueError(f"bias len {bias_eff.shape[0]} != weight out_features {weight_eff.shape[0]}")

    if targets_1d.numel() == 0:
        zero = hidden_2d.sum().float() * 0.0
        if weight.requires_grad:
            zero = zero + weight[:1, :1].sum().float() * 0.0
        if bias is not None and bias.requires_grad:
            zero = zero + bias[:1].sum().float() * 0.0
        return (zero, torch.zeros((), device=hidden.device, dtype=torch.float32)) if return_token_accuracy else zero

    if not hidden_2d.is_cuda:
        loss, acc = _eager_softcap_linear_ce(
            hidden_2d,
            weight_eff,
            targets_1d,
            bias_eff,
            softcap,
            ignore_index,
            num_items_in_batch,
            return_token_accuracy,
        )
        return (loss, acc) if return_token_accuracy else loss

    if chunk_size is None:
        resolved_chunk_size = 1024 if hidden_2d.shape[0] <= 1024 else 2048
    elif chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    else:
        resolved_chunk_size = chunk_size

    # Preserve gradient shape over padded tail when vocab_size < weight.shape[0] via differentiable slice.
    loss, acc = _ZeroSyncSoftcapLinearCE.apply(
        hidden_2d,
        weight_eff,
        targets_1d,
        bias_eff,
        softcap,
        ignore_index,
        num_items_in_batch,
        resolved_chunk_size,
        return_token_accuracy,
    )
    return (loss, acc) if return_token_accuracy else loss
