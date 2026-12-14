"""Zero-sync active-row softcapped linear cross-entropy with in-register token accuracy.

Compacts active tokens (``targets != ignore_index``) on device and predicates all GEMM and CE CTAs on a device
active-row scalar (``n_act_dev``), skipping masked prompt/padding rows with zero host syncs and zero atomics.
Hardened with ``M_chunk`` OOB clamping, pre-cap ``sech^2`` + 5th-order odd Taylor tanh + ``expm1`` (THM-D3/D7),
per-tile FP32 CUDA-core accumulation promotion in ``dh`` (THM-B9), 16-byte ``vec4`` row-stride padding, and
SM120 99 KiB SMEM guards.
"""

from __future__ import annotations

import functools
import os

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

__all__ = [
    "softcap_linear_ce_enabled",
    "zero_sync_softcap_linear_ce",
]

# Datacenter Hopper / Blackwell GPUs with 228 KiB SMEM per SM (SM120 workstation Blackwell caps at 99 KiB).
_LARGE_SMEM_CCS = ((9, 0), (10, 0), (10, 3))
_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def softcap_linear_ce_enabled() -> bool:
    """Return whether the fused Triton SoftcapLinearCE kernel is enabled (default-on, opt-out via env=0)."""
    return env_flag("HALO_FUSED_SOFTCAP_LINEAR_CE", True)


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor)


_TRITON_INTERPRET_ACTIVE = bool(_HAS_TRITON and os.environ.get("TRITON_INTERPRET") == "1")


def _triton_interpret_enabled() -> bool:
    return _TRITON_INTERPRET_ACTIVE and os.environ.get("TRITON_INTERPRET") == "1"


@functools.lru_cache(maxsize=16)
def _device_caps(device_index: int) -> tuple[int, tuple[int, int]]:
    props = torch.cuda.get_device_properties(device_index)
    return props.multi_processor_count, (props.major, props.minor)


def _resolve_device_caps(device: torch.device) -> tuple[int, tuple[int, int]]:
    if device.type != "cuda":
        return 1, (8, 0)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return _device_caps(dev_idx)


if _HAS_TRITON:

    @triton.jit
    def _triton_tanh(x):
        """Overflow-free odd fp32 tanh(x) with 5th-order Taylor near zero and SFU exp2 (THM-D3/D7)."""
        ax = tl.abs(x)
        e = tl.math.exp2((-2.8853900817779268) * ax)
        x2 = x * x
        poly = x * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0)))
        t_far = tl.where(x >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
        return tl.where(ax < 0.05, poly, t_far)

    @triton.jit
    def _triton_softcap_fwd_jac(u, softcap, inv_softcap):
        """Returns ``(softcap * tanh(u / softcap), sech^2(u / softcap))`` from pre-cap ``u``."""
        x = u * inv_softcap
        ax = tl.abs(x)
        e = tl.math.exp2((-2.8853900817779268) * ax)
        x2 = x * x
        poly = x * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0)))
        t_far = tl.where(x >= 0.0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
        tanh_x = tl.where(ax < 0.05, poly, t_far)
        denom = 1.0 + e
        sech2 = 4.0 * e / (denom * denom)
        return softcap * tanh_x, sech2

    @triton.jit
    def _triton_expm1(x):
        """Cancellation-free fp32 expm1(x) for confident-target gradients ``exp(z - lse) - 1``."""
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
        logit_scale,
        H: tl.constexpr,
        stride_hm,
        stride_hh,
        stride_wv,
        stride_wh,
        stride_um,
        stride_un,
        HAS_SCALE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        EVEN_K: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Predicated forward GEMM ``u = (h_act @ W.T) * logit_scale + bias`` with ``M_chunk`` clamp."""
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

        if HAS_SCALE:
            acc = acc * logit_scale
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
        scale_val,
        HAS_SCALE: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        COMPUTE_ACC: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Persistent-CTA online softmax + softcap + analytical dU over compacted active rows."""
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
            valid_tgt = (target >= 0) & (target < V)
            safe_tgt = tl.where(valid_tgt, target, 0)
            y_val = tl.load(row_ptr + safe_tgt, mask=valid_tgt, other=0.0).to(tl.float32)
            if HAS_SCALE:
                y_val = y_val * scale_val
            if HAS_SOFTCAP:
                y_val = tl.where(valid_tgt, softcap * _triton_tanh(y_val * inv_softcap), 0.0)

            m = tl.full([], -float("inf"), dtype=tl.float32)
            s_exp = tl.full([], 0.0, dtype=tl.float32)
            best_val = tl.full([], -float("inf"), dtype=tl.float32)
            best_idx = tl.full([], 0, dtype=tl.int32)

            for off in range(0, V, BLOCK_V):
                cols = off + tl.arange(0, BLOCK_V)
                mask = cols < V
                u = tl.load(row_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                if HAS_SCALE:
                    u = u * scale_val
                z = (softcap * _triton_tanh(u * inv_softcap)) if HAS_SOFTCAP else u
                z_masked = tl.where(mask, z, -float("inf"))
                mb = tl.max(z_masked, axis=0)
                if COMPUTE_ACC:  # noqa: SIM102
                    if mb > best_val:
                        blk_arg = tl.min(tl.where((z_masked == mb) & mask, cols, V), axis=0)
                        best_idx = blk_arg
                        best_val = mb
                new_m = tl.maximum(m, mb)
                exp_scale = tl.where(m == -float("inf"), 0.0, tl.exp(m - new_m))
                z_exp = tl.where(mask & (z_masked != -float("inf")), tl.exp(z_masked - new_m), 0.0)
                s_exp = s_exp * exp_scale + tl.sum(z_exp, axis=0)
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
                    if HAS_SCALE:
                        u = u * scale_val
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

    @triton.jit(do_not_specialize=["m_offset", "M_chunk", "k_start", "k_end"])
    def _pred_gemm_dh_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        n_act_ptr,
        m_offset,
        M_chunk,
        k_start,
        k_end,
        N_out: tl.constexpr,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        ACCUMULATE: tl.constexpr,
        EVEN_K: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Atomic-free predicated backward activation GEMM ``dh (+)= du[:, k0:k1] @ W[k0:k1, :]`` in FP32.

        Uses a single WGMMA accumulator per V-chunk (0 B register spills) and promotes into FP32 ``dh_act``
        at each V-chunk boundary (THM-B9: K_chunk <= 16384 keeps WGMMA RMS drift <= 3.0e-5 << u_bf16).
        """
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
        if col0 >= N_out:
            return

        offs_m = row0 + tl.arange(0, BM)
        offs_n = col0 + tl.arange(0, BN)
        mask_m = offs_m < n_act_chunk
        mask_n = offs_n < N_out
        offs_k_init = tl.arange(0, BK)
        EVEN_N: tl.constexpr = N_out % BN == 0

        a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * stride_am + (k_start + offs_k_init)[None, :] * stride_ak
        b_ptrs = b_ptr + (k_start + offs_k_init)[:, None].to(tl.int64) * stride_bk + offs_n[None, :] * stride_bn
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        k_full_end = k_start + ((k_end - k_start) // BK) * BK
        for _k0 in range(k_start, k_full_end, BK):
            a_tile = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            if EVEN_N:  # noqa: SIM108
                b_tile = tl.load(b_ptrs)
            else:
                b_tile = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
            if USE_IEEE:
                acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc, input_precision="ieee")
            else:
                acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk
        if not EVEN_K:
            for k0 in range(k_full_end, k_end, BK):
                mask_k = (k0 + offs_k_init) < k_end
                a_tile = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b_tile = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                if USE_IEEE:
                    acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc, input_precision="ieee")
                else:
                    acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc)
                a_ptrs += BK * stride_ak
                b_ptrs += BK * stride_bk

        c_ptrs = c_ptr + (m_offset + offs_m)[:, None].to(tl.int64) * stride_cm + offs_n[None, :] * stride_cn
        c_mask = mask_m[:, None] & mask_n[None, :]
        if ACCUMULATE:
            prev = tl.load(c_ptrs, mask=c_mask, other=0.0).to(tl.float32)
            acc = prev + acc
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)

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
        """Atomic-free predicated weight gradient ``dW (+)= du.T @ h_act`` over active rows."""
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
        a_ptrs = a_ptr + offs_v[:, None].to(tl.int64) * stride_av + offs_k_init[None, :] * stride_am
        b_ptrs = b_ptr + (m_offset + offs_k_init)[:, None].to(tl.int64) * stride_bm + offs_h[None, :] * stride_bh
        if ACCUMULATE:
            acc = tl.load(c_ptrs, mask=c_mask, other=0.0).to(tl.float32)
        else:
            acc = tl.zeros([BV, BH], dtype=tl.float32)
        for k0 in range(0, n_act_chunk, BK):
            mask_k = (k0 + offs_k_init) < n_act_chunk
            a_tile = tl.load(a_ptrs, mask=mask_v[:, None] & mask_k[None, :], other=0.0)
            b_tile = tl.load(b_ptrs, mask=mask_k[:, None] & mask_h[None, :], other=0.0)
            if USE_IEEE:
                acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc, input_precision="ieee")
            else:
                acc = tl.dot(a_tile, b_tile.to(a_tile.dtype), acc)
            a_ptrs += BK * stride_am
            b_ptrs += BK * stride_bm

        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def _resolve_denom(
    n_valid: torch.Tensor, num_items_in_batch: torch.Tensor | int | float | None, device: torch.device
) -> torch.Tensor:
    """Zero-sync GPU scalar denominator: ``num_items_in_batch`` if given, else ``max(n_valid, 1)``."""
    if num_items_in_batch is None:
        return n_valid.clamp_min(1.0)
    if isinstance(num_items_in_batch, torch.Tensor):
        return num_items_in_batch.to(device=device, dtype=torch.float32).reshape(()).clamp_min(1.0)
    return torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32).clamp_min(1.0)


def _eager_chunked_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    logit_scale: float | None,
    softcap: float | None,
    vocab_size: int | None,
    ignore_index: int,
    num_items_in_batch: torch.Tensor | int | float | None,
    return_token_accuracy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact fp32 PyTorch chunked reference for CPU or non-Triton fallback."""
    w_eff = weight if vocab_size is None else weight[:vocab_size]
    b_eff = None if bias is None else (bias if vocab_size is None else bias[:vocab_size])
    if w_eff.dtype != hidden.dtype:
        w_eff = w_eff.to(hidden.dtype)
    if b_eff is not None and b_eff.dtype != hidden.dtype:
        b_eff = b_eff.to(hidden.dtype)
    has_scale = logit_scale is not None and logit_scale != 1.0
    scale_val = float(logit_scale) if has_scale else 1.0

    chunk_rows = max(128, min(1024, (256 * 1024 * 1024) // max(w_eff.shape[0] * 4, 1)))
    loss_sum = hidden.new_zeros((), dtype=torch.float32)
    correct_sum = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], chunk_rows):
        end = min(start + chunk_rows, hidden.shape[0])
        logits = F.linear(hidden[start:end], w_eff).float()
        if has_scale:
            logits = logits * scale_val
        if b_eff is not None:
            logits = logits + b_eff.float()
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        tgt = targets[start:end]
        loss_sum = loss_sum + F.cross_entropy(logits, tgt, ignore_index=ignore_index, reduction="sum")
        if return_token_accuracy:
            with torch.no_grad():
                mask = tgt != ignore_index
                correct_sum = correct_sum + ((logits.argmax(dim=-1) == tgt) & mask).sum(dtype=torch.float32)

    n_valid = (targets != ignore_index).sum(dtype=torch.float32)
    denom = _resolve_denom(n_valid, num_items_in_batch, hidden.device)
    loss = loss_sum / denom
    if not return_token_accuracy:
        return loss, None
    return loss, (correct_sum / n_valid.clamp_min(1.0)).detach()


def _fwd_tile_config(n_rows: int, vocab_size: int, hidden_dim: int, cc: tuple[int, int], use_ieee: bool):
    if use_ieee:
        return 64, 64, 32, 4, 2
    if cc in _LARGE_SMEM_CCS and hidden_dim >= 1024 and vocab_size >= 32768:
        return (64 if n_rows <= 1024 else 128), 128, 64, 8, 3
    if cc in _LARGE_SMEM_CCS:
        return 64, 128, 64, 4, 3
    # SM120 (99 KiB SMEM) and SM80+: stay safely <= 52 KiB SMEM with 0 B spill.
    if cc >= (9, 0):
        return 64, 128, 64, 4, 2
    return 64, 128, 32, 4, 2


def _dh_tile_config(m_rows: int, hidden_dim: int, cc: tuple[int, int], use_ieee: bool):
    if use_ieee:
        return 64, max(16, min(64, triton.next_power_of_2(hidden_dim))), 32, 4, 2
    if cc in _LARGE_SMEM_CCS and hidden_dim >= 256:
        if m_rows > 1024:
            return 128, 64, 64, 8, 3
        return 64, 128, 64, 8, 3
    if cc >= (9, 0) and hidden_dim >= 256:
        return 64, 128, 64, 8, 2
    return 64, max(16, min(128, triton.next_power_of_2(hidden_dim))), 32, 4, 2


def _dw_tile_config(vocab_size: int, hidden_dim: int, cc: tuple[int, int], use_ieee: bool):
    if use_ieee:
        return 64, max(16, min(64, triton.next_power_of_2(hidden_dim))), 32, 4, 2
    if cc in _LARGE_SMEM_CCS and vocab_size >= 128 and hidden_dim >= 256:
        return 64, 128, 32, 8, 3
    if cc >= (9, 0) and vocab_size >= 128 and hidden_dim >= 256:
        return 64, 128, 32, 8, 2
    return 64, 128, 32, 4, 2


class _ZeroSyncSoftcapLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: torch.Tensor | None,
        logit_scale: float | None,
        softcap: float | None,
        ignore_index: int,
        num_items_in_batch: torch.Tensor | int | float | None,
        chunk_size: int,
        return_token_accuracy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(hidden.device.type, enabled=False):
            hidden, weight = hidden.contiguous(), weight.contiguous()
            targets = targets.contiguous().to(torch.int64)
            bias_c = None if bias is None else bias.contiguous()

            n_tokens, hidden_dim = hidden.shape
            vocab_size = weight.shape[0]
            device = hidden.device
            dtype = hidden.dtype if hidden.dtype in _TRITON_DTYPES else torch.bfloat16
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

            # Hopper/Ampere/Blackwell cuBLAS fast path for dense bf16/fp16 fwd_u and dh GEMMs:
            # avoids 13x Triton V-chunk launches while preserving zero host syncs and exact FP32
            # logit_scale + softcap + online softmax inside _softcap_ce_row_fused_kernel.
            use_cublas_gemm = (
                not _triton_interpret_enabled()
                and device.type == "cuda"
                and not use_ieee
                and b_gemm is None
                and (vocab_size % 8 == 0)
            )
            h_act = (
                torch.zeros((n_tokens, hidden_dim), device=device, dtype=dtype)
                if use_cublas_gemm
                else torch.empty((n_tokens, hidden_dim), device=device, dtype=dtype)
            )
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

            if req_h:
                dh_act = (
                    torch.empty((n_tokens, hidden_dim), device=device, dtype=dtype)
                    if use_cublas_gemm
                    else torch.zeros((n_tokens, hidden_dim), device=device, dtype=torch.float32)
                )
            else:
                dh_act = None
            d_weight = torch.empty((vocab_size, hidden_dim), device=device, dtype=torch.float32) if req_w else None
            d_bias = torch.zeros((vocab_size,), device=device, dtype=torch.float32) if req_b else None

            buf_rows = min(chunk_size, n_tokens)
            # Pad trailing stride to a multiple of 8 elements (16-byte vec4/TMA alignment for bf16/fp16/fp32).
            v_stride = vocab_size if use_cublas_gemm else ((vocab_size + 7) // 8) * 8
            logits_buf = torch.empty((buf_rows, v_stride), device=device, dtype=dtype)
            loss_rows = torch.zeros((n_tokens,), device=device, dtype=torch.float32)
            correct_rows = (
                torch.zeros((n_tokens,), device=device, dtype=torch.float32) if return_token_accuracy else loss_rows
            )
            dummy = h_act.new_empty(1, dtype=torch.float32)

            has_scale = logit_scale is not None and logit_scale != 1.0
            scale_val = float(logit_scale) if has_scale else 1.0
            has_softcap = softcap is not None
            cap_val = float(softcap) if has_softcap else 1.0
            inv_cap = (1.0 / cap_val) if has_softcap else 1.0
            block_v = min(4096, max(128, triton.next_power_of_2(vocab_size)))
            num_sms, cc = _resolve_device_caps(device)

            bm_f, bn_f, bk_f, nw_f, ns_f = _fwd_tile_config(buf_rows, vocab_size, hidden_dim, cc, use_ieee)
            bm_h, bn_h, bk_h, nw_h, ns_h = _dh_tile_config(buf_rows, hidden_dim, cc, use_ieee)
            bv_w, bh_w, bk_w, nw_w, ns_w = _dw_tile_config(vocab_size, hidden_dim, cc, use_ieee)

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                n = end - start
                l_view = logits_buf[:n, :vocab_size]
                if use_cublas_gemm:
                    torch.mm(h_act[start:end], w_gemm.t(), out=l_view)
                else:
                    _pred_gemm_fwd_u_kernel[(triton.cdiv(n, bm_f), triton.cdiv(vocab_size, bn_f))](
                        h_act,
                        w_gemm,
                        b_gemm if b_gemm is not None else dummy,
                        l_view,
                        n_act_dev,
                        start,
                        n,
                        vocab_size,
                        scale_val,
                        H=hidden_dim,
                        stride_hm=h_act.stride(0),
                        stride_hh=h_act.stride(1),
                        stride_wv=w_gemm.stride(0),
                        stride_wh=w_gemm.stride(1),
                        stride_um=l_view.stride(0),
                        stride_un=l_view.stride(1),
                        HAS_SCALE=has_scale,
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
                    scale_val,
                    HAS_SCALE=(use_cublas_gemm and has_scale),
                    HAS_SOFTCAP=has_softcap,
                    COMPUTE_ACC=return_token_accuracy,
                    COMPUTE_GRAD=compute_grad,
                    BLOCK_V=block_v,
                    num_warps=8,
                )
                if dh_act is not None:
                    if use_cublas_gemm:
                        torch.mm(l_view, w_gemm, out=dh_act[start:end])
                    else:
                        # THM-B9 outer-V FP32 promotion: chunk K=V in slices of 16,384 (256 BK=64 tiles) so each
                        # kernel uses one uninterrupted WGMMA accumulator (0 B spills) and promotes into FP32 dh_act.
                        dh_v_chunk = vocab_size if use_ieee else 16384
                        dh_grid = (triton.cdiv(n, bm_h), triton.cdiv(hidden_dim, bn_h))
                        for v_start in range(0, vocab_size, dh_v_chunk):
                            v_end = min(v_start + dh_v_chunk, vocab_size)
                            _pred_gemm_dh_kernel[dh_grid](
                                l_view,
                                w_gemm,
                                dh_act,
                                n_act_dev,
                                start,
                                n,
                                v_start,
                                v_end,
                                N_out=hidden_dim,
                                stride_am=l_view.stride(0),
                                stride_ak=l_view.stride(1),
                                stride_bk=w_gemm.stride(0),
                                stride_bn=w_gemm.stride(1),
                                stride_cm=dh_act.stride(0),
                                stride_cn=dh_act.stride(1),
                                ACCUMULATE=(v_start > 0),
                                EVEN_K=((v_end - v_start) % bk_h == 0),
                                USE_IEEE=use_ieee,
                                BM=bm_h,
                                BN=bn_h,
                                BK=bk_h,
                                GROUP_M=8,
                                num_warps=nw_h,
                                num_stages=ns_h,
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

            del logits_buf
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
                w_factor = scale_val / denom
                d_weight = d_weight.mul_(w_factor).to(weight.dtype)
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
        ctx.logit_scale = scale_val if has_scale else None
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
            if ctx.logit_scale is not None:
                scale_h = scale_h * ctx.logit_scale
            gh = d_hidden.float().mul(scale_h).to(d_hidden.dtype) if req_h else None
            gw = d_weight.float().mul(g_out).to(d_weight.dtype) if req_w else None
            gb = d_bias.float().mul(g_out).to(d_bias.dtype) if req_b else None
        return gh, gw, None, gb, None, None, None, None, None, None


def zero_sync_softcap_linear_ce(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    *,
    bias: torch.Tensor | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    chunk_size: int | None = None,
    return_token_accuracy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused linear cross-entropy with optional logit scaling, fp32 tanh softcap, and vocabulary truncation.

    Accepts either unshifted ``labels`` (predicting ``labels[..., 1:]`` from ``hidden_states[..., :-1, :]``) or
    pre-shifted ``shift_labels`` aligned 1-to-1 with ``hidden_states``.
    """
    if softcap is not None and softcap <= 0:
        raise ValueError(f"softcap must be positive when set, got {softcap}")
    if shift_labels is None:
        if labels is None:
            raise ValueError("zero_sync_softcap_linear_ce requires either labels or shift_labels")
        shift_hidden = hidden_states[..., :-1, :].contiguous()
        shift_targets = labels[..., 1:].contiguous()
    else:
        shift_hidden = hidden_states.contiguous()
        shift_targets = shift_labels.contiguous()

    hidden_dim = shift_hidden.shape[-1]
    if lm_head_weight.ndim != 2 or lm_head_weight.shape[1] != hidden_dim:
        raise ValueError(
            f"zero_sync_softcap_linear_ce hidden_dim mismatch: hidden_states has last dim {hidden_dim}, "
            f"but lm_head_weight has shape {tuple(lm_head_weight.shape)}."
        )
    if vocab_size is not None and (vocab_size <= 0 or vocab_size > lm_head_weight.shape[0]):
        raise ValueError(
            f"zero_sync_softcap_linear_ce invalid vocab_size={vocab_size} for lm_head_weight with "
            f"{lm_head_weight.shape[0]} rows."
        )
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != lm_head_weight.shape[0]):
        raise ValueError(
            f"zero_sync_softcap_linear_ce bias mismatch: bias has shape {tuple(bias.shape)}, "
            f"expected ({lm_head_weight.shape[0]},)."
        )

    flat_hidden = shift_hidden.reshape(-1, hidden_dim)
    flat_targets = shift_targets.reshape(-1).to(dtype=torch.long, device=flat_hidden.device)
    if flat_hidden.shape[0] != flat_targets.shape[0]:
        raise ValueError(
            f"zero_sync_softcap_linear_ce token count mismatch: hidden_states has {flat_hidden.shape[0]} "
            f"rows after shifting/flattening, but targets has {flat_targets.shape[0]} elements."
        )

    if flat_hidden.shape[0] == 0:
        # Touch lm_head_weight in O(1) so DDP/FSDP2 still sees a zero gradient when a rank gets an empty batch.
        zero = flat_hidden.sum().float() * 0.0
        if lm_head_weight.requires_grad:
            zero = zero + lm_head_weight[:1, :1].sum().float() * 0.0
        if bias is not None and bias.requires_grad:
            zero = zero + bias[:1].sum().float() * 0.0
        return zero, (zero.detach() if return_token_accuracy else None)

    can_triton = (
        _HAS_TRITON
        and softcap_linear_ce_enabled()
        and (flat_hidden.is_cuda or _triton_interpret_enabled())
        and not torch.compiler.is_compiling()
        and _is_plain_tensor(flat_hidden)
        and _is_plain_tensor(lm_head_weight)
        and (bias is None or _is_plain_tensor(bias))
        and flat_hidden.dtype in _TRITON_DTYPES
        and lm_head_weight.dtype in _TRITON_DTYPES
    )
    if not can_triton:
        return _eager_chunked_softcap_ce(
            flat_hidden,
            lm_head_weight,
            flat_targets,
            bias,
            logit_scale,
            softcap,
            vocab_size,
            ignore_index,
            num_items_in_batch,
            return_token_accuracy,
        )

    if chunk_size is None:
        resolved_chunk_size = 1024 if flat_hidden.shape[0] <= 1024 else 2048
    elif chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    else:
        resolved_chunk_size = chunk_size

    # Preserve gradient shape over padded tail when vocab_size < lm_head_weight.shape[0] via differentiable slice.
    cut_v = vocab_size is not None and vocab_size < lm_head_weight.shape[0]
    w_eff = lm_head_weight[:vocab_size] if cut_v else lm_head_weight
    b_eff = None if bias is None else (bias[:vocab_size] if cut_v else bias)

    loss, acc = _ZeroSyncSoftcapLinearCE.apply(
        flat_hidden,
        w_eff,
        flat_targets,
        b_eff,
        logit_scale,
        softcap,
        ignore_index,
        num_items_in_batch,
        resolved_chunk_size,
        return_token_accuracy,
    )
    return loss, (acc if return_token_accuracy else None)
