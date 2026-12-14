"""Zero-sync single-pass multi-tensor Triton L2 gradient norm and overflow-safe global clipping."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NORM_BLOCK = 4096
_E_ID = tl.constexpr(-(1 << 20))
_INF_SENTINEL = tl.constexpr(1 << 20)
_NAN_SENTINEL = tl.constexpr(1 << 21)
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


@triton.jit
def _pow2_fp32(exp):
    """Exact fp32 2^exp for exp >= -149; 0 below -149."""
    is_norm = exp >= -126
    is_sub = (exp >= -149) & (~is_norm)
    norm_bits = ((tl.maximum(exp, -126) + 127) << 23).to(tl.int32)
    sub_bits = (1 << tl.minimum(tl.maximum(exp + 149, 0), 22)).to(tl.int32)
    return tl.where(is_norm, norm_bits, tl.where(is_sub, sub_bits, 0)).to(tl.float32, bitcast=True)


@triton.jit
def _multitensor_ssq_leaf_kernel(
    base_ptr, chunk_elem_off_ptr, chunk_len_ptr, out_e_ptr, out_q_ptr, num_chunks, out_offset, BLOCK: tl.constexpr
):
    """Read each typed chunk once into exponent-scaled sum-of-squares monoid ``(e, q)``."""
    pid = tl.program_id(0)
    if pid >= num_chunks:
        return
    elem_off = tl.load(chunk_elem_off_ptr + pid)
    n = tl.load(chunk_len_ptr + pid)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(base_ptr + elem_off + offs, mask=mask, other=0.0).to(tl.float32)

    is_nan = x != x
    is_inf = (x == float("inf")) | (x == float("-inf"))
    has_nan = tl.sum(is_nan.to(tl.int32), axis=0) > 0
    has_inf = tl.sum(is_inf.to(tl.int32), axis=0) > 0
    x_fin = tl.where(is_nan | is_inf, 0.0, x)
    amax = tl.max(tl.abs(x_fin), axis=0)

    is_zero = amax <= 0.0
    is_sub = (~is_zero) & (amax < 1.17549435e-38)
    amax_norm = tl.where(is_sub, amax * 33554432.0, amax)
    e = ((amax_norm.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 126 - tl.where(is_sub, 25, 0)

    neg_e = tl.where(is_zero, 0, -e)
    s1 = neg_e >> 1
    y = (x_fin * _pow2_fp32(s1)) * _pow2_fp32(neg_e - s1)
    q = tl.sum(y * y, axis=0)

    e_out = tl.where(has_nan, _NAN_SENTINEL, tl.where(has_inf, _INF_SENTINEL, tl.where(is_zero, _E_ID, e)))
    tl.store(out_e_ptr + out_offset + pid, e_out)
    tl.store(out_q_ptr + out_offset + pid, tl.where(has_nan | has_inf | is_zero, 0.0, q))


@triton.jit
def _ssq_combine_and_coeff_kernel(
    leaf_e_ptr, leaf_q_ptr, num_leaves, max_norm, eps, out_state_f32_ptr, out_state_i32_ptr, REDUCE_BLK: tl.constexpr
):
    """Deterministic single-CTA reduction over leaf ``(e, q)`` pairs + overflow-free clip factor."""
    offs_0 = tl.arange(0, REDUCE_BLK)
    e_max = tl.full([], _E_ID, dtype=tl.int32)
    found_inf = tl.zeros([], dtype=tl.int32)
    found_nan = tl.zeros([], dtype=tl.int32)
    num_iters = tl.cdiv(num_leaves, REDUCE_BLK)
    for k in range(num_iters):
        idx = k * REDUCE_BLK + offs_0
        m = idx < num_leaves
        ei = tl.load(leaf_e_ptr + idx, mask=m, other=_E_ID)
        found_nan = found_nan | (tl.max(tl.where(m, ei, _E_ID), axis=0) >= _NAN_SENTINEL).to(tl.int32)
        has_inf = (ei >= _INF_SENTINEL) & (ei < _NAN_SENTINEL) & m
        found_inf = found_inf | (tl.max(has_inf.to(tl.int32), axis=0) > 0).to(tl.int32)
        e_max = tl.maximum(e_max, tl.max(tl.where(ei >= _INF_SENTINEL, _E_ID, ei), axis=0))

    q_tot = tl.zeros([], dtype=tl.float32)
    for k in range(num_iters):
        idx = k * REDUCE_BLK + offs_0
        m = idx < num_leaves
        ei = tl.load(leaf_e_ptr + idx, mask=m, other=_E_ID)
        qi = tl.load(leaf_q_ptr + idx, mask=m, other=0.0)
        ei_clean = tl.where(ei >= _INF_SENTINEL, _E_ID, ei)
        diff = 2 * (ei_clean - e_max)
        active = (ei_clean > _E_ID) & (diff >= -149) & m
        q_tot = q_tot + tl.sum(tl.where(active, qi * _pow2_fp32(tl.where(active, diff, -150)), 0.0), axis=0)

    r = tl.sqrt(q_tot)
    is_zero = (q_tot <= 0.0) | (e_max <= _E_ID)
    e_safe = tl.minimum(e_max, 128)
    e1 = e_safe >> 1
    norm_fin = (r * _pow2_fp32(e1)) * _pow2_fp32(e_safe - e1)
    inf_val = tl.full([], float("inf"), dtype=tl.float32)
    nan_val = tl.full([], float("nan"), dtype=tl.float32)
    norm_val = tl.where(is_zero, 0.0, tl.where(e_max > 128, inf_val, norm_fin))

    ec = tl.maximum(e_max, -126)
    rc = tl.where(is_zero, 0.0, r * _pow2_fp32(tl.maximum(e_max - ec, -150)))
    denom = rc + eps * _pow2_fp32(tl.maximum(-ec, -150))
    m_val = max_norm / tl.where(denom > 0.0, denom, 1.0)
    e_chk1 = (-ec) >> 1
    c_est = (m_val * _pow2_fp32(e_chk1)) * _pow2_fp32((-ec) - e_chk1)
    noclip = (c_est >= 1.0) | is_zero

    is_nan_b = found_nan != 0
    is_inf_b = (~is_nan_b) & (found_inf != 0)
    tl.store(out_state_f32_ptr + 0, tl.where(is_nan_b, nan_val, tl.where(is_inf_b, inf_val, norm_val)))
    tl.store(out_state_f32_ptr + 1, tl.where(is_nan_b, 1.0, tl.where(is_inf_b, 0.0, tl.where(noclip, 1.0, m_val))))
    tl.store(out_state_i32_ptr + 0, tl.where(is_nan_b | is_inf_b | noclip, 0, -ec))
    tl.store(out_state_i32_ptr + 1, tl.where(is_inf_b, 1, 0))


@triton.jit
def _multitensor_clip_kernel(
    base_ptr, chunk_elem_off_ptr, chunk_len_ptr, state_f32_ptr, state_i32_ptr, num_chunks, BLOCK: tl.constexpr
):
    """Single-pass typed global gradient scale/zero using the overflow-safe exponent-mantissa clip factor."""
    pid = tl.program_id(0)
    if pid >= num_chunks:
        return
    mant = tl.load(state_f32_ptr + 1)
    exp_val = tl.load(state_i32_ptr + 0)
    zero_grads = tl.load(state_i32_ptr + 1)

    elem_off = tl.load(chunk_elem_off_ptr + pid)
    n = tl.load(chunk_len_ptr + pid)
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    ptrs = base_ptr + elem_off + offs
    if zero_grads != 0:
        tl.store(ptrs, tl.zeros([BLOCK], dtype=base_ptr.dtype.element_ty), mask=mask)
        return

    s1 = exp_val >> 1
    p1 = _pow2_fp32(s1)
    p2 = _pow2_fp32(exp_val - s1)
    g = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    tl.store(ptrs, (((g * p1) * p2) * mant).to(base_ptr.dtype.element_ty), mask=mask)


def supports_fused_grad_norm(shards: list[torch.Tensor]) -> bool:
    """Whether ``shards`` can run through :func:`fused_grad_norm_sq` / :func:`fused_grad_clip`."""
    if not shards:
        return False
    dev = shards[0].device
    if dev.type != "cuda":
        return False
    base_by_dtype: dict[torch.dtype, int] = {}
    for s in shards:
        if s.device != dev or not s.is_contiguous() or s.dtype not in _SUPPORTED_DTYPES:
            return False
        if s.numel() == 0:
            continue
        base_ptr = base_by_dtype.setdefault(s.dtype, s.data_ptr())
        if (s.data_ptr() - base_ptr) % s.element_size() != 0:
            return False
    return True


def _build_dtype_groups(
    shards: list[torch.Tensor], device: torch.device
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]], int]:
    """Pack per-dtype chunk element offsets and lengths into async pinned H2D tables.

    Follows :func:`halo.optimizers.adamw_bf16._launch_tables`: all same-device CUDA tensors share the
    64-bit CUDA unified virtual address space, and every shard is validated to be contiguous and
    element-aligned relative to its dtype group's base tensor.
    """
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    for s in shards:
        if s.numel() > 0:
            by_dtype.setdefault(s.dtype, []).append(s)

    groups: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
    total_chunks = 0
    for group_shards in by_dtype.values():
        base_tensor = group_shards[0]
        base_ptr = base_tensor.data_ptr()
        elem_size = base_tensor.element_size()
        elem_offs: list[int] = []
        lens: list[int] = []
        for g in group_shards:
            byte_offset = g.data_ptr() - base_ptr
            if not g.is_contiguous() or byte_offset % elem_size != 0:
                raise ValueError(
                    f"fused_grad_clip requires contiguous, element-aligned shards: got strides {g.stride()} "
                    f"at byte offset {byte_offset} for element size {elem_size}."
                )
            base_elem_off = byte_offset // elem_size
            n = g.numel()
            for start in range(0, n, _NORM_BLOCK):
                elem_offs.append(base_elem_off + start)
                lens.append(min(_NORM_BLOCK, n - start))
        n_chunks = len(elem_offs)
        offs_dev = torch.tensor(elem_offs, dtype=torch.int64).pin_memory().to(device, non_blocking=True)
        lens_dev = torch.tensor(lens, dtype=torch.int32).pin_memory().to(device, non_blocking=True)
        groups.append((base_tensor, offs_dev, lens_dev, n_chunks))
        total_chunks += n_chunks
    return groups, total_chunks


def fused_grad_clip(shards: list[torch.Tensor], max_norm: float | None = None, *, eps: float = 1e-6) -> torch.Tensor:
    """Single-pass L2 grad norm on CUDA ``shards``, optionally clipping in-place without host syncs."""
    if not shards:
        return torch.zeros((), dtype=torch.float32)
    device = shards[0].device
    groups, total_chunks = _build_dtype_groups(shards, device)
    if total_chunks == 0:
        return torch.zeros((), device=device, dtype=torch.float32)

    leaf_e = torch.empty(total_chunks, dtype=torch.int32, device=device)
    leaf_q = torch.empty(total_chunks, dtype=torch.float32, device=device)
    state_f32 = torch.zeros(2, dtype=torch.float32, device=device)
    state_i32 = torch.zeros(2, dtype=torch.int32, device=device)

    out_off = 0
    for base_tensor, offs_dev, lens_dev, n_chunks in groups:
        _multitensor_ssq_leaf_kernel[(n_chunks,)](
            base_tensor, offs_dev, lens_dev, leaf_e, leaf_q, n_chunks, out_off, BLOCK=_NORM_BLOCK, num_warps=8
        )
        out_off += n_chunks

    clip_val = float(max_norm) if max_norm is not None else 1.0
    _ssq_combine_and_coeff_kernel[(1,)](
        leaf_e, leaf_q, total_chunks, clip_val, float(eps), state_f32, state_i32, REDUCE_BLK=2048, num_warps=8
    )
    if max_norm is not None:
        for base_tensor, offs_dev, lens_dev, n_chunks in groups:
            _multitensor_clip_kernel[(n_chunks,)](
                base_tensor, offs_dev, lens_dev, state_f32, state_i32, n_chunks, BLOCK=_NORM_BLOCK, num_warps=8
            )
    return state_f32[0].clone()


def fused_grad_norm_sq(shards: list[torch.Tensor], *, eps: float = 1e-6) -> torch.Tensor:
    """Global squared L2 norm of ``shards`` accumulated in fp32 with zero host syncs."""
    norm = fused_grad_clip(shards, max_norm=None, eps=eps)
    return norm * norm
