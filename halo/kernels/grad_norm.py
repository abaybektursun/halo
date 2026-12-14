"""Zero-sync single-pass multi-tensor Triton L2 gradient norm and overflow-safe global clipping."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NORM_BLOCK = 4096
_E_ID = tl.constexpr(-(1 << 20))
_INF_SENTINEL = tl.constexpr(1 << 20)
_NAN_SENTINEL = tl.constexpr(1 << 21)

_DTYPE_TO_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


@triton.jit
def _pow2_fp32(exp):
    """Exact fp32 2^exp for exp >= -149 (normals and subnormals); 0 below -149."""
    is_norm = exp >= -126
    is_sub = (exp >= -149) & (~is_norm)
    norm_bits = ((tl.maximum(exp, -126) + 127) << 23).to(tl.int32)
    sub_shift = tl.minimum(tl.maximum(exp + 149, 0), 22)
    sub_bits = (1 << sub_shift).to(tl.int32)
    bits = tl.where(is_norm, norm_bits, tl.where(is_sub, sub_bits, 0))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _locate_chunk(
    pid,
    cum_chunks_ptr,
    num_tensors,
):
    """Binary-search strictly increasing ``cum_chunks[0..num_tensors]`` for ``t_idx`` owning ``pid``."""
    lo = 0
    hi = num_tensors
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        c_mid = tl.load(cum_chunks_ptr + mid)
        lo = tl.where(c_mid <= pid, mid, lo)
        hi = tl.where(c_mid <= pid, hi, mid)
    return lo


@triton.jit(do_not_specialize=["num_tensors", "num_chunks"])
def _multitensor_ssq_leaf_kernel(
    tensor_ptrs_ptr,
    tensor_numels_ptr,
    tensor_dtypes_ptr,
    cum_chunks_ptr,
    num_tensors,
    num_chunks,
    out_e_ptr,
    out_q_ptr,
    BLOCK: tl.constexpr,
):
    """Read each chunk once into exponent-scaled sum-of-squares monoid ``(e, q)``."""
    pid = tl.program_id(0)
    if pid >= num_chunks:
        return
    t_idx = _locate_chunk(pid, cum_chunks_ptr, num_tensors)
    t_start_chunk = tl.load(cum_chunks_ptr + t_idx)
    base_ptr = tl.load(tensor_ptrs_ptr + t_idx)
    numel = tl.load(tensor_numels_ptr + t_idx)
    dtype_code = tl.load(tensor_dtypes_ptr + t_idx)

    elem_start = (pid - t_start_chunk).to(tl.int64) * BLOCK
    elem_bytes = tl.where(dtype_code == 0, 4, 2).to(tl.int64)
    ptr_i64 = base_ptr + elem_start * elem_bytes
    n = tl.minimum(numel - elem_start, BLOCK).to(tl.int32)

    offs = tl.arange(0, BLOCK)
    mask = offs < n
    if dtype_code == 1:
        x = tl.load(ptr_i64.to(tl.pointer_type(tl.bfloat16)) + offs, mask=mask, other=0.0).to(tl.float32)
    elif dtype_code == 2:
        x = tl.load(ptr_i64.to(tl.pointer_type(tl.float16)) + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(ptr_i64.to(tl.pointer_type(tl.float32)) + offs, mask=mask, other=0.0)

    is_nan = x != x
    is_inf = (x == float("inf")) | (x == float("-inf"))
    has_nan = tl.sum(is_nan.to(tl.int32), axis=0) > 0
    has_inf = tl.sum(is_inf.to(tl.int32), axis=0) > 0
    x_fin = tl.where(is_nan | is_inf, 0.0, x)
    amax = tl.max(tl.abs(x_fin), axis=0)

    is_zero = amax <= 0.0
    is_sub = (~is_zero) & (amax < 1.17549435e-38)
    amax_norm = tl.where(is_sub, amax * 33554432.0, amax)
    bits = amax_norm.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 126 - tl.where(is_sub, 25, 0)

    neg_e = tl.where(is_zero, 0, -e)
    s1 = neg_e >> 1
    s2 = neg_e - s1
    y = (x_fin * _pow2_fp32(s1)) * _pow2_fp32(s2)
    q = tl.sum(y * y, axis=0)

    e_out = tl.where(has_nan, _NAN_SENTINEL, tl.where(has_inf, _INF_SENTINEL, tl.where(is_zero, _E_ID, e)))
    tl.store(out_e_ptr + pid, e_out)
    tl.store(out_q_ptr + pid, tl.where(has_nan | has_inf | is_zero, 0.0, q))


@triton.jit(do_not_specialize=["num_leaves"])
def _ssq_combine_and_coeff_kernel(
    leaf_e_ptr,
    leaf_q_ptr,
    num_leaves,
    max_norm,
    eps,
    out_state_f32_ptr,
    out_state_i32_ptr,
    REDUCE_BLK: tl.constexpr,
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
        ei_clean = tl.where(ei >= _INF_SENTINEL, _E_ID, ei)
        e_max = tl.maximum(e_max, tl.max(ei_clean, axis=0))

    q_tot = tl.zeros([], dtype=tl.float32)
    for k in range(num_iters):
        idx = k * REDUCE_BLK + offs_0
        m = idx < num_leaves
        ei = tl.load(leaf_e_ptr + idx, mask=m, other=_E_ID)
        qi = tl.load(leaf_q_ptr + idx, mask=m, other=0.0)
        ei_clean = tl.where(ei >= _INF_SENTINEL, _E_ID, ei)
        diff = 2 * (ei_clean - e_max)
        active = (ei_clean > _E_ID) & (diff >= -149) & m
        scale = _pow2_fp32(tl.where(active, diff, -150))
        q_tot = q_tot + tl.sum(tl.where(active, qi * scale, 0.0), axis=0)

    r = tl.sqrt(q_tot)
    is_zero = (q_tot <= 0.0) | (e_max <= _E_ID)
    e_safe = tl.minimum(e_max, 128)
    e1 = e_safe >> 1
    e2 = e_safe - e1
    norm_fin = (r * _pow2_fp32(e1)) * _pow2_fp32(e2)
    inf_val = tl.full([], float("inf"), dtype=tl.float32)
    nan_val = tl.full([], float("nan"), dtype=tl.float32)
    norm_val = tl.where(is_zero, 0.0, tl.where(e_max > 128, inf_val, norm_fin))

    ec = tl.maximum(e_max, -126)
    rc = tl.where(is_zero, 0.0, r * _pow2_fp32(tl.maximum(e_max - ec, -150)))
    eps_scaled = eps * _pow2_fp32(tl.maximum(-ec, -150))
    denom = rc + eps_scaled
    m_val = max_norm / tl.where(denom > 0.0, denom, 1.0)
    e_chk1 = (-ec) >> 1
    e_chk2 = (-ec) - e_chk1
    c_est = (m_val * _pow2_fp32(e_chk1)) * _pow2_fp32(e_chk2)
    noclip = (c_est >= 1.0) | is_zero

    is_nan_b = found_nan != 0
    is_inf_b = (~is_nan_b) & (found_inf != 0)
    norm_out = tl.where(is_nan_b, nan_val, tl.where(is_inf_b, inf_val, norm_val))
    mant_out = tl.where(is_nan_b, 1.0, tl.where(is_inf_b, 0.0, tl.where(noclip, 1.0, m_val)))
    exp_out = tl.where(is_nan_b | is_inf_b | noclip, 0, -ec)
    zero_grads = tl.where(is_inf_b, 1, 0)

    tl.store(out_state_f32_ptr + 0, norm_out)
    tl.store(out_state_f32_ptr + 1, mant_out)
    tl.store(out_state_i32_ptr + 0, exp_out)
    tl.store(out_state_i32_ptr + 1, zero_grads)


@triton.jit(do_not_specialize=["num_tensors", "num_chunks"])
def _multitensor_clip_kernel(
    tensor_ptrs_ptr,
    tensor_numels_ptr,
    tensor_dtypes_ptr,
    cum_chunks_ptr,
    num_tensors,
    num_chunks,
    state_f32_ptr,
    state_i32_ptr,
    BLOCK: tl.constexpr,
):
    """Single-pass global gradient scale/zero with zero HBM traffic when unclipped or NaN."""
    pid = tl.program_id(0)
    if pid >= num_chunks:
        return

    mant = tl.load(state_f32_ptr + 1)
    exp_val = tl.load(state_i32_ptr + 0)
    zero_grads = tl.load(state_i32_ptr + 1)

    if (zero_grads == 0) & (exp_val == 0) & (mant == 1.0):
        return

    t_idx = _locate_chunk(pid, cum_chunks_ptr, num_tensors)
    t_start_chunk = tl.load(cum_chunks_ptr + t_idx)
    base_ptr = tl.load(tensor_ptrs_ptr + t_idx)
    numel = tl.load(tensor_numels_ptr + t_idx)
    dtype_code = tl.load(tensor_dtypes_ptr + t_idx)

    elem_start = (pid - t_start_chunk).to(tl.int64) * BLOCK
    elem_bytes = tl.where(dtype_code == 0, 4, 2).to(tl.int64)
    ptr_i64 = base_ptr + elem_start * elem_bytes
    n = tl.minimum(numel - elem_start, BLOCK).to(tl.int32)

    offs = tl.arange(0, BLOCK)
    mask = offs < n
    if zero_grads != 0:
        if dtype_code == 1:
            tl.store(ptr_i64.to(tl.pointer_type(tl.bfloat16)) + offs, tl.zeros([BLOCK], dtype=tl.bfloat16), mask=mask)
        elif dtype_code == 2:
            tl.store(ptr_i64.to(tl.pointer_type(tl.float16)) + offs, tl.zeros([BLOCK], dtype=tl.float16), mask=mask)
        else:
            tl.store(ptr_i64.to(tl.pointer_type(tl.float32)) + offs, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)
        return

    s1 = exp_val >> 1
    s2 = exp_val - s1
    p1 = _pow2_fp32(s1)
    p2 = _pow2_fp32(s2)
    if dtype_code == 1:
        p_bf16 = ptr_i64.to(tl.pointer_type(tl.bfloat16)) + offs
        g_bf16 = tl.load(p_bf16, mask=mask, other=0.0).to(tl.float32)
        tl.store(p_bf16, (((g_bf16 * p1) * p2) * mant).to(tl.bfloat16), mask=mask)
    elif dtype_code == 2:
        p_fp16 = ptr_i64.to(tl.pointer_type(tl.float16)) + offs
        g_fp16 = tl.load(p_fp16, mask=mask, other=0.0).to(tl.float32)
        tl.store(p_fp16, (((g_fp16 * p1) * p2) * mant).to(tl.float16), mask=mask)
    else:
        p_fp32 = ptr_i64.to(tl.pointer_type(tl.float32)) + offs
        g_fp32 = tl.load(p_fp32, mask=mask, other=0.0)
        tl.store(p_fp32, ((g_fp32 * p1) * p2) * mant, mask=mask)


def supports_fused_grad_norm(shards: list[torch.Tensor]) -> bool:
    """Whether ``shards`` can run through :func:`fused_grad_norm_sq` / :func:`fused_grad_clip`."""
    if not shards:
        return False
    dev = shards[0].device
    return dev.type == "cuda" and all(
        s.device == dev and s.is_contiguous() and s.dtype in _DTYPE_TO_CODE for s in shards
    )


def _build_descriptor(shards: list[torch.Tensor], block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Build compact O(num_tensors) device metadata tables without persistent caches or host offload."""
    device = shards[0].device
    ptrs: list[int] = []
    numels: list[int] = []
    dtypes: list[int] = []
    cum_chunks: list[int] = [0]
    total_chunks = 0
    for g in shards:
        n = g.numel()
        if n == 0:
            continue
        ptrs.append(g.data_ptr())
        numels.append(n)
        dtypes.append(_DTYPE_TO_CODE[g.dtype])
        total_chunks += (n + block - 1) // block
        cum_chunks.append(total_chunks)
    return (
        torch.tensor(ptrs, dtype=torch.int64, device=device),
        torch.tensor(numels, dtype=torch.int64, device=device),
        torch.tensor(dtypes, dtype=torch.int32, device=device),
        torch.tensor(cum_chunks, dtype=torch.int32, device=device),
        len(ptrs),
        total_chunks,
    )


def fused_grad_clip(shards: list[torch.Tensor], max_norm: float | None = None, *, eps: float = 1e-6) -> torch.Tensor:
    """Single-pass L2 grad norm on CUDA ``shards``, optionally clipping in-place without host syncs."""
    if not shards:
        return torch.zeros((), dtype=torch.float32)
    device = shards[0].device
    tensor_ptrs, tensor_numels, tensor_dtypes, cum_chunks, num_tensors, num_chunks = _build_descriptor(
        shards, _NORM_BLOCK
    )
    if num_chunks == 0:
        return torch.zeros((), device=device, dtype=torch.float32)

    leaf_e = torch.empty(num_chunks, dtype=torch.int32, device=device)
    leaf_q = torch.empty(num_chunks, dtype=torch.float32, device=device)
    state_f32 = torch.zeros(2, dtype=torch.float32, device=device)
    state_i32 = torch.zeros(2, dtype=torch.int32, device=device)

    _multitensor_ssq_leaf_kernel[(num_chunks,)](
        tensor_ptrs,
        tensor_numels,
        tensor_dtypes,
        cum_chunks,
        num_tensors,
        num_chunks,
        leaf_e,
        leaf_q,
        BLOCK=_NORM_BLOCK,
        num_warps=8,
    )
    clip_val = float(max_norm) if max_norm is not None else 1.0
    _ssq_combine_and_coeff_kernel[(1,)](
        leaf_e,
        leaf_q,
        num_chunks,
        clip_val,
        float(eps),
        state_f32,
        state_i32,
        REDUCE_BLK=2048,
        num_warps=8,
    )
    if max_norm is not None:
        _multitensor_clip_kernel[(num_chunks,)](
            tensor_ptrs,
            tensor_numels,
            tensor_dtypes,
            cum_chunks,
            num_tensors,
            num_chunks,
            state_f32,
            state_i32,
            BLOCK=_NORM_BLOCK,
            num_warps=8,
        )
    return state_f32[0]


def fused_grad_norm_sq(shards: list[torch.Tensor], *, eps: float = 1e-6) -> torch.Tensor:
    """Global squared L2 norm of ``shards`` accumulated in fp32 with zero host syncs."""
    norm = fused_grad_clip(shards, max_norm=None, eps=eps)
    return norm * norm
