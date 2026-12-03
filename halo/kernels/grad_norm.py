"""Zero-sync single-pass multi-tensor Triton L2 gradient norm and overflow-safe global clipping."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_NORM_BLOCK = 4096
_E_ID = tl.constexpr(-(1 << 20))
_INF_SENTINEL = tl.constexpr(1 << 20)
_NAN_SENTINEL = tl.constexpr(1 << 21)

_DTYPE_TO_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_MAX_CACHED_SCHEDULES = 16


@dataclass
class _ClipWorkspace:
    num_tensors: int
    num_chunks: int
    device: torch.device
    tensor_ptrs_gpu: torch.Tensor
    chunk_tensor_idx: torch.Tensor
    chunk_byte_off: torch.Tensor
    chunk_meta: torch.Tensor
    leaf_e: torch.Tensor
    leaf_q: torch.Tensor
    state_f32: torch.Tensor
    state_i32: torch.Tensor
    last_ptrs: tuple[int, ...]


_schedule_cache: dict[tuple[int, int, tuple[tuple[int, torch.dtype], ...]], _ClipWorkspace] = {}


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
def _multitensor_ssq_leaf_kernel(
    tensor_ptrs_ptr,
    chunk_tensor_idx_ptr,
    chunk_byte_off_ptr,
    chunk_meta_ptr,
    out_e_ptr,
    out_q_ptr,
    BLOCK: tl.constexpr,
):
    """Read each chunk once into exponent-scaled sum-of-squares monoid ``(e, q)``."""
    pid = tl.program_id(0)
    t_idx = tl.load(chunk_tensor_idx_ptr + pid)
    base_ptr = tl.load(tensor_ptrs_ptr + t_idx)
    byte_off = tl.load(chunk_byte_off_ptr + pid)
    meta = tl.load(chunk_meta_ptr + pid)
    n = meta & 0xFFFF
    dtype_code = (meta >> 16) & 3

    ptr_i64 = base_ptr + byte_off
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


@triton.jit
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


@triton.jit
def _multitensor_clip_kernel(
    tensor_ptrs_ptr,
    chunk_tensor_idx_ptr,
    chunk_byte_off_ptr,
    chunk_meta_ptr,
    state_f32_ptr,
    state_i32_ptr,
    BLOCK: tl.constexpr,
):
    """Single-pass global gradient scale/zero with zero HBM traffic when unclipped or NaN."""
    mant = tl.load(state_f32_ptr + 1)
    exp_val = tl.load(state_i32_ptr + 0)
    zero_grads = tl.load(state_i32_ptr + 1)

    if (zero_grads == 0) & (exp_val == 0) & (mant == 1.0):
        return

    pid = tl.program_id(0)
    t_idx = tl.load(chunk_tensor_idx_ptr + pid)
    base_ptr = tl.load(tensor_ptrs_ptr + t_idx)
    byte_off = tl.load(chunk_byte_off_ptr + pid)
    meta = tl.load(chunk_meta_ptr + pid)
    n = meta & 0xFFFF
    dtype_code = (meta >> 16) & 3

    ptr_i64 = base_ptr + byte_off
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


def _get_workspace(shards: list[torch.Tensor]) -> _ClipWorkspace:
    device = shards[0].device
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    sig = (dev_idx, stream_id, tuple((s.numel(), s.dtype) for s in shards))
    ws = _schedule_cache.get(sig)
    ptrs = tuple(s.data_ptr() for s in shards)
    if ws is not None:
        if ws.last_ptrs != ptrs and ws.num_tensors > 0:
            # Fresh pinned staging per pointer update avoids overwriting host memory read by an earlier async DMA.
            ws.tensor_ptrs_gpu.copy_(torch.tensor(ptrs, dtype=torch.int64).pin_memory(), non_blocking=True)
            ws.last_ptrs = ptrs
        return ws

    if len(_schedule_cache) >= _MAX_CACHED_SCHEDULES:
        _schedule_cache.pop(next(iter(_schedule_cache)))

    t_idx_list: list[int] = []
    byte_off_list: list[int] = []
    meta_list: list[int] = []
    for t_idx, g in enumerate(shards):
        n = g.numel()
        if n == 0:
            continue
        elem_bytes = g.element_size()
        dtype_code = _DTYPE_TO_CODE[g.dtype]
        for start in range(0, n, _NORM_BLOCK):
            chunk_len = min(_NORM_BLOCK, n - start)
            t_idx_list.append(t_idx)
            byte_off_list.append(start * elem_bytes)
            meta_list.append(chunk_len | (dtype_code << 16))

    num_chunks = len(t_idx_list)
    if shards:
        tensor_ptrs_gpu = torch.tensor(ptrs, dtype=torch.int64).pin_memory().to(device, non_blocking=True)
    else:
        tensor_ptrs_gpu = torch.empty(0, dtype=torch.int64, device=device)

    ws = _ClipWorkspace(
        num_tensors=len(shards),
        num_chunks=num_chunks,
        device=device,
        tensor_ptrs_gpu=tensor_ptrs_gpu,
        chunk_tensor_idx=torch.tensor(t_idx_list, dtype=torch.int32, device=device),
        chunk_byte_off=torch.tensor(byte_off_list, dtype=torch.int64, device=device),
        chunk_meta=torch.tensor(meta_list, dtype=torch.int32, device=device),
        leaf_e=torch.empty(max(1, num_chunks), dtype=torch.int32, device=device),
        leaf_q=torch.empty(max(1, num_chunks), dtype=torch.float32, device=device),
        state_f32=torch.zeros(2, dtype=torch.float32, device=device),
        state_i32=torch.zeros(2, dtype=torch.int32, device=device),
        last_ptrs=ptrs,
    )
    _schedule_cache[sig] = ws
    return ws


def fused_grad_clip(shards: list[torch.Tensor], max_norm: float | None = None, *, eps: float = 1e-6) -> torch.Tensor:
    """Single-pass L2 grad norm on CUDA ``shards``, optionally clipping in-place without host syncs."""
    if not shards:
        return torch.zeros((), dtype=torch.float32)
    ws = _get_workspace(shards)
    if ws.num_chunks == 0:
        return torch.zeros((), device=ws.device, dtype=torch.float32)

    _multitensor_ssq_leaf_kernel[(ws.num_chunks,)](
        ws.tensor_ptrs_gpu,
        ws.chunk_tensor_idx,
        ws.chunk_byte_off,
        ws.chunk_meta,
        ws.leaf_e,
        ws.leaf_q,
        BLOCK=_NORM_BLOCK,
        num_warps=8,
    )
    clip_val = float(max_norm) if max_norm is not None else 1.0
    _ssq_combine_and_coeff_kernel[(1,)](
        ws.leaf_e,
        ws.leaf_q,
        ws.num_chunks,
        clip_val,
        float(eps),
        ws.state_f32,
        ws.state_i32,
        REDUCE_BLK=2048,
        num_warps=8,
    )
    if max_norm is not None:
        _multitensor_clip_kernel[(ws.num_chunks,)](
            ws.tensor_ptrs_gpu,
            ws.chunk_tensor_idx,
            ws.chunk_byte_off,
            ws.chunk_meta,
            ws.state_f32,
            ws.state_i32,
            BLOCK=_NORM_BLOCK,
            num_warps=8,
        )
    # Return independent 4-byte scalar so subsequent calls on the same schedule cannot alias.
    return ws.state_f32[0].clone()


def fused_grad_norm_sq(shards: list[torch.Tensor], *, eps: float = 1e-6) -> torch.Tensor:
    """Global squared L2 norm of ``shards`` accumulated in fp32 with zero host syncs."""
    norm = fused_grad_clip(shards, max_norm=None, eps=eps)
    return norm * norm
