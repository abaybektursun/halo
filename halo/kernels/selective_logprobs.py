"""Fused zero-spill Triton selective log-probs kernel (forward + backward),
default-on via ``HALO_FUSED_SELECTIVE_LOGPROBS`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fused_profile import fused_kernel_enabled

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

__all__ = [
    "can_use_triton_selective_logprobs",
    "eager_selective_logprobs",
    "fused_selective_logprobs",
    "fused_selective_logprobs_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_INDEX_DTYPES = (torch.int64, torch.int32)


def fused_selective_logprobs_enabled() -> bool:
    """Return whether the fused Triton selective log-probs kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_SELECTIVE_LOGPROBS", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def eager_selective_logprobs(
    logits: torch.Tensor,
    index: torch.Tensor,
    row_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact fp32-promoted reference for selective log-probs with optional ``row_mask``."""
    out_dtype = torch.promote_types(logits.dtype, torch.float32)
    logps = F.log_softmax(logits.to(out_dtype), dim=-1).gather(-1, index.long().unsqueeze(-1)).squeeze(-1)
    return logps if row_mask is None else logps.masked_fill(row_mask == 0, 0.0)


def can_use_triton_selective_logprobs(
    logits: torch.Tensor,
    index: torch.Tensor,
    row_mask: torch.Tensor | None = None,
) -> bool:
    """Return True when the fused Triton selective log-probs kernel can handle the given tensors."""
    if not (
        _HAS_TRITON
        and fused_selective_logprobs_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(logits)
        and _is_plain_cuda_tensor(index)
        and logits.device == index.device
        and logits.dtype in _TRITON_DTYPES
        and index.dtype in _INDEX_DTYPES
        and logits.dim() >= 2
        and index.shape == logits.shape[:-1]
        and logits.numel() > 0
        and logits.shape[-1] > 0
    ):
        return False
    return row_mask is None or (
        _is_plain_cuda_tensor(row_mask) and row_mask.device == logits.device and row_mask.shape == index.shape
    )


def _next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "T", "V"])
    def _selective_logprobs_fwd_kernel(
        logits_ptr,
        index_ptr,
        row_mask_ptr,
        out_ptr,
        lse_ptr,
        M,
        T,
        V,
        stride_b,
        stride_t,
        stride_v,
        HAS_ROW_MASK: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        m = tl.program_id(0)
        if m >= M:
            return

        m_i64 = m.to(tl.int64)
        mask_val = tl.load(row_mask_ptr + m_i64).to(tl.int32) if HAS_ROW_MASK else 1

        if mask_val == 0:
            tl.store(out_ptr + m_i64, tl.full((), 0.0, dtype=out_ptr.dtype.element_ty))
            tl.store(lse_ptr + m_i64, tl.full((), 0.0, dtype=tl.float32))
        else:
            b_idx = m_i64 // T
            t_idx = m_i64 - b_idx * T
            row_base = b_idx * stride_b + t_idx * stride_t
            m_i = tl.full((), -float("inf"), dtype=tl.float32)
            l_i = tl.full((), 0.0, dtype=tl.float32)

            for v_start in range(0, V, BLOCK_V):
                v_offs = v_start + tl.arange(0, BLOCK_V)
                v_mask = v_offs < V
                x = tl.load(
                    logits_ptr + row_base + v_offs.to(tl.int64) * stride_v,
                    mask=v_mask,
                    other=-float("inf"),
                ).to(tl.float32)
                block_max = tl.max(x, axis=0)
                m_new = tl.maximum(m_i, block_max)
                l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
                m_i = m_new

            target_idx = tl.load(index_ptr + m_i64).to(tl.int64)
            target_logit = tl.load(logits_ptr + row_base + target_idx * stride_v).to(tl.float32)
            lse = m_i + tl.log(l_i)
            out_val = target_logit - lse

            tl.store(lse_ptr + m_i64, lse)
            tl.store(out_ptr + m_i64, out_val.to(out_ptr.dtype.element_ty))

    @triton.jit(do_not_specialize=["M", "T", "V"])
    def _selective_logprobs_bwd_kernel(
        dout_ptr,
        logits_ptr,
        index_ptr,
        row_mask_ptr,
        lse_ptr,
        dlogits_ptr,
        M,
        T,
        V,
        stride_lb,
        stride_lt,
        stride_lv,
        stride_dm,
        stride_dv,
        HAS_ROW_MASK: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        m = tl.program_id(0)
        pid_v = tl.program_id(1)
        if m >= M:
            return

        m_i64 = m.to(tl.int64)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = v_offs < V
        v_offs_i64 = v_offs.to(tl.int64)
        dlogits_ptrs = dlogits_ptr + m_i64 * stride_dm + v_offs_i64 * stride_dv

        mask_val = tl.load(row_mask_ptr + m_i64).to(tl.int32) if HAS_ROW_MASK else 1

        if mask_val == 0:
            zeros = tl.zeros((BLOCK_V,), dtype=dlogits_ptr.dtype.element_ty)
            tl.store(dlogits_ptrs, zeros, mask=v_mask)
        else:
            b_idx = m_i64 // T
            t_idx = m_i64 - b_idx * T
            row_base = b_idx * stride_lb + t_idx * stride_lt
            dout_m = tl.load(dout_ptr + m_i64).to(tl.float32)
            lse_m = tl.load(lse_ptr + m_i64).to(tl.float32)
            target_idx = tl.load(index_ptr + m_i64).to(tl.int64)

            logits_ptrs = logits_ptr + row_base + v_offs_i64 * stride_lv
            x = tl.load(logits_ptrs, mask=v_mask, other=0.0).to(tl.float32)
            p = tl.exp(x - lse_m)
            is_target = v_offs_i64 == target_idx
            dx = dout_m * (tl.where(is_target, 1.0, 0.0) - p)
            tl.store(dlogits_ptrs, dx.to(dlogits_ptr.dtype.element_ty), mask=v_mask)


def _normalize_logits_view(logits: torch.Tensor) -> tuple[torch.Tensor, int, int, int, int, int, int]:
    """Return ``(view, M, T, V, stride_b, stride_t, stride_v)`` without copying 3D sliced logits."""
    V = int(logits.shape[-1])
    if logits.dim() == 3:
        B, T, _ = logits.shape
        return logits, int(B * T), int(T), V, int(logits.stride(0)), int(logits.stride(1)), int(logits.stride(2))
    logits_2d = logits.reshape(-1, V)
    M = int(logits_2d.shape[0])
    return logits_2d, M, max(M, 1), V, 0, int(logits_2d.stride(0)), int(logits_2d.stride(1))


class _SelectiveLogprobsFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        index: torch.Tensor,
        row_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        prefix_shape = logits.shape[:-1]
        logits_view, M, T, V, stride_b, stride_t, stride_v = _normalize_logits_view(logits)
        index_1d = index.reshape(-1).contiguous()
        has_row_mask = row_mask is not None
        row_mask_1d = (row_mask.reshape(-1) != 0).to(torch.uint8).contiguous() if has_row_mask else None

        out_dtype = torch.promote_types(logits.dtype, torch.float32)
        out = torch.empty((M,), device=logits.device, dtype=out_dtype)
        lse = torch.empty((M,), device=logits.device, dtype=torch.float32)

        if M > 0 and V > 0:
            block_v = max(64, min(2048, _next_pow2(V)))
            with torch.autocast(device_type=logits.device.type, enabled=False):
                _selective_logprobs_fwd_kernel[(M,)](
                    logits_view,
                    index_1d,
                    row_mask_1d if has_row_mask else index_1d,
                    out,
                    lse,
                    M,
                    T,
                    V,
                    stride_b,
                    stride_t,
                    stride_v,
                    HAS_ROW_MASK=has_row_mask,
                    BLOCK_V=block_v,
                    num_warps=8,
                    num_stages=2,
                )

        if has_row_mask:
            ctx.save_for_backward(logits_view, index_1d, lse, row_mask_1d)
        else:
            ctx.save_for_backward(logits_view, index_1d, lse)
        ctx.has_row_mask = has_row_mask
        ctx.logits_shape = tuple(logits.shape)
        ctx.meta = (M, T, V, stride_b, stride_t, stride_v)
        return out.view(prefix_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None

        if ctx.has_row_mask:
            logits_view, index_1d, lse, row_mask_1d = ctx.saved_tensors
        else:
            logits_view, index_1d, lse = ctx.saved_tensors
            row_mask_1d = None

        M, T, V, stride_b, stride_t, stride_v = ctx.meta
        dout_1d = dout.reshape(-1).contiguous()
        dlogits_2d = torch.empty((M, V), device=logits_view.device, dtype=logits_view.dtype)

        if M > 0 and V > 0:
            block_v = max(64, min(2048, _next_pow2(V)))
            grid = (M, triton.cdiv(V, block_v))
            with torch.autocast(device_type=logits_view.device.type, enabled=False):
                _selective_logprobs_bwd_kernel[grid](
                    dout_1d,
                    logits_view,
                    index_1d,
                    row_mask_1d if ctx.has_row_mask else index_1d,
                    lse,
                    dlogits_2d,
                    M,
                    T,
                    V,
                    stride_b,
                    stride_t,
                    stride_v,
                    dlogits_2d.stride(0),
                    dlogits_2d.stride(1),
                    HAS_ROW_MASK=ctx.has_row_mask,
                    BLOCK_V=block_v,
                    num_warps=8,
                    num_stages=2,
                )

        return dlogits_2d.view(ctx.logits_shape), None, None


def _run_triton_selective_logprobs(
    logits: torch.Tensor,
    index: torch.Tensor,
    row_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    return _SelectiveLogprobsFunction.apply(logits, index, row_mask)


def fused_selective_logprobs(
    logits: torch.Tensor,
    index: torch.Tensor,
    row_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute selective log-probs using the fused Triton kernel on CUDA when enabled, else eager."""
    if not can_use_triton_selective_logprobs(logits, index, row_mask):
        return eager_selective_logprobs(logits, index, row_mask)
    return _run_triton_selective_logprobs(logits, index, row_mask)
