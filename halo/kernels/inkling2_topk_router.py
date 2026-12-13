"""Fused Triton Sigmoid-TopK-Renormalize router tail for Inkling 2 (forward + exact analytical backward).

Keeps the router projection ``F.linear`` in exact IEEE fp32 (zero routing-index drift) while fusing the 7-kernel
post-GEMM tail (sigmoid, bias add, top-k, gather, sum, divide, scale) into one register-resident Triton kernel.
Supports up to ``_MAX_EXPERTS = 512`` (covering both Inkling-2-Mini 256E and Inkling-2-Small 384E)."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.fused_profile import fused_kernel_enabled

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

__all__ = [
    "eager_sigmoid_topk_renormalize",
    "fused_sigmoid_topk_renormalize",
    "fused_topk_router_enabled",
]

_MAX_EXPERTS = 512
_BIAS_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_topk_router_enabled() -> bool:
    """``HALO_FUSED_TOPK_ROUTER=0`` (or ``HALO_FUSED_ALL_PROMOTED=0``) forces the eager post-GEMM router tail."""
    return fused_kernel_enabled("HALO_FUSED_TOPK_ROUTER", True)


def _router_block_config(num_rows: int, num_experts: int) -> tuple[int, int, int]:
    """Select spill-free ``(BLOCK_M, BLOCK_N, num_warps)`` keeping ``BLOCK_M * BLOCK_N <= 4096``."""
    block_n = max(16, 1 << (num_experts - 1).bit_length())
    if num_rows <= 8:
        block_m = 1
    elif num_experts > 256:
        block_m = 8
    elif num_experts >= 256 or num_rows <= 8192:
        block_m = 16
    else:
        block_m = 32
    num_warps = 2 if block_m == 1 else (8 if block_m * block_n >= 4096 else 4)
    return block_m, block_n, num_warps


def eager_sigmoid_topk_renormalize(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    *,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference eager post-GEMM router tail matching Inkling 2's upstream TopKRouter."""
    scores = torch.sigmoid(logits)
    indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
    return weights * routed_scaling_factor, indices


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["M"])
    def _fused_sigmoid_topk_renorm_fwd_kernel(
        logits_ptr,
        bias_ptr,
        wout_ptr,
        iout_ptr,
        wsum_ptr,
        M,
        E,
        stride_lm,
        stride_le,
        stride_b,
        scale,
        eps,
        TOPK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SAVE_WSUM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rows64 = rows.to(tl.int64)
        row_mask = rows < M

        cols = tl.arange(0, BLOCK_N)
        cols64 = cols.to(tl.int64)
        col_mask = cols < E

        l_ptrs = logits_ptr + rows64[:, None] * stride_lm + cols64[None, :] * stride_le
        logits = tl.load(l_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + cols64 * stride_b, mask=col_mask, other=0.0).to(tl.float32)

        scores = tl.sigmoid(logits)
        sel = scores + bias[None, :]
        # Map NaN -> +inf so NaNs win top-k deterministically without poisoning argmax.
        sel = tl.where(sel != sel, float("inf"), sel)

        avail = row_mask[:, None] & col_mask[None, :]
        wsum = tl.zeros((BLOCK_M,), dtype=tl.float32)

        if TOPK <= 16:
            K_PAD: tl.constexpr = (
                1 if TOPK <= 1 else (2 if TOPK <= 2 else (4 if TOPK <= 4 else (8 if TOPK <= 8 else 16)))
            )
            k_offs = tl.arange(0, K_PAD)
            w_buf = tl.zeros((BLOCK_M, K_PAD), dtype=tl.float32)
            i_buf = tl.zeros((BLOCK_M, K_PAD), dtype=tl.int64)
            for j in range(0, TOPK):
                cand = tl.where(avail, sel, -float("inf"))
                idx = tl.argmax(cand, axis=1, tie_break_left=True)
                # Guard valid -inf entries so an already-selected column is never re-picked.
                picked_ok = tl.sum(tl.where(avail & (cols[None, :] == idx[:, None]), 1, 0), axis=1) > 0
                first_avail = tl.min(tl.where(avail, cols[None, :], BLOCK_N), axis=1)
                idx = tl.where(picked_ok, idx, first_avail)
                pick_mask = cols[None, :] == idx[:, None]
                s_j = tl.sum(tl.where(pick_mask, scores, 0.0), axis=1)
                wsum += s_j
                j_mask = k_offs[None, :] == j
                w_buf = tl.where(j_mask, s_j[:, None], w_buf)
                i_buf = tl.where(j_mask, idx[:, None].to(tl.int64), i_buf)
                avail = avail & (~pick_mask)

            denom = wsum + eps
            inv = scale / denom
            out_mask = row_mask[:, None] & (k_offs[None, :] < TOPK)
            out_offs = rows64[:, None] * TOPK + k_offs[None, :].to(tl.int64)
            tl.store(wout_ptr + out_offs, w_buf * inv[:, None], mask=out_mask)
            tl.store(iout_ptr + out_offs, i_buf, mask=out_mask)
            if SAVE_WSUM:
                tl.store(wsum_ptr + rows64, denom, mask=row_mask)
        else:
            for j in range(0, TOPK):
                cand = tl.where(avail, sel, -float("inf"))
                idx = tl.argmax(cand, axis=1, tie_break_left=True)
                picked_ok = tl.sum(tl.where(avail & (cols[None, :] == idx[:, None]), 1, 0), axis=1) > 0
                first_avail = tl.min(tl.where(avail, cols[None, :], BLOCK_N), axis=1)
                idx = tl.where(picked_ok, idx, first_avail)
                pick_mask = cols[None, :] == idx[:, None]
                s_j = tl.sum(tl.where(pick_mask, scores, 0.0), axis=1)
                wsum += s_j
                tl.store(iout_ptr + rows64 * TOPK + j, idx.to(tl.int64), mask=row_mask)
                tl.store(wout_ptr + rows64 * TOPK + j, s_j, mask=row_mask)
                avail = avail & (~pick_mask)

            denom = wsum + eps
            inv = scale / denom
            if SAVE_WSUM:
                tl.store(wsum_ptr + rows64, denom, mask=row_mask)
            for j in range(0, TOPK):
                s_j = tl.load(wout_ptr + rows64 * TOPK + j, mask=row_mask, other=0.0).to(tl.float32)
                tl.store(wout_ptr + rows64 * TOPK + j, s_j * inv, mask=row_mask)

    @triton.jit(do_not_specialize=["M"])
    def _fused_sigmoid_topk_renorm_bwd_kernel(
        logits_ptr,
        weights_ptr,
        indices_ptr,
        wsum_ptr,
        grad_weights_ptr,
        grad_logits_ptr,
        M,
        E,
        stride_lm,
        stride_le,
        stride_ym,
        stride_yk,
        stride_im,
        stride_ik,
        stride_gm,
        stride_gk,
        stride_glm,
        stride_gle,
        scale,
        TOPK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rows64 = rows.to(tl.int64)
        row_mask = rows < M

        cols = tl.arange(0, BLOCK_N)
        cols64 = cols.to(tl.int64)
        col_mask = cols < E

        wsum = tl.load(wsum_ptr + rows64, mask=row_mask, other=1.0).to(tl.float32)

        dot_gy = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for m in range(0, TOPK):
            g_m = tl.load(grad_weights_ptr + rows64 * stride_gm + m * stride_gk, mask=row_mask, other=0.0).to(
                tl.float32
            )
            y_m = tl.load(weights_ptr + rows64 * stride_ym + m * stride_yk, mask=row_mask, other=0.0).to(tl.float32)
            dot_gy += g_m * y_m

        # Assemble grad_logits in registers and emit one race-free coalesced store per tile.
        gl = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for j in range(0, TOPK):
            idx_j = tl.load(indices_ptr + rows64 * stride_im + j * stride_ik, mask=row_mask, other=0)
            g_j = tl.load(grad_weights_ptr + rows64 * stride_gm + j * stride_gk, mask=row_mask, other=0.0).to(
                tl.float32
            )
            l_j = tl.load(
                logits_ptr + rows64 * stride_lm + idx_j.to(tl.int64) * stride_le,
                mask=row_mask,
                other=0.0,
            ).to(tl.float32)
            s_j = tl.sigmoid(l_j)
            ds_j = (scale * g_j - dot_gy) / wsum
            dl_j = ds_j * s_j * (1.0 - s_j)
            gl = tl.where(cols[None, :] == idx_j.to(tl.int32)[:, None], dl_j[:, None], gl)

        gl_ptrs = grad_logits_ptr + rows64[:, None] * stride_glm + cols64[None, :] * stride_gle
        tl.store(gl_ptrs, gl, mask=row_mask[:, None] & col_mask[None, :])


def _launch_fwd(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    eps: float,
    *,
    save_wsum: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    num_rows, num_experts = logits.shape
    weights = torch.empty((num_rows, top_k), device=logits.device, dtype=torch.float32)
    indices = torch.empty((num_rows, top_k), device=logits.device, dtype=torch.int64)
    wsum = torch.empty((num_rows,), device=logits.device, dtype=torch.float32) if save_wsum else weights
    block_m, block_n, num_warps = _router_block_config(num_rows, num_experts)
    grid = (triton.cdiv(num_rows, block_m),)
    _fused_sigmoid_topk_renorm_fwd_kernel[grid](
        logits,
        bias,
        weights,
        indices,
        wsum,
        num_rows,
        num_experts,
        logits.stride(0),
        logits.stride(1),
        bias.stride(0),
        float(routed_scaling_factor),
        float(eps),
        TOPK=top_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        SAVE_WSUM=save_wsum,
        num_warps=num_warps,
    )
    return weights, indices, (wsum if save_wsum else None)


def _launch_bwd(
    logits: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    wsum: torch.Tensor,
    grad_weights: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
) -> torch.Tensor:
    num_rows, num_experts = logits.shape
    grad_logits = torch.empty((num_rows, num_experts), device=logits.device, dtype=logits.dtype)
    block_m, block_n, num_warps = _router_block_config(num_rows, num_experts)
    grid = (triton.cdiv(num_rows, block_m),)
    _fused_sigmoid_topk_renorm_bwd_kernel[grid](
        logits,
        weights,
        indices,
        wsum,
        grad_weights,
        grad_logits,
        num_rows,
        num_experts,
        logits.stride(0),
        logits.stride(1),
        weights.stride(0),
        weights.stride(1),
        indices.stride(0),
        indices.stride(1),
        grad_weights.stride(0),
        grad_weights.stride(1),
        grad_logits.stride(0),
        grad_logits.stride(1),
        float(routed_scaling_factor),
        TOPK=top_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return grad_logits


class _FusedSigmoidTopKRenormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        save_wsum = bool(ctx.needs_input_grad[0])
        with torch.autocast(device_type=logits.device.type, enabled=False):
            weights, indices, wsum = _launch_fwd(
                logits,
                bias,
                top_k,
                routed_scaling_factor,
                eps,
                save_wsum=save_wsum,
            )
        ctx.mark_non_differentiable(indices)
        ctx.top_k = top_k
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        if save_wsum:
            assert wsum is not None
            ctx.save_for_backward(logits, weights, indices, wsum)
        return weights, indices

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_weights: torch.Tensor | None, grad_indices: torch.Tensor | None):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        logits, weights, indices, wsum = ctx.saved_tensors
        with torch.autocast(device_type=logits.device.type, enabled=False):
            grad_logits = _launch_bwd(
                logits,
                weights,
                indices,
                wsum,
                grad_weights,
                ctx.top_k,
                ctx.routed_scaling_factor,
            )
        return grad_logits, None, None, None, None


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton_router(logits: torch.Tensor, bias: torch.Tensor, top_k: int) -> bool:
    if not _TRITON_AVAILABLE or not fused_topk_router_enabled() or torch.compiler.is_compiling():
        return False
    if not (_is_plain_cuda_tensor(logits) and _is_plain_cuda_tensor(bias) and logits.device == bias.device):
        return False
    if logits.dim() != 2 or logits.dtype != torch.float32:
        return False
    num_rows, num_experts = logits.shape
    if bias.dim() != 1 or bias.shape[0] != num_experts or bias.dtype not in _BIAS_DTYPES:
        return False
    return num_rows > 0 and 1 <= num_experts <= _MAX_EXPERTS and 1 <= top_k <= num_experts


def fused_sigmoid_topk_renormalize(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    *,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton sigmoid + bias top-k + renormalization on CUDA, with exact eager fallback."""
    if not _can_use_triton_router(logits, bias, top_k):
        return eager_sigmoid_topk_renormalize(logits, bias, top_k, routed_scaling_factor, eps=eps)
    if not (torch.is_grad_enabled() and logits.requires_grad):
        with torch.autocast(device_type=logits.device.type, enabled=False):
            weights, indices, _ = _launch_fwd(
                logits,
                bias,
                top_k,
                routed_scaling_factor,
                eps,
                save_wsum=False,
            )
        return weights, indices
    return _FusedSigmoidTopKRenormFn.apply(logits, bias, top_k, float(routed_scaling_factor), float(eps))
