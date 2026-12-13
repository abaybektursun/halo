"""Fused zero-spill Triton EP softmax-then-top-k router kernel (forward + backward),
default-on via ``HALO_FUSED_EP_SOFTMAX_TOPK_ROUTER`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

import math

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
    "can_use_triton_ep_softmax_topk_router",
    "eager_ep_softmax_topk_router",
    "fused_ep_softmax_topk_router",
    "fused_ep_softmax_topk_router_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_MAX_EXPERTS = 256
_MAX_TOP_K = 32


def fused_ep_softmax_topk_router_enabled() -> bool:
    """Return whether the fused Triton EP softmax top-k router kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_EP_SOFTMAX_TOPK_ROUTER", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def eager_ep_softmax_topk_router(
    router_logits: torch.Tensor,
    balancing_bias: torch.Tensor | None = None,
    *,
    top_k: int = 8,
    norm_topk_prob: bool = True,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact eager reference for softmax-then-top-k (+ optional renormalization) EP routing."""
    probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
    sel_scores = probs.detach() if balancing_bias is None else probs.detach() + balancing_bias.to(torch.float32)
    _, topk_indices = torch.topk(sel_scores, k=top_k, dim=-1)
    topk_weights = probs.gather(-1, topk_indices)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + eps)
    return topk_weights.to(router_logits.dtype), topk_indices


def can_use_triton_ep_softmax_topk_router(
    router_logits: torch.Tensor,
    balancing_bias: torch.Tensor | None = None,
    *,
    top_k: int = 8,
    eps: float = 0.0,
) -> bool:
    """Return True when the fused Triton EP softmax top-k router kernel can handle the given tensors."""
    if not (
        _HAS_TRITON
        and fused_ep_softmax_topk_router_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(router_logits)
        and router_logits.dtype in _TRITON_DTYPES
        and router_logits.dim() >= 2
        and router_logits.numel() > 0
    ):
        return False
    num_experts = int(router_logits.shape[-1])
    if not (1 <= num_experts <= _MAX_EXPERTS and 1 <= top_k <= min(num_experts, _MAX_TOP_K)):
        return False
    if balancing_bias is not None and not (
        _is_plain_cuda_tensor(balancing_bias)
        and balancing_bias.device == router_logits.device
        and balancing_bias.dtype in _TRITON_DTYPES
        and balancing_bias.ndim == 1
        and balancing_bias.shape == (num_experts,)
    ):
        return False
    return math.isfinite(eps) and eps >= 0.0


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "E", "top_k", "eps"])
    def _ep_softmax_topk_fwd_kernel(
        logits_ptr,
        bias_ptr,
        out_weights_ptr,
        out_indices_ptr,
        lse_ptr,
        logits_stride_m,
        out_stride_m,
        M,
        E,
        top_k,
        eps,
        HAS_BIAS: tl.constexpr,
        NORM_TOPK: tl.constexpr,
        BLOCK_E: tl.constexpr,
        TOP_K: tl.constexpr,
    ):
        m_i64 = tl.program_id(0).to(tl.int64)
        e_offs = tl.arange(0, BLOCK_E)
        e_mask = e_offs < E

        row_base = m_i64 * logits_stride_m
        x = tl.load(logits_ptr + row_base + e_offs.to(tl.int64), mask=e_mask, other=-float("inf")).to(tl.float32)

        m_val = tl.max(x, axis=0)
        ex = tl.where(e_mask, tl.exp(x - m_val), 0.0)
        l_val = tl.sum(ex, axis=0)
        lse = m_val + tl.log(l_val)
        probs = ex / l_val

        tl.store(lse_ptr + m_i64, lse)

        if HAS_BIAS:
            b = tl.load(bias_ptr + e_offs.to(tl.int64), mask=e_mask, other=0.0).to(tl.float32)
            work = tl.where(e_mask, probs + b, -float("inf"))
        else:
            work = tl.where(e_mask, probs, -float("inf"))
        out_base = m_i64 * out_stride_m

        sum_p = 0.0
        for k in range(TOP_K):
            idx_k = tl.argmax(work, axis=0)
            p_k = tl.sum(tl.where(e_offs == idx_k, probs, 0.0), axis=0)
            work = tl.where(e_offs == idx_k, -float("inf"), work)
            k_i64 = tl.arange(0, 1).to(tl.int64) + k
            tl.store(out_indices_ptr + out_base + k_i64, tl.full([1], value=idx_k, dtype=tl.int64))
            tl.store(out_weights_ptr + out_base + k_i64, tl.full([1], value=p_k, dtype=tl.float32))
            sum_p += p_k

        if NORM_TOPK:
            inv_denom = 1.0 / (sum_p + eps)
            for k in range(TOP_K):
                k_i64 = tl.arange(0, 1).to(tl.int64) + k
                p_k = tl.load(out_weights_ptr + out_base + k_i64)
                w_k = p_k * inv_denom
                tl.store(out_weights_ptr + out_base + k_i64, w_k)

    @triton.jit(do_not_specialize=["M", "E", "top_k", "eps"])
    def _ep_softmax_topk_bwd_kernel(
        dout_ptr,
        logits_ptr,
        lse_ptr,
        topk_indices_ptr,
        dlogits_ptr,
        logits_stride_m,
        dlogits_stride_m,
        dout_stride_m,
        M,
        E,
        top_k,
        eps,
        NORM_TOPK: tl.constexpr,
        BLOCK_E: tl.constexpr,
        TOP_K: tl.constexpr,
    ):
        m_i64 = tl.program_id(0).to(tl.int64)
        e_offs = tl.arange(0, BLOCK_E)
        e_mask = e_offs < E

        row_base = m_i64 * logits_stride_m
        x = tl.load(logits_ptr + row_base + e_offs.to(tl.int64), mask=e_mask, other=-float("inf")).to(tl.float32)
        lse = tl.load(lse_ptr + m_i64).to(tl.float32)
        probs = tl.where(e_mask, tl.exp(x - lse), 0.0)

        idx_base = m_i64 * dout_stride_m

        sum_p = 0.0
        dw_dot_p = 0.0
        for k in range(TOP_K):
            k_i64 = tl.arange(0, 1).to(tl.int64) + k
            idx_k = tl.load(topk_indices_ptr + idx_base + k_i64).to(tl.int32)
            idx_k_scalar = tl.sum(idx_k, axis=0)
            dw_k_vec = tl.load(dout_ptr + idx_base + k_i64).to(tl.float32)
            dw_k = tl.sum(dw_k_vec, axis=0)
            p_k = tl.sum(tl.where(e_offs == idx_k_scalar, probs, 0.0), axis=0)
            sum_p += p_k
            dw_dot_p += dw_k * p_k

        inv_denom = 1.0
        w_dot_dw = 0.0
        if NORM_TOPK:
            denom = sum_p + eps
            inv_denom = 1.0 / denom
            w_dot_dw = dw_dot_p * inv_denom

        dp_vec = tl.zeros([BLOCK_E], dtype=tl.float32)
        dot = 0.0
        for k in range(TOP_K):
            k_i64 = tl.arange(0, 1).to(tl.int64) + k
            idx_k = tl.load(topk_indices_ptr + idx_base + k_i64).to(tl.int32)
            idx_k_scalar = tl.sum(idx_k, axis=0)
            dw_k_vec = tl.load(dout_ptr + idx_base + k_i64).to(tl.float32)
            dw_k = tl.sum(dw_k_vec, axis=0)
            p_k = tl.sum(tl.where(e_offs == idx_k_scalar, probs, 0.0), axis=0)
            dp_k = (dw_k - w_dot_dw) * inv_denom if NORM_TOPK else dw_k
            dp_vec = tl.where(e_offs == idx_k_scalar, dp_vec + dp_k, dp_vec)
            dot += dp_k * p_k

        dx = probs * (dp_vec - dot)
        out_base = m_i64 * dlogits_stride_m
        tl.store(dlogits_ptr + out_base + e_offs.to(tl.int64), dx.to(dlogits_ptr.dtype.element_ty), mask=e_mask)


class _EPSoftmaxTopKRouterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        balancing_bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = router_logits.shape
        E = int(orig_shape[-1])
        logits_2d = router_logits.reshape(-1, E).contiguous()
        M = int(logits_2d.shape[0])
        has_bias = balancing_bias is not None
        bias_1d = balancing_bias.contiguous() if has_bias else logits_2d

        block_e = max(16, _next_pow2(E))
        topk_weights = torch.empty((M, top_k), dtype=torch.float32, device=logits_2d.device)
        topk_indices = torch.empty((M, top_k), dtype=torch.int64, device=logits_2d.device)
        lse = torch.empty((M,), dtype=torch.float32, device=logits_2d.device)

        if M > 0:
            num_warps = 4 if block_e >= 128 else 2
            with torch.autocast(device_type=logits_2d.device.type, enabled=False):
                _ep_softmax_topk_fwd_kernel[(M,)](
                    logits_2d,
                    bias_1d,
                    topk_weights,
                    topk_indices,
                    lse,
                    logits_2d.stride(0),
                    topk_weights.stride(0),
                    M,
                    E,
                    int(top_k),
                    float(eps),
                    HAS_BIAS=has_bias,
                    NORM_TOPK=bool(norm_topk_prob),
                    BLOCK_E=block_e,
                    TOP_K=int(top_k),
                    num_warps=num_warps,
                    num_stages=2,
                )

        ctx.mark_non_differentiable(topk_indices)
        ctx.set_materialize_grads(False)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(logits_2d, lse, topk_indices)
        ctx.orig_shape = tuple(orig_shape)
        ctx.meta = (M, E, int(top_k), bool(norm_topk_prob), float(eps))

        out_weights = topk_weights.to(router_logits.dtype)
        if len(orig_shape) > 2:
            prefix = orig_shape[:-1]
            return out_weights.reshape(*prefix, top_k), topk_indices.reshape(*prefix, top_k)
        return out_weights, topk_indices

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_weights: torch.Tensor | None, _dout_indices: torch.Tensor | None):
        if dout_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None

        logits_2d, lse, topk_indices = ctx.saved_tensors
        M, E, top_k, norm_topk_prob, eps = ctx.meta
        block_e = max(16, _next_pow2(E))

        dout_2d = dout_weights.reshape(M, top_k).contiguous().to(torch.float32)
        dlogits_2d = torch.empty_like(logits_2d)

        if M > 0:
            num_warps = 4 if block_e >= 128 else 2
            with torch.autocast(device_type=logits_2d.device.type, enabled=False):
                _ep_softmax_topk_bwd_kernel[(M,)](
                    dout_2d,
                    logits_2d,
                    lse,
                    topk_indices,
                    dlogits_2d,
                    logits_2d.stride(0),
                    dlogits_2d.stride(0),
                    dout_2d.stride(0),
                    M,
                    E,
                    top_k,
                    eps,
                    NORM_TOPK=norm_topk_prob,
                    BLOCK_E=block_e,
                    TOP_K=top_k,
                    num_warps=num_warps,
                    num_stages=2,
                )

        return dlogits_2d.view(ctx.orig_shape), None, None, None, None


def _run_triton_ep_softmax_topk_router(
    router_logits: torch.Tensor,
    balancing_bias: torch.Tensor | None = None,
    *,
    top_k: int = 8,
    norm_topk_prob: bool = True,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    return _EPSoftmaxTopKRouterFn.apply(
        router_logits,
        balancing_bias,
        int(top_k),
        bool(norm_topk_prob),
        float(eps),
    )


def fused_ep_softmax_topk_router(
    router_logits: torch.Tensor,
    balancing_bias: torch.Tensor | None = None,
    *,
    top_k: int = 8,
    norm_topk_prob: bool = True,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute EP softmax-then-top-k routing via Triton on CUDA when enabled, else eager."""
    if not can_use_triton_ep_softmax_topk_router(
        router_logits,
        balancing_bias,
        top_k=top_k,
        eps=eps,
    ):
        return eager_ep_softmax_topk_router(
            router_logits,
            balancing_bias,
            top_k=top_k,
            norm_topk_prob=norm_topk_prob,
            eps=eps,
        )
    return _run_triton_ep_softmax_topk_router(
        router_logits,
        balancing_bias,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        eps=eps,
    )
