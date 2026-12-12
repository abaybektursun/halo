"""Fused Triton kernel for Cohere2 MoE top-k-then-sigmoid routing (forward + analytical backward),
default-on via ``HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

import math

import torch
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

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_MAX_EXPERTS = 512


def fused_cohere2_topk_sigmoid_router_enabled() -> bool:
    """Return whether the fused Triton Cohere2 top-k sigmoid router kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER", True)


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


def _block_r(block_e: int) -> int:
    return max(1, min(16, 512 // block_e))


def eager_cohere2_topk_sigmoid_router(
    router_logits: torch.Tensor,
    balancing_bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool = False,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference eager top-k-then-sigmoid router matching ``EPCohere2MoELayer`` (sigmoid mode)."""
    sel = router_logits.detach() if balancing_bias is None else (router_logits.detach() + balancing_bias)
    indices = torch.topk(sel, top_k, dim=-1).indices
    weights = torch.sigmoid(router_logits.gather(-1, indices))
    if norm_topk_prob:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
    return indices, weights


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton_cohere2_router(
    router_logits: torch.Tensor,
    balancing_bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool = True,
    eps: float = 0.0,
) -> bool:
    if not _HAS_TRITON or not fused_cohere2_topk_sigmoid_router_enabled() or torch.compiler.is_compiling():
        return False
    if (
        not _is_plain_cuda_tensor(router_logits)
        or router_logits.dtype not in _TRITON_DTYPES
        or router_logits.dim() < 2
    ):
        return False
    # Perf guard: fused dispatch stays active only for norm_topk_prob=True with fp32 or
    # non-grad inference so low-precision backward and norm_topk_prob=False fall back to eager.
    if not norm_topk_prob or (router_logits.dtype != torch.float32 and router_logits.requires_grad):
        return False
    if balancing_bias is not None and (
        not _is_plain_cuda_tensor(balancing_bias)
        or balancing_bias.device != router_logits.device
        or balancing_bias.dtype not in _TRITON_DTYPES
    ):
        return False
    num_experts = router_logits.shape[-1]
    return 1 <= num_experts <= _MAX_EXPERTS and 1 <= top_k <= num_experts and math.isfinite(eps) and eps >= 0.0


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["R"])
    def _topk_sigmoid_fwd_kernel(
        x_ptr,
        b_ptr,
        idx_ptr,
        w_ptr,
        R,
        E,
        stride_xr,
        stride_xe,
        stride_br,
        stride_be,
        eps,
        K: tl.constexpr,
        KP: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_E: tl.constexpr,
        NORM: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rows < R
        cols = tl.arange(0, BLOCK_E)
        cmask = cols < E
        mask = rmask[:, None] & cmask[None, :]
        rows64 = rows.to(tl.int64)

        x = tl.load(
            x_ptr + rows64[:, None] * stride_xr + cols[None, :] * stride_xe,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        if HAS_BIAS:
            b = tl.load(
                b_ptr + rows64[:, None] * stride_br + cols[None, :] * stride_be,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            s = x + b
        else:
            s = x

        # NaN ranks highest (torch.topk semantics); avail mask guards all--inf rows against duplicate picks.
        sel = tl.where(s != s, float("inf"), s)
        avail = mask

        kc = tl.arange(0, KP)
        idx_t = tl.zeros([BLOCK_R, KP], dtype=tl.int32)
        w_t = tl.zeros([BLOCK_R, KP], dtype=tl.float32)

        for k in range(K):
            cand = tl.where(avail, sel, -float("inf"))
            am = tl.argmax(cand, axis=1, tie_break_left=True).to(tl.int32)
            picked_ok = tl.sum(tl.where(avail & (cols[None, :] == am[:, None]), 1, 0), axis=1) > 0
            first_avail = tl.min(tl.where(avail, cols[None, :], BLOCK_E), axis=1)
            am = tl.where(picked_ok, am, first_avail)
            hit = cols[None, :] == am[:, None]
            x_sel = tl.sum(tl.where(hit, x, 0.0), axis=1)
            avail = avail & (~hit)
            wk = tl.sigmoid(x_sel)
            put = kc[None, :] == k
            idx_t = tl.where(put, am[:, None], idx_t)
            w_t = tl.where(put, wk[:, None], w_t)

        if NORM:
            w_valid = tl.where((kc < K)[None, :], w_t, 0.0)
            denom = tl.sum(w_valid, axis=1) + eps
            w_t = w_t / denom[:, None]

        omask = rmask[:, None] & (kc < K)[None, :]
        out_off = rows64[:, None] * K + kc[None, :]
        tl.store(idx_ptr + out_off, idx_t.to(tl.int64), mask=omask)
        tl.store(w_ptr + out_off, w_t.to(w_ptr.dtype.element_ty), mask=omask)

    @triton.jit(do_not_specialize=["R"])
    def _topk_sigmoid_bwd_kernel(
        x_ptr,
        idx_ptr,
        g_ptr,
        out_ptr,
        R,
        E,
        stride_xr,
        stride_xe,
        eps,
        K: tl.constexpr,
        KP: tl.constexpr,
        BLOCK_R: tl.constexpr,
        NORM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rows < R
        kc = tl.arange(0, KP)
        omask = rmask[:, None] & (kc < K)[None, :]
        rows64 = rows.to(tl.int64)
        off = rows64[:, None] * K + kc[None, :]

        idx = tl.load(idx_ptr + off, mask=omask, other=0)
        g = tl.load(g_ptr + off, mask=omask, other=0.0).to(tl.float32)
        x = tl.load(
            x_ptr + rows64[:, None] * stride_xr + idx * stride_xe,
            mask=omask,
            other=0.0,
        ).to(tl.float32)

        w = tl.sigmoid(x)
        dw = w * (1.0 - w)
        g = tl.where(omask, g, 0.0)
        if NORM:
            wm = tl.where(omask, w, 0.0)
            denom = tl.sum(wm, axis=1) + eps
            gw_sum = tl.sum(g * wm, axis=1)
            gw = g / denom[:, None] - (gw_sum / (denom * denom))[:, None]
        else:
            gw = g
        gx = gw * dw
        tl.store(
            out_ptr + rows64[:, None] * E + idx,
            gx.to(out_ptr.dtype.element_ty),
            mask=omask,
        )


def _launch_triton_fwd(
    router_logits: torch.Tensor,
    balancing_bias: torch.Tensor | None,
    top_k: int,
    norm_topk_prob: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_experts = router_logits.shape[-1]
    lead = router_logits.shape[:-1]
    x2 = router_logits.reshape(-1, num_experts)
    n_rows = x2.shape[0]

    idx = torch.empty((n_rows, top_k), dtype=torch.int64, device=router_logits.device)
    w = torch.empty((n_rows, top_k), dtype=router_logits.dtype, device=router_logits.device)
    if n_rows > 0:
        if balancing_bias is None:
            b2, sbr, sbe, has_bias = x2, 0, 0, False
        elif (
            balancing_bias.dim() >= 1
            and balancing_bias.numel() == num_experts
            and balancing_bias.shape[-1] == num_experts
        ):
            b2 = balancing_bias.reshape(num_experts)
            sbr, sbe, has_bias = 0, b2.stride(0), True
        else:
            b2 = torch.broadcast_to(balancing_bias, router_logits.shape).reshape(-1, num_experts)
            sbr, sbe, has_bias = b2.stride(0), b2.stride(1), True

        block_e = _next_pow2(num_experts)
        block_r = _block_r(block_e)
        kp = _next_pow2(top_k)
        grid = (triton.cdiv(n_rows, block_r),)
        _topk_sigmoid_fwd_kernel[grid](
            x2,
            b2,
            idx,
            w,
            n_rows,
            num_experts,
            x2.stride(0),
            x2.stride(1),
            sbr,
            sbe,
            float(eps),
            K=top_k,
            KP=kp,
            BLOCK_R=block_r,
            BLOCK_E=block_e,
            NORM=bool(norm_topk_prob),
            HAS_BIAS=has_bias,
            num_warps=4,
        )
    return idx.reshape(*lead, top_k), w.reshape(*lead, top_k)


def _launch_triton_bwd(
    router_logits: torch.Tensor,
    idx: torch.Tensor,
    grad_w: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
    eps: float,
) -> torch.Tensor:
    num_experts = router_logits.shape[-1]
    x2 = router_logits.reshape(-1, num_experts)
    n_rows = x2.shape[0]
    out = torch.zeros((n_rows, num_experts), dtype=router_logits.dtype, device=router_logits.device)
    if n_rows > 0:
        g2 = grad_w.reshape(-1, top_k).contiguous()
        i2 = idx.reshape(-1, top_k).contiguous()
        kp = _next_pow2(top_k)
        block_r = max(1, min(64, 512 // kp))
        grid = (triton.cdiv(n_rows, block_r),)
        _topk_sigmoid_bwd_kernel[grid](
            x2,
            i2,
            g2,
            out,
            n_rows,
            num_experts,
            x2.stride(0),
            x2.stride(1),
            float(eps),
            K=top_k,
            KP=kp,
            BLOCK_R=block_r,
            NORM=bool(norm_topk_prob),
            num_warps=4,
        )
    return out.reshape(router_logits.shape)


class _FusedCohere2TopKSigmoidFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        balancing_bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=router_logits.device.type, enabled=False):
            idx, w = _launch_triton_fwd(router_logits, balancing_bias, top_k, norm_topk_prob, eps)
        ctx.mark_non_differentiable(idx)
        ctx.set_materialize_grads(False)
        ctx.cfg = (top_k, bool(norm_topk_prob), float(eps))
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(router_logits, idx)
        return idx, w

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_idx: torch.Tensor | None, grad_w: torch.Tensor | None):
        if grad_w is None or not ctx.needs_input_grad[0]:
            return (None,) * 5
        router_logits, idx = ctx.saved_tensors
        top_k, norm, eps = ctx.cfg
        with torch.autocast(device_type=router_logits.device.type, enabled=False):
            gx = _launch_triton_bwd(router_logits, idx, grad_w, top_k, norm, eps)
        return gx, None, None, None, None


def _run_triton_cohere2_topk_sigmoid_router(
    router_logits: torch.Tensor,
    balancing_bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool = False,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    if router_logits.requires_grad and torch.is_grad_enabled():
        return _FusedCohere2TopKSigmoidFn.apply(
            router_logits, balancing_bias, int(top_k), bool(norm_topk_prob), float(eps)
        )
    with torch.autocast(device_type=router_logits.device.type, enabled=False):
        return _launch_triton_fwd(router_logits, balancing_bias, int(top_k), bool(norm_topk_prob), float(eps))


def fused_cohere2_topk_sigmoid_router(
    router_logits: torch.Tensor,
    balancing_bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool = False,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton Cohere2 top-k-then-sigmoid router on CUDA when enabled, else exact eager."""
    if not _can_use_triton_cohere2_router(
        router_logits, balancing_bias, top_k=top_k, norm_topk_prob=norm_topk_prob, eps=eps
    ):
        return eager_cohere2_topk_sigmoid_router(
            router_logits, balancing_bias, top_k=top_k, norm_topk_prob=norm_topk_prob, eps=eps
        )
    return _run_triton_cohere2_topk_sigmoid_router(
        router_logits, balancing_bias, top_k=top_k, norm_topk_prob=norm_topk_prob, eps=eps
    )
