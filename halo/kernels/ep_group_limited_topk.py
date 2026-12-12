"""Fused Triton kernel for DeepSeek-V3 / EP sigmoid group-limited top-k routing (forward + backward),
default-on via ``HALO_FUSED_EP_GROUP_LIMITED_TOPK`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

import math
from functools import lru_cache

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


def fused_ep_group_limited_topk_enabled() -> bool:
    """Return whether the fused Triton EP group-limited top-k router kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_EP_GROUP_LIMITED_TOPK", True)


def _next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def _br_for(block_e: int) -> int:
    return 8 if block_e <= 256 else (4 if block_e <= 1024 else 2)


@lru_cache(maxsize=64)
def _get_fwd_cfg(
    num_experts: int,
    top_k: int,
    n_group: int,
    topk_group: int,
) -> tuple[int, int, int, int, int, int]:
    block_e = _next_pow2(num_experts)
    block_k = _next_pow2(top_k)
    block_r = _br_for(block_e)
    ng = n_group if n_group > 1 else 1
    epg = max(num_experts // ng, 1)
    tg = topk_group if ng > 1 else 1
    return (block_e, block_k, block_r, epg, ng, tg)


def eager_ep_group_limited_topk(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 1.0,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference eager sigmoid group-limited top-k matching ``EPGroupLimitedMoELayerBase``."""
    num_experts = router_logits.shape[-1]
    lead = router_logits.shape[:-1]
    x2 = router_logits if router_logits.dim() == 2 else router_logits.reshape(-1, num_experts)
    scores = x2.sigmoid()
    if bias is None:
        scores_for_select = scores
    elif bias.dim() <= 1:
        scores_for_select = scores + bias
    else:
        scores_for_select = scores + torch.broadcast_to(bias, router_logits.shape).reshape(-1, num_experts)

    if n_group > 1:
        experts_per_group = num_experts // n_group
        group_scores = scores_for_select.view(-1, n_group, experts_per_group).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(-1, n_group, experts_per_group).reshape(-1, num_experts)
        scores_for_select = scores_for_select.masked_fill(~score_mask.bool(), float("-inf"))

    topk_indices = torch.topk(scores_for_select, k=top_k, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_indices)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + eps)
    topk_weights = topk_weights * routed_scaling_factor
    if router_logits.dim() == 2:
        return topk_indices, topk_weights
    return topk_indices.reshape(*lead, top_k), topk_weights.reshape(*lead, top_k)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton_ep_group_limited_topk(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    eps: float,
) -> bool:
    if not _HAS_TRITON or not fused_ep_group_limited_topk_enabled() or torch.compiler.is_compiling():
        return False
    if (
        not _is_plain_cuda_tensor(router_logits)
        or router_logits.dtype not in _TRITON_DTYPES
        or router_logits.dim() < 2
    ):
        return False
    if bias is not None and (
        not _is_plain_cuda_tensor(bias) or bias.device != router_logits.device or bias.dtype not in _TRITON_DTYPES
    ):
        return False
    num_experts = router_logits.shape[-1]
    if not (1 <= num_experts <= _MAX_EXPERTS and 1 <= top_k <= num_experts):
        return False
    if n_group < 1:
        return False
    if n_group > 1:
        if num_experts % n_group != 0:
            return False
        epg = num_experts // n_group
        if epg < 2 or not (1 <= topk_group <= n_group) or top_k > topk_group * epg:
            return False
    return math.isfinite(routed_scaling_factor) and math.isfinite(eps) and eps >= 0.0


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N"])
    def _gl_topk_fwd_kernel(
        x_ptr,
        b_ptr,
        idx_ptr,
        w_ptr,
        N,
        E,
        stride_xr,
        stride_xe,
        stride_br,
        stride_be,
        scale,
        eps,
        K: tl.constexpr,
        EPG: tl.constexpr,
        N_GROUP: tl.constexpr,
        TOPK_GROUP: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NORM: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BIAS_1D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = tl.arange(0, BLOCK_E)
        kcols = tl.arange(0, BLOCK_K)
        rvalid = rows < N
        cvalid = cols < E
        neg_inf = -float("inf")

        rows64 = rows.to(tl.int64)
        cols64 = cols.to(tl.int64)
        offs = rows64[:, None] * stride_xr + cols64[None, :] * stride_xe
        lmask = rvalid[:, None] & cvalid[None, :]
        x = tl.load(x_ptr + offs, mask=lmask, other=0.0).to(tl.float32)
        s = tl.sigmoid(x)

        if HAS_BIAS:
            if BIAS_1D:
                b = tl.load(b_ptr + cols64 * stride_be, mask=cvalid, other=0.0).to(tl.float32)
                sfs = s + b[None, :]
            else:
                b = tl.load(
                    b_ptr + rows64[:, None] * stride_br + cols64[None, :] * stride_be,
                    mask=lmask,
                    other=0.0,
                ).to(tl.float32)
                sfs = s + b
        else:
            sfs = s

        # Map NaN -> +inf so NaNs win top-k deterministically like torch.topk without poisoning max.
        sfs = tl.where(sfs != sfs, float("inf"), sfs)
        sfs = tl.where(cvalid[None, :], sfs, neg_inf)

        masked = sfs
        if N_GROUP > 1:
            colgs = tl.full([BLOCK_R, BLOCK_E], neg_inf, tl.float32)
            for g in range(N_GROUP):
                in_g = (cols >= g * EPG) & (cols < (g + 1) * EPG)
                xg = tl.where(in_g[None, :], sfs, neg_inf)
                m1, i1 = tl.max(xg, axis=1, return_indices=True)
                xg2 = tl.where(cols[None, :] == i1[:, None], neg_inf, xg)
                m2 = tl.max(xg2, axis=1)
                gsum = m1 + m2
                colgs = tl.where(in_g[None, :], gsum[:, None], colgs)

            sel = tl.zeros([BLOCK_R, BLOCK_E], tl.int32)
            colgrp = cols // EPG
            for _ in range(TOPK_GROUP):
                cand = tl.where(sel > 0, neg_inf, colgs)
                _mg, ig = tl.max(cand, axis=1, return_indices=True)
                gi = ig // EPG
                pick = (colgrp[None, :] == gi[:, None]) & cvalid[None, :]
                sel = tl.where(pick, 1, sel)
            masked = tl.where(sel > 0, sfs, neg_inf)

        # Register-resident top-k + weight accumulation (avoids a second HBM/L1 gather and sigmoid).
        idx_t = tl.zeros([BLOCK_R, BLOCK_K], tl.int32)
        w_t = tl.zeros([BLOCK_R, BLOCK_K], tl.float32)
        wsum = tl.zeros([BLOCK_R], tl.float32)
        for k in range(K):
            _mk, ik = tl.max(masked, axis=1, return_indices=True)
            hit = cols[None, :] == ik[:, None]
            w = tl.sum(tl.where(hit, s, 0.0), axis=1)
            masked = tl.where(hit, neg_inf, masked)
            ksel = kcols[None, :] == k
            idx_t = tl.where(ksel, ik[:, None], idx_t)
            w_t = tl.where(ksel, w[:, None], w_t)
            wsum += w

        if NORM:
            w_t = w_t / (wsum[:, None] + eps)
        w_t = w_t * scale

        o_off = rows64[:, None] * K + kcols.to(tl.int64)[None, :]
        omask = rvalid[:, None] & (kcols[None, :] < K)
        tl.store(idx_ptr + o_off, idx_t.to(tl.int64), mask=omask)
        tl.store(w_ptr + o_off, w_t.to(w_ptr.dtype.element_ty), mask=omask)

    @triton.jit(do_not_specialize=["N"])
    def _gl_topk_bwd_kernel(
        x_ptr,
        idx_ptr,
        gw_ptr,
        gx_ptr,
        N,
        E,
        K,
        stride_xr,
        stride_xe,
        scale,
        eps,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NORM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        kcols = tl.arange(0, BLOCK_K)
        rows64 = rows.to(tl.int64)
        mask = (rows < N)[:, None] & (kcols < K)[None, :]
        o_off = rows64[:, None] * K + kcols.to(tl.int64)[None, :]

        idx = tl.load(idx_ptr + o_off, mask=mask, other=0)
        g = tl.load(gw_ptr + o_off, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(
            x_ptr + rows64[:, None] * stride_xr + idx * stride_xe,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        s = tl.where(mask, tl.sigmoid(x), 0.0)
        g = tl.where(mask, g, 0.0)

        if NORM:
            denom = tl.sum(s, axis=1) + eps
            gs = tl.sum(g * s, axis=1)
            ds = scale * (g / denom[:, None] - (gs / (denom * denom))[:, None])
        else:
            ds = scale * g
        dx = ds * s * (1.0 - s)
        tl.store(
            gx_ptr + rows64[:, None] * E + idx,
            dx.to(gx_ptr.dtype.element_ty),
            mask=mask,
        )


def _launch_triton_fwd(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_experts = router_logits.shape[-1]
    two_d = router_logits.dim() == 2
    x2 = router_logits if two_d else router_logits.reshape(-1, num_experts)
    n_rows = x2.shape[0]

    idx = torch.empty((n_rows, top_k), dtype=torch.int64, device=x2.device)
    w = torch.empty((n_rows, top_k), dtype=x2.dtype, device=x2.device)

    if n_rows > 0 and top_k > 0 and num_experts > 0:
        if bias is None:
            b, sbr, sbe, has_bias, bias_1d = x2, 0, 0, False, True
        elif bias.dim() == 1 and bias.shape[0] == num_experts:
            b, sbr, sbe, has_bias, bias_1d = bias, 0, bias.stride(0), True, True
        elif bias.dim() <= 1:
            b = bias.expand(num_experts)
            sbr, sbe, has_bias, bias_1d = 0, b.stride(0), True, True
        else:
            b = torch.broadcast_to(bias, router_logits.shape).reshape(n_rows, num_experts)
            sbr, sbe, has_bias, bias_1d = b.stride(0), b.stride(1), True, False

        block_e, block_k, block_r, epg, ng, tg = _get_fwd_cfg(num_experts, top_k, n_group, topk_group)
        grid = ((n_rows + block_r - 1) // block_r,)
        _gl_topk_fwd_kernel[grid](
            x2,
            b,
            idx,
            w,
            n_rows,
            num_experts,
            x2.stride(0),
            x2.stride(1),
            sbr,
            sbe,
            float(routed_scaling_factor),
            float(eps),
            K=top_k,
            EPG=epg,
            N_GROUP=ng,
            TOPK_GROUP=tg,
            BLOCK_R=block_r,
            BLOCK_E=block_e,
            BLOCK_K=block_k,
            NORM=bool(norm_topk_prob),
            HAS_BIAS=has_bias,
            BIAS_1D=bias_1d,
            num_warps=4,
        )

    if two_d:
        return idx, w
    lead = router_logits.shape[:-1]
    return idx.reshape(*lead, top_k), w.reshape(*lead, top_k)


def _launch_triton_bwd(
    router_logits: torch.Tensor,
    idx: torch.Tensor,
    grad_w: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    eps: float,
) -> torch.Tensor:
    num_experts = router_logits.shape[-1]
    x2 = router_logits if router_logits.dim() == 2 else router_logits.reshape(-1, num_experts)
    n_rows = x2.shape[0]
    gx = torch.zeros((n_rows, num_experts), dtype=router_logits.dtype, device=router_logits.device)
    if n_rows > 0 and top_k > 0:
        idx2 = idx.reshape(n_rows, top_k).contiguous()
        gw2 = grad_w.reshape(n_rows, top_k).contiguous()
        block_k = _next_pow2(top_k)
        block_r = max(1, min(32, 1024 // block_k))
        grid = ((n_rows + block_r - 1) // block_r,)
        _gl_topk_bwd_kernel[grid](
            x2,
            idx2,
            gw2,
            gx,
            n_rows,
            num_experts,
            top_k,
            x2.stride(0),
            x2.stride(1),
            float(routed_scaling_factor),
            float(eps),
            BLOCK_R=block_r,
            BLOCK_K=block_k,
            NORM=bool(norm_topk_prob),
            num_warps=4,
        )
    return gx.reshape(router_logits.shape)


class _FusedEPGroupLimitedTopKFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=router_logits.device.type, enabled=False):
            idx, w = _launch_triton_fwd(
                router_logits,
                bias,
                top_k,
                n_group,
                topk_group,
                routed_scaling_factor,
                norm_topk_prob,
                eps,
            )
        ctx.mark_non_differentiable(idx)
        ctx.set_materialize_grads(False)
        ctx.cfg = (top_k, float(routed_scaling_factor), bool(norm_topk_prob), float(eps))
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(router_logits, idx)
        return idx, w

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_idx: torch.Tensor | None, grad_w: torch.Tensor | None):
        if grad_w is None or not ctx.needs_input_grad[0]:
            return (None,) * 8
        router_logits, idx = ctx.saved_tensors
        top_k, scale, norm, eps = ctx.cfg
        with torch.autocast(device_type=router_logits.device.type, enabled=False):
            gx = _launch_triton_bwd(router_logits, idx, grad_w, top_k, scale, norm, eps)
        return (gx, None, None, None, None, None, None, None)


def _run_triton_ep_group_limited_topk(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    if router_logits.requires_grad and torch.is_grad_enabled():
        return _FusedEPGroupLimitedTopKFn.apply(
            router_logits,
            bias,
            int(top_k),
            int(n_group),
            int(topk_group),
            float(routed_scaling_factor),
            bool(norm_topk_prob),
            float(eps),
        )
    with torch.autocast(device_type=router_logits.device.type, enabled=False):
        return _launch_triton_fwd(
            router_logits,
            bias,
            int(top_k),
            int(n_group),
            int(topk_group),
            float(routed_scaling_factor),
            bool(norm_topk_prob),
            float(eps),
        )


def fused_ep_group_limited_topk(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 1.0,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton sigmoid group-limited top-k routing on CUDA when enabled, else exact eager."""
    if not _can_use_triton_ep_group_limited_topk(
        router_logits,
        bias,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
    ):
        return eager_ep_group_limited_topk(
            router_logits,
            bias,
            top_k=top_k,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling_factor=routed_scaling_factor,
            norm_topk_prob=norm_topk_prob,
            eps=eps,
        )
    return _run_triton_ep_group_limited_topk(
        router_logits,
        bias,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=routed_scaling_factor,
        norm_topk_prob=norm_topk_prob,
        eps=eps,
    )
