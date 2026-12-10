"""Fused Triton kernel for DeepSeek-V3 / EP sigmoid group-limited top-k routing (forward + backward),
gated behind ``HALO_FUSED_EP_GROUP_LIMITED_TOPK=1``."""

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
    """Return whether the fused Triton EP group-limited top-k router kernel is enabled (opt-in)."""
    return fused_kernel_enabled("HALO_FUSED_EP_GROUP_LIMITED_TOPK", False)


def _next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


@lru_cache(maxsize=64)
def _get_fwd_cfg(
    num_experts: int,
    top_k: int,
    n_group: int,
    topk_group: int,
) -> tuple[int, int, int, int, int, int, int, bool, int]:
    block_e = _next_pow2(num_experts)
    block_k = _next_pow2(top_k)
    block_r = max(1, min(8, 1024 // block_e))
    if n_group > 1:
        epg = max(num_experts // n_group, 1)
        ng, tg, cinit = n_group, topk_group, 0
        block_g = max(2, _next_pow2(n_group))
    else:
        epg, ng, tg, cinit = max(num_experts, 1), 0, 0, 1
        block_g = 2
    return (block_e, block_k, block_r, epg, ng, tg, cinit, block_e == num_experts, block_g)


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
    if not router_logits.is_cuda or router_logits.dtype not in _TRITON_DTYPES or router_logits.dim() < 2:
        return False
    if bias is not None and (
        not bias.is_cuda or bias.device != router_logits.device or bias.dtype not in _TRITON_DTYPES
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
        BLOCK_G: tl.constexpr,
        CHOSEN_INIT: tl.constexpr,
        NORM: tl.constexpr,
        E_FULL: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BIAS_1D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = tl.arange(0, BLOCK_E)
        kcols = tl.arange(0, BLOCK_K)
        gcols = tl.arange(0, BLOCK_G)
        rowv = rows < N
        # Clamp rows so full-power-of-two expert loads stay unmasked and vectorizable; stores remain masked.
        rows_c = tl.minimum(rows, N - 1).to(tl.int64)
        rows64 = rows.to(tl.int64)

        neg_inf = float("-inf")

        x_base = x_ptr + rows_c[:, None] * stride_xr
        x_addr = x_base + cols[None, :] * stride_xe

        if E_FULL:
            x = tl.load(x_addr).to(tl.float32)
            s = tl.sigmoid(x)
            if HAS_BIAS:
                if BIAS_1D:
                    b1 = tl.load(b_ptr + cols * stride_be).to(tl.float32)
                    sel = s + b1[None, :]
                else:
                    b2 = tl.load(b_ptr + rows_c[:, None] * stride_br + cols[None, :] * stride_be).to(tl.float32)
                    sel = s + b2
            else:
                sel = s
            colv = cols < BLOCK_E
        else:
            colv = cols < E
            lmask = tl.broadcast_to(colv[None, :], [BLOCK_R, BLOCK_E])
            x = tl.load(x_addr, mask=lmask, other=0.0).to(tl.float32)
            s = tl.sigmoid(x)
            if HAS_BIAS:
                if BIAS_1D:
                    b1 = tl.load(b_ptr + cols * stride_be, mask=colv, other=0.0).to(tl.float32)
                    sel = s + b1[None, :]
                else:
                    b2 = tl.load(
                        b_ptr + rows_c[:, None] * stride_br + cols[None, :] * stride_be,
                        mask=lmask,
                        other=0.0,
                    ).to(tl.float32)
                    sel = s + b2
            else:
                sel = s
            sel = tl.where(lmask, sel, neg_inf)

        # Map NaN -> +inf so NaNs win top-k deterministically like torch.topk without poisoning argmax.
        sel = tl.where(sel != sel, float("inf"), sel)

        gid = cols // EPG

        # Per-group top-2 sum collected into a compact [BLOCK_R, BLOCK_G] tile.
        gs_tile = tl.full([BLOCK_R, BLOCK_G], neg_inf, tl.float32)
        for g in range(N_GROUP):
            ing = ((gid == g) & colv)[None, :]
            v = tl.where(ing, sel, neg_inf)
            i1 = tl.argmax(v, axis=1, tie_break_left=True).to(tl.int32)
            m1 = tl.max(v, axis=1)
            # If every entry in the group is -inf, tie_break_left picks lane 0 (possibly outside the group);
            # mask the first in-group lane in that degenerate case so m2 stays in-group.
            hit1 = ing & (cols[None, :] == i1[:, None])
            picked_in_g = tl.sum(tl.where(hit1, 1, 0), axis=1) > 0
            first_in_g = tl.min(tl.where(ing, cols[None, :], BLOCK_E), axis=1)
            i1 = tl.where(picked_in_g, i1, first_in_g)
            v2 = tl.where(cols[None, :] == i1[:, None], neg_inf, v)
            m2 = tl.max(v2, axis=1)
            gsum = m1 + m2
            gs_tile = tl.where((gcols == g)[None, :], gsum[:, None], gs_tile)

        # Select topk_group groups via reductions over BLOCK_G lanes only.
        chosen = tl.full([BLOCK_R, BLOCK_E], CHOSEN_INIT, tl.int32)
        g_avail = (gcols < N_GROUP)[None, :] & tl.full([BLOCK_R, BLOCK_G], 1, tl.int1)
        for _ in range(TOPK_GROUP):
            gcand = tl.where(g_avail, gs_tile, neg_inf)
            g_sel = tl.argmax(gcand, axis=1, tie_break_left=True).to(tl.int32)
            g_ok = tl.sum(tl.where(g_avail & (gcols[None, :] == g_sel[:, None]), 1, 0), axis=1) > 0
            g_first = tl.min(tl.where(g_avail, gcols[None, :], BLOCK_G), axis=1)
            g_sel = tl.where(g_ok, g_sel, g_first)
            chosen = tl.where(gid[None, :] == g_sel[:, None], 1, chosen)
            g_avail = g_avail & (gcols[None, :] != g_sel[:, None])

        avail = (chosen > 0) & colv[None, :]

        # Final sorted top-k over chosen groups (one reduction per k, guaranteed distinct indices).
        i_tile = tl.zeros([BLOCK_R, BLOCK_K], tl.int32)
        for k in range(K):
            cand = tl.where(avail, sel, neg_inf)
            idx = tl.argmax(cand, axis=1, tie_break_left=True).to(tl.int32)
            picked_ok = tl.sum(tl.where(avail & (cols[None, :] == idx[:, None]), 1, 0), axis=1) > 0
            first_avail = tl.min(tl.where(avail, cols[None, :], BLOCK_E), axis=1)
            idx = tl.where(picked_ok, idx, first_avail)
            kh = (kcols == k)[None, :]
            i_tile = tl.where(kh, idx[:, None], i_tile)
            avail = avail & (cols[None, :] != idx[:, None])

        # Gather unbiased logits at selected indices (L1-hot) and compute normalized weights.
        kvalid = tl.broadcast_to((kcols < K)[None, :], [BLOCK_R, BLOCK_K])
        xg = tl.load(x_base + i_tile.to(tl.int64) * stride_xe, mask=kvalid, other=0.0).to(tl.float32)
        w_tile = tl.where(kvalid, tl.sigmoid(xg), 0.0)

        if NORM:
            ssum = tl.sum(w_tile, axis=1)
            w_tile = w_tile / (ssum + eps)[:, None]
        w_tile = w_tile * scale

        o_off = rows64[:, None] * K + kcols[None, :]
        omask = rowv[:, None] & kvalid
        tl.store(idx_ptr + o_off, i_tile.to(tl.int64), mask=omask)
        tl.store(w_ptr + o_off, w_tile.to(w_ptr.dtype.element_ty), mask=omask)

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

        block_e, block_k, block_r, epg, ng, tg, cinit, e_full, block_g = _get_fwd_cfg(
            num_experts, top_k, n_group, topk_group
        )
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
            BLOCK_G=block_g,
            CHOSEN_INIT=cinit,
            NORM=bool(norm_topk_prob),
            E_FULL=e_full,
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
