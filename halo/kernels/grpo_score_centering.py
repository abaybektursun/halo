"""Fused Triton kernel for GRPO TIS score centering (forward + analytical backward),
default-on via ``HALO_FUSED_GRPO_SCORE_CENTERING`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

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
_MAX_HEAD_K = 1024


def fused_grpo_score_centering_enabled() -> bool:
    """Return whether the fused Triton GRPO TIS score-centering kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_GRPO_SCORE_CENTERING", True)


@lru_cache(maxsize=64)
def _tiles(head_k: int) -> tuple[int, int]:
    block_k = 1
    while block_k < head_k:
        block_k *= 2
    block_m = max(1, min(32, 1024 // block_k))
    return block_m, block_k


def eager_grpo_score_centering_tis(
    lp_y: torch.Tensor,
    lp_head: torch.Tensor,
    q_y: torch.Tensor,
    q_head: torch.Tensor,
    head_mask: torch.Tensor,
    active: torch.Tensor,
    *,
    tis_clip: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference eager GRPO TIS score centering matching ``halo.trainers.grpo.objective.score_centering``."""
    if not math.isfinite(tis_clip) or tis_clip <= 0:
        raise ValueError(f"The score-centering TIS clip must be positive and finite, got {tis_clip}")
    usable = active & torch.isfinite(q_y)
    slot = head_mask & usable.unsqueeze(-1) & torch.isfinite(lp_head.detach())
    with torch.no_grad():
        p_head = lp_head.detach().masked_fill(~slot, -math.inf).exp()
        q_log = q_head.masked_fill(~slot, -math.inf)
        q_prob = q_log.exp()
        mass_p, mass_q = p_head.sum(-1), q_prob.sum(-1)
        rho = (1 - mass_q).clamp_min(eps) / (1 - mass_p).clamp_min(eps)
        log_ratio_y = torch.where(usable, lp_y.detach() - q_y, 0.0)
        weight = log_ratio_y.exp().clamp_max(tis_clip)
        head_mass = torch.minimum(p_head, tis_clip * q_prob)
        alpha = (tis_clip * rho).clamp_max(1.0)
        residual = head_mass - alpha.unsqueeze(-1) * p_head
    correction = (residual * torch.where(slot, lp_head, 0.0)).sum(-1)
    centered = torch.where(usable, weight * lp_y - correction, lp_y)
    return centered, correction.detach(), mass_p, mass_q, rho, weight


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton_grpo_score_centering(
    lp_y: torch.Tensor,
    lp_head: torch.Tensor,
    q_y: torch.Tensor,
    q_head: torch.Tensor,
    head_mask: torch.Tensor,
    active: torch.Tensor,
    *,
    tis_clip: float,
    eps: float,
) -> bool:
    if not _HAS_TRITON or not fused_grpo_score_centering_enabled() or torch.compiler.is_compiling():
        return False
    if not (
        _is_plain_cuda_tensor(lp_y)
        and _is_plain_cuda_tensor(lp_head)
        and _is_plain_cuda_tensor(q_y)
        and _is_plain_cuda_tensor(q_head)
        and _is_plain_cuda_tensor(head_mask)
        and _is_plain_cuda_tensor(active)
    ):
        return False
    dev = lp_y.device
    if not (
        lp_head.device == dev
        and q_y.device == dev
        and q_head.device == dev
        and head_mask.device == dev
        and active.device == dev
    ):
        return False
    if lp_y.dtype not in _TRITON_DTYPES:
        return False
    if lp_head.dtype != lp_y.dtype or q_y.dtype != lp_y.dtype or q_head.dtype != lp_y.dtype:
        return False
    if head_mask.dtype != torch.bool or active.dtype != torch.bool:
        return False
    if lp_head.dim() != lp_y.dim() + 1:
        return False
    head_k = lp_head.shape[-1]
    if not (1 <= head_k <= _MAX_HEAD_K):
        return False
    return math.isfinite(tis_clip) and tis_clip > 0.0 and math.isfinite(eps) and eps > 0.0


if _HAS_TRITON:

    @triton.jit
    def _tis_core(lpy, qy, act, lph, qh, hm, clip, eps):
        usable = act & (tl.abs(qy) < float("inf"))
        slot = hm & usable[:, None] & (tl.abs(lph) < float("inf"))
        lpz = tl.where(slot, lph, 0.0)
        p = tl.where(slot, tl.exp(lph), 0.0)
        q = tl.where(slot, tl.exp(qh), 0.0)
        mass_p = tl.sum(p, axis=1)
        mass_q = tl.sum(q, axis=1)
        num = 1.0 - mass_q
        den = 1.0 - mass_p
        num = tl.where(num < eps, eps, num)
        den = tl.where(den < eps, eps, den)
        rho = num / den
        alpha = clip * rho
        alpha = tl.where(alpha > 1.0, 1.0, alpha)
        cq = clip * q
        hmass = tl.where((cq < p) | (cq != cq), cq, p)
        res = hmass - alpha[:, None] * p
        corr = tl.sum(res * lpz, axis=1)
        e = tl.exp(tl.where(usable, lpy - qy, 0.0))
        w = tl.where(e > clip, clip, e)
        cen = tl.where(usable, w * lpy - corr, lpy)
        gsc = tl.where(usable, w, 1.0)
        return cen, corr, mass_p, mass_q, rho, w, res, gsc

    @triton.jit(do_not_specialize=["N"])
    def _tis_fast_kernel(
        lpy_ptr,
        lph_ptr,
        qy_ptr,
        qh_ptr,
        hm_ptr,
        act_ptr,
        out_ptr,
        res_ptr,
        gs_ptr,
        N,
        clip,
        eps,
        SAVE: tl.constexpr,
        MASKED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        cols = tl.arange(0, BLOCK_K)
        off = rows[:, None] * BLOCK_K + cols[None, :]
        if MASKED:
            rmask = rows < N
            m2 = rmask[:, None] & (cols[None, :] < BLOCK_K)
            lpy = tl.load(lpy_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
            qy = tl.load(qy_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
            act = tl.load(act_ptr + rows, mask=rmask, other=0) != 0
            lph = tl.load(lph_ptr + off, mask=m2, other=0.0).to(tl.float32)
            qh = tl.load(qh_ptr + off, mask=m2, other=0.0).to(tl.float32)
            hm = tl.load(hm_ptr + off, mask=m2, other=0) != 0
        else:
            lpy = tl.load(lpy_ptr + rows).to(tl.float32)
            qy = tl.load(qy_ptr + rows).to(tl.float32)
            act = tl.load(act_ptr + rows) != 0
            lph = tl.load(lph_ptr + off).to(tl.float32)
            qh = tl.load(qh_ptr + off).to(tl.float32)
            hm = tl.load(hm_ptr + off) != 0

        cen, corr, mass_p, mass_q, rho, w, res, gsc = _tis_core(lpy, qy, act, lph, qh, hm, clip, eps)
        oty = out_ptr.dtype.element_ty
        n64 = tl.full([], N, tl.int64)
        if MASKED:
            tl.store(out_ptr + rows, cen.to(oty), mask=rmask)
            tl.store(out_ptr + n64 + rows, corr.to(oty), mask=rmask)
            tl.store(out_ptr + 2 * n64 + rows, mass_p.to(oty), mask=rmask)
            tl.store(out_ptr + 3 * n64 + rows, mass_q.to(oty), mask=rmask)
            tl.store(out_ptr + 4 * n64 + rows, rho.to(oty), mask=rmask)
            tl.store(out_ptr + 5 * n64 + rows, w.to(oty), mask=rmask)
            if SAVE:
                tl.store(res_ptr + off, res, mask=m2)
                tl.store(gs_ptr + rows, gsc, mask=rmask)
        else:
            tl.store(out_ptr + rows, cen.to(oty))
            tl.store(out_ptr + n64 + rows, corr.to(oty))
            tl.store(out_ptr + 2 * n64 + rows, mass_p.to(oty))
            tl.store(out_ptr + 3 * n64 + rows, mass_q.to(oty))
            tl.store(out_ptr + 4 * n64 + rows, rho.to(oty))
            tl.store(out_ptr + 5 * n64 + rows, w.to(oty))
            if SAVE:
                tl.store(res_ptr + off, res)
                tl.store(gs_ptr + rows, gsc)

    @triton.jit(do_not_specialize=["N", "K"])
    def _tis_gen_kernel(
        lpy_ptr,
        lph_ptr,
        qy_ptr,
        qh_ptr,
        hm_ptr,
        act_ptr,
        out_ptr,
        res_ptr,
        gs_ptr,
        N,
        K,
        s_lpy,
        s_lph_m,
        s_lph_k,
        s_qy,
        s_qh_m,
        s_qh_k,
        s_hm_m,
        s_hm_k,
        s_act,
        clip,
        eps,
        SAVE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        cols = tl.arange(0, BLOCK_K)
        rmask = rows < N
        m2 = rmask[:, None] & (cols[None, :] < K)
        lpy = tl.load(lpy_ptr + rows * s_lpy, mask=rmask, other=0.0).to(tl.float32)
        qy = tl.load(qy_ptr + rows * s_qy, mask=rmask, other=0.0).to(tl.float32)
        act = tl.load(act_ptr + rows * s_act, mask=rmask, other=0) != 0
        lph = tl.load(lph_ptr + rows[:, None] * s_lph_m + cols[None, :] * s_lph_k, mask=m2, other=0.0).to(tl.float32)
        qh = tl.load(qh_ptr + rows[:, None] * s_qh_m + cols[None, :] * s_qh_k, mask=m2, other=0.0).to(tl.float32)
        hm = tl.load(hm_ptr + rows[:, None] * s_hm_m + cols[None, :] * s_hm_k, mask=m2, other=0) != 0

        cen, corr, mass_p, mass_q, rho, w, res, gsc = _tis_core(lpy, qy, act, lph, qh, hm, clip, eps)
        oty = out_ptr.dtype.element_ty
        n64 = tl.full([], N, tl.int64)
        tl.store(out_ptr + rows, cen.to(oty), mask=rmask)
        tl.store(out_ptr + n64 + rows, corr.to(oty), mask=rmask)
        tl.store(out_ptr + 2 * n64 + rows, mass_p.to(oty), mask=rmask)
        tl.store(out_ptr + 3 * n64 + rows, mass_q.to(oty), mask=rmask)
        tl.store(out_ptr + 4 * n64 + rows, rho.to(oty), mask=rmask)
        tl.store(out_ptr + 5 * n64 + rows, w.to(oty), mask=rmask)
        if SAVE:
            tl.store(res_ptr + rows[:, None] * K + cols[None, :], res, mask=m2)
            tl.store(gs_ptr + rows, gsc, mask=rmask)

    @triton.jit(do_not_specialize=["N", "K"])
    def _tis_bwd_kernel(
        g_ptr,
        gs_ptr,
        res_ptr,
        gy_ptr,
        gh_ptr,
        N,
        K,
        WRITE_Y: tl.constexpr,
        WRITE_H: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        cols = tl.arange(0, BLOCK_K)
        rmask = rows < N
        m2 = rmask[:, None] & (cols[None, :] < K)
        g = tl.load(g_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
        if WRITE_Y:
            gs = tl.load(gs_ptr + rows, mask=rmask, other=0.0)
            tl.store(gy_ptr + rows, (g * gs).to(gy_ptr.dtype.element_ty), mask=rmask)
        if WRITE_H:
            off = rows[:, None] * K + cols[None, :]
            res = tl.load(res_ptr + off, mask=m2, other=0.0)
            tl.store(gh_ptr + off, (-g[:, None] * res).to(gh_ptr.dtype.element_ty), mask=m2)


def _launch_triton_fwd(
    lp_y: torch.Tensor,
    lp_head: torch.Tensor,
    q_y: torch.Tensor,
    q_head: torch.Tensor,
    head_mask: torch.Tensor,
    active: torch.Tensor,
    tis_clip: float,
    eps: float,
    save: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    head_k = lp_head.shape[-1]
    n_rows = lp_y.numel()
    dev = lp_y.device
    out_dtype = torch.promote_types(
        torch.promote_types(lp_y.dtype, lp_head.dtype),
        torch.promote_types(q_y.dtype, q_head.dtype),
    )
    out = torch.empty((6,) + tuple(lp_y.shape), device=dev, dtype=out_dtype)
    if save:
        res = torch.empty((n_rows, head_k), device=dev, dtype=torch.float32)
        gs = torch.empty(n_rows, device=dev, dtype=torch.float32)
    else:
        res = out
        gs = out

    if n_rows > 0:
        block_m, block_k = _tiles(head_k)
        fast = (
            block_k == head_k
            and lp_head.is_contiguous()
            and q_head.is_contiguous()
            and head_mask.is_contiguous()
            and lp_y.is_contiguous()
            and q_y.is_contiguous()
            and active.is_contiguous()
            and q_y.numel() == n_rows
            and active.numel() == n_rows
            and lp_head.numel() == n_rows * head_k
            and q_head.numel() == n_rows * head_k
            and head_mask.numel() == n_rows * head_k
        )
        grid = ((n_rows + block_m - 1) // block_m,)
        if fast:
            _tis_fast_kernel[grid](
                lp_y,
                lp_head,
                q_y,
                q_head,
                head_mask.view(torch.uint8),
                active.view(torch.uint8),
                out,
                res,
                gs,
                n_rows,
                float(tis_clip),
                float(eps),
                SAVE=save,
                MASKED=(n_rows % block_m != 0),
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                num_warps=4,
            )
        else:
            shp = lp_y.shape
            hshp = tuple(shp) + (head_k,)
            lpy = lp_y.reshape(n_rows)
            qy = q_y.expand(shp).reshape(n_rows)
            act = active.expand(shp).reshape(n_rows).view(torch.uint8)
            lph = lp_head.expand(hshp).reshape(n_rows, head_k)
            qh = q_head.expand(hshp).reshape(n_rows, head_k)
            hm = head_mask.expand(hshp).reshape(n_rows, head_k).view(torch.uint8)
            _tis_gen_kernel[grid](
                lpy,
                lph,
                qy,
                qh,
                hm,
                act,
                out,
                res,
                gs,
                n_rows,
                head_k,
                lpy.stride(0),
                lph.stride(0),
                lph.stride(1),
                qy.stride(0),
                qh.stride(0),
                qh.stride(1),
                hm.stride(0),
                hm.stride(1),
                act.stride(0),
                float(tis_clip),
                float(eps),
                SAVE=save,
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                num_warps=4,
            )

    cen, corr, mass_p, mass_q, rho, weight = out.unbind(0)
    return cen, corr, mass_p, mass_q, rho, weight, res, gs


class _FusedTISScoreCenterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        lp_y: torch.Tensor,
        lp_head: torch.Tensor,
        q_y: torch.Tensor,
        q_head: torch.Tensor,
        head_mask: torch.Tensor,
        active: torch.Tensor,
        tis_clip: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        need_save = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        with torch.autocast(device_type=lp_y.device.type, enabled=False):
            cen, corr, mass_p, mass_q, rho, weight, res, gs = _launch_triton_fwd(
                lp_y, lp_head, q_y, q_head, head_mask, active, tis_clip, eps, save=need_save
            )
        ctx.mark_non_differentiable(corr, mass_p, mass_q, rho, weight)
        ctx.set_materialize_grads(False)
        ctx.y_shape = lp_y.shape
        ctx.y_dtype = lp_y.dtype
        ctx.h_shape = lp_head.shape
        ctx.h_dtype = lp_head.dtype
        if need_save:
            ctx.save_for_backward(res, gs)
        return cen, corr, mass_p, mass_q, rho, weight

    @staticmethod
    @once_differentiable
    def backward(ctx, g_cen, g_cor, g_mp, g_mq, g_rho, g_w):
        need_y = bool(ctx.needs_input_grad[0])
        need_h = bool(ctx.needs_input_grad[1])
        if g_cen is None or not (need_y or need_h):
            return (None,) * 8
        res, gs = ctx.saved_tensors
        n_rows, head_k = res.shape
        g = g_cen.reshape(-1).contiguous()
        gy = torch.empty(n_rows, device=g.device, dtype=ctx.y_dtype) if need_y else g
        gh = torch.empty((n_rows, head_k), device=g.device, dtype=ctx.h_dtype) if need_h else res
        if n_rows > 0:
            block_m, block_k = _tiles(head_k)
            with torch.autocast(device_type=g.device.type, enabled=False):
                _tis_bwd_kernel[((n_rows + block_m - 1) // block_m,)](
                    g,
                    gs,
                    res,
                    gy,
                    gh,
                    n_rows,
                    head_k,
                    WRITE_Y=need_y,
                    WRITE_H=need_h,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    num_warps=4,
                )
        out_gy = gy.reshape(ctx.y_shape) if need_y else None
        out_gh = None
        if need_h:
            out_gh = gh.reshape(tuple(ctx.y_shape) + (head_k,))
            if out_gh.shape != ctx.h_shape:
                out_gh = out_gh.sum_to_size(ctx.h_shape)
        return (out_gy, out_gh, None, None, None, None, None, None)


def _run_triton_grpo_score_centering_tis(
    lp_y: torch.Tensor,
    lp_head: torch.Tensor,
    q_y: torch.Tensor,
    q_head: torch.Tensor,
    head_mask: torch.Tensor,
    active: torch.Tensor,
    *,
    tis_clip: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    if not math.isfinite(tis_clip) or tis_clip <= 0:
        raise ValueError(f"The score-centering TIS clip must be positive and finite, got {tis_clip}")
    if (lp_y.requires_grad or lp_head.requires_grad) and torch.is_grad_enabled():
        return _FusedTISScoreCenterFn.apply(lp_y, lp_head, q_y, q_head, head_mask, active, float(tis_clip), float(eps))
    with torch.autocast(device_type=lp_y.device.type, enabled=False):
        cen, corr, mass_p, mass_q, rho, weight, _, _ = _launch_triton_fwd(
            lp_y, lp_head, q_y, q_head, head_mask, active, float(tis_clip), float(eps), save=False
        )
    return cen, corr, mass_p, mass_q, rho, weight


def fused_grpo_score_centering_tis(
    lp_y: torch.Tensor,
    lp_head: torch.Tensor,
    q_y: torch.Tensor,
    q_head: torch.Tensor,
    head_mask: torch.Tensor,
    active: torch.Tensor,
    *,
    tis_clip: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton GRPO TIS score centering on CUDA when enabled, else exact eager."""
    if not math.isfinite(tis_clip) or tis_clip <= 0:
        raise ValueError(f"The score-centering TIS clip must be positive and finite, got {tis_clip}")
    if not _can_use_triton_grpo_score_centering(
        lp_y, lp_head, q_y, q_head, head_mask, active, tis_clip=tis_clip, eps=eps
    ):
        return eager_grpo_score_centering_tis(
            lp_y, lp_head, q_y, q_head, head_mask, active, tis_clip=tis_clip, eps=eps
        )
    return _run_triton_grpo_score_centering_tis(
        lp_y, lp_head, q_y, q_head, head_mask, active, tis_clip=tis_clip, eps=eps
    )
