"""Fused Triton Sigmoid-TopK-Renormalize router tail for Inkling 2 (forward + exact analytical backward).

Keeps the router projection ``F.linear`` in exact IEEE fp32 (zero routing-index drift) while fusing the 7-kernel
post-GEMM tail (sigmoid, bias add, top-k, gather, sum, divide, scale) into one register-resident Triton kernel."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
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

_MAX_EXPERTS = 256
_BIAS_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_topk_router_enabled() -> bool:
    """``HALO_FUSED_TOPK_ROUTER=0`` (or ``HALO_FUSED_ALL_PROMOTED=0``) forces the eager post-GEMM router tail."""
    return fused_kernel_enabled("HALO_FUSED_TOPK_ROUTER", True)


def fused_elastic_gglr_router_enabled() -> bool:
    """Opt-in switch for :class:`FusedElasticGGLRTopKRouter` in Inkling-2 eval/inference routing
    (set ``HALO_FUSED_ELASTIC_GGLR_ROUTER=1`` or ``HALO_FUSED_ALL_PROMOTED=1`` to enable)."""
    return fused_kernel_enabled("HALO_FUSED_ELASTIC_GGLR_ROUTER", False)


def _router_block_config(num_rows: int, num_experts: int) -> tuple[int, int, int]:
    if num_rows <= 8:
        block_m = 1
    elif num_rows <= 8192:
        block_m = 16
    else:
        block_m = 32
    block_n = max(16, 1 << (num_experts - 1).bit_length())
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


# =============================================================================
# Wave 5.1c: Fused Triton ElasticGGLRTopKRouter (Fwd + Analytical Bwd + custom_op)
# =============================================================================

_TOPK_WEIGHT_NORM_EPS = 1e-20


def eager_elastic_gglr_topk_renormalize(
    logits: torch.Tensor,
    inv_x_norm: torch.Tensor,
    ema_mean: torch.Tensor,
    ema_inv_std: torch.Tensor,
    sel_bias: torch.Tensor,
    gain_scale: torch.Tensor,
    gain_bias: torch.Tensor,
    base_n_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    *,
    eps: float = _TOPK_WEIGHT_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact eager reference for ElasticGGLR top-k routing + decoupled cosine gain renormalization."""
    num_experts = logits.shape[1]
    base_e = min(int(base_n_experts), num_experts)
    if base_e == num_experts:
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + sel_bias[:base_e], top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
        return weights * routed_scaling_factor, indices

    base_logits = logits[:, :base_e]
    bank_logits = logits[:, base_e:]

    base_scores = torch.sigmoid(base_logits)
    base_sel = base_scores + sel_bias[:base_e].unsqueeze(0)

    z_norm = (bank_logits - ema_mean[base_e:].unsqueeze(0)) * ema_inv_std[base_e:].unsqueeze(0)
    bank_sel = torch.sigmoid(z_norm) + sel_bias[base_e:].unsqueeze(0)

    all_sel = torch.cat([base_sel, bank_sel], dim=-1)
    indices = torch.topk(all_sel, top_k, dim=-1, sorted=False).indices

    bank_gain_logits = bank_logits * inv_x_norm.unsqueeze(-1) * gain_scale[base_e:].unsqueeze(0) + gain_bias[
        base_e:
    ].unsqueeze(0)
    bank_gains = torch.sigmoid(bank_gain_logits)
    all_gains = torch.cat([base_scores, bank_gains], dim=-1)

    weights = all_gains.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
    return weights * routed_scaling_factor, indices


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["M", "H"])
    def _inv_l2_norm_fwd_kernel(
        x_ptr,
        out_ptr,
        M,
        H,
        stride_xm,
        stride_xh,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            return
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        base = x_ptr + row * stride_xm
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            v = tl.load(base + offs.to(tl.int64) * stride_xh, mask=mask, other=0.0).to(tl.float32)
            acc += v * v
        sum_sq = tl.sum(acc, axis=0)
        norm = tl.sqrt(sum_sq)
        inv = 1.0 / tl.maximum(norm, eps)
        tl.store(out_ptr + row, inv)

    @triton.jit(do_not_specialize=["M", "E", "E_BASE", "H"])
    def _fused_elastic_gglr_topk_renorm_fwd_kernel(
        logits_ptr,
        x_ptr,
        inv_x_norm_ptr,
        ema_mean_ptr,
        ema_inv_std_ptr,
        sel_bias_ptr,
        gain_scale_ptr,
        gain_bias_ptr,
        wout_ptr,
        iout_ptr,
        wsum_ptr,
        M,
        E,
        E_BASE,
        H,
        stride_lm,
        stride_le,
        stride_xm,
        stride_xh,
        stride_ix,
        stride_em,
        stride_es,
        stride_sb,
        stride_gs,
        stride_gb,
        scale,
        eps,
        norm_eps,
        TOPK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SAVE_WSUM: tl.constexpr,
        HAS_BANKS: tl.constexpr,
        FUSE_INV_X_NORM: tl.constexpr,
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
        sel_bias = tl.load(sel_bias_ptr + cols64 * stride_sb, mask=col_mask, other=0.0).to(tl.float32)

        base_scores = tl.sigmoid(logits)
        if HAS_BANKS:
            is_bank = cols >= E_BASE
            if FUSE_INV_X_NORM:
                # BLOCK_M == 1 fast decode path: compute 1 / max(||x[row]||_2, norm_eps) in-register (0 extra launch!)
                row_i64 = pid.to(tl.int64)
                acc_sq = tl.zeros((1024,), dtype=tl.float32)
                x_base = x_ptr + row_i64 * stride_xm
                if pid < M:
                    for h0 in range(0, H, 1024):
                        h_offs = h0 + tl.arange(0, 1024)
                        v = tl.load(
                            x_base + h_offs.to(tl.int64) * stride_xh,
                            mask=h_offs < H,
                            other=0.0,
                        ).to(tl.float32)
                        acc_sq += v * v
                inv_scalar = 1.0 / tl.maximum(tl.sqrt(tl.sum(acc_sq, axis=0)), norm_eps)
                inv_x = tl.full((BLOCK_M,), inv_scalar, dtype=tl.float32)
            else:
                inv_x = tl.load(inv_x_norm_ptr + rows64 * stride_ix, mask=row_mask, other=0.0).to(tl.float32)
            ema_m = tl.load(ema_mean_ptr + cols64 * stride_em, mask=col_mask, other=0.0).to(tl.float32)
            ema_is = tl.load(ema_inv_std_ptr + cols64 * stride_es, mask=col_mask, other=1.0).to(tl.float32)
            g_scale = tl.load(gain_scale_ptr + cols64 * stride_gs, mask=col_mask, other=0.0).to(tl.float32)
            g_bias = tl.load(gain_bias_ptr + cols64 * stride_gb, mask=col_mask, other=0.0).to(tl.float32)

            z_norm = (logits - ema_m[None, :]) * ema_is[None, :]
            bank_sel_scores = tl.sigmoid(z_norm)
            sel_scores = tl.where(is_bank[None, :], bank_sel_scores, base_scores)
            sel = sel_scores + sel_bias[None, :]

            bank_g_logit = logits * inv_x[:, None] * g_scale[None, :] + g_bias[None, :]
            bank_gains = tl.sigmoid(bank_g_logit)
            gains = tl.where(is_bank[None, :], bank_gains, base_scores)
        else:
            sel = base_scores + sel_bias[None, :]
            gains = base_scores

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
                picked_ok = tl.sum(tl.where(avail & (cols[None, :] == idx[:, None]), 1, 0), axis=1) > 0
                first_avail = tl.min(tl.where(avail, cols[None, :], BLOCK_N), axis=1)
                idx = tl.where(picked_ok, idx, first_avail)
                pick_mask = cols[None, :] == idx[:, None]
                g_j = tl.sum(tl.where(pick_mask, gains, 0.0), axis=1)
                wsum += g_j
                j_mask = k_offs[None, :] == j
                w_buf = tl.where(j_mask, g_j[:, None], w_buf)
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
                g_j = tl.sum(tl.where(pick_mask, gains, 0.0), axis=1)
                wsum += g_j
                tl.store(iout_ptr + rows64 * TOPK + j, idx.to(tl.int64), mask=row_mask)
                tl.store(wout_ptr + rows64 * TOPK + j, g_j, mask=row_mask)
                avail = avail & (~pick_mask)

            denom = wsum + eps
            inv = scale / denom
            if SAVE_WSUM:
                tl.store(wsum_ptr + rows64, denom, mask=row_mask)
            for j in range(0, TOPK):
                g_j = tl.load(wout_ptr + rows64 * TOPK + j, mask=row_mask, other=0.0).to(tl.float32)
                tl.store(wout_ptr + rows64 * TOPK + j, g_j * inv, mask=row_mask)

    @triton.jit(do_not_specialize=["M", "E", "E_BASE"])
    def _fused_elastic_gglr_topk_renorm_bwd_kernel(
        logits_ptr,
        inv_x_norm_ptr,
        gain_scale_ptr,
        gain_bias_ptr,
        weights_ptr,
        indices_ptr,
        wsum_ptr,
        grad_weights_ptr,
        grad_logits_ptr,
        grad_inv_x_norm_ptr,
        grad_gain_scale_ptr,
        grad_gain_bias_ptr,
        M,
        E,
        E_BASE,
        stride_lm,
        stride_le,
        stride_ix,
        stride_gs,
        stride_gb,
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
        HAS_BANKS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rows64 = rows.to(tl.int64)
        row_mask = rows < M

        cols = tl.arange(0, BLOCK_N)
        cols64 = cols.to(tl.int64)
        col_mask = cols < E

        wsum = tl.load(wsum_ptr + rows64, mask=row_mask, other=1.0).to(tl.float32)
        if HAS_BANKS:
            inv_x = tl.load(inv_x_norm_ptr + rows64 * stride_ix, mask=row_mask, other=0.0).to(tl.float32)

        dot_gy = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for m in range(0, TOPK):
            g_m = tl.load(grad_weights_ptr + rows64 * stride_gm + m * stride_gk, mask=row_mask, other=0.0).to(
                tl.float32
            )
            y_m = tl.load(weights_ptr + rows64 * stride_ym + m * stride_yk, mask=row_mask, other=0.0).to(tl.float32)
            dot_gy += g_m * y_m

        gl = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        if HAS_BANKS:
            g_ix = tl.zeros((BLOCK_M,), dtype=tl.float32)
            g_gs = tl.zeros((BLOCK_N,), dtype=tl.float32)
            g_gb = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for j in range(0, TOPK):
            idx_j = tl.load(indices_ptr + rows64 * stride_im + j * stride_ik, mask=row_mask, other=0)
            idx_j64 = idx_j.to(tl.int64)
            gw_j = tl.load(grad_weights_ptr + rows64 * stride_gm + j * stride_gk, mask=row_mask, other=0.0).to(
                tl.float32
            )
            l_j = tl.load(logits_ptr + rows64 * stride_lm + idx_j64 * stride_le, mask=row_mask, other=0.0).to(
                tl.float32
            )
            if HAS_BANKS:
                is_b = idx_j >= E_BASE
                gs_j = tl.load(gain_scale_ptr + idx_j64 * stride_gs, mask=row_mask & is_b, other=0.0).to(tl.float32)
                gb_j = tl.load(gain_bias_ptr + idx_j64 * stride_gb, mask=row_mask & is_b, other=0.0).to(tl.float32)
                u_j = tl.where(is_b, l_j * inv_x * gs_j + gb_j, l_j)
                sig_j = tl.sigmoid(u_j)
                dg_j = (scale * gw_j - dot_gy) / wsum
                du_j = tl.where(row_mask, dg_j * sig_j * (1.0 - sig_j), 0.0)
                dl_j = tl.where(is_b, du_j * inv_x * gs_j, du_j)
                pick_mask = cols[None, :] == idx_j.to(tl.int32)[:, None]
                gl = tl.where(pick_mask, dl_j[:, None], gl)
                g_ix += tl.where(is_b, du_j * l_j * gs_j, 0.0)
                bank_pick = pick_mask & is_b[:, None]
                g_gs += tl.sum(tl.where(bank_pick, (du_j * l_j * inv_x)[:, None], 0.0), axis=0)
                g_gb += tl.sum(tl.where(bank_pick, du_j[:, None], 0.0), axis=0)
            else:
                sig_j = tl.sigmoid(l_j)
                dg_j = (scale * gw_j - dot_gy) / wsum
                dl_j = tl.where(row_mask, dg_j * sig_j * (1.0 - sig_j), 0.0)
                gl = tl.where(cols[None, :] == idx_j.to(tl.int32)[:, None], dl_j[:, None], gl)

        gl_ptrs = grad_logits_ptr + rows64[:, None] * stride_glm + cols64[None, :] * stride_gle
        tl.store(gl_ptrs, gl, mask=row_mask[:, None] & col_mask[None, :])
        if HAS_BANKS:
            tl.store(grad_inv_x_norm_ptr + rows64, g_ix, mask=row_mask)
            # Deterministic partial store per CTA (zero atomic non-determinism, <2e-6 fp32 precision!)
            pid64 = pid.to(tl.int64)
            tl.store(grad_gain_scale_ptr + pid64 * E + cols64, g_gs, mask=col_mask)
            tl.store(grad_gain_bias_ptr + pid64 * E + cols64, g_gb, mask=col_mask)


# =============================================================================
# @torch.library.custom_op Registrations (0 torch.compile Graph Breaks!)
# =============================================================================


def _launch_inv_l2_norm_direct(x: torch.Tensor, eps: float) -> torch.Tensor:
    num_rows, hidden_dim = x.shape
    if num_rows == 0:
        return x.new_empty((0,), dtype=torch.float32)
    if _TRITON_AVAILABLE and _is_plain_cuda_tensor(x) and x.dtype == torch.float32:
        out = torch.empty((num_rows,), device=x.device, dtype=torch.float32)
        block_h = 1024 if hidden_dim >= 1024 else max(64, 1 << (hidden_dim - 1).bit_length())
        num_warps = 4 if block_h <= 1024 else 8
        _inv_l2_norm_fwd_kernel[(num_rows,)](
            x,
            out,
            num_rows,
            hidden_dim,
            x.stride(0),
            x.stride(1),
            float(eps),
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return out
    return torch.linalg.vector_norm(x.float(), dim=-1).clamp_min(float(eps)).reciprocal()


def _launch_elastic_gglr_fwd_direct(
    logits: torch.Tensor,
    inv_x_norm: torch.Tensor | None,
    ema_mean: torch.Tensor,
    ema_inv_std: torch.Tensor,
    sel_bias: torch.Tensor,
    gain_scale: torch.Tensor,
    gain_bias: torch.Tensor,
    base_n_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    eps: float,
    *,
    save_wsum: bool,
    flat_x: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_rows, num_experts = logits.shape
    if num_rows == 0:
        return (
            logits.new_empty((0, top_k), dtype=torch.float32),
            logits.new_empty((0, top_k), dtype=torch.int64),
            logits.new_empty((0,), dtype=torch.float32),
        )
    if (
        _TRITON_AVAILABLE
        and _is_plain_cuda_tensor(logits)
        and (inv_x_norm is None or _is_plain_cuda_tensor(inv_x_norm))
        and (flat_x is None or _is_plain_cuda_tensor(flat_x))
        and _is_plain_cuda_tensor(ema_mean)
        and _is_plain_cuda_tensor(ema_inv_std)
        and _is_plain_cuda_tensor(sel_bias)
        and _is_plain_cuda_tensor(gain_scale)
        and _is_plain_cuda_tensor(gain_bias)
        and logits.dtype == torch.float32
        and 1 <= num_experts <= _MAX_EXPERTS
        and 1 <= top_k <= num_experts
    ):
        weights = torch.empty((num_rows, top_k), device=logits.device, dtype=torch.float32)
        indices = torch.empty((num_rows, top_k), device=logits.device, dtype=torch.int64)
        wsum = torch.empty((num_rows if save_wsum else 0,), device=logits.device, dtype=torch.float32)
        wsum_arg = wsum if save_wsum else weights
        block_m, block_n, num_warps = _router_block_config(num_rows, num_experts)
        grid = (triton.cdiv(num_rows, block_m),)
        has_banks = num_experts > int(base_n_experts)
        fuse_inv_x = bool(has_banks and block_m == 1 and flat_x is not None and inv_x_norm is None)
        if has_banks and not fuse_inv_x and inv_x_norm is None:
            assert flat_x is not None
            inv_x_norm = _launch_inv_l2_norm_direct(flat_x, norm_eps)
        x_arg = flat_x if flat_x is not None else logits
        ix_arg = inv_x_norm if inv_x_norm is not None else sel_bias
        h_dim = int(x_arg.shape[1]) if x_arg.ndim == 2 else 1
        _fused_elastic_gglr_topk_renorm_fwd_kernel[grid](
            logits,
            x_arg,
            ix_arg,
            ema_mean,
            ema_inv_std,
            sel_bias,
            gain_scale,
            gain_bias,
            weights,
            indices,
            wsum_arg,
            num_rows,
            num_experts,
            int(base_n_experts),
            h_dim,
            logits.stride(0),
            logits.stride(1),
            x_arg.stride(0),
            x_arg.stride(1) if x_arg.ndim == 2 else 1,
            ix_arg.stride(0),
            ema_mean.stride(0),
            ema_inv_std.stride(0),
            sel_bias.stride(0),
            gain_scale.stride(0),
            gain_bias.stride(0),
            float(routed_scaling_factor),
            float(eps),
            float(norm_eps),
            TOPK=int(top_k),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SAVE_WSUM=bool(save_wsum),
            HAS_BANKS=has_banks,
            FUSE_INV_X_NORM=fuse_inv_x,
            num_warps=num_warps,
        )
        return weights, indices, wsum

    # Exact eager fallback (CPU or E > 256)
    base_e = min(int(base_n_experts), num_experts)
    if base_e == num_experts:
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + sel_bias[:base_e], top_k, dim=-1, sorted=False).indices
        sel_g = scores.gather(1, indices)
    else:
        if inv_x_norm is None:
            assert flat_x is not None
            inv_x_norm = torch.linalg.vector_norm(flat_x.float(), dim=-1).clamp_min(float(norm_eps)).reciprocal()
        base_scores = torch.sigmoid(logits[:, :base_e])
        z_norm = (logits[:, base_e:] - ema_mean[base_e:].unsqueeze(0)) * ema_inv_std[base_e:].unsqueeze(0)
        all_sel = torch.cat(
            [base_scores + sel_bias[:base_e].unsqueeze(0), torch.sigmoid(z_norm) + sel_bias[base_e:].unsqueeze(0)],
            dim=-1,
        )
        indices = torch.topk(all_sel, top_k, dim=-1, sorted=False).indices
        bank_gains = torch.sigmoid(
            logits[:, base_e:] * inv_x_norm.unsqueeze(-1) * gain_scale[base_e:].unsqueeze(0)
            + gain_bias[base_e:].unsqueeze(0)
        )
        all_gains = torch.cat([base_scores, bank_gains], dim=-1)
        sel_g = all_gains.gather(1, indices)
    denom = sel_g.sum(dim=-1) + float(eps)
    weights = (sel_g / denom.unsqueeze(-1)) * float(routed_scaling_factor)
    wsum_out = denom if save_wsum else logits.new_empty((0,), dtype=torch.float32)
    return weights, indices, wsum_out


@torch.library.custom_op("halo_w51c::inv_l2_norm", mutates_args=())
def _inv_l2_norm_op(x: torch.Tensor, eps: float) -> torch.Tensor:
    return _launch_inv_l2_norm_direct(x, eps)


@_inv_l2_norm_op.register_fake
def _inv_l2_norm_fake(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x.new_empty((x.shape[0],), dtype=torch.float32)


def _inv_l2_norm_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    x, eps = inputs
    ctx.save_for_backward(x, output)
    ctx.eps = float(eps)


def _inv_l2_norm_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None]:
    x, inv_norm = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return None, None
    # inv_norm = 1 / max(||x||, eps) -> d(inv_norm)/dx = -(inv_norm^3) * x when ||x|| > eps else 0
    inv_eps = 1.0 / ctx.eps
    active = (inv_norm < inv_eps).to(dtype=torch.float32)
    scale = -grad_out.float() * active * (inv_norm * inv_norm * inv_norm)
    return (x.float() * scale.unsqueeze(-1)).to(x.dtype), None


_inv_l2_norm_op.register_autograd(_inv_l2_norm_bwd, setup_context=_inv_l2_norm_setup_context)


def fused_inv_l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Single-kernel fp32 ``1 / max(||x||_2, eps)``, ``torch.compile`` & autograd compatible."""
    if not torch.compiler.is_compiling() and not (torch.is_grad_enabled() and x.requires_grad):
        return _launch_inv_l2_norm_direct(x, float(eps))
    return _inv_l2_norm_op(x, float(eps))


@torch.library.custom_op("halo_w51c::elastic_gglr_topk_renorm_fwd", mutates_args=())
def _elastic_gglr_topk_renorm_fwd_op(
    logits: torch.Tensor,
    inv_x_norm: torch.Tensor,
    ema_mean: torch.Tensor,
    ema_inv_std: torch.Tensor,
    sel_bias: torch.Tensor,
    gain_scale: torch.Tensor,
    gain_bias: torch.Tensor,
    base_n_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    eps: float,
    save_wsum: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _launch_elastic_gglr_fwd_direct(
        logits,
        inv_x_norm,
        ema_mean,
        ema_inv_std,
        sel_bias,
        gain_scale,
        gain_bias,
        base_n_experts,
        top_k,
        routed_scaling_factor,
        eps,
        save_wsum=save_wsum,
    )


@_elastic_gglr_topk_renorm_fwd_op.register_fake
def _elastic_gglr_topk_renorm_fwd_fake(
    logits: torch.Tensor,
    inv_x_norm: torch.Tensor,
    ema_mean: torch.Tensor,
    ema_inv_std: torch.Tensor,
    sel_bias: torch.Tensor,
    gain_scale: torch.Tensor,
    gain_bias: torch.Tensor,
    base_n_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    eps: float,
    save_wsum: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = logits.shape[0]
    return (
        logits.new_empty((m, top_k), dtype=torch.float32),
        logits.new_empty((m, top_k), dtype=torch.int64),
        logits.new_empty((m if save_wsum else 0,), dtype=torch.float32),
    )


@torch.library.custom_op("halo_w51c::elastic_gglr_topk_renorm_bwd", mutates_args=())
def _elastic_gglr_topk_renorm_bwd_op(
    logits: torch.Tensor,
    inv_x_norm: torch.Tensor,
    gain_scale: torch.Tensor,
    gain_bias: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    wsum: torch.Tensor,
    grad_weights: torch.Tensor,
    base_n_experts: int,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_rows, num_experts = logits.shape
    grad_logits = torch.empty((num_rows, num_experts), device=logits.device, dtype=torch.float32)
    grad_inv_x = torch.zeros((num_rows,), device=logits.device, dtype=torch.float32)
    grad_gain_scale = torch.zeros((num_experts,), device=logits.device, dtype=torch.float32)
    grad_gain_bias = torch.zeros((num_experts,), device=logits.device, dtype=torch.float32)

    if num_rows == 0:
        return grad_logits, grad_inv_x, grad_gain_scale, grad_gain_bias

    has_banks = num_experts > int(base_n_experts)
    if (
        _TRITON_AVAILABLE
        and _is_plain_cuda_tensor(logits)
        and _is_plain_cuda_tensor(inv_x_norm)
        and _is_plain_cuda_tensor(gain_scale)
        and _is_plain_cuda_tensor(gain_bias)
        and _is_plain_cuda_tensor(weights)
        and _is_plain_cuda_tensor(indices)
        and _is_plain_cuda_tensor(wsum)
        and _is_plain_cuda_tensor(grad_weights)
        and logits.dtype == torch.float32
        and 1 <= num_experts <= _MAX_EXPERTS
        and 1 <= top_k <= num_experts
    ):
        block_m, block_n, num_warps = _router_block_config(num_rows, num_experts)
        num_ctas = triton.cdiv(num_rows, block_m)
        grid = (num_ctas,)
        if has_banks:
            part_gs = torch.empty((num_ctas, num_experts), device=logits.device, dtype=torch.float32)
            part_gb = torch.empty((num_ctas, num_experts), device=logits.device, dtype=torch.float32)
        else:
            part_gs = grad_gain_scale
            part_gb = grad_gain_bias
        _fused_elastic_gglr_topk_renorm_bwd_kernel[grid](
            logits,
            inv_x_norm,
            gain_scale,
            gain_bias,
            weights,
            indices,
            wsum,
            grad_weights,
            grad_logits,
            grad_inv_x,
            part_gs,
            part_gb,
            num_rows,
            num_experts,
            int(base_n_experts),
            logits.stride(0),
            logits.stride(1),
            inv_x_norm.stride(0),
            gain_scale.stride(0),
            gain_bias.stride(0),
            weights.stride(0),
            weights.stride(1),
            indices.stride(0),
            indices.stride(1),
            grad_weights.stride(0),
            grad_weights.stride(1),
            grad_logits.stride(0),
            grad_logits.stride(1),
            float(routed_scaling_factor),
            TOPK=int(top_k),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HAS_BANKS=has_banks,
            num_warps=num_warps,
        )
        if has_banks:
            grad_gain_scale = part_gs.sum(dim=0, dtype=torch.float64).to(torch.float32)
            grad_gain_bias = part_gb.sum(dim=0, dtype=torch.float64).to(torch.float32)
            grad_gain_scale[: int(base_n_experts)] = 0.0
            grad_gain_bias[: int(base_n_experts)] = 0.0
        return grad_logits, grad_inv_x, grad_gain_scale, grad_gain_bias

    # Exact analytical CPU fallback
    grad_logits.zero_()
    dot_gy = (grad_weights * weights).sum(dim=-1, keepdim=True)
    sel_l = logits.gather(1, indices)
    is_b = indices >= int(base_n_experts)
    sel_gs = gain_scale[indices]
    sel_gb = gain_bias[indices]
    u = torch.where(is_b, sel_l * inv_x_norm.unsqueeze(-1) * sel_gs + sel_gb, sel_l)
    g = torch.sigmoid(u)
    dg = (float(routed_scaling_factor) * grad_weights - dot_gy) / wsum.unsqueeze(-1)
    du = dg * g * (1.0 - g)
    dl = torch.where(is_b, du * inv_x_norm.unsqueeze(-1) * sel_gs, du)
    grad_logits.scatter_(1, indices, dl)
    if has_banks:
        du_b = torch.where(is_b, du, torch.zeros_like(du))
        grad_inv_x = (du_b * sel_l * sel_gs).sum(dim=-1)
        grad_gain_scale.scatter_add_(0, indices.reshape(-1), (du_b * sel_l * inv_x_norm.unsqueeze(-1)).reshape(-1))
        grad_gain_bias.scatter_add_(0, indices.reshape(-1), du_b.reshape(-1))
    return grad_logits, grad_inv_x, grad_gain_scale, grad_gain_bias


@_elastic_gglr_topk_renorm_bwd_op.register_fake
def _elastic_gglr_topk_renorm_bwd_fake(
    logits: torch.Tensor,
    inv_x_norm: torch.Tensor,
    gain_scale: torch.Tensor,
    gain_bias: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    wsum: torch.Tensor,
    grad_weights: torch.Tensor,
    base_n_experts: int,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(logits),
        torch.empty_like(inv_x_norm),
        torch.empty_like(gain_scale),
        torch.empty_like(gain_bias),
    )


def _elastic_gglr_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    (
        logits,
        inv_x_norm,
        _ema_mean,
        _ema_inv_std,
        _sel_bias,
        gain_scale,
        gain_bias,
        base_n_experts,
        top_k,
        routed_scaling_factor,
        _eps,
        _save_wsum,
    ) = inputs
    weights, indices, wsum = output
    ctx.save_for_backward(logits, inv_x_norm, gain_scale, gain_bias, weights, indices, wsum)
    ctx.base_n_experts = int(base_n_experts)
    ctx.top_k = int(top_k)
    ctx.routed_scaling_factor = float(routed_scaling_factor)


def _elastic_gglr_bwd(
    ctx: Any,
    grad_weights: torch.Tensor | None,
    _grad_indices: torch.Tensor | None,
    _grad_wsum: torch.Tensor | None,
) -> tuple[Any, ...]:
    need_l = ctx.needs_input_grad[0]
    need_ix = ctx.needs_input_grad[1]
    need_gs = ctx.needs_input_grad[5]
    need_gb = ctx.needs_input_grad[6]
    if grad_weights is None or not (need_l or need_ix or need_gs or need_gb):
        return (None,) * 12
    logits, inv_x_norm, gain_scale, gain_bias, weights, indices, wsum = ctx.saved_tensors
    has_banks = logits.shape[1] > ctx.base_n_experts
    if not has_banks and not need_l:
        return (None,) * 12
    gl, gix, ggs, ggb = _elastic_gglr_topk_renorm_bwd_op(
        logits,
        inv_x_norm,
        gain_scale,
        gain_bias,
        weights,
        indices,
        wsum,
        grad_weights.contiguous(),
        ctx.base_n_experts,
        ctx.top_k,
        ctx.routed_scaling_factor,
    )
    return (
        gl if need_l else None,
        (gix if (need_ix and has_banks) else None),
        None,
        None,
        None,
        (ggs if (need_gs and has_banks) else None),
        (ggb if (need_gb and has_banks) else None),
        None,
        None,
        None,
        None,
        None,
    )


_elastic_gglr_topk_renorm_fwd_op.register_autograd(_elastic_gglr_bwd, setup_context=_elastic_gglr_setup_context)


def fused_elastic_gglr_topk_renormalize(
    logits: torch.Tensor,
    inv_x_norm: torch.Tensor | None,
    ema_mean: torch.Tensor,
    ema_inv_std: torch.Tensor,
    sel_bias: torch.Tensor,
    gain_scale: torch.Tensor,
    gain_bias: torch.Tensor,
    base_n_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    *,
    eps: float = _TOPK_WEIGHT_NORM_EPS,
    flat_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton ElasticGGLR top-k + decoupled cosine gain renormalization (0 compile graph breaks).

    In eager inference mode, launches Triton directly (bypassing ``custom_op`` Python dispatch overhead)
    and fuses ``inv_x_norm`` in-register for ``M <= 8`` decode (only 2 GPU kernels total: 1 GEMM + 1 Triton).
    Under ``torch.compile`` or autograd, dispatches cleanly through ``@torch.library.custom_op``.
    """
    need_grad = bool(
        torch.is_grad_enabled()
        and (
            logits.requires_grad
            or (inv_x_norm is not None and inv_x_norm.requires_grad)
            or gain_scale.requires_grad
            or gain_bias.requires_grad
        )
    )
    if not torch.compiler.is_compiling() and not need_grad:
        weights, indices, _ = _launch_elastic_gglr_fwd_direct(
            logits,
            inv_x_norm,
            ema_mean,
            ema_inv_std,
            sel_bias,
            gain_scale,
            gain_bias,
            int(base_n_experts),
            int(top_k),
            float(routed_scaling_factor),
            float(eps),
            save_wsum=False,
            flat_x=flat_x,
        )
        return weights, indices
    if inv_x_norm is None:
        assert flat_x is not None
        inv_x_norm = fused_inv_l2_norm(flat_x, 1e-6)
    weights, indices, _ = _elastic_gglr_topk_renorm_fwd_op(
        logits,
        inv_x_norm,
        ema_mean,
        ema_inv_std,
        sel_bias,
        gain_scale,
        gain_bias,
        int(base_n_experts),
        int(top_k),
        float(routed_scaling_factor),
        float(eps),
        need_grad,
    )
    return weights, indices


# =============================================================================
# Standalone FusedElasticGGLRTopKRouter Module & Runtime Patcher for Iter 4/4c
# =============================================================================


class FusedElasticGGLRTopKRouter(nn.Module):
    """Standalone fused ElasticGGLR router (3-op runtime: 1 GEMM + 1 inv-norm + 1 Triton kernel).

    Pre-stacks ``W_all = cat([base_weight, bank_weights], dim=0)`` and 5 compact ``[E_tot]`` fp32
    vectors ``(ema_mean, ema_inv_std, sel_bias, gain_scale, gain_bias)`` so runtime executes in
    ONLY 3 GPU ops with 0 ``torch.compile`` graph breaks and 0.0 bit drift at ``E_tot == E_base``.
    """

    def __init__(
        self,
        w_all: torch.Tensor,
        ema_mean: torch.Tensor,
        ema_inv_std: torch.Tensor,
        sel_bias: torch.Tensor,
        gain_scale: torch.Tensor,
        gain_bias: torch.Tensor,
        *,
        base_n_experts: int = 128,
        top_k: int = 8,
        routed_scaling_factor: float = 8.0,
        eps: float = _TOPK_WEIGHT_NORM_EPS,
    ) -> None:
        super().__init__()
        self.base_n_experts = int(base_n_experts)
        self.hidden_dim = int(w_all.shape[1])
        self.top_k = int(top_k)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.eps = float(eps)
        self.register_buffer("w_all", w_all.detach().float().contiguous())
        self.register_buffer("ema_mean", ema_mean.detach().float().contiguous())
        self.register_buffer("ema_inv_std", ema_inv_std.detach().float().contiguous())
        self.register_buffer("sel_bias", sel_bias.detach().float().contiguous())
        self.register_buffer("gain_scale", gain_scale.detach().float().contiguous())
        self.register_buffer("gain_bias", gain_bias.detach().float().contiguous())

    @classmethod
    def from_topk_router(
        cls,
        router: nn.Module,
        *,
        eps: float = _TOPK_WEIGHT_NORM_EPS,
    ) -> FusedElasticGGLRTopKRouter:
        """Build a base-only (``E_tot == E_base``) :class:`FusedElasticGGLRTopKRouter` from an Inkling-2 TopKRouter."""
        weight = router.weight.detach().float()
        num_experts = int(weight.shape[0])
        dev = weight.device
        bias = router.e_score_correction_bias.detach().float().to(device=dev)
        zeros = torch.zeros(num_experts, device=dev, dtype=torch.float32)
        ones = torch.ones(num_experts, device=dev, dtype=torch.float32)
        return cls(
            weight,
            zeros,
            ones,
            bias,
            zeros.clone(),
            zeros.clone(),
            base_n_experts=num_experts,
            top_k=int(router.top_k),
            routed_scaling_factor=float(router.routed_scaling_factor),
            eps=eps,
        )

    @classmethod
    def from_elastic_router(
        cls,
        router: Any,
        *,
        eps: float = _TOPK_WEIGHT_NORM_EPS,
    ) -> FusedElasticGGLRTopKRouter:
        """Build a :class:`FusedElasticGGLRTopKRouter` from an ``ElasticGGLRTopKRouter`` instance."""
        packed = build_stacked_elastic_tensors_from_router(router)
        return cls(
            packed["w_all"],
            packed["ema_mean"],
            packed["ema_inv_std"],
            packed["sel_bias"],
            packed["gain_scale"],
            packed["gain_bias"],
            base_n_experts=int(router.base_n_experts),
            top_k=int(router.top_k),
            routed_scaling_factor=float(router.routed_scaling_factor),
            eps=eps,
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_raw = hidden_states.reshape(-1, self.hidden_dim)
        flat_f32 = flat_raw.float()
        logits = F.linear(flat_f32, self.w_all)
        if not torch.compiler.is_compiling() and not torch.is_grad_enabled():
            # Eager inference: direct 2-kernel Triton launch (F.linear + fused norm/topk/renorm, 0 custom_op overhead!)
            weights, indices = fused_elastic_gglr_topk_renormalize(
                logits,
                None,
                self.ema_mean,
                self.ema_inv_std,
                self.sel_bias,
                self.gain_scale,
                self.gain_bias,
                self.base_n_experts,
                self.top_k,
                self.routed_scaling_factor,
                eps=self.eps,
                flat_x=flat_raw if flat_raw.is_contiguous() else flat_f32,
            )
            return logits, weights, indices
        if torch.compiler.is_compiling() and not getattr(self, "use_custom_op_in_compile", False):
            # Inside torch.compile(mode="default"): Inductor lowers the pre-stacked 1-GEMM algebraic tail
            # directly to C++-launched Triton kernels with 0 graph breaks AND 0 Python GIL callback overhead!
            inv_x_norm = torch.linalg.vector_norm(flat_f32, dim=-1).clamp_min(1e-6).reciprocal()
            weights, indices = eager_elastic_gglr_topk_renormalize(
                logits,
                inv_x_norm,
                self.ema_mean,
                self.ema_inv_std,
                self.sel_bias,
                self.gain_scale,
                self.gain_bias,
                self.base_n_experts,
                self.top_k,
                self.routed_scaling_factor,
                eps=self.eps,
            )
            return logits, weights, indices
        inv_x_norm = fused_inv_l2_norm(flat_f32, 1e-6)
        weights, indices = fused_elastic_gglr_topk_renormalize(
            logits,
            inv_x_norm,
            self.ema_mean,
            self.ema_inv_std,
            self.sel_bias,
            self.gain_scale,
            self.gain_bias,
            self.base_n_experts,
            self.top_k,
            self.routed_scaling_factor,
            eps=self.eps,
        )
        return logits, weights, indices


def build_stacked_elastic_tensors_from_router(router: Any) -> dict[str, torch.Tensor]:
    """Pack ``W_all`` and the 5 compact ``[E_tot]`` fp32 vectors from an ``ElasticGGLRTopKRouter``."""
    dev = router.base_weight.device
    e_base = int(router.base_n_experts)
    ws = [router.base_weight.detach().float()]
    ems = [torch.zeros(e_base, device=dev, dtype=torch.float32)]
    eis = [torch.ones(e_base, device=dev, dtype=torch.float32)]
    sbs = [router.base_bias.detach().float()]
    gss = [torch.zeros(e_base, device=dev, dtype=torch.float32)]
    gbs = [torch.zeros(e_base, device=dev, dtype=torch.float32)]

    for b in range(router.num_banks):
        wb = router.bank_weights[b].detach().float()
        ws.append(wb)
        em, ev = router.get_ema_stats(b)
        ems.append(em.detach().float())
        eis.append(torch.rsqrt(ev.detach().float() + float(router.norm_eps)))
        sb = router.bank_sel_biases[b].detach().float()
        if not router.bank_enabled[b]:
            sb = torch.full_like(sb, -1e9)
        sbs.append(sb)
        w_norm = torch.linalg.vector_norm(wb, dim=-1).clamp_min(1e-6)
        gss.append(float(router.gain_temp) / w_norm)
        gbs.append(router.bank_gain_biases[b].detach().float())

    return {
        "w_all": torch.cat(ws, dim=0).contiguous(),
        "ema_mean": torch.cat(ems, dim=0).contiguous(),
        "ema_inv_std": torch.cat(eis, dim=0).contiguous(),
        "sel_bias": torch.cat(sbs, dim=0).contiguous(),
        "gain_scale": torch.cat(gss, dim=0).contiguous(),
        "gain_bias": torch.cat(gbs, dim=0).contiguous(),
    }


def build_elastic_gglr_router_methods(router_cls: type) -> tuple[Any, Any, Any]:
    """Build ``(patched_invalidate, patched_prepare, patched_forward)`` callables for ``ElasticGGLRTopKRouter``."""
    orig_prepare = router_cls.prepare_eval_cache
    orig_invalidate = router_cls.invalidate_eval_cache
    orig_forward = router_cls.forward

    def patched_invalidate(self) -> None:
        orig_invalidate(self)
        self._fused_w_all = None
        self._fused_ema_mean = None
        self._fused_ema_inv_std = None
        self._fused_sel_bias = None
        self._fused_gain_scale = None
        self._fused_gain_bias = None
        self.__dict__["_fused_elastic_router"] = None

    @torch.no_grad()
    def patched_prepare(self) -> None:
        orig_prepare(self)
        if not self._eval_active_banks:
            self._fused_w_all = None
            self.__dict__["_fused_elastic_router"] = None
            return
        fused_router = FusedElasticGGLRTopKRouter.from_elastic_router(self, eps=_TOPK_WEIGHT_NORM_EPS)
        self.__dict__["_fused_elastic_router"] = fused_router
        self._fused_w_all = fused_router.w_all
        self._fused_ema_mean = fused_router.ema_mean
        self._fused_ema_inv_std = fused_router.ema_inv_std
        self._fused_sel_bias = fused_router.sel_bias
        self._fused_gain_scale = fused_router.gain_scale
        self._fused_gain_bias = fused_router.gain_bias

    def patched_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused_router = self.__dict__.get("_fused_elastic_router")
        if (
            getattr(self, "use_fused_triton", fused_elastic_gglr_router_enabled())
            and self._eval_cache_valid
            and self._eval_active_banks
            and fused_router is not None
            and (not self.training)
            and (not self.capture_for_ds)
            and (not self.track_stats)
            and (self._r3_ctrl is None or self._r3_ctrl.mode == "off")
        ):
            return fused_router(hidden_states)
        return orig_forward(self, hidden_states)

    return patched_invalidate, patched_prepare, patched_forward
