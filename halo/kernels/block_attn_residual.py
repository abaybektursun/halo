"""Zero-stack Triton kernels for Inkling 2's BlockAttentionResidual and MessageAttentionResidual.

Operates directly on ``block_states [..., K, H]`` and ``partial_block_states [..., H]`` without materializing
the ``[..., K + 1, H]`` fp32 concatenated tensor in HBM. Supports unweighted (Inkling 2's ``UnweightedRMSNorm``) and
optional weighted RMSNorm, mixed bf16/fp32 inputs, ``K == 0`` early layers, and zero-atomic LoRA backward."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

# ``HALO_FUSED_BLOCK_ATTN_RESIDUAL=0`` forces the eager matmul residual path on CUDA too.
_FUSED_BLOCK_ATTN_RESIDUAL_ENABLED = env_flag("HALO_FUSED_BLOCK_ATTN_RESIDUAL", True)
_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_block_attn_residual_enabled() -> bool:
    return _FUSED_BLOCK_ATTN_RESIDUAL_ENABLED


@triton.jit
def _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask):
    if k < K_blocks:
        x = tl.load(b_ptr + n * stride_bn + k * stride_bk + offs, mask=h_mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(p_ptr + n * stride_pn + offs, mask=h_mask, other=0.0).to(tl.float32)
    return x


@triton.jit
def _load_dy_k(dout_ptr, q_ptr, n, stride_on, stride_oq, stride_qq, q_offs, q_mask, offs, h_mask, wk, ds):
    mask_2d = q_mask[:, None] & h_mask[None, :]
    dout_t = tl.load(dout_ptr + n * stride_on + q_offs[:, None] * stride_oq + offs[None, :], mask=mask_2d, other=0.0)
    q_t = tl.load(q_ptr + q_offs[:, None] * stride_qq + offs[None, :], mask=mask_2d, other=0.0)
    return tl.sum(wk[:, None] * dout_t.to(tl.float32) + ds[:, None] * q_t.to(tl.float32), axis=0)


@triton.jit(do_not_specialize=["n_tokens"])
def _block_attn_res_fwd_kernel(
    b_ptr, p_ptr, nw_ptr, q_ptr, out_ptr, w_ptr, rstd_ptr,
    n_tokens, K_blocks, H, stride_bn, stride_bk, stride_pn, stride_on, stride_oq, stride_qq, eps, inv_sqrt_h,
    Q_NUM: tl.constexpr, Q_PAD: tl.constexpr, HAS_WEIGHT: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    """One program per token: RMSNorm + query dot products + softmax + weighted mix over ``K + 1`` blocks."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    kp1 = K_blocks + 1
    q_offs = tl.arange(0, Q_PAD)
    q_mask = q_offs < Q_NUM

    # Pass 1: single load of x_k per (k, h0) computes both sum(x^2) and all Q query dot products.
    for k in range(kp1):
        sum_sq, dots = 0.0, tl.zeros([Q_PAD], dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = offs < H
            x = _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask)
            sum_sq += tl.sum(x * x, axis=0)
            xw = x * tl.load(nw_ptr + offs, mask=h_mask, other=0.0).to(tl.float32) if HAS_WEIGHT else x
            q_tile = tl.load(
                q_ptr + q_offs[:, None] * stride_qq + offs[None, :], mask=q_mask[:, None] & h_mask[None, :], other=0.0
            ).to(tl.float32)
            dots += tl.sum(q_tile * xw[None, :], axis=1)
        rstd = tl.rsqrt(sum_sq / H + eps)
        tl.store(rstd_ptr + n * kp1 + k, rstd)
        tl.store(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, dots * (rstd * inv_sqrt_h), mask=q_mask)

    # Softmax over k in [0, K + 1) simultaneously for all Q queries.
    mx = tl.where(q_mask, -float("inf"), 0.0)
    for k in range(kp1):
        v = tl.load(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)
        mx = tl.maximum(mx, tl.where(q_mask, v, -float("inf")))
    se = tl.zeros([Q_PAD], dtype=tl.float32)
    for k in range(kp1):
        v = tl.load(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)
        e = tl.where(q_mask, tl.exp(v - mx), 0.0)
        tl.store(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, e, mask=q_mask)
        se += e
    inv_se = tl.where(q_mask, 1.0 / tl.where(q_mask, se, 1.0), 0.0)
    for k in range(kp1):
        e = tl.load(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)
        tl.store(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, e * inv_se, mask=q_mask)

    # Pass 2: weighted sum out[n, q, h] = sum_k w[n, k, q] * (x_k * rstd_k * nw).
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = offs < H
        acc = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
        for k in range(kp1):
            x = _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask)
            rstd = tl.load(rstd_ptr + n * kp1 + k)
            wk = tl.load(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)
            acc += wk[:, None] * (x * rstd)[None, :]
        if HAS_WEIGHT:
            acc = acc * tl.load(nw_ptr + offs, mask=h_mask, other=0.0).to(tl.float32)[None, :]
        tl.store(
            out_ptr + n * stride_on + q_offs[:, None] * stride_oq + offs[None, :],
            acc,
            mask=q_mask[:, None] & h_mask[None, :],
        )


@triton.jit(do_not_specialize=["n_tokens"])
def _block_attn_res_bwd_dscore_kernel(
    b_ptr, p_ptr, nw_ptr, w_ptr, rstd_ptr, dout_ptr, dscore_ptr,
    n_tokens, K_blocks, H, stride_bn, stride_bk, stride_pn, stride_on, stride_oq, inv_sqrt_h,
    Q_NUM: tl.constexpr, Q_PAD: tl.constexpr, HAS_WEIGHT: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Backward pass 1: ``dscore[n, k, q] = w * (dw - sum_j w * dw) * inv_sqrt_h``."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    kp1 = K_blocks + 1
    q_offs, q_mask = tl.arange(0, Q_PAD), tl.arange(0, Q_PAD) < Q_NUM

    for k in range(kp1):
        rstd, dw = tl.load(rstd_ptr + n * kp1 + k), tl.zeros([Q_PAD], dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = offs < H
            y_k = _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask) * rstd
            if HAS_WEIGHT:
                y_k = y_k * tl.load(nw_ptr + offs, mask=h_mask, other=0.0).to(tl.float32)
            dout_t = tl.load(
                dout_ptr + n * stride_on + q_offs[:, None] * stride_oq + offs[None, :],
                mask=q_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dw += tl.sum(dout_t * y_k[None, :], axis=1)
        tl.store(dscore_ptr + (n * kp1 + k) * Q_NUM + q_offs, dw, mask=q_mask)

    dot_wdw = tl.zeros([Q_PAD], dtype=tl.float32)
    for k in range(kp1):
        w = tl.load(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)
        dw = tl.load(dscore_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)
        dot_wdw += w * dw
    for k in range(kp1):
        w = tl.load(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)
        dw = tl.load(dscore_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)
        tl.store(dscore_ptr + (n * kp1 + k) * Q_NUM + q_offs, w * (dw - dot_wdw) * inv_sqrt_h, mask=q_mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _block_attn_res_bwd_dx_kernel(
    b_ptr, p_ptr, nw_ptr, q_ptr, w_ptr, rstd_ptr, dout_ptr, dscore_ptr, db_ptr, dp_ptr, dnw_ptr, dq_ptr,
    n_tokens, K_blocks, H, stride_bn, stride_bk, stride_pn, stride_on, stride_oq, stride_qq,
    stride_dbn, stride_dbk, stride_dpn,
    Q_NUM: tl.constexpr, Q_PAD: tl.constexpr, HAS_WEIGHT: tl.constexpr,
    NEEDS_DB: tl.constexpr, NEEDS_DP: tl.constexpr, NEEDS_DNW: tl.constexpr, NEEDS_DQ: tl.constexpr,
    BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Backward pass 2: exact ``db``, ``dp``, and optional ``dq``/``dnw`` without allocating ``[N, K + 1, H]``."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    kp1, inv_h = K_blocks + 1, 1.0 / H
    q_offs = tl.arange(0, Q_PAD)
    q_mask = q_offs < Q_NUM

    for k in range(kp1):
        rstd = tl.load(rstd_ptr + n * kp1 + k)
        wk = tl.load(w_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)
        ds = tl.load(dscore_ptr + (n * kp1 + k) * Q_NUM + q_offs, mask=q_mask, other=0.0)

        c_k = 0.0
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = offs < H
            x = _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask)
            dy_k = _load_dy_k(
                dout_ptr, q_ptr, n, stride_on, stride_oq, stride_qq, q_offs, q_mask, offs, h_mask, wk, ds
            )
            if HAS_WEIGHT:
                c_k += tl.sum(dy_k * tl.load(nw_ptr + offs, mask=h_mask, other=0.0).to(tl.float32) * x, axis=0)
            else:
                c_k += tl.sum(dy_k * x, axis=0)
        c_k = c_k * (rstd * rstd * inv_h)

        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = offs < H
            x = _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask)
            x_hat = x * rstd
            dy_k = _load_dy_k(
                dout_ptr, q_ptr, n, stride_on, stride_oq, stride_qq, q_offs, q_mask, offs, h_mask, wk, ds
            )
            if HAS_WEIGHT:
                nw = tl.load(nw_ptr + offs, mask=h_mask, other=0.0).to(tl.float32)
                y_k, dx_k = x_hat * nw, rstd * (dy_k * nw - x * c_k)
                if NEEDS_DNW:
                    tl.atomic_add(dnw_ptr + offs, dy_k * x_hat, mask=h_mask)
            else:
                y_k, dx_k = x_hat, rstd * (dy_k - x * c_k)
            if NEEDS_DQ:
                tl.atomic_add(
                    dq_ptr + q_offs[:, None] * stride_qq + offs[None, :],
                    ds[:, None] * y_k[None, :],
                    mask=q_mask[:, None] & h_mask[None, :],
                )
            if k < K_blocks:
                if NEEDS_DB:
                    tl.store(
                        db_ptr + n * stride_dbn + k * stride_dbk + offs, dx_k.to(db_ptr.dtype.element_ty), mask=h_mask
                    )
            elif NEEDS_DP:
                tl.store(dp_ptr + n * stride_dpn + offs, dx_k.to(dp_ptr.dtype.element_ty), mask=h_mask)


def _select_block_h(hidden_size: int, q_pad: int) -> int:
    return min(max(128, 2048 // q_pad), max(128, triton.next_power_of_2(hidden_size)))


def _as_flat_blocks(block_states: torch.Tensor, partial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n_tokens = math.prod(partial.shape[:-1])
    k_blocks, hidden = block_states.shape[-2], partial.shape[-1]
    if block_states.numel() > 0 and block_states.stride(-1) != 1:
        block_states = block_states.contiguous()
    if partial.stride(-1) != 1:
        partial = partial.contiguous()
    return block_states.reshape(n_tokens, k_blocks, hidden), partial.reshape(n_tokens, hidden)


def _eager_block_attention_residual(block_states, partial, queries, norm_weight, eps: float) -> torch.Tensor:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
    if norm_weight is not None:
        normed = normed * norm_weight.float()
    weights = (normed @ queries.float().T * normed.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


class _FusedBlockAttnResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, queries, norm_weight, eps: float) -> torch.Tensor:
        lead = partial.shape[:-1]
        b3d, p2d = _as_flat_blocks(block_states, partial)
        q2d = queries.contiguous()
        nw1d = None if norm_weight is None else norm_weight.contiguous()

        n_tokens, k_blocks, hidden = b3d.shape
        n_queries, kp1 = q2d.shape[0], k_blocks + 1
        q_pad = max(4, triton.next_power_of_2(n_queries))
        block_h = _select_block_h(hidden, q_pad)

        out = torch.empty((n_tokens, n_queries, hidden), device=p2d.device, dtype=torch.float32)
        w = torch.empty((n_tokens, kp1, n_queries), device=p2d.device, dtype=torch.float32)
        rstd = torch.empty((n_tokens, kp1), device=p2d.device, dtype=torch.float32)

        _block_attn_res_fwd_kernel[(n_tokens,)](
            b3d if k_blocks > 0 else p2d, p2d, nw1d if nw1d is not None else p2d, q2d, out, w, rstd,
            n_tokens, k_blocks, hidden, b3d.stride(0) if k_blocks > 0 else 0, b3d.stride(1) if k_blocks > 0 else 0,
            p2d.stride(0), out.stride(0), out.stride(1), q2d.stride(0), eps, hidden**-0.5,
            Q_NUM=n_queries, Q_PAD=q_pad, HAS_WEIGHT=nw1d is not None, BLOCK_H=block_h,
        )  # fmt: skip

        ctx.save_for_backward(b3d, p2d, q2d, nw1d if nw1d is not None else p2d.new_empty(0), w, rstd)
        ctx.meta = (lead, k_blocks, n_queries, q_pad, block_h, nw1d is not None)
        return out.view(*lead, n_queries, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        b3d, p2d, q2d, nw_saved, w, rstd = ctx.saved_tensors
        lead, k_blocks, n_queries, q_pad, block_h, has_weight = ctx.meta
        n_tokens, _, hidden = b3d.shape
        kp1 = k_blocks + 1

        needs_db, needs_dp, needs_dq, needs_dnw = ctx.needs_input_grad[:4]
        needs_dnw = bool(needs_dnw and has_weight)
        dout_c = dout.contiguous().view(n_tokens, n_queries, hidden)
        dscore = torch.empty((n_tokens, kp1, n_queries), device=p2d.device, dtype=torch.float32)

        b_arg, nw_arg = (b3d if k_blocks > 0 else p2d), (nw_saved if has_weight else p2d)
        s_bn, s_bk = (b3d.stride(0), b3d.stride(1)) if k_blocks > 0 else (0, 0)

        _block_attn_res_bwd_dscore_kernel[(n_tokens,)](
            b_arg, p2d, nw_arg, w, rstd, dout_c, dscore,
            n_tokens, k_blocks, hidden, s_bn, s_bk, p2d.stride(0), dout_c.stride(0), dout_c.stride(1), hidden**-0.5,
            Q_NUM=n_queries, Q_PAD=q_pad, HAS_WEIGHT=has_weight, BLOCK_H=block_h,
        )  # fmt: skip

        db = torch.empty(b3d.shape, device=b3d.device, dtype=b3d.dtype) if needs_db else None
        dp = torch.empty(p2d.shape, device=p2d.device, dtype=p2d.dtype) if needs_dp else None
        dnw = torch.zeros((hidden,), device=p2d.device, dtype=torch.float32) if needs_dnw else None
        dq = torch.zeros((n_queries, hidden), device=p2d.device, dtype=torch.float32) if needs_dq else None

        _block_attn_res_bwd_dx_kernel[(n_tokens,)](
            b_arg, p2d, nw_arg, q2d, w, rstd, dout_c, dscore,
            db if (needs_db and k_blocks > 0) else p2d, dp if needs_dp else p2d,
            dnw if dnw is not None else p2d, dq if dq is not None else p2d,
            n_tokens, k_blocks, hidden, s_bn, s_bk, p2d.stride(0), dout_c.stride(0), dout_c.stride(1), q2d.stride(0),
            db.stride(0) if (needs_db and k_blocks > 0) else 0, db.stride(1) if (needs_db and k_blocks > 0) else 0,
            dp.stride(0) if needs_dp else 0,
            Q_NUM=n_queries, Q_PAD=q_pad, HAS_WEIGHT=has_weight, NEEDS_DB=bool(needs_db and k_blocks > 0),
            NEEDS_DP=bool(needs_dp), NEEDS_DNW=needs_dnw, NEEDS_DQ=bool(needs_dq), BLOCK_H=block_h,
        )  # fmt: skip

        return (
            None if db is None else db.view(*lead, k_blocks, hidden),
            None if dp is None else dp.view(*lead, hidden),
            None if dq is None else dq.to(q2d.dtype),
            None if dnw is None else dnw.to(nw_saved.dtype),
            None,
        )


def fused_block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused zero-stack attention over ``[block_states, partial_block_states]`` returning ``[..., Q, H]`` fp32."""
    if partial_block_states.numel() == 0:
        return torch.empty(
            (*partial_block_states.shape[:-1], queries.shape[0], partial_block_states.shape[-1]),
            device=partial_block_states.device,
            dtype=torch.float32,
        )
    can_fuse = (
        fused_block_attn_residual_enabled()
        and partial_block_states.is_cuda
        and block_states.is_cuda
        and queries.is_cuda
        and partial_block_states.dtype in _TRITON_DTYPES
        and block_states.dtype in _TRITON_DTYPES
        and queries.dtype in _TRITON_DTYPES
        and (norm_weight is None or (norm_weight.is_cuda and norm_weight.dtype in _TRITON_DTYPES))
    )
    if not can_fuse:
        return _eager_block_attention_residual(block_states, partial_block_states, queries, norm_weight, eps)
    return _FusedBlockAttnResidual.apply(block_states, partial_block_states, queries, norm_weight, float(eps))
