"""Fused Triton ShortConv forward and backward (static and per-head dynamic filters, K in {3, 4, 5}).

Eliminates the O(B * S * D * K) fp32 ``.unfold().flip(-1)`` window intermediates while preserving exact
document-start isolation via segment IDs (``seq_idx``) with NaN/Inf select guards."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_FUSED_SHORT_CONV_ENABLED = env_flag("HALO_FUSED_SHORT_CONV", True)
_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_short_conv_enabled() -> bool:
    return _FUSED_SHORT_CONV_ENABLED


@triton.jit(do_not_specialize=["B_batch", "S"])
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    dyn_ptr,
    bias_ptr,
    seq_idx_ptr,
    y_ptr,
    B_batch,
    S,
    D,
    H_c,
    out_scale,
    stride_xb,
    stride_xt,
    stride_xd,
    stride_wk,
    stride_wd,
    stride_db,
    stride_dt,
    stride_dh,
    stride_dk,
    stride_sb,
    stride_st,
    stride_yb,
    stride_yt,
    stride_yd,
    K: tl.constexpr,
    P_C: tl.constexpr,
    H_PER_BLK: tl.constexpr,
    HAS_STATIC_W: tl.constexpr,
    HAS_DYN_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RESIDUAL_ADD: tl.constexpr,
    HAS_OUT_SCALE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_d = tl.program_id(1)
    num_t = tl.cdiv(S, BLOCK_T)
    b = pid_bt // num_t
    pid_t = pid_bt % num_t
    t0 = pid_t * BLOCK_T

    offs_t = t0 + tl.arange(0, BLOCK_T)
    valid_t = offs_t < S
    if HAS_SEQ_IDX:
        seg_t = tl.load(seq_idx_ptr + b * stride_sb + offs_t * stride_st, mask=valid_t, other=-1).to(tl.int32)
    else:
        seg_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

    x_base = x_ptr + b.to(tl.int64) * stride_xb
    n_p_iters: tl.constexpr = (
        1 if (not HAS_DYN_W or H_PER_BLK > 1 or P_C <= BLOCK_D) else (P_C + BLOCK_D - 1) // BLOCK_D
    )

    for p_iter in range(0, n_p_iters):
        if HAS_DYN_W:
            if H_PER_BLK > 1:
                d_loc = tl.arange(0, BLOCK_D)
                h_idx = pid_d * H_PER_BLK + (d_loc // P_C)
                offs_d = pid_d * (H_PER_BLK * P_C) + d_loc
                valid_d = (h_idx < H_c) & (offs_d < D)
            else:
                h_idx_scalar = pid_d
                p_loc = p_iter * BLOCK_D + tl.arange(0, BLOCK_D)
                offs_d = pid_d * P_C + p_loc
                valid_d = p_loc < P_C
        else:
            offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
            valid_d = offs_d < D

        if HAS_BIAS:
            bias_vec = tl.load(bias_ptr + offs_d, mask=valid_d, other=0.0).to(tl.float32)
            v = tl.broadcast_to(bias_vec[None, :], (BLOCK_T, BLOCK_D))
        else:
            v = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)

        x_curr = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)

        for k in tl.static_range(K):
            idx = offs_t - k
            in_x = (idx >= 0) & valid_t
            x_k = tl.load(
                x_base + idx[:, None].to(tl.int64) * stride_xt + offs_d[None, :] * stride_xd,
                mask=in_x[:, None] & valid_d[None, :],
                other=0.0,
            ).to(tl.float32)
            if RESIDUAL_ADD and (k == 0):
                x_curr = x_k

            if HAS_SEQ_IDX:
                if k == 0:
                    seg_mask = valid_t
                else:
                    seg_s = tl.load(seq_idx_ptr + b * stride_sb + idx * stride_st, mask=in_x, other=-1).to(tl.int32)
                    seg_mask = in_x & (seg_s == seg_t)
            else:
                seg_mask = in_x

            w_k = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            if HAS_STATIC_W:
                w_k += tl.load(w_ptr + k * stride_wk + offs_d * stride_wd, mask=valid_d, other=0.0).to(tl.float32)[
                    None, :
                ]
            if HAS_DYN_W:
                if H_PER_BLK > 1:
                    w_k += tl.load(
                        dyn_ptr
                        + b.to(tl.int64) * stride_db
                        + offs_t[:, None].to(tl.int64) * stride_dt
                        + h_idx[None, :] * stride_dh
                        + k * stride_dk,
                        mask=valid_t[:, None] & valid_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                else:
                    w_k += tl.load(
                        dyn_ptr
                        + b.to(tl.int64) * stride_db
                        + offs_t.to(tl.int64) * stride_dt
                        + h_idx_scalar * stride_dh
                        + k * stride_dk,
                        mask=valid_t,
                        other=0.0,
                    ).to(tl.float32)[:, None]

            v += tl.where(seg_mask[:, None], w_k * x_k, 0.0)

        out = v + x_curr if RESIDUAL_ADD else v
        if HAS_OUT_SCALE:
            out = out * out_scale

        tl.store(
            y_ptr
            + b.to(tl.int64) * stride_yb
            + offs_t[:, None].to(tl.int64) * stride_yt
            + offs_d[None, :] * stride_yd,
            out.to(y_ptr.dtype.element_ty),
            mask=valid_t[:, None] & valid_d[None, :],
        )


@triton.jit(do_not_specialize=["B_batch", "S"])
def _short_conv_bwd_dv_kernel(
    x_ptr,
    seq_idx_ptr,
    dy_ptr,
    dv_ptr,
    part_dw_ptr,
    part_dbias_ptr,
    d_dyn_ptr,
    B_batch,
    S,
    D,
    H_c,
    out_scale,
    stride_xb,
    stride_xt,
    stride_xd,
    stride_sb,
    stride_st,
    stride_dyb,
    stride_dyt,
    stride_dyd,
    stride_dvb,
    stride_dvt,
    stride_dvd,
    stride_pwb,
    stride_pwt,
    stride_pwk,
    stride_pwd,
    stride_pbb,
    stride_pbt,
    stride_pbd,
    stride_ddb,
    stride_ddt,
    stride_ddh,
    stride_ddk,
    K: tl.constexpr,
    P_C: tl.constexpr,
    H_PER_BLK: tl.constexpr,
    HAS_STATIC_W: tl.constexpr,
    HAS_DYN_W: tl.constexpr,
    HAS_OUT_SCALE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    NEEDS_DW: tl.constexpr,
    NEEDS_DBIAS: tl.constexpr,
    NEEDS_DDYN: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Identity-activation ShortConv weight/bias/dynamic-filter gradients (and scaled dv store)."""
    pid_bt = tl.program_id(0)
    pid_d = tl.program_id(1)
    num_t = tl.cdiv(S, BLOCK_T)
    b = pid_bt // num_t
    pid_t = pid_bt % num_t
    t0 = pid_t * BLOCK_T

    offs_t = t0 + tl.arange(0, BLOCK_T)
    valid_t = offs_t < S
    if HAS_SEQ_IDX:
        seg_t = tl.load(seq_idx_ptr + b * stride_sb + offs_t * stride_st, mask=valid_t, other=-1).to(tl.int32)
    else:
        seg_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

    x_base = x_ptr + b.to(tl.int64) * stride_xb
    n_p_iters: tl.constexpr = (
        1 if (not HAS_DYN_W or H_PER_BLK > 1 or P_C <= BLOCK_D) else (P_C + BLOCK_D - 1) // BLOCK_D
    )

    if HAS_DYN_W and NEEDS_DDYN and (n_p_iters > 1):
        ddyn_acc_0 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        ddyn_acc_1 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        ddyn_acc_2 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        ddyn_acc_3 = tl.zeros((BLOCK_T,), dtype=tl.float32)
        ddyn_acc_4 = tl.zeros((BLOCK_T,), dtype=tl.float32)

    for p_iter in range(0, n_p_iters):
        if HAS_DYN_W:
            if H_PER_BLK > 1:
                d_loc = tl.arange(0, BLOCK_D)
                h_idx = pid_d * H_PER_BLK + (d_loc // P_C)
                offs_d = pid_d * (H_PER_BLK * P_C) + d_loc
                valid_d = (h_idx < H_c) & (offs_d < D)
            else:
                h_idx_scalar = pid_d
                p_loc = p_iter * BLOCK_D + tl.arange(0, BLOCK_D)
                offs_d = pid_d * P_C + p_loc
                valid_d = p_loc < P_C
        else:
            offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
            valid_d = offs_d < D

        dv = tl.load(
            dy_ptr
            + b.to(tl.int64) * stride_dyb
            + offs_t[:, None].to(tl.int64) * stride_dyt
            + offs_d[None, :] * stride_dyd,
            mask=valid_t[:, None] & valid_d[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_OUT_SCALE:
            dv = dv * out_scale
        dv = tl.where(valid_t[:, None] & valid_d[None, :], dv, 0.0)
        tl.store(
            dv_ptr
            + b.to(tl.int64) * stride_dvb
            + offs_t[:, None].to(tl.int64) * stride_dvt
            + offs_d[None, :] * stride_dvd,
            dv,
            mask=valid_t[:, None] & valid_d[None, :],
        )

        if NEEDS_DBIAS:
            tl.store(
                part_dbias_ptr + b.to(tl.int64) * stride_pbb + pid_t * stride_pbt + offs_d * stride_pbd,
                tl.sum(dv, axis=0),
                mask=valid_d,
            )

        if NEEDS_DW or NEEDS_DDYN:
            for k in tl.static_range(K):
                idx = offs_t - k
                in_x = (idx >= 0) & valid_t
                x_k = tl.load(
                    x_base + idx[:, None].to(tl.int64) * stride_xt + offs_d[None, :] * stride_xd,
                    mask=in_x[:, None] & valid_d[None, :],
                    other=0.0,
                ).to(tl.float32)
                if HAS_SEQ_IDX:
                    if k == 0:
                        seg_mask = valid_t
                    else:
                        seg_s = tl.load(seq_idx_ptr + b * stride_sb + idx * stride_st, mask=in_x, other=-1).to(
                            tl.int32
                        )
                        seg_mask = in_x & (seg_s == seg_t)
                else:
                    seg_mask = in_x

                prod = tl.where(seg_mask[:, None] & valid_d[None, :] & (dv != 0.0), dv * x_k, 0.0)

                if HAS_STATIC_W and NEEDS_DW:
                    tl.store(
                        part_dw_ptr
                        + b.to(tl.int64) * stride_pwb
                        + pid_t * stride_pwt
                        + k * stride_pwk
                        + offs_d * stride_pwd,
                        tl.sum(prod, axis=0),
                        mask=valid_d,
                    )
                if HAS_DYN_W and NEEDS_DDYN:
                    if H_PER_BLK > 1:
                        ddyn_tile = tl.sum(tl.reshape(prod, (BLOCK_T, H_PER_BLK, P_C)), axis=2)
                        h_blk_offs = pid_d * H_PER_BLK + tl.arange(0, H_PER_BLK)
                        tl.store(
                            d_dyn_ptr
                            + b.to(tl.int64) * stride_ddb
                            + offs_t[:, None].to(tl.int64) * stride_ddt
                            + h_blk_offs[None, :] * stride_ddh
                            + k * stride_ddk,
                            ddyn_tile.to(d_dyn_ptr.dtype.element_ty),
                            mask=valid_t[:, None] & (h_blk_offs[None, :] < H_c),
                        )
                    elif n_p_iters == 1:
                        tl.store(
                            d_dyn_ptr
                            + b.to(tl.int64) * stride_ddb
                            + offs_t.to(tl.int64) * stride_ddt
                            + h_idx_scalar * stride_ddh
                            + k * stride_ddk,
                            tl.sum(prod, axis=1).to(d_dyn_ptr.dtype.element_ty),
                            mask=valid_t,
                        )
                    else:
                        s_k = tl.sum(prod, axis=1)
                        if k == 0:
                            ddyn_acc_0 += s_k
                        elif k == 1:
                            ddyn_acc_1 += s_k
                        elif k == 2:
                            ddyn_acc_2 += s_k
                        elif k == 3:
                            ddyn_acc_3 += s_k
                        elif k == 4:
                            ddyn_acc_4 += s_k

    if HAS_DYN_W and NEEDS_DDYN and (n_p_iters > 1):
        h_idx_scalar = pid_d
        for k in tl.static_range(K):
            val = (
                ddyn_acc_0
                if k == 0
                else (ddyn_acc_1 if k == 1 else (ddyn_acc_2 if k == 2 else (ddyn_acc_3 if k == 3 else ddyn_acc_4)))
            )
            tl.store(
                d_dyn_ptr
                + b.to(tl.int64) * stride_ddb
                + offs_t.to(tl.int64) * stride_ddt
                + h_idx_scalar * stride_ddh
                + k * stride_ddk,
                val.to(d_dyn_ptr.dtype.element_ty),
                mask=valid_t,
            )


@triton.jit(do_not_specialize=["B_batch", "S"])
def _short_conv_bwd_dx_kernel(
    dv_ptr,
    w_ptr,
    dyn_ptr,
    seq_idx_ptr,
    dx_ptr,
    B_batch,
    S,
    D,
    H_c,
    out_scale,
    stride_dvb,
    stride_dvt,
    stride_dvd,
    stride_wk,
    stride_wd,
    stride_db,
    stride_dt,
    stride_dh,
    stride_dk,
    stride_sb,
    stride_st,
    stride_dxb,
    stride_dxt,
    stride_dxd,
    K: tl.constexpr,
    P_C: tl.constexpr,
    H_PER_BLK: tl.constexpr,
    HAS_STATIC_W: tl.constexpr,
    HAS_DYN_W: tl.constexpr,
    RESIDUAL_ADD: tl.constexpr,
    HAS_OUT_SCALE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Compute input activation cotangent ``dx`` with exact segment-boundary isolation."""
    pid_bt = tl.program_id(0)
    pid_d = tl.program_id(1)
    num_t = tl.cdiv(S, BLOCK_T)
    b = pid_bt // num_t
    pid_t = pid_bt % num_t
    t0 = pid_t * BLOCK_T

    offs_t = t0 + tl.arange(0, BLOCK_T)
    valid_t = offs_t < S
    if HAS_SEQ_IDX:
        seg_t = tl.load(seq_idx_ptr + b * stride_sb + offs_t * stride_st, mask=valid_t, other=-1).to(tl.int32)
    else:
        seg_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

    n_p_iters: tl.constexpr = (
        1 if (not HAS_DYN_W or H_PER_BLK > 1 or P_C <= BLOCK_D) else (P_C + BLOCK_D - 1) // BLOCK_D
    )
    for p_iter in range(0, n_p_iters):
        if HAS_DYN_W:
            if H_PER_BLK > 1:
                d_loc = tl.arange(0, BLOCK_D)
                h_idx = pid_d * H_PER_BLK + (d_loc // P_C)
                offs_d = pid_d * (H_PER_BLK * P_C) + d_loc
                valid_d = (h_idx < H_c) & (offs_d < D)
            else:
                h_idx_scalar = pid_d
                p_loc = p_iter * BLOCK_D + tl.arange(0, BLOCK_D)
                offs_d = pid_d * P_C + p_loc
                valid_d = p_loc < P_C
        else:
            offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
            valid_d = offs_d < D

        if RESIDUAL_ADD:
            dx_acc = tl.load(
                dv_ptr
                + b.to(tl.int64) * stride_dvb
                + offs_t[:, None].to(tl.int64) * stride_dvt
                + offs_d[None, :] * stride_dvd,
                mask=valid_t[:, None] & valid_d[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_OUT_SCALE:
                dx_acc = dx_acc * out_scale
        else:
            dx_acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)

        for k in tl.static_range(K):
            idx_fwd = offs_t + k
            in_s = (idx_fwd < S) & valid_t
            dv_k = tl.load(
                dv_ptr
                + b.to(tl.int64) * stride_dvb
                + idx_fwd[:, None].to(tl.int64) * stride_dvt
                + offs_d[None, :] * stride_dvd,
                mask=in_s[:, None] & valid_d[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_OUT_SCALE:
                dv_k = dv_k * out_scale
            if HAS_SEQ_IDX:
                if k == 0:
                    seg_mask = valid_t
                else:
                    seg_fwd = tl.load(seq_idx_ptr + b * stride_sb + idx_fwd * stride_st, mask=in_s, other=-1).to(
                        tl.int32
                    )
                    seg_mask = in_s & (seg_fwd == seg_t)
            else:
                seg_mask = in_s

            w_k = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            if HAS_STATIC_W:
                w_k += tl.load(w_ptr + k * stride_wk + offs_d * stride_wd, mask=valid_d, other=0.0).to(tl.float32)[
                    None, :
                ]
            if HAS_DYN_W:
                if H_PER_BLK > 1:
                    w_k += tl.load(
                        dyn_ptr
                        + b.to(tl.int64) * stride_db
                        + idx_fwd[:, None].to(tl.int64) * stride_dt
                        + h_idx[None, :] * stride_dh
                        + k * stride_dk,
                        mask=in_s[:, None] & valid_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                else:
                    w_k += tl.load(
                        dyn_ptr
                        + b.to(tl.int64) * stride_db
                        + idx_fwd.to(tl.int64) * stride_dt
                        + h_idx_scalar * stride_dh
                        + k * stride_dk,
                        mask=in_s,
                        other=0.0,
                    ).to(tl.float32)[:, None]

            dx_acc += tl.where(seg_mask[:, None] & (dv_k != 0.0), dv_k * w_k, 0.0)

        tl.store(
            dx_ptr
            + b.to(tl.int64) * stride_dxb
            + offs_t[:, None].to(tl.int64) * stride_dxt
            + offs_d[None, :] * stride_dxd,
            dx_acc.to(dx_ptr.dtype.element_ty),
            mask=valid_t[:, None] & valid_d[None, :],
        )


def _conv_launch_geom(dim: int, has_dyn_w: bool, h_c: int, p_c: int) -> tuple[int, int, int, int, int]:
    """Return ``(h_per_blk, block_d, num_d, block_t, num_warps)`` keeping every tile 0 B spill."""
    if not has_dyn_w:
        return 1, 64, triton.cdiv(dim, 64), 32, 8
    if p_c <= 64 and 64 % p_c == 0:
        h_per_blk = 64 // p_c
        return h_per_blk, 64, triton.cdiv(h_c, h_per_blk), 32, 8
    block_d = min(128, max(16, triton.next_power_of_2(p_c)))
    block_t = 16 if block_d >= 128 else 32
    return 1, block_d, h_c, block_t, 8


class _TritonShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_static: torch.Tensor | None,
        dyn_weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        kernel_size: int,
        residual_add: bool,
        out_scale: float,
    ) -> torch.Tensor:
        batch, seq_len, hidden_dim = x.shape
        has_dyn_w = dyn_weight is not None
        if has_dyn_w:
            h_c = dyn_weight.shape[2]
            p_c = hidden_dim // h_c
        else:
            h_c, p_c = hidden_dim, 1

        y = torch.empty_like(x)
        if batch > 0 and seq_len > 0:
            h_per_blk, block_d, num_d, block_t, num_warps = _conv_launch_geom(hidden_dim, has_dyn_w, h_c, p_c)
            num_t = triton.cdiv(seq_len, block_t)
            dummy = x
            w_t = w_static if w_static is not None else dummy
            d_t = dyn_weight if dyn_weight is not None else dummy
            b_t = bias if bias is not None else dummy
            s_t = seq_idx if seq_idx is not None else dummy
            _short_conv_fwd_kernel[(batch * num_t, num_d)](
                x,
                w_t,
                d_t,
                b_t,
                s_t,
                y,
                batch,
                seq_len,
                hidden_dim,
                h_c,
                float(out_scale),
                x.stride(0),
                x.stride(1),
                x.stride(2),
                w_t.stride(0) if w_static is not None else 0,
                w_t.stride(1) if w_static is not None else 0,
                d_t.stride(0) if has_dyn_w else 0,
                d_t.stride(1) if has_dyn_w else 0,
                d_t.stride(2) if has_dyn_w else 0,
                d_t.stride(3) if has_dyn_w else 0,
                s_t.stride(0) if seq_idx is not None else 0,
                s_t.stride(1) if seq_idx is not None else 0,
                y.stride(0),
                y.stride(1),
                y.stride(2),
                K=kernel_size,
                P_C=p_c,
                H_PER_BLK=h_per_blk,
                HAS_STATIC_W=w_static is not None,
                HAS_DYN_W=has_dyn_w,
                HAS_BIAS=bias is not None,
                RESIDUAL_ADD=residual_add,
                HAS_OUT_SCALE=(out_scale != 1.0),
                HAS_SEQ_IDX=seq_idx is not None,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
            )

        needs_x_for_bwd = (w_static is not None and ctx.needs_input_grad[1]) or (has_dyn_w and ctx.needs_input_grad[2])
        ctx.save_for_backward(
            x if needs_x_for_bwd else None,
            w_static,
            dyn_weight,
            bias if (bias is not None and ctx.needs_input_grad[3]) else None,
            seq_idx,
        )
        ctx.meta = (
            batch,
            seq_len,
            hidden_dim,
            x.dtype,
            x.device,
            kernel_size,
            h_c,
            p_c,
            residual_add,
            float(out_scale),
        )
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, w_static, dyn_weight, bias, seq_idx = ctx.saved_tensors
        batch, seq_len, hidden_dim, x_dtype, x_device, kernel_size, h_c, p_c, residual_add, out_scale = ctx.meta
        has_dyn_w = dyn_weight is not None

        needs_dx = ctx.needs_input_grad[0]
        needs_dw = w_static is not None and ctx.needs_input_grad[1]
        needs_ddyn = has_dyn_w and ctx.needs_input_grad[2]
        needs_dbias = bias is not None and ctx.needs_input_grad[3]

        dx = torch.empty((batch, seq_len, hidden_dim), device=x_device, dtype=x_dtype) if needs_dx else None
        d_dyn = torch.empty_like(dyn_weight) if needs_ddyn else None
        dw = None
        dbias = None

        if batch == 0 or seq_len == 0:
            return (
                torch.zeros((batch, seq_len, hidden_dim), device=x_device, dtype=x_dtype) if needs_dx else None,
                torch.zeros_like(w_static) if needs_dw else None,
                torch.zeros_like(dyn_weight) if needs_ddyn else None,
                torch.zeros_like(bias) if needs_dbias else None,
                None,
                None,
                None,
                None,
            )

        h_per_blk, block_d, num_d, block_t, num_warps = _conv_launch_geom(hidden_dim, has_dyn_w, h_c, p_c)
        num_t = triton.cdiv(seq_len, block_t)

        needs_dv_pass = needs_dw or needs_dbias or needs_ddyn
        if needs_dv_pass:
            dv = torch.empty((batch, seq_len, hidden_dim), device=x_device, dtype=torch.float32)
            part_dw = (
                torch.empty((batch, num_t, kernel_size, hidden_dim), device=x_device, dtype=torch.float32)
                if needs_dw
                else None
            )
            part_dbias = (
                torch.empty((batch, num_t, hidden_dim), device=x_device, dtype=torch.float32) if needs_dbias else None
            )
            dummy = dv
            w_t = w_static if w_static is not None else dummy
            d_t = dyn_weight if dyn_weight is not None else dummy
            s_t = seq_idx if seq_idx is not None else dummy
            pw_t = part_dw if part_dw is not None else dummy
            pb_t = part_dbias if part_dbias is not None else dummy
            dd_t = d_dyn if d_dyn is not None else dummy
            x_t = x if x is not None else dummy

            _short_conv_bwd_dv_kernel[(batch * num_t, num_d)](
                x_t,
                s_t,
                grad_y,
                dv,
                pw_t,
                pb_t,
                dd_t,
                batch,
                seq_len,
                hidden_dim,
                h_c,
                out_scale,
                x_t.stride(0),
                x_t.stride(1),
                x_t.stride(2),
                s_t.stride(0) if seq_idx is not None else 0,
                s_t.stride(1) if seq_idx is not None else 0,
                grad_y.stride(0),
                grad_y.stride(1),
                grad_y.stride(2),
                dv.stride(0),
                dv.stride(1),
                dv.stride(2),
                pw_t.stride(0) if part_dw is not None else 0,
                pw_t.stride(1) if part_dw is not None else 0,
                pw_t.stride(2) if part_dw is not None else 0,
                pw_t.stride(3) if part_dw is not None else 0,
                pb_t.stride(0) if part_dbias is not None else 0,
                pb_t.stride(1) if part_dbias is not None else 0,
                pb_t.stride(2) if part_dbias is not None else 0,
                dd_t.stride(0) if d_dyn is not None else 0,
                dd_t.stride(1) if d_dyn is not None else 0,
                dd_t.stride(2) if d_dyn is not None else 0,
                dd_t.stride(3) if d_dyn is not None else 0,
                K=kernel_size,
                P_C=p_c,
                H_PER_BLK=h_per_blk,
                HAS_STATIC_W=w_static is not None,
                HAS_DYN_W=has_dyn_w,
                HAS_OUT_SCALE=(out_scale != 1.0),
                HAS_SEQ_IDX=seq_idx is not None,
                NEEDS_DW=needs_dw,
                NEEDS_DBIAS=needs_dbias,
                NEEDS_DDYN=needs_ddyn,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
            )
            dx_in = dv
            dx_has_out_scale = False
        else:
            part_dw = None
            part_dbias = None
            dummy = grad_y
            w_t = w_static if w_static is not None else dummy
            d_t = dyn_weight if dyn_weight is not None else dummy
            s_t = seq_idx if seq_idx is not None else dummy
            dx_in = grad_y
            dx_has_out_scale = out_scale != 1.0

        if needs_dx:
            _short_conv_bwd_dx_kernel[(batch * num_t, num_d)](
                dx_in,
                w_t,
                d_t,
                s_t,
                dx,
                batch,
                seq_len,
                hidden_dim,
                h_c,
                out_scale,
                dx_in.stride(0),
                dx_in.stride(1),
                dx_in.stride(2),
                w_t.stride(0) if w_static is not None else 0,
                w_t.stride(1) if w_static is not None else 0,
                d_t.stride(0) if has_dyn_w else 0,
                d_t.stride(1) if has_dyn_w else 0,
                d_t.stride(2) if has_dyn_w else 0,
                d_t.stride(3) if has_dyn_w else 0,
                s_t.stride(0) if seq_idx is not None else 0,
                s_t.stride(1) if seq_idx is not None else 0,
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                K=kernel_size,
                P_C=p_c,
                H_PER_BLK=h_per_blk,
                HAS_STATIC_W=w_static is not None,
                HAS_DYN_W=has_dyn_w,
                RESIDUAL_ADD=residual_add,
                HAS_OUT_SCALE=dx_has_out_scale,
                HAS_SEQ_IDX=seq_idx is not None,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=1,
            )

        if needs_dw:
            dw = part_dw.sum(dim=(0, 1)).to(w_static.dtype)
        if needs_dbias:
            dbias = part_dbias.sum(dim=(0, 1)).to(bias.dtype)

        return dx, dw, d_dyn, dbias, None, None, None, None


def triton_short_conv(
    x: torch.Tensor,
    w_static: torch.Tensor | None = None,
    dyn_weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    seq_idx: torch.Tensor | None = None,
    kernel_size: int,
    residual_add: bool = True,
    out_scale: float = 1.0,
) -> torch.Tensor:
    """Zero-sync Triton short convolution with optional per-head dynamic taps and segment isolation."""
    if kernel_size not in (3, 4, 5):
        raise ValueError(f"triton_short_conv supports kernel_size in {{3, 4, 5}}, got {kernel_size}")
    if seq_idx is not None and seq_idx.dtype != torch.int32:
        seq_idx = seq_idx.to(torch.int32)
    return _TritonShortConvFn.apply(
        x,
        w_static,
        dyn_weight,
        bias,
        seq_idx,
        kernel_size,
        residual_add,
        float(out_scale),
    )
