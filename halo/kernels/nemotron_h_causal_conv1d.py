"""Fused zero-spill Triton causal depthwise conv1d + SiLU kernel (forward + backward),
default-on via ``HALO_FUSED_NEMOTRON_H_CAUSAL_CONV1D`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out).

Operates natively on strided ``[B, D, S]`` views (including channel-last ``stride_d == 1`` splits from
``NemotronHMamba2Mixer.in_proj``) with exact per-document ``seq_idx`` reset isolation and atomic-free
deterministic split-T backward reductions."""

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
    "can_use_triton_nemotron_h_causal_conv1d",
    "eager_nemotron_h_causal_conv1d",
    "fused_nemotron_h_causal_conv1d",
    "fused_nemotron_h_causal_conv1d_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SUPPORTED_KERNEL_SIZES = frozenset({2, 3, 4, 5})
_SUPPORTED_ACTIVATIONS = frozenset({None, "silu", "swish"})
_BLOCK_T = 32
_BLOCK_T_BWD = 16
_BLOCK_D = 64
_MAX_BWD_SPLITS = 64


def fused_nemotron_h_causal_conv1d_enabled() -> bool:
    """Return whether the fused Triton Nemotron-H causal depthwise conv1d kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_NEMOTRON_H_CAUSAL_CONV1D", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def eager_nemotron_h_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference depthwise causal conv1d matching ``causal_conv1d_fn`` with optional ``seq_idx`` resets."""
    kernel_size = weight.shape[-1]
    x_w = x.to(weight.dtype)
    if seq_idx is None:
        out = F.conv1d(
            x_w,
            weight=weight.unsqueeze(1),
            bias=bias,
            padding=kernel_size - 1,
            groups=x.shape[1],
        )[:, :, : x.shape[-1]]
    else:
        if bias is None:
            acc = torch.zeros_like(x_w, dtype=torch.float32)
        else:
            acc = bias.float()[None, :, None].expand_as(x_w).clone()
        for k in range(kernel_size):
            w_k = weight[:, kernel_size - 1 - k].float()[None, :, None]
            if k == 0:
                acc = acc + x_w.float() * w_k
            else:
                same = (seq_idx[:, :-k] == seq_idx[:, k:]).unsqueeze(1)
                acc[:, :, k:] = acc[:, :, k:] + torch.where(same, x_w[:, :, :-k].float() * w_k, 0.0)
        out = acc.to(weight.dtype)
    if activation in ("silu", "swish"):
        out = F.silu(out)
    elif activation is not None:
        raise ValueError(f"Unsupported activation {activation!r}")
    return out.to(x.dtype)


def can_use_triton_nemotron_h_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    seq_idx: torch.Tensor | None = None,
) -> bool:
    """Return True when the fused Triton causal conv1d kernel can handle the given tensors."""
    if not (
        _HAS_TRITON
        and fused_nemotron_h_causal_conv1d_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(x)
        and _is_plain_cuda_tensor(weight)
    ):
        return False
    dev = x.device
    if weight.device != dev or x.dtype not in _TRITON_DTYPES or weight.dtype not in _TRITON_DTYPES:
        return False
    if x.ndim != 3 or weight.ndim != 2 or x.numel() == 0:
        return False
    bsz, channels, seq_len = x.shape
    if weight.shape[0] != channels or weight.shape[1] not in _SUPPORTED_KERNEL_SIZES:
        return False
    if activation not in _SUPPORTED_ACTIVATIONS:
        return False
    if bias is not None and (
        not _is_plain_cuda_tensor(bias)
        or bias.device != dev
        or bias.dtype not in _TRITON_DTYPES
        or bias.shape != (channels,)
    ):
        return False
    return not (
        seq_idx is not None
        and (
            not _is_plain_cuda_tensor(seq_idx)
            or seq_idx.device != dev
            or seq_idx.shape != (bsz, seq_len)
            or seq_idx.dtype.is_floating_point
            or seq_idx.dtype == torch.bool
        )
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["B", "S", "stride_xb", "stride_xd", "stride_xt", "stride_sb", "stride_st"])
    def _causal_conv1d_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        seq_idx_ptr,
        y_ptr,
        B,
        S,
        D,
        stride_xb,
        stride_xd,
        stride_xt,
        stride_wd,
        stride_wk,
        stride_sb,
        stride_st,
        stride_yb,
        stride_yt,
        stride_yd,
        K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bt = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        num_t = tl.cdiv(S, BLOCK_T)
        b = pid_bt // num_t
        pid_t = pid_bt - b * num_t
        t0 = pid_t * BLOCK_T

        offs_t = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
        valid_t = offs_t < S
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        valid_d = offs_d < D

        if HAS_SEQ_IDX:
            seg_t = tl.load(
                seq_idx_ptr + b * stride_sb + offs_t * stride_st,
                mask=valid_t,
                other=-1,
            ).to(tl.int32)
        else:
            seg_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

        if HAS_BIAS:
            bias_vec = tl.load(b_ptr + offs_d, mask=valid_d, other=0.0).to(tl.float32)
            acc = tl.broadcast_to(bias_vec[None, :], (BLOCK_T, BLOCK_D))
        else:
            acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)

        x_base = x_ptr + b * stride_xb
        for k in tl.static_range(K):
            w_col = K - 1 - k
            w_k = tl.load(
                w_ptr + offs_d * stride_wd + w_col * stride_wk,
                mask=valid_d,
                other=0.0,
            ).to(tl.float32)
            src_t = offs_t - k
            in_t = (src_t >= 0) & valid_t
            if HAS_SEQ_IDX:
                if k == 0:
                    tap_mask = valid_t
                else:
                    seg_s = tl.load(
                        seq_idx_ptr + b * stride_sb + src_t * stride_st,
                        mask=in_t,
                        other=-1,
                    ).to(tl.int32)
                    tap_mask = in_t & (seg_s == seg_t)
            else:
                tap_mask = in_t
            x_k = tl.load(
                x_base + offs_d[None, :] * stride_xd + src_t[:, None] * stride_xt,
                mask=tap_mask[:, None] & valid_d[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.where(tap_mask[:, None], x_k * w_k[None, :], 0.0)

        out = acc * tl.sigmoid(acc) if APPLY_SILU else acc

        tl.store(
            y_ptr + b * stride_yb + offs_t[:, None] * stride_yt + offs_d[None, :] * stride_yd,
            out.to(y_ptr.dtype.element_ty),
            mask=valid_t[:, None] & valid_d[None, :],
        )

    @triton.jit(
        do_not_specialize=[
            "B",
            "S",
            "N_SPLITS",
            "stride_xb",
            "stride_xd",
            "stride_xt",
            "stride_dyb",
            "stride_dyd",
            "stride_dyt",
            "stride_sb",
            "stride_st",
        ]
    )
    def _causal_conv1d_bwd_dv_dw_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        seq_idx_ptr,
        dy_ptr,
        dv_ptr,
        part_dw_ptr,
        part_db_ptr,
        B,
        S,
        D,
        N_SPLITS,
        stride_xb,
        stride_xd,
        stride_xt,
        stride_wd,
        stride_wk,
        stride_sb,
        stride_st,
        stride_dyb,
        stride_dyd,
        stride_dyt,
        stride_dvb,
        stride_dvt,
        stride_dvd,
        K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        WRITE_DV: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DBIAS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        split_id = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        valid_d = offs_d < D

        num_t = tl.cdiv(S, BLOCK_T)
        total_tiles = B * num_t
        base_tiles = total_tiles // N_SPLITS
        rem = total_tiles - base_tiles * N_SPLITS
        tile_start = split_id * base_tiles + tl.minimum(split_id, rem)
        tile_end = tile_start + base_tiles + tl.where(split_id < rem, 1, 0)

        w0 = tl.load(w_ptr + offs_d * stride_wd + 0 * stride_wk, mask=valid_d, other=0.0).to(tl.float32)
        w1 = (
            tl.load(w_ptr + offs_d * stride_wd + 1 * stride_wk, mask=valid_d, other=0.0).to(tl.float32)
            if K > 1
            else tl.zeros((BLOCK_D,), dtype=tl.float32)
        )
        w2 = (
            tl.load(w_ptr + offs_d * stride_wd + 2 * stride_wk, mask=valid_d, other=0.0).to(tl.float32)
            if K > 2
            else tl.zeros((BLOCK_D,), dtype=tl.float32)
        )
        w3 = (
            tl.load(w_ptr + offs_d * stride_wd + 3 * stride_wk, mask=valid_d, other=0.0).to(tl.float32)
            if K > 3
            else tl.zeros((BLOCK_D,), dtype=tl.float32)
        )
        w4 = (
            tl.load(w_ptr + offs_d * stride_wd + 4 * stride_wk, mask=valid_d, other=0.0).to(tl.float32)
            if K > 4
            else tl.zeros((BLOCK_D,), dtype=tl.float32)
        )
        bias_vec = (
            tl.load(b_ptr + offs_d, mask=valid_d, other=0.0).to(tl.float32)
            if HAS_BIAS
            else tl.zeros((BLOCK_D,), dtype=tl.float32)
        )

        dw0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw4 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        t_arange = tl.arange(0, BLOCK_T).to(tl.int64)
        for tile_idx in range(tile_start, tile_end):
            b = tile_idx // num_t
            pid_t = tile_idx - b * num_t
            offs_t = pid_t * BLOCK_T + t_arange
            valid_t = offs_t < S

            if HAS_SEQ_IDX:
                seg_t = tl.load(
                    seq_idx_ptr + b * stride_sb + offs_t * stride_st,
                    mask=valid_t,
                    other=-1,
                ).to(tl.int32)
            else:
                seg_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

            dy = tl.load(
                dy_ptr + b * stride_dyb + offs_d[None, :] * stride_dyd + offs_t[:, None] * stride_dyt,
                mask=valid_t[:, None] & valid_d[None, :],
                other=0.0,
            ).to(tl.float32)

            x_base = x_ptr + b * stride_xb
            if APPLY_SILU:
                v = (
                    tl.broadcast_to(bias_vec[None, :], (BLOCK_T, BLOCK_D))
                    if HAS_BIAS
                    else tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                )
                for k in tl.static_range(K):
                    w_col = K - 1 - k
                    w_k = w0 if w_col == 0 else (w1 if w_col == 1 else (w2 if w_col == 2 else (w3 if w_col == 3 else w4)))
                    src_t = offs_t - k
                    in_t = (src_t >= 0) & valid_t
                    if HAS_SEQ_IDX:
                        if k == 0:
                            tap_mask = valid_t
                        else:
                            seg_s = tl.load(
                                seq_idx_ptr + b * stride_sb + src_t * stride_st,
                                mask=in_t,
                                other=-1,
                            ).to(tl.int32)
                            tap_mask = in_t & (seg_s == seg_t)
                    else:
                        tap_mask = in_t
                    x_k = tl.load(
                        x_base + offs_d[None, :] * stride_xd + src_t[:, None] * stride_xt,
                        mask=tap_mask[:, None] & valid_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    v += tl.where(tap_mask[:, None], x_k * w_k[None, :], 0.0)
                sig = tl.sigmoid(v)
                dv = tl.where(valid_t[:, None], dy * (sig * (1.0 + v * (1.0 - sig))), 0.0)
            else:
                dv = tl.where(valid_t[:, None], dy, 0.0)

            if WRITE_DV:
                tl.store(
                    dv_ptr + b * stride_dvb + offs_t[:, None] * stride_dvt + offs_d[None, :] * stride_dvd,
                    dv,
                    mask=valid_t[:, None] & valid_d[None, :],
                )

            if NEEDS_DBIAS:
                db_acc += tl.sum(dv, axis=0)

            if NEEDS_DW:
                for k in tl.static_range(K):
                    w_col = K - 1 - k
                    src_t = offs_t - k
                    in_t = (src_t >= 0) & valid_t
                    if HAS_SEQ_IDX:
                        if k == 0:
                            tap_mask = valid_t
                        else:
                            seg_s = tl.load(
                                seq_idx_ptr + b * stride_sb + src_t * stride_st,
                                mask=in_t,
                                other=-1,
                            ).to(tl.int32)
                            tap_mask = in_t & (seg_s == seg_t)
                    else:
                        tap_mask = in_t
                    x_k = tl.load(
                        x_base + offs_d[None, :] * stride_xd + src_t[:, None] * stride_xt,
                        mask=tap_mask[:, None] & valid_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    contrib = tl.sum(tl.where(tap_mask[:, None], dv * x_k, 0.0), axis=0)
                    if w_col == 0:
                        dw0 += contrib
                    elif w_col == 1:
                        dw1 += contrib
                    elif w_col == 2:
                        dw2 += contrib
                    elif w_col == 3:
                        dw3 += contrib
                    else:
                        dw4 += contrib

        if NEEDS_DW:
            base_pw = split_id * K * D
            tl.store(part_dw_ptr + base_pw + 0 * D + offs_d, dw0, mask=valid_d)
            if K > 1:
                tl.store(part_dw_ptr + base_pw + 1 * D + offs_d, dw1, mask=valid_d)
            if K > 2:
                tl.store(part_dw_ptr + base_pw + 2 * D + offs_d, dw2, mask=valid_d)
            if K > 3:
                tl.store(part_dw_ptr + base_pw + 3 * D + offs_d, dw3, mask=valid_d)
            if K > 4:
                tl.store(part_dw_ptr + base_pw + 4 * D + offs_d, dw4, mask=valid_d)
        if NEEDS_DBIAS:
            tl.store(part_db_ptr + split_id * D + offs_d, db_acc, mask=valid_d)

    @triton.jit(do_not_specialize=["B", "S", "stride_sb", "stride_st"])
    def _causal_conv1d_bwd_dx_kernel(
        dv_ptr,
        w_ptr,
        seq_idx_ptr,
        dx_ptr,
        B,
        S,
        D,
        stride_dvb,
        stride_dvt,
        stride_dvd,
        stride_wd,
        stride_wk,
        stride_sb,
        stride_st,
        stride_dxb,
        stride_dxt,
        stride_dxd,
        K: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bt = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        num_t = tl.cdiv(S, BLOCK_T)
        b = pid_bt // num_t
        pid_t = pid_bt - b * num_t
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        valid_t = offs_t < S
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        valid_d = offs_d < D

        if HAS_SEQ_IDX:
            seg_t = tl.load(
                seq_idx_ptr + b * stride_sb + offs_t * stride_st,
                mask=valid_t,
                other=-1,
            ).to(tl.int32)
        else:
            seg_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

        acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        dv_base = dv_ptr + b * stride_dvb
        for k in tl.static_range(K):
            w_col = K - 1 - k
            w_k = tl.load(
                w_ptr + offs_d * stride_wd + w_col * stride_wk,
                mask=valid_d,
                other=0.0,
            ).to(tl.float32)
            fut_t = offs_t + k
            in_t = (fut_t < S) & valid_t
            if HAS_SEQ_IDX:
                if k == 0:
                    tap_mask = valid_t
                else:
                    seg_f = tl.load(
                        seq_idx_ptr + b * stride_sb + fut_t * stride_st,
                        mask=in_t,
                        other=-1,
                    ).to(tl.int32)
                    tap_mask = in_t & (seg_f == seg_t)
            else:
                tap_mask = in_t
            dv_k = tl.load(
                dv_base + fut_t[:, None] * stride_dvt + offs_d[None, :] * stride_dvd,
                mask=tap_mask[:, None] & valid_d[None, :],
                other=0.0,
            )
            acc += tl.where(tap_mask[:, None], dv_k * w_k[None, :], 0.0)

        tl.store(
            dx_ptr + b * stride_dxb + offs_t[:, None] * stride_dxt + offs_d[None, :] * stride_dxd,
            acc.to(dx_ptr.dtype.element_ty),
            mask=valid_t[:, None] & valid_d[None, :],
        )

    @triton.jit(do_not_specialize=["N_SPLITS"])
    def _causal_conv1d_reduce_dw_db_kernel(
        part_dw_ptr,
        part_db_ptr,
        dw_ptr,
        db_ptr,
        N_SPLITS,
        D,
        K: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DBIAS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_d = tl.program_id(0).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        valid_d = offs_d < D

        if NEEDS_DW:
            for k in tl.static_range(K):
                acc_w = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for sp in range(0, N_SPLITS):
                    acc_w += tl.load(
                        part_dw_ptr + (sp * K + k) * D + offs_d,
                        mask=valid_d,
                        other=0.0,
                    )
                tl.store(dw_ptr + offs_d * K + k, acc_w.to(dw_ptr.dtype.element_ty), mask=valid_d)

        if NEEDS_DBIAS:
            acc_b = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for sp in range(0, N_SPLITS):
                acc_b += tl.load(part_db_ptr + sp * D + offs_d, mask=valid_d, other=0.0)
            tl.store(db_ptr + offs_d, acc_b.to(db_ptr.dtype.element_ty), mask=valid_d)


class _NemotronCausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        apply_silu: bool,
        seq_idx: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, channels, seq_len = x.shape
        kernel_size = int(weight.shape[1])
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        b_c = None if bias is None else (bias if bias.is_contiguous() else bias.contiguous())
        has_seq = seq_idx is not None
        seq_c = seq_idx if seq_idx is not None else x

        # Allocate channel-last [B, S, D] so returning .transpose(1, 2) keeps stride_d == 1 for NemotronHMamba2Mixer.
        y_bsd = torch.empty((bsz, seq_len, channels), device=x.device, dtype=x.dtype)
        if bsz > 0 and seq_len > 0 and channels > 0:
            num_t = triton.cdiv(seq_len, _BLOCK_T)
            grid = (bsz * num_t, triton.cdiv(channels, _BLOCK_D))
            with torch.autocast(device_type=x.device.type, enabled=False):
                _causal_conv1d_fwd_kernel[grid](
                    x,
                    w_c,
                    b_c if b_c is not None else w_c,
                    seq_c,
                    y_bsd,
                    bsz,
                    seq_len,
                    channels,
                    x.stride(0),
                    x.stride(1),
                    x.stride(2),
                    w_c.stride(0),
                    w_c.stride(1),
                    seq_idx.stride(0) if has_seq else 0,
                    seq_idx.stride(1) if has_seq else 0,
                    y_bsd.stride(0),
                    y_bsd.stride(1),
                    y_bsd.stride(2),
                    K=kernel_size,
                    HAS_BIAS=b_c is not None,
                    APPLY_SILU=apply_silu,
                    HAS_SEQ_IDX=has_seq,
                    BLOCK_T=_BLOCK_T,
                    BLOCK_D=_BLOCK_D,
                    num_warps=4,
                    num_stages=1,
                )

        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(x, w_c, b_c, seq_idx)
        ctx.apply_silu = bool(apply_silu)
        ctx.has_bias = b_c is not None
        ctx.has_seq = has_seq
        return y_bsd.transpose(1, 2)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        needs_dx, needs_dw, needs_db = ctx.needs_input_grad[:3]
        needs_db = bool(needs_db and ctx.has_bias)
        if not (needs_dx or needs_dw or needs_db):
            return None, None, None, None, None

        x, w_c, b_c, seq_idx = ctx.saved_tensors
        bsz, channels, seq_len = x.shape
        kernel_size = int(w_c.shape[1])
        has_seq = ctx.has_seq
        seq_c = seq_idx if has_seq else x

        dx_out = None
        dw_out = None
        db_out = None
        if bsz == 0 or seq_len == 0 or channels == 0:
            if needs_dx:
                dx_out = torch.zeros((bsz, seq_len, channels), device=x.device, dtype=x.dtype).transpose(1, 2)
            if needs_dw:
                dw_out = torch.zeros_like(w_c)
            if needs_db:
                db_out = torch.zeros_like(b_c)
            return dx_out, dw_out, db_out, None, None

        num_t = triton.cdiv(seq_len, _BLOCK_T_BWD)
        total_tiles = bsz * num_t
        n_splits = min(_MAX_BWD_SPLITS, total_tiles)
        dv_bsd = (
            torch.empty((bsz, seq_len, channels), device=x.device, dtype=torch.float32)
            if needs_dx
            else x.new_empty((1, 1, 1), dtype=torch.float32)
        )
        part_dw = (
            torch.empty((n_splits, kernel_size, channels), device=x.device, dtype=torch.float32)
            if needs_dw
            else dv_bsd
        )
        part_db = (
            torch.empty((n_splits, channels), device=x.device, dtype=torch.float32)
            if needs_db
            else dv_bsd
        )

        with torch.autocast(device_type=x.device.type, enabled=False):
            _causal_conv1d_bwd_dv_dw_kernel[(n_splits, triton.cdiv(channels, _BLOCK_D))](
                x,
                w_c,
                b_c if b_c is not None else w_c,
                seq_c,
                dy,
                dv_bsd,
                part_dw,
                part_db,
                bsz,
                seq_len,
                channels,
                n_splits,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                w_c.stride(0),
                w_c.stride(1),
                seq_idx.stride(0) if has_seq else 0,
                seq_idx.stride(1) if has_seq else 0,
                dy.stride(0),
                dy.stride(1),
                dy.stride(2),
                dv_bsd.stride(0) if needs_dx else 0,
                dv_bsd.stride(1) if needs_dx else 0,
                dv_bsd.stride(2) if needs_dx else 0,
                K=kernel_size,
                HAS_BIAS=b_c is not None,
                APPLY_SILU=ctx.apply_silu,
                HAS_SEQ_IDX=has_seq,
                WRITE_DV=needs_dx,
                NEEDS_DW=needs_dw,
                NEEDS_DBIAS=needs_db,
                BLOCK_T=_BLOCK_T_BWD,
                BLOCK_D=_BLOCK_D,
                num_warps=4,
                num_stages=1,
            )

            if needs_dx:
                dx_bsd = torch.empty((bsz, seq_len, channels), device=x.device, dtype=x.dtype)
                _causal_conv1d_bwd_dx_kernel[(total_tiles, triton.cdiv(channels, _BLOCK_D))](
                    dv_bsd,
                    w_c,
                    seq_c,
                    dx_bsd,
                    bsz,
                    seq_len,
                    channels,
                    dv_bsd.stride(0),
                    dv_bsd.stride(1),
                    dv_bsd.stride(2),
                    w_c.stride(0),
                    w_c.stride(1),
                    seq_idx.stride(0) if has_seq else 0,
                    seq_idx.stride(1) if has_seq else 0,
                    dx_bsd.stride(0),
                    dx_bsd.stride(1),
                    dx_bsd.stride(2),
                    K=kernel_size,
                    HAS_SEQ_IDX=has_seq,
                    BLOCK_T=_BLOCK_T_BWD,
                    BLOCK_D=_BLOCK_D,
                    num_warps=4,
                    num_stages=1,
                )
                dx_out = dx_bsd.transpose(1, 2)

            if needs_dw or needs_db:
                dw_buf = torch.empty_like(w_c) if needs_dw else w_c
                db_buf = torch.empty_like(b_c) if needs_db else w_c
                _causal_conv1d_reduce_dw_db_kernel[(triton.cdiv(channels, _BLOCK_D),)](
                    part_dw,
                    part_db,
                    dw_buf,
                    db_buf,
                    n_splits,
                    channels,
                    K=kernel_size,
                    NEEDS_DW=needs_dw,
                    NEEDS_DBIAS=needs_db,
                    BLOCK_D=_BLOCK_D,
                    num_warps=4,
                    num_stages=1,
                )
                if needs_dw:
                    dw_out = dw_buf
                if needs_db:
                    db_out = db_buf

        return dx_out, dw_out, db_out, None, None


def _run_triton_nemotron_h_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    apply_silu = activation in ("silu", "swish")
    return _NemotronCausalConv1dFn.apply(x, weight, bias, apply_silu, seq_idx)


def fused_nemotron_h_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute causal depthwise conv1d + optional SiLU via Triton on CUDA when enabled, else eager."""
    if not can_use_triton_nemotron_h_causal_conv1d(x, weight, bias=bias, activation=activation, seq_idx=seq_idx):
        return eager_nemotron_h_causal_conv1d(x, weight, bias=bias, activation=activation, seq_idx=seq_idx)
    return _run_triton_nemotron_h_causal_conv1d(x, weight, bias=bias, activation=activation, seq_idx=seq_idx)
