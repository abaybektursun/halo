# Copyright 2026 Halo Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused zero-spill, atomic-free Triton sink-scaling + ``transpose(1, 2)`` epilogue for Inkling-2 FlexAttention.

Replaces the 4-pass eager tail::

    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(out.dtype)
    return out.transpose(1, 2).contiguous()

with a single coalesced Triton pass in both forward and backward, reading non-contiguous ``sinks`` directly."""

from __future__ import annotations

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

__all__ = [
    "eager_sink_scale_transpose",
    "fused_sink_scale_transpose",
    "fused_sink_scale_transpose_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_MAX_FUSED_HEAD_DIM = 256


def fused_sink_scale_transpose_enabled() -> bool:
    return fused_kernel_enabled("HALO_FUSED_SINK_TRANSPOSE", True)


def eager_sink_scale_transpose(
    out: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
) -> torch.Tensor:
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    scaled = (out.float() * sink_share.unsqueeze(-1)).to(out.dtype)
    return scaled.transpose(1, 2).contiguous()


def _can_use_triton_sink_transpose(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and fused_sink_scale_transpose_enabled()
        and not torch.compiler.is_compiling()
        and out.is_cuda
        and lse.is_cuda
        and sinks.is_cuda
        and type(out) is torch.Tensor
        and type(lse) is torch.Tensor
        and type(sinks) is torch.Tensor
        and out.device == lse.device == sinks.device
        and out.ndim == 4
        and lse.ndim == 3
        and sinks.ndim == 4
        and sinks.shape[-1] == 1
        and out.shape[:3] == lse.shape == sinks.shape[:3]
        and out.numel() > 0
        and out.shape[-1] <= _MAX_FUSED_HEAD_DIM
        and out.stride(-1) == 1
        and out.dtype in _TRITON_DTYPES
        and lse.dtype in _TRITON_DTYPES
        and sinks.dtype in _TRITON_DTYPES
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["B", "S"])
    def _sink_scale_transpose_fwd_k(
        out_ptr,
        lse_ptr,
        sinks_ptr,
        y_ptr,
        B,
        H: tl.constexpr,
        S,
        D: tl.constexpr,
        stride_ob,
        stride_oh,
        stride_os,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_sb,
        stride_sh,
        stride_ss,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        sb = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh % H
        offs_s = sb * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, BLOCK_D)
        ms = offs_s < S
        md = offs_d < D
        m2 = ms[:, None] & md[None, :]

        lse_v = tl.load(
            lse_ptr + b * stride_lb + h * stride_lh + offs_s * stride_ls,
            mask=ms,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        sink_v = tl.load(
            sinks_ptr + b * stride_sb + h * stride_sh + offs_s * stride_ss,
            mask=ms,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        share = tl.sigmoid(lse_v - sink_v)

        o_ptrs = out_ptr + b * stride_ob + h * stride_oh + offs_s[:, None] * stride_os + offs_d[None, :]
        o_v = tl.load(o_ptrs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
        y_v = o_v * share[:, None]

        # Contiguous [B, S, H, D] destination
        y_ptrs = y_ptr + ((b * S + offs_s[:, None]) * H + h) * D + offs_d[None, :]
        tl.store(y_ptrs, y_v.to(y_ptr.dtype.element_ty), mask=m2, eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["B", "S"])
    def _sink_scale_transpose_bwd_k(
        dy_ptr,
        out_ptr,
        lse_ptr,
        sinks_ptr,
        dout_ptr,
        dlse_ptr,
        dsinks_ptr,
        B,
        H: tl.constexpr,
        S,
        D: tl.constexpr,
        stride_dyb,
        stride_dys,
        stride_dyh,
        stride_ob,
        stride_oh,
        stride_os,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_sb,
        stride_sh,
        stride_ss,
        NEED_OUT: tl.constexpr,
        NEED_LSE: tl.constexpr,
        NEED_SINKS: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        sb = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh % H
        offs_s = sb * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, BLOCK_D)
        ms = offs_s < S
        md = offs_d < D
        m2 = ms[:, None] & md[None, :]

        lse_v = tl.load(
            lse_ptr + b * stride_lb + h * stride_lh + offs_s * stride_ls,
            mask=ms,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        sink_v = tl.load(
            sinks_ptr + b * stride_sb + h * stride_sh + offs_s * stride_ss,
            mask=ms,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        share = tl.sigmoid(lse_v - sink_v)

        dy_ptrs = dy_ptr + b * stride_dyb + offs_s[:, None] * stride_dys + h * stride_dyh + offs_d[None, :]
        dy_v = tl.load(dy_ptrs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)

        if NEED_OUT:
            dout_ptrs = dout_ptr + ((b * H + h) * S + offs_s[:, None]) * D + offs_d[None, :]
            tl.store(dout_ptrs, (dy_v * share[:, None]).to(dout_ptr.dtype.element_ty), mask=m2, eviction_policy="evict_first")

        if NEED_LSE or NEED_SINKS:
            o_ptrs = out_ptr + b * stride_ob + h * stride_oh + offs_s[:, None] * stride_os + offs_d[None, :]
            o_v = tl.load(o_ptrs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dot = tl.sum(dy_v * o_v, axis=1)
            d_arg = tl.where(share == 0.0, 0.0, dot * share * (1.0 - share))
            bhs_offs = (b * H + h) * S + offs_s
            if NEED_LSE:
                tl.store(dlse_ptr + bhs_offs, d_arg, mask=ms)
            if NEED_SINKS:
                tl.store(dsinks_ptr + bhs_offs, (-d_arg).to(dsinks_ptr.dtype.element_ty), mask=ms)


def _select_block_s(d: int) -> tuple[int, int]:
    bd = max(16, triton.next_power_of_2(d))
    block_s = 8 if bd <= 128 else 4
    return block_s, bd


def _launch_fwd(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    b, h, s, d = out.shape
    block_s, bd = _select_block_s(d)
    y = torch.empty((b, s, h, d), device=out.device, dtype=out.dtype)
    grid = (b * h, triton.cdiv(s, block_s))
    _sink_scale_transpose_fwd_k[grid](
        out,
        lse,
        sinks,
        y,
        b,
        h,
        s,
        d,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        lse.stride(2),
        sinks.stride(0),
        sinks.stride(1),
        sinks.stride(2),
        BLOCK_S=block_s,
        BLOCK_D=bd,
        num_warps=4,
    )
    return y


class _FusedSinkScaleTransposeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=out.device.type, enabled=False):
            y = _launch_fwd(out, lse, sinks)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(out, lse, sinks)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor):
        need_out, need_lse, need_sinks = ctx.needs_input_grad
        if not (need_out or need_lse or need_sinks):
            return None, None, None
        out, lse, sinks = ctx.saved_tensors
        b, h, s, d = out.shape
        block_s, bd = _select_block_s(d)
        with torch.autocast(device_type=out.device.type, enabled=False):
            dy = grad_y if grad_y.stride(-1) == 1 else grad_y.contiguous()
            dout = torch.empty((b, h, s, d), device=out.device, dtype=out.dtype) if need_out else out
            dlse = torch.empty((b, h, s), device=lse.device, dtype=torch.float32) if need_lse else lse
            dsinks = torch.empty((b, h, s, 1), device=sinks.device, dtype=sinks.dtype) if need_sinks else sinks
            grid = (b * h, triton.cdiv(s, block_s))
            _sink_scale_transpose_bwd_k[grid](
                dy,
                out,
                lse,
                sinks,
                dout,
                dlse,
                dsinks,
                b,
                h,
                s,
                d,
                dy.stride(0),
                dy.stride(1),
                dy.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                sinks.stride(0),
                sinks.stride(1),
                sinks.stride(2),
                NEED_OUT=bool(need_out),
                NEED_LSE=bool(need_lse),
                NEED_SINKS=bool(need_sinks),
                BLOCK_S=block_s,
                BLOCK_D=bd,
                num_warps=4,
            )
        return (
            dout if need_out else None,
            dlse.to(lse.dtype) if need_lse else None,
            dsinks if need_sinks else None,
        )


def fused_sink_scale_transpose(
    out: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
) -> torch.Tensor:
    """Compute ``(out.float() * sigmoid(lse - sinks.squeeze(-1).float())).to(out.dtype).transpose(1, 2).contiguous()``."""
    if not _can_use_triton_sink_transpose(out, lse, sinks):
        return eager_sink_scale_transpose(out, lse, sinks)
    if torch.is_grad_enabled() and (out.requires_grad or lse.requires_grad or sinks.requires_grad):
        return _FusedSinkScaleTransposeFn.apply(out, lse, sinks)
    with torch.autocast(device_type=out.device.type, enabled=False):
        return _launch_fwd(out, lse, sinks)
