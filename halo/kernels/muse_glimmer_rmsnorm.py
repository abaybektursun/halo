"""Fused zero-spill, atomic-free Triton RMSNorm for Muse Glimmer.

Supports both Gemma-style ``(1 + w)`` centered sandwich RMSNorm (``MuseGlimmerTextCenteredRMSNorm``, ``offset=1.0``)
and standard/weightless RMSNorm (``MuseGlimmerRMSNorm``, ``offset=0.0``), plus optional fused residual addition
(``residual + rmsnorm(x)``) to eliminate 104 full-hidden-state residual roundtrips across Muse Glimmer's 52 layers.
Default-on via ``HALO_FUSED_MUSE_GLIMMER_RMSNORM`` (set ``=0`` to opt out).
"""

from __future__ import annotations

import functools
import math
import os

import torch
from torch.autograd.function import once_differentiable

from halo.env import env_flag

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

__all__ = [
    "eager_muse_glimmer_rmsnorm",
    "fused_muse_glimmer_rmsnorm",
    "fused_muse_glimmer_rmsnorm_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SINGLE_PASS_MAX_D = 2048
_MULTI_PASS_BLOCK_D = 1024
_REDUCE_BLOCK_C = 64
_REDUCE_BLOCK_D = 128


def fused_muse_glimmer_rmsnorm_enabled() -> bool:
    """Return whether the fused Triton Muse Glimmer RMSNorm kernel is enabled."""
    return env_flag("HALO_FUSED_MUSE_GLIMMER_RMSNORM", True)


_TRITON_INTERPRET_ACTIVE = bool(_HAS_TRITON and os.environ.get("TRITON_INTERPRET") == "1")


def _triton_interpret_enabled() -> bool:
    return _TRITON_INTERPRET_ACTIVE and os.environ.get("TRITON_INTERPRET") == "1"


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor)


@functools.lru_cache(maxsize=16)
def _device_num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _get_num_sms(device: torch.device) -> int:
    if device.type != "cuda":
        return 1
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _device_num_sms(idx)


def eager_muse_glimmer_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    offset: float = 0.0,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact fp32 reference matching ``MuseGlimmerTextCenteredRMSNorm`` / ``MuseGlimmerRMSNorm`` (+ optional residual)."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    if weight is not None:
        w = weight.float()
        if offset != 0.0:
            w = float(offset) + w
        out = out * w
    out = out.type_as(x)
    if residual is not None:
        out = residual + out
    return out


def _can_use_triton_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    residual: torch.Tensor | None,
    eps: float,
    offset: float,
) -> bool:
    if not (
        _HAS_TRITON
        and fused_muse_glimmer_rmsnorm_enabled()
        and (x.is_cuda or _triton_interpret_enabled())
        and not torch.compiler.is_compiling()
        and _is_plain_tensor(x)
        and x.ndim >= 1
        and x.shape[-1] > 0
        and x.dtype in _TRITON_DTYPES
        and math.isfinite(eps)
        and eps > 0.0
        and math.isfinite(offset)
    ):
        return False
    if weight is not None and not (
        _is_plain_tensor(weight)
        and weight.device == x.device
        and weight.dtype in _TRITON_DTYPES
        and weight.shape == (x.shape[-1],)
    ):
        return False
    return not (
        residual is not None
        and not (
            _is_plain_tensor(residual)
            and residual.device == x.device
            and residual.dtype in _TRITON_DTYPES
            and residual.shape == x.shape
        )
    )


def _pick_block_d(D: int) -> tuple[int, bool, int]:
    if D <= _SINGLE_PASS_MAX_D:
        block_d = max(128, triton.next_power_of_2(D))
        num_warps = 8 if block_d >= 2048 else (4 if block_d >= 512 else 2)
        return block_d, True, num_warps
    return 2048, False, 8


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M"])
    def _rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        res_ptr,
        out_ptr,
        rstd_ptr,
        stride_x,
        stride_res,
        stride_out,
        M,
        eps,
        offset,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        row64 = row.to(tl.int64)
        x_row = x_ptr + row64 * stride_x
        out_row = out_ptr + row64 * stride_out
        if HAS_RESIDUAL:
            res_row = res_ptr + row64 * stride_res
        inv_D = 1.0 / D

        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) * inv_D
            rstd = tl.rsqrt(mean_sq + eps)
            if SAVE_RSTD:
                tl.store(rstd_ptr + row64, rstd)
            y = x * rstd
            if HAS_WEIGHT:
                w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_OFFSET:
                    w = offset + w
                y = y * w
            if HAS_RESIDUAL:
                r = tl.load(res_row + cols, mask=mask, other=0.0).to(tl.float32)
                y = r + y.to(out_ptr.dtype.element_ty).to(tl.float32)
            tl.store(out_row + cols, y.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            sum_sq = tl.full([], 0.0, dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cols = tl.max_contiguous(tl.multiple_of(cols, 16), 16)
                mask = cols < D
                x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                sum_sq += tl.sum(x * x, axis=0)
            rstd = tl.rsqrt(sum_sq * inv_D + eps)
            if SAVE_RSTD:
                tl.store(rstd_ptr + row64, rstd)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cols = tl.max_contiguous(tl.multiple_of(cols, 16), 16)
                mask = cols < D
                x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                y = x * rstd
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                    if HAS_OFFSET:
                        w = offset + w
                    y = y * w
                if HAS_RESIDUAL:
                    r = tl.load(res_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    y = r + y.to(out_ptr.dtype.element_ty).to(tl.float32)
                tl.store(out_row + cols, y.to(out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["M"])
    def _rmsnorm_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        stride_dy,
        stride_x,
        stride_dx,
        M,
        offset,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
    ):
        """Fast 1-CTA-per-row backward for ``dx`` when weight is frozen (LoRA SFT) or weightless."""
        row = tl.program_id(0)
        if row >= M:
            return
        row64 = row.to(tl.int64)
        dy_row = dy_ptr + row64 * stride_dy
        x_row = x_ptr + row64 * stride_x
        dx_row = dx_ptr + row64 * stride_dx
        rstd = tl.load(rstd_ptr + row64)
        inv_D = 1.0 / D

        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_row + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_OFFSET:
                    w = offset + w
                m = dy * w
            else:
                m = dy
            x_hat = x * rstd
            c = tl.sum(m * x_hat, axis=0) * inv_D
            dx = rstd * (m - x_hat * c)
            tl.store(dx_row + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        else:
            dot = tl.full([], 0.0, dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cols = tl.max_contiguous(tl.multiple_of(cols, 16), 16)
                mask = cols < D
                x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                dy = tl.load(dy_row + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                    if HAS_OFFSET:
                        w = offset + w
                    m = dy * w
                else:
                    m = dy
                dot += tl.sum(m * (x * rstd), axis=0)
            c = dot * inv_D
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cols = tl.max_contiguous(tl.multiple_of(cols, 16), 16)
                mask = cols < D
                x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dy = tl.load(dy_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                    if HAS_OFFSET:
                        w = offset + w
                    m = dy * w
                else:
                    m = dy
                x_hat = x * rstd
                dx = rstd * (m - x_hat * c)
                tl.store(dx_row + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["M"])
    def _rmsnorm_bwd_dx_dw_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        part_dw_ptr,
        stride_dy,
        stride_x,
        stride_dx,
        M,
        offset,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        HAS_OFFSET: tl.constexpr,
        NEED_DX: tl.constexpr,
    ):
        """Atomic-free persistent-CTA backward producing ``dx`` and per-CTA partial ``dw``."""
        pid = tl.program_id(0)
        n_programs = tl.num_programs(0)
        part_row = part_dw_ptr + pid.to(tl.int64) * D
        inv_D = 1.0 / D

        if SINGLE_PASS:
            cols = tl.arange(0, BLOCK_D)
            mask = cols < D
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_OFFSET:
                w = offset + w
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            for row in range(pid, M, n_programs):
                row64 = tl.cast(row, tl.int64)
                x = tl.load(x_ptr + row64 * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + row64 * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row64)
                x_hat = x * rstd
                dw_acc += dy * x_hat
                if NEED_DX:
                    m = dy * w
                    c = tl.sum(m * x_hat, axis=0) * inv_D
                    dx = rstd * (m - x_hat * c)
                    tl.store(dx_ptr + row64 * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            tl.store(part_row + cols, dw_acc, mask=mask)
        else:
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                tl.store(part_row + cols, tl.zeros([BLOCK_D], dtype=tl.float32), mask=cols < D)

            for row in range(pid, M, n_programs):
                row64 = tl.cast(row, tl.int64)
                x_row = x_ptr + row64 * stride_x
                dy_row = dy_ptr + row64 * stride_dy
                rstd = tl.load(rstd_ptr + row64)

                if NEED_DX:
                    dot = tl.full([], 0.0, dtype=tl.float32)
                    for d0 in range(0, D, BLOCK_D):
                        cols = d0 + tl.arange(0, BLOCK_D)
                        mask = cols < D
                        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                        dy = tl.load(dy_row + cols, mask=mask, other=0.0).to(tl.float32)
                        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                        if HAS_OFFSET:
                            w = offset + w
                        x_hat = x * rstd
                        dot += tl.sum((dy * w) * x_hat, axis=0)
                        prev = tl.load(part_row + cols, mask=mask, other=0.0)
                        tl.store(part_row + cols, prev + dy * x_hat, mask=mask)
                    c = dot * inv_D
                    dx_row = dx_ptr + row64 * stride_dx
                    for d0 in range(0, D, BLOCK_D):
                        cols = d0 + tl.arange(0, BLOCK_D)
                        mask = cols < D
                        x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                        dy = tl.load(dy_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                        if HAS_OFFSET:
                            w = offset + w
                        x_hat = x * rstd
                        dx = rstd * (dy * w - x_hat * c)
                        tl.store(dx_row + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
                else:
                    for d0 in range(0, D, BLOCK_D):
                        cols = d0 + tl.arange(0, BLOCK_D)
                        mask = cols < D
                        x = tl.load(x_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                        dy = tl.load(dy_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                        prev = tl.load(part_row + cols, mask=mask, other=0.0)
                        tl.store(part_row + cols, prev + dy * (x * rstd), mask=mask)

    @triton.jit(do_not_specialize=["NB"])
    def _rmsnorm_reduce_dw_kernel(
        part_dw_ptr,
        dw_ptr,
        NB,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        cols = tl.program_id(0) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = cols < D
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for c0 in range(0, NB, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C)
            mask_c = offs_c < NB
            vals = tl.load(
                part_dw_ptr + offs_c[:, None].to(tl.int64) * D + cols[None, :],
                mask=mask_c[:, None] & mask_d[None, :],
                other=0.0,
            )
            acc += tl.sum(vals, axis=0)
        tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=mask_d)


def _as_2d_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


class _MuseGlimmerRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        residual: torch.Tensor | None,
        eps: float,
        offset: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2d = _as_2d_rows(x)
        M = x2d.shape[0]
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1] and weight is not None)
        save_rstd = need_x or need_w

        with torch.autocast(device_type=x.device.type, enabled=False):
            w_c = None if weight is None else weight.contiguous()
            r2d = None if residual is None else _as_2d_rows(residual)
            out2d = torch.empty((M, D), device=x.device, dtype=x.dtype)
            rstd = torch.empty((M,), device=x.device, dtype=torch.float32) if save_rstd else out2d
            if M > 0:
                block_d, single_pass, num_warps = _pick_block_d(D)
                _rmsnorm_fwd_kernel[(M,)](
                    x2d,
                    w_c if w_c is not None else x2d,
                    r2d if r2d is not None else x2d,
                    out2d,
                    rstd,
                    x2d.stride(0),
                    r2d.stride(0) if r2d is not None else 0,
                    out2d.stride(0),
                    M,
                    float(eps),
                    float(offset),
                    D=D,
                    BLOCK_D=block_d,
                    SINGLE_PASS=single_pass,
                    HAS_WEIGHT=(w_c is not None),
                    HAS_OFFSET=(offset != 0.0),
                    HAS_RESIDUAL=(r2d is not None),
                    SAVE_RSTD=save_rstd,
                    num_warps=num_warps,
                    num_stages=1,
                )

        if save_rstd:
            ctx.save_for_backward(x2d, rstd, w_c if w_c is not None else x.new_empty(0))
        else:
            ctx.save_for_backward()
        ctx.orig_shape = orig_shape
        ctx.offset = float(offset)
        ctx.has_weight = weight is not None
        ctx.has_residual = residual is not None
        ctx.weight_dtype = weight.dtype if weight is not None else x.dtype
        ctx.x_dtype = x.dtype
        ctx.res_dtype = residual.dtype if residual is not None else x.dtype
        return out2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1] and ctx.has_weight)
        need_res = bool(ctx.needs_input_grad[2] and ctx.has_residual)
        grad_res = None
        if need_res:
            grad_res = grad_output if grad_output.dtype == ctx.res_dtype else grad_output.to(ctx.res_dtype)
        if not (need_x or need_w):
            return None, None, grad_res, None, None

        x2d, rstd, w_saved = ctx.saved_tensors
        M, D = x2d.shape
        with torch.autocast(device_type=x2d.device.type, enabled=False):
            if M == 0:
                dx = torch.zeros(ctx.orig_shape, device=x2d.device, dtype=ctx.x_dtype) if need_x else None
                dw = torch.zeros((D,), device=x2d.device, dtype=ctx.weight_dtype) if need_w else None
                return dx, dw, grad_res, None, None

            dy2d = _as_2d_rows(grad_output)
            dx2d = torch.empty((M, D), device=x2d.device, dtype=ctx.x_dtype) if need_x else dy2d
            block_d, single_pass, num_warps = _pick_block_d(D)

            if not need_w:
                _rmsnorm_bwd_dx_kernel[(M,)](
                    dy2d,
                    x2d,
                    w_saved if ctx.has_weight else x2d,
                    rstd,
                    dx2d,
                    dy2d.stride(0),
                    x2d.stride(0),
                    dx2d.stride(0),
                    M,
                    ctx.offset,
                    D=D,
                    BLOCK_D=block_d,
                    SINGLE_PASS=single_pass,
                    HAS_WEIGHT=ctx.has_weight,
                    HAS_OFFSET=(ctx.offset != 0.0),
                    num_warps=num_warps,
                    num_stages=1,
                )
                dw = None
            else:
                num_sms = _get_num_sms(x2d.device)
                n_programs = min(M, max(1, num_sms * 4))
                part_dw = torch.empty((n_programs, D), device=x2d.device, dtype=torch.float32)
                _rmsnorm_bwd_dx_dw_kernel[(n_programs,)](
                    dy2d,
                    x2d,
                    w_saved,
                    rstd,
                    dx2d,
                    part_dw,
                    dy2d.stride(0),
                    x2d.stride(0),
                    dx2d.stride(0),
                    M,
                    ctx.offset,
                    D=D,
                    BLOCK_D=block_d,
                    SINGLE_PASS=single_pass,
                    HAS_OFFSET=(ctx.offset != 0.0),
                    NEED_DX=need_x,
                    num_warps=num_warps,
                    num_stages=1,
                )
                dw = torch.empty((D,), device=x2d.device, dtype=ctx.weight_dtype)
                _rmsnorm_reduce_dw_kernel[(triton.cdiv(D, _REDUCE_BLOCK_D),)](
                    part_dw,
                    dw,
                    n_programs,
                    D=D,
                    BLOCK_D=_REDUCE_BLOCK_D,
                    BLOCK_C=_REDUCE_BLOCK_C,
                    num_warps=4,
                    num_stages=1,
                )

        dx_out = dx2d.view(ctx.orig_shape) if need_x else None
        return dx_out, dw, grad_res, None, None


def fused_muse_glimmer_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    offset: float = 0.0,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Muse Glimmer RMSNorm (optionally centered ``1 + w`` and fused with ``+ residual``)."""
    eps_f = float(eps)
    offset_f = float(offset)
    if not _can_use_triton_rmsnorm(x, weight, residual, eps_f, offset_f):
        return eager_muse_glimmer_rmsnorm(x, weight, eps_f, offset=offset_f, residual=residual)
    return _MuseGlimmerRMSNormFn.apply(x, weight, residual, eps_f, offset_f)
