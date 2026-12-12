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

"""Fused zero-spill Triton dilated causal short-conv + SiLU kernel with exact ``0.0`` cross-document bleed,
default-on via ``HALO_FUSED_DOC_SHORT_CONV`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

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
    "eager_doc_short_conv",
    "fused_doc_short_conv",
    "fused_doc_short_conv_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_MAX_TRITON_KERNEL_SIZE = 16


def fused_doc_short_conv_enabled() -> bool:
    """Return whether the fused Triton document-isolated dilated short-conv kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_DOC_SHORT_CONV", True)


def eager_doc_short_conv(
    hidden_states: torch.Tensor,
    conv_weight: torch.Tensor,
    starts: torch.Tensor | None = None,
    *,
    dilation: int = 1,
) -> torch.Tensor:
    """Exact fp32-accumulated reference matching ``document_short_conv`` with zero cross-document bleed."""
    length = hidden_states.shape[1]
    kernel = conv_weight.shape[2]
    dil = int(dilation)
    reach = (kernel - 1) * dil
    padded = F.pad(hidden_states, (0, 0, reach, 0))
    positions = torch.arange(length, device=hidden_states.device)
    offsets = positions - starts if starts is not None else positions.unsqueeze(0)
    weight = conv_weight[:, 0, :]
    out = None
    for tap in range(kernel):
        lag = reach - tap * dil
        term = padded[:, reach - lag : reach - lag + length] * weight[:, tap]
        if lag:
            term = term * (offsets >= lag).unsqueeze(-1).to(term.dtype)
        out = term.float() if out is None else out + term.float()
    assert out is not None
    return F.silu(out.to(hidden_states.dtype))


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton_doc_short_conv(
    hidden_states: torch.Tensor,
    conv_weight: torch.Tensor,
    starts: torch.Tensor | None,
    dilation: int,
) -> bool:
    if not (
        _HAS_TRITON
        and fused_doc_short_conv_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(hidden_states)
        and _is_plain_cuda_tensor(conv_weight)
        and hidden_states.device == conv_weight.device
        and hidden_states.ndim == 3
        and conv_weight.ndim == 3
        and conv_weight.shape[1] == 1
        and conv_weight.shape[0] == hidden_states.shape[2]
        and hidden_states.dtype in _TRITON_DTYPES
        and conv_weight.dtype == hidden_states.dtype
        and 1 <= conv_weight.shape[2] <= _MAX_TRITON_KERNEL_SIZE
        and dilation >= 1
    ):
        return False
    return starts is None or (
        _is_plain_cuda_tensor(starts)
        and starts.device == hidden_states.device
        and starts.shape == hidden_states.shape[:2]
    )


def _pow2_ceil(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _tiles(T: int, C: int) -> tuple[int, int]:
    block_c = max(16, min(128, _pow2_ceil(C)))
    block_t = max(1, min(32, _pow2_ceil(T)))
    return block_t, block_c


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["T"])
    def _doc_conv_fwd_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        y_ptr,
        d_ptr,
        T,
        C,
        K: tl.constexpr,
        DIL: tl.constexpr,
        HAS_STARTS: tl.constexpr,
        STORE_D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)

        t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        tm = t < T
        cm = c < C
        base = pid_b.to(tl.int64) * T

        if HAS_STARTS:
            st = tl.load(s_ptr + base + t, mask=tm, other=0)
            off = t - st
        else:
            off = t

        acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        for tap in tl.static_range(K):
            lag = (K - 1 - tap) * DIL
            valid = tm & (off >= lag) & (t >= lag)
            w = tl.load(w_ptr + c * K + tap, mask=cm, other=0.0).to(tl.float32)
            row = (base + t - lag) * C
            xv = tl.load(
                x_ptr + row[:, None] + c[None, :],
                mask=valid[:, None] & cm[None, :],
                other=0.0,
            ).to(tl.float32)
            # Match reference: multiply in hidden dtype, then accumulate in FP32.
            term = (xv * w[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)
            acc += term

        pf = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
        sig = 1.0 / (1.0 + tl.exp(-pf))
        y = pf * sig

        orow = (base + t) * C
        optr = orow[:, None] + c[None, :]
        om = tm[:, None] & cm[None, :]
        tl.store(y_ptr + optr, y.to(y_ptr.dtype.element_ty), mask=om)
        if STORE_D:
            d = sig * (1.0 + pf * (1.0 - sig))
            tl.store(d_ptr + optr, d.to(d_ptr.dtype.element_ty), mask=om)

    @triton.jit(do_not_specialize=["T", "NT"])
    def _doc_conv_bwd_kernel(
        gy_ptr,
        d_ptr,
        x_ptr,
        w_ptr,
        s_ptr,
        gx_ptr,
        part_ptr,
        T,
        C,
        NT,
        K: tl.constexpr,
        DIL: tl.constexpr,
        HAS_STARTS: tl.constexpr,
        NEED_X: tl.constexpr,
        NEED_W: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_b = tl.program_id(2)

        s = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        sm = s < T
        cm = c < C
        base = pid_b.to(tl.int64) * T
        srow = (base + s) * C
        sptr = srow[:, None] + c[None, :]
        smask = sm[:, None] & cm[None, :]

        if NEED_W:
            xs = tl.load(x_ptr + sptr, mask=smask, other=0.0).to(tl.float32)
            prow = (pid_b.to(tl.int64) * NT + pid_t) * K

        gx = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        for tap in tl.static_range(K):
            lag = (K - 1 - tap) * DIL
            tt = s + lag
            valid = sm & (tt < T)
            if HAS_STARTS:
                st = tl.load(s_ptr + base + tt, mask=valid, other=0)
                valid = valid & (st <= s)
            m2 = valid[:, None] & cm[None, :]
            idx = ((base + tt) * C)[:, None] + c[None, :]
            gy = tl.load(gy_ptr + idx, mask=m2, other=0.0).to(tl.float32)
            dv = tl.load(d_ptr + idx, mask=m2, other=0.0).to(tl.float32)
            # Match reference: pre-activation gradient rounded in hidden dtype.
            g = (gy * dv).to(d_ptr.dtype.element_ty).to(tl.float32)
            if NEED_X:
                w = tl.load(w_ptr + c * K + tap, mask=cm, other=0.0).to(tl.float32)
                gx += g * w[None, :]
            if NEED_W:
                part = tl.sum(g * xs, axis=0)
                tl.store(part_ptr + (prow + tap) * C + c, part, mask=cm)

        if NEED_X:
            tl.store(gx_ptr + sptr, gx.to(gx_ptr.dtype.element_ty), mask=smask)

    @triton.jit(do_not_specialize=["R"])
    def _doc_conv_reduce_kernel(
        part_ptr,
        gw_ptr,
        R,
        C,
        K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        tap = tl.program_id(1)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c < C
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for r0 in range(0, R, BLOCK_R):
            r = r0 + tl.arange(0, BLOCK_R)
            m = (r < R)[:, None] & cm[None, :]
            off = ((r.to(tl.int64) * K + tap) * C)[:, None] + c[None, :]
            v = tl.load(part_ptr + off, mask=m, other=0.0)
            acc += tl.sum(v, axis=0)
        tl.store(gw_ptr + c * K + tap, acc.to(gw_ptr.dtype.element_ty), mask=cm)


class _DocShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        conv_weight: torch.Tensor,
        starts: torch.Tensor | None,
        kernel: int,
        dilation: int,
        need_grad: bool,
    ) -> torch.Tensor:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            x = hidden_states.contiguous()
            w = conv_weight.contiguous()
            B, T, C = x.shape
            K = int(kernel)
            DIL = int(dilation)
            has_starts = starts is not None
            starts_c = starts.to(torch.long).contiguous() if has_starts else None

            y = torch.empty_like(x)
            dact = torch.empty_like(x) if need_grad else None

            if B > 0 and T > 0 and C > 0:
                BT, BC = _tiles(T, C)
                grid = (triton.cdiv(T, BT), triton.cdiv(C, BC), B)
                _doc_conv_fwd_kernel[grid](
                    x,
                    w,
                    starts_c if has_starts else x,
                    y,
                    dact if need_grad else y,
                    T,
                    C,
                    K=K,
                    DIL=DIL,
                    HAS_STARTS=has_starts,
                    STORE_D=bool(need_grad),
                    BLOCK_T=BT,
                    BLOCK_C=BC,
                    num_warps=8,
                    num_stages=1,
                )

        if need_grad:
            if has_starts:
                ctx.save_for_backward(x, w, dact, starts_c)
            else:
                ctx.save_for_backward(x, w, dact)
        ctx.has_starts = has_starts
        ctx.K = K
        ctx.DIL = DIL
        ctx.w_shape = tuple(conv_weight.shape)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor):
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if not (need_x or need_w):
            return None, None, None, None, None, None

        if ctx.has_starts:
            x, w, dact, starts = ctx.saved_tensors
        else:
            x, w, dact = ctx.saved_tensors
            starts = None
        K, DIL = ctx.K, ctx.DIL

        with torch.autocast(device_type=x.device.type, enabled=False):
            B, T, C = x.shape
            gy = grad_y.contiguous()
            if gy.dtype != x.dtype:
                gy = gy.to(x.dtype)
            has_starts = starts is not None

            gx = torch.empty_like(x) if need_x else None
            gw = torch.empty(ctx.w_shape, dtype=w.dtype, device=w.device) if need_w else None

            if B > 0 and T > 0 and C > 0:
                BT, BC = _tiles(T, C)
                NT = triton.cdiv(T, BT)
                R = B * NT
                part = torch.empty((R, K, C), dtype=torch.float32, device=x.device) if need_w else None
                grid = (NT, triton.cdiv(C, BC), B)
                _doc_conv_bwd_kernel[grid](
                    gy,
                    dact,
                    x,
                    w,
                    starts if has_starts else x,
                    gx if need_x else gy,
                    part if need_w else gy,
                    T,
                    C,
                    NT,
                    K=K,
                    DIL=DIL,
                    HAS_STARTS=has_starts,
                    NEED_X=need_x,
                    NEED_W=need_w,
                    BLOCK_T=BT,
                    BLOCK_C=BC,
                    num_warps=8,
                    num_stages=1,
                )
                if need_w:
                    RC = max(16, min(64, _pow2_ceil(C)))
                    BR = max(1, min(32, _pow2_ceil(R)))
                    _doc_conv_reduce_kernel[(triton.cdiv(C, RC), K)](
                        part,
                        gw,
                        R,
                        C,
                        K=K,
                        BLOCK_R=BR,
                        BLOCK_C=RC,
                        num_warps=4,
                        num_stages=1,
                    )
            else:
                if need_w:
                    gw.zero_()

        return gx, gw, None, None, None, None


def fused_doc_short_conv(
    hidden_states: torch.Tensor,
    conv_weight: torch.Tensor,
    starts: torch.Tensor | None = None,
    *,
    dilation: int = 1,
) -> torch.Tensor:
    """Compute document-isolated dilated causal short-conv + SiLU using Triton on CUDA when enabled."""
    dil = int(dilation)
    if not _can_use_triton_doc_short_conv(hidden_states, conv_weight, starts, dil):
        return eager_doc_short_conv(hidden_states, conv_weight, starts, dilation=dil)
    need_grad = torch.is_grad_enabled() and (hidden_states.requires_grad or conv_weight.requires_grad)
    kernel = int(conv_weight.shape[2])
    return _DocShortConvFn.apply(hidden_states, conv_weight, starts, kernel, dil, need_grad)
