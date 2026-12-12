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

"""Fused zero-spill Triton kernel for Muse Spark's fp32-mixed residual gate
(``alpha * residual + beta * hidden_states``), default-on via
``HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

import math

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
    "eager_muse_spark_residual_gate",
    "fused_muse_spark_residual_gate",
    "fused_muse_spark_residual_gate_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_muse_spark_residual_gate_enabled() -> bool:
    """Return whether the fused Triton Muse Spark residual gate kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE", True)


def eager_muse_spark_residual_gate(
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    """Exact fp32-mixed reference matching ``MuseSparkResidualGate.forward``."""
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
    return (alpha * residual + beta * hidden_states).to(residual.dtype)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton_residual_gate(
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    temperature: float,
    eps: float,
) -> bool:
    return (
        _HAS_TRITON
        and fused_muse_spark_residual_gate_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(residual)
        and _is_plain_cuda_tensor(hidden_states)
        and _is_plain_cuda_tensor(gate)
        and residual.device == hidden_states.device == gate.device
        and residual.dtype in _TRITON_DTYPES
        and hidden_states.dtype in _TRITON_DTYPES
        and gate.dtype in _TRITON_DTYPES
        and math.isfinite(temperature)
        and temperature != 0.0
        and math.isfinite(eps)
        and eps > 0.0
    )


def _pow2_ceil(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _pow2_floor(n: int) -> int:
    p = 1
    while (p << 1) <= n:
        p <<= 1
    return p


def _tile_cfg(M: int, D: int) -> tuple[int, int, int, int, int, bool]:
    # 8 bf16 / thread (128-bit loads) for D >= 512; 2-warp CTAs for full occupancy.
    block_d = 512 if D >= 512 else max(16, _pow2_ceil(D))
    num_warps = 2 if block_d >= 512 else 1
    n_d = (D + block_d - 1) // block_d
    # ~2048 CTAs to saturate SM90+, keep partial buffer <= ~256 rows.
    want = _pow2_floor(max(1, (M * n_d) // 2048))
    lo = (M + 255) // 256
    rows = max(lo, min(64, want))
    rows = max(1, min(rows, M))
    n_m = (M + rows - 1) // rows
    col_mask = (D % block_d) != 0
    return block_d, num_warps, n_d, rows, n_m, col_mask


def _reduce_cfg(n_m: int, D: int) -> tuple[int, int, int, int, bool]:
    rt = min(64, _pow2_ceil(n_m))
    bc = min(64, max(16, _pow2_ceil(D)))
    nw = 4 if rt * bc >= 2048 else 1
    n_c = (D + bc - 1) // bc
    col_mask = (D % bc) != 0
    return rt, bc, nw, n_c, col_mask


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M"])
    def _rg_fwd_kernel(
        res_ptr,
        hid_ptr,
        gate_ptr,
        out_ptr,
        M,
        D,
        ROWS,
        inv_t,
        eps,
        BLOCK_D: tl.constexpr,
        COL_MASK: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        pid_m = tl.program_id(1)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

        if COL_MASK:
            cmask = cols < D
            g = tl.load(gate_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        else:
            g = tl.load(gate_ptr + cols).to(tl.float32)

        # Per-column gate math computed once per CTA in FP32.
        w = g * inv_t
        beta = 1.0 / (1.0 + tl.exp(-w))
        s = 1.0 / (1.0 + tl.exp(w))
        x = s * (1.0 + beta)
        alpha = tl.sqrt(tl.where(x < eps, eps, x))

        row0 = pid_m * ROWS
        n = tl.minimum(ROWS, M - row0)
        base = row0.to(tl.int64) * D

        for _ in range(n):
            rp = res_ptr + base
            hp = hid_ptr + base
            op = out_ptr + base
            if COL_MASK:
                r = tl.load(rp + cols, mask=cmask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                h = tl.load(hp + cols, mask=cmask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                o = alpha * r + beta * h
                tl.store(op + cols, o.to(out_ptr.dtype.element_ty), mask=cmask)
            else:
                r = tl.load(rp + cols, eviction_policy="evict_first").to(tl.float32)
                h = tl.load(hp + cols, eviction_policy="evict_first").to(tl.float32)
                o = alpha * r + beta * h
                tl.store(op + cols, o.to(out_ptr.dtype.element_ty))
            base += D

    @triton.jit(do_not_specialize=["M"])
    def _rg_bwd_kernel(
        go_ptr,
        res_ptr,
        hid_ptr,
        gate_ptr,
        gr_ptr,
        gh_ptr,
        part_ptr,
        M,
        D,
        ROWS,
        inv_t,
        eps,
        BLOCK_D: tl.constexpr,
        COL_MASK: tl.constexpr,
        WRITE_R: tl.constexpr,
        WRITE_H: tl.constexpr,
        NEED_G: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        pid_m = tl.program_id(1)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

        if COL_MASK:
            cmask = cols < D
            g = tl.load(gate_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        else:
            g = tl.load(gate_ptr + cols).to(tl.float32)

        w = g * inv_t
        beta = 1.0 / (1.0 + tl.exp(-w))
        s = 1.0 / (1.0 + tl.exp(w))
        x = s * (1.0 + beta)
        alpha = tl.sqrt(tl.where(x < eps, eps, x))

        row0 = pid_m * ROWS
        n = tl.minimum(ROWS, M - row0)
        base = row0.to(tl.int64) * D

        sr = tl.zeros([BLOCK_D], dtype=tl.float32)
        sh = tl.zeros([BLOCK_D], dtype=tl.float32)

        for _ in range(n):
            gop = go_ptr + base
            if COL_MASK:
                go = tl.load(gop + cols, mask=cmask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if NEED_G:
                    r = tl.load(res_ptr + base + cols, mask=cmask, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    h = tl.load(hid_ptr + base + cols, mask=cmask, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                    sr += go * r
                    sh += go * h
                if WRITE_R:
                    tl.store(gr_ptr + base + cols, (alpha * go).to(gr_ptr.dtype.element_ty), mask=cmask)
                if WRITE_H:
                    tl.store(gh_ptr + base + cols, (beta * go).to(gh_ptr.dtype.element_ty), mask=cmask)
            else:
                go = tl.load(gop + cols, eviction_policy="evict_first").to(tl.float32)
                if NEED_G:
                    r = tl.load(res_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                    h = tl.load(hid_ptr + base + cols, eviction_policy="evict_first").to(tl.float32)
                    sr += go * r
                    sh += go * h
                if WRITE_R:
                    tl.store(gr_ptr + base + cols, (alpha * go).to(gr_ptr.dtype.element_ty))
                if WRITE_H:
                    tl.store(gh_ptr + base + cols, (beta * go).to(gh_ptr.dtype.element_ty))
            base += D

        if NEED_G:
            # dbeta/dw = beta * (1 - beta) = beta * s
            # dx/dw = -2 * beta^2 * s
            # dalpha/dx = 0.5 / alpha if x >= eps else 0 (exact clamp-min derivative)
            dbeta = beta * s
            dalpha = tl.where(x >= eps, -(beta * beta * s) / alpha, 0.0)
            p = (sr * dalpha + sh * dbeta) * inv_t
            pp = part_ptr + pid_m.to(tl.int64) * D
            if COL_MASK:
                tl.store(pp + cols, p, mask=cmask)
            else:
                tl.store(pp + cols, p)

    @triton.jit(do_not_specialize=["NB"])
    def _rg_reduce_kernel(
        part_ptr,
        gg_ptr,
        NB,
        D,
        RT: tl.constexpr,
        BC: tl.constexpr,
        COL_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = pid * BC + tl.arange(0, BC)
        rows = tl.arange(0, RT)
        acc = tl.zeros([BC], dtype=tl.float32)
        if COL_MASK:
            cmask = cols < D

        for r0 in range(0, NB, RT):
            rr = r0 + rows
            offs = rr[:, None].to(tl.int64) * D + cols[None, :]
            rmask = rr[:, None] < NB
            if COL_MASK:
                t = tl.load(part_ptr + offs, mask=rmask & cmask[None, :], other=0.0)
            else:
                t = tl.load(part_ptr + offs, mask=rmask, other=0.0)
            acc += tl.sum(t, axis=0)

        if COL_MASK:
            tl.store(gg_ptr + cols, acc.to(gg_ptr.dtype.element_ty), mask=cmask)
        else:
            tl.store(gg_ptr + cols, acc.to(gg_ptr.dtype.element_ty))


def _prep_inputs(
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...], int, int, bool]:
    """Normalize tensors to contiguous 2D-equivalent layout ``[M, D]`` with 1D ``[D]`` gate."""
    rshape = tuple(residual.shape)
    if (
        len(rshape) >= 1
        and rshape == tuple(hidden_states.shape)
        and 1 <= gate.dim() <= len(rshape)
        and gate.numel() == rshape[-1]
        and gate.shape[-1] == rshape[-1]
    ):
        D = rshape[-1]
        M = residual.numel() // D if D > 0 else 0
        return (
            residual.contiguous(),
            hidden_states.contiguous(),
            gate.contiguous().reshape(-1),
            rshape,
            M,
            D,
            True,
        )

    out_shape = tuple(torch.broadcast_shapes(residual.shape, hidden_states.shape, gate.shape))
    n = math.prod(out_shape) if out_shape else 1
    res = (residual if tuple(residual.shape) == out_shape else residual.expand(out_shape)).contiguous()
    hid = (hidden_states if tuple(hidden_states.shape) == out_shape else hidden_states.expand(out_shape)).contiguous()

    nd = len(out_shape)
    D_last = out_shape[-1] if nd >= 1 else 1
    rows_mode = nd >= 1 and (
        gate.numel() == 1 or (gate.dim() >= 1 and gate.shape[-1] == D_last and gate.numel() == D_last)
    )
    if rows_mode:
        D = D_last
        M = n // D if D > 0 else 0
        g_flat = gate.reshape(-1)
        if g_flat.numel() != D:
            g_flat = g_flat.expand(D)
        g_flat = g_flat.contiguous()
    else:
        D = n
        M = 1 if n > 0 else 0
        g_flat = gate.expand(out_shape).contiguous().reshape(-1)
    return res, hid, g_flat, out_shape, M, D, rows_mode


def _launch_fwd(
    res: torch.Tensor,
    hid: torch.Tensor,
    g_flat: torch.Tensor,
    out: torch.Tensor,
    M: int,
    D: int,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    if M * D == 0:
        return out
    block_d, nw, n_d, rows, n_m, col_mask = _tile_cfg(M, D)
    _rg_fwd_kernel[(n_d, n_m)](
        res,
        hid,
        g_flat,
        out,
        M,
        D,
        rows,
        1.0 / temperature,
        eps,
        BLOCK_D=block_d,
        COL_MASK=col_mask,
        num_warps=nw,
        num_stages=1,
    )
    return out


class _MuseSparkResidualGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        temperature: float,
        eps: float,
    ) -> torch.Tensor:
        with torch.autocast(device_type=residual.device.type, enabled=False):
            res, hid, g_flat, out_shape, M, D, rows_mode = _prep_inputs(residual, hidden_states, gate)
            out = torch.empty(out_shape, dtype=residual.dtype, device=residual.device)
            _launch_fwd(res, hid, g_flat, out, M, D, float(temperature), float(eps))
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(res, hid, g_flat)
            ctx.meta = (
                out_shape,
                tuple(residual.shape),
                tuple(hidden_states.shape),
                tuple(gate.shape),
                residual.dtype,
                hidden_states.dtype,
                gate.dtype,
                M,
                D,
                rows_mode,
                float(temperature),
                float(eps),
            )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        need_r, need_h, need_g = ctx.needs_input_grad[:3]
        if not (need_r or need_h or need_g):
            return None, None, None, None, None
        res, hid, g_flat = ctx.saved_tensors
        (
            out_shape,
            r_shape,
            h_shape,
            g_shape,
            r_dtype,
            h_dtype,
            g_dtype,
            M,
            D,
            rows_mode,
            temperature,
            eps,
        ) = ctx.meta

        with torch.autocast(device_type=res.device.type, enabled=False):
            go = grad_output.contiguous()
            dev = go.device
            if M * D == 0:
                grad_r = torch.zeros(r_shape, dtype=r_dtype, device=dev) if need_r else None
                grad_h = torch.zeros(h_shape, dtype=h_dtype, device=dev) if need_h else None
                grad_g = torch.zeros(g_shape, dtype=g_dtype, device=dev) if need_g else None
                return grad_r, grad_h, grad_g, None, None

            gr_dtype = r_dtype if r_shape == out_shape else torch.float32
            gh_dtype = h_dtype if h_shape == out_shape else torch.float32
            gr = torch.empty(out_shape, dtype=gr_dtype, device=dev) if need_r else go
            gh = torch.empty(out_shape, dtype=gh_dtype, device=dev) if need_h else go

            block_d, nw, n_d, rows, n_m, col_mask = _tile_cfg(M, D)
            part = torch.empty((n_m, D), dtype=torch.float32, device=dev) if need_g else go

            _rg_bwd_kernel[(n_d, n_m)](
                go,
                res,
                hid,
                g_flat,
                gr,
                gh,
                part,
                M,
                D,
                rows,
                1.0 / temperature,
                eps,
                BLOCK_D=block_d,
                COL_MASK=col_mask,
                WRITE_R=bool(need_r),
                WRITE_H=bool(need_h),
                NEED_G=bool(need_g),
                num_warps=nw,
                num_stages=1,
            )

            grad_r = (gr if r_shape == out_shape else gr.sum_to_size(r_shape).to(r_dtype)) if need_r else None
            grad_h = (gh if h_shape == out_shape else gh.sum_to_size(h_shape).to(h_dtype)) if need_h else None
            grad_g = None
            if need_g:
                direct_g = rows_mode and (math.prod(g_shape) == D)
                gg_buf = torch.empty(D, dtype=g_dtype if direct_g else torch.float32, device=dev)
                rt, bc, rnw, n_c, rmask = _reduce_cfg(n_m, D)
                _rg_reduce_kernel[(n_c,)](
                    part,
                    gg_buf,
                    n_m,
                    D,
                    RT=rt,
                    BC=bc,
                    COL_MASK=rmask,
                    num_warps=rnw,
                    num_stages=1,
                )
                if direct_g:
                    grad_g = gg_buf.reshape(g_shape)
                elif rows_mode:
                    grad_g = gg_buf.sum().reshape(g_shape).to(g_dtype)
                else:
                    grad_g = gg_buf.reshape(out_shape).sum_to_size(g_shape).to(g_dtype)
        return grad_r, grad_h, grad_g, None, None


def fused_muse_spark_residual_gate(
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    temperature: float = 0.3,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Compute Muse Spark's fp32-mixed residual gate using the fused Triton kernel on CUDA when enabled."""
    temp_f = float(temperature)
    eps_f = float(eps)
    if not _can_use_triton_residual_gate(residual, hidden_states, gate, temp_f, eps_f):
        return eager_muse_spark_residual_gate(residual, hidden_states, gate, temp_f, eps_f)
    if torch.is_grad_enabled() and (residual.requires_grad or hidden_states.requires_grad or gate.requires_grad):
        return _MuseSparkResidualGateFn.apply(residual, hidden_states, gate, temp_f, eps_f)
    with torch.autocast(device_type=residual.device.type, enabled=False):
        res, hid, g_flat, out_shape, M, D, _ = _prep_inputs(residual, hidden_states, gate)
        out = torch.empty(out_shape, dtype=residual.dtype, device=residual.device)
        return _launch_fwd(res, hid, g_flat, out, M, D, temp_f, eps_f)
