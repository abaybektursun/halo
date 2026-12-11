"""Fused Triton kernel for Muse Spark's fp32-mixed residual gate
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

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_FWD_ROWS = 16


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
        and residual.is_cuda
        and hidden_states.is_cuda
        and gate.is_cuda
        and residual.device == hidden_states.device == gate.device
        and residual.dtype in _TRITON_DTYPES
        and hidden_states.dtype in _TRITON_DTYPES
        and gate.dtype in _TRITON_DTYPES
        and math.isfinite(temperature)
        and temperature != 0.0
        and math.isfinite(eps)
        and eps > 0.0
        and not (torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled() and gate.requires_grad)
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M"])
    def _rg_fwd_kernel(
        res_ptr,
        hid_ptr,
        gate_ptr,
        out_ptr,
        M,
        D,
        temperature,
        eps,
        MASKED: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        pid_m = tl.program_id(1)

        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        cols = tl.max_contiguous(tl.multiple_of(cols, BLOCK_D), BLOCK_D)
        cmask = cols < D

        if MASKED:
            g = tl.load(gate_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        else:
            g = tl.load(gate_ptr + cols).to(tl.float32)
        w = g / temperature
        beta = tl.sigmoid(w)
        x = tl.sigmoid(-w) * (1.0 + beta)
        x = tl.where(x < eps, eps, x)
        alpha = tl.sqrt(x)

        row0 = pid_m * ROWS
        nrows = tl.minimum(ROWS, M - row0)
        base = row0.to(tl.int64) * D

        for _ in range(nrows):
            if MASKED:
                offs = base + cols
                rv = tl.load(res_ptr + offs, mask=cmask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                hv = tl.load(hid_ptr + offs, mask=cmask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                o = alpha * rv + beta * hv
                tl.store(out_ptr + offs, o.to(out_ptr.dtype.element_ty), mask=cmask)
            else:
                offs = tl.max_contiguous(tl.multiple_of(base + cols, BLOCK_D), BLOCK_D)
                rv = tl.load(res_ptr + offs, eviction_policy="evict_first").to(tl.float32)
                hv = tl.load(hid_ptr + offs, eviction_policy="evict_first").to(tl.float32)
                o = alpha * rv + beta * hv
                tl.store(out_ptr + offs, o.to(out_ptr.dtype.element_ty))
            base += D

    @triton.jit(do_not_specialize=["M"])
    def _rg_bwd_kernel(
        go_ptr,
        res_ptr,
        hid_ptr,
        gate_ptr,
        gr_ptr,
        gh_ptr,
        gg_ptr,
        M,
        D,
        temperature,
        eps,
        ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NEED_R: tl.constexpr,
        NEED_H: tl.constexpr,
        NEED_G: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        pid_m = tl.program_id(1)

        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        cols = tl.max_contiguous(tl.multiple_of(cols, BLOCK_D), BLOCK_D)
        cmask = cols < D

        g = tl.load(gate_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        w = g / temperature
        beta = tl.sigmoid(w)
        sn = tl.sigmoid(-w)
        x = sn * (1.0 + beta)
        xc = tl.where(x < eps, eps, x)
        alpha = tl.sqrt(xc)
        db = (beta * sn) / temperature
        da = tl.where(x >= eps, (-beta * db) / alpha, 0.0)

        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        row0 = pid_m * ROWS
        nrows = tl.minimum(ROWS, M - row0)
        base = row0.to(tl.int64) * D
        for _ in range(nrows):
            offs = base + cols
            go = tl.load(go_ptr + offs, mask=cmask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if NEED_R:
                tl.store(gr_ptr + offs, (go * alpha).to(gr_ptr.dtype.element_ty), mask=cmask)
            if NEED_H:
                tl.store(gh_ptr + offs, (go * beta).to(gh_ptr.dtype.element_ty), mask=cmask)
            if NEED_G:
                rv = tl.load(res_ptr + offs, mask=cmask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                hv = tl.load(hid_ptr + offs, mask=cmask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                acc += go * (da * rv + db * hv)
            base += D

        if NEED_G:
            tl.atomic_add(gg_ptr + cols, acc, mask=cmask)


def _fwd_block_config(D: int) -> tuple[int, int]:
    if D >= 1024:
        return 1024, 4
    if D >= 512:
        return 512, 2
    if D >= 256:
        return 256, 1
    if D >= 128:
        return 128, 1
    return 64, 1


def _bwd_block_dim(D: int) -> int:
    block_d = 16
    while block_d < D and block_d < 1024:
        block_d *= 2
    return block_d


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
    bd, nw = _fwd_block_config(D)
    grid = (triton.cdiv(D, bd), triton.cdiv(M, _FWD_ROWS))
    _rg_fwd_kernel[grid](
        res,
        hid,
        g_flat,
        out,
        M,
        D,
        temperature,
        eps,
        MASKED=(D % bd != 0),
        ROWS=_FWD_ROWS,
        BLOCK_D=bd,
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
            gg32 = torch.zeros(D if need_g else 1, dtype=torch.float32, device=dev)

            block_d = _bwd_block_dim(D)
            rows = 32 if (rows_mode and M > 1 and need_g) else (8 if (rows_mode and M > 1) else 1)
            grid = (triton.cdiv(D, block_d), triton.cdiv(M, rows))
            _rg_bwd_kernel[grid](
                go,
                res,
                hid,
                g_flat,
                gr,
                gh,
                gg32,
                M,
                D,
                temperature,
                eps,
                ROWS=rows,
                BLOCK_D=block_d,
                NEED_R=bool(need_r),
                NEED_H=bool(need_h),
                NEED_G=bool(need_g),
                num_warps=4,
            )

            grad_r = (gr if r_shape == out_shape else gr.sum_to_size(r_shape).to(r_dtype)) if need_r else None
            grad_h = (gh if h_shape == out_shape else gh.sum_to_size(h_shape).to(h_dtype)) if need_h else None
            grad_g = None
            if need_g:
                if rows_mode:
                    grad_g = (gg32.sum().reshape(g_shape) if math.prod(g_shape) == 1 else gg32.reshape(g_shape)).to(
                        g_dtype
                    )
                else:
                    grad_g = gg32.reshape(out_shape).sum_to_size(g_shape).to(g_dtype)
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
