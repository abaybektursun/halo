"""Fused Triton kernels for Inkling-2-Mini's :class:`Inkling2LoopMessageGate`:

1. ``fused_dual_rmsnorm_cat(hidden, message, eps, out_dtype)`` reads ``hidden`` and ``message`` (zero-copy even on
   strided ``messages.unbind(-2)`` views), computes unweighted fp32 RMSNorm of both, and writes concatenated
   ``[..., 2H]`` in ``out_dtype`` with exact autograd backward.
2. ``fused_tanh_gate_mix(hidden, message, ...)`` computes ``(1 - tanh(fg_raw)) * hidden + tanh(mg_raw) * message`` in
   fp32 from either packed ``gates_2h [..., 2H]`` or separate ``(fg_raw, mg_raw)`` with exact autograd backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

# ``HALO_FUSED_MESSAGE_GATE=0`` forces the eager message-gate path on CUDA too.
_FUSED_MESSAGE_GATE_ENABLED = env_flag("HALO_FUSED_MESSAGE_GATE", True)
_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SINGLE_TILE_MAX_H = 4096


def fused_message_gate_enabled() -> bool:
    return _FUSED_MESSAGE_GATE_ENABLED


def _as_2d_rows(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Reshape ``[..., D]`` into ``[N, D]`` preserving ``stride(-1) == 1`` without copying strided unbind views."""
    lead = t.shape[:-1]
    if t.dim() == 2 and t.stride(-1) == 1:
        return t, lead
    if t.stride(-1) == 1:
        try:
            return t.view(-1, t.shape[-1]), lead
        except RuntimeError:
            pass
    return t.contiguous().view(-1, t.shape[-1]), lead


def _norm_tile_cfg(hidden_size: int) -> tuple[bool, int, int]:
    single_tile = hidden_size <= _SINGLE_TILE_MAX_H
    block_h = max(128, triton.next_power_of_2(hidden_size)) if single_tile else 1024
    num_warps = 8 if block_h >= 2048 else 4
    return single_tile, block_h, num_warps


@triton.jit
def _rms_fwd_one(
    x_ptr, out_ptr, rstd_ptr, n, stride_xn, stride_on, out_col_off, H, eps,
    SINGLE_TILE: tl.constexpr, SAVE_FOR_BWD: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    x_row = x_ptr + n * stride_xn
    out_row = out_ptr + n * stride_on + out_col_off
    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        tl.store(out_row + offs, (x * rstd).to(out_ptr.dtype.element_ty), mask=mask)
    else:
        sum_sq = 0.0
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            x = tl.load(x_row + offs, mask=offs < H, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(sum_sq / H + eps)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_row + offs, (x * rstd).to(out_ptr.dtype.element_ty), mask=mask)
    if SAVE_FOR_BWD:
        tl.store(rstd_ptr + n, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rmsnorm_cat_fwd_kernel(
    h_ptr, m_ptr, out_ptr, rh_ptr, rm_ptr,
    n_rows, H, stride_hn, stride_mn, stride_on, eps,
    SINGLE_TILE: tl.constexpr, SAVE_FOR_BWD: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    """One program per row: normalizes ``hidden`` and ``message`` in fp32 and stores concatenated ``out``."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_rows:
        return
    _rms_fwd_one(h_ptr, out_ptr, rh_ptr, n, stride_hn, stride_on, 0, H, eps, SINGLE_TILE, SAVE_FOR_BWD, BLOCK_H)
    _rms_fwd_one(m_ptr, out_ptr, rm_ptr, n, stride_mn, stride_on, H, H, eps, SINGLE_TILE, SAVE_FOR_BWD, BLOCK_H)


@triton.jit
def _rms_bwd_one(
    x_ptr, dy_ptr, rstd_ptr, dx_ptr, n, stride_xn, stride_dyn, dy_col_off, stride_dxn, H, inv_h,
    SINGLE_TILE: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    r = tl.load(rstd_ptr + n)
    x_row, dy_row, dx_row = x_ptr + n * stride_xn, dy_ptr + n * stride_dyn + dy_col_off, dx_ptr + n * stride_dxn
    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
        c = r * r * inv_h * tl.sum(dy * x, axis=0)
        tl.store(dx_row + offs, (r * (dy - x * c)).to(dx_ptr.dtype.element_ty), mask=mask)
    else:
        dot = 0.0
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
            dot += tl.sum(dy * x, axis=0)
        c = r * r * inv_h * dot
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dx_row + offs, (r * (dy - x * c)).to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rmsnorm_cat_bwd_kernel(
    h_ptr, m_ptr, dout_ptr, rh_ptr, rm_ptr, dh_ptr, dm_ptr,
    n_rows, H, stride_hn, stride_mn, stride_don, stride_dhn, stride_dmn, inv_h,
    SINGLE_TILE: tl.constexpr, NEEDS_DH: tl.constexpr, NEEDS_DM: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Exact dual unweighted RMSNorm backward."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_rows:
        return
    if NEEDS_DH:
        _rms_bwd_one(h_ptr, dout_ptr, rh_ptr, dh_ptr, n, stride_hn, stride_don, 0, stride_dhn, H, inv_h, SINGLE_TILE, BLOCK_H)  # fmt: skip
    if NEEDS_DM:
        _rms_bwd_one(m_ptr, dout_ptr, rm_ptr, dm_ptr, n, stride_mn, stride_don, H, stride_dmn, H, inv_h, SINGLE_TILE, BLOCK_H)  # fmt: skip


@triton.jit(do_not_specialize=["n_rows"])
def _tanh_gate_mix_fwd_kernel(
    h_ptr, m_ptr, fg_ptr, mg_ptr, out_ptr,
    n_rows, H, stride_hn, stride_mn, stride_fg, stride_mg, stride_on,
    BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Computes ``(1 - tanh(fg_raw)) * hidden + tanh(mg_raw) * message`` in fp32."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    h = tl.load(h_ptr + row * stride_hn + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * stride_mn + cols, mask=mask, other=0.0).to(tl.float32)
    fg = 2.0 * tl.sigmoid(2.0 * tl.load(fg_ptr + row * stride_fg + cols, mask=mask, other=0.0).to(tl.float32)) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * tl.load(mg_ptr + row * stride_mg + cols, mask=mask, other=0.0).to(tl.float32)) - 1.0
    tl.store(out_ptr + row * stride_on + cols, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _tanh_gate_mix_bwd_kernel(
    h_ptr, m_ptr, fg_ptr, mg_ptr, dy_ptr, dh_ptr, dm_ptr, dfg_ptr, dmg_ptr,
    n_rows, H, stride_hn, stride_mn, stride_fg, stride_mg, stride_dyn,
    stride_dhn, stride_dmn, stride_dfg, stride_dmg,
    NEEDS_DH: tl.constexpr, NEEDS_DM: tl.constexpr, NEEDS_DFG: tl.constexpr, NEEDS_DMG: tl.constexpr,
    BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Analytical backward for ``(1 - tanh(fg_raw)) * hidden + tanh(mg_raw) * message``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    dy = tl.load(dy_ptr + row * stride_dyn + cols, mask=mask, other=0.0).to(tl.float32)
    sf = tl.sigmoid(2.0 * tl.load(fg_ptr + row * stride_fg + cols, mask=mask, other=0.0).to(tl.float32))
    sm = tl.sigmoid(2.0 * tl.load(mg_ptr + row * stride_mg + cols, mask=mask, other=0.0).to(tl.float32))
    fg, mg = 2.0 * sf - 1.0, 2.0 * sm - 1.0
    if NEEDS_DH:
        tl.store(dh_ptr + row * stride_dhn + cols, ((1.0 - fg) * dy).to(dh_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DM:
        tl.store(dm_ptr + row * stride_dmn + cols, (mg * dy).to(dm_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DFG:
        h = tl.load(h_ptr + row * stride_hn + cols, mask=mask, other=0.0).to(tl.float32)
        dfg = -h * (4.0 * sf * (1.0 - sf)) * dy
        tl.store(dfg_ptr + row * stride_dfg + cols, dfg.to(dfg_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DMG:
        m = tl.load(m_ptr + row * stride_mn + cols, mask=mask, other=0.0).to(tl.float32)
        dmg = m * (4.0 * sm * (1.0 - sm)) * dy
        tl.store(dmg_ptr + row * stride_dmg + cols, dmg.to(dmg_ptr.dtype.element_ty), mask=mask)


class _DualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        with torch.autocast(hidden.device.type, enabled=False):
            h2d, lead = _as_2d_rows(hidden)
            m2d, _ = _as_2d_rows(message)
            n_rows, hidden_size = h2d.shape
            single_tile, block_h, num_warps = _norm_tile_cfg(hidden_size)
            save_for_bwd = bool(any(ctx.needs_input_grad[:2]))

            out = torch.empty((n_rows, 2 * hidden_size), device=h2d.device, dtype=out_dtype)
            rstd_h = torch.empty((n_rows,), device=h2d.device, dtype=torch.float32) if save_for_bwd else h2d
            rstd_m = torch.empty((n_rows,), device=h2d.device, dtype=torch.float32) if save_for_bwd else h2d
            _dual_rmsnorm_cat_fwd_kernel[(n_rows,)](
                h2d, m2d, out, rstd_h, rstd_m,
                n_rows, hidden_size, h2d.stride(0), m2d.stride(0), out.stride(0), eps,
                SINGLE_TILE=single_tile, SAVE_FOR_BWD=save_for_bwd, BLOCK_H=block_h, num_warps=num_warps,
            )  # fmt: skip
        if save_for_bwd:
            ctx.save_for_backward(h2d, m2d, rstd_h, rstd_m)
            ctx.meta = (lead, single_tile, block_h, num_warps)
        return out.view(*lead, 2 * hidden_size)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        h2d, m2d, rstd_h, rstd_m = ctx.saved_tensors
        lead, single_tile, block_h, num_warps = ctx.meta
        n_rows, hidden_size = h2d.shape
        needs_dh, needs_dm = ctx.needs_input_grad[:2]
        with torch.autocast(h2d.device.type, enabled=False):
            dout2d = dout.contiguous().view(n_rows, 2 * hidden_size)
            dh = torch.empty(h2d.shape, device=h2d.device, dtype=h2d.dtype) if needs_dh else None
            dm = torch.empty(m2d.shape, device=m2d.device, dtype=m2d.dtype) if needs_dm else None
            _dual_rmsnorm_cat_bwd_kernel[(n_rows,)](
                h2d, m2d, dout2d, rstd_h, rstd_m,
                dh if dh is not None else h2d, dm if dm is not None else m2d,
                n_rows, hidden_size, h2d.stride(0), m2d.stride(0), dout2d.stride(0),
                dh.stride(0) if dh is not None else 0, dm.stride(0) if dm is not None else 0, 1.0 / hidden_size,
                SINGLE_TILE=single_tile, NEEDS_DH=bool(needs_dh), NEEDS_DM=bool(needs_dm),
                BLOCK_H=block_h, num_warps=num_warps,
            )  # fmt: skip
        return (
            (None if dh is None else dh.view(*lead, hidden_size)),
            (None if dm is None else dm.view(*lead, hidden_size)),
            None,
            None,
        )


def _launch_tanh_mix_fwd(h2d: torch.Tensor, m2d: torch.Tensor, fg2d: torch.Tensor, mg2d: torch.Tensor) -> torch.Tensor:
    n_rows, hidden_size = h2d.shape
    block_h = min(1024, max(128, triton.next_power_of_2(hidden_size)))
    out = torch.empty((n_rows, hidden_size), device=h2d.device, dtype=torch.float32)
    _tanh_gate_mix_fwd_kernel[(n_rows, triton.cdiv(hidden_size, block_h))](
        h2d, m2d, fg2d, mg2d, out,
        n_rows, hidden_size, h2d.stride(0), m2d.stride(0), fg2d.stride(0), mg2d.stride(0), out.stride(0),
        BLOCK_H=block_h,
    )  # fmt: skip
    return out


def _launch_tanh_mix_bwd(
    h2d: torch.Tensor,
    m2d: torch.Tensor,
    fg2d: torch.Tensor,
    mg2d: torch.Tensor,
    dout: torch.Tensor,
    dfg2d: torch.Tensor | None,
    dmg2d: torch.Tensor | None,
    needs_dh: bool,
    needs_dm: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, hidden_size = h2d.shape
    block_h = min(1024, max(128, triton.next_power_of_2(hidden_size)))
    dout2d = dout.contiguous().view(n_rows, hidden_size)
    dh = torch.empty(h2d.shape, device=h2d.device, dtype=h2d.dtype) if needs_dh else None
    dm = torch.empty(m2d.shape, device=m2d.device, dtype=m2d.dtype) if needs_dm else None
    _tanh_gate_mix_bwd_kernel[(n_rows, triton.cdiv(hidden_size, block_h))](
        h2d, m2d, fg2d, mg2d, dout2d,
        dh if dh is not None else h2d, dm if dm is not None else m2d,
        dfg2d if dfg2d is not None else fg2d, dmg2d if dmg2d is not None else mg2d,
        n_rows, hidden_size, h2d.stride(0), m2d.stride(0), fg2d.stride(0), mg2d.stride(0), dout2d.stride(0),
        dh.stride(0) if dh is not None else 0, dm.stride(0) if dm is not None else 0,
        dfg2d.stride(0) if dfg2d is not None else 0, dmg2d.stride(0) if dmg2d is not None else 0,
        NEEDS_DH=needs_dh, NEEDS_DM=needs_dm, NEEDS_DFG=dfg2d is not None, NEEDS_DMG=dmg2d is not None,
        BLOCK_H=block_h,
    )  # fmt: skip
    return dh, dm


class _TanhGateMixPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, gates_2h: torch.Tensor) -> torch.Tensor:
        with torch.autocast(hidden.device.type, enabled=False):
            h2d, lead = _as_2d_rows(hidden)
            m2d, _ = _as_2d_rows(message)
            g2d, _ = _as_2d_rows(gates_2h)
            hidden_size = h2d.shape[1]
            out = _launch_tanh_mix_fwd(h2d, m2d, g2d[:, :hidden_size], g2d[:, hidden_size:])
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(h2d, m2d, g2d)
            ctx.lead = lead
        return out.view(*lead, hidden_size)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        h2d, m2d, g2d = ctx.saved_tensors
        lead, hidden_size = ctx.lead, h2d.shape[1]
        needs_dh, needs_dm, needs_dg = ctx.needs_input_grad
        with torch.autocast(h2d.device.type, enabled=False):
            dgates = torch.empty(g2d.shape, device=g2d.device, dtype=g2d.dtype) if needs_dg else None
            dfg2d = dgates[:, :hidden_size] if dgates is not None else None
            dmg2d = dgates[:, hidden_size:] if dgates is not None else None
            dh, dm = _launch_tanh_mix_bwd(
                h2d, m2d, g2d[:, :hidden_size], g2d[:, hidden_size:], dout, dfg2d, dmg2d, needs_dh, needs_dm
            )
        return (
            None if dh is None else dh.view(*lead, hidden_size),
            None if dm is None else dm.view(*lead, hidden_size),
            None if dgates is None else dgates.view(*lead, 2 * hidden_size),
        )


class _TanhGateMixSeparate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, fg_raw: torch.Tensor, mg_raw: torch.Tensor):
        with torch.autocast(hidden.device.type, enabled=False):
            h2d, lead = _as_2d_rows(hidden)
            m2d, _ = _as_2d_rows(message)
            fg2d, _ = _as_2d_rows(fg_raw)
            mg2d, _ = _as_2d_rows(mg_raw)
            hidden_size = h2d.shape[1]
            out = _launch_tanh_mix_fwd(h2d, m2d, fg2d, mg2d)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(h2d, m2d, fg2d, mg2d)
            ctx.lead = lead
        return out.view(*lead, hidden_size)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        h2d, m2d, fg2d, mg2d = ctx.saved_tensors
        lead, hidden_size = ctx.lead, h2d.shape[1]
        needs_dh, needs_dm, needs_dfg, needs_dmg = ctx.needs_input_grad
        with torch.autocast(h2d.device.type, enabled=False):
            dfg = torch.empty(fg2d.shape, device=fg2d.device, dtype=fg2d.dtype) if needs_dfg else None
            dmg = torch.empty(mg2d.shape, device=mg2d.device, dtype=mg2d.dtype) if needs_dmg else None
            dh, dm = _launch_tanh_mix_bwd(h2d, m2d, fg2d, mg2d, dout, dfg, dmg, needs_dh, needs_dm)
        return (
            None if dh is None else dh.view(*lead, hidden_size),
            None if dm is None else dm.view(*lead, hidden_size),
            None if dfg is None else dfg.view(*lead, hidden_size),
            None if dmg is None else dmg.view(*lead, hidden_size),
        )


def _empty_connected_zeros(
    shape: tuple[int, ...], device: torch.device, dtype: torch.dtype, inputs: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    out = torch.zeros(shape, device=device, dtype=dtype)
    if torch.is_grad_enabled():
        terms = [t for t in inputs if t.requires_grad]
        if terms:
            out = out + sum(t.reshape(-1)[:1].sum().to(dtype) * 0.0 for t in terms)
    return out


def fused_dual_rmsnorm_cat(
    hidden: torch.Tensor,
    message: torch.Tensor,
    *,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dual unweighted fp32 RMSNorm of ``hidden`` and ``message`` concatenated into ``[..., 2H]`` at ``out_dtype``."""
    if hidden.shape != message.shape:
        raise ValueError(f"hidden shape {tuple(hidden.shape)} != message shape {tuple(message.shape)}")
    target_dtype = hidden.dtype if out_dtype is None else out_dtype
    if hidden.numel() == 0:
        return _empty_connected_zeros(
            (*hidden.shape[:-1], 2 * hidden.shape[-1]), hidden.device, target_dtype, (hidden, message)
        )
    can_fuse = (
        fused_message_gate_enabled()
        and hidden.is_cuda
        and message.is_cuda
        and hidden.device == message.device
        and hidden.dtype in _TRITON_DTYPES
        and message.dtype in _TRITON_DTYPES
        and target_dtype in _TRITON_DTYPES
    )
    if not can_fuse:
        hf, mf = hidden.float(), message.float()
        nh = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
        nm = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
        return torch.cat([nh, nm], dim=-1).to(target_dtype)
    return _DualRMSNormCat.apply(hidden, message, float(eps), target_dtype)


def fused_tanh_gate_mix(
    hidden: torch.Tensor,
    message: torch.Tensor,
    *,
    gates_2h: torch.Tensor | None = None,
    fg_raw: torch.Tensor | None = None,
    mg_raw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused fp32 ``(1 - tanh(fg_raw)) * hidden + tanh(mg_raw) * message`` from packed or separate gate logits."""
    if hidden.shape != message.shape:
        raise ValueError(f"hidden shape {tuple(hidden.shape)} != message shape {tuple(message.shape)}")
    has_packed = gates_2h is not None
    has_separate = fg_raw is not None and mg_raw is not None
    if has_packed == has_separate or (not has_separate and (fg_raw is not None or mg_raw is not None)):
        raise ValueError("Pass exactly one of gates_2h or (fg_raw, mg_raw)")
    if gates_2h is not None:
        expected_gates = (*hidden.shape[:-1], 2 * hidden.shape[-1])
        if gates_2h.shape != expected_gates:
            raise ValueError(f"gates_2h shape {tuple(gates_2h.shape)} != expected {expected_gates}")
        gate_tensors: tuple[torch.Tensor, ...] = (gates_2h,)
    else:
        assert fg_raw is not None and mg_raw is not None
        if fg_raw.shape != hidden.shape or mg_raw.shape != hidden.shape:
            raise ValueError(
                f"fg_raw {tuple(fg_raw.shape)} and mg_raw {tuple(mg_raw.shape)} must match hidden {tuple(hidden.shape)}"
            )
        gate_tensors = (fg_raw, mg_raw)
    if hidden.numel() == 0:
        return _empty_connected_zeros(hidden.shape, hidden.device, torch.float32, (hidden, message, *gate_tensors))
    can_fuse = (
        fused_message_gate_enabled()
        and hidden.is_cuda
        and message.is_cuda
        and hidden.device == message.device
        and hidden.dtype in _TRITON_DTYPES
        and message.dtype in _TRITON_DTYPES
        and all(t.is_cuda and t.device == hidden.device and t.dtype in _TRITON_DTYPES for t in gate_tensors)
    )
    if not can_fuse:
        if gates_2h is not None:
            fg_raw, mg_raw = gates_2h.chunk(2, dim=-1)
        assert fg_raw is not None and mg_raw is not None
        return (1.0 - torch.tanh(fg_raw.float())) * hidden.float() + torch.tanh(mg_raw.float()) * message.float()
    if gates_2h is not None:
        return _TanhGateMixPacked.apply(hidden, message, gates_2h)
    return _TanhGateMixSeparate.apply(hidden, message, fg_raw, mg_raw)
