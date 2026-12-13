"""Fused zero-spill Triton Nemotron-H grouped gated RMSNorm kernel (forward + backward),
default-on via ``HALO_FUSED_NEMOTRON_H_GATED_RMSNORM`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

import math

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
    "can_use_triton_nemotron_h_gated_rmsnorm",
    "eager_nemotron_h_gated_rmsnorm",
    "fused_nemotron_h_gated_rmsnorm",
    "fused_nemotron_h_gated_rmsnorm_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_nemotron_h_gated_rmsnorm_enabled() -> bool:
    """Return whether the fused Triton Nemotron-H grouped gated RMSNorm kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_NEMOTRON_H_GATED_RMSNORM", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def eager_nemotron_h_gated_rmsnorm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact eager reference matching ``NemotronHRMSNormGated.forward`` (``norm_before_gate=False``)."""
    input_dtype = hidden_states.dtype
    h = hidden_states.to(torch.float32) * F.silu(gate.to(torch.float32))
    *prefix_dims, last_dim = h.shape
    group_count = last_dim // group_size
    h_group = h.view(*prefix_dims, group_count, group_size)
    variance = h_group.pow(2).mean(-1, keepdim=True)
    h_group = h_group * torch.rsqrt(variance + eps)
    h = h_group.view(*prefix_dims, group_count * group_size)
    return weight * h.to(input_dtype)


def can_use_triton_nemotron_h_gated_rmsnorm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> bool:
    """Return True when the fused Triton Nemotron-H gated RMSNorm kernel can handle the given tensors."""
    if not (
        _HAS_TRITON
        and fused_nemotron_h_gated_rmsnorm_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(hidden_states)
        and _is_plain_cuda_tensor(gate)
        and _is_plain_cuda_tensor(weight)
    ):
        return False
    dev = hidden_states.device
    return (
        gate.device == dev
        and weight.device == dev
        and hidden_states.dtype in _TRITON_DTYPES
        and gate.dtype in _TRITON_DTYPES
        and weight.dtype in _TRITON_DTYPES
        and hidden_states.ndim >= 1
        and gate.shape == hidden_states.shape
        and weight.ndim == 1
        and weight.shape[0] == hidden_states.shape[-1]
        and hidden_states.numel() > 0
        and group_size > 0
        and hidden_states.shape[-1] % group_size == 0
        and math.isfinite(eps)
        and eps > 0.0
    )


def _select_group_launch_config(group_size: int) -> tuple[int, int, bool]:
    if group_size <= 1024:
        block_g = max(64, _next_pow2(group_size))
        num_warps = 8 if block_g == 1024 else 4
        return block_g, num_warps, True
    return 512, 4, False


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "eps"])
    def _nemotron_gated_rmsnorm_fwd_kernel(
        x_ptr,
        gate_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        M,
        D,
        G,
        GROUP_SIZE,
        eps,
        BLOCK_G: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        w_base = g * GROUP_SIZE
        row_base = m * D + w_base
        inv_group = 1.0 / GROUP_SIZE

        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_G).to(tl.int64)
            mask = offs < GROUP_SIZE
            x_f = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
            g_f = tl.load(gate_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g_f)
            silu_g = g_f * sig
            z = x_f * silu_g
            sum_sq = tl.sum(tl.where(mask, z * z, 0.0), axis=0)
            rstd = tl.rsqrt(sum_sq * inv_group + eps)
            tl.store(rstd_ptr + m * G + g, rstd)

            y_norm_cast = (z * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
            w_f = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
            out = (w_f * y_norm_cast).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + row_base + offs, out, mask=mask)
        else:
            sum_sq = 0.0
            for off in range(0, GROUP_SIZE, BLOCK_G):
                offs = off + tl.arange(0, BLOCK_G).to(tl.int64)
                mask = offs < GROUP_SIZE
                x_f = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
                g_f = tl.load(gate_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
                sig = tl.sigmoid(g_f)
                z = x_f * (g_f * sig)
                sum_sq += tl.sum(tl.where(mask, z * z, 0.0), axis=0)

            rstd = tl.rsqrt(sum_sq * inv_group + eps)
            tl.store(rstd_ptr + m * G + g, rstd)

            for off in range(0, GROUP_SIZE, BLOCK_G):
                offs = off + tl.arange(0, BLOCK_G).to(tl.int64)
                mask = offs < GROUP_SIZE
                x_f = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
                g_f = tl.load(gate_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
                sig = tl.sigmoid(g_f)
                z = x_f * (g_f * sig)
                y_norm_cast = (z * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
                w_f = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
                out = (w_f * y_norm_cast).to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + row_base + offs, out, mask=mask)

    @triton.jit(do_not_specialize=["M", "N_SPLITS"])
    def _nemotron_gated_rmsnorm_bwd_kernel(
        x_ptr,
        gate_ptr,
        w_ptr,
        rstd_ptr,
        dout_ptr,
        dx_ptr,
        dgate_ptr,
        dw_part_ptr,
        M,
        D,
        G,
        GROUP_SIZE,
        N_SPLITS,
        BLOCK_G: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
    ):
        split_id = tl.program_id(0)
        g = tl.program_id(1)
        g_i64 = g.to(tl.int64)
        split_i64 = split_id.to(tl.int64)

        base_rows = M // N_SPLITS
        rem = M % N_SPLITS
        m_start = split_id * base_rows + tl.minimum(split_id, rem)
        m_end = m_start + base_rows + tl.where(split_id < rem, 1, 0)

        w_base = g_i64 * GROUP_SIZE
        dw_part_base = split_i64 * D + w_base
        row_offset = m_start.to(tl.int64) * D + w_base
        rstd_offset = m_start.to(tl.int64) * G + g_i64
        inv_group = 1.0 / GROUP_SIZE

        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_G).to(tl.int64)
            mask = offs < GROUP_SIZE
            w_f = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
            dw_acc = tl.zeros([BLOCK_G], dtype=tl.float32)

            for _ in range(m_start, m_end):
                rstd_mg = tl.load(rstd_ptr + rstd_offset).to(tl.float32)
                x_f = tl.load(x_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
                g_f = tl.load(gate_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
                dout_f = tl.load(dout_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)

                sig = tl.sigmoid(g_f)
                silu_g = g_f * sig
                z = x_f * silu_g
                y_norm = z * rstd_mg
                y_norm_cast = y_norm.to(x_ptr.dtype.element_ty).to(tl.float32)

                dw_acc += tl.where(mask, dout_f * y_norm_cast, 0.0)

                dy_norm = dout_f * w_f
                dot = tl.sum(tl.where(mask, dy_norm * y_norm, 0.0), axis=0) * inv_group
                dz = rstd_mg * (dy_norm - y_norm * dot)

                dx = dz * silu_g
                dgate = dz * x_f * (sig * (1.0 + g_f * (1.0 - sig)))

                tl.store(dx_ptr + row_offset + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
                tl.store(dgate_ptr + row_offset + offs, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)

                row_offset += D
                rstd_offset += G

            tl.store(dw_part_ptr + dw_part_base + offs, dw_acc, mask=mask)
        else:
            first_row = 1
            for _ in range(m_start, m_end):
                rstd_mg = tl.load(rstd_ptr + rstd_offset).to(tl.float32)
                dot_acc = 0.0
                for off in range(0, GROUP_SIZE, BLOCK_G):
                    offs = off + tl.arange(0, BLOCK_G).to(tl.int64)
                    mask = offs < GROUP_SIZE
                    x_f = tl.load(x_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
                    g_f = tl.load(gate_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
                    dout_f = tl.load(dout_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
                    w_f = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)

                    sig = tl.sigmoid(g_f)
                    y_norm = (x_f * (g_f * sig)) * rstd_mg
                    dy_norm = dout_f * w_f
                    dot_acc += tl.sum(tl.where(mask, dy_norm * y_norm, 0.0), axis=0)

                dot = dot_acc * inv_group

                for off in range(0, GROUP_SIZE, BLOCK_G):
                    offs = off + tl.arange(0, BLOCK_G).to(tl.int64)
                    mask = offs < GROUP_SIZE
                    x_f = tl.load(x_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
                    g_f = tl.load(gate_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
                    dout_f = tl.load(dout_ptr + row_offset + offs, mask=mask, other=0.0).to(tl.float32)
                    w_f = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)

                    sig = tl.sigmoid(g_f)
                    silu_g = g_f * sig
                    y_norm = (x_f * silu_g) * rstd_mg
                    y_norm_cast = y_norm.to(x_ptr.dtype.element_ty).to(tl.float32)

                    dw_tile = tl.where(mask, dout_f * y_norm_cast, 0.0)
                    if first_row == 1:
                        tl.store(dw_part_ptr + dw_part_base + offs, dw_tile, mask=mask)
                    else:
                        prev_dw = tl.load(dw_part_ptr + dw_part_base + offs, mask=mask, other=0.0)
                        tl.store(dw_part_ptr + dw_part_base + offs, prev_dw + dw_tile, mask=mask)

                    dy_norm = dout_f * w_f
                    dz = rstd_mg * (dy_norm - y_norm * dot)
                    dx = dz * silu_g
                    dgate = dz * x_f * (sig * (1.0 + g_f * (1.0 - sig)))

                    tl.store(dx_ptr + row_offset + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
                    tl.store(dgate_ptr + row_offset + offs, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)

                first_row = 0
                row_offset += D
                rstd_offset += G

    @triton.jit(do_not_specialize=["N_SPLITS"])
    def _nemotron_reduce_dw_kernel(
        dw_part_ptr,
        dw_ptr,
        N_SPLITS,
        D,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        row_off = offs
        for _ in range(0, N_SPLITS):
            acc += tl.load(dw_part_ptr + row_off, mask=mask, other=0.0)
            row_off += D
        tl.store(dw_ptr + offs, acc.to(dw_ptr.dtype.element_ty), mask=mask)


class _NemotronGatedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        D = int(orig_shape[-1])
        M = int(hidden_states.numel() // D) if D > 0 else 0
        G = D // group_size if group_size > 0 else 0

        x_2d = hidden_states.contiguous().view(M, D)
        gate_2d = gate.contiguous().view(M, D)
        w_1d = weight.contiguous().view(D)

        out_dtype = torch.result_type(w_1d, x_2d)
        out_2d = torch.empty((M, D), device=x_2d.device, dtype=out_dtype)
        rstd = torch.empty((M, G), device=x_2d.device, dtype=torch.float32)

        if M > 0 and G > 0:
            block_g, num_warps, single_tile = _select_group_launch_config(group_size)
            with torch.autocast(device_type=x_2d.device.type, enabled=False):
                _nemotron_gated_rmsnorm_fwd_kernel[(M, G)](
                    x_2d,
                    gate_2d,
                    w_1d,
                    out_2d,
                    rstd,
                    M,
                    D,
                    G,
                    group_size,
                    float(eps),
                    BLOCK_G=block_g,
                    SINGLE_TILE=single_tile,
                    num_warps=num_warps,
                    num_stages=2,
                )

        ctx.save_for_backward(x_2d, gate_2d, w_1d, rstd)
        ctx.orig_shape = tuple(orig_shape)
        ctx.group_size = int(group_size)
        return out_2d.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, gate_2d, w_1d, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        group_size = ctx.group_size
        M, D = x_2d.shape
        G = D // group_size

        dout_2d = grad_output.contiguous().view(M, D)
        dx_2d = torch.empty_like(x_2d)
        dgate_2d = torch.empty_like(gate_2d)

        if M == 0 or G == 0:
            dweight = torch.zeros_like(w_1d)
            return dx_2d.view(orig_shape), dgate_2d.view(orig_shape), dweight, None, None

        n_splits = min(64, M)
        dw_part = torch.empty((n_splits, D), device=x_2d.device, dtype=torch.float32)
        dweight = torch.empty_like(w_1d)

        block_g, num_warps, single_tile = _select_group_launch_config(group_size)
        with torch.autocast(device_type=x_2d.device.type, enabled=False):
            _nemotron_gated_rmsnorm_bwd_kernel[(n_splits, G)](
                x_2d,
                gate_2d,
                w_1d,
                rstd,
                dout_2d,
                dx_2d,
                dgate_2d,
                dw_part,
                M,
                D,
                G,
                group_size,
                n_splits,
                BLOCK_G=block_g,
                SINGLE_TILE=single_tile,
                num_warps=num_warps,
                num_stages=2,
            )

            block_d = 256
            _nemotron_reduce_dw_kernel[(triton.cdiv(D, block_d),)](
                dw_part,
                dweight,
                n_splits,
                D,
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=2,
            )

        return dx_2d.view(orig_shape), dgate_2d.view(orig_shape), dweight, None, None


def _run_triton_nemotron_h_gated_rmsnorm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    return _NemotronGatedRMSNormFn.apply(hidden_states, gate, weight, int(group_size), float(eps))


def fused_nemotron_h_gated_rmsnorm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute Nemotron-H grouped gated RMSNorm via Triton on CUDA when enabled, else eager."""
    if not can_use_triton_nemotron_h_gated_rmsnorm(hidden_states, gate, weight, group_size, eps):
        return eager_nemotron_h_gated_rmsnorm(hidden_states, gate, weight, group_size, eps)
    return _run_triton_nemotron_h_gated_rmsnorm(hidden_states, gate, weight, group_size, eps)
