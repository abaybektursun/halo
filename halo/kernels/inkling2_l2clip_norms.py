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

"""Fused zero-spill Triton Inkling-2 L2Clip, ScaledL2Clip, LogScaledL2Clip, and RMSNorm kernels (F+B).

Controlled by ``HALO_FUSED_L2CLIP_NORMS`` (default-on); bypassed under ``torch.compile`` so
TorchInductor keeps vertical fusion on compiled decode.
"""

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
    "eager_l2clip_norm",
    "fused_inkling2_rmsnorm",
    "fused_l2clip",
    "fused_l2clip_norm",
    "fused_l2clip_norms_enabled",
    "fused_log_scaled_l2clip",
    "fused_scaled_l2clip",
    "fused_unweighted_rmsnorm",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SMALL_D_THRESHOLD = 128
_LARGE_BLOCK_D = 512


def fused_l2clip_norms_enabled() -> bool:
    """Return whether the fused Triton Inkling-2 L2Clip / RMSNorm kernel family is enabled."""
    return fused_kernel_enabled("HALO_FUSED_L2CLIP_NORMS", True)


def _is_cuda_tensor(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda


def _broadcastable_shape(src_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> bool:
    try:
        torch.broadcast_shapes(src_shape, target_shape)
    except RuntimeError:
        return False
    # Ensure src_shape broadcasts *into* target_shape without growing target_shape.
    return torch.broadcast_shapes(src_shape, target_shape) == target_shape


def eager_l2clip_norm(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    threshold: float = 0.0,
    log_scaling_alpha: float = 0.1,
    log_scaling_n_floor: float = 8192.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact fp32-promoted reference matching ``Inkling2Loop{L2Clip,ScaledL2Clip,LogScaledL2Clip,RMSNorm}``."""
    input_dtype = hidden_states.dtype
    if threshold <= 0.0:
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        y = x * torch.rsqrt(variance + eps)
        if scale is not None:
            y = scale * y
        return y.to(input_dtype)

    x = hidden_states.float()
    if scale is not None:
        x = x * scale.float()
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    y = (x * (threshold / (norm + eps)).clamp(max=1.0)).to(input_dtype)
    if position_ids is not None:
        log_scale = 1.0 + log_scaling_alpha * torch.log(
            ((position_ids + 1).float() / log_scaling_n_floor).clamp(min=1.0)
        )
        y = (y.float() * log_scale[..., None, None]).to(input_dtype)
    return y


def _can_use_triton_l2clip_norm(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    threshold: float,
    log_scaling_n_floor: float,
    eps: float,
) -> bool:
    if not (
        _HAS_TRITON
        and fused_l2clip_norms_enabled()
        and not torch.compiler.is_compiling()
        and _is_cuda_tensor(hidden_states)
        and type(hidden_states) is torch.Tensor
        and hidden_states.ndim >= 2
        and hidden_states.numel() > 0
        and hidden_states.shape[-1] > 0
        and hidden_states.dtype in _TRITON_DTYPES
        and math.isfinite(threshold)
        and math.isfinite(eps)
        and eps >= 0.0
    ):
        return False
    if scale is not None:
        if not (
            _is_cuda_tensor(scale)
            and type(scale.data) is torch.Tensor
            and scale.device == hidden_states.device
            and scale.dtype in _TRITON_DTYPES
        ):
            return False
        if scale.ndim == 1:
            if scale.shape[0] != hidden_states.shape[-1]:
                return False
        elif scale.ndim == 2:
            if hidden_states.ndim < 3 or tuple(scale.shape) != tuple(hidden_states.shape[-2:]):
                return False
        else:
            return False
    if position_ids is not None:
        if threshold <= 0.0:
            return False
        if not (
            _is_cuda_tensor(position_ids)
            and type(position_ids) is torch.Tensor
            and position_ids.device == hidden_states.device
            and hidden_states.ndim >= 3
            and log_scaling_n_floor > 0.0
            and math.isfinite(log_scaling_n_floor)
            and _broadcastable_shape(tuple(position_ids.shape), tuple(hidden_states.shape[:-2]))
        ):
            return False
        if scale is not None and scale.ndim == 1:
            # 1D scale broadcasts over G=1 while LogScale expects trailing (G, D) dims.
            return False
    return True


def _normalize_tensors(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    grad_output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, int, int, int]:
    """Flatten arbitrary valid input ranks into contiguous ``(M, G, D)`` plus broadcast ``pos_flat`` ``(M,)``."""
    orig_shape = hidden_states.shape
    if scale is not None and scale.ndim == 2:
        g, d = int(scale.shape[0]), int(scale.shape[1])
        lead_shape = orig_shape[:-2]
        m = math.prod(lead_shape)
        x = hidden_states.contiguous().reshape(m, g, d)
        dy = grad_output.contiguous().reshape(m, g, d) if grad_output is not None else None
        sc = scale.contiguous()
        pos_flat = (
            torch.broadcast_to(position_ids, lead_shape).contiguous().reshape(-1)
            if position_ids is not None
            else x.reshape(-1)
        )
        return x, dy, sc, pos_flat, m, g, d

    if scale is not None and scale.ndim == 1:
        d = int(scale.shape[0])
        g = 1
        m = hidden_states.numel() // d
        x = hidden_states.contiguous().reshape(m, 1, d)
        dy = grad_output.contiguous().reshape(m, 1, d) if grad_output is not None else None
        sc = scale.contiguous().unsqueeze(0)
        return x, dy, sc, x.reshape(-1), m, g, d

    # scale is None
    if position_ids is not None or len(orig_shape) == 4:
        g, d = int(orig_shape[-2]), int(orig_shape[-1])
        lead_shape = orig_shape[:-2]
        m = math.prod(lead_shape)
        x = hidden_states.contiguous().reshape(m, g, d)
        dy = grad_output.contiguous().reshape(m, g, d) if grad_output is not None else None
        pos_flat = (
            torch.broadcast_to(position_ids, lead_shape).contiguous().reshape(-1)
            if position_ids is not None
            else x.reshape(-1)
        )
        return x, dy, x, pos_flat, m, g, d

    d = int(orig_shape[-1])
    g = 1
    m = hidden_states.numel() // d
    x = hidden_states.contiguous().reshape(m, 1, d)
    dy = grad_output.contiguous().reshape(m, 1, d) if grad_output is not None else None
    return x, dy, x, x.reshape(-1), m, g, d


if _HAS_TRITON:

    def _torch_to_tl_dtype(dtype: torch.dtype):
        if dtype == torch.bfloat16:
            return tl.bfloat16
        if dtype == torch.float16:
            return tl.float16
        return tl.float32

    @triton.jit(do_not_specialize=["M", "S"])
    def _l2clip_norm_fwd_small_k(
        x_ptr,
        scale_ptr,
        pos_ptr,
        out_ptr,
        M,
        S,
        G: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
        threshold,
        log_alpha,
        log_n_floor,
        eps,
        HAS_SCALE: tl.constexpr,
        HAS_POS: tl.constexpr,
        IS_RMS: tl.constexpr,
        TRANSPOSE_OUT: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D
        base = m * (G * D) + g * D
        x = tl.load(x_ptr + base + offs_d, mask=mask_d, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_SCALE:
            s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if IS_RMS:
            sum_sq = tl.sum(x * x, axis=0)
            inv_r = tl.rsqrt(sum_sq / D + eps)
            if HAS_SCALE:  # noqa: SIM108 - static constexpr branch pruning for Triton JIT
                y = x * inv_r * s
            else:
                y = x * inv_r
        else:
            if HAS_SCALE:  # noqa: SIM108 - static constexpr branch pruning for Triton JIT
                u = x * s
            else:
                u = x
            sum_sq = tl.sum(u * u, axis=0)
            norm = tl.sqrt(sum_sq)
            clip = tl.minimum(1.0, threshold / (norm + eps))
            y = u * clip
            if HAS_POS:
                pos = tl.load(pos_ptr + m).to(tl.float32)
                ratio = (pos + 1.0) / log_n_floor
                ratio = tl.maximum(ratio, 1.0)
                tau = 1.0 + log_alpha * tl.log(ratio)
                y = y.to(OUT_DTYPE).to(tl.float32) * tau
        if TRANSPOSE_OUT:
            b = m // S
            s_idx = m % S
            out_base = ((b * G + g) * S + s_idx) * D
            tl.store(out_ptr + out_base + offs_d, y.to(OUT_DTYPE), mask=mask_d, eviction_policy="evict_first")
        else:
            tl.store(out_ptr + base + offs_d, y.to(OUT_DTYPE), mask=mask_d, eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["M"])
    def _l2clip_norm_fwd_large_k(
        x_ptr,
        scale_ptr,
        pos_ptr,
        out_ptr,
        M,
        G: tl.constexpr,
        D,
        BLOCK_D: tl.constexpr,
        threshold,
        log_alpha,
        log_n_floor,
        eps,
        HAS_SCALE: tl.constexpr,
        HAS_POS: tl.constexpr,
        IS_RMS: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        base = m * G * D + g * D
        sum_sq = 0.0
        for start in range(0, D, BLOCK_D):
            offs_d = start + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            x = tl.load(x_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if IS_RMS:
                sum_sq += tl.sum(x * x, axis=0)
            else:
                if HAS_SCALE:
                    s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    u = x * s
                else:
                    u = x
                sum_sq += tl.sum(u * u, axis=0)
        if IS_RMS:
            inv_r = tl.rsqrt(sum_sq / D + eps)
        else:
            norm = tl.sqrt(sum_sq)
            clip = tl.minimum(1.0, threshold / (norm + eps))
        if HAS_POS:
            pos = tl.load(pos_ptr + m).to(tl.float32)
            ratio = (pos + 1.0) / log_n_floor
            ratio = tl.maximum(ratio, 1.0)
            tau = 1.0 + log_alpha * tl.log(ratio)
        for start in range(0, D, BLOCK_D):
            offs_d = start + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            x = tl.load(x_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if IS_RMS:
                if HAS_SCALE:
                    s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    y = x * inv_r * s
                else:
                    y = x * inv_r
            else:
                if HAS_SCALE:
                    s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    u = x * s
                else:
                    u = x
                y = u * clip
                if HAS_POS:
                    y = y.to(OUT_DTYPE).to(tl.float32) * tau
            tl.store(out_ptr + base + offs_d, y.to(OUT_DTYPE), mask=mask_d)

    @triton.jit(do_not_specialize=["M", "S", "NUM_SPLITS"])
    def _l2clip_norm_bwd_small_k(
        dy_ptr,
        x_ptr,
        scale_ptr,
        pos_ptr,
        dx_ptr,
        ds_part_ptr,
        M,
        S,
        G: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
        NUM_SPLITS,
        threshold,
        log_alpha,
        log_n_floor,
        eps,
        HAS_SCALE: tl.constexpr,
        HAS_POS: tl.constexpr,
        IS_RMS: tl.constexpr,
        COMPUTE_DSCALE: tl.constexpr,
        TRANSPOSE_OUT: tl.constexpr,
        IN_DTYPE: tl.constexpr,
    ):
        split_id = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D
        if HAS_SCALE:
            s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if COMPUTE_DSCALE:
            ds_acc = tl.zeros([BD], dtype=tl.float32)
        m = split_id
        while m < M:
            base = m * (G * D) + g * D
            x = tl.load(x_ptr + base + offs_d, mask=mask_d, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if TRANSPOSE_OUT:
                b = m // S
                s_idx = m % S
                dy_base = ((b * G + g) * S + s_idx) * D
                dy = tl.load(dy_ptr + dy_base + offs_d, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            else:
                dy = tl.load(dy_ptr + base + offs_d, mask=mask_d, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            if IS_RMS:
                sum_sq = tl.sum(x * x, axis=0)
                inv_r = tl.rsqrt(sum_sq / D + eps)
                if HAS_SCALE:  # noqa: SIM108 - static constexpr branch pruning for Triton JIT
                    dy_s = dy * s
                else:
                    dy_s = dy
                dot = tl.sum(dy_s * x, axis=0)
                d_x = inv_r * (dy_s - (dot * inv_r * inv_r / D) * x)
                if COMPUTE_DSCALE:
                    ds_acc += dy * (x * inv_r)
            else:
                if HAS_SCALE:  # noqa: SIM108 - static constexpr branch pruning for Triton JIT
                    u = x * s
                else:
                    u = x
                sum_sq = tl.sum(u * u, axis=0)
                norm = tl.sqrt(sum_sq)
                clipped = threshold < (norm + eps)
                c = tl.where(clipped, threshold / (norm + eps), 1.0)
                if HAS_POS:
                    pos = tl.load(pos_ptr + m).to(tl.float32)
                    ratio = (pos + 1.0) / log_n_floor
                    ratio = tl.maximum(ratio, 1.0)
                    tau = 1.0 + log_alpha * tl.log(ratio)
                    g_scaled = dy * tau
                else:
                    g_scaled = dy
                dot = tl.sum(g_scaled * u, axis=0)
                denom = tl.where(clipped & (norm > 0.0), norm * (norm + eps), 1.0)
                d_u = tl.where(clipped, c * (g_scaled - (dot / denom) * u), g_scaled)
                if HAS_SCALE:
                    d_x = d_u * s
                    if COMPUTE_DSCALE:
                        ds_acc += d_u * x
                else:
                    d_x = d_u
            tl.store(dx_ptr + base + offs_d, d_x.to(IN_DTYPE), mask=mask_d, eviction_policy="evict_first")
            m += NUM_SPLITS
        if COMPUTE_DSCALE:
            ds_base = split_id * (G * D) + g * D
            tl.store(ds_part_ptr + ds_base + offs_d, ds_acc, mask=mask_d)

    @triton.jit(do_not_specialize=["M", "NUM_SPLITS"])
    def _l2clip_norm_bwd_large_k(
        dy_ptr,
        x_ptr,
        scale_ptr,
        pos_ptr,
        dx_ptr,
        ds_part_ptr,
        M,
        G: tl.constexpr,
        D,
        NUM_SPLITS,
        BLOCK_D: tl.constexpr,
        threshold,
        log_alpha,
        log_n_floor,
        eps,
        HAS_SCALE: tl.constexpr,
        HAS_POS: tl.constexpr,
        IS_RMS: tl.constexpr,
        COMPUTE_DSCALE: tl.constexpr,
        IN_DTYPE: tl.constexpr,
    ):
        split_id = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        ds_base = split_id * G * D + g * D
        m = split_id
        while m < M:
            base = m * G * D + g * D
            sum_sq = 0.0
            dot_val = 0.0
            for start in range(0, D, BLOCK_D):
                offs_d = start + tl.arange(0, BLOCK_D)
                mask_d = offs_d < D
                x = tl.load(x_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                if IS_RMS:
                    sum_sq += tl.sum(x * x, axis=0)
                    if HAS_SCALE:
                        s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                        dot_val += tl.sum(dy * s * x, axis=0)
                    else:
                        dot_val += tl.sum(dy * x, axis=0)
                else:
                    if HAS_SCALE:
                        s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                        u = x * s
                    else:
                        u = x
                    sum_sq += tl.sum(u * u, axis=0)
            if IS_RMS:
                inv_r = tl.rsqrt(sum_sq / D + eps)
            else:
                norm = tl.sqrt(sum_sq)
                clipped = threshold < (norm + eps)
                c = tl.where(clipped, threshold / (norm + eps), 1.0)
                if HAS_POS:
                    pos = tl.load(pos_ptr + m).to(tl.float32)
                    ratio = (pos + 1.0) / log_n_floor
                    ratio = tl.maximum(ratio, 1.0)
                    tau = 1.0 + log_alpha * tl.log(ratio)
                for start in range(0, D, BLOCK_D):
                    offs_d = start + tl.arange(0, BLOCK_D)
                    mask_d = offs_d < D
                    dy = tl.load(dy_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    if HAS_SCALE:
                        u_s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                        u = tl.load(x_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32) * u_s
                    else:
                        u = tl.load(x_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                    if HAS_POS:  # noqa: SIM108 - static constexpr branch pruning for Triton JIT
                        g_scaled = dy * tau
                    else:
                        g_scaled = dy
                    dot_val += tl.sum(g_scaled * u, axis=0)
            for start in range(0, D, BLOCK_D):
                offs_d = start + tl.arange(0, BLOCK_D)
                mask_d = offs_d < D
                x = tl.load(x_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                if IS_RMS:
                    if HAS_SCALE:
                        s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                        dy_s = dy * s
                    else:
                        dy_s = dy
                    d_x = inv_r * (dy_s - (dot_val * inv_r * inv_r / D) * x)
                    tl.store(dx_ptr + base + offs_d, d_x.to(IN_DTYPE), mask=mask_d)
                    if COMPUTE_DSCALE:
                        ds_val = dy * (x * inv_r)
                        if m == split_id:
                            tl.store(ds_part_ptr + ds_base + offs_d, ds_val, mask=mask_d)
                        else:
                            prev_ds = tl.load(ds_part_ptr + ds_base + offs_d, mask=mask_d, other=0.0)
                            tl.store(ds_part_ptr + ds_base + offs_d, prev_ds + ds_val, mask=mask_d)
                else:
                    if HAS_SCALE:
                        s = tl.load(scale_ptr + g * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                        u = x * s
                    else:
                        u = x
                    if HAS_POS:  # noqa: SIM108 - static constexpr branch pruning for Triton JIT
                        g_scaled = dy * tau
                    else:
                        g_scaled = dy
                    denom = tl.where(clipped & (norm > 0.0), norm * (norm + eps), 1.0)
                    d_u = tl.where(clipped, c * (g_scaled - (dot_val / denom) * u), g_scaled)
                    if HAS_SCALE:  # noqa: SIM108 - static constexpr branch pruning for Triton JIT
                        d_x = d_u * s
                    else:
                        d_x = d_u
                    tl.store(dx_ptr + base + offs_d, d_x.to(IN_DTYPE), mask=mask_d)
                    if HAS_SCALE and COMPUTE_DSCALE:
                        ds_val = d_u * x
                        if m == split_id:
                            tl.store(ds_part_ptr + ds_base + offs_d, ds_val, mask=mask_d)
                        else:
                            prev_ds = tl.load(ds_part_ptr + ds_base + offs_d, mask=mask_d, other=0.0)
                            tl.store(ds_part_ptr + ds_base + offs_d, prev_ds + ds_val, mask=mask_d)
            m += NUM_SPLITS

    @triton.jit(do_not_specialize=["NUM_SPLITS", "D"])
    def _reduce_dscale_k(
        part_ptr,
        out_ptr,
        NUM_SPLITS,
        G: tl.constexpr,
        D,
        BD: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_d = offs_d < D
        gd_stride = tl.full([], G, tl.int64) * D
        g_base = g * D
        acc = tl.zeros([BD], dtype=tl.float32)
        for i in range(NUM_SPLITS):
            val = tl.load(part_ptr + i * gd_stride + g_base + offs_d, mask=mask_d, other=0.0)
            acc += val
        tl.store(out_ptr + g_base + offs_d, acc, mask=mask_d)


def _fwd_impl(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    threshold: float,
    log_alpha: float,
    log_n_floor: float,
    eps: float,
    transpose_out: bool = False,
) -> torch.Tensor:
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        orig_shape = hidden_states.shape
        is_rms = threshold <= 0.0
        has_scale = scale is not None
        has_pos = position_ids is not None
        x, _, sc, pos_flat, m, g, d = _normalize_tensors(hidden_states, scale, position_ids)
        fused_transpose = bool(transpose_out and len(orig_shape) == 4 and d <= _SMALL_D_THRESHOLD)
        seq_len = int(orig_shape[1]) if fused_transpose else 1
        out_tl = _torch_to_tl_dtype(hidden_states.dtype)
        if d <= _SMALL_D_THRESHOLD:
            bd = max(16, triton.next_power_of_2(d))
            if fused_transpose:
                out = torch.empty(
                    (orig_shape[0], orig_shape[2], orig_shape[1], orig_shape[3]),
                    device=x.device,
                    dtype=x.dtype,
                )
            else:
                out = torch.empty_like(x)
            _l2clip_norm_fwd_small_k[(m, g)](
                x,
                sc,
                pos_flat,
                out,
                m,
                seq_len,
                g,
                d,
                bd,
                threshold,
                log_alpha,
                log_n_floor,
                eps,
                has_scale,
                has_pos,
                is_rms,
                fused_transpose,
                out_tl,
                num_warps=1,
            )
            return out if fused_transpose else out.reshape(orig_shape)
        out = torch.empty_like(x)
        _l2clip_norm_fwd_large_k[(m, g)](
            x,
            sc,
            pos_flat,
            out,
            m,
            g,
            d,
            _LARGE_BLOCK_D,
            threshold,
            log_alpha,
            log_n_floor,
            eps,
            has_scale,
            has_pos,
            is_rms,
            out_tl,
            num_warps=8,
        )
        res = out.reshape(orig_shape)
        return res.transpose(1, 2).contiguous() if transpose_out else res


class _FusedL2ClipNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
        eps: float,
        transpose_out: bool = False,
    ) -> torch.Tensor:
        out = _fwd_impl(
            hidden_states,
            scale,
            position_ids,
            threshold,
            log_alpha,
            log_n_floor,
            eps,
            transpose_out=transpose_out,
        )
        if any(ctx.needs_input_grad[:2]):
            ctx.save_for_backward(hidden_states, scale, position_ids)
            ctx.threshold = threshold
            ctx.log_alpha = log_alpha
            ctx.log_n_floor = log_n_floor
            ctx.eps = eps
            ctx.transpose_out = bool(transpose_out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        need_x, need_scale = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_x or need_scale):
            return None, None, None, None, None, None, None, None

        hidden_states, scale, position_ids = ctx.saved_tensors
        threshold = ctx.threshold
        log_alpha = ctx.log_alpha
        log_n_floor = ctx.log_n_floor
        eps = ctx.eps
        transpose_out = ctx.transpose_out
        is_rms = threshold <= 0.0
        orig_shape = hidden_states.shape
        has_scale = scale is not None
        has_pos = position_ids is not None
        compute_dscale = has_scale and need_scale
        fused_transpose = bool(transpose_out and len(orig_shape) == 4 and orig_shape[-1] <= _SMALL_D_THRESHOLD)
        seq_len = int(orig_shape[1]) if fused_transpose else 1

        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            if fused_transpose:
                x, _, sc, pos_flat, m, g, d = _normalize_tensors(hidden_states, scale, position_ids, None)
                dy = grad_output.contiguous()
            else:
                grad_in = grad_output.transpose(1, 2) if transpose_out else grad_output
                x, dy, sc, pos_flat, m, g, d = _normalize_tensors(hidden_states, scale, position_ids, grad_in)
            assert dy is not None
            dx = torch.empty_like(x)
            in_tl = _torch_to_tl_dtype(hidden_states.dtype)

            d_scale = None
            if d <= _SMALL_D_THRESHOLD:
                bd = max(16, triton.next_power_of_2(d))
                num_splits = min(m, 32) if compute_dscale else m
                ds_part = (
                    torch.empty((num_splits, g, d), dtype=torch.float32, device=x.device) if compute_dscale else dx
                )
                _l2clip_norm_bwd_small_k[(num_splits, g)](
                    dy,
                    x,
                    sc,
                    pos_flat,
                    dx,
                    ds_part,
                    m,
                    seq_len,
                    g,
                    d,
                    bd,
                    num_splits,
                    threshold,
                    log_alpha,
                    log_n_floor,
                    eps,
                    has_scale,
                    has_pos,
                    is_rms,
                    compute_dscale,
                    fused_transpose,
                    in_tl,
                    num_warps=1,
                )
                if compute_dscale:
                    d_scale_out = torch.empty((g, d), dtype=torch.float32, device=x.device)
                    _reduce_dscale_k[(g, 1)](
                        ds_part,
                        d_scale_out,
                        num_splits,
                        g,
                        d,
                        bd,
                        num_warps=2,
                    )
                    assert scale is not None
                    d_scale = d_scale_out.to(scale.dtype)
                    if scale.ndim == 1:
                        d_scale = d_scale.squeeze(0)
            else:
                num_splits = min(m, 32) if compute_dscale else m
                ds_part = (
                    torch.empty((num_splits, g, d), dtype=torch.float32, device=x.device) if compute_dscale else dx
                )
                _l2clip_norm_bwd_large_k[(num_splits, g)](
                    dy,
                    x,
                    sc,
                    pos_flat,
                    dx,
                    ds_part,
                    m,
                    g,
                    d,
                    num_splits,
                    _LARGE_BLOCK_D,
                    threshold,
                    log_alpha,
                    log_n_floor,
                    eps,
                    has_scale,
                    has_pos,
                    is_rms,
                    compute_dscale,
                    in_tl,
                    num_warps=8,
                )
                if compute_dscale:
                    d_scale_out = torch.empty((g, d), dtype=torch.float32, device=x.device)
                    _reduce_dscale_k[(g, triton.cdiv(d, _LARGE_BLOCK_D))](
                        ds_part,
                        d_scale_out,
                        num_splits,
                        g,
                        d,
                        _LARGE_BLOCK_D,
                        num_warps=4,
                    )
                    assert scale is not None
                    d_scale = d_scale_out.to(scale.dtype)
                    if scale.ndim == 1:
                        d_scale = d_scale.squeeze(0)

            dx_out = dx.reshape(orig_shape) if need_x else None
            return dx_out, d_scale, None, None, None, None, None, None


def fused_l2clip_norm(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    threshold: float = 0.0,
    log_scaling_alpha: float = 0.1,
    log_scaling_n_floor: float = 8192.0,
    eps: float = 1e-6,
    transpose_out: bool = False,
) -> torch.Tensor:
    """Unified fused Triton entry point for Inkling-2 L2Clip, ScaledL2Clip, LogScaledL2Clip, and RMSNorm."""
    thr = float(threshold)
    alpha = float(log_scaling_alpha)
    n_floor = float(log_scaling_n_floor)
    eps_f = float(eps)
    if not _can_use_triton_l2clip_norm(hidden_states, scale, position_ids, thr, n_floor, eps_f):
        out = eager_l2clip_norm(
            hidden_states,
            scale,
            position_ids,
            threshold=thr,
            log_scaling_alpha=alpha,
            log_scaling_n_floor=n_floor,
            eps=eps_f,
        )
        return out.transpose(1, 2).contiguous() if transpose_out else out
    if torch.is_grad_enabled() and (hidden_states.requires_grad or (scale is not None and scale.requires_grad)):
        return _FusedL2ClipNormFn.apply(
            hidden_states, scale, position_ids, thr, alpha, n_floor, eps_f, bool(transpose_out)
        )
    return _fwd_impl(
        hidden_states,
        scale,
        position_ids,
        thr,
        alpha,
        n_floor,
        eps_f,
        transpose_out=bool(transpose_out),
    )


def fused_l2clip(
    hidden_states: torch.Tensor, threshold: float, *, eps: float = 1e-6, transpose_out: bool = False
) -> torch.Tensor:
    """Fused Triton ``Inkling2LoopL2Clip``."""
    return fused_l2clip_norm(hidden_states, None, None, threshold=threshold, eps=eps, transpose_out=transpose_out)


def fused_scaled_l2clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor,
    threshold: float,
    *,
    eps: float = 1e-6,
    transpose_out: bool = False,
) -> torch.Tensor:
    """Fused Triton ``Inkling2LoopScaledL2Clip``."""
    return fused_l2clip_norm(hidden_states, scale, None, threshold=threshold, eps=eps, transpose_out=transpose_out)


def fused_log_scaled_l2clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor,
    position_ids: torch.Tensor,
    threshold: float,
    log_scaling_alpha: float,
    log_scaling_n_floor: float,
    *,
    eps: float = 1e-6,
    transpose_out: bool = False,
) -> torch.Tensor:
    """Fused Triton ``Inkling2LoopLogScaledL2Clip``."""
    return fused_l2clip_norm(
        hidden_states,
        scale,
        position_ids,
        threshold=threshold,
        log_scaling_alpha=log_scaling_alpha,
        log_scaling_n_floor=log_scaling_n_floor,
        eps=eps,
        transpose_out=transpose_out,
    )


def fused_inkling2_rmsnorm(hidden_states: torch.Tensor, weight: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Fused Triton ``Inkling2LoopRMSNorm`` (Gemma fp32 weight multiply)."""
    return fused_l2clip_norm(hidden_states, weight, None, threshold=0.0, eps=eps)


def fused_unweighted_rmsnorm(
    hidden_states: torch.Tensor, *, eps: float = 1e-6, transpose_out: bool = False
) -> torch.Tensor:
    """Fused Triton weightless ``Inkling2LoopUnweightedRMSNorm`` with optional ``[B, S, H, D] -> [B, H, S, D]``."""
    return fused_l2clip_norm(hidden_states, None, None, threshold=0.0, eps=eps, transpose_out=transpose_out)
