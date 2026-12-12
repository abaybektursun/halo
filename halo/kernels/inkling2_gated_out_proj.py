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

"""Fused zero-spill Triton Inkling-2 gated attention output activation kernel (full F+B).

Computes ``(attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)``
and its analytical backward pass in a single streaming Triton pass per direction with
``evict_first`` cache hints, saving intermediate fp32 ``gate`` activations across all
attention layers during SDPO training while accelerating eager decode.

Controlled by ``HALO_FUSED_GATED_OUT_PROJ`` (default-on, or ``HALO_FUSED_ALL_PROMOTED=0``
to opt out). Bypassed automatically under ``torch.compile`` (compiler law ``K11``) so
TorchInductor retains vertical fusion with zero custom-op boundaries.
"""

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
    "eager_gated_out_proj_act",
    "fused_gated_out_proj_act",
    "fused_gated_out_proj_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_gated_out_proj_enabled() -> bool:
    """Return whether the fused Triton Inkling-2 gated output projection activation is enabled."""
    return fused_kernel_enabled("HALO_FUSED_GATED_OUT_PROJ", True)


def _is_cuda_tensor(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda


def eager_gated_out_proj_act(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Exact fp32-promoted reference matching ``Inkling2LoopGatedOutputProjection``."""
    gate = torch.sigmoid(gate_logits.float())
    return (attn_output.float() * gate).to(attn_output.dtype)


def _can_use_triton_gated_out_proj(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and fused_gated_out_proj_enabled()
        and not torch.compiler.is_compiling()
        and _is_cuda_tensor(attn_output)
        and _is_cuda_tensor(gate_logits)
        and type(attn_output) is torch.Tensor
        and type(gate_logits) is torch.Tensor
        and attn_output.device == gate_logits.device
        and attn_output.shape == gate_logits.shape
        and attn_output.numel() > 0
        and attn_output.dtype in _TRITON_DTYPES
        and gate_logits.dtype in _TRITON_DTYPES
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N"])
    def _gated_out_proj_act_fwd_k(
        attn_ptr,
        gate_ptr,
        out_ptr,
        N,
        BLOCK: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        if EVEN_N:
            offs = tl.max_contiguous(tl.multiple_of(offs, 8), BLOCK)
            a = tl.load(attn_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            g = tl.load(gate_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            out = a * tl.sigmoid(g)
            tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), eviction_policy="evict_first")
        else:
            mask = offs < N
            a = tl.load(attn_ptr + offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
            g = tl.load(gate_ptr + offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
            out = a * tl.sigmoid(g)
            tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")

    @triton.jit(do_not_specialize=["N"])
    def _gated_out_proj_act_bwd_k(
        dy_ptr,
        attn_ptr,
        gate_ptr,
        da_ptr,
        dg_ptr,
        N,
        BLOCK: tl.constexpr,
        EVEN_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        if EVEN_N:
            offs = tl.max_contiguous(tl.multiple_of(offs, 8), BLOCK)
            dy = tl.load(dy_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            a = tl.load(attn_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            g = tl.load(gate_ptr + offs, eviction_policy="evict_first").to(tl.float32)
            sig = tl.sigmoid(g)
            da = dy * sig
            dg = dy * a * sig * (1.0 - sig)
            tl.store(da_ptr + offs, da.to(da_ptr.dtype.element_ty), eviction_policy="evict_first")
            tl.store(dg_ptr + offs, dg.to(dg_ptr.dtype.element_ty), eviction_policy="evict_first")
        else:
            mask = offs < N
            dy = tl.load(dy_ptr + offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
            a = tl.load(attn_ptr + offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
            g = tl.load(gate_ptr + offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
            sig = tl.sigmoid(g)
            da = dy * sig
            dg = dy * a * sig * (1.0 - sig)
            tl.store(da_ptr + offs, da.to(da_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")
            tl.store(dg_ptr + offs, dg.to(dg_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first")


def _select_block(n: int) -> int:
    if n >= 65536:
        return 2048
    if n >= 4096:
        return 1024
    return 512


def _launch_fwd(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=attn_output.device.type, enabled=False):
        attn_flat = attn_output.contiguous().view(-1)
        gate_flat = gate_logits.contiguous().view(-1)
        n = attn_flat.numel()
        out_flat = torch.empty_like(attn_flat)
        block = _select_block(n)
        even_n = (
            (n % block == 0)
            and (attn_flat.data_ptr() % 16 == 0)
            and (gate_flat.data_ptr() % 16 == 0)
            and (out_flat.data_ptr() % 16 == 0)
        )
        grid = ((n + block - 1) // block,)
        nw = 8 if block >= 1024 else 4
        _gated_out_proj_act_fwd_k[grid](
            attn_flat,
            gate_flat,
            out_flat,
            n,
            BLOCK=block,
            EVEN_N=even_n,
            num_warps=nw,
        )
        return out_flat.view_as(attn_output)


def _launch_bwd(
    dy: torch.Tensor, attn_output: torch.Tensor, gate_logits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.autocast(device_type=attn_output.device.type, enabled=False):
        dy_flat = dy.contiguous().view(-1)
        attn_flat = attn_output.contiguous().view(-1)
        gate_flat = gate_logits.contiguous().view(-1)
        n = dy_flat.numel()
        da_flat = torch.empty_like(attn_flat)
        dg_flat = torch.empty_like(gate_flat)
        block = _select_block(n)
        even_n = (
            (n % block == 0)
            and (dy_flat.data_ptr() % 16 == 0)
            and (attn_flat.data_ptr() % 16 == 0)
            and (gate_flat.data_ptr() % 16 == 0)
            and (da_flat.data_ptr() % 16 == 0)
            and (dg_flat.data_ptr() % 16 == 0)
        )
        grid = ((n + block - 1) // block,)
        nw = 8 if block >= 1024 else 4
        _gated_out_proj_act_bwd_k[grid](
            dy_flat,
            attn_flat,
            gate_flat,
            da_flat,
            dg_flat,
            n,
            BLOCK=block,
            EVEN_N=even_n,
            num_warps=nw,
        )
        return da_flat.view_as(attn_output), dg_flat.view_as(gate_logits)


class _GatedOutProjActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        out = _launch_fwd(attn_output, gate_logits)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(attn_output, gate_logits)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        need_a, need_g = ctx.needs_input_grad
        if not (need_a or need_g):
            return None, None
        attn_output, gate_logits = ctx.saved_tensors
        da, dg = _launch_bwd(grad_output, attn_output, gate_logits)
        return da if need_a else None, dg if need_g else None


def fused_gated_out_proj_act(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Compute ``(attn_output.float() * sigmoid(gate_logits.float())).to(attn_output.dtype)`` via Triton on CUDA."""
    if not _can_use_triton_gated_out_proj(attn_output, gate_logits):
        return eager_gated_out_proj_act(attn_output, gate_logits)
    if torch.is_grad_enabled() and (attn_output.requires_grad or gate_logits.requires_grad):
        return _GatedOutProjActFn.apply(attn_output, gate_logits)
    return _launch_fwd(attn_output, gate_logits)
