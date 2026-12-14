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

"""Fused cuBLAS ``addmm`` epilogue for zero-dropout single-adapter PEFT LoRA ``nn.Linear`` layers.

Replaces PEFT's eager::

    result = base_layer(x) + lora_B(lora_A(x)) * scaling

with a single ``torch.autograd.Function`` that:
1. Accumulates ``scaling * (h @ W_B^T)`` directly into ``result`` via in-place ``torch.addmm`` (zero ``[M, N]`` delta
   buffer allocation, zero elementwise scale kernel, zero elementwise add kernel).
2. In backward, scales the tiny ``[M, r]`` bottleneck instead of ``[M, N]`` and accumulates ``dh @ W_A`` directly into
   ``dx = dy @ W_base`` via in-place ``torch.addmm`` (eliminating 4 full-tensor kernels + 2 full-tensor allocations per
   LoRA linear call).
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fused_profile import fused_kernel_enabled

try:
    import peft.tuners.lora.layer as _peft_lora_layer
except ImportError:  # pragma: no cover
    _peft_lora_layer = None

__all__ = [
    "fused_lora_linear",
    "fused_lora_linear_enabled",
    "patch_peft_lora_linear",
]

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def fused_lora_linear_enabled() -> bool:
    return fused_kernel_enabled("HALO_FUSED_LORA_LINEAR", True)


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t) is torch.Tensor or (type(t) is nn.Parameter and type(t.data) is torch.Tensor)


def _is_plain_unhooked_linear(mod: nn.Module) -> bool:
    return (
        type(mod) is nn.Linear
        and not hasattr(mod, "_fsdp_state")
        and not type(mod).__name__.startswith("FSDP")
        and not mod._forward_hooks
        and not mod._forward_pre_hooks
        and not mod._backward_hooks
        and not getattr(mod, "_backward_pre_hooks", None)
        and _is_plain_tensor(mod.weight)
    )


class _FusedLoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        b_base: torch.Tensor | None,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        lead = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        out_2d = F.linear(x_2d, w_base, b_base)
        h_2d = F.linear(x_2d, w_a)
        torch.addmm(out_2d, h_2d, w_b.t(), beta=1.0, alpha=scaling, out=out_2d)
        if any(ctx.needs_input_grad[:5]):
            ctx.save_for_backward(x_2d, h_2d, w_base, w_a, w_b)
            ctx.scaling = float(scaling)
            ctx.lead = lead
            ctx.has_bias = b_base is not None
        return out_2d.view(*lead, w_base.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        need_x, need_w_base, need_b_base, need_w_a, need_w_b = ctx.needs_input_grad[:5]
        x_2d, h_2d, w_base, w_a, w_b = ctx.saved_tensors
        scaling = ctx.scaling
        lead = ctx.lead

        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        d_x = None
        d_w_base = None
        d_b_base = None
        d_w_a = None
        d_w_b = None

        need_dh = need_x or need_w_a
        dh = None
        if need_dh:
            dh = torch.matmul(dy_2d, w_b)
            dh.mul_(scaling)

        if need_w_b:
            h_scaled = h_2d * scaling
            d_w_b = torch.matmul(dy_2d.t(), h_scaled)

        if need_w_a:
            assert dh is not None
            d_w_a = torch.matmul(dh.t(), x_2d)

        if need_x:
            assert dh is not None
            dx_2d = torch.matmul(dy_2d, w_base)
            torch.addmm(dx_2d, dh, w_a, beta=1.0, alpha=1.0, out=dx_2d)
            d_x = dx_2d.view(*lead, w_base.shape[1])

        if need_w_base:
            d_w_base = torch.matmul(dy_2d.t(), x_2d)

        if need_b_base and ctx.has_bias:
            d_b_base = dy_2d.sum(dim=0)

        return d_x, d_w_base, d_b_base, d_w_a, d_w_b, None


def fused_lora_linear(
    x: torch.Tensor,
    w_base: torch.Tensor,
    b_base: torch.Tensor | None,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Compute ``F.linear(x, w_base, b_base) + scaling * F.linear(F.linear(x, w_a), w_b)`` via fused ``addmm``."""
    return _FusedLoRALinearFn.apply(x, w_base, b_base, w_a, w_b, float(scaling))


def _can_use_fused_peft_lora(module: nn.Module, x: torch.Tensor, args: tuple, kwargs: dict[str, Any]) -> bool:
    if (
        not fused_lora_linear_enabled()
        or torch.compiler.is_compiling()
        or args
        or kwargs
        or not x.is_cuda
        or not _is_plain_tensor(x)
        or x.numel() == 0
        or x.dtype not in _SUPPORTED_DTYPES
        or getattr(module, "disable_adapters", False)
        or getattr(module, "merged", False)
        or hasattr(module, "_fsdp_state")
        or type(module).__name__.startswith("FSDP")
    ):
        return False
    active = getattr(module, "active_adapters", ())
    if len(active) != 1:
        return False
    adapter = active[0]
    lora_a_dict = getattr(module, "lora_A", None)
    lora_b_dict = getattr(module, "lora_B", None)
    if lora_a_dict is None or lora_b_dict is None or adapter not in lora_a_dict or adapter not in lora_b_dict:
        return False
    if adapter in getattr(module, "lora_variant", ()):
        return False
    dropout = module.lora_dropout[adapter]
    if not isinstance(dropout, nn.Identity):
        p = getattr(dropout, "p", None)
        if p is None or (p > 0.0 and module.training):
            return False
    base = getattr(module, "base_layer", None)
    lora_a = lora_a_dict[adapter]
    lora_b = lora_b_dict[adapter]
    if not (
        base is not None
        and _is_plain_unhooked_linear(base)
        and _is_plain_unhooked_linear(lora_a)
        and _is_plain_unhooked_linear(lora_b)
    ):
        return False
    if base.weight.requires_grad or lora_a.bias is not None or lora_b.bias is not None:
        return False
    dev = x.device
    dt = x.dtype
    if not (
        base.weight.device == dev
        and lora_a.weight.device == dev
        and lora_b.weight.device == dev
        and base.weight.dtype == dt
        and lora_a.weight.dtype == dt
        and lora_b.weight.dtype == dt
    ):
        return False
    return base.bias is None or (
        _is_plain_tensor(base.bias) and base.bias.device == dev and base.bias.dtype == dt
    )


def patch_peft_lora_linear() -> None:
    """Idempotently wrap ``peft.tuners.lora.layer.Linear.forward`` with the fused ``addmm`` fast path."""
    if _peft_lora_layer is None:  # pragma: no cover
        return
    cls = getattr(_peft_lora_layer, "Linear", None)
    if cls is None or getattr(cls.forward, "_halo_fused_lora_patched", False):
        return
    upstream = cls.forward

    @functools.wraps(upstream)
    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if _can_use_fused_peft_lora(self, x, args, kwargs):
            adapter = self.active_adapters[0]
            base = self.base_layer
            return fused_lora_linear(
                x,
                base.weight,
                base.bias,
                self.lora_A[adapter].weight,
                self.lora_B[adapter].weight,
                float(self.scaling[adapter]),
            )
        return upstream(self, x, *args, **kwargs)

    forward._halo_fused_lora_patched = True
    cls.forward = forward
