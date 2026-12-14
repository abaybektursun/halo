"""Shared-input frozen-base PEFT LoRA projection dispatch for Muse Glimmer.

Combines cuBLAS dense frozen-base linear projections (with in-place ``addmm_`` epilogues for ``B`` and shared-input
backward ``dx`` accumulation across QKV and GateUp) with the zero-saved-activation Triton Philox-dropout LoRA kernels
in :mod:`halo.kernels.fused_lora`.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.fused_lora import (
    _HAS_TRITON as _FUSED_LORA_HAS_TRITON,
)
from halo.kernels.fused_lora import (
    _TRITON_DTYPES as _FUSED_LORA_DTYPES,
)
from halo.kernels.fused_lora import (
    fused_lora_enabled,
    philox_dropout_lora_a_fwd,
    philox_dropout_lora_da,
    philox_dropout_lora_dx_add_,
)
from halo.kernels.softcap_linear_ce import _triton_interpret_enabled

__all__ = [
    "can_use_fused_lora",
    "fused_lora_linear",
    "fused_multi_lora_linear",
]


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor)


def _is_unhooked_module(module: nn.Module) -> bool:
    return (
        not hasattr(module, "_fsdp_state")
        and not type(module).__name__.startswith("FSDP")
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not getattr(module, "_backward_pre_hooks", None)
    )


def _extract_vanilla_lora_branch(
    module: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float, float] | None:
    """Validate and unpack a single frozen-base vanilla PEFT LoRA Linear, or return ``None``."""
    if not _is_unhooked_module(module):
        return None
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
        return None
    active_adapters = getattr(module, "active_adapters", None)
    if not active_adapters or len(active_adapters) != 1:
        return None
    adapter = active_adapters[0]
    lora_a_dict = getattr(module, "lora_A", None)
    lora_b_dict = getattr(module, "lora_B", None)
    dropout_dict = getattr(module, "lora_dropout", None)
    scaling_dict = getattr(module, "scaling", None)
    if (
        lora_a_dict is None
        or lora_b_dict is None
        or dropout_dict is None
        or scaling_dict is None
        or adapter not in lora_a_dict
        or adapter not in lora_b_dict
        or adapter not in dropout_dict
        or adapter not in scaling_dict
        or adapter in getattr(module, "lora_variant", {})
    ):
        return None

    base_layer = getattr(module, "base_layer", None)
    lora_a = lora_a_dict[adapter]
    lora_b = lora_b_dict[adapter]
    dropout = dropout_dict[adapter]
    if (
        not isinstance(base_layer, nn.Linear)
        or type(base_layer).forward is not nn.Linear.forward
        or not isinstance(lora_a, nn.Linear)
        or type(lora_a).forward is not nn.Linear.forward
        or not isinstance(lora_b, nn.Linear)
        or type(lora_b).forward is not nn.Linear.forward
        or lora_a.bias is not None
        or lora_b.bias is not None
        or not _is_unhooked_module(base_layer)
        or not _is_unhooked_module(lora_a)
        or not _is_unhooked_module(lora_b)
        or not _is_unhooked_module(dropout)
    ):
        return None

    w_base = base_layer.weight
    b_base = base_layer.bias
    a_w = lora_a.weight
    b_w = lora_b.weight
    if w_base.requires_grad or (b_base is not None and b_base.requires_grad):
        return None
    if not (
        _is_plain_tensor(w_base)
        and (b_base is None or _is_plain_tensor(b_base))
        and _is_plain_tensor(a_w)
        and _is_plain_tensor(b_w)
    ):
        return None
    if w_base.dtype != x.dtype or a_w.dtype != x.dtype or b_w.dtype != x.dtype:
        return None
    if b_base is not None and b_base.dtype != x.dtype:
        return None
    if w_base.shape[1] != x.shape[-1] or a_w.shape[1] != x.shape[-1] or b_w.shape[0] != w_base.shape[0]:
        return None
    if a_w.shape[0] != b_w.shape[1] or a_w.shape[0] <= 0:
        return None

    if isinstance(dropout, nn.Identity):
        p_drop = 0.0
    elif isinstance(dropout, nn.Dropout):
        p_drop = float(dropout.p) if module.training else 0.0
        if not (0.0 <= p_drop < 1.0):
            return None
    else:
        return None

    return w_base, b_base, a_w, b_w, float(scaling_dict[adapter]), p_drop


class _SharedInputLoRALinear(torch.autograd.Function):
    """Autograd op pairing cuBLAS dense base projections with Triton Philox-dropout LoRA kernels."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scalings: tuple[float, ...],
        p_drops: tuple[float, ...],
        *flat_params: torch.Tensor | None,
    ):
        num_branches = len(scalings)
        leading_shape = x.shape[:-1]
        k_dim = x.shape[-1]
        with torch.autocast(x.device.type, enabled=False):
            x_2d = x.reshape(-1, k_dim).contiguous()
            m_rows = x_2d.shape[0]
            scratch = torch.empty_like(x_2d) if (x_2d.is_cuda and any(p > 0.0 for p in p_drops)) else None
            outs: list[torch.Tensor] = []
            hs: list[torch.Tensor] = []
            seeds: list[int] = []
            eff_scalings: list[float] = []
            saved_w: list[torch.Tensor] = []
            saved_a: list[torch.Tensor] = []
            saved_b: list[torch.Tensor] = []

            for i in range(num_branches):
                w_base = flat_params[4 * i]
                b_base = flat_params[4 * i + 1]
                a_w = flat_params[4 * i + 2]
                b_w = flat_params[4 * i + 3]
                assert w_base is not None and a_w is not None and b_w is not None

                p_drop = p_drops[i]
                eff_scale = scalings[i] / (1.0 - p_drop) if p_drop > 0.0 else scalings[i]
                eff_scalings.append(eff_scale)

                out_2d = F.linear(x_2d, w_base, b_base)
                seed = (
                    int(torch.randint(0, (1 << 31) - 1, (), dtype=torch.int64, device="cpu").item())
                    if p_drop > 0.0
                    else 0
                )
                h_2d = philox_dropout_lora_a_fwd(x_2d, a_w, seed, p_drop, scratch=scratch)
                seeds.append(seed)

                if eff_scale != 0.0:
                    out_2d.addmm_(h_2d, b_w.t(), beta=1.0, alpha=eff_scale)

                outs.append(out_2d.view(*leading_shape, w_base.shape[0]))
                hs.append(h_2d)
                saved_w.append(w_base)
                saved_a.append(a_w)
                saved_b.append(b_w)

        ctx.num_branches = num_branches
        ctx.leading_shape = leading_shape
        ctx.m_rows = m_rows
        ctx.k_dim = k_dim
        ctx.seeds = tuple(seeds)
        ctx.p_drops = p_drops
        ctx.eff_scalings = tuple(eff_scalings)
        ctx.save_for_backward(x_2d, *hs, *saved_w, *saved_a, *saved_b)
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        num_branches = ctx.num_branches
        saved = ctx.saved_tensors
        x_2d = saved[0]
        hs = saved[1 : 1 + num_branches]
        ws = saved[1 + num_branches : 1 + 2 * num_branches]
        a_ws = saved[1 + 2 * num_branches : 1 + 3 * num_branches]
        b_ws = saved[1 + 3 * num_branches : 1 + 4 * num_branches]

        req_x = ctx.needs_input_grad[0]
        m_rows = ctx.m_rows
        k_dim = ctx.k_dim

        grad_params: list[torch.Tensor | None] = [None] * (4 * num_branches)
        dx_2d: torch.Tensor | None = None

        with torch.autocast(x_2d.device.type, enabled=False):
            scratch = torch.empty_like(x_2d) if (x_2d.is_cuda and any(p > 0.0 for p in ctx.p_drops)) else None
            for i in range(num_branches):
                dy = grad_outputs[i]
                if dy is None:
                    continue
                req_a = ctx.needs_input_grad[3 + 4 * i + 2]
                req_b = ctx.needs_input_grad[3 + 4 * i + 3]
                w_base = ws[i]
                a_w = a_ws[i]
                b_w = b_ws[i]
                h_2d = hs[i]
                eff_scale = ctx.eff_scalings[i]
                p_drop = ctx.p_drops[i]
                seed = ctx.seeds[i]

                dy_2d = dy.reshape(m_rows, w_base.shape[0]).contiguous()
                if req_b:
                    db = torch.mm(dy_2d.t(), h_2d)
                    if eff_scale != 1.0:
                        db.mul_(eff_scale)
                    grad_params[4 * i + 3] = db

                dh_2d: torch.Tensor | None = None
                if (req_a or req_x) and eff_scale != 0.0:
                    dh_2d = torch.mm(dy_2d, b_w)
                    if eff_scale != 1.0:
                        dh_2d.mul_(eff_scale)

                if req_a:
                    if dh_2d is None:
                        grad_params[4 * i + 2] = torch.zeros_like(a_w)
                    else:
                        grad_params[4 * i + 2] = philox_dropout_lora_da(dh_2d, x_2d, seed, p_drop, scratch=scratch)

                if req_x:
                    if dx_2d is None:
                        dx_2d = torch.mm(dy_2d, w_base)
                    else:
                        dx_2d.addmm_(dy_2d, w_base, beta=1.0, alpha=1.0)
                    if dh_2d is not None:
                        philox_dropout_lora_dx_add_(dx_2d, dh_2d, a_w, seed, p_drop, scratch=scratch)

        if req_x:
            if dx_2d is None:
                dx = torch.zeros((*ctx.leading_shape, k_dim), device=x_2d.device, dtype=x_2d.dtype)
            else:
                dx = dx_2d.view(*ctx.leading_shape, k_dim)
        else:
            dx = None

        return (dx, None, None, *grad_params)


def can_use_fused_lora(module: nn.Module, x: torch.Tensor) -> bool:
    """Return whether ``module(x)`` is eligible for the shared-input Triton LoRA path."""
    if not (
        _FUSED_LORA_HAS_TRITON
        and fused_lora_enabled()
        and (x.is_cuda or _triton_interpret_enabled())
        and not torch.compiler.is_compiling()
        and _is_plain_tensor(x)
        and x.dtype in _FUSED_LORA_DTYPES
        and x.ndim >= 2
        and x.numel() > 0
    ):
        return False
    return _extract_vanilla_lora_branch(module, x) is not None


def fused_multi_lora_linear(modules: Sequence[nn.Module], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Run shared-input Muse Glimmer projections through the Triton Philox-dropout LoRA path when eligible."""
    if not modules:
        return ()
    if (
        _FUSED_LORA_HAS_TRITON
        and fused_lora_enabled()
        and (x.is_cuda or _triton_interpret_enabled())
        and not torch.compiler.is_compiling()
        and _is_plain_tensor(x)
        and x.dtype in _FUSED_LORA_DTYPES
        and x.ndim >= 2
        and x.numel() > 0
    ):
        extracted = [_extract_vanilla_lora_branch(m, x) for m in modules]
        if all(item is not None for item in extracted):
            scalings = tuple(item[4] for item in extracted)  # type: ignore[index]
            p_drops = tuple(item[5] for item in extracted)  # type: ignore[index]
            flat_params: list[torch.Tensor | None] = []
            for item in extracted:
                assert item is not None
                flat_params.extend(item[:4])
            return _SharedInputLoRALinear.apply(x, scalings, p_drops, *flat_params)
    return tuple(m(x) for m in modules)


def fused_lora_linear(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run ``module(x)`` through the Triton Philox-dropout LoRA path when eligible."""
    return fused_multi_lora_linear((module,), x)[0]
