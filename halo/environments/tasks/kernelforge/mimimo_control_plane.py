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

"""MiMiMo pass-untied control plane for Inkling-2-Mini (pass-specific specialist router + Pass-2 message-gate LoRA).

Provides ``MiMiMoPassUntiedController``, ``load_mimimo_control_plane``, Step-0 ``PASS_ZERO_DRIFT`` verification,
and asymmetric looped-vs-coda parameter group builders with zero base expert untying and 0-D causal toggle scaling.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from halo.environments.tasks.kernelforge.sparse_expert_lora import resolve_moe_backbone

logger = logging.getLogger(__name__)

_TOPK_WEIGHT_NORM_EPS = 1e-20
DEFAULT_CONTROL_WEIGHTS_FILENAME = "mimimo_control_model.safetensors"
_ROUTER_KEY_RE = re.compile(r"^pass_router\.(\d+)\.(delta_w|delta_b|target_idx_tensor)$")
_MSGGATE_KEY_RE = re.compile(
    r"^pass2_msg_gate\.deltas\.L(\d+)__(q_message_gate|k_message_gate|v_message_gate|mlp_message_gate)"
    r"__(forget_gate_proj|message_gate_proj)\.(lora_A|lora_B)$"
)


def _resolve_text_config(model: nn.Module, backbone: nn.Module) -> Any:
    cfg = getattr(backbone, "config", None) or getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        cfg = cfg.get_text_config(decoder=True)
    if cfg is None:
        raise ValueError(f"Could not resolve text config on {type(model).__name__}.")
    return cfg


def cache_offset_to_pass_idx(
    cache_offset: int,
    *,
    num_hidden_layers: int,
    loop_start: int,
    loop_end: int,
    num_passes: int,
) -> int:
    """Stateless exact mapping from ``Inkling2Loop`` ``cache_offset`` to ``pass_idx in [0, num_passes - 1]``."""
    if cache_offset == 0 or num_passes <= 1:
        return 0
    num_loop_layers = loop_end - loop_start
    base_offset = num_hidden_layers - loop_start
    rem = cache_offset - base_offset
    if num_loop_layers <= 0 or rem < 0 or (rem % num_loop_layers) != 0:
        raise ValueError(
            f"Unexpected cache_offset={cache_offset} for n_layers={num_hidden_layers}, "
            f"loop=[{loop_start},{loop_end}), num_passes={num_passes}"
        )
    p = 1 + (rem // num_loop_layers)
    if not (0 <= p < num_passes):
        raise ValueError(f"Decoded pass_idx={p} outside [0, {num_passes})")
    return int(p)


class PassUntiedSpecialistRouterDelta(nn.Module):
    """Per-pass FP32 delta on ONLY the target pure-kernel specialist columns of a looped layer's router."""

    def __init__(
        self,
        layer_idx: int,
        target_expert_ids: Sequence[int],
        hidden_dim: int,
        num_passes: int = 3,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.target_expert_ids = [int(e) for e in target_expert_ids]
        self.n_target = len(self.target_expert_ids)
        self.hidden_dim = int(hidden_dim)
        self.num_passes = int(num_passes)

        self.register_buffer(
            "target_idx_tensor",
            torch.tensor(self.target_expert_ids, device=device, dtype=torch.long),
            persistent=True,
        )
        # Exact Step-0 identity: both weight delta and bias delta start at exact 0.0.
        self.delta_w = nn.Parameter(
            torch.zeros((self.num_passes, self.n_target, self.hidden_dim), device=device, dtype=torch.float32)
        )
        self.delta_b = nn.Parameter(torch.zeros((self.num_passes, self.n_target), device=device, dtype=torch.float32))

    def apply_to_logits_and_bias(
        self,
        flat_f32: torch.Tensor,
        base_logits: torch.Tensor,
        base_bias: torch.Tensor,
        pass_idx: int,
        control_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add pass-specific specialist logit delta + non-positive bias into differentiable specialist logits.

        Uses a straight-through non-positive clamp on ``delta_b`` so forward logits never positively boost
        specialist routing on general text while keeping live backward gradients at the Step-0 boundary.
        Multiplying by the 0-D tensor ``control_scale`` (``1.0`` or ``0.0``) avoids Dynamo recompiles on toggle.
        """
        dw_p = self.delta_w[pass_idx]  # [n_target, D]
        raw_b = self.delta_b[pass_idx]
        db_p = raw_b + (raw_b.clamp(max=0.0) - raw_b).detach()
        spec_dlogits = F.linear(flat_f32, dw_p) + db_p.unsqueeze(0)  # [N, n_target]
        if control_scale is not None:
            spec_dlogits = spec_dlogits * control_scale
        logits = base_logits.index_add(1, self.target_idx_tensor, spec_dlogits)
        return logits, base_bias.to(torch.float32)

    def cross_pass_tie_loss(self) -> torch.Tensor:
        """Soft cross-pass tie penalty: ``sum_{p=1}^{P-1} (||dW_p - dW_0||_F^2 + ||db_p - db_0||_2^2)``."""
        if self.num_passes <= 1:
            return self.delta_w.new_zeros(())
        w0 = self.delta_w[0]
        b0 = self.delta_b[0]
        loss = self.delta_w.new_zeros(())
        for p in range(1, self.num_passes):
            loss = loss + (self.delta_w[p] - w0).square().sum() + (self.delta_b[p] - b0).square().sum()
        return loss


class Pass2GateLinearDelta(nn.Module):
    """Zero-init FP32 low-rank residual LoRA for a single ``forget_gate_proj`` or ``message_gate_proj`` on Pass 2."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(1, rank))

        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward_delta(self, x_f32: torch.Tensor) -> torch.Tensor:
        """Compute FP32 low-rank projection residual ``(x @ A^T @ B^T) * scaling``."""
        return F.linear(F.linear(x_f32, self.lora_A), self.lora_B) * self.scaling

    def dense_delta(self) -> torch.Tensor:
        """Materialize dense FP32 weight delta ``(B @ A) * scaling``."""
        return (self.lora_B @ self.lora_A) * self.scaling


class Pass2MessageGateLoRA(nn.Module):
    """Unties Pass 2 from Pass 1 on native FP32 ``forget_gate_proj`` and ``message_gate_proj`` (``down_proj`` frozen)."""

    GATE_ATTRS: tuple[str, ...] = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")

    def __init__(
        self,
        backbone: nn.Module,
        *,
        layer_indices: Sequence[int] | None = None,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        cfg = _resolve_text_config(backbone, backbone)
        self.loop_start = int(cfg.loop_layer_index_start)
        self.loop_end = int(cfg.loop_layer_index_end)
        self.num_passes = int(cfg.loop_num_passes)
        self.target_pass = self.num_passes - 1
        self.layer_indices = (
            list(range(self.loop_start, self.loop_end)) if layer_indices is None else [int(i) for i in layer_indices]
        )
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.enabled = True

        self.deltas = nn.ModuleDict()
        self._base_norms: dict[str, float] = {}
        for li in self.layer_indices:
            layer = backbone.layers[li]
            for g_attr in self.GATE_ATTRS:
                mg = getattr(layer, g_attr, None)
                if mg is None:
                    continue
                for proj_name in ("forget_gate_proj", "message_gate_proj"):
                    proj = getattr(mg, proj_name)
                    dev = proj.weight.device
                    key = f"L{li:02d}__{g_attr}__{proj_name}"
                    self.deltas[key] = Pass2GateLinearDelta(
                        in_features=int(proj.in_features),
                        out_features=int(proj.out_features),
                        rank=self.rank,
                        alpha=self.alpha,
                        device=dev,
                    )
                    self._base_norms[key] = max(float(proj.weight.detach().float().norm().item()), 1e-6)

    def get_delta(self, layer_idx: int, gate_attr: str, proj_name: str) -> Pass2GateLinearDelta | None:
        """Return the ``Pass2GateLinearDelta`` module for ``(layer_idx, gate_attr, proj_name)`` if present."""
        key = f"L{layer_idx:02d}__{gate_attr}__{proj_name}"
        if key not in self.deltas:
            return None
        return self.deltas[key]

    @torch.no_grad()
    def enforce_rel_delta_cap(self, max_rel_delta: float = 0.015) -> dict[str, Any]:
        """Enforce stability ceiling ``||dW||_F / ||W_base||_F <= max_rel_delta``."""
        n_clamped = 0
        max_rel = 0.0
        for key, mod in self.deltas.items():
            d_norm = float(mod.dense_delta().norm().item())
            rel = d_norm / self._base_norms[key]
            max_rel = max(max_rel, rel)
            if rel > max_rel_delta and d_norm > 0.0:
                scale_f = math.sqrt(max_rel_delta / rel)
                mod.lora_A.data.mul_(scale_f)
                mod.lora_B.data.mul_(scale_f)
                n_clamped += 1
        return {"max_rel_delta": round(max_rel, 6), "n_clamped": n_clamped}

    def state_dict_export(self) -> dict[str, torch.Tensor]:
        """Return contiguous CPU tensors for serialization."""
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}


class _Pass2GateProjWrapper(nn.Module):
    """Thin wrapper on ``forget_gate_proj`` / ``message_gate_proj`` adding Pass-2 FP32 LoRA inside fused gates.

    Exposes ``base_layer`` and ``weight`` so dtype introspection and SHA-256 audits work transparently.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        ctrl: MiMiMoPassUntiedController,
        layer_idx: int,
        target_pass: int,
        delta: Pass2GateLinearDelta,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self._ctrl_ref = [ctrl]  # List indirection prevents registering ctrl as a submodule.
        self.layer_idx = int(layer_idx)
        self.target_pass = int(target_pass)
        self.delta = delta

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def in_features(self) -> int:
        return int(self.base_layer.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base_layer.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        ctrl = self._ctrl_ref[0]
        if (
            ctrl.pass2_msg_gate is not None
            and ctrl.pass2_msg_gate.enabled
            and ctrl._active_pass_by_layer.get(self.layer_idx, 0) == self.target_pass
        ):
            delta_out = self.delta.forward_delta(x.float()) * ctrl._control_scale
            return base_out + delta_out.to(base_out.dtype)
        return base_out


class MiMiMoPassUntiedController:
    """Unified Pass-Untied Control Plane + R3 Rollout Routing Replay controller for ``Inkling2Loop``.

    Intercepts looped decoder layers to decode stateless ``cache_offset -> pass_idx`` (exact across
    gradient checkpointing recomputation and ``torch.compile``), applies pass-specific specialist
    router deltas inside unified R3 router forwards, and applies ``Pass2MessageGateLoRA`` only on the
    final loop pass. Toggling ``control_enabled`` mutates a 0-D ``_control_scale`` tensor in place
    (``1.0`` / ``0.0``) so ``torch.compile`` never recompiles.
    """

    def __init__(
        self,
        model: nn.Module,
        backbone: nn.Module | None = None,
        *,
        looped_layer_to_experts: Mapping[int, Sequence[int]] | None = None,
        enable_pass_router: bool = True,
        enable_pass2_msg_gate: bool = True,
        msg_gate_layer_indices: Sequence[int] | None = None,
        msg_gate_rank: int = 8,
        msg_gate_alpha: float = 16.0,
    ) -> None:
        self.model = model
        self.backbone = backbone if backbone is not None else resolve_moe_backbone(model)
        cfg = _resolve_text_config(self.model, self.backbone)
        self.num_hidden_layers = int(cfg.num_hidden_layers)
        self.loop_start = int(cfg.loop_layer_index_start)
        self.loop_end = int(cfg.loop_layer_index_end)
        self.num_passes = int(cfg.loop_num_passes)
        self.hidden_dim = int(cfg.hidden_size)

        self.enable_pass_router = bool(enable_pass_router)
        self.enable_pass2_msg_gate = bool(enable_pass2_msg_gate)
        ctrl_dev = next(self.backbone.parameters()).device
        self._control_scale = torch.ones((), device=ctrl_dev, dtype=torch.float32)
        self._control_enabled_flag = True

        # Filter looped_layer_to_experts strictly to looped span [loop_start, loop_end).
        self.router_deltas = nn.ModuleDict()
        self._router_layer_ids: list[int] = []
        if self.enable_pass_router and looped_layer_to_experts:
            for li in sorted(int(k) for k in looped_layer_to_experts):
                if self.loop_start <= li < self.loop_end:
                    e_ids = (
                        looped_layer_to_experts[li]
                        if li in looped_layer_to_experts
                        else looped_layer_to_experts[str(li)]
                    )  # type: ignore[index]
                    dev = self.backbone.layers[li].mlp.gate.weight.device
                    self.router_deltas[str(li)] = PassUntiedSpecialistRouterDelta(
                        layer_idx=li,
                        target_expert_ids=e_ids,
                        hidden_dim=self.hidden_dim,
                        num_passes=self.num_passes,
                        device=dev,
                    )
                    self._router_layer_ids.append(li)

        self.pass2_msg_gate: Pass2MessageGateLoRA | None = None
        if self.enable_pass2_msg_gate:
            self.pass2_msg_gate = Pass2MessageGateLoRA(
                self.backbone,
                layer_indices=msg_gate_layer_indices,
                rank=msg_gate_rank,
                alpha=msg_gate_alpha,
            )

        # R3 state (identical semantics to R3RoutingController).
        self.mode: str = "off"  # "off" | "record" | "replay"
        self.call_idx: int = 0
        self.cur_bsz: int = 1
        self.recorded_steps: dict[int, list[torch.Tensor]] = {}
        self.replay_masks: dict[int, torch.Tensor] = {}
        self.replay_stats: dict[str, float] = {"matched": 0.0, "total": 0.0, "recompute_matched": 0.0}
        self._recompute_stacks: dict[int, list[torch.Tensor]] = {}
        self._expected_replay_calls: int = 0

        # Active pass_idx stack per physical layer (stateless w.r.t. cache_offset, restored in finally).
        self._active_pass_by_layer: dict[int, int] = {}
        self._router_id_to_layer: dict[int, int] = {}
        self._orig_layer_forwards: dict[int, tuple[nn.Module, Any, bool]] = {}
        self._orig_router_forwards: dict[int, tuple[nn.Module, Any, bool]] = {}
        self._orig_msggate_projs: list[tuple[nn.Module, str, nn.Linear]] = []
        self._pre_hook: Any = None
        self._installed: bool = False

    @property
    def is_installed(self) -> bool:
        """True when forward hooks and wrappers are installed on ``model``."""
        return self._installed

    @property
    def control_enabled(self) -> bool:
        """Whether the 0-D ``_control_scale`` causal toggle is currently active (``1.0`` vs ``0.0``)."""
        return self._control_enabled_flag

    @control_enabled.setter
    def control_enabled(self, val: bool) -> None:
        self._control_enabled_flag = bool(val)
        self._control_scale.fill_(1.0 if self._control_enabled_flag else 0.0)

    def control_parameters(self) -> list[nn.Parameter]:
        """Return all trainable parameters across specialist router deltas and Pass-2 message-gate LoRA."""
        params: list[nn.Parameter] = []
        if self.enable_pass_router:
            params.extend(self.router_deltas.parameters())
        if self.pass2_msg_gate is not None:
            params.extend(self.pass2_msg_gate.parameters())
        return params

    def router_parameters(self) -> list[nn.Parameter]:
        """Return trainable pass-untied specialist router parameters."""
        return list(self.router_deltas.parameters()) if self.enable_pass_router else []

    def msg_gate_parameters(self) -> list[nn.Parameter]:
        """Return trainable Pass-2 message-gate LoRA parameters."""
        return list(self.pass2_msg_gate.parameters()) if self.pass2_msg_gate is not None else []

    def cross_pass_tie_loss(self) -> torch.Tensor:
        """Sum soft cross-pass tie penalties across all controlled looped layers."""
        if not self.enable_pass_router or len(self.router_deltas) == 0:
            dev = next(self.backbone.parameters()).device
            return torch.zeros((), device=dev, dtype=torch.float32)
        losses = [mod.cross_pass_tie_loss() for mod in self.router_deltas.values()]
        return torch.stack(losses).sum()

    @torch.no_grad()
    def clamp_router_biases_nonpositive(self) -> None:
        """Clamp target specialist router bias deltas to ``<= 0.0``."""
        for mod in self.router_deltas.values():
            mod.delta_b.data.clamp_(max=0.0)

    @torch.no_grad()
    def project_router_params_kfac(self, proj_hard_per_layer_pass: Mapping[int, Mapping[int, torch.Tensor]]) -> None:
        """Hard null-space projection of ``delta_w[p]`` onto general-text orthogonal complement per ``(layer, pass)``."""
        for key, mod in self.router_deltas.items():
            li = int(key)
            if li not in proj_hard_per_layer_pass:
                continue
            dev = mod.delta_w.device
            for p_idx in range(mod.num_passes):
                if p_idx in proj_hard_per_layer_pass[li]:
                    p_mat = proj_hard_per_layer_pass[li][p_idx].to(device=dev, dtype=torch.float32, non_blocking=True)
                    mod.delta_w.data[p_idx].copy_(mod.delta_w.data[p_idx] @ p_mat)

    @torch.no_grad()
    def project_router_grads_kfac(self, proj_grad_per_layer_pass: Mapping[int, Mapping[int, torch.Tensor]]) -> None:
        """Damped K-FAC gradient projection of ``delta_w.grad[p]`` for each ``(layer, pass)``."""
        for key, mod in self.router_deltas.items():
            if mod.delta_w.grad is None:
                continue
            li = int(key)
            if li not in proj_grad_per_layer_pass:
                continue
            dev = mod.delta_w.device
            for p_idx in range(mod.num_passes):
                if p_idx in proj_grad_per_layer_pass[li]:
                    p_mat = proj_grad_per_layer_pass[li][p_idx].to(device=dev, dtype=torch.float32, non_blocking=True)
                    mod.delta_w.grad.data[p_idx].copy_(mod.delta_w.grad.data[p_idx] @ p_mat)

    @torch.no_grad()
    def project_msggate_params_kfac(self, proj_hard_msggate: Mapping[str, torch.Tensor]) -> None:
        """Hard Pass-2 general-text bottleneck null-space projection on ``Pass2MessageGateLoRA.lora_A``."""
        if self.pass2_msg_gate is None:
            return
        for key, mod in self.pass2_msg_gate.deltas.items():
            gate_key = key.rsplit("__", 1)[0]
            p_cpu = proj_hard_msggate.get(gate_key)
            if p_cpu is not None:
                p_mat = p_cpu.to(device=mod.lora_A.device, dtype=torch.float32, non_blocking=True)
                mod.lora_A.data.copy_(mod.lora_A.data @ p_mat)

    @torch.no_grad()
    def project_msggate_grads_kfac(self, proj_grad_msggate: Mapping[str, torch.Tensor]) -> None:
        """Damped Pass-2 K-FAC gradient projection on ``Pass2MessageGateLoRA.lora_A.grad``."""
        if self.pass2_msg_gate is None:
            return
        for key, mod in self.pass2_msg_gate.deltas.items():
            if mod.lora_A.grad is None:
                continue
            gate_key = key.rsplit("__", 1)[0]
            p_cpu = proj_grad_msggate.get(gate_key)
            if p_cpu is not None:
                p_mat = p_cpu.to(device=mod.lora_A.device, dtype=torch.float32, non_blocking=True)
                mod.lora_A.grad.data.copy_(mod.lora_A.grad.data @ p_mat)

    @torch.no_grad()
    def get_control_telemetry(self) -> dict[str, Any]:
        """Return compact telemetry on pass-untied router divergence and Pass-2 message-gate drift."""
        out: dict[str, Any] = {}
        if self.enable_pass_router and len(self.router_deltas) > 0:
            w_frob = math.sqrt(sum(float(m.delta_w.pow(2).sum().item()) for m in self.router_deltas.values()))
            p2_p0_div = math.sqrt(
                sum(
                    float((m.delta_w[-1] - m.delta_w[0]).pow(2).sum().item())
                    for m in self.router_deltas.values()
                    if m.num_passes > 1
                )
            )
            max_b = max(float(m.delta_b.max().item()) for m in self.router_deltas.values())
            min_b = min(float(m.delta_b.min().item()) for m in self.router_deltas.values())
            out["router_dw_frob"] = round(w_frob, 5)
            out["router_p2_minus_p0_frob"] = round(p2_p0_div, 5)
            out["router_db_min"] = round(min_b, 6)
            out["router_db_max"] = round(max_b, 6)
        if self.pass2_msg_gate is not None:
            mg_frob = math.sqrt(
                sum(float(m.dense_delta().pow(2).sum().item()) for m in self.pass2_msg_gate.deltas.values())
            )
            max_rel = max(
                (
                    float(m.dense_delta().norm().item()) / self.pass2_msg_gate._base_norms[k]
                    for k, m in self.pass2_msg_gate.deltas.items()
                ),
                default=0.0,
            )
            out["pass2_mg_dw_frob"] = round(mg_frob, 5)
            out["pass2_mg_max_rel_delta"] = round(max_rel, 6)
        return out

    def install(self) -> None:
        """Install pass-tracking layer wrappers, unified router wrappers, and Pass-2 message-gate wrappers."""
        if self._installed:
            return
        ctrl = self

        # 1. Wrap looped decoder layers so `cache_offset -> pass_idx` is set before self_attn/mlp/message_gates.
        for li in range(self.loop_start, self.loop_end):
            layer = self.backbone.layers[li]
            had_inst = "forward" in layer.__dict__
            orig_fwd = layer.__dict__.get("forward")
            bound_orig = orig_fwd if had_inst else type(layer).forward
            self._orig_layer_forwards[id(layer)] = (layer, orig_fwd, had_inst)

            def _make_layer_fwd(layer_idx: int, fn: Any, is_inst: bool) -> Any:
                def _wrapped_layer_fwd(layer_self: Any, *args: Any, **kwargs: Any) -> Any:
                    cache_off = int(kwargs.get("cache_offset", 0) or 0)
                    p_idx = cache_offset_to_pass_idx(
                        cache_off,
                        num_hidden_layers=ctrl.num_hidden_layers,
                        loop_start=ctrl.loop_start,
                        loop_end=ctrl.loop_end,
                        num_passes=ctrl.num_passes,
                    )
                    # Wrap `_gradient_checkpointing_func` so backward recompute re-enters with the exact same `p_idx`.
                    orig_gc_fn = getattr(layer_self, "_gradient_checkpointing_func", None)
                    swapped_gc = False
                    if (
                        orig_gc_fn is not None
                        and getattr(layer_self, "gradient_checkpointing", False)
                        and layer_self.training
                        and torch.is_grad_enabled()
                    ):

                        def _gc_with_pass(func: Any, *c_args: Any, **c_kwargs: Any) -> Any:
                            def _run_in_pass(*r_args: Any, **r_kwargs: Any) -> Any:
                                prev_r = ctrl._active_pass_by_layer.get(layer_idx, 0)
                                ctrl._active_pass_by_layer[layer_idx] = p_idx
                                try:
                                    return func(*r_args, **r_kwargs)
                                finally:
                                    ctrl._active_pass_by_layer[layer_idx] = prev_r

                            return orig_gc_fn(_run_in_pass, *c_args, **c_kwargs)

                        layer_self._gradient_checkpointing_func = _gc_with_pass
                        swapped_gc = True

                    prev = ctrl._active_pass_by_layer.get(layer_idx, 0)
                    ctrl._active_pass_by_layer[layer_idx] = p_idx
                    try:
                        return fn(*args, **kwargs) if is_inst else fn(layer_self, *args, **kwargs)
                    finally:
                        ctrl._active_pass_by_layer[layer_idx] = prev
                        if swapped_gc:
                            layer_self._gradient_checkpointing_func = orig_gc_fn

                return _wrapped_layer_fwd

            layer.__dict__["forward"] = types.MethodType(_make_layer_fwd(li, bound_orig, had_inst), layer)

        # 2. Wrap all TopKRouter modules for unified R3 + Pass-Untied Specialist Router deltas.
        for li, layer in enumerate(self.backbone.layers):
            router = layer.mlp.gate
            self._router_id_to_layer[id(router)] = li
            had_inst = "forward" in router.__dict__
            self._orig_router_forwards[id(router)] = (router, router.__dict__.get("forward"), had_inst)

            def _make_router_fwd(layer_idx: int) -> Any:
                key = str(layer_idx)

                def _unified_router_fwd(router_self: Any, hidden_states: torch.Tensor) -> tuple[Any, ...]:
                    flat = hidden_states.float().reshape(-1, router_self.hidden_dim)
                    logits = F.linear(flat, router_self.weight.float())
                    bias = router_self.e_score_correction_bias

                    if ctrl.enable_pass_router and key in ctrl.router_deltas:
                        p_idx = ctrl._active_pass_by_layer.get(layer_idx, 0)
                        logits, bias = ctrl.router_deltas[key].apply_to_logits_and_bias(
                            flat, logits, bias, p_idx, control_scale=ctrl._control_scale
                        )

                    scores = router_self.score_fn(logits)
                    computed_indices = torch.topk(
                        scores + bias.to(scores.dtype),
                        router_self.top_k,
                        dim=-1,
                        sorted=False,
                    ).indices

                    if ctrl.mode == "off":
                        weights = scores.gather(1, computed_indices)
                        weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
                        return logits, weights * router_self.routed_scaling_factor, computed_indices

                    rid = layer_idx
                    if (
                        ctrl.mode == "replay"
                        and ctrl._expected_replay_calls > 0
                        and ctrl.call_idx >= ctrl._expected_replay_calls
                        and rid in ctrl._recompute_stacks
                        and ctrl._recompute_stacks[rid]
                    ):
                        indices = ctrl._recompute_stacks[rid].pop().to(device=flat.device, dtype=torch.long)
                        ctrl.replay_stats["recompute_matched"] += 1.0
                        weights = scores.gather(1, indices)
                        weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
                        return logits, weights * router_self.routed_scaling_factor, indices

                    cidx = ctrl.call_idx
                    ctrl.call_idx += 1

                    if ctrl.mode == "record":
                        bsz = max(1, ctrl.cur_bsz)
                        seq_len = flat.shape[0] // bsz
                        idx_3d = computed_indices.detach().view(bsz, seq_len, router_self.top_k).to(torch.uint8).cpu()
                        ctrl.recorded_steps.setdefault(cidx, []).append(idx_3d)
                        indices = computed_indices
                    elif ctrl.mode == "replay" and cidx in ctrl.replay_masks:
                        bsz = max(1, ctrl.cur_bsz)
                        seq_len = flat.shape[0] // bsz
                        rec = ctrl.replay_masks[cidx][:bsz, :seq_len, :].to(device=flat.device, dtype=torch.long)
                        rec_flat = rec.reshape(-1, router_self.top_k)
                        with torch.no_grad():
                            c_sorted = torch.sort(computed_indices, dim=-1).values
                            r_sorted = torch.sort(rec_flat, dim=-1).values
                            ctrl.replay_stats["matched"] += float((c_sorted == r_sorted).all(dim=-1).sum().item())
                            ctrl.replay_stats["total"] += float(c_sorted.shape[0])
                        indices = rec_flat
                        ctrl._recompute_stacks.setdefault(rid, []).append(rec_flat.detach().to(torch.uint8).cpu())
                    else:
                        indices = computed_indices

                    weights = scores.gather(1, indices)
                    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
                    return logits, weights * router_self.routed_scaling_factor, indices

                return _unified_router_fwd

            router.__dict__["forward"] = types.MethodType(_make_router_fwd(li), router)

        # 3. Wrap native FP32 `forget_gate_proj` & `message_gate_proj` on looped layers (leaving `down_proj` untouched).
        if self.pass2_msg_gate is not None:
            target_p = self.pass2_msg_gate.target_pass
            for li in self.pass2_msg_gate.layer_indices:
                layer = self.backbone.layers[li]
                for g_attr in Pass2MessageGateLoRA.GATE_ATTRS:
                    mg = getattr(layer, g_attr, None)
                    if mg is None:
                        continue
                    for proj_name in ("forget_gate_proj", "message_gate_proj"):
                        orig_proj = getattr(mg, proj_name)
                        delta_mod = self.pass2_msg_gate.get_delta(li, g_attr, proj_name)
                        if delta_mod is None:
                            continue
                        self._orig_msggate_projs.append((mg, proj_name, orig_proj))
                        setattr(
                            mg,
                            proj_name,
                            _Pass2GateProjWrapper(orig_proj, ctrl, li, target_p, delta_mod),
                        )

        # 4. Outer model forward pre-hook to reset R3 call_idx & capture batch size (no-op when mode == 'off').
        def _reset_call_idx(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any] | None = None) -> None:
            if ctrl.mode == "off":
                return
            ctrl.call_idx = 0
            ctrl._recompute_stacks.clear()
            inp = None
            if kwargs and "input_ids" in kwargs and torch.is_tensor(kwargs["input_ids"]):
                inp = kwargs["input_ids"]
            elif kwargs and "inputs_embeds" in kwargs and torch.is_tensor(kwargs["inputs_embeds"]):
                inp = kwargs["inputs_embeds"]
            elif args and torch.is_tensor(args[0]):
                inp = args[0]
            if inp is not None and inp.ndim >= 2:
                ctrl.cur_bsz = int(inp.shape[0])

        self._pre_hook = self.model.register_forward_pre_hook(_reset_call_idx, with_kwargs=True)
        self._installed = True

    def uninstall(self) -> None:
        """Restore all original layer, router, and message-gate modules cleanly."""
        if not self._installed:
            return
        for table in (self._orig_layer_forwards, self._orig_router_forwards):
            for mod, orig_fn, had_inst in table.values():
                if had_inst:
                    mod.__dict__["forward"] = orig_fn
                else:
                    mod.__dict__.pop("forward", None)
            table.clear()
        for mg, proj_name, orig_proj in self._orig_msggate_projs:
            setattr(mg, proj_name, orig_proj)
        self._orig_msggate_projs.clear()
        if self._pre_hook is not None:
            self._pre_hook.remove()
            self._pre_hook = None
        self._active_pass_by_layer.clear()
        self._installed = False

    def start_record(self) -> None:
        """Begin R3 routing record mode."""
        self.call_idx = 0
        self.recorded_steps.clear()
        self.mode = "record"

    def stop_record_and_extract(
        self,
        left_pad_lens: Sequence[int] | None = None,
        seq_lens: Sequence[int] | None = None,
    ) -> list[dict[int, torch.Tensor]]:
        """Stop R3 record mode and return per-sample recorded routing masks."""
        self.mode = "off"
        if not self.recorded_steps:
            return []
        first_cidx = next(iter(self.recorded_steps))
        full_first = torch.cat(self.recorded_steps[first_cidx], dim=1)
        bsz = int(full_first.shape[0])
        per_sample: list[dict[int, torch.Tensor]] = [{} for _ in range(bsz)]
        for cidx, chunks in self.recorded_steps.items():
            cat = torch.cat(chunks, dim=1)
            for b in range(bsz):
                lp = int(left_pad_lens[b]) if left_pad_lens is not None else 0
                sl = int(seq_lens[b]) if seq_lens is not None else (int(cat.shape[1]) - lp)
                per_sample[b][cidx] = cat[b, lp : lp + sl, :].contiguous()
        self.recorded_steps.clear()
        return per_sample

    @contextlib.contextmanager
    def replay_batch(self, sample_masks: Sequence[Mapping[int, torch.Tensor]], max_len: int) -> Any:
        """Context manager enabling R3 replay with LIFO gradient-checkpoint recompute tracking."""
        prev_mode = self.mode
        self.replay_masks.clear()
        self._recompute_stacks.clear()
        self._expected_replay_calls = 0
        self.replay_stats = {"matched": 0.0, "total": 0.0, "recompute_matched": 0.0}
        if sample_masks and sample_masks[0]:
            bsz = len(sample_masks)
            cidxs = list(sample_masks[0].keys())
            top_k = int(sample_masks[0][cidxs[0]].shape[-1])
            for cidx in cidxs:
                buf = torch.zeros((bsz, max_len, top_k), dtype=torch.uint8)
                for b, sm in enumerate(sample_masks):
                    t = min(max_len, int(sm[cidx].shape[0]))
                    buf[b, :t, :] = sm[cidx][:t, :]
                self.replay_masks[cidx] = buf
            self._expected_replay_calls = len(self.replay_masks)
            self.mode = "replay"
        else:
            self.mode = "off"
        try:
            yield self
        finally:
            self.mode = prev_mode
            self.replay_masks.clear()
            self._recompute_stacks.clear()
            self._expected_replay_calls = 0

    def state_dict_export(self) -> dict[str, torch.Tensor]:
        """Export all router-delta and Pass-2 message-gate LoRA tensors as contiguous CPU tensors."""
        out: dict[str, torch.Tensor] = {}
        for k, v in self.router_deltas.state_dict().items():
            out[f"pass_router.{k}"] = v.detach().cpu().contiguous()
        if self.pass2_msg_gate is not None:
            for k, v in self.pass2_msg_gate.state_dict().items():
                out[f"pass2_msg_gate.{k}"] = v.detach().cpu().contiguous()
        return out

    @torch.no_grad()
    def load_state_dict_export(self, sd: Mapping[str, torch.Tensor], device: torch.device | str) -> None:
        """Load tensors previously exported by ``state_dict_export`` onto ``device``."""
        r_sd = {k[len("pass_router.") :]: v.to(device) for k, v in sd.items() if k.startswith("pass_router.")}
        if self.enable_pass_router and r_sd:
            self.router_deltas.load_state_dict(r_sd, strict=True)
        m_sd = {k[len("pass2_msg_gate.") :]: v.to(device) for k, v in sd.items() if k.startswith("pass2_msg_gate.")}
        if self.pass2_msg_gate is not None and m_sd:
            self.pass2_msg_gate.load_state_dict(m_sd, strict=True)

    @torch.no_grad()
    def save_checkpoint(
        self,
        out_dir: str | Path,
        *,
        weights_filename: str = DEFAULT_CONTROL_WEIGHTS_FILENAME,
        config_filename: str = "mimimo_control_config.json",
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save control-plane ``safetensors`` and optional config JSON into ``out_dir``."""
        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        weights_path = dst / weights_filename
        save_file(self.state_dict_export(), str(weights_path))
        cfg: dict[str, Any] = {
            "architecture": "MiMiMoPassUntiedController",
            "enable_pass_router": self.enable_pass_router,
            "enable_pass2_msg_gate": self.pass2_msg_gate is not None,
            "router_layer_to_experts": {
                str(li): list(self.router_deltas[str(li)].target_expert_ids) for li in self._router_layer_ids
            },
            "msg_gate_layers": list(self.pass2_msg_gate.layer_indices) if self.pass2_msg_gate is not None else [],
            "msg_gate_rank": int(self.pass2_msg_gate.rank) if self.pass2_msg_gate is not None else 0,
            "msg_gate_alpha": float(self.pass2_msg_gate.alpha) if self.pass2_msg_gate is not None else 0.0,
        }
        if metadata:
            cfg.update(dict(metadata))
        (dst / config_filename).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        return weights_path


def resolve_mimimo_control_files(
    ckpt_path: str | Path,
    *,
    weights_filename: str | None = None,
    config_path: str | Path | None = None,
) -> tuple[Path, Path | None]:
    """Resolve ``(weights_safetensors_path, optional_config_json_path)`` from a local file, dir, or HF repo ID."""
    p = Path(ckpt_path)
    if not p.exists():
        try:
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            p = Path(snapshot_download(repo_id=str(ckpt_path)))
        except Exception as exc:
            raise FileNotFoundError(
                f"MiMiMo control plane path {ckpt_path!r} does not exist locally and could not be fetched from HF Hub."
            ) from exc

    if p.is_file():
        weights_path = p.resolve()
        parent_dir = weights_path.parent
    elif p.is_dir():
        parent_dir = p.resolve()
        if weights_filename is not None:
            weights_path = parent_dir / weights_filename
        elif (parent_dir / DEFAULT_CONTROL_WEIGHTS_FILENAME).is_file():
            weights_path = parent_dir / DEFAULT_CONTROL_WEIGHTS_FILENAME
        else:
            ctrl_candidates = sorted(parent_dir.glob("*control*.safetensors"))
            if len(ctrl_candidates) == 1:
                weights_path = ctrl_candidates[0]
            else:
                all_candidates = sorted(parent_dir.glob("*.safetensors"))
                if len(all_candidates) == 1:
                    weights_path = all_candidates[0]
                else:
                    raise FileNotFoundError(
                        f"Could not locate {DEFAULT_CONTROL_WEIGHTS_FILENAME} in {parent_dir} "
                        f"(found {[c.name for c in all_candidates]})."
                    )
    else:
        raise FileNotFoundError(f"Invalid MiMiMo control plane path: {ckpt_path!r}")

    if not weights_path.is_file():
        raise FileNotFoundError(f"MiMiMo control plane weights file not found: {weights_path}")

    resolved_cfg: Path | None = None
    if config_path is not None:
        resolved_cfg = Path(config_path).resolve()
        if not resolved_cfg.is_file():
            raise FileNotFoundError(f"Specified MiMiMo control config not found: {resolved_cfg}")
    else:
        for name in ("w52_config.json", "mimimo_control_config.json", "control_config.json"):
            cand = parent_dir / name
            if cand.is_file():
                resolved_cfg = cand
                break

    return weights_path, resolved_cfg


def parse_mimimo_control_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse and validate a ``mimimo_control_model.safetensors`` state dict without instantiating the base model."""
    router_slots: dict[int, dict[str, torch.Tensor]] = {}
    msggate_slots: dict[tuple[int, str, str], dict[str, torch.Tensor]] = {}
    unknown_keys: list[str] = []

    for key, tensor in state_dict.items():
        rm = _ROUTER_KEY_RE.match(key)
        if rm is not None:
            li = int(rm.group(1))
            router_slots.setdefault(li, {})[rm.group(2)] = tensor
            continue
        mm = _MSGGATE_KEY_RE.match(key)
        if mm is not None:
            slot_key = (int(mm.group(1)), mm.group(2), mm.group(3))
            msggate_slots.setdefault(slot_key, {})[mm.group(4)] = tensor
            continue
        unknown_keys.append(key)

    if unknown_keys:
        raise ValueError(f"Unexpected keys in MiMiMo control state dict: {unknown_keys[:8]}")
    if not router_slots and not msggate_slots:
        raise ValueError("MiMiMo control state dict contains neither pass_router nor pass2_msg_gate tensors.")

    router_layer_to_experts: dict[int, list[int]] = {}
    num_passes: int | None = None
    router_hidden_dim: int | None = None
    for li, slots in sorted(router_slots.items()):
        missing = [k for k in ("delta_w", "delta_b", "target_idx_tensor") if k not in slots]
        if missing:
            raise ValueError(f"Router layer {li} missing keys: {missing}")
        dw = slots["delta_w"]
        db = slots["delta_b"]
        idx = slots["target_idx_tensor"]
        if dw.ndim != 3 or db.ndim != 2 or idx.ndim != 1:
            raise ValueError(f"Invalid router tensor ranks at layer {li}: {dw.shape}, {db.shape}, {idx.shape}")
        if dw.shape[0] != db.shape[0] or dw.shape[1] != idx.shape[0] or db.shape[1] != idx.shape[0]:
            raise ValueError(f"Shape mismatch at router layer {li}: {dw.shape}, {db.shape}, {idx.shape}")
        if num_passes is None:
            num_passes = int(dw.shape[0])
        elif num_passes != int(dw.shape[0]):
            raise ValueError(f"Inconsistent num_passes across router layers: {num_passes} vs {int(dw.shape[0])}")
        if router_hidden_dim is None:
            router_hidden_dim = int(dw.shape[2])
        elif router_hidden_dim != int(dw.shape[2]):
            raise ValueError(
                f"Inconsistent hidden_dim across router layers: {router_hidden_dim} vs {int(dw.shape[2])}"
            )
        router_layer_to_experts[li] = [int(e) for e in idx.detach().cpu().tolist()]

    msg_gate_layers_set: set[int] = set()
    ranks_seen: set[int] = set()
    for (li, g_attr, proj_name), slots in sorted(msggate_slots.items()):
        missing = [k for k in ("lora_A", "lora_B") if k not in slots]
        if missing:
            raise ValueError(f"Pass-2 message gate L{li:02d}__{g_attr}__{proj_name} missing keys: {missing}")
        a_t = slots["lora_A"]
        b_t = slots["lora_B"]
        if a_t.ndim != 2 or b_t.ndim != 2 or a_t.shape[0] != b_t.shape[1]:
            raise ValueError(
                f"Invalid Pass-2 message gate LoRA shapes at L{li:02d}__{g_attr}__{proj_name}: {a_t.shape} vs {b_t.shape}"
            )
        msg_gate_layers_set.add(li)
        ranks_seen.add(int(a_t.shape[0]))

    if len(ranks_seen) > 1:
        raise ValueError(f"Inconsistent Pass-2 message-gate LoRA ranks: {sorted(ranks_seen)}")
    msg_gate_rank = next(iter(ranks_seen), int((config or {}).get("msg_gate_rank", 8)))
    raw_alpha = (config or {}).get("msg_gate_alpha")
    msg_gate_alpha = float(raw_alpha) if raw_alpha is not None else float(2.0 * msg_gate_rank)

    return {
        "enable_pass_router": bool(router_layer_to_experts),
        "router_layer_to_experts": router_layer_to_experts,
        "router_layers": sorted(router_layer_to_experts.keys()),
        "total_router_experts": sum(len(v) for v in router_layer_to_experts.values()),
        "num_passes": num_passes,
        "router_hidden_dim": router_hidden_dim,
        "enable_pass2_msg_gate": bool(msggate_slots),
        "msg_gate_layers": sorted(msg_gate_layers_set),
        "msg_gate_rank": int(msg_gate_rank),
        "msg_gate_alpha": float(msg_gate_alpha),
        "num_router_keys": sum(len(v) for v in router_slots.values()),
        "num_msg_gate_keys": sum(len(v) for v in msggate_slots.values()),
        "total_keys": len(state_dict),
    }


@torch.no_grad()
def verify_mimimo_step0_invariance(
    model: nn.Module,
    controller: MiMiMoPassUntiedController,
    input_ids: torch.Tensor,
    *,
    reference_logits: torch.Tensor | None = None,
    atol: float = 0.0,
    check_toggle_off: bool = True,
    **forward_kwargs: Any,
) -> dict[str, Any]:
    """Verify exact Step-0 / disabled-control zero-drift invariance returning ``PASS_ZERO_DRIFT``.

    When ``reference_logits`` is omitted, captures bare model logits (uninstalling temporarily if needed),
    evaluates the installed controller, and verifies ``max_abs_diff <= atol`` (exact ``0.0`` at Step 0).
    When ``check_toggle_off=True``, also verifies that flipping ``controller.control_enabled = False``
    keeps ``_control_scale.data_ptr()`` invariant and matches ``reference_logits`` within ``atol``.
    """
    was_installed = controller.is_installed
    prev_enabled = controller.control_enabled
    fwd_kw = {"use_cache": False, **forward_kwargs}

    if reference_logits is None:
        if was_installed:
            controller.uninstall()
        ref_logits = model(input_ids=input_ids, **fwd_kw).logits.detach().float()
    else:
        ref_logits = reference_logits.detach().float()

    if not controller.is_installed:
        controller.install()

    scale_ptr_before = int(controller._control_scale.data_ptr())
    toggle_off_max_abs = 0.0
    step0_max_abs = 0.0
    try:
        if check_toggle_off:
            controller.control_enabled = False
            off_logits = model(input_ids=input_ids, **fwd_kw).logits.detach().float()
            toggle_off_max_abs = float((off_logits - ref_logits).abs().max().item())

        controller.control_enabled = True
        on_logits = model(input_ids=input_ids, **fwd_kw).logits.detach().float()
        step0_max_abs = float((on_logits - ref_logits).abs().max().item())
        ptr_invariant = int(controller._control_scale.data_ptr()) == scale_ptr_before
    finally:
        controller.control_enabled = prev_enabled
        if not was_installed:
            controller.uninstall()

    checked_diff = max(step0_max_abs, toggle_off_max_abs) if reference_logits is None else toggle_off_max_abs
    ok = ptr_invariant and checked_diff <= float(atol)
    result: dict[str, Any] = {
        "step0_max_abs_diff": step0_max_abs,
        "toggle_off_max_abs_diff": toggle_off_max_abs,
        "atol": float(atol),
        "control_scale_data_ptr_invariant": ptr_invariant,
        "status": "PASS_ZERO_DRIFT" if ok else "FAIL_DRIFT_DETECTED",
    }
    if not ok:
        raise RuntimeError(f"MiMiMo Step-0 / toggle invariance verification failed: {json.dumps(result)}")
    return result


@torch.no_grad()
def load_mimimo_control_plane(
    model: nn.Module,
    ckpt_path: str | Path,
    *,
    weights_filename: str | None = None,
    config_path: str | Path | None = None,
    backbone: nn.Module | None = None,
    device: torch.device | str | None = None,
    enable_pass_router: bool | None = None,
    enable_pass2_msg_gate: bool | None = None,
    msg_gate_alpha: float | None = None,
    install: bool = True,
    control_enabled: bool = True,
    attach_to_model: bool = True,
) -> MiMiMoPassUntiedController:
    """Load and attach a Wave 5.2-MiMiMo pass-untied control plane from a local dir, ``.safetensors``, or HF repo."""
    resolved_backbone = backbone if backbone is not None else resolve_moe_backbone(model)
    weights_path, cfg_path = resolve_mimimo_control_files(
        ckpt_path,
        weights_filename=weights_filename,
        config_path=config_path,
    )
    cfg_dict: dict[str, Any] | None = None
    if cfg_path is not None:
        cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))

    raw_sd = load_file(str(weights_path), device="cpu")
    parsed = parse_mimimo_control_state_dict(raw_sd, config=cfg_dict)

    use_router = parsed["enable_pass_router"] if enable_pass_router is None else bool(enable_pass_router)
    use_msggate = parsed["enable_pass2_msg_gate"] if enable_pass2_msg_gate is None else bool(enable_pass2_msg_gate)
    eff_alpha = float(parsed["msg_gate_alpha"]) if msg_gate_alpha is None else float(msg_gate_alpha)

    ctrl = MiMiMoPassUntiedController(
        model,
        resolved_backbone,
        looped_layer_to_experts=parsed["router_layer_to_experts"] if use_router else {},
        enable_pass_router=use_router,
        enable_pass2_msg_gate=use_msggate,
        msg_gate_layer_indices=parsed["msg_gate_layers"] if use_msggate else None,
        msg_gate_rank=int(parsed["msg_gate_rank"]),
        msg_gate_alpha=eff_alpha,
    )
    target_device = torch.device(device) if device is not None else next(resolved_backbone.parameters()).device
    ctrl.load_state_dict_export(raw_sd, device=target_device)
    ctrl.control_enabled = bool(control_enabled)
    if install:
        ctrl.install()
    if attach_to_model:
        model._mimimo_control_plane = ctrl
    logger.info(
        "Loaded MiMiMo pass-untied control plane from %s (router_layers=%d, router_experts=%d, "
        "pass2_msg_gate_layers=%d, rank=%d, alpha=%.1f, enabled=%s)",
        weights_path,
        len(parsed["router_layers"]) if use_router else 0,
        int(parsed["total_router_experts"]) if use_router else 0,
        len(parsed["msg_gate_layers"]) if use_msggate else 0,
        int(parsed["msg_gate_rank"]) if use_msggate else 0,
        eff_alpha if use_msggate else 0.0,
        bool(control_enabled),
    )
    return ctrl


def build_asymmetric_mimimo_param_groups(
    *,
    looped_expert_params: list[nn.Parameter],
    coda_expert_params: list[nn.Parameter],
    control_params: list[nn.Parameter],
    lr_loop: float = 1.2e-4,
    lr_coda: float = 4.0e-5,
    lr_ctrl: float = 6.0e-5,
    cpo_loop: float = 5.0e-4,
    cpo_coda: float = 1.5e-3,
    cpo_ctrl: float = 5.0e-4,
    weight_decay_loop: float = 0.0,
    weight_decay_coda: float = 0.01,
    weight_decay_ctrl: float = 0.0,
) -> list[dict[str, Any]]:
    """Build asymmetric AdamW parameter groups for looped-core vs unlooped coda regularization."""
    groups: list[dict[str, Any]] = []
    if looped_expert_params:
        groups.append(
            {
                "name": "looped_experts_3x",
                "params": looped_expert_params,
                "lr": float(lr_loop),
                "base_lr": float(lr_loop),
                "lambda_cpo": float(cpo_loop),
                "weight_decay": float(weight_decay_loop),
            }
        )
    if coda_expert_params:
        groups.append(
            {
                "name": "coda_experts_1x_damped",
                "params": coda_expert_params,
                "lr": float(lr_coda),
                "base_lr": float(lr_coda),
                "lambda_cpo": float(cpo_coda),
                "weight_decay": float(weight_decay_coda),
            }
        )
    if control_params:
        groups.append(
            {
                "name": "mimimo_pass_untied_control",
                "params": control_params,
                "lr": float(lr_ctrl),
                "base_lr": float(lr_ctrl),
                "lambda_cpo": float(cpo_ctrl),
                "weight_decay": float(weight_decay_ctrl),
            }
        )
    return groups
