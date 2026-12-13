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

"""RMS-SIGReg manifold shield, High-Pass PION gradient filter, and post-RLVR spectral audit.

Self-contained hook module for ``kernelforge_sdpg_bakeoff.py`` reproducing ``Arm2_checkpoint_fp32``
(``arm2_sigreg_soup_fp32_svht``) with GC/PEFT-safe activation capture and zero-overhead opt-out.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import logging
import math
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

logger = logging.getLogger(__name__)

INKLING_MODULE_GROUPS: tuple[str, ...] = (
    "down_proj",
    "o_proj.gate_proj",
    "forget_gate_proj",
    "message_gate_proj",
    "self_attn",
)


# =============================================================================
# 0. Self-Contained Spectral Rank Telemetry & SIGReg Manifold Shield
# =============================================================================


@torch.no_grad()
def _spectral_metrics_from_matrix(x: torch.Tensor, eps: float = 1e-12) -> dict[str, float]:
    """Compute RankMe (Shannon effective rank), Hard Rank (participation ratio), and alpha_ReQ."""
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return {"rankme": 1.0, "hard_rank": 1.0, "alpha_req": 0.0, "effective_dim_ratio": 0.0}

    x = x.detach().float()
    x = x - x.mean(dim=0, keepdim=True)
    n, d = x.shape
    gram = (x.T @ x) if n >= d else (x @ x.T)
    gram = 0.5 * (gram + gram.T)
    eig = torch.linalg.eigvalsh(gram).flip(0).clamp_min(eps)
    p = eig / eig.sum().clamp_min(eps)

    entropy = -(p * p.clamp_min(eps).log()).sum()
    rankme = float(entropy.exp().item())
    hard_rank = float((eig.sum().pow(2) / eig.pow(2).sum().clamp_min(eps)).item())

    k = max(3, int(len(eig) * 0.8))
    k = min(k, len(eig))
    ranks = torch.arange(1, k + 1, device=eig.device, dtype=torch.float32).log()
    log_eig = eig[:k].clamp_min(eps).log()
    r_centered = ranks - ranks.mean()
    denom = r_centered.pow(2).sum().clamp_min(eps)
    slope = (r_centered * (log_eig - log_eig.mean())).sum() / denom
    alpha_req = float(-slope.item())

    max_dim = float(min(x.shape[0], x.shape[1]))
    return {
        "rankme": rankme,
        "hard_rank": hard_rank,
        "alpha_req": alpha_req,
        "effective_dim_ratio": hard_rank / max(1.0, max_dim),
    }


@torch.no_grad()
def compute_spectral_ranks(
    activations: torch.Tensor,
    token_ids: torch.Tensor | None = None,
    head_token_cutoff: int | None = None,
) -> dict[str, float]:
    """Compute global and optional HEAD/TAIL frequency-stratified spectral ranks."""
    flat = activations.reshape(-1, activations.shape[-1])
    out = _spectral_metrics_from_matrix(flat)

    if token_ids is not None:
        ids = token_ids.reshape(-1)
        cutoff = head_token_cutoff if head_token_cutoff is not None else int(ids.median().item())
        head_mask = ids < cutoff
        tail_mask = ~head_mask
        if int(head_mask.sum().item()) >= 4:
            head_m = _spectral_metrics_from_matrix(flat[head_mask])
            out["head_rankme"] = head_m["rankme"]
            out["head_hard_rank"] = head_m["hard_rank"]
        if int(tail_mask.sum().item()) >= 4:
            tail_m = _spectral_metrics_from_matrix(flat[tail_mask])
            out["tail_rankme"] = tail_m["rankme"]
            out["tail_hard_rank"] = tail_m["hard_rank"]
        if "head_hard_rank" in out and "tail_hard_rank" in out:
            out["tail_to_head_hard_rank_ratio"] = out["tail_hard_rank"] / max(1e-8, out["head_hard_rank"])
    return out


class SIGRegManifoldShield(nn.Module):
    """O(D) Sketched Isotropic Gaussian Regularizer (RMS-SIGReg).

    Projects ``[N, D]`` centered, RMS-normalized activations onto ``num_slices`` random unit
    directions on ``S^{D-1}`` and penalizes the Epps-Pulley L2 distance between empirical and
    standard-normal ``N(0, 1)`` characteristic functions across frequency knots ``t_k``.
    """

    def __init__(
        self,
        num_slices: int = 64,
        num_knots: int = 17,
        t_max: float = 3.0,
        weight: float = 0.02,
        max_tokens: int = 4096,
    ) -> None:
        super().__init__()
        self.num_slices = int(num_slices)
        self.weight = float(weight)
        self.max_tokens = int(max_tokens)

        knots = torch.linspace(-t_max, t_max, int(num_knots), dtype=torch.float32)
        dt = float((2.0 * t_max) / max(1, int(num_knots) - 1))
        gauss_w = torch.exp(-0.5 * knots.pow(2)) * dt
        gauss_w[0] *= 0.5
        gauss_w[-1] *= 0.5
        target_cf = torch.exp(-0.5 * knots.pow(2))

        self.register_buffer("knots", knots, persistent=False)
        self.register_buffer("gauss_weights", gauss_w, persistent=False)
        self.register_buffer("target_cf", target_cf, persistent=False)

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        """Compute differentiable O(N * D * M) scale-invariant isotropic-Gaussian penalty."""
        x = activations.reshape(-1, activations.shape[-1]).float()
        n, d = x.shape
        if n < 4:
            return x.sum() * 0.0

        if self.max_tokens > 0 and n > self.max_tokens:
            stride = max(1, n // self.max_tokens)
            x = x[::stride][: self.max_tokens]

        x = x - x.mean(dim=0, keepdim=True)
        rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x = x / rms

        dirs = torch.randn(d, self.num_slices, device=x.device, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)

        proj = x @ dirs  # [N, M]
        angles = proj.unsqueeze(-1) * self.knots.view(1, 1, -1)
        cos_mean = angles.cos().mean(dim=0)  # [M, K]
        sin_mean = angles.sin().mean(dim=0)  # [M, K]

        diff_sq = (cos_mean - self.target_cf.view(1, -1)).pow(2) + sin_mean.pow(2)
        epps_pulley = (diff_sq * self.gauss_weights.view(1, -1)).sum(dim=-1).mean()
        return self.weight * epps_pulley

    def multi_layer_loss(self, layer_activations: Sequence[torch.Tensor]) -> torch.Tensor:
        """Average SIGReg across selected decoder layers."""
        if not layer_activations:
            return self.knots.new_tensor(0.0)
        losses = [self.forward(h) for h in layer_activations]
        return torch.stack(losses).mean()


# =============================================================================
# Shared Module-Group Classification & Layer Discovery Helpers
# =============================================================================


def classify_inkling_module_group(module_name: str) -> str:
    """Classify a parameter or module name into its Looped-Core Stability bucket.

    Matches ``kernelforge_sdpg_bakeoff.classify_looped_core_module_group`` so that
    ``self_attn.o_proj.gate_proj`` is classified as a loop gate rather than ``self_attn``.
    """
    if (
        "_message_gate.down_proj" in module_name or ".down_proj." in module_name or module_name.endswith(".down_proj")
    ) and ("_message_gate.down_proj" in module_name or "message_gate" in module_name):
        return "down_proj"
    if "o_proj.gate_proj" in module_name:
        return "o_proj.gate_proj"
    if "forget_gate_proj" in module_name:
        return "forget_gate_proj"
    if "message_gate_proj" in module_name:
        return "message_gate_proj"
    if "self_attn" in module_name:
        return "self_attn"
    return "other"


def _in_backward_pass() -> bool:
    """Return True when executing inside an autograd backward pass (e.g. checkpoint recompute)."""
    fn = getattr(torch._C, "_current_graph_task_id", None)
    if callable(fn):
        try:
            return int(fn()) != -1
        except Exception:
            return False
    return False


def _extract_hidden_tensor(output: Any) -> torch.Tensor | None:
    """Extract the primary hidden-state tensor from a decoder layer's forward output."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor) and item.ndim >= 2:
                return item
    if isinstance(output, Mapping):
        for key in ("last_hidden_state", "hidden_states", "hidden_state"):
            val = output.get(key)
            if isinstance(val, torch.Tensor) and val.ndim >= 2:
                return val
    return None


def discover_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """Auto-discover ordered decoder layers across PEFT, HF CausalLM, bare Transformer, and looped models."""
    candidate_paths: tuple[tuple[str, ...], ...] = (
        ("base_model", "model", "model", "language_model", "layers"),
        ("base_model", "model", "language_model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("base_model", "model", "layers"),
        ("model", "layers"),
        ("layers",),
    )
    for path in candidate_paths:
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            return list(cur)

    for prefix in ((), ("base_model",), ("base_model", "model")):
        cur = model
        for attr in prefix:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None and all(
            isinstance(getattr(cur, attr, None), nn.ModuleList)
            for attr in ("prelude_layers", "core_layers", "coda_layers")
        ):
            layers = list(cur.prelude_layers) + list(cur.core_layers) + list(cur.coda_layers)
            if layers:
                return layers

    raise ValueError(
        f"Could not auto-discover decoder layers on {type(model).__name__}; "
        "expected model.base_model.model.model.layers, model.model.layers, model.layers, or looped layers."
    )


def resolve_default_sigreg_layer_indices(num_layers: int) -> list[int]:
    """Default 3 target decoder layers: [17, 20, 23] on 24L Inkling-2-Mini, or [L//2, 3*L//4, L-1]."""
    if num_layers <= 0:
        return []
    if num_layers == 24:
        return [17, 20, 23]
    if num_layers <= 3:
        return list(range(num_layers))
    raw = [num_layers // 2, (3 * num_layers) // 4, num_layers - 1]
    seen: set[int] = set()
    out: list[int] = []
    for idx in raw:
        clamped = max(0, min(num_layers - 1, int(idx)))
        if clamped not in seen:
            seen.add(clamped)
            out.append(clamped)
    return out


# =============================================================================
# 1. LiveRMSSIGRegController (GC + disable_adapter Safe SIGReg)
# =============================================================================


class LiveRMSSIGRegController:
    """Attach forward + gradient-checkpointing hooks to target decoder layers for live RMS-SIGReg.

    Guardrails for 26.4B Inkling-2-Mini under ``gc_every_n_layers=1`` + PEFT ``disable_adapter()``:
    - Automatically skips ``torch.no_grad()`` rollouts, backward checkpoint recomputation,
      and PEFT ``disable_adapter()`` reference-KL passes.
    - Wraps ``layer._gradient_checkpointing_func`` when present so captured hidden states retain
      ``requires_grad=True`` outside ``CheckpointFunction.forward``'s ``no_grad`` scope.
    - Supports ``weight=0.0`` read-only telemetry mode and ``enabled=False`` zero-side-effect mode.
    """

    def __init__(
        self,
        *,
        weight: float = 0.025,
        num_slices: int = 64,
        num_knots: int = 17,
        t_max: float = 3.0,
        max_tokens: int = 4096,
        layer_indices: Sequence[int] | None = None,
        telemetry_jsonl: str | Path | None = None,
        telemetry_every_n_steps: int = 1,
        max_telemetry_tokens: int = 1024,
        enabled: bool = True,
    ) -> None:
        self.weight = float(weight)
        self.sigreg = SIGRegManifoldShield(
            num_slices=int(num_slices),
            num_knots=int(num_knots),
            t_max=float(t_max),
            weight=1.0,
            max_tokens=int(max_tokens),
        )
        self.requested_layer_indices: tuple[int, ...] | None = (
            tuple(int(i) for i in layer_indices) if layer_indices is not None else None
        )
        self.telemetry_jsonl: Path | None = Path(telemetry_jsonl) if telemetry_jsonl is not None else None
        if self.telemetry_jsonl is not None:
            self.telemetry_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.telemetry_every_n_steps = max(1, int(telemetry_every_n_steps))
        self.max_telemetry_tokens = max(16, int(max_telemetry_tokens))
        self.enabled = bool(enabled)
        self.capture_enabled = True

        self._model: nn.Module | None = None
        self._target_layers: dict[int, nn.Module] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._orig_gc_funcs: dict[int, Any] = {}
        self._adapter_probes: list[nn.Module] = []
        self._local = threading.local()

        self._captured: dict[int, torch.Tensor] = {}
        self._last_detached_layers: dict[int, torch.Tensor] = {}
        self._last_token_ids: torch.Tensor | None = None
        self._last_sigreg_raw: float = 0.0
        self._last_sigreg_weighted: float = 0.0
        self._step_counter: int = 0
        self.telemetry_history: list[dict[str, Any]] = []

    @property
    def target_layer_indices(self) -> list[int]:
        return sorted(self._target_layers.keys())

    def _discover_adapter_probes(self, model: nn.Module, max_probes: int = 8) -> list[nn.Module]:
        probes: list[nn.Module] = []
        for mod in model.modules():
            has_peft_flag = hasattr(mod, "_disable_adapters") or isinstance(
                getattr(mod, "disable_adapters", None), bool
            )
            has_custom_flag = isinstance(getattr(mod, "adapter_enabled", None), bool) or isinstance(
                getattr(mod, "lora_enabled", None), bool
            )
            has_lora_child = hasattr(mod, "lora_A") and hasattr(mod, "lora_B")
            if has_peft_flag or has_custom_flag or has_lora_child:
                probes.append(mod)
                if len(probes) >= max_probes:
                    break
        return probes

    def _adapters_currently_disabled(self) -> bool:
        if not self._adapter_probes:
            return False
        for mod in self._adapter_probes:
            if bool(getattr(mod, "_disable_adapters", False)):
                return True
            da = getattr(mod, "disable_adapters", None)
            if isinstance(da, bool) and da:
                return True
            ae = getattr(mod, "adapter_enabled", None)
            if isinstance(ae, bool) and not ae:
                return True
            le = getattr(mod, "lora_enabled", None)
            if isinstance(le, bool) and not le:
                return True
        return False

    def _inside_gc_call(self) -> bool:
        return int(getattr(self._local, "gc_depth", 0)) > 0

    def _record_hidden(self, layer_idx: int, output: Any) -> None:
        if not self.enabled or not self.capture_enabled:
            return
        if not torch.is_grad_enabled() or _in_backward_pass():
            return
        if self._adapters_currently_disabled():
            return
        h = _extract_hidden_tensor(output)
        if h is None or h.ndim < 2 or not h.requires_grad:
            return
        if self.weight > 0.0:
            self._captured[layer_idx] = h
        else:
            flat = h.detach().reshape(-1, h.shape[-1])
            if flat.shape[0] > self.max_telemetry_tokens:
                stride = max(1, flat.shape[0] // self.max_telemetry_tokens)
                flat = flat[::stride][: self.max_telemetry_tokens]
            self._captured[layer_idx] = flat

    def ensure_gc_wrappers(self) -> int:
        """Idempotently wrap ``layer._gradient_checkpointing_func`` on target layers for GC safety."""
        wrapped_count = 0
        for layer_idx, layer in self._target_layers.items():
            gc_fn = getattr(layer, "_gradient_checkpointing_func", None)
            if gc_fn is None or not callable(gc_fn):
                continue
            if getattr(gc_fn, "_sigreg_gc_owner", None) is self:
                continue

            if layer_idx not in self._orig_gc_funcs:
                self._orig_gc_funcs[layer_idx] = gc_fn

            def _make_gc_wrapper(idx: int, orig_fn: Callable[..., Any]) -> Callable[..., Any]:
                @functools.wraps(orig_fn)
                def _wrapped_gc(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
                    depth = int(getattr(self._local, "gc_depth", 0))
                    self._local.gc_depth = depth + 1
                    try:
                        out = orig_fn(func, *args, **kwargs)
                    finally:
                        self._local.gc_depth = depth
                    self._record_hidden(idx, out)
                    return out

                _wrapped_gc._sigreg_gc_owner = self  # type: ignore[attr-defined]
                return _wrapped_gc

            layer._gradient_checkpointing_func = _make_gc_wrapper(layer_idx, gc_fn)
            wrapped_count += 1
        return wrapped_count

    def attach(self, model: nn.Module) -> LiveRMSSIGRegController:
        """Discover target decoder layers on ``model`` and attach forward + GC hooks."""
        if self._model is model and self._handles:
            self.ensure_gc_wrappers()
            return self
        if self._handles or self._orig_gc_funcs:
            self.remove()

        layers = discover_decoder_layers(model)
        if self.requested_layer_indices is not None:
            indices = [max(0, min(len(layers) - 1, i)) for i in self.requested_layer_indices]
            indices = list(dict.fromkeys(indices))
        else:
            indices = resolve_default_sigreg_layer_indices(len(layers))

        self._model = model
        self._target_layers = {idx: layers[idx] for idx in indices}
        self._adapter_probes = self._discover_adapter_probes(model)

        for idx, layer in self._target_layers.items():

            def _make_hook(layer_i: int) -> Callable[[nn.Module, Any, Any], None]:
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    if self._inside_gc_call():
                        return
                    self._record_hidden(layer_i, out)

                return _hook

            self._handles.append(layer.register_forward_hook(_make_hook(idx)))

        self.ensure_gc_wrappers()
        logger.info(
            "Attached LiveRMSSIGRegController (enabled=%s, weight=%.4f, layers=%s/%d, adapter_probes=%d).",
            self.enabled,
            self.weight,
            self.target_layer_indices,
            len(layers),
            len(self._adapter_probes),
        )
        return self

    def remove(self) -> None:
        """Remove all forward hooks and restore original gradient-checkpointing wrappers."""
        for handle in self._handles:
            with contextlib.suppress(Exception):
                handle.remove()
        self._handles.clear()
        for idx, orig_fn in self._orig_gc_funcs.items():
            layer = self._target_layers.get(idx)
            if layer is not None:
                with contextlib.suppress(Exception):
                    layer._gradient_checkpointing_func = orig_fn
        self._orig_gc_funcs.clear()
        self._target_layers.clear()
        self._adapter_probes.clear()
        self._captured.clear()
        self._last_detached_layers.clear()
        self._last_token_ids = None
        self._model = None

    def begin_forward(self) -> None:
        """Prepare controller before a training policy microbatch forward pass."""
        self.ensure_gc_wrappers()
        self._captured.clear()
        self.capture_enabled = True

    @contextlib.contextmanager
    def capture_policy_step(self, *, clear_on_enter: bool = True) -> Iterator[LiveRMSSIGRegController]:
        """Context manager scoping activation capture to a policy forward pass."""
        prev = self.capture_enabled
        self.ensure_gc_wrappers()
        if clear_on_enter:
            self._captured.clear()
        self.capture_enabled = True
        try:
            yield self
        finally:
            self.capture_enabled = prev

    def _subsample_for_telemetry(
        self, h: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        flat = h.detach().reshape(-1, h.shape[-1])
        ids_flat: torch.Tensor | None = None
        if token_ids is not None and token_ids.numel() == flat.shape[0]:
            ids_flat = token_ids.detach().reshape(-1)
        n = flat.shape[0]
        if n > self.max_telemetry_tokens:
            stride = max(1, n // self.max_telemetry_tokens)
            flat = flat[::stride][: self.max_telemetry_tokens]
            if ids_flat is not None:
                ids_flat = ids_flat[::stride][: self.max_telemetry_tokens]
        return flat.float().cpu(), (ids_flat.cpu() if ids_flat is not None else None)

    def pop_sigreg_loss(
        self,
        *,
        scale: float = 1.0,
        token_ids: torch.Tensor | None = None,
        record_step: int | None = None,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        """Consume captured forward activations, return differentiable SIGReg loss, and snapshot telemetry."""
        if not self.enabled or not self._captured:
            self._captured.clear()
            return None, {
                "captured_layers": 0,
                "sigreg_raw_loss": 0.0,
                "sigreg_weighted_loss": 0.0,
            }

        ordered_items = [(idx, self._captured[idx]) for idx in sorted(self._captured.keys())]
        self._captured.clear()

        tensors = [t for _, t in ordered_items]
        device = tensors[0].device
        if self.sigreg.knots.device != device:
            self.sigreg = self.sigreg.to(device=device)

        if self.weight > 0.0:
            raw_loss = self.sigreg.multi_layer_loss(tensors)
            weighted_loss: torch.Tensor | None = (self.weight * float(scale)) * raw_loss
            raw_val = float(raw_loss.detach().float().item())
            weighted_val = float(weighted_loss.detach().float().item())
        else:
            with torch.no_grad():
                raw_loss = self.sigreg.multi_layer_loss([t.detach() for t in tensors])
            weighted_loss = None
            raw_val = float(raw_loss.detach().float().item())
            weighted_val = 0.0

        self._last_detached_layers = {}
        snapped_ids: torch.Tensor | None = None
        for idx, t in ordered_items:
            h_cpu, ids_cpu = self._subsample_for_telemetry(t, token_ids=token_ids)
            self._last_detached_layers[idx] = h_cpu
            if ids_cpu is not None and snapped_ids is None:
                snapped_ids = ids_cpu
        self._last_token_ids = snapped_ids
        self._last_sigreg_raw = raw_val
        self._last_sigreg_weighted = weighted_val

        info: dict[str, Any] = {
            "captured_layers": len(ordered_items),
            "layer_indices": [idx for idx, _ in ordered_items],
            "sigreg_raw_loss": raw_val,
            "sigreg_weighted_loss": weighted_val,
        }
        if record_step is not None:
            self.log_step_telemetry(step=record_step)
        return weighted_loss, info

    @torch.no_grad()
    def log_step_telemetry(
        self,
        step: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Compute detached FP32 RankMe / Hard Rank / TAIL Hard Rank on the latest step and log to JSONL."""
        if step is None:
            self._step_counter += 1
            step_num = self._step_counter
        else:
            step_num = int(step)
            self._step_counter = max(self._step_counter, step_num)

        if not self._last_detached_layers:
            return None
        if (step_num % self.telemetry_every_n_steps) != 0 and step_num != 1:
            self._last_detached_layers.clear()
            self._last_token_ids = None
            return None

        per_layer: dict[str, dict[str, float]] = {}
        rankmes: list[float] = []
        hard_ranks: list[float] = []
        tail_hard_ranks: list[float] = []
        head_hard_ranks: list[float] = []
        alpha_reqs: list[float] = []

        for idx in sorted(self._last_detached_layers.keys()):
            h = self._last_detached_layers[idx]
            ids = (
                self._last_token_ids
                if (self._last_token_ids is not None and self._last_token_ids.numel() == h.shape[0])
                else None
            )
            metrics = compute_spectral_ranks(h, token_ids=ids)
            if "tail_hard_rank" not in metrics and h.shape[0] >= 8:
                norms = h.norm(dim=-1)
                med = norms.median()
                tail_mask = norms <= med
                head_mask = ~tail_mask
                if int(tail_mask.sum().item()) >= 4:
                    tm = _spectral_metrics_from_matrix(h[tail_mask])
                    metrics["tail_hard_rank"] = tm["hard_rank"]
                    metrics["tail_rankme"] = tm["rankme"]
                if int(head_mask.sum().item()) >= 4:
                    hm = _spectral_metrics_from_matrix(h[head_mask])
                    metrics["head_hard_rank"] = hm["hard_rank"]
                    metrics["head_rankme"] = hm["rankme"]

            per_layer[f"L{idx}"] = {k: round(float(v), 6) for k, v in metrics.items()}
            rankmes.append(float(metrics["rankme"]))
            hard_ranks.append(float(metrics["hard_rank"]))
            alpha_reqs.append(float(metrics["alpha_req"]))
            if "tail_hard_rank" in metrics:
                tail_hard_ranks.append(float(metrics["tail_hard_rank"]))
            if "head_hard_rank" in metrics:
                head_hard_ranks.append(float(metrics["head_hard_rank"]))

        self._last_detached_layers.clear()
        self._last_token_ids = None

        mean_rankme = sum(rankmes) / max(1, len(rankmes))
        mean_hard_rank = sum(hard_ranks) / max(1, len(hard_ranks))
        mean_tail_hard_rank = (sum(tail_hard_ranks) / len(tail_hard_ranks)) if tail_hard_ranks else mean_hard_rank
        mean_head_hard_rank = (sum(head_hard_ranks) / len(head_hard_ranks)) if head_hard_ranks else mean_hard_rank

        record: dict[str, Any] = {
            "step": step_num,
            "rankme": round(mean_rankme, 6),
            "eff_rank": round(mean_rankme, 6),
            "hard_rank": round(mean_hard_rank, 6),
            "tail_hard_rank": round(mean_tail_hard_rank, 6),
            "head_hard_rank": round(mean_head_hard_rank, 6),
            "alpha_req": round(sum(alpha_reqs) / max(1, len(alpha_reqs)), 6),
            "sigreg_weight": self.weight,
            "sigreg_raw_loss": round(self._last_sigreg_raw, 6),
            "sigreg_loss": round(self._last_sigreg_weighted, 6),
            "layers": per_layer,
        }
        if extra:
            record.update(dict(extra))

        self.telemetry_history.append(record)
        if self.telemetry_jsonl is not None:
            with self.telemetry_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        return record


# =============================================================================
# 2. HighPassPionGradFilter & PionPreconditionedOptimizer
# =============================================================================


class HighPassPionGradFilter:
    """Compact-SVD High-Pass PION spectral pre-filter for ``self_attn`` LoRA gradients.

    Before Muon's polar orthogonalization, damps/zeros low-SNR bottom singular modes of skinny 2D
    ``self_attn`` LoRA gradients (``min(m, n) <= max_filter_rank``) via exact ``r x r`` Gram
    eigendecomposition. Leaves ``down_proj``, ``forget_gate_proj``, ``message_gate_proj``,
    ``o_proj.gate_proj``, and all 1D parameters completely untouched.
    """

    def __init__(
        self,
        *,
        drop_bottom_frac: float = 0.35,
        min_keep_rank: int = 4,
        taper_frac: float = 0.15,
        tau_frac: float | None = None,
        floor_gain: float = 0.0,
        max_filter_rank: int = 64,
        target_groups: Sequence[str] = ("self_attn",),
        eps: float = 1e-8,
        enabled: bool = True,
    ) -> None:
        if not (0.0 <= float(drop_bottom_frac) < 1.0):
            raise ValueError(f"drop_bottom_frac must be in [0, 1), got {drop_bottom_frac}")
        self.drop_bottom_frac = float(drop_bottom_frac)
        self.min_keep_rank = max(1, int(min_keep_rank))
        self.taper_frac = max(0.0, float(taper_frac))
        self.tau_frac = float(tau_frac) if tau_frac is not None else None
        self.floor_gain = float(max(0.0, min(1.0, floor_gain)))
        self.max_filter_rank = max(2, int(max_filter_rank))
        self.target_groups = frozenset(target_groups)
        self.eps = float(eps)
        self.enabled = bool(enabled)

    def should_filter(self, param_name: str | None, param: torch.Tensor) -> bool:
        """Return True iff filtering is enabled and ``param`` is a 2D skinny ``self_attn`` LoRA matrix."""
        if not self.enabled or param.ndim != 2:
            return False
        short_dim = min(int(param.shape[0]), int(param.shape[1]))
        if short_dim < 2 or short_dim > self.max_filter_rank:
            return False
        if not param_name:
            return False
        return classify_inkling_module_group(param_name) in self.target_groups

    @staticmethod
    def _effective_rank_from_eigs(eigvals: torch.Tensor, eps: float = 1e-12) -> float:
        total = eigvals.sum()
        if float(total.item()) <= eps:
            return 0.0
        p = (eigvals / total.clamp_min(eps)).clamp_min(eps)
        ent = -(p * p.log()).sum()
        return float(ent.exp().item())

    def _compute_spectral_gains(self, singular_values: torch.Tensor) -> torch.Tensor:
        r = int(singular_values.numel())
        device = singular_values.device
        dtype = singular_values.dtype

        if self.tau_frac is not None:
            s_med = singular_values.median()
            gains = ((singular_values - self.tau_frac * s_med) / (singular_values + self.eps)).clamp(
                min=self.floor_gain, max=1.0
            )
            top_k = min(self.min_keep_rank, r)
            gains[:top_k] = torch.maximum(gains[:top_k], torch.full((top_k,), 0.5, device=device, dtype=dtype))
            return gains

        k_keep = max(min(self.min_keep_rank, r), int(round(r * (1.0 - self.drop_bottom_frac))))
        k_keep = min(k_keep, r)
        gains = torch.ones(r, device=device, dtype=dtype)
        if k_keep >= r:
            return gains

        gains[k_keep:] = self.floor_gain

        max_taper = max(0, k_keep - min(self.min_keep_rank, k_keep))
        n_taper = min(max_taper, int(round(r * self.taper_frac)))
        if n_taper > 0:
            start = k_keep - n_taper
            t = torch.arange(1, n_taper + 1, device=device, dtype=dtype) / float(n_taper + 1)
            cos_w = 0.5 * (1.0 + torch.cos(math.pi * t))
            gains[start:k_keep] = self.floor_gain + (1.0 - self.floor_gain) * cos_w
        return gains

    @torch.no_grad()
    def filter_gradient(self, grad: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """Filter a 2D skinny gradient via exact ``r x r`` Gram eigendecomposition."""
        if grad.ndim != 2:
            raise ValueError(f"Expected 2D gradient, got shape {tuple(grad.shape)}")
        if not self.enabled:
            return grad, {
                "grad_eff_rank_before": 0.0,
                "grad_eff_rank_after": 0.0,
                "tail_energy_damped_frac": 0.0,
            }

        orig_dtype = grad.dtype
        transposed = grad.shape[0] > grad.shape[1]
        x = (grad.T if transposed else grad).detach().float()

        gram = x @ x.T
        gram = 0.5 * (gram + gram.T)
        eigvals, eigvecs = torch.linalg.eigh(gram)
        eigvals = eigvals.flip(0).clamp_min(0.0)
        u_mat = eigvecs.flip(1)
        s = eigvals.sqrt()

        total_energy = float(eigvals.sum().item())
        if total_energy <= self.eps * self.eps:
            return grad, {
                "grad_eff_rank_before": 0.0,
                "grad_eff_rank_after": 0.0,
                "tail_energy_damped_frac": 0.0,
            }

        eff_rank_before = self._effective_rank_from_eigs(eigvals)
        gains = self._compute_spectral_gains(s)
        eig_after = (gains * s).pow(2)
        eff_rank_after = self._effective_rank_from_eigs(eig_after)
        damped_frac = float(max(0.0, min(1.0, 1.0 - float(eig_after.sum().item()) / max(total_energy, 1e-30))))

        x_filt = (u_mat * gains.unsqueeze(0)) @ (u_mat.T @ x)
        out = (x_filt.T if transposed else x_filt).to(dtype=orig_dtype)
        return out, {
            "grad_eff_rank_before": eff_rank_before,
            "grad_eff_rank_after": eff_rank_after,
            "tail_energy_damped_frac": damped_frac,
        }


class PionPreconditionedOptimizer(Optimizer):
    """Transparent ``torch.optim.Optimizer`` wrapper applying High-Pass PION before ``inner_opt.step()``."""

    def __init__(
        self,
        inner_optimizer: Optimizer,
        *,
        model: nn.Module | None = None,
        param_name_map: Mapping[int, str] | None = None,
        grad_filter: HighPassPionGradFilter | None = None,
        drop_bottom_frac: float = 0.35,
        min_keep_rank: int = 4,
        taper_frac: float = 0.15,
        tau_frac: float | None = None,
        floor_gain: float = 0.0,
        max_filter_rank: int = 64,
        enabled: bool = True,
        telemetry_jsonl: str | Path | None = None,
        post_step_callback: Callable[[int], None] | None = None,
    ) -> None:
        self._inner = inner_optimizer
        self.grad_filter = grad_filter or HighPassPionGradFilter(
            drop_bottom_frac=drop_bottom_frac,
            min_keep_rank=min_keep_rank,
            taper_frac=taper_frac,
            tau_frac=tau_frac,
            floor_gain=floor_gain,
            max_filter_rank=max_filter_rank,
            enabled=enabled,
        )
        self._param_name_map: dict[int, str] = {}
        if model is not None:
            for name, p in model.named_parameters():
                self._param_name_map[id(p)] = name
        if param_name_map is not None:
            self._param_name_map.update({int(k): str(v) for k, v in param_name_map.items()})

        self._optimizer_step_pre_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_step_post_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_state_dict_pre_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_state_dict_post_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_load_state_dict_pre_hooks: dict[int, Callable[..., Any]] = {}
        self._optimizer_load_state_dict_post_hooks: dict[int, Callable[..., Any]] = {}

        self.telemetry_jsonl: Path | None = Path(telemetry_jsonl) if telemetry_jsonl is not None else None
        if self.telemetry_jsonl is not None:
            self.telemetry_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._post_step_callback = post_step_callback
        self._pion_step: int = 0
        self.last_telemetry: dict[str, Any] = {}
        self.telemetry_history: list[dict[str, Any]] = []

    @property
    def param_groups(self) -> list[dict[str, Any]]:  # type: ignore[override]
        return self._inner.param_groups

    @param_groups.setter
    def param_groups(self, value: list[dict[str, Any]]) -> None:
        self._inner.param_groups = value

    @property
    def state(self) -> dict[Any, Any]:  # type: ignore[override]
        return self._inner.state

    @state.setter
    def state(self, value: dict[Any, Any]) -> None:
        self._inner.state = value

    @property
    def defaults(self) -> dict[str, Any]:  # type: ignore[override]
        return self._inner.defaults

    @defaults.setter
    def defaults(self, value: dict[str, Any]) -> None:
        self._inner.defaults = value

    def __getattr__(self, name: str) -> Any:
        inner = self.__dict__.get("_inner")
        if inner is not None and hasattr(inner, name):
            return getattr(inner, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        self._inner.zero_grad(set_to_none=set_to_none)

    def add_param_group(self, param_group: dict[str, Any]) -> None:  # type: ignore[override]
        self._inner.add_param_group(param_group)

    def state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        return self._inner.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:  # type: ignore[override]
        self._inner.load_state_dict(state_dict)

    def _resolve_param_name(self, param: torch.Tensor, group: Mapping[str, Any], idx_in_group: int) -> str | None:
        names = group.get("param_names")
        if isinstance(names, (list, tuple)) and idx_in_group < len(names):
            return str(names[idx_in_group])
        return self._param_name_map.get(id(param))

    @torch.no_grad()
    def apply_grad_filter(self) -> dict[str, Any]:
        """Filter trainable ``self_attn`` 2D LoRA gradients in-place before ``inner.step()``."""
        ranks_before: list[float] = []
        ranks_after: list[float] = []
        damped_fracs: list[float] = []
        filtered_count = 0
        untouched_count = 0
        seen_param_ids: set[int] = set()

        for group in self._inner.param_groups:
            params = group.get("params", ())
            for idx_in_group, p in enumerate(params):
                pid = id(p)
                if pid in seen_param_ids:
                    continue
                seen_param_ids.add(pid)
                if p.grad is None:
                    continue
                pname = self._resolve_param_name(p, group, idx_in_group)
                if self.grad_filter.should_filter(pname, p):
                    filtered_g, stats = self.grad_filter.filter_gradient(p.grad)
                    p.grad.data.copy_(filtered_g)
                    ranks_before.append(stats["grad_eff_rank_before"])
                    ranks_after.append(stats["grad_eff_rank_after"])
                    damped_fracs.append(stats["tail_energy_damped_frac"])
                    filtered_count += 1
                else:
                    untouched_count += 1

        self._pion_step += 1
        record: dict[str, Any] = {
            "step": self._pion_step,
            "grad_eff_rank_before": round(sum(ranks_before) / max(1, len(ranks_before)), 6) if ranks_before else 0.0,
            "grad_eff_rank_after": round(sum(ranks_after) / max(1, len(ranks_after)), 6) if ranks_after else 0.0,
            "tail_energy_damped_frac": round(sum(damped_fracs) / max(1, len(damped_fracs)), 6)
            if damped_fracs
            else 0.0,
            "filtered_param_count": filtered_count,
            "untouched_param_count": untouched_count,
        }
        self.last_telemetry = record
        self.telemetry_history.append(record)
        if self.telemetry_jsonl is not None:
            with self.telemetry_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        return record

    def step(self, closure: Callable[[], Any] | None = None) -> Any:  # type: ignore[override]
        for hook in self._optimizer_step_pre_hooks.values():
            hook(self, (), {"closure": closure})

        self.apply_grad_filter()
        result = self._inner.step(closure=closure) if closure is not None else self._inner.step()

        for hook in self._optimizer_step_post_hooks.values():
            hook(self, (), {"closure": closure})

        if self._post_step_callback is not None:
            self._post_step_callback(self._pion_step)
        return result


# =============================================================================
# 3. Post-RLVR Adapter Mechanics Spectral & BF16-Stick Audit
# =============================================================================


def _load_lora_pairs_and_scale(
    adapter_source: str | Path | Mapping[str, torch.Tensor],
    default_scale: float = 2.0,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    """Load ``(lora_A, lora_B)`` pairs and effective LoRA scaling from a directory or state dict."""
    scale = float(default_scale)
    raw_sd: Mapping[str, torch.Tensor]

    if isinstance(adapter_source, Mapping):
        raw_sd = adapter_source
    else:
        ckpt_dir = Path(adapter_source)
        cfg_path = ckpt_dir / "adapter_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            rank = max(1, int(cfg.get("r", 16)))
            alpha = float(cfg.get("lora_alpha", 32.0))
            use_rslora = bool(cfg.get("use_rslora", False))
            scale = alpha / math.sqrt(rank) if use_rslora else alpha / float(rank)

        st_path = ckpt_dir / "adapter_model.safetensors"
        bin_path = ckpt_dir / "adapter_model.bin"
        pt_path = ckpt_dir / "adapter_model.pt"
        if st_path.is_file():
            from safetensors.torch import load_file  # noqa: PLC0415

            raw_sd = load_file(str(st_path), device="cpu")
        elif bin_path.is_file():
            raw_sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        elif pt_path.is_file():
            raw_sd = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(
                f"No adapter_model.safetensors, adapter_model.bin, or adapter_model.pt in {ckpt_dir}"
            )

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for key, tensor in raw_sd.items():
        norm_k = (
            key.replace(".lora_A.default.weight", ".lora_A.weight")
            .replace(".lora_B.default.weight", ".lora_B.weight")
            .replace(".lora_A.default", ".lora_A")
            .replace(".lora_B.default", ".lora_B")
        )
        if norm_k.endswith(".lora_A.weight"):
            a_map[norm_k[: -len(".lora_A.weight")]] = tensor
        elif norm_k.endswith(".lora_B.weight"):
            b_map[norm_k[: -len(".lora_B.weight")]] = tensor
        elif norm_k.endswith(".lora_A"):
            a_map[norm_k[: -len(".lora_A")]] = tensor
        elif norm_k.endswith(".lora_B"):
            b_map[norm_k[: -len(".lora_B")]] = tensor

    pairs = {m: (a_map[m], b_map[m]) for m in sorted(set(a_map) & set(b_map))}
    return pairs, scale


@torch.no_grad()
def _low_rank_factors_for_delta(
    a_ref: torch.Tensor | None,
    b_ref: torch.Tensor | None,
    scale_ref: float,
    a_cur: torch.Tensor | None,
    b_cur: torch.Tensor | None,
    scale_cur: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return exact FP64 low-rank factors ``(B_cat, A_cat)`` with ``B_cat @ A_cat = DeltaW_rlvr``."""
    if a_ref is None or b_ref is None:
        if a_cur is None or b_cur is None:
            return None
        return float(scale_cur) * b_cur.detach().to(torch.float64), a_cur.detach().to(torch.float64)
    if a_cur is None or b_cur is None:
        return -float(scale_ref) * b_ref.detach().to(torch.float64), a_ref.detach().to(torch.float64)

    a0, b0 = a_ref.detach().to(torch.float64), b_ref.detach().to(torch.float64)
    a1, b1 = a_cur.detach().to(torch.float64), b_cur.detach().to(torch.float64)
    if abs(float(scale_cur) - float(scale_ref)) <= 1e-12 and a0.shape == a1.shape and b0.shape == b1.shape:
        db = b1 - b0
        da = a1 - a0
        b_cat = float(scale_cur) * torch.cat([db, b0], dim=1)
        a_cat = torch.cat([a1, da], dim=0)
        return b_cat, a_cat

    b_cat = torch.cat([float(scale_cur) * b1, -float(scale_ref) * b0], dim=1)
    a_cat = torch.cat([a1, a0], dim=0)
    return b_cat, a_cat


@torch.no_grad()
def _exact_low_rank_svdvals(b_cat: torch.Tensor, a_cat: torch.Tensor) -> torch.Tensor:
    """Exact singular values of ``B_cat @ A_cat`` via skinny QR without materializing ``m x n``."""
    _, r_b = torch.linalg.qr(b_cat, mode="reduced")
    _, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
    core = r_b @ r_a.T
    sv = torch.linalg.svdvals(core)
    return sv.clamp_min(0.0)


@torch.no_grad()
def _compute_bf16_half_ulp_stick_rate(
    b_cat: torch.Tensor,
    a_cat: torch.Tensor,
    *,
    module_name: str,
    base_weight: torch.Tensor | None = None,
    representative_bf16_base_scale: float = 0.02,
    max_eval_dim: int = 2048,
) -> tuple[float, float]:
    """Compute exact BF16 ``< 0.5 ULP`` stick rate and RTN zero-move rate for ``DeltaW = B_cat @ A_cat``."""
    m, n = int(b_cat.shape[0]), int(a_cat.shape[1])
    if base_weight is not None and tuple(base_weight.shape) == (m, n):
        b_sub = b_cat.to(torch.float32)
        a_sub = a_cat.to(torch.float32)
        w_base_bf16 = base_weight.detach().to(device=b_sub.device, dtype=torch.bfloat16)
        if m > max_eval_dim or n > max_eval_dim:
            r_stride = max(1, m // max_eval_dim)
            c_stride = max(1, n // max_eval_dim)
            b_sub = b_sub[::r_stride][:max_eval_dim]
            a_sub = a_sub[:, ::c_stride][:, :max_eval_dim]
            w_base_bf16 = w_base_bf16[::r_stride, ::c_stride][: b_sub.shape[0], : a_sub.shape[1]]
    else:
        r_stride = max(1, m // max_eval_dim) if m > max_eval_dim else 1
        c_stride = max(1, n // max_eval_dim) if n > max_eval_dim else 1
        b_sub = b_cat[::r_stride][:max_eval_dim].to(torch.float32)
        a_sub = a_cat[:, ::c_stride][:, :max_eval_dim].to(torch.float32)
        seed = (
            int.from_bytes(hashlib.blake2b(module_name.encode("utf-8"), digest_size=8).digest(), "little") & 0x7FFFFFFF
        )
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w_base_bf16 = (
            torch.randn((b_sub.shape[0], a_sub.shape[1]), generator=gen, dtype=torch.float32)
            * float(representative_bf16_base_scale)
        ).to(device=b_sub.device, dtype=torch.bfloat16)

    delta_w = b_sub @ a_sub
    abs_w = w_base_bf16.abs()
    inf_t = torch.full_like(abs_w, float("inf"))
    ulp = (torch.nextafter(abs_w, inf_t).float() - abs_w.float()).clamp_min(2.0**-133)

    half_ulp_stick = float((delta_w.abs() < (0.5 * ulp)).float().mean().item())
    rtn_zero_move = float(((w_base_bf16.float() + delta_w).to(torch.bfloat16) == w_base_bf16).float().mean().item())
    return half_ulp_stick, rtn_zero_move


@torch.no_grad()
def analyze_post_rlvr_adapter_mechanics(
    base_adapter_dir: str | Path | Mapping[str, torch.Tensor],
    trained_adapter_dir: str | Path | Mapping[str, torch.Tensor],
    *,
    base_weights_map: Mapping[str, torch.Tensor] | None = None,
    representative_bf16_base_scale: float = 0.02,
    default_scale: float = 2.0,
    max_bf16_eval_dim: int = 2048,
) -> dict[str, Any]:
    """Pure FP32/FP64 post-RLVR spectral & BF16-stick audit of ``DeltaW_rlvr = DeltaW_trained - DeltaW_base``."""
    ref_pairs, scale_ref = _load_lora_pairs_and_scale(base_adapter_dir, default_scale=default_scale)
    cur_pairs, scale_cur = _load_lora_pairs_and_scale(trained_adapter_dir, default_scale=default_scale)

    all_buckets = (*INKLING_MODULE_GROUPS, "other", "total")
    accum: dict[str, dict[str, Any]] = {
        g: {
            "dw_sq": 0.0,
            "ref_sq": 0.0,
            "sv_rankmes": [],
            "sv_energy_rankmes": [],
            "sv_hard_ranks": [],
            "bottom_half_ratios": [],
            "half_ulp_sticks": [],
            "rtn_zero_moves": [],
            "count": 0,
        }
        for g in all_buckets
    }

    for mod_name in sorted(set(ref_pairs) | set(cur_pairs)):
        grp = classify_inkling_module_group(mod_name)
        ref_ab = ref_pairs.get(mod_name)
        cur_ab = cur_pairs.get(mod_name)
        a_ref, b_ref = ref_ab if ref_ab is not None else (None, None)
        a_cur, b_cur = cur_ab if cur_ab is not None else (None, None)

        ref_sq = 0.0
        if a_ref is not None and b_ref is not None:
            a0, b0 = a_ref.detach().to(torch.float64), b_ref.detach().to(torch.float64)
            ref_sq = max(0.0, (scale_ref**2) * float(((b0.T @ b0) * (a0 @ a0.T)).sum().item()))

        factors = _low_rank_factors_for_delta(a_ref, b_ref, scale_ref, a_cur, b_cur, scale_cur)
        if factors is None:
            continue
        b_cat, a_cat = factors
        sv = _exact_low_rank_svdvals(b_cat, a_cat)
        sv_sq = sv.pow(2)
        dw_sq = float(sv_sq.sum().item())

        rank_cap = max(
            int(a_ref.shape[0]) if a_ref is not None else 0,
            int(a_cur.shape[0]) if a_cur is not None else 0,
            1,
        )
        sv_eff = sv[: min(int(sv.numel()), rank_cap)]
        sv_eff_sq = sv_eff.pow(2)

        if float(sv_eff.sum().item()) > 1e-14:
            p_s = (sv_eff / sv_eff.sum().clamp_min(1e-18)).clamp_min(1e-18)
            sv_rankme = float((-(p_s * p_s.log()).sum()).exp().item())
            p_e = (sv_eff_sq / sv_eff_sq.sum().clamp_min(1e-18)).clamp_min(1e-18)
            sv_energy_rankme = float((-(p_e * p_e.log()).sum()).exp().item())
            sv_hard_rank = float((sv_eff_sq.sum().pow(2) / sv_eff_sq.pow(2).sum().clamp_min(1e-30)).item())
            half_idx = max(1, int(sv_eff.numel()) // 2)
            bottom_half_ratio = float(sv_eff_sq[half_idx:].sum().item() / max(1e-30, float(sv_eff_sq.sum().item())))
        else:
            sv_rankme = 0.0
            sv_energy_rankme = 0.0
            sv_hard_rank = 0.0
            bottom_half_ratio = 0.0

        base_w = None
        if base_weights_map is not None:
            base_w = base_weights_map.get(mod_name) or base_weights_map.get(f"{mod_name}.weight")
        half_ulp_stick, rtn_zero_move = _compute_bf16_half_ulp_stick_rate(
            b_cat,
            a_cat,
            module_name=mod_name,
            base_weight=base_w,
            representative_bf16_base_scale=representative_bf16_base_scale,
            max_eval_dim=max_bf16_eval_dim,
        )

        for bucket in (grp, "total"):
            st = accum[bucket]
            st["dw_sq"] += dw_sq
            st["ref_sq"] += ref_sq
            st["sv_rankmes"].append(sv_rankme)
            st["sv_energy_rankmes"].append(sv_energy_rankme)
            st["sv_hard_ranks"].append(sv_hard_rank)
            st["bottom_half_ratios"].append(bottom_half_ratio)
            st["half_ulp_sticks"].append(half_ulp_stick)
            st["rtn_zero_moves"].append(rtn_zero_move)
            st["count"] += 1

    groups_out: dict[str, dict[str, Any]] = {}
    for g in all_buckets:
        st = accum[g]
        if g == "other" and st["count"] == 0:
            continue
        dw_fro = math.sqrt(max(0.0, st["dw_sq"]))
        ref_fro = math.sqrt(max(0.0, st["ref_sq"]))
        cnt = max(1, st["count"])
        groups_out[g] = {
            "num_modules": int(st["count"]),
            "delta_w_fro": round(dw_fro, 6),
            "ref_w_fro": round(ref_fro, 6),
            "rel_pct": round(100.0 * dw_fro / ref_fro, 4) if ref_fro > 0.0 else 0.0,
            "sv_rankme": round(sum(st["sv_rankmes"]) / cnt, 6) if st["count"] else 0.0,
            "sv_energy_rankme": round(sum(st["sv_energy_rankmes"]) / cnt, 6) if st["count"] else 0.0,
            "sv_hard_rank": round(sum(st["sv_hard_ranks"]) / cnt, 6) if st["count"] else 0.0,
            "bottom_half_sv_energy_ratio": round(sum(st["bottom_half_ratios"]) / cnt, 6) if st["count"] else 0.0,
            "bf16_half_ulp_stick_rate": round(sum(st["half_ulp_sticks"]) / cnt, 6) if st["count"] else 0.0,
            "bf16_rtn_zero_move_rate": round(sum(st["rtn_zero_moves"]) / cnt, 6) if st["count"] else 0.0,
        }

    return {
        "base_adapter": str(base_adapter_dir) if not isinstance(base_adapter_dir, Mapping) else "<in_memory>",
        "trained_adapter": str(trained_adapter_dir) if not isinstance(trained_adapter_dir, Mapping) else "<in_memory>",
        "scale_ref": scale_ref,
        "scale_cur": scale_cur,
        "used_exact_base_weights": bool(base_weights_map is not None),
        "representative_bf16_base_scale": float(representative_bf16_base_scale),
        "groups": groups_out,
    }


# =============================================================================
# 4. Non-Invasive Hook Installer for kernelforge_sdpg_bakeoff.py
# =============================================================================


class BakeoffHookHandle:
    """Reversible handle encapsulating RMS-SIGReg + High-Pass PION hooks on ``kernelforge_sdpg_bakeoff``."""

    def __init__(
        self,
        *,
        bakeoff_mod: Any,
        orig_build_optimizer: Any,
        orig_compute_loss: Any,
        sigreg_controller: LiveRMSSIGRegController,
        pion_optimizers: list[PionPreconditionedOptimizer],
        step_counter: dict[str, int],
    ) -> None:
        self._bakeoff_mod = bakeoff_mod
        self._orig_build_optimizer = orig_build_optimizer
        self._orig_compute_loss = orig_compute_loss
        self.sigreg_controller = sigreg_controller
        self.pion_optimizers = pion_optimizers
        self._step_counter = step_counter
        self._removed = False

    def uninstall(self) -> None:
        if self._removed:
            return
        self._bakeoff_mod.build_bakeoff_optimizer = self._orig_build_optimizer
        self._bakeoff_mod._KernelForgeSelfDistillTrainer.compute_loss = self._orig_compute_loss
        self.sigreg_controller.remove()
        self._removed = True

    def summary(self) -> dict[str, Any]:
        sig_hist = self.sigreg_controller.telemetry_history
        pion_hist: list[dict[str, Any]] = []
        for p_opt in self.pion_optimizers:
            pion_hist.extend(p_opt.telemetry_history)
        return {
            "target_layers": self.sigreg_controller.target_layer_indices,
            "sigreg_weight": self.sigreg_controller.weight,
            "optimizer_steps_logged": int(self._step_counter.get("steps", 0)),
            "sigreg_records": len(sig_hist),
            "sigreg_first": sig_hist[0] if sig_hist else None,
            "sigreg_last": sig_hist[-1] if sig_hist else None,
            "pion_records": len(pion_hist),
            "pion_last": pion_hist[-1] if pion_hist else None,
        }


Wave17BBakeoffHookHandle = BakeoffHookHandle


def install_bakeoff_sigreg_pion_hooks(
    bakeoff_mod: Any,
    *,
    arm_name: str = "sigreg_pion",
    telemetry_dir: str | Path,
    sigreg_weight: float = 0.0,
    sigreg_num_slices: int = 64,
    sigreg_max_tokens: int = 4096,
    sigreg_layer_indices: Sequence[int] | None = None,
    enable_pion: bool = False,
    pion_drop_bottom_frac: float = 0.35,
    pion_min_keep_rank: int = 4,
    pion_taper_frac: float = 0.15,
    pion_floor_gain: float = 0.0,
) -> BakeoffHookHandle:
    """Install RMS-SIGReg + High-Pass PION hooks on ``kernelforge_sdpg_bakeoff`` in-process."""
    if not hasattr(bakeoff_mod, "build_bakeoff_optimizer"):
        raise AttributeError("bakeoff_mod is missing required symbol 'build_bakeoff_optimizer'")
    trainer_cls = getattr(bakeoff_mod, "_KernelForgeSelfDistillTrainer", None)
    if trainer_cls is None or not hasattr(trainer_cls, "compute_loss"):
        raise AttributeError("bakeoff_mod is missing required symbol '_KernelForgeSelfDistillTrainer.compute_loss'")

    tdir = Path(telemetry_dir)
    tdir.mkdir(parents=True, exist_ok=True)

    controller = LiveRMSSIGRegController(
        weight=float(sigreg_weight),
        num_slices=int(sigreg_num_slices),
        max_tokens=int(sigreg_max_tokens),
        layer_indices=sigreg_layer_indices,
        telemetry_jsonl=tdir / "sigreg_telemetry.jsonl",
        telemetry_every_n_steps=1,
    )
    pion_jsonl = tdir / "pion_grad_telemetry.jsonl"
    pion_optimizers: list[PionPreconditionedOptimizer] = []
    step_counter: dict[str, int] = {"steps": 0}

    orig_build_optimizer = bakeoff_mod.build_bakeoff_optimizer
    orig_compute_loss = trainer_cls.compute_loss

    def _on_optimizer_step(_step_hint: int | None = None) -> None:
        step_counter["steps"] += 1
        controller.log_step_telemetry(step=step_counter["steps"], extra={"arm": arm_name})

    @functools.wraps(orig_build_optimizer)
    def _patched_build_bakeoff_optimizer(model: nn.Module, *args: Any, **kwargs: Any) -> Optimizer:
        controller.attach(model)
        opt = orig_build_optimizer(model, *args, **kwargs)
        if enable_pion:
            wrapped = PionPreconditionedOptimizer(
                opt,
                model=model,
                drop_bottom_frac=float(pion_drop_bottom_frac),
                min_keep_rank=int(pion_min_keep_rank),
                taper_frac=float(pion_taper_frac),
                floor_gain=float(pion_floor_gain),
                telemetry_jsonl=pion_jsonl,
                post_step_callback=_on_optimizer_step,
            )
            pion_optimizers.append(wrapped)
            return wrapped

        if hasattr(opt, "register_step_post_hook"):
            opt.register_step_post_hook(lambda _opt, _args, _kwargs: _on_optimizer_step())
        else:
            orig_step = opt.step

            @functools.wraps(orig_step)
            def _telemetry_step(*s_args: Any, **s_kwargs: Any) -> Any:
                out = orig_step(*s_args, **s_kwargs)
                _on_optimizer_step()
                return out

            opt.step = _telemetry_step  # type: ignore[method-assign]
        return opt

    @functools.wraps(orig_compute_loss)
    def _patched_compute_loss(
        self: Any,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        unwrapped = self.accelerator.unwrap_model(model) if hasattr(self, "accelerator") else model
        if controller._model is not unwrapped:
            controller.attach(unwrapped)

        token_ids = inputs.get("input_ids") if isinstance(inputs, Mapping) else None
        is_train_grad = bool(getattr(unwrapped, "training", True) and torch.is_grad_enabled())

        if not is_train_grad:
            return orig_compute_loss(
                self, model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        with controller.capture_policy_step(clear_on_enter=True):
            result = orig_compute_loss(
                self, model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        if return_outputs and isinstance(result, tuple) and len(result) == 2:
            loss, outputs = result
        else:
            loss, outputs = result, None

        sigreg_loss, sigreg_info = controller.pop_sigreg_loss(scale=1.0, token_ids=token_ids)
        if sigreg_loss is not None:
            loss = loss + sigreg_loss.to(device=loss.device, dtype=loss.dtype)

        if hasattr(self, "store_metrics") and callable(self.store_metrics):
            with contextlib.suppress(Exception):
                self.store_metrics(
                    {
                        "sigreg_raw_loss": float(sigreg_info.get("sigreg_raw_loss", 0.0)),
                        "sigreg_weighted_loss": float(sigreg_info.get("sigreg_weighted_loss", 0.0)),
                    },
                    "train",
                    rows=1,
                )

        if return_outputs:
            return loss, outputs
        return loss

    bakeoff_mod.build_bakeoff_optimizer = _patched_build_bakeoff_optimizer
    trainer_cls.compute_loss = _patched_compute_loss

    return BakeoffHookHandle(
        bakeoff_mod=bakeoff_mod,
        orig_build_optimizer=orig_build_optimizer,
        orig_compute_loss=orig_compute_loss,
        sigreg_controller=controller,
        pion_optimizers=pion_optimizers,
        step_counter=step_counter,
    )


install_bakeoff_wave17b_hooks = install_bakeoff_sigreg_pion_hooks


# =============================================================================
# 5. Standalone CLI (Post-RLVR Spectral Audit)
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Post-RLVR adapter spectral & BF16-stick mechanics audit (RMS-SIGReg / PION companion CLI)."
    )
    parser.add_argument(
        "--base-adapter",
        "--base_adapter",
        dest="base_adapter",
        required=True,
        help="Path to the baseline PEFT LoRA adapter directory or safetensors file.",
    )
    parser.add_argument(
        "--trained-adapter",
        "--trained_adapter",
        dest="trained_adapter",
        required=True,
        help="Path to the post-RLVR PEFT LoRA adapter directory or safetensors file.",
    )
    parser.add_argument(
        "--output-json",
        "--output_json",
        dest="output_json",
        default=None,
        help="Optional path to write the spectral & BF16-stick mechanics audit JSON.",
    )
    parser.add_argument(
        "--default-scale",
        type=float,
        default=2.0,
        help="Fallback LoRA alpha/r scale when adapter_config.json is absent (default: 2.0).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = analyze_post_rlvr_adapter_mechanics(
        args.base_adapter,
        args.trained_adapter,
        default_scale=args.default_scale,
    )
    rendered = json.dumps(report, indent=2)
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
