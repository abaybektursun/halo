"""Unrolled rematerialization planner and pass-aware selective gradient checkpointing for looped decoders
(Inkling-2-Mini). Computes Pareto-optimal per-(layer, pass) schedules via exact dynamic programming and hooks
``GradientCheckpointingLayer._gradient_checkpointing_func`` per call pass index."""

from __future__ import annotations

import functools
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch.nn as nn

from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing, in_backward_pass
from halo.models.introspection.config_access import text_config
from halo.models.introspection.loops import layer_passes
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, layer_module_index
from halo.models.introspection.unwrapping import base_transformers_model

DEFAULT_LOOP_BUDGET_FRACTION = 0.85
MESSAGE_PASS_RECOMPUTE_FACTOR = 1.12
_DEFAULT_PARETO_CAP = 2048

_cursor_local = threading.local()


def _pass_cursors() -> dict[int, dict[int, int]]:
    cursors = getattr(_cursor_local, "by_backbone", None)
    if cursors is None:
        cursors = _cursor_local.by_backbone = {}
    return cursors


@dataclass(frozen=True)
class UnrolledLoopStage:
    """One topological execution stage ``(layer_index, pass_index)`` of a (possibly looped) decoder stack."""

    stage_index: int
    layer_index: int
    pass_index: int
    in_loop: bool
    activation_bytes: int
    input_bytes: int
    recompute_cost_ms: float

    @property
    def extra_saved_bytes(self) -> int:
        return max(0, self.activation_bytes - self.input_bytes)


@dataclass(frozen=True)
class LoopRematSchedule:
    """Exact per-stage and per-``(layer_index, pass_index)`` checkpointing decision."""

    num_stages: int
    num_checkpointed: int
    num_uncheckpointed: int
    checkpoint_mask_by_stage: tuple[bool, ...]
    layer_pass_map: dict[tuple[int, int], bool]
    predicted_peak_bytes: int
    total_recompute_cost_ms: float
    saved_recompute_ms: float

    def should_checkpoint(self, layer_index: int, pass_index: int = 0) -> bool:
        return self.layer_pass_map.get((layer_index, pass_index), True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_stages": self.num_stages,
            "num_checkpointed": self.num_checkpointed,
            "num_uncheckpointed": self.num_uncheckpointed,
            "checkpoint_mask_by_stage": list(self.checkpoint_mask_by_stage),
            "layer_pass_schedule": [
                {"layer": layer, "pass": pass_idx, "checkpoint": ckpt}
                for (layer, pass_idx), ckpt in sorted(
                    self.layer_pass_map.items(), key=lambda item: (item[0][1], item[0][0])
                )
            ],
            "predicted_peak_bytes": self.predicted_peak_bytes,
            "total_recompute_cost_ms": self.total_recompute_cost_ms,
            "saved_recompute_ms": self.saved_recompute_ms,
        }


def estimate_stage_memory_bytes(
    config,
    *,
    seq_len: int = 2048,
    batch_size: int = 1,
    dtype_bytes: int = 2,
) -> tuple[int, int]:
    """Analytical per-stage ``(activation_bytes, input_bytes)`` from text config geometry when no GPU probe ran yet."""
    text = text_config(config)
    hidden = int(getattr(text, "hidden_size", 2048) or 2048)
    tokens = max(1, int(batch_size) * int(seq_len))
    input_bytes = tokens * hidden * dtype_bytes
    num_heads = int(getattr(text, "num_attention_heads", 16) or 16)
    head_dim = int(getattr(text, "head_dim", max(64, hidden // max(num_heads, 1))) or 64)
    intermediate = int(
        getattr(text, "moe_intermediate_size", None) or getattr(text, "intermediate_size", None) or 2 * hidden
    )
    top_k = int(getattr(text, "num_experts_per_tok", 1) or 1)
    # Approximate live activations across QKV, rotary/relative bias, softmax/conv intermediates, and routed MLP.
    attn_acts = tokens * (3 * num_heads * head_dim + 4 * hidden) * dtype_bytes
    mlp_acts = tokens * min(top_k, 8) * intermediate * dtype_bytes
    activation_bytes = max(input_bytes * 2, attn_acts + mlp_acts)
    return activation_bytes, input_bytes


def _per_layer_sequence(value: int | float | Sequence[int] | Sequence[float], depth: int, name: str) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        seq = list(value)
        if len(seq) != depth:
            raise ValueError(f"{name} has length {len(seq)}, expected num_hidden_layers={depth}.")
        return seq
    return [value] * depth


def unroll_loop_stages(
    config,
    *,
    layer_activation_bytes: int | Sequence[int] | None = None,
    layer_input_bytes: int | Sequence[int] | None = None,
    layer_recompute_ms: float | Sequence[float] = 1.0,
    seq_len: int = 2048,
    batch_size: int = 1,
    dtype_bytes: int = 2,
) -> list[UnrolledLoopStage]:
    """Unroll ``config`` into topological forward execution stages, preserving ``pre -> loop passes -> post`` order."""
    passes_per_layer = layer_passes(config)
    depth = len(passes_per_layer)
    if depth == 0:
        return []

    est_act, est_in = estimate_stage_memory_bytes(
        config, seq_len=seq_len, batch_size=batch_size, dtype_bytes=dtype_bytes
    )
    act_by_layer = _per_layer_sequence(
        est_act if layer_activation_bytes is None else layer_activation_bytes, depth, "layer_activation_bytes"
    )
    in_by_layer = _per_layer_sequence(
        est_in if layer_input_bytes is None else layer_input_bytes, depth, "layer_input_bytes"
    )
    cost_by_layer = _per_layer_sequence(layer_recompute_ms, depth, "layer_recompute_ms")

    text = text_config(config)
    loop_passes = int(getattr(text, "loop_num_passes", None) or 1)
    loop_start = getattr(text, "loop_layer_index_start", None)
    loop_end = getattr(text, "loop_layer_index_end", None)
    has_loop = (
        loop_passes > 1 and loop_start is not None and loop_end is not None and 0 <= loop_start < loop_end <= depth
    )

    stages: list[UnrolledLoopStage] = []

    def _append(layer_idx: int, pass_idx: int, in_loop: bool) -> None:
        base_cost = float(cost_by_layer[layer_idx])
        stage_cost = base_cost * MESSAGE_PASS_RECOMPUTE_FACTOR if (in_loop and pass_idx > 0) else base_cost
        stages.append(
            UnrolledLoopStage(
                stage_index=len(stages),
                layer_index=layer_idx,
                pass_index=pass_idx,
                in_loop=in_loop,
                activation_bytes=int(act_by_layer[layer_idx]),
                input_bytes=int(in_by_layer[layer_idx]),
                recompute_cost_ms=stage_cost,
            )
        )

    if not has_loop:
        for layer_idx in range(depth):
            _append(layer_idx, 0, False)
        return stages

    for layer_idx in range(0, loop_start):
        _append(layer_idx, 0, False)
    for pass_idx in range(loop_passes):
        for layer_idx in range(loop_start, loop_end):
            _append(layer_idx, pass_idx, True)
    for layer_idx in range(loop_end, depth):
        _append(layer_idx, 0, False)
    return stages


def evaluate_schedule(
    stages: Sequence[UnrolledLoopStage],
    mask: Sequence[bool],
    *,
    base_checkpointed_bytes: int = 0,
    head_phase_overhead_bytes: int = 0,
) -> LoopRematSchedule:
    """Compute timeline peak memory and recompute cost of an explicit boolean checkpoint mask."""
    if len(mask) != len(stages):
        raise ValueError(f"mask length {len(mask)} != stages length {len(stages)}.")
    base_inputs = sum(stage.input_bytes for stage in stages)
    base = int(base_checkpointed_bytes) + base_inputs

    live_extra = 0
    stage_peak = base
    total_recompute = 0.0
    saved_recompute = 0.0
    layer_pass_map: dict[tuple[int, int], bool] = {}

    for stage, ckpt in zip(stages, mask, strict=True):
        layer_pass_map[(stage.layer_index, stage.pass_index)] = bool(ckpt)
        # During forward/backward at stage i, transient stage activations are live on top of earlier saved states.
        stage_peak = max(stage_peak, base + live_extra + stage.extra_saved_bytes)
        if ckpt:
            total_recompute += stage.recompute_cost_ms
        else:
            live_extra += stage.extra_saved_bytes
            saved_recompute += stage.recompute_cost_ms

    head_peak = base + int(head_phase_overhead_bytes) + live_extra
    predicted_peak = max(stage_peak, head_peak)
    num_ckpt = sum(1 for ckpt in mask if ckpt)
    return LoopRematSchedule(
        num_stages=len(stages),
        num_checkpointed=num_ckpt,
        num_uncheckpointed=len(stages) - num_ckpt,
        checkpoint_mask_by_stage=tuple(bool(ckpt) for ckpt in mask),
        layer_pass_map=layer_pass_map,
        predicted_peak_bytes=int(predicted_peak),
        total_recompute_cost_ms=total_recompute,
        saved_recompute_ms=saved_recompute,
    )


def build_uniform_loop_schedule(
    stages: Sequence[UnrolledLoopStage],
    every_n_layers: int,
    *,
    base_checkpointed_bytes: int = 0,
    head_phase_overhead_bytes: int = 0,
) -> LoopRematSchedule:
    """Module-level Halo/HF ``every_n_layers`` schedule projected onto unrolled stages."""
    if every_n_layers == 0:
        mask = [False] * len(stages)
    else:
        mask = [stage.layer_index % every_n_layers == 0 for stage in stages]
    return evaluate_schedule(
        stages,
        mask,
        base_checkpointed_bytes=base_checkpointed_bytes,
        head_phase_overhead_bytes=head_phase_overhead_bytes,
    )


def _prune_pareto(
    candidates: list[tuple[int, float, int, bool]],
    max_states: int,
    bucket_bytes: int,
) -> tuple[list[tuple[int, float]], list[tuple[int, bool]]]:
    candidates.sort(key=lambda item: (item[0], item[1]))
    kept_front: list[tuple[int, float]] = []
    kept_trace: list[tuple[int, bool]] = []
    best_cost = math.inf
    for mem, cost, parent, ckpt in candidates:
        if cost < best_cost - 1e-12:
            kept_front.append((mem, cost))
            kept_trace.append((parent, ckpt))
            best_cost = cost

    if len(kept_front) <= max_states:
        return kept_front, kept_trace

    step = max(bucket_bytes, (kept_front[-1][0] - kept_front[0][0]) // max(1, max_states - 1))
    quantized_front: list[tuple[int, float]] = []
    quantized_trace: list[tuple[int, bool]] = []
    seen_bucket: int | None = None
    for idx, (mem, cost) in enumerate(kept_front):
        # Upper-bound memory to keep guaranteed budget feasibility after bucketing.
        bucket = -(-mem // step)
        upper_mem = bucket * step
        if seen_bucket == bucket and quantized_front:
            if cost < quantized_front[-1][1]:
                quantized_front[-1] = (upper_mem, cost)
                quantized_trace[-1] = kept_trace[idx]
        else:
            quantized_front.append((upper_mem, cost))
            quantized_trace.append(kept_trace[idx])
            seen_bucket = bucket
    return quantized_front, quantized_trace


def solve_unrolled_remat_dp(
    stages: Sequence[UnrolledLoopStage],
    memory_budget_bytes: int,
    *,
    base_checkpointed_bytes: int = 0,
    head_phase_overhead_bytes: int = 0,
    max_pareto_states: int = _DEFAULT_PARETO_CAP,
) -> LoopRematSchedule:
    """Exact 0-1 Pareto DP minimizing recompute cost over unrolled ``(layer, pass)`` stages under a memory budget."""
    n = len(stages)
    if n == 0:
        return evaluate_schedule(stages, (), base_checkpointed_bytes=base_checkpointed_bytes)

    base_inputs = sum(stage.input_bytes for stage in stages)
    base = int(base_checkpointed_bytes) + base_inputs
    stage_budget = int(memory_budget_bytes) - base
    final_budget = stage_budget - int(head_phase_overhead_bytes)

    if final_budget < 0 or stage_budget < max((s.extra_saved_bytes for s in stages), default=0):
        # Budget is below full checkpointing: fall back safely to full checkpointing.
        return evaluate_schedule(
            stages,
            [True] * n,
            base_checkpointed_bytes=base_checkpointed_bytes,
            head_phase_overhead_bytes=head_phase_overhead_bytes,
        )

    front: list[tuple[int, float]] = [(0, 0.0)]
    history: list[list[tuple[int, bool]]] = []
    bucket_bytes = max(1, final_budget // max(1, max_pareto_states))

    for stage in stages:
        delta = stage.extra_saved_bytes
        cost = stage.recompute_cost_ms
        candidates: list[tuple[int, float, int, bool]] = []
        for parent_idx, (live_mem, cum_cost) in enumerate(front):
            # Forward / backward peak when traversing stage requires live_mem + delta <= stage_budget.
            if live_mem + delta > stage_budget:
                continue
            # Option 1: checkpoint stage (keeps live_mem unchanged, pays recompute cost).
            candidates.append((live_mem, cum_cost + cost, parent_idx, True))
            # Option 2: retain activations (increases live_mem by delta, pays 0 recompute).
            next_mem = live_mem + delta
            if next_mem <= final_budget:
                candidates.append((next_mem, cum_cost, parent_idx, False))

        if not candidates:
            return evaluate_schedule(
                stages,
                [True] * n,
                base_checkpointed_bytes=base_checkpointed_bytes,
                head_phase_overhead_bytes=head_phase_overhead_bytes,
            )

        front, trace = _prune_pareto(candidates, max_pareto_states, bucket_bytes)
        history.append(trace)

    best_idx = min(range(len(front)), key=lambda idx: (front[idx][1], front[idx][0]))
    mask = [True] * n
    cursor = best_idx
    for stage_idx in range(n - 1, -1, -1):
        parent_idx, ckpt = history[stage_idx][cursor]
        mask[stage_idx] = ckpt
        cursor = parent_idx

    return evaluate_schedule(
        stages,
        mask,
        base_checkpointed_bytes=base_checkpointed_bytes,
        head_phase_overhead_bytes=head_phase_overhead_bytes,
    )


class LoopSelectiveCheckpointingHandle:
    """Restores original per-layer checkpoint functions and backbone pass hooks when removed."""

    def __init__(
        self,
        schedule: LoopRematSchedule,
        saved_funcs: dict[nn.Module, Any],
        hook_handles: list[Any],
    ):
        self.schedule = schedule
        self._saved_funcs = saved_funcs
        self._hook_handles = hook_handles

    @property
    def installed_layers(self) -> int:
        return len(self._saved_funcs)

    def remove(self) -> None:
        for layer, func in self._saved_funcs.items():
            layer._gradient_checkpointing_func = func
        for handle in self._hook_handles:
            handle.remove()
        self._saved_funcs.clear()
        self._hook_handles.clear()


def _wrap_pass_aware_checkpoint(
    inner: Any,
    layer_index: int,
    backbone_id: int,
    schedule: LoopRematSchedule,
) -> Any:
    if getattr(inner, "_halo_loop_selective", False):
        inner = inner._halo_loop_inner

    @functools.wraps(inner)
    def selective(function, *args, **kwargs):
        if in_backward_pass():
            return inner(function, *args, **kwargs)
        cursors = _pass_cursors().setdefault(backbone_id, {})
        pass_index = cursors.get(layer_index, 0)
        cursors[layer_index] = pass_index + 1
        if schedule.should_checkpoint(layer_index, pass_index):
            return inner(function, *args, **kwargs)
        return function(*args, **kwargs)

    selective._halo_loop_selective = True
    selective._halo_loop_inner = inner
    if hasattr(inner, "_ep_scoped"):
        selective._ep_scoped = inner._ep_scoped
    return selective


def install_loop_selective_checkpointing(
    model: nn.Module,
    schedule: LoopRematSchedule,
) -> LoopSelectiveCheckpointingHandle:
    """Install per-``(layer_index, pass_index)`` checkpoint gating onto text decoder layers with GC enabled."""
    root = base_transformers_model(model)
    backbone = backbone_with_layers(root)
    if backbone is None:
        raise RuntimeError(f"{type(model).__name__} exposes no decoder backbone for selective checkpointing.")
    layers = decoder_layers(backbone)
    if not layers:
        raise RuntimeError(f"{type(model).__name__} exposes no decoder layers for selective checkpointing.")

    backbone_id = id(backbone)

    def _reset_pass_cursors(*_args, **_kwargs) -> None:
        _pass_cursors()[backbone_id] = {}

    hook_handles = [backbone.register_forward_pre_hook(_reset_pass_cursors)]
    saved_funcs: dict[nn.Module, Any] = {}

    for pos, layer in enumerate(layers):
        inner = getattr(layer, "_gradient_checkpointing_func", None)
        if inner is None:
            continue
        layer_idx = layer_module_index(layer, pos)
        raw_inner = inner._halo_loop_inner if getattr(inner, "_halo_loop_selective", False) else inner
        saved_funcs[layer] = raw_inner
        layer._gradient_checkpointing_func = _wrap_pass_aware_checkpoint(raw_inner, layer_idx, backbone_id, schedule)

    if not saved_funcs:
        for handle in hook_handles:
            handle.remove()
        raise RuntimeError(
            f"{type(model).__name__} has no layer._gradient_checkpointing_func; call gradient_checkpointing_enable() first."
        )

    return LoopSelectiveCheckpointingHandle(schedule=schedule, saved_funcs=saved_funcs, hook_handles=hook_handles)


def enable_loop_selective_checkpointing(
    model: nn.Module,
    memory_budget_bytes: int | None = None,
    *,
    base_checkpointed_bytes: int = 0,
    head_phase_overhead_bytes: int = 0,
    gradient_checkpointing_kwargs: dict | None = None,
    stages: Sequence[UnrolledLoopStage] | None = None,
    schedule: LoopRematSchedule | None = None,
    scoped: bool = True,
    seq_len: int = 2048,
    batch_size: int = 1,
    dtype_bytes: int = 2,
) -> LoopSelectiveCheckpointingHandle:
    """Enable (optionally scoped) gradient checkpointing and install an unrolled loop-selective schedule."""
    gc_kwargs = dict(gradient_checkpointing_kwargs or {})
    if scoped:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs=gc_kwargs)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs or None)

    if schedule is None:
        config = getattr(base_transformers_model(model), "config", None) or getattr(model, "config", None)
        unrolled = (
            list(stages)
            if stages is not None
            else unroll_loop_stages(config, seq_len=seq_len, batch_size=batch_size, dtype_bytes=dtype_bytes)
        )
        if memory_budget_bytes is None:
            # Default: keep uncheckpointed up to 1 - budget_fraction savings when explicit bytes weren't passed.
            total_extra = sum(stage.extra_saved_bytes for stage in unrolled)
            budget = sum(s.input_bytes for s in unrolled) + int(total_extra * (1.0 - DEFAULT_LOOP_BUDGET_FRACTION))
        else:
            budget = int(memory_budget_bytes)
        schedule = solve_unrolled_remat_dp(
            unrolled,
            budget,
            base_checkpointed_bytes=base_checkpointed_bytes,
            head_phase_overhead_bytes=head_phase_overhead_bytes,
        )
    return install_loop_selective_checkpointing(model, schedule)
