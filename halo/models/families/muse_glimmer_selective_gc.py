"""Step-1-probed per-layer selective activation checkpointing (``THM-G1``) for Muse Glimmer (52 layers).

Probes exact per-layer saved activation bytes during Step 1's backward recompute under full gradient checkpointing
(preserving exact Step-1 peak HBM so ``batch='max'`` probes never OOM), then uncheckpoints the largest trailing suffix
of ``MuseGlimmerTextDecoderLayer`` calls that fits within a conservative HBM safety margin on single-rank CUDA runs.
Automatically falls back to full checkpointing (``k = 0``) whenever headroom is tight.
Default-on via ``HALO_MUSE_GLIMMER_SELECTIVE_GC`` (set ``=0`` to opt out).
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from halo.env import env_flag
from halo.models.gradient_checkpointing import in_backward_pass
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

GIB = 1 << 30
# Minimum free device headroom kept outside PyTorch reserved memory so HBM stays OOM-safe across GPU sizes.
# Calibrated from H200 Wave-1 telemetry (105.6 / 139.8 GiB reserved under expandable_segments:True, frag=1.009).
MIN_SAFETY_MARGIN_BYTES = 6 * GIB
SAFETY_MARGIN_FRACTION = 0.055
MIN_FRAG_RATIO = 1.04
MIN_FRAG_RATIO_EXPANDABLE = 1.015
MAX_FRAG_RATIO = 1.25
MAX_FRAG_RATIO_EXPANDABLE = 1.10
# Uncheckpointed layers already count their saved tensors in suffix_saved and free them as backward runs;
# only transient backward buffers (~0.25x saved) plus fixed cuBLAS/Triton scratch coexist at peak.
BWD_WORKSPACE_SAVED_FRACTION = 0.25
BWD_WORKSPACE_OVERHEAD_BYTES = GIB // 2
# Runtime self-healing backoff: if observed peak reserved crosses 96% of effective HBM, re-checkpoint one more layer.
HIGH_WATER_RESERVED_FRACTION = 0.96

_CONTROLLER_ATTR = "_halo_muse_glimmer_selective_gc_controller"
_local = threading.local()


def _expandable_segments_enabled() -> bool:
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "") or os.environ.get("PYTORCH_ALLOC_CONF", "")
    return "expandable_segments:true" in conf.lower().replace(" ", "")


def muse_glimmer_selective_gc_enabled() -> bool:
    """Return whether HBM-aware selective activation checkpointing for Muse Glimmer is enabled."""
    return env_flag("HALO_MUSE_GLIMMER_SELECTIVE_GC", True)


@dataclass(frozen=True)
class MemorySnapshotReader:
    """Injectable CUDA memory reader so the controller and suffix planner are 100% unit-testable on CPU."""

    allocated: Callable[[torch.device], int]
    max_allocated: Callable[[torch.device], int]
    reserved: Callable[[torch.device], int]
    max_reserved: Callable[[torch.device], int]
    reset_peak: Callable[[torch.device], None]
    mem_get_info: Callable[[torch.device], tuple[int, int]]
    memory_fraction: Callable[[torch.device], float]


def _cuda_memory_fraction(device: torch.device) -> float:
    getter = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if getter is None:
        return 1.0
    try:
        frac = float(getter(device))
        return frac if 0.0 < frac <= 1.0 else 1.0
    except Exception:
        return 1.0


CUDA_MEMORY_READER = MemorySnapshotReader(
    allocated=torch.cuda.memory_allocated,
    max_allocated=torch.cuda.max_memory_allocated,
    reserved=torch.cuda.memory_reserved,
    max_reserved=torch.cuda.max_memory_reserved,
    reset_peak=torch.cuda.reset_peak_memory_stats,
    mem_get_info=torch.cuda.mem_get_info,
    memory_fraction=_cuda_memory_fraction,
)


@dataclass(frozen=True)
class SelectiveGCPlan:
    """Resolved per-layer selective checkpointing policy: layers ``>= skip_start`` skip activation checkpointing."""

    skip_start: int
    num_calls: int
    uncheckpointed_calls: int
    predicted_peak_bytes: int
    alloc_budget_bytes: int
    step1_peak_bytes: int
    total_device_bytes: int


def select_uncheckpointed_suffix(
    call_saved_bytes: Sequence[int],
    *,
    forward_head_peak: int,
    step1_peak: int,
    step1_reserved: int,
    total_bytes: int,
    free_bytes: int,
    current_reserved: int,
    opt_state_reserve: int = 0,
    memory_fraction: float = 1.0,
    expandable_segments: bool | None = None,
) -> SelectiveGCPlan:
    """Choose the largest suffix ``[N - K, N)`` of decoder layers to run uncheckpointed within the safe HBM budget.

    Because backward walks layers in reverse (``N - 1`` down to ``0``), uncheckpointing a suffix frees all ``K``
    uncheckpointed activation sets *before* the first checkpointed layer (``N - K - 1``) recomputes. Therefore:

    - Forward + head + first uncheckpointed backward peak:
      ``eff_head_peak + sum(saved[N - K : N]) + bwd_workspace``.
    - Checkpointed recompute peak (when ``K < N``): ``eff_step1_peak`` (same as Step 1).
    """
    num_calls = len(call_saved_bytes)
    eff_head_peak = max(0, forward_head_peak) + max(0, opt_state_reserve)
    eff_step1_peak = max(step1_peak + max(0, opt_state_reserve), eff_head_peak)
    if num_calls == 0 or total_bytes <= 0:
        return SelectiveGCPlan(
            skip_start=num_calls,
            num_calls=num_calls,
            uncheckpointed_calls=0,
            predicted_peak_bytes=eff_step1_peak,
            alloc_budget_bytes=0,
            step1_peak_bytes=eff_step1_peak,
            total_device_bytes=total_bytes,
        )

    effective_total = int(total_bytes * memory_fraction) if 0.0 < memory_fraction < 1.0 else total_bytes
    non_torch_bytes = max(0, (total_bytes - free_bytes) - current_reserved)
    safety_margin = max(MIN_SAFETY_MARGIN_BYTES, int(effective_total * SAFETY_MARGIN_FRACTION))
    usable_reserved = min(effective_total - safety_margin, total_bytes - non_torch_bytes - safety_margin)
    if usable_reserved <= 0:
        return SelectiveGCPlan(
            skip_start=num_calls,
            num_calls=num_calls,
            uncheckpointed_calls=0,
            predicted_peak_bytes=eff_step1_peak,
            alloc_budget_bytes=0,
            step1_peak_bytes=eff_step1_peak,
            total_device_bytes=effective_total,
        )

    use_expandable = _expandable_segments_enabled() if expandable_segments is None else bool(expandable_segments)
    min_frag = MIN_FRAG_RATIO_EXPANDABLE if use_expandable else MIN_FRAG_RATIO
    max_frag = MAX_FRAG_RATIO_EXPANDABLE if use_expandable else MAX_FRAG_RATIO
    raw_frag = step1_reserved / max(step1_peak, 1)
    frag_ratio = min(max_frag, max(min_frag, raw_frag))
    alloc_budget = int(usable_reserved / frag_ratio)

    best_k = 0
    best_pred = eff_step1_peak
    if eff_step1_peak <= alloc_budget:
        suffix_saved = 0
        top_saved = max(0, call_saved_bytes[-1])
        bwd_workspace = int(top_saved * BWD_WORKSPACE_SAVED_FRACTION) + BWD_WORKSPACE_OVERHEAD_BYTES
        for k in range(1, num_calls + 1):
            suffix_saved += max(0, call_saved_bytes[num_calls - k])
            fwd_bwd_peak = eff_head_peak + suffix_saved + bwd_workspace
            predicted = fwd_bwd_peak if k == num_calls else max(eff_step1_peak, fwd_bwd_peak)
            if predicted <= alloc_budget:
                best_k = k
                best_pred = predicted
            else:
                break

    return SelectiveGCPlan(
        skip_start=num_calls - best_k,
        num_calls=num_calls,
        uncheckpointed_calls=best_k,
        predicted_peak_bytes=best_pred,
        alloc_budget_bytes=alloc_budget,
        step1_peak_bytes=eff_step1_peak,
        total_device_bytes=effective_total,
    )


def _active_controller() -> MuseGlimmerSelectiveGCController | None:
    stack: list[MuseGlimmerSelectiveGCController] | None = getattr(_local, "stack", None)
    return stack[-1] if stack else None


def _is_multi_rank_world() -> bool:
    return get_global_world_size() > 1


def _is_fsdp_wrapped(module: torch.nn.Module) -> bool:
    return hasattr(module, "_fsdp_state") or type(module).__name__.startswith("FSDP")


def _wrap_checkpoint_func(inner: Callable) -> Callable:
    """Thin pass-through wrapper around a layer's ``_gradient_checkpointing_func`` that consults the active
    :class:`MuseGlimmerSelectiveGCController` on single-rank training forwards."""
    if getattr(inner, "_muse_glimmer_selective_gc", False):
        return inner

    @functools.wraps(inner)
    def selective_checkpoint(function: Callable, *args, **kwargs):
        ctrl = _active_controller()
        if ctrl is None:
            return inner(function, *args, **kwargs)
        call_idx = ctrl.next_call_index()
        if ctrl.should_skip_checkpoint(call_idx):
            return function(*args, **kwargs)
        if ctrl.is_probing:
            return ctrl.run_probed(inner, call_idx, function, *args, **kwargs)
        return inner(function, *args, **kwargs)

    selective_checkpoint._muse_glimmer_selective_gc = True
    if getattr(inner, "_ep_scoped", False):
        selective_checkpoint._ep_scoped = True
    return selective_checkpoint


class MuseGlimmerSelectiveGCController:
    """Per-model state machine: probes Step 1 under full checkpointing, resolves the suffix plan before Step 2."""

    def __init__(self, reader: MemorySnapshotReader = CUDA_MEMORY_READER) -> None:
        self._reader = reader
        self.is_probing = False
        self._plan: SelectiveGCPlan | None = None
        self._probed_tokens = 0
        self._call_index = 0
        self._probe_device: torch.device | None = None
        self._probe_tokens = 0
        self._probe_expected_calls = 0
        self._probe_start_alloc = 0
        self._probe_head_phase_peak = 0
        self._probe_max_alloc = 0
        self._probe_max_reserved = 0
        self._probe_saved: dict[int, int] = {}
        self._trainable_bytes = 0

    @property
    def plan(self) -> SelectiveGCPlan | None:
        return self._plan

    def next_call_index(self) -> int:
        idx = self._call_index
        self._call_index += 1
        return idx

    def should_skip_checkpoint(self, call_idx: int) -> bool:
        return self._plan is not None and not self.is_probing and call_idx >= self._plan.skip_start

    def begin_forward(
        self,
        model: torch.nn.Module,
        *,
        tokens: int,
        expected_calls: int,
        device: torch.device,
    ) -> None:
        """Prepare the controller for one training forward pass of ``model``."""
        for layer in model.layers[:expected_calls]:
            inner = getattr(layer, "_gradient_checkpointing_func", None)
            if inner is not None and not getattr(inner, "_muse_glimmer_selective_gc", False):
                layer._gradient_checkpointing_func = _wrap_checkpoint_func(inner)

        self._call_index = 0

        # If a new micro-batch is larger than the probed shape, re-probe safely under full checkpointing.
        if self._plan is not None and tokens > self._probed_tokens:
            self._plan = None
            self._probed_tokens = 0

        # Self-healing backoff guard: if previous step's reserved HBM crossed 96% of device capacity,
        # re-checkpoint one additional layer before the next forward pass.
        if self._plan is not None and self._plan.uncheckpointed_calls > 0 and self._plan.total_device_bytes > 0:
            peak_res = self._reader.max_reserved(device)
            if peak_res > int(self._plan.total_device_bytes * HIGH_WATER_RESERVED_FRACTION):
                new_k = self._plan.uncheckpointed_calls - 1
                self._plan = SelectiveGCPlan(
                    skip_start=self._plan.num_calls - new_k,
                    num_calls=self._plan.num_calls,
                    uncheckpointed_calls=new_k,
                    predicted_peak_bytes=self._plan.predicted_peak_bytes,
                    alloc_budget_bytes=self._plan.alloc_budget_bytes,
                    step1_peak_bytes=self._plan.step1_peak_bytes,
                    total_device_bytes=self._plan.total_device_bytes,
                )
                self._reader.reset_peak(device)
                logger.info(
                    "MuseGlimmer selective checkpointing (THM-G1): high-water backoff to %d/%d uncheckpointed layers "
                    "(peak_reserved=%.2f GiB > 96%% of %.2f GiB).",
                    new_k,
                    self._plan.num_calls,
                    peak_res / GIB,
                    self._plan.total_device_bytes / GIB,
                )

        # Finalize Step 1's probe right before Step 2 begins (after Step 1 backward + optimizer step completed).
        if self.is_probing:
            if (
                tokens <= self._probe_tokens
                and len(self._probe_saved) == self._probe_expected_calls
                and self._probe_device == device
            ):
                self._finalize_probe(device)
            else:
                self._start_probe(model, tokens=tokens, expected_calls=expected_calls, device=device)
            return

        if self._plan is None:
            self._start_probe(model, tokens=tokens, expected_calls=expected_calls, device=device)

    def _start_probe(
        self,
        model: torch.nn.Module,
        *,
        tokens: int,
        expected_calls: int,
        device: torch.device,
    ) -> None:
        self.is_probing = True
        self._plan = None
        self._probe_device = device
        self._probe_tokens = tokens
        self._probe_expected_calls = expected_calls
        self._probe_saved.clear()
        self._probe_head_phase_peak = 0
        self._probe_max_alloc = 0
        self._probe_max_reserved = 0
        self._probe_start_alloc = self._reader.allocated(device)
        self._trainable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
        self._reader.reset_peak(device)

    def _sample_probe_peaks(self, device: torch.device) -> None:
        self._probe_max_alloc = max(self._probe_max_alloc, self._reader.max_allocated(device))
        self._probe_max_reserved = max(self._probe_max_reserved, self._reader.max_reserved(device))

    def _finalize_probe(self, device: torch.device) -> None:
        step2_start_alloc = self._reader.allocated(device)
        opt_state_growth = max(0, step2_start_alloc - self._probe_start_alloc)
        # If grad accumulation delayed optimizer.step(), reserve conservative 4x trainable bytes for AdamW moments.
        opt_reserve = opt_state_growth if opt_state_growth > 0 else 4 * self._trainable_bytes
        step1_peak = max(self._probe_max_alloc, self._reader.max_allocated(device))
        step1_reserved = max(self._probe_max_reserved, self._reader.max_reserved(device))
        current_reserved = self._reader.reserved(device)
        free_bytes, total_bytes = self._reader.mem_get_info(device)
        mem_frac = self._reader.memory_fraction(device)
        head_peak = self._probe_head_phase_peak if self._probe_head_phase_peak > 0 else step1_peak
        ordered_saved = [self._probe_saved[i] for i in range(self._probe_expected_calls)]

        plan = select_uncheckpointed_suffix(
            ordered_saved,
            forward_head_peak=head_peak,
            step1_peak=step1_peak,
            step1_reserved=step1_reserved,
            total_bytes=total_bytes,
            free_bytes=free_bytes,
            current_reserved=current_reserved,
            opt_state_reserve=opt_reserve,
            memory_fraction=mem_frac,
        )
        self._plan = plan
        self._probed_tokens = self._probe_tokens
        self.is_probing = False
        self._probe_saved.clear()
        logger.info(
            "MuseGlimmer selective checkpointing (THM-G1): skipping recompute on last %d/%d layers "
            "(tokens=%d, predicted_peak=%.2f GiB <= budget=%.2f GiB, step1_peak=%.2f GiB, device=%.2f GiB).",
            plan.uncheckpointed_calls,
            plan.num_calls,
            self._probed_tokens,
            plan.predicted_peak_bytes / GIB,
            plan.alloc_budget_bytes / GIB,
            plan.step1_peak_bytes / GIB,
            plan.total_device_bytes / GIB,
        )

    def run_probed(self, inner: Callable, call_idx: int, function: Callable, *args, **kwargs):
        device = self._probe_device
        assert device is not None
        reader = self._reader

        def measured(*call_args, **call_kwargs):
            if not in_backward_pass():
                output = function(*call_args, **call_kwargs)
                self._sample_probe_peaks(device)
                return output
            self._sample_probe_peaks(device)
            if self._probe_head_phase_peak == 0:
                self._probe_head_phase_peak = self._probe_max_alloc
            before = reader.allocated(device)
            try:
                return function(*call_args, **call_kwargs)
            finally:
                # Under use_reentrant=False (early_stop=True), PyTorch raises _StopRecomputationError
                # right after repacking the last saved tensor, so record saved bytes in finally.
                after = reader.allocated(device)
                self._sample_probe_peaks(device)
                self._probe_saved[call_idx] = max(0, after - before)

        return inner(measured, *args, **kwargs)


def _extract_forward_inputs(
    args: tuple, kwargs: dict
) -> tuple[torch.Tensor | None, torch.Tensor | None, object, object]:
    """Read ``(input_ids, inputs_embeds, cache, use_cache)`` from positional or keyword forward arguments."""
    input_ids = args[0] if len(args) > 0 else kwargs.get("input_ids")
    cache = args[3] if len(args) > 3 else kwargs.get("cache", kwargs.get("past_key_values"))
    inputs_embeds = args[4] if len(args) > 4 else kwargs.get("inputs_embeds")
    use_cache = args[5] if len(args) > 5 else kwargs.get("use_cache")
    return input_ids, inputs_embeds, cache, use_cache


def _can_activate_selective_gc(
    model: torch.nn.Module,
    input_tensor: torch.Tensor | None,
    cache: object,
    use_cache: object,
    *,
    allow_cpu_reader: bool = False,
) -> bool:
    if not muse_glimmer_selective_gc_enabled():
        return False
    if not model.training or not torch.is_grad_enabled():
        return False
    if cache is not None or use_cache is True:
        return False
    if input_tensor is None or input_tensor.numel() == 0:
        return False
    if not allow_cpu_reader and input_tensor.device.type != "cuda":
        return False
    if _is_multi_rank_world() or _is_fsdp_wrapped(model):
        return False
    layers = getattr(model, "layers", None)
    if not layers:
        return False
    num_layers = min(len(layers), int(getattr(model.config, "num_hidden_layers", len(layers))))
    if num_layers <= 0:
        return False
    return all(
        getattr(layer, "gradient_checkpointing", False)
        and getattr(layer, "_gradient_checkpointing_func", None) is not None
        and not _is_fsdp_wrapped(layer)
        for layer in layers[:num_layers]
    )


def selective_gc_text_model_forward(upstream: Callable) -> Callable:
    """Wrap ``MuseGlimmerTextModel.forward`` with Step-1-probed per-layer selective activation checkpointing."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        input_ids, inputs_embeds, cache, use_cache = _extract_forward_inputs(args, kwargs)
        primary = inputs_embeds if inputs_embeds is not None else input_ids
        ctrl: MuseGlimmerSelectiveGCController | None = getattr(self, _CONTROLLER_ATTR, None)
        allow_cpu = ctrl is not None and ctrl._reader is not CUDA_MEMORY_READER
        if not _can_activate_selective_gc(self, primary, cache, use_cache, allow_cpu_reader=allow_cpu):
            return upstream(self, *args, **kwargs)
        assert primary is not None
        tokens = int(primary.shape[0] * primary.shape[1]) if primary.dim() >= 2 else int(primary.numel())
        expected_calls = min(len(self.layers), int(getattr(self.config, "num_hidden_layers", len(self.layers))))
        if expected_calls <= 0:
            return upstream(self, *args, **kwargs)
        if ctrl is None:
            ctrl = MuseGlimmerSelectiveGCController()
            setattr(self, _CONTROLLER_ATTR, ctrl)
        ctrl.begin_forward(self, tokens=tokens, expected_calls=expected_calls, device=primary.device)
        stack: list[MuseGlimmerSelectiveGCController] | None = getattr(_local, "stack", None)
        if stack is None:
            stack = _local.stack = []
        stack.append(ctrl)
        try:
            return upstream(self, *args, **kwargs)
        finally:
            stack.pop()

    return forward
