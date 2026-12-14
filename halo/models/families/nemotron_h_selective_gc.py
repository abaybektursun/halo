"""Distributed rank-consensus selective activation checkpointing (``THM-G1``) for Nemotron-H (``NemotronHModel``).

Probes exact per-layer saved activation bytes during Step 1's backward recompute under full gradient checkpointing
(preserving Step-1 peak memory telemetry and supporting both ``use_reentrant=True`` and ``use_reentrant=False``), then
on Step 2+ dynamically plans how many trailing ``NemotronHBlock`` layers ``k_local`` fit within each rank's safe HBM
budget and takes a WORLD ``MIN`` rank consensus (``k_global``) so every rank in FSDP2 + EP=8 skips the exact same
trailing layers without collective divergence or deadlock.

Includes a monotonic WORLD ``MAX`` 95% reserved-HBM high-watermark backoff ratchet that re-checkpoints one additional
layer across all ranks together if any rank ever crosses 95% reserved memory.
Default-on via ``HALO_NEMOTRON_H_SELECTIVE_GC`` (set ``=0`` to opt out).
"""

from __future__ import annotations

import functools
import logging
import math
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist

from halo.env import env_flag
from halo.models.gradient_checkpointing import in_backward_pass
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

GIB = 1 << 30
# Conservative HBM headroom kept outside PyTorch reserved memory across GPU sizes:
# - safety_margin = max(10 GiB, 8% * effective_total): ~11.2 GiB on 140 GiB H200 (~115-122 GiB alloc budget),
#   ~14.4 GiB on 180 GiB B200 (~155-162 GiB alloc budget).
# - Monotonic rank-consensus high-watermark backoff ratchet triggers if ANY rank exceeds 95% reserved HBM.
MIN_SAFETY_MARGIN_BYTES = 10 * GIB
SAFETY_MARGIN_FRACTION = 0.08
MIN_FRAG_RATIO_EXPANDABLE = 1.02
MIN_FRAG_RATIO = 1.05
MAX_FRAG_RATIO_EXPANDABLE = 1.12
MAX_FRAG_RATIO = 1.25
BWD_WORKSPACE_SAVED_FRACTION = 0.30
BWD_WORKSPACE_OVERHEAD_BYTES = GIB // 2
EXTRAPOLATION_SAFETY_FACTOR = 1.10
RATCHET_RESERVED_FRACTION = 0.95

_CONTROLLER_ATTR = "_halo_nemotron_h_selective_gc_controller"
_local = threading.local()


def _expandable_segments_enabled() -> bool:
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "") or os.environ.get("PYTORCH_ALLOC_CONF", "")
    return "expandable_segments:true" in conf.lower().replace(" ", "")


def nemotron_h_selective_gc_enabled() -> bool:
    """Return whether distributed HBM-budgeted selective activation checkpointing for Nemotron-H is enabled."""
    return env_flag("HALO_NEMOTRON_H_SELECTIVE_GC", True)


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


@dataclass(frozen=True)
class CollectiveConsensus:
    """Injectable WORLD MIN/MAX integer reducers so multi-rank consensus is unit-testable on CPU."""

    reduce_min: Callable[[int, torch.device], int]
    reduce_max: Callable[[int, torch.device], int]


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


def _dist_reduce_scalar(value: int, op: dist.ReduceOp, device: torch.device) -> int:
    if not (dist.is_available() and dist.is_initialized()):
        return int(value)
    if dist.get_world_size() <= 1:
        return int(value)
    backend = dist.get_backend()
    reduce_device = device if (device.type == "cuda" and backend != "gloo") else torch.device("cpu")
    buf = torch.tensor([int(value)], dtype=torch.int64, device=reduce_device)
    dist.all_reduce(buf, op=op)
    return int(buf.item())


def _world_reduce_min(value: int, device: torch.device) -> int:
    return _dist_reduce_scalar(value, dist.ReduceOp.MIN, device)


def _world_reduce_max(value: int, device: torch.device) -> int:
    return _dist_reduce_scalar(value, dist.ReduceOp.MAX, device)


WORLD_CONSENSUS = CollectiveConsensus(
    reduce_min=_world_reduce_min,
    reduce_max=_world_reduce_max,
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
    concurrent_forwards: int = 1,
) -> SelectiveGCPlan:
    """Choose the largest trailing suffix ``[N - K, N)`` of blocks to run uncheckpointed within safe HBM budget.

    Under reverse-mode autodiff, backward walks layers ``N - 1`` down to ``0`` and frees all ``K`` uncheckpointed
    activation sets *before* the first checkpointed block (``N - K - 1``) recomputes. When ``M = concurrent_forwards``
    forwards accumulate in flight before backward runs (e.g. ``dense=True`` per-row scoring or gradient accumulation),
    all ``M`` copies of the ``K`` suffix activations coexist at peak, so suffix activation storage scales by ``M``.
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

    fwd_mult = max(1, int(concurrent_forwards))
    best_k = 0
    best_pred = eff_step1_peak
    if eff_step1_peak <= alloc_budget:
        suffix_saved = 0
        top_saved = max(0, call_saved_bytes[-1])
        bwd_workspace = int(top_saved * BWD_WORKSPACE_SAVED_FRACTION) + BWD_WORKSPACE_OVERHEAD_BYTES
        for k in range(1, num_calls + 1):
            suffix_saved += max(0, call_saved_bytes[num_calls - k]) * fwd_mult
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


def _local_trainable_bytes(model: torch.nn.Module) -> int:
    """Local-shard trainable parameter bytes on this rank (DTensor-safe under FSDP2)."""
    total = 0
    for param in model.parameters():
        if not param.requires_grad:
            continue
        local = to_local(param)
        total += local.numel() * local.element_size()
    return total


def _active_controller() -> NemotronHSelectiveGCController | None:
    stack: list[NemotronHSelectiveGCController] | None = getattr(_local, "stack", None)
    return stack[-1] if stack else None


def _wrap_checkpoint_func(inner: Callable) -> Callable:
    """Thin wrapper around a layer's ``_gradient_checkpointing_func`` that consults the active
    :class:`NemotronHSelectiveGCController` while preserving ``__wrapped__`` and ``_ep_scoped``."""
    if getattr(inner, "_nemotron_h_selective_gc", False):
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

    selective_checkpoint._nemotron_h_selective_gc = True
    if getattr(inner, "_ep_scoped", False):
        selective_checkpoint._ep_scoped = True
    return selective_checkpoint


class NemotronHSelectiveGCController:
    """Rank-consensus selective GC state machine for ``NemotronHModel``.

    Lifecycle (rank-synchronized across all ranks in ``WORLD``):
    1. ``init`` -> ``probing`` on Step 1 under 100% full gradient checkpointing (preserving Step-1 peak memory).
       Handles both single-forward steps (``M = 1``) and multi-forward steps (``M > 1`` before backward).
    2. Once backward finishes on all ranks, snapshots exact per-layer saved bytes + Step-1 peak/reserved + optimizer
       state growth and transitions to ``active``.
    3. On every active forward, scales probed per-layer activation bytes to the step's ``tokens``, computes local
       ``k_local``, enforces WORLD ``MIN`` consensus (``k_global``), and applies a monotonic WORLD ``MAX`` 95%
       reserved-HBM backoff ratchet.
    """

    def __init__(
        self,
        reader: MemorySnapshotReader = CUDA_MEMORY_READER,
        consensus: CollectiveConsensus = WORLD_CONSENSUS,
    ) -> None:
        self._reader = reader
        self._consensus = consensus
        self._phase = "init"
        self.is_probing = False
        self._plan: SelectiveGCPlan | None = None
        self._call_index = 0

        # Active probe state (Step 1).
        self._probe_device: torch.device | None = None
        self._probe_tokens = 0
        self._probe_expected_calls = 0
        self._probe_forwards = 0
        self._probe_start_alloc = 0
        self._probe_head_phase_peak = 0
        self._probe_max_alloc = 0
        self._probe_max_reserved = 0
        self._probe_saved: dict[int, int] = {}
        self._trainable_bytes = 0

        # Frozen Step-1 snapshot used for dynamic per-step planning on Step 2+.
        self._base_saved: list[int] = []
        self._base_probe_tokens = 1
        self._base_forwards_per_step = 1
        self._base_start_alloc = 0
        self._base_head_peak = 0
        self._base_step1_peak = 0
        self._base_step1_reserved = 0
        self._base_opt_reserve = 0
        self._max_uncheckpointed_cap = 0
        self._prev_k_global = 0
        self._active_forward_in_step = 0
        self._last_logged_k: int | None = None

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
        """Prepare the controller for one training forward pass of ``model`` (rank-synchronized)."""
        for layer in model.layers[:expected_calls]:
            inner = getattr(layer, "_gradient_checkpointing_func", None)
            if inner is not None and not getattr(inner, "_nemotron_h_selective_gc", False):
                layer._gradient_checkpointing_func = _wrap_checkpoint_func(inner)

        self._call_index = 0

        if self._phase == "init":
            self._start_probe(model, tokens=tokens, expected_calls=expected_calls, device=device)
            return

        if self._phase == "probing":
            local_done = int(
                len(self._probe_saved) == self._probe_expected_calls
                and self._probe_expected_calls == expected_calls
                and self._probe_device == device
            )
            local_empty = int(
                len(self._probe_saved) == 0
                and self._probe_expected_calls == expected_calls
                and self._probe_device == device
            )
            all_done = self._consensus.reduce_min(local_done, device) == 1
            all_empty = self._consensus.reduce_min(local_empty, device) == 1

            if all_empty:
                # Still accumulating forwards in Step 1 before backward runs (e.g. dense per-row or grad_accum > 1).
                self._probe_forwards += 1
                self._probe_tokens = max(self._probe_tokens, tokens)
                return

            if not all_done:
                # Incomplete probe (e.g. forward without backward); restart cleanly on all ranks together.
                self._start_probe(model, tokens=tokens, expected_calls=expected_calls, device=device)
                return

            self._finalize_probe_snapshot(device)
            # Fall through into active planning for this forward.

        self._plan_active_forward(tokens=tokens, expected_calls=expected_calls, device=device)

    def _start_probe(
        self,
        model: torch.nn.Module,
        *,
        tokens: int,
        expected_calls: int,
        device: torch.device,
    ) -> None:
        self._phase = "probing"
        self.is_probing = True
        self._plan = None
        self._probe_device = device
        self._probe_tokens = max(1, tokens)
        self._probe_expected_calls = expected_calls
        self._probe_forwards = 1
        self._probe_saved.clear()
        self._probe_head_phase_peak = 0
        self._probe_max_alloc = 0
        self._probe_max_reserved = 0
        self._probe_start_alloc = self._reader.allocated(device)
        self._trainable_bytes = _local_trainable_bytes(model)
        self._reader.reset_peak(device)

    def _sample_probe_peaks(self, device: torch.device) -> None:
        self._probe_max_alloc = max(self._probe_max_alloc, self._reader.max_allocated(device))
        self._probe_max_reserved = max(self._probe_max_reserved, self._reader.max_reserved(device))

    def _finalize_probe_snapshot(self, device: torch.device) -> None:
        step2_start_alloc = self._reader.allocated(device)
        opt_state_growth = max(0, step2_start_alloc - self._probe_start_alloc)
        # If optimizer.step() has not run yet (e.g. warmup pass or grad_accum), reserve 4x local trainable shard bytes.
        opt_reserve = opt_state_growth if opt_state_growth > 0 else 4 * self._trainable_bytes
        step1_peak = max(self._probe_max_alloc, self._reader.max_allocated(device))
        step1_reserved = max(self._probe_max_reserved, self._reader.max_reserved(device))
        head_peak = self._probe_head_phase_peak if self._probe_head_phase_peak > 0 else step1_peak

        self._base_saved = [self._probe_saved[i] for i in range(self._probe_expected_calls)]
        self._base_probe_tokens = max(1, self._probe_tokens)
        self._base_forwards_per_step = max(1, self._probe_forwards)
        self._base_start_alloc = self._probe_start_alloc
        self._base_head_peak = head_peak
        self._base_step1_peak = step1_peak
        self._base_step1_reserved = step1_reserved
        self._base_opt_reserve = opt_reserve
        self._max_uncheckpointed_cap = self._probe_expected_calls
        self._prev_k_global = 0
        self._active_forward_in_step = 0
        self._last_logged_k = None

        self._phase = "active"
        self.is_probing = False
        self._probe_saved.clear()

    def _plan_active_forward(self, *, tokens: int, expected_calls: int, device: torch.device) -> None:
        current_reserved = self._reader.reserved(device)
        free_bytes, total_bytes = self._reader.mem_get_info(device)
        mem_frac = self._reader.memory_fraction(device)
        effective_total = int(total_bytes * mem_frac) if 0.0 < mem_frac < 1.0 else total_bytes

        # Monotonic rank-consensus 95% reserved-HBM backoff ratchet (checked at the start of each step).
        if self._prev_k_global > 0 and self._active_forward_in_step == 0:
            max_res = self._reader.max_reserved(device)
            local_hit_hwm = int(
                effective_total > 0 and max_res > int(effective_total * RATCHET_RESERVED_FRACTION)
            )
            any_hit_hwm = self._consensus.reduce_max(local_hit_hwm, device) > 0
            if any_hit_hwm:
                self._max_uncheckpointed_cap = max(
                    0, min(self._max_uncheckpointed_cap, self._prev_k_global) - 1
                )
                self._reader.reset_peak(device)
                if is_global_main_process():
                    logger.warning(
                        "NemotronH selective checkpointing (THM-G1 rank-consensus ratchet): reserved HBM crossed "
                        "%.0f%% on at least one rank (local max_reserved=%.2f / %.2f GiB); tightening cap to %d/%d.",
                        RATCHET_RESERVED_FRACTION * 100.0,
                        max_res / GIB,
                        effective_total / GIB,
                        self._max_uncheckpointed_cap,
                        expected_calls,
                    )

        # Scale probed per-layer saved bytes linearly when a step's microbatch has more tokens than Step 1.
        if tokens > self._base_probe_tokens:
            scale = (tokens / self._base_probe_tokens) * EXTRAPOLATION_SAFETY_FACTOR
            scaled_saved = [int(math.ceil(b * scale)) for b in self._base_saved]
            dyn_head = max(0, self._base_head_peak - self._base_start_alloc)
            dyn_step1 = max(0, self._base_step1_peak - self._base_start_alloc)
            head_peak = self._base_start_alloc + int(math.ceil(dyn_head * scale))
            step1_peak = self._base_start_alloc + int(math.ceil(dyn_step1 * scale))
        else:
            scaled_saved = self._base_saved
            head_peak = self._base_head_peak
            step1_peak = self._base_step1_peak

        local_plan = select_uncheckpointed_suffix(
            scaled_saved,
            forward_head_peak=head_peak,
            step1_peak=step1_peak,
            step1_reserved=self._base_step1_reserved,
            total_bytes=total_bytes,
            free_bytes=free_bytes,
            current_reserved=current_reserved,
            opt_state_reserve=self._base_opt_reserve,
            memory_fraction=mem_frac,
            concurrent_forwards=self._base_forwards_per_step,
        )

        k_local = min(local_plan.uncheckpointed_calls, self._max_uncheckpointed_cap)
        k_global = self._consensus.reduce_min(k_local, device)
        k_global = max(0, min(k_global, expected_calls, self._max_uncheckpointed_cap))

        self._plan = SelectiveGCPlan(
            skip_start=expected_calls - k_global,
            num_calls=expected_calls,
            uncheckpointed_calls=k_global,
            predicted_peak_bytes=local_plan.predicted_peak_bytes,
            alloc_budget_bytes=local_plan.alloc_budget_bytes,
            step1_peak_bytes=local_plan.step1_peak_bytes,
            total_device_bytes=local_plan.total_device_bytes,
        )
        self._prev_k_global = k_global
        self._active_forward_in_step = (self._active_forward_in_step + 1) % self._base_forwards_per_step

        if self._last_logged_k != k_global:
            self._last_logged_k = k_global
            if is_global_main_process():
                logger.info(
                    "NemotronH selective checkpointing (THM-G1 rank-consensus): skipping recompute on last %d/%d "
                    "blocks (k_local=%d, tokens=%d, predicted_peak=%.2f GiB <= budget=%.2f GiB, "
                    "step1_peak=%.2f GiB, device=%.2f GiB, fwds_per_step=%d).",
                    k_global,
                    expected_calls,
                    k_local,
                    tokens,
                    local_plan.predicted_peak_bytes / GIB,
                    local_plan.alloc_budget_bytes / GIB,
                    local_plan.step1_peak_bytes / GIB,
                    local_plan.total_device_bytes / GIB,
                    self._base_forwards_per_step,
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
                # Under use_reentrant=False (early_stop=True), PyTorch raises _StopRecomputationError right after
                # repacking the last saved tensor; capture saved bytes in finally for both reentrant modes.
                after = reader.allocated(device)
                self._sample_probe_peaks(device)
                prev = self._probe_saved.get(call_idx, 0)
                self._probe_saved[call_idx] = max(prev, max(0, after - before))

        return inner(measured, *args, **kwargs)


def _extract_forward_inputs(
    args: tuple, kwargs: dict
) -> tuple[torch.Tensor | None, torch.Tensor | None, object, object]:
    """Read ``(input_ids, inputs_embeds, cache, use_cache)`` matching ``NemotronHModel.forward`` parameter order."""
    input_ids = args[0] if len(args) > 0 else kwargs.get("input_ids")
    inputs_embeds = args[1] if len(args) > 1 else kwargs.get("inputs_embeds")
    cache = args[3] if len(args) > 3 else kwargs.get("cache", kwargs.get("past_key_values"))
    use_cache = args[4] if len(args) > 4 else kwargs.get("use_cache")
    return input_ids, inputs_embeds, cache, use_cache


def _can_activate_selective_gc(
    model: torch.nn.Module,
    input_tensor: torch.Tensor | None,
    cache: object,
    use_cache: object,
    *,
    allow_cpu_reader: bool = False,
) -> bool:
    if not nemotron_h_selective_gc_enabled():
        return False
    if not model.training or not torch.is_grad_enabled() or in_backward_pass():
        return False
    if cache is not None or use_cache is True:
        return False
    if input_tensor is None or input_tensor.numel() == 0:
        return False
    if not allow_cpu_reader and input_tensor.device.type != "cuda":
        return False
    layers = getattr(model, "layers", None)
    if not layers:
        return False
    # Exclude pipeline-parallel stages (which hold a strict subset of config.num_hidden_layers).
    num_hidden_layers = int(getattr(getattr(model, "config", None), "num_hidden_layers", len(layers)))
    if len(layers) != num_hidden_layers:
        return False
    return all(
        getattr(layer, "gradient_checkpointing", False)
        and getattr(layer, "_gradient_checkpointing_func", None) is not None
        for layer in layers
    )


def selective_gc_nemotron_h_model_forward(upstream: Callable) -> Callable:
    """Wrap ``NemotronHModel.forward`` with distributed rank-consensus selective activation checkpointing."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        input_ids, inputs_embeds, cache, use_cache = _extract_forward_inputs(args, kwargs)
        primary = inputs_embeds if inputs_embeds is not None else input_ids
        ctrl: NemotronHSelectiveGCController | None = getattr(self, _CONTROLLER_ATTR, None)
        allow_cpu = ctrl is not None and ctrl._reader is not CUDA_MEMORY_READER
        if not _can_activate_selective_gc(self, primary, cache, use_cache, allow_cpu_reader=allow_cpu):
            return upstream(self, *args, **kwargs)
        assert primary is not None
        tokens = int(primary.shape[0] * primary.shape[1]) if primary.dim() >= 2 else int(primary.numel())
        expected_calls = len(self.layers)
        if expected_calls <= 0:
            return upstream(self, *args, **kwargs)
        if ctrl is None:
            ctrl = NemotronHSelectiveGCController()
            setattr(self, _CONTROLLER_ATTR, ctrl)
        ctrl.begin_forward(self, tokens=tokens, expected_calls=expected_calls, device=primary.device)
        stack: list[NemotronHSelectiveGCController] | None = getattr(_local, "stack", None)
        if stack is None:
            stack = _local.stack = []
        stack.append(ctrl)
        try:
            return upstream(self, *args, **kwargs)
        finally:
            stack.pop()

    forward._nemotron_h_selective_gc_patched = True
    return forward
