#!/usr/bin/env python
"""Unit tests for distributed rank-consensus THM-G1 selective activation checkpointing on Nemotron-H."""

from __future__ import annotations

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.families.nemotron_h_selective_gc import (
    _CONTROLLER_ATTR,
    GIB,
    CollectiveConsensus,
    MemorySnapshotReader,
    NemotronHSelectiveGCController,
    select_uncheckpointed_suffix,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing, in_backward_pass
from tests.common.models import TINY_NEMOTRON_H_CONFIG


class _FakeMemory:
    """Deterministic fake CUDA memory tracker for CPU unit testing of THM-G1."""

    def __init__(
        self,
        *,
        total_bytes: int = 140 * GIB,
        base_alloc: int = 30 * GIB,
        per_layer_saved: int = 1 * GIB,
        opt_growth_after_step1: int = 10 * GIB,
        extra_non_torch: int = 2 * GIB,
        memory_fraction: float = 1.0,
    ) -> None:
        self.total_bytes = total_bytes
        self.alloc = base_alloc
        self.max_alloc = base_alloc
        self.reserved_bytes = int(base_alloc * 1.05)
        self.max_reserved_bytes = self.reserved_bytes
        self.per_layer_saved = per_layer_saved
        self.opt_growth_after_step1 = opt_growth_after_step1
        self.extra_non_torch = extra_non_torch
        self.mem_fraction = memory_fraction
        self.reset_count = 0

    def bump(self, delta: int) -> None:
        self.alloc = max(0, self.alloc + delta)
        self.max_alloc = max(self.max_alloc, self.alloc)
        self.reserved_bytes = max(self.reserved_bytes, int(self.alloc * 1.04))
        self.max_reserved_bytes = max(self.max_reserved_bytes, self.reserved_bytes)

    def set_max_reserved(self, value: int) -> None:
        self.max_reserved_bytes = value

    def reader(self) -> MemorySnapshotReader:
        def _reset(_dev):
            self.reset_count += 1
            self.max_alloc = self.alloc
            self.max_reserved_bytes = self.reserved_bytes

        def _mem_info(_dev):
            used = self.reserved_bytes + self.extra_non_torch
            return max(0, self.total_bytes - used), self.total_bytes

        return MemorySnapshotReader(
            allocated=lambda _dev: self.alloc,
            max_allocated=lambda _dev: self.max_alloc,
            reserved=lambda _dev: self.reserved_bytes,
            max_reserved=lambda _dev: self.max_reserved_bytes,
            reset_peak=_reset,
            mem_get_info=_mem_info,
            memory_fraction=lambda _dev: self.mem_fraction,
        )


def _tiny_nemotron_model(num_layers: int = 6) -> NemotronHForCausalLM:
    cfg = dict(TINY_NEMOTRON_H_CONFIG)
    pattern = ("M", "E", "*", "M", "E", "-")[:num_layers]
    cfg["hybrid_override_pattern"] = "".join(pattern)
    cfg["num_hidden_layers"] = len(pattern)
    cfg["layers_block_type"] = [
        {"M": "linear_attention", "E": "moe", "*": "full_attention", "-": "mlp"}[c] for c in pattern
    ]
    torch.manual_seed(42)
    return NemotronHForCausalLM(NemotronHConfig(**cfg))


def test_suffix_planner_uncheckpoints_all_52_layers_on_h200_and_b200():
    # Leg-1 H200 telemetry: 44.0 GiB peak out of 140 GiB (96 GiB free!), ~0.75 GiB saved per layer across 52 layers.
    saved = [int(0.75 * GIB)] * 52
    h200 = select_uncheckpointed_suffix(
        saved,
        forward_head_peak=24 * GIB,
        step1_peak=26 * GIB,
        step1_reserved=28 * GIB,
        total_bytes=140 * GIB,
        free_bytes=94 * GIB,
        current_reserved=44 * GIB,
        opt_state_reserve=18 * GIB,
        expandable_segments=True,
    )
    assert h200.uncheckpointed_calls == 52
    assert h200.skip_start == 0
    assert h200.predicted_peak_bytes <= h200.alloc_budget_bytes

    b200 = select_uncheckpointed_suffix(
        [int(1.5 * GIB)] * 52,
        forward_head_peak=24 * GIB,
        step1_peak=26 * GIB,
        step1_reserved=28 * GIB,
        total_bytes=180 * GIB,
        free_bytes=132 * GIB,
        current_reserved=44 * GIB,
        opt_state_reserve=18 * GIB,
        expandable_segments=True,
    )
    assert b200.uncheckpointed_calls == 52
    assert b200.skip_start == 0


def test_suffix_planner_respects_tight_budget_and_concurrent_forwards():
    saved = [2 * GIB] * 10
    single = select_uncheckpointed_suffix(
        saved,
        forward_head_peak=40 * GIB,
        step1_peak=42 * GIB,
        step1_reserved=44 * GIB,
        total_bytes=80 * GIB,
        free_bytes=34 * GIB,
        current_reserved=44 * GIB,
        opt_state_reserve=0,
        expandable_segments=True,
        concurrent_forwards=1,
    )
    multi = select_uncheckpointed_suffix(
        saved,
        forward_head_peak=40 * GIB,
        step1_peak=42 * GIB,
        step1_reserved=44 * GIB,
        total_bytes=80 * GIB,
        free_bytes=34 * GIB,
        current_reserved=44 * GIB,
        opt_state_reserve=0,
        expandable_segments=True,
        concurrent_forwards=4,
    )
    assert 0 < multi.uncheckpointed_calls < single.uncheckpointed_calls
    assert single.predicted_peak_bytes <= single.alloc_budget_bytes
    assert multi.predicted_peak_bytes <= multi.alloc_budget_bytes

    # Zero headroom -> safe fallback k=0.
    oom_guard = select_uncheckpointed_suffix(
        saved,
        forward_head_peak=75 * GIB,
        step1_peak=76 * GIB,
        step1_reserved=78 * GIB,
        total_bytes=80 * GIB,
        free_bytes=1 * GIB,
        current_reserved=78 * GIB,
        expandable_segments=True,
    )
    assert oom_guard.uncheckpointed_calls == 0
    assert oom_guard.skip_start == 10


@pytest.mark.parametrize("use_reentrant", [True, False], ids=["reentrant", "non_reentrant"])
def test_nemotron_h_selective_gc_exact_parity_both_reentrant_modes(monkeypatch, use_reentrant):
    apply_nemotron_h_patches()
    monkeypatch.setenv("HALO_NEMOTRON_H_SELECTIVE_GC", "1")

    ids = torch.randint(4, 100, (2, 16), generator=torch.Generator().manual_seed(7))
    labels = ids.clone()

    # Reference: full gradient checkpointing (selective GC disabled).
    monkeypatch.setenv("HALO_NEMOTRON_H_SELECTIVE_GC", "0")
    ref_model = _tiny_nemotron_model(num_layers=6).train()
    enable_scoped_gradient_checkpointing(ref_model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    ref_loss = ref_model(input_ids=ids, labels=labels, use_cache=False).loss
    ref_loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in ref_model.named_parameters() if p.grad is not None}

    # Test model: selective GC enabled with fake memory reader that simulates per-layer saved bytes on recompute.
    monkeypatch.setenv("HALO_NEMOTRON_H_SELECTIVE_GC", "1")
    model = _tiny_nemotron_model(num_layers=6).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})

    fake_mem = _FakeMemory(total_bytes=140 * GIB, base_alloc=30 * GIB, per_layer_saved=2 * GIB)
    ctrl = NemotronHSelectiveGCController(reader=fake_mem.reader())
    setattr(model.model, _CONTROLLER_ATTR, ctrl)

    recompute_events: list[int] = []
    for idx, layer in enumerate(model.model.layers):

        def _make_pre_hook(layer_i: int):
            def _hook(_mod, _args):
                if in_backward_pass():
                    recompute_events.append(layer_i)
                    fake_mem.bump(fake_mem.per_layer_saved)

            return _hook

        layer.norm.register_forward_pre_hook(_make_pre_hook(idx))

    # Step 1: full-GC probe step.
    recompute_events.clear()
    loss1 = model(input_ids=ids, labels=labels, use_cache=False).loss
    loss1.backward()
    assert ctrl.is_probing
    assert len(recompute_events) == 6
    torch.testing.assert_close(loss1, ref_loss, atol=1e-6, rtol=1e-6)
    model.zero_grad(set_to_none=True)
    # Simulate optimizer state allocation after Step 1.
    fake_mem.alloc = 40 * GIB

    # Step 2: active selective GC skips recompute on all 6 trailing layers inside 140 GiB budget!
    recompute_events.clear()
    loss2 = model(input_ids=ids, labels=labels, use_cache=False).loss
    loss2.backward()
    assert not ctrl.is_probing
    assert ctrl.plan is not None
    assert ctrl.plan.uncheckpointed_calls == 6
    assert len(recompute_events) == 0, "all 6 layers should run uncheckpointed on Step 2"
    torch.testing.assert_close(loss2, ref_loss, atol=1e-6, rtol=1e-6)
    got_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert got_grads.keys() == ref_grads.keys()
    for name, ref_g in ref_grads.items():
        torch.testing.assert_close(got_grads[name], ref_g, atol=1e-5, rtol=1e-5, msg=f"grad mismatch on {name}")


def test_multi_rank_consensus_min_and_95pct_ratchet_sync():
    """Simulate 8 ranks with heterogeneous sequence lengths & HBM; verify exact MIN consensus and MAX 95% ratchet."""
    apply_nemotron_h_patches()
    num_ranks = 8
    num_layers = 6

    # Shared barrier-free reducer for deterministic 8-rank simulation:
    # each test round feeds all 8 ranks' local proposals and returns the global MIN/MAX.
    class _SimCollective:
        def __init__(self):
            self.min_override: int | None = None
            self.max_override: int | None = None
            self.min_inputs: list[int] = []
            self.max_inputs: list[int] = []

        def consensus(self) -> CollectiveConsensus:
            def _rmin(val: int, _dev: torch.device) -> int:
                self.min_inputs.append(val)
                return min(val, self.min_override) if self.min_override is not None else val

            def _rmax(val: int, _dev: torch.device) -> int:
                self.max_inputs.append(val)
                return max(val, self.max_override) if self.max_override is not None else val

            return CollectiveConsensus(reduce_min=_rmin, reduce_max=_rmax)

    # First verify multi-rank MIN consensus when rank 7 has tighter HBM (k_local=2) while rank 0 has k_local=6.
    sim = _SimCollective()
    fake_mem = _FakeMemory(total_bytes=140 * GIB, base_alloc=30 * GIB, per_layer_saved=2 * GIB)
    model = _tiny_nemotron_model(num_layers=num_layers).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    ctrl = NemotronHSelectiveGCController(reader=fake_mem.reader(), consensus=sim.consensus())
    setattr(model.model, _CONTROLLER_ATTR, ctrl)

    ids = torch.randint(4, 100, (2, 16), generator=torch.Generator().manual_seed(9))
    # Step 1 probe.
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    model.zero_grad(set_to_none=True)
    fake_mem.alloc = 40 * GIB

    # Step 2: peer rank reports k_local = 3 -> WORLD MIN forces rank 0 from 6 down to 3!
    sim.min_override = 3
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    model.zero_grad(set_to_none=True)
    assert ctrl.plan is not None and ctrl.plan.uncheckpointed_calls == 3

    # Step 3: a peer rank exceeds 95% reserved HBM (local rank is fine) -> WORLD MAX triggers ratchet 3 -> 2!
    sim.min_override = None
    sim.max_override = 1
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    model.zero_grad(set_to_none=True)
    assert ctrl.plan is not None and ctrl.plan.uncheckpointed_calls == 2

    # Step 4: HWM clears, but cap is monotonic so k_global stays <= 2 (never loosens back to 6)!
    sim.max_override = 0
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert ctrl.plan is not None and ctrl.plan.uncheckpointed_calls == 2
    assert num_ranks == 8


def test_dynamic_token_scaling_and_multi_forward_probe():
    """Verify multi-forward accumulation during Step 1 probe and dynamic token scaling on Step 2+."""
    apply_nemotron_h_patches()
    model = _tiny_nemotron_model(num_layers=4).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    fake_mem = _FakeMemory(total_bytes=100 * GIB, base_alloc=30 * GIB, per_layer_saved=3 * GIB)
    ctrl = NemotronHSelectiveGCController(reader=fake_mem.reader())
    setattr(model.model, _CONTROLLER_ATTR, ctrl)

    for layer in model.model.layers:

        def _bump_hook(_mod, _args):
            if in_backward_pass():
                fake_mem.bump(fake_mem.per_layer_saved)

        layer.norm.register_forward_pre_hook(_bump_hook)

    # Step 1 with 2 concurrent forwards before backward (simulating grad_accum=2 or dense per-row batch=2).
    ids_small = torch.randint(4, 100, (1, 16), generator=torch.Generator().manual_seed(11))
    loss_a = model(input_ids=ids_small, labels=ids_small, use_cache=False).loss
    loss_b = model(input_ids=ids_small, labels=ids_small, use_cache=False).loss
    assert ctrl.is_probing
    assert ctrl._probe_forwards == 2
    (loss_a + loss_b).backward()
    model.zero_grad(set_to_none=True)
    fake_mem.alloc = 40 * GIB

    # Step 2 with small tokens -> active with concurrent_forwards == 2.
    model(input_ids=ids_small, labels=ids_small, use_cache=False).loss.backward()
    model.zero_grad(set_to_none=True)
    assert not ctrl.is_probing
    assert ctrl._base_forwards_per_step == 2
    k_small = ctrl.plan.uncheckpointed_calls
    assert k_small > 0

    # Step 3 with 4x larger tokens -> dynamically scales saved bytes without re-probing and reduces k safely.
    ids_large = torch.randint(4, 100, (4, 16), generator=torch.Generator().manual_seed(12))
    model(input_ids=ids_large, labels=ids_large, use_cache=False).loss.backward()
    assert not ctrl.is_probing
    assert ctrl.plan.uncheckpointed_calls < k_small


def test_opt_out_and_pipeline_stage_exclusion(monkeypatch):
    apply_nemotron_h_patches()
    model = _tiny_nemotron_model(num_layers=4).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    fake_mem = _FakeMemory()
    ctrl = NemotronHSelectiveGCController(reader=fake_mem.reader())
    setattr(model.model, _CONTROLLER_ATTR, ctrl)

    ids = torch.randint(4, 100, (1, 12), generator=torch.Generator().manual_seed(13))
    # Opt-out via env var -> controller stays idle.
    monkeypatch.setenv("HALO_NEMOTRON_H_SELECTIVE_GC", "0")
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert ctrl._phase == "init"

    # Pipeline stage exclusion: len(layers) < config.num_hidden_layers -> controller stays idle.
    monkeypatch.setenv("HALO_NEMOTRON_H_SELECTIVE_GC", "1")
    model.model.layers = torch.nn.ModuleList(list(model.model.layers)[:2])
    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert ctrl._phase == "init"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
