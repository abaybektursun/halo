#!/usr/bin/env python
"""Unrolled rematerialization DP planner and pass-aware selective gradient checkpointing for Inkling-2-Mini."""

from __future__ import annotations

from itertools import product

import pytest
import torch

from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.selective_checkpointing import (
    MESSAGE_PASS_RECOMPUTE_FACTOR,
    build_uniform_loop_schedule,
    enable_loop_selective_checkpointing,
    evaluate_schedule,
    solve_unrolled_remat_dp,
    unroll_loop_stages,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
END = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
DEPTH = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def test_unroll_loop_stages_matches_execution_topology():
    loop_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    stages = unroll_loop_stages(loop_model.config, layer_activation_bytes=1024, layer_input_bytes=128)
    expected_num_stages = START + PASSES * (END - START) + (DEPTH - END)
    assert len(stages) == expected_num_stages

    expected_pairs = (
        [(i, 0, False) for i in range(0, START)]
        + [(i, p, True) for p in range(PASSES) for i in range(START, END)]
        + [(i, 0, False) for i in range(END, DEPTH)]
    )
    assert [(s.layer_index, s.pass_index, s.in_loop) for s in stages] == expected_pairs
    # Later passes within the loop charge message-gate/message-input recompute overhead.
    assert stages[START].recompute_cost_ms == pytest.approx(1.0)
    assert stages[START + (END - START)].recompute_cost_ms == pytest.approx(MESSAGE_PASS_RECOMPUTE_FACTOR)

    dense_model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    dense_stages = unroll_loop_stages(dense_model.config)
    assert len(dense_stages) == dense_model.config.num_hidden_layers
    assert all(not s.in_loop and s.pass_index == 0 for s in dense_stages)


def test_unrolled_dp_beats_uniform_every_n_layers_and_matches_bruteforce():
    loop_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    stages = unroll_loop_stages(
        loop_model.config,
        layer_activation_bytes=1100,
        layer_input_bytes=100,
        layer_recompute_ms=2.0,
    )
    base_inputs = sum(s.input_bytes for s in stages)  # 16 * 100 = 1600
    full_uniform = build_uniform_loop_schedule(stages, every_n_layers=1)
    half_uniform = build_uniform_loop_schedule(stages, every_n_layers=2)
    # Choose a budget strictly between k=1 (2600 peak, 0 saved) and k=2 (8 stages uncheckpointed -> 9600 peak).
    tight_budget = base_inputs + 5000  # allows up to 4 uncheckpointed stages when placed optimally (peak <= 6600)
    assert half_uniform.predicted_peak_bytes > tight_budget

    dp = solve_unrolled_remat_dp(stages, tight_budget)
    assert dp.predicted_peak_bytes <= tight_budget
    assert dp.num_uncheckpointed > full_uniform.num_uncheckpointed
    assert dp.saved_recompute_ms > 0.0
    assert dp.total_recompute_cost_ms < full_uniform.total_recompute_cost_ms

    # Brute-force optimality verification on an 8-stage slice.
    small_stages = stages[:8]
    small_budget = sum(s.input_bytes for s in small_stages) + 3500
    dp_small = solve_unrolled_remat_dp(small_stages, small_budget)
    best_bf = min(
        (
            cand
            for bits in product((False, True), repeat=len(small_stages))
            if (cand := evaluate_schedule(small_stages, bits)).predicted_peak_bytes <= small_budget
        ),
        key=lambda sched: (sched.total_recompute_cost_ms, sched.predicted_peak_bytes),
    )
    assert dp_small.predicted_peak_bytes <= small_budget
    assert dp_small.total_recompute_cost_ms == pytest.approx(best_bf.total_recompute_cost_ms)


def _block_calls(model) -> dict[int, int]:
    counts = dict.fromkeys(range(DEPTH), 0)
    for index, layer in enumerate(model.model.layers):
        layer.mlp.register_forward_hook(lambda *_, idx=index: counts.__setitem__(idx, counts[idx] + 1))
    return counts


@pytest.mark.parametrize("reentrant", [True, False])
def test_live_loop_selective_checkpointing_reduces_recomputes_with_exact_grad_parity(reentrant):
    input_ids = torch.randint(
        0,
        TINY_INKLING2_LOOP_TEXT["vocab_size"],
        (1, 20),
        generator=torch.Generator().manual_seed(7),
    )

    torch.manual_seed(0)
    ref_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(ref_model)
    ref_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    ref_calls = _block_calls(ref_model)
    ref_loss = ref_model(input_ids=input_ids, labels=input_ids).loss
    ref_loss.backward()
    assert tuple(ref_calls.values()) == tuple(2 * (PASSES if START <= i < END else 1) for i in range(DEPTH))

    torch.manual_seed(0)
    sel_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(sel_model)
    stages = unroll_loop_stages(sel_model.config)
    # Keep pass 2 of all looped layers plus post-loop layer 7 uncheckpointed; checkpoint the rest.
    mask = [not ((s.in_loop and s.pass_index == PASSES - 1) or s.layer_index == DEPTH - 1) for s in stages]
    schedule = evaluate_schedule(stages, mask)
    handle = enable_loop_selective_checkpointing(
        sel_model,
        schedule=schedule,
        scoped=True,
        gradient_checkpointing_kwargs={"use_reentrant": reentrant},
    )
    sel_calls = _block_calls(sel_model)
    sel_loss = sel_model(input_ids=input_ids, labels=input_ids).loss
    sel_loss.backward()

    # Pre-loop layers recompute once each (2 calls); looped layers skip pass 2 recompute (2*3 - 1 = 5 calls);
    # post-loop layer 6 recomputes once (2 calls), post-loop layer 7 never recomputes (1 call).
    expected_calls = tuple(
        5 if START <= i < END else (1 if i == DEPTH - 1 else 2) for i in range(DEPTH)
    )
    assert tuple(sel_calls.values()) == expected_calls

    torch.testing.assert_close(sel_loss.detach(), ref_loss.detach(), atol=1e-6, rtol=1e-6)
    for (name, p_sel), (_, p_ref) in zip(sel_model.named_parameters(), ref_model.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_sel.grad is None, f"{name}: expected None grad"
        else:
            assert p_sel.grad is not None, f"{name}: missing grad under selective loop GC"
            torch.testing.assert_close(p_sel.grad, p_ref.grad, atol=1e-5, rtol=1e-4, msg=name)

    # Removing the handle restores full recomputation cleanly.
    handle.remove()
    for k in sel_calls:
        sel_calls[k] = 0
    sel_model.zero_grad(set_to_none=True)
    sel_model(input_ids=input_ids, labels=input_ids).loss.backward()
    assert tuple(sel_calls.values()) == tuple(ref_calls.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
