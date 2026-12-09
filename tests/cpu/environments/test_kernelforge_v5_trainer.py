#!/usr/bin/env python
"""CPU verification tests for KernelForge V5 difficulty-adaptive curriculum & speedup margin upgrades:
1. Difficulty-adaptive family sampling weights, non-duplicate selection across rounds, recycling,
   EMA per-family updates, and --initial_family_pass_rates CLI parsing.
2. Sharpened V5 speed tiers (2.50/1.85/1.35/0.45/0.15) + exact 4:1 Coder:Prescriber base ratio
   + >=1.05x vs <0.95x (gap >= 0.12) same-problem DPO pairing.
3. VerifiedReplayBuffer.sample per-family <=25% (floor 2) diversity cap with single-family fallback.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any

import pytest

from halo.environments.tasks.kernelforge.environment import (
    CODER_LOSS_WEIGHT,
    PRESCRIBER_LOSS_WEIGHT,
    CoderOutcome,
    PrescriberCoderRolloutBatch,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _MAX_CODER_SPEED_MULT,
    VerifiedReplayBuffer,
    _coder_speed_tier_multiplier,
    _compute_role_confidence,
    _extract_problem_family,
    batches_to_self_distill_rows,
    compute_family_sampling_weights,
    parse_initial_family_stats,
    sample_adaptive_round_problems,
    update_family_stats_ema,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import parse_args as bakeoff_parse_args

CLEAN_KERNEL_A = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k_a(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m, other=0.0) * 2.0, mask=m)

class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        _k_a[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), BLOCK=1024)
        return y
"""


def _make_coder(
    *,
    coder_id: str,
    slot_id: str = "plan_0",
    turn: int = 0,
    reward: float = 1.6,
    advantage: float = 0.8,
    sdpg_gate: int = 1,
    ast_passed: bool = True,
    correctness_passed: bool = True,
    speedup_vs_compile: float = 1.20,
    n_spills: int = 0,
    code: str = CLEAN_KERNEL_A,
) -> CoderOutcome:
    kms = [{"kernel_name": "_k", "n_spills": int(n_spills)}] if ast_passed else []
    return CoderOutcome(
        coder_id=coder_id,
        slot_id=slot_id,
        turn=turn,
        layout_family="persistent_rowsweep",
        norm_group=("dag_fused_rope_qk_norm_scale_s1", "coder", turn),
        loss_weight=CODER_LOSS_WEIGHT,
        student_prompt=f"PREFIX\n[ROLE: CODER]\n[TURN: {turn}]\nslot={slot_id}",
        teacher_prompt="PREFIX\n<privileged_compiler_feedback>ok</privileged_compiler_feedback>\n[ROLE: CODER]",
        completion=f"```python\n{code}\n```",
        code=code,
        reward=reward,
        advantage=advantage,
        sdpg_gate=sdpg_gate,
        is_null_plan=(slot_id == "NULL_PLAN"),
        verification={"ast_passed": ast_passed, "correctness_passed": correctness_passed, "kernels_metadata": kms},
        reward_breakdown={
            "speedup_vs_compile": float(speedup_vs_compile),
            "fast_1_0": bool(correctness_passed and speedup_vs_compile >= 1.0),
            "fast_1_2": bool(correctness_passed and speedup_vs_compile >= 1.2),
        },
        summary_flags={"n_spills": int(n_spills)},
    )


def _make_batch(problem_id: str, coders: list[CoderOutcome]) -> PrescriberCoderRolloutBatch:
    return PrescriberCoderRolloutBatch(
        problem_id=problem_id,
        shared_prefix=f"PREFIX_{problem_id}",
        mode="prescriber_coder_sdpg",
        null_plan_mean_reward=1.0,
        null_plan_best_reward=1.0,
        compile_baseline_reward=1.2,
        best_turn0_code=coders[0].code if coders else "",
        best_turn0_reward=max((c.reward for c in coders), default=-1.0),
        diag_0="<zygote_diag_60tok>ok</zygote_diag_60tok>",
        turn1_parent_codes=[c.code for c in coders if c.turn == 0][:2],
        turn1_parent_rewards=[c.reward for c in coders if c.turn == 0][:2],
        turn0_swarm_table_xml="<privileged_swarm_table>ok</privileged_swarm_table>",
        turn1_swarm_table_xml=None,
        prescribers=[],
        coders=coders,
        metrics={},
    )


# ---------------------------------------------------------------------------
# 1. Difficulty-Adaptive Family Sampling, EMA Updates & CLI Parsing
# ---------------------------------------------------------------------------


def test_adaptive_family_weights_and_initial_pass_rates_cli_parsing() -> None:
    """Weights follow clip(1.5 - 0.8*pass_rate - 0.4*fast12_rate, 0.35, 2.5), unseen -> 1.0, CLI parses JSON cleanly."""
    args_def = bakeoff_parse_args(["--train_dataset", "train.jsonl", "--num_plans", "3", "--output_dir", "/tmp/o"])
    assert args_def.adaptive_family_sampling is True
    assert args_def.initial_family_pass_rates is None

    seed_json = json.dumps(
        {
            "fused_rope_qk_norm_scale": 0.1,
            "swizzled_gemm_residual_epilogue": 0.4,
            "dynamic_shortconv_gated_fuse": 0.3,
            "online_softcap_kl_reduction": 0.35,
            "multi_branch_transcendental_fuse": 0.35,
            "grouped_segmented_reduction": 0.95,
            "dual_proj_swiglu_epilogue": 0.9,
            "l2_tile_reuse_dual_norm": 0.85,
        }
    )
    args_custom = bakeoff_parse_args(
        [
            "--train_dataset",
            "train.jsonl",
            "--num_plans",
            "3",
            "--no-adaptive_family_sampling",
            "--initial_family_pass_rates",
            seed_json,
            "--output_dir",
            "/tmp/o",
        ]
    )
    assert args_custom.adaptive_family_sampling is False
    assert args_custom.initial_family_pass_rates == seed_json

    init_stats = parse_initial_family_stats(args_custom.initial_family_pass_rates)
    assert len(init_stats) == 8
    assert init_stats["fused_rope_qk_norm_scale"]["pass_rate"] == pytest.approx(0.1)
    assert init_stats["fused_rope_qk_norm_scale"]["fast12_rate"] == pytest.approx(0.05)
    assert init_stats["grouped_segmented_reduction"]["pass_rate"] == pytest.approx(0.95)
    assert parse_initial_family_stats(None) == {}
    assert parse_initial_family_stats("  ") == {}

    # Dict-valued entries preserve explicit pass_rate and fast12_rate.
    explicit_stats = parse_initial_family_stats('{"fam_a": {"pass_rate": 0.2, "fast12_rate": 0.0}}')
    assert explicit_stats == {"fam_a": {"pass_rate": 0.2, "fast12_rate": 0.0}}

    with pytest.raises(ValueError, match="Invalid --initial_family_pass_rates JSON"):
        parse_initial_family_stats("{not_json")
    with pytest.raises(ValueError, match="JSON object"):
        parse_initial_family_stats("[0.1, 0.2]")

    # Exact formula verification including unseen default (pass=0.5, fast12=0.25 -> 1.0) and [min_w, max_w] clipping.
    weights = compute_family_sampling_weights(
        ["unseen", "very_hard", "saturated", "extreme_clip_hi", "explicit_mid"],
        {
            "very_hard": {"pass_rate": 0.0, "fast12_rate": 0.0},
            "saturated": {"pass_rate": 1.0, "fast12_rate": 1.0},
            "extreme_clip_hi": {"pass_rate": -2.0, "fast12_rate": 0.0},
            "explicit_mid": {"pass_rate": 0.4, "fast12_rate": 0.2},
        },
        min_weight=0.35,
        max_weight=2.5,
    )
    assert weights["unseen"] == pytest.approx(1.0)
    assert weights["very_hard"] == pytest.approx(1.5)
    assert weights["saturated"] == pytest.approx(0.35)  # 1.5 - 0.8 - 0.4 = 0.30 -> clipped to 0.35
    assert weights["extreme_clip_hi"] == pytest.approx(2.5)  # 3.1 -> clipped to 2.5
    assert weights["explicit_mid"] == pytest.approx(1.5 - 0.8 * 0.4 - 0.4 * 0.2)


def test_adaptive_family_sampling_proportional_non_duplicate_recycle_and_ema() -> None:
    """sample_adaptive_round_problems allocates proportionally, avoids duplicates until exhaustion, recycles, and EMA updates shift weights."""
    families = [
        "fused_rope_qk_norm_scale",
        "dynamic_shortconv_gated_fuse",
        "swizzled_gemm_residual_epilogue",
        "grouped_segmented_reduction",
        "dual_proj_swiglu_epilogue",
        "l2_tile_reuse_dual_norm",
    ]
    # Use raw JSONL format (id + answer dict with family) to verify extraction on real dataset rows.
    train_rows: list[dict[str, Any]] = []
    for f_idx, fam in enumerate(families):
        for j in range(12):
            pid = f"dag_{fam}_s{100 * f_idx + j}"
            train_rows.append({"id": pid, "answer": {"problem_id": pid, "family": fam, "seed": 100 * f_idx + j}})

    family_stats = parse_initial_family_stats(
        json.dumps(
            {
                "fused_rope_qk_norm_scale": 0.1,
                "dynamic_shortconv_gated_fuse": 0.25,
                "swizzled_gemm_residual_epilogue": 0.35,
                "grouped_segmented_reduction": 0.95,
                "dual_proj_swiglu_epilogue": 0.90,
                "l2_tile_reuse_dual_norm": 0.85,
            }
        )
    )

    # Determinism check: identical inputs + seed yield identical selection & weights.
    u_a: set[str] = set()
    u_b: set[str] = set()
    sel_a, w_a, cnt_a = sample_adaptive_round_problems(
        train_rows, count=24, used_ids=u_a, family_stats=family_stats, seed=123
    )
    sel_b, w_b, cnt_b = sample_adaptive_round_problems(
        train_rows, count=24, used_ids=u_b, family_stats=family_stats, seed=123
    )
    assert [r["id"] for r in sel_a] == [r["id"] for r in sel_b]
    assert w_a == w_b and cnt_a == cnt_b
    assert len(sel_a) == 24 and sum(cnt_a.values()) == 24
    # Weak families receive strictly more slots than saturated families!
    assert w_a["fused_rope_qk_norm_scale"] > w_a["grouped_segmented_reduction"]
    assert cnt_a["fused_rope_qk_norm_scale"] > cnt_a["grouped_segmented_reduction"]
    assert cnt_a["dynamic_shortconv_gated_fuse"] > cnt_a["dual_proj_swiglu_epilogue"]

    # Non-duplicate selection across rounds until pool exhausts, then clean recycling with zero intra-round duplicates.
    used_ids: set[str] = set()
    r0, _, cnt0 = sample_adaptive_round_problems(
        train_rows, count=18, used_ids=used_ids, family_stats=family_stats, seed=10
    )
    r1, _, cnt1 = sample_adaptive_round_problems(
        train_rows, count=18, used_ids=used_ids, family_stats=family_stats, seed=11
    )
    r0_ids = {r["id"] for r in r0}
    r1_ids = {r["id"] for r in r1}
    assert len(r0_ids) == 18 and len(r1_ids) == 18
    # Each family has 12 rows and gets <= 5 slots/round, so rounds 0 & 1 have ZERO overlap!
    assert r0_ids.isdisjoint(r1_ids)

    # Exhaust the weakest family pool over 4 more rounds -> must recycle cleanly with 0 intra-round duplicates.
    for r_i in range(2, 6):
        ri, _, cnti = sample_adaptive_round_problems(
            train_rows, count=18, used_ids=used_ids, family_stats=family_stats, seed=10 + r_i
        )
        ri_ids = [r["id"] for r in ri]
        assert len(ri_ids) == 18
        assert len(set(ri_ids)) == 18  # zero duplicates within any round
        assert sum(cnti.values()) == 18

    # EMA update from rollout batches: fused_rope improves to 100% pass & fast12 while grouped_seg drops to 0%.
    w_before = compute_family_sampling_weights(families, family_stats)
    rope_batch = _make_batch(
        "dag_fused_rope_qk_norm_scale_s901",
        [
            _make_coder(coder_id="c0", correctness_passed=True, speedup_vs_compile=1.35),
            _make_coder(coder_id="c1", correctness_passed=True, speedup_vs_compile=1.25),
        ],
    )
    seg_batch = _make_batch(
        "dag_grouped_segmented_reduction_s902",
        [
            _make_coder(coder_id="c0", correctness_passed=False, speedup_vs_compile=0.0),
            _make_coder(coder_id="c1", correctness_passed=False, speedup_vs_compile=0.0),
        ],
    )
    unseen_batch = _make_batch(
        "dag_multi_branch_transcendental_fuse_s903",
        [
            _make_coder(coder_id="c0", correctness_passed=True, speedup_vs_compile=1.10),
            _make_coder(coder_id="c1", correctness_passed=False, speedup_vs_compile=0.0),
        ],
    )
    update_family_stats_ema(family_stats, [rope_batch, seg_batch, unseen_batch], ema_alpha=0.5)
    # Seeded rope: (0.1 + 1.0)/2 = 0.55 pass, (0.05 + 1.0)/2 = 0.525 fast12
    assert family_stats["fused_rope_qk_norm_scale"]["pass_rate"] == pytest.approx(0.55)
    assert family_stats["fused_rope_qk_norm_scale"]["fast12_rate"] == pytest.approx(0.525)
    # Seeded grouped_seg: (0.95 + 0.0)/2 = 0.475 pass
    assert family_stats["grouped_segmented_reduction"]["pass_rate"] == pytest.approx(0.475)
    # Unseen family initializes directly to observed rates (0.5 pass, 0.0 fast12)
    assert family_stats["multi_branch_transcendental_fuse"]["pass_rate"] == pytest.approx(0.5)
    assert family_stats["multi_branch_transcendental_fuse"]["fast12_rate"] == pytest.approx(0.0)

    w_after = compute_family_sampling_weights(families, family_stats)
    assert w_after["fused_rope_qk_norm_scale"] < w_before["fused_rope_qk_norm_scale"]
    assert w_after["grouped_segmented_reduction"] > w_before["grouped_segmented_reduction"]


# ---------------------------------------------------------------------------
# 2. Sharpened Speed Tiers, Exact 4:1 Ratio & V5 Speedup-Crossing DPO Pairing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("confidence_power", [1.0, 2.0])
def test_v5_sharpened_speed_tiers_and_exact_4_to_1_base_ratio(confidence_power: float) -> None:
    """V5 speed tiers sharpen 1.0x crossing (3.0x jump: 1.35 vs 0.45) and preserve exact 4:1 Coder:Prescriber ratio."""
    assert float(_MAX_CODER_SPEED_MULT) == pytest.approx(2.50)

    # Exact boundary verification
    assert _coder_speed_tier_multiplier(1.50, n_spills=0) == pytest.approx(2.50)
    assert _coder_speed_tier_multiplier(1.49, n_spills=0) == pytest.approx(1.85)
    assert _coder_speed_tier_multiplier(1.20, n_spills=0) == pytest.approx(1.85)
    assert _coder_speed_tier_multiplier(1.19, n_spills=0) == pytest.approx(1.35)
    assert _coder_speed_tier_multiplier(1.00, n_spills=0) == pytest.approx(1.35)
    assert _coder_speed_tier_multiplier(0.99, n_spills=0) == pytest.approx(0.45)
    assert _coder_speed_tier_multiplier(0.85, n_spills=0) == pytest.approx(0.45)
    assert _coder_speed_tier_multiplier(0.84, n_spills=0) == pytest.approx(0.15)
    assert _coder_speed_tier_multiplier(1.50, n_spills=1) == pytest.approx(2.50 * 0.40)
    assert _coder_speed_tier_multiplier(1.00, n_spills=2) == pytest.approx(1.35 * 0.40)

    # Strong 3.0x margin jump across 1.00x boundary!
    assert _coder_speed_tier_multiplier(1.00) / _coder_speed_tier_multiplier(0.99) == pytest.approx(3.0)

    # Exact linear 4:1 Coder:Prescriber base ratio at tier_multiplier=1.0
    c_conf = _compute_role_confidence(CODER_LOSS_WEIGHT, 0.6, confidence_power=confidence_power, tier_multiplier=1.0)
    p_conf = _compute_role_confidence(
        PRESCRIBER_LOSS_WEIGHT, 0.6, confidence_power=confidence_power, tier_multiplier=1.0
    )
    assert ((c_conf**confidence_power) / (p_conf**confidence_power)) == pytest.approx(4.0, rel=1e-4)

    # Max tier * EOS bonus stays strictly within (0, 1] without clipping distortion.
    c_max = _compute_role_confidence(
        CODER_LOSS_WEIGHT, 1.0, confidence_power=confidence_power, tier_multiplier=2.50 * 1.15
    )
    assert 0.0 < c_max <= 1.0


def test_v5_dpo_crossing_pair_rules() -> None:
    """Zero-spill >=1.05x winner pairs with slow-correct <0.95x loser iff gap >= 0.12; legacy <0.85x/spill rules preserved."""
    code_alt = CLEAN_KERNEL_A.replace("BLOCK=1024", "BLOCK=512")

    # (A) V5 crossing pair: 1.08x zero-spill winner vs 0.90x zero-spill correct loser (same prompt, gap=0.18 >= 0.12) -> PAIRED!
    b_cross = _make_batch(
        "dag_fused_rope_qk_norm_scale_s10",
        [
            _make_coder(
                coder_id="w",
                slot_id="NULL_PLAN",
                reward=1.9,
                advantage=0.8,
                sdpg_gate=1,
                speedup_vs_compile=1.08,
                n_spills=0,
            ),
            _make_coder(
                coder_id="l_sub",
                slot_id="NULL_PLAN",
                reward=1.1,
                advantage=-0.3,
                sdpg_gate=0,
                speedup_vs_compile=0.90,
                n_spills=0,
                code=code_alt,
            ),
        ],
    )
    rows_a, _, stats_a = batches_to_self_distill_rows([b_cross], {}, num_plans=3, enable_dpo_pairs=True)
    assert stats_a["dpo_pairs_created"] == 1
    w_rows = [r for r in rows_a if r["pair_role"] == 1]
    l_rows = [r for r in rows_a if r["pair_role"] == -1]
    assert len(w_rows) == 1 and len(l_rows) == 1
    assert w_rows[0]["dpo_pair_id"] == l_rows[0]["dpo_pair_id"]
    assert l_rows[0]["speedup_vs_compile"] == pytest.approx(0.90)
    assert l_rows[0]["sft_weight"] == 0.0 and l_rows[0]["opd_weight"] == 0.0 and l_rows[0]["confidence"] == 0.0

    # (B) Exact boundary gap: 1.06x vs 0.94x (same prompt, gap=0.12, tests IEEE-754 float boundary!) -> PAIRED!
    b_edge = _make_batch(
        "dag_fused_rope_qk_norm_scale_s11",
        [
            _make_coder(
                coder_id="w",
                slot_id="NULL_PLAN",
                reward=1.8,
                advantage=0.6,
                sdpg_gate=1,
                speedup_vs_compile=1.06,
                n_spills=0,
            ),
            _make_coder(
                coder_id="l_edge",
                slot_id="NULL_PLAN",
                reward=1.1,
                advantage=-0.2,
                sdpg_gate=0,
                speedup_vs_compile=0.94,
                n_spills=0,
                code=code_alt,
            ),
        ],
    )
    _, _, stats_b = batches_to_self_distill_rows([b_edge], {}, num_plans=3, enable_dpo_pairs=True)
    assert stats_b["dpo_pairs_created"] == 1

    # (C) Gap too small: 1.05x vs 0.94x (same prompt, gap=0.11 < 0.12) -> NOT paired!
    b_narrow = _make_batch(
        "dag_fused_rope_qk_norm_scale_s12",
        [
            _make_coder(
                coder_id="w",
                slot_id="NULL_PLAN",
                reward=1.8,
                advantage=0.6,
                sdpg_gate=1,
                speedup_vs_compile=1.05,
                n_spills=0,
            ),
            _make_coder(
                coder_id="l_close",
                slot_id="NULL_PLAN",
                reward=1.1,
                advantage=-0.2,
                sdpg_gate=0,
                speedup_vs_compile=0.94,
                n_spills=0,
                code=code_alt,
            ),
        ],
    )
    _, _, stats_c = batches_to_self_distill_rows([b_narrow], {}, num_plans=3, enable_dpo_pairs=True)
    assert stats_c["dpo_pairs_created"] == 0

    # (D) Winner < 1.05x against 0.88x zero-spill loser (same prompt, gap=0.15, but winner=1.03 < 1.05) -> NOT paired!
    b_low_w = _make_batch(
        "dag_fused_rope_qk_norm_scale_s13",
        [
            _make_coder(
                coder_id="w",
                slot_id="NULL_PLAN",
                reward=1.6,
                advantage=0.5,
                sdpg_gate=1,
                speedup_vs_compile=1.03,
                n_spills=0,
            ),
            _make_coder(
                coder_id="l_88",
                slot_id="NULL_PLAN",
                reward=1.0,
                advantage=-0.2,
                sdpg_gate=0,
                speedup_vs_compile=0.88,
                n_spills=0,
                code=code_alt,
            ),
        ],
    )
    _, _, stats_d = batches_to_self_distill_rows([b_low_w], {}, num_plans=3, enable_dpo_pairs=True)
    assert stats_d["dpo_pairs_created"] == 0

    # (E) Loser >= 0.95x (0.96x zero-spill) even with huge winner 1.30x (same prompt) -> NOT paired!
    b_fast_l = _make_batch(
        "dag_fused_rope_qk_norm_scale_s14",
        [
            _make_coder(
                coder_id="w",
                slot_id="NULL_PLAN",
                reward=2.1,
                advantage=0.9,
                sdpg_gate=1,
                speedup_vs_compile=1.30,
                n_spills=0,
            ),
            _make_coder(
                coder_id="l_96",
                slot_id="NULL_PLAN",
                reward=1.3,
                advantage=-0.2,
                sdpg_gate=0,
                speedup_vs_compile=0.96,
                n_spills=0,
                code=code_alt,
            ),
        ],
    )
    _, _, stats_e = batches_to_self_distill_rows([b_fast_l], {}, num_plans=3, enable_dpo_pairs=True)
    assert stats_e["dpo_pairs_created"] == 0

    # (F) Spilling winner (n_spills=1) never anchors a DPO pair!
    b_spill_w = _make_batch(
        "dag_fused_rope_qk_norm_scale_s15",
        [
            _make_coder(
                coder_id="w",
                slot_id="NULL_PLAN",
                reward=1.9,
                advantage=0.8,
                sdpg_gate=1,
                speedup_vs_compile=1.25,
                n_spills=1,
            ),
            _make_coder(
                coder_id="l_88",
                slot_id="NULL_PLAN",
                reward=1.0,
                advantage=-0.2,
                sdpg_gate=0,
                speedup_vs_compile=0.88,
                n_spills=0,
                code=code_alt,
            ),
        ],
    )
    _, _, stats_f = batches_to_self_distill_rows([b_spill_w], {}, num_plans=3, enable_dpo_pairs=True)
    assert stats_f["dpo_pairs_created"] == 0

    # (G) Legacy severe loser (<0.85x) still pairs with >=1.00x (even <1.05x) zero-spill winner (same prompt)!
    b_legacy = _make_batch(
        "dag_fused_rope_qk_norm_scale_s16",
        [
            _make_coder(
                coder_id="w",
                slot_id="NULL_PLAN",
                reward=1.5,
                advantage=0.6,
                sdpg_gate=1,
                speedup_vs_compile=1.01,
                n_spills=0,
            ),
            _make_coder(
                coder_id="l_75",
                slot_id="NULL_PLAN",
                reward=0.6,
                advantage=-0.6,
                sdpg_gate=0,
                speedup_vs_compile=0.75,
                n_spills=0,
                code=code_alt,
            ),
        ],
    )
    _, _, stats_g = batches_to_self_distill_rows([b_legacy], {}, num_plans=3, enable_dpo_pairs=True)
    assert stats_g["dpo_pairs_created"] == 1


# ---------------------------------------------------------------------------
# 3. Replay Buffer Per-Family <= 25% Diversity Cap
# ---------------------------------------------------------------------------


def test_replay_buffer_per_family_25pct_diversity_cap_and_fallback() -> None:
    """VerifiedReplayBuffer.sample caps any single family to max(2, ceil(0.25 * n_sample)) when other families exist."""
    buf = VerifiedReplayBuffer()

    def _row(pid: str, speedup: float) -> dict[str, Any]:
        return {
            "id": f"{pid}_r",
            "problem_id": pid,
            "role": "coder",
            "turn": 0,
            "is_plan_to_1shot": False,
            "correctness_passed": True,
            "ast_passed": True,
            "whitecircle_flagged": False,
            "n_spills": 0,
            "speedup_vs_compile": speedup,
            "pair_role": 0,
            "sft_weight": 1.0,
            "opd_weight": 0.0,
        }

    # Saturated family has 20 ultra-fast (3.5x) entries that would otherwise dominate w = sp^2!
    for i in range(20):
        assert buf.add(_row(f"dag_grouped_segmented_reduction_s{i}", 3.50)) is True

    # Four weak/new families with 6 modest (1.10x) entries each.
    weak_families = [
        "fused_rope_qk_norm_scale",
        "swizzled_gemm_residual_epilogue",
        "dynamic_shortconv_gated_fuse",
        "multi_branch_transcendental_fuse",
    ]
    for fam in weak_families:
        for i in range(6):
            assert buf.add(_row(f"dag_{fam}_s{i}", 1.10)) is True

    # Current round has 40 rows from an unrelated family (zero penalty on grouped_segmented_reduction!)
    # cap = floor(0.30 * 40) = 12 -> per_family_cap = max(2, ceil(0.25 * 12)) = 3!
    curr_40 = [_row(f"dag_online_softcap_kl_reduction_s{200 + i}", 1.05) for i in range(40)]
    for seed in range(25):
        sampled = buf.sample(curr_40, max_fraction=0.30, seed=seed)
        assert len(sampled) == 12
        counts = Counter(_extract_problem_family(r) for r in sampled)
        expected_cap = max(2, int(math.ceil(0.25 * len(sampled))))
        assert expected_cap == 3
        assert max(counts.values()) <= expected_cap
        assert counts["grouped_segmented_reduction"] <= 3
        assert sum(counts[f] for f in weak_families) >= 9

    # Larger sample size: n_curr = 67, max_fraction = 0.30 -> n_sample = 20, per_family_cap = 5 (25%).
    curr_67 = [_row(f"dag_online_softcap_kl_reduction_s{400 + i}", 1.05) for i in range(67)]
    for seed in range(15):
        sampled20 = buf.sample(curr_67, max_fraction=0.30, seed=seed)
        assert len(sampled20) == 20
        counts20 = Counter(_extract_problem_family(r) for r in sampled20)
        assert max(counts20.values()) <= max(2, int(math.ceil(0.25 * 20))) == 5

    # Small sample size: n_curr = 14, max_fraction = 0.30 -> n_sample = 4, per_family_cap = max(2, ceil(1)) = 2.
    curr_14 = [_row(f"dag_online_softcap_kl_reduction_s{600 + i}", 1.05) for i in range(14)]
    for seed in range(15):
        sampled4 = buf.sample(curr_14, max_fraction=0.30, seed=seed)
        assert len(sampled4) == 4
        counts4 = Counter(_extract_problem_family(r) for r in sampled4)
        assert max(counts4.values()) <= 2

    # Fallback when buffer ONLY holds 1 family: must still return full n_sample without truncating!
    solo_buf = VerifiedReplayBuffer()
    for i in range(10):
        assert solo_buf.add(_row(f"dag_grouped_segmented_reduction_s{i}", 1.40)) is True
    curr_27 = [_row(f"dag_online_softcap_kl_reduction_s{800 + i}", 1.05) for i in range(27)]
    sampled_solo = solo_buf.sample(curr_27, max_fraction=0.30, seed=0)
    assert len(sampled_solo) == 8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
