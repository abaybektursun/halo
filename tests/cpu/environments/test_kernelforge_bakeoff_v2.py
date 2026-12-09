#!/usr/bin/env python
"""CPU unit tests for KernelForge SDPG bakeoff v2 fixes and eval_kernelforge v2 fixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import datasets
import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizer
from trl import SFTConfig

from halo.data.collators.self_distill import confidence_normalizer, confidence_weights
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.tasks.kernelforge.environment import (
    CODER_LOSS_WEIGHT,
    PRESCRIBER_LOSS_WEIGHT,
    CoderOutcome,
    KernelForgeEnvironment,
    PrescriberCoderRolloutBatch,
    PrescriberOutcome,
)
from halo.environments.tasks.kernelforge.search_space import (
    LayoutFamily,
    StrategistPlan,
    StrategistPortfolio,
    TileBudget,
    build_op_dag,
)
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.muon import Muon
from halo.trainers.distillation.prefix_cache import batch_common_prefix_length, should_share_prefix
from scripts.environments.inference.eval_kernelforge import (
    _extract_n_spills,
    evaluate_predictions_offline,
    evaluate_prescriber_coder_mode,
)
from scripts.environments.inference.eval_kernelforge import parse_args as eval_parse_args
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _coder_speed_tier_multiplier,
    _compute_role_confidence,
    _install_thm_b3_sst_lora_guard,
    _KernelForgeSelfDistillTrainer,
    _prepare_tokenized_train_dataset,
    _ProblemGroupedBlockSampler,
    _resolve_effective_role_max_tokens,
    batches_to_self_distill_rows,
    build_bakeoff_optimizer,
    build_coder_scoring_samples,
    build_cosine_schedule_with_nonzero_warmup,
    flush_pretrain_rollout_telemetry,
    order_rows_problem_grouped,
    resolve_learning_rate,
    role_stratified_energy_is_subsample,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import parse_args as bakeoff_parse_args

CLEAN_TRITON_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["B", "V"])
def _clean_row_kernel(p_ptr, q_ptr, out_ptr, B, V, stride_pb: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= B:
        return
    offs = tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(p_ptr + pid * stride_pb + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(q_ptr + pid * stride_pb + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid + offs, x + y, mask=mask)

class ModelNew(nn.Module):
    def forward(self, p, q):
        B, V = p.shape
        out = torch.empty((B,), device=p.device, dtype=torch.float32)
        _clean_row_kernel[(B,)](p, q, out, B, V, p.stride(0), BLOCK_V=1024)
        return out
"""


def _make_coder(
    *,
    coder_id: str,
    slot_id: str,
    turn: int = 0,
    reward: float = 1.5,
    advantage: float = 0.8,
    sdpg_gate: int = 1,
    ast_passed: bool = True,
    correctness_passed: bool = True,
    speedup_vs_compile: float | None = None,
    n_spills: int = 0,
    parent_coder_id: str | None = None,
    code: str = CLEAN_TRITON_KERNEL,
) -> CoderOutcome:
    eff_speedup = (1.3 if correctness_passed else 0.0) if speedup_vs_compile is None else float(speedup_vs_compile)
    kms = [{"kernel_name": "_k", "n_spills": int(n_spills)}] if correctness_passed else []
    return CoderOutcome(
        coder_id=coder_id,
        slot_id=slot_id,
        turn=turn,
        layout_family="persistent_rowsweep",
        norm_group=("prob_0", "coder", turn),
        loss_weight=CODER_LOSS_WEIGHT,
        student_prompt=f"PREFIX_PROB_0\n[ROLE: CODER]\n[TURN: {turn}]\nslot={slot_id}",
        teacher_prompt="PREFIX_PROB_0\n<privileged_compiler_feedback>ok</privileged_compiler_feedback>\n[ROLE: CODER]",
        completion=f"```python\n{code}\n```",
        code=code,
        reward=reward,
        advantage=advantage,
        sdpg_gate=sdpg_gate,
        is_null_plan=(slot_id == "NULL_PLAN"),
        verification={"ast_passed": ast_passed, "correctness_passed": correctness_passed, "kernels_metadata": kms},
        reward_breakdown={
            "speedup_vs_compile": eff_speedup,
            "fast_1_0": correctness_passed and eff_speedup >= 1.0,
            "fast_1_2": correctness_passed and eff_speedup >= 1.2,
        },
        summary_flags={"n_spills": int(n_spills)},
        parent_coder_id=parent_coder_id,
    )


def _make_prescriber(
    *,
    prescriber_id: str,
    slot_id: str,
    turn: int = 0,
    raw_reward: float = 1.6,
    advantage: float = 0.8,
    sdpg_gate: int = 1,
    plan_valid: bool = True,
    raw_json_valid: bool = True,
    was_repaired_fallback: bool = False,
    layout_family: str = "persistent_rowsweep",
) -> PrescriberOutcome:
    return PrescriberOutcome(
        prescriber_id=prescriber_id,
        slot_id=slot_id,
        turn=turn,
        layout_family=layout_family,
        norm_group=("prob_0", "prescriber", turn),
        loss_weight=PRESCRIBER_LOSS_WEIGHT,
        student_prompt=f"PREFIX_PROB_0\n[ROLE: PRESCRIBER]\n[TURN: {turn}]",
        teacher_prompt="PREFIX_PROB_0\n<privileged_swarm_table>ok</privileged_swarm_table>\n[ROLE: PRESCRIBER]",
        completion='{"schema_version":"kernelforge.portfolio.v1","plans":[]}',
        plan_valid=plan_valid,
        raw_reward=raw_reward,
        advantage=advantage,
        sdpg_gate=sdpg_gate,
        validation_errors=[] if plan_valid else ["invalid"],
        raw_json_valid=raw_json_valid,
        was_repaired_fallback=was_repaired_fallback,
    )


def _make_batch(
    problem_id: str, prescribers: list[PrescriberOutcome], coders: list[CoderOutcome]
) -> PrescriberCoderRolloutBatch:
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
        prescribers=prescribers,
        coders=coders,
        metrics={},
    )


def test_zero_fallback_leakage_and_strict_prescriber_coder_gating():
    """Zero failed coders, zero negative-advantage rows, and zero repaired/invalid prescribers enter training."""
    prescribers = [
        _make_prescriber(prescriber_id="t0_good", slot_id="plan_0", sdpg_gate=1, advantage=0.9),
        _make_prescriber(
            prescriber_id="t0_repaired_even_if_gated",
            slot_id="plan_1",
            sdpg_gate=1,
            advantage=0.9,
            was_repaired_fallback=True,
        ),
        _make_prescriber(
            prescriber_id="t0_bad_json_even_if_gated",
            slot_id="plan_2",
            sdpg_gate=1,
            advantage=0.9,
            raw_json_valid=False,
        ),
        _make_prescriber(
            prescriber_id="t0_neg_adv",
            slot_id="plan_3",
            sdpg_gate=0,
            advantage=-0.5,
        ),
    ]
    coders = [
        _make_coder(coder_id="t0_good", slot_id="plan_0", sdpg_gate=1, advantage=0.9, correctness_passed=True),
        _make_coder(
            coder_id="t0_fail_corr_even_if_gated",
            slot_id="plan_1",
            sdpg_gate=1,
            advantage=0.9,
            correctness_passed=False,
            reward=-0.5,
        ),
        _make_coder(
            coder_id="t0_fail_ast",
            slot_id="plan_2",
            sdpg_gate=0,
            advantage=-0.8,
            ast_passed=False,
            correctness_passed=False,
            reward=-1.0,
        ),
        _make_coder(
            coder_id="t0_pass_but_ungated",
            slot_id="NULL_PLAN",
            sdpg_gate=0,
            advantage=-0.1,
            correctness_passed=True,
            reward=1.1,
        ),
    ]
    batch = _make_batch("prob_leak", prescribers, coders)

    # Even if a caller passes min_fallback_rows=8, ZERO failed/repaired/ungated rows may leak in!
    selected, offline, stats = batches_to_self_distill_rows([batch], {}, num_plans=3, min_fallback_rows=8)
    selected_ids = {r["id"] for r in selected}
    assert selected_ids == {"prob_leak_t0_good"} or selected_ids == {"prob_leak_t0_good"}
    assert len(selected) == 2  # 1 winning prescriber + 1 winning coder (both happen to share suffix t0_good)
    assert {r["role"] for r in selected} == {"prescriber", "coder"}
    assert all(r["sdpg_gate"] == 1 and r["advantage"] > 0.0 for r in selected)
    assert all(r["correctness_passed"] for r in selected if r["role"] == "coder")
    assert all(
        r["plan_valid"] and r["raw_json_valid"] and not r["was_repaired_fallback"]
        for r in selected
        if r["role"] == "prescriber"
    )
    assert len(offline) == 4

    # Verify prescriber & per-slot coder metrics logged for train_summary.json.
    assert stats["total_prescribers"] == 4
    assert stats["prescriber_parse_rate"] == pytest.approx(0.5, abs=1e-4)  # t0_good + t0_neg_adv
    assert stats["prescriber_strict_valid_rate"] == pytest.approx(0.5, abs=1e-4)
    assert stats["prescriber_fallback_rate"] == pytest.approx(0.25, abs=1e-4)
    assert stats["rejected_failed_coders"] == 2
    assert stats["rejected_invalid_prescribers"] == 2
    assert stats["per_slot_coder_pass_rates"] == {
        "NULL_PLAN": 1.0,
        "plan_0": 1.0,
        "plan_1": 0.0,
        "plan_2": 0.0,
    }

    # Round with ZERO valid winning rows yields 0 selected rows & clean skip (no crash!).
    all_bad_batch = _make_batch(
        "prob_empty",
        [
            _make_prescriber(
                prescriber_id="p_bad", slot_id="plan_0", sdpg_gate=0, advantage=-0.5, was_repaired_fallback=True
            )
        ],
        [
            _make_coder(
                coder_id="c_bad", slot_id="plan_0", sdpg_gate=0, advantage=-1.0, correctness_passed=False, reward=-1.0
            )
        ],
    )
    empty_rows, _, empty_stats = batches_to_self_distill_rows([all_bad_batch], {}, num_plans=3, min_fallback_rows=0)
    assert empty_rows == []
    assert empty_stats["selected_train_rows"] == 0
    ds, coll = _prepare_tokenized_train_dataset(empty_rows, None, None, None, max_length=2048, confidence_power=1.0)
    assert ds is None and coll is None


@pytest.mark.parametrize("confidence_power", [1.0, 2.0])
def test_exact_4_to_1_coder_to_prescriber_weighting(confidence_power: float):
    """Effective Coder:Prescriber base weight ratio is linear 4:1 (tier_multiplier=1.0), with V5 speed-tier & spill scaling."""
    assert _coder_speed_tier_multiplier(1.55, n_spills=0) == pytest.approx(2.50)
    assert _coder_speed_tier_multiplier(1.25, n_spills=0) == pytest.approx(1.85)
    assert _coder_speed_tier_multiplier(1.05, n_spills=0) == pytest.approx(1.35)
    assert _coder_speed_tier_multiplier(0.90, n_spills=0) == pytest.approx(0.45)
    assert _coder_speed_tier_multiplier(0.72, n_spills=0) == pytest.approx(0.15)
    assert _coder_speed_tier_multiplier(1.55, n_spills=2) == pytest.approx(2.50 * 0.40)

    # Verify exact 4:1 linear base Coder:Prescriber ratio when tier_multiplier=1.0 across confidence_power values.
    base_c_conf = _compute_role_confidence(
        CODER_LOSS_WEIGHT, 0.5, confidence_power=confidence_power, tier_multiplier=1.0
    )
    base_p_conf = _compute_role_confidence(
        PRESCRIBER_LOSS_WEIGHT, 0.5, confidence_power=confidence_power, tier_multiplier=1.0
    )
    assert ((base_c_conf**confidence_power) / (base_p_conf**confidence_power)) == pytest.approx(4.0, rel=1e-4)

    batch = _make_batch(
        "prob_w",
        [_make_prescriber(prescriber_id="p0", slot_id="plan_0", sdpg_gate=1, advantage=0.5)],
        [
            _make_coder(
                coder_id="c_fast150", slot_id="plan_0", sdpg_gate=1, advantage=0.5, speedup_vs_compile=1.55, n_spills=0
            ),
            _make_coder(
                coder_id="c_fast120", slot_id="plan_0", sdpg_gate=1, advantage=0.5, speedup_vs_compile=1.25, n_spills=0
            ),
            _make_coder(
                coder_id="c_fast10", slot_id="plan_0", sdpg_gate=1, advantage=0.5, speedup_vs_compile=1.05, n_spills=0
            ),
            _make_coder(
                coder_id="c_sub10", slot_id="plan_0", sdpg_gate=1, advantage=0.5, speedup_vs_compile=0.90, n_spills=0
            ),
            _make_coder(
                coder_id="c_slow", slot_id="plan_0", sdpg_gate=1, advantage=0.5, speedup_vs_compile=0.72, n_spills=0
            ),
            _make_coder(
                coder_id="c_spill", slot_id="plan_0", sdpg_gate=1, advantage=0.5, speedup_vs_compile=1.55, n_spills=3
            ),
        ],
    )
    rows, _, _ = batches_to_self_distill_rows(
        [batch],
        {},
        num_plans=3,
        confidence_power=confidence_power,
    )
    assert len(rows) == 7
    assert all(0.0 < float(r["confidence"]) <= 1.0 for r in rows)
    ds = datasets.Dataset.from_list(rows)
    norm = confidence_normalizer(ds, None, "confidence", confidence_power)
    weights = confidence_weights(rows, "confidence", confidence_power, norm)
    by_id = {r["id"]: float(w) for r, w in zip(rows, weights.tolist(), strict=True)}

    w_p = by_id["prob_w_p0"]
    w_150 = by_id["prob_w_c_fast150"]
    w_120 = by_id["prob_w_c_fast120"]
    w_10 = by_id["prob_w_c_fast10"]
    w_09 = by_id["prob_w_c_sub10"]
    w_07 = by_id["prob_w_c_slow"]
    w_sp = by_id["prob_w_c_spill"]

    # Exact linear 4:1 Coder:Prescriber base ratio scaled by the 1.35x (>=1.0x) tier -> 5.4x
    assert (w_10 / w_p) == pytest.approx((CODER_LOSS_WEIGHT / PRESCRIBER_LOSS_WEIGHT) * 1.35, rel=1e-4)
    # Exact V5 sharpened speed-tier ordering: 2.50 > 1.85 > 1.35 > 0.45 > 0.15, and 0.40x spill penalty
    assert w_150 > w_120 > w_10 > w_09 > w_07
    assert (w_150 / w_10) == pytest.approx(2.50 / 1.35, rel=1e-4)
    assert (w_120 / w_10) == pytest.approx(1.85 / 1.35, rel=1e-4)
    assert (w_09 / w_10) == pytest.approx(0.45 / 1.35, rel=1e-4)
    assert (w_07 / w_10) == pytest.approx(0.15 / 1.35, rel=1e-4)
    assert (w_sp / w_150) == pytest.approx(0.40, rel=1e-4)


def test_role_stratified_energy_is_subsampling():
    """Role-stratified 50% Energy-IS subsamples each role independently, favors high |adv|, and keeps min floor >= 4."""
    rows: list[dict] = []
    for i in range(12):
        adv = 2.5 if i < 6 else 0.05
        rows.append(
            {"id": f"p_{i}", "problem_id": f"prob_{i}", "role": "prescriber", "advantage": adv, "confidence": 0.25}
        )
    for i in range(20):
        adv = 2.5 if i < 10 else 0.05
        rows.append({"id": f"c_{i}", "problem_id": f"prob_{i}", "role": "coder", "advantage": adv, "confidence": 1.0})

    kept, stats = role_stratified_energy_is_subsample(rows, keep_frac=0.5, seed=42)
    assert len(kept) == 16
    assert stats["by_role"]["prescriber"] == {"input": 12, "kept": 6}
    assert stats["by_role"]["coder"] == {"input": 20, "kept": 10}

    # Across 25 seeds, high-|advantage| rows are selected far more often than low-|advantage| rows in BOTH roles.
    p_hi_hits, p_lo_hits, c_hi_hits, c_lo_hits = 0, 0, 0, 0
    for s in range(25):
        sub, _ = role_stratified_energy_is_subsample(rows, keep_frac=0.5, seed=s)
        for r in sub:
            if r["role"] == "prescriber":
                if r["advantage"] > 1.0:
                    p_hi_hits += 1
                else:
                    p_lo_hits += 1
            else:
                if r["advantage"] > 1.0:
                    c_hi_hits += 1
                else:
                    c_lo_hits += 1
    assert p_hi_hits > 3 * p_lo_hits
    assert c_hi_hits > 3 * c_lo_hits

    # Energy-IS guard: bypass completely whenever total rows < 16 (never shrink 7 -> 4 or 15 -> 8!).
    small_7 = [{"id": f"c_{i}", "role": "coder", "advantage": 0.5 + i * 0.1, "confidence": 1.0} for i in range(7)]
    kept_7, stats_7 = role_stratified_energy_is_subsample(small_7, keep_frac=0.5, seed=0)
    assert len(kept_7) == 7 and stats_7["bypassed"] is True

    small_15 = [{"id": f"c_{i}", "role": "coder", "advantage": 0.5 + i * 0.1, "confidence": 1.0} for i in range(15)]
    kept_15, stats_15 = role_stratified_energy_is_subsample(small_15, keep_frac=0.5, seed=0)
    assert len(kept_15) == 15 and stats_15["bypassed"] is True

    # Active when total rows >= 16: 16 rows at keep_frac=0.5 subsamples to 8 rows!
    active_16 = [{"id": f"c_{i}", "role": "coder", "advantage": 0.5 + i * 0.1, "confidence": 1.0} for i in range(16)]
    kept_16, stats_16 = role_stratified_energy_is_subsample(active_16, keep_frac=0.5, seed=0)
    assert len(kept_16) == 8 and stats_16["bypassed"] is False
    assert stats["bypassed"] is False


def test_problem_grouped_ordering_activates_prefix_cache_for_bs_ge_2():
    """Problem-grouped ordering + block sampler keeps same-problem rows paired so shared-prefix KV cache activates."""
    rows = []
    # Interleave 4 problems (each with 2 rows) so ungrouped pairs would never match.
    for slot in range(2):
        for p_idx in range(4):
            shared_prefix = [100 + p_idx] * 600
            rows.append(
                {
                    "id": f"p{p_idx}_r{slot}",
                    "problem_id": f"prob_{p_idx}",
                    "role": "coder",
                    "turn": 0,
                    "input_ids": shared_prefix + [500 + slot, 600 + slot],
                }
            )
    ordered = order_rows_problem_grouped(rows, micro_batch_size=2, seed=7)
    assert len(ordered) == 8
    for start in range(0, 8, 2):
        pair = ordered[start : start + 2]
        assert pair[0]["problem_id"] == pair[1]["problem_id"]
        ids = torch.tensor([pair[0]["input_ids"], pair[1]["input_ids"]], dtype=torch.long)
        mask = torch.ones_like(ids)
        cpl = batch_common_prefix_length(ids, mask)
        assert cpl == 600
        assert should_share_prefix(cpl, batch_size := ids.size(0)) and batch_size == 2

    # Block sampler preserves (2k, 2k+1) micro-batch pairing across epochs while shuffling block order.
    sampler = _ProblemGroupedBlockSampler(num_samples=8, block_size=2, seed=11)
    for ep in range(3):
        sampler.set_epoch(ep)
        order_idx = list(sampler)
        assert sorted(order_idx) == list(range(8))
        for start in range(0, 8, 2):
            a, b = order_idx[start], order_idx[start + 1]
            assert b == a + 1 and a % 2 == 0


def test_muon_optimizer_construction_and_one_step_on_dummy_lora():
    """Streaming Muon builds cleanly over PEFT LoRA (2D bf16 + 1D AdamWBF16) and executes a 1-step update on CPU."""

    class _DummyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(64, 64, bias=True, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)

        def forward(self, x):
            return self.q_proj(x) + self.v_proj(x)

    # 1. In-process construction check (2D LoRA + 1D bias scalar leg + AdamW option)
    m_muon = get_peft_model(
        _DummyBlock(),
        LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], bias="all"),
    )
    opt = build_bakeoff_optimizer(m_muon, optimizer_name="muon", lr=1e-2, weight_decay=0.01, ns_use_kernels=False)
    assert isinstance(opt, Muon)
    assert isinstance(opt.scalar_optimizer, AdamWBF16)
    trainable_2d = [p for p in m_muon.parameters() if p.requires_grad and p.ndim >= 2]
    assert trainable_2d and all(p.dtype == torch.bfloat16 for p in trainable_2d)

    m_adam = get_peft_model(
        _DummyBlock(),
        LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], bias="none"),
    )
    opt_adam = build_bakeoff_optimizer(m_adam, optimizer_name="adamw", lr=1e-3, weight_decay=0.01)
    assert isinstance(opt_adam, torch.optim.AdamW)

    # 2. Subprocess 1-step Muon update with TRITON_INTERPRET=1 (exact CPU kernel execution)
    probe = """
import json
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch, torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import build_bakeoff_optimizer

torch.manual_seed(0)
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(32, 32, bias=True, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    def forward(self, x):
        return self.q_proj(x) + self.v_proj(x)

model = get_peft_model(TinyNet(), LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], bias="all"))
opt = build_bakeoff_optimizer(model, optimizer_name="muon", lr=5e-2, weight_decay=0.01, ns_use_kernels=False)
sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=0, num_training_steps=4)
x = torch.randn(4, 32, dtype=torch.bfloat16)
target = torch.randn(4, 32, dtype=torch.bfloat16)

before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
# Run 2 steps: PEFT initializes lora_B=0 so step 1 updates lora_B & bias, and step 2 updates lora_A too.
for _ in range(2):
    loss = (model(x) - target).float().pow(2).mean()
    loss.backward()
    opt.step()
    sched.step()
    opt.zero_grad()
after = [p.detach().clone() for p in model.parameters() if p.requires_grad]
diffs = [(a - b).float().abs().max().item() for a, b in zip(after, before)]
assert all(d > 0.0 for d in diffs), f"Expected all trainable LoRA/scalar params to update, got {diffs}"
print("MUON_LORA_STEP_OK")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=False)
    assert res.returncode == 0, f"Muon CPU probe failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "MUON_LORA_STEP_OK" in res.stdout


def test_peft_reference_kl_and_sst_num_prompts(tmp_path: Path):
    """Zero-copy PEFT disable_adapter() reference KL (0.02) and SST max_prompts > 32 both work cleanly on CPU."""

    class _TinyTok(PreTrainedTokenizer):
        def __init__(self):
            self.rows_called = 0
            super().__init__(eos_token="<eos>", pad_token="<pad>", padding_side="right")

        @property
        def vocab_size(self) -> int:
            return 32

        def get_vocab(self) -> dict[str, int]:
            return {"<pad>": 0, "<unk>": 1, "<eos>": 2}

        def _tokenize(self, text: str, **kwargs) -> list[str]:
            return text.split()

        def _convert_token_to_id(self, token: str) -> int:
            return self.get_vocab().get(token, 1)

        def _convert_id_to_token(self, index: int) -> str:
            return {0: "<pad>", 1: "<unk>", 2: "<eos>"}.get(index, f"t{index}")

        def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None):
            return ()

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=1024):
            self.rows_called += len(texts)
            ids = torch.randint(3, 30, (len(texts), 6), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    torch.manual_seed(0)
    base_lm = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
    )
    peft_model = get_peft_model(
        base_lm,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"),
    )
    # Perturb lora_B away from zero so LoRA differs from frozen base reference!
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.fill_(0.25)

    # Test SST guard calibrates beyond the old hardcoded 32-row limit.
    tok = _TinyTok()
    gc_rows = [{"task": "gsm8k", "question": f"q{i}", "answer_text": f"a{i}"} for i in range(45)]
    hooks = _install_thm_b3_sst_lora_guard(peft_model, tok, gc_rows, rank_k=2, max_prompts=40, batch_size=8)
    try:
        assert tok.rows_called == 40
        assert len(hooks) == 4  # double-sided THM-B3: 2 LoRA-A + 2 LoRA-B
    finally:
        for h in hooks:
            h.remove()

    # Test zero-copy PEFT disable_adapter() reference KL on BOTH chunked and full-logits paths.
    dummy_collator = types.SimpleNamespace(builds_teacher_branch=True)
    dummy_ds = datasets.Dataset.from_list([{"input_ids": [3, 4, 5, 6]}])
    ids = torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.long)
    labels = torch.tensor([[-100, -100, 5, 6, 7]], dtype=torch.long)
    t_ids = torch.tensor([[8, 9, 3, 4, 5, 6, 7]], dtype=torch.long)
    t_labels = torch.tensor([[-100, -100, -100, -100, 5, 6, 7]], dtype=torch.long)

    for use_chunked in (True, False):
        peft_model.zero_grad()
        sft_cfg = SFTConfig(
            output_dir=str(tmp_path / f"out_{int(use_chunked)}"),
            per_device_train_batch_size=1,
            max_steps=1,
            report_to="none",
            use_cpu=True,
            bf16=False,
            gradient_checkpointing=False,
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        )
        p_cfg = ParallelismConfig(
            ep_size=1, tp_size=1, cp_size=1, pp_size=1, expert_tp_size=1, use_grouped_gemm=False, bf16_optimizer=False
        )
        trainer = _KernelForgeSelfDistillTrainer(
            model=peft_model,
            args=sft_cfg,
            train_dataset=dummy_ds,
            processing_class=tok,
            peft_config=None,
            data_collator=dummy_collator,
            parallelism_config=p_cfg,
            moe_balancing="none",
            sdpg_loss="reverse_kl",
            sdpg_temperature=1.0,
            sdpg_beta_base=1.0,
            reference_kl_coef=0.02,
            reference_kl_loss="unnormalized_kl",
            confidence_weight_opd=True,
            opd_exclude_eos=True,
            use_chunked_distillation_loss=use_chunked,
        )
        assert trainer._peft_reference_kl is True
        assert trainer.reference_kl_coef == pytest.approx(0.02)

        peft_model.train()
        inputs = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "labels": labels,
            "teacher_input_ids": t_ids,
            "teacher_attention_mask": torch.ones_like(t_ids),
            "teacher_labels": t_labels,
            "confidence_weights": torch.tensor([1.0]),
        }
        loss = trainer.compute_loss(peft_model, inputs)
        assert torch.isfinite(loss) and loss.item() > 0.0
        loss.backward()
        lora_params = [p for n, p in peft_model.named_parameters() if "lora_" in n]
        assert lora_params and all(
            p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in lora_params
        )


def test_eval_kernelforge_kernels_metadata_spills_and_swarm_turn1_refinement():
    """Offline eval reads kernels_metadata spills accurately, and Swarm Turn-1 refines spilling Turn-0 kernels."""
    prob = build_op_dag(seed=707, target_arch="SM89", family="online_softcap_kl_reduction", scale_profile="small")
    bp = prob.recommended_plan
    p0 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=512, num_warps=4, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.PERSISTENT_ROWSWEEP.value,
        }
    )
    p1 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=1024, num_warps=8, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.SPLIT_K_REDUCTION.value,
        }
    )
    p2 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=256, num_warps=4, num_stages=3),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.BLOCK_2D_TILED.value,
        }
    )
    portfolio = StrategistPortfolio(problem_id=prob.problem_id, target_hardware="SM89", plans=[p0, p1, p2])

    code_spilling = CLEAN_TRITON_KERNEL
    code_repaired = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=2048")

    # 1. Direct _extract_n_spills + evaluate_predictions_offline test (NO compiled_kernel key!)
    assert _extract_n_spills({"kernels_metadata": [{"n_spills": 3}, {"n_spills": 2}]}) == 5
    assert _extract_n_spills({"kernels_metadata": [{"n_spills": 0}]}) == 0

    def _spill_then_fix_verifier(payload: dict) -> dict:
        cand = payload["raw_candidate_code"]
        is_fixed = "BLOCK_V=2048" in cand
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "crashed": False,
            "timed_out": False,
            "has_nan_inf": False,
            "candidate_timing": {"median_ms": 0.09 if is_fixed else 0.14},
            "compile_timing": {"median_ms": 0.15},
            "eager_timing": {"median_ms": 1.00},
            "kernels_metadata": (
                [{"kernel_name": "_k_fixed", "n_regs": 48, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}]
                if is_fixed
                else [
                    {"kernel_name": "_k_spill_a", "n_regs": 128, "n_spills": 3, "ptx": {"vec4_load_ratio": 1.0}},
                    {"kernel_name": "_k_spill_b", "n_regs": 128, "n_spills": 2, "ptx": {"vec4_load_ratio": 1.0}},
                ]
            ),
            "privileged_feedback": "<privileged_compiler_feedback arch='SM89'>ok</privileged_compiler_feedback>",
        }

    env = KernelForgeEnvironment(target_arch="SM89", verifier_fn=_spill_then_fix_verifier)
    rows = [{"id": prob.problem_id, "answer": prob.to_dict()}]
    try:
        off_sum, off_recs = evaluate_predictions_offline(env, rows, {prob.problem_id: code_spilling})
        assert off_recs[0]["n_spills"] == 5
        assert off_sum["zero_spill_rate"] == 0.0
        assert "timing_s" in off_sum and "zygote_eval_s" in off_sum["timing_s"]

        # 2. Swarm mode with Turn-1 refinement ON repairs spilling Turn-0 kernel!
        seen_turns: list[str] = []

        def _gen_turn1_fixes(prompts: list[str]) -> list[str]:
            outs = []
            for p in prompts:
                if "[ROLE: PRESCRIBER]" in p:
                    if "[TURN: 0]" in p:
                        seen_turns.append("prescriber_t0")
                        outs.append(f"```json\n{portfolio.to_json()}\n```")
                    else:
                        seen_turns.append("prescriber_t1")
                        outs.append(f"```json\n{p0.to_json()}\n```")
                else:
                    if "[TURN: 0]" in p:
                        seen_turns.append("coder_t0")
                        outs.append(f"```python\n{code_spilling}\n```")
                    else:
                        seen_turns.append("coder_t1")
                        outs.append(f"```python\n{code_repaired}\n```")
            return outs

        swarm_sum, swarm_recs = evaluate_prescriber_coder_mode(
            env, rows, mode="swarm", generate_fn=_gen_turn1_fixes, num_plans=3, swarm_refine_turn1=True
        )
        assert "prescriber_t1" in seen_turns and "coder_t1" in seen_turns
        assert swarm_recs[0]["n_spills"] == 0
        assert swarm_recs[0].get("refined_turn1") is True
        assert swarm_sum["zero_spill_rate"] == 1.0
        assert swarm_sum["turn1_refine_attempted"] == 1
        assert swarm_sum["turn1_refine_improved"] == 1
        assert swarm_sum["prescriber_strict_valid_rate"] == 1.0
        for tk in ("prescriber_gen_s", "coder_gen_s", "zygote_eval_s", "total_s"):
            assert tk in swarm_sum["timing_s"] and swarm_sum["timing_s"][tk] >= 0.0

        # 3. Swarm mode with swarm_refine_turn1=False leaves Turn-0 spills untouched.
        seen_turns.clear()
        no_t1_sum, no_t1_recs = evaluate_prescriber_coder_mode(
            env, rows, mode="swarm", generate_fn=_gen_turn1_fixes, num_plans=3, swarm_refine_turn1=False
        )
        assert "prescriber_t1" not in seen_turns and "coder_t1" not in seen_turns
        assert no_t1_recs[0]["n_spills"] == 5
        assert no_t1_sum["zero_spill_rate"] == 0.0
    finally:
        env.close()


def test_build_coder_scoring_samples_uses_parent_coder_id_and_cli_defaults():
    """build_coder_scoring_samples resolves parent_coder_id safely, and CLI defaults match v2 spec."""
    c0_best = _make_coder(coder_id="t0_plan_0_c0", slot_id="plan_0", turn=0, reward=2.0, code=CLEAN_TRITON_KERNEL)
    c0_alt = _make_coder(
        coder_id="t0_plan_1_c1",
        slot_id="plan_1",
        turn=0,
        reward=1.4,
        code=CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=512"),
    )
    # Turn-1 child explicitly points to c0_alt via parent_coder_id despite c0_best having higher reward!
    c1_child = _make_coder(
        coder_id="t1_custom_c0",
        slot_id="turn1_custom",
        turn=1,
        reward=2.1,
        parent_coder_id="t0_plan_1_c1",
    )
    batch = _make_batch("prob_par", [], [c0_best, c0_alt, c1_child])
    _, _, meta = build_coder_scoring_samples([batch], {})
    child_meta = meta["prob_par_t1_custom_c0"]
    assert child_meta["parent_coder_id"] == "t0_plan_1_c1"
    tool_msg = next(m for m in child_meta["prompt"] if m.get("role") == "tool")
    assert tool_msg["tool_call_id"] == "prob_par_t0_plan_1_c1"

    # Verify CLI defaults for kernelforge_sdpg_bakeoff.py and eval_kernelforge.py
    b_args = bakeoff_parse_args(["--train_dataset", "train.jsonl", "--num_plans", "3", "--output_dir", "/tmp/out"])
    assert b_args.optimizer == "muon"
    assert b_args.learning_rate is None
    assert resolve_learning_rate(b_args.optimizer, b_args.learning_rate) == pytest.approx(4e-4)
    assert resolve_learning_rate("adamw", None) == pytest.approx(8e-5)
    assert resolve_learning_rate("muon", 1.5e-4) == pytest.approx(1.5e-4)
    assert resolve_learning_rate("adamw", 3e-5) == pytest.approx(3e-5)

    # Zero-waste cosine warmup schedule starts at 0.25 * lr on step 0 (NEVER 0.0!) and ramps to 1.0 * lr.
    dummy_p = torch.nn.Parameter(torch.zeros(4))
    dummy_opt = torch.optim.SGD([dummy_p], lr=4e-4)
    sched = build_cosine_schedule_with_nonzero_warmup(dummy_opt, num_training_steps=40, warmup_init_factor=0.25)
    step0_lr = sched.get_last_lr()[0]
    assert step0_lr > 0.0 and step0_lr == pytest.approx(0.25 * 4e-4)
    lrs = [step0_lr]
    for _ in range(4):
        dummy_opt.step()
        sched.step()
        lrs.append(sched.get_last_lr()[0])
    # warmup_steps = max(1, 40 // 10) = 4 -> monotonic linear ramp reaching peak 4e-4 at step 4
    assert lrs[0] < lrs[1] < lrs[2] < lrs[3] < lrs[4]
    assert lrs[4] == pytest.approx(4e-4)
    # Cosine decay decreases monotonically after peak
    dummy_opt.step()
    sched.step()
    assert 0.0 < sched.get_last_lr()[0] < 4e-4

    assert b_args.reference_kl_coef == pytest.approx(0.02)
    assert b_args.confidence_power == pytest.approx(1.0)
    assert b_args.energy_is_keep_frac == pytest.approx(1.0)
    assert b_args.turn1_skip_fast_threshold == pytest.approx(1.30)
    assert b_args.max_cache_len == 7168
    assert b_args.verifier_compile_workers == 4
    assert b_args.sst_num_prompts == 512
    assert b_args.train_micro_batch_size == 2
    assert b_args.use_grouped_gemm is True
    assert b_args.gc_every_n_layers == 1
    assert b_args.turn1_coders_per_parent == 2
    assert b_args.prescriber_think_cap == 256
    assert b_args.prescriber_code_cap == 896
    assert b_args.coder_think_cap == 192
    assert b_args.coder_code_cap == 1728

    # Default caps fit cleanly under PRESCRIBER_GENERATION_PARAMS (1280) and CODER_GENERATION_PARAMS (2048)
    # even with default 1.25x think-cap jitter (int(192 * 1.25) + 1728 + 8 = 1976 <= 2048); raising
    # --coder_think_cap to 288 with 1.25x jitter auto-lifts coder_max_tokens to int(288 * 1.25) + 1728 + 8 = 2096.
    b_cap_no_jitter = bakeoff_parse_args(
        [
            "--train_dataset",
            "train.jsonl",
            "--num_plans",
            "3",
            "--training_think_cap",
            "--no-think_cap_jitter",
            "--output_dir",
            "/tmp/out",
        ]
    )
    assert _resolve_effective_role_max_tokens(b_cap_no_jitter) == (None, None)
    b_cap_default = bakeoff_parse_args(
        ["--train_dataset", "train.jsonl", "--num_plans", "3", "--training_think_cap", "--output_dir", "/tmp/out"]
    )
    assert _resolve_effective_role_max_tokens(b_cap_default) == (None, None)
    b_cap_jitter_lift = bakeoff_parse_args(
        [
            "--train_dataset",
            "train.jsonl",
            "--num_plans",
            "3",
            "--training_think_cap",
            "--coder_think_cap",
            "288",
            "--output_dir",
            "/tmp/out",
        ]
    )
    assert _resolve_effective_role_max_tokens(b_cap_jitter_lift) == (None, int(288 * 1.25) + 1728 + 8)
    b_cap_custom = bakeoff_parse_args(
        [
            "--train_dataset",
            "train.jsonl",
            "--num_plans",
            "3",
            "--training_think_cap",
            "--prescriber_think_cap",
            "384",
            "--prescriber_code_cap",
            "1024",
            "--coder_think_cap",
            "512",
            "--coder_code_cap",
            "1792",
            "--output_dir",
            "/tmp/out",
        ]
    )
    eff_p, eff_c = _resolve_effective_role_max_tokens(b_cap_custom)
    assert eff_p is not None and eff_p >= 384 + 1024 + 3
    assert eff_c is not None and eff_c >= 512 + 1792 + 3

    e_args = eval_parse_args(["--dataset", "eval.jsonl", "--mode", "swarm"])
    assert e_args.swarm_refine_turn1 is True


def test_pretrain_rollout_telemetry_flushes_before_training(tmp_path: Path):
    """round_{r}_rollout_summary.json, round_{r}_train.jsonl, and all_train_trajectories.jsonl flush before trainer.train()."""
    prescribers = [
        _make_prescriber(prescriber_id="t0_p0", slot_id="plan_0", turn=0, sdpg_gate=1, advantage=0.9),
        _make_prescriber(
            prescriber_id="t1_p0", slot_id="turn1_plan_0", turn=1, sdpg_gate=0, advantage=-0.3, raw_json_valid=False
        ),
    ]
    coders = [
        _make_coder(coder_id="t0_c0", slot_id="plan_0", turn=0, sdpg_gate=1, advantage=0.9, correctness_passed=True),
        _make_coder(
            coder_id="t0_c1",
            slot_id="NULL_PLAN",
            turn=0,
            sdpg_gate=0,
            advantage=-0.5,
            correctness_passed=False,
            reward=-0.5,
        ),
    ]
    batch = _make_batch("prob_flush", prescribers, coders)
    round_rows, round_trajs, r_stats = batches_to_self_distill_rows([batch], {}, num_plans=3)

    assert "prescriber_output_length_stats" in r_stats
    p_len = r_stats["prescriber_output_length_stats"]
    assert p_len["overall"]["count"] == 2
    assert p_len["turn0"]["count"] == 1 and p_len["turn1"]["count"] == 1
    assert p_len["turn0"]["parse_rate"] == pytest.approx(1.0)
    assert p_len["turn1"]["parse_rate"] == pytest.approx(0.0)

    tok_eff = {
        "prescriber": {"mean_gen_tokens": 512.0, "eos_stop_rate": 1.0},
        "coder": {"mean_gen_tokens": 1200.0, "eos_stop_rate": 0.9},
    }
    summary_path = flush_pretrain_rollout_telemetry(
        tmp_path,
        0,
        round_rows=round_rows,
        all_trajectories=round_trajs,
        r_stats=r_stats,
        round_tok_eff=tok_eff,
        encoded_rows=len(round_rows),
    )

    assert summary_path == tmp_path / "round_0_rollout_summary.json"
    assert summary_path.is_file()
    assert (tmp_path / "round_0_train.jsonl").is_file()
    assert (tmp_path / "all_train_trajectories.jsonl").is_file()

    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved["stage"] == "pre_train"
    assert saved["round"] == 0
    assert saved["encoded_rows"] == len(round_rows)
    assert saved["token_efficiency"] == tok_eff
    assert saved["prescriber_parse_rate"] == pytest.approx(0.5)
    assert saved["per_slot_coder_pass_rates"] == {"NULL_PLAN": 0.0, "plan_0": 1.0}
    assert saved["prescriber_output_length_stats"]["turn0"]["mean_chars"] > 0

    traj_lines = [
        line
        for line in (tmp_path / "all_train_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(traj_lines) == len(round_trajs) == 2


def test_build_bakeoff_optimizer_down_proj_stability_law():
    """build_bakeoff_optimizer enforces Looped-Core down_proj stability law for both AdamW and Muon."""

    class _DummyLoopedCore(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 8, bias=False)
            self.mlp_message_gate = torch.nn.ModuleDict(
                {
                    "down_proj": torch.nn.Linear(8, 8, bias=False),
                    "forget_gate_proj": torch.nn.Linear(8, 8, bias=False),
                }
            )

    # 1. Zero-LR down_proj (down_proj_lr_mult=0.0, keeping requires_grad=True for PEFT verify_adapters_trainable!)
    m_adam = _DummyLoopedCore()
    opt_adam = build_bakeoff_optimizer(
        m_adam, optimizer_name="adamw", lr=1e-3, down_proj_lr_mult=0.0, loop_gate_lr_mult=0.25
    )
    assert m_adam.mlp_message_gate["down_proj"].weight.requires_grad is True
    assert m_adam.mlp_message_gate["forget_gate_proj"].weight.requires_grad is True
    lrs = sorted(g["lr"] for g in opt_adam.param_groups)
    assert lrs == pytest.approx([0.0, 2.5e-4, 1e-3])

    # 2. Split per-group LR cleanly under scale-invariant Muon (0.05 on down_proj, 0.25 on loop_gate)
    m_muon = _DummyLoopedCore()
    opt_muon = build_bakeoff_optimizer(
        m_muon,
        optimizer_name="muon",
        lr=1e-3,
        ns_use_kernels=False,
        down_proj_lr_mult=0.05,
        loop_gate_lr_mult=0.25,
    )
    muon_lrs = sorted(g["lr"] for g in opt_muon.param_groups)
    assert muon_lrs == pytest.approx([5e-5, 2.5e-4, 1e-3])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
