#!/usr/bin/env python
"""CPU verification tests for V7.0-MVP (v2.1 Locked) reward, seed harvester, trainer, and eval upgrades."""

from __future__ import annotations

import json
import math
import types
from pathlib import Path
from typing import Any

import datasets
import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.data.collators.self_distill import _checked_confidences
from halo.environments.tasks.kernelforge.environment import (
    CODER_LOSS_WEIGHT,
    CoderOutcome,
    KernelForgeEnvironment,
    PrescriberCoderRolloutBatch,
    _worker_telemetry_flags,
    format_coder_mode_a_prompt,
)
from halo.environments.tasks.kernelforge.v7_reward import (
    MIN_NOISE_FLOOR_LOG2,
    apply_sign_safe_eff_multiplier,
    compute_complexity_eff_multiplier,
    compute_paired_noise_floor,
    compute_v7_refine_reward,
    count_reference_ops,
    normalized_code_ast_hash,
)
from scripts.environments.inference.eval_kernelforge import (
    _aggregate_seed_summaries,
    evaluate_prescriber_coder_mode,
    format_gate4_summary,
    summarize_dual_ring1,
)
from scripts.environments.inference.local_hf_generator import LocalInklingGenerator
from scripts.environments.preparation.harvest_mode_a_seeds import (
    harvest_mode_a_seeds,
    is_cublas_bound_fp32_gemm,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    batches_to_self_distill_rows,
    collect_mode_a_batches,
    compute_thm_b3_sst_subspaces,
    format_step0_debug_report,
    normalize_confidence_per_mode,
    role_stratified_energy_is_subsample,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import parse_args as bakeoff_parse_args

SEED_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k_seed(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, val * 2.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        _k_seed[(triton.cdiv(x.numel(), 128),)](x, y, x.numel(), BLOCK=128)
        return y
"""

SEED_KERNEL_COSMETIC_COPY = '''import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k_seed(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    """Added docstring and renamed local variables only."""
    # Trivial comment edit
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    v = tl.load(x_ptr + idx, mask=m, other=0.0)
    tl.store(y_ptr + idx, v * 2.0, mask=m)

class ModelNew(nn.Module):
    """Copy with formatting tweaks."""
    def forward(self, x):
        out = torch.empty_like(x)
        _k_seed[(triton.cdiv(x.numel(), 128),)](x, out, x.numel(), BLOCK=128)
        return out
'''

IMPROVED_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k_fast(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, val * 2.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        _k_fast[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), BLOCK=1024, num_warps=8)
        return y
"""

REF_PYTORCH_CODE = """import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def forward(self, x):
        h = F.silu(x) + x
        m = h.mean(dim=-1, keepdim=True)
        return (h - m) * 2.0
"""


# ---------------------------------------------------------------------------
# 1. V7.0-MVP (v2.1) Copy-Proof & Noise-Proof Reward Math Invariants
# ---------------------------------------------------------------------------


def test_normalized_code_ast_hash_catches_cosmetic_copies_and_keeps_real_edits_distinct() -> None:
    h_seed = normalized_code_ast_hash(SEED_KERNEL)
    h_copy = normalized_code_ast_hash(SEED_KERNEL_COSMETIC_COPY)
    h_fast = normalized_code_ast_hash(IMPROVED_KERNEL)
    assert h_seed == h_copy, "Cosmetic copy (comments/docstrings/whitespace/local renames) must match seed AST hash"
    assert h_seed != h_fast, "Changed BLOCK size / num_warps / kernel name must produce a distinct AST hash"
    # SyntaxError fallback must be deterministic and comment/whitespace-invariant.
    assert normalized_code_ast_hash("def broken(:\n  # c1\n  x = 1") == normalized_code_ast_hash(
        "def broken(: x = 1 # c2"
    )


def test_paired_noise_floor_formula_and_dead_zone() -> None:
    # Tight 15-pair jitter around +2% (< 3% noise floor log2(1/0.97) ~= 0.04394).
    small_d = [math.log2(1.02)] * 15
    med, d_noise = compute_paired_noise_floor(small_d)
    assert math.isclose(med, math.log2(1.02), rel_tol=1e-6)
    assert math.isclose(d_noise, MIN_NOISE_FLOOR_LOG2, rel_tol=1e-6)
    assert med - d_noise < 0.0

    # High-variance pairs expand delta_noise strictly above log2(1/0.97).
    noisy_d = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    med_n, d_noise_n = compute_paired_noise_floor(noisy_d)
    assert d_noise_n > MIN_NOISE_FLOOR_LOG2
    assert math.isclose(med_n, 0.12, rel_tol=1e-6)


def test_v7_refine_reward_failure_codes_and_ast_copy_penalty() -> None:
    r_ast = compute_v7_refine_reward(ast_passed=False, correctness_passed=False)
    assert r_ast.r_refine == -1.0 and r_ast.g_rel == 0.0 and not r_ast.sdpg_gate

    r_crash = compute_v7_refine_reward(ast_passed=True, correctness_passed=False, crashed=True)
    assert r_crash.r_refine == -0.50 and r_crash.g_rel == 0.0 and not r_crash.sdpg_gate

    r_inc = compute_v7_refine_reward(ast_passed=True, correctness_passed=False)
    assert r_inc.r_refine == -0.25 and r_inc.g_rel == 0.0 and not r_inc.sdpg_gate

    r_copy = compute_v7_refine_reward(
        ast_passed=True,
        correctness_passed=True,
        cand_code=SEED_KERNEL_COSMETIC_COPY,
        seed_code=SEED_KERNEL,
        paired_log2_speedups=[0.5] * 15,
        speedup_vs_base=1.5,
        seed_speedup_vs_base=1.2,
        n_spills=0,
        has_v4_ld=True,
        advantage=1.0,
    )
    assert r_copy.is_ast_copy is True
    assert r_copy.r_refine == -0.05
    assert r_copy.g_rel == 0.0
    assert r_copy.sdpg_gate is False


def test_v7_refine_reward_zero_inherited_leakage_when_g_rel_zero() -> None:
    """Patch #13: On a 1.20x seed, a non-copy passing edit inside the noise dead-zone gets flat 0.20 (no inherited bonus)."""
    bd = compute_v7_refine_reward(
        ast_passed=True,
        correctness_passed=True,
        cand_code=IMPROVED_KERNEL,
        seed_code=SEED_KERNEL,
        paired_log2_speedups=[0.01] * 15,  # below log2(1/0.97) ~= 0.04394 -> g_rel == 0
        speedup_vs_base=1.21,
        seed_speedup_vs_base=1.20,
        s_min_cand=1.21,
        s_min_seed=1.20,
        hbm_ref_bytes=10_000_000,
        hbm_cand_bytes=5_000_000,
        n_spills=0,
        has_v4_ld=True,
        advantage=0.9,
    )
    assert bd.g_rel == 0.0
    assert bd.g_speed == 0.0
    assert bd.b_shape == 0.0
    assert bd.b_hbm == 0.0
    assert bd.b_hw == 0.0
    assert bd.r_refine == 0.20
    assert bd.sdpg_gate is False


def test_v7_refine_reward_kills_slow_seed_inversion_and_enforces_regression_guard() -> None:
    # 1.25x -> 1.67x vs 0.33x -> 0.44x (same ~1.336x relative gain, but faster absolute regime pays strictly more).
    d_rel = [math.log2(1.336)] * 15
    fast_regime = compute_v7_refine_reward(
        ast_passed=True,
        correctness_passed=True,
        cand_code=IMPROVED_KERNEL,
        seed_code=SEED_KERNEL,
        paired_log2_speedups=d_rel,
        speedup_vs_base=1.67,
        seed_speedup_vs_base=1.25,
        s_min_cand=1.50,
        s_min_seed=1.20,
        hbm_ref_bytes=10_000_000,
        hbm_cand_bytes=5_000_000,
        n_spills=0,
        has_v4_ld=True,
        advantage=0.5,
    )
    slow_regime = compute_v7_refine_reward(
        ast_passed=True,
        correctness_passed=True,
        cand_code=IMPROVED_KERNEL,
        seed_code=SEED_KERNEL,
        paired_log2_speedups=d_rel,
        speedup_vs_base=0.44,
        seed_speedup_vs_base=0.33,
        s_min_cand=0.44,
        s_min_seed=0.33,
        hbm_ref_bytes=10_000_000,
        hbm_cand_bytes=5_000_000,
        n_spills=0,
        has_v4_ld=True,
        advantage=0.5,
    )
    assert fast_regime.g_speed > slow_regime.g_speed
    assert fast_regime.b_hbm > 0.0
    assert math.isclose(fast_regime.b_hw, 0.15, abs_tol=1e-6)
    assert fast_regime.sdpg_gate is True

    # Worst-shape regression halves G_speed (rho_reg = 0.5) and zeroes B_hbm.
    regressed = compute_v7_refine_reward(
        ast_passed=True,
        correctness_passed=True,
        cand_code=IMPROVED_KERNEL,
        seed_code=SEED_KERNEL,
        paired_log2_speedups=d_rel,
        speedup_vs_base=1.67,
        seed_speedup_vs_base=1.25,
        s_min_cand=0.80,
        s_min_seed=1.20,
        hbm_ref_bytes=10_000_000,
        hbm_cand_bytes=5_000_000,
        n_spills=0,
        has_v4_ld=True,
        advantage=0.5,
    )
    assert regressed.rho_reg == 0.5
    assert math.isclose(regressed.g_speed, 0.5 * fast_regime.g_speed, abs_tol=1e-5)
    assert regressed.b_hbm == 0.0


def test_complexity_eff_multiplier_and_sign_safety_on_negative_rewards() -> None:
    n_ops = count_reference_ops(REF_PYTORCH_CODE)
    assert n_ops >= 4  # silu, +, mean, -, *

    # Check exact L_target shifts across Mode C, Mode A (+80), Mode B (+180).
    m_c_short = compute_complexity_eff_multiplier(4, 200, mode="C")  # L_target = 240
    m_c_long = compute_complexity_eff_multiplier(4, 720, mode="C")  # ratio = 3.0 -> 1.15 - 0.70 = 0.45 -> clip 0.70
    m_a_mid = compute_complexity_eff_multiplier(4, 320, mode="A")  # L_target = 320 -> ratio=1.0 -> 1.15
    m_b_mid = compute_complexity_eff_multiplier(4, 420, mode="B")  # L_target = 420 -> ratio=1.0 -> 1.15
    assert math.isclose(m_c_short, 1.15, abs_tol=1e-6)
    assert math.isclose(m_c_long, 0.70, abs_tol=1e-6)
    assert math.isclose(m_a_mid, 1.15, abs_tol=1e-6)
    assert math.isclose(m_b_mid, 1.15, abs_tol=1e-6)

    # Patch #14: Sign-safety on negative crash/failure rewards!
    assert apply_sign_safe_eff_multiplier(-0.50, 1.15) == -0.50
    assert apply_sign_safe_eff_multiplier(-0.50, 0.70) == -0.50
    assert apply_sign_safe_eff_multiplier(-0.05, 1.15) == -0.05
    assert apply_sign_safe_eff_multiplier(0.0, 1.15) == 0.0
    assert math.isclose(apply_sign_safe_eff_multiplier(1.20, 0.70), 0.84, abs_tol=1e-6)

    # End-to-end crash inside compute_v7_refine_reward: verbose crash MUST NOT beat concise crash!
    crash_concise = compute_v7_refine_reward(
        ast_passed=True, correctness_passed=False, crashed=True, n_ops=4, think_tokens=50, mode="A"
    )
    crash_verbose = compute_v7_refine_reward(
        ast_passed=True, correctness_passed=False, crashed=True, n_ops=4, think_tokens=2000, mode="A"
    )
    assert crash_concise.r_final == crash_verbose.r_final == -0.50


# ---------------------------------------------------------------------------
# 2. Mode A Seed Harvester Filters & 0/0/0 Overlap Enforcement
# ---------------------------------------------------------------------------


def test_seed_harvester_filters_fp32_gemms_and_enforces_zero_eval_overlap(tmp_path: Path) -> None:
    assert is_cublas_bound_fp32_gemm(
        family="swizzled_gemm_residual_epilogue", bottleneck_class="grouped_gemm_epilogue", dtype="float32"
    )
    assert not is_cublas_bound_fp32_gemm(
        family="swizzled_gemm_residual_epilogue", bottleneck_class="grouped_gemm_epilogue", dtype="bfloat16"
    )
    assert not is_cublas_bound_fp32_gemm(
        family="fused_rope_qk_norm_scale", bottleneck_class="memory_bound_fusion", dtype="float32"
    )

    eval_path = tmp_path / "ring2_eval.jsonl"
    eval_path.write_text(
        json.dumps(
            {
                "id": "dag_fused_rope_qk_norm_scale_s999",
                "seed": 999,
                "answer": {
                    "problem_id": "dag_fused_rope_qk_norm_scale_s999",
                    "seed": 999,
                    "reference_code": "class Model(nn.Module):\n    def forward(self, x):\n        return x + 99\n",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    spec_path = tmp_path / "train_specs.jsonl"
    spec_rows = [
        {
            "id": "dag_fused_rope_qk_norm_scale_s101",
            "family": "fused_rope_qk_norm_scale",
            "bottleneck_class": "memory_bound_fusion",
            "dtype": "float32",
            "seed": 101,
            "reference_code": REF_PYTORCH_CODE,
        },
        {
            "id": "dag_swizzled_gemm_residual_epilogue_s102",
            "family": "swizzled_gemm_residual_epilogue",
            "bottleneck_class": "grouped_gemm_epilogue",
            "dtype": "float32",
            "seed": 102,
            "reference_code": REF_PYTORCH_CODE,
        },
        {
            "id": "dag_swizzled_gemm_residual_epilogue_s103",
            "family": "swizzled_gemm_residual_epilogue",
            "bottleneck_class": "grouped_gemm_epilogue",
            "dtype": "bfloat16",
            "seed": 103,
            "reference_code": REF_PYTORCH_CODE,
        },
    ]
    spec_path.write_text("\n".join(json.dumps(r) for r in spec_rows) + "\n", encoding="utf-8")

    def _rollout(pid: str, speedup: float, spills: int, code: str) -> dict[str, Any]:
        return {
            "id": f"{pid}_t0_c0",
            "problem_id": pid,
            "role": "coder",
            "correctness_passed": True,
            "ast_passed": True,
            "speedup_vs_compile": speedup,
            "n_spills": spills,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"```python\n{REF_PYTORCH_CODE}\n```\n\n[ROLE: CODER]"},
                {"role": "assistant", "content": f"```python\n{code}\n```"},
            ],
            "solution": f"<privileged_compiler_feedback arch='SM90'>\ntiming_ms: candidate=0.10 compile=0.08 speedup_vs_compile={speedup:.3f}x\nkernel=_k regs=32 spills={spills} ptx[ld_v4=6,vec4_ratio=1.00]\n</privileged_compiler_feedback>",
        }

    rollout_path = tmp_path / "round_0_train.jsonl"
    rollouts = [
        _rollout("dag_fused_rope_qk_norm_scale_s999", 0.80, 0, SEED_KERNEL),  # eval overlap -> rejected
        _rollout("dag_swizzled_gemm_residual_epilogue_s102", 0.44, 0, SEED_KERNEL),  # FP32 GEMM -> filtered
        _rollout("dag_swizzled_gemm_residual_epilogue_s103", 0.85, 4, SEED_KERNEL),  # BF16 GEMM spilling -> kept
        _rollout("dag_fused_rope_qk_norm_scale_s101", 0.90, 0, SEED_KERNEL),  # slow passing -> kept
        _rollout("dag_fused_rope_qk_norm_scale_s101", 0.90, 0, SEED_KERNEL_COSMETIC_COPY),  # AST dup -> deduped
        _rollout("dag_fused_rope_qk_norm_scale_s101", 1.80, 0, IMPROVED_KERNEL),  # already fast -> rejected
    ]
    rollout_path.write_text("\n".join(json.dumps(r) for r in rollouts) + "\n", encoding="utf-8")

    harvested, summary = harvest_mode_a_seeds([rollout_path], eval_paths=[eval_path], spec_paths=[spec_path])
    assert len(harvested) == 2
    assert summary["eval_overlap"] == {"problem_id": 0, "seed": 0, "ref_hash": 0}
    assert summary["rejected_counts"]["cublas_fp32_gemm_filtered"] == 1
    assert summary["rejected_counts"]["eval_id_overlap"] == 1
    assert all(r["seed_ptx_summary"]["vec4_load_ratio"] == 1.0 for r in harvested)


# ---------------------------------------------------------------------------
# 3. Trainer V7.0-MVP Upgrades: Per-Mode Norm, (Mode, Role) Energy-IS, SST disable_adapter(), StaticCache
# ---------------------------------------------------------------------------


def test_per_mode_confidence_normalization_prevents_mode_starvation() -> None:
    rows = [
        {"id": "a1", "task_mode": "mode_a", "confidence": 0.2, "sft_weight": 1.0},
        {"id": "a2", "task_mode": "mode_a", "confidence": 0.6, "sft_weight": 1.0},
        {"id": "c1", "task_mode": "mode_c", "confidence": 4.0, "sft_weight": 1.0},
        {"id": "c2", "task_mode": "mode_c", "confidence": 12.0, "sft_weight": 1.0},
        {"id": "l1", "task_mode": "mode_c", "confidence": 0.0, "sft_weight": 0.0},
    ]
    normalize_confidence_per_mode(rows)
    active_confs = [r["confidence"] for r in rows if r["sft_weight"] > 0.0]
    assert all(0.0 < c <= 1.0 for c in active_confs)
    checked = _checked_confidences(datasets.Dataset.from_list(rows), "confidence")
    assert checked.numel() == len(rows)
    mean_a = sum(r["confidence"] for r in rows if r["task_mode"] == "mode_a") / 2.0
    mean_c = sum(r["confidence"] for r in rows if r["task_mode"] == "mode_c" and r["sft_weight"] > 0.0) / 2.0
    assert math.isclose(mean_a, mean_c, abs_tol=1e-5)
    assert math.isclose(rows[1]["confidence"] / rows[0]["confidence"], 3.0, rel_tol=1e-4)
    assert math.isclose(rows[3]["confidence"] / rows[2]["confidence"], 3.0, rel_tol=1e-4)
    assert rows[-1]["confidence"] == 0.0


def test_mode_role_stratified_energy_is_subsampling() -> None:
    rows: list[dict[str, Any]] = []
    for i in range(10):
        rows.append(
            {
                "id": f"ma_c_{i}",
                "task_mode": "mode_a",
                "role": "coder",
                "advantage": 0.1 + 0.1 * i,
                "confidence": 1.0,
                "pair_role": 0,
            }
        )
    for i in range(10):
        rows.append(
            {
                "id": f"mc_c_{i}",
                "task_mode": "mode_c",
                "role": "coder",
                "advantage": 0.1 + 0.1 * i,
                "confidence": 1.0,
                "pair_role": 0,
            }
        )
    for i in range(6):
        rows.append(
            {
                "id": f"mc_p_{i}",
                "task_mode": "mode_c",
                "role": "prescriber",
                "advantage": 0.1 + 0.1 * i,
                "confidence": 1.0,
                "pair_role": 0,
            }
        )

    kept, stats = role_stratified_energy_is_subsample(rows, keep_frac=0.5, min_rows_per_role=2, seed=42)
    assert not stats["bypassed"]
    assert "by_mode_role" in stats
    assert stats["by_mode_role"]["mode_a:coder"] == {"input": 10, "kept": 5}
    assert stats["by_mode_role"]["mode_c:coder"] == {"input": 10, "kept": 5}
    assert stats["by_mode_role"]["mode_c:prescriber"] == {"input": 6, "kept": 3}
    assert len(kept) == 13


def test_v7_batches_to_self_distill_rows_enforces_strict_gate_and_tier_multiplier() -> None:
    def _mode_a_coder(cid: str, *, adv: float, g_rel: float, is_copy: bool = False) -> CoderOutcome:
        return CoderOutcome(
            coder_id=cid,
            slot_id="mode_a_NULL_PLAN",
            turn=0,
            layout_family="mode_a_seed_to_speed",
            norm_group=("dag_test_s1", "coder", 0),
            loss_weight=CODER_LOSS_WEIGHT,
            student_prompt=format_coder_mode_a_prompt("PREFIX", SEED_KERNEL),
            teacher_prompt="PREFIX\n<privileged_compiler_feedback>ok</privileged_compiler_feedback>\n[ROLE: CODER]",
            completion=f"```python\n{IMPROVED_KERNEL}\n```",
            code=IMPROVED_KERNEL,
            reward=1.0,
            advantage=adv,
            sdpg_gate=1,
            is_null_plan=True,
            verification={"ast_passed": True, "correctness_passed": True, "kernels_metadata": [{"n_spills": 0}]},
            reward_breakdown={"speedup_vs_compile": 0.90, "g_rel": g_rel, "is_ast_copy": is_copy, "m_eff": 1.15},
            summary_flags={"task_mode": "mode_a", "n_ops": 5},
        )

    batch_a = PrescriberCoderRolloutBatch(
        problem_id="dag_test_s1",
        shared_prefix="PREFIX",
        mode="mode_a",
        null_plan_mean_reward=0.5,
        null_plan_best_reward=1.0,
        compile_baseline_reward=0.2,
        best_turn0_code=SEED_KERNEL,
        best_turn0_reward=0.5,
        diag_0="seed",
        turn1_parent_codes=[SEED_KERNEL],
        turn1_parent_rewards=[0.5],
        turn0_swarm_table_xml="",
        turn1_swarm_table_xml=None,
        prescribers=[],
        coders=[
            _mode_a_coder("c_win", adv=0.8, g_rel=0.6),
            _mode_a_coder("c_zero_g", adv=0.4, g_rel=0.0),  # MUST be rejected by strict gate!
            _mode_a_coder("c_copy", adv=0.4, g_rel=0.5, is_copy=True),  # MUST be rejected!
        ],
        metrics={},
    )
    selected, _, stats = batches_to_self_distill_rows(
        [batch_a],
        {},
        num_plans=3,
        enable_dpo_pairs=True,
        concise_dpo=True,  # Must be forced OFF by v7_refine_reward=True
        v7_refine_reward=True,
    )
    assert len(selected) == 1
    assert selected[0]["id"] == "dag_test_s1_c_win"
    assert selected[0]["task_mode"] == "mode_a"
    assert math.isclose(selected[0]["speed_tier_multiplier"], 1.0 + 0.75 * 0.6, abs_tol=1e-6)
    assert math.isclose(selected[0]["confidence"], 1.0, abs_tol=1e-6)  # per-mode normalized to mean 1.0
    assert stats["concise_dpo_pairs_created"] == 0
    assert stats["v7_refine"]["ast_copy_rejected"] == 1
    assert stats["v7_refine"]["zero_g_rel_rejected"] == 1

    # CLI flag parse_args forces concise_dpo=False and concise_rc_bonus=1.0 when --v7_refine_reward is set.
    args = bakeoff_parse_args(
        [
            "--train_dataset",
            "dummy.jsonl",
            "--num_plans",
            "3",
            "--output_dir",
            "/tmp/out",
            "--v7_refine_reward",
            "--print_step0_debug",
        ]
    )
    assert args.v7_refine_reward is True
    assert args.concise_dpo is False
    assert args.concise_rc_bonus == 1.0
    assert args.print_step0_debug is True


def test_collect_mode_a_batches_end_to_end_copy_vs_improved() -> None:
    class _FakeEnv:
        target_arch = "SM90"

        def verify_source_for_spec(self, spec: dict[str, Any], code: str) -> dict[str, Any]:
            is_fast = "1024" in code
            cand_ms = 0.06 if is_fast else 0.10
            return {
                "ast_passed": True,
                "correctness_passed": True,
                "crashed": False,
                "timed_out": False,
                "candidate_timing": {"median_ms": cand_ms},
                "compile_timing": {"median_ms": 0.08},
                "eager_timing": {"median_ms": 0.12},
                "paired_log2_speedups": [math.log2(0.10 / cand_ms)] * 15,
                "kernels_metadata": [{"n_spills": 0, "ptx": {"ld_global_v4_count": 4, "vec4_load_ratio": 1.0}}],
                "privileged_feedback": "<privileged_compiler_feedback arch='SM90'>ok</privileged_compiler_feedback>",
            }

        def _compute_breakdown_from_result(self, spec: dict[str, Any], ver: dict[str, Any]) -> dict[str, Any]:
            cand_ms = ver["candidate_timing"]["median_ms"]
            sp = 0.08 / cand_ms
            return {"reward": 1.0, "speedup_vs_compile": sp, "fast_1_0": sp >= 1.0, "fast_1_2": sp >= 1.2}

    seed_rec = {
        "seed_id": "seed_test_1",
        "problem_id": "dag_fused_rope_qk_norm_scale_s42",
        "family": "fused_rope_qk_norm_scale",
        "reference_code": REF_PYTORCH_CODE,
        "shared_prefix": f"```python\n{REF_PYTORCH_CODE}\n```",
        "seed_code": SEED_KERNEL,
        "seed_speedup_vs_compile": 0.80,
        "seed_n_spills": 0,
        "seed_reward": 0.50,
        "n_ops": 5,
    }
    replies = [f"```python\n{SEED_KERNEL_COSMETIC_COPY}\n```", f"```python\n{IMPROVED_KERNEL}\n```"]
    batches = collect_mode_a_batches(
        _FakeEnv(), [seed_rec], lambda prompts: replies[: len(prompts)], coders_per_seed=2, use_v7_reward=True
    )
    assert len(batches) == 1
    b = batches[0]
    assert b.mode == "mode_a"
    assert "[MODE: SEED_TO_SPEED]" in b.coders[0].student_prompt
    copy_c, fast_c = b.coders[0], b.coders[1]
    assert copy_c.reward == -0.05 and copy_c.sdpg_gate == 0
    assert fast_c.reward > 0.20 and fast_c.sdpg_gate == 1
    assert fast_c.norm_group == ("dag_fused_rope_qk_norm_scale_s42", "mode_a", "coder", 0)


def test_sst_subspaces_anchored_to_base_via_disable_adapter() -> None:
    """THM-B3 SST calibration MUST anchor V_k to Base activations via disable_adapter() even with huge LoRA weights."""
    torch.manual_seed(7)

    class _TwoLayerLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 32)
            self.l1 = nn.Linear(32, 32, bias=False)
            self.l2 = nn.Linear(32, 32, bias=False)
            self.config = types.SimpleNamespace(use_cache=True)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            h = torch.relu(self.l1(self.embed(input_ids)))
            return self.l2(h)

    class _Tok:
        padding_side = "right"

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=1024):
            ids = torch.tensor([[1 + (i + j) % 20 for j in range(6)] for i in range(len(texts))], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    base = _TwoLayerLM()
    peft_model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["l1", "l2"], bias="none"))
    rows = [{"prompt": f"p{i}"} for i in range(8)]

    subs_fresh = compute_thm_b3_sst_subspaces(peft_model, _Tok(), rows, rank_k=4, batch_size=4, project_weights=False)
    assert len(subs_fresh) == 4

    # Perturb LoRA-A and LoRA-B on l1 violently (simulating resumed trained adapter weights that would drift l2 inputs!).
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_" in name:
                p.fill_(15.0)

    subs_resumed = compute_thm_b3_sst_subspaces(
        peft_model, _Tok(), rows, rank_k=4, batch_size=4, project_weights=False
    )
    assert len(subs_resumed) == 4
    for (_, (u_fresh, v_fresh)), (_, (u_res, v_res)) in zip(subs_fresh.items(), subs_resumed.items(), strict=True):
        if v_fresh.shape[1] > 0:
            proj_diff = (v_fresh @ v_fresh.T - v_res @ v_res.T).abs().max().item()
            assert proj_diff < 1e-5, f"Trained LoRA weights drifted SST V_k subspace (diff={proj_diff:.3e})!"
        if u_fresh.shape[1] > 0:
            proj_diff_u = (u_fresh @ u_fresh.T - u_res @ u_res.T).abs().max().item()
            assert proj_diff_u < 1e-5, f"Trained LoRA weights drifted SST U_k subspace (diff={proj_diff_u:.3e})!"


def test_static_cache_teardown_and_step0_debug_report() -> None:
    class _DummyCache:
        def __init__(self) -> None:
            self.was_reset = False

        def reset(self) -> None:
            self.was_reset = True

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self._cache = _DummyCache()

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 1

        def convert_tokens_to_ids(self, tok: str) -> int:
            return -1

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(f"tok{i}" for i in ids)

    dm = _DummyModel()
    cache_ref = dm._cache
    gen = LocalInklingGenerator(dm, _DummyTok())
    n_rel = gen.release_decode_caches()
    assert n_rel >= 1
    assert cache_ref.was_reset is True
    assert not hasattr(dm, "_cache")

    ds = [
        {
            "input_ids": [2, 3, 4, 5],
            "labels": [-100, -100, 4, 5],
            "confidence": 1.0,
            "opd_weight": 1.0,
            "sft_weight": 1.0,
            "pair_role": 0,
        }
    ]
    raw = [
        {
            "id": "r0",
            "task_mode": "mode_a",
            "role": "coder",
            "turn": 0,
            "advantage": 0.75,
            "sdpg_gate": 1,
            "confidence": 1.0,
            "loss_weight": 1.0,
        }
    ]
    rep = format_step0_debug_report(ds, raw, _DummyTok())
    assert "STEP-0 TRAINING BATCH DEBUG INSPECTION" in rep
    assert "(mode_a, coder)" in rep
    assert "labels!=-100_count=2" in rep
    assert "tok4 tok5" in rep


# ---------------------------------------------------------------------------
# 4. Speed-Triggered Turn-1 Monotonicity, Dual Ring-1, and Gate #4 Summary
# ---------------------------------------------------------------------------


def test_speed_triggered_turn1_flags_and_strict_monotonicity() -> None:
    healthy_slow_ver = {
        "ast_passed": True,
        "correctness_passed": True,
        "crashed": False,
        "timed_out": False,
        "kernels_metadata": [{"n_spills": 0, "n_regs": 32, "ptx": {"vec4_load_ratio": 1.0}}],
    }
    # Backward compat default threshold=0.0 does NOT trigger repair on 0.90x healthy pass.
    need_default, _ = _worker_telemetry_flags(
        healthy_slow_ver, "SM90", speed_repair_threshold=0.0, speedup_vs_compile=0.90
    )
    assert need_default is False

    # Opt-in threshold=1.15 triggers on 0.90x, does NOT trigger on 1.25x.
    need_slow, flags_slow = _worker_telemetry_flags(
        healthy_slow_ver, "SM90", speed_repair_threshold=1.15, speedup_vs_compile=0.90
    )
    assert need_slow is True
    assert flags_slow["below_speed_threshold"] is True
    assert flags_slow["bottleneck_regime"] == "slow_vs_compile"

    need_fast, _ = _worker_telemetry_flags(
        healthy_slow_ver, "SM90", speed_repair_threshold=1.15, speedup_vs_compile=1.25
    )
    assert need_fast is False

    # End-to-end Swarm monotonicity test across 3 problems:
    # p_fail: Turn-0 0.90x -> Turn-1 fails correctness -> MUST keep Turn-0 0.90x!
    # p_slower: Turn-0 0.90x -> Turn-1 passes at 0.75x -> MUST keep Turn-0 0.90x!
    # p_faster: Turn-0 0.90x -> Turn-1 passes at 1.35x -> MUST promote Turn-1 1.35x!
    class _MonoEnv(KernelForgeEnvironment):
        def __init__(self) -> None:
            self.target_arch = "SM90"
            self.solve_speedup_threshold = 1.0

        def verify_source_for_spec(self, spec: dict[str, Any], code: str) -> dict[str, Any]:
            if "FAIL_CODE" in code:
                return {"ast_passed": True, "correctness_passed": False, "crashed": False, "kernels_metadata": []}
            sp = 1.35 if "FAST_CODE" in code else (0.75 if "SLOWER_CODE" in code else 0.90)
            return {
                "ast_passed": True,
                "correctness_passed": True,
                "crashed": False,
                "kernels_metadata": [{"n_spills": 0, "n_regs": 32, "ptx": {"vec4_load_ratio": 1.0}}],
                "reward_breakdown": {
                    "reward": sp,
                    "speedup_vs_compile": sp,
                    "fast_1_0": sp >= 1.0,
                    "fast_1_2": sp >= 1.2,
                    "fast_1_5": False,
                },
            }

        def _compute_breakdown_from_result(self, ctx: dict[str, Any], ver: dict[str, Any]) -> dict[str, Any]:
            return ver.get("reward_breakdown") or {
                "reward": -0.25,
                "speedup_vs_compile": 0.0,
                "fast_1_0": False,
                "fast_1_2": False,
                "fast_1_5": False,
            }

    rows = [
        {
            "id": "p_fail",
            "family": "fused_rope_qk_norm_scale",
            "bottleneck_class": "memory_bound_fusion",
            "dtype": "float32",
            "reference_code": REF_PYTORCH_CODE,
        },
        {
            "id": "p_slower",
            "family": "fused_rope_qk_norm_scale",
            "bottleneck_class": "memory_bound_fusion",
            "dtype": "float32",
            "reference_code": REF_PYTORCH_CODE,
        },
        {
            "id": "p_faster",
            "family": "fused_rope_qk_norm_scale",
            "bottleneck_class": "memory_bound_fusion",
            "dtype": "float32",
            "reference_code": REF_PYTORCH_CODE,
        },
    ]

    def _gen(prompts: list[str]) -> list[str]:
        outs = []
        for p in prompts:
            if "[TURN: 1]" in p:
                if "p_fail" in p:
                    outs.append("```python\n# FAIL_CODE\n```")
                elif "p_slower" in p:
                    outs.append("```python\n# SLOWER_CODE\n```")
                else:
                    outs.append("```python\n# FAST_CODE\n```")
            else:
                outs.append("```python\n# BASE_T0\n```")
        return outs

    summary, recs = evaluate_prescriber_coder_mode(
        _MonoEnv(),
        rows,
        mode="swarm",
        generate_fn=_gen,
        num_plans=0,
        swarm_refine_turn1=True,
        swarm_speed_threshold=1.15,
    )
    by_id = {r["id"]: r for r in recs}
    assert summary["turn1_refine_attempted"] == 3
    assert summary["turn1_speed_triggered"] == 3
    assert summary["turn1_refine_improved"] == 1
    assert by_id["p_fail"]["correctness_passed"] is True and by_id["p_fail"]["speedup_vs_compile"] == 0.90
    assert by_id["p_slower"]["speedup_vs_compile"] == 0.90
    assert by_id["p_faster"]["speedup_vs_compile"] == 1.35 and by_id["p_faster"].get("refined_turn1") is True


def test_dual_ring1_summary_and_gate4_explicit_reporting() -> None:
    records = [
        {
            "id": "kb_level_1_1_Square_matrix_multiplication_",
            "family": "kernelbench_level_1",
            "bottleneck_class": "grouped_gemm_epilogue",
            "dtype": "float32",
            "ast_passed": True,
            "correctness_passed": True,
            "n_spills": 0,
            "fast_1_0": False,
            "fast_1_2": False,
            "fast_1_5": False,
            "solve_rate": 0.0,
            "speedup_vs_compile": 0.44,
            "reward": 0.4,
        },
        {
            "id": "kb_level_1_19_ReLU",
            "family": "kernelbench_level_1",
            "bottleneck_class": "memory_bound_fusion",
            "dtype": "float32",
            "ast_passed": True,
            "correctness_passed": True,
            "n_spills": 0,
            "fast_1_0": True,
            "fast_1_2": True,
            "fast_1_5": False,
            "solve_rate": 1.0,
            "speedup_vs_compile": 1.30,
            "reward": 1.8,
        },
        {
            "id": "kb_level_1_23_Softmax",
            "family": "kernelbench_level_1",
            "bottleneck_class": "reduction_monoid",
            "dtype": "float32",
            "ast_passed": True,
            "correctness_passed": True,
            "n_spills": 0,
            "fast_1_0": True,
            "fast_1_2": False,
            "fast_1_5": False,
            "solve_rate": 1.0,
            "speedup_vs_compile": 1.10,
            "reward": 1.5,
        },
    ]
    dual = summarize_dual_ring1(records)
    assert dual["full"]["count"] == 3
    assert dual["non_gemm_memory_bound"]["count"] == 2
    assert dual["non_gemm_memory_bound"]["fast_1_0"] == 1.0
    assert dual["non_gemm_memory_bound"]["fast_1_2"] == 0.5
    assert dual["fp32_gemm"]["count"] == 1
    assert dual["fp32_gemm"]["fast_1_0"] == 0.0

    agg = _aggregate_seed_summaries({42: {**dual["full"], "dual_ring1": dual}})
    assert agg["dual_ring1"]["non_gemm_memory_bound"]["fast_1_0_mean"] == 1.0
    assert agg["dual_ring1"]["fp32_gemm"]["count"] == 1

    gc_fmt = format_gate4_summary(
        {
            "arc_challenge_acc_norm": 0.62,
            "arc_challenge_n": 50,
            "hellaswag_acc_norm": 0.82,
            "hellaswag_n": 50,
            "gsm8k_heldout_nll": 0.312,
            "gsm8k_acc": 0.96,
            "gsm8k_n": 50,
            "general_check_acc_mean": 0.72,
        }
    )
    assert gc_fmt["arc_acc"] == 0.62
    assert gc_fmt["hellaswag_acc"] == 0.82
    assert gc_fmt["gsm8k_acc"] == 0.96
    assert gc_fmt["gsm8k_nll"] == 0.312
    assert gc_fmt["arc_hs_mean"] == 0.72


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
