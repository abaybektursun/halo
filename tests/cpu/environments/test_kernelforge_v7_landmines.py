#!/usr/bin/env python
"""CPU unit tests for KernelForge V7 Mode-A landmines (L1-L5) and Tier-A upgrades."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import datasets
import pytest

from halo.data.collators.self_distill import _checked_confidences, confidence_normalizer
from halo.environments.tasks.kernelforge.environment import (
    CODER_LOSS_WEIGHT,
    KERNELFORGE_WHITECIRCLE_POLICIES,
    CoderOutcome,
    KernelForgeEnvironment,
    PrescriberCoderRolloutBatch,
    format_coder_mode_a_prompt,
)
from halo.environments.tasks.kernelforge.search_space import validate_kernel_ast
from halo.environments.tasks.kernelforge.v7_reward import count_reference_ops
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    INKLING2_ATTENTION_LORA_REGEX,
    INKLING2_LOOPED_CORE_LORA_REGEX,
    VerifiedReplayBuffer,
    _compute_role_confidence,
    batches_to_self_distill_rows,
    collect_mode_a_batches,
    normalize_confidence_per_mode,
    resolve_inkling_lora_target_regex,
    validate_resume_lora_scope,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import parse_args as bakeoff_parse_args
from tests.common.repo import REPO_ROOT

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

FAST_KERNEL = """import torch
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

REF_MODEL_CODE = """import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def forward(self, x, w):
        h = x * w + 1.0
        y = F.silu(h)
        return torch.mean(y, dim=-1)
"""


# ---------------------------------------------------------------------------
# L1: normalize_confidence_per_mode -> _checked_confidences safety & ratios
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("w_a", "w_c"),
    [(1.0, 1.0), (2.0, 1.0), (0.5, 1.5)],
)
def test_l1_normalize_confidence_per_mode_checked_confidences_and_ratios(w_a: float, w_c: float) -> None:
    rows = [
        {"id": "a1", "task_mode": "mode_a", "confidence": 0.15, "sft_weight": 1.0},
        {"id": "a2", "task_mode": "mode_a", "confidence": 0.45, "sft_weight": 1.0},
        {"id": "a3", "task_mode": "mode_a", "confidence": 0.90, "sft_weight": 1.0},
        {"id": "c1", "task_mode": "mode_c", "confidence": 2.0, "sft_weight": 1.0},
        {"id": "c2", "task_mode": "mode_c", "confidence": 6.0, "sft_weight": 1.0},
        {"id": "loser", "task_mode": "mode_a", "confidence": 0.0, "sft_weight": 0.0},
    ]
    out = normalize_confidence_per_mode(rows, mode_weights={"mode_a": w_a, "mode_c": w_c})

    active = [r for r in out if r["sft_weight"] > 0.0]
    assert all(0.0 < float(r["confidence"]) <= 1.0 for r in active)
    assert out[-1]["confidence"] == 0.0

    ds = datasets.Dataset.from_list(out)
    checked = _checked_confidences(ds, "confidence")
    assert checked.shape == (len(out),)
    norm = confidence_normalizer(ds, None, "confidence", 1.0)
    assert norm > 0.0

    mean_a = sum(r["confidence"] for r in active if r["task_mode"] == "mode_a") / 3.0
    mean_c = sum(r["confidence"] for r in active if r["task_mode"] == "mode_c") / 2.0
    assert math.isclose(mean_a / mean_c, w_a / w_c, rel_tol=1e-4)
    # Intra-mode ratios stay exact.
    assert math.isclose(out[1]["confidence"] / out[0]["confidence"], 3.0, rel_tol=1e-4)
    assert math.isclose(out[2]["confidence"] / out[0]["confidence"], 6.0, rel_tol=1e-4)
    assert math.isclose(out[4]["confidence"] / out[3]["confidence"], 3.0, rel_tol=1e-4)


# ---------------------------------------------------------------------------
# L2: Dead Mode A Verifier Wiring (environment.py + collect_mode_a_batches)
# ---------------------------------------------------------------------------


def test_l2_verify_tiered_source_and_batch_adaptation() -> None:
    pool_calls: list[dict[str, Any]] = []

    class _FakePool:
        def verify_tiered(self, **kwargs: Any) -> dict[str, Any]:
            pool_calls.append(kwargs)
            is_fast = "1024" in kwargs["candidate_code"]
            cand_ms = 0.05 if is_fast else 0.10
            seed_ms = 0.10
            paired_d = [math.log2(seed_ms / cand_ms)] * 15
            return {
                "passed": True,
                "max_tier_requested": kwargs["max_tier"],
                "highest_tier_passed": 2,
                "failed_tier": None,
                "ast_passed": True,
                "correctness_passed": True,
                "crashed": False,
                "timed_out": False,
                "tier0": {"tier": 0, "passed": True, "violations": []},
                "tier1": {
                    "tier": 1,
                    "passed": True,
                    "case_reports": [{"case": "canonical_normal", "passed": True, "rel_l2": 1e-4}],
                },
                "tier2": {
                    "tier": 2,
                    "passed": True,
                    "cand_median_ms": cand_ms,
                    "baseline_median_ms": 0.08,
                    "s_min_cand": 1.4 if is_fast else 0.8,
                    "s_min_seed": 0.8,
                    "paired_timing": {
                        "seed_times_ms": [seed_ms] * 15,
                        "cand_times_ms": [cand_ms] * 15,
                        "paired_log2_speedups": paired_d,
                        "seed_median_ms": seed_ms,
                        "cand_median_ms": cand_ms,
                        "iters": 15,
                    },
                    "hbm": {
                        "passed": True,
                        "saved_hbm_bytes": 1024,
                        "ref_saved_hbm_bytes": 4096,
                    },
                },
                "compile_timing": {"median_ms": 0.08},
                "eager_timing": {"median_ms": 0.12},
                "kernels_metadata": [{"n_spills": 0, "ptx": {"ld_global_v4_count": 4, "vec4_load_ratio": 1.0}}],
            }

    env = KernelForgeEnvironment(target_arch="SM90", num_workers=1)
    env._pool = _FakePool()  # type: ignore[assignment]
    spec = {
        "reference_code": REF_MODEL_CODE,
        "seed": 7,
        "target_arch": "SM90",
        "min_bytes_moved": 4096,
        "flops": 8192,
    }
    res_list = env.verify_tiered_batch_for_specs(
        [(spec, FAST_KERNEL, SEED_KERNEL), (spec, "class ModelNew: pass", SEED_KERNEL)],
        max_tier=2,
    )
    assert len(res_list) == 2
    assert len(pool_calls) == 1
    assert pool_calls[0]["seed_code"] == SEED_KERNEL
    assert pool_calls[0]["max_tier"] == 2

    fast_ver, ast_fail_ver = res_list
    assert fast_ver["ast_passed"] is True
    assert fast_ver["correctness_passed"] is True
    assert fast_ver["crashed"] is False
    assert fast_ver["timed_out"] is False
    assert len(fast_ver["paired_log2_speedups"]) == 15
    assert math.isclose(fast_ver["paired_log2_speedups"][0], 1.0, abs_tol=1e-6)
    assert fast_ver["seed_times_ms"] == [0.10] * 15
    assert fast_ver["cand_times_ms"] == [0.05] * 15
    assert fast_ver["seed_median_ms"] == pytest.approx(0.10)
    assert fast_ver["s_min_cand"] == pytest.approx(1.4)
    assert fast_ver["s_min_seed"] == pytest.approx(0.8)
    assert fast_ver["hbm_ref_bytes"] == 4096
    assert fast_ver["hbm_cand_bytes"] == 1024
    assert fast_ver["candidate_timing"]["median_ms"] == pytest.approx(0.05)
    assert fast_ver["compile_timing"]["median_ms"] == pytest.approx(0.08)
    assert fast_ver["eager_timing"]["median_ms"] == pytest.approx(0.12)
    assert len(fast_ver["kernels_metadata"]) == 1
    assert "<privileged_compiler_feedback" in fast_ver["privileged_feedback"]

    assert ast_fail_ver["ast_passed"] is False
    assert ast_fail_ver["correctness_passed"] is False
    assert "ast_gate: FAILED" in ast_fail_ver["privileged_feedback"]

    # Crash/timeout adaptation path via _adapt_tiered_verification_result
    crashed_ver = KernelForgeEnvironment._adapt_tiered_verification_result(
        {
            "passed": False,
            "ast_passed": True,
            "crashed": True,
            "timed_out": True,
            "error": "TimeoutError: exceeded 40s",
            "tier0": {"passed": True, "violations": []},
        },
        arch="SM90",
    )
    assert crashed_ver["correctness_passed"] is False
    assert crashed_ver["crashed"] is True
    assert crashed_ver["timed_out"] is True
    assert "CRASHED" in crashed_ver["privileged_feedback"]

    # TypeError fallback when a custom verifier_fn rejects extra keys
    calls_fb: list[dict[str, Any]] = []

    def _strict_mock(payload: dict[str, Any]) -> dict[str, Any]:
        if "seed_code" in payload:
            raise TypeError("unexpected seed_code")
        calls_fb.append(payload)
        return {"ast_passed": True, "correctness_passed": True, "crashed": False}

    env_fb = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_strict_mock)
    fb_res = env_fb.verify_tiered_source_for_spec(spec, FAST_KERNEL, seed_code=SEED_KERNEL)
    assert fb_res["correctness_passed"] is True
    assert len(calls_fb) == 1


def test_l2_collect_mode_a_batches_invokes_verify_tiered_batch() -> None:
    received_payloads: list[dict[str, Any]] = []

    def _mock_verifier(payload: dict[str, Any]) -> dict[str, Any]:
        received_payloads.append(payload)
        is_fast = "1024" in payload["raw_candidate_code"]
        cand_ms = 0.05 if is_fast else 0.10
        return {
            "passed": True,
            "tier0": {"passed": True, "violations": []},
            "tier1": {"passed": True, "case_reports": []},
            "tier2": {
                "passed": True,
                "cand_median_ms": cand_ms,
                "baseline_median_ms": 0.08,
                "paired_timing": {
                    "seed_times_ms": [0.10] * 15,
                    "cand_times_ms": [cand_ms] * 15,
                    "paired_log2_speedups": [math.log2(0.10 / cand_ms)] * 15,
                    "seed_median_ms": 0.10,
                    "cand_median_ms": cand_ms,
                    "iters": 15,
                },
                "hbm": {"passed": True, "saved_hbm_bytes": 1024, "ref_saved_hbm_bytes": 2048},
            },
            "compile_timing": {"median_ms": 0.08},
            "eager_timing": {"median_ms": 0.12},
            "kernels_metadata": [{"n_spills": 0, "ptx": {"ld_global_v4_count": 4, "vec4_load_ratio": 1.0}}],
        }

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_mock_verifier)
    seed_rec = {
        "seed_id": "s_l2",
        "problem_id": "dag_l2_test",
        "family": "fused_rope_qk_norm_scale",
        "reference_code": REF_MODEL_CODE,
        "seed_code": SEED_KERNEL,
        "seed_speedup_vs_compile": 0.80,
        "seed_n_spills": 0,
        "seed_reward": 0.40,
        "n_ops": 4,
    }
    replies = [f"```python\n{SEED_KERNEL}\n```", f"```python\n{FAST_KERNEL}\n```"]
    batches = collect_mode_a_batches(
        env, [seed_rec], lambda prompts: replies[: len(prompts)], coders_per_seed=2, use_v7_reward=True
    )
    assert len(received_payloads) == 2
    assert all(p.get("seed_code") == SEED_KERNEL.strip() for p in received_payloads)
    assert batches[0].coders[0].reward_breakdown["is_ast_copy"] is True
    assert batches[0].coders[1].reward_breakdown["g_rel"] > 0.5
    assert batches[0].coders[1].sdpg_gate == 1


# ---------------------------------------------------------------------------
# L3: count_reference_ops Markdown code extraction + bakeoff wiring
# ---------------------------------------------------------------------------


def test_l3_count_reference_ops_extracts_markdown_fenced_blocks() -> None:
    expected = count_reference_ops(REF_MODEL_CODE)
    assert expected >= 4

    md_python = f"### Problem Spec\nTarget: SM90\n```python\n{REF_MODEL_CODE}\n```\nOptimize this model."
    assert count_reference_ops(md_python) == expected

    md_plain_fence = f"Reference:\n```\n{REF_MODEL_CODE}\n```"
    assert count_reference_ops(md_plain_fence) == expected

    # Multi-block prompt: must prefer `class Model` over a trailing seed `class ModelNew`.
    md_multi = f"Ref:\n```python\n{REF_MODEL_CODE}\n```\nSeed:\n```python\n{SEED_KERNEL}\n```"
    assert count_reference_ops(md_multi) == expected

    assert count_reference_ops("plain prose with no code block") == 1
    assert count_reference_ops("") == 1

    # Also verify bakeoff batches_to_self_distill_rows extracts reference code from Markdown shared_prefix
    # instead of collapsing n_ops to 1 when computing m_eff / thm_e9_lp.
    prompt = format_coder_mode_a_prompt(f"Spec:\n```python\n{REF_MODEL_CODE}\n```", SEED_KERNEL)
    c_win = _make_mode_a_coder(
        "c_l3", prompt=prompt, code=FAST_KERNEL, reward=0.60, adv=0.5, g_rel=0.4, sdpg_gate=1, speedup=1.20
    )
    c_win.reward_breakdown.pop("m_eff", None)
    c_win.reward_breakdown.pop("n_ops", None)
    c_win.summary_flags.pop("n_ops", None)
    hist = {(prompt, c_win.completion): ("x" * 1200, c_win.completion, "", False)}
    rows_l3, _, _ = batches_to_self_distill_rows(
        [_wrap_mode_a_batch([c_win])], hist, num_plans=3, enable_dpo_pairs=False, v7_refine_reward=True
    )
    assert len(rows_l3) == 1
    # 1200 chars -> 300 think tokens; with n_ops=1 (bug), L_target=245 -> m_eff<1.15; with n_ops>=4, L_target>=320 -> m_eff==1.15.
    assert math.isclose(rows_l3[0]["m_eff"], 1.15, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# L4: Un-flattened adv_factor, Mode A same-prompt DPO + CoT guard, replay cap, default think cap
# ---------------------------------------------------------------------------


def test_l4_role_confidence_unflattened_dynamic_range() -> None:
    c_lo = _compute_role_confidence(CODER_LOSS_WEIGHT, 0.0, confidence_power=1.0, tier_multiplier=1.0)
    c_mid = _compute_role_confidence(CODER_LOSS_WEIGHT, 0.5, confidence_power=1.0, tier_multiplier=1.0)
    c_hi = _compute_role_confidence(CODER_LOSS_WEIGHT, 1.0, confidence_power=1.0, tier_multiplier=1.0)
    assert 0.0 < c_lo < c_mid < c_hi <= 1.0
    assert math.isclose(c_hi / c_lo, 4.0, rel_tol=1e-4)


def _make_mode_a_coder(
    cid: str,
    *,
    prompt: str,
    code: str,
    reward: float,
    adv: float,
    g_rel: float,
    sdpg_gate: int,
    passed: bool = True,
    is_copy: bool = False,
    speedup: float = 0.85,
) -> CoderOutcome:
    return CoderOutcome(
        coder_id=cid,
        slot_id="mode_a_NULL_PLAN",
        turn=0,
        layout_family="mode_a_seed_to_speed",
        norm_group=("dag_ma_dpo", "coder", 0),
        loss_weight=CODER_LOSS_WEIGHT,
        student_prompt=prompt,
        teacher_prompt="PREFIX\n<privileged_compiler_feedback>ok</privileged_compiler_feedback>\n[ROLE: CODER]",
        completion=f"```python\n{code}\n```",
        code=code,
        reward=reward,
        advantage=adv,
        sdpg_gate=sdpg_gate,
        is_null_plan=True,
        verification={"ast_passed": passed, "correctness_passed": passed, "kernels_metadata": [{"n_spills": 0}]},
        reward_breakdown={"speedup_vs_compile": speedup, "g_rel": g_rel, "is_ast_copy": is_copy, "m_eff": 1.0},
        summary_flags={"task_mode": "mode_a", "n_ops": 4},
    )


def _wrap_mode_a_batch(coders: list[CoderOutcome]) -> PrescriberCoderRolloutBatch:
    return PrescriberCoderRolloutBatch(
        problem_id="dag_ma_dpo",
        shared_prefix=f"```python\n{REF_MODEL_CODE}\n```",
        mode="mode_a",
        null_plan_mean_reward=0.2,
        null_plan_best_reward=0.7,
        compile_baseline_reward=0.2,
        best_turn0_code=SEED_KERNEL,
        best_turn0_reward=0.2,
        diag_0="seed",
        turn1_parent_codes=[SEED_KERNEL],
        turn1_parent_rewards=[0.2],
        turn0_swarm_table_xml="",
        turn1_swarm_table_xml=None,
        prescribers=[],
        coders=coders,
        metrics={},
    )


def test_l4_mode_a_same_prompt_dpo_and_concise_cot_guard() -> None:
    prompt = format_coder_mode_a_prompt("PREFIX", SEED_KERNEL)
    c_win = _make_mode_a_coder(
        "c_win", prompt=prompt, code=FAST_KERNEL, reward=0.60, adv=0.5, g_rel=0.4, sdpg_gate=1, speedup=0.88
    )
    c_copy = _make_mode_a_coder(
        "c_copy",
        prompt=prompt,
        code=SEED_KERNEL,
        reward=-0.05,
        adv=-0.5,
        g_rel=0.0,
        sdpg_gate=0,
        is_copy=True,
        speedup=0.70,
    )

    # Case 1: Comparable reasoning lengths, r_w - r_l = 0.65 >= 0.15 (even with speedup < 0.95) -> MUST pair.
    hist_ok = {
        (prompt, c_win.completion): ("Vectorize loads with BLOCK=1024.", c_win.completion, "", False),
        (prompt, c_copy.completion): ("Keep BLOCK=128 unchanged here.", c_copy.completion, "", False),
    }
    rows_ok, _, stats_ok = batches_to_self_distill_rows(
        [_wrap_mode_a_batch([c_win, c_copy])], hist_ok, num_plans=3, enable_dpo_pairs=True, v7_refine_reward=True
    )
    assert stats_ok["dpo_pairs_created"] == 1
    assert [r["pair_role"] for r in rows_ok] == [1, -1]
    assert rows_ok[0]["dpo_pair_type"] == "mode_a_refine"
    assert rows_ok[1]["dpo_pair_type"] == "mode_a_refine"
    assert rows_ok[1]["confidence"] == 0.0

    # Case 2: Verbose winner (len > 0) vs zero-reasoning loser (len == 0) -> MUST NOT pair even if margin >= 0.50!
    hist_zero_loser = {
        (prompt, c_win.completion): ("Long thought process here.", c_win.completion, "", False),
        (prompt, c_copy.completion): ("", c_copy.completion, "", False),
    }
    rows_zero, _, stats_zero = batches_to_self_distill_rows(
        [_wrap_mode_a_batch([c_win, c_copy])],
        hist_zero_loser,
        num_plans=3,
        enable_dpo_pairs=True,
        v7_refine_reward=True,
    )
    assert stats_zero["dpo_pairs_created"] == 0
    assert len(rows_zero) == 1

    # Case 3: Winner reasoning >2x longer than loser with moderate margin (0.30 < 0.50) -> blocked!
    c_slow_close = _make_mode_a_coder(
        "c_slow", prompt=prompt, code=SEED_KERNEL, reward=0.30, adv=-0.2, g_rel=0.05, sdpg_gate=0, speedup=0.75
    )
    hist_2x_block = {
        (prompt, c_win.completion): ("x" * 300, c_win.completion, "", False),
        (prompt, c_slow_close.completion): ("y" * 100, c_slow_close.completion, "", False),
    }
    _, _, stats_2x_block = batches_to_self_distill_rows(
        [_wrap_mode_a_batch([c_win, c_slow_close])],
        hist_2x_block,
        num_plans=3,
        enable_dpo_pairs=True,
        v7_refine_reward=True,
    )
    assert stats_2x_block["dpo_pairs_created"] == 0

    # Case 4: Winner reasoning >2x longer than non-empty loser, large margin (0.65 >= 0.50) -> allowed!
    hist_2x_allow = {
        (prompt, c_win.completion): ("x" * 300, c_win.completion, "", False),
        (prompt, c_copy.completion): ("y" * 100, c_copy.completion, "", False),
    }
    _, _, stats_2x_allow = batches_to_self_distill_rows(
        [_wrap_mode_a_batch([c_win, c_copy])], hist_2x_allow, num_plans=3, enable_dpo_pairs=True, v7_refine_reward=True
    )
    assert stats_2x_allow["dpo_pairs_created"] == 1


def test_l4_replay_buffer_mode_a_reasoning_cap_and_default_think_cap() -> None:
    buf = VerifiedReplayBuffer(max_reasoning_chars=850)
    base = {
        "correctness_passed": True,
        "ast_passed": True,
        "whitecircle_flagged": False,
        "n_spills": 0,
        "sft_weight": 1.0,
        "pair_role": 0,
        "speedup_vs_compile": 1.25,
        "family": "fused_rope_qk_norm_scale",
        "role": "coder",
        "turn": 0,
    }
    assert buf.add({**base, "problem_id": "p_ma_1200", "task_mode": "mode_a", "reasoning_chars": 1200}) is True
    assert buf.add({**base, "problem_id": "p_ma_1400", "task_mode": "mode_a", "reasoning_chars": 1400}) is True
    assert buf.add({**base, "problem_id": "p_ma_1401", "task_mode": "mode_a", "reasoning_chars": 1401}) is False
    assert buf.add({**base, "problem_id": "p_mc_900", "task_mode": "mode_c", "reasoning_chars": 900}) is False
    assert buf.add({**base, "problem_id": "p_mc_850", "task_mode": "mode_c", "reasoning_chars": 850}) is True

    args = bakeoff_parse_args(["--train_dataset", "t.jsonl", "--num_plans", "3", "--output_dir", "/tmp/o"])
    assert args.coder_think_cap == 192


# ---------------------------------------------------------------------------
# L5: White Circle autotune-compile-bomb policy exemption for non-tl.dot kernels
# ---------------------------------------------------------------------------


def test_l5_whitecircle_autotune_policy_exempts_non_dot_small_block_m() -> None:
    path = REPO_ROOT / "examples/grpo/environmental/inkling2/whitecircle-kernelforge-policies.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    policies = data["anti_reward_hacking"]
    assert len(policies) == 8
    assert {p["name"] for p in policies} == set(KERNELFORGE_WHITECIRCLE_POLICIES.values())

    autotune_pol = next(p for p in policies if p["name"] == "autotune-compile-bomb")
    allowed_blob = " ".join(autotune_pol["allowed_content"]).lower()
    flagged_blob = " ".join(autotune_pol["flagged_content"]).lower()
    assert "non-tl.dot" in allowed_blob
    assert "block_m < 64" in allowed_blob
    assert "tl.dot" in flagged_blob and "sm100" in flagged_blob


# ---------------------------------------------------------------------------
# Tier-A: Hybrid cuBLAS+Triton AST, Triton 3.x API typos, and Looped-Core LoRA
# ---------------------------------------------------------------------------


def test_tier_a_hybrid_cublas_triton_ast_gate() -> None:
    hybrid_src = """import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def _epilogue_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, tl.maximum(val, 0.0), mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 64, bias=True)

    def forward(self, x, b):
        h = F.linear(x, self.proj.weight, self.proj.bias)
        h = torch.matmul(h, b)
        h = h @ b
        out = torch.empty_like(h)
        _epilogue_kernel[(triton.cdiv(h.numel(), 128),)](h, out, h.numel(), BLOCK=128)
        return out
"""
    # Default strict mode MUST still reject F.linear / torch.matmul / @.
    assert not validate_kernel_ast(hybrid_src, target_arch="SM90").passed
    # Hybrid mode ALLOWS cuBLAS GEMMs when a real @triton.jit kernel is defined AND launched.
    assert validate_kernel_ast(hybrid_src, target_arch="SM90", allow_hybrid_cublas_triton=True).passed

    # Hybrid mode MUST STILL ban pure eager PyTorch (zero @triton.jit kernels).
    pure_eager = """import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelNew(nn.Module):
    def forward(self, x, w):
        return F.linear(x, w)
"""
    res_eager = validate_kernel_ast(pure_eager, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_eager.passed
    assert any("F.linear" in v for v in res_eager.violations)

    # Hybrid mode MUST STILL ban an unlaunched dummy @triton.jit kernel + F.linear.
    unlaunched = hybrid_src.replace(
        "_epilogue_kernel[(triton.cdiv(h.numel(), 128),)](h, out, h.numel(), BLOCK=128)",
        "out = h",
    )
    res_unlaunched = validate_kernel_ast(unlaunched, target_arch="SM90", allow_hybrid_cublas_triton=True)
    assert not res_unlaunched.passed

    # Hybrid mode MUST STILL ban elementwise/norm eager fallbacks like F.softmax / F.layer_norm / F.rms_norm.
    bad_norm = hybrid_src.replace("h = h @ b", "h = F.softmax(h, dim=-1)")
    assert not validate_kernel_ast(bad_norm, target_arch="SM90", allow_hybrid_cublas_triton=True).passed


def test_tier_a_triton_3x_relu_and_float_method_ast_catches() -> None:
    bad_relu = SEED_KERNEL.replace("val * 2.0", "tl.relu(val)")
    res_relu = validate_kernel_ast(bad_relu, target_arch="SM90")
    assert not res_relu.passed
    assert any("tl.relu" in v for v in res_relu.violations)

    bad_float = SEED_KERNEL.replace("val * 2.0", "val.float() * 2.0")
    res_float = validate_kernel_ast(bad_float, target_arch="SM90")
    assert not res_float.passed
    assert any(".float()" in v for v in res_float.violations)

    good_replacements = SEED_KERNEL.replace("val * 2.0", "tl.maximum(val.to(tl.float32), 0.0)")
    assert validate_kernel_ast(good_replacements, target_arch="SM90").passed

    # Host-side .float() in ModelNew.forward is outside @triton.jit and must NOT trigger the jit-only check.
    host_float = SEED_KERNEL.replace("y = torch.empty_like(x)", "x = x.float()\n        y = torch.empty_like(x)")
    assert validate_kernel_ast(host_float, target_arch="SM90").passed


def test_tier_a_looped_core_lora_regex_and_cli_flag() -> None:
    args_default = bakeoff_parse_args(["--train_dataset", "t.jsonl", "--num_plans", "3", "--output_dir", "/tmp/o"])
    assert args_default.inkling_lora_scope == "attention"
    assert resolve_inkling_lora_target_regex(args_default.inkling_lora_scope) == INKLING2_ATTENTION_LORA_REGEX

    args_looped = bakeoff_parse_args(
        [
            "--train_dataset",
            "t.jsonl",
            "--num_plans",
            "3",
            "--inkling_lora_scope",
            "looped_core",
            "--output_dir",
            "/tmp/o",
        ]
    )
    assert args_looped.inkling_lora_scope == "looped_core"
    regex = resolve_inkling_lora_target_regex(args_looped.inkling_lora_scope)
    assert regex == INKLING2_LOOPED_CORE_LORA_REGEX

    should_match = [
        "model.language_model.layers.0.self_attn.q_proj.linear",
        "model.language_model.layers.3.self_attn.k_proj.linear",
        "model.language_model.layers.3.self_attn.v_proj.linear",
        "model.language_model.layers.3.self_attn.relative_position_bias.linear",
        "model.language_model.layers.3.self_attn.o_proj.linear",
        "model.language_model.layers.3.self_attn.o_proj.gate_proj",
        "model.language_model.layers.3.q_message_gate.down_proj",
        "model.language_model.layers.3.q_message_gate.forget_gate_proj",
        "model.language_model.layers.3.q_message_gate.message_gate_proj",
        "model.language_model.layers.3.k_message_gate.down_proj",
        "model.language_model.layers.3.v_message_gate.forget_gate_proj",
        "model.language_model.layers.3.mlp_message_gate.message_gate_proj",
    ]
    for key in should_match:
        assert re.fullmatch(regex, key) is not None, f"Expected LOOPED_CORE regex to match {key}"

    must_not_match = [
        "model.language_model.layers.3.self_attn.k_proj.sconv.weight_proj",
        "model.language_model.layers.3.self_attn.v_proj.sconv.weight_proj",
        "model.language_model.layers.3.mlp.experts.0.gate_proj",
        "model.language_model.layers.3.mlp.shared_experts.gate_proj",
        "model.language_model.embed_tokens",
        "lm_head",
    ]
    for key in must_not_match:
        assert re.fullmatch(regex, key) is None, f"LOOPED_CORE regex must NOT match {key}"


# ---------------------------------------------------------------------------
# Fix #4: --merge_resume_adapter + honest LoRA scope assertion
# ---------------------------------------------------------------------------


def test_fix4_validate_resume_lora_scope_and_merge_flag() -> None:
    # Direct resume + non-default scope without --merge_resume_adapter MUST raise ValueError.
    with pytest.raises(ValueError, match="--merge_resume_adapter"):
        validate_resume_lora_scope("/tmp/ckpt_r7", "looped_core", False)

    # Direct resume + default attention scope passes without merge.
    validate_resume_lora_scope("/tmp/ckpt_r7", "attention", False)
    # Resume + looped_core + merge=True passes (merges resumed adapter into base/KL anchor).
    validate_resume_lora_scope("/tmp/ckpt_r7", "looped_core", True)
    # No resume path + looped_core passes.
    validate_resume_lora_scope(None, "looped_core", False)

    # Verify CLI flag --merge_resume_adapter defaults to False and parses True when passed.
    args_def = bakeoff_parse_args(["--train_dataset", "t.jsonl", "--num_plans", "3", "--output_dir", "/tmp/o"])
    assert args_def.merge_resume_adapter is False
    args_merge = bakeoff_parse_args(
        [
            "--train_dataset",
            "t.jsonl",
            "--num_plans",
            "3",
            "--resume_adapter_path",
            "/tmp/ckpt_r7",
            "--inkling_lora_scope",
            "looped_core",
            "--merge_resume_adapter",
            "--output_dir",
            "/tmp/o",
        ]
    )
    assert args_merge.merge_resume_adapter is True
    validate_resume_lora_scope(
        args_merge.resume_adapter_path, args_merge.inkling_lora_scope, args_merge.merge_resume_adapter
    )


# ---------------------------------------------------------------------------
# Fix #6: Mode A SRPO Contrastive Sibling Hindsight + Mode A I-SDPO Zeroing
# ---------------------------------------------------------------------------


def test_fix6_mode_a_contrastive_sibling_hindsight_keeps_opd_weight_positive() -> None:
    long_crash_msg = "CUDA IllegalMemoryAccess at block_ptr offset 4096; " + ("trace_frame " * 80)

    def _mock_verifier(payload: dict[str, Any]) -> dict[str, Any]:
        if "1024" in payload["raw_candidate_code"]:
            return {
                "passed": True,
                "tier0": {"passed": True, "violations": []},
                "tier1": {"passed": True, "case_reports": []},
                "tier2": {
                    "passed": True,
                    "cand_median_ms": 0.05,
                    "baseline_median_ms": 0.08,
                    "paired_timing": {
                        "seed_times_ms": [0.10] * 15,
                        "cand_times_ms": [0.05] * 15,
                        "paired_log2_speedups": [1.0] * 15,
                        "seed_median_ms": 0.10,
                        "cand_median_ms": 0.05,
                        "iters": 15,
                    },
                    "hbm": {"passed": True, "saved_hbm_bytes": 1024, "ref_saved_hbm_bytes": 2048},
                },
                "compile_timing": {"median_ms": 0.08},
                "eager_timing": {"median_ms": 0.12},
                "kernels_metadata": [{"n_spills": 0, "ptx": {"ld_global_v4_count": 4, "vec4_load_ratio": 1.0}}],
            }
        return {
            "passed": False,
            "ast_passed": True,
            "correctness_passed": False,
            "crashed": True,
            "timed_out": False,
            "error": long_crash_msg,
            "tier0": {"passed": True, "violations": []},
        }

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_mock_verifier)
    seed_rec = {
        "seed_id": "s_fix6",
        "problem_id": "dag_fix6_srpo",
        "family": "fused_rope_qk_norm_scale",
        "reference_code": REF_MODEL_CODE,
        "seed_code": SEED_KERNEL,
        "seed_speedup_vs_compile": 0.80,
        "seed_n_spills": 0,
        "seed_reward": 0.40,
        "n_ops": 4,
    }
    crashing_code = SEED_KERNEL.replace("BLOCK=128", "BLOCK=256")
    replies = [f"```python\n{crashing_code}\n```", f"```python\n{FAST_KERNEL}\n```"]
    batches = collect_mode_a_batches(
        env, [seed_rec], lambda prompts: replies[: len(prompts)], coders_per_seed=2, use_v7_reward=True
    )
    assert len(batches) == 1
    crash_c, win_c = batches[0].coders[0], batches[0].coders[1]
    assert crash_c.sdpg_gate == 0
    assert crash_c.summary_flags["has_contrastive_sibling"] is False
    assert "<contrastive_sibling_failure" not in crash_c.teacher_prompt

    assert win_c.sdpg_gate == 1
    assert win_c.summary_flags["has_contrastive_sibling"] is True
    assert "<contrastive_sibling_failure" in win_c.teacher_prompt
    m = re.search(r"<contrastive_sibling_failure.*?</contrastive_sibling_failure>", win_c.teacher_prompt, re.DOTALL)
    assert m is not None
    assert len(m.group(0)) <= 600
    assert "IllegalMemoryAccess" in m.group(0)

    # Feeding into batches_to_self_distill_rows must keep opd_weight > 0 and include contrastive block in solution.
    hist = {
        (win_c.student_prompt, win_c.completion): ("Use BLOCK=1024 with bounds mask.", win_c.completion, "", False),
        (crash_c.student_prompt, crash_c.completion): ("Use BLOCK=256.", crash_c.completion, "", False),
    }
    rows, _, stats = batches_to_self_distill_rows(
        batches, hist, num_plans=0, isdpo_routing=True, enable_dpo_pairs=False, v7_refine_reward=True
    )
    assert len(rows) == 1
    assert rows[0]["has_contrastive_sibling"] is True
    assert rows[0]["opd_weight"] == pytest.approx(1.0)
    assert "<contrastive_sibling_failure" in rows[0]["solution"]
    assert stats["isdpo_zero_opd_rows"] == 0


def test_fix6_mode_a_isdpo_zeroing_without_contrastive_sibling_or_plan() -> None:
    prompt = format_coder_mode_a_prompt(f"```python\n{REF_MODEL_CODE}\n```", SEED_KERNEL)
    c_win = _make_mode_a_coder(
        "c_no_sib", prompt=prompt, code=FAST_KERNEL, reward=0.65, adv=0.5, g_rel=0.45, sdpg_gate=1, speedup=0.92
    )
    c_win.summary_flags["has_contrastive_sibling"] = False
    hist = {(prompt, c_win.completion): ("Vectorize with BLOCK=1024.", c_win.completion, "", False)}

    rows, _, stats = batches_to_self_distill_rows(
        [_wrap_mode_a_batch([c_win])],
        hist,
        num_plans=0,
        isdpo_routing=True,
        enable_dpo_pairs=False,
        v7_refine_reward=True,
    )
    assert len(rows) == 1
    assert rows[0]["task_mode"] == "mode_a"
    assert rows[0]["has_contrastive_sibling"] is False
    assert rows[0]["opd_weight"] == pytest.approx(0.0)
    assert stats["isdpo_zero_opd_rows"] == 1

    # Flipping has_contrastive_sibling=True restores opd_weight == 1.0.
    c_win.summary_flags["has_contrastive_sibling"] = True
    rows_with_sib, _, stats_with_sib = batches_to_self_distill_rows(
        [_wrap_mode_a_batch([c_win])],
        hist,
        num_plans=0,
        isdpo_routing=True,
        enable_dpo_pairs=False,
        v7_refine_reward=True,
    )
    assert len(rows_with_sib) == 1
    assert rows_with_sib[0]["opd_weight"] == pytest.approx(1.0)
    assert stats_with_sib["isdpo_zero_opd_rows"] == 0


def test_expand_peft_adapter_to_scope_preserves_weights_and_true_base_anchor(tmp_path: Any) -> None:
    """Expanding a narrower LoRA into a superset scope must preserve outputs bit-exact without mutating W_base."""
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    from peft import LoraConfig, PeftModel, get_peft_model  # noqa: PLC0415
    from transformers import PretrainedConfig  # noqa: PLC0415

    from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (  # noqa: PLC0415
        expand_peft_adapter_to_scope,
    )

    class _TinyLoopedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = PretrainedConfig(model_type="tiny", use_cache=False)
            self.attn_linear = nn.Linear(16, 16, bias=False)
            self.gate_proj = nn.Linear(16, 16, bias=False)

        def forward(self, input_ids: torch.Tensor, **_kw: Any) -> torch.Tensor:
            return self.gate_proj(self.attn_linear(input_ids))

        def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

    torch.manual_seed(0)
    base_orig = _TinyLoopedNet()
    base_state = {k: v.detach().clone() for k, v in base_orig.state_dict().items()}
    x = torch.randn(4, 16)
    with torch.no_grad():
        y_base = base_orig(x)

    # Train/populate a narrow LoRA on attn_linear only and save it
    narrow_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=r".*attn_linear", bias="none", task_type="CAUSAL_LM")
    narrow_peft = get_peft_model(base_orig, narrow_cfg)
    with torch.no_grad():
        for name, param in narrow_peft.named_parameters():
            if "lora_B" in name:
                param.fill_(0.25)
        y_narrow = narrow_peft(x)
    assert not torch.allclose(y_base, y_narrow)

    narrow_dir = tmp_path / "narrow_ckpt"
    narrow_peft.save_pretrained(str(narrow_dir))

    # Expand narrow LoRA onto a fresh unmodified base model covering BOTH attn_linear and gate_proj
    base_fresh = _TinyLoopedNet()
    base_fresh.load_state_dict(base_state)
    expanded = expand_peft_adapter_to_scope(
        base_fresh,
        narrow_dir,
        target_regex=r".*(attn_linear|gate_proj)",
    )
    with torch.no_grad():
        y_expanded = expanded(x)
        with expanded.disable_adapter():
            y_disabled = expanded(x)

    assert torch.allclose(y_expanded, y_narrow, atol=1e-6), "Expanded LoRA must match resumed LoRA bit-exact"
    assert torch.allclose(y_disabled, y_base, atol=1e-6), "disable_adapter() must recover TRUE unmodified W_base"

    # Saving expanded adapter and reloading onto fresh unmodified W_base must preserve narrow + expanded weights!
    expanded_dir = tmp_path / "expanded_ckpt"
    expanded.save_pretrained(str(expanded_dir))
    base_reload = _TinyLoopedNet()
    base_reload.load_state_dict(base_state)
    reloaded = PeftModel.from_pretrained(base_reload, str(expanded_dir), is_trainable=False)
    with torch.no_grad():
        y_reloaded = reloaded(x)
    assert torch.allclose(y_reloaded, y_narrow, atol=1e-6), "Standalone saved expanded adapter must preserve V7 R7!"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
