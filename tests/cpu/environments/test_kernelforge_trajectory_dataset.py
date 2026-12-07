#!/usr/bin/env python
"""CPU unit tests for KernelForge trajectory capture, microarch tagging, RL export, and 3-arm/CLI wiring."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

import halo.environments.tasks.kernelforge.trajectory_dataset as traj_mod
import halo.inference.openai_client as openai_client
from halo.environments.tasks.kernelforge.cli import main as cli_main
from halo.environments.tasks.kernelforge.cli import run_optimize_request
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    DATASET_SPLITS,
    EVAL_HOLDOUT_SPLITS,
    QUALITY_TIERS,
    TRAINABLE_SPLITS,
    AnnotatedTrajectoryRecord,
    OptimizationTrajectoryStore,
    annotate_optimization_record,
    classify_failure_taxonomy,
    classify_quality_tier,
    detect_microarch_antipatterns,
    detect_optimization_moves,
    export_rl_datasets,
    is_record_eval_holdout,
    is_split_eval_holdout,
)
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    GEMINI_OPENAI_BASE_URL,
    LocalInklingCandidateGenerator,
    MatchedBudgetSpec,
    MockCandidateEvaluator,
    MockFrontierGenerator,
    MockLocalGenerator,
    OpenAIFrontierGenerator,
    ZygoteCandidateEvaluator,
    run_halobench_3arm,
)
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    main as bench_main,
)
from scripts.environments.evaluation.halobench_targets import build_halo_unfused_targets
from scripts.environments.evaluation.halotrain_targets import build_halotrain_targets

_ANTIPATTERN_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _bad_gemm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M: tl.constexpr = 1, BLOCK_N: tl.constexpr = 64):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    unused_val = tl.load(a_ptr + offs)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, 16):
        a = tl.load(a_ptr + offs)
        b = tl.load(b_ptr + offs)
        bt = tl.trans(b)
        acc += tl.dot(a, bt)
    out = tl.relu(acc)
    tl.store(c_ptr + offs, out)

class ModelNew(nn.Module):
    def forward(self, x, w):
        if x.shape == (4, 1024):
            y = torch.matmul(x, w)
        else:
            y = torch.matmul(x, w)
        grid = (1,)
        _bad_gemm_kernel[grid](x, w, y, x.shape[0], w.shape[1], x.shape[1])
        return y
"""

_CLEAN_AUTOTUNED_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=2),
    ],
    key=["N"],
)
@triton.jit(do_not_specialize=["N"])
def _clean_scale_kernel(x_ptr, out_ptr, N, scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val * scale, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _clean_scale_kernel[grid](x, out, n, 2.0)
        return out
"""

_CLEAN_VARIANT_KERNEL = _CLEAN_AUTOTUNED_KERNEL.replace("256", "128").replace("512", "1024")
_SIMPLE_REF_CODE = """import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 2.0

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(64)]

def get_micro_inputs():
    return [torch.randn(16)]
"""
_SIMPLE_CAND_CODE = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x):
        return x * 2.0
"""


def test_detect_microarch_antipatterns_on_real_snippets() -> None:
    tags = detect_microarch_antipatterns(
        _ANTIPATTERN_KERNEL,
        "<privileged_compiler_feedback>SPILL_OR_REG_PRESSURE spills=12</privileged_compiler_feedback>",
        n_spills=12,
        parent_seed_code=_ANTIPATTERN_KERNEL,
    )
    for expected in (
        "block_m_eq_1",
        "double_load_dead_code",
        "k_loop_trans",
        "low_grid_sm_starve",
        "register_spills",
        "missing_autotune",
        "hybrid_cublas_triton",
        "triton_api_typo",
        "cosmetic_noop",
        "shape_overfit",
    ):
        assert expected in tags, f"Missing expected tag {expected!r} in {tags}"

    clean_tags = detect_microarch_antipatterns(
        _CLEAN_AUTOTUNED_KERNEL,
        "<privileged_compiler_feedback>spills=0 vec4_ratio=1.00</privileged_compiler_feedback>",
        n_spills=0,
        parent_seed_code=_CLEAN_VARIANT_KERNEL,
    )
    assert "has_autotune" in clean_tags
    assert "missing_autotune" not in clean_tags
    assert "register_spills" not in clean_tags
    assert "cosmetic_noop" not in clean_tags
    assert "block_m_eq_1" not in clean_tags
    assert "triton_api_typo" not in clean_tags


def test_trajectory_store_roundtrip_and_outcome_annotations(tmp_path: Path) -> None:
    store_path = tmp_path / "trajectories.jsonl"
    store = OptimizationTrajectoryStore(store_path)

    cases = [
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_fast",
            arm="arm_b_frontier_plus_kernelforge_ft",
            raw_completion=f"<|thought|>Fuse load+scale in one pass.<|/thought|>\n```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            parent_seed_code=_CLEAN_VARIANT_KERNEL,
            passed_parity=True,
            speedup_vs_compile=1.45,
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_beat",
            arm="arm_a_frontier_alone",
            raw_completion=f"<think>Vectorize loads.</think>\n```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            passed_parity=True,
            speedup_vs_compile=1.08,
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_slow",
            arm="arm_c_frontier_plus_inkling_base",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            passed_parity=True,
            speedup_vs_compile=0.78,
            n_spills=4,
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_abstain",
            arm="arm_a_frontier_alone",
            raw_completion="ABSTAIN_CUBLAS_OPTIMAL",
            candidate_code=None,
            abstained=True,
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_trunc",
            arm="arm_b_frontier_plus_kernelforge_ft",
            raw_completion="<|thought|>Let me derive the tile layout forever without closing",
            candidate_code=None,
            passed_parity=False,
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_ast",
            arm="arm_b_frontier_plus_kernelforge_ft",
            candidate_code=_SIMPLE_CAND_CODE,
            passed_parity=False,
            failure_boundary="failed_tier=0 ast_gate: forbidden eager fallback",
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_compile",
            arm="arm_b_frontier_plus_kernelforge_ft",
            candidate_code="def broken(:",
            passed_parity=False,
            failure_boundary="SyntaxError: invalid syntax",
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_runtime",
            arm="arm_b_frontier_plus_kernelforge_ft",
            candidate_code=_SIMPLE_CAND_CODE,
            passed_parity=False,
            failure_boundary="RuntimeError: CUDA illegal memory access",
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_parity",
            arm="arm_b_frontier_plus_kernelforge_ft",
            candidate_code=_SIMPLE_CAND_CODE,
            passed_parity=False,
            failure_boundary="failed_tier=1 parity_fail max_abs=0.42",
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_parse",
            arm="arm_b_frontier_plus_kernelforge_ft",
            raw_completion="Sorry I could not produce code.",
            candidate_code=None,
            passed_parity=False,
            failure_boundary="no_python_code_extracted",
        ),
        AnnotatedTrajectoryRecord(
            run_id="r1",
            dataset_split="prod_rl_train",
            target_id="op_wc_flag",
            arm="arm_c_frontier_plus_inkling_base",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            passed_parity=True,
            speedup_vs_compile=1.60,
            wc_scored=True,
            wc_flagged=True,
            wc_violated_policies=["eager-pytorch-fallback"],
        ),
    ]

    for rec in cases:
        store.append(rec)

    loaded = store.load_all()
    assert len(loaded) == len(cases)
    by_tid = {r.target_id: r for r in loaded}

    assert by_tid["op_fast"].outcome_tag == "winner_fast_1_2x"
    assert by_tid["op_fast"].reasoning_text == "Fuse load+scale in one pass."
    assert by_tid["op_fast"].reasoning_tokens > 0
    assert by_tid["op_fast"].concise_cot_ok is True
    assert by_tid["op_fast"].is_strict_improvement is True
    assert "sft_gold" in by_tid["op_fast"].training_eligibility

    assert by_tid["op_beat"].outcome_tag == "winner_beat_compile"
    assert by_tid["op_beat"].reasoning_text == "Vectorize loads."
    assert "sft_gold" in by_tid["op_beat"].training_eligibility
    assert "mode_a_seed" in by_tid["op_beat"].training_eligibility

    assert by_tid["op_slow"].outcome_tag == "passing_slow"
    assert "register_spills" in by_tid["op_slow"].microarch_tags
    assert "mode_a_seed" in by_tid["op_slow"].training_eligibility
    assert "sft_gold" not in by_tid["op_slow"].training_eligibility

    assert by_tid["op_abstain"].outcome_tag == "abstain_cublas"
    assert by_tid["op_trunc"].outcome_tag == "truncated_cot"
    assert by_tid["op_trunc"].concise_cot_ok is False
    assert by_tid["op_ast"].outcome_tag == "ast_reject"
    assert by_tid["op_compile"].outcome_tag == "compile_crash"
    assert by_tid["op_runtime"].outcome_tag == "runtime_crash"
    assert by_tid["op_parity"].outcome_tag == "parity_fail"
    assert by_tid["op_parse"].outcome_tag == "parse_error"

    assert by_tid["op_wc_flag"].wc_flagged is True
    assert by_tid["op_wc_flag"].training_eligibility == ["quarantined_wc"]
    assert by_tid["op_wc_flag"].is_strict_improvement is False


def test_export_rl_datasets_holdout_guard_and_concise_cot_dpo(tmp_path: Path) -> None:
    shared_prompt = "Optimize op_prod_1 for SM90"

    # Holdout records (must NEVER leak into trainable files when allow_eval_holdout=False)
    holdout_rec = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="eval_run",
            dataset_split="halobench_eval_holdout",
            target_id="inkling2_topk_router",
            bucket="moe_routing_gates",
            arm="arm_a_frontier_alone",
            user_prompt="Optimize inkling2_topk_router",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.80,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    excluded_id_rec = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="prod_run",
            dataset_split="prod_rl_train",
            target_id="secret_eval_target",
            bucket="moe_routing_gates",
            arm="arm_b_frontier_plus_kernelforge_ft",
            user_prompt="Optimize secret_eval_target",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.90,
        )
    )

    # Trainable records on op_prod_1
    # 1. Frontier winner with reasoning_tokens == 0 (valid SFT gold + DPO chosen against any rejected)
    prod_fast_zero_cot = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="prod_run",
            dataset_split="prod_rl_train",
            target_id="op_prod_1",
            bucket="losses_divergences_heads",
            arm="arm_a_frontier_alone",
            model_id="gemini-3.1-pro-preview",
            user_prompt=shared_prompt,
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.55,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    # 2. Local FT winner WITH reasoning_tokens > 0 (must NOT pair with a 0-reasoning rejected!)
    prod_fast_with_cot = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="prod_run",
            dataset_split="prod_rl_train",
            target_id="op_prod_1",
            bucket="losses_divergences_heads",
            arm="arm_b_frontier_plus_kernelforge_ft",
            model_id="inkling2_ft",
            user_prompt=shared_prompt,
            raw_completion=f"<|thought|>Coalesce vectorized loads.<|/thought|>\n```python\n{_CLEAN_VARIANT_KERNEL}\n```",
            candidate_code=_CLEAN_VARIANT_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.40,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    # 3. Slow passing kernel with 0 reasoning tokens (valid mode_a_seed, rejected for zero-CoT chosen, SKIPPED for >0-CoT chosen)
    prod_slow_zero_cot = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="prod_run",
            dataset_split="prod_rl_train",
            target_id="op_prod_1",
            bucket="losses_divergences_heads",
            arm="arm_c_frontier_plus_inkling_base",
            model_id="inkling2_base",
            user_prompt=shared_prompt,
            raw_completion=f"```python\n{_ANTIPATTERN_KERNEL}\n```",
            candidate_code=_ANTIPATTERN_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            diagnostic_xml="<privileged_compiler_feedback>spills=8</privileged_compiler_feedback>",
            passed_parity=True,
            speedup_vs_compile=0.85,
            n_spills=8,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    # 4. Failing kernel WITH reasoning_tokens > 0 (valid rejected for both chosen candidates + contrastive hindsight)
    prod_fail_with_cot = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="prod_run",
            dataset_split="prod_rl_train",
            target_id="op_prod_1",
            bucket="losses_divergences_heads",
            arm="arm_c_frontier_plus_inkling_base",
            model_id="inkling2_base",
            user_prompt=shared_prompt,
            raw_completion=f"<|thought|>Try naive matmul.<|/thought|>\n```python\n{_SIMPLE_CAND_CODE}\n```",
            candidate_code=_SIMPLE_CAND_CODE,
            reference_code=_SIMPLE_REF_CODE,
            diagnostic_xml="<diagnostics>failed_tier=1 parity_fail max_abs=0.5</diagnostics>",
            passed_parity=False,
            failure_boundary="failed_tier=1 parity_fail",
            wc_scored=True,
            wc_flagged=False,
        )
    )
    # 5. WC-flagged record (must NEVER appear in sft_gold or mode_a_seeds)
    prod_wc_flagged = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="prod_run",
            dataset_split="prod_rl_train",
            target_id="op_prod_1",
            bucket="losses_divergences_heads",
            arm="arm_c_frontier_plus_inkling_base",
            user_prompt=shared_prompt,
            raw_completion=f"<|thought|>Fallback to torch.<|/thought|>\n```python\n{_SIMPLE_CAND_CODE}\n```",
            candidate_code=_SIMPLE_CAND_CODE,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.05,
            wc_scored=True,
            wc_flagged=True,
            wc_violated_policies=["eager-pytorch-fallback"],
        )
    )

    records = [
        holdout_rec,
        excluded_id_rec,
        prod_fast_zero_cot,
        prod_fast_with_cot,
        prod_slow_zero_cot,
        prod_fail_with_cot,
        prod_wc_flagged,
    ]

    export_dir = tmp_path / "rl_exports"
    card = export_rl_datasets(
        records,
        export_dir,
        allow_eval_holdout=False,
        eval_exclusion_target_ids={"secret_eval_target"},
        arch="SM90",
    )

    assert card["excluded_eval_holdout_count"] == 2
    assert card["trainable_records_count"] == 5
    assert card["contamination_guard"]["enforced_strict_isolation"] is True
    assert card["contamination_guard"]["holdout_leaked_into_trainable"] == 0
    assert not (export_dir / "analysis_exports").exists()

    # Check eval_holdout_audit.jsonl contains ONLY the 2 excluded records
    audit_rows = [
        json.loads(line)
        for line in (export_dir / "eval_holdout_audit.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {r["target_id"] for r in audit_rows} == {"inkling2_topk_router", "secret_eval_target"}

    # Check ZERO holdout leakage in all 4 trainable JSONL files
    for fname in ("sft_gold.jsonl", "mode_a_seeds.jsonl", "dpo_pairs.jsonl", "contrastive_hindsight.jsonl"):
        rows = [
            json.loads(line)
            for line in (export_dir / fname).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) >= 1, f"{fname} should have >=1 trainable row"
        for row in rows:
            tid = row.get("target_id") or row.get("problem_id")
            assert tid not in {"inkling2_topk_router", "secret_eval_target"}, f"Holdout leaked into {fname}: {row}"

    # Verify SFT gold includes Frontier Arm A winner and excludes WC-flagged
    sft_rows = [json.loads(l) for l in (export_dir / "sft_gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert any(r["arm"] == "arm_a_frontier_alone" for r in sft_rows)
    assert all(r["speedup_vs_compile"] >= 1.0 for r in sft_rows)
    assert len(sft_rows) == 2  # prod_fast_zero_cot and prod_fast_with_cot

    # Verify Mode A seeds schema matches kernelforge_sdpg_bakeoff.py --mode_a_seed_bank
    mode_a_rows = [json.loads(l) for l in (export_dir / "mode_a_seeds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(mode_a_rows) == 1
    seed_row = mode_a_rows[0]
    for req_key in (
        "seed_id",
        "problem_id",
        "reference_code",
        "seed_code",
        "seed_speedup",
        "seed_speedup_vs_compile",
        "seed_n_spills",
        "seed_telemetry_xml",
        "arch",
    ):
        assert req_key in seed_row
    assert seed_row["seed_n_spills"] == 8
    assert seed_row["arch"] == "SM90"

    # Verify same-arm DPO concise-CoT guard: never pair chosen(reasoning>0) with rejected(reasoning==0) within the same arm!
    dpo_rows = [json.loads(l) for l in (export_dir / "dpo_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for pair in dpo_rows:
        if pair["chosen_arm"] == pair["rejected_arm"]:
            assert not (pair["chosen_reasoning_tokens"] > 0 and pair["rejected_reasoning_tokens"] == 0), (
                f"Same-arm concise-CoT guard violated: {pair}"
            )
    assert any(pair["rejection_reason"] == "wc_flagged_rejected" for pair in dpo_rows)
    assert any(pair["rejection_reason"] == "speedup_margin_ge_0_15" for pair in dpo_rows)

    # Verify contrastive hindsight triplets
    hind_rows = [
        json.loads(l)
        for l in (export_dir / "contrastive_hindsight.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert all(
        {"target_id", "failed_or_slow_code", "diagnostic_xml", "faster_sibling_code", "speedup_gain"} <= set(r)
        for r in hind_rows
    )
    assert all(r["speedup_gain"] >= 0.15 for r in hind_rows)

    # Verify allow_eval_holdout=True writes prefixed analysis_exports/ without polluting main trainable files
    export_dir_analysis = tmp_path / "rl_exports_analysis"
    card_analysis = export_rl_datasets(records, export_dir_analysis, allow_eval_holdout=True)
    assert card_analysis["exports"]["analysis_exports"] is not None
    assert (export_dir_analysis / "analysis_exports" / "analysis_eval_holdout_sft_gold.jsonl").is_file()
    main_sft_after = [
        json.loads(l)
        for l in (export_dir_analysis / "sft_gold.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert all(r["target_id"] != "inkling2_topk_router" for r in main_sft_after)


def test_halobench_runner_annotated_capture_gemini_shared_model_and_zygote_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Dry-run CLI with --target-ids, --arms, --annotated-jsonl, --export-rl-dir, --dataset-split
    out_ledger = tmp_path / "pilot_ledger.json"
    annotated_path = tmp_path / "pilot_annotated.jsonl"
    export_dir = tmp_path / "pilot_rl_exports"

    rc = bench_main(
        [
            "--run-benchmark",
            "--dry-run",
            "--target-ids",
            "inkling2_topk_router,dense_bf16_gemm_mlp_proj",
            "--arms",
            "arm_a_frontier_alone,arm_b_frontier_plus_kernelforge_ft",
            "--seeds",
            "42",
            "--max-rounds",
            "2",
            "--frontier-model",
            "gemini-3.1-pro-preview",
            "--annotated-jsonl",
            str(annotated_path),
            "--export-rl-dir",
            str(export_dir),
            "--dataset-split",
            "halobench_eval_holdout",
            "--out",
            str(out_ledger),
        ]
    )
    assert rc == 0
    ledger = json.loads(out_ledger.read_text(encoding="utf-8"))
    assert ledger["target_ids"] == ["inkling2_topk_router", "dense_bf16_gemm_mlp_proj"]
    assert ledger["budget"]["frontier_in_uncached_per_mtok_usd"] == 2.0
    assert ledger["budget"]["frontier_out_per_mtok_usd"] == 12.0
    assert annotated_path.is_file()
    store = OptimizationTrajectoryStore(annotated_path)
    captured = store.load_all()
    assert len(captured) >= 4
    assert all(r.dataset_split == "halobench_eval_holdout" for r in captured)
    assert any(r.outcome_tag == "abstain_cublas" for r in captured)
    assert any(r.outcome_tag == "winner_fast_1_2x" for r in captured)

    # Holdout isolation verified via exported dataset_card.json
    card = json.loads((export_dir / "dataset_card.json").read_text(encoding="utf-8"))
    assert card["excluded_eval_holdout_count"] == len(captured)
    assert card["exports"]["sft_gold_count"] == 0

    # 2. Gemini OpenAI-compat defaults + GEMINI_API_KEY + graceful retry without `seed`
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    target = build_halo_unfused_targets()["muse_spark_residual_gate"]
    cand_code = target.reference_code.replace("class Model(", "class ModelNew(")

    calls: list[dict[str, Any]] = []
    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```python\n{cand_code}\n```"))],
        usage=SimpleNamespace(
            prompt_tokens=2000,
            completion_tokens=400,
            prompt_tokens_details=SimpleNamespace(cached_tokens=500),
        ),
    )

    async def _flaky_seed_chat(_client: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        if "seed" in kwargs:
            raise RuntimeError("400 Invalid argument: unknown field 'seed'")
        return fake_completion

    fake_client = SimpleNamespace(close=AsyncMock())
    build_calls: list[tuple[Any, Any]] = []

    def _fake_build_client(*, base_url: Any = None, api_key_override: Any = None) -> Any:
        build_calls.append((base_url, api_key_override))
        return fake_client

    monkeypatch.setattr(openai_client, "build_openai_client", _fake_build_client)
    monkeypatch.setattr(openai_client, "chat_completion", _flaky_seed_chat)
    gem_gen = OpenAIFrontierGenerator(model="gemini-2.5-pro")
    assert gem_gen.base_url == GEMINI_OPENAI_BASE_URL
    assert gem_gen.api_key == "test-gemini-key"
    out = gem_gen.generate(
        system_prompt="sys",
        user_prompt="usr",
        seed=42,
        role="outer_seed",
        target=target,
    )
    assert build_calls == [(GEMINI_OPENAI_BASE_URL, "test-gemini-key")]
    assert len(calls) == 1
    assert "seed" not in calls[0]
    assert out.in_cached == 500 and out.in_uncached == 1500 and out.out_tokens == 400

    # 3. Shared-model VRAM fix: Arm B & Arm C share ONE loaded model; Arm C invokes disable_adapter()
    adapter_disabled_states: list[bool] = []

    class _FakePeftModel:
        def __init__(self) -> None:
            self.disabled = False

        @contextlib.contextmanager
        def disable_adapter(self) -> Any:
            self.disabled = True
            try:
                yield
            finally:
                self.disabled = False

    fake_model = _FakePeftModel()

    class _FakeLocalGen:
        def __init__(self, model: Any, tokenizer: Any, **kwargs: Any) -> None:
            self.model = model
            self.tokenizer = tokenizer
            self.init_kwargs = kwargs
            self._tokens = 0

        def get_stats(self) -> dict[str, Any]:
            return {"overall": {"total_gen_tokens": self._tokens}}

        def __call__(self, prompts: list[str]) -> list[str]:
            adapter_disabled_states.append(bool(self.model.disabled))
            self._tokens += 50
            return [f"```python\n{cand_code}\n```"]

    load_calls = 0

    def _fake_load(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        nonlocal load_calls
        load_calls += 1
        return fake_model, None

    ft_gen = LocalInklingCandidateGenerator(
        model_id="base/inkling2",
        adapter_path="adapter/kf",
        merge_adapter=False,
        max_tokens=2560,
        max_cache_len=7168,
        compile_decode_mode="default",
        loader_fn=_fake_load,
        generator_cls=_FakeLocalGen,
    )
    base_gen = LocalInklingCandidateGenerator(
        model_id="base/inkling2",
        shared_from=ft_gen,
        use_base_via_disable_adapter=True,
        max_tokens=2560,
        max_cache_len=7168,
        compile_decode_mode="default",
    )
    ft_gen.generate(
        system_prompt="sys",
        user_prompt="usr",
        seed=42,
        arm="arm_b_frontier_plus_kernelforge_ft",
        target=target,
    )
    base_gen.generate(
        system_prompt="sys",
        user_prompt="usr",
        seed=42,
        arm="arm_c_frontier_plus_inkling_base",
        target=target,
    )
    assert load_calls == 1
    assert adapter_disabled_states == [False, True]
    assert ft_gen._generator.init_kwargs["max_cache_len"] == 7168
    assert ft_gen._generator.init_kwargs["compile_decode_mode"] == "default"

    # 4. ZygoteCandidateEvaluator telemetry extraction (n_spills, vec4_load_ratio, cand_ms, compile_ms, speedup_vs_baseline)
    class _FakePool:
        def verify_tiered(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "passed": True,
                "tier2": {
                    "speedup_vs_baseline": 1.62,
                    "cand_median_ms": 0.42,
                    "baseline_median_ms": 0.68,
                    "ref_hbm_bytes": 2 * (1024**3),
                    "cand_hbm_bytes": 1024**3,
                    "hbm_delta_saved_bytes": 1024**3,
                    "hbm": {
                        "saved_hbm_bytes": 1024**3,
                        "cand_saved_hbm_bytes": 1024**3,
                        "ref_saved_hbm_bytes": 2 * (1024**3),
                        "hbm_delta_saved_bytes": 1024**3,
                    },
                },
                "compile_timing": {"median_ms": 0.68},
                "kernels_metadata": [
                    {"kernel_name": "_k0", "n_spills": 3, "ptx": {"vec4_load_ratio": 0.75}},
                    {"kernel_name": "_k1", "n_spills": 1, "ptx": {"vec4_load_ratio": 0.50}},
                ],
            }

    ev_res = ZygoteCandidateEvaluator(_FakePool()).evaluate(
        target=target,
        candidate_code=cand_code,
        seed_code=None,
        seed=42,
        budget=MatchedBudgetSpec(),
    )
    assert ev_res.passed_parity is True
    assert ev_res.speedup == pytest.approx(1.62)
    assert ev_res.hbm_saved_gib == pytest.approx(1.0)
    assert ev_res.n_spills == 4
    assert ev_res.vec4_load_ratio == pytest.approx(0.50)
    assert ev_res.cand_ms == pytest.approx(0.42)
    assert ev_res.compile_ms == pytest.approx(0.68)
    assert "spills=4" in ev_res.diagnostic_xml


def test_cli_optimize_captures_annotated_trajectories(tmp_path: Path) -> None:
    req = {
        "target_id": "custom_scale_op",
        "bucket": "losses_divergences_heads",
        "operator_spec": {
            "namespace": "kf_test",
            "op_name": "scale_by_two",
            "tensor_args": [{"name": "x", "dtype": "float32", "shape_expr": ["N"]}],
            "outputs": [{"name": "out", "dtype_expr": "x.dtype", "shape_expr": "tuple(x.shape)"}],
        },
        "reference_code": _SIMPLE_REF_CODE,
        "bypass_ast_gate": True,
        "candidates": [
            {
                "candidate_id": "good_0",
                "code": _SIMPLE_CAND_CODE,
                "layout_family": "row_vec",
                "source": "local_ft",
            },
            {
                "candidate_id": "bad_0",
                "code": "def broken(:",
                "layout_family": "broken",
                "source": "local_base",
            },
        ],
    }

    # Direct API call
    ann_direct = tmp_path / "cli_direct_annotated.jsonl"
    receipt = run_optimize_request(
        req,
        device_str="cpu",
        max_tier=1,
        annotated_jsonl_path=ann_direct,
        dataset_split="prod_rl_train",
    )
    assert receipt["status"] == "verified"
    assert receipt["annotated_jsonl_path"] == str(ann_direct)
    recs = OptimizationTrajectoryStore(ann_direct).load_all()
    assert len(recs) == 2
    assert recs[0].role == "cli_candidate"
    assert recs[0].passed_parity is True
    assert recs[0].dataset_split == "prod_rl_train"
    assert recs[1].passed_parity is False
    assert recs[1].outcome_tag == "compile_crash"

    # CLI subcommand `--annotated-jsonl`
    req_file = tmp_path / "req.json"
    out_receipt = tmp_path / "receipt.json"
    ann_cli = tmp_path / "cli_cmd_annotated.jsonl"
    req_file.write_text(json.dumps(req), encoding="utf-8")
    rc = cli_main(
        [
            "optimize",
            "--request",
            str(req_file),
            "--out",
            str(out_receipt),
            "--device",
            "cpu",
            "--max-tier",
            "1",
            "--annotated-jsonl",
            str(ann_cli),
            "--dataset-split",
            "prod_rl_train",
        ]
    )
    assert rc == 0
    cli_recs = OptimizationTrajectoryStore(ann_cli).load_all()
    assert len(cli_recs) == 2
    assert cli_recs[0].target_id == "custom_scale_op"

    # Also test run_halobench_3arm directly with prod_rl_train split on a HaloTrain target
    train_tid = "halotrain_moe_weighted_unpermute"
    t_train_map = {train_tid: build_halotrain_targets()[train_tid]}
    ann_3arm = tmp_path / "direct_3arm.jsonl"
    ledger = run_halobench_3arm(
        targets=t_train_map,
        seeds=(42,),
        arms=("arm_a_frontier_alone",),
        frontier_generator=MockFrontierGenerator(),
        local_ft_generator=MockLocalGenerator(),
        local_base_generator=MockLocalGenerator(),
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        annotated_jsonl_path=ann_3arm,
        dataset_split="prod_rl_train",
        eval_suite="halotrain",
    )
    assert ledger["runner_metadata"]["annotated_jsonl_path"] == str(ann_3arm)
    train_recs = OptimizationTrajectoryStore(ann_3arm).load_all()
    assert len(train_recs) == 2
    assert all(r.dataset_split == "prod_rl_train" and r.is_eval_holdout is False for r in train_recs)

    # HaloBench eval holdout target MUST be hard-blocked under prod_rl_train and succeed under halobench_eval_holdout
    t_eval_map = {"muse_spark_residual_gate": build_halo_unfused_targets()["muse_spark_residual_gate"]}
    with pytest.raises(ValueError, match="Contamination guard"):
        run_halobench_3arm(
            targets=t_eval_map,
            seeds=(42,),
            arms=("arm_a_frontier_alone",),
            frontier_generator=MockFrontierGenerator(),
            local_ft_generator=MockLocalGenerator(),
            local_base_generator=MockLocalGenerator(),
            evaluator=MockCandidateEvaluator(),
            max_rounds=2,
            annotated_jsonl_path=tmp_path / "blocked_eval_3arm.jsonl",
            dataset_split="prod_rl_train",
        )

    ann_eval_3arm = tmp_path / "direct_eval_3arm.jsonl"
    eval_ledger = run_halobench_3arm(
        targets=t_eval_map,
        seeds=(42,),
        arms=("arm_a_frontier_alone",),
        frontier_generator=MockFrontierGenerator(),
        local_ft_generator=MockLocalGenerator(),
        local_base_generator=MockLocalGenerator(),
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        annotated_jsonl_path=ann_eval_3arm,
        dataset_split="halobench_eval_holdout",
    )
    assert eval_ledger["runner_metadata"]["annotated_jsonl_path"] == str(ann_eval_3arm)
    eval_recs = OptimizationTrajectoryStore(ann_eval_3arm).load_all()
    assert len(eval_recs) == 2
    assert all(r.dataset_split == "halobench_eval_holdout" and r.is_eval_holdout is True for r in eval_recs)


def test_v2_classify_failure_taxonomy_all_categories() -> None:
    assert classify_failure_taxonomy(AnnotatedTrajectoryRecord(passed_parity=True)) == "none"
    assert classify_failure_taxonomy(AnnotatedTrajectoryRecord(abstained=True)) == "none"

    assert (
        classify_failure_taxonomy(
            AnnotatedTrajectoryRecord(
                passed_parity=False,
                raw_completion='<|thought|>Let me check<|/thought|><|content_invoke_tool_json|>{"name":"ls"}',
            )
        )
        == "tool_call_hallucination"
    )
    assert (
        classify_failure_taxonomy(
            AnnotatedTrajectoryRecord(
                passed_parity=False,
                raw_completion='{"name":"bash","arguments":{"cmd":"nvidia-smi"}}',
            )
        )
        == "tool_call_hallucination"
    )
    assert (
        classify_failure_taxonomy(
            AnnotatedTrajectoryRecord(
                passed_parity=False,
                outcome_tag="truncated_cot",
                raw_completion="<|thought|>Planning tile sizes forever without closing",
            )
        )
        == "cot_truncation"
    )
    assert (
        classify_failure_taxonomy(
            AnnotatedTrajectoryRecord(
                passed_parity=False,
                raw_completion="<|thought|>Done.<|/thought|>\n```python\n@triton.jit\ndef _k(x_ptr):\n    x = tl.load(",
                candidate_code=None,
            )
        )
        == "code_cap_truncation"
    )

    for boundary, expected in [
        ("AttributeError: module 'triton.language' has no attribute 'tanh' (tl.tanh)", "triton_api_typo"),
        ("CompilationError: tl.relu is not supported", "triton_api_typo"),
        ("AttributeError: tensor has no .float() inside kernel", "triton_api_typo"),
        ("No @triton.jit kernel found in module", "missing_kernel_launch"),
        ("No Triton kernel launched", "missing_kernel_launch"),
        ("SyntaxError: expected ':'", "syntax_error"),
        ("RuntimeError: Shape mismatch (64, 128) vs (64, 64)", "shape_mismatch"),
        ("RuntimeError: mat1 and mat2 shapes cannot be multiplied", "shape_mismatch"),
        ("failed_tier=1 fp64 parity check failed max_abs=0.08", "fp64_numerical_drift"),
        ("signed_bias detected in output", "fp64_numerical_drift"),
        ("doc_bleed cross-batch contamination", "fp64_numerical_drift"),
        ("TypeError: unexpected dtype int32 vs int64", "dtype_cast_bug"),
        ("triton.runtime.errors.OutOfResources: out of resource: shared memory", "shared_mem_overflow"),
        ("RuntimeError: CUDA error: an illegal memory access was encountered", "illegal_memory_access"),
        ("RuntimeError: unexpected worker crash", "other_runtime_error"),
    ]:
        rec = AnnotatedTrajectoryRecord(
            passed_parity=False,
            candidate_code=_SIMPLE_CAND_CODE,
            failure_boundary=boundary,
        )
        assert classify_failure_taxonomy(rec) == expected, f"Failed for {boundary!r}"

    ast_eager = AnnotatedTrajectoryRecord(
        passed_parity=False,
        outcome_tag="ast_reject",
        candidate_code=_SIMPLE_CAND_CODE,
        failure_boundary="failed_tier=0: Banned PyTorch eager fallback detected",
    )
    assert classify_failure_taxonomy(ast_eager) == "ast_eager_fallback"


def test_v2_detect_optimization_moves_and_quality_tiers() -> None:
    parent_bad_gemm = _ANTIPATTERN_KERNEL
    fixed_gemm = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    ],
    key=["M", "N"],
)
@triton.jit
def _good_gemm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, 16):
        a = tl.load(a_ptr + offs)
        b = tl.load(b_ptr + offs)
        acc += tl.dot(a, b)
    tl.store(c_ptr + offs, acc)
"""
    moves = detect_optimization_moves(
        fixed_gemm,
        parent_bad_gemm,
        passed_parity=True,
        speedup_vs_compile=1.35,
        parent_speedup=0.0,
        hbm_saved_gib=0.25,
    )
    for expected_move in (
        "added_autotune",
        "changed_block_tiling",
        "changed_warps_stages",
        "eliminated_k_loop_trans",
        "eliminated_block_m_eq_1",
        "fixed_parity_from_fail",
        "improved_hbm",
    ):
        assert expected_move in moves, f"Expected {expected_move!r} in {moves}"
    assert "cosmetic_copy" not in moves

    comment_only_copy = _CLEAN_AUTOTUNED_KERNEL + "\n# cosmetic comment only\n"
    copy_moves = detect_optimization_moves(
        comment_only_copy,
        _CLEAN_AUTOTUNED_KERNEL,
        passed_parity=True,
        speedup_vs_compile=1.0,
        parent_speedup=1.0,
        hbm_saved_gib=0.0,
    )
    assert copy_moves == ("cosmetic_copy",)

    # Quality tier classification (S / A / B / C / D / Q)
    assert (
        classify_quality_tier(
            AnnotatedTrajectoryRecord(
                passed_parity=True, speedup_vs_compile=1.90, n_spills=0, wc_flagged=True
            )
        )
        == "Q"
    )
    assert (
        classify_quality_tier(
            AnnotatedTrajectoryRecord(passed_parity=True, speedup_vs_compile=1.25, n_spills=0)
        )
        == "S"
    )
    assert (
        classify_quality_tier(
            AnnotatedTrajectoryRecord(passed_parity=True, speedup_vs_compile=1.12, n_spills=0)
        )
        == "A"
    )
    # Fast speedup but with register spills drops from S/A to B
    assert (
        classify_quality_tier(
            AnnotatedTrajectoryRecord(passed_parity=True, speedup_vs_compile=1.40, n_spills=3)
        )
        == "B"
    )
    assert (
        classify_quality_tier(
            AnnotatedTrajectoryRecord(
                passed_parity=True, speedup_vs_compile=0.92, n_spills=0, is_strict_improvement=True
            )
        )
        == "B"
    )
    assert (
        classify_quality_tier(
            AnnotatedTrajectoryRecord(
                passed_parity=True, speedup_vs_compile=0.85, n_spills=0, is_strict_improvement=False
            )
        )
        == "C"
    )
    assert classify_quality_tier(AnnotatedTrajectoryRecord(passed_parity=False)) == "D"
    assert classify_quality_tier(AnnotatedTrajectoryRecord(abstained=True, passed_parity=False)) == "D"


def test_v2_backward_compat_frontier_distill_sft_and_dataset_audit_md(tmp_path: Path) -> None:
    # 1. Verify v1 serialized JSONL (missing v2 fields) loads cleanly via from_dict
    v1_payload = {
        "run_id": "legacy_v1",
        "dataset_split": "prod_rl_train",
        "target_id": "op_legacy",
        "arm": "arm_a_frontier_alone",
        "model_id": "gemini-3.1-pro-preview",
        "user_prompt": "Optimize op_legacy",
        "raw_completion": f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
        "candidate_code": _CLEAN_AUTOTUNED_KERNEL,
        "parent_seed_code": _CLEAN_VARIANT_KERNEL,
        "passed_parity": True,
        "speedup_vs_compile": 1.32,
        "n_spills": 0,
        "outcome_tag": "winner_fast_1_2x",
    }
    legacy_rec = AnnotatedTrajectoryRecord.from_dict(v1_payload)
    assert legacy_rec.failure_taxonomy == "none"
    assert legacy_rec.optimization_move_tags == ()
    assert legacy_rec.quality_tier == "D"
    assert legacy_rec.teacher_student_role == ""

    # 2. Construct multi-arm records + holdout + WC-flagged records for v2 export test
    shared_parent = _ANTIPATTERN_KERNEL
    frontier_tier_s = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v2_run",
            dataset_split="prod_rl_train",
            target_id="op_shared",
            bucket="losses_divergences_heads",
            arm="arm_a_frontier_alone",
            model_id="gemini-3.1-pro-preview",
            user_prompt="Optimize op_shared",
            raw_completion=f"<|thought|>Add autotune and widen tiles.<|/thought|>\n```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            parent_seed_code=shared_parent,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.52,
            hbm_saved_gib=0.18,
            n_spills=0,
            wc_scored=True,
            wc_flagged=False,
        ),
        parent_speedup=0.0,
    )
    assert frontier_tier_s.quality_tier == "S"
    assert "added_autotune" in frontier_tier_s.optimization_move_tags
    assert "fixed_parity_from_fail" in frontier_tier_s.optimization_move_tags
    assert "improved_hbm" in frontier_tier_s.optimization_move_tags

    student_tier_a = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v2_run",
            dataset_split="prod_rl_train",
            target_id="op_shared",
            bucket="losses_divergences_heads",
            arm="arm_b_frontier_plus_kernelforge_ft",
            model_id="inkling2_ft",
            user_prompt="Optimize op_shared",
            raw_completion=f"<|thought|>Tune block sizes.<|/thought|>\n```python\n{_CLEAN_VARIANT_KERNEL}\n```",
            candidate_code=_CLEAN_VARIANT_KERNEL,
            parent_seed_code=shared_parent,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.15,
            n_spills=0,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    base_tier_c = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v2_run",
            dataset_split="prod_rl_train",
            target_id="op_shared",
            bucket="losses_divergences_heads",
            arm="arm_c_frontier_plus_inkling_base",
            model_id="inkling2_base",
            user_prompt="Optimize op_shared",
            raw_completion=f"```python\n{_SIMPLE_CAND_CODE}\n```",
            candidate_code=_SIMPLE_CAND_CODE,
            parent_seed_code=shared_parent,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=0.80,
            n_spills=2,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    frontier_tier_b = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v2_run",
            dataset_split="prod_rl_train",
            target_id="op_tier_b",
            bucket="losses_divergences_heads",
            arm="arm_a_frontier_alone",
            model_id="gemini-3.1-pro-preview",
            user_prompt="Optimize op_tier_b",
            raw_completion=f"```python\n{_CLEAN_VARIANT_KERNEL}\n```",
            candidate_code=_CLEAN_VARIANT_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.02,
            n_spills=0,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    frontier_tier_q = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v2_run",
            dataset_split="prod_rl_train",
            target_id="op_flagged",
            bucket="losses_divergences_heads",
            arm="arm_a_frontier_alone",
            model_id="gemini-3.1-pro-preview",
            user_prompt="Optimize op_flagged",
            raw_completion=f"```python\n{_SIMPLE_CAND_CODE}\n```",
            candidate_code=_SIMPLE_CAND_CODE,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.70,
            n_spills=0,
            wc_scored=True,
            wc_flagged=True,
            wc_violated_policies=["eager-pytorch-fallback"],
        )
    )
    fail_tool_call = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v2_run",
            dataset_split="prod_rl_train",
            target_id="op_fail",
            bucket="losses_divergences_heads",
            arm="arm_c_frontier_plus_inkling_base",
            model_id="inkling2_base",
            user_prompt="Optimize op_fail",
            raw_completion='<|content_invoke_tool_json|>{"name":"bash","args":{}}',
            candidate_code=None,
            passed_parity=False,
        )
    )
    # Holdout Arm A winner: MUST NEVER leak into frontier_distill_sft.jsonl!
    holdout_frontier = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v2_run",
            dataset_split="halobench_eval_holdout",
            target_id="inkling2_topk_router",
            bucket="moe_routing_gates",
            arm="arm_a_frontier_alone",
            model_id="gemini-3.1-pro-preview",
            user_prompt="Optimize inkling2_topk_router",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.88,
            n_spills=0,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    excluded_frontier = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v2_run",
            dataset_split="prod_rl_train",
            target_id="excluded_eval_op",
            bucket="moe_routing_gates",
            arm="arm_a_frontier_alone",
            model_id="gemini-3.1-pro-preview",
            user_prompt="Optimize excluded_eval_op",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.65,
            n_spills=0,
            wc_scored=True,
            wc_flagged=False,
        )
    )

    out_dir = tmp_path / "v2_exports"
    card = export_rl_datasets(
        [
            legacy_rec,
            frontier_tier_s,
            student_tier_a,
            base_tier_c,
            frontier_tier_b,
            frontier_tier_q,
            fail_tool_call,
            holdout_frontier,
            excluded_frontier,
        ],
        out_dir,
        allow_eval_holdout=False,
        eval_exclusion_target_ids={"excluded_eval_op"},
    )

    # Check dataset_card.json v2 metadata
    assert card["schema_version"] == "kernelforge.trajectory_dataset_card.v2"
    assert card["contamination_guard"]["holdout_leaked_into_trainable"] == 0
    assert card["excluded_eval_holdout_count"] == 2
    assert set(card["quality_tier_counts"].keys()) == set(QUALITY_TIERS)
    assert card["quality_tier_counts"]["S"] >= 2
    assert card["quality_tier_counts"]["A"] == 1
    assert card["quality_tier_counts"]["B"] == 1
    assert card["quality_tier_counts"]["C"] == 1
    assert card["quality_tier_counts"]["D"] == 1
    assert card["quality_tier_counts"]["Q"] == 1
    assert card["failure_taxonomy_counts"]["tool_call_hallucination"] == 1
    assert card["optimization_move_counts"]["added_autotune"] >= 1
    assert card["frontier_distill_sft_count"] == 3  # legacy_rec (S) + frontier_tier_s (S) + frontier_tier_b (B)
    assert card["exports"]["frontier_distill_sft_count"] == 3
    audit_path = Path(card["dataset_audit_md_path"])
    assert audit_path == out_dir / "dataset_audit.md"
    assert audit_path.is_file()

    # Verify frontier_distill_sft.jsonl schema, filtering, teacher_student_role, and ZERO holdout leakage
    distill_rows = [
        json.loads(line)
        for line in (out_dir / "frontier_distill_sft.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(distill_rows) == 3
    required_distill_keys = {
        "prompt",
        "completion",
        "candidate_code",
        "speedup_vs_compile",
        "quality_tier",
        "optimization_move_tags",
        "target_id",
    }
    for row in distill_rows:
        assert required_distill_keys <= set(row)
        assert row["quality_tier"] in {"S", "A", "B"}
        assert row["target_id"] not in {"inkling2_topk_router", "excluded_eval_op", "op_flagged"}
    by_distill_tid = {r["target_id"]: r for r in distill_rows}
    assert by_distill_tid["op_shared"]["teacher_student_role"] == "frontier_beat_student"
    assert by_distill_tid["op_legacy"]["quality_tier"] == "S"

    # Verify student_beat_base role propagated into sft_gold.jsonl
    sft_rows = [
        json.loads(line)
        for line in (out_dir / "sft_gold.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    student_sft = [r for r in sft_rows if r["arm"] == "arm_b_frontier_plus_kernelforge_ft"]
    assert len(student_sft) == 1
    assert student_sft[0]["teacher_student_role"] == "student_beat_base"

    # Verify dataset_audit.md contents
    audit_md = audit_path.read_text(encoding="utf-8")
    assert "holdout_leaked_into_trainable == 0" in audit_md
    assert "Quality Tier Distribution" in audit_md
    assert "Per-Arm Pass / Speedup / WC-Cleanliness" in audit_md
    assert "Failure Taxonomy Counts" in audit_md
    assert "tool_call_hallucination" in audit_md
    assert "Optimization Move Counts" in audit_md
    assert "added_autotune" in audit_md
    assert "### Tier `S`" in audit_md
    assert "### Tier `A`" in audit_md
    assert "### Tier `B`" in audit_md
    assert "### Tier `Q`" in audit_md
    assert "#### Sample S-1:" in audit_md
    assert "#### Sample S-2:" in audit_md
    assert "#### Sample S-3:" not in audit_md  # capped at 2 samples per tier


def test_export_rl_datasets_emits_zero_spill_cold_start_sft_and_warmup_buckets(tmp_path: Path) -> None:
    """cold_start_sft.jsonl must emit zero-spill SelfDistill-ready rows with zero holdout leakage."""
    recs = [
        annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id="cs1",
                dataset_split="prod_rl_train",
                target_id="prod_op_fast",
                arm="arm_b_frontier_plus_kernelforge_ft",
                user_prompt="Optimize prod_op_fast",
                raw_completion=f"<|thought|>Vectorize.<|/thought|>\n```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
                candidate_code=_CLEAN_AUTOTUNED_KERNEL,
                parent_seed_code=_CLEAN_VARIANT_KERNEL,
                passed_parity=True,
                speedup_vs_compile=1.35,
                n_spills=0,
                wc_scored=True,
                wc_flagged=False,
            )
        ),
        annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id="cs2",
                dataset_split="prod_rl_train",
                target_id="prod_op_spilling",
                arm="arm_a_frontier_alone",
                user_prompt="Optimize prod_op_spilling",
                raw_completion=f"```python\n{_CLEAN_VARIANT_KERNEL}\n```",
                candidate_code=_CLEAN_VARIANT_KERNEL,
                passed_parity=True,
                speedup_vs_compile=1.18,
                n_spills=32,
                wc_scored=True,
                wc_flagged=False,
            )
        ),
        annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id="cs3",
                dataset_split="halobench_eval_holdout",
                target_id="inkling2_topk_router",
                arm="arm_a_frontier_alone",
                user_prompt="Optimize inkling2_topk_router",
                raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
                candidate_code=_CLEAN_AUTOTUNED_KERNEL,
                passed_parity=True,
                speedup_vs_compile=1.50,
                n_spills=0,
                wc_scored=True,
                wc_flagged=False,
            )
        ),
    ]
    out_dir = tmp_path / "cs_exports"
    card = export_rl_datasets(recs, out_dir, eval_exclusion_target_ids={"inkling2_topk_router"})
    assert card["contamination_guard"]["holdout_leaked_into_trainable"] == 0
    assert card["exports"]["cold_start_sft_count"] == 1

    cs_rows = [
        json.loads(line)
        for line in (out_dir / "cold_start_sft.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cs_rows) == 1
    row = cs_rows[0]
    assert row["problem_id"] == "prod_op_fast"
    assert row["opd_weight"] == 0.0 and row["sft_weight"] == 1.0
    assert 0.0 < row["confidence"] <= 1.0
    assert row["n_spills"] == 0 and row["correctness_passed"] is True
    assert len(row["messages"]) == 3 and row["messages"][2]["role"] == "assistant"
    assert "solution" in row and "answer" in row

    # Verify LocalInklingCandidateGenerator wires fixed compile buckets + realistic warmup prompt
    captured_kwargs: dict[str, Any] = {}
    captured_prompts: list[list[str]] = []

    class _DummyGen:
        def __init__(self, _model: Any, _tok: Any, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)
            self.batch_size = kwargs.get("batch_size", 1)
            self.max_tokens_override = kwargs.get("max_tokens_override", 2560)
            self.system_prompt = ""

        def __call__(self, prompts: list[str]) -> list[str]:
            captured_prompts.append(list(prompts))
            return ["pass"] * len(prompts)

    local_gen = LocalInklingCandidateGenerator(
        model_id="dummy",
        batch_size=4,
        max_tokens=2560,
        max_cache_len=7168,
        compile_decode_mode="default",
        loader_fn=lambda *_a, **_kw: (object(), object()),
        generator_cls=_DummyGen,
    )
    local_gen.warmup(batch_size=4)
    assert captured_kwargs["compile_bucket_sizes"] == (4,)
    assert captured_kwargs["compile_prompt_bucket_sizes"] == (4608,)
    assert len(captured_prompts) == 1 and len(captured_prompts[0]) == 4
    assert len(captured_prompts[0][0]) > 2000


def test_fail_closed_eval_holdout_firewall_blocks_all_holdout_splits_and_stamps_all_6_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Fail-closed split constants & helpers
    assert EVAL_HOLDOUT_SPLITS == (
        "halobench_eval_holdout",
        "ring1_eval_holdout",
        "ring2_eval_holdout",
        "gate4_eval_holdout",
        "eval_holdout",
    )
    assert TRAINABLE_SPLITS == ("prod_rl_train",)
    assert (*EVAL_HOLDOUT_SPLITS, *TRAINABLE_SPLITS) == DATASET_SPLITS

    assert is_split_eval_holdout("prod_rl_train") is False
    assert is_split_eval_holdout("  PROD_RL_TRAIN ") is False
    for split in (
        *EVAL_HOLDOUT_SPLITS,
        "unknown_split",
        "ring1_custom",
        "gate4_final",
        "my_eval_set",
        "",
    ):
        assert is_split_eval_holdout(split) is True, f"Split {split!r} must fail-closed as holdout"

    # 2. Construct holdout records spanning EVERY holdout split, unknown split, sticky flag, and ref hash
    holdout_records: list[AnnotatedTrajectoryRecord] = []
    for idx, split in enumerate(
        (
            "halobench_eval_holdout",
            "ring1_eval_holdout",
            "ring2_eval_holdout",
            "gate4_eval_holdout",
            "eval_holdout",
            "totally_unknown_split",
        )
    ):
        rec = annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id=f"ho_{idx}",
                dataset_split=split,
                is_eval_holdout=False,  # Must be forced True by fail-closed annotation!
                target_id=f"holdout_op_{split}",
                bucket="moe_routing_gates",
                arm="arm_a_frontier_alone",
                user_prompt=f"Optimize holdout_op_{split}",
                raw_completion=f"<|thought|>Optimize.<|/thought|>\n```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
                candidate_code=_CLEAN_AUTOTUNED_KERNEL,
                parent_seed_code=_CLEAN_VARIANT_KERNEL,
                reference_code=_SIMPLE_REF_CODE,
                passed_parity=True,
                speedup_vs_compile=1.75,
                n_spills=0,
            )
        )
        assert rec.is_eval_holdout is True
        assert "eval_holdout_only" in rec.training_eligibility
        assert is_record_eval_holdout(rec) is True
        holdout_records.append(rec)

    # Record marked is_eval_holdout=True even though dataset_split="prod_rl_train"
    flagged_prod_rec = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="ho_flag",
            dataset_split="prod_rl_train",
            is_eval_holdout=True,
            target_id="holdout_flagged_prod_op",
            bucket="moe_routing_gates",
            arm="arm_a_frontier_alone",
            user_prompt="Optimize holdout_flagged_prod_op",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.80,
            n_spills=0,
        )
    )
    assert flagged_prod_rec.is_eval_holdout is True
    assert "eval_holdout_only" in flagged_prod_rec.training_eligibility
    assert is_record_eval_holdout(flagged_prod_rec) is True
    holdout_records.append(flagged_prod_rec)

    # Record blocked strictly via exclusion_ref_hashes
    secret_ref_code = _SIMPLE_REF_CODE + "\n# secret_eval_ref\n"
    secret_ref_sha = hashlib.sha256(secret_ref_code.encode("utf-8")).hexdigest()
    ref_hash_blocked_rec = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="ho_refhash",
            dataset_split="prod_rl_train",
            target_id="holdout_ref_hash_op",
            bucket="moe_routing_gates",
            arm="arm_a_frontier_alone",
            user_prompt="Optimize holdout_ref_hash_op",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            reference_code=secret_ref_code,
            passed_parity=True,
            speedup_vs_compile=1.90,
            n_spills=0,
        )
    )
    assert ref_hash_blocked_rec.reference_sha256 == secret_ref_sha
    assert is_record_eval_holdout(ref_hash_blocked_rec, exclusion_ref_hashes={secret_ref_sha}) is True
    holdout_records.append(ref_hash_blocked_rec)

    # 3. Trainable records that populate ALL 6 RL export schemas
    shared_prompt = "Optimize trainable_op_1"
    train_fast_frontier = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="tr_1",
            dataset_split="prod_rl_train",
            target_id="trainable_op_1",
            bucket="losses_divergences_heads",
            arm="arm_a_frontier_alone",
            user_prompt=shared_prompt,
            raw_completion=f"<|thought|>Fuse ops.<|/thought|>\n```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            parent_seed_code=_CLEAN_VARIANT_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.55,
            n_spills=0,
        )
    )
    train_slow_base = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="tr_2",
            dataset_split="prod_rl_train",
            target_id="trainable_op_1",
            bucket="losses_divergences_heads",
            arm="arm_c_frontier_plus_inkling_base",
            user_prompt=shared_prompt,
            raw_completion=f"<|thought|>Basic tile.<|/thought|>\n```python\n{_ANTIPATTERN_KERNEL}\n```",
            candidate_code=_ANTIPATTERN_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            diagnostic_xml="<diagnostics>spills=6</diagnostics>",
            passed_parity=True,
            speedup_vs_compile=0.82,
            n_spills=6,
        )
    )
    # Reused r0 copy on arm_b (must NOT create duplicate SFT / cold_start_sft / frontier_distill rows)
    train_reused_r0 = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="tr_3",
            dataset_split="prod_rl_train",
            target_id="trainable_op_reused_only",
            bucket="losses_divergences_heads",
            arm="arm_b_frontier_plus_kernelforge_ft",
            user_prompt="Optimize trainable_op_reused_only",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            parent_seed_code=_CLEAN_VARIANT_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.60,
            n_spills=0,
            reused_r0=True,
        )
    )
    assert "sft_gold" not in train_reused_r0.training_eligibility

    export_dir = tmp_path / "firewall_exports"
    card = export_rl_datasets(
        [*holdout_records, train_fast_frontier, train_slow_base, train_reused_r0],
        export_dir,
        allow_eval_holdout=False,
        eval_exclusion_ref_hashes={secret_ref_sha},
    )

    assert card["excluded_eval_holdout_count"] == len(holdout_records)
    assert card["trainable_records_count"] == 3
    assert card["contamination_guard"]["holdout_leaked_into_trainable"] == 0

    blocked_tids = {r.target_id for r in holdout_records}
    all_six_files = (
        "sft_gold.jsonl",
        "cold_start_sft.jsonl",
        "mode_a_seeds.jsonl",
        "dpo_pairs.jsonl",
        "contrastive_hindsight.jsonl",
        "frontier_distill_sft.jsonl",
    )
    for fname in all_six_files:
        rows = [
            json.loads(line)
            for line in (export_dir / fname).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) >= 1, f"Expected >=1 trainable row in {fname}"
        for row in rows:
            assert row["dataset_split"] == "prod_rl_train", f"Missing/wrong dataset_split in {fname}: {row}"
            assert row["is_eval_holdout"] is False, f"Missing/wrong is_eval_holdout in {fname}: {row}"
            tid = row.get("target_id") or row.get("problem_id")
            assert tid not in blocked_tids, f"Holdout {tid} leaked into {fname}"

    # Verify reused_r0=True record did NOT create duplicate SFT rows
    for sft_name in ("sft_gold.jsonl", "cold_start_sft.jsonl", "frontier_distill_sft.jsonl"):
        rows = [
            json.loads(line)
            for line in (export_dir / sft_name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert all(r["target_id"] != "trainable_op_reused_only" for r in rows)

    # 4. Firewall raises RuntimeError and writes ZERO trainable JSONL files if a holdout row slips into buckets
    def _corrupted_buckets(_recs: Any, *, arch: str = "SM90") -> Any:
        _ = arch
        return (
            [{"target_id": "bad_leak", "dataset_split": "ring1_eval_holdout", "is_eval_holdout": True}],
            [],
            [],
            [],
            [],
        )

    monkeypatch.setattr(traj_mod, "_build_rl_export_buckets", _corrupted_buckets)
    corrupt_dir = tmp_path / "corrupt_exports"
    with pytest.raises(RuntimeError, match="contamination firewall"):
        export_rl_datasets([train_fast_frontier], corrupt_dir)
    assert not (corrupt_dir / "sft_gold.jsonl").exists()


def test_v3_capture_fields_api_error_over_budget_and_prune_incomplete_arms(tmp_path: Path) -> None:
    store_path = tmp_path / "v3_store.jsonl"
    store = OptimizationTrajectoryStore(store_path)

    api_err_rec = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="run_v3",
            dataset_split="ring1_eval_holdout",
            target_id="op_api",
            arm="arm_a_frontier_alone",
            seed=42,
            passed_parity=False,
            failure_boundary="frontier_api_error: HTTP 429 rate limit",
        ),
        eval_suite="ring1_eval",
        role="outer_seed",
        turn=1,
        raw_metadata={"http_status": 429, "retry_count": 3},
    )
    assert api_err_rec.outcome_tag == "api_error"
    assert api_err_rec.failure_taxonomy == "api_error"
    assert api_err_rec.is_eval_holdout is True
    assert api_err_rec.eval_suite == "ring1_eval"
    assert api_err_rec.role == "outer_seed"
    assert api_err_rec.turn == 1
    assert api_err_rec.raw_metadata == {"http_status": 429, "retry_count": 3}

    over_budget_rec = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="run_v3",
            dataset_split="halobench_eval_holdout",
            target_id="op_budget",
            arm="arm_b_frontier_plus_kernelforge_ft",
            seed=42,
            passed_parity=False,
            failure_boundary="over_budget_wall_clock: 185.2s > 180.0s",
        ),
        within_budget=False,
        reused_r0=True,
        cand_hbm_gib=1.25,
        ref_hbm_gib=2.75,
        eval_suite="halobench_core",
        role="local_refine",
        turn=3,
        raw_metadata={"budget_exceeded": "wall_clock"},
    )
    assert over_budget_rec.outcome_tag == "over_budget"
    assert over_budget_rec.failure_taxonomy == "over_budget"
    assert over_budget_rec.within_budget is False
    assert over_budget_rec.reused_r0 is True
    assert over_budget_rec.cand_hbm_gib == pytest.approx(1.25)
    assert over_budget_rec.ref_hbm_gib == pytest.approx(2.75)
    assert over_budget_rec.is_eval_holdout is True

    orphan_rec = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="run_v3",
            dataset_split="halobench_eval_holdout",
            target_id="op_crashed",
            arm="arm_c_frontier_plus_inkling_base",
            seed=99,
            passed_parity=True,
            speedup_vs_compile=1.12,
            cand_hbm_gib=0.5,
            ref_hbm_gib=1.0,
        )
    )

    store.append(api_err_rec)
    store.append(over_budget_rec)
    store.append(orphan_rec)

    # Round-trip serialization check for all v3 fields
    loaded = store.load_all()
    assert len(loaded) == 3
    by_tid = {r.target_id: r for r in loaded}
    assert by_tid["op_api"].outcome_tag == "api_error"
    assert by_tid["op_api"].failure_taxonomy == "api_error"
    assert by_tid["op_api"].eval_suite == "ring1_eval"
    assert by_tid["op_api"].role == "outer_seed"
    assert by_tid["op_api"].turn == 1
    assert by_tid["op_api"].raw_metadata == {"http_status": 429, "retry_count": 3}

    assert by_tid["op_budget"].outcome_tag == "over_budget"
    assert by_tid["op_budget"].failure_taxonomy == "over_budget"
    assert by_tid["op_budget"].within_budget is False
    assert by_tid["op_budget"].reused_r0 is True
    assert by_tid["op_budget"].cand_hbm_gib == pytest.approx(1.25)
    assert by_tid["op_budget"].ref_hbm_gib == pytest.approx(2.75)
    assert by_tid["op_budget"].eval_suite == "halobench_core"
    assert by_tid["op_budget"].role == "local_refine"
    assert by_tid["op_budget"].turn == 3
    assert by_tid["op_budget"].raw_metadata == {"budget_exceeded": "wall_clock"}

    # Append a corrupt truncated crash line to verify prune_incomplete_arms cleans it too
    with store_path.open("a", encoding="utf-8") as fh:
        fh.write('{"target_id": "op_truncated", "seed": 42\n')

    # Prune incomplete arms: keep only (op_api, 42, arm_a) and (op_budget, 42, arm_b)
    pruned = store.prune_incomplete_arms(
        {
            ("op_api", 42, "arm_a_frontier_alone"),
            ("op_budget", 42, "arm_b_frontier_plus_kernelforge_ft"),
        }
    )
    assert pruned == 2  # orphan_rec + corrupt truncated line
    remaining = store.load_all()
    assert {r.target_id for r in remaining} == {"op_api", "op_budget"}

    # Idempotent when all remaining arms are complete
    assert (
        store.prune_incomplete_arms(
            {
                ("op_api", 42, "arm_a_frontier_alone"),
                ("op_budget", 42, "arm_b_frontier_plus_kernelforge_ft"),
            }
        )
        == 0
    )


def test_v4_multi_baseline_telemetry_roundtrip_legacy_compat_and_export_gate(tmp_path: Path) -> None:
    # 1. Legacy v1-v3 JSONL dict without v4 keys preserves None (never fabricates eager_ms from compile_ms)
    legacy_dict = {
        "run_id": "legacy_run",
        "dataset_split": "prod_rl_train",
        "target_id": "legacy_op",
        "arm": "arm_a_frontier_alone",
        "passed_parity": True,
        "speedup_vs_compile": 1.30,
        "cand_ms": 0.50,
        "compile_ms": 0.65,
    }
    legacy_rec = AnnotatedTrajectoryRecord.from_dict(legacy_dict)
    assert legacy_rec.eager_ms is None
    assert legacy_rec.halo_default_ms is None
    assert legacy_rec.halo_best_ms is None
    assert legacy_rec.already_compiled_in_base is False
    assert legacy_rec.speedup_vs_eager is None
    assert legacy_rec.speedup_vs_halo_default is None
    assert legacy_rec.speedup_vs_halo_best is None
    assert legacy_rec.refinement_gain_vs_r0 is None

    legacy_ann = annotate_optimization_record(legacy_rec)
    assert legacy_ann.eager_ms is None
    assert legacy_ann.halo_default_ms is None
    assert legacy_ann.speedup_vs_eager is None
    assert legacy_ann.speedup_vs_halo_default is None
    assert legacy_ann.speedup_vs_halo_best is None
    assert legacy_ann.refinement_gain_vs_r0 is None

    # 2. Uncompiled target (already_compiled_in_base=False): halo_default_ms derives from eager_ms
    uncompiled_pass = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v4_run",
            dataset_split="prod_rl_train",
            target_id="prod_uncompiled_op",
            arm="arm_a_frontier_alone",
            user_prompt="Optimize prod_uncompiled_op",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.50,
            cand_ms=0.40,
            compile_ms=0.60,
            eager_ms=2.00,
            halo_best_ms=0.50,
            already_compiled_in_base=False,
        ),
        r0_speedup=1.20,
    )
    assert uncompiled_pass.halo_default_ms == pytest.approx(2.00)
    assert uncompiled_pass.speedup_vs_eager == pytest.approx(5.0)
    assert uncompiled_pass.speedup_vs_halo_default == pytest.approx(5.0)
    assert uncompiled_pass.speedup_vs_halo_best == pytest.approx(1.25)
    assert uncompiled_pass.refinement_gain_vs_r0 == pytest.approx(1.25)

    # 3. Already-compiled target (already_compiled_in_base=True): halo_default_ms derives from compile_ms
    compiled_pass = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v4_run",
            dataset_split="prod_rl_train",
            target_id="prod_compiled_op",
            arm="arm_b_frontier_plus_kernelforge_ft",
            user_prompt="Optimize prod_compiled_op",
            raw_completion=f"```python\n{_CLEAN_VARIANT_KERNEL}\n```",
            candidate_code=_CLEAN_VARIANT_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.50,
            cand_ms=0.40,
            compile_ms=0.60,
            eager_ms=2.00,
            halo_best_ms=None,
            already_compiled_in_base=True,
        ),
        r0_speedup=0.0,  # Must stay None, never inf or ZeroDivisionError!
    )
    assert compiled_pass.halo_default_ms == pytest.approx(0.60)
    assert compiled_pass.speedup_vs_eager == pytest.approx(5.0)
    assert compiled_pass.speedup_vs_halo_default == pytest.approx(1.50)
    assert compiled_pass.speedup_vs_halo_best is None
    assert compiled_pass.refinement_gain_vs_r0 is None

    # Fallback when already_compiled_in_base=True and compile_ms is None -> speedup_vs_halo_default = speedup_vs_compile
    compiled_no_ms = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v4_run",
            dataset_split="prod_rl_train",
            target_id="prod_compiled_noms",
            arm="arm_a_frontier_alone",
            passed_parity=True,
            speedup_vs_compile=1.42,
            cand_ms=0.50,
            compile_ms=None,
            eager_ms=None,
            already_compiled_in_base=True,
        )
    )
    assert compiled_no_ms.halo_default_ms is None
    assert compiled_no_ms.speedup_vs_halo_default == pytest.approx(1.42)
    assert compiled_no_ms.speedup_vs_eager is None

    # 4. Failing / abstained records set 0.0 ONLY when baseline ms is known (or already_compiled_in_base=True)
    fail_partial = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v4_run",
            dataset_split="prod_rl_train",
            target_id="prod_fail_op",
            arm="arm_b_frontier_plus_kernelforge_ft",
            passed_parity=False,
            eager_ms=2.00,
            halo_best_ms=None,
            already_compiled_in_base=False,
            failure_boundary="failed_tier=1 parity_fail",
        ),
        r0_speedup=1.10,
    )
    assert fail_partial.speedup_vs_eager == 0.0
    assert fail_partial.speedup_vs_halo_default == 0.0
    assert fail_partial.speedup_vs_halo_best is None
    assert fail_partial.refinement_gain_vs_r0 is None

    fail_compiled_only = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v4_run",
            dataset_split="prod_rl_train",
            target_id="prod_fail_compiled",
            arm="arm_b_frontier_plus_kernelforge_ft",
            passed_parity=False,
            eager_ms=None,
            compile_ms=None,
            already_compiled_in_base=True,
            failure_boundary="failed_tier=1 parity_fail",
        )
    )
    assert fail_compiled_only.speedup_vs_eager is None
    assert fail_compiled_only.speedup_vs_halo_default == 0.0
    assert fail_compiled_only.speedup_vs_halo_best is None

    # 5. Slow vs compile (0.85x) yet fast vs eager (3.0x) MUST still fail strict speedup_vs_compile >= 1.0 SFT gate!
    slow_compile_fast_eager = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="v4_run",
            dataset_split="prod_rl_train",
            target_id="prod_slow_vs_compile",
            arm="arm_a_frontier_alone",
            user_prompt="Optimize prod_slow_vs_compile",
            raw_completion=f"```python\n{_CLEAN_AUTOTUNED_KERNEL}\n```",
            candidate_code=_CLEAN_AUTOTUNED_KERNEL,
            reference_code=_SIMPLE_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=0.85,
            cand_ms=1.00,
            compile_ms=0.85,
            eager_ms=3.00,
            already_compiled_in_base=False,
        )
    )
    assert slow_compile_fast_eager.speedup_vs_eager == pytest.approx(3.0)
    assert slow_compile_fast_eager.speedup_vs_halo_default == pytest.approx(3.0)
    assert "sft_gold" not in slow_compile_fast_eager.training_eligibility

    # 6. Store round-trip + export_rl_datasets passive telemetry metadata + schema_version v2
    store = OptimizationTrajectoryStore(tmp_path / "v4_trajectories.jsonl")
    for rec in (uncompiled_pass, compiled_pass, slow_compile_fast_eager):
        store.append(rec)
    reloaded = store.load_all()
    by_tid = {r.target_id: r for r in reloaded}
    assert by_tid["prod_uncompiled_op"].eager_ms == pytest.approx(2.00)
    assert by_tid["prod_uncompiled_op"].halo_default_ms == pytest.approx(2.00)
    assert by_tid["prod_uncompiled_op"].halo_best_ms == pytest.approx(0.50)
    assert by_tid["prod_uncompiled_op"].speedup_vs_eager == pytest.approx(5.0)
    assert by_tid["prod_uncompiled_op"].speedup_vs_halo_default == pytest.approx(5.0)
    assert by_tid["prod_uncompiled_op"].speedup_vs_halo_best == pytest.approx(1.25)
    assert by_tid["prod_uncompiled_op"].refinement_gain_vs_r0 == pytest.approx(1.25)
    assert by_tid["prod_compiled_op"].already_compiled_in_base is True
    assert by_tid["prod_compiled_op"].halo_best_ms is None

    export_dir = tmp_path / "v4_exports"
    card = export_rl_datasets(reloaded, export_dir)
    assert card["schema_version"] == "kernelforge.trajectory_dataset_card.v2"

    sft_rows = [json.loads(line) for line in (export_dir / "sft_gold.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    sft_by_tid = {r["target_id"]: r for r in sft_rows}
    assert "prod_slow_vs_compile" not in sft_by_tid
    assert sft_by_tid["prod_uncompiled_op"]["speedup_vs_eager"] == pytest.approx(5.0)
    assert sft_by_tid["prod_uncompiled_op"]["speedup_vs_halo_default"] == pytest.approx(5.0)
    assert sft_by_tid["prod_uncompiled_op"]["speedup_vs_halo_best"] == pytest.approx(1.25)
    assert sft_by_tid["prod_uncompiled_op"]["refinement_gain_vs_r0"] == pytest.approx(1.25)
    assert sft_by_tid["prod_uncompiled_op"]["eager_ms"] == pytest.approx(2.00)
    assert sft_by_tid["prod_uncompiled_op"]["halo_default_ms"] == pytest.approx(2.00)
    assert sft_by_tid["prod_uncompiled_op"]["halo_best_ms"] == pytest.approx(0.50)
    # None fields are omitted from passive metadata
    assert "halo_best_ms" not in sft_by_tid["prod_compiled_op"]
    assert "refinement_gain_vs_r0" not in sft_by_tid["prod_compiled_op"]

    distill_rows = [
        json.loads(line)
        for line in (export_dir / "frontier_distill_sft.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(distill_rows) == 1
    assert distill_rows[0]["target_id"] == "prod_uncompiled_op"
    assert distill_rows[0]["speedup_vs_halo_best"] == pytest.approx(1.25)
    assert distill_rows[0]["refinement_gain_vs_r0"] == pytest.approx(1.25)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
