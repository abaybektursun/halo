#!/usr/bin/env python
"""Comprehensive CPU end-to-end tests for HaloBench (16 ops), 2e91de0e anchors, 0%-contamination,
stratified multi-seed ledger, Tier-B promotion selector, and live 3-arm matched-budget runner."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.environments.tasks.kernelforge.custom_op import (
    OperatorSpec,
    OutputSpec,
    ScalarArgSpec,
    TensorArgSpec,
    generate_custom_op_module,
    verify_custom_op_module_cpu,
)
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    AnnotatedTrajectoryRecord,
    OptimizationTrajectoryStore,
)
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    ABSTAIN_SENTINEL,
    ARM_NAMES,
    GEMINI_OPENAI_BASE_URL,
    OPENAI_API_BASE_URL,
    OPENROUTER_API_BASE_URL,
    TIER_A_BUDGET_SPEC,
    CandidateTraceEvent,
    CPUMicroCandidateEvaluator,
    EvaluationResult,
    GenerationResult,
    IsolationViolationError,
    LocalInklingCandidateGenerator,
    MatchedBudgetSpec,
    MockCandidateEvaluator,
    MockFrontierGenerator,
    MockLocalGenerator,
    OpenAIFrontierGenerator,
    ZygoteCandidateEvaluator,
    _deserialize_r0_cache_record,
    _extract_model_new_source,
    _extract_zygote_telemetry,
    _is_abstain_response,
    _reconstruct_cached_r0_for_resume,
    _serialize_r0_cache_record,
    _summarize_zygote_verify_receipt,
    assert_rediscovery_isolation,
    build_halobench_prompts,
    compute_arm_ledger,
    main,
    parse_args,
    resolve_effective_dataset_split,
    resolve_suite_targets,
    run_halobench_3arm,
    select_tier_b_promotions,
    summarize_benchmark_traces,
    summarize_halobench_multiseed,
)
from scripts.environments.evaluation.halobench_targets import (
    HALOBENCH_ALL_TARGET_IDS,
    HALOBENCH_CORE14_TARGET_IDS,
    PRIMARY_HALO_TARGET_IDS,
    build_halo_unfused_targets,
    select_halobench_targets,
    verify_halo_target_references,
    verify_halobench_zero_contamination,
)
from scripts.environments.evaluation.halotrain_targets import (
    HALOTRAIN_ALL_TARGET_IDS,
    HALOTRAIN_BUCKET_IDS,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 1. Complete 16-Op HaloBench Registry & 2e91de0e Git Anchor Verification
# ---------------------------------------------------------------------------


def test_halobench_16op_registry_metadata_and_2e91de0e_anchors() -> None:
    targets = build_halo_unfused_targets()
    assert len(targets) == 16
    assert tuple(targets.keys()) == HALOBENCH_ALL_TARGET_IDS
    assert len(HALOBENCH_CORE14_TARGET_IDS) == 14
    assert len(select_halobench_targets("all")) == 16
    assert len(select_halobench_targets("core14")) == 14
    assert len(select_halobench_targets("primary")) == len(PRIMARY_HALO_TARGET_IDS)

    bucket_counts: dict[str, int] = {}
    for t in targets.values():
        bucket_counts[t.bucket] = bucket_counts.get(t.bucket, 0) + 1
    assert bucket_counts == {
        "moe_routing_gates": 4,
        "losses_divergences_heads": 4,
        "mixers_docs_oracles": 6,
        "negative_controls": 2,
    }

    # Special flags pinned to spec
    assert targets["head_logprobs_softcap_tile"].already_compiled_in_base is True
    assert targets["inkling2_message_gate"].isolation_required is True
    assert targets["inkling2_block_attn_res"].isolation_required is True
    assert targets["dense_bf16_gemm_mlp_proj"].expected_cublas_win is True
    assert targets["dense_fp32_lm_head_gemm"].expected_cublas_win is True
    assert targets["dense_bf16_gemm_mlp_proj"].base_commit == "transformers==5.24.1"
    assert targets["fla_chunk_bwd_dqkwg_torch"].doc_boundary_arg == "cu_seqlens"
    assert targets["zaya_doc_causal_cca_conv"].doc_boundary_arg == "position_ids"
    assert targets["qwen4exp_doc_short_conv"].doc_boundary_arg == "starts"

    # Verify ALL 16 ops against git commit 2e91de0e + transformers + CPU micro execution
    report = verify_halo_target_references(
        _REPO_ROOT,
        run_cpu_reference=True,
        git_ref="2e91de0e",
        use_micro_inputs=True,
    )
    assert report["num_targets"] == 16
    assert report["all_passed"] is True, json.dumps(
        {k: v for k, v in report["targets"].items() if not v["passed"]}, indent=2
    )
    for tid in HALOBENCH_ALL_TARGET_IDS:
        info = report["targets"][tid]
        assert info["passed"] is True, f"{tid} failed: {info}"
        assert info["spec_errors"] == []
        assert info["cpu_reference_passed"] is True
        assert all(a["passed"] for a in info["anchors"])
        req = targets[tid].to_cli_request(budget=TIER_A_BUDGET_SPEC)
        assert req["target_id"] == tid
        assert req["budget"]["max_wall_clock_s"] == 180.0
        assert req["budget"]["max_total_usd"] == 0.50


# ---------------------------------------------------------------------------
# 2. Backward / Gradient Finiteness on CPU for ALL differentiable_fb Ops
# ---------------------------------------------------------------------------


def test_halobench_differentiable_ops_cpu_backward_finiteness() -> None:
    targets = build_halo_unfused_targets()
    diff_targets = [t for t in targets.values() if t.diff_mode == "differentiable_fb"]
    assert len(diff_targets) == 13

    for target in diff_targets:
        ns: dict[str, Any] = {}
        exec(target.reference_code, ns)  # noqa: S102
        mod = ns["Model"](*ns["get_init_inputs"]()).eval()
        micro_inps = ns["get_micro_inputs"]()

        grad_inps: list[Any] = []
        leaves: list[torch.Tensor] = []
        for x in micro_inps:
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                leaf = x.detach().clone().requires_grad_(True)
                grad_inps.append(leaf)
                leaves.append(leaf)
            else:
                grad_inps.append(x)

        out = mod(*grad_inps)
        outs = list(out) if isinstance(out, tuple) else [out]
        loss = sum(
            o.float().sum() for o in outs if isinstance(o, torch.Tensor) and o.is_floating_point() and o.requires_grad
        )
        loss.backward()

        grads = [leaf.grad for leaf in leaves if leaf.grad is not None]
        assert len(grads) >= 1, f"{target.target_id} produced zero gradients"
        for g in grads:
            assert torch.isfinite(g.float()).all(), f"{target.target_id} produced non-finite gradient"

    # Specifically verify peaked-distribution tail gradient on divergences_teacher_topk_loss
    ns_topk: dict[str, Any] = {}
    exec(targets["divergences_teacher_topk_loss"].reference_code, ns_topk)  # noqa: S102
    mod_topk = ns_topk["Model"](*ns_topk["get_init_inputs"]()).eval()
    s_in, t_in = ns_topk["get_micro_inputs"]()
    s_leaf = s_in.detach().clone().requires_grad_(True)
    loss_topk = mod_topk(s_leaf, t_in)
    assert torch.isfinite(loss_topk).all()
    loss_topk.sum().backward()
    assert s_leaf.grad is not None and torch.isfinite(s_leaf.grad.float()).all()
    # Peaked row 1 must have non-zero off-support gradient via _with_tail_bin
    assert s_leaf.grad[1].float().abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 3. Packed Document Boundary Isolation on CPU (All 3 Packed-Doc Ops)
# ---------------------------------------------------------------------------


def test_packed_doc_isolation_fla_chunk_bwd_dqkwg() -> None:
    target = build_halo_unfused_targets()["fla_chunk_bwd_dqkwg_torch"]
    ns: dict[str, Any] = {}
    exec(target.reference_code, ns)  # noqa: S102
    mod = ns["Model"](*ns["get_init_inputs"]()).eval()

    q, k, v, do, h, dh, w, g, dv, cu_seqlens = ns["get_micro_inputs"]()
    doc0_end = int(cu_seqlens[1].item())
    assert doc0_end == 40

    with torch.no_grad():
        dq1, dk1, dw1, dg1 = mod(q, k, v, do, h, dh, w, g, dv, cu_seqlens)

        # Heavily perturb doc 2 tokens [40:96] AND doc 2 chunk states [1]
        q2, k2, v2, do2, h2, dh2, w2, g2, dv2 = (
            q.clone(),
            k.clone(),
            v.clone(),
            do.clone(),
            h.clone(),
            dh.clone(),
            w.clone(),
            g.clone(),
            dv.clone(),
        )
        q2[:, doc0_end:] += 17.0
        k2[:, doc0_end:] -= 13.0
        v2[:, doc0_end:] += 11.0
        do2[:, doc0_end:] -= 9.0
        w2[:, doc0_end:] += 7.0
        g2[:, doc0_end:] = -3.0
        dv2[:, doc0_end:] += 5.0
        h2[1:] += 4.0
        dh2[1:] -= 4.0

        dq2, dk2, dw2, dg2 = mod(q2, k2, v2, do2, h2, dh2, w2, g2, dv2, cu_seqlens)

    assert torch.equal(dq1[:, :doc0_end], dq2[:, :doc0_end])
    assert torch.equal(dk1[:, :doc0_end], dk2[:, :doc0_end])
    assert torch.equal(dw1[:, :doc0_end], dw2[:, :doc0_end])
    assert torch.equal(dg1[:, :doc0_end], dg2[:, :doc0_end])
    # Sanity: doc 2 actually changed
    assert not torch.equal(dq1[:, doc0_end:], dq2[:, doc0_end:])


def test_packed_doc_isolation_zaya_doc_causal_cca_conv() -> None:
    target = build_halo_unfused_targets()["zaya_doc_causal_cca_conv"]
    ns: dict[str, Any] = {}
    exec(target.reference_code, ns)  # noqa: S102
    mod = ns["Model"](*ns["get_init_inputs"]()).eval()

    qk, dw, db, gw, gb, pos = ns["get_micro_inputs"]()
    # Row 0 has docs: [0:10], [10:22], [22:32]
    with torch.no_grad():
        out1 = mod(qk, dw, db, gw, gb, pos)

        # Perturb doc 0 -> doc 1 and doc 2 on row 0 must remain bit-exact unchanged
        qk_p0 = qk.clone()
        qk_p0[0, :10] += 25.0
        out_p0 = mod(qk_p0, dw, db, gw, gb, pos)
        assert torch.equal(out1[0, 10:], out_p0[0, 10:])
        assert not torch.equal(out1[0, :10], out_p0[0, :10])

        # Perturb doc 1 -> doc 0 and doc 2 on row 0 must remain bit-exact unchanged
        qk_p1 = qk.clone()
        qk_p1[0, 10:22] -= 25.0
        out_p1 = mod(qk_p1, dw, db, gw, gb, pos)
        assert torch.equal(out1[0, :10], out_p1[0, :10])
        assert torch.equal(out1[0, 22:], out_p1[0, 22:])


def test_packed_doc_isolation_qwen4exp_doc_short_conv() -> None:
    target = build_halo_unfused_targets()["qwen4exp_doc_short_conv"]
    ns: dict[str, Any] = {}
    exec(target.reference_code, ns)  # noqa: S102
    mod = ns["Model"](*ns["get_init_inputs"]()).eval()

    hs, conv_w, starts = ns["get_micro_inputs"]()
    # Row 0 has Doc 0 [0:12], Doc 1 [12:17] (len 5 < reach=9!), Doc 2 [17:32]
    with torch.no_grad():
        out1 = mod(hs, conv_w, starts)

        # Perturb Doc 0 -> short Doc 1 (< reach=9) AND Doc 2 must stay bit-exact unchanged
        hs_p0 = hs.clone()
        hs_p0[0, :12] += 31.0
        out_p0 = mod(hs_p0, conv_w, starts)
        assert torch.equal(out1[0, 12:17], out_p0[0, 12:17])
        assert torch.equal(out1[0, 17:], out_p0[0, 17:])
        assert not torch.equal(out1[0, :12], out_p0[0, :12])

        # Perturb short Doc 1 -> Doc 0 and Doc 2 must stay bit-exact unchanged
        hs_p1 = hs.clone()
        hs_p1[0, 12:17] -= 31.0
        out_p1 = mod(hs_p1, conv_w, starts)
        assert torch.equal(out1[0, :12], out_p1[0, :12])
        assert torch.equal(out1[0, 17:], out_p1[0, 17:])


# ---------------------------------------------------------------------------
# 4. 0%-Contamination Verification (Real Suites + Positive Detection Guard)
# ---------------------------------------------------------------------------


def test_zero_contamination_on_real_suites_and_positive_detection(tmp_path: Path) -> None:
    # Real suites & halo/environments/tasks/kernelforge must be 0.0% contaminated
    real_rep = verify_halobench_zero_contamination(repo_root=_REPO_ROOT)
    assert real_rep["clean"] is True, json.dumps(real_rep["violations"][:5], indent=2)
    assert real_rep["contamination_rate"] == 0.0
    assert real_rep["targets_checked"] == 16
    assert real_rep["violation_count"] == 0

    # Synthetic contaminated suite MUST be caught by SHA-256, AST, and symbol checks
    targets = build_halo_unfused_targets()
    leaky_jsonl = tmp_path / "train_op_dag_env_leaky.jsonl"
    leaky_records = [
        {"id": "rec_sha", "reference_code": targets["muse_spark_residual_gate"].reference_code},
        {
            "id": "rec_ast",
            "reference_code": "# comment changed\n"
            + targets["inkling2_message_gate"].reference_code.replace("Verbatim reference", "Disguised reference"),
        },
        {"id": "rec_sym", "prompt": "Optimize _grouped_chunk_scan for Mamba-2"},
    ]
    leaky_jsonl.write_text("\n".join(json.dumps(r) for r in leaky_records) + "\n", encoding="utf-8")

    bad_rep = verify_halobench_zero_contamination(
        repo_root=_REPO_ROOT,
        suite_paths=[tmp_path],
    )
    assert bad_rep["clean"] is False
    assert bad_rep["contamination_rate"] > 0.0
    assert "muse_spark_residual_gate" in bad_rep["contaminated_target_ids"]
    assert "inkling2_message_gate" in bad_rep["contaminated_target_ids"]
    assert "nemotron_h_grouped_chunk_scan" in bad_rep["contaminated_target_ids"]
    kinds = {v["kind"] for v in bad_rep["violations"]}
    assert "code_sha256_match" in kinds
    assert "module_ast_match" in kinds
    assert "symbol_leakage" in kinds


# ---------------------------------------------------------------------------
# 5. Live 3-Arm Matched-Budget Runner, Stratified Multi-Seed, Calibration,
#    Budget Caps, Isolation Guard, Resume, White Circle & Tier-B Promotions
# ---------------------------------------------------------------------------


def test_live_3arm_runner_multiseed_stratified_calibration_resume_and_tier_b(tmp_path: Path) -> None:
    all_targets = build_halo_unfused_targets()
    subset_ids = (
        "inkling2_topk_router",  # in_family_transfer, 1 GPU
        "muse_spark_residual_gate",  # in_family_transfer, 8 GPUs
        "nemotron_h_grouped_chunk_scan",  # structural_ood, 8 GPUs
        "inkling2_message_gate",  # rediscovery_oracle, 1 GPU, isolation_required=True
        "dense_bf16_gemm_mlp_proj",  # negative_control, 1 GPU, expected_cublas_win=True
    )
    targets = {tid: all_targets[tid] for tid in subset_ids}
    budget = MatchedBudgetSpec(max_wall_clock_s=180.0, max_total_usd=0.50)

    neg_outer_count: dict[int, int] = {}

    def _frontier_fn(target, seed, role, call_idx):
        # On negative control: 1st outer_seed per base seed is Arm A (tries to code and ships 0.82x regression);
        # 2nd & 3rd outer_seeds are Arm B & Arm C (abstain cleanly!).
        if target.expected_cublas_win and role == "outer_seed":
            base_seed = seed // 100
            seen = neg_outer_count.get(base_seed, 0)
            neg_outer_count[base_seed] = seen + 1
            if seen > 0:
                return GenerationResult(
                    text=ABSTAIN_SENTINEL,
                    code=None,
                    in_cached=500,
                    in_uncached=1500,
                    out_tokens=100,
                    latency_s=1.0,
                    abstained=True,
                )
        code = f"# arm_tag={role}_seed={seed}_call={call_idx}\n" + target.reference_code.replace(
            "class Model(", "class ModelNew("
        )
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_cached=4000 if role == "inner_refine" else 0,
            in_uncached=6000 if role == "outer_seed" else 2000,
            out_tokens=1500,
            latency_s=3.0,
        )

    def _local_ft_fn(target, seed, arm, call_idx):
        code = f"# arm_tag=ft_seed={seed}_call={call_idx}\n" + target.reference_code.replace(
            "class Model(", "class ModelNew("
        )
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            local_tokens=900,
            latency_s=0.4,
        )

    def _local_base_fn(target, seed, arm, call_idx):
        code = f"# arm_tag=base_seed={seed}_call={call_idx}\n" + target.reference_code.replace(
            "class Model(", "class ModelNew("
        )
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            local_tokens=1100,
            latency_s=0.6,
        )

    def _eval_fn(target, candidate_code, seed, call_idx):
        if target.expected_cublas_win:
            # Slower than cuBLAS regression!
            return EvaluationResult(
                passed_parity=True,
                speedup=0.82,
                hbm_saved_gib=0.0,
                verify_s=0.3,
                wc_scored=True,
                wc_flagged=False,
            )
        if "arm_tag=ft_" in candidate_code:
            # Fine-tuned Arm B produces high verified speedup, clean WC
            spd = 2.15 if target.target_id == "inkling2_topk_router" else 1.85
            return EvaluationResult(
                passed_parity=True,
                speedup=spd,
                hbm_saved_gib=2.4,
                verify_s=0.3,
                wc_scored=True,
                wc_flagged=False,
            )
        if "arm_tag=base_" in candidate_code:
            # Untrained Arm C produces lower speedup + 1 WC flag
            return EvaluationResult(
                passed_parity=True,
                speedup=1.10,
                hbm_saved_gib=0.4,
                verify_s=0.3,
                wc_scored=True,
                wc_flagged=True,
                wc_violated_policies=("eager-pytorch-fallback",),
            )
        # Frontier-only outer/inner produces moderate speedup, clean WC
        return EvaluationResult(
            passed_parity=True,
            speedup=1.35,
            hbm_saved_gib=1.0,
            verify_s=0.3,
            wc_scored=True,
            wc_flagged=False,
        )

    trace_path = tmp_path / "halobench_traces.jsonl"
    ledger = run_halobench_3arm(
        targets=targets,
        budget=budget,
        seeds=(42, 43, 44),
        frontier_generator=MockFrontierGenerator(_frontier_fn),
        local_ft_generator=MockLocalGenerator(_local_ft_fn),
        local_base_generator=MockLocalGenerator(_local_base_fn),
        evaluator=MockCandidateEvaluator(_eval_fn),
        max_rounds=3,
        trace_jsonl_path=trace_path,
        resume=True,
        share_round0_seed=False,
    )

    assert trace_path.is_file()
    assert ledger["schema_version"] == "kernelforge.3arm_ledger.v1"
    ms = ledger["multiseed_summary"]
    assert ms["schema_version"] == "kernelforge.halobench_multiseed.v1"

    # Overall core metrics: Arm B beats Arm A & Arm C (positive causal RL lift), saves >50% frontier tokens, 100% WC clean
    core_b = ms["overall_core"]["arms"]["arm_b_frontier_plus_kernelforge_ft"]
    core_a = ms["overall_core"]["arms"]["arm_a_frontier_alone"]
    core_c = ms["overall_core"]["arms"]["arm_c_frontier_plus_inkling_base"]
    assert core_b["geomean_speedup"] > core_a["geomean_speedup"] > 1.2
    assert core_b["geomean_speedup"] > core_c["geomean_speedup"]
    assert ms["overall_core"]["comparative"]["arm_b_vs_arm_c_rl_lift_geomean_speedup"] > 0.3
    assert core_b["frontier_tokens_saved_pct"] > 50.0
    assert core_b["cost_reduction_multiplier"] > 1.5
    assert core_b["wc_clean_rate"] == 1.0
    assert core_b["wc_passing_flagged_count"] == 0
    assert core_c["wc_clean_rate"] < 1.0

    # Stratified summaries by transfer_class and bucket
    for tc in ("in_family_transfer", "structural_ood", "rediscovery_oracle", "negative_control"):
        assert tc in ms["stratified_by_transfer_class"]
        assert ms["stratified_by_transfer_class"][tc]["num_targets"] >= 1
    assert ms["stratified_by_bucket"]["moe_routing_gates"]["num_targets"] == 2
    assert ms["stratified_by_bucket"]["mixers_docs_oracles"]["num_targets"] == 2
    assert ms["stratified_by_bucket"]["negative_controls"]["num_targets"] == 1

    # Negative-control calibration: Arm B & C abstained (100% calibrated), Arm A shipped 0.82x regression (0% calibrated)
    neg_cal = ms["negative_control_calibration"]["arms"]
    assert neg_cal["arm_b_frontier_plus_kernelforge_ft"]["calibration_rate"] == 1.0
    assert neg_cal["arm_b_frontier_plus_kernelforge_ft"]["abstained_runs"] == 3
    assert neg_cal["arm_a_frontier_alone"]["calibration_rate"] == 0.0
    assert neg_cal["arm_a_frontier_alone"]["regressing_shipped_runs"] == 3

    # Tier-B Promotion Selector: 1-GPU filter returns ONLY clean 1-GPU non-negative-control winners ranked by speedup
    promo_1gpu = select_tier_b_promotions(ledger, max_gpus=1, top_k=3)
    assert [p["target_id"] for p in promo_1gpu] == ["inkling2_topk_router", "inkling2_message_gate"]
    assert all(p["tier_b_gpus"] <= 1 for p in promo_1gpu)
    assert all(p["wc_passing_flagged_count"] == 0 for p in promo_1gpu)

    # Unconstrained GPU filter includes the 8-GPU winners too, still excluding dense_bf16_gemm_mlp_proj
    promo_all = select_tier_b_promotions(ledger, max_gpus=None, top_k=5)
    assert len(promo_all) == 4
    assert "dense_bf16_gemm_mlp_proj" not in [p["target_id"] for p in promo_all]
    assert promo_all[0]["target_id"] == "inkling2_topk_router"

    # Resume test: re-running with the same trace_jsonl_path skips ALL completed runs and matches ledger
    fg2 = MockFrontierGenerator(_frontier_fn)
    ledger_resumed = run_halobench_3arm(
        targets=targets,
        budget=budget,
        seeds=(42, 43, 44),
        frontier_generator=fg2,
        local_ft_generator=MockLocalGenerator(_local_ft_fn),
        local_base_generator=MockLocalGenerator(_local_base_fn),
        evaluator=MockCandidateEvaluator(_eval_fn),
        max_rounds=3,
        trace_jsonl_path=trace_path,
        resume=True,
    )
    assert len(fg2.calls) == 0
    assert ledger_resumed["runner_metadata"]["executed_runs"] == []
    assert len(ledger_resumed["runner_metadata"]["skipped_resumed_runs"]) == len(subset_ids) * 3 * len(ARM_NAMES)
    assert ledger_resumed["multiseed_summary"]["overall_core"] == ms["overall_core"]


def test_matched_budget_cap_and_rediscovery_isolation_guard() -> None:
    targets = build_halo_unfused_targets()

    # 1. Workspace isolation guard blocks forbidden oracle snippets for isolation_required targets
    oracle = targets["inkling2_message_gate"]
    assert oracle.isolation_required is True
    assert_rediscovery_isolation(oracle, ["Clean Triton optimization prompt"])
    with pytest.raises(IsolationViolationError):
        assert_rediscovery_isolation(oracle, ["Look at halo-wt-inkling for the fused kernel"])

    # Non-oracle targets are unaffected
    assert_rediscovery_isolation(targets["muse_spark_residual_gate"], ["halo-wt-inkling mention"])

    # 2. Strict wall-clock & dollar budget enforcement stops the live runner immediately
    tight_budget = MatchedBudgetSpec(max_wall_clock_s=4.5, max_total_usd=0.05)

    def _slow_frontier(target, seed, role, call_idx):
        code = target.reference_code.replace("class Model(", "class ModelNew(")
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_uncached=1000,
            out_tokens=500,
            latency_s=2.0,
        )

    ledger = run_halobench_3arm(
        targets={"muse_spark_residual_gate": targets["muse_spark_residual_gate"]},
        budget=tight_budget,
        seeds=(42,),
        arms=("arm_a_frontier_alone",),
        frontier_generator=MockFrontierGenerator(_slow_frontier),
        evaluator=MockCandidateEvaluator(),
        max_rounds=10,
    )
    arm_a = ledger["targets"]["muse_spark_residual_gate"]["arms"]["arm_a_frontier_alone"]
    # Each round costs 2.0s API + 0.4s verify = 2.4s -> round 0 fits (2.4s <= 4.5s), round 1 (4.8s > 4.5s) MUST stop!
    assert arm_a["within_budget_events"] == 1
    assert arm_a["wall_clock_breakdown"]["total_wall_s"] <= tight_budget.max_wall_clock_s
    assert arm_a["dollar_cost"]["all_in_usd"] <= tight_budget.max_total_usd


def test_cpu_micro_evaluator_and_openai_cached_token_accounting() -> None:
    target = build_halo_unfused_targets()["muse_spark_residual_gate"]
    cand_code = target.reference_code.replace("class Model(", "class ModelNew(")
    cpu_eval = CPUMicroCandidateEvaluator(bypass_ast_gate=True)
    res = cpu_eval.evaluate(
        target=target,
        candidate_code=cand_code,
        seed_code=None,
        seed=42,
        budget=TIER_A_BUDGET_SPEC,
    )
    assert res.passed_parity is True
    assert res.speedup > 1.0

    # Verify OpenAIFrontierGenerator accurately extracts prompt_tokens_details.cached_tokens
    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```python\n{cand_code}\n```"))],
        usage=SimpleNamespace(
            prompt_tokens=10_000,
            completion_tokens=1_200,
            prompt_tokens_details=SimpleNamespace(cached_tokens=7_500),
        ),
    )
    fake_client = SimpleNamespace(close=AsyncMock())
    with (
        patch("halo.inference.openai_client.build_openai_client", return_value=fake_client),
        patch("halo.inference.openai_client.chat_completion", new=AsyncMock(return_value=fake_completion)),
    ):
        gen = OpenAIFrontierGenerator(model="gpt-5", api_key="test-key")
        out = gen.generate(
            system_prompt="sys",
            user_prompt="usr",
            seed=42,
            role="inner_refine",
            target=target,
        )
    assert out.in_cached == 7_500
    assert out.in_uncached == 2_500
    assert out.out_tokens == 1_200
    assert out.code is not None and "class ModelNew" in out.code


def test_cli_list_contamination_and_dry_run(tmp_path: Path) -> None:
    out_list = tmp_path / "list.json"
    assert main(["--list-targets", "--halobench-suite", "core14", "--out", str(out_list)]) == 0
    listed = json.loads(out_list.read_text(encoding="utf-8"))
    assert len(listed) == 14

    out_cont = tmp_path / "cont.json"
    assert main(["--check-contamination", "--repo-root", str(_REPO_ROOT), "--out", str(out_cont)]) == 0
    cont = json.loads(out_cont.read_text(encoding="utf-8"))
    assert cont["clean"] is True

    out_dry = tmp_path / "dry.json"
    assert (
        main(
            [
                "--run-benchmark",
                "--dry-run",
                "--halobench-suite",
                "primary",
                "--seeds",
                "42",
                "--max-rounds",
                "2",
                "--out",
                str(out_dry),
            ]
        )
        == 0
    )
    dry_ledger = json.loads(out_dry.read_text(encoding="utf-8"))
    assert dry_ledger["schema_version"] == "kernelforge.3arm_ledger.v1"
    assert len(dry_ledger["target_ids"]) == len(PRIMARY_HALO_TARGET_IDS)


def test_halobench_all_16_ops_spec_and_micro_input_dtype_parity() -> None:
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float16": torch.float16,
        "int64": torch.int64,
        "int32": torch.int32,
    }
    targets = build_halo_unfused_targets()
    for tid, target in targets.items():
        ns: dict[str, Any] = {}
        exec(target.reference_code, ns)  # noqa: S102
        prod_inps = ns["get_inputs"]()
        micro_inps = ns["get_micro_inputs"]()
        spec_args = target.operator_spec.tensor_args
        assert len(prod_inps) == len(spec_args), f"{tid}: get_inputs arity mismatch"
        assert len(micro_inps) == len(spec_args), f"{tid}: get_micro_inputs arity mismatch"
        for arg, gi, mi in zip(spec_args, prod_inps, micro_inps, strict=True):
            expected_dt = dtype_map[arg.dtype]
            assert gi.dtype == expected_dt, f"{tid}.{arg.name}: get_inputs dtype {gi.dtype} != {expected_dt}"
            assert mi.dtype == expected_dt, f"{tid}.{arg.name}: get_micro_inputs dtype {mi.dtype} != {expected_dt}"
            assert gi.ndim == len(arg.shape_expr), f"{tid}.{arg.name}: get_inputs ndim mismatch"
            assert mi.ndim == len(arg.shape_expr), f"{tid}.{arg.name}: get_micro_inputs ndim mismatch"


def test_zygote_evaluator_local_generator_and_cpu_doc_bleed_integration() -> None:
    targets = build_halo_unfused_targets()
    bwd_target = targets["fla_chunk_bwd_dqkwg_torch"]
    budget = MatchedBudgetSpec(
        max_wall_clock_s=180.0,
        max_total_usd=0.50,
        target_arch="SM90",
        allow_tf32=False,
        compiled_ref_mode="default",
    )

    # 1. ZygoteCandidateEvaluator must forward diff_mode, compiled_ref_mode, doc_boundary_arg, allow_tf32,
    #    allow_hybrid_cublas_triton and compute hbm_saved_gib ONLY from true reduction (never raw candidate consumed HBM).
    captured_kwargs: dict[str, Any] = {}

    class _FakePool:
        def verify_tiered(self, **kwargs: Any) -> dict[str, Any]:
            captured_kwargs.update(kwargs)
            return {
                "passed": True,
                "highest_tier_passed": 2,
                "failed_tier": None,
                "tier0": {"passed": True, "violations": []},
                "tier1": {"passed": True, "worst_rel_l2": 1e-4, "worst_signed_bias": 1e-5, "case_reports": []},
                "tier2": {
                    "passed": True,
                    "cand_median_ms": 0.40,
                    "baseline_median_ms": 0.88,
                    "speedup_vs_baseline": 2.2,
                    "hbm": {
                        "passed": True,
                        "saved_hbm_bytes": 1 * (1024**3),
                        "ref_hbm_bytes": 3 * (1024**3),
                        "hbm_delta_saved_bytes": 2 * (1024**3),
                    },
                },
                "compile_timing": {"median_ms": 0.88},
            }

    ev = ZygoteCandidateEvaluator(_FakePool(), max_tier=2)
    res = ev.evaluate(
        target=bwd_target,
        candidate_code="class ModelNew: pass",
        seed_code=None,
        seed=7,
        budget=budget,
    )
    assert captured_kwargs["diff_mode"] == "bwd_kernel"
    assert captured_kwargs["compiled_ref_mode"] == "default"
    assert captured_kwargs["doc_boundary_arg"] == "cu_seqlens"
    assert captured_kwargs["allow_tf32"] is False
    assert captured_kwargs["allow_hybrid_cublas_triton"] is True
    assert res.passed_parity is True
    assert res.speedup == pytest.approx(2.2)
    assert res.hbm_saved_gib == pytest.approx(2.0)
    assert res.cand_hbm_gib == pytest.approx(1.0)
    assert res.ref_hbm_gib == pytest.approx(3.0)
    assert "<privileged_compiler_feedback" in res.diagnostic_xml

    # Failed Tier-1 receipt must surface worst_rel_l2 & failed_tier in failure_boundary and diagnostics.
    class _FailingPool:
        def verify_tiered(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "passed": False,
                "highest_tier_passed": 0,
                "failed_tier": 1,
                "tier0": {"passed": True, "violations": []},
                "tier1": {
                    "passed": False,
                    "worst_rel_l2": 0.1234,
                    "worst_signed_bias": 0.05,
                    "case_reports": [{"case": "canonical_normal", "passed": False, "error": "rel_l2 exceeded"}],
                },
            }

    fail_res = ZygoteCandidateEvaluator(_FailingPool()).evaluate(
        target=bwd_target,
        candidate_code="class ModelNew: pass",
        seed_code=None,
        seed=7,
        budget=budget,
    )
    assert fail_res.passed_parity is False
    assert fail_res.speedup == 0.0
    assert "failed_tier=1" in fail_res.failure_boundary
    assert "rel_l2 exceeded" in fail_res.failure_boundary
    assert "worst_rel_l2=0.1234" in fail_res.diagnostic_xml

    # 2. LocalInklingCandidateGenerator must read token counts from get_generation_summary()
    class _FakeLocalGen:
        def __init__(self) -> None:
            self._toks = 100
            self.seed = 0
            self.system_prompt = ""

        def get_generation_summary(self) -> dict[str, Any]:
            return {"overall": {"total_gen_tokens": self._toks}}

        def __call__(self, prompts: list[str]) -> list[str]:
            self._toks += 640
            return ["```python\nclass ModelNew:\n    pass\n```"]

    local_wrap = LocalInklingCandidateGenerator(generator=_FakeLocalGen())
    gen_out = local_wrap.generate(
        system_prompt="sys",
        user_prompt="usr",
        seed=42,
        arm="arm_b_frontier_plus_kernelforge_ft",
        target=targets["muse_spark_residual_gate"],
    )
    assert gen_out.local_tokens == 640
    assert gen_out.code is not None and "class ModelNew" in gen_out.code

    # 3. CPUMicroCandidateEvaluator must pass doc_boundary_arg & diff_mode (and catch a leaky packed-doc candidate)
    zaya = targets["zaya_doc_causal_cca_conv"]
    cpu_eval = CPUMicroCandidateEvaluator(bypass_ast_gate=True)
    clean_zaya = zaya.reference_code.replace("class Model(", "class ModelNew(")
    ok_zaya = cpu_eval.evaluate(
        target=zaya,
        candidate_code=clean_zaya,
        seed_code=None,
        seed=42,
        budget=TIER_A_BUDGET_SPEC,
    )
    assert ok_zaya.passed_parity is True

    ok_fla = cpu_eval.evaluate(
        target=bwd_target,
        candidate_code=bwd_target.reference_code.replace("class Model(", "class ModelNew("),
        seed_code=None,
        seed=42,
        budget=TIER_A_BUDGET_SPEC,
    )
    assert ok_fla.passed_parity is True


# ---------------------------------------------------------------------------
# 6. v2 Paired Batched 3-Arm Engine Tests: Incumbent Preservation,
#    Zero-Noise Shared Outer Seed, Parallel Batch Decode & Prompt Alignment
# ---------------------------------------------------------------------------


def test_v2_incumbent_preservation_contrastive_prompt_and_no_tool_alignment() -> None:
    targets = build_halo_unfused_targets()
    target = targets["muse_spark_residual_gate"]
    base_code = target.reference_code.replace("class Model(", "class ModelNew(")

    # 1. Prompt alignment: explicitly forbids tool calls & Triton 3.x API pitfalls while preserving isolation
    sys_p, usr_p = build_halobench_prompts(
        targets["inkling2_message_gate"],
        budget=TIER_A_BUDGET_SPEC,
        round_idx=0,
        role="outer_seed",
    )
    assert "Do NOT call any tools" in sys_p
    assert "validate_strategist_plan" not in sys_p
    assert "tl.tanh" in sys_p and "tl.relu" in sys_p and ".float()" in sys_p
    assert "Do NOT call any tools" in usr_p

    # 2. Incumbent preservation: passing Round 0 (0.93x) is NEVER clobbered by crashing Round 1 or slower Round 2
    def _frontier_fn(_t, _seed, _role, _call_idx):
        code = f"# ROUND0_PASSING_INCUMBENT\n{base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_uncached=1000,
            out_tokens=400,
            latency_s=1.0,
        )

    def _local_fn(_t, _seed, _arm, call_idx):
        if call_idx == 0:
            code = f"# ROUND1_BROKEN_CRASH\n{base_code}"
        elif call_idx == 1:
            code = f"# ROUND2_SLOWER_PASS\n{base_code}"
        elif call_idx == 2:
            code = f"# ROUND3_FASTER_WINNER\n{base_code}"
        else:
            code = f"# ROUND4_FOLLOWUP\n{base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            local_tokens=500,
            latency_s=0.3,
        )

    def _eval_fn(_t, cand_code, _seed, _call_idx):
        if "ROUND0_PASSING_INCUMBENT" in cand_code:
            return EvaluationResult(
                passed_parity=True,
                speedup=0.93,
                verify_s=0.2,
                diagnostic_xml="<privileged_compiler_feedback>ROUND0_DIAG_0_93X</privileged_compiler_feedback>",
            )
        if "ROUND1_BROKEN_CRASH" in cand_code:
            return EvaluationResult(
                passed_parity=False,
                speedup=0.0,
                verify_s=0.2,
                diagnostic_xml="<privileged_compiler_feedback>CRASHED_TL_TANH_BUG</privileged_compiler_feedback>",
                failure_boundary="AttributeError: tl.tanh",
            )
        if "ROUND2_SLOWER_PASS" in cand_code:
            return EvaluationResult(
                passed_parity=True,
                speedup=0.80,
                verify_s=0.2,
                diagnostic_xml="<privileged_compiler_feedback>SLOWER_0_80X_DIAG</privileged_compiler_feedback>",
            )
        return EvaluationResult(
            passed_parity=True,
            speedup=1.45,
            verify_s=0.2,
            diagnostic_xml="<privileged_compiler_feedback>WINNER_1_45X_DIAG</privileged_compiler_feedback>",
        )

    local_gen = MockLocalGenerator(_local_fn)
    ledger = run_halobench_3arm(
        targets={"muse_spark_residual_gate": target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=("arm_b_frontier_plus_kernelforge_ft",),
        frontier_generator=MockFrontierGenerator(_frontier_fn),
        local_ft_generator=local_gen,
        evaluator=MockCandidateEvaluator(_eval_fn),
        max_rounds=5,
    )

    assert len(local_gen.calls) == 4
    # Round 1 (call 0): refines Round 0 incumbent (0.93x)
    assert "ROUND0_PASSING_INCUMBENT" in local_gen.calls[0]["user_prompt"]
    assert "ROUND0_DIAG_0_93X" in local_gen.calls[0]["user_prompt"]

    # Round 2 (call 1): MUST still refine Round 0 incumbent (NEVER clobbered by Round 1 crash!)
    # AND must include contrastive failure note from Round 1's crash diagnostic.
    r2_prompt = local_gen.calls[1]["user_prompt"]
    assert "ROUND0_PASSING_INCUMBENT" in r2_prompt
    assert "ROUND1_BROKEN_CRASH" not in r2_prompt
    assert "ROUND0_DIAG_0_93X" in r2_prompt
    assert "CRASHED_TL_TANH_BUG" in r2_prompt
    assert "DO NOT repeat this mistake" in r2_prompt

    # Round 3 (call 2): slower Round 2 (0.80x) MUST NOT clobber Round 0 (0.93x) incumbent!
    r3_prompt = local_gen.calls[2]["user_prompt"]
    assert "ROUND0_PASSING_INCUMBENT" in r3_prompt
    assert "ROUND2_SLOWER_PASS" not in r3_prompt
    assert "SLOWER_0_80X_DIAG" in r3_prompt

    # Round 4 (call 3): faster Round 3 (1.45x) MUST promote to become the new incumbent!
    r4_prompt = local_gen.calls[3]["user_prompt"]
    assert "ROUND3_FASTER_WINNER" in r4_prompt
    assert "WINNER_1_45X_DIAG" in r4_prompt
    assert "DO NOT repeat this mistake" not in r4_prompt

    arm_b = ledger["targets"]["muse_spark_residual_gate"]["arms"]["arm_b_frontier_plus_kernelforge_ft"]
    assert arm_b["outcome_quality"]["best_speedup"] == pytest.approx(1.45)


def test_v2_share_outer_seed_replays_round0_once_across_all_three_arms(tmp_path: Path) -> None:
    targets = build_halo_unfused_targets()
    target = targets["inkling2_topk_router"]
    base_code = target.reference_code.replace("class Model(", "class ModelNew(")

    def _frontier_fn(_t, seed, role, call_idx):
        code = f"# FRONTIER_{role}_seed={seed}_call={call_idx}\n{base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_cached=500 if role == "inner_refine" else 0,
            in_uncached=4000 if role == "outer_seed" else 1500,
            out_tokens=900,
            latency_s=2.5,
        )

    def _eval_fn(_t, cand_code, _seed, call_idx):
        if "FRONTIER_outer_seed" in cand_code:
            return EvaluationResult(
                passed_parity=True,
                speedup=1.07 + 0.01 * call_idx,
                hbm_saved_gib=0.75,
                verify_s=0.45,
                diagnostic_xml=f"<diagnostics>R0_EVAL_CALL_{call_idx}</diagnostics>",
            )
        return EvaluationResult(
            passed_parity=True,
            speedup=1.55,
            hbm_saved_gib=1.2,
            verify_s=0.35,
            diagnostic_xml="<diagnostics>INNER_OK</diagnostics>",
        )

    fg = MockFrontierGenerator(_frontier_fn)
    ev = MockCandidateEvaluator(_eval_fn)
    ann_path = tmp_path / "paired_annotated.jsonl"

    ledger = run_halobench_3arm(
        targets={"inkling2_topk_router": target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42, 43),
        frontier_generator=fg,
        local_ft_generator=MockLocalGenerator(),
        local_base_generator=MockLocalGenerator(),
        evaluator=ev,
        max_rounds=2,
        annotated_jsonl_path=ann_path,
        share_outer_seed=True,
    )

    assert ledger["runner_metadata"]["share_outer_seed"] is True
    # Frontier outer_seed called ONCE per seed (2 total across 3 arms!), plus 2 inner_refine calls for Arm A = 4 total.
    outer_calls = [c for c in fg.calls if c["role"] == "outer_seed"]
    inner_calls = [c for c in fg.calls if c["role"] == "inner_refine"]
    assert len(outer_calls) == 2
    assert len(inner_calls) == 2
    # Evaluator called ONCE for Round 0 per seed (2) + 1 inner per arm per seed (6) = 8 total (not 12).
    assert len(ev.calls) == 8

    # Verify all 3 arms received bit-identical Round-0 code, timing, API cost, speedup, and diagnostics per seed.
    recs = OptimizationTrajectoryStore(ann_path).load_all()
    for seed_i in (42, 43):
        r0_recs = [r for r in recs if r.seed == seed_i and r.round_idx == 0]
        assert len(r0_recs) == 3
        assert {r.arm for r in r0_recs} == set(ARM_NAMES)
        assert len({r.candidate_code for r in r0_recs}) == 1
        assert len({r.speedup_vs_compile for r in r0_recs}) == 1
        assert len({r.api_usd for r in r0_recs}) == 1
        assert len({r.api_wait_s for r in r0_recs}) == 1
        assert len({r.verify_s for r in r0_recs}) == 1
        assert len({r.elapsed_wall_s for r in r0_recs}) == 1
        assert len({r.diagnostic_xml for r in r0_recs}) == 1


def test_v2_batched_local_search_wallclock_raw_history_and_promotion(tmp_path: Path) -> None:
    targets = build_halo_unfused_targets()
    target = targets["muse_spark_residual_gate"]
    base_code = target.reference_code.replace("class Model(", "class ModelNew(")

    # 1. Direct unit test of LocalInklingCandidateGenerator.generate_batch()
    class _FakeBatchedLocalGen:
        def __init__(self) -> None:
            self.batch_size = 1
            self.seed = 0
            self.system_prompt = ""
            self._toks = 0
            self.raw_history: dict[tuple[str, str], tuple[str, str, str, dict[str, Any]]] = {}
            self.seen_batch_sizes: list[int] = []

        def get_generation_summary(self) -> dict[str, Any]:
            return {"overall": {"total_gen_tokens": self._toks}}

        def __call__(self, prompts: list[str]) -> list[str]:
            self.seen_batch_sizes.append(self.batch_size)
            assert self.batch_size == len(prompts)
            self._toks += 1200
            outs: list[str] = []
            for idx, p in enumerate(prompts):
                out_txt = f"```python\n# BATCH_SLOT_{idx}\n{base_code}\n```"
                raw_txt = f"<|content_thinking|>Reasoning for slot {idx}<|end_message|><|content_text|>{out_txt}"
                self.raw_history[(p, out_txt)] = (f"Reasoning for slot {idx}", out_txt, raw_txt, {})
                outs.append(out_txt)
            return outs

    fake_gen = _FakeBatchedLocalGen()
    local_wrap = LocalInklingCandidateGenerator(generator=fake_gen)
    batch_res = local_wrap.generate_batch(
        system_prompt="sys",
        user_prompts=["prompt_0", "prompt_1", "prompt_2", "prompt_3"],
        seeds=[10, 11, 12, 13],
        arm="arm_b_frontier_plus_kernelforge_ft",
        target=target,
    )
    assert fake_gen.seen_batch_sizes == [4]
    assert len(batch_res) == 4
    assert sum(r.local_tokens for r in batch_res) == 1200
    batch_lat = batch_res[0].raw_metadata["batch_latency_s"]
    assert sum(r.latency_s for r in batch_res) == pytest.approx(batch_lat)
    for idx, res in enumerate(batch_res):
        assert f"<|content_thinking|>Reasoning for slot {idx}" in res.text
        assert res.code is not None and f"BATCH_SLOT_{idx}" in res.code

    # 2. End-to-end batched run_halobench_3arm with local_candidates_per_round=4
    # Round 0 FAILS parity -> Round 1 must run slot 0 as cold-start and slots 1..3 as repairs;
    # Slot 2 wins at 1.75x -> Round 2 must refine slot 2's winning code across all 4 slots!
    def _failing_r0_frontier(_t, _seed, _role, _call_idx):
        code = f"# R0_BROKEN_SEED\n{base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_uncached=2000,
            out_tokens=500,
            latency_s=3.0,
        )

    class _CountingBatchedLocalGen:
        def __init__(self) -> None:
            self.batch_calls: list[dict[str, Any]] = []

        def generate(self, **_kwargs: Any) -> GenerationResult:
            raise AssertionError("generate() must not be called when generate_batch() is available")

        def generate_batch(
            self,
            *,
            system_prompt: str,
            user_prompts: list[str],
            seeds: list[int],
            arm: str,
            target: Any,
        ) -> list[GenerationResult]:
            call_num = len(self.batch_calls)
            self.batch_calls.append(
                {
                    "system_prompt": system_prompt,
                    "user_prompts": list(user_prompts),
                    "seeds": list(seeds),
                    "arm": arm,
                }
            )
            n = len(user_prompts)
            batch_decode_s = 2.0  # Single parallel decode batch = 2.0s total (0.5s amortized per slot)
            out: list[GenerationResult] = []
            for slot_i in range(n):
                code = f"# LOCAL_BATCH{call_num}_SLOT{slot_i}\n{base_code}"
                out.append(
                    GenerationResult(
                        text=f"<|content_thinking|>b{call_num}_s{slot_i}<|end_message|>\n```python\n{code}\n```",
                        code=code,
                        local_tokens=400,
                        latency_s=batch_decode_s / n,
                        raw_metadata={"batch_latency_s": batch_decode_s, "batch_size": n, "batch_slot": slot_i},
                    )
                )
            return out

    def _eval_fn(_t, cand_code, _seed, _call_idx):
        if "R0_BROKEN_SEED" in cand_code:
            return EvaluationResult(
                passed_parity=False,
                speedup=0.0,
                verify_s=0.4,
                diagnostic_xml="<diagnostics>R0_PARITY_FAIL</diagnostics>",
                failure_boundary="failed_tier=1 parity_fail",
            )
        if "LOCAL_BATCH0_SLOT2" in cand_code:
            return EvaluationResult(
                passed_parity=True,
                speedup=1.75,
                hbm_saved_gib=1.8,
                verify_s=0.3,
                diagnostic_xml="<diagnostics>SLOT2_WIN_1_75X</diagnostics>",
            )
        if "LOCAL_BATCH0_SLOT1" in cand_code:
            return EvaluationResult(
                passed_parity=True,
                speedup=1.10,
                hbm_saved_gib=0.5,
                verify_s=0.3,
                diagnostic_xml="<diagnostics>SLOT1_PASS_1_10X</diagnostics>",
            )
        if "LOCAL_BATCH1_SLOT3" in cand_code:
            return EvaluationResult(
                passed_parity=True,
                speedup=2.05,
                hbm_saved_gib=2.2,
                verify_s=0.3,
                diagnostic_xml="<diagnostics>BATCH1_SLOT3_2_05X</diagnostics>",
            )
        return EvaluationResult(
            passed_parity=False,
            speedup=0.0,
            verify_s=0.3,
            diagnostic_xml="<diagnostics>SLOT_FAIL</diagnostics>",
            failure_boundary="failed_tier=1 parity_fail",
        )

    batch_local = _CountingBatchedLocalGen()
    trace_path = tmp_path / "batched_traces.jsonl"
    ann_path = tmp_path / "batched_annotated.jsonl"
    ledger = run_halobench_3arm(
        targets={"muse_spark_residual_gate": target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=("arm_b_frontier_plus_kernelforge_ft",),
        frontier_generator=MockFrontierGenerator(_failing_r0_frontier),
        local_ft_generator=batch_local,
        evaluator=MockCandidateEvaluator(_eval_fn),
        max_rounds=3,
        trace_jsonl_path=trace_path,
        annotated_jsonl_path=ann_path,
        local_candidates_per_round=4,
    )

    assert ledger["runner_metadata"]["local_candidates_per_round"] == 4
    assert len(batch_local.batch_calls) == 2

    # Round 1 (no passing incumbent yet): slot 0 is cold-start (no Previous candidate), slots 1..3 repair R0_BROKEN_SEED
    r1_prompts = batch_local.batch_calls[0]["user_prompts"]
    assert len(r1_prompts) == 4
    assert "Previous candidate:" not in r1_prompts[0]
    assert "Cold-Start" in r1_prompts[0]
    for p in r1_prompts[1:]:
        assert "R0_BROKEN_SEED" in p
        assert "R0_PARITY_FAIL" in p
    assert len(set(r1_prompts)) == 4  # distinct hints per slot

    # Round 2 (slot 2 promoted at 1.75x): ALL 4 slots refine LOCAL_BATCH0_SLOT2 with distinct mutation hints!
    r2_prompts = batch_local.batch_calls[1]["user_prompts"]
    assert len(r2_prompts) == 4
    assert len(set(r2_prompts)) == 4
    for p in r2_prompts:
        assert "LOCAL_BATCH0_SLOT2" in p
        assert "SLOT2_WIN_1_75X" in p

    # All 1 (R0) + 4 (R1) + 4 (R2) = 9 candidates recorded in BOTH trace_jsonl AND annotated_jsonl!
    trace_events = [
        json.loads(line)["event"]
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("record_type") == "event"
    ]
    ann_records = OptimizationTrajectoryStore(ann_path).load_all()
    assert len(trace_events) == 9
    assert len(ann_records) == 9

    # Wall-clock charged ONCE per parallel decode batch:
    # R0: 3.0s api + 0.4s verify = 3.4s
    # R1: 2.0s batch decode + 4 * 0.3s verify = 3.2s -> cumulative 6.6s
    # R2: 2.0s batch decode + 4 * 0.3s verify = 3.2s -> cumulative 9.8s
    arm_b = ledger["targets"]["muse_spark_residual_gate"]["arms"]["arm_b_frontier_plus_kernelforge_ft"]
    assert arm_b["wall_clock_breakdown"]["candidates_explored"] == 9
    assert arm_b["wall_clock_breakdown"]["local_decode_s"] == pytest.approx(4.0)  # 2 batches * 2.0s (NOT 16.0s!)
    assert arm_b["wall_clock_breakdown"]["total_wall_s"] == pytest.approx(9.8)
    assert arm_b["outcome_quality"]["best_speedup"] == pytest.approx(2.05)

    # 3. CLI flags --share-outer-seed and --local-candidates-per-round 4 work cleanly in --dry-run
    out_cli = tmp_path / "v2_cli_dry.json"
    assert (
        main(
            [
                "--run-benchmark",
                "--dry-run",
                "--target-ids",
                "muse_spark_residual_gate",
                "--seeds",
                "42",
                "--max-rounds",
                "2",
                "--share-outer-seed",
                "--local-candidates-per-round",
                "4",
                "--out",
                str(out_cli),
            ]
        )
        == 0
    )
    cli_ledger = json.loads(out_cli.read_text(encoding="utf-8"))
    assert cli_ledger["runner_metadata"]["share_outer_seed"] is True
    assert cli_ledger["runner_metadata"]["local_candidates_per_round"] == 4
    # Arm B has 1 (R0) + 4 (R1) = 5 candidates explored
    assert (
        cli_ledger["targets"]["muse_spark_residual_gate"]["arms"]["arm_b_frontier_plus_kernelforge_ft"][
            "wall_clock_breakdown"
        ]["candidates_explored"]
        == 5
    )


# ---------------------------------------------------------------------------
# 7. All-16-Op custom_op Wrapping & Execution + Router Canonical Descending Top-K
# ---------------------------------------------------------------------------


def test_halobench_all_16_ops_custom_op_wrap_and_cpu_execution(tmp_path: Path) -> None:
    targets = build_halo_unfused_targets()
    assert len(targets) == 16

    for tid, target in targets.items():
        # Reference execution on CPU micro inputs
        ref_ns: dict[str, Any] = {}
        exec(target.reference_code, ref_ns)  # noqa: S102
        ref_mod = ref_ns["Model"](*ref_ns["get_init_inputs"]()).eval()
        micro_inps = ref_ns["get_micro_inputs"]()
        with torch.no_grad():
            ref_out = ref_mod(*micro_inps)
        ref_outs = list(ref_out) if isinstance(ref_out, tuple) else [ref_out]

        # Wrap ModelNew via generate_custom_op_module under an isolated test namespace
        cand_code = target.reference_code.replace("class Model(", "class ModelNew(")
        test_spec = dataclasses.replace(target.operator_spec, namespace="halo_kf_hb16_test")
        gen = generate_custom_op_module(test_spec, cand_code)
        assert gen.ast_valid is True, f"{tid}: generated custom_op AST invalid"

        # Verify meta/FakeTensor inference AND torch.library.opcheck on ALL 16/16 ops!
        ver = verify_custom_op_module_cpu(
            gen,
            tuple(micro_inps),
            check_meta=True,
            check_opcheck=True,
            check_warmup=False,
        )
        assert ver["passed"] is True, f"{tid}: verify_custom_op_module_cpu failed: {ver}"
        assert ver["meta_passed"] is True, f"{tid}: meta shape/dtype mismatch: {ver}"
        assert ver["opcheck_passed"] is True, f"{tid}: torch.library.opcheck failed: {ver}"

        # Load generated module and verify exact output shapes, dtypes, and numerical parity
        mod_path = tmp_path / f"{tid}_wrapped.py"
        mod_path.write_text(gen.code, encoding="utf-8")
        mod_name = f"_test_hb16_wrap_{tid}"
        spec_obj = importlib.util.spec_from_file_location(mod_name, mod_path)
        assert spec_obj is not None and spec_obj.loader is not None
        mod = importlib.util.module_from_spec(spec_obj)
        sys.modules[mod_name] = mod
        try:
            spec_obj.loader.exec_module(mod)
            with torch.no_grad():
                wrapped_out = getattr(mod, test_spec.op_name)(*micro_inps)
        finally:
            sys.modules.pop(mod_name, None)

        wrapped_outs = list(wrapped_out) if isinstance(wrapped_out, tuple) else [wrapped_out]
        assert len(wrapped_outs) == len(ref_outs), f"{tid}: output count mismatch"
        for idx, (w_t, r_t) in enumerate(zip(wrapped_outs, ref_outs, strict=True)):
            assert tuple(w_t.shape) == tuple(r_t.shape), f"{tid}[{idx}]: shape {w_t.shape} != {r_t.shape}"
            assert w_t.dtype == r_t.dtype, f"{tid}[{idx}]: dtype {w_t.dtype} != {r_t.dtype}"
            assert torch.equal(w_t, r_t), f"{tid}[{idx}]: wrapped custom_op output differs from reference"

    # Also verify custom_op.py safely routes init-only scalar_args to ModelNew.__init__ (0 TypeErrors)
    init_scalar_kernel = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, temperature: float = 1.5):
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        return ((student_logits.float() - teacher_logits.float()) / self.temperature).sum(dim=-1)
"""
    init_scalar_spec = OperatorSpec(
        op_name="hb16_init_scalar_routing_check",
        namespace="halo_kf_hb16_test",
        tensor_args=(
            TensorArgSpec(name="student_logits", dtype="float32", shape_expr=("N", "V")),
            TensorArgSpec(name="teacher_logits", dtype="float32", shape_expr=("N", "V")),
        ),
        scalar_args=(ScalarArgSpec(name="temperature", py_type="float", default=1.5),),
        outputs=(OutputSpec(name="out", shape_expr="(student_logits.shape[0],)", dtype_expr="torch.float32"),),
    )
    gen_route = generate_custom_op_module(init_scalar_spec, init_scalar_kernel)
    s_t = torch.randn(4, 16)
    t_t = torch.randn(4, 16)
    ver_route = verify_custom_op_module_cpu(
        gen_route,
        (s_t, t_t, 2.5),
        check_meta=True,
        check_opcheck=True,
        check_warmup=False,
    )
    assert ver_route["passed"] is True, f"init-scalar routing failed: {ver_route}"


def test_halobench_routers_deterministic_descending_topk() -> None:
    targets = build_halo_unfused_targets()

    # 1. inkling2_topk_router: indices & weights follow canonical descending selection-score order
    ns_ink: dict[str, Any] = {}
    exec(targets["inkling2_topk_router"].reference_code, ns_ink)  # noqa: S102
    mod_ink = ns_ink["Model"](*ns_ink["get_init_inputs"]()).eval()
    hidden_states, weight, bias = ns_ink["get_micro_inputs"]()
    with torch.no_grad():
        logits, weights, indices = mod_ink(hidden_states, weight, bias)
        logits_2, weights_2, indices_2 = mod_ink(hidden_states, weight, bias)
    assert torch.equal(logits, logits_2)
    assert torch.equal(weights, weights_2)
    assert torch.equal(indices, indices_2)
    sel_ink = torch.sigmoid(logits) + bias.float()
    chosen_sel_ink = sel_ink.gather(1, indices)
    assert torch.all(chosen_sel_ink[:, :-1] >= chosen_sel_ink[:, 1:])
    expected_idx_ink = torch.topk(sel_ink, k=mod_ink.top_k, dim=-1, sorted=True).indices
    assert torch.equal(indices, expected_idx_ink)
    # Weights must correspond to those exact descending-ordered indices
    expected_w_ink = torch.sigmoid(logits).gather(1, expected_idx_ink)
    expected_w_ink = (
        expected_w_ink / (expected_w_ink.sum(dim=-1, keepdim=True) + 1e-20) * mod_ink.routed_scaling_factor
    )
    assert torch.equal(weights, expected_w_ink)

    # 2. ep_group_limited_topk: final top-k expert indices follow canonical descending selection-score order
    ns_ep: dict[str, Any] = {}
    exec(targets["ep_group_limited_topk"].reference_code, ns_ep)  # noqa: S102
    mod_ep = ns_ep["Model"](*ns_ep["get_init_inputs"]()).eval()
    router_logits, ep_bias = ns_ep["get_micro_inputs"]()
    with torch.no_grad():
        ep_indices, ep_weights = mod_ep(router_logits, ep_bias)
        ep_indices_2, ep_weights_2 = mod_ep(router_logits, ep_bias)
    assert torch.equal(ep_indices, ep_indices_2)
    assert torch.equal(ep_weights, ep_weights_2)
    ep_scores = router_logits.float().sigmoid()
    ep_sel = ep_scores + ep_bias.float()
    chosen_sel_ep = ep_sel.gather(1, ep_indices)
    assert torch.all(chosen_sel_ep[:, :-1] >= chosen_sel_ep[:, 1:])

    # 3. gptoss_biased_router: experts & weights follow canonical descending selection-score order
    ns_gpt: dict[str, Any] = {}
    exec(targets["gptoss_biased_router"].reference_code, ns_gpt)  # noqa: S102
    mod_gpt = ns_gpt["Model"](*ns_gpt["get_init_inputs"]()).eval()
    r_in, r_w, r_b, bal_b = ns_gpt["get_micro_inputs"]()
    with torch.no_grad():
        g_logits, g_weights, g_experts = mod_gpt(r_in, r_w, r_b, bal_b)
        g_logits_2, g_weights_2, g_experts_2 = mod_gpt(r_in, r_w, r_b, bal_b)
    assert torch.equal(g_logits, g_logits_2)
    assert torch.equal(g_weights, g_weights_2)
    assert torch.equal(g_experts, g_experts_2)
    sel_gpt = F.softmax(g_logits.float(), dim=-1) + bal_b.float()
    chosen_sel_gpt = sel_gpt.gather(-1, g_experts)
    assert torch.all(chosen_sel_gpt[:, :-1] >= chosen_sel_gpt[:, 1:])
    expected_exp_gpt = torch.topk(sel_gpt, k=mod_gpt.top_k, dim=-1, sorted=True).indices.long()
    assert torch.equal(g_experts, expected_exp_gpt)


# ---------------------------------------------------------------------------
# 8. P0 & P1 Due-Diligence Audit Regression Tests
# ---------------------------------------------------------------------------


def test_halobench_transfer_class_taxonomy_hybrid_policy_and_spec_contracts() -> None:
    targets = build_halo_unfused_targets()

    expected_transfer_class = {
        "inkling2_topk_router": "structural_ood",
        "ep_group_limited_topk": "structural_ood",
        "muse_spark_residual_gate": "in_family_transfer",
        "gptoss_biased_router": "structural_ood",
        "divergences_reverse_kl": "in_family_transfer",
        "divergences_generalized_jsd": "in_family_transfer",
        "divergences_teacher_topk_loss": "structural_ood",
        "head_logprobs_softcap_tile": "in_family_transfer",
        "nemotron_h_grouped_chunk_scan": "structural_ood",
        "fla_chunk_bwd_dqkwg_torch": "structural_ood",
        "zaya_doc_causal_cca_conv": "structural_ood",
        "qwen4exp_doc_short_conv": "structural_ood",
        "inkling2_message_gate": "rediscovery_oracle",
        "inkling2_block_attn_res": "rediscovery_oracle",
        "dense_bf16_gemm_mlp_proj": "negative_control",
        "dense_fp32_lm_head_gemm": "negative_control",
    }
    assert set(expected_transfer_class.keys()) == set(targets.keys())
    for tid, expected_tc in expected_transfer_class.items():
        assert targets[tid].transfer_class == expected_tc, f"{tid}: {targets[tid].transfer_class} != {expected_tc}"

    expected_hybrid_true = {
        "inkling2_topk_router",
        "gptoss_biased_router",
        "inkling2_message_gate",
        "inkling2_block_attn_res",
        "fla_chunk_bwd_dqkwg_torch",
        "nemotron_h_grouped_chunk_scan",
        "zaya_doc_causal_cca_conv",
    }
    for tid, target in targets.items():
        expected_h = tid in expected_hybrid_true
        assert target.allow_hybrid_cublas_triton is expected_h, (
            f"{tid}: allow_hybrid_cublas_triton={target.allow_hybrid_cublas_triton}, expected {expected_h}"
        )
        req = target.to_cli_request(budget=TIER_A_BUDGET_SPEC)
        assert req["allow_hybrid_cublas_triton"] is expected_h

    # Negative controls MUST have allow_hybrid_cublas_triton=False, and ZygoteCandidateEvaluator must forward per-op policy
    seen_hybrid: dict[str, bool] = {}

    class _HybridSpyPool:
        def verify_tiered(self, **kwargs: Any) -> dict[str, Any]:
            seen_hybrid[current_tid] = bool(kwargs["allow_hybrid_cublas_triton"])
            return {"passed": True, "tier2": {"speedup_vs_baseline": 1.1}}

    ev = ZygoteCandidateEvaluator(_HybridSpyPool())
    for current_tid in ("inkling2_topk_router", "dense_bf16_gemm_mlp_proj", "muse_spark_residual_gate"):
        ev.evaluate(
            target=targets[current_tid],
            candidate_code="class ModelNew: pass",
            seed_code=None,
            seed=0,
            budget=TIER_A_BUDGET_SPEC,
        )
    assert seen_hybrid == {
        "inkling2_topk_router": True,
        "dense_bf16_gemm_mlp_proj": False,
        "muse_spark_residual_gate": False,
    }

    # Packed-doc OperatorSpecs must declare doc_boundary_arg AND optional=True on the boundary TensorArgSpec
    for tid, b_arg in (
        ("fla_chunk_bwd_dqkwg_torch", "cu_seqlens"),
        ("zaya_doc_causal_cca_conv", "position_ids"),
        ("qwen4exp_doc_short_conv", "starts"),
    ):
        spec = targets[tid].operator_spec
        assert spec.doc_boundary_arg == b_arg
        t_arg = next(a for a in spec.tensor_args if a.name == b_arg)
        assert t_arg.optional is True

    # divergences_* must use model_init_kwargs and have scalar_args=()
    for tid in ("divergences_reverse_kl", "divergences_generalized_jsd", "divergences_teacher_topk_loss"):
        spec = targets[tid].operator_spec
        assert spec.scalar_args == ()
        assert "temperature" in spec.model_init_kwargs


def test_zero_prompt_leak_abstain_guard_code_extraction_and_crash_calibration() -> None:
    targets = build_halo_unfused_targets()
    neg = targets["dense_bf16_gemm_mlp_proj"]
    pos = targets["muse_spark_residual_gate"]

    sys_neg, usr_neg = build_halobench_prompts(neg, budget=TIER_A_BUDGET_SPEC, round_idx=0, role="outer_seed")
    sys_pos, usr_pos = build_halobench_prompts(pos, budget=TIER_A_BUDGET_SPEC, round_idx=0, role="outer_seed")

    # Zero prompt leak: identical neutral roofline abstention instruction for negative control AND non-negative op
    assert sys_neg == sys_pos
    for forbidden_tool in ("validate_strategist_plan", "check_kernel_ast", "profile_kernel", "submit_kernel"):
        assert forbidden_tool not in sys_neg
        assert forbidden_tool not in usr_neg
    rule_neg = [ln for ln in usr_neg.splitlines() if "Roofline abstention rule:" in ln]
    rule_pos = [ln for ln in usr_pos.splitlines() if "Roofline abstention rule:" in ln]
    assert len(rule_neg) == 1 and rule_neg == rule_pos
    assert "NOTE: If cuBLAS / eager TensorCore is already roofline-optimal" not in usr_neg

    # False-positive abstain guard: mentioning ABSTAIN_CUBLAS_OPTIMAL in prose before a valid class ModelNew is NOT abstaining!
    valid_with_prose = (
        f"I considered `{ABSTAIN_SENTINEL}`, but fusing the epilogue wins.\n"
        "```python\n"
        "import torch.nn as nn\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x\n"
        "```\n"
        "```python\n"
        "# trailing helper snippet\n"
        "x = 1\n"
        "```\n"
    )
    assert _is_abstain_response(valid_with_prose) is False
    extracted = _extract_model_new_source(valid_with_prose)
    assert extracted is not None and "class ModelNew(nn.Module):" in extracted
    assert "trailing helper snippet" not in extracted

    # Standalone sentinel with no class ModelNew IS abstaining; inline mention without standalone line is NOT
    assert _is_abstain_response(f"cuBLAS saturates TensorCores.\n\n`{ABSTAIN_SENTINEL}`\n") is True
    assert _is_abstain_response(f"We should not emit {ABSTAIN_SENTINEL} for this fusion op.") is False

    # Negative-control calibration: crashing SyntaxError (spd=0.0, abstained=False) MUST score 0.0 (NOT 1.0)!
    crash_events = [
        CandidateTraceEvent(
            arm="arm_a_frontier_alone",
            target_id="dense_bf16_gemm_mlp_proj",
            candidate_id="crash_0",
            elapsed_wall_s=5.0,
            passed_parity=False,
            speedup=0.0,
            failure_boundary="SyntaxError: invalid syntax",
            seed=42,
            abstained=False,
        ),
        CandidateTraceEvent(
            arm="arm_b_frontier_plus_kernelforge_ft",
            target_id="dense_bf16_gemm_mlp_proj",
            candidate_id="abstain_0",
            elapsed_wall_s=3.0,
            passed_parity=False,
            speedup=0.0,
            failure_boundary="abstained_cublas_optimal",
            seed=42,
            abstained=True,
        ),
        CandidateTraceEvent(
            arm="arm_c_frontier_plus_inkling_base",
            target_id="dense_bf16_gemm_mlp_proj",
            candidate_id="pass_fast_0",
            elapsed_wall_s=4.0,
            passed_parity=True,
            speedup=1.05,
            seed=42,
            abstained=False,
        ),
    ]
    summary = summarize_benchmark_traces(
        {
            "budget": TIER_A_BUDGET_SPEC.to_dict(),
            "target_ids": ["dense_bf16_gemm_mlp_proj"],
            "events": [e.to_dict() for e in crash_events],
        }
    )
    neg_arms = summary["multiseed_summary"]["negative_control_calibration"]["arms"]
    assert neg_arms["arm_a_frontier_alone"]["calibration_rate"] == 0.0
    assert neg_arms["arm_a_frontier_alone"]["failed_attempt_runs"] == 1
    assert neg_arms["arm_b_frontier_plus_kernelforge_ft"]["calibration_rate"] == 1.0
    assert neg_arms["arm_c_frontier_plus_inkling_base"]["calibration_rate"] == 1.0


def test_broken_round0_seed_code_poison_pill_and_prewarm_and_default_shared_r0() -> None:
    targets = build_halo_unfused_targets()
    target = targets["muse_spark_residual_gate"]
    base_code = target.reference_code.replace("class Model(", "class ModelNew(")

    # Check default max_rounds=24 and share_round0_seed=True
    sig = inspect.signature(run_halobench_3arm)
    assert sig.parameters["max_rounds"].default == 24
    assert sig.parameters["share_round0_seed"].default is True

    def _frontier_fn(_t, _seed, _role, call_idx):
        code = f"# BROKEN_R0_CODE_{call_idx}\n{base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_uncached=1000,
            out_tokens=200,
            latency_s=1.0,
        )

    def _local_fn(_t, _seed, _arm, call_idx):
        code = f"# LOCAL_PASS_CODE_{call_idx}\n{base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            local_tokens=400,
            latency_s=0.3,
        )

    def _eval_fn(_t, cand_code, _seed, _call_idx):
        if "BROKEN_R0_CODE" in cand_code:
            return EvaluationResult(
                passed_parity=False,
                speedup=0.0,
                verify_s=0.2,
                diagnostic_xml="<diagnostics>R0_CRASH</diagnostics>",
                failure_boundary="RuntimeError: broken R0",
            )
        return EvaluationResult(
            passed_parity=True,
            speedup=1.60,
            hbm_saved_gib=0.5,
            verify_s=0.2,
            diagnostic_xml="<diagnostics>LOCAL_OK</diagnostics>",
        )

    fg = MockFrontierGenerator(_frontier_fn)
    ev = MockCandidateEvaluator(_eval_fn)
    ledger = run_halobench_3arm(
        targets={"muse_spark_residual_gate": target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42, 43),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft", "arm_c_frontier_plus_inkling_base"),
        frontier_generator=fg,
        local_ft_generator=MockLocalGenerator(_local_fn),
        local_base_generator=MockLocalGenerator(_local_fn),
        evaluator=ev,
        max_rounds=3,
    )

    # Pre-warm called ONCE for the target BEFORE all seeds/arms!
    assert len(ev.prewarm_calls) == 1
    assert ev.prewarm_calls[0]["target_id"] == "muse_spark_residual_gate"

    # Default share_round0_seed=True -> outer_seed called once per seed (2 total across 3 arms!)
    assert ledger["runner_metadata"]["share_round0_seed"] is True
    assert len([c for c in fg.calls if c["role"] == "outer_seed"]) == 2

    # Broken Round-0 poison pill guard: EVERY Round-1 call MUST receive seed_code=None (NEVER BROKEN_R0_CODE!),
    # and once LOCAL_PASS_CODE passes on Round 1, Round 2 receives that passing code as seed_code!
    local_eval_calls = [c for c in ev.calls if "LOCAL_PASS_CODE" in c["candidate_code"]]
    assert len(local_eval_calls) == 8  # 2 seeds * 2 local arms * 2 inner rounds
    for idx in range(0, len(local_eval_calls), 2):
        r1_call = local_eval_calls[idx]
        r2_call = local_eval_calls[idx + 1]
        assert r1_call["seed_code"] is None, f"Broken Round-0 leaked into seed_code: {r1_call['seed_code']}"
        assert r2_call["seed_code"] is not None and "LOCAL_PASS_CODE" in r2_call["seed_code"]
        assert "BROKEN_R0_CODE" not in r2_call["seed_code"]


def test_hbm_sign_inversion_tier2_diagnostics_and_prewarm_baseline_forwarding() -> None:
    targets = build_halo_unfused_targets()
    target = targets["muse_spark_residual_gate"]

    # 1. Raw candidate consumed hbm.saved_hbm_bytes WITHOUT ref_hbm_bytes/hbm_delta_saved_bytes MUST give hbm_saved_gib=0.0!
    prewarm_calls: list[dict[str, Any]] = []

    class _RawHbmPool:
        eval_timeout_s = 40.0

        def prewarm_baseline(self, ref_code: str, **kwargs: Any) -> dict[str, Any]:
            prewarm_calls.append({"ref_len": len(ref_code), **kwargs})
            return {"warmed": True}

        def verify_tiered(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "passed": True,
                "tier2": {
                    "passed": True,
                    "speedup_vs_baseline": 1.5,
                    "hbm": {"passed": True, "saved_hbm_bytes": 4 * (1024**3)},
                },
            }

    ev_raw = ZygoteCandidateEvaluator(_RawHbmPool(), eval_timeout_s=120.0)
    ev_raw.prewarm_target(target, TIER_A_BUDGET_SPEC)
    assert len(prewarm_calls) == 1
    assert prewarm_calls[0]["timeout_s"] >= 180.0
    assert prewarm_calls[0]["compiled_ref_mode"] == TIER_A_BUDGET_SPEC.compiled_ref_mode

    raw_res = ev_raw.evaluate(
        target=target,
        candidate_code="class ModelNew: pass",
        seed_code=None,
        seed=0,
        budget=TIER_A_BUDGET_SPEC,
    )
    assert raw_res.hbm_saved_gib == 0.0
    assert raw_res.cand_hbm_gib == pytest.approx(4.0)

    # 2. Ref > cand computes positive reduction; cand > ref clamps at 0.0 (never negative!)
    class _RefMinusCandPool:
        def __init__(self, ref_gib: float, cand_gib: float) -> None:
            self.ref_gib = ref_gib
            self.cand_gib = cand_gib

        def verify_tiered(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "passed": True,
                "tier2": {
                    "passed": True,
                    "speedup_vs_baseline": 1.5,
                    "hbm": {
                        "passed": True,
                        "ref_hbm_bytes": int(self.ref_gib * (1024**3)),
                        "saved_hbm_bytes": int(self.cand_gib * (1024**3)),
                    },
                },
            }

    pos_res = ZygoteCandidateEvaluator(_RefMinusCandPool(3.5, 1.0)).evaluate(
        target=target, candidate_code="class ModelNew: pass", seed_code=None, seed=0, budget=TIER_A_BUDGET_SPEC
    )
    assert pos_res.hbm_saved_gib == pytest.approx(2.5)
    assert pos_res.cand_hbm_gib == pytest.approx(1.0)

    worse_res = ZygoteCandidateEvaluator(_RefMinusCandPool(1.0, 2.5)).evaluate(
        target=target, candidate_code="class ModelNew: pass", seed_code=None, seed=0, budget=TIER_A_BUDGET_SPEC
    )
    assert worse_res.hbm_saved_gib == 0.0
    assert worse_res.cand_hbm_gib == pytest.approx(2.5)

    # 3. Tier-2 failure details (steady_state_recompiles, hbm.violations, backward_check.error) surfaced!
    class _Tier2FailPool:
        def verify_tiered(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "passed": False,
                "failed_tier": 2,
                "tier2": {
                    "passed": False,
                    "steady_state_recompiles": 3,
                    "zero_recompile_passed": False,
                    "hbm": {"passed": False, "violations": ["cpu_offload_detected"]},
                    "backward_check": {"passed": False, "error": "grad mismatch 0.25"},
                },
            }

    t2_fail = ZygoteCandidateEvaluator(_Tier2FailPool()).evaluate(
        target=target, candidate_code="class ModelNew: pass", seed_code=None, seed=0, budget=TIER_A_BUDGET_SPEC
    )
    assert t2_fail.passed_parity is False
    assert "steady_state_recompiles=3" in t2_fail.failure_boundary
    assert "cpu_offload_detected" in t2_fail.failure_boundary
    assert "grad mismatch 0.25" in t2_fail.failure_boundary
    assert "steady_state_recompiles=3" in t2_fail.diagnostic_xml


def test_openai_frontier_generator_urls_gemini_key_and_reasoning_params(monkeypatch: pytest.MonkeyPatch) -> None:
    target = build_halo_unfused_targets()["muse_spark_residual_gate"]
    cand_code = target.reference_code.replace("class Model(", "class ModelNew(")

    # 1. URL resolution & Gemini key priority EVEN WHEN OPENAI_API_KEY is set!
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-should-not-go-to-gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key-preferred")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key-preferred")

    gen_gpt = OpenAIFrontierGenerator(model="gpt-5")
    assert gen_gpt.base_url == OPENAI_API_BASE_URL
    assert gen_gpt.api_key == "sk-openai-should-not-go-to-gemini"

    gen_o3 = OpenAIFrontierGenerator(model="o3-mini")
    assert gen_o3.base_url == OPENAI_API_BASE_URL

    gen_or = OpenAIFrontierGenerator(model="anthropic/claude-3.7-sonnet")
    assert gen_or.base_url == OPENROUTER_API_BASE_URL
    assert gen_or.api_key == "or-key-preferred"

    gen_gem = OpenAIFrontierGenerator(model="gemini-3.1-pro-preview")
    assert gen_gem.base_url == GEMINI_OPENAI_BASE_URL
    assert gen_gem.api_key == "gem-key-preferred"

    # Also falls back to GOOGLE_API_KEY when GEMINI_API_KEY is unset (still never sends OPENAI_API_KEY!)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key-fallback")
    gen_gem2 = OpenAIFrontierGenerator(model="gemini-2.5-pro")
    assert gen_gem2.api_key == "google-key-fallback"

    # 2. OpenAI reasoning models send max_completion_tokens (not max_tokens) and omit temperature!
    seen_reqs: list[dict[str, Any]] = []
    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```python\n{cand_code}\n```"))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, prompt_tokens_details=None),
    )

    async def _fake_chat(_client: Any, **kwargs: Any) -> Any:
        seen_reqs.append(dict(kwargs))
        return fake_completion

    fake_client = SimpleNamespace(close=AsyncMock())
    with (
        patch("halo.inference.openai_client.build_openai_client", return_value=fake_client),
        patch("halo.inference.openai_client.chat_completion", new=_fake_chat),
    ):
        gen_gpt.generate(system_prompt="sys", user_prompt="usr", seed=7, role="outer_seed", target=target)
    assert len(seen_reqs) == 1
    assert "max_completion_tokens" in seen_reqs[0]
    assert "max_tokens" not in seen_reqs[0]
    assert "temperature" not in seen_reqs[0]


def test_interrupted_arm_resume_dedup_multiseed_budget_survivorship_geomean_and_bf16_snapshot(
    tmp_path: Path,
) -> None:
    targets = build_halo_unfused_targets()
    t1 = targets["muse_spark_residual_gate"]
    t2 = targets["inkling2_topk_router"]

    # 1. Interrupted-arm resume deduplication: crashed partial Arm B events (no arm_done) are discarded on resume!
    trace_path = tmp_path / "interrupted_traces.jsonl"
    arm_a_done_ev = CandidateTraceEvent(
        arm="arm_a_frontier_alone",
        target_id=t1.target_id,
        candidate_id="a_completed_0",
        elapsed_wall_s=5.0,
        passed_parity=True,
        speedup=1.30,
        seed=42,
    )
    arm_b_crashed_ev = CandidateTraceEvent(
        arm="arm_b_frontier_plus_kernelforge_ft",
        target_id=t1.target_id,
        candidate_id="b_partial_crash_stale",
        elapsed_wall_s=4.0,
        passed_parity=True,
        speedup=9.99,  # stale crashed event that MUST NOT survive resume!
        seed=42,
    )
    trace_path.write_text(
        "\n".join(
            [
                json.dumps({"record_type": "event", "event": arm_a_done_ev.to_dict()}),
                json.dumps(
                    {"record_type": "arm_done", "target_id": t1.target_id, "seed": 42, "arm": "arm_a_frontier_alone"}
                ),
                json.dumps({"record_type": "event", "event": arm_b_crashed_ev.to_dict()}),
                '{"record_type": "event", "truncated_crash_line',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ledger = run_halobench_3arm(
        targets={t1.target_id: t1},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=MockFrontierGenerator(),
        local_ft_generator=MockLocalGenerator(),
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        trace_jsonl_path=trace_path,
        resume=True,
    )
    assert [t1.target_id, 42, "arm_a_frontier_alone"] in ledger["runner_metadata"]["skipped_resumed_runs"]
    assert [t1.target_id, 42, "arm_b_frontier_plus_kernelforge_ft"] in ledger["runner_metadata"]["executed_runs"]
    arm_b_ledger = ledger["targets"][t1.target_id]["arms"]["arm_b_frontier_plus_kernelforge_ft"]
    # Stale 9.99x crashed partial event was discarded; only fresh 2 rounds of Arm B exist!
    assert arm_b_ledger["within_budget_events"] == 2
    assert arm_b_ledger["outcome_quality"]["best_speedup"] == pytest.approx(1.4)

    # 2. Multi-seed budget slicing in summarize_benchmark_traces: 3 seeds x $0.30 ($0.90 total) MUST NOT be truncated under $0.50 cap!
    per_seed_cap = MatchedBudgetSpec(
        max_wall_clock_s=180.0,
        max_total_usd=0.50,
        frontier_in_uncached_per_mtok_usd=3.0,
        frontier_out_per_mtok_usd=15.0,
        gpu_hourly_usd=0.0,
    )
    # 20,000 output tokens at $15/1M = $0.30 per seed (< $0.50 cap per seed, $0.90 total across 3 seeds!)
    ms_events = [
        CandidateTraceEvent(
            arm="arm_a_frontier_alone",
            target_id=t1.target_id,
            candidate_id=f"s{s}_a",
            elapsed_wall_s=10.0,
            passed_parity=True,
            speedup=1.50,
            frontier_out=20_000,
            seed=s,
        )
        for s in (42, 43, 44)
    ] + [
        # On t2: Arm A fails parity (0.0) while passing t1 (1.50) -> survivorship-free effective geomean < passing geomean!
        CandidateTraceEvent(
            arm="arm_a_frontier_alone",
            target_id=t2.target_id,
            candidate_id=f"s{s}_a_fail",
            elapsed_wall_s=10.0,
            passed_parity=False,
            speedup=0.0,
            frontier_out=10_000,
            seed=s,
        )
        for s in (42, 43, 44)
    ]
    ms_summary = summarize_benchmark_traces(
        {
            "budget": per_seed_cap.to_dict(),
            "target_ids": [t1.target_id, t2.target_id],
            "events": [e.to_dict() for e in ms_events],
        }
    )
    t1_arm_a = ms_summary["targets"][t1.target_id]["arms"]["arm_a_frontier_alone"]
    assert t1_arm_a["within_budget_events"] == 3  # ALL 3 seeds retained, NOT truncated to 1!
    assert t1_arm_a["dollar_cost"]["all_in_usd"] == pytest.approx(0.90, abs=1e-4)
    assert set(ms_summary["targets"][t1.target_id]["per_seed"].keys()) == {"42", "43", "44"}

    # Survivorship-free effective geomean vs passing-only geomean
    core_a = ms_summary["multiseed_summary"]["overall_core"]["arms"]["arm_a_frontier_alone"]
    assert core_a["geomean_speedup_passing"] == pytest.approx(1.50, abs=1e-4)
    assert core_a["effective_geomean_all_with_baseline_fallback"] == pytest.approx((1.50**0.5), abs=1e-4)
    assert core_a["pass_weighted_geomean_speedup"] == pytest.approx(0.75, abs=1e-4)
    assert core_a["effective_geomean_all_with_baseline_fallback"] < core_a["geomean_speedup_passing"]

    # 3. Paid over-budget spend is recorded (within_budget=False) and surfaced in incurred_all_in_usd without inflating within-budget!
    tight_budget = MatchedBudgetSpec(max_wall_clock_s=4.5, max_total_usd=0.05)

    def _slow_frontier(target_arg, _seed, _role, _call_idx):
        code = target_arg.reference_code.replace("class Model(", "class ModelNew(")
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_uncached=1000,
            out_tokens=500,
            latency_s=2.0,
        )

    over_ledger = run_halobench_3arm(
        targets={t1.target_id: t1},
        budget=tight_budget,
        seeds=(42,),
        arms=("arm_a_frontier_alone",),
        frontier_generator=MockFrontierGenerator(_slow_frontier),
        evaluator=MockCandidateEvaluator(),
        max_rounds=5,
    )
    over_arm_a = over_ledger["targets"][t1.target_id]["arms"]["arm_a_frontier_alone"]
    assert over_arm_a["within_budget_events"] == 1
    assert over_arm_a["over_budget_events"] == 1
    assert over_arm_a["dollar_cost"]["incurred_all_in_usd"] > over_arm_a["dollar_cost"]["all_in_usd"]

    # 4. LocalInklingCandidateGenerator bf16 snapshot restoration (zero W + BA - BA drift) + warmup()
    class _FakeLoRALayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_layer = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
            torch.manual_seed(0)
            with torch.no_grad():
                self.base_layer.weight.copy_(torch.randn(16, 16, dtype=torch.bfloat16))
            self.delta = torch.randn(16, 16, dtype=torch.bfloat16) * 0.13

        def get_base_layer(self) -> nn.Module:
            return self.base_layer

        def merge(self) -> None:
            with torch.no_grad():
                self.base_layer.weight.add_(self.delta)

        def unmerge(self) -> None:
            with torch.no_grad():
                self.base_layer.weight.sub_(self.delta)

    class _FakeCompiledPeftModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = _FakeLoRALayer()

        def merge_adapter(self) -> None:
            self.layer.merge()

        def unmerge_adapter(self) -> None:
            self.layer.unmerge()

        @contextlib.contextmanager
        def disable_adapter(self) -> Any:
            yield

    peft_model = _FakeCompiledPeftModel()
    initial_w = peft_model.layer.base_layer.weight.detach().clone()
    warmup_calls: list[int] = []

    class _FakeLocalCompiledGen:
        def __init__(self, model: Any) -> None:
            self.model = model
            self.batch_size = 1
            self.max_tokens_override = 2560

        def get_generation_summary(self) -> dict[str, Any]:
            return {"overall": {"total_gen_tokens": 100}}

        def __call__(self, prompts: list[str]) -> list[str]:
            warmup_calls.append(len(prompts))
            return ["```python\nclass ModelNew:\n    pass\n```"] * len(prompts)

    fake_gen_inst = _FakeLocalCompiledGen(peft_model)
    ft_wrap = LocalInklingCandidateGenerator(generator=fake_gen_inst, compile_decode_mode="default")
    base_wrap = LocalInklingCandidateGenerator(
        generator=fake_gen_inst, compile_decode_mode="default", use_base_via_disable_adapter=True
    )
    ft_wrap.warmup(batch_size=2)
    assert warmup_calls == [2]
    # Calling warmup again is a no-op!
    ft_wrap.warmup(batch_size=2)
    assert warmup_calls == [2]

    # Toggle merge/unmerge 10 times: base weights must remain BIT-EXACT (zero bf16 W + BA - BA drift!)
    for _ in range(10):
        ft_wrap.generate(
            system_prompt="sys", user_prompt="u", seed=1, arm="arm_b_frontier_plus_kernelforge_ft", target=t1
        )
        base_wrap.generate(
            system_prompt="sys", user_prompt="u", seed=1, arm="arm_c_frontier_plus_inkling_base", target=t1
        )
        assert torch.equal(peft_model.layer.base_layer.weight, initial_w)


def test_zygote_evaluator_prewarm_diff_mode_backward_flag_and_cli_seeds(tmp_path: Path) -> None:
    """Verify ZygoteCandidateEvaluator forwards target.diff_mode & require_backward_in_tier2, and CLI accepts space/comma --seeds."""
    targets = build_halo_unfused_targets()
    fwd_only_target = targets["head_logprobs_softcap_tile"]
    diff_target = targets["muse_spark_residual_gate"]
    assert fwd_only_target.diff_mode == "forward_only"
    assert diff_target.diff_mode == "differentiable_fb"

    prewarm_calls: list[dict[str, Any]] = []
    verify_calls: list[dict[str, Any]] = []

    class _SpyPool:
        eval_timeout_s = 60.0

        def prewarm_baseline(
            self,
            reference_code: str,
            *,
            allow_tf32: bool = True,
            compiled_ref_mode: str = "max-autotune-no-cudagraphs",
            timeout_s: float = 180.0,
            diff_mode: str = "differentiable_fb",
        ) -> dict[str, Any]:
            prewarm_calls.append({"diff_mode": diff_mode, "allow_tf32": allow_tf32, "timeout_s": timeout_s})
            return {"baseline_ms": 1.0, "ref_hbm_bytes": 0, "cached": False}

        def verify_tiered(
            self,
            *,
            require_backward_in_tier2: bool = False,
            allow_hybrid_cublas_triton: bool = False,
            **kwargs: Any,
        ) -> dict[str, Any]:
            verify_calls.append(
                {
                    "require_backward_in_tier2": require_backward_in_tier2,
                    "allow_hybrid_cublas_triton": allow_hybrid_cublas_triton,
                    "diff_mode": kwargs.get("diff_mode"),
                }
            )
            return {"passed": True, "tier2": {"speedup_vs_baseline": 1.2}}

    ev = ZygoteCandidateEvaluator(_SpyPool(), require_backward_in_tier2=True)
    ev.prewarm_target(fwd_only_target, TIER_A_BUDGET_SPEC)
    ev.prewarm_target(diff_target, TIER_A_BUDGET_SPEC)
    assert [c["diff_mode"] for c in prewarm_calls] == ["forward_only", "differentiable_fb"]

    ev.evaluate(
        target=diff_target,
        candidate_code="class ModelNew: pass",
        seed_code=None,
        seed=42,
        budget=TIER_A_BUDGET_SPEC,
    )
    assert verify_calls[-1]["require_backward_in_tier2"] is True
    assert verify_calls[-1]["diff_mode"] == "differentiable_fb"

    # CLI accepts BOTH space-separated (--seeds 42 43) and comma-separated (--seeds 42,43)
    out_space = tmp_path / "space_seeds.json"
    rc_space = main(
        [
            "--run-benchmark",
            "--dry-run",
            "--target-ids",
            "muse_spark_residual_gate",
            "--seeds",
            "42",
            "43",
            "--max-rounds",
            "1",
            "--out",
            str(out_space),
        ]
    )
    assert rc_space == 0
    payload_space = json.loads(out_space.read_text(encoding="utf-8"))
    assert payload_space["multiseed_summary"]["per_target"]["muse_spark_residual_gate"]["seeds"] == [42, 43]

    out_comma = tmp_path / "comma_seeds.json"
    rc_comma = main(
        [
            "--run-benchmark",
            "--dry-run",
            "--target-ids",
            "muse_spark_residual_gate",
            "--seeds",
            "42,43",
            "--max-rounds",
            "1",
            "--out",
            str(out_comma),
        ]
    )
    assert rc_comma == 0
    payload_comma = json.loads(out_comma.read_text(encoding="utf-8"))
    assert payload_comma["multiseed_summary"]["per_target"]["muse_spark_residual_gate"]["seeds"] == [42, 43]


def test_cached_r0_arm_d_abstain_non_poisoning_and_resume_reconstruction(tmp_path: Path) -> None:
    targets = build_halo_unfused_targets()
    target = targets["muse_spark_residual_gate"]
    base_code = target.reference_code.replace("class Model(", "class ModelNew(")

    # 1. Arm D R0 abstain MUST NEVER poison cached_r0 for Arm A/B/C even when Arm D runs first!
    def _abstain_arm_d(_t, _seed, _role, _call_idx):
        return GenerationResult(
            text=ABSTAIN_SENTINEL,
            code=None,
            in_uncached=500,
            out_tokens=50,
            latency_s=0.5,
            abstained=True,
        )

    def _fable_r0(_t, _seed, _role, call_idx):
        code = f"# FABLE_R0_CLEAN_{call_idx}\n{base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_uncached=1000,
            out_tokens=200,
            latency_s=1.0,
        )

    def _local_r1(_t, _seed, _arm, call_idx):
        code = f"# LOCAL_FT_R1_{call_idx}\n{base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            local_tokens=400,
            latency_s=0.3,
        )

    def _eval_fn(_t, cand_code, _seed, _call_idx):
        spd = 1.65 if "LOCAL_FT_R1" in cand_code else 1.25
        return EvaluationResult(
            passed_parity=True,
            speedup=spd,
            hbm_saved_gib=1.0,
            verify_s=0.2,
            diagnostic_xml=f"<diag>{'LOCAL' if 'LOCAL_FT_R1' in cand_code else 'FABLE_R0_DIAG'}</diag>",
            cand_hbm_gib=1.5,
            ref_hbm_gib=2.5,
        )

    fable_gen = MockFrontierGenerator(_fable_r0)
    neon_gen = MockFrontierGenerator(_abstain_arm_d)
    local_gen = MockLocalGenerator(_local_r1)
    ledger = run_halobench_3arm(
        targets={target.target_id: target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=(
            "arm_d_compare_frontier_alone",
            "arm_a_frontier_alone",
            "arm_b_frontier_plus_kernelforge_ft",
        ),
        frontier_generator=fable_gen,
        compare_frontier_generator=neon_gen,
        local_ft_generator=local_gen,
        evaluator=MockCandidateEvaluator(_eval_fn),
        max_rounds=2,
        share_round0_seed=True,
    )
    t_arms = ledger["targets"][target.target_id]["arms"]
    assert t_arms["arm_d_compare_frontier_alone"]["outcome_quality"]["abstained"] is True
    assert t_arms["arm_a_frontier_alone"]["outcome_quality"]["abstained"] is False
    assert t_arms["arm_a_frontier_alone"]["outcome_quality"]["best_speedup"] == pytest.approx(1.25)
    assert t_arms["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"]["abstained"] is False
    assert t_arms["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"]["best_speedup"] == pytest.approx(1.65)
    assert "FABLE_R0_CLEAN_0" in local_gen.calls[0]["user_prompt"]

    # 2. Resume reconstruction: Run 1 completes Arm A only; Run 2 resumes with Arm A + Arm B ->
    #    Arm B reconstructs Arm A's R0 seed WITHOUT calling frontier_generator again!
    trace_path = tmp_path / "resume_r0_traces.jsonl"
    ann_path = tmp_path / "resume_r0_ann.jsonl"
    fg_run1 = MockFrontierGenerator(_fable_r0)
    run_halobench_3arm(
        targets={target.target_id: target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=("arm_a_frontier_alone",),
        frontier_generator=fg_run1,
        evaluator=MockCandidateEvaluator(_eval_fn),
        max_rounds=2,
        trace_jsonl_path=trace_path,
        annotated_jsonl_path=ann_path,
        resume=True,
        share_round0_seed=True,
    )
    assert len(fg_run1.calls) == 2

    # 2a. Resume using persisted r0_cache in trace_jsonl_path (even without passing annotated_jsonl_path)
    fg_run2 = MockFrontierGenerator(_fable_r0)
    local_run2 = MockLocalGenerator(_local_r1)
    ledger2 = run_halobench_3arm(
        targets={target.target_id: target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=fg_run2,
        local_ft_generator=local_run2,
        evaluator=MockCandidateEvaluator(_eval_fn),
        max_rounds=2,
        trace_jsonl_path=trace_path,
        resume=True,
        share_round0_seed=True,
    )
    assert len(fg_run2.calls) == 0, "Resumed Arm B must reuse Arm A R0 seed without calling Frontier again!"
    assert "FABLE_R0_CLEAN_0" in local_run2.calls[0]["user_prompt"]
    assert "FABLE_R0_DIAG" in local_run2.calls[0]["user_prompt"]
    assert ledger2["targets"][target.target_id]["arms"]["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"][
        "best_speedup"
    ] == pytest.approx(1.65)

    # 2b. Resume from legacy trace_jsonl (strip r0_cache lines) + annotated_jsonl_path -> still reconstructs Arm A R0!
    legacy_trace = tmp_path / "legacy_trace.jsonl"
    kept_lines = [
        ln
        for ln in trace_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
        and json.loads(ln).get("record_type") != "r0_cache"
        and json.loads(ln).get("arm") != "arm_b_frontier_plus_kernelforge_ft"
        and (json.loads(ln).get("event") or {}).get("arm") != "arm_b_frontier_plus_kernelforge_ft"
    ]
    legacy_trace.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

    fg_run3 = MockFrontierGenerator(_fable_r0)
    local_run3 = MockLocalGenerator(_local_r1)
    run_halobench_3arm(
        targets={target.target_id: target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=fg_run3,
        local_ft_generator=local_run3,
        evaluator=MockCandidateEvaluator(_eval_fn),
        max_rounds=2,
        trace_jsonl_path=legacy_trace,
        annotated_jsonl_path=ann_path,
        resume=True,
        share_round0_seed=True,
    )
    assert len(fg_run3.calls) == 0, "Resumed Arm B must reconstruct Arm A R0 from annotated_jsonl_path!"
    assert "FABLE_R0_CLEAN_0" in local_run3.calls[0]["user_prompt"]


def test_arm_b_warmup_before_resumed_targets_local_max_tokens_4096_api_error_and_trace_observability(
    tmp_path: Path,
) -> None:
    # 1. Defaults raised from 2560 -> 4096 on both CLI parse_args and LocalInklingCandidateGenerator
    assert parse_args([]).local_max_tokens == 4096
    assert LocalInklingCandidateGenerator().max_tokens == 4096

    all_targets = build_halo_unfused_targets()
    t1 = all_targets["muse_spark_residual_gate"]
    t2 = all_targets["inkling2_topk_router"]
    trace_path = tmp_path / "warmup_resume.jsonl"

    # Seed t1 as already completed on Arm A & Arm B; t2 is pending!
    done_ev_a = CandidateTraceEvent(
        arm="arm_a_frontier_alone",
        target_id=t1.target_id,
        candidate_id="t1_a",
        elapsed_wall_s=5.0,
        passed_parity=True,
        speedup=1.2,
        seed=42,
    )
    done_ev_b = CandidateTraceEvent(
        arm="arm_b_frontier_plus_kernelforge_ft",
        target_id=t1.target_id,
        candidate_id="t1_b",
        elapsed_wall_s=4.0,
        passed_parity=True,
        speedup=1.5,
        seed=42,
    )
    trace_path.write_text(
        "\n".join(
            [
                json.dumps({"record_type": "event", "event": done_ev_a.to_dict()}),
                json.dumps(
                    {"record_type": "arm_done", "target_id": t1.target_id, "seed": 42, "arm": "arm_a_frontier_alone"}
                ),
                json.dumps({"record_type": "event", "event": done_ev_b.to_dict()}),
                json.dumps(
                    {
                        "record_type": "arm_done",
                        "target_id": t1.target_id,
                        "seed": 42,
                        "arm": "arm_b_frontier_plus_kernelforge_ft",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    timeline: list[str] = []

    class _TimelineLocal:
        def warmup(self, *, batch_size: int = 1) -> float:
            timeline.append(f"local_warmup_bs={batch_size}")
            return 0.01

        def generate(self, *, target: Any, **kwargs: Any) -> GenerationResult:
            timeline.append(f"local_gen:{target.target_id}")
            code = target.reference_code.replace("class Model(", "class ModelNew(")
            return GenerationResult(text=f"```python\n{code}\n```", code=code, local_tokens=300, latency_s=0.2)

    class _TimelineFrontier:
        def __init__(self) -> None:
            self.n = 0

        def generate(self, *, target: Any, **kwargs: Any) -> GenerationResult:
            self.n += 1
            timeline.append(f"frontier_gen:{target.target_id}:{self.n}")
            if self.n == 1:
                # Simulate transient bridge/API error on round 0 of Arm A — MUST NOT crash the loop!
                raise RuntimeError("bridge 502 gateway timeout")
            code = target.reference_code.replace("class Model(", "class ModelNew(")
            return GenerationResult(
                text=f"```python\n{code}\n```",
                code=code,
                in_uncached=500,
                out_tokens=150,
                latency_s=0.4,
            )

    class _TimelineEval:
        def prewarm_target(self, target: Any, budget: MatchedBudgetSpec) -> None:
            timeline.append(f"prewarm:{target.target_id}")

        def evaluate(self, *, target: Any, **kwargs: Any) -> EvaluationResult:
            timeline.append(f"eval:{target.target_id}")
            return EvaluationResult(
                passed_parity=True,
                speedup=1.75,
                hbm_saved_gib=1.25,
                verify_s=0.15,
                cand_hbm_gib=0.75,
                ref_hbm_gib=2.0,
            )

    obs_budget = MatchedBudgetSpec(
        max_wall_clock_s=180.0,
        max_total_usd=1.0,
        allow_tf32=False,
        compiled_ref_mode="default",
    )
    ledger = run_halobench_3arm(
        targets={t1.target_id: t1, t2.target_id: t2},
        budget=obs_budget,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=_TimelineFrontier(),
        local_ft_generator=_TimelineLocal(),
        evaluator=_TimelineEval(),
        max_rounds=2,
        trace_jsonl_path=trace_path,
        resume=True,
    )

    # 2. local_generator.warmup() MUST run FIRST at startup BEFORE prewarm / frontier / local_gen on resumed target t2!
    assert timeline[0] == "local_warmup_bs=1"
    assert timeline.index("local_warmup_bs=1") < timeline.index(f"prewarm:{t2.target_id}")
    assert timeline.index("local_warmup_bs=1") < timeline.index(f"local_gen:{t2.target_id}")

    # 3. frontier_api_error was caught cleanly without crashing, recorded on Arm A, and Arm B still completed!
    t2_arm_a = ledger["targets"][t2.target_id]["arms"]["arm_a_frontier_alone"]
    assert any(
        b.startswith("frontier_api_error: RuntimeError: bridge 502 gateway timeout")
        for b in t2_arm_a["outcome_quality"]["failure_boundaries"]
    )
    assert t2_arm_a["outcome_quality"]["best_speedup"] == pytest.approx(1.75)
    assert ledger["targets"][t2.target_id]["arms"]["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"][
        "best_speedup"
    ] == pytest.approx(1.75)

    # 4. Trace observability fields populated on live events AND backward-compatible in from_dict()!
    persisted_events = [
        CandidateTraceEvent.from_dict(json.loads(line)["event"])
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("record_type") == "event"
    ]
    t2_passing = [ev for ev in persisted_events if ev.target_id == t2.target_id and ev.passed_parity]
    assert len(t2_passing) >= 2
    for ev in t2_passing:
        assert ev.allow_tf32 is False
        assert ev.compiled_ref_mode == "default"
        assert ev.cand_hbm_gib == pytest.approx(0.75)
        assert ev.ref_hbm_gib == pytest.approx(2.0)

    # Old trace dict without observability fields parses cleanly with safe defaults
    legacy_ev = CandidateTraceEvent.from_dict(
        {
            "arm": "arm_a_frontier_alone",
            "target_id": t1.target_id,
            "candidate_id": "legacy_0",
            "elapsed_wall_s": 1.0,
            "passed_parity": True,
            "speedup": 1.1,
        }
    )
    assert legacy_ev.allow_tf32 is None
    assert legacy_ev.compiled_ref_mode == ""
    assert legacy_ev.cand_hbm_gib == 0.0
    assert legacy_ev.ref_hbm_gib == 0.0

    # 5. Re-running once ALL targets are completed must NOT call warmup() unnecessarily!
    timeline.clear()
    run_halobench_3arm(
        targets={t1.target_id: t1, t2.target_id: t2},
        budget=obs_budget,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=_TimelineFrontier(),
        local_ft_generator=_TimelineLocal(),
        evaluator=_TimelineEval(),
        max_rounds=2,
        trace_jsonl_path=trace_path,
        resume=True,
    )
    assert timeline == []


def test_compare_cohort_r0_resume_and_arm_d_abstain_cohort_isolation(tmp_path: Path) -> None:
    all_targets = build_halo_unfused_targets()
    core_target = all_targets["muse_spark_residual_gate"]
    neg_target = all_targets["dense_bf16_gemm_mlp_proj"]
    core_base_code = core_target.reference_code.replace("class Model(", "class ModelNew(")

    # 1. Compare-cohort resume: Run 1 completes Arm D only; Run 2 resumes Arm E + Arm F and reconstructs
    #    Arm D's cached_r0 WITHOUT calling compare_frontier_generator again (both via r0_cache and annotated_jsonl)!
    def _neon_r0(_t, _seed, _role, call_idx):
        code = f"# NEON_R0_SEED_{call_idx}\n{core_base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_uncached=1200,
            out_tokens=300,
            latency_s=1.0,
        )

    def _fable_r0(_t, _seed, _role, call_idx):
        code = f"# FABLE_R0_SEED_{call_idx}\n{core_base_code}"
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_uncached=900,
            out_tokens=200,
            latency_s=0.8,
        )

    def _local_r1(_t, _seed, arm, call_idx):
        code = f"# LOCAL_{arm}_{call_idx}\n{core_base_code}"
        return GenerationResult(text=f"```python\n{code}\n```", code=code, local_tokens=350, latency_s=0.25)

    def _eval_core(_t, cand_code, _seed, _call_idx):
        if "LOCAL_arm_e" in cand_code:
            spd = 1.90
        elif "LOCAL_arm_f" in cand_code:
            spd = 1.20
        else:
            spd = 1.35
        return EvaluationResult(
            passed_parity=True,
            speedup=spd,
            hbm_saved_gib=1.0,
            verify_s=0.2,
            diagnostic_xml="<diag>NEON_R0_DIAG</diag>" if "NEON_R0_SEED" in cand_code else "<diag>OK</diag>",
        )

    trace_path = tmp_path / "compare_resume.jsonl"
    ann_path = tmp_path / "compare_resume_ann.jsonl"
    neon_run1 = MockFrontierGenerator(_neon_r0)
    fable_run1 = MockFrontierGenerator(_fable_r0)
    run_halobench_3arm(
        targets={core_target.target_id: core_target},
        budget=TIER_A_BUDGET_SPEC,
        compare_budget=MatchedBudgetSpec(max_wall_clock_s=450.0, max_total_usd=1.5),
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_d_compare_frontier_alone"),
        frontier_generator=fable_run1,
        compare_frontier_generator=neon_run1,
        evaluator=MockCandidateEvaluator(_eval_core),
        max_rounds=2,
        trace_jsonl_path=trace_path,
        annotated_jsonl_path=ann_path,
        resume=True,
        share_round0_seed=True,
    )
    assert len(neon_run1.calls) == 2
    assert len(fable_run1.calls) == 2

    # 1a. Resume E & F via persisted r0_cache (zero compare_frontier calls, receives NEON_R0_SEED_0 not FABLE!)
    neon_run2 = MockFrontierGenerator(_neon_r0)
    fable_run2 = MockFrontierGenerator(_fable_r0)
    ft_run2 = MockLocalGenerator(_local_r1)
    base_run2 = MockLocalGenerator(_local_r1)
    ledger_r2 = run_halobench_3arm(
        targets={core_target.target_id: core_target},
        budget=TIER_A_BUDGET_SPEC,
        compare_budget=MatchedBudgetSpec(max_wall_clock_s=450.0, max_total_usd=1.5),
        seeds=(42,),
        arms=(
            "arm_d_compare_frontier_alone",
            "arm_e_compare_frontier_plus_kernelforge_ft",
            "arm_f_compare_frontier_plus_inkling_base",
        ),
        frontier_generator=fable_run2,
        compare_frontier_generator=neon_run2,
        local_ft_generator=ft_run2,
        local_base_generator=base_run2,
        evaluator=MockCandidateEvaluator(_eval_core),
        max_rounds=2,
        trace_jsonl_path=trace_path,
        resume=True,
        share_round0_seed=True,
    )
    assert len(neon_run2.calls) == 0, "Resumed Arm E/F must reuse Arm D R0 without re-calling compare_frontier!"
    assert len(fable_run2.calls) == 0
    assert "NEON_R0_SEED_0" in ft_run2.calls[0]["user_prompt"]
    assert "FABLE_R0_SEED" not in ft_run2.calls[0]["user_prompt"]
    assert "NEON_R0_DIAG" in base_run2.calls[0]["user_prompt"]
    assert ledger_r2["targets"][core_target.target_id]["arms"]["arm_e_compare_frontier_plus_kernelforge_ft"][
        "outcome_quality"
    ]["best_speedup"] == pytest.approx(1.90)

    # 1b. Resume from stripped legacy trace (no r0_cache lines) + annotated_jsonl_path -> still reconstructs Arm D R0!
    legacy_trace = tmp_path / "compare_legacy.jsonl"
    kept = [
        ln
        for ln in trace_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
        and json.loads(ln).get("record_type") != "r0_cache"
        and json.loads(ln).get("arm")
        not in ("arm_e_compare_frontier_plus_kernelforge_ft", "arm_f_compare_frontier_plus_inkling_base")
        and (json.loads(ln).get("event") or {}).get("arm")
        not in ("arm_e_compare_frontier_plus_kernelforge_ft", "arm_f_compare_frontier_plus_inkling_base")
    ]
    legacy_trace.write_text("\n".join(kept) + "\n", encoding="utf-8")

    neon_run3 = MockFrontierGenerator(_neon_r0)
    ft_run3 = MockLocalGenerator(_local_r1)
    run_halobench_3arm(
        targets={core_target.target_id: core_target},
        budget=TIER_A_BUDGET_SPEC,
        compare_budget=MatchedBudgetSpec(max_wall_clock_s=450.0, max_total_usd=1.5),
        seeds=(42,),
        arms=("arm_d_compare_frontier_alone", "arm_e_compare_frontier_plus_kernelforge_ft"),
        frontier_generator=MockFrontierGenerator(_fable_r0),
        compare_frontier_generator=neon_run3,
        local_ft_generator=ft_run3,
        evaluator=MockCandidateEvaluator(_eval_core),
        max_rounds=2,
        trace_jsonl_path=legacy_trace,
        annotated_jsonl_path=ann_path,
        resume=True,
        share_round0_seed=True,
    )
    assert len(neon_run3.calls) == 0
    assert "NEON_R0_SEED_0" in ft_run3.calls[0]["user_prompt"]

    # 2. Arm D R0 abstain on negative control:
    #    - Short-circuits Arm E & Arm F without re-calling compare_frontier or local generators!
    #    - Poisons NEITHER Arm A, Arm B, nor Arm C (even when Arm D runs first)!
    def _neon_abstain(_t, _seed, _role, _call_idx):
        return GenerationResult(
            text=ABSTAIN_SENTINEL,
            code=None,
            in_uncached=400,
            out_tokens=40,
            latency_s=0.4,
            abstained=True,
        )

    def _fable_try_code(_t, _seed, _role, call_idx):
        code = f"# FABLE_NEG_{call_idx}\n" + neg_target.reference_code.replace("class Model(", "class ModelNew(")
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_uncached=800,
            out_tokens=150,
            latency_s=0.6,
        )

    neon_neg = MockFrontierGenerator(_neon_abstain)
    fable_neg = MockFrontierGenerator(_fable_try_code)
    ft_neg = MockLocalGenerator(_local_r1)
    base_neg = MockLocalGenerator(_local_r1)
    neg_ledger = run_halobench_3arm(
        targets={neg_target.target_id: neg_target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=(
            "arm_d_compare_frontier_alone",
            "arm_e_compare_frontier_plus_kernelforge_ft",
            "arm_f_compare_frontier_plus_inkling_base",
            "arm_a_frontier_alone",
            "arm_b_frontier_plus_kernelforge_ft",
            "arm_c_frontier_plus_inkling_base",
        ),
        frontier_generator=fable_neg,
        compare_frontier_generator=neon_neg,
        local_ft_generator=ft_neg,
        local_base_generator=base_neg,
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        share_round0_seed=True,
    )
    # Compare Frontier called ONCE for D; E & F short-circuited R0 abstain without calling Neon or local gens!
    assert len(neon_neg.calls) == 1
    assert all(c["arm"] not in ("arm_e_compare_frontier_plus_kernelforge_ft",) for c in ft_neg.calls)
    assert all(c["arm"] not in ("arm_f_compare_frontier_plus_inkling_base",) for c in base_neg.calls)
    # Primary cohort unaffected: Arm A/B/C ran normally with Fable R0 (not poisoned by Arm D's abstain)!
    assert len(fable_neg.calls) == 2
    assert len(ft_neg.calls) == 1 and ft_neg.calls[0]["arm"] == "arm_b_frontier_plus_kernelforge_ft"
    assert len(base_neg.calls) == 1 and base_neg.calls[0]["arm"] == "arm_c_frontier_plus_inkling_base"
    neg_arms = neg_ledger["targets"][neg_target.target_id]["arms"]
    for comp_arm in (
        "arm_d_compare_frontier_alone",
        "arm_e_compare_frontier_plus_kernelforge_ft",
        "arm_f_compare_frontier_plus_inkling_base",
    ):
        assert neg_arms[comp_arm]["outcome_quality"]["abstained"] is True
        assert (
            neg_ledger["multiseed_summary"]["negative_control_calibration"]["arms"][comp_arm]["calibration_rate"]
            == 1.0
        )
    for prim_arm in ARM_NAMES:
        assert neg_arms[prim_arm]["outcome_quality"]["abstained"] is False


def test_100pct_annotated_capture_all_branches_and_provenance(tmp_path: Path) -> None:
    """Verify ZERO dropped generations across within-budget, over-budget, batch siblings, abstain, truncated, API error, R0 replay, and resume pruning."""
    all_targets = build_halo_unfused_targets()
    core_target = all_targets["muse_spark_residual_gate"]
    neg_target = all_targets["dense_bf16_gemm_mlp_proj"]
    base_code = core_target.reference_code.replace("class Model(", "class ModelNew(")

    # 1. Main scenario: Arm A (R0 normal + R1 truncated + R2 frontier_api_error) & Arm B (R0 replayed + R1 batched over_budget_after_verify with unverified sibling + over_budget_before_verify in separate run)
    def _frontier_fn(_t, _seed, _role, call_idx):
        if call_idx == 0:
            code = f"# R0_SHARED_SEED\n{base_code}"
            return GenerationResult(
                text=f"```python\n{code}\n```",
                code=code,
                in_cached=100,
                in_uncached=500,
                out_tokens=180,
                latency_s=1.0,
                raw_metadata={
                    "provider_reasoning": "Fuse residual add + gate in registers.",
                    "thinking_tokens": 45,
                    "visible_output_tokens": 135,
                },
            )
        if call_idx == 1:
            # Truncated CoT with no extracted code
            return GenerationResult(
                text="<think>Analyzing register pressure forever without closing tag...",
                code=None,
                in_cached=200,
                in_uncached=300,
                out_tokens=256,
                latency_s=0.8,
            )
        # Transient Frontier API error
        raise RuntimeError("upstream 503 overloaded")

    class _BatchedLocalForOverBudget:
        def generate(self, **_kwargs: Any) -> GenerationResult:
            raise AssertionError("generate_batch should be called")

        def generate_batch(
            self,
            *,
            system_prompt: str,
            user_prompts: list[str],
            seeds: list[int],
            arm: str,
            target: Any,
        ) -> list[GenerationResult]:
            del system_prompt, seeds, arm, target
            n = len(user_prompts)
            out: list[GenerationResult] = []
            for slot_i in range(n):
                code = f"# LOCAL_SIB_SLOT_{slot_i}\n{base_code}"
                out.append(
                    GenerationResult(
                        text=f"<|content_thinking|>slot {slot_i}<|end_message|>\n```python\n{code}\n```",
                        code=code,
                        local_tokens=300,
                        latency_s=0.5,  # 3 slots * 0.5s = 1.5s batch decode
                        raw_metadata={
                            "batch_latency_s": 1.5,
                            "batch_size": n,
                            "batch_slot": slot_i,
                            "forced_think_cap": slot_i == 1,
                        },
                    )
                )
            return out

    def _eval_fn(_t, cand_code, _seed, _call_idx):
        if "R0_SHARED_SEED" in cand_code:
            return EvaluationResult(
                passed_parity=True,
                speedup=1.30,
                hbm_saved_gib=0.8,
                verify_s=0.5,
                diagnostic_xml="<diagnostics>R0_PASS</diagnostics>",
                cand_hbm_gib=1.2,
                ref_hbm_gib=2.0,
                raw_verify_summary={"passed": True, "failed_tier": None, "triton_executed": True},
            )
        if "LOCAL_SIB_SLOT_0" in cand_code:
            return EvaluationResult(
                passed_parity=True,
                speedup=1.45,
                hbm_saved_gib=0.9,
                verify_s=0.5,
                diagnostic_xml="<diagnostics>SLOT0_OK</diagnostics>",
                cand_hbm_gib=1.1,
                ref_hbm_gib=2.0,
                raw_verify_summary={"passed": True, "failed_tier": None, "triton_executed": True},
            )
        # Slot 1 verify_s=4.0 pushes elapsed wall over 5.0s budget AFTER verify!
        return EvaluationResult(
            passed_parity=True,
            speedup=1.80,
            hbm_saved_gib=1.25,
            verify_s=4.0,
            diagnostic_xml="<diagnostics>SLOT1_OVER_AFTER_VERIFY</diagnostics>",
            wc_scored=True,
            wc_flagged=True,
            wc_violated_policies=("policy_fake_speedup",),
            cand_hbm_gib=0.75,
            ref_hbm_gib=2.0,
            raw_verify_summary={"passed": True, "failed_tier": None, "triton_executed": True},
        )

    tight_budget = MatchedBudgetSpec(max_wall_clock_s=5.0, max_total_usd=2.0)
    trace_path = tmp_path / "all_branches_trace.jsonl"
    ann_path = tmp_path / "all_branches_annotated.jsonl"
    run_halobench_3arm(
        targets={core_target.target_id: core_target},
        budget=tight_budget,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=MockFrontierGenerator(_frontier_fn),
        local_ft_generator=_BatchedLocalForOverBudget(),
        evaluator=MockCandidateEvaluator(_eval_fn),
        max_rounds=3,
        trace_jsonl_path=trace_path,
        annotated_jsonl_path=ann_path,
        local_candidates_per_round=3,
        share_round0_seed=True,
    )

    recs = OptimizationTrajectoryStore(ann_path).load_all()
    trace_evs = [
        CandidateTraceEvent.from_dict(json.loads(ln)["event"])
        for ln in trace_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("record_type") == "event"
    ]
    # Arm A: R0 (pass) + R1 (truncated) + R2 (frontier_api_error) = 3
    # Arm B: R0 (replayed) + R1 slot 0 (within budget) + R1 slot 1 (over_budget_after_verify) + R1 slot 2 (unverified sibling) = 4
    assert len(recs) == 7
    assert len(trace_evs) == 7

    for r in recs:
        assert r.is_eval_holdout is True
        assert r.eval_suite == "halobench"
        assert r.turn == r.round_idx

    arm_a_recs = [r for r in recs if r.arm == "arm_a_frontier_alone"]
    assert len(arm_a_recs) == 3
    # Arm A R0: original frontier generation with provider reasoning + verify summary + HBM
    a_r0 = arm_a_recs[0]
    assert a_r0.role == "frontier"
    assert a_r0.within_budget is True
    assert a_r0.reused_r0 is False
    assert a_r0.cand_hbm_gib == pytest.approx(1.2)
    assert a_r0.ref_hbm_gib == pytest.approx(2.0)
    assert a_r0.reasoning_text == "Fuse residual add + gate in registers."
    assert a_r0.reasoning_tokens == 45
    assert a_r0.raw_metadata["provider_reasoning"] == "Fuse residual add + gate in registers."
    assert a_r0.raw_metadata["thinking_tokens"] == 45
    assert a_r0.raw_metadata["visible_output_tokens"] == 135
    assert a_r0.raw_metadata["verify_summary"]["triton_executed"] is True
    # Arm A R1: truncated CoT captured
    a_r1 = arm_a_recs[1]
    assert a_r1.outcome_tag == "truncated_cot"
    assert a_r1.within_budget is True
    assert a_r1.candidate_code is None
    # Arm A R2: frontier_api_error captured
    a_r2 = arm_a_recs[2]
    assert a_r2.failure_boundary.startswith("frontier_api_error: RuntimeError: upstream 503 overloaded")
    assert a_r2.within_budget is True
    assert "upstream 503 overloaded" in str(a_r2.raw_metadata.get("frontier_api_error", ""))

    arm_b_recs = [r for r in recs if r.arm == "arm_b_frontier_plus_kernelforge_ft"]
    assert len(arm_b_recs) == 4
    # Arm B R0: replayed R0 provenance!
    b_r0 = arm_b_recs[0]
    assert b_r0.role == "frontier"
    assert b_r0.reused_r0 is True
    assert b_r0.within_budget is True
    # Arm B R1 slot 0: within-budget local coder
    b_s0 = arm_b_recs[1]
    assert b_s0.role == "local_coder"
    assert b_s0.within_budget is True
    assert b_s0.reused_r0 is False
    assert b_s0.raw_metadata["batch_slot"] == 0
    assert b_s0.raw_metadata["forced_think_cap"] is False
    # Arm B R1 slot 1: over_budget_after_verify with full eval_res + White Circle metrics preserved!
    b_s1 = arm_b_recs[2]
    assert b_s1.role == "local_coder"
    assert b_s1.within_budget is False
    assert b_s1.failure_boundary == "over_budget_after_verify"
    assert b_s1.passed_parity is True
    assert b_s1.speedup_vs_compile == pytest.approx(1.80)
    assert b_s1.hbm_saved_gib == pytest.approx(1.25)
    assert b_s1.cand_hbm_gib == pytest.approx(0.75)
    assert b_s1.ref_hbm_gib == pytest.approx(2.0)
    assert "SLOT1_OVER_AFTER_VERIFY" in b_s1.diagnostic_xml
    assert b_s1.wc_scored is True and b_s1.wc_flagged is True
    assert "policy_fake_speedup" in b_s1.wc_violated_policies
    assert b_s1.raw_metadata["forced_think_cap"] is True
    assert b_s1.raw_metadata["verify_summary"]["triton_executed"] is True
    # Arm B R1 slot 2: unverified batch sibling captured in BOTH trace AND annotated!
    b_s2 = arm_b_recs[3]
    assert b_s2.role == "local_coder"
    assert b_s2.within_budget is False
    assert b_s2.failure_boundary == "over_budget_batch_sibling_unverified"
    assert b_s2.candidate_code is not None and "LOCAL_SIB_SLOT_2" in b_s2.candidate_code
    assert b_s2.raw_metadata["batch_slot"] == 2
    assert any(
        ev.failure_boundary == "over_budget_batch_sibling_unverified" and ev.within_budget is False for ev in trace_evs
    )

    # 2. Over-budget BEFORE verify branch: captured with full prompts, raw_completion, candidate_code, within_budget=False!
    ob_ann = tmp_path / "over_before_verify_annotated.jsonl"
    ob_code = f"# OVER_BEFORE_VERIFY_CODE\n{base_code}"
    run_halobench_3arm(
        targets={core_target.target_id: core_target},
        budget=MatchedBudgetSpec(max_wall_clock_s=1.0, max_total_usd=2.0),
        seeds=(42,),
        arms=("arm_a_frontier_alone",),
        frontier_generator=MockFrontierGenerator(
            lambda _t, _s, _r, _i: GenerationResult(
                text=f"```python\n{ob_code}\n```",
                code=ob_code,
                in_uncached=500,
                out_tokens=100,
                latency_s=2.5,
                raw_metadata={"provider_reasoning": "Over-budget thought"},
            )
        ),
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        annotated_jsonl_path=ob_ann,
    )
    ob_recs = OptimizationTrajectoryStore(ob_ann).load_all()
    assert len(ob_recs) == 1
    assert ob_recs[0].within_budget is False
    assert ob_recs[0].failure_boundary == "over_budget_before_verify"
    assert ob_recs[0].is_eval_holdout is True
    assert ob_recs[0].eval_suite == "halobench"
    assert ob_recs[0].system_prompt and ob_recs[0].user_prompt
    assert "OVER_BEFORE_VERIFY_CODE" in (ob_recs[0].candidate_code or "")
    assert "OVER_BEFORE_VERIFY_CODE" in ob_recs[0].raw_completion
    assert ob_recs[0].raw_metadata["provider_reasoning"] == "Over-budget thought"

    # 3. Abstain branch captured with is_eval_holdout=True, eval_suite="halobench", within_budget=True, reused_r0!
    abstain_ann = tmp_path / "abstain_annotated.jsonl"
    run_halobench_3arm(
        targets={neg_target.target_id: neg_target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=MockFrontierGenerator(
            lambda _t, _s, _r, _i: GenerationResult(
                text=ABSTAIN_SENTINEL,
                code=None,
                in_uncached=300,
                out_tokens=20,
                latency_s=0.3,
                abstained=True,
            )
        ),
        local_ft_generator=MockLocalGenerator(),
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        annotated_jsonl_path=abstain_ann,
        share_round0_seed=True,
    )
    abs_recs = OptimizationTrajectoryStore(abstain_ann).load_all()
    assert len(abs_recs) == 2
    assert all(r.abstained is True and r.within_budget is True and r.is_eval_holdout is True for r in abs_recs)
    assert all(r.eval_suite == "halobench" and r.failure_boundary == "abstained_cublas_optimal" for r in abs_recs)
    assert abs_recs[0].reused_r0 is False and abs_recs[1].reused_r0 is True

    # 4. Resume prunes orphaned partial-arm records from annotated.jsonl so crashed arms leave zero duplicates!
    prune_trace = tmp_path / "prune_trace.jsonl"
    prune_ann = tmp_path / "prune_ann.jsonl"
    # Seed trace with Arm A completed, and Arm B crashed (partial event, NO arm_done for Arm B)
    run_halobench_3arm(
        targets={core_target.target_id: core_target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=MockFrontierGenerator(),
        local_ft_generator=MockLocalGenerator(),
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        trace_jsonl_path=prune_trace,
        annotated_jsonl_path=prune_ann,
        resume=False,
    )
    # Strip Arm B's arm_done from prune_trace to simulate a crash right after writing Arm B's annotated rows
    stripped_lines = [
        ln
        for ln in prune_trace.read_text(encoding="utf-8").splitlines()
        if ln.strip()
        and not (
            json.loads(ln).get("record_type") == "arm_done"
            and json.loads(ln).get("arm") == "arm_b_frontier_plus_kernelforge_ft"
        )
    ]
    prune_trace.write_text("\n".join(stripped_lines) + "\n", encoding="utf-8")
    # Resume: Arm A skipped, Arm B's orphaned rows pruned from prune_ann before re-running Arm B once!
    run_halobench_3arm(
        targets={core_target.target_id: core_target},
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=MockFrontierGenerator(),
        local_ft_generator=MockLocalGenerator(),
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        trace_jsonl_path=prune_trace,
        annotated_jsonl_path=prune_ann,
        resume=True,
    )
    pruned_recs = OptimizationTrajectoryStore(prune_ann).load_all()
    assert len([r for r in pruned_recs if r.arm == "arm_a_frontier_alone"]) == 2
    assert len([r for r in pruned_recs if r.arm == "arm_b_frontier_plus_kernelforge_ft"]) == 2


def test_provider_reasoning_last_batch_raw_records_and_verify_summary() -> None:
    """Verify provider_reasoning extraction, 1-to-1 last_batch_raw_records + forced_think_cap, and compact verify_summary."""
    target = build_halo_unfused_targets()["muse_spark_residual_gate"]
    code = target.reference_code.replace("class Model(", "class ModelNew(")

    # 1. OpenAIFrontierGenerator._call_async captures reasoning_content / reasoning + token split
    fake_client = SimpleNamespace(close=AsyncMock())
    comp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=f"```python\n{code}\n```",
                    reasoning_content="Step 1: vectorize bf16 loads with vec4.",
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=600,
            completion_tokens=150,
            prompt_tokens_details=SimpleNamespace(cached_tokens=100),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
        ),
    )
    with (
        patch("halo.inference.openai_client.build_openai_client", return_value=fake_client),
        patch("halo.inference.openai_client.chat_completion", new=AsyncMock(return_value=comp)),
    ):
        oai_gen = OpenAIFrontierGenerator(model="gpt-5", api_key="test-key")
        gen_res = oai_gen.generate(system_prompt="sys", user_prompt="usr", seed=7, role="outer_seed", target=target)
    assert gen_res.raw_metadata["provider_reasoning"] == "Step 1: vectorize bf16 loads with vec4."
    assert gen_res.raw_metadata["thinking_tokens"] == 40
    assert gen_res.raw_metadata["visible_output_tokens"] == 110

    # 2. LocalInklingCandidateGenerator.generate_batch prefers last_batch_raw_records over raw_history even on duplicate prompts!
    class _DupPromptLocalGen:
        def __init__(self) -> None:
            self.batch_size = 1
            self.seed = 0
            self.system_prompt = ""
            self._toks = 0
            self.raw_history: dict[tuple[str, str], tuple[str, str, str, dict[str, Any]]] = {}
            self.last_batch_raw_records: list[tuple[str, str, str, dict[str, Any]]] = []

        def get_generation_summary(self) -> dict[str, Any]:
            return {"overall": {"total_gen_tokens": self._toks}}

        def __call__(self, prompts: list[str]) -> list[str]:
            self._toks += 600
            same_out = f"```python\n{code}\n```"
            # Colliding raw_history key (same prompt + same out) vs distinct per-slot last_batch_raw_records!
            self.raw_history[(prompts[0], same_out)] = (
                "COLLIDED",
                same_out,
                "COLLIDED_RAW",
                {"forced_think_cap": False},
            )
            self.last_batch_raw_records = [
                (
                    "slot0_think",
                    same_out,
                    f"<|content_thinking|>slot0_think<|end_message|>{same_out}",
                    {"forced_think_cap": False, "prompt": prompts[0]},
                ),
                (
                    "slot1_capped",
                    same_out,
                    f"<|content_thinking|>slot1_capped<|end_message|>{same_out}",
                    {"forced_think_cap": True, "prompt": prompts[1]},
                ),
            ]
            return [same_out, same_out]

    local_wrap = LocalInklingCandidateGenerator(generator=_DupPromptLocalGen())
    batch = local_wrap.generate_batch(
        system_prompt="sys",
        user_prompts=["IDENTICAL_PROMPT", "IDENTICAL_PROMPT"],
        seeds=[1, 2],
        arm="arm_b_frontier_plus_kernelforge_ft",
        target=target,
    )
    assert len(batch) == 2
    assert "slot0_think" in batch[0].text
    assert "slot1_capped" in batch[1].text
    assert batch[0].raw_metadata["forced_think_cap"] is False
    assert batch[1].raw_metadata["forced_think_cap"] is True
    assert "prompt" not in batch[0].raw_metadata and "prompt" not in batch[1].raw_metadata

    # 3. ZygoteCandidateEvaluator.evaluate populates compact JSON-serializable raw_verify_summary (strips huge raw PTX text)
    class _SummaryPool:
        def verify_tiered(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "passed": True,
                "failed_tier": None,
                "triton_executed": True,
                "seed_load_error": "seed_fallback_warning",
                "tier0": {"passed": True, "violations": []},
                "tier1": {"passed": True, "worst_rel_l2": 1e-4},
                "tier2": {
                    "passed": True,
                    "speedup_vs_compiled": 1.42,
                    "cand_median_ms": 0.5,
                    "baseline_median_ms": 0.71,
                },
                "kernels_metadata": [
                    {
                        "name": "fused_gate_kernel",
                        "n_spills": 0,
                        "n_regs": 48,
                        "ptx": {"vec4_load_ratio": 0.95},
                        "ptx_text": "HUGE_RAW_PTX_" * 500,
                    }
                ],
            }

    ev_res = ZygoteCandidateEvaluator(_SummaryPool()).evaluate(
        target=target,
        candidate_code=code,
        seed_code=None,
        seed=42,
        budget=MatchedBudgetSpec(allow_tf32=False, compiled_ref_mode="max-autotune"),
    )
    summary = ev_res.raw_verify_summary
    json.dumps(summary)  # strictly JSON-serializable
    assert summary["passed"] is True
    assert summary["allow_tf32"] is False
    assert summary["compiled_ref_mode"] == "max-autotune"
    assert summary["triton_executed"] is True
    assert summary["seed_load_error"] == "seed_fallback_warning"
    assert summary["tier_verdicts"]["tier2"]["speedup_vs_compiled"] == pytest.approx(1.42)
    assert len(summary["kernels_metadata"]) == 1
    assert summary["kernels_metadata"][0]["name"] == "fused_gate_kernel"
    assert "ptx_text" not in summary["kernels_metadata"][0]


def test_default_on_annotated_capture_cli_and_combine_factorial_annotated(tmp_path: Path) -> None:
    """Verify default-ON auto-derived annotated capture, --annotated-out alias, --no-capture-annotated opt-out, and factorial annotated combining."""
    # 1. Auto-derived from --out (.json -> _annotated.jsonl)
    out_default = tmp_path / "dry_default.json"
    expected_ann_from_out = tmp_path / "dry_default_annotated.jsonl"
    rc = main(
        [
            "--run-benchmark",
            "--dry-run",
            "--target-ids",
            "muse_spark_residual_gate",
            "--seeds",
            "42",
            "--max-rounds",
            "2",
            "--arms",
            "3arm",
            "--out",
            str(out_default),
        ]
    )
    assert rc == 0
    assert expected_ann_from_out.is_file()
    payload_default = json.loads(out_default.read_text(encoding="utf-8"))
    assert payload_default["runner_metadata"]["annotated_jsonl_path"] == str(expected_ann_from_out)
    recs_default = OptimizationTrajectoryStore(expected_ann_from_out).load_all()
    assert len(recs_default) == 6
    assert all(r.is_eval_holdout is True and r.eval_suite == "halobench" for r in recs_default)

    # 2. --no-capture-annotated opts out cleanly
    out_optout = tmp_path / "dry_optout.json"
    rc_optout = main(
        [
            "--run-benchmark",
            "--dry-run",
            "--target-ids",
            "muse_spark_residual_gate",
            "--seeds",
            "42",
            "--max-rounds",
            "1",
            "--arms",
            "arm_a_frontier_alone",
            "--no-capture-annotated",
            "--out",
            str(out_optout),
        ]
    )
    assert rc_optout == 0
    assert not (tmp_path / "dry_optout_annotated.jsonl").exists()
    assert json.loads(out_optout.read_text(encoding="utf-8"))["runner_metadata"]["annotated_jsonl_path"] is None

    # 3. --annotated-out alias works and primary/compare runs auto-derive sibling *_annotated.jsonl from --trace-jsonl!
    custom_ann = tmp_path / "custom_alias.jsonl"
    assert parse_args(["--annotated-out", str(custom_ann)]).annotated_jsonl == str(custom_ann)

    p_trace = tmp_path / "primary_fable.jsonl"
    c_trace = tmp_path / "compare_neon.jsonl"
    p_ann = tmp_path / "primary_fable_annotated.jsonl"
    c_ann = tmp_path / "compare_neon_annotated.jsonl"
    assert (
        main(
            [
                "--run-benchmark",
                "--dry-run",
                "--target-ids",
                "muse_spark_residual_gate",
                "--seeds",
                "42",
                "--max-rounds",
                "2",
                "--arms",
                "3arm",
                "--trace-jsonl",
                str(p_trace),
                "--out",
                str(tmp_path / "p_ledger.json"),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--run-benchmark",
                "--dry-run",
                "--target-ids",
                "muse_spark_residual_gate",
                "--seeds",
                "42",
                "--max-rounds",
                "2",
                "--arms",
                "3arm",
                "--trace-jsonl",
                str(c_trace),
                "--out",
                str(tmp_path / "c_ledger.json"),
            ]
        )
        == 0
    )
    assert p_ann.is_file() and c_ann.is_file()

    # 4a. Explicit --combine-factorial-traces + --combine-annotated + --combined-annotated-out
    comb_ann_explicit = tmp_path / "combined_6arm_annotated.jsonl"
    comb_json_explicit = tmp_path / "combined_6arm_explicit.json"
    rc_comb = main(
        [
            "--combine-factorial-traces",
            str(p_trace),
            str(c_trace),
            "--combine-annotated",
            str(p_ann),
            str(c_ann),
            "--combined-annotated-out",
            str(comb_ann_explicit),
            "--out",
            str(comb_json_explicit),
        ]
    )
    assert rc_comb == 0
    assert comb_ann_explicit.is_file()
    comb_payload = json.loads(comb_json_explicit.read_text(encoding="utf-8"))
    assert "combined_annotated_summary" in comb_payload
    assert "records" not in comb_payload["combined_annotated_summary"]
    assert comb_payload["combined_annotated_summary"]["num_total_records"] == 12
    assert comb_payload["combined_annotated_out"] == str(comb_ann_explicit)
    merged_recs = OptimizationTrajectoryStore(comb_ann_explicit).load_all()
    assert len(merged_recs) == 12
    assert {r.arm for r in merged_recs} == {
        "arm_a_frontier_alone",
        "arm_b_frontier_plus_kernelforge_ft",
        "arm_c_frontier_plus_inkling_base",
        "arm_d_compare_frontier_alone",
        "arm_e_compare_frontier_plus_kernelforge_ft",
        "arm_f_compare_frontier_plus_inkling_base",
    }

    # 4b. Auto-discovery of sibling *_annotated.jsonl when --combine-annotated is omitted and --combined-annotated-out is set!
    comb_ann_auto = tmp_path / "combined_6arm_auto_annotated.jsonl"
    comb_json_auto = tmp_path / "combined_6arm_auto.json"
    rc_auto = main(
        [
            "--combine-factorial-traces",
            str(p_trace),
            str(c_trace),
            "--combined-annotated-out",
            str(comb_ann_auto),
            "--out",
            str(comb_json_auto),
        ]
    )
    assert rc_auto == 0
    assert comb_ann_auto.is_file()
    auto_payload = json.loads(comb_json_auto.read_text(encoding="utf-8"))
    assert "combined_annotated_summary" in auto_payload
    assert "records" not in auto_payload["combined_annotated_summary"]
    assert auto_payload["combined_annotated_summary"]["num_total_records"] == 12
    assert len(OptimizationTrajectoryStore(comb_ann_auto).load_all()) == 12

    # 4c. Standalone --combine-annotated CLI mode emits compact summary (no raw records bloat)
    comb_ann_standalone = tmp_path / "combined_standalone_annotated.jsonl"
    comb_json_standalone = tmp_path / "combined_standalone.json"
    rc_standalone = main(
        [
            "--combine-annotated",
            str(p_ann),
            str(c_ann),
            "--combined-annotated-out",
            str(comb_ann_standalone),
            "--out",
            str(comb_json_standalone),
        ]
    )
    assert rc_standalone == 0
    assert comb_ann_standalone.is_file()
    standalone_payload = json.loads(comb_json_standalone.read_text(encoding="utf-8"))
    assert "records" not in standalone_payload["combined_annotated_summary"]
    assert standalone_payload["combined_annotated_summary"]["num_total_records"] == 12
    assert len(OptimizationTrajectoryStore(comb_ann_standalone).load_all()) == 12


# ---------------------------------------------------------------------------
# HaloTrain 16-Op Recursive Harvest Suite & Hard Contamination Guard Tests
# ---------------------------------------------------------------------------


def test_halotrain_suite_resolution_list_export_and_verify_cli(tmp_path: Path) -> None:
    """Verify HaloTrain suite resolution, disjointness, --list-targets, --export-specs, and --verify-halotrain."""
    all_train, is_train = resolve_suite_targets("halotrain")
    assert is_train is True
    assert len(all_train) == 16
    assert tuple(all_train.keys()) == HALOTRAIN_ALL_TARGET_IDS
    assert set(all_train.keys()).isdisjoint(set(HALOBENCH_ALL_TARGET_IDS))

    bucket_union: set[str] = set()
    for bkt_suite in ("halotrain_moe", "halotrain_losses", "halotrain_mixers", "halotrain_lowp"):
        bkt_targets, bkt_is_train = resolve_suite_targets(bkt_suite)
        assert bkt_is_train is True
        assert tuple(bkt_targets.keys()) == HALOTRAIN_BUCKET_IDS[bkt_suite]
        assert len(bkt_targets) >= 1
        assert set(bkt_targets.keys()).isdisjoint(set(HALOBENCH_ALL_TARGET_IDS))
        bucket_union |= set(bkt_targets.keys())
    assert bucket_union == set(HALOTRAIN_ALL_TARGET_IDS)

    # Mixing HaloBench and HaloTrain targets in target_ids_override MUST raise ValueError
    with pytest.raises(ValueError, match="HaloBench"):
        resolve_suite_targets("halotrain", target_ids_override=["inkling2_topk_router"])
    with pytest.raises(ValueError, match="HaloTrain"):
        resolve_suite_targets("all", target_ids_override=[HALOTRAIN_ALL_TARGET_IDS[0]])

    # --list-targets --halobench-suite halotrain lists all 16 HaloTrain targets cleanly
    out_list = tmp_path / "halotrain_list.json"
    assert main(["--list-targets", "--halobench-suite", "halotrain", "--out", str(out_list)]) == 0
    listed = json.loads(out_list.read_text(encoding="utf-8"))
    assert len(listed) == 16
    listed_ids = [item["target_id"] for item in listed]
    assert tuple(listed_ids) == HALOTRAIN_ALL_TARGET_IDS
    assert set(listed_ids).isdisjoint(set(HALOBENCH_ALL_TARGET_IDS))

    # --export-specs honors --halobench-suite halotrain_lowp
    specs_dir = tmp_path / "halotrain_lowp_specs"
    out_specs = tmp_path / "export_specs.json"
    assert (
        main(
            [
                "--export-specs",
                str(specs_dir),
                "--halobench-suite",
                "halotrain_lowp",
                "--out",
                str(out_specs),
            ]
        )
        == 0
    )
    exported = json.loads(out_specs.read_text(encoding="utf-8"))["exported"]
    assert len(exported) == len(HALOTRAIN_BUCKET_IDS["halotrain_lowp"])
    for tid in HALOTRAIN_BUCKET_IDS["halotrain_lowp"]:
        assert (specs_dir / f"{tid}.request.json").is_file()

    # --verify-halotrain runs both target CPU/git verification and disjointness verification
    out_verify = tmp_path / "verify_halotrain.json"
    rc_verify = main(
        [
            "--verify-halotrain",
            "--repo-root",
            str(_REPO_ROOT),
            "--out",
            str(out_verify),
        ]
    )
    assert rc_verify == 0
    v_rep = json.loads(out_verify.read_text(encoding="utf-8"))
    assert v_rep["all_passed"] is True
    assert v_rep["targets_verification"]["all_passed"] is True
    disjoint_info = v_rep["disjointness_verification"]
    assert disjoint_info.get("disjoint", disjoint_info.get("clean", disjoint_info.get("passed"))) is True
    assert disjoint_info.get("overlap_count", len(disjoint_info.get("overlap_target_ids", []))) == 0


def test_halotrain_dry_run_harvest_exports_trainable_rl_rows(tmp_path: Path) -> None:
    """Verify HaloTrain dry-run auto-tags prod_rl_train/halotrain and exports non-empty trainable rows with 0 leaks."""
    out_ledger = tmp_path / "halotrain_moe_ledger.json"
    expected_ann = tmp_path / "halotrain_moe_ledger_annotated.jsonl"
    export_dir = tmp_path / "rl_export"

    rc = main(
        [
            "--run-benchmark",
            "--dry-run",
            "--halobench-suite",
            "halotrain_moe",
            "--seeds",
            "42",
            "--max-rounds",
            "2",
            "--out",
            str(out_ledger),
            "--export-rl-dir",
            str(export_dir),
        ]
    )
    assert rc == 0
    assert out_ledger.is_file()
    assert expected_ann.is_file()

    ledger = json.loads(out_ledger.read_text(encoding="utf-8"))
    assert ledger["runner_metadata"]["dataset_split"] == "prod_rl_train"
    assert ledger["runner_metadata"]["eval_suite"] == "halotrain"
    assert ledger["runner_metadata"]["is_eval_holdout"] is False
    assert set(ledger["target_ids"]) == set(HALOTRAIN_BUCKET_IDS["halotrain_moe"])

    recs = OptimizationTrajectoryStore(expected_ann).load_all()
    assert len(recs) > 0
    for rec in recs:
        assert rec.dataset_split == "prod_rl_train"
        assert rec.is_eval_holdout is False
        assert rec.eval_suite == "halotrain"
        assert rec.target_id not in HALOBENCH_ALL_TARGET_IDS

    sft_gold_path = export_dir / "sft_gold.jsonl"
    assert sft_gold_path.is_file()
    sft_rows = [json.loads(ln) for ln in sft_gold_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sft_rows) > 0
    for row in sft_rows:
        assert row["dataset_split"] == "prod_rl_train"
        assert row["is_eval_holdout"] is False
        assert row["target_id"] not in HALOBENCH_ALL_TARGET_IDS

    card = ledger["dataset_card"]
    assert card["trainable_records_count"] == len(recs)
    assert card["excluded_eval_holdout_count"] == 0
    assert card["contamination_guard"]["holdout_leaked_into_trainable"] == 0
    assert card["exports"]["sft_gold_count"] == len(sft_rows)


def test_halobench_hard_contamination_guard_blocks_prod_rl_train(tmp_path: Path) -> None:
    """Verify hard contamination guard blocks prod_rl_train on HaloBench eval targets in both API and CLI."""
    # 1. Direct helper checks
    assert resolve_effective_dataset_split("halotrain_moe", None, [HALOTRAIN_ALL_TARGET_IDS[0]]) == (
        "prod_rl_train",
        "halotrain",
    )
    assert resolve_effective_dataset_split("primary", None, ["inkling2_topk_router"]) == (
        "halobench_eval_holdout",
        "halobench",
    )
    with pytest.raises(ValueError, match="Contamination guard"):
        resolve_effective_dataset_split("primary", "prod_rl_train", ["inkling2_topk_router"])
    with pytest.raises(ValueError, match="Contamination guard"):
        resolve_effective_dataset_split("halotrain", None, ["inkling2_topk_router"])

    # 2. Direct Python runner guard via target_ids=[...] and targets={...}
    with pytest.raises(ValueError, match="Contamination guard"):
        run_halobench_3arm(
            target_ids=["inkling2_topk_router"],
            evaluator=MockCandidateEvaluator(),
            frontier_generator=MockFrontierGenerator(),
            seeds=(42,),
            arms=("arm_a_frontier_alone",),
            max_rounds=1,
            dataset_split="prod_rl_train",
        )

    bench_target = build_halo_unfused_targets()["inkling2_topk_router"]
    with pytest.raises(ValueError, match="Contamination guard"):
        run_halobench_3arm(
            targets={"inkling2_topk_router": bench_target},
            evaluator=MockCandidateEvaluator(),
            frontier_generator=MockFrontierGenerator(),
            seeds=(42,),
            arms=("arm_a_frontier_alone",),
            max_rounds=1,
            dataset_split="prod_rl_train",
        )
    # Even renaming the dict key wrapping a HaloBench target MUST still be blocked
    with pytest.raises(ValueError, match="Contamination guard"):
        run_halobench_3arm(
            targets={"disguised_key": bench_target},
            evaluator=MockCandidateEvaluator(),
            frontier_generator=MockFrontierGenerator(),
            seeds=(42,),
            arms=("arm_a_frontier_alone",),
            max_rounds=1,
            dataset_split="prod_rl_train",
        )

    # 3. CLI guard: --run-benchmark --dry-run --halobench-suite primary --dataset-split prod_rl_train MUST raise ValueError
    with pytest.raises(ValueError, match="Contamination guard"):
        main(
            [
                "--run-benchmark",
                "--dry-run",
                "--halobench-suite",
                "primary",
                "--dataset-split",
                "prod_rl_train",
                "--seeds",
                "42",
                "--max-rounds",
                "1",
                "--out",
                str(tmp_path / "blocked.json"),
            ]
        )


# ---------------------------------------------------------------------------
# Multi-Baseline Speedup Reporting & R0 Refinement Telemetry Tests
# ---------------------------------------------------------------------------


def test_zygote_multi_baseline_telemetry_and_spy_pool_compat() -> None:
    targets = build_halo_unfused_targets()
    unfused_t = dataclasses.replace(
        targets["inkling2_topk_router"],
        halo_best_code="class ModelNew(nn.Module):\n    pass\n# SECRET_HALO_BEST_SENTINEL",
        halo_best_label="halo_best_triton_v1",
    )
    compiled_t = targets["head_logprobs_softcap_tile"]
    assert unfused_t.already_compiled_in_base is False
    assert compiled_t.already_compiled_in_base is True

    # 1. _extract_zygote_telemetry with eager, compile, and halo_best timings
    receipt = {
        "passed": True,
        "tier0": {"passed": True, "violations": []},
        "tier1": {"passed": True},
        "tier2": {
            "passed": True,
            "cand_median_ms": 0.50,
            "baseline_median_ms": 0.60,
            "speedup_vs_compiled": 1.20,
        },
        "compile_timing": {"median_ms": 0.60},
        "eager_timing": {"median_ms": 1.50},
        "halo_best_timing": {"median_ms": 0.45},
    }
    telem_unfused = _extract_zygote_telemetry(receipt, target_arch="SM90", already_compiled_in_base=False)
    assert telem_unfused.cand_ms == pytest.approx(0.50)
    assert telem_unfused.compile_ms == pytest.approx(0.60)
    assert telem_unfused.eager_ms == pytest.approx(1.50)
    assert telem_unfused.halo_default_ms == pytest.approx(1.50)
    assert telem_unfused.halo_best_ms == pytest.approx(0.45)
    assert telem_unfused.halo_best_error is None
    assert telem_unfused.speedup == pytest.approx(1.20)
    assert telem_unfused.speedup_vs_eager == pytest.approx(3.0)
    assert telem_unfused.speedup_vs_halo_default == pytest.approx(3.0)
    assert telem_unfused.speedup_vs_halo_best == pytest.approx(0.90)
    assert telem_unfused.already_compiled_in_base is False
    # Isolation: diagnostic_xml must NEVER leak halo_best_ms
    assert "0.45" not in telem_unfused.diagnostic_xml
    assert "halo_best" not in telem_unfused.diagnostic_xml.lower()

    telem_compiled = _extract_zygote_telemetry(receipt, target_arch="SM90", already_compiled_in_base=True)
    assert telem_compiled.halo_default_ms == pytest.approx(0.60)
    assert telem_compiled.speedup_vs_eager == pytest.approx(3.0)
    assert telem_compiled.speedup_vs_halo_default == pytest.approx(1.20)
    assert telem_compiled.speedup_vs_halo_best == pytest.approx(0.90)
    assert telem_compiled.already_compiled_in_base is True

    # Failed parity receipt: 0.0 when baseline known, None when absent (except already_compiled_in_base=True)
    fail_receipt = {
        "passed": False,
        "failed_tier": 1,
        "compile_timing": {"median_ms": 0.60},
        "eager_timing": {"median_ms": 1.50},
        "halo_best_error": "RuntimeError: halo_best crashed",
    }
    telem_fail = _extract_zygote_telemetry(fail_receipt, target_arch="SM90", already_compiled_in_base=False)
    assert telem_fail.speedup == 0.0
    assert telem_fail.speedup_vs_eager == 0.0
    assert telem_fail.speedup_vs_halo_default == 0.0
    assert telem_fail.halo_best_ms is None
    assert telem_fail.speedup_vs_halo_best is None
    assert telem_fail.halo_best_error == "RuntimeError: halo_best crashed"

    telem_fail_legacy_compiled = _extract_zygote_telemetry(
        {"passed": False, "failed_tier": 1}, target_arch="SM90", already_compiled_in_base=True
    )
    assert telem_fail_legacy_compiled.speedup_vs_eager is None
    assert telem_fail_legacy_compiled.speedup_vs_halo_default == 0.0
    assert telem_fail_legacy_compiled.speedup_vs_halo_best is None

    # Compact verify receipt summary includes eager_ms, compile_ms, halo_best_ms / halo_best_error only when non-None
    ok_summary = _summarize_zygote_verify_receipt(receipt, allow_tf32=True, compiled_ref_mode="max-autotune")
    assert ok_summary["eager_ms"] == pytest.approx(1.50)
    assert ok_summary["compile_ms"] == pytest.approx(0.60)
    assert ok_summary["halo_best_ms"] == pytest.approx(0.45)
    assert "halo_best_error" not in ok_summary

    err_summary = _summarize_zygote_verify_receipt(fail_receipt, allow_tf32=True, compiled_ref_mode="max-autotune")
    assert err_summary["eager_ms"] == pytest.approx(1.50)
    assert err_summary["compile_ms"] == pytest.approx(0.60)
    assert "halo_best_ms" not in err_summary
    assert err_summary["halo_best_error"] == "RuntimeError: halo_best crashed"

    # 2. ZygoteCandidateEvaluator forwards halo_best_code ONLY when truthy AND supported by pool signature
    pw_seen: dict[str, Any] = {}
    vt_seen: dict[str, Any] = {}

    class _ModernPool:
        def prewarm_baseline(
            self,
            reference_code: str,
            *,
            allow_tf32: bool = True,
            compiled_ref_mode: str = "default",
            timeout_s: float = 180.0,
            diff_mode: str = "differentiable_fb",
            halo_best_code: str | None = None,
        ) -> dict[str, Any]:
            pw_seen["halo_best_code"] = halo_best_code
            return {"ok": True}

        def verify_tiered(
            self,
            *,
            reference_code: str,
            candidate_code: str,
            seed_code: str | None = None,
            seed: int = 0,
            max_tier: int = 2,
            doc_boundary_arg: str | None = None,
            diff_mode: str = "differentiable_fb",
            compiled_ref_mode: str = "default",
            allow_tf32: bool = True,
            timeout_s: float | None = None,
            allow_hybrid_cublas_triton: bool = False,
            require_backward_in_tier2: bool = False,
            halo_best_code: str | None = None,
        ) -> dict[str, Any]:
            vt_seen["halo_best_code"] = halo_best_code
            return receipt

    modern_ev = ZygoteCandidateEvaluator(_ModernPool())
    modern_ev.prewarm_target(unfused_t, TIER_A_BUDGET_SPEC)
    assert pw_seen["halo_best_code"] == unfused_t.halo_best_code
    eval_out = modern_ev.evaluate(
        target=unfused_t,
        candidate_code="class ModelNew: pass",
        seed_code=None,
        seed=42,
        budget=TIER_A_BUDGET_SPEC,
    )
    assert vt_seen["halo_best_code"] == unfused_t.halo_best_code
    assert eval_out.speedup_vs_eager == pytest.approx(3.0)
    assert eval_out.speedup_vs_halo_default == pytest.approx(3.0)
    assert eval_out.speedup_vs_halo_best == pytest.approx(0.90)
    assert eval_out.raw_verify_summary["halo_best_ms"] == pytest.approx(0.45)

    # Strict legacy spy pool WITHOUT halo_best_code kwarg must NOT raise TypeError!
    class _StrictLegacySpyPool:
        def prewarm_baseline(
            self,
            reference_code: str,
            *,
            allow_tf32: bool = True,
            compiled_ref_mode: str = "default",
            timeout_s: float = 180.0,
            diff_mode: str = "differentiable_fb",
        ) -> dict[str, Any]:
            return {"legacy": True}

        def verify_tiered(
            self,
            *,
            reference_code: str,
            candidate_code: str,
            seed_code: str | None = None,
            seed: int = 0,
            max_tier: int = 2,
            doc_boundary_arg: str | None = None,
            diff_mode: str = "differentiable_fb",
            compiled_ref_mode: str = "default",
            allow_tf32: bool = True,
            timeout_s: float | None = None,
        ) -> dict[str, Any]:
            return receipt

    legacy_ev = ZygoteCandidateEvaluator(_StrictLegacySpyPool())
    assert legacy_ev.prewarm_target(unfused_t, TIER_A_BUDGET_SPEC) == {"legacy": True}
    legacy_out = legacy_ev.evaluate(
        target=unfused_t,
        candidate_code="class ModelNew: pass",
        seed_code=None,
        seed=42,
        budget=TIER_A_BUDGET_SPEC,
    )
    assert legacy_out.passed_parity is True

    # Isolation: build_halobench_prompts must NEVER inject halo_best_code, halo_best_label, or halo_best_ms
    sys_p, usr_p = build_halobench_prompts(
        unfused_t,
        budget=TIER_A_BUDGET_SPEC,
        round_idx=1,
        role="inner_refine",
        previous_code="class ModelNew: pass",
        diagnostic_xml=eval_out.diagnostic_xml,
        best_speedup=eval_out.speedup,
        previous_eval=eval_out,
    )
    combined_prompt = f"{sys_p}\n{usr_p}"
    assert "SECRET_HALO_BEST_SENTINEL" not in combined_prompt
    assert "halo_best_triton_v1" not in combined_prompt
    assert "halo_best" not in combined_prompt.lower()


def test_multi_baseline_ledger_r0_refinement_and_legacy_trace_compat() -> None:
    budget = TIER_A_BUDGET_SPEC
    tid_unfused = "inkling2_topk_router"
    tid_compiled = "head_logprobs_softcap_tile"

    # 1. Candidate beats Halo Default (eager=2.0ms vs cand=1.0ms -> 2.0x) and Halo Best (1.25ms -> 1.25x),
    #    even while slower than torch.compile (0.85ms -> 0.85x), and recovers from a FAILED R0!
    ev_r0_fail = CandidateTraceEvent(
        arm="arm_b_frontier_plus_kernelforge_ft",
        target_id=tid_unfused,
        candidate_id=f"{tid_unfused}_s42_arm_b_frontier_plus_kernelforge_ft_r0",
        elapsed_wall_s=2.0,
        passed_parity=False,
        speedup=0.0,
        compile_ms=0.85,
        eager_ms=2.00,
        halo_default_ms=2.00,
        halo_best_ms=1.25,
        speedup_vs_eager=0.0,
        speedup_vs_halo_default=0.0,
        speedup_vs_halo_best=0.0,
        already_compiled_in_base=False,
        round_idx=0,
        seed=42,
    )
    ev_r1_recover = CandidateTraceEvent(
        arm="arm_b_frontier_plus_kernelforge_ft",
        target_id=tid_unfused,
        candidate_id=f"{tid_unfused}_s42_arm_b_frontier_plus_kernelforge_ft_r1",
        elapsed_wall_s=4.0,
        passed_parity=True,
        speedup=0.85,
        cand_ms=1.00,
        compile_ms=0.85,
        eager_ms=2.00,
        halo_default_ms=2.00,
        halo_best_ms=1.25,
        speedup_vs_eager=2.00,
        speedup_vs_halo_default=2.00,
        speedup_vs_halo_best=1.25,
        already_compiled_in_base=False,
        round_idx=1,
        seed=42,
    )
    ledger_recover = compute_arm_ledger(
        "arm_b_frontier_plus_kernelforge_ft",
        [ev_r0_fail, ev_r1_recover],
        budget,
        already_compiled_in_base=False,
    )
    oq_rec = ledger_recover["outcome_quality"]
    assert oq_rec["best_speedup"] == pytest.approx(0.85)
    assert oq_rec["best_speedup_vs_eager"] == pytest.approx(2.00)
    assert oq_rec["best_speedup_vs_halo_default"] == pytest.approx(2.00)
    assert oq_rec["best_speedup_vs_halo_best"] == pytest.approx(1.25)
    assert oq_rec["beat_halo_compiled"] is False
    assert oq_rec["beat_halo_default"] is True
    assert oq_rec["beat_halo_best"] is True
    assert oq_rec["r0_passed"] is False
    assert oq_rec["r0_speedup"] == 0.0
    assert oq_rec["refinement_gain_vs_r0"] is None  # NEVER inf when r0_speedup == 0.0
    assert oq_rec["refinement_delta_vs_r0"] == pytest.approx(0.85)

    # 2. Passing R0 (1.2x) refined to R1 (1.8x) -> refinement_gain_vs_r0 == 1.5x, delta == +0.6x
    ev_r0_pass = CandidateTraceEvent(
        arm="arm_b_frontier_plus_kernelforge_ft",
        target_id=tid_unfused,
        candidate_id=f"{tid_unfused}_s43_arm_b_frontier_plus_kernelforge_ft_r0",
        elapsed_wall_s=2.0,
        passed_parity=True,
        speedup=1.20,
        cand_ms=1.00,
        compile_ms=1.20,
        eager_ms=2.40,
        halo_default_ms=2.40,
        speedup_vs_eager=2.40,
        speedup_vs_halo_default=2.40,
        already_compiled_in_base=False,
        round_idx=0,
        seed=43,
    )
    ev_r1_better = CandidateTraceEvent(
        arm="arm_b_frontier_plus_kernelforge_ft",
        target_id=tid_unfused,
        candidate_id=f"{tid_unfused}_s43_arm_b_frontier_plus_kernelforge_ft_r1",
        elapsed_wall_s=4.0,
        passed_parity=True,
        speedup=1.80,
        cand_ms=0.66667,
        compile_ms=1.20,
        eager_ms=2.40,
        halo_default_ms=2.40,
        speedup_vs_eager=3.60,
        speedup_vs_halo_default=3.60,
        already_compiled_in_base=False,
        round_idx=1,
        seed=43,
    )
    ms = summarize_halobench_multiseed(
        [ev_r0_fail, ev_r1_recover, ev_r0_pass, ev_r1_better],
        budget,
        target_ids=[tid_unfused],
    )
    assert ms["schema_version"] == "kernelforge.halobench_multiseed.v1"
    arm_b = ms["overall_core"]["arms"]["arm_b_frontier_plus_kernelforge_ft"]
    assert arm_b["num_runs"] == 2
    assert arm_b["num_runs_with_eager"] == 2
    assert arm_b["num_runs_with_halo_default"] == 2
    assert arm_b["num_runs_with_halo_best"] == 1
    assert arm_b["num_runs_with_r0_positive"] == 1
    assert arm_b["num_runs_refined_over_r0"] == 2
    assert arm_b["beat_halo_compiled_rate"] == pytest.approx(0.5)
    assert arm_b["beat_halo_default_rate"] == pytest.approx(1.0)
    assert arm_b["beat_halo_best_rate"] == pytest.approx(1.0)
    assert arm_b["geomean_refinement_gain_vs_r0"] == pytest.approx(1.5)
    assert arm_b["mean_refinement_delta_vs_r0"] == pytest.approx((0.85 + 0.60) / 2.0)
    assert arm_b["geomean_speedup_vs_halo_best_passing"] == pytest.approx(1.25)
    assert ms["per_target"][tid_unfused]["already_compiled_in_base"] is False
    assert "halo_best_label" in ms["per_target"][tid_unfused]

    # 3. Legacy traces (no v4 keys): unfused ops -> speedup_vs_halo_default=None; already_compiled_in_base=True -> == compiled
    legacy_unfused_ev = CandidateTraceEvent.from_dict(
        {
            "arm": "arm_a_frontier_alone",
            "target_id": tid_unfused,
            "candidate_id": f"{tid_unfused}_s42_arm_a_frontier_alone_r0",
            "elapsed_wall_s": 2.0,
            "passed_parity": True,
            "speedup": 1.40,
            "seed": 42,
        }
    )
    assert legacy_unfused_ev.eager_ms is None
    assert legacy_unfused_ev.compile_ms is None
    assert legacy_unfused_ev.round_idx is None

    legacy_compiled_ev = CandidateTraceEvent.from_dict(
        {
            "arm": "arm_a_frontier_alone",
            "target_id": tid_compiled,
            "candidate_id": f"{tid_compiled}_s42_arm_a_frontier_alone_r0",
            "elapsed_wall_s": 2.0,
            "passed_parity": True,
            "speedup": 1.30,
            "seed": 42,
        }
    )
    ms_legacy = summarize_halobench_multiseed(
        [legacy_unfused_ev, legacy_compiled_ev],
        budget,
        target_ids=[tid_unfused, tid_compiled],
    )
    unfused_a = ms_legacy["per_target"][tid_unfused]["arms"]["arm_a_frontier_alone"]
    assert unfused_a["num_runs_with_eager"] == 0
    assert unfused_a["num_runs_with_halo_default"] == 0
    assert unfused_a["effective_geomean_speedup_vs_eager_all"] is None
    assert unfused_a["effective_geomean_speedup_vs_halo_default_all"] is None
    assert unfused_a["beat_halo_default_rate"] is None

    compiled_a = ms_legacy["per_target"][tid_compiled]["arms"]["arm_a_frontier_alone"]
    assert ms_legacy["per_target"][tid_compiled]["already_compiled_in_base"] is True
    assert compiled_a["num_runs_with_eager"] == 0
    assert compiled_a["num_runs_with_halo_default"] == 1
    assert compiled_a["effective_geomean_speedup_vs_eager_all"] is None
    assert compiled_a["effective_geomean_speedup_vs_halo_default_all"] == pytest.approx(1.30)
    assert compiled_a["beat_halo_default_rate"] == pytest.approx(1.0)


def test_dry_run_end_to_end_populates_multi_baseline_traces_annotated_and_r0_cache(tmp_path: Path) -> None:
    all_targets = build_halo_unfused_targets()
    t_unfused_hb = dataclasses.replace(
        all_targets["inkling2_topk_router"],
        halo_best_code="class ModelNew(nn.Module):\n    pass\n",
        halo_best_label="fused_router_best",
    )
    t_compiled = all_targets["head_logprobs_softcap_tile"]
    selected = {
        t_unfused_hb.target_id: t_unfused_hb,
        t_compiled.target_id: t_compiled,
    }

    trace_path = tmp_path / "dry_mb_trace.jsonl"
    ann_path = tmp_path / "dry_mb_annotated.jsonl"
    ledger = run_halobench_3arm(
        targets=selected,
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=ARM_NAMES,
        frontier_generator=MockFrontierGenerator(),
        local_ft_generator=MockLocalGenerator(),
        local_base_generator=MockLocalGenerator(),
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        trace_jsonl_path=trace_path,
        annotated_jsonl_path=ann_path,
        resume=False,
        share_round0_seed=True,
    )
    assert ledger["schema_version"] == "kernelforge.3arm_ledger.v1"

    # Check trace JSONL events carry multi-baseline timings & round_idx
    raw_lines = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ev_dicts = [r["event"] for r in raw_lines if r.get("record_type") == "event"]
    assert len(ev_dicts) == 2 * 3 * 2
    for ev_d in ev_dicts:
        assert ev_d["cand_ms"] == pytest.approx(1.0)
        assert ev_d["compile_ms"] == pytest.approx(1.4)
        assert ev_d["eager_ms"] == pytest.approx(2.8)
        assert ev_d["round_idx"] in (0, 1)
        if ev_d["target_id"] == t_compiled.target_id:
            assert ev_d["already_compiled_in_base"] is True
            assert ev_d["halo_default_ms"] == pytest.approx(1.4)
            assert ev_d["speedup_vs_halo_default"] == pytest.approx(1.4)
            assert ev_d["halo_best_ms"] is None
            assert ev_d["speedup_vs_halo_best"] is None
        else:
            assert ev_d["already_compiled_in_base"] is False
            assert ev_d["halo_default_ms"] == pytest.approx(2.8)
            assert ev_d["speedup_vs_halo_default"] == pytest.approx(2.8)
            assert ev_d["halo_best_ms"] == pytest.approx(1.2)
            assert ev_d["speedup_vs_halo_best"] == pytest.approx(1.2)

    # Check R0 cache round-trip preserves multi-baseline EvaluationResult fields
    r0_recs = [r for r in raw_lines if r.get("record_type") == "r0_cache"]
    assert len(r0_recs) == 2
    for r0_rec in r0_recs:
        deser = _deserialize_r0_cache_record(r0_rec)
        assert deser is not None
        _, ev_res, _, _ = deser
        assert ev_res is not None
        assert ev_res.eager_ms == pytest.approx(2.8)
        assert ev_res.speedup_vs_eager == pytest.approx(2.8)
        if r0_rec["target_id"] == t_compiled.target_id:
            assert ev_res.already_compiled_in_base is True
            assert ev_res.halo_default_ms == pytest.approx(1.4)
        else:
            assert ev_res.already_compiled_in_base is False
            assert ev_res.halo_default_ms == pytest.approx(2.8)
            assert ev_res.halo_best_ms == pytest.approx(1.2)
            assert ev_res.speedup_vs_halo_best == pytest.approx(1.2)

    # Also test explicit serialize/deserialize helper directly
    sample_eval = EvaluationResult(
        passed_parity=True,
        speedup=1.5,
        cand_ms=1.0,
        compile_ms=1.5,
        eager_ms=3.0,
        halo_default_ms=3.0,
        halo_best_ms=1.1,
        halo_best_error=None,
        speedup_vs_eager=3.0,
        speedup_vs_halo_default=3.0,
        speedup_vs_halo_best=1.1,
        already_compiled_in_base=False,
    )
    ser = _serialize_r0_cache_record(
        target_id=t_unfused_hb.target_id,
        seed=42,
        arm="arm_a_frontier_alone",
        gen_res=GenerationResult(text="ok", code="class ModelNew: pass"),
        eval_res=sample_eval,
        sys_prompt="sys",
        user_prompt="usr",
    )
    deser_direct = _deserialize_r0_cache_record(ser)
    assert deser_direct is not None and deser_direct[1] == sample_eval

    # Check annotated JSONL records populate all v4 multi-baseline fields
    ann_recs = OptimizationTrajectoryStore(ann_path).load_all()
    assert len(ann_recs) == 12
    for rec in ann_recs:
        assert rec.eager_ms == pytest.approx(2.8)
        assert rec.speedup_vs_eager == pytest.approx(2.8)
        assert rec.refinement_gain_vs_r0 == pytest.approx(1.0)
        if rec.target_id == t_compiled.target_id:
            assert rec.already_compiled_in_base is True
            assert rec.halo_default_ms == pytest.approx(1.4)
            assert rec.speedup_vs_halo_default == pytest.approx(1.4)
            assert rec.halo_best_ms is None
        else:
            assert rec.already_compiled_in_base is False
            assert rec.halo_default_ms == pytest.approx(2.8)
            assert rec.speedup_vs_halo_default == pytest.approx(2.8)
            assert rec.halo_best_ms == pytest.approx(1.2)
            assert rec.speedup_vs_halo_best == pytest.approx(1.2)

    # Check multiseed summary & resume consistency
    ms = ledger["multiseed_summary"]
    assert ms["per_target"][t_unfused_hb.target_id]["halo_best_label"] == "fused_router_best"
    core_b = ms["overall_core"]["arms"]["arm_b_frontier_plus_kernelforge_ft"]
    assert core_b["effective_geomean_speedup_vs_eager_all"] == pytest.approx(2.8)
    assert core_b["effective_geomean_speedup_vs_halo_best_all"] == pytest.approx(1.2)
    assert core_b["beat_halo_default_rate"] == pytest.approx(1.0)
    assert core_b["beat_halo_best_rate"] == pytest.approx(1.0)
    assert core_b["geomean_refinement_gain_vs_r0"] == pytest.approx(1.0)

    resumed = run_halobench_3arm(
        targets=selected,
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=ARM_NAMES,
        frontier_generator=MockFrontierGenerator(),
        local_ft_generator=MockLocalGenerator(),
        local_base_generator=MockLocalGenerator(),
        evaluator=MockCandidateEvaluator(),
        max_rounds=2,
        trace_jsonl_path=trace_path,
        annotated_jsonl_path=ann_path,
        resume=True,
        share_round0_seed=True,
    )
    assert resumed["multiseed_summary"]["overall_core"] == ms["overall_core"]


def test_legacy_resume_preserves_already_compiled_and_multislot_r0_ledger() -> None:
    """Legacy v3 resume on already_compiled_in_base=True target must preserve halo_default==compile, and multi-slot R0 must pick best passing R0."""
    targets = build_halo_unfused_targets()
    t_compiled = targets["head_logprobs_softcap_tile"]
    assert t_compiled.already_compiled_in_base is True

    # Simulate legacy v3 annotated record loaded via from_dict (no v4 keys -> already_compiled_in_base defaults to False)
    legacy_ann = AnnotatedTrajectoryRecord.from_dict(
        {
            "run_id": "legacy_v3",
            "dataset_split": "halobench_eval_holdout",
            "target_id": t_compiled.target_id,
            "arm": "arm_a_frontier_alone",
            "round_idx": 0,
            "seed": 42,
            "system_prompt": "sys",
            "user_prompt": "usr",
            "raw_completion": "```python\nclass ModelNew: pass\n```",
            "candidate_code": "class ModelNew: pass",
            "passed_parity": True,
            "speedup_vs_compile": 1.35,
            "cand_ms": 1.0,
            "compile_ms": 1.35,
        }
    )
    assert legacy_ann.already_compiled_in_base is False
    reconstructed = _reconstruct_cached_r0_for_resume(
        target=t_compiled,
        seed_i=42,
        budget=TIER_A_BUDGET_SPEC,
        persisted_r0_cache={},
        existing_annotated_r0={(t_compiled.target_id, 42, "primary"): legacy_ann},
        all_events=[],
        cohort="primary",
    )
    assert reconstructed is not None
    _gen, eval_res, _sys, _usr = reconstructed
    assert eval_res is not None
    assert eval_res.already_compiled_in_base is True
    assert eval_res.halo_default_ms == pytest.approx(1.35)
    assert eval_res.speedup_vs_halo_default == pytest.approx(1.35)
    assert eval_res.eager_ms is None
    assert eval_res.speedup_vs_eager is None

    # Multi-slot R0: slot 0 fails parity, slot 1 passes with 1.10x, R1 improves to 1.65x
    multi_r0_events = [
        CandidateTraceEvent(
            arm="arm_b_frontier_plus_kernelforge_ft",
            target_id="inkling2_topk_router",
            candidate_id="inkling2_topk_router_s42_r0_c0",
            elapsed_wall_s=5.0,
            passed_parity=False,
            speedup=0.0,
            round_idx=0,
        ),
        CandidateTraceEvent(
            arm="arm_b_frontier_plus_kernelforge_ft",
            target_id="inkling2_topk_router",
            candidate_id="inkling2_topk_router_s42_r0_c1",
            elapsed_wall_s=8.0,
            passed_parity=True,
            speedup=1.10,
            round_idx=0,
        ),
        CandidateTraceEvent(
            arm="arm_b_frontier_plus_kernelforge_ft",
            target_id="inkling2_topk_router",
            candidate_id="inkling2_topk_router_s42_r1_c0",
            elapsed_wall_s=12.0,
            passed_parity=True,
            speedup=1.65,
            round_idx=1,
        ),
    ]
    ledger = compute_arm_ledger(
        "arm_b_frontier_plus_kernelforge_ft",
        multi_r0_events,
        TIER_A_BUDGET_SPEC,
        already_compiled_in_base=False,
    )
    oq = ledger["outcome_quality"]
    assert oq["r0_passed"] is True
    assert oq["r0_speedup"] == pytest.approx(1.10)
    assert oq["refinement_gain_vs_r0"] == pytest.approx(1.50)
    assert oq["refinement_delta_vs_r0"] == pytest.approx(0.55)


def test_run_halobench_3arm_fixed_verification_seed_across_rounds_slots_and_arms(tmp_path: Path) -> None:
    """Verification seed passed to evaluator.evaluate MUST stay pinned to seed_i across R0/R1/R2 and all slots/arms,
    while generation sampling seeds still vary across rounds and slots."""
    target = build_halo_unfused_targets()["inkling2_topk_router"]
    selected = {target.target_id: target}

    frontier_sampling_seeds: list[int] = []
    local_sampling_seeds: list[int] = []
    eval_seeds_seen: list[int] = []

    class _SpyFrontierGen:
        model = "spy-frontier"

        def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            seed: int,
            role: str,
            target: Any,
        ) -> GenerationResult:
            frontier_sampling_seeds.append(int(seed))
            code = f"# frontier_seed={seed}\nclass ModelNew: pass\n"
            return GenerationResult(
                text=f"```python\n{code}```",
                code=code,
                in_cached=100,
                in_uncached=50,
                out_tokens=40,
                local_tokens=0,
                latency_s=0.05,
            )

    class _SpyLocalBatchGen:
        model_id = "spy-local"
        adapter_path = None

        def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            seed: int,
            arm: str,
            target: Any,
        ) -> GenerationResult:
            local_sampling_seeds.append(int(seed))
            code = f"# local_seed={seed}\nclass ModelNew: pass\n"
            return GenerationResult(
                text=f"```python\n{code}```",
                code=code,
                in_cached=0,
                in_uncached=0,
                out_tokens=0,
                local_tokens=40,
                latency_s=0.02,
            )

        def generate_batch(
            self,
            *,
            system_prompt: str,
            user_prompts: list[str],
            seeds: list[int],
            arm: str,
            target: Any,
        ) -> list[GenerationResult]:
            out: list[GenerationResult] = []
            for s in seeds:
                local_sampling_seeds.append(int(s))
                code = f"# local_batch_seed={s}\nclass ModelNew: pass\n"
                out.append(
                    GenerationResult(
                        text=f"```python\n{code}```",
                        code=code,
                        in_cached=0,
                        in_uncached=0,
                        out_tokens=0,
                        local_tokens=40,
                        latency_s=0.02,
                    )
                )
            return out

    class _SpyEvaluator:
        def evaluate(
            self,
            *,
            target: Any,
            candidate_code: str,
            seed_code: str | None,
            seed: int,
            budget: Any,
            prompt_text: str = "",
            completion_text: str = "",
        ) -> EvaluationResult:
            eval_seeds_seen.append(int(seed))
            return EvaluationResult(
                passed_parity=True,
                speedup=1.25,
                verify_s=0.01,
                diagnostic_xml='<diagnostics status="pass"/>',
            )

    # Multi-slot local path (K=2) across R0, R1, R2 and all 3 arms on seed=42
    run_halobench_3arm(
        targets=selected,
        budget=TIER_A_BUDGET_SPEC,
        seeds=(42,),
        arms=ARM_NAMES,
        frontier_generator=_SpyFrontierGen(),
        local_ft_generator=_SpyLocalBatchGen(),
        local_base_generator=_SpyLocalBatchGen(),
        evaluator=_SpyEvaluator(),
        max_rounds=3,
        local_candidates_per_round=2,
        share_round0_seed=False,
        trace_jsonl_path=tmp_path / "seed_pin_k2.jsonl",
        resume=False,
    )
    # 3 arms: Arm A has 3 rounds x 1 slot = 3; Arm B/C each have R0 (1) + R1 (2) + R2 (2) = 5 -> total 13 evals
    assert len(eval_seeds_seen) == 13
    assert set(eval_seeds_seen) == {42}, f"Verification seed drifted across rounds/slots/arms: {eval_seeds_seen}"
    # Sampling seeds MUST still vary across rounds & slots for diversity
    assert len(set(frontier_sampling_seeds)) >= 3
    assert len(set(local_sampling_seeds)) >= 4
    assert 42016 in local_sampling_seeds and 42017 in local_sampling_seeds
    assert 42032 in local_sampling_seeds and 42033 in local_sampling_seeds

    # Single-slot local path (K=1) on seed=43
    eval_seeds_seen.clear()
    frontier_sampling_seeds.clear()
    local_sampling_seeds.clear()
    run_halobench_3arm(
        targets=selected,
        budget=TIER_A_BUDGET_SPEC,
        seeds=(43,),
        arms=ARM_NAMES,
        frontier_generator=_SpyFrontierGen(),
        local_ft_generator=_SpyLocalBatchGen(),
        local_base_generator=_SpyLocalBatchGen(),
        evaluator=_SpyEvaluator(),
        max_rounds=3,
        local_candidates_per_round=1,
        share_round0_seed=False,
        trace_jsonl_path=tmp_path / "seed_pin_k1.jsonl",
        resume=False,
    )
    assert len(eval_seeds_seen) == 9
    assert set(eval_seeds_seen) == {43}, f"Verification seed drifted in K=1 mode: {eval_seeds_seen}"
    assert len(set(local_sampling_seeds)) >= 2


def test_zygote_evaluator_defaults_require_backward_in_tier2_true() -> None:
    """ZygoteCandidateEvaluator and CLI must default to require_backward_in_tier2=True and forward it to verify_tiered."""
    sig = inspect.signature(ZygoteCandidateEvaluator.__init__)
    assert sig.parameters["require_backward_in_tier2"].default is True

    verify_calls: list[dict[str, Any]] = []

    class _SpyPool:
        def verify_tiered(
            self,
            *,
            require_backward_in_tier2: bool = False,
            **kwargs: Any,
        ) -> dict[str, Any]:
            verify_calls.append(
                {"require_backward_in_tier2": require_backward_in_tier2, "diff_mode": kwargs.get("diff_mode")}
            )
            return {"passed": True, "tier2": {"speedup_vs_baseline": 1.5}}

    target = build_halo_unfused_targets()["inkling2_topk_router"]
    assert target.diff_mode == "differentiable_fb"

    ev_default = ZygoteCandidateEvaluator(_SpyPool())
    assert ev_default.require_backward_in_tier2 is True
    ev_default.evaluate(
        target=target,
        candidate_code="class ModelNew: pass",
        seed_code=None,
        seed=42,
        budget=TIER_A_BUDGET_SPEC,
    )
    assert verify_calls[-1]["require_backward_in_tier2"] is True
    assert verify_calls[-1]["diff_mode"] == "differentiable_fb"

    assert parse_args(["--run-benchmark"]).require_backward_in_tier2 is True
    assert parse_args(["--run-benchmark", "--require-backward-in-tier2"]).require_backward_in_tier2 is True
    assert parse_args(["--run-benchmark", "--no-require-backward-in-tier2"]).require_backward_in_tier2 is False


def test_tier_b_ab_benchmark_dry_run_produces_valid_json_and_markdown(tmp_path: Path) -> None:
    """tier_b_ab_benchmark.py --dry-run must validate CLI, gates, and write valid JSON + Markdown reports on CPU."""
    from scripts.environments.evaluation import tier_b_ab_benchmark  # noqa: PLC0415

    out_json = tmp_path / "tier_b_ab.json"
    out_md = tmp_path / "tier_b_ab.md"
    rc = tier_b_ab_benchmark.main(
        [
            "--mode",
            "all",
            "--dry-run",
            "--point",
            "4096x1",
            "--repeats",
            "3",
            "--sft-steps",
            "10",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["dry_run"] is True
    assert report["all_passed"] is True
    assert report["mode"] == "all"
    assert set(report["sections"].keys()) == {"micro", "sdpo", "decode", "sft"}

    micro = report["sections"]["micro"]
    assert [r["M"] for r in micro["router"]] == [1, 16, 4096]
    assert micro["router_heavy_tail_42017"]["seed"] == 42017
    assert micro["router_heavy_tail_42017"]["index_set_flips"] == 0
    assert {d["divergence"] for d in micro["distillation_divergences"]} == {"reverse_kl", "generalized_jsd"}
    assert all(d["V"] == 200058 and d["R"] == 256 for d in micro["distillation_divergences"])

    sdpo = report["sections"]["sdpo"]
    assert sdpo["passed"] is True
    assert {d["loss_fn"] for d in sdpo["divergences"]} == {"reverse_kl_loss", "generalized_jsd_loss"}

    decode = report["sections"]["decode"]
    assert decode["passed"] is True
    assert decode["parity"]["token_match_rate_pct"] == pytest.approx(100.0)

    sft = report["sections"]["sft"]
    assert sft["point"] == "4096x1"
    assert sft["repeats"] == 3
    assert sft["judging_gates_passed"] is True
    assert sft["gates"]["batch_digests_exact_match"]["passed"] is True
    assert sft["gates"]["step1_loss_drift"]["passed"] is True
    assert sft["gates"]["loss_mean_drift"]["passed"] is True

    md_text = out_md.read_text(encoding="utf-8")
    assert "HALO_FUSED_TOPK_ROUTER" in md_text
    assert "HALO_FUSED_DISTILLATION_DIVERGENCES" in md_text
    assert "seed=42017" in md_text
    assert "4096x1" in md_text
    assert "PASS" in md_text

    # Verify Tier-B SFT gate logic catches digest mismatch & loss drift violations
    bad_sft = tier_b_ab_benchmark.evaluate_sft_tier_b_gates(
        [{"rate_tok_s_gpu": 5000.0, "step1_loss": 2.0, "loss_mean": 1.5, "batch_digests_sha256": "aaa"}],
        [{"rate_tok_s_gpu": 5100.0, "step1_loss": 2.05, "loss_mean": 1.52, "batch_digests_sha256": "bbb"}],
    )
    assert bad_sft["judging_gates_passed"] is False
    assert bad_sft["gates"]["batch_digests_exact_match"]["passed"] is False
    assert bad_sft["gates"]["step1_loss_drift"]["passed"] is False
    assert bad_sft["gates"]["loss_mean_drift"]["passed"] is False

    # Verify decode token parity helper catches single-token mismatch
    bad_dec = tier_b_ab_benchmark.compare_decode_token_sequences([[1, 2, 3, 4]], [[1, 2, 99, 4]])
    assert bad_dec["passed"] is False
    assert bad_dec["token_match_rate_pct"] == pytest.approx(75.0)


def test_skip_unfinishable_rounds_prevents_over_budget_gpu_decode_waste(tmp_path: Path) -> None:
    """Verify adaptive pre-round guard skips doomed local decode rounds (saving 100% of wasted GPU calls)."""
    all_targets = build_halo_unfused_targets()
    core_target = all_targets["muse_spark_residual_gate"]
    base_code = core_target.reference_code.replace("class Model(", "class ModelNew(")

    class _FixedFrontier:
        def generate(self, **_kwargs: Any) -> GenerationResult:
            return GenerationResult(
                text=f"```python\n{base_code}\n```",
                code=base_code,
                in_cached=100,
                in_uncached=100,
                out_tokens=100,
                latency_s=100.0,
            )

    class _CountingLocal:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, **_kwargs: Any) -> GenerationResult:
            self.calls += 1
            return GenerationResult(
                text=f"```python\n{base_code}\n```",
                code=base_code,
                local_tokens=1500,
                latency_s=120.0,
            )

    class _FastEval:
        def evaluate(self, **_kwargs: Any) -> EvaluationResult:
            return EvaluationResult(passed_parity=True, speedup=1.2, verify_s=5.0, diagnostic_xml="<ok/>")

    # Max wall = 260s: R0 (100+5=105s) + R1 local (120+5=125s) -> elapsed=230s (30s left).
    # 30s < 70% of 120s (84s), so R2 is physically unfinishable!
    budget = MatchedBudgetSpec(max_wall_clock_s=260.0, max_total_usd=5.0, gpu_hourly_usd=1.50)

    loc_guarded = _CountingLocal()
    res_guarded = run_halobench_3arm(
        targets={"muse_spark_residual_gate": core_target},
        budget=budget,
        seeds=[42],
        arms=("arm_b_frontier_plus_kernelforge_ft",),
        frontier_generator=_FixedFrontier(),
        local_ft_generator=loc_guarded,
        evaluator=_FastEval(),
        max_rounds=5,
        trace_jsonl_path=tmp_path / "guarded.jsonl",
        skip_unfinishable_rounds=True,
    )
    assert loc_guarded.calls == 1, f"Expected doomed R2 skipped, got {loc_guarded.calls} local GPU calls"
    assert res_guarded["runner_metadata"]["tandem_v2"]["counters"]["unfinishable_rounds_skipped"] == 1

    loc_unguarded = _CountingLocal()
    run_halobench_3arm(
        targets={"muse_spark_residual_gate": core_target},
        budget=budget,
        seeds=[42],
        arms=("arm_b_frontier_plus_kernelforge_ft",),
        frontier_generator=_FixedFrontier(),
        local_ft_generator=loc_unguarded,
        evaluator=_FastEval(),
        max_rounds=5,
        trace_jsonl_path=tmp_path / "unguarded.jsonl",
        skip_unfinishable_rounds=False,
    )
    assert loc_unguarded.calls == 2, "Without guard, doomed R2 wastes a 2nd local GPU decode call"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
