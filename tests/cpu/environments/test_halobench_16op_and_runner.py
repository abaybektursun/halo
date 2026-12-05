#!/usr/bin/env python
"""Comprehensive CPU end-to-end tests for HaloBench (16 ops), 2e91de0e anchors, 0%-contamination,
stratified multi-seed ledger, Tier-B promotion selector, and live 3-arm matched-budget runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import torch

from halo.environments.tasks.kernelforge.trajectory_dataset import OptimizationTrajectoryStore
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    ABSTAIN_SENTINEL,
    ARM_NAMES,
    TIER_A_BUDGET_SPEC,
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
    assert_rediscovery_isolation,
    build_halobench_prompts,
    main,
    run_halobench_3arm,
    select_tier_b_promotions,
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

    # 1. ZygoteCandidateEvaluator must forward diff_mode, compiled_ref_mode, doc_boundary_arg, allow_tf32
    #    and extract speedup_vs_baseline + nested hbm.saved_hbm_bytes without crashing.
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
                    "hbm": {"passed": True, "saved_hbm_bytes": 2 * (1024**3)},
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
    assert res.passed_parity is True
    assert res.speedup == pytest.approx(2.2)
    assert res.hbm_saved_gib == pytest.approx(2.0)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
