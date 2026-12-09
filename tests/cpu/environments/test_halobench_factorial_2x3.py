#!/usr/bin/env python
"""CPU unit tests for 2x3 factorial HaloBench analysis, trace combining, Markdown rendering, and 6-arm dataset tagging."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from halo.environments.tasks.kernelforge.trajectory_dataset import (
    AnnotatedTrajectoryRecord,
    _classify_arm_bucket,
    annotate_optimization_record,
    export_rl_datasets,
)
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    select_tier_b_promotions,
    summarize_benchmark_traces,
)
from scripts.environments.evaluation.halobench_factorial import (
    COMPARE_ALONE_ARM,
    COMPARE_PLUS_BASE_ARM,
    COMPARE_PLUS_FT_ARM,
    FACTORIAL_6_ARMS,
    PRIMARY_ALONE_ARM,
    PRIMARY_PLUS_BASE_ARM,
    PRIMARY_PLUS_FT_ARM,
    SCHEMA_VERSION,
    combine_two_frontier_annotated_files,
    combine_two_frontier_trace_files,
    compute_factorial_2x3_summary,
    format_factorial_2x3_markdown,
    remap_trace_records_to_compare_cohort,
)

_CLEAN_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2)],
    key=["N"],
)
@triton.jit
def _scale_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask, other=0.0) * 2.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _scale_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)](x, out, n)
        return out
"""

_VARIANT_KERNEL = _CLEAN_KERNEL.replace("256", "512")
_VARIANT_KERNEL_2 = _CLEAN_KERNEL.replace("256", "128")
_SEED_KERNEL = _CLEAN_KERNEL.replace("256", "64")


def _arm_metrics(
    arm: str,
    *,
    num_runs: int = 4,
    eff_geo: float,
    pass_geo: float,
    pass_rate: float,
    fast_1_0: float,
    fast_1_2: float,
    frontier_tokens_total: int,
    all_in_usd_total: float,
    wc_clean_rate: float | None = 1.0,
) -> dict[str, Any]:
    return {
        "arm": arm,
        "num_runs": num_runs,
        "num_passing_runs": num_runs,
        "pass_rate": pass_rate,
        "fast_at_1_0": fast_1_0,
        "fast_at_1_2": fast_1_2,
        "geomean_speedup": pass_geo,
        "geomean_speedup_passing": pass_geo,
        "effective_geomean_speedup_all": eff_geo,
        "effective_geomean_all_with_baseline_fallback": eff_geo,
        "frontier_tokens_total": frontier_tokens_total,
        "all_in_usd_total": all_in_usd_total,
        "wc_clean_rate": wc_clean_rate,
    }


def _build_complete_6arm_multiseed() -> dict[str, Any]:
    arms = {
        PRIMARY_ALONE_ARM: _arm_metrics(
            PRIMARY_ALONE_ARM,
            num_runs=4,
            eff_geo=1.20,
            pass_geo=1.25,
            pass_rate=0.80,
            fast_1_0=0.75,
            fast_1_2=0.50,
            frontier_tokens_total=100_000,
            all_in_usd_total=2.00,  # mean = 0.50
            wc_clean_rate=0.95,
        ),
        PRIMARY_PLUS_FT_ARM: _arm_metrics(
            PRIMARY_PLUS_FT_ARM,
            num_runs=4,
            eff_geo=1.50,
            pass_geo=1.55,
            pass_rate=0.95,
            fast_1_0=0.90,
            fast_1_2=0.75,
            frontier_tokens_total=30_000,  # 70% saved vs A
            all_in_usd_total=0.50,  # mean = 0.125, 4.0x reduction vs A
            wc_clean_rate=1.00,
        ),
        PRIMARY_PLUS_BASE_ARM: _arm_metrics(
            PRIMARY_PLUS_BASE_ARM,
            num_runs=4,
            eff_geo=1.10,
            pass_geo=1.15,
            pass_rate=0.70,
            fast_1_0=0.60,
            fast_1_2=0.25,
            frontier_tokens_total=40_000,  # 60% saved vs A
            all_in_usd_total=0.80,  # mean = 0.20, 2.5x reduction vs A
            wc_clean_rate=0.90,
        ),
        COMPARE_ALONE_ARM: _arm_metrics(
            COMPARE_ALONE_ARM,
            num_runs=4,
            eff_geo=1.14,
            pass_geo=1.18,
            pass_rate=0.76,
            fast_1_0=0.70,
            fast_1_2=0.40,
            frontier_tokens_total=80_000,
            all_in_usd_total=1.60,  # mean = 0.40
            wc_clean_rate=0.92,
        ),
        COMPARE_PLUS_FT_ARM: _arm_metrics(
            COMPARE_PLUS_FT_ARM,
            num_runs=4,
            eff_geo=1.34,
            pass_geo=1.38,
            pass_rate=0.90,
            fast_1_0=0.85,
            fast_1_2=0.65,
            frontier_tokens_total=40_000,  # 50% saved vs D
            all_in_usd_total=0.80,  # mean = 0.20, 2.0x reduction vs D
            wc_clean_rate=0.98,
        ),
        COMPARE_PLUS_BASE_ARM: _arm_metrics(
            COMPARE_PLUS_BASE_ARM,
            num_runs=4,
            eff_geo=1.04,
            pass_geo=1.08,
            pass_rate=0.68,
            fast_1_0=0.55,
            fast_1_2=0.20,
            frontier_tokens_total=48_000,  # 40% saved vs D
            all_in_usd_total=1.00,  # mean = 0.25, 1.6x reduction vs D
            wc_clean_rate=0.88,
        ),
    }
    group = {
        "num_targets": 2,
        "target_ids": ["halo_t1", "halo_t2"],
        "num_seed_runs": 4,
        "arms": arms,
    }
    return {
        "schema_version": "kernelforge.halobench_multiseed.v1",
        "overall_core": group,
        "overall_all": group,
        "stratified_by_transfer_class": {
            "in_family_transfer": group,
            "structural_ood": {"num_targets": 0, "target_ids": [], "num_seed_runs": 0, "arms": {}},
        },
        "stratified_by_bucket": {
            "moe_routing_gates": group,
        },
    }


def _make_trace_event(
    *,
    arm: str,
    target_id: str = "halo_qwen3_moe_router_topk_softmax",
    seed: int = 42,
    cand_suffix: str = "r0",
    speedup: float = 1.30,
    passed: bool = True,
    frontier_out: int = 400,
) -> dict[str, Any]:
    return {
        "arm": arm,
        "target_id": target_id,
        "candidate_id": f"{target_id}_s{seed}_{arm}_{cand_suffix}",
        "elapsed_wall_s": 5.0,
        "passed_parity": passed,
        "speedup": speedup,
        "hbm_saved_gib": 0.1,
        "frontier_in_cached": 100,
        "frontier_in_uncached": 500,
        "frontier_out": frontier_out,
        "local_tokens": 0 if "alone" in arm else 800,
        "api_wait_s": 1.0,
        "local_decode_s": 0.0 if "alone" in arm else 0.5,
        "verify_s": 2.0,
        "seed": seed,
        "within_budget": True,
    }


def test_classify_arm_bucket_6arm_and_short_names() -> None:
    expected = {
        PRIMARY_ALONE_ARM: "frontier",
        PRIMARY_PLUS_FT_ARM: "student",
        PRIMARY_PLUS_BASE_ARM: "base",
        COMPARE_ALONE_ARM: "frontier",
        COMPARE_PLUS_FT_ARM: "student",
        COMPARE_PLUS_BASE_ARM: "base",
        "arm_a": "frontier",
        "arm_b": "student",
        "arm_c": "base",
        "arm_d": "frontier",
        "arm_e": "student",
        "arm_f": "base",
        "  ARM_D_CUSTOM  ": "frontier",
        "arm_e_local": "student",
        "arm_f_local": "base",
        "custom_local_ft_run": "student",
        "custom_local_base_run": "base",
        "custom_frontier_alone": "frontier",
        "": "",
        "unknown_arm": "",
    }
    for arm_name, bucket in expected.items():
        assert _classify_arm_bucket(arm_name) == bucket, f"Failed for {arm_name!r}"


def test_export_rl_datasets_with_6arm_records(tmp_path: Path) -> None:
    raw_records = [
        AnnotatedTrajectoryRecord(
            run_id="r6",
            dataset_split="prod_rl_train",
            target_id="prod_op_1",
            arm=PRIMARY_ALONE_ARM,
            raw_completion=f"<|thought|>Primary frontier.<|/thought|>\n```python\n{_CLEAN_KERNEL}\n```",
            candidate_code=_CLEAN_KERNEL,
            parent_seed_code=_SEED_KERNEL,
            passed_parity=True,
            speedup_vs_compile=1.30,
        ),
        AnnotatedTrajectoryRecord(
            run_id="r6",
            dataset_split="prod_rl_train",
            target_id="prod_op_1",
            arm=COMPARE_ALONE_ARM,
            raw_completion=f"<|thought|>Compare frontier.<|/thought|>\n```python\n{_VARIANT_KERNEL}\n```",
            candidate_code=_VARIANT_KERNEL,
            parent_seed_code=_SEED_KERNEL,
            passed_parity=True,
            speedup_vs_compile=1.35,
        ),
        AnnotatedTrajectoryRecord(
            run_id="r6",
            dataset_split="prod_rl_train",
            target_id="prod_op_1",
            arm=COMPARE_PLUS_FT_ARM,
            raw_completion=f"<|thought|>Compare FT beats all.<|/thought|>\n```python\n{_VARIANT_KERNEL_2}\n```",
            candidate_code=_VARIANT_KERNEL_2,
            parent_seed_code=_SEED_KERNEL,
            passed_parity=True,
            speedup_vs_compile=1.55,
        ),
        AnnotatedTrajectoryRecord(
            run_id="r6",
            dataset_split="prod_rl_train",
            target_id="prod_op_1",
            arm=COMPARE_PLUS_BASE_ARM,
            raw_completion=f"```python\n{_SEED_KERNEL}\n```",
            candidate_code=_SEED_KERNEL,
            parent_seed_code=_SEED_KERNEL,
            passed_parity=True,
            speedup_vs_compile=0.95,
        ),
    ]
    annotated = [annotate_optimization_record(r) for r in raw_records]
    out_dir = tmp_path / "rl_exports"
    card = export_rl_datasets(annotated, out_dir)

    distill_path = out_dir / "frontier_distill_sft.jsonl"
    assert distill_path.is_file()
    distill_rows = [json.loads(line) for line in distill_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    distill_arms = {row["arm"] for row in distill_rows}
    assert PRIMARY_ALONE_ARM in distill_arms
    assert COMPARE_ALONE_ARM in distill_arms
    assert COMPARE_PLUS_FT_ARM not in distill_arms
    assert COMPARE_PLUS_BASE_ARM not in distill_arms
    assert card["frontier_distill_sft_count"] == 2

    sft_rows = [
        json.loads(line)
        for line in (out_dir / "sft_gold.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    arm_e_rows = [row for row in sft_rows if row["arm"] == COMPARE_PLUS_FT_ARM]
    assert len(arm_e_rows) == 1
    assert arm_e_rows[0]["teacher_student_role"] == "student_beat_frontier"


def test_compute_factorial_2x3_summary_complete_exact_math() -> None:
    ms = _build_complete_6arm_multiseed()
    res = compute_factorial_2x3_summary(
        ms,
        primary_frontier_label="Gemini-4-Neon",
        compare_frontier_label="Claude-Fable-5.2",
    )

    assert res["schema_version"] == SCHEMA_VERSION
    assert res["primary_frontier_label"] == "Gemini-4-Neon"
    assert res["compare_frontier_label"] == "Claude-Fable-5.2"
    assert res["complete_2x3_ablation"] is True
    assert res["present_arms"] == list(FACTORIAL_6_ARMS)
    assert res["missing_ablation_arms"] == []

    core = res["overall_core"]
    p = core["cohorts"]["primary"]
    c = core["cohorts"]["compare"]
    assert p["complete_3arm"] is True
    assert c["complete_3arm"] is True
    assert p["cells"]["alone"]["mean_all_in_usd"] == pytest.approx(0.5)
    assert c["cells"]["alone"]["mean_all_in_usd"] == pytest.approx(0.4)

    # Primary RL lift: B - C
    p_rl = p["rl_lift_ft_vs_base"]
    assert p_rl["effective_geomean_speedup_all"] == pytest.approx(0.40)
    assert p_rl["geomean_speedup_passing"] == pytest.approx(0.40)
    assert p_rl["pass_rate"] == pytest.approx(0.25)
    assert p_rl["fast_at_1_0"] == pytest.approx(0.30)
    assert p_rl["fast_at_1_2"] == pytest.approx(0.50)
    assert p_rl["mean_all_in_usd"] == pytest.approx(0.125 - 0.20)
    assert p_rl["wc_clean_rate"] == pytest.approx(0.10)

    # Compare RL lift: E - F
    c_rl = c["rl_lift_ft_vs_base"]
    assert c_rl["effective_geomean_speedup_all"] == pytest.approx(0.30)
    assert c_rl["geomean_speedup_passing"] == pytest.approx(0.30)
    assert c_rl["pass_rate"] == pytest.approx(0.22)
    assert c_rl["fast_at_1_0"] == pytest.approx(0.30)
    assert c_rl["fast_at_1_2"] == pytest.approx(0.45)
    assert c_rl["mean_all_in_usd"] == pytest.approx(0.20 - 0.25)
    assert c_rl["wc_clean_rate"] == pytest.approx(0.10)

    # Tandem FT vs Alone
    p_t = p["tandem_ft_vs_alone"]
    assert p_t["effective_geomean_speedup_all"] == pytest.approx(0.30)
    assert p_t["frontier_tokens_saved_pct"] == pytest.approx(70.0)
    assert p_t["cost_reduction_multiplier"] == pytest.approx(4.0)
    assert p_t["mean_all_in_usd"] == pytest.approx(-0.375)

    c_t = c["tandem_ft_vs_alone"]
    assert c_t["effective_geomean_speedup_all"] == pytest.approx(0.20)
    assert c_t["frontier_tokens_saved_pct"] == pytest.approx(50.0)
    assert c_t["cost_reduction_multiplier"] == pytest.approx(2.0)
    assert c_t["mean_all_in_usd"] == pytest.approx(-0.20)

    # Tandem Base vs Alone
    assert p["tandem_base_vs_alone"]["frontier_tokens_saved_pct"] == pytest.approx(60.0)
    assert p["tandem_base_vs_alone"]["cost_reduction_multiplier"] == pytest.approx(2.5)
    assert c["tandem_base_vs_alone"]["frontier_tokens_saved_pct"] == pytest.approx(40.0)
    assert c["tandem_base_vs_alone"]["cost_reduction_multiplier"] == pytest.approx(1.6)

    # Main effects & interaction
    mei = core["main_effects_and_interaction"]
    bb_rl = mei["backbone_averaged_rl_lift"]
    assert bb_rl["effective_geomean_speedup_all"] == pytest.approx(0.35)
    assert bb_rl["geomean_speedup_passing"] == pytest.approx(0.35)
    assert bb_rl["pass_rate"] == pytest.approx(0.235)
    assert bb_rl["fast_at_1_0"] == pytest.approx(0.30)
    assert bb_rl["fast_at_1_2"] == pytest.approx(0.475)

    bb_t = mei["backbone_averaged_tandem_ft_vs_alone"]
    assert bb_t["effective_geomean_speedup_all"] == pytest.approx(0.25)
    assert bb_t["frontier_tokens_saved_pct"] == pytest.approx(60.0)
    assert bb_t["cost_reduction_multiplier"] == pytest.approx(3.0)
    assert bb_t["pass_rate"] == pytest.approx(0.145)

    # Frontier main effect averages Primary minus Compare across alone, plus_base, and plus_ft.
    f_me = mei["frontier_main_effect_primary_minus_compare"]
    assert f_me["effective_geomean_speedup_all"] == pytest.approx(round(0.28 / 3.0, 5))
    assert f_me["pass_rate"] == pytest.approx(round(0.11 / 3.0, 4))
    assert f_me["mean_all_in_usd"] == pytest.approx(round(-0.025 / 3.0, 6))

    # Frontier x RL interaction equals primary RL lift minus compare RL lift.
    inter = mei["frontier_x_rl_interaction"]
    assert inter["effective_geomean_speedup_all"] == pytest.approx(0.10)
    assert inter["geomean_speedup_passing"] == pytest.approx(0.10)
    assert inter["pass_rate"] == pytest.approx(0.03)
    assert inter["fast_at_1_0"] == pytest.approx(0.0)

    # Stratified sections populated cleanly
    assert "in_family_transfer" in res["by_transfer_class"]
    assert res["by_transfer_class"]["in_family_transfer"]["cohorts"]["primary"]["complete_3arm"] is True
    assert res["by_transfer_class"]["structural_ood"]["cohorts"]["primary"]["complete_3arm"] is False
    assert "moe_routing_gates" in res["by_bucket"]


def test_compute_factorial_2x3_summary_partial_4arm_3arm_and_empty() -> None:
    full = _build_complete_6arm_multiseed()

    # Partial 4-arm: A, B, C, D only (missing E, F)
    arms_4 = {
        k: v
        for k, v in full["overall_core"]["arms"].items()
        if k in {PRIMARY_ALONE_ARM, PRIMARY_PLUS_FT_ARM, PRIMARY_PLUS_BASE_ARM, COMPARE_ALONE_ARM}
    }
    ms_4 = {"overall_core": {"arms": arms_4}, "overall_all": {"arms": arms_4}}
    res_4 = compute_factorial_2x3_summary(ms_4)
    assert res_4["complete_2x3_ablation"] is False
    assert res_4["missing_ablation_arms"] == [COMPARE_PLUS_FT_ARM, COMPARE_PLUS_BASE_ARM]
    assert res_4["overall_core"]["cohorts"]["primary"]["complete_3arm"] is True
    assert res_4["overall_core"]["cohorts"]["compare"]["complete_3arm"] is False
    assert res_4["overall_core"]["cohorts"]["compare"]["cells"]["alone"] is not None
    assert res_4["overall_core"]["cohorts"]["compare"]["cells"]["plus_ft"] is None
    assert res_4["overall_core"]["cohorts"]["compare"]["rl_lift_ft_vs_base"] is None
    mei_4 = res_4["overall_core"]["main_effects_and_interaction"]
    assert mei_4["backbone_averaged_rl_lift"] is None
    assert mei_4["backbone_averaged_tandem_ft_vs_alone"] is None
    assert mei_4["frontier_main_effect_primary_minus_compare"] is None
    assert mei_4["frontier_x_rl_interaction"] is None

    # Partial 3-arm: A, B, C only
    arms_3 = {
        k: v
        for k, v in full["overall_core"]["arms"].items()
        if k in {PRIMARY_ALONE_ARM, PRIMARY_PLUS_FT_ARM, PRIMARY_PLUS_BASE_ARM}
    }
    res_3 = compute_factorial_2x3_summary({"overall_core": {"arms": arms_3}})
    assert res_3["complete_2x3_ablation"] is False
    assert res_3["missing_ablation_arms"] == [COMPARE_ALONE_ARM, COMPARE_PLUS_FT_ARM, COMPARE_PLUS_BASE_ARM]
    assert res_3["overall_core"]["cohorts"]["primary"]["complete_3arm"] is True
    assert res_3["overall_core"]["cohorts"]["compare"]["present_arms"] == []

    # Empty summary: zero crashes
    res_empty = compute_factorial_2x3_summary({})
    assert res_empty["complete_2x3_ablation"] is False
    assert res_empty["present_arms"] == []
    assert res_empty["missing_ablation_arms"] == list(FACTORIAL_6_ARMS)


def test_remap_trace_records_to_compare_cohort_idempotent_and_non_mutating() -> None:
    original: list[dict[str, Any]] = [
        {"record_type": "event", "event": _make_trace_event(arm=PRIMARY_ALONE_ARM, cand_suffix="r0")},
        {"record_type": "event", "event": _make_trace_event(arm=PRIMARY_PLUS_FT_ARM, cand_suffix="r1")},
        {
            "arm": PRIMARY_PLUS_BASE_ARM,
            "target_id": "op1",
            "candidate_id": "arm_c_r0",
            "elapsed_wall_s": 2.0,
            "passed_parity": True,
            "speedup": 1.1,
            "seed": 42,
        },
        {"record_type": "arm_done", "target_id": "op1", "seed": 42, "arm": PRIMARY_ALONE_ARM},
        {
            "record_type": "r0_cache",
            "target_id": "op1",
            "seed": 42,
            "arm": PRIMARY_ALONE_ARM,
            "gen_res": {"text": "code", "raw_metadata": {"k": "v"}},
        },
        {"record_type": "event", "event": _make_trace_event(arm=COMPARE_PLUS_FT_ARM, cand_suffix="r2")},
    ]
    snapshot = copy.deepcopy(original)

    remapped = remap_trace_records_to_compare_cohort(original)

    # Inputs are completely unmutated
    assert original == snapshot

    assert remapped[0]["event"]["arm"] == COMPARE_ALONE_ARM
    assert COMPARE_ALONE_ARM in remapped[0]["event"]["candidate_id"]
    assert PRIMARY_ALONE_ARM not in remapped[0]["event"]["candidate_id"]

    assert remapped[1]["event"]["arm"] == COMPARE_PLUS_FT_ARM
    assert COMPARE_PLUS_FT_ARM in remapped[1]["event"]["candidate_id"]

    assert remapped[2]["arm"] == COMPARE_PLUS_BASE_ARM
    assert remapped[2]["candidate_id"] == "arm_f_r0"

    assert remapped[3] == {"record_type": "arm_done", "target_id": "op1", "seed": 42, "arm": COMPARE_ALONE_ARM}

    assert remapped[4]["record_type"] == "r0_cache"
    assert remapped[4]["arm"] == COMPARE_ALONE_ARM
    assert remapped[4]["cohort"] == "compare"

    # Already-compare arm untouched
    assert remapped[5]["event"]["arm"] == COMPARE_PLUS_FT_ARM
    assert remapped[5]["event"]["candidate_id"] == original[5]["event"]["candidate_id"]

    # Strictly idempotent
    remapped_twice = remap_trace_records_to_compare_cohort(remapped)
    assert remapped_twice == remapped


def test_combine_two_frontier_trace_files_merge_write_and_duplicate_guard(tmp_path: Path) -> None:
    tid = "halo_qwen3_moe_router_topk_softmax"
    p_path = tmp_path / "primary.jsonl"
    c_path = tmp_path / "compare.jsonl"
    out_path = tmp_path / "nested" / "merged_6arm.jsonl"

    primary_lines = [
        json.dumps(
            {"record_type": "event", "event": _make_trace_event(arm=PRIMARY_ALONE_ARM, target_id=tid, speedup=1.2)}
        ),
        "",
        "{corrupt truncated json line",
        json.dumps(
            {"record_type": "event", "event": _make_trace_event(arm=PRIMARY_PLUS_FT_ARM, target_id=tid, speedup=1.5)}
        ),
        json.dumps(
            {"record_type": "event", "event": _make_trace_event(arm=PRIMARY_PLUS_BASE_ARM, target_id=tid, speedup=1.1)}
        ),
        json.dumps({"record_type": "arm_done", "target_id": tid, "seed": 42, "arm": PRIMARY_ALONE_ARM}),
    ]
    compare_lines = [
        json.dumps(
            {"record_type": "event", "event": _make_trace_event(arm=PRIMARY_ALONE_ARM, target_id=tid, speedup=1.15)}
        ),
        json.dumps(
            {"record_type": "event", "event": _make_trace_event(arm=PRIMARY_PLUS_FT_ARM, target_id=tid, speedup=1.35)}
        ),
        json.dumps(
            {
                "record_type": "event",
                "event": _make_trace_event(arm=PRIMARY_PLUS_BASE_ARM, target_id=tid, speedup=1.05),
            }
        ),
        json.dumps({"record_type": "r0_cache", "target_id": tid, "seed": 42, "arm": PRIMARY_ALONE_ARM, "gen_res": {}}),
        json.dumps({"record_type": "arm_done", "target_id": tid, "seed": 42, "arm": PRIMARY_ALONE_ARM}),
    ]
    p_path.write_text("\n".join(primary_lines) + "\n", encoding="utf-8")
    c_path.write_text("\n".join(compare_lines) + "\n", encoding="utf-8")

    payload = combine_two_frontier_trace_files(
        p_path,
        c_path,
        out_trace_path=out_path,
        primary_budget={"max_wall_clock_s": 180.0, "max_total_usd": 0.50},
        compare_budget={"max_wall_clock_s": 180.0, "max_total_usd": 0.50},
    )

    assert payload["target_ids"] == [tid]
    assert payload["source_files"] == {"primary": str(p_path), "compare": str(c_path)}
    assert len(payload["events"]) == 6
    arms_seen = {ev["arm"] for ev in payload["events"]}
    assert arms_seen == set(FACTORIAL_6_ARMS)

    # Output JSONL written with remapped r0_cache cohort tag
    assert out_path.is_file()
    out_records = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    r0_recs = [r for r in out_records if r.get("record_type") == "r0_cache"]
    assert len(r0_recs) == 1
    assert r0_recs[0]["arm"] == COMPARE_ALONE_ARM
    assert r0_recs[0]["cohort"] == "compare"

    # Payload flows straight into summarize_benchmark_traces without crashing
    ledger = summarize_benchmark_traces(payload)
    assert tid in ledger["targets"]

    # Duplicate (target_id, seed, arm) guard: primary already has arm_d matching compare's remapped arm_a -> arm_d
    p_dup_path = tmp_path / "primary_with_arm_d.jsonl"
    p_dup_path.write_text(
        "\n".join(
            [
                *primary_lines,
                json.dumps({"record_type": "event", "event": _make_trace_event(arm=COMPARE_ALONE_ARM, target_id=tid)}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Overlapping"):
        combine_two_frontier_trace_files(p_dup_path, c_path)

    # JSON trace payload input support
    p_json = tmp_path / "primary.json"
    c_json = tmp_path / "compare.json"
    p_json.write_text(
        json.dumps(
            {
                "events": [_make_trace_event(arm=PRIMARY_ALONE_ARM, target_id=tid)],
                "target_ids": [tid],
                "budget": {"max_wall_clock_s": 120.0},
            }
        ),
        encoding="utf-8",
    )
    c_json.write_text(
        json.dumps(
            {
                "events": [_make_trace_event(arm=PRIMARY_ALONE_ARM, target_id=tid)],
                "target_ids": [tid],
                "budget": {"max_wall_clock_s": 150.0},
            }
        ),
        encoding="utf-8",
    )
    json_payload = combine_two_frontier_trace_files(p_json, c_json)
    assert json_payload["budget"] == {"max_wall_clock_s": 120.0}
    assert json_payload["compare_budget"] == {"max_wall_clock_s": 150.0}
    assert {ev["arm"] for ev in json_payload["events"]} == {PRIMARY_ALONE_ARM, COMPARE_ALONE_ARM}


def test_format_factorial_2x3_markdown_complete_and_incomplete() -> None:
    full_summary = compute_factorial_2x3_summary(
        _build_complete_6arm_multiseed(),
        primary_frontier_label="Gemini-4-Neon",
        compare_frontier_label="Claude-Fable-5.2",
    )
    md = format_factorial_2x3_markdown(full_summary)
    assert "## 2×3 Factorial HaloBench Summary" in md
    assert "Gemini-4-Neon" in md
    assert "Claude-Fable-5.2" in md
    assert "+Inkling Base" in md
    assert "+KernelForge FT" in md
    assert "Backbone-Averaged RL Lift" in md
    assert "Backbone-Averaged Tandem Savings" in md
    assert "Frontier × RL Interaction" in md
    assert "WARNING" not in md

    # Incomplete 4-arm summary renders warning listing missing arms
    arms_4 = {
        k: v
        for k, v in _build_complete_6arm_multiseed()["overall_core"]["arms"].items()
        if k in {PRIMARY_ALONE_ARM, PRIMARY_PLUS_FT_ARM, PRIMARY_PLUS_BASE_ARM, COMPARE_ALONE_ARM}
    }
    partial_summary = compute_factorial_2x3_summary(
        {"overall_core": {"arms": arms_4}},
        primary_frontier_label="Gemini-4-Neon",
        compare_frontier_label="Claude-Fable-5.2",
    )
    md_partial = format_factorial_2x3_markdown(partial_summary)
    assert "WARNING" in md_partial
    assert COMPARE_PLUS_FT_ARM in md_partial
    assert COMPARE_PLUS_BASE_ARM in md_partial
    assert "| Claude-Fable-5.2 | +KernelForge FT | — |" in md_partial


def test_unbalanced_num_runs_token_savings_normalization_and_tier_b_arm_e_winner() -> None:
    # Unbalanced partial cohort: Alone completed 4 runs (25k tok/run), FT completed 2 runs (12.5k tok/run) -> 50% saved, NOT 75%!
    unbalanced_ms = {
        "overall_core": {
            "arms": {
                PRIMARY_ALONE_ARM: _arm_metrics(
                    PRIMARY_ALONE_ARM,
                    num_runs=4,
                    eff_geo=1.20,
                    pass_geo=1.20,
                    pass_rate=1.0,
                    fast_1_0=1.0,
                    fast_1_2=1.0,
                    frontier_tokens_total=100_000,
                    all_in_usd_total=2.00,
                ),
                PRIMARY_PLUS_FT_ARM: _arm_metrics(
                    PRIMARY_PLUS_FT_ARM,
                    num_runs=2,
                    eff_geo=1.50,
                    pass_geo=1.50,
                    pass_rate=1.0,
                    fast_1_0=1.0,
                    fast_1_2=1.0,
                    frontier_tokens_total=25_000,
                    all_in_usd_total=0.25,
                ),
            }
        }
    }
    fac = compute_factorial_2x3_summary(unbalanced_ms)
    tandem = fac["overall_core"]["cohorts"]["primary"]["tandem_ft_vs_alone"]
    assert tandem["frontier_tokens_saved_pct"] == pytest.approx(50.0)
    assert tandem["cost_reduction_multiplier"] == pytest.approx(4.0)

    # Tier-B promotion cleanly selects arm_e on a 6-arm ledger where arm_e wins
    tid = "inkling2_topk_router"
    events_6 = [
        _make_trace_event(arm=a, target_id=tid, speedup=spd)
        for a, spd in (
            (PRIMARY_ALONE_ARM, 1.25),
            (PRIMARY_PLUS_FT_ARM, 1.65),
            (PRIMARY_PLUS_BASE_ARM, 1.15),
            (COMPARE_ALONE_ARM, 1.30),
            (COMPARE_PLUS_FT_ARM, 2.15),
            (COMPARE_PLUS_BASE_ARM, 1.20),
        )
    ]
    ledger_6 = summarize_benchmark_traces({"target_ids": [tid], "events": events_6})
    promos = select_tier_b_promotions(ledger_6, max_gpus=1, top_k=3)
    assert len(promos) == 1
    assert promos[0]["arm"] == COMPARE_PLUS_FT_ARM
    assert promos[0]["geomean_speedup"] == pytest.approx(2.15)
    assert ledger_6["multiseed_summary"]["tier_b_promotions_1gpu"][0]["arm"] == COMPARE_PLUS_FT_ARM


def test_combine_two_frontier_annotated_files_remap_merge_and_collision_guards(tmp_path: Path) -> None:
    tid = "halo_qwen3_moe_router_topk_softmax"
    p_path = tmp_path / "primary_annotated.jsonl"
    c_path = tmp_path / "compare_annotated.jsonl"
    out_path = tmp_path / "combined" / "six_arm_annotated.jsonl"

    def _make_ann_row(
        *,
        arm: str,
        arm_bucket: str,
        cid: str,
        reasoning: str,
        code: str,
        speedup: float,
    ) -> dict[str, Any]:
        rec = annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id="r6_ann",
                dataset_split="halobench_eval_holdout",
                target_id=tid,
                arm=arm,
                seed=42,
                candidate_id=cid,
                raw_completion=f"<|thought|>{reasoning}<|/thought|>\n```python\n{code}\n```",
                candidate_code=code,
                passed_parity=True,
                speedup_vs_compile=speedup,
                raw_metadata={"candidate_id": cid, "arm_bucket": arm_bucket},
            )
        )
        row = rec.to_dict()
        row["arm_bucket"] = arm_bucket
        return row

    primary_rows = [
        _make_ann_row(
            arm=PRIMARY_ALONE_ARM,
            arm_bucket="arm_a",
            cid=f"{tid}_s42_{PRIMARY_ALONE_ARM}_r0",
            reasoning="Primary frontier alone thought.",
            code=_CLEAN_KERNEL,
            speedup=1.25,
        ),
        _make_ann_row(
            arm=PRIMARY_PLUS_FT_ARM,
            arm_bucket="arm_b",
            cid=f"{tid}_s42_arm_b_r1",
            reasoning="Primary + FT thought.",
            code=_VARIANT_KERNEL,
            speedup=1.60,
        ),
        _make_ann_row(
            arm=PRIMARY_PLUS_BASE_ARM,
            arm_bucket="arm_c",
            cid="arm_c_r1",
            reasoning="Primary + Base thought.",
            code=_SEED_KERNEL,
            speedup=1.05,
        ),
    ]
    compare_rows = [
        _make_ann_row(
            arm=PRIMARY_ALONE_ARM,
            arm_bucket="arm_a",
            cid=f"{tid}_s42_{PRIMARY_ALONE_ARM}_r0",
            reasoning="Compare frontier alone thought.",
            code=_CLEAN_KERNEL,
            speedup=1.20,
        ),
        _make_ann_row(
            arm=PRIMARY_PLUS_FT_ARM,
            arm_bucket="arm_b",
            cid=f"{tid}_s42_arm_b_r1",
            reasoning="Compare + FT thought.",
            code=_VARIANT_KERNEL_2,
            speedup=1.72,
        ),
        # Already-arm_f row must be preserved as-is!
        _make_ann_row(
            arm=COMPARE_PLUS_BASE_ARM,
            arm_bucket="arm_f",
            cid="arm_f_r1",
            reasoning="Compare + Base already remapped thought.",
            code=_SEED_KERNEL,
            speedup=1.02,
        ),
    ]

    p_path.write_text(
        "\n".join(
            [
                json.dumps(primary_rows[0]),
                "",
                "{corrupt json",
                json.dumps(primary_rows[1]),
                json.dumps(primary_rows[2]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    c_path.write_text(
        "\n".join([json.dumps(compare_rows[0]), "{bad line", json.dumps(compare_rows[1]), json.dumps(compare_rows[2])])
        + "\n",
        encoding="utf-8",
    )

    res = combine_two_frontier_annotated_files(p_path, c_path, out_annotated_path=out_path)
    assert res["num_primary_records"] == 3
    assert res["num_compare_records"] == 3
    assert res["num_total_records"] == 6
    assert res["out_annotated_path"] == str(out_path)
    assert len(res["records"]) == 6

    # Check merged JSONL file on disk
    assert out_path.is_file()
    disk_rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(disk_rows) == 6
    by_arm = {row["arm"]: row for row in disk_rows}
    assert set(by_arm.keys()) == set(FACTORIAL_6_ARMS)

    # Compare rows remapped cleanly (arm, arm_bucket, candidate_id) with reasoning & code preserved
    assert by_arm[COMPARE_ALONE_ARM]["arm_bucket"] == "arm_d"
    assert by_arm[COMPARE_ALONE_ARM]["candidate_id"] == f"{tid}_s42_{COMPARE_ALONE_ARM}_r0"
    assert by_arm[COMPARE_ALONE_ARM]["reasoning_text"] == "Compare frontier alone thought."
    assert by_arm[COMPARE_ALONE_ARM]["candidate_code"] == _CLEAN_KERNEL

    assert by_arm[COMPARE_PLUS_FT_ARM]["arm_bucket"] == "arm_e"
    assert by_arm[COMPARE_PLUS_FT_ARM]["candidate_id"] == f"{tid}_s42_arm_e_r1"
    assert by_arm[COMPARE_PLUS_FT_ARM]["raw_metadata"]["candidate_id"] == f"{tid}_s42_arm_e_r1"
    assert by_arm[COMPARE_PLUS_FT_ARM]["reasoning_text"] == "Compare + FT thought."
    assert by_arm[COMPARE_PLUS_FT_ARM]["candidate_code"] == _VARIANT_KERNEL_2

    assert by_arm[COMPARE_PLUS_BASE_ARM]["arm_bucket"] == "arm_f"
    assert by_arm[COMPARE_PLUS_BASE_ARM]["candidate_id"] == "arm_f_r1"
    assert by_arm[COMPARE_PLUS_BASE_ARM]["reasoning_text"] == "Compare + Base already remapped thought."

    # Collision guard: primary already contains arm_d colliding with compare's remapped arm_a -> arm_d
    p_dup = tmp_path / "primary_dup.jsonl"
    dup_row = _make_ann_row(
        arm=COMPARE_ALONE_ARM,
        arm_bucket="arm_d",
        cid=f"{tid}_s42_{COMPARE_ALONE_ARM}_r0",
        reasoning="Duplicate arm_d",
        code=_CLEAN_KERNEL,
        speedup=1.20,
    )
    p_dup.write_text("\n".join(json.dumps(r) for r in [*primary_rows, dup_row]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Overlapping"):
        combine_two_frontier_annotated_files(p_dup, c_path)

    # Internal conflict guard inside compare file (arm_a and arm_d with same mapped key)
    c_conflict = tmp_path / "compare_conflict.jsonl"
    c_conflict.write_text("\n".join(json.dumps(r) for r in [compare_rows[0], dup_row]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting arms"):
        combine_two_frontier_annotated_files(p_path, c_conflict)


def test_factorial_2x3_multi_baseline_legacy_dual_and_triple_markdown() -> None:
    # (a) Legacy fixture without any multi-baseline keys
    legacy_ms = _build_complete_6arm_multiseed()
    legacy_fac = compute_factorial_2x3_summary(
        legacy_ms,
        primary_frontier_label="Gemini-4-Neon",
        compare_frontier_label="Claude-Fable-5.2",
    )
    assert legacy_fac["schema_version"] == SCHEMA_VERSION
    legacy_mei = legacy_fac["overall_core"]["main_effects_and_interaction"]
    assert legacy_mei["backbone_averaged_rl_lift"]["effective_geomean_speedup_vs_halo_default_all"] is None
    assert legacy_mei["backbone_averaged_rl_lift"]["geomean_refinement_gain_vs_r0"] is None
    assert legacy_mei["backbone_averaged_rl_lift"]["effective_geomean_speedup_vs_halo_best_all"] is None

    md_legacy = format_factorial_2x3_markdown(legacy_fac)
    assert (
        "| Frontier | Local Arm | Eff-Geo (vs Compiled) | vs Halo Default | Beat Default | R0→Best Gain |" in md_legacy
    )
    assert "vs Halo Best" not in md_legacy
    assert "Beat Halo Best" not in md_legacy
    assert "| Gemini-4-Neon | +KernelForge FT | 1.500x | — | — | — |" in md_legacy
    # Main effects should not append absent multi-baseline deltas
    mei_section_legacy = md_legacy.split("### Main Effects & Interaction", 1)[1]
    assert "vs Halo Default" not in mei_section_legacy
    assert "R0→Best Gain" not in mei_section_legacy

    # (b) Dual-baseline fixture (vs Compiled + vs Halo Default + Beat Default + R0->Best Gain, NO Halo Best)
    dual_ms = copy.deepcopy(legacy_ms)
    dual_extras = {
        PRIMARY_ALONE_ARM: (2.00, 2.10, 0.85, 1.10),
        PRIMARY_PLUS_FT_ARM: (2.60, 2.70, 0.95, 1.40),
        PRIMARY_PLUS_BASE_ARM: (1.80, 1.90, 0.75, 1.00),
        COMPARE_ALONE_ARM: (1.90, 2.00, 0.80, 1.05),
        COMPARE_PLUS_FT_ARM: (2.30, 2.40, 0.90, 1.25),
        COMPARE_PLUS_BASE_ARM: (1.70, 1.80, 0.70, 0.95),
    }
    for arm_name, (hd_eff, hd_pass, beat_def, r0_gain) in dual_extras.items():
        cell = dual_ms["overall_core"]["arms"][arm_name]
        cell["effective_geomean_speedup_vs_halo_default_all"] = hd_eff
        cell["geomean_speedup_vs_halo_default_passing"] = hd_pass
        cell["beat_halo_default_rate"] = beat_def
        cell["geomean_refinement_gain_vs_r0"] = r0_gain

    dual_fac = compute_factorial_2x3_summary(
        dual_ms,
        primary_frontier_label="Gemini-4-Neon",
        compare_frontier_label="Claude-Fable-5.2",
    )
    dual_core = dual_fac["overall_core"]
    # Primary RL lift: B - C -> hd_eff: 2.60 - 1.80 = 0.80, beat_def: 0.20, r0_gain: 0.40
    assert dual_core["cohorts"]["primary"]["rl_lift_ft_vs_base"][
        "effective_geomean_speedup_vs_halo_default_all"
    ] == pytest.approx(0.80)
    assert dual_core["cohorts"]["primary"]["rl_lift_ft_vs_base"]["beat_halo_default_rate"] == pytest.approx(0.20)
    assert dual_core["cohorts"]["primary"]["rl_lift_ft_vs_base"]["geomean_refinement_gain_vs_r0"] == pytest.approx(
        0.40
    )
    # Compare RL lift: E - F -> hd_eff: 2.30 - 1.70 = 0.60, beat_def: 0.20, r0_gain: 0.30
    assert dual_core["cohorts"]["compare"]["rl_lift_ft_vs_base"][
        "effective_geomean_speedup_vs_halo_default_all"
    ] == pytest.approx(0.60)
    assert dual_core["cohorts"]["compare"]["rl_lift_ft_vs_base"]["geomean_refinement_gain_vs_r0"] == pytest.approx(
        0.30
    )

    dual_mei = dual_core["main_effects_and_interaction"]
    assert dual_mei["backbone_averaged_rl_lift"]["effective_geomean_speedup_vs_halo_default_all"] == pytest.approx(
        0.70
    )
    assert dual_mei["backbone_averaged_rl_lift"]["geomean_refinement_gain_vs_r0"] == pytest.approx(0.35)
    assert dual_mei["backbone_averaged_tandem_ft_vs_alone"][
        "effective_geomean_speedup_vs_halo_default_all"
    ] == pytest.approx(0.50)
    assert dual_mei["frontier_x_rl_interaction"]["effective_geomean_speedup_vs_halo_default_all"] == pytest.approx(
        0.20
    )
    assert dual_mei["frontier_x_rl_interaction"]["geomean_refinement_gain_vs_r0"] == pytest.approx(0.10)

    md_dual = format_factorial_2x3_markdown(dual_fac)
    assert "vs Halo Best" not in md_dual
    assert "| Gemini-4-Neon | +KernelForge FT | 1.500x | 2.600x | 95.0% | 1.400x |" in md_dual
    mei_section_dual = md_dual.split("### Main Effects & Interaction", 1)[1]
    assert "vs Halo Default +0.700x" in mei_section_dual
    assert "R0→Best Gain +0.350x" in mei_section_dual
    assert "vs Halo Default +0.500x" in mei_section_dual
    assert "vs Halo Default +0.200x" in mei_section_dual

    # (c) Triple-baseline fixture (+ vs Halo Best conditional columns) & partial-matrix alignment
    triple_ms = copy.deepcopy(dual_ms)
    triple_ms["overall_core"]["arms"][PRIMARY_PLUS_FT_ARM]["effective_geomean_speedup_vs_halo_best_all"] = 1.18
    triple_ms["overall_core"]["arms"][PRIMARY_PLUS_FT_ARM]["beat_halo_best_rate"] = 0.75
    triple_ms["overall_core"]["arms"][PRIMARY_PLUS_BASE_ARM]["effective_geomean_speedup_vs_halo_best_all"] = 0.92
    triple_ms["overall_core"]["arms"][PRIMARY_PLUS_BASE_ARM]["beat_halo_best_rate"] = 0.25

    triple_fac = compute_factorial_2x3_summary(
        triple_ms,
        primary_frontier_label="Gemini-4-Neon",
        compare_frontier_label="Claude-Fable-5.2",
    )
    assert triple_fac["overall_core"]["cohorts"]["primary"]["rl_lift_ft_vs_base"][
        "effective_geomean_speedup_vs_halo_best_all"
    ] == pytest.approx(0.26)
    md_triple = format_factorial_2x3_markdown(triple_fac)
    assert "| vs Halo Best | Beat Halo Best |" in md_triple
    assert "| Gemini-4-Neon | +KernelForge FT | 1.500x | 2.600x | 95.0% | 1.400x | 1.180x | 75.0% |" in md_triple
    # Cells without halo_best still render cleanly with em-dash
    assert "| Claude-Fable-5.2 | +KernelForge FT | 1.340x | 2.300x | 90.0% | 1.250x | — | — |" in md_triple

    # Partial triple-baseline matrix keeps critical test invariant AND uniform column count
    partial_triple_arms = {
        k: v
        for k, v in triple_ms["overall_core"]["arms"].items()
        if k in {PRIMARY_ALONE_ARM, PRIMARY_PLUS_FT_ARM, PRIMARY_PLUS_BASE_ARM, COMPARE_ALONE_ARM}
    }
    md_partial_triple = format_factorial_2x3_markdown(
        compute_factorial_2x3_summary(
            {"overall_core": {"arms": partial_triple_arms}},
            primary_frontier_label="Gemini-4-Neon",
            compare_frontier_label="Claude-Fable-5.2",
        )
    )
    assert "| Claude-Fable-5.2 | +KernelForge FT | — |" in md_partial_triple
    table_lines = [ln for ln in md_partial_triple.splitlines() if ln.startswith("| ")]
    col_counts = {ln.count("|") for ln in table_lines}
    assert len(col_counts) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
