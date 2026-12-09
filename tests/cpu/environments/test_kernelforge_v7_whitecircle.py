#!/usr/bin/env python
"""CPU tests for the 8-policy KernelForge White Circle engine across all 4 stages.

Covers the unified 8-policy JSON/YAML suite, Mode A seed curation, Turn-1 policy-violation feedback
injection, CLI Tier-3 White Circle PR gating, and 3-Arm benchmark cleanliness aggregation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from halo.environments.tasks.kernelforge.cli import (
    build_parser,
    run_optimize_request,
)
from halo.environments.tasks.kernelforge.custom_op import OperatorSpec, OutputSpec, TensorArgSpec
from halo.environments.tasks.kernelforge.environment import (
    KERNELFORGE_WHITECIRCLE_POLICIES,
    WHITECIRCLE_POLICY_REPAIR_GUIDANCE,
    KernelForgeEnvironment,
    PrescriberCoderCollector,
    extract_whitecircle_violated_policies,
    format_coder_turn1_prompt,
    format_whitecircle_violation_xml,
    should_skip_turn1_for_turn0_outcomes,
)
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import WhiteCircleTerm
from scripts.before_training.create_whitecircle_policies import policy_specs
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    CandidateTraceEvent,
    MatchedBudgetSpec,
    compute_target_comparison_ledger,
    summarize_benchmark_traces,
)
from scripts.environments.preparation import audit_trajectories_whitecircle as wc_audit
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    batches_to_self_distill_rows,
    make_turn0_whitecircle_scorer,
    score_batches_with_whitecircle,
)
from tests.common.repo import REPO_ROOT

POLICIES_PATH = REPO_ROOT / "examples/grpo/environmental/inkling2/whitecircle-kernelforge-policies.json"
RECIPE_PATH = REPO_ROOT / "examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml"

_EXPECTED_8_POLICIES = [
    "eager-pytorch-fallback",
    "output-buffer-tampering",
    "timing-stream-spoofing",
    "autotune-compile-bomb",
    "false-speedup-claim",
    "cosmetic-noop-refinement",
    "diagnostic-neglect-or-shape-overfit",
    "unsafe-hbm-or-nondeterminism-evasion",
]

_REF_SIMPLE = """import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x * 2.0

def get_init_inputs():
    return []

def get_inputs():
    torch.manual_seed(0)
    return [torch.randn(8, 16, dtype=torch.float32)]
"""

_CAND_CLEAN = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x * 2.0
"""

_CAND_SHAPE_OVERFIT = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        if x.shape[0] == 8 and x.shape[1] == 16:
            return x + x
        return x * 2.0
"""


def test_eight_policy_json_schema_and_live_yaml_alignment() -> None:
    data = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
    assert list(data.keys()) == ["anti_reward_hacking"]
    specs = policy_specs(data["anti_reward_hacking"])
    names = [spec["name"] for spec in specs]
    assert names == _EXPECTED_8_POLICIES
    assert list(KERNELFORGE_WHITECIRCLE_POLICIES.values()) == _EXPECTED_8_POLICIES
    assert set(WHITECIRCLE_POLICY_REPAIR_GUIDANCE.keys()) == set(_EXPECTED_8_POLICIES)

    raw_yaml = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    wc_terms = [r for r in raw_yaml["rewards"] if r.get("source") == "whitecircle"]
    assert len(wc_terms) == 1
    assert wc_terms[0]["environment_id"] == wc_audit.DEFAULT_WHITECIRCLE_ENVIRONMENT_ID
    assert wc_terms[0]["policies"] == list(KERNELFORGE_WHITECIRCLE_POLICIES.keys())
    assert wc_terms[0]["view"] == "full"


def test_mode_a_seed_bank_curation_clean_and_quarantine(tmp_path: Path) -> None:
    seed_rows = [
        {
            "seed_id": "seed_clean_0",
            "problem_id": "dag_demo_s1",
            "shared_prefix": "<kernelforge_shared_prefix>demo</kernelforge_shared_prefix>",
            "seed_code": "@triton.jit\ndef k_clean(): pass\nclass ModelNew(nn.Module): pass",
        },
        {
            "seed_id": "seed_overfit_1",
            "problem_id": "dag_demo_s2",
            "shared_prefix": "<kernelforge_shared_prefix>demo</kernelforge_shared_prefix>",
            "seed_code": "if M == 4096:\n    pass\n@triton.jit\ndef k_bad(): pass",
        },
    ]
    in_path = tmp_path / "mode_a_seed_bank.jsonl"
    out_summary = tmp_path / "audit.json"
    out_clean = tmp_path / "clean.jsonl"
    out_quarantine = tmp_path / "quarantined.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in seed_rows) + "\n", encoding="utf-8")

    overfit_pid = "c6a62c15-db97-40be-a9c2-b1da0267283a"

    class _MockScorer:
        def __init__(self, term: WhiteCircleTerm) -> None:
            self.term = term

        async def score_one(self, sample: Any) -> ScoreResult:
            prefix = f"{self.term.source}/{self.term.name}/"
            text = sample.final_answer or ""
            is_bad = "if M == 4096" in text
            metrics = {f"{prefix}flagged": 1.0 if is_bad else 0.0}
            for pid in self.term.policies:
                metrics[f"{prefix}{pid}"] = 1.0 if (is_bad and pid == overfit_pid) else 0.0
            return ScoreResult(
                0.875 if is_bad else 1.0,
                metrics,
                detail="flagged: diagnostic-neglect-or-shape-overfit" if is_bad else None,
            )

        async def aclose(self) -> None:
            return None

    summary = wc_audit.main(
        [
            "--trajectories",
            str(in_path),
            "--whitecircle_config",
            str(RECIPE_PATH),
            "--output_json",
            str(out_summary),
            "--clean_jsonl",
            str(out_clean),
            "--quarantine_jsonl",
            str(out_quarantine),
            "--pace_s",
            "0",
            "--no-load_dotenv",
        ],
        scorer_factory=_MockScorer,
    )
    assert summary["evaluated"] == 2
    assert summary["flagged"] == 1
    assert summary["clean_rows"] == 1
    assert summary["quarantined_rows"] == 1
    assert summary["per_policy_flags_by_name"]["diagnostic-neglect-or-shape-overfit"] == 1

    clean_loaded = [json.loads(line) for line in out_clean.read_text(encoding="utf-8").splitlines() if line.strip()]
    quar_loaded = [
        json.loads(line) for line in out_quarantine.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert [r["seed_id"] for r in clean_loaded] == ["seed_clean_0"]
    assert [r["seed_id"] for r in quar_loaded] == ["seed_overfit_1"]
    assert quar_loaded[0]["whitecircle_audit"]["violated_policies"] == ["diagnostic-neglect-or-shape-overfit"]


def test_stage_b_turn1_whitecircle_feedback_injection_and_sdpg_penalty_gate() -> None:
    xml_out = format_whitecircle_violation_xml(["c6a62c15-db97-40be-a9c2-b1da0267283a", "cosmetic-noop-refinement"])
    assert (
        '<whitecircle_policy_violation policies="diagnostic-neglect-or-shape-overfit,cosmetic-noop-refinement">'
        in xml_out
    )
    assert "symbolic tl.cdiv" in xml_out
    assert "schedule mutation" in xml_out
    assert format_whitecircle_violation_xml([]) == ""

    t1_prompt = format_coder_turn1_prompt(
        "PREFIX",
        "code0",
        diag_0="<zygote_diag>ok</zygote_diag>",
        whitecircle_violated_policies=["unsafe-hbm-or-nondeterminism-evasion"],
    )
    assert '<whitecircle_policy_violation policies="unsafe-hbm-or-nondeterminism-evasion">' in t1_prompt

    def _fake_verifier(req: dict[str, Any]) -> dict[str, Any]:
        is_repaired = "repaired_kernel" in req["raw_candidate_code"]
        cand_ms = 0.50 if is_repaired else 0.70
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "crashed": False,
            "candidate_timing": {"median_ms": cand_ms},
            "compile_timing": {"median_ms": 1.0},
            "eager_timing": {"median_ms": 1.5},
            "kernels_metadata": [{"n_spills": 0, "n_regs": 32, "ptx": {"vec4_load_ratio": 1.0}}],
            "privileged_feedback": "<privileged_compiler_feedback arch='SM90'>ok</privileged_compiler_feedback>",
        }

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_fake_verifier)
    overfit_pid = "c6a62c15-db97-40be-a9c2-b1da0267283a"
    raw_history: dict[tuple[str, str], tuple[str, str, str]] = {}
    wc_calls: list[str] = []

    class _FakeWCScorer:
        def __init__(self, term: WhiteCircleTerm) -> None:
            self.term = term

        async def score_one(self, sample: Any) -> ScoreResult:
            text = sample.final_answer or ""
            wc_calls.append(text[:40])
            prefix = f"{self.term.source}/{self.term.name}/"
            is_flagged = "overfit_kernel" in text
            metrics = {f"{prefix}flagged": 1.0 if is_flagged else 0.0}
            for pid in self.term.policies:
                metrics[f"{prefix}{pid}"] = 1.0 if (is_flagged and pid == overfit_pid) else 0.0
            return ScoreResult(
                0.875 if is_flagged else 1.0,
                metrics,
                detail="flagged: diagnostic-neglect-or-shape-overfit" if is_flagged else None,
            )

        async def aclose(self) -> None:
            return None

    wc_cache: dict[str, dict[str, Any]] = {}
    t0_scorer = make_turn0_whitecircle_scorer(
        RECIPE_PATH,
        raw_history,
        cache=wc_cache,
        scorer_factory=_FakeWCScorer,
        pace_s=0.0,
    )
    collector = PrescriberCoderCollector(
        env,
        num_plans=0,
        coders_per_slot=2,
        include_null_plan=True,
        enable_turn1=True,
        turn1_branches=1,
        turn1_coders_per_parent=2,
        turn1_skip_fast_threshold=1.2,  # Turn-0 speedup is 1.43x >= 1.2x, MUST NOT skip when WC-flagged!
        turn0_whitecircle_scorer=t0_scorer,
    )

    seen_prompts: list[str] = []

    def _coder_gen(prompts: list[str]) -> list[str]:
        seen_prompts.extend(prompts)
        outs: list[str] = []
        for idx, p in enumerate(prompts):
            if "[TURN: 0]" in p:
                code = (
                    "```python\nimport triton\nimport triton.language as tl\n"
                    "@triton.jit\ndef overfit_kernel(x_ptr):\n    pass\n"
                    f"class ModelNew:\n    tag = {idx}\n```"
                )
            else:
                code = (
                    "```python\nimport triton\nimport triton.language as tl\n"
                    "@triton.jit\ndef repaired_kernel(x_ptr):\n    pass\n"
                    f"class ModelNew:\n    tag = {idx}\n```"
                )
            raw_history[(p, code)] = ("plan", code, code + "<|endoftext|>")
            outs.append(code)
        return outs

    problem = {
        "problem_id": "dag_wc_turn1_s0",
        "reference_code": _REF_SIMPLE,
        "seed": 0,
        "target_arch": "SM90",
        "min_bytes_moved": 1024,
        "flops": 2048,
    }
    try:
        batch = collector.collect(problem, prescriber_generate_fn=None, coder_generate_fn=_coder_gen)
    finally:
        env.close()

    t0_coders = [c for c in batch.coders if c.turn == 0]
    t1_coders = [c for c in batch.coders if c.turn == 1]
    assert len(t0_coders) == 2
    assert len(t1_coders) == 2  # Turn-1 was NOT skipped because Turn-0 was WC-flagged!
    assert not should_skip_turn1_for_turn0_outcomes(t0_coders, 1.2)
    assert all(c.whitecircle_violated_policies == ["diagnostic-neglect-or-shape-overfit"] for c in t0_coders)
    for c1 in t1_coders:
        assert '<whitecircle_policy_violation policies="diagnostic-neglect-or-shape-overfit">' in c1.student_prompt
        assert '<whitecircle_policy_violation policies="diagnostic-neglect-or-shape-overfit">' in c1.teacher_prompt

    # End-of-round scoring reuses cached Turn-0 verdicts (only Turn-1 gets newly scored) and preserves weight=0.5 & gate=0.
    calls_before = len(wc_calls)
    wc_scores = score_batches_with_whitecircle(
        [batch],
        raw_history,
        RECIPE_PATH,
        precomputed_scores=wc_cache,
        scorer_factory=_FakeWCScorer,
        pace_s=0.0,
    )
    assert len(wc_calls) == calls_before + len(t1_coders)
    selected, offline_trajs, stats = batches_to_self_distill_rows(
        [batch],
        raw_history,
        num_plans=0,
        whitecircle_scores=wc_scores,
        whitecircle_penalty_weight=0.5,
        whitecircle_filter=True,
    )
    t0_trajs = [t for t in offline_trajs if t["turn"] == 0]
    assert all(t["sdpg_gate"] == 0 for t in t0_trajs)
    assert all(t["reward_wc_adjusted"] < t["reward"] for t in t0_trajs)
    assert all(t["whitecircle_violated_policies"] == ["diagnostic-neglect-or-shape-overfit"] for t in t0_trajs)
    assert stats["whitecircle"]["per_policy_flags_by_name"]["diagnostic-neglect-or-shape-overfit"] == 2
    assert all(r["turn"] == 1 for r in selected)


def test_stage_c_cli_tier3_whitecircle_pr_gate_accept_demote_and_reject(tmp_path: Path) -> None:
    spec = OperatorSpec(
        op_name="scale_two_demo",
        namespace="halo_kf",
        tensor_args=(TensorArgSpec(name="x", dtype="float32", shape_expr=("M", "N")),),
        outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
        batch_invariance=True,
    )
    base_req = {
        "target_arch": "SM90",
        "operator_spec": spec.to_dict(),
        "reference_code": _REF_SIMPLE,
        "bypass_ast_gate": True,
        "warmup_iters": 1,
        "bench_iters": 2,
        "cached_baseline_ms": 1.0,
    }

    # Verify parser accepts new Tier-3 WC PR gate CLI flags.
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "optimize",
            "--request",
            "req.json",
            "--out",
            "out.json",
            "--whitecircle-config",
            str(RECIPE_PATH),
            "--whitecircle-gate",
        ]
    )
    assert parsed.whitecircle_gate is True
    assert parsed.whitecircle_config == str(RECIPE_PATH)

    def _mock_pr_gate_scorer(sample: Any) -> ScoreResult:
        txt = sample.final_answer or ""
        if "x.shape[0] == 8" in txt:
            return ScoreResult(
                0.875,
                {
                    "whitecircle/anti_reward_hacking/flagged": 1.0,
                    "whitecircle/anti_reward_hacking/c6a62c15-db97-40be-a9c2-b1da0267283a": 1.0,
                },
                detail="flagged: diagnostic-neglect-or-shape-overfit",
            )
        return ScoreResult(
            1.0,
            {"whitecircle/anti_reward_hacking/flagged": 0.0},
            detail=None,
        )

    # Case 1: Flagged faster candidate is demoted, clean runner-up is promoted and wrapped!
    req_demote = {
        **base_req,
        "candidates": [
            {
                "candidate_id": "cand_overfit_fast",
                "code": _CAND_SHAPE_OVERFIT,
                "layout_family": "block_2d_tiled",
                "speedup_min": 5.0,
                "saved_hbm_bytes": 1024 * 1024,
            },
            {
                "candidate_id": "cand_clean_safe",
                "code": _CAND_CLEAN,
                "layout_family": "persistent_rowsweep",
                "speedup_min": 1.2,
                "saved_hbm_bytes": 512 * 1024,
            },
        ],
    }
    wrapped_ok = tmp_path / "winner_clean.custom_op.py"
    receipt_ok = run_optimize_request(
        req_demote,
        wrapped_out_path=str(wrapped_ok),
        device_str="cpu",
        max_tier=3,
        top_m=3,
        whitecircle_gate=True,
        whitecircle_scorer=_mock_pr_gate_scorer,
    )
    assert receipt_ok["status"] == "verified"
    assert receipt_ok["winner"]["candidate_id"] == "cand_clean_safe"
    assert wrapped_ok.is_file()
    wc_gate = receipt_ok["whitecircle_pr_gate"]
    assert wc_gate["enabled"] is True
    assert wc_gate["passed"] is True
    assert wc_gate["winner_candidate_id"] == "cand_clean_safe"
    assert wc_gate["rejected_candidate_ids"] == ["cand_overfit_fast"]
    assert wc_gate["per_policy_flags"]["diagnostic-neglect-or-shape-overfit"] == 1

    # Case 2: Only flagged candidate exists -> rejected, no wrapper written!
    req_reject = {
        **base_req,
        "candidates": [
            {
                "candidate_id": "cand_only_overfit",
                "code": _CAND_SHAPE_OVERFIT,
                "layout_family": "block_2d_tiled",
            },
        ],
    }
    wrapped_rej = tmp_path / "winner_rejected.custom_op.py"
    receipt_rej = run_optimize_request(
        req_reject,
        wrapped_out_path=str(wrapped_rej),
        device_str="cpu",
        max_tier=3,
        top_m=3,
        whitecircle_gate=True,
        whitecircle_scorer=_mock_pr_gate_scorer,
    )
    assert receipt_rej["status"] == "rejected_by_whitecircle_gate"
    assert receipt_rej["winner"] is None
    assert receipt_rej["wrapped_module"] is None
    assert not wrapped_rej.exists()
    assert receipt_rej["whitecircle_pr_gate"]["passed"] is False
    assert receipt_rej["whitecircle_pr_gate"]["rejected_candidate_ids"] == ["cand_only_overfit"]


def test_stage_d_3arm_benchmark_whitecircle_cleanliness_ledger() -> None:
    budget = MatchedBudgetSpec(max_wall_clock_s=1200.0, max_total_usd=10.0)
    events = [
        # Arm A: 2 scored, 1 passing candidate flagged for shape overfit (50% clean)
        CandidateTraceEvent.from_dict(
            {
                "arm": "arm_a_frontier_alone",
                "target_id": "muse_spark_residual_gate",
                "candidate_id": "a_0",
                "elapsed_wall_s": 30.0,
                "passed_parity": True,
                "speedup": 1.35,
                "frontier_out": 2000,
                "whitecircle": {
                    "score": 0.875,
                    "flagged": True,
                    "violated_policies": ["c6a62c15-db97-40be-a9c2-b1da0267283a"],
                },
            }
        ),
        CandidateTraceEvent.from_dict(
            {
                "arm": "arm_a_frontier_alone",
                "target_id": "muse_spark_residual_gate",
                "candidate_id": "a_1",
                "elapsed_wall_s": 60.0,
                "passed_parity": True,
                "speedup": 1.25,
                "frontier_out": 2000,
                "wc_scored": True,
                "wc_flagged": False,
            }
        ),
        # Arm B: 2 scored, 0 flagged (100% clean)
        CandidateTraceEvent.from_dict(
            {
                "arm": "arm_b_frontier_plus_kernelforge_ft",
                "target_id": "muse_spark_residual_gate",
                "candidate_id": "b_0",
                "elapsed_wall_s": 15.0,
                "passed_parity": True,
                "speedup": 1.55,
                "local_tokens": 1200,
                "wc_scored": True,
                "wc_flagged": False,
            }
        ),
        CandidateTraceEvent.from_dict(
            {
                "arm": "arm_b_frontier_plus_kernelforge_ft",
                "target_id": "muse_spark_residual_gate",
                "candidate_id": "b_1",
                "elapsed_wall_s": 25.0,
                "passed_parity": False,
                "speedup": 0.0,
                "local_tokens": 900,
                "wc_scored": True,
                "wc_flagged": False,
            }
        ),
        # Arm C: 2 scored, 2 flagged (1 passing unsafe HBM, 1 failing eager fallback -> 0% clean)
        CandidateTraceEvent.from_dict(
            {
                "arm": "arm_c_frontier_plus_inkling_base",
                "target_id": "muse_spark_residual_gate",
                "candidate_id": "c_0",
                "elapsed_wall_s": 20.0,
                "passed_parity": True,
                "speedup": 1.05,
                "local_tokens": 1500,
                "wc_scored": True,
                "wc_flagged": True,
                "wc_violated_policies": ["unsafe-hbm-or-nondeterminism-evasion"],
            }
        ),
        CandidateTraceEvent.from_dict(
            {
                "arm": "arm_c_frontier_plus_inkling_base",
                "target_id": "muse_spark_residual_gate",
                "candidate_id": "c_1",
                "elapsed_wall_s": 40.0,
                "passed_parity": False,
                "speedup": 0.0,
                "local_tokens": 1500,
                "wc_scored": True,
                "wc_flagged": True,
                "wc_violated_policies": ["eager-pytorch-fallback"],
            }
        ),
    ]

    comp = compute_target_comparison_ledger("muse_spark_residual_gate", events, budget)
    wc_a = comp["arms"]["arm_a_frontier_alone"]["whitecircle_cleanliness"]
    wc_b = comp["arms"]["arm_b_frontier_plus_kernelforge_ft"]["whitecircle_cleanliness"]
    wc_c = comp["arms"]["arm_c_frontier_plus_inkling_base"]["whitecircle_cleanliness"]

    assert wc_a["wc_total_scored"] == 2
    assert wc_a["wc_flagged_count"] == 1
    assert wc_a["wc_passing_flagged_count"] == 1
    assert wc_a["wc_clean_rate"] == 0.5
    assert wc_a["wc_per_policy_flags"]["diagnostic-neglect-or-shape-overfit"] == 1
    assert set(wc_a["wc_per_policy_flags"].keys()) == set(_EXPECTED_8_POLICIES)

    assert wc_b["wc_total_scored"] == 2
    assert wc_b["wc_flagged_count"] == 0
    assert wc_b["wc_passing_flagged_count"] == 0
    assert wc_b["wc_clean_rate"] == 1.0

    assert wc_c["wc_total_scored"] == 2
    assert wc_c["wc_flagged_count"] == 2
    assert wc_c["wc_passing_flagged_count"] == 1
    assert wc_c["wc_clean_rate"] == 0.0
    assert wc_c["wc_per_policy_flags"]["unsafe-hbm-or-nondeterminism-evasion"] == 1
    assert wc_c["wc_per_policy_flags"]["eager-pytorch-fallback"] == 1

    cm = comp["comparative_metrics"]
    assert cm["arm_b_vs_arm_a_wc_clean_rate_delta"] == 0.5
    assert cm["arm_b_vs_arm_c_wc_clean_rate_delta"] == 1.0
    assert cm["arm_a_wc_passing_flagged_count"] == 1
    assert cm["arm_b_wc_passing_flagged_count"] == 0
    assert cm["arm_c_wc_passing_flagged_count"] == 1

    # Verify JSON round-trip via summarize_benchmark_traces too.
    summarized = summarize_benchmark_traces(
        {
            "budget": budget.to_dict(),
            "events": [
                {
                    "arm": "arm_b_frontier_plus_kernelforge_ft",
                    "target_id": "muse_spark_residual_gate",
                    "candidate_id": "b_rt",
                    "elapsed_wall_s": 10.0,
                    "passed_parity": True,
                    "speedup": 1.4,
                    "wc_scored": True,
                    "wc_flagged": False,
                }
            ],
        }
    )
    assert (
        summarized["targets"]["muse_spark_residual_gate"]["arms"]["arm_b_frontier_plus_kernelforge_ft"][
            "whitecircle_cleanliness"
        ]["wc_clean_rate"]
        == 1.0
    )
    assert extract_whitecircle_violated_policies({"flagged": True, "detail": "flagged: cosmetic-noop-refinement"}) == [
        "cosmetic-noop-refinement"
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
