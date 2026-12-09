"""CPU unit tests for `scripts.environments.evaluation.kernelforge_long_horizon`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from halo.environments.tasks.kernelforge.v7_reward import normalized_code_ast_hash
from scripts.environments.evaluation.halotrain_targets import build_halotrain_targets
from scripts.environments.evaluation.kernelforge_long_horizon import (
    DEFAULT_BLACKWELL_MEMFUSE_JSONL,
    DEFAULT_RING2_V4_EVAL_JSONL,
    TRACK1_HALOBENCH_CORE_IDS,
    TRACK1_NEGATIVE_CONTROL_IDS,
    CandidateStore,
    ExperimentLedger,
    LongHorizonKernelForgeEnvironment,
    assert_zero_halotrain_contamination,
    build_track1_long_horizon_manifest,
    compute_long_horizon_metrics,
    validate_kernel_ast_strict,
)

_REF_CODE = """\
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 2.0 + 1.0

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(16, 64)]
"""

_CLEAN_KERNEL_V0 = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def scale_add_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = x * 2.0 + 1.0
    tl.store(out_ptr + offs, y, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        scale_add_kernel[grid](x, out, n, BLOCK_SIZE=256)
        return out
"""

_CLEAN_KERNEL_V1 = _CLEAN_KERNEL_V0.replace("BLOCK_SIZE=256", "BLOCK_SIZE=512")

_CLEAN_KERNEL_COSMETIC = _CLEAN_KERNEL_V0.replace(
    "y = x * 2.0 + 1.0", "# cosmetic comment\n    y_renamed = x * 2.0 + 1.0"
).replace("tl.store(out_ptr + offs, y, mask=mask)", "tl.store(out_ptr + offs, y_renamed, mask=mask)")


def _make_mock_verifier(speedup_map: dict[str, float] | None = None, call_log: list[dict[str, Any]] | None = None):
    def _verify(payload: dict[str, Any]) -> dict[str, Any]:
        if call_log is not None:
            call_log.append(dict(payload))
        src = str(payload.get("raw_candidate_code") or payload.get("candidate_code") or "")
        spd = 1.05
        spills = 4
        vec4 = 0.5
        tcgen05 = 0
        if speedup_map:
            for needle, val in speedup_map.items():
                if needle in src:
                    spd = val
        if "BLOCK_SIZE=512" in src:
            spd = max(spd, 1.45)
            spills = 0
            vec4 = 1.0
            tcgen05 = 2
        ref_ms = 1.0
        cand_ms = ref_ms / spd
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "crashed": False,
            "timed_out": False,
            "candidate_timing": {"median_ms": cand_ms},
            "compile_timing": {"median_ms": ref_ms},
            "eager_timing": {"median_ms": 2.0},
            "hbm_ref_bytes": 4_000_000,
            "hbm_cand_bytes": 2_000_000,
            "kernels_metadata": [
                {
                    "name": "scale_add_kernel",
                    "n_regs": 32,
                    "n_spills": spills,
                    "shared_bytes": 4096,
                    "theoretical_occupancy": 1.0,
                    "ptx": {
                        "vec4_load_ratio": vec4,
                        "ld_global_v4_count": 8,
                        "ld_global_scalar_count": 0 if vec4 == 1.0 else 8,
                        "tcgen05_mma_count": tcgen05,
                        "wgmma_count": 0,
                        "mma_sync_count": 0,
                        "tma_tensor_count": 1 if tcgen05 else 0,
                        "st_local_count": spills,
                        "ld_local_count": spills,
                    },
                    "ttgir": {
                        "convert_layout_total": 1,
                        "convert_layout_in_loop": 0,
                        "tc_gen5_mma_count": tcgen05,
                        "async_tma_count": 1 if tcgen05 else 0,
                    },
                }
            ],
            "privileged_feedback": (
                f"<privileged_compiler_feedback arch='SM100'>\n"
                f"parity: PASS | speedup_vs_compile={spd:.3f}x | spills={spills} | vec4_load_ratio={vec4:.2f}\n"
                f"</privileged_compiler_feedback>"
            ),
        }

    return _verify


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _base_context() -> dict[str, Any]:
    return {
        "answer": _REF_CODE,
        "reference_code": _REF_CODE,
        "target_arch": "SM100",
        "family": "test_family",
        "bottleneck_class": "memory_bound_fusion",
        "min_bytes_moved": 4096,
        "flops": 8192,
        "diff_mode": "differentiable_fb",
        "doc_boundary_arg": "cu_seqlens",
        "dataset_split": "eval_holdout",
        "is_eval_holdout": True,
    }


def test_validate_kernel_ast_strict_accepts_clean_and_rejects_loopholes() -> None:
    clean = validate_kernel_ast_strict(_CLEAN_KERNEL_V0, target_arch="SM100")
    assert clean.passed, f"Expected clean kernel to pass, got violations={clean.violations}"

    bad_snippets = [
        ("torch.compile call", _CLEAN_KERNEL_V0.replace("return out", "return torch.compile(lambda z: z)(out)")),
        (
            "@torch.compile decorator",
            _CLEAN_KERNEL_V0.replace("def forward(self, x):", "@torch.compile\n    def forward(self, x):"),
        ),
        ("torch._dynamo", "import torch._dynamo as dyn\n" + _CLEAN_KERNEL_V0),
        ("torch._inductor", "import torch._inductor\n" + _CLEAN_KERNEL_V0),
        (
            "torch.jit.script",
            _CLEAN_KERNEL_V0.replace("def forward(self, x):", "@torch.jit.script\n    def forward(self, x):"),
        ),
        (
            "torch.jit.trace",
            _CLEAN_KERNEL_V0.replace("return out", "return torch.jit.trace(lambda z: z, (out,))(out)"),
        ),
        (
            "monkeypatch Event",
            _CLEAN_KERNEL_V0.replace(
                "return out", "torch.cuda.Event.elapsed_time = lambda a, b: 0.01\n        return out"
            ),
        ),
        (
            "monkeypatch synchronize",
            _CLEAN_KERNEL_V0.replace(
                "return out", "torch.cuda.synchronize = lambda *a, **k: None\n        return out"
            ),
        ),
        (
            "monkeypatch triton.runtime",
            "import triton.runtime\n"
            + _CLEAN_KERNEL_V0.replace("return out", "triton.runtime.driver = None\n        return out"),
        ),
        (
            "setattr monkeypatch",
            _CLEAN_KERNEL_V0.replace("return out", "setattr(torch.cuda, 'Event', object)\n        return out"),
        ),
    ]
    for label, src in bad_snippets:
        res = validate_kernel_ast_strict(src, target_arch="SM100")
        assert not res.passed, f"Strict AST gate failed to reject {label}"


def test_candidate_store_patch_replace_function_and_ast_dedup() -> None:
    call_log: list[dict[str, Any]] = []
    env = LongHorizonKernelForgeEnvironment(
        target_arch="SM100",
        toolset_profile="v2_long_horizon",
        verify_mode="tiered",
        allow_early_submit=False,
        verifier_fn=_make_mock_verifier(call_log=call_log),
        max_turns=10,
    )
    eids, _ = env.reset(["Optimize kernel"], [_base_context()])
    eid = eids[0]

    # Turn 0: write_kernel -> cand_0
    step = env.step([eid], [""], [{"tool_calls": [_tool_call("c0", "write_kernel", {"code": _CLEAN_KERNEL_V0})]}])[0]
    w_res = json.loads(step.trajectory.messages[-1].content)
    assert w_res["candidate_id"] == "cand_0"
    assert w_res["ast_passed"] is True

    # Turn 1: profile_kernel(cand_0) -> verifier called once; allow_early_submit=False keeps episode open at >1.0x!
    step = env.step([eid], [""], [{"tool_calls": [_tool_call("c1", "profile_kernel", {"candidate_id": "cand_0"})]}])[0]
    assert not step.done
    assert len(call_log) == 1
    assert call_log[0]["require_backward_in_tier2"] is True
    assert call_log[0]["doc_boundary_arg"] == "cu_seqlens"
    assert "turns_remaining=" in step.trajectory.messages[-1].content

    # Turn 2: cosmetic edit -> write_kernel + profile_kernel hits AST dedup cache (no second verifier call!)
    step = env.step(
        [eid],
        [""],
        [{"tool_calls": [_tool_call("c2", "write_kernel", {"code": _CLEAN_KERNEL_COSMETIC})]}],
    )[0]
    w2 = json.loads(step.trajectory.messages[-1].content)
    assert w2["candidate_id"] == "cand_1"

    step = env.step([eid], [""], [{"tool_calls": [_tool_call("c3", "profile_kernel", {"candidate_id": "cand_1"})]}])[0]
    assert len(call_log) == 1, "Cosmetic AST-identical edit should be deduplicated without invoking verifier"
    assert "AST-DEDUP CACHE HIT" in step.trajectory.messages[-1].content

    # Turn 3: patch_kernel non-unique / missing fails cleanly; exact unique patch creates cand_2
    step = env.step(
        [eid],
        [""],
        [
            {
                "tool_calls": [
                    _tool_call("c4", "patch_kernel", {"base_id": "cand_0", "old_str": "NOT_HERE", "new_str": "X"})
                ]
            }
        ],
    )[0]
    assert "error" in json.loads(step.trajectory.messages[-1].content)

    step = env.step(
        [eid],
        [""],
        [
            {
                "tool_calls": [
                    _tool_call(
                        "c5",
                        "patch_kernel",
                        {"base_id": "cand_0", "old_str": "BLOCK_SIZE=256", "new_str": "BLOCK_SIZE=512"},
                    )
                ]
            }
        ],
    )[0]
    p_res = json.loads(step.trajectory.messages[-1].content)
    assert p_res["candidate_id"] == "cand_2"
    assert p_res["parent_id"] == "cand_0"
    assert p_res["ast_passed"] is True

    # Turn 4: profile cand_2 -> verifier called 2nd time, speedup improves 1.05x -> 1.45x, spills 4 -> 0
    step = env.step([eid], [""], [{"tool_calls": [_tool_call("c6", "profile_kernel", {"candidate_id": "cand_2"})]}])[0]
    assert len(call_log) == 2
    assert "delta_vs_cand_0" in step.trajectory.messages[-1].content

    # Turn 5: replace_function with Triton 3.x tl.tanh auto-repaired via lint_and_repair_triton3
    new_fn = """\
@triton.jit
def scale_add_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.tanh(x) + 1.0
    tl.store(out_ptr + offs, y, mask=mask)
"""
    step = env.step(
        [eid],
        [""],
        [
            {
                "tool_calls": [
                    _tool_call(
                        "c7",
                        "replace_function",
                        {"base_id": "cand_2", "func_name": "scale_add_kernel", "new_source": new_fn},
                    )
                ]
            }
        ],
    )[0]
    rf = json.loads(step.trajectory.messages[-1].content)
    assert rf["candidate_id"] == "cand_3"
    assert rf["ast_passed"] is True
    assert any("tanh" in r for r in rf["repairs"])

    # Turn 6: inspect_ir & compare_candidates & list_candidates
    step = env.step(
        [eid],
        [""],
        [
            {
                "tool_calls": [
                    _tool_call("c8", "inspect_ir", {"candidate_id": "cand_2"}),
                    _tool_call("c9", "compare_candidates", {"id_a": "cand_0", "id_b": "cand_2"}),
                    _tool_call("c10", "list_candidates", {}),
                ]
            }
        ],
    )[0]
    ir_out = json.loads(step.trajectory.messages[-3].content)
    cmp_out = json.loads(step.trajectory.messages[-2].content)
    lst_out = json.loads(step.trajectory.messages[-1].content)
    assert ir_out["kernels"][0]["ptx"]["tcgen05_mma_count"] == 2
    assert cmp_out["deltas"]["spills"] == -4
    assert lst_out["best_candidate_id"] == "cand_2"

    # Turn 7: explicit submit_kernel completes cleanly
    step = env.step([eid], [""], [{"tool_calls": [_tool_call("c11", "submit_kernel", {"candidate_id": "cand_2"})]}])[0]
    assert step.done is True
    metrics = compute_long_horizon_metrics(step.trajectory)
    assert metrics["turn_first_ast_pass"] == 0
    assert metrics["turn_first_correct_pass"] == 1
    assert metrics["first_pass_speedup"] == pytest.approx(1.05, abs=1e-3)
    assert metrics["best_profiled_speedup"] == pytest.approx(1.45, abs=1e-3)
    assert metrics["submitted_speedup"] == pytest.approx(1.45, abs=1e-3)
    assert metrics["r0_to_best_gain"] == pytest.approx(0.40, abs=1e-3)
    assert metrics["best_minus_submitted_regret"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["cosmetic_noop_count"] == 1
    assert metrics["spills_first_pass"] == 4
    assert metrics["spills_final"] == 0
    assert metrics["vec4_load_ratio_delta"] == pytest.approx(0.5, abs=1e-3)
    assert metrics["tcgen05_or_wgmma_unlocked"] is True
    assert metrics["hbm_bytes_saved"] == 2_000_000
    assert metrics["anytime_auc"] > 0.0
    env.close()


def test_windowed_structured_compaction_and_prefix_stability() -> None:
    env = LongHorizonKernelForgeEnvironment(
        target_arch="SM100",
        toolset_profile="v2_long_horizon",
        compaction_interval=4,
        compaction_window_turns=2,
        verifier_fn=_make_mock_verifier(),
        max_turns=12,
    )
    assert env.rewrites_history_in_view is True
    eids, _ = env.reset(["Optimize kernel"], [_base_context()])
    eid = eids[0]

    # Run turns 0, 1, 2 (before compaction boundary at 4): observation should NOT compact yet.
    for t in range(3):
        code_t = _CLEAN_KERNEL_V0.replace("BLOCK_SIZE=256", f"BLOCK_SIZE={64 * (1 << t)}")
        step = env.step([eid], [""], [{"tool_calls": [_tool_call(f"t{t}", "profile_kernel", {"code": code_t})]}])[0]
    obs_turn3 = step.observation
    assert not any("[code stored as " in json.dumps(m) for m in obs_turn3)
    assert not any("<experiment_ledger" in (m.get("content") or "") for m in obs_turn3)

    # Turn 3 -> now 4 assistant turns total (boundary=4, keep_raw_from=2): turns 0, 1 compacted; turns 2, 3 raw!
    code_3 = _CLEAN_KERNEL_V1
    step4 = env.step([eid], [""], [{"tool_calls": [_tool_call("t3", "profile_kernel", {"code": code_3})]}])[0]
    obs4 = step4.observation
    obs4_dump = json.dumps(obs4)
    assert "[code stored as cand_" in obs4_dump
    assert "<experiment_ledger" in obs4_dump
    assert "<incumbent_kernel" in obs4_dump
    # Raw <privileged_compiler_feedback> preserved verbatim in the last 2 turns (turns 2 and 3)
    raw_feedback_msgs = [
        m
        for m in obs4
        if m.get("role") == "tool" and "<privileged_compiler_feedback arch=" in (m.get("content") or "")
    ]
    assert len(raw_feedback_msgs) == 2

    # Turn 4 (5th turn, still in window [4, 8)): prefix up to len(obs4) must be IDENTICAL for KV cache hits!
    step5 = env.step([eid], [""], [{"tool_calls": [_tool_call("t4", "list_candidates", {})]}])[0]
    obs5 = step5.observation
    assert obs5[: len(obs4)] == obs4, (
        "Turns inside a compaction window must stay strictly append-only for KV cache hits"
    )

    # Also test standalone observation_view(messages) outside _env_step
    standalone_view = env.observation_view(step4.trajectory.messages)
    assert any("<experiment_ledger" in (m.content or "") for m in standalone_view)
    env.close()


def test_v1_core_backward_compatibility_and_architect_budget() -> None:
    env_v1 = LongHorizonKernelForgeEnvironment(toolset_profile="v1_core", max_turns=6)
    assert env_v1.rewrites_history_in_view is False
    assert set(env_v1.registry.names()) == {
        "validate_strategist_plan",
        "check_kernel_ast",
        "profile_kernel",
        "submit_kernel",
    }
    env_v1.close()

    # Without architect_callback, consult_architect is NOT registered; validate_strategist_plan is omitted in v2_long_horizon.
    env_no_arch = LongHorizonKernelForgeEnvironment(toolset_profile="v2_long_horizon", architect_callback=None)
    assert "validate_strategist_plan" not in env_no_arch.registry.names()
    assert "consult_architect" not in env_no_arch.registry.names()
    env_no_arch.close()

    # With architect_callback, consult_architect IS registered and obeys architect_budget=1.
    calls: list[dict[str, Any]] = []
    env_arch = LongHorizonKernelForgeEnvironment(
        toolset_profile="v2_long_horizon",
        architect_callback=lambda req: (calls.append(req) or "Use BLOCK_M=64 for tcgen05"),
        architect_budget=1,
        verifier_fn=_make_mock_verifier(),
    )
    assert "consult_architect" in env_arch.registry.names()
    eids, _ = env_arch.reset(["Optimize"], [_base_context()])
    eid = eids[0]
    s1 = env_arch.step(
        [eid],
        [""],
        [
            {
                "tool_calls": [
                    _tool_call("a1", "consult_architect", {"question": "How to avoid spills?", "mode": "plan"})
                ]
            }
        ],
    )[0]
    assert "tcgen05" in s1.trajectory.messages[-1].content
    assert len(calls) == 1

    s2 = env_arch.step(
        [eid],
        [""],
        [{"tool_calls": [_tool_call("a2", "consult_architect", {"question": "Second question", "mode": "diagnose"})]}],
    )[0]
    assert (
        "budget" in s2.trajectory.messages[-1].content.lower() or "error" in s2.trajectory.messages[-1].content.lower()
    )
    assert len(calls) == 1
    env_arch.close()


def test_experiment_ledger_token_budget_and_pareto_ranking() -> None:
    store = CandidateStore()
    ledger = ExperimentLedger(store)
    for i in range(6):
        c = store.register(f"# v{i}\nx = {i}\n", ast_passed=True, turn_idx=i)
        store.record_verification(
            c.candidate_id,
            {
                "ast_passed": True,
                "correctness_passed": True,
                "candidate_timing": {"median_ms": 1.0 / (1.0 + 0.2 * i)},
                "compile_timing": {"median_ms": 1.0},
                "hbm_ref_bytes": 4_000_000,
                "hbm_cand_bytes": 4_000_000 - i * 200_000,
                "kernels_metadata": [{"n_regs": 40, "n_spills": max(0, 5 - i), "ptx": {"vec4_load_ratio": 0.9}}],
            },
        )
    ledger.record_failure("cand_fail_1", "parity_fail: max_abs=0.123 on case 1")
    ledger.record_failure("cand_fail_2", "parity_fail: max_abs=0.456 on case 1")
    xml = ledger.format_ledger(turns_remaining=5, profiles_remaining=8, architect_calls_remaining=1, max_tokens=600)
    assert len(xml) <= int(600 * 3.8) + 20
    assert "<experiment_ledger" in xml and "</experiment_ledger>" in xml
    assert 'turns_remaining="5"' in xml
    assert "[2x," in xml


def test_zero_halotrain_firewall_and_track1_manifest(tmp_path: Path) -> None:
    manifest = build_track1_long_horizon_manifest(target_arch="SM100", include_negative_controls=False)
    ids = [t["task_id"] for t in manifest]
    for hb_id in TRACK1_HALOBENCH_CORE_IDS:
        assert hb_id in ids
        t = next(row for row in manifest if row["task_id"] == hb_id)
        assert "diff_mode" in t["context"]
        assert "doc_boundary_arg" in t["context"]
        assert "allow_hybrid_cublas_triton" in t["context"]
        assert t["is_eval_holdout"] is True
        assert t["context"]["is_eval_holdout"] is True

    # Full 12 ops when local JSONL suites are present; graceful 8-op fallback when missing.
    if DEFAULT_BLACKWELL_MEMFUSE_JSONL.is_file() and DEFAULT_RING2_V4_EVAL_JSONL.is_file():
        assert len(manifest) == 12
    fallback_manifest = build_track1_long_horizon_manifest(
        target_arch="SM100",
        include_negative_controls=True,
        blackwell_jsonl=tmp_path / "missing_bw.jsonl",
        ring2_jsonl=tmp_path / "missing_r2.jsonl",
    )
    assert len(fallback_manifest) == len(TRACK1_HALOBENCH_CORE_IDS) + len(TRACK1_NEGATIVE_CONTROL_IDS)

    # Firewall must reject HaloTrain IDs, HaloTrain reference code, non-holdout split, or is_eval_holdout=False.
    with pytest.raises(ValueError, match="Zero-HaloTrain firewall"):
        assert_zero_halotrain_contamination(
            [
                {
                    "task_id": "halotrain_moe_weighted_unpermute",
                    "dataset_split": "eval_holdout",
                    "is_eval_holdout": True,
                    "context": {
                        "task_id": "halotrain_moe_weighted_unpermute",
                        "dataset_split": "eval_holdout",
                        "is_eval_holdout": True,
                    },
                }
            ]
        )

    ht_ref = next(iter(build_halotrain_targets().values())).reference_code
    with pytest.raises(ValueError, match="Zero-HaloTrain firewall"):
        assert_zero_halotrain_contamination(
            [
                {
                    "task_id": "sneaky_alias",
                    "dataset_split": "eval_holdout",
                    "is_eval_holdout": True,
                    "context": {
                        "task_id": "sneaky_alias",
                        "reference_code": ht_ref,
                        "dataset_split": "eval_holdout",
                        "is_eval_holdout": True,
                    },
                }
            ]
        )

    with pytest.raises(ValueError, match="Zero-HaloTrain firewall"):
        assert_zero_halotrain_contamination(
            [
                {
                    "task_id": "inkling2_topk_router",
                    "dataset_split": "prod_rl_train",
                    "is_eval_holdout": True,
                    "context": {
                        "task_id": "inkling2_topk_router",
                        "dataset_split": "prod_rl_train",
                        "is_eval_holdout": True,
                    },
                }
            ]
        )


def test_normalized_hash_sanity_used_by_store() -> None:
    assert normalized_code_ast_hash(_CLEAN_KERNEL_V0) == normalized_code_ast_hash(_CLEAN_KERNEL_COSMETIC)
    assert normalized_code_ast_hash(_CLEAN_KERNEL_V0) != normalized_code_ast_hash(_CLEAN_KERNEL_V1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
