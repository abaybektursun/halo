#!/usr/bin/env python
"""CPU tests for the two-track Multi-Turn Agentic Evaluation Suite (Track A SWE + Track B KernelForge)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.tasks.kernelforge.environment import KernelForgeEnvironment
from halo.environments.tasks.kernelforge.trajectory_dataset import EVAL_HOLDOUT_SPLITS
from scripts.environments.evaluation.agentic_eval_suite import (
    AGENTIC_EVAL_SPLIT,
    DEFAULT_HALOBENCH_EVAL_IDS,
    FORBIDDEN_SANDBOX_FILENAMES,
    SWE_BUCKETS,
    AgenticSweTask,
    SeededSweEnvironment,
    build_agentic_kernelforge_tasks,
    build_agentic_swe_tasks,
    halobench_target_to_kf_task,
)
from scripts.environments.evaluation.halobench_targets import build_halo_unfused_targets

_CLEAN_TRITON_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["B", "N"])
def _clean_eval_kernel(x_ptr, out_ptr, B, N, stride_xb: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= B:
        return
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + pid * stride_xb + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid * stride_xb + offs, x, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        B, N = x.shape[0], x.shape[-1]
        out = torch.empty_like(x)
        _clean_eval_kernel[(B,)](x, out, B, N, x.stride(0), BLOCK_N=256)
        return out
"""


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments),
        },
    }


def _stub_kf_verifier(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "ast_passed": True,
        "correctness_passed": True,
        "crashed": False,
        "timed_out": False,
        "has_nan_inf": False,
        "candidate_timing": {"median_ms": 0.40},
        "compile_timing": {"median_ms": 0.60},
        "eager_timing": {"median_ms": 1.20},
        "kernels_metadata": [
            {
                "name": "_clean_eval_kernel",
                "n_spills": 0,
                "n_regs": 32,
                "ptx": {
                    "st_local_count": 0,
                    "ld_local_count": 0,
                    "ld_global_v4_count": 4,
                    "vec4_load_ratio": 1.0,
                    "wgmma_count": 0,
                    "tcgen05_mma_count": 0,
                    "mma_sync_count": 0,
                    "tma_tensor_count": 0,
                },
            }
        ],
        "privileged_feedback": "<privileged_compiler_feedback>PASS speedup=1.50x</privileged_compiler_feedback>",
    }


def test_suite_metadata_and_task_hygiene() -> None:
    assert AGENTIC_EVAL_SPLIT == "eval_holdout"
    assert AGENTIC_EVAL_SPLIT in EVAL_HOLDOUT_SPLITS

    tasks = build_agentic_swe_tasks()
    assert len(tasks) == 12

    ids = [t.task_id for t in tasks]
    assert len(ids) == len(set(ids)), "Duplicate SWE task_ids detected"

    by_bucket: dict[str, int] = {b: 0 for b in SWE_BUCKETS}
    for task in tasks:
        assert task.bucket in SWE_BUCKETS
        by_bucket[task.bucket] += 1
        assert len(task.initial_files) >= 2
        assert len(task.gold_patch_files) >= 1
        for rel in (*task.initial_files.keys(), *task.gold_patch_files.keys()):
            norm = rel.replace("\\", "/").strip("/")
            assert norm not in FORBIDDEN_SANDBOX_FILENAMES
            assert Path(norm).name not in FORBIDDEN_SANDBOX_FILENAMES

    assert by_bucket == {"python_debug": 4, "systems_numerical": 4, "gpu_static": 4}

    filtered = build_agentic_swe_tasks(buckets=["gpu_static"])
    assert len(filtered) == 4 and all(t.bucket == "gpu_static" for t in filtered)

    with pytest.raises(ValueError, match="Unknown SWE bucket"):
        build_agentic_swe_tasks(buckets=["nonexistent_bucket"])

    with pytest.raises(ValueError, match="forbidden sandbox filename"):
        AgenticSweTask(
            task_id="bad_task",
            bucket="python_debug",
            title="Bad",
            prompt="Bad",
            initial_files={"main.py": "print(1)"},
            hidden_test_script="assert True",
            gold_patch_files={"main.py": "print(2)"},
        )


@pytest.mark.parametrize("task", build_agentic_swe_tasks(), ids=lambda t: t.task_id)
def test_all_12_swe_tasks_starter_fails_and_gold_passes(task: AgenticSweTask) -> None:
    env = SeededSweEnvironment(max_turns=task.max_turns)
    try:
        # 1. Starter files MUST fail both visible starter tests and hidden grading script
        eids_fail, _ = env.reset([task.prompt], [task.to_reset_context()])
        step_starter = env.step(
            eids_fail,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "tc_test_0",
                            "run_bash_command",
                            {"command": "python3 -m unittest discover -s tests -v 2>&1"},
                        )
                    ]
                }
            ],
        )[0]
        assert not step_starter.done
        starter_obs = step_starter.trajectory.messages[-1].content
        assert "FAILED" in starter_obs, f"{task.task_id} starter unittest unexpectedly passed:\n{starter_obs}"
        # Submit without fixing anything -> hidden grading must fail
        step_fail_end = env.step(eids_fail, ["I inspected the tests."], [{}])[0]
        assert step_fail_end.done
        assert step_fail_end.trajectory.info[COMPLETED_KEY] is True
        assert step_fail_end.trajectory.total_reward == pytest.approx(0.0)
        assert step_fail_end.trajectory.info[SOLVE_RATE_KEY] == pytest.approx(0.0)
        assert step_fail_end.trajectory.info["hidden_test_passed"] is False
        assert step_fail_end.trajectory.info["hidden_test_exit_code"] != 0
        assert step_fail_end.trajectory.info[EPISODE_SLICES_KEY] == {"bucket": task.bucket}
        env.cleanup(eids_fail)

        # 2. Applying gold_patch_files via real write_file tool calls + final answer MUST pass!
        eids_pass, _ = env.reset([task.prompt], [task.to_reset_context()])
        write_calls = [
            _tool_call(f"tc_write_{idx}", "write_file", {"path": rel_path, "content": content})
            for idx, (rel_path, content) in enumerate(task.gold_patch_files.items())
        ]
        step_write = env.step(eids_pass, [""], [{"tool_calls": write_calls}])[0]
        assert not step_write.done

        step_unit = env.step(
            eids_pass,
            [""],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "tc_unit",
                            "run_bash_command",
                            {"command": "python3 -m unittest discover -s tests -v 2>&1"},
                        )
                    ]
                }
            ],
        )[0]
        assert not step_unit.done
        unit_obs = step_unit.trajectory.messages[-1].content
        assert "OK" in unit_obs, f"{task.task_id} starter unittest failed after gold patch:\n{unit_obs}"

        step_pass_end = env.step(eids_pass, ["Fixed all bugs and verified tests pass."], [{}])[0]
        assert step_pass_end.done
        assert step_pass_end.trajectory.info[COMPLETED_KEY] is True
        assert step_pass_end.trajectory.total_reward == pytest.approx(1.0)
        assert step_pass_end.trajectory.info[SOLVE_RATE_KEY] == pytest.approx(1.0)
        assert step_pass_end.trajectory.info["hidden_test_passed"] is True
        assert step_pass_end.trajectory.info["hidden_test_exit_code"] == 0
        assert step_pass_end.trajectory.info["workspace_fixed_on_cutoff"] is False
        metrics = env.rollout_metrics(step_pass_end.trajectory)
        assert metrics[SOLVE_RATE_KEY] == pytest.approx(1.0)
        assert metrics["outcome/hidden_test_passed"] == pytest.approx(1.0)
        assert metrics["outcome/workspace_fixed_on_cutoff"] == pytest.approx(0.0)
        env.cleanup(eids_pass)
    finally:
        env.close()


def test_seeded_swe_cutoff_diagnostic_and_workspace_cleanup() -> None:
    task = build_agentic_swe_tasks(buckets=["python_debug"])[0]
    env = SeededSweEnvironment(max_turns=2)
    try:
        eids, _ = env.reset([task.prompt], [task.to_reset_context()])
        eid = eids[0]
        workdir = Path(env._sessions[eid].workdir)
        assert workdir.is_dir()

        # Turn 1: apply gold patch via write_file
        write_calls = [
            _tool_call(f"tc_w_{idx}", "write_file", {"path": p, "content": c})
            for idx, (p, c) in enumerate(task.gold_patch_files.items())
        ]
        s1 = env.step(eids, [""], [{"tool_calls": write_calls}])[0]
        assert not s1.done

        # Turn 2: call list_files instead of finishing -> hits max_turns cutoff!
        s2 = env.step(eids, [""], [{"tool_calls": [_tool_call("tc_ls", "list_files", {})]}])[0]
        assert s2.done and s2.truncated
        assert s2.trajectory.info[COMPLETED_KEY] is False
        assert s2.trajectory.total_reward == pytest.approx(0.0)
        assert s2.trajectory.info[SOLVE_RATE_KEY] == pytest.approx(0.0)
        assert s2.trajectory.info["hidden_test_passed"] is True
        assert s2.trajectory.info["workspace_fixed_on_cutoff"] is True
        metrics = env.rollout_metrics(s2.trajectory)
        assert metrics["outcome/workspace_fixed_on_cutoff"] == pytest.approx(1.0)

        # Cleanup MUST delete the temp workspace directory cleanly
        env.cleanup(eids)
        assert not workdir.exists()
        assert eid not in env._sessions
    finally:
        env.close()


def test_track_b_kernelforge_holdout_loader_and_two_turn_episode(tmp_path: Path) -> None:
    # Build synthetic Ring-2 JSONL with repeated and distinct families to verify diverse selection
    ref_code = (
        "import torch\n"
        "import torch.nn as nn\n\n"
        "class Model(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x * 2.0\n\n"
        "def get_init_inputs():\n    return []\n\n"
        "def get_inputs():\n    return [torch.randn(16, 256)]\n"
    )
    synthetic_rows = [
        {
            "id": "dag_fam_a_s100",
            "family": "fam_a",
            "bottleneck_class": "memory_bound_fusion",
            "seed": 100,
            "min_bytes_moved": 1048576,
            "flops": 2097152,
            "dtype": "bfloat16",
            "reference_code": ref_code,
            "answer": json.dumps({"problem_id": "dag_fam_a_s100", "family": "fam_a", "reference_code": ref_code}),
            "prompt": [{"role": "user", "content": "Optimize Model for fam_a s100"}],
        },
        {
            "id": "dag_fam_a_s101",
            "family": "fam_a",
            "bottleneck_class": "memory_bound_fusion",
            "seed": 101,
            "min_bytes_moved": 1048576,
            "flops": 2097152,
            "dtype": "bfloat16",
            "reference_code": ref_code,
            "answer": json.dumps({"problem_id": "dag_fam_a_s101", "family": "fam_a", "reference_code": ref_code}),
            "prompt": [{"role": "user", "content": "Optimize Model for fam_a s101"}],
        },
        {
            "id": "dag_fam_b_s102",
            "family": "fam_b",
            "bottleneck_class": "reduction_monoid",
            "seed": 102,
            "min_bytes_moved": 2097152,
            "flops": 4194304,
            "dtype": "float32",
            "reference_code": ref_code,
            "answer": json.dumps({"problem_id": "dag_fam_b_s102", "family": "fam_b", "reference_code": ref_code}),
            "prompt": [{"role": "user", "content": "Optimize Model for fam_b s102"}],
        },
        {
            "id": "dag_fam_c_s103",
            "family": "fam_c",
            "bottleneck_class": "l2_tile_reuse",
            "seed": 103,
            "min_bytes_moved": 4194304,
            "flops": 8388608,
            "dtype": "bfloat16",
            "reference_code": ref_code,
            "answer": json.dumps({"problem_id": "dag_fam_c_s103", "family": "fam_c", "reference_code": ref_code}),
            "prompt": [{"role": "user", "content": "Optimize Model for fam_c s103"}],
        },
    ]
    ring2_path = tmp_path / "synthetic_ring2_eval.jsonl"
    ring2_path.write_text("\n".join(json.dumps(r) for r in synthetic_rows) + "\n", encoding="utf-8")

    tasks = build_agentic_kernelforge_tasks(
        ring2_jsonl=ring2_path,
        max_ring2=3,
        max_halobench=4,
        target_arch="SM90",
    )
    assert len(tasks) == 7

    ring2_tasks = [t for t in tasks if t["source_suite"] == "ring2_eval_holdout"]
    halo_tasks = [t for t in tasks if t["source_suite"] == "halobench_eval_holdout"]
    assert len(ring2_tasks) == 3
    assert [t["family"] for t in ring2_tasks] == ["fam_a", "fam_b", "fam_c"], "must select distinct families first"
    assert [t["task_id"] for t in halo_tasks] == list(DEFAULT_HALOBENCH_EVAL_IDS)

    for task in tasks:
        assert task["dataset_split"] == "eval_holdout"
        assert task["dataset_split"] in EVAL_HOLDOUT_SPLITS
        assert task["is_eval_holdout"] is True
        ctx = task["context"]
        assert ctx["dataset_split"] == "eval_holdout"
        assert ctx["is_eval_holdout"] is True
        assert ctx["target_arch"] == "SM90"
        assert "class Model" in str(ctx["answer"])
        assert ctx["min_bytes_moved"] > 0 and ctx["flops"] > 0

    # Missing Ring-2 path falls back cleanly to HaloBench targets only
    halo_only = build_agentic_kernelforge_tasks(ring2_jsonl=tmp_path / "does_not_exist.jsonl", max_halobench=2)
    assert len(halo_only) == 2 and all(t["source_suite"] == "halobench_eval_holdout" for t in halo_only)

    # Direct halobench_target_to_kf_task adapter check
    reg = build_halo_unfused_targets()
    adapted = halobench_target_to_kf_task(reg["muse_spark_residual_gate"], target_arch="SM100")
    assert adapted["task_id"] == "muse_spark_residual_gate"
    assert adapted["context"]["target_arch"] == "SM100"
    assert adapted["dataset_split"] == "eval_holdout"

    # End-to-end 2-turn KernelForgeEnvironment episode (check_kernel_ast -> submit_kernel) on both Ring-2 & HaloBench
    kf_env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_stub_kf_verifier, max_turns=6)
    try:
        for sample_task in (ring2_tasks[0], halo_tasks[0]):
            eids, _ = kf_env.reset([sample_task["prompt"]], [sample_task["context"]])
            s1 = kf_env.step(
                eids,
                [""],
                [{"tool_calls": [_tool_call("tc_ast", "check_kernel_ast", {"code": _CLEAN_TRITON_KERNEL})]}],
            )[0]
            assert not s1.done
            ast_reply = json.loads(s1.trajectory.messages[-1].content)
            assert ast_reply["passed"] is True

            s2 = kf_env.step(
                eids,
                [""],
                [{"tool_calls": [_tool_call("tc_sub", "submit_kernel", {"code": _CLEAN_TRITON_KERNEL})]}],
            )[0]
            assert s2.done
            assert s2.trajectory.info[COMPLETED_KEY] is True
            assert s2.trajectory.info["accepted_submission"] is True
            assert s2.trajectory.info[SOLVE_RATE_KEY] == pytest.approx(1.0)
            assert s2.trajectory.total_reward > 0.0
            kf_env.cleanup(eids)
    finally:
        kf_env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
