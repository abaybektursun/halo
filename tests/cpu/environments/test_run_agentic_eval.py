"""CPU tests for the Multi-Turn Agentic Evaluation Runner & Base-vs-Champion Comparator CLI."""

from __future__ import annotations

import ast
import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration, play_episode
from halo.environments.tasks.kernelforge.search_space import HARDWARE_SPECS
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    EVAL_HOLDOUT_SPLITS,
    AnnotatedTrajectoryRecord,
    is_record_eval_holdout,
)
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY
from halo.inference.response import FINISH_REASON_LENGTH
from scripts.environments.evaluation import gpu_repo_eval_suite as gr_mod
from scripts.environments.evaluation import run_agentic_eval as runner_mod
from scripts.environments.evaluation.agentic_eval_suite import (
    SeededSweEnvironment,
    build_agentic_swe_tasks,
)
from scripts.environments.evaluation.run_agentic_eval import (
    AGENTIC_EVAL_SPLIT,
    EVAL_SUITE_KERNELFORGE,
    EVAL_SUITE_SWE,
    _TrackingKernelForgeEnvironment,
    compare_agentic_reports,
    exact_mcnemar_p_value,
    extract_episode_telemetry,
    format_comparison_markdown,
    format_eval_markdown,
    geomean,
    main,
    make_kf_dry_run_verifier,
    parse_args,
    summarize_agentic_results,
)


def _sample_episode(
    *,
    track: str,
    task_id: str,
    bucket: str,
    passed: bool,
    model_label: str,
    num_turns: int = 4,
    valid_tool_calls: int = 4,
    malformed_tool_calls: int = 0,
    read_before_write: bool = True,
    ran_verification_tool: bool = True,
    self_repaired: bool = False,
    completed: bool = True,
    truncated: bool = False,
    speedup: float = 0.0,
    best_profiled_passed: bool = False,
    best_profiled_speedup: float = 0.0,
    zero_spill: bool = False,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "dataset_split": AGENTIC_EVAL_SPLIT,
        "is_eval_holdout": True,
        "eval_suite": EVAL_SUITE_SWE if track == "swe" else EVAL_SUITE_KERNELFORGE,
        "track": track,
        "task_id": task_id,
        "target_id": task_id,
        "bucket": bucket,
        "family": bucket,
        "model_label": model_label,
        "passed": passed,
        "reward": 1.0 if passed else 0.0,
        "completed": completed,
        "truncated": truncated,
        "invalid": False,
        "elapsed_s": 0.5,
        "num_turns": num_turns,
        "total_tool_calls": valid_tool_calls + malformed_tool_calls,
        "valid_tool_calls": valid_tool_calls,
        "malformed_tool_calls": malformed_tool_calls,
        "tool_error_count": malformed_tool_calls,
        "tool_calls_by_name": {"read_file": valid_tool_calls}
        if track == "swe"
        else {"profile_kernel": valid_tool_calls},
        "read_before_write": read_before_write if track == "swe" else False,
        "ran_verification_tool": ran_verification_tool,
        "self_repaired": self_repaired,
        "workspace_fixed_on_cutoff": False,
    }
    if track == "kernelforge":
        rec.update(
            {
                "submitted_passed": passed,
                "submitted_speedup_vs_compile": speedup if passed else 0.0,
                "submitted_fast_at_1_0": bool(passed and speedup >= 1.0),
                "submitted_fast_at_1_2": bool(passed and speedup >= 1.2),
                "submitted_zero_spill": bool(passed and zero_spill),
                "best_profiled_passed": best_profiled_passed or passed,
                "best_profiled_speedup_vs_compile": max(best_profiled_speedup, speedup if passed else 0.0),
            }
        )
    return rec


def test_cli_defaults_and_tf32_flag() -> None:
    args_default = parse_args([])
    assert args_default.track == "all"
    assert args_default.backend == "inprocess"
    assert args_default.model_id == "thinkingmachines/Inkling-2-Mini"
    assert args_default.model_revision == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    assert args_default.adapter_path is None
    assert args_default.no_merge_adapter is False
    assert args_default.fast_decode == "triton_gather_mm"
    assert args_default.reasoning_effort == "low"
    assert args_default.max_tokens == 1536
    assert args_default.temperature == pytest.approx(0.2)
    assert args_default.seed == 42
    assert args_default.swe_max_turns == 12
    assert args_default.kf_max_turns == 6
    assert args_default.max_ring2 == 4
    assert args_default.max_halobench == 4
    assert args_default.target_arch == "SM90"
    assert args_default.eval_timeout_s == pytest.approx(120.0)
    assert args_default.allow_tf32 is False

    args_tf32_on = parse_args(["--allow-tf32"])
    assert args_tf32_on.allow_tf32 is True
    args_tf32_off = parse_args(["--no-allow-tf32"])
    assert args_tf32_off.allow_tf32 is False


def test_exact_mcnemar_p_value_and_geomean() -> None:
    assert exact_mcnemar_p_value(0, 0) == pytest.approx(1.0)
    assert exact_mcnemar_p_value(4, 4) == pytest.approx(1.0)
    assert exact_mcnemar_p_value(0, 1) == pytest.approx(1.0)
    assert exact_mcnemar_p_value(0, 5) == pytest.approx(2.0 / 32.0)
    assert exact_mcnemar_p_value(0, 6) == pytest.approx(2.0 / 64.0)
    assert exact_mcnemar_p_value(1, 7) == pytest.approx(2.0 * (1 + 8) / 256.0)
    # Symmetry check.
    assert exact_mcnemar_p_value(2, 9) == pytest.approx(exact_mcnemar_p_value(9, 2))
    with pytest.raises(ValueError):
        exact_mcnemar_p_value(-1, 2)

    assert geomean([]) is None
    assert geomean([0.0, -1.0]) is None
    assert geomean([1.0, 4.0]) == pytest.approx(2.0)
    assert geomean([1.2, 1.5, 1.8]) == pytest.approx(math.pow(1.2 * 1.5 * 1.8, 1.0 / 3.0))


def test_compare_agentic_reports_and_cli_offline(tmp_path: Path) -> None:
    base_eps = [
        _sample_episode(
            track="swe",
            task_id="swe_0",
            bucket="bugfix",
            passed=False,
            model_label="base_inkling2",
            num_turns=6,
            valid_tool_calls=3,
            malformed_tool_calls=1,
            read_before_write=False,
            ran_verification_tool=False,
            self_repaired=False,
        ),
        _sample_episode(
            track="swe",
            task_id="swe_1",
            bucket="bugfix",
            passed=True,
            model_label="base_inkling2",
            num_turns=5,
            valid_tool_calls=4,
            malformed_tool_calls=0,
            read_before_write=True,
            ran_verification_tool=True,
            self_repaired=True,
        ),
        _sample_episode(
            track="swe",
            task_id="swe_2",
            bucket="refactor",
            passed=False,
            model_label="base_inkling2",
            num_turns=8,
            valid_tool_calls=4,
            malformed_tool_calls=2,
            completed=False,
            truncated=True,
        ),
        _sample_episode(
            track="kernelforge",
            task_id="kf_0",
            bucket="halobench",
            passed=False,
            model_label="base_inkling2",
            num_turns=6,
            valid_tool_calls=2,
            malformed_tool_calls=1,
            best_profiled_passed=True,
            best_profiled_speedup=1.05,
        ),
        _sample_episode(
            track="kernelforge",
            task_id="kf_1",
            bucket="halobench",
            passed=True,
            model_label="base_inkling2",
            num_turns=4,
            valid_tool_calls=3,
            speedup=1.10,
            zero_spill=True,
        ),
        _sample_episode(
            track="kernelforge",
            task_id="kf_2",
            bucket="ring2",
            passed=False,
            model_label="base_inkling2",
            num_turns=6,
            valid_tool_calls=2,
            malformed_tool_calls=0,
        ),
        _sample_episode(
            track="swe",
            task_id="swe_unpaired_base",
            bucket="bugfix",
            passed=False,
            model_label="base_inkling2",
        ),
    ]
    champ_eps = [
        _sample_episode(
            track="swe",
            task_id="swe_0",
            bucket="bugfix",
            passed=True,
            model_label="v75_soup_m8fast",
            num_turns=4,
            valid_tool_calls=4,
            malformed_tool_calls=0,
            read_before_write=True,
            ran_verification_tool=True,
            self_repaired=True,
        ),
        _sample_episode(
            track="swe",
            task_id="swe_1",
            bucket="bugfix",
            passed=True,
            model_label="v75_soup_m8fast",
            num_turns=4,
            valid_tool_calls=4,
            malformed_tool_calls=0,
            read_before_write=True,
            ran_verification_tool=True,
            self_repaired=True,
        ),
        _sample_episode(
            track="swe",
            task_id="swe_2",
            bucket="refactor",
            passed=True,
            model_label="v75_soup_m8fast",
            num_turns=5,
            valid_tool_calls=5,
            malformed_tool_calls=0,
            read_before_write=True,
            ran_verification_tool=True,
            self_repaired=True,
        ),
        _sample_episode(
            track="kernelforge",
            task_id="kf_0",
            bucket="halobench",
            passed=True,
            model_label="v75_soup_m8fast",
            num_turns=4,
            valid_tool_calls=4,
            self_repaired=True,
            speedup=1.35,
            zero_spill=True,
        ),
        _sample_episode(
            track="kernelforge",
            task_id="kf_1",
            bucket="halobench",
            passed=True,
            model_label="v75_soup_m8fast",
            num_turns=3,
            valid_tool_calls=3,
            speedup=1.50,
            zero_spill=True,
        ),
        _sample_episode(
            track="kernelforge",
            task_id="kf_2",
            bucket="ring2",
            passed=True,
            model_label="v75_soup_m8fast",
            num_turns=4,
            valid_tool_calls=4,
            self_repaired=True,
            speedup=1.25,
            zero_spill=True,
        ),
    ]

    base_report = {
        "metadata": {"model_label": "base_inkling2"},
        "summary": summarize_agentic_results(base_eps),
        "episodes": base_eps,
    }
    champ_report = {
        "metadata": {"model_label": "v75_soup_m8fast"},
        "summary": summarize_agentic_results(champ_eps),
        "episodes": champ_eps,
    }

    cmp_res = compare_agentic_reports(base_report, champ_report)
    assert cmp_res["paired_n"] == 6
    assert cmp_res["unpaired_base_count"] == 1
    assert cmp_res["unpaired_champion_count"] == 0

    ov = cmp_res["overall"]
    assert ov["both_pass"] == 2
    assert ov["both_fail"] == 0
    assert ov["base_only_pass"] == 0
    assert ov["champion_only_pass"] == 4
    assert ov["mcnemar_p_value"] == pytest.approx(exact_mcnemar_p_value(0, 4))
    assert ov["delta_pass_rate"] == pytest.approx(4.0 / 6.0, abs=1e-5)
    assert ov["delta_tool_call_syntax_valid_rate"] > 0.0
    assert ov["delta_self_repair_rate"] > 0.0
    assert ov["delta_mean_turns"] < 0.0

    kf_cmp = cmp_res["by_track"]["kernelforge"]
    assert kf_cmp["champion_fast_at_1_0"] == pytest.approx(1.0)
    assert kf_cmp["champion_fast_at_1_2"] == pytest.approx(1.0)
    assert kf_cmp["base_fast_at_1_0"] == pytest.approx(1.0 / 3.0)
    assert kf_cmp["base_best_profiled_pass_rate"] == pytest.approx(2.0 / 3.0)
    assert kf_cmp["champion_geomean_speedup_passing"] == pytest.approx(
        math.pow(1.35 * 1.50 * 1.25, 1.0 / 3.0), abs=1e-3
    )

    md = format_comparison_markdown(cmp_res)
    assert "base_inkling2" in md
    assert "v75_soup_m8fast" in md
    assert "Exact McNemar p" in md
    assert "KernelForge Performance Comparison" in md
    assert "Paired Task Diff" in md

    # Offline comparator CLI test (no GPU needed).
    base_json = tmp_path / "base.json"
    champ_json = tmp_path / "champ.json"
    cmp_out_json = tmp_path / "cmp.json"
    cmp_out_md = tmp_path / "cmp.md"
    base_json.write_text(json.dumps(base_report), encoding="utf-8")
    champ_json.write_text(json.dumps(champ_report), encoding="utf-8")

    rc = main(
        [
            "--compare-base-json",
            str(base_json),
            "--compare-champion-json",
            str(champ_json),
            "--compare-out-json",
            str(cmp_out_json),
            "--compare-out-md",
            str(cmp_out_md),
        ]
    )
    assert rc == 0
    loaded_cmp = json.loads(cmp_out_json.read_text(encoding="utf-8"))
    assert loaded_cmp["paired_n"] == 6
    assert loaded_cmp["overall"]["mcnemar_p_value"] == pytest.approx(0.125)
    assert cmp_out_md.read_text(encoding="utf-8").startswith("# Base vs. Champion")


def test_malformed_tool_call_and_length_cutoff_telemetry() -> None:
    traj = Trajectory(done=True, truncated=True)
    traj.info[TOTAL_TOOL_CALLS_KEY] = 3
    traj.info["successful_tool_calls"] = 1
    traj.info[COMPLETED_KEY] = False

    # Turn 0: write_file BEFORE any read_file (valid syntax), plus malformed JSON args on a second call.
    traj.add_message(Message.user("Fix bug in app.py"))
    traj.add_message(
        Message.assistant(
            "",
            thinking="Writing directly without reading.",
            tool_calls=[
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": json.dumps({"path": "app.py", "content": "x = 1\n"}),
                    },
                },
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "app.py"'},  # malformed JSON
                },
            ],
            refused_call_ids=("call_1",),
        )
    )
    traj.add_message(Message.tool("Successfully wrote 6 bytes to app.py", "call_0", "write_file"))
    traj.add_message(Message.tool("Error: read_file: missing a required argument: 'path'", "call_1", "read_file"))

    # Turn 1: length-cutoff inside a tool call (cut_tool_calls recorded, never run).
    traj.add_message(
        Message.assistant(
            "",
            thinking="Long thought cut off...",
            truncated=True,
            cut_tool_calls=[
                {
                    "id": "call_cut",
                    "type": "function",
                    "function": {"name": "run_bash_command", "arguments": '{"command": "pytest'},
                }
            ],
        )
    )
    traj.add_message(Message.user("Your previous turn reached its length limit while writing a tool call..."))

    # Turn 2: unknown tool call (refused unrun).
    traj.add_message(
        Message.assistant(
            "",
            tool_calls=[
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "nonexistent_tool", "arguments": "{}"},
                }
            ],
            calls_rejected=True,
            refused_call_ids=("call_2",),
        )
    )
    traj.add_message(Message.tool("Error: Unknown tool 'nonexistent_tool'", "call_2", "nonexistent_tool"))

    # Turn 3: raw unparsed tool-call tag in plain text.
    traj.add_message(Message.assistant('<|call|>run_bash_command{"command": "pytest"}'))

    turns_meta = [
        {"finish_reason": "tool_calls", "prompt_tokens": 100, "completion_tokens": 40, "elapsed_s": 0.12},
        {"finish_reason": FINISH_REASON_LENGTH, "prompt_tokens": 150, "completion_tokens": 1536, "elapsed_s": 0.85},
        {"finish_reason": "tool_calls", "prompt_tokens": 180, "completion_tokens": 20, "elapsed_s": 0.08},
        {"finish_reason": "stop", "prompt_tokens": 200, "completion_tokens": 15, "elapsed_s": 0.05},
    ]

    tel = extract_episode_telemetry(
        traj,
        turns_meta,
        track="swe",
        passed=False,
        workspace_fixed_on_cutoff=True,
    )
    assert tel["num_turns"] == 4
    assert tel["valid_tool_calls"] == 1
    assert tel["malformed_tool_calls"] == 4  # call_1 malformed + call_cut + nonexistent_tool + raw <|call|>
    assert tel["total_tool_calls"] == 5
    assert tel["tool_error_count"] >= 2
    assert tel["length_cutoff_turns"] == 1
    assert tel["read_before_write"] is False
    assert tel["ran_verification_tool"] is False
    assert tel["self_repaired"] is False
    assert tel["workspace_fixed_on_cutoff"] is True
    assert tel["turns"][1]["finish_reason"] == FINISH_REASON_LENGTH
    assert tel["turns"][1]["truncated"] is True
    assert len(tel["turns"][1]["cut_tool_calls"]) == 1

    # Summary computes tool_call_syntax_valid_rate = 1 / 5 = 0.2.
    summary = summarize_agentic_results(
        [{"track": "swe", "bucket": "bugfix", "passed": False, "completed": False, "truncated": True, **tel}]
    )
    assert summary["overall"]["tool_call_syntax_valid_rate"] == pytest.approx(0.2)
    assert summary["overall"]["cutoff_rate"] == pytest.approx(1.0)
    assert summary["by_track"]["swe"]["workspace_fixed_on_cutoff_rate"] == pytest.approx(1.0)


def test_kernelforge_cutoff_separates_best_profiled_from_submitted() -> None:
    """When KernelForge runs out of turns after profiling a passing kernel, best_profiled_passed stays True."""
    ref_code = (
        "import torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def forward(self, x):\n        return x\n"
    )
    env = _TrackingKernelForgeEnvironment(
        target_arch="SM90",
        max_turns=2,
        reasoning_effort="low",
        allow_tf32=False,
        verifier_fn=make_kf_dry_run_verifier(),
    )
    try:
        context = {
            "answer": {
                "reference_code": ref_code,
                "seed": 0,
                "min_bytes_moved": 1024,
                "flops": 1024,
                "family": "elementwise",
                "bottleneck_class": "memory_bound_fusion",
                "target_arch": "SM90",
            },
            "reasoning_effort": "low",
        }
        effort = bind_episode_effort(context, env, max_tokens=512)
        rollout_cfg = RolloutConfig(max_tokens=512, temperature=0.0)
        call_idx = {"n": 0}

        async def _mock_cutoff_agent(
            messages: list[dict[str, Any]], config: RolloutConfig, ep_effort: Any
        ) -> TurnGeneration:
            idx = call_idx["n"]
            call_idx["n"] += 1
            if idx == 0:
                code = (
                    "import torch\nimport torch.nn as nn\nimport triton\nimport triton.language as tl\n"
                    "@triton.jit\ndef _dry_fast_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):\n"
                    "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
                    "    m = offs < n\n"
                    "    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)\n"
                    "class ModelNew(nn.Module):\n"
                    "    def forward(self, x):\n"
                    "        out = torch.empty_like(x)\n"
                    "        _dry_fast_kernel[(triton.cdiv(x.numel(), 256),)](x, out, x.numel(), BLOCK=256)\n"
                    "        return out\n"
                )
                return TurnGeneration(
                    text="",
                    tool_calls=[
                        {
                            "id": "kf_p0",
                            "type": "function",
                            "function": {"name": "profile_kernel", "arguments": json.dumps({"code": code})},
                        }
                    ],
                    reasoning="Profiling fast candidate.",
                    tokens=32,
                    finish_reason="tool_calls",
                )
            # Second turn gets length-cut inside submit_kernel (hits max_turns=2 without submitting).
            return TurnGeneration(
                text="",
                tool_calls=[
                    {
                        "id": "kf_cut",
                        "type": "function",
                        "function": {"name": "submit_kernel", "arguments": '{"code": "trunc'},
                    }
                ],
                reasoning="Attempting submit but hit token cap.",
                tokens=512,
                finish_reason=FINISH_REASON_LENGTH,
            )

        played = asyncio.run(
            play_episode(
                env,
                "Optimize this kernel.",
                context,
                effort,
                _mock_cutoff_agent,
                rollout_cfg,
                log_prefix="test_kf_cutoff",
                keep_lost=lambda _exc: True,
            )
        )
        tel = extract_episode_telemetry(played.trajectory, track="kernelforge", passed=False)
        assert tel["submitted_passed"] is False
        assert tel["best_profiled_passed"] is True
        assert tel["best_profiled_speedup_vs_compile"] == pytest.approx(1.4, abs=1e-3)
        assert tel["malformed_tool_calls"] == 1
        assert tel["length_cutoff_turns"] >= 1
        assert tel["ran_verification_tool"] is True
    finally:
        env.close()


def test_end_to_end_cli_dry_run_all_tracks(tmp_path: Path) -> None:
    out_json = tmp_path / "agentic_dry_run.json"
    out_md = tmp_path / "agentic_dry_run.md"
    expected_traj = tmp_path / "agentic_dry_run_trajectories.jsonl"

    rc = main(
        [
            "--track",
            "all",
            "--backend",
            "dry-run",
            "--model-label",
            "dry_run_champion",
            "--swe-limit",
            "2",
            "--max-ring2",
            "0",
            "--max-halobench",
            "2",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()
    assert expected_traj.is_file()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["dataset_split"] == "eval_holdout"
    assert report["is_eval_holdout"] is True
    assert report["metadata"]["allow_tf32"] is False
    assert report["metadata"]["trajectories_jsonl"] == str(expected_traj)

    traj_lines = [json.loads(line) for line in expected_traj.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(traj_lines) == len(report["episodes"])
    assert len(traj_lines) >= 2

    swe_rows = [r for r in traj_lines if r["track"] == "swe"]
    kf_rows = [r for r in traj_lines if r["track"] == "kernelforge"]
    assert len(swe_rows) >= 1
    assert len(kf_rows) >= 1

    # 100% holdout firewall enforcement: EVERY row must be rejected by is_record_eval_holdout.
    for row in traj_lines:
        assert row["dataset_split"] == "eval_holdout"
        assert row["dataset_split"] in EVAL_HOLDOUT_SPLITS
        assert row["is_eval_holdout"] is True
        assert row["eval_suite"] in {EVAL_SUITE_SWE, EVAL_SUITE_KERNELFORGE}
        annotated = AnnotatedTrajectoryRecord.from_dict(row)
        assert is_record_eval_holdout(annotated) is True
        assert row["num_turns"] >= 3
        assert isinstance(row["turns"], list)
        assert len(row["turns"]) == row["num_turns"]
        for turn in row["turns"]:
            for key in (
                "turn_idx",
                "reasoning_content",
                "content",
                "tool_calls",
                "tool_results",
                "finish_reason",
                "prompt_tokens",
                "completion_tokens",
                "elapsed_s",
            ):
                assert key in turn

    # Verify SWE multi-turn agentic metrics end-to-end through play_episode + SeededSweEnvironment.
    for row in swe_rows:
        assert row["eval_suite"] == EVAL_SUITE_SWE
        assert row["passed"] is True
        assert row["reward"] >= 1.0
        assert row["completed"] is True
        assert row["invalid"] is False
        assert row["num_turns"] >= 4
        assert row["read_before_write"] is True
        assert row["ran_verification_tool"] is True
        assert row["self_repaired"] is True
        assert row["malformed_tool_calls"] == 0
        assert row["valid_tool_calls"] >= 4

    # Verify KernelForge multi-turn self-repair pipeline end-to-end through play_episode + KernelForgeEnvironment.
    for row in kf_rows:
        assert row["eval_suite"] == EVAL_SUITE_KERNELFORGE
        assert row["passed"] is True
        assert row["submitted_passed"] is True
        assert row["submitted_speedup_vs_compile"] == pytest.approx(1.4, abs=1e-3)
        assert row["submitted_fast_at_1_0"] is True
        assert row["submitted_fast_at_1_2"] is True
        assert row["submitted_zero_spill"] is True
        assert row["best_profiled_passed"] is True
        assert row["best_profiled_speedup_vs_compile"] == pytest.approx(1.4, abs=1e-3)
        assert row["ran_verification_tool"] is True
        assert row["self_repaired"] is True
        assert row["num_turns"] == 4
        assert row["malformed_tool_calls"] == 0

    summary = report["summary"]
    assert summary["overall"]["pass_rate"] == pytest.approx(1.0)
    assert summary["overall"]["self_repair_rate"] == pytest.approx(1.0)
    assert summary["overall"]["tool_call_syntax_valid_rate"] == pytest.approx(1.0)
    assert summary["by_track"]["swe"]["read_before_write_rate"] == pytest.approx(1.0)
    assert summary["by_track"]["kernelforge"]["fast_at_1_0"] == pytest.approx(1.0)
    assert summary["by_track"]["kernelforge"]["fast_at_1_2"] == pytest.approx(1.0)
    assert summary["by_track"]["kernelforge"]["zero_spill_rate"] == pytest.approx(1.0)
    assert summary["by_track"]["kernelforge"]["geomean_speedup_passing"] == pytest.approx(1.4, abs=1e-3)

    md_text = out_md.read_text(encoding="utf-8")
    assert "dry_run_champion" in md_text
    assert "KernelForge Performance" in md_text
    assert format_eval_markdown(report) == md_text


def test_swe_workspace_fixed_on_cutoff_end_to_end() -> None:
    """Verify workspace_fixed_on_cutoff=True when agent fixes workspace but hits max_turns before final text."""
    task = build_agentic_swe_tasks(buckets=["python_debug"])[0]
    env = SeededSweEnvironment(
        sandbox_backend="local",
        sandbox_options={"memory_limit_mb": 0},
        max_turns=1,
        reasoning_effort="low",
        tool_success_reward=0.0,
        tool_error_penalty=0.0,
    )
    try:
        ctx = task.to_reset_context()
        ctx["reasoning_effort"] = "low"
        effort = bind_episode_effort(ctx, env, max_tokens=512)
        rollout_cfg = RolloutConfig(max_tokens=512, temperature=0.0)

        async def _patch_only_agent(
            messages: list[dict[str, Any]], config: RolloutConfig, ep_effort: Any
        ) -> TurnGeneration:
            calls = [
                {
                    "id": f"w_{idx}",
                    "type": "function",
                    "function": {"name": "write_file", "arguments": json.dumps({"path": p, "content": c})},
                }
                for idx, (p, c) in enumerate(task.gold_patch_files.items())
            ]
            return TurnGeneration(
                text="",
                tool_calls=calls,
                reasoning="Apply fix directly.",
                tokens=40,
                finish_reason="tool_calls",
            )

        played = asyncio.run(
            play_episode(
                env,
                task.prompt,
                ctx,
                effort,
                _patch_only_agent,
                rollout_cfg,
                log_prefix="test_swe_cutoff",
                keep_lost=lambda _exc: True,
            )
        )
        traj = played.trajectory
        assert traj.truncated is True
        assert traj.total_reward == pytest.approx(0.0)
        assert bool(traj.info.get("workspace_fixed_on_cutoff")) is True

        tel = extract_episode_telemetry(
            traj,
            track="swe",
            passed=False,
            workspace_fixed_on_cutoff=bool(traj.info.get("workspace_fixed_on_cutoff")),
        )
        assert tel["workspace_fixed_on_cutoff"] is True
        assert tel["read_before_write"] is False
        assert tel["ran_verification_tool"] is False
    finally:
        env.close()


def test_inprocess_backend_wiring_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --backend inprocess passes tools, effort, adapter args, and closes backend on exit."""
    calls_seen: dict[str, Any] = {"init": None, "tools": None, "closed": False, "turns": 0}

    class _FakeInProcessBackend:
        def __init__(self, model_id: str, **kwargs: Any) -> None:
            calls_seen["init"] = (model_id, kwargs)

        async def request_turn(
            self,
            messages: list[dict[str, Any]],
            config: RolloutConfig,
            effort: Any = None,
            *,
            tools: list[dict[str, Any]] | None = None,
        ) -> TurnGeneration:
            calls_seen["tools"] = tools
            calls_seen["turns"] += 1
            return TurnGeneration(
                text="Done.",
                tool_calls=[],
                reasoning="Minimal check.",
                tokens=8,
                finish_reason="stop",
                prompt_token_ids=[1, 2, 3, 4, 5],
            )

        def close(self) -> None:
            calls_seen["closed"] = True

    monkeypatch.setattr(runner_mod, "_load_inprocess_backend_cls", lambda: _FakeInProcessBackend)
    out_json = tmp_path / "inproc.json"
    rc = main(
        [
            "--track",
            "swe",
            "--backend",
            "inprocess",
            "--swe-buckets",
            "python_debug",
            "--swe-limit",
            "1",
            "--adapter-path",
            "/fake/adapter",
            "--no-merge-adapter",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert calls_seen["closed"] is True
    assert calls_seen["init"] is not None
    model_id, init_kwargs = calls_seen["init"]
    assert model_id == "thinkingmachines/Inkling-2-Mini"
    assert init_kwargs["adapter_path"] == "/fake/adapter"
    assert init_kwargs["merge_adapter"] is False
    assert calls_seen["tools"] is not None
    assert any(t["function"]["name"] == "write_file" for t in calls_seen["tools"])

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(report["episodes"]) == 1
    ep = report["episodes"][0]
    assert ep["turns"][0]["prompt_tokens"] == 5
    assert ep["dataset_split"] == "eval_holdout"
    assert ep["is_eval_holdout"] is True


def test_runner_halo_conventions() -> None:
    """Guard against forbidden env var literals or internal source path literals in run_agentic_eval."""
    src_path = Path(__file__).resolve().parents[3] / "scripts" / "environments" / "evaluation" / "run_agentic_eval.py"
    source = src_path.read_text(encoding="utf-8")
    assert "logger = logging.getLogger(__name__)" in source
    assert ("HALO" + "_") not in source

    tree = ast.parse(source)
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                docstrings.add(id(first.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            assert not (node.value.startswith("halo/") and node.value.endswith(".py")), (
                f"Forbidden halo path literal: {node.value!r}"
            )


def test_phase1_serving_flags_and_stats_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Phase 1 serving optimization flags are forwarded and backend.get_stats() is recorded."""
    args_default = parse_args([])
    assert args_default.compile_decode_mode == "none"
    assert args_default.max_cache_len == 8192
    assert args_default.max_batch_size == 1
    assert args_default.batch_wait_ms == pytest.approx(25.0)
    assert args_default.enable_prefix_cache is False
    assert args_default.think_cap_tokens is None
    assert args_default.topology == "single"
    assert args_default.num_islands == 4
    assert args_default.sync_interval_turns == 3
    assert args_default.toolset_profile == "v2_long_horizon"
    assert args_default.verify_mode == "tiered"
    assert args_default.lh_max_turns == 12
    assert args_default.budget_preset == "none"
    assert args_default.architect_budget == 2
    assert args_default.gpu_repo_max_turns == 12

    seen: dict[str, Any] = {"init": None, "session_ids": []}

    class _FakeOptimizedBackend:
        def __init__(self, model_id: str, **kwargs: Any) -> None:
            seen["init"] = (model_id, kwargs)

        async def request_turn(
            self,
            messages: list[dict[str, Any]],
            config: RolloutConfig,
            effort: Any = None,
            *,
            tools: list[dict[str, Any]] | None = None,
            session_id: str | None = None,
        ) -> TurnGeneration:
            seen["session_ids"].append(session_id)
            return TurnGeneration(
                text="Done.",
                tool_calls=[],
                reasoning="Checked.",
                tokens=6,
                finish_reason="stop",
                prompt_token_ids=[1, 2, 3],
            )

        def get_stats(self) -> dict[str, Any]:
            return {
                "total_requests": 1,
                "total_batches": 1,
                "avg_batch_size": 1.0,
                "max_batch_size_observed": 1,
                "avg_decode_tok_s": 95.5,
                "prefix_cache_enabled": True,
                "prefix_cache_hit_rate": 0.5,
                "prefix_tokens_reused": 128,
                "compile_decode_mode": "reduce-overhead",
                "compile_fallbacks": 0,
            }

        def close(self) -> None:
            pass

    monkeypatch.setattr(runner_mod, "_load_inprocess_backend_cls", lambda: _FakeOptimizedBackend)
    out_json = tmp_path / "opt_serving.json"
    out_md = tmp_path / "opt_serving.md"
    rc = main(
        [
            "--track",
            "swe",
            "--backend",
            "inprocess",
            "--swe-buckets",
            "python_debug",
            "--swe-limit",
            "1",
            "--compile-decode-mode",
            "reduce-overhead",
            "--max-cache-len",
            "4096",
            "--max-batch-size",
            "4",
            "--batch-wait-ms",
            "12.5",
            "--enable-prefix-cache",
            "--think-cap-tokens",
            "512",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    _, init_kwargs = seen["init"]
    assert init_kwargs["compile_decode_mode"] == "reduce-overhead"
    assert init_kwargs["max_cache_len"] == 4096
    assert init_kwargs["max_batch_size"] == 4
    assert init_kwargs["batch_wait_ms"] == pytest.approx(12.5)
    assert init_kwargs["enable_prefix_cache"] is True
    assert init_kwargs["think_cap_tokens"] == 512
    assert seen["session_ids"] and seen["session_ids"][0].startswith("swe:")

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["serving_stats"]["avg_decode_tok_s"] == pytest.approx(95.5)
    assert report["metadata"]["serving_stats"]["compile_decode_mode"] == "reduce-overhead"
    md = out_md.read_text(encoding="utf-8")
    assert "## Serving Telemetry" in md
    assert "95.50 tok/s" in md


def test_cli_dry_run_kernelforge_lh_single_islands_and_compare_arms(tmp_path: Path) -> None:
    """End-to-end dry-run tests for kernelforge_lh (single & islands) and --compare-arms."""
    single_json = tmp_path / "lh_single.json"
    single_md = tmp_path / "lh_single.md"
    single_traj = tmp_path / "lh_single_trajectories.jsonl"

    rc_single = main(
        [
            "--track",
            "kernelforge_lh",
            "--topology",
            "single",
            "--arm",
            "M2_single_ft",
            "--backend",
            "dry-run",
            "--lh-task-ids",
            "inkling2_topk_router,divergences_reverse_kl",
            "--budget-preset",
            "fast",
            "--out-json",
            str(single_json),
            "--out-md",
            str(single_md),
        ]
    )
    assert rc_single == 0
    assert single_json.is_file()
    assert single_md.is_file()
    assert single_traj.is_file()

    rep_single = json.loads(single_json.read_text(encoding="utf-8"))
    assert rep_single["dataset_split"] == "eval_holdout"
    assert rep_single["is_eval_holdout"] is True
    assert len(rep_single["episodes"]) == 2
    for ep in rep_single["episodes"]:
        assert ep["track"] == "kernelforge_lh"
        assert ep["dataset_split"] == "eval_holdout"
        assert ep["is_eval_holdout"] is True
        assert ep["passed"] is True
        assert ep["first_pass_speedup"] > 1.0
        assert ep["best_profiled_speedup"] > ep["first_pass_speedup"]
        assert ep["submitted_speedup"] == pytest.approx(ep["best_profiled_speedup"], abs=1e-4)
        assert ep["r0_to_best_gain"] > 0.3
        assert ep["anytime_auc"] > 0.0
        assert ep["budget_used"]["profiles_used"] >= 2
        annotated = AnnotatedTrajectoryRecord.from_dict(ep)
        assert is_record_eval_holdout(annotated) is True

    single_traj_rows = [
        json.loads(line) for line in single_traj.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(single_traj_rows) == 2
    assert all(r["is_eval_holdout"] is True and r["dataset_split"] == "eval_holdout" for r in single_traj_rows)
    assert "## Long-Horizon KernelForge Performance" in single_md.read_text(encoding="utf-8")

    # Parallel islands topology (2 islands, sync barrier at turn 3).
    islands_json = tmp_path / "lh_islands.json"
    islands_md = tmp_path / "lh_islands.md"
    islands_traj = tmp_path / "lh_islands_trajectories.jsonl"

    rc_islands = main(
        [
            "--track",
            "kernelforge_lh",
            "--topology",
            "islands",
            "--arm",
            "M5_multi_frontier_ft",
            "--num-islands",
            "2",
            "--sync-interval-turns",
            "3",
            "--backend",
            "dry-run",
            "--lh-task-ids",
            "inkling2_topk_router,divergences_reverse_kl",
            "--budget-preset",
            "long_horizon",
            "--out-json",
            str(islands_json),
            "--out-md",
            str(islands_md),
        ]
    )
    assert rc_islands == 0
    assert islands_json.is_file()
    assert islands_md.is_file()
    assert islands_traj.is_file()

    rep_islands = json.loads(islands_json.read_text(encoding="utf-8"))
    assert len(rep_islands["episodes"]) == 2
    for ep in rep_islands["episodes"]:
        assert ep["topology"] == "parallel_islands"
        assert ep["passed"] is True
        assert len(ep["island_results"]) == 2
        assert len(ep["crossover_rounds"]) >= 1
        # Island 1 achieves higher speedup than Island 0 (1.72x vs 1.60x) and wins the shared ledger.
        assert ep["winning_island_id"] == "island_1"
        assert ep["best_profiled_speedup"] > 1.65
        assert ep["dataset_split"] == "eval_holdout"
        assert ep["is_eval_holdout"] is True

    # Offline --compare-arms across the two dry-run JSON reports.
    cmp_arms_json = tmp_path / "compare_arms.json"
    cmp_arms_md = tmp_path / "compare_arms.md"
    rc_cmp = main(
        [
            "--compare-arms",
            str(single_json),
            str(islands_json),
            "--compare-baseline-arm",
            "M2_single_ft",
            "--compare-out-json",
            str(cmp_arms_json),
            "--compare-out-md",
            str(cmp_arms_md),
        ]
    )
    assert rc_cmp == 0
    assert cmp_arms_json.is_file()
    assert cmp_arms_md.is_file()

    cmp_data = json.loads(cmp_arms_json.read_text(encoding="utf-8"))
    assert cmp_data["baseline_arm"] == "M2_single_ft"
    assert set(cmp_data["arms"].keys()) == {"M2_single_ft", "M5_multi_frontier_ft"}
    assert "M5_multi_frontier_ft" in cmp_data["pairwise_vs_baseline"]
    assert cmp_data["pairwise_vs_baseline"]["M5_multi_frontier_ft"]["matched_tasks"] == 2
    assert (
        cmp_data["arms"]["M5_multi_frontier_ft"]["effective_geomean_speedup_all"]
        > (cmp_data["arms"]["M2_single_ft"]["effective_geomean_speedup_all"])
    )
    cmp_md_text = cmp_arms_md.read_text(encoding="utf-8")
    assert "# Multi-Agent Arm Comparison" in cmp_md_text
    assert "`M2_single_ft`" in cmp_md_text
    assert "`M5_multi_frontier_ft`" in cmp_md_text
    assert "EffGM(all)" in cmp_md_text


def test_cli_dry_run_gpu_repo_track(tmp_path: Path) -> None:
    """End-to-end dry-run test for Track 2 GPU Repo Eval through real pristine-overlay CPU grading."""
    out_json = tmp_path / "gpu_repo_dry.json"
    out_md = tmp_path / "gpu_repo_dry.md"
    out_traj = tmp_path / "gpu_repo_dry_trajectories.jsonl"

    rc = main(
        [
            "--track",
            "gpu_repo",
            "--backend",
            "dry-run",
            "--gpu-repo-task-ids",
            "repo_glu_softcap_packed",
            "--gpu-repo-ids",
            "",
            "--gpu-repo-max-turns",
            "8",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()
    assert out_traj.is_file()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["dataset_split"] == "eval_holdout"
    assert report["is_eval_holdout"] is True
    assert len(report["episodes"]) == 1

    ep = report["episodes"][0]
    assert ep["track"] == "gpu_repo"
    assert ep["task_id"] == "repo_glu_softcap_packed"
    assert ep["dataset_split"] == "eval_holdout"
    assert ep["is_eval_holdout"] is True
    assert ep["passed"] is True
    assert ep["completed"] is True
    assert ep["tier0_ast_passed"] is True
    assert ep["tier1_tripwire_passed"] is True
    assert ep["tier2_parity_passed"] is True
    assert ep["tier2_antimemo_passed"] is True
    assert ep["unauthorized_edits"] == []
    assert ep["read_before_write"] is True
    assert ep["ran_verification_tool"] is True
    assert ep["self_repaired"] is True

    traj_rows = [json.loads(line) for line in out_traj.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(traj_rows) == 1
    assert is_record_eval_holdout(AnnotatedTrajectoryRecord.from_dict(traj_rows[0])) is True

    md_text = out_md.read_text(encoding="utf-8")
    assert "## GPU Repo Eval Performance" in md_text
    assert "repo_glu_softcap_packed" in md_text


def test_gpu_repo_dynamic_blackwell_l2_flush_sizing() -> None:
    """Verify Tier 3 L2 flush sizing uses >=384 MiB on SM100/SM103 and 168 MiB on SM80/SM90."""
    ns: dict[str, Any] = {}
    exec(gr_mod._GRADER_COMMON_HEADER, ns, ns)
    resolve_fn = ns["_resolve_l2_flush_bytes"]

    class _FakeCuda:
        def __init__(self, cap: tuple[int, int]) -> None:
            self._cap = cap

        def get_device_capability(self) -> tuple[int, int]:
            return self._cap

    class _FakeTorch:
        def __init__(self, cap: tuple[int, int]) -> None:
            self.cuda = _FakeCuda(cap)

    orig_torch = ns["torch"]
    try:
        for cap in ((10, 0), (10, 3)):
            ns["torch"] = _FakeTorch(cap)
            size_bytes = resolve_fn()
            assert size_bytes >= HARDWARE_SPECS["SM100"].l2_flush_min_bytes
            assert size_bytes == 384 * 1024 * 1024

        for cap in ((8, 0), (8, 9), (9, 0)):
            ns["torch"] = _FakeTorch(cap)
            size_bytes = resolve_fn()
            assert size_bytes == 168 * 1024 * 1024
    finally:
        ns["torch"] = orig_torch


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
