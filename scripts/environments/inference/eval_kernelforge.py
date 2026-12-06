#!/usr/bin/env python
"""Evaluate a model or precomputed candidate completions on KernelForge across multiple seeds.

Supports both multi-turn rollout evaluation against an OpenAI-compatible inference server (via ``KernelForgeEnvironment``)
and direct offline verification of pre-generated candidate JSONL records via ``--predictions_jsonl``, reporting
AST pass rate, 5-case correctness parity, zero-spill rate, Fast@1.0 / Fast@1.2 / Fast@1.5, and geometric mean speedup.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from halo.entrypoints.eval_contract import load_training_contract, resolve_trajectory_path, rollout_config_from_args
from halo.environments.episodes.episode_keys import ANSWER_KEY, SOLVE_RATE_KEY
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import collect_results, report
from halo.environments.tasks.kernelforge.environment import (
    CODER_GENERATION_PARAMS,
    PRESCRIBER_GENERATION_PARAMS,
    KernelForgeEnvironment,
    _parse_problem_spec,
    _worker_telemetry_flags,
    extract_json_payload,
    extract_python_source,
    format_coder_turn0_prompt,
    format_coder_turn1_prompt,
    format_prescriber_turn0_prompt,
    format_prescriber_turn1_prompt,
)
from halo.environments.tasks.kernelforge.search_space import (
    StrategistPlan,
    build_prescriber_coder_prefix,
    parse_strategist_plan_lenient,
    parse_strategist_portfolio_lenient,
    resolve_hardware_spec,
)
from halo.environments.tasks.kernelforge.zygote_verifier import format_zygote_repair_diag
from halo.inference.openai_client import build_openai_client, chat_completion
from halo.log import configure_cli_logging
from scripts.cli_arguments import add_openai_endpoint_args
from scripts.environments.inference.fast_inkling2_decode import FAST_DECODE_MODES
from scripts.environments.inference.local_hf_generator import (
    LocalInklingGenerator,
    evaluate_general_check,
    load_local_hf_model_and_tokenizer,
)

logger = logging.getLogger(__name__)


def _load_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
        if limit and len(rows) >= limit:
            break
    return rows


def summarize_kernelforge_outcomes(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute KernelBench-Verified + roofline aggregate metrics from episode/candidate records."""
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "ast_pass_rate": 0.0,
            "correctness_rate": 0.0,
            "zero_spill_rate": 0.0,
            "fast_1_0": 0.0,
            "fast_1_2": 0.0,
            "fast_1_5": 0.0,
            "solve_rate": 0.0,
            "geomean_speedup_vs_compile": 0.0,
            "mean_reward": 0.0,
        }

    ast_passes = sum(1 for r in records if r.get("ast_passed"))
    correct_passes = sum(1 for r in records if r.get("correctness_passed"))
    zero_spills = sum(1 for r in records if r.get("correctness_passed") and int(r.get("n_spills", 0)) == 0)
    fast_1_0 = sum(1 for r in records if r.get("fast_1_0"))
    fast_1_2 = sum(1 for r in records if r.get("fast_1_2"))
    fast_1_5 = sum(1 for r in records if r.get("fast_1_5"))
    solves = sum(1 for r in records if float(r.get("solve_rate", 0.0)) >= 1.0)
    speedups = [float(r["speedup_vs_compile"]) for r in records if float(r.get("speedup_vs_compile", 0.0)) > 0.0]
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    mean_reward = sum(float(r.get("reward", 0.0)) for r in records) / n
    return {
        "count": n,
        "ast_pass_rate": round(ast_passes / n, 4),
        "correctness_rate": round(correct_passes / n, 4),
        "zero_spill_rate": round(zero_spills / n, 4),
        "fast_1_0": round(fast_1_0 / n, 4),
        "fast_1_2": round(fast_1_2 / n, 4),
        "fast_1_5": round(fast_1_5 / n, 4),
        "solve_rate": round(solves / n, 4),
        "geomean_speedup_vs_compile": round(geomean, 4),
        "mean_reward": round(mean_reward, 4),
    }


def _normalize_dtype_str(raw: Any) -> str:
    s = str(raw or "").strip().lower().replace("torch.", "")
    if s in ("bf16", "bfloat16"):
        return "bfloat16"
    if s in ("fp32", "float32", "float"):
        return "float32"
    if s in ("fp16", "float16", "half"):
        return "float16"
    return s


def _is_gemm_record(rec: dict[str, Any]) -> bool:
    bc = str(rec.get("bottleneck_class") or "").strip().lower()
    if bc == "grouped_gemm_epilogue":
        return True
    pid = str(rec.get("id") or rec.get("problem_id") or "").lower()
    fam = str(rec.get("family") or "").lower()
    gemm_tokens = ("gemm", "matmul", "matrix_multiplication", "swizzled_gemm", "dual_proj_swiglu")
    return any(tok in pid or tok in fam for tok in gemm_tokens)


def _is_fp32_gemm_record(rec: dict[str, Any]) -> bool:
    if not _is_gemm_record(rec):
        return False
    dt = _normalize_dtype_str(rec.get("dtype"))
    if dt:
        return dt == "float32"
    # KernelBench Ring-1 GEMM records are FP32 by default when dtype is omitted.
    pid = str(rec.get("id") or rec.get("problem_id") or "").lower()
    fam = str(rec.get("family") or "").lower()
    return pid.startswith("kb_") or "kernelbench" in fam


def summarize_dual_ring1(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Dual Ring-1 summary separating Full, Memory-Bound / Non-GEMM, and FP32 GEMM subsets."""
    non_gemm = [r for r in records if not _is_gemm_record(r)]
    fp32_gemm = [r for r in records if _is_fp32_gemm_record(r)]
    other_gemm = [r for r in records if _is_gemm_record(r) and not _is_fp32_gemm_record(r)]
    out: dict[str, Any] = {
        "full": summarize_kernelforge_outcomes(records),
        "non_gemm_memory_bound": summarize_kernelforge_outcomes(non_gemm),
        "fp32_gemm": summarize_kernelforge_outcomes(fp32_gemm),
    }
    if other_gemm:
        out["other_gemm"] = summarize_kernelforge_outcomes(other_gemm)
    return out


def format_gate4_summary(gc: dict[str, Any]) -> dict[str, Any]:
    """Return Gate #4 general-check dict with explicit unambiguous keys for all 3 subtasks + NLL + ARC/HS mean."""
    out = dict(gc)
    arc_acc = gc.get("arc_challenge_acc_norm", gc.get("arc_acc"))
    hs_acc = gc.get("hellaswag_acc_norm", gc.get("hellaswag_acc"))
    gsm_acc = gc.get("gsm8k_acc")
    gsm_nll = gc.get("gsm8k_heldout_nll", gc.get("gsm8k_nll"))
    arc_hs_mean = gc.get("general_check_acc_mean", gc.get("arc_hs_mean"))
    if arc_hs_mean is None and arc_acc is not None and hs_acc is not None:
        arc_hs_mean = round((float(arc_acc) + float(hs_acc)) / 2.0, 4)
    out["arc_acc"] = arc_acc
    out["hellaswag_acc"] = hs_acc
    out["gsm8k_acc"] = gsm_acc
    out["gsm8k_nll"] = gsm_nll
    out["arc_hs_mean"] = arc_hs_mean
    return out


def _extract_n_spills(ver: dict[str, Any]) -> int:
    """Extract total register spills from ``kernels_metadata`` (with fallback to legacy keys)."""
    kms = ver.get("kernels_metadata") or []
    if kms:
        return sum(int(km.get("n_spills", 0) or 0) for km in kms if isinstance(km, dict))
    ck = ver.get("compiled_kernel")
    if isinstance(ck, dict) and ck.get("n_spills") is not None:
        return int(ck.get("n_spills", 0) or 0)
    return int(ver.get("n_spills", 0) or 0)


def evaluate_predictions_offline(
    env: KernelForgeEnvironment,
    dataset_rows: list[dict[str, Any]],
    predictions_by_id: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score precomputed Triton kernel submissions deterministically through ``KernelForgeEnvironment``."""
    t_start = time.perf_counter()
    zygote_eval_s = 0.0
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(dataset_rows):
        pid = str(row.get("id") or f"row_{idx}")
        ctx = {
            ANSWER_KEY: row.get(ANSWER_KEY, row),
            "family": row.get("family"),
            "bottleneck_class": row.get("bottleneck_class"),
            "target_arch": row.get("target_arch"),
            "seed": row.get("seed", idx),
            "min_bytes_moved": row.get("min_bytes_moved", 0),
            "flops": row.get("flops", 0),
        }
        prompt = row.get("prompt", f"Synthesize Triton kernel for {pid}")
        episode_ids, _ = env.reset([prompt], [ctx])
        try:
            t_ev = time.perf_counter()
            code = predictions_by_id.get(pid, "")
            if code:
                step_out = env.step(
                    episode_ids,
                    [""],
                    [
                        {
                            "tool_calls": [
                                {
                                    "id": f"submit_{idx}",
                                    "type": "function",
                                    "function": {"name": "submit_kernel", "arguments": json.dumps({"code": code})},
                                }
                            ]
                        }
                    ],
                )[0]
                if not step_out.done:
                    step_out = env.step(episode_ids, [f"```python\n{code}\n```"], [{}])[0]
            else:
                step_out = env.step(episode_ids, ["No submission provided."], [{}])[0]
            zygote_eval_s += time.perf_counter() - t_ev

            traj = step_out.trajectory
            info = traj.info
            ver = info.get("submitted_verification") or {}
            rb = info.get("reward_breakdown") or {}
            raw_spec_i = _row_to_spec(row, env.target_arch, idx)
            records.append(
                {
                    "id": pid,
                    "family": str(raw_spec_i.get("family") or ""),
                    "bottleneck_class": str(raw_spec_i.get("bottleneck_class") or ""),
                    "dtype": _normalize_dtype_str(raw_spec_i.get("dtype")),
                    "reward": float(traj.total_reward),
                    "solve_rate": float(info.get(SOLVE_RATE_KEY, 0.0)),
                    "ast_passed": bool(ver.get("ast_passed", False)),
                    "correctness_passed": bool(ver.get("correctness_passed", False)),
                    "n_spills": _extract_n_spills(ver),
                    "fast_1_0": bool(rb.get("fast_1_0", False)),
                    "fast_1_2": bool(rb.get("fast_1_2", False)),
                    "fast_1_5": bool(rb.get("fast_1_5", False)),
                    "speedup_vs_compile": float(rb.get("speedup_vs_compile", 0.0)),
                }
            )
        finally:
            env.cleanup(episode_ids)
    summary = summarize_kernelforge_outcomes(records)
    summary["dual_ring1"] = summarize_dual_ring1(records)
    summary["timing_s"] = {
        "zygote_eval_s": round(zygote_eval_s, 3),
        "total_s": round(time.perf_counter() - t_start, 3),
    }
    return summary, records


def _row_to_spec(row: dict[str, Any], arch: str, idx: int) -> dict[str, Any]:
    ans = row.get(ANSWER_KEY)
    raw = dict(row)
    if isinstance(ans, dict):
        raw = {**ans, **raw}
    elif isinstance(ans, str) and ans.strip().startswith("{"):
        try:
            loaded = json.loads(ans)
            if isinstance(loaded, dict):
                raw = {**loaded, **raw}
        except json.JSONDecodeError:
            pass
    raw.setdefault("problem_id", str(raw.get("id") or f"row_{idx}"))
    raw.setdefault("seed", idx)
    raw.setdefault("target_arch", arch)
    return raw


def _evaluate_worker_candidate(
    pid: str,
    env: KernelForgeEnvironment,
    spec: dict[str, Any],
    code: str,
    elapsed_ms: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ver = env.verify_source_for_spec(spec, code)
    rb = env._compute_breakdown_from_result(spec, ver)
    n_spills = _extract_n_spills(ver)
    solved = (
        bool(ver.get("ast_passed"))
        and bool(ver.get("correctness_passed"))
        and float(rb.get("speedup_vs_compile", 0.0)) >= env.solve_speedup_threshold
    )
    rec = {
        "id": pid,
        "family": str(spec.get("family") or ""),
        "bottleneck_class": str(spec.get("bottleneck_class") or ""),
        "dtype": _normalize_dtype_str(spec.get("dtype")),
        "reward": float(rb.get("reward", 0.0)),
        "solve_rate": 1.0 if solved else 0.0,
        "ast_passed": bool(ver.get("ast_passed", False)),
        "correctness_passed": bool(ver.get("correctness_passed", False)),
        "n_spills": n_spills,
        "fast_1_0": bool(rb.get("fast_1_0", False)),
        "fast_1_2": bool(rb.get("fast_1_2", False)),
        "fast_1_5": bool(rb.get("fast_1_5", False)),
        "speedup_vs_compile": float(rb.get("speedup_vs_compile", 0.0)),
        "selection_ms": round(elapsed_ms, 3),
    }
    return rec, ver


def _summarize_worker_record(pid: str, env: KernelForgeEnvironment, spec: dict[str, Any], code: str, elapsed_ms: float) -> dict[str, Any]:
    rec, _ = _evaluate_worker_candidate(pid, env, spec, code, elapsed_ms)
    return rec


def _best_candidate_record(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        candidates,
        key=lambda r: (
            1 if (r["ast_passed"] and r["correctness_passed"]) else 0,
            -int(r["n_spills"]),
            float(r["speedup_vs_compile"]),
            float(r["reward"]),
        ),
    )


def _trajectory_entry(
    row: dict[str, Any],
    pid: str,
    seed: int,
    eval_mode: str,
    num_plans: int,
    prompt_text: str,
    completion_text: str,
    best: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": pid,
        "seed": seed,
        "eval_mode": eval_mode,
        "num_plans": num_plans,
        "prompt": [{"role": "user", "content": prompt_text}],
        "completions": [[{"role": "assistant", "content": completion_text}]],
        "answer": row.get(ANSWER_KEY, ""),
        "reward": best["reward"],
        "metrics": {k: best[k] for k in ("ast_passed", "correctness_passed", "fast_1_0", "fast_1_2", "fast_1_5", "speedup_vs_compile")},
    }


def evaluate_prescriber_coder_mode(
    env: KernelForgeEnvironment,
    dataset_rows: list[dict[str, Any]],
    *,
    mode: str,
    generate_fn: Callable[[list[str]], list[str]],
    num_plans: int = 3,
    prompt_batch_size: int = 16,
    seed: int = 42,
    swarm_refine_turn1: bool = True,
    swarm_speed_threshold: float = 0.0,
    trajectories_out: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Zero-confound Prescriber-Coder evaluation: ``oneshot`` (0 retries) vs ``swarm`` (k plans + NULL_PLAN + optional Turn-1)."""
    if mode not in ("oneshot", "swarm", "single_agent"):
        raise ValueError(f"Expected mode in ('oneshot', 'swarm', 'single_agent'), got {mode!r}")

    t_eval_start = time.perf_counter()
    prescriber_gen_s = 0.0
    coder_gen_s = 0.0
    zygote_eval_s = 0.0

    direct_single_agent = mode == "single_agent" or (mode in ("oneshot", "swarm") and int(num_plans) == 0)
    k_port = 1 if mode == "oneshot" else max(1, int(num_plans))
    batch_sz = max(1, int(prompt_batch_size))

    prepared: list[tuple[int, dict[str, Any], str, dict[str, Any], str]] = []
    for idx, row in enumerate(dataset_rows):
        raw_spec = _row_to_spec(row, env.target_arch, idx)
        parsed_spec = _parse_problem_spec({ANSWER_KEY: raw_spec}, env.target_arch)
        if raw_spec.get("dtype") and not parsed_spec.get("dtype"):
            parsed_spec["dtype"] = raw_spec["dtype"]
        pid = str(raw_spec["problem_id"])
        prefix = build_prescriber_coder_prefix(raw_spec)
        prepared.append((idx, row, pid, parsed_spec, prefix))

    def _batched_gen(prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        if batch_sz >= len(prompts):
            return list(generate_fn(prompts))
        outs: list[str] = []
        for s in range(0, len(prompts), batch_sz):
            outs.extend(generate_fn(prompts[s : s + batch_sz]))
        return outs

    # Phase 1: Batch Prescriber calls (skipped in single_agent / num_plans=0).
    plans_by_idx: dict[int, list[StrategistPlan]] = {}
    prescriber_parsed = 0
    prescriber_valid = 0
    if not direct_single_agent:
        pr_prompts = [format_prescriber_turn0_prompt(prefix, num_plans=k_port) for _, _, _, _, prefix in prepared]
        t_pg = time.perf_counter()
        pr_replies = _batched_gen(pr_prompts)
        prescriber_gen_s += time.perf_counter() - t_pg
        for (idx, _, pid, _, _), pr_reply in zip(prepared, pr_replies, strict=True):
            raw_json = extract_json_payload(pr_reply)
            plans, is_valid, _ = parse_strategist_portfolio_lenient(
                raw_json,
                expected_k=k_port,
                default_problem_id=pid,
                default_target_hardware=env.target_arch,
            )
            if plans:
                prescriber_parsed += 1
            if is_valid:
                prescriber_valid += 1
            plans_by_idx[idx] = plans
        logger.info(
            "Prescriber Turn-0 parse summary (mode=%s k=%d): parsed=%d/%d strict_valid=%d/%d (strict_valid_rate=%.4f)",
            mode,
            k_port,
            prescriber_parsed,
            len(prepared),
            prescriber_valid,
            len(prepared),
            prescriber_valid / max(1, len(prepared)),
        )

    # Phase 2: Batch all Turn-0 Coder prompts across problems.
    coder_prompts: list[str] = []
    prompt_slices: dict[int, tuple[int, int, str]] = {}
    for idx, _, _, _, prefix in prepared:
        if direct_single_agent:
            p0 = format_coder_turn0_prompt(prefix, None)
            prompt_slices[idx] = (len(coder_prompts), len(coder_prompts) + 1, "single_agent")
            coder_prompts.append(p0)
            continue
        plans = plans_by_idx.get(idx, [])
        if mode == "oneshot" and not plans:
            prompt_slices[idx] = (0, 0, mode)
            continue
        c_list = [format_coder_turn0_prompt(prefix, plan) for plan in plans]
        if mode == "swarm":
            c_list.append(format_coder_turn0_prompt(prefix, None))  # +1 NULL_PLAN slot
        start_c = len(coder_prompts)
        coder_prompts.extend(c_list)
        prompt_slices[idx] = (start_c, len(coder_prompts), mode)

    t_cg = time.perf_counter()
    coder_replies = _batched_gen(coder_prompts)
    coder_gen_s += time.perf_counter() - t_cg

    # Phase 3: Deterministic CUDAZygotePool verification & Turn-0 selection.
    records: list[dict[str, Any]] = []
    best_state_by_pos: list[dict[str, Any]] = []
    for pos, (idx, row, pid, parsed_spec, prefix) in enumerate(prepared):
        lo, hi, tag_mode = prompt_slices[idx]
        if lo == hi:
            fail_rec = {
                "id": pid,
                "family": str(parsed_spec.get("family") or ""),
                "bottleneck_class": str(parsed_spec.get("bottleneck_class") or ""),
                "dtype": _normalize_dtype_str(parsed_spec.get("dtype")),
                "reward": -1.0,
                "solve_rate": 0.0,
                "ast_passed": False,
                "correctness_passed": False,
                "n_spills": 0,
                "fast_1_0": False,
                "fast_1_2": False,
                "fast_1_5": False,
                "speedup_vs_compile": 0.0,
                "selection_ms": 0.0,
                "eval_mode": tag_mode,
            }
            records.append(fail_rec)
            best_state_by_pos.append(
                {
                    "pos": pos,
                    "idx": idx,
                    "row": row,
                    "pid": pid,
                    "parsed_spec": parsed_spec,
                    "prefix": prefix,
                    "tag_mode": tag_mode,
                    "best": fail_rec,
                    "best_ver": {"ast_passed": False, "correctness_passed": False},
                    "best_code": "",
                    "best_prompt": "",
                    "best_reply": "",
                    "needs_repair": True,
                    "speed_triggered": False,
                }
            )
            continue

        c_prompts_i = coder_prompts[lo:hi]
        c_replies_i = coder_replies[lo:hi]
        t0 = time.perf_counter_ns()
        t_zev = time.perf_counter()
        if len(c_replies_i) == 1:
            code = extract_python_source(c_replies_i[0]) or c_replies_i[0]
            best, best_ver = _evaluate_worker_candidate(pid, env, parsed_spec, code, (time.perf_counter_ns() - t0) / 1e6)
            best_idx = 0
            best_code = code
        else:
            evals: list[tuple[dict[str, Any], dict[str, Any], str]] = []
            for rep in c_replies_i:
                code_i = extract_python_source(rep) or rep
                rec_i, ver_i = _evaluate_worker_candidate(
                    pid, env, parsed_spec, code_i, (time.perf_counter_ns() - t0) / 1e6
                )
                evals.append((rec_i, ver_i, code_i))
            candidates = [ev[0] for ev in evals]
            best = _best_candidate_record(candidates)
            best_idx = candidates.index(best)
            best_ver = evals[best_idx][1]
            best_code = evals[best_idx][2]
            best["selection_ms"] = round((time.perf_counter_ns() - t0) / 1e6, 3)
        zygote_eval_s += time.perf_counter() - t_zev
        best["eval_mode"] = tag_mode
        records.append(best)
        needs_repair, tflags = _worker_telemetry_flags(
            best_ver,
            env.target_arch,
            speed_repair_threshold=float(swarm_speed_threshold),
            speedup_vs_compile=float(best.get("speedup_vs_compile", 0.0)),
        )
        speed_triggered = bool(tflags.get("below_speed_threshold", False))
        best_state_by_pos.append(
            {
                "pos": pos,
                "idx": idx,
                "row": row,
                "pid": pid,
                "parsed_spec": parsed_spec,
                "prefix": prefix,
                "tag_mode": tag_mode,
                "best": best,
                "best_ver": best_ver,
                "best_code": best_code,
                "best_prompt": c_prompts_i[best_idx],
                "best_reply": c_replies_i[best_idx],
                "needs_repair": needs_repair,
                "speed_triggered": speed_triggered,
            }
        )

    # Phase 4: Optional Turn-1 Markovian refinement in swarm mode when Turn-0 fails compile/parity, spills,
    # or passes below `swarm_speed_threshold` (monotonically preserving best Turn-0 kernel on regression/tie).
    turn1_attempted = 0
    turn1_improved = 0
    turn1_speed_triggered = 0
    if mode == "swarm" and swarm_refine_turn1:
        repair_states = [st for st in best_state_by_pos if st["needs_repair"]]
        if repair_states:
            turn1_attempted = len(repair_states)
            turn1_speed_triggered = sum(1 for st in repair_states if st.get("speed_triggered"))
            diags: list[str] = []
            for st in repair_states:
                d0 = format_zygote_repair_diag(st["best_ver"], max_chars=200)
                if st.get("speed_triggered") and float(swarm_speed_threshold) > 0.0:
                    d0 = (
                        f"{d0}\nspeed_target: passed parity at {float(st['best'].get('speedup_vs_compile', 0.0)):.3f}x "
                        f"(< {float(swarm_speed_threshold):.2f}x target); optimize for speed while preserving parity and 0 spills."
                    )
                diags.append(d0)
            t1_plans: list[StrategistPlan | None] = [None] * len(repair_states)
            if not direct_single_agent:
                t1_pr_prompts = [
                    format_prescriber_turn1_prompt(st["prefix"], st["best_code"], d0)
                    for st, d0 in zip(repair_states, diags, strict=True)
                ]
                t_pg1 = time.perf_counter()
                t1_pr_replies = _batched_gen(t1_pr_prompts)
                prescriber_gen_s += time.perf_counter() - t_pg1
                for k_i, (st, rep) in enumerate(zip(repair_states, t1_pr_replies, strict=True)):
                    plan_1, _, _ = parse_strategist_plan_lenient(
                        extract_json_payload(rep),
                        default_problem_id=st["pid"],
                        default_target_hardware=env.target_arch,
                    )
                    t1_plans[k_i] = plan_1

            t1_c_prompts = [
                format_coder_turn1_prompt(
                    st["prefix"],
                    st["best_code"],
                    plan_1=pl1,
                    diag_0=d0,
                )
                for st, pl1, d0 in zip(repair_states, t1_plans, diags, strict=True)
            ]
            t_cg1 = time.perf_counter()
            t1_c_replies = _batched_gen(t1_c_prompts)
            coder_gen_s += time.perf_counter() - t_cg1

            for st, c_p1, c_r1 in zip(repair_states, t1_c_prompts, t1_c_replies, strict=True):
                t1_ns = time.perf_counter_ns()
                t_zev1 = time.perf_counter()
                code_1 = extract_python_source(c_r1) or c_r1
                cand_1, _ = _evaluate_worker_candidate(
                    st["pid"], env, st["parsed_spec"], code_1, (time.perf_counter_ns() - t1_ns) / 1e6
                )
                zygote_eval_s += time.perf_counter() - t_zev1
                cand_1["eval_mode"] = st["tag_mode"]
                winner = _best_candidate_record([st["best"], cand_1])
                if winner is cand_1:
                    turn1_improved += 1
                    cand_1["refined_turn1"] = True
                    records[st["pos"]] = cand_1
                    st["best"] = cand_1
                    st["best_prompt"] = c_p1
                    st["best_reply"] = c_r1

    if trajectories_out is not None:
        for st in best_state_by_pos:
            if not st["best_prompt"] and not st["best_reply"]:
                continue
            trajectories_out.append(
                _trajectory_entry(
                    st["row"],
                    st["pid"],
                    seed,
                    st["tag_mode"],
                    int(num_plans),
                    st["best_prompt"],
                    st["best_reply"],
                    st["best"],
                )
            )

    total_eval_s = time.perf_counter() - t_eval_start
    summary_out = summarize_kernelforge_outcomes(records)
    summary_out["dual_ring1"] = summarize_dual_ring1(records)
    if not direct_single_agent and prepared:
        summary_out["prescriber_parse_rate"] = round(prescriber_parsed / len(prepared), 4)
        summary_out["prescriber_strict_valid_rate"] = round(prescriber_valid / len(prepared), 4)
    if mode == "swarm":
        summary_out["swarm_refine_turn1"] = bool(swarm_refine_turn1)
        summary_out["swarm_speed_threshold"] = float(swarm_speed_threshold)
        summary_out["turn1_refine_attempted"] = turn1_attempted
        summary_out["turn1_speed_triggered"] = turn1_speed_triggered
        summary_out["turn1_refine_improved"] = turn1_improved
    summary_out["timing_s"] = {
        "prescriber_gen_s": round(prescriber_gen_s, 3),
        "coder_gen_s": round(coder_gen_s, 3),
        "zygote_eval_s": round(zygote_eval_s, 3),
        "total_s": round(total_eval_s, 3),
    }
    dr1 = summary_out["dual_ring1"]
    ng = dr1["non_gemm_memory_bound"]
    fg = dr1["fp32_gemm"]
    logger.info(
        "KernelForge eval timing (mode=%s seed=%d): prescriber_gen=%.2fs coder_gen=%.2fs zygote_eval=%.2fs total=%.2fs | "
        "prescriber_strict_valid_rate=%s | turn1=%d/%d (speed_triggered=%d) | "
        "Full[n=%d corr=%.4f f1.0=%.4f f1.2=%.4f geo=%.4f] | "
        "NonGEMM[n=%d corr=%.4f f1.0=%.4f f1.2=%.4f geo=%.4f] | "
        "FP32_GEMM[n=%d corr=%.4f f1.0=%.4f f1.2=%.4f geo=%.4f]",
        mode,
        seed,
        prescriber_gen_s,
        coder_gen_s,
        zygote_eval_s,
        total_eval_s,
        summary_out.get("prescriber_strict_valid_rate", "n/a"),
        turn1_improved,
        turn1_attempted,
        turn1_speed_triggered,
        summary_out["count"],
        summary_out["correctness_rate"],
        summary_out["fast_1_0"],
        summary_out["fast_1_2"],
        summary_out["geomean_speedup_vs_compile"],
        ng["count"],
        ng["correctness_rate"],
        ng["fast_1_0"],
        ng["fast_1_2"],
        ng["geomean_speedup_vs_compile"],
        fg["count"],
        fg["correctness_rate"],
        fg["fast_1_0"],
        fg["fast_1_2"],
        fg["geomean_speedup_vs_compile"],
    )
    return summary_out, records


def role_generation_params(prompt: str, *, max_tokens_override: int | None = None) -> dict[str, Any]:
    """Select locked Prescriber/Coder reasoning_effort & token budgets (never reasoning_effort='none' for Coder)."""
    base = PRESCRIBER_GENERATION_PARAMS if "[ROLE: PRESCRIBER]" in prompt else CODER_GENERATION_PARAMS
    return {
        "reasoning_effort": str(base["reasoning_effort"]),
        "max_tokens": int(max_tokens_override) if max_tokens_override is not None else int(base["max_new_tokens"]),
    }


def _openai_batch_generator(
    client: Any,
    *,
    model: str,
    rollout: RolloutConfig,
    max_tokens_override: int | None = None,
) -> Callable[[list[str]], list[str]]:
    async def _run_all(prompts: list[str]) -> list[str]:
        tasks = []
        for p in prompts:
            rp = role_generation_params(p, max_tokens_override=max_tokens_override)
            tasks.append(
                chat_completion(
                    client,
                    model=model,
                    messages=[{"role": "user", "content": p}],
                    temperature=rollout.temperature,
                    top_p=rollout.top_p,
                    max_tokens=rp["max_tokens"],
                    reasoning_effort=rp["reasoning_effort"],
                )
            )
        resps = await asyncio.gather(*tasks)
        return [str(r.choices[0].message.content or "") for r in resps]

    return lambda prompts: asyncio.run(_run_all(prompts))


def _parse_int_csv(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    vals = tuple(int(x.strip()) for x in str(raw).split(",") if x.strip())
    return vals or None


def _non_negative_int(value: str) -> int:
    ival = int(value)
    if ival < 0:
        raise argparse.ArgumentTypeError(f"Expected non-negative integer, got {value!r}")
    return ival


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate KernelForge-SDPG policies on PyTorch Op-DAG tasks.")
    p.add_argument("--dataset", required=True, help="JSONL eval split produced by generate_kernelforge_dataset.py.")
    add_openai_endpoint_args(p, model_help=None)
    p.add_argument("--model", default=None, help="Served model name (required unless --predictions_jsonl or --local_hf_model is set).")
    p.add_argument("--local_hf_model", default=None, help="Run inference directly on a local/HF model in-process.")
    p.add_argument("--model_revision", default=None, help="Optional Hub revision commit when using --local_hf_model.")
    p.add_argument("--adapter_path", default=None, help="Optional PEFT LoRA adapter directory on top of --local_hf_model.")
    p.add_argument(
        "--no_merge_adapter",
        action="store_true",
        help="Keep PEFT LoRA adapter wrappers unmerged instead of calling merge_and_unload() for read-only eval.",
    )
    p.add_argument("--batch_size", type=int, default=8, help="Prompt batch size for --local_hf_model or batched mode.")
    p.add_argument(
        "--fast_decode",
        default="triton_gather_mm",
        choices=list(FAST_DECODE_MODES),
        help="Inkling-2-Mini decode kernel mode for --local_hf_model.",
    )
    p.add_argument(
        "--loop_cd_alpha",
        type=float,
        default=0.0,
        help="Optional zero-extra-FLOP LoopCD-Hidden extrapolation weight at Inkling-2-Mini loop exit (default: 0.0 = off).",
    )
    p.add_argument("--prescriber_effort", default=None, help="Override reasoning_effort for [ROLE: PRESCRIBER].")
    p.add_argument("--coder_effort", default=None, help="Override reasoning_effort for [ROLE: CODER].")
    p.add_argument("--prescriber_max_tokens", type=int, default=None, help="Max new tokens for [ROLE: PRESCRIBER].")
    p.add_argument("--coder_max_tokens", type=int, default=None, help="Max new tokens for [ROLE: CODER].")
    p.add_argument("--compile_decode", default=None, help="Optional transformers CompileConfig mode for StaticCache decode (e.g. default, reduce-overhead).")
    p.add_argument(
        "--compile_buckets",
        default=None,
        help="Optional comma-separated fixed batch-size buckets for --compile_decode (e.g. '32' or '16,32').",
    )
    p.add_argument(
        "--compile_prompt_buckets",
        default=None,
        help="Optional comma-separated fixed prompt-width buckets for --compile_decode (e.g. '2560' or '2048,3072').",
    )
    p.add_argument(
        "--max_cache_len",
        type=int,
        default=7168,
        help="StaticCache max_cache_len when --compile_decode is active (default: 7168).",
    )
    p.add_argument("--general_check_jsonl", default=None, help="Optional Gate #4 general check JSONL to score alongside.")
    p.add_argument("--training_config", default=None, help="Optional YAML contract for rollout sampling defaults.")
    p.add_argument(
        "--mode",
        default="oneshot",
        choices=["oneshot", "swarm", "single_agent", "both", "endpoint", "offline"],
        help="Evaluation mode: 0-retry oneshot, Prescriber+Coder+NULL_PLAN swarm, single_agent, or legacy endpoint/offline.",
    )
    p.add_argument(
        "--swarm_refine_turn1",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In --mode swarm, run Turn-1 Markovian refinement when Turn-0 best fails compile/parity or spills (default: True).",
    )
    p.add_argument(
        "--swarm_speed_threshold",
        type=float,
        default=0.0,
        help="Optional opt-in speedup_vs_compile threshold triggering Turn-1 speed refinement in swarm mode (default: 0.0 = off; 1.15 for v2.1).",
    )
    p.add_argument(
        "--portfolio_size",
        "--num_plans",
        dest="portfolio_size",
        type=_non_negative_int,
        default=3,
        help="Prescriber plan count >= 0 (0 toggles single-agent Markovian baseline; k >= 1 enables k plans + NULL_PLAN).",
    )
    p.add_argument(
        "--target_arch",
        default="SM90",
        choices=["SM89", "SM90", "SM100"],
        help="Target GPU architecture (SM89, SM90, or SM100; default: SM90).",
    )
    p.add_argument(
        "--allow_tf32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable TF32 tensor cores for FP32 cuBLAS/Inductor verification and timing (default: True; use --no-allow_tf32 for strict IEEE FP32).",
    )
    p.add_argument(
        "--allow_hybrid_cublas_triton",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow hybrid cuBLAS GEMM + Triton epilogue kernels in AST/verifier checks (default: False).",
    )
    p.add_argument("--solve_speedup_threshold", type=float, default=1.0, help="Minimum speedup vs torch.compile required to count as solved.")
    p.add_argument("--l2_flush_mb", type=int, default=160, help="Cold L2 cache flush buffer size in MiB (must exceed L2 capacity).")
    p.add_argument("--max_turns", type=int, default=None, help="Maximum tool interaction turns per episode in endpoint mode.")
    p.add_argument("--num_examples", type=int, default=60, help="Maximum number of dataset problems to evaluate.")
    p.add_argument("--num_samples", type=int, default=1, help="Rollout samples per problem in endpoint mode.")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Evaluation seeds reported in endpoint mode.")
    p.add_argument("--temperature", type=float, default=None, help="Sampling temperature override.")
    p.add_argument("--top_p", type=float, default=None, help="Nucleus top-p sampling override.")
    p.add_argument("--max_tokens", type=int, default=None, help="Maximum generated tokens override per completion.")
    p.add_argument("--request_timeout", type=float, default=None, help="Per-request HTTP timeout in seconds.")
    p.add_argument("--max_workers", type=int, default=16, help="Maximum concurrent evaluation workers.")
    p.add_argument("--output_path", default=None, help="Optional JSON file for evaluation summary and records.")
    trajectories = p.add_mutually_exclusive_group()
    trajectories.add_argument("--save_trajectories", default=None, help="Output JSONL file path for collected trajectories.")
    trajectories.add_argument("--trajectory_dir", default=None, help="Directory to write per-episode trajectory JSON files.")
    p.add_argument("--predictions_jsonl", default=None, help="Optional JSONL {id, code} for offline verification.")
    return p.parse_args(argv)


def _aggregate_seed_summaries(per_seed: dict[int, dict[str, Any]]) -> dict[str, Any]:
    if not per_seed:
        return {}
    keys = [
        "ast_pass_rate",
        "correctness_rate",
        "zero_spill_rate",
        "fast_1_0",
        "fast_1_2",
        "fast_1_5",
        "solve_rate",
        "geomean_speedup_vs_compile",
        "mean_reward",
        "prescriber_parse_rate",
        "prescriber_strict_valid_rate",
    ]
    agg: dict[str, Any] = {"num_seeds": len(per_seed)}
    for k in keys:
        vals = [float(s[k]) for s in per_seed.values() if k in s]
        if vals:
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / len(vals)
            agg[f"{k}_mean"] = round(mu, 4)
            agg[f"{k}_std"] = round(math.sqrt(var), 4)
    # Aggregate Dual Ring-1 subsets across seeds when present.
    dual_agg: dict[str, Any] = {}
    for subset_key in ("full", "non_gemm_memory_bound", "fp32_gemm", "other_gemm"):
        sub_per_seed = {
            sd: s["dual_ring1"][subset_key]
            for sd, s in per_seed.items()
            if isinstance(s.get("dual_ring1"), dict) and subset_key in s["dual_ring1"]
        }
        if sub_per_seed:
            sub_agg: dict[str, Any] = {
                "num_seeds": len(sub_per_seed),
                "count": int(next(iter(sub_per_seed.values())).get("count", 0)),
            }
            for k in keys[:9]:
                vals = [float(sv[k]) for sv in sub_per_seed.values() if k in sv]
                if vals:
                    mu = sum(vals) / len(vals)
                    var = sum((v - mu) ** 2 for v in vals) / len(vals)
                    sub_agg[f"{k}_mean"] = round(mu, 4)
                    sub_agg[f"{k}_std"] = round(math.sqrt(var), 4)
            dual_agg[subset_key] = sub_agg
    if dual_agg:
        agg["dual_ring1"] = dual_agg
    return agg


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    t_main_start = time.perf_counter()
    if not args.predictions_jsonl and args.mode != "offline" and not args.model and not args.local_hf_model:
        raise SystemExit("--model or --local_hf_model is required when running live rollouts (without --predictions_jsonl).")
    arch = resolve_hardware_spec(args.target_arch).arch_key
    dataset_rows = _load_jsonl(Path(args.dataset), limit=args.num_examples)
    env = KernelForgeEnvironment(
        target_arch=arch,
        solve_speedup_threshold=args.solve_speedup_threshold,
        l2_flush_mb=args.l2_flush_mb,
        allow_tf32=bool(args.allow_tf32),
        allow_hybrid_cublas_triton=bool(args.allow_hybrid_cublas_triton),
        **(({"max_turns": args.max_turns}) if args.max_turns is not None else {}),
    )
    loop_cd_alpha = float(getattr(args, "loop_cd_alpha", 0.0))
    hf_model_obj = None
    hf_tokenizer = None
    model_load_s = 0.0
    try:
        if args.predictions_jsonl or args.mode == "offline":
            preds = {
                str(r["id"]): str(r.get("code") or r.get("completion") or "")
                for r in _load_jsonl(Path(args.predictions_jsonl))
            }
            summary, records = evaluate_predictions_offline(env, dataset_rows, preds)
            payload: dict[str, Any] = {
                "target_arch": arch,
                "mode": "offline_predictions",
                "allow_tf32": bool(args.allow_tf32),
                "allow_hybrid_cublas_triton": bool(args.allow_hybrid_cublas_triton),
                "loop_cd_alpha": loop_cd_alpha,
                "summary": summary,
                "records": records,
                "timing_s": {
                    "model_load_s": 0.0,
                    "prescriber_gen_s": 0.0,
                    "coder_gen_s": 0.0,
                    "zygote_eval_s": float((summary.get("timing_s") or {}).get("zygote_eval_s", 0.0)),
                    "total_s": round(time.perf_counter() - t_main_start, 3),
                },
            }
        elif args.mode in ("oneshot", "swarm", "single_agent", "both"):
            contract = load_training_contract(args.training_config)
            rollout = rollout_config_from_args(args, contract, env, default_temperature=RolloutConfig.temperature)
            if args.local_hf_model:
                t_ml = time.perf_counter()
                hf_model_obj, hf_tokenizer = load_local_hf_model_and_tokenizer(
                    args.local_hf_model,
                    revision=args.model_revision,
                    adapter_path=args.adapter_path,
                    merge_adapter=not args.no_merge_adapter,
                    fast_decode=args.fast_decode,
                    loop_cd_alpha=args.loop_cd_alpha,
                )
                model_load_s = time.perf_counter() - t_ml
                logger.info("Loaded local HF model %s in %.2fs", args.local_hf_model, model_load_s)
                compile_bucket_sizes = _parse_int_csv(args.compile_buckets)
                compile_prompt_bucket_sizes = _parse_int_csv(args.compile_prompt_buckets)
                local_gen = LocalInklingGenerator(
                    hf_model_obj,
                    hf_tokenizer,
                    batch_size=args.batch_size,
                    temperature=rollout.temperature,
                    top_p=rollout.top_p,
                    seed=int(args.seeds[0]),
                    max_tokens_override=args.max_tokens,
                    prescriber_max_tokens=args.prescriber_max_tokens,
                    coder_max_tokens=args.coder_max_tokens,
                    prescriber_effort=args.prescriber_effort,
                    coder_effort=args.coder_effort,
                    compile_decode_mode=args.compile_decode,
                    max_cache_len=args.max_cache_len,
                    compile_bucket_sizes=compile_bucket_sizes,
                    compile_prompt_bucket_sizes=compile_prompt_bucket_sizes,
                    tail_absorb_ratio=1.0 if compile_bucket_sizes else 1.25,
                )
                gen_fn = local_gen
            else:
                local_gen = None
                client = build_openai_client(base_url=args.base_url, api_key_override=args.api_key)
                gen_fn = _openai_batch_generator(
                    client, model=args.model, rollout=rollout, max_tokens_override=args.max_tokens
                )
            modes = ["oneshot", "swarm"] if args.mode == "both" else [args.mode]
            results_by_mode: dict[str, Any] = {}
            all_trajectories: list[dict[str, Any]] = []
            tot_presc_gen_s = 0.0
            tot_coder_gen_s = 0.0
            tot_zygote_eval_s = 0.0
            payload: dict[str, Any] = {
                "target_arch": arch,
                "mode": args.mode,
                "allow_tf32": bool(args.allow_tf32),
                "allow_hybrid_cublas_triton": bool(args.allow_hybrid_cublas_triton),
                "loop_cd_alpha": loop_cd_alpha,
                "num_plans": args.portfolio_size,
                "swarm_refine_turn1": bool(args.swarm_refine_turn1),
                "swarm_speed_threshold": float(args.swarm_speed_threshold),
                "seeds": [int(s) for s in args.seeds],
                "generation_params": {
                    "prescriber": {
                        **PRESCRIBER_GENERATION_PARAMS,
                        "effort_used": args.prescriber_effort or PRESCRIBER_GENERATION_PARAMS["reasoning_effort"],
                        "max_tokens_used": args.prescriber_max_tokens or args.max_tokens or PRESCRIBER_GENERATION_PARAMS["max_new_tokens"],
                    },
                    "coder": {
                        **CODER_GENERATION_PARAMS,
                        "effort_used": args.coder_effort or CODER_GENERATION_PARAMS["reasoning_effort"],
                        "max_tokens_used": args.coder_max_tokens or args.max_tokens or CODER_GENERATION_PARAMS["max_new_tokens"],
                    },
                },
                "results": results_by_mode,
            }
            for m in modes:
                per_seed_m: dict[int, dict[str, Any]] = {}
                records_by_seed: dict[int, list[dict[str, Any]]] = {}
                for eval_seed in args.seeds:
                    if local_gen is not None:
                        local_gen.set_seed(int(eval_seed))
                    summary_s, recs_s = evaluate_prescriber_coder_mode(
                        env,
                        dataset_rows,
                        mode=m,
                        generate_fn=gen_fn,
                        num_plans=args.portfolio_size,
                        prompt_batch_size=(len(dataset_rows) * 5) if local_gen is not None else 16,
                        seed=int(eval_seed),
                        swarm_refine_turn1=bool(args.swarm_refine_turn1),
                        swarm_speed_threshold=float(args.swarm_speed_threshold),
                        trajectories_out=all_trajectories if args.save_trajectories else None,
                    )
                    ts = summary_s.get("timing_s") or {}
                    tot_presc_gen_s += float(ts.get("prescriber_gen_s", 0.0))
                    tot_coder_gen_s += float(ts.get("coder_gen_s", 0.0))
                    tot_zygote_eval_s += float(ts.get("zygote_eval_s", 0.0))
                    per_seed_m[int(eval_seed)] = summary_s
                    records_by_seed[int(eval_seed)] = recs_s
                    results_by_mode[m] = {
                        "aggregate": _aggregate_seed_summaries(per_seed_m),
                        "per_seed": per_seed_m,
                        "records_by_seed": records_by_seed,
                        "summary": per_seed_m[int(args.seeds[0])],
                        "records": records_by_seed[int(args.seeds[0])],
                    }
                    payload["timing_s"] = {
                        "model_load_s": round(model_load_s, 3),
                        "prescriber_gen_s": round(tot_presc_gen_s, 3),
                        "coder_gen_s": round(tot_coder_gen_s, 3),
                        "zygote_eval_s": round(tot_zygote_eval_s, 3),
                        "total_s": round(time.perf_counter() - t_main_start, 3),
                    }
                    if local_gen is not None:
                        payload["token_efficiency"] = local_gen.get_generation_summary()
                    if args.save_trajectories and all_trajectories:
                        traj_out = Path(args.save_trajectories)
                        traj_out.parent.mkdir(parents=True, exist_ok=True)
                        traj_out.write_text(
                            "\n".join(json.dumps(t, ensure_ascii=False) for t in all_trajectories) + "\n",
                            encoding="utf-8",
                        )
                    if args.output_path:
                        out_path = Path(args.output_path)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    logger.info("Finished mode=%s seed=%d: %s", m, int(eval_seed), json.dumps(summary_s))
            if args.general_check_jsonl and hf_model_obj is not None and hf_tokenizer is not None:
                gc_rows = _load_jsonl(Path(args.general_check_jsonl))
                gc_raw = evaluate_general_check(
                    hf_model_obj,
                    hf_tokenizer,
                    gc_rows,
                    batch_size=max(1, args.batch_size),
                )
                gc_fmt = format_gate4_summary(gc_raw)
                payload["general_check"] = gc_fmt
                logger.info(
                    "Gate #4 General Check Summary: arc_acc=%s (n=%s) | hellaswag_acc=%s (n=%s) | "
                    "gsm8k_acc=%s (n=%s) | gsm8k_nll=%s | arc_hs_mean=%s",
                    gc_fmt.get("arc_acc"),
                    gc_fmt.get("arc_challenge_n"),
                    gc_fmt.get("hellaswag_acc"),
                    gc_fmt.get("hellaswag_n"),
                    gc_fmt.get("gsm8k_acc"),
                    gc_fmt.get("gsm8k_n"),
                    gc_fmt.get("gsm8k_nll"),
                    gc_fmt.get("arc_hs_mean"),
                )
            payload["timing_s"] = {
                "model_load_s": round(model_load_s, 3),
                "prescriber_gen_s": round(tot_presc_gen_s, 3),
                "coder_gen_s": round(tot_coder_gen_s, 3),
                "zygote_eval_s": round(tot_zygote_eval_s, 3),
                "total_s": round(time.perf_counter() - t_main_start, 3),
            }
            logger.info("Total KernelForge eval timing breakdown: %s", json.dumps(payload["timing_s"]))
        else:
            examples = [
                {
                    "id": str(r.get("id") or f"row_{i}"),
                    "prompt": r["prompt"],
                    "context": {ANSWER_KEY: r.get(ANSWER_KEY, r)},
                    "group": r.get("family"),
                }
                for i, r in enumerate(dataset_rows)
            ]
            contract = load_training_contract(args.training_config)
            rollout = rollout_config_from_args(args, contract, env, default_temperature=RolloutConfig.temperature)
            client = build_openai_client(base_url=args.base_url, api_key_override=args.api_key)
            traj_path = resolve_trajectory_path(args, "kernelforge", "eval")
            per_seed: dict[int, dict[str, Any]] = {}
            for seed in args.seeds:
                results = asyncio.run(
                    collect_results(
                        env,
                        examples,
                        client,
                        rollout=rollout,
                        num_samples=args.num_samples,
                        success_threshold=1.0,
                        max_workers=args.max_workers,
                        collect_trajectories=bool(traj_path),
                    )
                )
                report(results, num_samples=args.num_samples, title=f"kernelforge ({arch}, seed={seed})")
                row_specs_by_id = {
                    str(row.get("id") or f"row_{i}"): _row_to_spec(row, arch, i)
                    for i, row in enumerate(dataset_rows)
                }
                seed_records = []
                for r in results:
                    rid = str(r.get("id") or "")
                    spec_i = row_specs_by_id.get(rid, {})
                    seed_records.append(
                        {
                            "id": r.get("id"),
                            "family": str(spec_i.get("family") or ""),
                            "bottleneck_class": str(spec_i.get("bottleneck_class") or ""),
                            "dtype": _normalize_dtype_str(spec_i.get("dtype")),
                            "reward": float(r.get("reward", 0.0)),
                            "solve_rate": float((r.get("metrics") or {}).get(SOLVE_RATE_KEY, 0.0)),
                            "ast_passed": bool((r.get("metrics") or {}).get("outcome/ast_pass", 0.0) >= 1.0),
                            "correctness_passed": bool(
                                (r.get("metrics") or {}).get("outcome/correctness_pass", 0.0) >= 1.0
                            ),
                            "fast_1_0": bool((r.get("metrics") or {}).get("outcome/fast_1_0", 0.0) >= 1.0),
                            "fast_1_2": bool((r.get("metrics") or {}).get("outcome/fast_1_2", 0.0) >= 1.0),
                            "fast_1_5": bool((r.get("metrics") or {}).get("outcome/fast_1_5", 0.0) >= 1.0),
                            "speedup_vs_compile": float((r.get("metrics") or {}).get("outcome/speedup_vs_compile", 0.0)),
                        }
                    )
                seed_summary = summarize_kernelforge_outcomes(seed_records)
                seed_summary["dual_ring1"] = summarize_dual_ring1(seed_records)
                per_seed[seed] = seed_summary
            payload = {
                "target_arch": arch,
                "mode": "endpoint_rollouts",
                "allow_tf32": bool(args.allow_tf32),
                "allow_hybrid_cublas_triton": bool(args.allow_hybrid_cublas_triton),
                "loop_cd_alpha": loop_cd_alpha,
                "per_seed": per_seed,
            }
        if args.output_path:
            out_path = Path(args.output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        logger.info(
            "KernelForge evaluation complete: %s",
            json.dumps(payload.get("summary") or payload.get("results") or payload.get("per_seed")),
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
