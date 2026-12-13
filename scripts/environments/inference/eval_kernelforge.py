#!/usr/bin/env python
"""Evaluate a model or precomputed candidate completions on KernelForge across multiple seeds.

Supports both multi-turn rollout evaluation against an OpenAI-compatible inference server (via ``KernelForgeEnvironment``)
and direct offline verification of pre-generated candidate JSONL records via ``--predictions_jsonl``, reporting
AST pass rate, 5-case correctness parity, zero-spill rate, Fast@1.0 / Fast@1.2 / Fast@1.5, and geometric mean speedup.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from halo.entrypoints.eval_contract import load_training_contract, resolve_trajectory_path, rollout_config_from_args
from halo.env import env_str
from halo.environments.episodes.episode_keys import ANSWER_KEY, SOLVE_RATE_KEY
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import collect_results, report, write_trajectories_jsonl
from halo.environments.tasks.kernelforge.environment import (
    CODER_GENERATION_PARAMS,
    KERNELFORGE_SYSTEM_PROMPT,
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
from halo.environments.tasks.kernelforge.standalone_guards import (
    repair_standalone_triton3_and_shmem,
    run_single_ast_stub_retry,
)
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    AnnotatedTrajectoryRecord,
    annotate_optimization_record,
)
from halo.environments.tasks.kernelforge.zygote_verifier import format_zygote_repair_diag
from halo.inference.openai_client import build_openai_client, chat_completion
from halo.kernels.fused_profile import fused_profile_status
from halo.log import configure_cli_logging
from scripts.cli_arguments import add_openai_endpoint_args
from scripts.environments.inference.fast_inkling2_decode import FAST_DECODE_MODES
from scripts.environments.inference.local_hf_generator import (
    LocalInklingGenerator,
    evaluate_general_check,
    load_local_hf_model_and_tokenizer,
    parse_inkling_raw_completion,
)

logger = logging.getLogger(__name__)


def _emit_eval_heartbeat(message: str) -> None:
    """Emit a single-line unbuffered progress heartbeat so watchdogs distinguish live GPU work from hangs."""
    print(f"[HEARTBEAT][eval_kernelforge] {message}", flush=True)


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


def infer_eval_dataset_split(dataset_path: str | Path | None, *, is_gate4: bool = False) -> str:
    """Infer fail-closed eval holdout ``dataset_split`` from dataset path/mode (never trainable)."""
    if is_gate4:
        return "gate4_eval_holdout"
    low = str(dataset_path or "").lower()
    if "ring1" in low or "kernelbench" in low:
        return "ring1_eval_holdout"
    if "ring2" in low or "op_dag" in low or "op-dag" in low:
        return "ring2_eval_holdout"
    return "eval_holdout"


def _sanitize_holdout_split(dataset_split: str | None) -> str:
    cleaned = str(dataset_split or "").strip()
    if not cleaned or cleaned == "prod_rl_train" or "holdout" not in cleaned.lower():
        return "eval_holdout"
    return cleaned


def resolve_captured_data_path(args: argparse.Namespace) -> Path | None:
    """Resolve crash-safe 100% eval capture JSONL path (ON by default when output/trajectory path is set)."""
    if bool(getattr(args, "no_capture_eval_data", False)):
        return None
    explicit = getattr(args, "captured_data_jsonl", None)
    if explicit:
        return Path(explicit)
    out_path = getattr(args, "output_path", None)
    if out_path:
        out_p = Path(out_path)
        return out_p.with_name(f"{out_p.stem}_all_generations.jsonl")
    save_traj = getattr(args, "save_trajectories", None)
    if save_traj:
        traj_p = Path(save_traj)
        return traj_p.with_name(f"{traj_p.stem}_all_generations.jsonl")
    traj_dir = getattr(args, "trajectory_dir", None)
    if traj_dir:
        ds_stem = Path(str(getattr(args, "dataset", "eval"))).stem
        return Path(traj_dir) / f"{ds_stem}_all_generations.jsonl"
    return None


def _resolve_prescriber_coder_trajectory_path(args: argparse.Namespace) -> Path | None:
    save_traj = getattr(args, "save_trajectories", None)
    if save_traj:
        return Path(save_traj)
    traj_dir = getattr(args, "trajectory_dir", None)
    if traj_dir:
        out_path = getattr(args, "output_path", None)
        stem = Path(out_path).stem if out_path else Path(str(getattr(args, "dataset", "eval"))).stem
        return Path(traj_dir) / f"{stem}_trajectories.jsonl"
    return None


def _extract_raw_record_tuple(
    raw_item: Any,
    fallback_reply: str,
    prompt_text: str,
) -> tuple[str, str, str, dict[str, Any]]:
    """Normalize slot-indexed raw generation metadata into ``(reasoning, content, raw_completion, meta)``."""
    if isinstance(raw_item, (tuple, list)) and len(raw_item) >= 4:
        reasoning = str(raw_item[0] or "")
        content = str(raw_item[1] or "")
        raw_txt = str(raw_item[2] or "")
        meta = dict(raw_item[3]) if isinstance(raw_item[3], dict) else {}
        if not content and fallback_reply:
            content = fallback_reply
        if not raw_txt:
            raw_txt = f"<|thought|>{reasoning}<|/thought|>\n{content}" if reasoning else content
        return reasoning, content, raw_txt, meta
    if isinstance(raw_item, (tuple, list)) and len(raw_item) == 3:
        reasoning = str(raw_item[0] or "")
        content = str(raw_item[1] or "") or fallback_reply
        meta = {"usage": raw_item[2]} if isinstance(raw_item[2], dict) else {}
        raw_txt = f"<|thought|>{reasoning}<|/thought|>\n{content}" if reasoning else content
        return reasoning, content, raw_txt, meta
    reasoning, parsed_content = parse_inkling_raw_completion(fallback_reply or "")
    content = parsed_content or (fallback_reply or "")
    return reasoning, content, (fallback_reply or ""), {"prompt": prompt_text}


def _extract_ver_telemetry(ver: dict[str, Any]) -> tuple[float | None, float | None, float, float]:
    """Extract ``(cand_ms, compile_ms, vec4_load_ratio, hbm_saved_gib)`` safely from verifier receipt."""
    cand_raw = ver.get("candidate_ms", ver.get("cand_ms", ver.get("triton_ms")))
    comp_raw = ver.get("compile_ms", ver.get("torch_compile_ms", ver.get("ref_compile_ms")))
    cand_ms = float(cand_raw) if cand_raw is not None else None
    compile_ms = float(comp_raw) if comp_raw is not None else None
    vec4 = float(ver.get("vec4_load_ratio", 0.0) or 0.0)
    if vec4 == 0.0:
        kms = ver.get("kernels_metadata") or []
        ratios = [
            float(km["vec4_load_ratio"])
            for km in kms
            if isinstance(km, dict) and km.get("vec4_load_ratio") is not None
        ]
        if ratios:
            vec4 = sum(ratios) / len(ratios)
    hbm_saved = float(ver.get("hbm_saved_gib", 0.0) or 0.0)
    return cand_ms, compile_ms, vec4, hbm_saved


def _safe_plan_to_dict(plan: Any) -> dict[str, Any]:
    if isinstance(plan, dict):
        return dict(plan)
    to_dict = getattr(plan, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    return {"plan": str(plan)}


class EvalDataCaptureStore:
    """Crash-safe append-only JSONL capture store with strict fail-closed ``eval_holdout`` tagging."""

    def __init__(
        self,
        jsonl_path: str | Path,
        *,
        dataset_split: str,
        eval_suite: str = "",
        target_arch: str = "SM90",
        model_id: str = "",
        adapter_path: str | None = None,
        run_id: str | None = None,
    ) -> None:
        self.path = Path(jsonl_path)
        self.dataset_split = _sanitize_holdout_split(dataset_split)
        self.eval_suite = str(eval_suite or "")
        self.target_arch = str(target_arch or "SM90")
        self.model_id = str(model_id or "")
        self.adapter_path = adapter_path
        self.run_id = run_id or f"eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        self.count = 0

    def _append_row(self, row: dict[str, Any]) -> dict[str, Any]:
        payload = dict(row)
        payload["dataset_split"] = _sanitize_holdout_split(payload.get("dataset_split") or self.dataset_split)
        payload["is_eval_holdout"] = True
        elig = list(payload.get("training_eligibility") or [])
        safe_elig = [tag for tag in elig if tag in ("eval_holdout_only", "quarantined_wc")]
        if "eval_holdout_only" not in safe_elig:
            safe_elig.append("eval_holdout_only")
        payload["training_eligibility"] = safe_elig
        payload.setdefault("run_id", self.run_id)
        payload.setdefault("timestamp_utc", datetime.now(UTC).isoformat())
        payload.setdefault("eval_suite", self.eval_suite)
        payload.setdefault("target_arch", self.target_arch)
        payload.setdefault("model_id", self.model_id)
        if self.adapter_path is not None:
            payload.setdefault("adapter_path", self.adapter_path)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self.count += 1
        return payload

    def record_prescriber(
        self,
        *,
        seed: int,
        mode: str,
        problem_id: str,
        turn: int,
        system_prompt: str,
        user_prompt: str,
        raw_completion: str,
        reasoning_text: str,
        content_text: str,
        parsed_plans: list[Any],
        is_valid: bool,
        expected_k: int,
        parse_error: str = "",
        forced_think_cap: bool = False,
        usage: dict[str, Any] | None = None,
        spec: dict[str, Any] | None = None,
        diag_0: str | None = None,
    ) -> dict[str, Any]:
        plans_serialized = [_safe_plan_to_dict(p) for p in parsed_plans]
        row: dict[str, Any] = {
            "record_type": "prescriber",
            "dataset_split": self.dataset_split,
            "is_eval_holdout": True,
            "training_eligibility": ["eval_holdout_only"],
            "eval_suite": self.eval_suite,
            "seed": int(seed),
            "mode": mode,
            "arm": mode,
            "problem_id": problem_id,
            "target_id": problem_id,
            "bucket": str((spec or {}).get("family") or ""),
            "role": "prescriber",
            "turn": int(turn),
            "round_idx": int(turn),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "raw_completion": raw_completion,
            "reasoning_text": reasoning_text,
            "content_text": content_text,
            "forced_think_cap": bool(forced_think_cap),
            "extracted_code": None,
            "parsed_plans": plans_serialized,
            "num_parsed_plans": len(plans_serialized),
            "is_valid": bool(is_valid),
            "parse_error": str(parse_error or ""),
            "verifier_receipt": None,
            "metrics": {
                "is_valid": bool(is_valid),
                "num_parsed_plans": len(plans_serialized),
                "expected_k": int(expected_k),
            },
        }
        if usage:
            row["usage"] = usage
        if diag_0 is not None:
            row["diag_0"] = diag_0
        return self._append_row(row)

    def record_kernel_candidate(
        self,
        *,
        record_type: str = "coder_candidate",
        role: str = "coder",
        seed: int,
        mode: str,
        problem_id: str,
        turn: int,
        candidate_idx: int,
        plan_slot: str,
        is_selected_winner: bool,
        system_prompt: str,
        user_prompt: str,
        raw_completion: str,
        reasoning_text: str,
        content_text: str,
        extracted_code: str | None,
        ver: dict[str, Any],
        rec: dict[str, Any],
        spec: dict[str, Any],
        forced_think_cap: bool = False,
        usage: dict[str, Any] | None = None,
        parent_seed_code: str | None = None,
        parent_speedup: float | None = None,
        reward_breakdown: dict[str, Any] | None = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cand_ms, compile_ms, vec4_ratio, hbm_saved = _extract_ver_telemetry(ver)
        n_spills = _extract_n_spills(ver) if ver else int(rec.get("n_spills", 0) or 0)
        diag_xml = format_zygote_repair_diag(ver, max_chars=2000) if ver else ""
        failure_boundary = str(ver.get("error_stage") or ver.get("failure_boundary") or ver.get("error_type") or "")
        passed_parity = bool(ver.get("correctness_passed", rec.get("correctness_passed", False)))
        speedup = float(rec.get("speedup_vs_compile", 0.0) or 0.0)

        annotated = annotate_optimization_record(
            AnnotatedTrajectoryRecord(
                run_id=self.run_id,
                dataset_split=self.dataset_split,
                target_id=problem_id,
                bucket=str(spec.get("family") or ""),
                arm=mode,
                model_id=self.model_id,
                adapter_path=self.adapter_path,
                seed=int(seed),
                round_idx=int(turn),
                role=role,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                raw_completion=raw_completion,
                reasoning_text=reasoning_text,
                candidate_code=extracted_code,
                parent_seed_code=parent_seed_code,
                reference_code=str(spec.get("reference_code") or ""),
                diagnostic_xml=diag_xml,
                passed_parity=passed_parity,
                speedup_vs_compile=speedup,
                hbm_saved_gib=hbm_saved,
                n_spills=n_spills,
                vec4_load_ratio=vec4_ratio,
                cand_ms=cand_ms,
                compile_ms=compile_ms,
                failure_boundary=failure_boundary,
            ),
            parent_speedup=parent_speedup,
        )
        row = annotated.to_dict()
        row.update(
            {
                "record_type": record_type,
                "dataset_split": self.dataset_split,
                "is_eval_holdout": True,
                "training_eligibility": (
                    ["quarantined_wc", "eval_holdout_only"] if annotated.wc_flagged else ["eval_holdout_only"]
                ),
                "eval_suite": self.eval_suite,
                "mode": mode,
                "problem_id": problem_id,
                "turn": int(turn),
                "candidate_idx": int(candidate_idx),
                "plan_slot": plan_slot,
                "is_selected_winner": bool(is_selected_winner),
                "content_text": content_text,
                "extracted_code": extracted_code,
                "forced_think_cap": bool(forced_think_cap),
                "verifier_receipt": ver,
                "metrics": {
                    "ast_passed": bool(rec.get("ast_passed", ver.get("ast_passed", False))),
                    "correctness_passed": passed_parity,
                    "n_spills": n_spills,
                    "fast_1_0": bool(rec.get("fast_1_0", False)),
                    "fast_1_2": bool(rec.get("fast_1_2", False)),
                    "fast_1_5": bool(rec.get("fast_1_5", False)),
                    "speedup_vs_compile": speedup,
                    "reward": float(rec.get("reward", 0.0) or 0.0),
                    "solve_rate": float(rec.get("solve_rate", 0.0) or 0.0),
                    "selection_ms": float(rec.get("selection_ms", 0.0) or 0.0),
                },
            }
        )
        if usage:
            row["usage"] = usage
        if reward_breakdown is not None:
            row["reward_breakdown"] = reward_breakdown
        if extra_fields:
            row.update(extra_fields)
        return self._append_row(row)

    def record_general_check_item(
        self,
        item: dict[str, Any],
        *,
        eval_suite: str,
        seed: int = 0,
    ) -> dict[str, Any]:
        task = str(item.get("task") or "general_check")
        pid = str(item.get("id") or f"{task}_{self.count}")
        metrics: dict[str, Any] = {"correct": item.get("correct")}
        if task == "gsm8k":
            metrics.update(
                {
                    "nll": item.get("nll"),
                    "pred_answer": item.get("pred_answer"),
                    "gold_number": item.get("gold_number"),
                }
            )
        else:
            metrics.update(
                {
                    "pred_idx": item.get("pred_idx"),
                    "gold_idx": item.get("gold_idx"),
                    "choice_norm_lls": item.get("choice_norm_lls"),
                }
            )
        row: dict[str, Any] = {
            "record_type": "general_check",
            "dataset_split": "gate4_eval_holdout",
            "is_eval_holdout": True,
            "training_eligibility": ["eval_holdout_only"],
            "eval_suite": eval_suite,
            "seed": int(seed),
            "mode": "general_check",
            "problem_id": pid,
            "target_id": pid,
            "task": task,
            "role": "general_check",
            "turn": 0,
            "round_idx": 0,
            "system_prompt": "",
            "user_prompt": str(item.get("prompt") or ""),
            "raw_completion": str(item.get("raw_completion") or ""),
            "reasoning_text": str(item.get("reasoning_text") or ""),
            "content_text": str(item.get("content_text") or ""),
            "extracted_code": None,
            "verifier_receipt": None,
            "metrics": metrics,
        }
        for key in (
            "choices",
            "choice_norm_lls",
            "pred_idx",
            "gold_idx",
            "nll",
            "pred_answer",
            "gold_number",
            "correct",
        ):
            if key in item:
                row[key] = item[key]
        return self._append_row(row)

    def record_endpoint_episode(
        self,
        *,
        seed: int,
        problem_id: str,
        sample_index: int,
        user_prompt: str,
        system_prompt: str,
        spec: dict[str, Any],
        sample_payload: dict[str, Any],
        metrics_rec: dict[str, Any],
    ) -> dict[str, Any]:
        traj = sample_payload.get("trajectory") if isinstance(sample_payload.get("trajectory"), dict) else {}
        messages = traj.get("messages") if isinstance(traj.get("messages"), list) else []
        info = traj.get("info") if isinstance(traj.get("info"), dict) else {}
        ver = info.get("submitted_verification") if isinstance(info.get("submitted_verification"), dict) else {}
        rb = info.get("reward_breakdown") if isinstance(info.get("reward_breakdown"), dict) else None

        asst_contents: list[str] = []
        asst_reasonings: list[str] = []
        extracted_code: str | None = None
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            c_txt = str(msg.get("content") or "")
            r_txt = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            if c_txt:
                asst_contents.append(c_txt)
            if r_txt:
                asst_reasonings.append(r_txt)
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if fn.get("name") == "submit_kernel":
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, dict) and raw_args.get("code"):
                        extracted_code = str(raw_args["code"])
                    elif isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                            if isinstance(parsed_args, dict) and parsed_args.get("code"):
                                extracted_code = str(parsed_args["code"])
                        except json.JSONDecodeError:
                            pass
        content_joined = "\n\n".join(asst_contents)
        reasoning_joined = "\n\n".join(asst_reasonings)
        if not extracted_code and content_joined:
            extracted_code = extract_python_source(content_joined)
        raw_completion = (
            f"<|thought|>{reasoning_joined}<|/thought|>\n{content_joined}" if reasoning_joined else content_joined
        )
        return self.record_kernel_candidate(
            record_type="endpoint_episode",
            role="endpoint",
            seed=seed,
            mode="endpoint",
            problem_id=problem_id,
            turn=0,
            candidate_idx=sample_index,
            plan_slot=f"sample_{sample_index}",
            is_selected_winner=bool(sample_index == 0),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            raw_completion=raw_completion,
            reasoning_text=reasoning_joined,
            content_text=content_joined,
            extracted_code=extracted_code,
            ver=ver,
            rec=metrics_rec,
            spec=spec,
            reward_breakdown=rb,
            extra_fields={
                "sample_index": int(sample_index),
                "messages": messages,
                "trajectory": traj or None,
                "generation_error": sample_payload.get("generation_error"),
                "error": sample_payload.get("error"),
                "stats": sample_payload.get("stats"),
            },
        )


def evaluate_predictions_offline(
    env: KernelForgeEnvironment,
    dataset_rows: list[dict[str, Any]],
    predictions_by_id: dict[str, str],
    *,
    capture_store: EvalDataCaptureStore | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score precomputed Triton kernel submissions deterministically through ``KernelForgeEnvironment``."""
    t_start = time.perf_counter()
    zygote_eval_s = 0.0
    records: list[dict[str, Any]] = []
    sys_prompt = getattr(env, "system_prompt", None) or KERNELFORGE_SYSTEM_PROMPT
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
            rec = {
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
            records.append(rec)
            _emit_eval_heartbeat(
                f"stage=offline episode={idx + 1}/{len(dataset_rows)} pid={pid} "
                f"passed={rec['correctness_passed']} speedup={rec['speedup_vs_compile']:.3f}x "
                f"elapsed_s={time.perf_counter() - t_start:.2f}s"
            )
            if capture_store is not None:
                prompt_str = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)
                extracted = extract_python_source(code) or (code if code.strip() else None)
                capture_store.record_kernel_candidate(
                    record_type="offline_candidate",
                    role="offline",
                    seed=int(raw_spec_i.get("seed", idx)),
                    mode="offline",
                    problem_id=pid,
                    turn=0,
                    candidate_idx=0,
                    plan_slot="offline_prediction",
                    is_selected_winner=True,
                    system_prompt=sys_prompt,
                    user_prompt=prompt_str,
                    raw_completion=code,
                    reasoning_text="",
                    content_text=code,
                    extracted_code=extracted,
                    ver=ver,
                    rec=rec,
                    spec=raw_spec_i,
                    reward_breakdown=rb,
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


def _summarize_worker_record(
    pid: str, env: KernelForgeEnvironment, spec: dict[str, Any], code: str, elapsed_ms: float
) -> dict[str, Any]:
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
        "metrics": {
            k: best[k]
            for k in ("ast_passed", "correctness_passed", "fast_1_0", "fast_1_2", "fast_1_5", "speedup_vs_compile")
        },
    }


def _resolve_guards_target_arch(requested: str | None, fallback_arch: str) -> str:
    """Resolve effective target architecture for standalone Triton/shmem guards (auto-detects SM120 on Blackwell)."""
    if requested and str(requested).strip().lower() != "auto":
        return str(requested).strip().upper()
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            if int(props.major) == 12:
                return "SM120"
            if int(props.major) == 10:
                return "SM100"
            if (int(props.major), int(props.minor)) == (9, 0):
                return "SM90"
            if (int(props.major), int(props.minor)) == (8, 9):
                return "SM89"
    except Exception:
        pass
    return str(fallback_arch or "SM90").strip().upper()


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
    capture_store: EvalDataCaptureStore | None = None,
    system_prompt: str | None = None,
    ast_stub_retry: bool = False,
    standalone_triton_guards: bool = False,
    guards_target_arch: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Zero-confound Prescriber-Coder evaluation: ``oneshot`` (0 retries) vs ``swarm`` (k plans + NULL_PLAN + optional Turn-1)."""
    if mode not in ("oneshot", "swarm", "single_agent"):
        raise ValueError(f"Expected mode in ('oneshot', 'swarm', 'single_agent'), got {mode!r}")

    t_eval_start = time.perf_counter()
    prescriber_gen_s = 0.0
    coder_gen_s = 0.0
    zygote_eval_s = 0.0
    eff_system_prompt = (
        system_prompt
        if system_prompt is not None
        else str(
            getattr(generate_fn, "system_prompt", None)
            or getattr(env, "system_prompt", None)
            or KERNELFORGE_SYSTEM_PROMPT
        )
    )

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

    def _batched_gen_with_raw(
        prompts: list[str],
        *,
        stage: str = "gen",
    ) -> tuple[list[str], list[tuple[str, str, str, dict[str, Any]]]]:
        if not prompts:
            return [], []
        outs_all: list[str] = []
        raw_all: list[tuple[str, str, str, dict[str, Any]]] = []
        step = len(prompts) if batch_sz >= len(prompts) else batch_sz
        total_prompts = len(prompts)
        for s in range(0, total_prompts, step):
            t_batch = time.perf_counter()
            sub_prompts = prompts[s : s + step]
            sub_outs = list(generate_fn(sub_prompts))
            last_recs = getattr(generate_fn, "last_batch_raw_records", None)
            raw_hist = getattr(generate_fn, "raw_history", None)
            use_slot_recs = isinstance(last_recs, (list, tuple)) and len(last_recs) == len(sub_outs)
            for j, (p_txt, out_txt) in enumerate(zip(sub_prompts, sub_outs, strict=True)):
                raw_item: Any = None
                if use_slot_recs:
                    raw_item = last_recs[j]
                elif isinstance(raw_hist, dict):
                    raw_item = raw_hist.get((p_txt, out_txt))
                raw_all.append(_extract_raw_record_tuple(raw_item, out_txt, p_txt))
            outs_all.extend(sub_outs)
            done_prompts = min(total_prompts, s + len(sub_prompts))
            _emit_eval_heartbeat(
                f"mode={mode} seed={seed} stage={stage} batch={done_prompts}/{total_prompts} "
                f"batch_s={time.perf_counter() - t_batch:.2f}s elapsed_s={time.perf_counter() - t_eval_start:.2f}s"
            )
        return outs_all, raw_all

    # Phase 1: Batch Prescriber calls (skipped in single_agent / num_plans=0).
    plans_by_idx: dict[int, list[StrategistPlan]] = {}
    prescriber_parsed = 0
    prescriber_valid = 0
    if not direct_single_agent:
        pr_prompts = [format_prescriber_turn0_prompt(prefix, num_plans=k_port) for _, _, _, _, prefix in prepared]
        t_pg = time.perf_counter()
        pr_replies, pr_raw_recs = _batched_gen_with_raw(pr_prompts, stage="prescriber_t0")
        prescriber_gen_s += time.perf_counter() - t_pg
        for (idx, _, pid, parsed_spec, _), pr_prompt, pr_reply, pr_raw in zip(
            prepared, pr_prompts, pr_replies, pr_raw_recs, strict=True
        ):
            raw_json = extract_json_payload(pr_reply)
            plans, is_valid, parse_err = parse_strategist_portfolio_lenient(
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
            if capture_store is not None:
                p_reasoning, p_content, p_raw_txt, p_meta = pr_raw
                capture_store.record_prescriber(
                    seed=seed,
                    mode=mode,
                    problem_id=pid,
                    turn=0,
                    system_prompt=eff_system_prompt,
                    user_prompt=pr_prompt,
                    raw_completion=p_raw_txt,
                    reasoning_text=p_reasoning,
                    content_text=p_content,
                    parsed_plans=plans,
                    is_valid=is_valid,
                    expected_k=k_port,
                    parse_error=str(parse_err or ""),
                    forced_think_cap=bool(p_meta.get("forced_think_cap", False)),
                    usage=p_meta.get("usage") if isinstance(p_meta.get("usage"), dict) else None,
                    spec=parsed_spec,
                )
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
    coder_slot_labels: list[str] = []
    prompt_slices: dict[int, tuple[int, int, str]] = {}
    for idx, _, _, _, prefix in prepared:
        if direct_single_agent:
            p0 = format_coder_turn0_prompt(prefix, None)
            prompt_slices[idx] = (len(coder_prompts), len(coder_prompts) + 1, "single_agent")
            coder_prompts.append(p0)
            coder_slot_labels.append("single_agent")
            continue
        plans = plans_by_idx.get(idx, [])
        if mode == "oneshot" and not plans:
            prompt_slices[idx] = (0, 0, mode)
            continue
        c_list = [format_coder_turn0_prompt(prefix, plan) for plan in plans]
        s_list = [f"plan_{p_i}" for p_i in range(len(plans))]
        if mode == "swarm":
            c_list.append(format_coder_turn0_prompt(prefix, None))  # +1 NULL_PLAN slot
            s_list.append("null_plan")
        start_c = len(coder_prompts)
        coder_prompts.extend(c_list)
        coder_slot_labels.extend(s_list)
        prompt_slices[idx] = (start_c, len(coder_prompts), mode)

    t_cg = time.perf_counter()
    coder_replies, coder_raw_recs = _batched_gen_with_raw(coder_prompts, stage="coder_t0")
    coder_gen_s += time.perf_counter() - t_cg

    ast_stub_retry_stats: dict[str, Any] | None = None
    if ast_stub_retry and coder_replies:
        retry_raw_holder: list[list[tuple[str, str, str, dict[str, Any]]]] = []

        def _retry_regen(sub_prompts: list[str]) -> list[str]:
            set_seed_fn = getattr(generate_fn, "set_seed", None)
            if callable(set_seed_fn):
                set_seed_fn(int(seed) + 1009)
            try:
                t_r = time.perf_counter()
                r_outs, r_raws = _batched_gen_with_raw(sub_prompts, stage="coder_t0_retry")
                nonlocal coder_gen_s
                coder_gen_s += time.perf_counter() - t_r
                retry_raw_holder.append(r_raws)
                return r_outs
            finally:
                if callable(set_seed_fn):
                    set_seed_fn(int(seed))

        orig_replies = list(coder_replies)
        coder_replies, ast_stub_retry_stats = run_single_ast_stub_retry(
            coder_prompts,
            coder_replies,
            extract_code_fn=lambda txt: extract_python_source(txt) or txt,
            regenerate_fn=_retry_regen,
            max_retries=1,
        )
        if retry_raw_holder:
            flagged_indices = ast_stub_retry_stats.get("flagged_indices") or []
            for pos_r, idx_r in enumerate(flagged_indices):
                if pos_r < len(retry_raw_holder[0]) and coder_replies[idx_r] != orig_replies[idx_r]:
                    coder_raw_recs[idx_r] = retry_raw_holder[0][pos_r]
        logger.info("AST-stub single-retry summary (seed=%d): %s", seed, json.dumps(ast_stub_retry_stats))

    eff_guards_arch = _resolve_guards_target_arch(guards_target_arch, env.target_arch)
    guard_repairs_applied = 0
    guard_repair_tags_total: list[str] = []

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
            fail_ver = {"ast_passed": False, "correctness_passed": False, "error": "prescriber_parse_failed"}
            records.append(fail_rec)
            _emit_eval_heartbeat(
                f"mode={mode} seed={seed} stage=verify_t0 episode={pos + 1}/{len(prepared)} pid={pid} "
                f"passed=False speedup=0.000x elapsed_s={time.perf_counter() - t_eval_start:.2f}s"
            )
            if capture_store is not None:
                capture_store.record_kernel_candidate(
                    record_type="coder_candidate",
                    role="coder",
                    seed=seed,
                    mode=tag_mode,
                    problem_id=pid,
                    turn=0,
                    candidate_idx=0,
                    plan_slot="prescriber_parse_failed",
                    is_selected_winner=False,
                    system_prompt=eff_system_prompt,
                    user_prompt="",
                    raw_completion="",
                    reasoning_text="",
                    content_text="",
                    extracted_code=None,
                    ver=fail_ver,
                    rec=fail_rec,
                    spec=parsed_spec,
                )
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
                    "best_ver": fail_ver,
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
        c_raw_i = coder_raw_recs[lo:hi]
        c_slots_i = coder_slot_labels[lo:hi]
        t0 = time.perf_counter_ns()
        t_zev = time.perf_counter()
        evals: list[tuple[dict[str, Any], dict[str, Any], str, list[str]]] = []
        if len(c_replies_i) == 1:
            code = extract_python_source(c_replies_i[0]) or c_replies_i[0]
            rep_tags: list[str] = []
            if standalone_triton_guards and code:
                code, rep_tags = repair_standalone_triton3_and_shmem(code, target_arch=eff_guards_arch)
                if rep_tags:
                    guard_repairs_applied += 1
                    guard_repair_tags_total.extend(rep_tags)
            best, best_ver = _evaluate_worker_candidate(
                pid, env, parsed_spec, code, (time.perf_counter_ns() - t0) / 1e6
            )
            best_idx = 0
            best_code = code
            evals.append((best, best_ver, code, rep_tags))
        else:
            for rep in c_replies_i:
                code_i = extract_python_source(rep) or rep
                rep_tags_i: list[str] = []
                if standalone_triton_guards and code_i:
                    code_i, rep_tags_i = repair_standalone_triton3_and_shmem(code_i, target_arch=eff_guards_arch)
                    if rep_tags_i:
                        guard_repairs_applied += 1
                        guard_repair_tags_total.extend(rep_tags_i)
                rec_i, ver_i = _evaluate_worker_candidate(
                    pid, env, parsed_spec, code_i, (time.perf_counter_ns() - t0) / 1e6
                )
                evals.append((rec_i, ver_i, code_i, rep_tags_i))
            candidates = [ev[0] for ev in evals]
            best = _best_candidate_record(candidates)
            best_idx = candidates.index(best)
            best_ver = evals[best_idx][1]
            best_code = evals[best_idx][2]
            best["selection_ms"] = round((time.perf_counter_ns() - t0) / 1e6, 3)
        zygote_eval_s += time.perf_counter() - t_zev
        best["eval_mode"] = tag_mode
        records.append(best)
        _emit_eval_heartbeat(
            f"mode={mode} seed={seed} stage=verify_t0 episode={pos + 1}/{len(prepared)} pid={pid} "
            f"passed={bool(best.get('correctness_passed', False))} "
            f"speedup={float(best.get('speedup_vs_compile', 0.0)):.3f}x "
            f"elapsed_s={time.perf_counter() - t_eval_start:.2f}s"
        )
        if capture_store is not None:
            for c_i, ((rec_i, ver_i, code_i, rep_tags_i), c_p, c_raw, c_slot) in enumerate(
                zip(evals, c_prompts_i, c_raw_i, c_slots_i, strict=True)
            ):
                c_reasoning, c_content, c_raw_txt, c_meta = c_raw
                capture_store.record_kernel_candidate(
                    record_type="coder_candidate",
                    role="coder",
                    seed=seed,
                    mode=tag_mode,
                    problem_id=pid,
                    turn=0,
                    candidate_idx=c_i,
                    plan_slot=c_slot,
                    is_selected_winner=(c_i == best_idx),
                    system_prompt=eff_system_prompt,
                    user_prompt=c_p,
                    raw_completion=c_raw_txt,
                    reasoning_text=c_reasoning,
                    content_text=c_content,
                    extracted_code=code_i if code_i.strip() else None,
                    ver=ver_i,
                    rec=rec_i,
                    spec=parsed_spec,
                    forced_think_cap=bool(c_meta.get("forced_think_cap", False)),
                    usage=c_meta.get("usage") if isinstance(c_meta.get("usage"), dict) else None,
                    extra_fields={"standalone_guard_repairs": rep_tags_i} if rep_tags_i else None,
                )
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
                t1_pr_replies, t1_pr_raw_recs = _batched_gen_with_raw(t1_pr_prompts, stage="prescriber_t1")
                prescriber_gen_s += time.perf_counter() - t_pg1
                for k_i, (st, t1_pr_p, rep, pr1_raw, d0) in enumerate(
                    zip(repair_states, t1_pr_prompts, t1_pr_replies, t1_pr_raw_recs, diags, strict=True)
                ):
                    plan_1, is_valid_1, parse_err_1 = parse_strategist_plan_lenient(
                        extract_json_payload(rep),
                        default_problem_id=st["pid"],
                        default_target_hardware=env.target_arch,
                    )
                    t1_plans[k_i] = plan_1
                    if capture_store is not None:
                        p1_reasoning, p1_content, p1_raw_txt, p1_meta = pr1_raw
                        capture_store.record_prescriber(
                            seed=seed,
                            mode=mode,
                            problem_id=st["pid"],
                            turn=1,
                            system_prompt=eff_system_prompt,
                            user_prompt=t1_pr_p,
                            raw_completion=p1_raw_txt,
                            reasoning_text=p1_reasoning,
                            content_text=p1_content,
                            parsed_plans=[plan_1] if plan_1 is not None else [],
                            is_valid=is_valid_1,
                            expected_k=1,
                            parse_error=str(parse_err_1 or ""),
                            forced_think_cap=bool(p1_meta.get("forced_think_cap", False)),
                            usage=p1_meta.get("usage") if isinstance(p1_meta.get("usage"), dict) else None,
                            spec=st["parsed_spec"],
                            diag_0=d0,
                        )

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
            t1_c_replies, t1_c_raw_recs = _batched_gen_with_raw(t1_c_prompts, stage="coder_t1")
            coder_gen_s += time.perf_counter() - t_cg1

            for r_pos, (st, c_p1, c_r1, c_raw1) in enumerate(
                zip(repair_states, t1_c_prompts, t1_c_replies, t1_c_raw_recs, strict=True),
                start=1,
            ):
                t1_ns = time.perf_counter_ns()
                t_zev1 = time.perf_counter()
                code_1 = extract_python_source(c_r1) or c_r1
                rep_tags_1: list[str] = []
                if standalone_triton_guards and code_1:
                    code_1, rep_tags_1 = repair_standalone_triton3_and_shmem(code_1, target_arch=eff_guards_arch)
                    if rep_tags_1:
                        guard_repairs_applied += 1
                        guard_repair_tags_total.extend(rep_tags_1)
                cand_1, ver_1 = _evaluate_worker_candidate(
                    st["pid"], env, st["parsed_spec"], code_1, (time.perf_counter_ns() - t1_ns) / 1e6
                )
                zygote_eval_s += time.perf_counter() - t_zev1
                cand_1["eval_mode"] = st["tag_mode"]
                parent_code = st["best_code"]
                parent_speedup = float(st["best"].get("speedup_vs_compile", 0.0))
                winner = _best_candidate_record([st["best"], cand_1])
                did_improve = winner is cand_1
                if capture_store is not None:
                    c1_reasoning, c1_content, c1_raw_txt, c1_meta = c_raw1
                    capture_store.record_kernel_candidate(
                        record_type="coder_candidate",
                        role="coder",
                        seed=seed,
                        mode=st["tag_mode"],
                        problem_id=st["pid"],
                        turn=1,
                        candidate_idx=0,
                        plan_slot="turn1_refine",
                        is_selected_winner=did_improve,
                        system_prompt=eff_system_prompt,
                        user_prompt=c_p1,
                        raw_completion=c1_raw_txt,
                        reasoning_text=c1_reasoning,
                        content_text=c1_content,
                        extracted_code=code_1 if code_1.strip() else None,
                        ver=ver_1,
                        rec=cand_1,
                        spec=st["parsed_spec"],
                        forced_think_cap=bool(c1_meta.get("forced_think_cap", False)),
                        usage=c1_meta.get("usage") if isinstance(c1_meta.get("usage"), dict) else None,
                        parent_seed_code=parent_code or None,
                        parent_speedup=parent_speedup if parent_speedup > 0.0 else None,
                    )
                if did_improve:
                    turn1_improved += 1
                    cand_1["refined_turn1"] = True
                    records[st["pos"]] = cand_1
                    st["best"] = cand_1
                    st["best_ver"] = ver_1
                    st["best_code"] = code_1
                    st["best_prompt"] = c_p1
                    st["best_reply"] = c_r1
                _emit_eval_heartbeat(
                    f"mode={mode} seed={seed} stage=verify_t1 episode={r_pos}/{len(repair_states)} pid={st['pid']} "
                    f"improved={did_improve} elapsed_s={time.perf_counter() - t_eval_start:.2f}s"
                )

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
    if ast_stub_retry_stats is not None:
        summary_out["ast_stub_retry_stats"] = ast_stub_retry_stats
    if standalone_triton_guards:
        summary_out["standalone_triton_guards_stats"] = {
            "target_arch": eff_guards_arch,
            "candidates_repaired": guard_repairs_applied,
            "total_repairs": len(guard_repair_tags_total),
        }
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
    async def _run_all(prompts: list[str]) -> tuple[list[str], list[tuple[str, str, str, dict[str, Any]]]]:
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
        outs: list[str] = []
        raw_recs: list[tuple[str, str, str, dict[str, Any]]] = []
        for p, r in zip(prompts, resps, strict=True):
            msg = r.choices[0].message
            content = str(getattr(msg, "content", None) or "")
            reasoning = str(getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "")
            usage_obj = getattr(r, "usage", None)
            usage_dict: dict[str, Any] = {}
            if usage_obj is not None:
                if hasattr(usage_obj, "model_dump"):
                    usage_dict = usage_obj.model_dump()
                elif isinstance(usage_obj, dict):
                    usage_dict = dict(usage_obj)
                else:
                    usage_dict = {
                        k: getattr(usage_obj, k)
                        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                        if getattr(usage_obj, k, None) is not None
                    }
            raw_txt = f"<|thought|>{reasoning}<|/thought|>\n{content}" if reasoning else content
            outs.append(content)
            raw_recs.append((reasoning, content, raw_txt, {"usage": usage_dict, "prompt": p}))
        return outs, raw_recs

    def _gen(prompts: list[str]) -> list[str]:
        outs, raw_recs = asyncio.run(_run_all(prompts))
        _gen.last_batch_raw_records = raw_recs  # type: ignore[attr-defined]
        return outs

    _gen.last_batch_raw_records = []  # type: ignore[attr-defined]
    return _gen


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
    p.add_argument(
        "--model",
        default=None,
        help="Served model name (required unless --predictions_jsonl or --local_hf_model is set).",
    )
    p.add_argument("--local_hf_model", default=None, help="Run inference directly on a local/HF model in-process.")
    p.add_argument("--model_revision", default=None, help="Optional Hub revision commit when using --local_hf_model.")
    p.add_argument(
        "--adapter_path", default=None, help="Optional PEFT LoRA adapter directory on top of --local_hf_model."
    )
    p.add_argument(
        "--expert_lora_path",
        "--expert-lora-path",
        dest="expert_lora_path",
        default=None,
        help=(
            "Optional sparse MoE Expert LoRA checkpoint dir/safetensors (48-expert Iter 2c, 72-expert Wave 5.1, "
            "or 96-expert Wave 5.2-MiMiMo; or comma-separated stack) to fold via BF16 RTN on top of --local_hf_model."
        ),
    )
    p.add_argument(
        "--mimimo-control-plane-path",
        "--mimimo_control_plane_path",
        dest="mimimo_control_plane_path",
        default=None,
        help=(
            "Opt-in Wave 5.2-MiMiMo pass-untied control plane checkpoint (.safetensors or directory) "
            "attaching pass-specific specialist router deltas and Pass-2 message-gate LoRA (default: None = disabled)."
        ),
    )
    p.add_argument(
        "--no_merge_adapter",
        action="store_true",
        help="Keep PEFT LoRA adapter wrappers unmerged instead of calling merge_and_unload() for read-only eval.",
    )
    p.add_argument(
        "--merge_mode",
        "--merge-mode",
        dest="merge_mode",
        default="rtn",
        choices=["rtn", "sr", "m8_fast", "m8_fast_rtn"],
        help="PEFT adapter merge precision mode: standard BF16 RTN (default), Fair Cast SR (sr), or M8-Fast (m8_fast / m8_fast_rtn).",
    )
    p.add_argument(
        "--sr_seed",
        "--sr-seed",
        dest="sr_seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for Fair Cast Stochastic Rounding when --merge_mode is sr or m8_fast (default: 42).",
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
    p.add_argument(
        "--theseus-draft-path",
        "--theseus_draft_path",
        dest="theseus_draft_path",
        default=None,
        help=(
            "Opt-in Theseus 2.0 1-pass (+ Quiet-9 SWA) draft checkpoint (.safetensors or directory) "
            "for mathematically lossless self-speculative decoding (default: None = disabled)."
        ),
    )
    p.add_argument(
        "--theseus-draft-k",
        "--theseus_draft_k",
        dest="theseus_draft_k",
        type=int,
        default=None,
        help=(
            "Speculative draft lookahead k/gamma when --theseus-draft-path is set "
            "(default: None = adapter default of 5)."
        ),
    )
    p.add_argument("--prescriber_effort", default=None, help="Override reasoning_effort for [ROLE: PRESCRIBER].")
    p.add_argument("--coder_effort", default=None, help="Override reasoning_effort for [ROLE: CODER].")
    p.add_argument("--prescriber_max_tokens", type=int, default=None, help="Max new tokens for [ROLE: PRESCRIBER].")
    p.add_argument("--coder_max_tokens", type=int, default=None, help="Max new tokens for [ROLE: CODER].")
    p.add_argument(
        "--compile_decode",
        "--compile-decode-mode",
        dest="compile_decode",
        default=None,
        help="Optional transformers CompileConfig mode for StaticCache decode (e.g. default, reduce-overhead).",
    )
    p.add_argument(
        "--unclosed-fence-eos-mask",
        "--unclosed_fence_eos_mask",
        dest="unclosed_fence_eos_mask",
        action="store_true",
        default=False,
        help="Opt-in zero-FLOPs logit mask suppressing EOS / <|end_message|> inside an unclosed ``` code fence (KernelForge Coder only).",
    )
    p.add_argument(
        "--ast-stub-retry",
        "--ast_stub_retry",
        dest="ast_stub_retry",
        action="store_true",
        default=False,
        help="Opt-in <2 ms AST stub / missing-Triton-launch single-retry before GPU verification.",
    )
    p.add_argument(
        "--standalone-triton-guards",
        "--standalone_triton_guards",
        dest="standalone_triton_guards",
        action="store_true",
        default=False,
        help="Opt-in deterministic Triton 3.x API/SSA and SM120 shared-memory pre-gate auto-repair.",
    )
    p.add_argument(
        "--guards_target_arch",
        "--guards-target-arch",
        dest="guards_target_arch",
        default="auto",
        help="Target arch for --standalone-triton-guards ('auto' detects live SM120/SM100/SM90/SM89 GPU, default: auto).",
    )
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
    p.add_argument(
        "--general_check_jsonl", default=None, help="Optional Gate #4 general check JSONL to score alongside."
    )
    p.add_argument(
        "--baseline_cache_path",
        "--baseline-cache-path",
        dest="baseline_cache_path",
        default=None,
        help=(
            "Persistent Zygote baseline cache JSON path (auto-defaults to $HALO_BASELINE_CACHE_PATH or "
            "<shared_volume>/baseline_caches/$HALO_GPU_SKU/zygote_baseline_cache.json when mounted)."
        ),
    )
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
    p.add_argument(
        "--solve_speedup_threshold",
        type=float,
        default=1.0,
        help="Minimum speedup vs torch.compile required to count as solved.",
    )
    p.add_argument(
        "--l2_flush_mb",
        type=int,
        default=160,
        help="Cold L2 cache flush buffer size in MiB (must exceed L2 capacity).",
    )
    p.add_argument(
        "--max_turns", type=int, default=None, help="Maximum tool interaction turns per episode in endpoint mode."
    )
    p.add_argument("--num_examples", type=int, default=60, help="Maximum number of dataset problems to evaluate.")
    p.add_argument("--num_samples", type=int, default=1, help="Rollout samples per problem in endpoint mode.")
    p.add_argument(
        "--seeds", type=int, nargs="+", default=[42, 43, 44], help="Evaluation seeds reported in endpoint mode."
    )
    p.add_argument("--temperature", type=float, default=None, help="Sampling temperature override.")
    p.add_argument("--top_p", type=float, default=None, help="Nucleus top-p sampling override.")
    p.add_argument("--max_tokens", type=int, default=None, help="Maximum generated tokens override per completion.")
    p.add_argument("--request_timeout", type=float, default=None, help="Per-request HTTP timeout in seconds.")
    p.add_argument("--max_workers", type=int, default=16, help="Maximum concurrent evaluation workers.")
    p.add_argument("--output_path", default=None, help="Optional JSON file for evaluation summary and records.")
    p.add_argument(
        "--captured_data_jsonl",
        default=None,
        help="Optional crash-safe JSONL capturing 100%% of eval generations & receipts (auto-derived from --output_path by default).",
    )
    p.add_argument(
        "--no-capture_eval_data",
        action="store_true",
        default=False,
        help="Explicit opt-out to disable automatic 100%% eval generation capture JSONL.",
    )
    trajectories = p.add_mutually_exclusive_group()
    trajectories.add_argument(
        "--save_trajectories", default=None, help="Output JSONL file path for collected trajectories."
    )
    trajectories.add_argument(
        "--trajectory_dir", default=None, help="Directory to write per-episode trajectory JSON files."
    )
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


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    t_main_start = time.perf_counter()
    if not args.predictions_jsonl and args.mode != "offline" and not args.model and not args.local_hf_model:
        raise SystemExit(
            "--model or --local_hf_model is required when running live rollouts (without --predictions_jsonl)."
        )
    arch = resolve_hardware_spec(args.target_arch).arch_key
    dataset_rows = _load_jsonl(Path(args.dataset), limit=args.num_examples)
    eff_baseline_cache = getattr(args, "baseline_cache_path", None) or env_str("HALO_BASELINE_CACHE_PATH")
    if not eff_baseline_cache:
        _sku = env_str("HALO_GPU_SKU", "").strip()
        _shared_bc_root = Path("/mnt/shared/baseline_caches")
        if _sku and _shared_bc_root.is_dir():
            _sku_dir = _shared_bc_root / _sku
            _sku_dir.mkdir(parents=True, exist_ok=True)
            eff_baseline_cache = str(_sku_dir / "zygote_baseline_cache.json")
    env = KernelForgeEnvironment(
        target_arch=arch,
        solve_speedup_threshold=args.solve_speedup_threshold,
        l2_flush_mb=args.l2_flush_mb,
        allow_tf32=bool(args.allow_tf32),
        allow_hybrid_cublas_triton=bool(args.allow_hybrid_cublas_triton),
        baseline_cache_path=eff_baseline_cache,
        **(({"max_turns": args.max_turns}) if args.max_turns is not None else {}),
    )
    loop_cd_alpha = float(getattr(args, "loop_cd_alpha", 0.0))
    captured_path = resolve_captured_data_path(args)
    capture_store = (
        EvalDataCaptureStore(
            captured_path,
            dataset_split=infer_eval_dataset_split(args.dataset),
            eval_suite=str(args.dataset),
            target_arch=arch,
            model_id=str(
                args.local_hf_model
                or args.model
                or ("offline" if (args.predictions_jsonl or args.mode == "offline") else "")
            ),
            adapter_path=getattr(args, "adapter_path", None),
        )
        if captured_path is not None
        else None
    )
    hf_model_obj = None
    hf_tokenizer = None
    model_load_s = 0.0
    active_fused_profile = fused_profile_status()
    logger.info(
        "[KernelForge Eval] Active promoted fused kernels (%d/%d, fast_decode=%s): %s",
        sum(active_fused_profile.values()),
        len(active_fused_profile),
        args.fast_decode,
        json.dumps(active_fused_profile),
    )
    try:
        if args.predictions_jsonl or args.mode == "offline":
            preds = {
                str(r["id"]): str(r.get("code") or r.get("completion") or "")
                for r in _load_jsonl(Path(args.predictions_jsonl))
            }
            if _callable_accepts_kwarg(evaluate_predictions_offline, "capture_store"):
                summary, records = evaluate_predictions_offline(env, dataset_rows, preds, capture_store=capture_store)
            else:
                summary, records = evaluate_predictions_offline(env, dataset_rows, preds)
            payload: dict[str, Any] = {
                "target_arch": arch,
                "mode": "offline_predictions",
                "fast_decode": args.fast_decode,
                "fused_profile_status": active_fused_profile,
                "allow_tf32": bool(args.allow_tf32),
                "allow_hybrid_cublas_triton": bool(args.allow_hybrid_cublas_triton),
                "loop_cd_alpha": loop_cd_alpha,
                "captured_data_jsonl": str(capture_store.path) if capture_store is not None else None,
                "captured_records_count": capture_store.count if capture_store is not None else 0,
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
                load_hf_kwargs: dict[str, Any] = {
                    "revision": args.model_revision,
                    "adapter_path": args.adapter_path,
                    "merge_adapter": not args.no_merge_adapter,
                    "merge_mode": str(getattr(args, "merge_mode", "rtn")),
                    "sr_seed": int(getattr(args, "sr_seed", 42)),
                    "fast_decode": args.fast_decode,
                    "loop_cd_alpha": args.loop_cd_alpha,
                }
                if getattr(args, "expert_lora_path", None) is not None and _callable_accepts_kwarg(
                    load_local_hf_model_and_tokenizer, "expert_lora_path"
                ):
                    load_hf_kwargs["expert_lora_path"] = args.expert_lora_path
                if getattr(args, "mimimo_control_plane_path", None) is not None and _callable_accepts_kwarg(
                    load_local_hf_model_and_tokenizer, "mimimo_control_plane_path"
                ):
                    load_hf_kwargs["mimimo_control_plane_path"] = args.mimimo_control_plane_path
                if getattr(args, "theseus_draft_path", None) is not None and _callable_accepts_kwarg(
                    load_local_hf_model_and_tokenizer, "theseus_draft_path"
                ):
                    load_hf_kwargs["theseus_draft_path"] = args.theseus_draft_path
                    if getattr(args, "theseus_draft_k", None) is not None and _callable_accepts_kwarg(
                        load_local_hf_model_and_tokenizer, "theseus_draft_k"
                    ):
                        load_hf_kwargs["theseus_draft_k"] = args.theseus_draft_k
                hf_model_obj, hf_tokenizer = load_local_hf_model_and_tokenizer(
                    args.local_hf_model,
                    **load_hf_kwargs,
                )
                model_load_s = time.perf_counter() - t_ml
                logger.info("Loaded local HF model %s in %.2fs", args.local_hf_model, model_load_s)
                compile_bucket_sizes = _parse_int_csv(args.compile_buckets)
                compile_prompt_bucket_sizes = _parse_int_csv(args.compile_prompt_buckets)
                local_gen_extra: dict[str, Any] = {}
                if getattr(args, "theseus_draft_path", None) is not None and _callable_accepts_kwarg(
                    LocalInklingGenerator, "theseus_draft_path"
                ):
                    local_gen_extra["theseus_draft_path"] = args.theseus_draft_path
                    if getattr(args, "theseus_draft_k", None) is not None and _callable_accepts_kwarg(
                        LocalInklingGenerator, "theseus_draft_k"
                    ):
                        local_gen_extra["theseus_draft_k"] = args.theseus_draft_k
                if getattr(args, "mimimo_control_plane_path", None) is not None and _callable_accepts_kwarg(
                    LocalInklingGenerator, "mimimo_control_plane_path"
                ):
                    local_gen_extra["mimimo_control_plane_path"] = args.mimimo_control_plane_path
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
                    mask_eos_in_unclosed_fence=bool(getattr(args, "unclosed_fence_eos_mask", False)),
                    **local_gen_extra,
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
            pc_traj_path = _resolve_prescriber_coder_trajectory_path(args)
            all_trajectories: list[dict[str, Any]] = []
            tot_presc_gen_s = 0.0
            tot_coder_gen_s = 0.0
            tot_zygote_eval_s = 0.0
            payload: dict[str, Any] = {
                "target_arch": arch,
                "mode": args.mode,
                "fast_decode": args.fast_decode,
                "fused_profile_status": active_fused_profile,
                "allow_tf32": bool(args.allow_tf32),
                "allow_hybrid_cublas_triton": bool(args.allow_hybrid_cublas_triton),
                "loop_cd_alpha": loop_cd_alpha,
                "merge_mode": str(getattr(args, "merge_mode", "rtn")),
                "sr_seed": int(getattr(args, "sr_seed", 42)),
                **(
                    {"expert_lora_path": args.expert_lora_path}
                    if getattr(args, "expert_lora_path", None) is not None
                    else {}
                ),
                **(
                    {"mimimo_control_plane_path": args.mimimo_control_plane_path}
                    if getattr(args, "mimimo_control_plane_path", None) is not None
                    else {}
                ),
                **(
                    {
                        "theseus_draft_path": args.theseus_draft_path,
                        "theseus_draft_k": getattr(args, "theseus_draft_k", None),
                    }
                    if getattr(args, "theseus_draft_path", None) is not None
                    else {}
                ),
                "unclosed_fence_eos_mask": bool(getattr(args, "unclosed_fence_eos_mask", False)),
                "ast_stub_retry": bool(getattr(args, "ast_stub_retry", False)),
                "standalone_triton_guards": bool(getattr(args, "standalone_triton_guards", False)),
                "guards_target_arch": _resolve_guards_target_arch(getattr(args, "guards_target_arch", "auto"), arch),
                "num_plans": args.portfolio_size,
                "swarm_refine_turn1": bool(args.swarm_refine_turn1),
                "swarm_speed_threshold": float(args.swarm_speed_threshold),
                "seeds": [int(s) for s in args.seeds],
                "captured_data_jsonl": str(capture_store.path) if capture_store is not None else None,
                "captured_records_count": capture_store.count if capture_store is not None else 0,
                "generation_params": {
                    "prescriber": {
                        **PRESCRIBER_GENERATION_PARAMS,
                        "effort_used": args.prescriber_effort or PRESCRIBER_GENERATION_PARAMS["reasoning_effort"],
                        "max_tokens_used": args.prescriber_max_tokens
                        or args.max_tokens
                        or PRESCRIBER_GENERATION_PARAMS["max_new_tokens"],
                    },
                    "coder": {
                        **CODER_GENERATION_PARAMS,
                        "effort_used": args.coder_effort or CODER_GENERATION_PARAMS["reasoning_effort"],
                        "max_tokens_used": args.coder_max_tokens
                        or args.max_tokens
                        or CODER_GENERATION_PARAMS["max_new_tokens"],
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
                    pc_kwargs: dict[str, Any] = {
                        "mode": m,
                        "generate_fn": gen_fn,
                        "num_plans": args.portfolio_size,
                        "prompt_batch_size": (len(dataset_rows) * 5) if local_gen is not None else 16,
                        "seed": int(eval_seed),
                        "swarm_refine_turn1": bool(args.swarm_refine_turn1),
                        "swarm_speed_threshold": float(args.swarm_speed_threshold),
                        "trajectories_out": all_trajectories if pc_traj_path is not None else None,
                    }
                    if _callable_accepts_kwarg(evaluate_prescriber_coder_mode, "capture_store"):
                        pc_kwargs["capture_store"] = capture_store
                    if _callable_accepts_kwarg(evaluate_prescriber_coder_mode, "ast_stub_retry"):
                        pc_kwargs["ast_stub_retry"] = bool(getattr(args, "ast_stub_retry", False))
                    if _callable_accepts_kwarg(evaluate_prescriber_coder_mode, "standalone_triton_guards"):
                        pc_kwargs["standalone_triton_guards"] = bool(getattr(args, "standalone_triton_guards", False))
                    if _callable_accepts_kwarg(evaluate_prescriber_coder_mode, "guards_target_arch"):
                        pc_kwargs["guards_target_arch"] = getattr(args, "guards_target_arch", "auto")
                    summary_s, recs_s = evaluate_prescriber_coder_mode(env, dataset_rows, **pc_kwargs)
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
                    payload["captured_records_count"] = capture_store.count if capture_store is not None else 0
                    payload["timing_s"] = {
                        "model_load_s": round(model_load_s, 3),
                        "prescriber_gen_s": round(tot_presc_gen_s, 3),
                        "coder_gen_s": round(tot_coder_gen_s, 3),
                        "zygote_eval_s": round(tot_zygote_eval_s, 3),
                        "total_s": round(time.perf_counter() - t_main_start, 3),
                    }
                    if local_gen is not None:
                        payload["token_efficiency"] = local_gen.get_generation_summary()
                    if pc_traj_path is not None and all_trajectories:
                        pc_traj_path.parent.mkdir(parents=True, exist_ok=True)
                        pc_traj_path.write_text(
                            "\n".join(json.dumps(t, ensure_ascii=False) for t in all_trajectories) + "\n",
                            encoding="utf-8",
                        )
                        payload["trajectories_path"] = str(pc_traj_path)
                    if args.output_path:
                        out_path = Path(args.output_path)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    logger.info("Finished mode=%s seed=%d: %s", m, int(eval_seed), json.dumps(summary_s))
            if args.general_check_jsonl and hf_model_obj is not None and hf_tokenizer is not None:
                gc_rows = _load_jsonl(Path(args.general_check_jsonl))
                gate4_items: list[dict[str, Any]] = []
                gc_kwargs: dict[str, Any] = {"batch_size": max(1, args.batch_size)}
                if _callable_accepts_kwarg(evaluate_general_check, "item_records_out"):
                    gc_kwargs["item_records_out"] = gate4_items
                gc_raw = evaluate_general_check(hf_model_obj, hf_tokenizer, gc_rows, **gc_kwargs)
                if capture_store is not None:
                    for gc_it in gate4_items:
                        capture_store.record_general_check_item(
                            gc_it,
                            eval_suite=str(args.general_check_jsonl),
                            seed=int(args.seeds[0]),
                        )
                gc_fmt = format_gate4_summary(gc_raw)
                payload["general_check"] = gc_fmt
                payload["captured_records_count"] = capture_store.count if capture_store is not None else 0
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
            payload["captured_records_count"] = capture_store.count if capture_store is not None else 0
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
            seed_records_by_seed: dict[int, list[dict[str, Any]]] = {}
            all_endpoint_traj_results: list[dict[str, Any]] = []
            row_specs_by_id = {
                str(row.get("id") or f"row_{i}"): _row_to_spec(row, arch, i) for i, row in enumerate(dataset_rows)
            }
            row_prompts_by_id = {
                str(row.get("id") or f"row_{i}"): (
                    row["prompt"]
                    if isinstance(row.get("prompt"), str)
                    else json.dumps(row.get("prompt", ""), ensure_ascii=False)
                )
                for i, row in enumerate(dataset_rows)
            }
            sys_prompt = getattr(env, "system_prompt", None) or KERNELFORGE_SYSTEM_PROMPT
            for seed_idx, seed in enumerate(args.seeds, start=1):
                t_seed = time.perf_counter()
                results = asyncio.run(
                    collect_results(
                        env,
                        examples,
                        client,
                        rollout=rollout,
                        num_samples=args.num_samples,
                        success_threshold=1.0,
                        max_workers=args.max_workers,
                        collect_trajectories=bool(traj_path or capture_store is not None),
                    )
                )
                report(results, num_samples=args.num_samples, title=f"kernelforge ({arch}, seed={seed})")
                seed_records = []
                for r in results:
                    rid = str(r.get("id") or "")
                    spec_i = row_specs_by_id.get(rid, {})
                    raw_metrics = r.get("metrics") or {}
                    samples_list = r.get("samples") if isinstance(r.get("samples"), list) else []
                    if raw_metrics or not samples_list:
                        seed_rec = {
                            "id": r.get("id"),
                            "family": str(spec_i.get("family") or ""),
                            "bottleneck_class": str(spec_i.get("bottleneck_class") or ""),
                            "dtype": _normalize_dtype_str(spec_i.get("dtype")),
                            "reward": float(r.get("reward", 0.0) or 0.0),
                            "solve_rate": float(raw_metrics.get(SOLVE_RATE_KEY, 0.0)),
                            "ast_passed": bool(raw_metrics.get("outcome/ast_pass", 0.0) >= 1.0),
                            "correctness_passed": bool(raw_metrics.get("outcome/correctness_pass", 0.0) >= 1.0),
                            "n_spills": int(raw_metrics.get("outcome/n_spills", 0) or 0),
                            "fast_1_0": bool(raw_metrics.get("outcome/fast_1_0", 0.0) >= 1.0),
                            "fast_1_2": bool(raw_metrics.get("outcome/fast_1_2", 0.0) >= 1.0),
                            "fast_1_5": bool(raw_metrics.get("outcome/fast_1_5", 0.0) >= 1.0),
                            "speedup_vs_compile": float(raw_metrics.get("outcome/speedup_vs_compile", 0.0)),
                        }
                    else:
                        s0 = samples_list[0] if isinstance(samples_list[0], dict) else {}
                        t0 = s0.get("trajectory") if isinstance(s0.get("trajectory"), dict) else {}
                        info0 = t0.get("info") if isinstance(t0.get("info"), dict) else {}
                        ver0 = (
                            info0.get("submitted_verification")
                            if isinstance(info0.get("submitted_verification"), dict)
                            else {}
                        )
                        rb0 = info0.get("reward_breakdown") if isinstance(info0.get("reward_breakdown"), dict) else {}
                        seed_rec = {
                            "id": r.get("id"),
                            "family": str(spec_i.get("family") or ""),
                            "bottleneck_class": str(spec_i.get("bottleneck_class") or ""),
                            "dtype": _normalize_dtype_str(spec_i.get("dtype")),
                            "reward": float(s0.get("reward", 0.0) or 0.0),
                            "solve_rate": float(info0.get(SOLVE_RATE_KEY, 1.0 if s0.get("success") else 0.0)),
                            "ast_passed": bool(ver0.get("ast_passed", False)),
                            "correctness_passed": bool(ver0.get("correctness_passed", False)),
                            "n_spills": _extract_n_spills(ver0),
                            "fast_1_0": bool(rb0.get("fast_1_0", False)),
                            "fast_1_2": bool(rb0.get("fast_1_2", False)),
                            "fast_1_5": bool(rb0.get("fast_1_5", False)),
                            "speedup_vs_compile": float(rb0.get("speedup_vs_compile", 0.0)),
                        }
                    seed_records.append(seed_rec)

                    if traj_path:
                        if samples_list:
                            all_endpoint_traj_results.append({**r, "seed": int(seed)})
                        else:
                            all_endpoint_traj_results.append(
                                {
                                    "id": r.get("id"),
                                    "group": r.get("group") or spec_i.get("family"),
                                    "seed": int(seed),
                                    "samples": [
                                        {
                                            "reward": seed_rec["reward"],
                                            "success": bool(seed_rec["solve_rate"] >= 1.0),
                                            "stats": r.get("stats") or {},
                                            "trajectory": r.get("trajectory")
                                            or {
                                                "messages": [],
                                                "total_reward": seed_rec["reward"],
                                                "done": True,
                                                "truncated": False,
                                                "info": {"metrics": raw_metrics},
                                            },
                                        }
                                    ],
                                }
                            )

                    if capture_store is not None:
                        prompt_str = row_prompts_by_id.get(rid, "")
                        if samples_list:
                            for s_i, sample_item in enumerate(samples_list):
                                s_dict = sample_item if isinstance(sample_item, dict) else {}
                                t_i = s_dict.get("trajectory") if isinstance(s_dict.get("trajectory"), dict) else {}
                                info_i = t_i.get("info") if isinstance(t_i.get("info"), dict) else {}
                                ver_i = (
                                    info_i.get("submitted_verification")
                                    if isinstance(info_i.get("submitted_verification"), dict)
                                    else {}
                                )
                                rb_i = (
                                    info_i.get("reward_breakdown")
                                    if isinstance(info_i.get("reward_breakdown"), dict)
                                    else {}
                                )
                                s_metrics = (
                                    {
                                        "reward": float(s_dict.get("reward", 0.0) or 0.0),
                                        "solve_rate": float(
                                            info_i.get(SOLVE_RATE_KEY, 1.0 if s_dict.get("success") else 0.0)
                                        ),
                                        "ast_passed": bool(ver_i.get("ast_passed", seed_rec["ast_passed"])),
                                        "correctness_passed": bool(
                                            ver_i.get("correctness_passed", seed_rec["correctness_passed"])
                                        ),
                                        "n_spills": _extract_n_spills(ver_i) if ver_i else seed_rec["n_spills"],
                                        "fast_1_0": bool(rb_i.get("fast_1_0", seed_rec["fast_1_0"])),
                                        "fast_1_2": bool(rb_i.get("fast_1_2", seed_rec["fast_1_2"])),
                                        "fast_1_5": bool(rb_i.get("fast_1_5", seed_rec["fast_1_5"])),
                                        "speedup_vs_compile": float(
                                            rb_i.get("speedup_vs_compile", seed_rec["speedup_vs_compile"])
                                        ),
                                    }
                                    if (ver_i or rb_i)
                                    else seed_rec
                                )
                                capture_store.record_endpoint_episode(
                                    seed=int(seed),
                                    problem_id=rid,
                                    sample_index=s_i,
                                    user_prompt=prompt_str,
                                    system_prompt=sys_prompt,
                                    spec=spec_i,
                                    sample_payload=s_dict,
                                    metrics_rec=s_metrics,
                                )
                        else:
                            capture_store.record_endpoint_episode(
                                seed=int(seed),
                                problem_id=rid,
                                sample_index=0,
                                user_prompt=prompt_str,
                                system_prompt=sys_prompt,
                                spec=spec_i,
                                sample_payload=r,
                                metrics_rec=seed_rec,
                            )

                seed_summary = summarize_kernelforge_outcomes(seed_records)
                seed_summary["dual_ring1"] = summarize_dual_ring1(seed_records)
                per_seed[seed] = seed_summary
                seed_records_by_seed[int(seed)] = seed_records
                _emit_eval_heartbeat(
                    f"stage=endpoint_rollouts completed={seed_idx}/{len(args.seeds)} seed={seed} "
                    f"episodes={len(seed_records)} seed_s={time.perf_counter() - t_seed:.2f}s "
                    f"elapsed_s={time.perf_counter() - t_main_start:.2f}s"
                )

                if traj_path and all_endpoint_traj_results:
                    traj_meta = {
                        "model": args.model,
                        "env_type": "kernelforge",
                        "dataset": args.dataset,
                        "dataset_split": infer_eval_dataset_split(args.dataset),
                        "is_eval_holdout": True,
                        "target_arch": arch,
                        "seeds": [int(s) for s in args.seeds],
                        "max_turns": env.max_turns,
                        "rollout": asdict(rollout),
                        "num_samples": args.num_samples,
                        "system_prompt": sys_prompt,
                    }
                    n_written = write_trajectories_jsonl(str(traj_path), traj_meta, all_endpoint_traj_results)
                    logger.info("Wrote %d endpoint trajectories to %s", n_written, traj_path)

            payload = {
                "target_arch": arch,
                "mode": "endpoint_rollouts",
                "allow_tf32": bool(args.allow_tf32),
                "allow_hybrid_cublas_triton": bool(args.allow_hybrid_cublas_triton),
                "loop_cd_alpha": loop_cd_alpha,
                "captured_data_jsonl": str(capture_store.path) if capture_store is not None else None,
                "captured_records_count": capture_store.count if capture_store is not None else 0,
                "per_seed": per_seed,
                "seed_records": seed_records_by_seed,
            }
            if traj_path:
                payload["trajectories_path"] = str(traj_path)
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
