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
from pathlib import Path
from typing import Any

from halo.entrypoints.eval_contract import load_training_contract, resolve_trajectory_path, rollout_config_from_args
from halo.environments.episodes.episode_keys import ANSWER_KEY, SOLVE_RATE_KEY
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import collect_results, report
from halo.environments.tasks.kernelforge.environment import KernelForgeEnvironment
from halo.environments.tasks.kernelforge.search_space import resolve_hardware_spec
from halo.inference.openai_client import build_openai_client
from halo.log import configure_cli_logging
from scripts.cli_arguments import add_openai_endpoint_args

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


def evaluate_predictions_offline(
    env: KernelForgeEnvironment,
    dataset_rows: list[dict[str, Any]],
    predictions_by_id: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score precomputed Triton kernel submissions deterministically through ``KernelForgeEnvironment``."""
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

            traj = step_out.trajectory
            info = traj.info
            ver = info.get("submitted_verification") or {}
            rb = info.get("reward_breakdown") or {}
            ck = ver.get("compiled_kernel") or {}
            records.append(
                {
                    "id": pid,
                    "reward": float(traj.total_reward),
                    "solve_rate": float(info.get(SOLVE_RATE_KEY, 0.0)),
                    "ast_passed": bool(ver.get("ast_passed", False)),
                    "correctness_passed": bool(ver.get("correctness_passed", False)),
                    "n_spills": int(ck.get("n_spills", 0)),
                    "fast_1_0": bool(rb.get("fast_1_0", False)),
                    "fast_1_2": bool(rb.get("fast_1_2", False)),
                    "fast_1_5": bool(rb.get("fast_1_5", False)),
                    "speedup_vs_compile": float(rb.get("speedup_vs_compile", 0.0)),
                }
            )
        finally:
            env.cleanup(episode_ids)
    return summarize_kernelforge_outcomes(records), records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate KernelForge-SDPG policies on PyTorch Op-DAG tasks.")
    p.add_argument("--dataset", required=True, help="JSONL eval split produced by generate_kernelforge_dataset.py.")
    add_openai_endpoint_args(p, model_help=None)
    p.add_argument("--model", default=None, help="Served model name (required unless --predictions_jsonl is set).")
    p.add_argument("--training_config", default=None, help="Optional YAML contract for rollout sampling defaults.")
    p.add_argument("--target_arch", default="SM89", choices=["SM89", "SM90"])
    p.add_argument("--solve_speedup_threshold", type=float, default=1.0)
    p.add_argument("--l2_flush_mb", type=int, default=160)
    p.add_argument("--max_turns", type=int, default=None)
    p.add_argument("--num_examples", type=int, default=60)
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top_p", type=float, default=None)
    p.add_argument("--max_tokens", type=int, default=None)
    p.add_argument("--request_timeout", type=float, default=None)
    p.add_argument("--max_workers", type=int, default=16)
    p.add_argument("--output_path", default=None, help="Optional JSON file for evaluation summary and records.")
    trajectories = p.add_mutually_exclusive_group()
    trajectories.add_argument("--save_trajectories", default=None)
    trajectories.add_argument("--trajectory_dir", default=None)
    p.add_argument("--predictions_jsonl", default=None, help="Optional JSONL {id, code} for offline verification.")
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    if not args.predictions_jsonl and not args.model:
        raise SystemExit("--model is required when running live endpoint rollouts (without --predictions_jsonl).")
    arch = resolve_hardware_spec(args.target_arch).arch_key
    dataset_rows = _load_jsonl(Path(args.dataset), limit=args.num_examples)
    env = KernelForgeEnvironment(
        target_arch=arch,
        solve_speedup_threshold=args.solve_speedup_threshold,
        l2_flush_mb=args.l2_flush_mb,
        **(({"max_turns": args.max_turns}) if args.max_turns is not None else {}),
    )
    try:
        if args.predictions_jsonl:
            preds = {
                str(r["id"]): str(r.get("code") or r.get("completion") or "")
                for r in _load_jsonl(Path(args.predictions_jsonl))
            }
            summary, records = evaluate_predictions_offline(env, dataset_rows, preds)
            payload: dict[str, Any] = {
                "target_arch": arch,
                "mode": "offline_predictions",
                "summary": summary,
                "records": records,
            }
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
                seed_records = [
                    {
                        "id": r.get("id"),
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
                    for r in results
                ]
                per_seed[seed] = summarize_kernelforge_outcomes(seed_records)
            payload = {"target_arch": arch, "mode": "endpoint_rollouts", "per_seed": per_seed}
        if args.output_path:
            out_path = Path(args.output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        logger.info("KernelForge evaluation complete: %s", json.dumps(payload.get("summary") or payload.get("per_seed")))
    finally:
        env.close()


if __name__ == "__main__":
    main()
