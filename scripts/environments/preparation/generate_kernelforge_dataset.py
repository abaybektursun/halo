#!/usr/bin/env python
"""Generate KernelBench-disjoint PyTorch Op-DAG datasets for KernelForge-SDPG training and evaluation.

Builds reproducible seeded ``OpDAGProblem`` suites targeting TorchInductor fusion blind spots across SM89/SM90,
enforcing strict train/eval seed disjointness and exporting rows in ``env``, ``self_distill``, or ``offline_grpo`` format.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from halo.environments.tasks.kernelforge.environment import KERNELFORGE_SYSTEM_PROMPT
from halo.environments.tasks.kernelforge.search_space import (
    DAG_FAMILIES,
    OpDAGProblem,
    TargetHardware,
    build_op_dag,
)
from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(f"{content}\n" if content else "", encoding="utf-8")


def assert_disjoint_seed_ranges(train_start: int, train_count: int, eval_start: int, eval_count: int) -> None:
    """Reject overlapping train/eval seed ranges before generating problems."""
    train_seeds = set(range(train_start, train_start + train_count))
    eval_seeds = set(range(eval_start, eval_start + eval_count))
    overlap = train_seeds & eval_seeds
    if overlap:
        raise ValueError(
            f"Train and eval seed ranges overlap on {len(overlap)} seed(s) (e.g. {sorted(overlap)[:5]}). "
            f"Use disjoint seed ranges to prevent benchmark leakage."
        )


def format_problem_prompt(problem: OpDAGProblem) -> str:
    """Render the user prompt for a TorchInductor blind-spot kernel synthesis task."""
    return (
        f"Synthesize an optimized Triton `class ModelNew(nn.Module)` replacing the reference PyTorch `Model` below.\n\n"
        f"- Problem ID: `{problem.problem_id}`\n"
        f"- Target Hardware: `{problem.target_arch}` (dtype `{problem.dtype}`)\n"
        f"- Bottleneck Class: `{problem.bottleneck_class}`\n"
        f"- Recommended Math Transform: `{problem.recommended_plan.math_transform}`\n"
        f"- Minimum Bytes Moved (roofline bound): {problem.min_bytes_moved} bytes, FLOPs: {problem.flops}\n"
        f"- TorchInductor Blind Spot: {problem.inductor_blind_spot}\n\n"
        f"Reference PyTorch module:\n```python\n{problem.reference_code.strip()}\n```\n\n"
        "Requirements:\n"
        "1. First emit or validate a `StrategistPlan` JSON (`validate_strategist_plan`).\n"
        "2. Implement `@triton.jit` kernel(s) + `ModelNew(nn.Module)` passing `check_kernel_ast` (<1ms static gate).\n"
        "3. Call `profile_kernel` to benchmark against `torch.compile` and inspect `<privileged_compiler_feedback>`.\n"
        "4. Submit your final kernel with `submit_kernel`."
    )


def format_answer_payload(problem: OpDAGProblem) -> str:
    """Serialize the verifiable oracle payload expected by ``KernelForgeEnvironment``."""
    return json.dumps(
        {
            "problem_id": problem.problem_id,
            "seed": problem.seed,
            "family": problem.family,
            "target_arch": problem.target_arch,
            "dtype": problem.dtype,
            "bottleneck_class": problem.bottleneck_class,
            "min_bytes_moved": problem.min_bytes_moved,
            "flops": problem.flops,
            "reference_code": problem.reference_code,
        }
    )


def format_privileged_blueprint(problem: OpDAGProblem) -> str:
    """Render structured Strategist guidance + privileged compiler specification for the SDPG teacher pass."""
    plan_json = json.dumps(problem.recommended_plan.to_dict(), indent=2)
    return (
        f"<privileged_compiler_feedback arch='{problem.target_arch}'>\n"
        f"problem_id: {problem.problem_id} family={problem.family} bottleneck={problem.bottleneck_class}\n"
        f"inductor_blind_spot: {problem.inductor_blind_spot}\n"
        f"roofline: min_bytes={problem.min_bytes_moved} flops={problem.flops}\n"
        f"strategist_plan:\n{plan_json}\n"
        "</privileged_compiler_feedback>"
    )


def problem_to_row(
    problem: OpDAGProblem,
    *,
    fmt: str,
    verified_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert one ``OpDAGProblem`` into a JSONL record for ``env``, ``self_distill``, or ``offline_grpo``."""
    prompt_text = format_problem_prompt(problem)
    answer_json = format_answer_payload(problem)

    if fmt == "env":
        return {
            "id": problem.problem_id,
            "prompt": [{"role": "user", "content": prompt_text}],
            "answer": answer_json,
            "family": problem.family,
            "bottleneck_class": problem.bottleneck_class,
            "target_arch": problem.target_arch,
            "seed": problem.seed,
            "min_bytes_moved": problem.min_bytes_moved,
            "flops": problem.flops,
            "reference_code": problem.reference_code,
        }

    if fmt == "self_distill":
        solution_code = verified_override.get("completion") if verified_override else None
        teacher_ctx = verified_override.get("privileged_feedback") if verified_override else None
        confidence = float(verified_override.get("confidence", 1.0)) if verified_override else 0.5
        if not solution_code:
            solution_code = (
                f"```json\n{json.dumps(problem.recommended_plan.to_dict(), indent=2)}\n```\n"
                f"```python\n{problem.reference_code.strip()}\n```"
            )
        if not teacher_ctx:
            teacher_ctx = format_privileged_blueprint(problem)
        return {
            "id": problem.problem_id,
            "messages": [
                {"role": "system", "content": KERNELFORGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": solution_code},
            ],
            "answer": answer_json,
            "solution": teacher_ctx,
            "confidence": min(1.0, max(0.0, confidence)),
            "family": problem.family,
            "target_arch": problem.target_arch,
            "seed": problem.seed,
        }

    if fmt == "offline_grpo":
        completions = (
            verified_override.get("completions")
            if verified_override and verified_override.get("completions")
            else [json.dumps(problem.recommended_plan.to_dict())]
        )
        rewards = (
            verified_override.get("rewards")
            if verified_override and verified_override.get("rewards")
            else [0.0] * len(completions)
        )
        return {
            "id": problem.problem_id,
            "prompt": [{"role": "user", "content": prompt_text}],
            "completions": [[{"role": "assistant", "content": c}] for c in completions],
            "rewards": [float(r) for r in rewards],
            "answer": answer_json,
            "family": problem.family,
            "target_arch": problem.target_arch,
            "seed": problem.seed,
        }

    raise ValueError(f"Unsupported output format {fmt!r}; expected 'env', 'self_distill', or 'offline_grpo'")


def build_dataset_splits(
    *,
    train_seed_start: int,
    train_count: int,
    eval_seed_start: int,
    eval_count: int,
    target_arch: TargetHardware = "SM89",
    dtype: str = "bfloat16",
    scale_profile: str = "bench",
    fmt: str = "env",
    families: list[str] | None = None,
    verified_by_id: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate disjoint train and eval splits across all requested TorchInductor blind-spot families."""
    assert_disjoint_seed_ranges(train_seed_start, train_count, eval_seed_start, eval_count)
    fam_pool = families or list(DAG_FAMILIES)
    verified_map = verified_by_id or {}

    def _build_split(start_seed: int, count: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for offset in range(count):
            seed = start_seed + offset
            family = fam_pool[offset % len(fam_pool)]
            prob = build_op_dag(
                seed=seed,
                target_arch=target_arch,
                family=family,
                dtype=dtype,
                scale_profile="small" if scale_profile == "small" else "bench",
            )
            rows.append(problem_to_row(prob, fmt=fmt, verified_override=verified_map.get(prob.problem_id)))
        return rows

    return _build_split(train_seed_start, train_count), _build_split(eval_seed_start, eval_count)


def _load_verified_overrides(path: str | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    overrides: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        pid = row.get("problem_id") or row.get("id")
        if pid:
            overrides[str(pid)] = row
    return overrides


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate KernelForge TorchInductor blind-spot PyTorch Op-DAG datasets.")
    p.add_argument(
        "--train_seed_start", type=int, default=1000, help="Starting procedural RNG seed for train problems."
    )
    p.add_argument("--train_count", type=int, default=240, help="Number of training problems to generate.")
    p.add_argument(
        "--eval_seed_start", type=int, default=50000, help="Starting procedural RNG seed for disjoint eval problems."
    )
    p.add_argument("--eval_count", type=int, default=60, help="Number of eval problems to generate.")
    p.add_argument(
        "--target_arch", default="SM89", choices=["SM89", "SM90"], help="Target GPU architecture (SM89 or SM90)."
    )
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Tensor precision for generated Op-DAG tasks.",
    )
    p.add_argument(
        "--scale_profile",
        default="bench",
        choices=["bench", "small"],
        help="Problem tensor shape scale ('bench' or lightweight 'small').",
    )
    p.add_argument(
        "--format", default="env", choices=["env", "self_distill", "offline_grpo"], help="Output row schema format."
    )
    p.add_argument(
        "--families",
        nargs="*",
        default=None,
        choices=list(DAG_FAMILIES),
        help="Optional subset of TorchInductor blind-spot Op-DAG families.",
    )
    p.add_argument(
        "--trajectories_jsonl",
        default=None,
        help="Optional CUDAZygotePool-verified completions + <privileged_compiler_feedback> overrides.",
    )
    p.add_argument(
        "--output_dir", required=True, help="Directory receiving train.jsonl, test.jsonl, and manifest.json."
    )
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verified = _load_verified_overrides(args.trajectories_jsonl)
    train_rows, eval_rows = build_dataset_splits(
        train_seed_start=args.train_seed_start,
        train_count=args.train_count,
        eval_seed_start=args.eval_seed_start,
        eval_count=args.eval_count,
        target_arch=args.target_arch,
        dtype=args.dtype,
        scale_profile=args.scale_profile,
        fmt=args.format,
        families=args.families,
        verified_by_id=verified,
    )
    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "test.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(eval_path, eval_rows)
    manifest = {
        "target_arch": args.target_arch,
        "dtype": args.dtype,
        "scale_profile": args.scale_profile,
        "format": args.format,
        "train_seed_start": args.train_seed_start,
        "train_count": len(train_rows),
        "eval_seed_start": args.eval_seed_start,
        "eval_count": len(eval_rows),
        "families": args.families or list(DAG_FAMILIES),
        "verified_overrides": len(verified),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %d train rows and %d eval rows to %s", len(train_rows), len(eval_rows), out_dir)


if __name__ == "__main__":
    main()
