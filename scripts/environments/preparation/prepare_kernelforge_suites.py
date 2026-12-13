#!/usr/bin/env python
"""Build disjoint KernelForge Train, Ring-2 Op-DAG Eval, Ring-1 KernelBench Eval, and Gate #4 General Check suites.

Usage:
    python scripts/environments/preparation/prepare_kernelforge_suites.py --target_arch SM90 --suite_version both --output_dir /tmp/kf_suites
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

from halo.environments.tasks.kernelforge.search_space import DAG_FAMILIES
from halo.log import configure_cli_logging
from scripts.environments.preparation.generate_kernelforge_dataset import (
    _write_jsonl,
    assert_disjoint_seed_ranges,
    build_dataset_splits,
)

logger = logging.getLogger(__name__)

# Frozen 6-family Ring-2 V3 and 10-family Ring-2 V4 Op-DAG suites.
RING2_V3_FAMILIES: tuple[str, ...] = DAG_FAMILIES[:6]
RING2_V4_FAMILIES: tuple[str, ...] = DAG_FAMILIES

# Curated, non-conv, non-pool, non-dropout deterministic public ScalingIntelligence/KernelBench tasks
# as (split, problem_id, bottleneck_class, blind_spot) tuples across L1 and L2 SM90 bottlenecks.
RING1_KERNELBENCH_SPECS: tuple[tuple[str, int, str, str], ...] = (
    ("level_1", 1, "grouped_gemm_epilogue", "Square GEMM tiling & epilogue schedule"),
    ("level_1", 2, "grouped_gemm_epilogue", "Standard rectangular GEMM tiling on Hopper"),
    ("level_1", 3, "grouped_gemm_epilogue", "Batched 3D GEMM launch & L2 reuse"),
    ("level_1", 6, "grouped_gemm_epilogue", "Split-K GEMM with large K dimension"),
    ("level_1", 10, "grouped_gemm_epilogue", "3D tensor-matrix contraction reshape + GEMM"),
    ("level_1", 19, "memory_bound_fusion", "Vectorized streaming elementwise ReLU"),
    ("level_1", 23, "reduction_monoid", "Online single-pass row Softmax reduction"),
    ("level_1", 24, "reduction_monoid", "Online single-pass LogSoftmax reduction"),
    ("level_1", 25, "memory_bound_fusion", "Vectorized streaming Swish (x * sigmoid(x))"),
    ("level_1", 40, "reduction_monoid", "Single-pass Welford/variance LayerNorm across inner dims"),
    ("level_1", 88, "memory_bound_fusion", "Fused multi-op MinGPT NewGELU polynomial"),
    ("level_1", 95, "reduction_monoid", "Fused online CrossEntropy log-sum-exp reduction"),
    ("level_2", 9, "grouped_gemm_epilogue", "Unfused Matmul -> Subtract -> Multiply -> ReLU HBM round-trips"),
    ("level_2", 12, "grouped_gemm_epilogue", "Unfused Gemm -> Multiply -> LeakyReLU epilogue"),
    ("level_2", 14, "grouped_gemm_epilogue", "Unfused Gemm -> Divide -> Sum reduction -> Scaling"),
    ("level_2", 22, "grouped_gemm_epilogue", "Unfused Matmul -> Scale -> ResidualAdd -> Clamp -> LogSumExp -> Mish"),
    ("level_2", 29, "grouped_gemm_epilogue", "Unfused Matmul -> Mish -> Mish HBM writes"),
    ("level_2", 40, "grouped_gemm_epilogue", "Unfused Matmul -> Scaling -> ResidualAdd fusion"),
    ("level_2", 45, "grouped_gemm_epilogue", "Unfused Gemm -> Sigmoid -> LogSumExp reduction epilogue"),
    ("level_2", 53, "grouped_gemm_epilogue", "Unfused Gemm -> Scaling -> Hardtanh -> GELU epilogue"),
    ("level_2", 63, "grouped_gemm_epilogue", "Unfused Gemm -> ReLU -> Divide epilogue"),
    ("level_2", 70, "grouped_gemm_epilogue", "Unfused Gemm -> Sigmoid -> Scaling -> ResidualAdd epilogue"),
    ("level_2", 76, "grouped_gemm_epilogue", "Unfused Gemm -> BiasAdd -> ReLU epilogue"),
    ("level_2", 99, "grouped_gemm_epilogue", "Unfused Matmul -> GELU -> Softmax multi-pass epilogue"),
)


def _extract_module_int_constants(code: str) -> dict[str, int]:
    """Parse top-level integer/shape expressions cleanly from a KernelBench script without running heavy ops."""
    ns: dict[str, Any] = {}
    tree = ast.parse(code)
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name):
                try:
                    val = eval(compile(ast.Expression(stmt.value), "<kb_const>", "eval"), {"__builtins__": {}}, ns)  # noqa: S307
                    if isinstance(val, int):
                        ns[tgt.id] = val
                except Exception:
                    pass
    return ns


def _estimate_kb_roofline(code: str, bottleneck_class: str) -> tuple[dict[str, int], int, int]:
    """Estimate positive (shape_params, min_bytes_moved, flops) cleanly for KernelBench roofline accounting."""
    consts = _extract_module_int_constants(code)
    m = int(consts.get("batch_size") or consts.get("M") or consts.get("N") or 1024)
    k = int(consts.get("in_features") or consts.get("input_size") or consts.get("K") or consts.get("dim") or 1024)
    n = int(consts.get("out_features") or consts.get("hidden_size") or consts.get("N") or consts.get("dim1") or k)
    if bottleneck_class == "grouped_gemm_epilogue":
        min_bytes = max(4096, (m * k + k * n + m * n) * 4)
        flops = max(4096, 2 * m * k * n + 4 * m * n)
    else:
        elems = max(4096, m * k)
        min_bytes = elems * 8
        flops = elems * 12
    return {k_: int(v) for k_, v in consts.items()}, int(min_bytes), int(flops)


def build_ring1_kernelbench_rows(*, target_arch: str = "SM90") -> list[dict[str, Any]]:
    """Export curated unmodified ScalingIntelligence/KernelBench L1+L2 reference problems into Halo env schema."""
    by_split: dict[str, dict[int, dict[str, Any]]] = {}
    for split_name in ("level_1", "level_2"):
        ds = load_dataset("ScalingIntelligence/KernelBench", split=split_name)
        by_split[split_name] = {int(r["problem_id"]): r for r in ds}

    rows: list[dict[str, Any]] = []
    for split_name, kb_pid, bottleneck_class, blind_spot in RING1_KERNELBENCH_SPECS:
        kb_row = by_split[split_name][kb_pid]
        ref_code = str(kb_row["code"]).strip()
        kb_name = str(kb_row["name"]).strip()
        pid = f"kb_{split_name}_{kb_name}"
        shape_params, min_bytes, flops = _estimate_kb_roofline(ref_code, bottleneck_class)
        # Disjoint negative/offset seed space far outside Op-DAG seeds (e.g. 900_000+)
        eval_seed = 900_000 + (1000 if split_name == "level_1" else 2000) + int(kb_pid)
        prompt_text = (
            f"Synthesize an optimized Triton `class ModelNew(nn.Module)` replacing the external KernelBench PyTorch `Model` below.\n\n"
            f"- Problem ID: `{pid}`\n"
            f"- Source Benchmark: `ScalingIntelligence/KernelBench` (`{split_name}`, problem `{kb_pid}`)\n"
            f"- Target Hardware: `{target_arch}` (dtype `float32`)\n"
            f"- Bottleneck Class: `{bottleneck_class}`\n"
            f"- Minimum Bytes Moved (roofline est.): {min_bytes} bytes, FLOPs (est.): {flops}\n"
            f"- Target Optimization: {blind_spot}\n\n"
            f"Reference PyTorch module:\n```python\n{ref_code}\n```\n\n"
            "Requirements:\n"
            "1. Emit `@triton.jit` kernel(s) + `class ModelNew(nn.Module)` matching `Model` across all input cases.\n"
            "2. Preserve exact attribute/parameter names (`nn.Linear`/`nn.Parameter`) or deterministic state initialization.\n"
            "3. Zero eager PyTorch fallbacks (`torch.matmul`, `F.softmax`, `F.gelu`, `@`, etc.) or host CPU syncs.\n"
        )
        answer_obj = {
            "problem_id": pid,
            "seed": eval_seed,
            "family": f"kernelbench_{split_name}",
            "target_arch": target_arch,
            "dtype": "float32",
            "bottleneck_class": bottleneck_class,
            "min_bytes_moved": min_bytes,
            "flops": flops,
            "shape_params": shape_params,
            "inductor_blind_spot": blind_spot,
            "math_transform": f"kernelbench_{kb_name.lower()}",
            "reference_code": ref_code,
        }
        rows.append(
            {
                "id": pid,
                "prompt": [{"role": "user", "content": prompt_text}],
                "answer": json.dumps(answer_obj),
                "family": f"kernelbench_{split_name}",
                "bottleneck_class": bottleneck_class,
                "target_arch": target_arch,
                "dtype": "float32",
                "seed": eval_seed,
                "min_bytes_moved": min_bytes,
                "flops": flops,
                "shape_params": shape_params,
                "inductor_blind_spot": blind_spot,
                "math_transform": f"kernelbench_{kb_name.lower()}",
                "reference_code": ref_code,
            }
        )
    return rows


def build_general_check_rows(
    *,
    arc_count: int = 50,
    hellaswag_count: int = 50,
    gsm8k_count: int = 50,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Build deterministic Gate #4 held-out General Check benchmark rows (ARC-Challenge, HellaSwag, GSM8K)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    arc = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    rng.shuffle(arc)
    for item in arc[:arc_count]:
        labels = list(item["choices"]["label"])
        texts = list(item["choices"]["text"])
        ans_key = str(item["answerKey"]).strip()
        if ans_key not in labels:
            continue
        rows.append(
            {
                "id": f"arc_{item['id']}",
                "task": "arc_challenge",
                "context": f"Question: {item['question'].strip()}\nAnswer:",
                "choices": [f" {t.strip()}" for t in texts],
                "label_index": labels.index(ans_key),
            }
        )

    hs = list(load_dataset("Rowan/hellaswag", split="validation"))
    rng.shuffle(hs)
    for idx, item in enumerate(hs[:hellaswag_count]):
        ctx = f"{item['activity_label']}: {item['ctx']}".strip()
        rows.append(
            {
                "id": f"hellaswag_{item.get('ind', idx)}",
                "task": "hellaswag",
                "context": ctx,
                "choices": [f" {e.strip()}" for e in item["endings"]],
                "label_index": int(item["label"]),
            }
        )

    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
    rng.shuffle(gsm)
    for idx, item in enumerate(gsm[:gsm8k_count]):
        raw_ans = str(item["answer"]).strip()
        gold_num = raw_ans.split("####")[-1].strip().replace(",", "")
        rows.append(
            {
                "id": f"gsm8k_{idx}",
                "task": "gsm8k",
                "question": str(item["question"]).strip(),
                "answer_text": raw_ans,
                "gold_number": gold_num,
            }
        )
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare KernelForge train, Ring-2, Ring-1 KernelBench, and General Check JSONLs."
    )
    p.add_argument(
        "--train_seed_start",
        type=int,
        default=1000,
        help="Starting seed for disjoint Op-DAG train split (default: 1000).",
    )
    p.add_argument(
        "--train_count", type=int, default=600, help="Number of Op-DAG training tasks to generate (default: 600)."
    )
    p.add_argument(
        "--eval_seed_start",
        "--seed",
        dest="eval_seed_start",
        type=int,
        default=0,
        help="Starting seed for Ring-2 Op-DAG eval split (alias: --seed).",
    )
    p.add_argument(
        "--eval_count", type=int, default=60, help="Number of Ring-2 Op-DAG eval tasks to generate (default: 60)."
    )
    p.add_argument(
        "--suite_version",
        default="both",
        choices=["v3", "v4", "both"],
        help=(
            "Ring-2 Op-DAG eval suite version to generate: 'v3' (6-family V3), 'v4' (10-family V4), "
            "or 'both' (default; emits ring2_v3_op_dag_eval.jsonl, ring2_v4_op_dag_eval.jsonl, and "
            "the backward-compatible ring2_op_dag_eval.jsonl alias)."
        ),
    )
    p.add_argument(
        "--v4_eval_seed_start",
        type=int,
        default=None,
        help="Optional separate starting seed for Ring-2 V4 when --suite_version=both (defaults to --eval_seed_start).",
    )
    p.add_argument(
        "--target_arch",
        default="SM90",
        choices=["SM89", "SM90", "SM100"],
        help="Target CUDA architecture for generated problem specs (default: SM90).",
    )
    p.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Tensor dtype for generated problem specs (default: auto).",
    )
    p.add_argument(
        "--scale_profile",
        default="bench",
        choices=["bench", "small"],
        help="Problem tensor scale profile (default: bench).",
    )
    p.add_argument(
        "--arc_count", type=int, default=50, help="Number of ARC-Challenge items in General Check suite (default: 50)."
    )
    p.add_argument(
        "--hellaswag_count",
        type=int,
        default=50,
        help="Number of HellaSwag items in General Check suite (default: 50).",
    )
    p.add_argument(
        "--gsm8k_count", type=int, default=50, help="Number of GSM8K items in General Check suite (default: 50)."
    )
    p.add_argument(
        "--general_check_seed",
        type=int,
        default=2026,
        help="Deterministic shuffle seed for Gate #4 General Check suite (default: 2026).",
    )
    p.add_argument(
        "--skip_kernelbench", action="store_true", help="Skip downloading/building Ring-1 KernelBench JSONL."
    )
    p.add_argument(
        "--skip_general_check", action="store_true", help="Skip downloading/building Gate #4 General Check JSONL."
    )
    p.add_argument("--output_dir", required=True, help="Output directory for prepared KernelForge suite JSONLs.")
    return p.parse_args(argv)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite_version = str(getattr(args, "suite_version", "both"))
    raw_v4_seed = getattr(args, "v4_eval_seed_start", None)
    v4_seed_start = args.eval_seed_start if raw_v4_seed is None else int(raw_v4_seed)

    if suite_version in ("v3", "both"):
        assert_disjoint_seed_ranges(args.train_seed_start, args.train_count, args.eval_seed_start, args.eval_count)
    if suite_version in ("v4", "both"):
        assert_disjoint_seed_ranges(args.train_seed_start, args.train_count, v4_seed_start, args.eval_count)

    ring2_v3_rows: list[dict[str, Any]] | None = None
    ring2_v4_rows: list[dict[str, Any]] | None = None
    if suite_version == "v3":
        train_rows, ring2_v3_rows = build_dataset_splits(
            train_seed_start=args.train_seed_start,
            train_count=args.train_count,
            eval_seed_start=args.eval_seed_start,
            eval_count=args.eval_count,
            target_arch=args.target_arch,
            dtype=args.dtype,
            scale_profile=args.scale_profile,
            fmt="env",
            families=list(RING2_V3_FAMILIES),
        )
        ring2_alias_rows = ring2_v3_rows
    elif suite_version == "v4":
        train_rows, ring2_v4_rows = build_dataset_splits(
            train_seed_start=args.train_seed_start,
            train_count=args.train_count,
            eval_seed_start=v4_seed_start,
            eval_count=args.eval_count,
            target_arch=args.target_arch,
            dtype=args.dtype,
            scale_profile=args.scale_profile,
            fmt="env",
            families=list(RING2_V4_FAMILIES),
        )
        ring2_alias_rows = ring2_v4_rows
    else:
        train_rows, ring2_v4_rows = build_dataset_splits(
            train_seed_start=args.train_seed_start,
            train_count=args.train_count,
            eval_seed_start=v4_seed_start,
            eval_count=args.eval_count,
            target_arch=args.target_arch,
            dtype=args.dtype,
            scale_profile=args.scale_profile,
            fmt="env",
            families=list(RING2_V4_FAMILIES),
        )
        _, ring2_v3_rows = build_dataset_splits(
            train_seed_start=args.train_seed_start,
            train_count=0,
            eval_seed_start=args.eval_seed_start,
            eval_count=args.eval_count,
            target_arch=args.target_arch,
            dtype=args.dtype,
            scale_profile=args.scale_profile,
            fmt="env",
            families=list(RING2_V3_FAMILIES),
        )
        ring2_alias_rows = ring2_v4_rows

    train_path = out_dir / "train_op_dag_env.jsonl"
    ring2_path = out_dir / "ring2_op_dag_eval.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(ring2_path, ring2_alias_rows)

    counts: dict[str, int] = {"train": len(train_rows), "ring2": len(ring2_alias_rows)}
    hashes: dict[str, str] = {
        "train_op_dag_env.jsonl": _sha256(train_path),
        "ring2_op_dag_eval.jsonl": _sha256(ring2_path),
    }

    if ring2_v3_rows is not None:
        v3_path = out_dir / "ring2_v3_op_dag_eval.jsonl"
        _write_jsonl(v3_path, ring2_v3_rows)
        counts["ring2_v3"] = len(ring2_v3_rows)
        hashes["ring2_v3_op_dag_eval.jsonl"] = _sha256(v3_path)

    if ring2_v4_rows is not None:
        v4_path = out_dir / "ring2_v4_op_dag_eval.jsonl"
        _write_jsonl(v4_path, ring2_v4_rows)
        counts["ring2_v4"] = len(ring2_v4_rows)
        hashes["ring2_v4_op_dag_eval.jsonl"] = _sha256(v4_path)

    manifest: dict[str, Any] = {
        "suite_version": suite_version,
        "target_arch": args.target_arch,
        "dtype": args.dtype,
        "scale_profile": args.scale_profile,
        "train_seed_range": [args.train_seed_start, args.train_seed_start + args.train_count - 1],
        "ring2_seed_range": [args.eval_seed_start, args.eval_seed_start + args.eval_count - 1],
        "ring2_v4_seed_range": [v4_seed_start, v4_seed_start + args.eval_count - 1],
        "general_check_seed": int(args.general_check_seed),
        "counts": counts,
        "hashes": hashes,
    }

    if not args.skip_kernelbench:
        kb_rows = build_ring1_kernelbench_rows(target_arch=args.target_arch)
        kb_path = out_dir / "ring1_kernelbench_eval.jsonl"
        _write_jsonl(kb_path, kb_rows)
        manifest["counts"]["ring1_kernelbench"] = len(kb_rows)
        manifest["hashes"]["ring1_kernelbench_eval.jsonl"] = _sha256(kb_path)

    if not args.skip_general_check:
        gc_rows = build_general_check_rows(
            arc_count=args.arc_count,
            hellaswag_count=args.hellaswag_count,
            gsm8k_count=args.gsm8k_count,
            seed=args.general_check_seed,
        )
        gc_path = out_dir / "general_check_eval.jsonl"
        _write_jsonl(gc_path, gc_rows)
        manifest["counts"]["general_check"] = len(gc_rows)
        manifest["hashes"]["general_check_eval.jsonl"] = _sha256(gc_path)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("Prepared KernelForge suites in %s: %s", out_dir, json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
