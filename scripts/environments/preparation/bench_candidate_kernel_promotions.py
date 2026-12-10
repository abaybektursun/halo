#!/usr/bin/env python3
# Copyright 2026 Halo Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Parity and benchmark validation harness for candidate HaloBench kernel promotions.

Loads candidate Triton kernel implementations from standalone ``.py`` files, HaloBench
``*_annotated.jsonl`` traces (by ``candidate_id`` or highest passing ``speedup_vs_compile``),
or TurboSwarm ``e2e_verify_*_detail.json`` winner dicts, runs static AST hygiene checks on
CPU, and (when executed on a CUDA GPU) benchmarks forward+backward numerical parity and
wall-clock speedup against both ``torch.compile`` and the currently promoted Halo kernel.

Example usage::

    python scripts/environments/preparation/bench_candidate_kernel_promotions.py \\
        --candidate muse_spark_residual_gate=/path/to/e2e_verify_4ops_detail.json \\
        --candidate ep_group_limited_topk=/path/to/ep_group_limited_topk_5.284x.py \\
        --candidate divergences_reverse_kl=/path/to/tandem_annotated.jsonl:divergences_reverse_kl_r2_c3 \\
        --output-json /tmp/candidate_kernel_promotions_report.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class CandidateKernelSpec:
    """Resolved candidate kernel source loaded from disk."""

    target_id: str
    source_path: str
    selector: str | None
    candidate_id: str
    reported_speedup: float | None
    code: str
    code_sha256: str


@dataclass(frozen=True)
class CandidateValidationResult:
    """Static + optional GPU parity/benchmark summary for one candidate kernel."""

    target_id: str
    candidate_id: str
    source_path: str
    code_sha256: str
    code_bytes: int
    reported_speedup: float | None
    ast_valid: bool
    has_model_new: bool
    has_triton_jit: bool
    gpu_benchmarked: bool
    parity_passed: bool | None
    cand_median_ms: float | None
    compile_median_ms: float | None
    speedup_vs_compile: float | None
    error: str | None = None


def parse_candidate_arg(raw: str) -> tuple[str, Path, str | None]:
    """Parse ``target_id=/path/to/source[:selector]`` into ``(target_id, path, selector)``."""
    if "=" not in raw:
        raise ValueError(f"Expected 'target_id=path[:selector]', got {raw!r}")
    target_id, rhs = raw.split("=", 1)
    target_id = target_id.strip()
    if not target_id or not rhs.strip():
        raise ValueError(f"Invalid --candidate spec {raw!r}")
    selector: str | None = None
    path_str = rhs.strip()
    if ":" in path_str:
        maybe_path, maybe_sel = path_str.rsplit(":", 1)
        if maybe_path and not Path(path_str).exists():
            path_str = maybe_path
            selector = maybe_sel.strip() or None
    return target_id, Path(path_str), selector


def load_candidate_code(target_id: str, source_path: Path, selector: str | None = None) -> CandidateKernelSpec:
    """Extract candidate Python source from a ``.py``, ``.jsonl``, or ``.json`` artifact."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Candidate source not found: {source_path}")
    suffix = source_path.suffix.lower()
    code = ""
    cand_id = selector or source_path.stem
    reported_speedup: float | None = None

    if suffix == ".py":
        code = source_path.read_text(encoding="utf-8")
    elif suffix == ".jsonl":
        best_sp = -1.0
        for line in source_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("target_id") and row.get("target_id") != target_id:
                continue
            row_cid = str(row.get("candidate_id") or "")
            row_code = str(row.get("candidate_code") or row.get("code") or "")
            if not row_code:
                continue
            sp = float(row.get("speedup_vs_compile") or row.get("speedup") or 0.0)
            if selector:
                if row_cid == selector or selector in row_cid:
                    code = row_code
                    cand_id = row_cid or selector
                    reported_speedup = sp if sp > 0 else None
                    break
            elif row.get("passed_parity", True) is not False and sp > best_sp:
                best_sp = sp
                code = row_code
                cand_id = row_cid or f"{target_id}_best"
                reported_speedup = sp if sp > 0 else None
    elif suffix == ".json":
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        per_op = payload.get("per_op") if isinstance(payload, dict) else None
        if isinstance(per_op, dict) and target_id in per_op:
            op_entry = per_op[target_id]
            winner = op_entry.get("winner") if isinstance(op_entry, dict) else None
            if isinstance(winner, dict) and winner.get("code"):
                code = str(winner["code"])
                cand_id = str(winner.get("cand_id") or op_entry.get("winner_cand_id") or f"{target_id}_winner")
                sp_val = winner.get("speedup", op_entry.get("speedup"))
                reported_speedup = float(sp_val) if sp_val is not None else None
        if not code and isinstance(payload, dict):
            targets = payload.get("targets")
            if isinstance(targets, dict) and target_id in targets:
                t_entry = targets[target_id]
                for arm_data in (t_entry.get("arms") or {}).values():
                    if not isinstance(arm_data, dict):
                        continue
                    c_str = str(arm_data.get("best_candidate_code") or arm_data.get("best_code") or "")
                    if c_str:
                        code = c_str
                        cand_id = str(arm_data.get("best_candidate_id") or f"{target_id}_ledger_best")
                        sp_val = arm_data.get("best_speedup_vs_compile")
                        reported_speedup = float(sp_val) if sp_val is not None else None
                        break
    else:
        raise ValueError(f"Unsupported candidate file extension {suffix!r} for {source_path}")

    if not code.strip():
        raise ValueError(
            f"No candidate code found for target_id={target_id!r} (selector={selector!r}) in {source_path}"
        )

    sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
    return CandidateKernelSpec(
        target_id=target_id,
        source_path=str(source_path),
        selector=selector,
        candidate_id=cand_id,
        reported_speedup=reported_speedup,
        code=code,
        code_sha256=sha,
    )


def static_audit_candidate(spec: CandidateKernelSpec) -> tuple[bool, bool, bool, str | None]:
    """Check Python AST syntax, ``ModelNew`` class presence, and ``@triton.jit`` usage on CPU."""
    try:
        tree = ast.parse(spec.code)
    except SyntaxError as exc:
        return False, False, False, f"SyntaxError: {exc}"
    has_model_new = any(isinstance(n, ast.ClassDef) and n.name == "ModelNew" for n in ast.walk(tree))
    has_triton_jit = ("@triton.jit" in spec.code) or ("triton.jit" in spec.code)
    return True, has_model_new, has_triton_jit, None


def validate_candidate(
    spec: CandidateKernelSpec,
    *,
    dry_run_cpu: bool = False,
    allow_tf32: bool = False,
    warmup_iters: int = 10,
    bench_iters: int = 50,
) -> CandidateValidationResult:
    """Run static AST audit and, on CUDA (unless ``dry_run_cpu``), benchmark against HaloBench reference."""
    ast_valid, has_model_new, has_triton_jit, static_err = static_audit_candidate(spec)
    if not ast_valid or dry_run_cpu or not torch.cuda.is_available():
        return CandidateValidationResult(
            target_id=spec.target_id,
            candidate_id=spec.candidate_id,
            source_path=spec.source_path,
            code_sha256=spec.code_sha256,
            code_bytes=len(spec.code.encode("utf-8")),
            reported_speedup=spec.reported_speedup,
            ast_valid=ast_valid,
            has_model_new=has_model_new,
            has_triton_jit=has_triton_jit,
            gpu_benchmarked=False,
            parity_passed=None,
            cand_median_ms=None,
            compile_median_ms=None,
            speedup_vs_compile=None,
            error=static_err,
        )

    from halo.environments.tasks.kernelforge.environment import (  # noqa: PLC0415
        KernelForgeEnvironment,
    )
    from scripts.environments.evaluation.halobench_targets import (  # noqa: PLC0415
        build_halo_unfused_targets,
    )

    targets = build_halo_unfused_targets()
    if spec.target_id not in targets:
        return CandidateValidationResult(
            target_id=spec.target_id,
            candidate_id=spec.candidate_id,
            source_path=spec.source_path,
            code_sha256=spec.code_sha256,
            code_bytes=len(spec.code.encode("utf-8")),
            reported_speedup=spec.reported_speedup,
            ast_valid=ast_valid,
            has_model_new=has_model_new,
            has_triton_jit=has_triton_jit,
            gpu_benchmarked=False,
            parity_passed=None,
            cand_median_ms=None,
            compile_median_ms=None,
            speedup_vs_compile=None,
            error=f"Unknown HaloBench target_id: {spec.target_id!r}",
        )

    target = targets[spec.target_id]
    props = torch.cuda.get_device_properties(0)
    target_arch = f"SM{props.major}{props.minor}"
    env = KernelForgeEnvironment(
        target_arch=target_arch,
        num_workers=1,
        verifier_compile_workers=1,
        allow_tf32=allow_tf32,
        allow_hybrid_cublas_triton=target.allow_hybrid_cublas_triton,
    )
    try:
        parsed_spec = {
            "problem_id": target.target_id,
            "reference_code": target.reference_code,
            "operator_spec": asdict(target.operator_spec),
            "warmup_iters": int(warmup_iters),
            "bench_iters": int(bench_iters),
        }
        ver = env.verify_batch_for_specs([(parsed_spec, spec.code)])[0]
    finally:
        env.close()
    cand_ms = float((ver.get("candidate_timing") or {}).get("median_ms") or 0.0) or None
    comp_ms = float((ver.get("compile_timing") or {}).get("median_ms") or 0.0) or None
    sp = (comp_ms / cand_ms) if (cand_ms and comp_ms) else float(ver.get("speedup_vs_compile") or 0.0)
    return CandidateValidationResult(
        target_id=spec.target_id,
        candidate_id=spec.candidate_id,
        source_path=spec.source_path,
        code_sha256=spec.code_sha256,
        code_bytes=len(spec.code.encode("utf-8")),
        reported_speedup=spec.reported_speedup,
        ast_valid=ast_valid,
        has_model_new=has_model_new,
        has_triton_jit=has_triton_jit,
        gpu_benchmarked=True,
        parity_passed=bool(ver.get("correctness_passed", False)),
        cand_median_ms=cand_ms,
        compile_median_ms=comp_ms,
        speedup_vs_compile=round(sp, 4) if sp else None,
        error=ver.get("error"),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and benchmark candidate HaloBench kernel promotions.")
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="Repeatable candidate spec in the form target_id=/path/to/file[:candidate_id].",
    )
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run CPU extraction + static AST audit only.")
    parser.add_argument("--allow-tf32", action="store_true", help="Allow TF32 during CUDA verification/benchmarking.")
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--bench-iters", type=int, default=50)
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON report destination.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.candidate:
        raise SystemExit("Provide at least one --candidate target_id=path[:selector] argument.")
    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    for raw in args.candidate:
        target_id, src_path, selector = parse_candidate_arg(raw)
        spec = load_candidate_code(target_id, src_path, selector)
        res = validate_candidate(
            spec,
            dry_run_cpu=bool(args.dry_run_cpu),
            allow_tf32=bool(args.allow_tf32),
            warmup_iters=int(args.warmup_iters),
            bench_iters=int(args.bench_iters),
        )
        results.append(asdict(res))

    report = {
        "schema_version": "kernelforge.candidate_kernel_promotions.v1",
        "cuda_available": bool(torch.cuda.is_available()),
        "dry_run_cpu": bool(args.dry_run_cpu),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "candidates": results,
    }
    text = json.dumps(report, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if all(r["ast_valid"] and (r["parity_passed"] is not False) for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
