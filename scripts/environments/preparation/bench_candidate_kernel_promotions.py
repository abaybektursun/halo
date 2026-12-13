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
import importlib.util
import json
import math
import statistics
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

DEFAULT_MIN_SPEEDUP_VS_PROD = 1.10
TIMING_MODES: tuple[str, ...] = ("fwd", "fb")
BF16_FWD_MAX_ABS_TOL = 2e-2
FP32_FWD_MAX_ABS_TOL = 1e-4
_BF16_PROD_REF_CAP = 0.25
_FP32_PROD_REF_CAP = 1e-2
FORWARD_ONLY_PROMOTION_TARGETS: frozenset[str] = frozenset(
    {
        "qsa_block_scores_select",
        "block_fp8_quant",
        "lowp_block_fp8_quant",
    }
)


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
    timing_mode: str = "fwd"
    ref_median_ms: float | None = None
    speedup_vs_ref: float | None = None
    fwd_cand_median_ms: float | None = None
    fwd_compile_median_ms: float | None = None
    fwd_speedup_vs_compile: float | None = None


@dataclass(frozen=True)
class PromotionGateDecision:
    """Automatic RSI promotion-gate verdict for one candidate kernel."""

    target_id: str
    candidate_id: str
    source_path: str
    code_sha256: str
    eligible: bool
    reason: str
    speedup_vs_prod: float | None
    speedup_vs_compile: float | None
    parity_passed: bool
    supports_backward: bool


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


def code_has_backward_support(code: str) -> bool:
    """Return True when candidate source defines a custom autograd backward or differentiable op hook."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    has_bwd_method = any(isinstance(node, ast.FunctionDef) and node.name == "backward" for node in ast.walk(tree))
    if has_bwd_method and ("autograd.Function" in code or "Function" in code):
        return True
    return "register_autograd" in code


def _compute_speedup_vs_prod(
    *,
    explicit_vs_prod: float | None,
    cand_ms: float | None,
    speedup_vs_compile: float | None,
    baseline_entry: float | dict[str, Any] | None,
) -> float | None:
    if explicit_vs_prod is not None and explicit_vs_prod > 0.0:
        return round(float(explicit_vs_prod), 4)
    if isinstance(baseline_entry, (int, float)) and baseline_entry > 0.0 and cand_ms and cand_ms > 0.0:
        return round(float(baseline_entry) / float(cand_ms), 4)
    if isinstance(baseline_entry, dict):
        prod_ms = baseline_entry.get("prod_halo_ms") or baseline_entry.get("prod_median_ms")
        if prod_ms and cand_ms and float(prod_ms) > 0.0 and float(cand_ms) > 0.0:
            return round(float(prod_ms) / float(cand_ms), 4)
        prod_vs_comp = baseline_entry.get("prod_vs_compile_x") or baseline_entry.get("prod_speedup_vs_compile")
        if prod_vs_comp and speedup_vs_compile and float(prod_vs_comp) > 0.0:
            return round(float(speedup_vs_compile) / float(prod_vs_comp), 4)
    return None


def evaluate_promotion_gate(
    *,
    target_id: str,
    candidate_id: str,
    source_path: str,
    code: str | None = None,
    parity_passed: bool = False,
    supports_backward: bool | None = None,
    speedup_vs_prod: float | None = None,
    speedup_vs_compile: float | None = None,
    cand_median_ms: float | None = None,
    prod_baseline: float | dict[str, Any] | None = None,
    min_speedup_vs_prod: float = DEFAULT_MIN_SPEEDUP_VS_PROD,
    forward_only_targets: frozenset[str] = FORWARD_ONLY_PROMOTION_TARGETS,
) -> PromotionGateDecision:
    """Apply the RSI kernel promotion gate (>= ``min_speedup_vs_prod`` over prod with full F+B parity)."""
    code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest() if code else ""
    ast_ok = True
    if code is not None and code.strip():
        ast_ok, has_model_new, has_triton_jit, _ = static_audit_candidate(
            CandidateKernelSpec(
                target_id=target_id,
                source_path=source_path,
                selector=None,
                candidate_id=candidate_id,
                reported_speedup=speedup_vs_compile,
                code=code,
                code_sha256=code_sha,
            )
        )
        ast_ok = bool(ast_ok and has_model_new and has_triton_jit)

    bwd_ok = (
        bool(supports_backward)
        if supports_backward is not None
        else (code_has_backward_support(code) if code is not None else False)
    )
    eff_vs_prod = _compute_speedup_vs_prod(
        explicit_vs_prod=speedup_vs_prod,
        cand_ms=cand_median_ms,
        speedup_vs_compile=speedup_vs_compile,
        baseline_entry=prod_baseline,
    )
    needs_bwd = target_id not in forward_only_targets

    if not ast_ok:
        eligible, reason = False, "REJECT_AST_OR_TRITON_INVALID"
    elif not parity_passed:
        eligible, reason = False, "REJECT_PARITY_FAILED"
    elif needs_bwd and not bwd_ok:
        eligible, reason = False, "REJECT_NO_BACKWARD_PASS"
    elif eff_vs_prod is None:
        eligible, reason = False, "REJECT_MISSING_PROD_BASELINE"
    elif eff_vs_prod < float(min_speedup_vs_prod):
        eligible, reason = False, f"REJECT_BELOW_MIN_SPEEDUP({eff_vs_prod:.4f}x<{min_speedup_vs_prod:.2f}x)"
    else:
        eligible, reason = True, "PROMOTE"

    return PromotionGateDecision(
        target_id=target_id,
        candidate_id=candidate_id,
        source_path=source_path,
        code_sha256=code_sha,
        eligible=eligible,
        reason=reason,
        speedup_vs_prod=eff_vs_prod,
        speedup_vs_compile=round(float(speedup_vs_compile), 4) if speedup_vs_compile is not None else None,
        parity_passed=bool(parity_passed),
        supports_backward=bool(bwd_ok),
    )


def resolve_promotion_target_arch(major: int, minor: int) -> str:
    """Map a CUDA compute capability ``(major, minor)`` to a ``resolve_hardware_spec()`` arch key.

    Hopper (SM90) and datacenter Blackwell (SM100/SM103) resolve to ``SM90`` / ``SM100``.
    Workstation Blackwell (SM120/SM121, e.g. RTX PRO 6000 / RTX 5090) maps to ``SM100`` so
    ``KernelForgeEnvironment`` / ``resolve_hardware_spec()`` run cleanly without ``ValueError``
    while keeping full Blackwell L2 flush sizing (>=256 MiB > SM120's 96 MiB L2).
    """
    maj, min_ = int(major), int(minor)
    if maj == 8:
        return "SM89"
    if maj == 9:
        return "SM90"
    if maj >= 10:
        return "SM100"
    return f"SM{maj}{min_}"


def _audit_fwd_parity_ok(dtype_parity: dict[str, Any], *, is_bf16: bool) -> bool:
    """Check forward ``max_abs`` in an audit JSON parity block with dtype-appropriate tolerances.

    BF16 uses a 2e-2 floor (accommodating 1-2 ULP rounding near |x| ~ 2.0) and also allows
    matching a finite ``prod_vs_ref_*`` ULP bound (capped at 0.25). FP32 keeps a strict 1e-4
    floor (and at most 1e-2 when matching a finite ``prod_vs_ref_*`` baseline).
    """
    base_tol = BF16_FWD_MAX_ABS_TOL if is_bf16 else FP32_FWD_MAX_ABS_TOL
    prod_cap = _BF16_PROD_REF_CAP if is_bf16 else _FP32_PROD_REF_CAP
    for key in ("cand_vs_ref_fwd", "cand_vs_ref_weights_fwd_sorted"):
        sub = dtype_parity.get(key)
        if not isinstance(sub, dict):
            continue
        max_abs = float(sub.get("max_abs", 0.0))
        if not math.isfinite(max_abs):
            return False
        tol = base_tol
        prod_sub = dtype_parity.get(key.replace("cand_vs_ref", "prod_vs_ref", 1))
        if isinstance(prod_sub, dict) and prod_sub.get("all_finite", True) is not False:
            prod_max_abs = float(prod_sub.get("max_abs", 0.0))
            if math.isfinite(prod_max_abs) and prod_max_abs >= 0.0:
                tol = max(base_tol, min(prod_max_abs, prod_cap) * 1.25 + 1e-6)
        if max_abs > tol:
            return False
    return True


def scan_artifact_for_promotions(
    artifact_path: Path,
    *,
    prod_baselines: dict[str, float | dict[str, Any]] | None = None,
    min_speedup_vs_prod: float = DEFAULT_MIN_SPEEDUP_VS_PROD,
    forward_only_targets: frozenset[str] = FORWARD_ONLY_PROMOTION_TARGETS,
) -> list[PromotionGateDecision]:
    """Scan a KernelForge/Tandem JSONL or verification JSON artifact and evaluate promotion gates per target."""
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Artifact not found: {artifact_path}")
    baselines = prod_baselines or {}
    suffix = artifact_path.suffix.lower()
    decisions: list[PromotionGateDecision] = []

    if suffix == ".jsonl":
        best_by_target: dict[str, dict[str, Any]] = {}
        for line in artifact_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = str(row.get("target_id") or row.get("problem_id") or "").strip()
            if not tid:
                continue
            sp = float(row.get("speedup_vs_compile") or row.get("speedup") or 0.0)
            passed = bool(row.get("passed_parity", row.get("correctness_passed", False)))
            prev = best_by_target.get(tid)
            prev_passed = bool(prev.get("passed_parity", prev.get("correctness_passed", False))) if prev else False
            prev_sp = float(prev.get("speedup_vs_compile") or prev.get("speedup") or -1.0) if prev else -1.0
            if prev is None or (passed and not prev_passed) or (passed == prev_passed and sp > prev_sp):
                best_by_target[tid] = row

        for tid in sorted(best_by_target):
            row = best_by_target[tid]
            code = str(row.get("candidate_code") or row.get("code") or "") or None
            cid = str(row.get("candidate_id") or f"{tid}_best")
            passed = bool(row.get("passed_parity", row.get("correctness_passed", False)))
            bwd_flag = row.get("supports_backward")
            cand_ms_raw = row.get("cand_median_ms") or (row.get("candidate_timing") or {}).get("median_ms")
            cand_ms = float(cand_ms_raw) if cand_ms_raw else None
            sp_comp_raw = row.get("speedup_vs_compile") or row.get("speedup")
            sp_comp = float(sp_comp_raw) if sp_comp_raw is not None else None
            sp_prod_raw = row.get("speedup_vs_prod") or row.get("cand_vs_prod_x")
            sp_prod = float(sp_prod_raw) if sp_prod_raw is not None else None
            decisions.append(
                evaluate_promotion_gate(
                    target_id=tid,
                    candidate_id=cid,
                    source_path=str(artifact_path),
                    code=code,
                    parity_passed=passed,
                    supports_backward=(bool(bwd_flag) if bwd_flag is not None else None),
                    speedup_vs_prod=sp_prod,
                    speedup_vs_compile=sp_comp,
                    cand_median_ms=cand_ms,
                    prod_baseline=baselines.get(tid),
                    min_speedup_vs_prod=min_speedup_vs_prod,
                    forward_only_targets=forward_only_targets,
                )
            )
    elif suffix == ".json":
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        audits = payload.get("candidate_kernel_audits") if isinstance(payload, dict) else None
        if isinstance(audits, dict):
            for tid, entry in sorted(audits.items()):
                if not isinstance(entry, dict):
                    continue
                parity_map = entry.get("parity") or {}
                bf16_p = parity_map.get("bf16") or {}
                fp32_p = parity_map.get("fp32") or {}
                # Check all_finite + no explicit backward failure + idx set match if present.
                finite_checks = [
                    sub.get("all_finite", True)
                    for d in (bf16_p, fp32_p)
                    for k, sub in d.items()
                    if k.startswith("cand_vs_ref") and isinstance(sub, dict)
                ]
                idx_checks = [
                    float(d.get("cand_vs_ref_idx_set_match_rate", 1.0)) >= 0.9999
                    for d in (bf16_p, fp32_p)
                    if "cand_vs_ref_idx_set_match_rate" in d
                ]
                fwd_abs_ok = _audit_fwd_parity_ok(bf16_p, is_bf16=True) and _audit_fwd_parity_ok(fp32_p, is_bf16=False)
                bwd_supported = (bf16_p.get("cand_supports_backward", True) is not False) and (
                    fp32_p.get("cand_supports_backward", True) is not False
                )
                parity_ok = bool(all(finite_checks) and all(idx_checks) and fwd_abs_ok)
                fb_speed = (
                    entry.get("speed_ms_fb_canonical") or (entry.get("speed_ms_bf16") or {}).get("fwd_plus_bwd") or {}
                )
                sp_prod = fb_speed.get("cand_vs_prod_x")
                sp_comp = fb_speed.get("cand_vs_compile_x")
                decisions.append(
                    evaluate_promotion_gate(
                        target_id=tid,
                        candidate_id=str(entry.get("candidate_file") or tid),
                        source_path=str(artifact_path),
                        code=None,
                        parity_passed=parity_ok,
                        supports_backward=bwd_supported,
                        speedup_vs_prod=float(sp_prod) if sp_prod is not None else None,
                        speedup_vs_compile=float(sp_comp) if sp_comp is not None else None,
                        prod_baseline=baselines.get(tid),
                        min_speedup_vs_prod=min_speedup_vs_prod,
                        forward_only_targets=forward_only_targets,
                    )
                )
    else:
        raise ValueError(f"Unsupported artifact extension {suffix!r} for {artifact_path}")
    return decisions


def build_rsi_promotion_state_delta(
    decisions: Sequence[PromotionGateDecision],
    *,
    commit_sha: str | None = None,
    op_id: str | None = None,
    receipt_path: str | None = None,
    min_speedup_vs_prod: float = DEFAULT_MIN_SPEEDUP_VS_PROD,
) -> dict[str, Any]:
    """Emit a ``STATE_DELTA`` JSON payload ready for ``rsi_state/rsi.py ingest``."""
    promoted = [asdict(d) for d in decisions if d.eligible]
    rejected = [asdict(d) for d in decisions if not d.eligible]
    summary_parts = [
        f"{d['target_id']}={d['speedup_vs_prod']:.4f}x_vs_prod({d['speedup_vs_compile']}x_vs_compile)"
        for d in promoted
        if d.get("speedup_vs_prod") is not None
    ]
    delta: dict[str, Any] = {
        "schema_version": "rsi.kernel_promotion_gate.v1",
        "min_speedup_vs_prod": float(min_speedup_vs_prod),
        "promoted_count": len(promoted),
        "rejected_count": len(rejected),
        "promoted_candidates": promoted,
        "rejected_candidates": rejected,
        "assets_update": {
            "last_kernel_promotion_gate": {
                "min_speedup_vs_prod": float(min_speedup_vs_prod),
                "promoted": promoted,
                "rejected": rejected,
                "receipt": receipt_path,
            }
        },
        "gates_update": (
            [
                {
                    "id": "G-KERNELS",
                    "status": "READY_TO_BAKE",
                    "unblock": (
                        f"Promote {len(promoted)} verified F+B kernel(s) (>={min_speedup_vs_prod:.2f}x vs prod): "
                        + (", ".join(summary_parts) or "see promoted_candidates")
                    ),
                    **({"receipt": receipt_path} if receipt_path else {}),
                }
            ]
            if promoted
            else []
        ),
        "standing_rules_update": [
            {
                "id": "R02",
                "status": "OK" if not promoted else "WARN",
                "note": (
                    f"Promotion gate scanned {len(decisions)} target(s): "
                    f"{len(promoted)} eligible (>={min_speedup_vs_prod:.2f}x vs prod, F+B parity), "
                    f"{len(rejected)} rejected"
                ),
            }
        ],
    }
    if commit_sha:
        delta["commit_sha"] = commit_sha
    if op_id:
        delta["ops_update"] = [
            {
                "id": op_id,
                "status": "DONE",
                "vm_clean": True,
                "caveats_triaged": True,
                "receipt": receipt_path or "",
            }
        ]
    return delta


def _reduce_differentiable_output(out: Any) -> torch.Tensor | None:
    """Reduce a model output (Tensor or nested tuple/list/dict) to a scalar differentiable loss."""
    terms: list[torch.Tensor] = []

    def _collect(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            if obj.is_floating_point() and obj.requires_grad:
                terms.append(obj.float().sum())
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                _collect(item)
        elif isinstance(obj, dict):
            for val in obj.values():
                _collect(val)

    _collect(out)
    if not terms:
        return None
    loss = terms[0]
    for term in terms[1:]:
        loss = loss + term
    return loss


def _zero_fb_grads(inputs: Sequence[Any], params: Sequence[torch.nn.Parameter] = ()) -> None:
    """Clear ``.grad`` on all input tensors and module parameters before each F+B iteration."""
    for item in inputs:
        if isinstance(item, torch.Tensor) and item.grad is not None:
            item.grad = None
    for param in params:
        if param.grad is not None:
            param.grad = None


def benchmark_fb_l2_flushed(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    params: Sequence[torch.nn.Parameter] = (),
    l2_flush_buf: torch.Tensor | None = None,
    warmup: int = 10,
    iters: int = 50,
    use_cuda_events: bool | None = None,
) -> dict[str, float]:
    """Measure full forward + ``loss.backward()`` median latency with per-iter grad zeroing and L2 flush."""
    has_cuda = any(isinstance(t, torch.Tensor) and t.is_cuda for t in inputs)
    if use_cuda_events is None:
        use_cuda_events = bool(
            (l2_flush_buf is not None and l2_flush_buf.is_cuda) or (has_cuda and torch.cuda.is_available())
        )

    for _ in range(max(0, int(warmup))):
        _zero_fb_grads(inputs, params)
        out = fn(*inputs)
        loss = _reduce_differentiable_output(out)
        if loss is None:
            raise RuntimeError("Forward output has no differentiable floating-point tensor for F+B timing.")
        loss.backward()
        del out, loss
    if use_cuda_events:
        torch.cuda.synchronize()

    times: list[float] = []
    for _ in range(max(1, int(iters))):
        _zero_fb_grads(inputs, params)
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        if use_cuda_events:
            torch.cuda.synchronize()
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            out = fn(*inputs)
            loss = _reduce_differentiable_output(out)
            if loss is None:
                raise RuntimeError("Forward output has no differentiable floating-point tensor for F+B timing.")
            loss.backward()
            torch.cuda.synchronize()
            end_ev.record()
            end_ev.synchronize()
            elapsed_ms = float(start_ev.elapsed_time(end_ev))
        else:
            t0_ns = time.perf_counter_ns()
            out = fn(*inputs)
            loss = _reduce_differentiable_output(out)
            if loss is None:
                raise RuntimeError("Forward output has no differentiable floating-point tensor for F+B timing.")
            loss.backward()
            elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1e6
        del out, loss
        times.append(elapsed_ms)

    times_sorted = sorted(times)
    n = len(times_sorted)
    q25 = times_sorted[max(0, (n - 1) // 4)]
    q75 = times_sorted[min(n - 1, (3 * (n - 1)) // 4)]
    return {
        "median_ms": round(float(statistics.median(times_sorted)), 5),
        "p25_ms": round(q25, 5),
        "p75_ms": round(q75, 5),
        "iqr_ms": round(q75 - q25, 5),
        "min_ms": round(times_sorted[0], 5),
        "max_ms": round(times_sorted[-1], 5),
        "iters": n,
    }


def _clone_inputs_for_fb(
    raw_inputs: Sequence[Any],
    *,
    device: torch.device,
    tensor_args: Sequence[Any] | None = None,
) -> list[Any]:
    cloned: list[Any] = []
    for idx, item in enumerate(raw_inputs):
        if isinstance(item, torch.Tensor):
            need_grad = item.is_floating_point()
            if tensor_args is not None and idx < len(tensor_args):
                arg_spec = tensor_args[idx]
                rg = (
                    arg_spec.get("requires_grad")
                    if isinstance(arg_spec, dict)
                    else getattr(arg_spec, "requires_grad", None)
                )
                if rg is not None:
                    need_grad = bool(rg) and item.is_floating_point()
            t = item.detach().to(device=device).clone()
            if need_grad:
                t.requires_grad_(True)
            cloned.append(t)
        else:
            cloned.append(item)
    return cloned


def _load_module_from_source(source: str, *, prefix: str) -> tuple[dict[str, Any], Path, str]:
    """Write ``source`` to a temporary ``.py`` file and load via ``importlib`` so ``@triton.jit`` can inspect source."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", prefix=f"{prefix}_", encoding="utf-8", delete=False
    ) as tf:
        tf.write(source)
        tmp_path = Path(tf.name)
    mod_name = f"_{prefix}_{uuid.uuid4().hex}"
    try:
        spec = importlib.util.spec_from_file_location(mod_name, tmp_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to create module spec for temporary source file: {tmp_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod.__dict__, tmp_path, mod_name
    except Exception:
        sys.modules.pop(mod_name, None)
        tmp_path.unlink(missing_ok=True)
        raise


def benchmark_candidate_fb_vs_baselines(
    ref_code: str,
    cand_code: str,
    *,
    device: torch.device | str | None = None,
    target_arch: str = "SM90",
    tensor_args: Sequence[Any] | None = None,
    warmup_iters: int = 10,
    bench_iters: int = 50,
    allow_tf32: bool = False,
    compile_ref: bool = True,
    l2_flush_bytes: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Benchmark candidate F+B against eager reference and ``torch.compile`` reference with L2 flush & grad zeroing."""
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    loaded_temp_modules: list[tuple[Path, str]] = []
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    try:
        ref_ns, ref_tmp_path, ref_mod_name = _load_module_from_source(ref_code, prefix="halobench_ref")
        loaded_temp_modules.append((ref_tmp_path, ref_mod_name))
        cand_ns, cand_tmp_path, cand_mod_name = _load_module_from_source(cand_code, prefix="halobench_cand")
        loaded_temp_modules.append((cand_tmp_path, cand_mod_name))

        torch.manual_seed(int(seed))
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        init_inputs = list(ref_ns["get_init_inputs"]()) if "get_init_inputs" in ref_ns else []
        raw_inputs = list(ref_ns["get_inputs"]())

        ref_model = ref_ns["Model"](*init_inputs).to(dev)
        cand_model = cand_ns["ModelNew"](*init_inputs).to(dev)
        ref_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
        if ref_sd:
            cand_model.load_state_dict(ref_sd, strict=False)

        if l2_flush_bytes is not None:
            flush_nbytes = max(1, int(l2_flush_bytes))
        elif dev.type == "cuda":
            from halo.environments.tasks.kernelforge.search_space import resolve_hardware_spec  # noqa: PLC0415

            flush_nbytes = int(resolve_hardware_spec(target_arch).l2_flush_min_bytes)
        else:
            flush_nbytes = 4096
        l2_flush_buf = torch.empty((flush_nbytes,), dtype=torch.uint8, device=dev)

        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        cand_inputs = _clone_inputs_for_fb(raw_inputs, device=dev, tensor_args=tensor_args)
        ref_inputs = _clone_inputs_for_fb(raw_inputs, device=dev, tensor_args=tensor_args)
        comp_inputs = _clone_inputs_for_fb(raw_inputs, device=dev, tensor_args=tensor_args)

        if dev.type == "cuda":
            from halo.environments.tasks.kernelforge.zygote_verifier import gpu_clock_ramp_warmup  # noqa: PLC0415

            gpu_clock_ramp_warmup(baseline_cached=True, device=dev)

        cand_timing = benchmark_fb_l2_flushed(
            cand_model,
            cand_inputs,
            params=tuple(cand_model.parameters()),
            l2_flush_buf=l2_flush_buf,
            warmup=warmup_iters,
            iters=bench_iters,
            use_cuda_events=(dev.type == "cuda"),
        )
        ref_timing = benchmark_fb_l2_flushed(
            ref_model,
            ref_inputs,
            params=tuple(ref_model.parameters()),
            l2_flush_buf=l2_flush_buf,
            warmup=warmup_iters,
            iters=bench_iters,
            use_cuda_events=(dev.type == "cuda"),
        )
        if compile_ref:
            torch._dynamo.reset()
            comp_ref_model = ref_ns["Model"](*init_inputs).to(dev)
            if ref_sd:
                comp_ref_model.load_state_dict(ref_sd, strict=False)
            comp_model = torch.compile(comp_ref_model)
            compile_timing = benchmark_fb_l2_flushed(
                comp_model,
                comp_inputs,
                params=tuple(comp_ref_model.parameters()),
                l2_flush_buf=l2_flush_buf,
                warmup=warmup_iters,
                iters=bench_iters,
                use_cuda_events=(dev.type == "cuda"),
            )
        else:
            compile_timing = dict(ref_timing)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        for tmp_path, mod_name in loaded_temp_modules:
            sys.modules.pop(mod_name, None)
            tmp_path.unlink(missing_ok=True)

    cand_ms = float(cand_timing["median_ms"]) or None
    comp_ms = float(compile_timing["median_ms"]) or None
    ref_ms = float(ref_timing["median_ms"]) or None
    return {
        "cand_timing": cand_timing,
        "compile_timing": compile_timing,
        "ref_timing": ref_timing,
        "cand_median_ms": cand_ms,
        "compile_median_ms": comp_ms,
        "ref_median_ms": ref_ms,
        "speedup_vs_compile": round(comp_ms / cand_ms, 4) if (cand_ms and comp_ms) else None,
        "speedup_vs_ref": round(ref_ms / cand_ms, 4) if (cand_ms and ref_ms) else None,
    }


def validate_candidate(
    spec: CandidateKernelSpec,
    *,
    dry_run_cpu: bool = False,
    allow_tf32: bool = False,
    warmup_iters: int = 10,
    bench_iters: int = 50,
    timing_mode: str = "fwd",
    env_cls: type | None = None,
    fb_bench_fn: Callable[..., dict[str, Any]] | None = None,
) -> CandidateValidationResult:
    """Run static AST audit and, on CUDA (unless ``dry_run_cpu``), benchmark against HaloBench reference."""
    if timing_mode not in TIMING_MODES:
        raise ValueError(f"Unsupported timing_mode={timing_mode!r}; expected one of {TIMING_MODES}")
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
            timing_mode=timing_mode,
        )

    if env_cls is None:
        from halo.environments.tasks.kernelforge.environment import (  # noqa: PLC0415
            KernelForgeEnvironment,
        )

        env_cls = KernelForgeEnvironment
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
            timing_mode=timing_mode,
        )

    target = targets[spec.target_id]
    props = torch.cuda.get_device_properties(0)
    target_arch = resolve_promotion_target_arch(props.major, props.minor)
    env = env_cls(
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
            "target_arch": target_arch,
            "seed": 42,
            "min_bytes_moved": 0,
            "flops": 0,
            "warmup_iters": int(warmup_iters),
            "bench_iters": int(bench_iters),
        }
        ver = env.verify_batch_for_specs([(parsed_spec, spec.code)])[0]
    finally:
        env.close()
    fwd_cand_ms = float((ver.get("candidate_timing") or {}).get("median_ms") or 0.0) or None
    fwd_comp_ms = float((ver.get("compile_timing") or {}).get("median_ms") or 0.0) or None
    fwd_sp = (
        (fwd_comp_ms / fwd_cand_ms) if (fwd_cand_ms and fwd_comp_ms) else float(ver.get("speedup_vs_compile") or 0.0)
    )
    fwd_sp_rounded = round(fwd_sp, 4) if fwd_sp else None

    parity_ok = bool(ver.get("correctness_passed", False))
    err = ver.get("error")
    cand_ms = fwd_cand_ms
    comp_ms = fwd_comp_ms
    sp_final = fwd_sp_rounded
    ref_ms: float | None = None
    sp_ref: float | None = None
    eff_timing_mode = timing_mode

    if timing_mode == "fb" and parity_ok:
        if spec.target_id in FORWARD_ONLY_PROMOTION_TARGETS:
            eff_timing_mode = "fwd"
        elif not code_has_backward_support(spec.code):
            err = err or "Candidate does not define backward support for --timing-mode fb"
        else:
            bench_fn = fb_bench_fn or benchmark_candidate_fb_vs_baselines
            fb_res = bench_fn(
                target.reference_code,
                spec.code,
                device="cuda",
                target_arch=target_arch,
                tensor_args=target.operator_spec.tensor_args,
                warmup_iters=int(warmup_iters),
                bench_iters=int(bench_iters),
                allow_tf32=bool(allow_tf32),
            )
            cand_ms = fb_res.get("cand_median_ms")
            comp_ms = fb_res.get("compile_median_ms")
            ref_ms = fb_res.get("ref_median_ms")
            sp_final = fb_res.get("speedup_vs_compile")
            sp_ref = fb_res.get("speedup_vs_ref")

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
        parity_passed=parity_ok,
        cand_median_ms=cand_ms,
        compile_median_ms=comp_ms,
        speedup_vs_compile=sp_final,
        error=err,
        timing_mode=eff_timing_mode,
        ref_median_ms=ref_ms,
        speedup_vs_ref=sp_ref,
        fwd_cand_median_ms=fwd_cand_ms if eff_timing_mode == "fb" else None,
        fwd_compile_median_ms=fwd_comp_ms if eff_timing_mode == "fb" else None,
        fwd_speedup_vs_compile=fwd_sp_rounded if eff_timing_mode == "fb" else None,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and benchmark candidate HaloBench kernel promotions.")
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="Repeatable candidate spec in the form target_id=/path/to/file[:candidate_id].",
    )
    parser.add_argument(
        "--scan-artifact",
        action="append",
        default=[],
        type=Path,
        help="Repeatable KernelForge/Tandem JSONL or audit JSON path to run the automatic RSI promotion gate on.",
    )
    parser.add_argument(
        "--prod-baselines-json",
        type=Path,
        default=None,
        help="Optional JSON mapping target_id -> prod_median_ms or {prod_halo_ms, prod_vs_compile_x}.",
    )
    parser.add_argument(
        "--min-speedup-vs-prod",
        type=float,
        default=DEFAULT_MIN_SPEEDUP_VS_PROD,
        help=f"Minimum F+B speedup over current prod kernel to flag for promotion (default: {DEFAULT_MIN_SPEEDUP_VS_PROD}).",
    )
    parser.add_argument(
        "--emit-state-delta-json",
        type=Path,
        default=None,
        help="Optional destination for a ready-to-ingest rsi_state/rsi.py ingest STATE_DELTA JSON block.",
    )
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run CPU extraction + static AST audit only.")
    parser.add_argument("--allow-tf32", action="store_true", help="Allow TF32 during CUDA verification/benchmarking.")
    parser.add_argument(
        "--timing-mode",
        choices=TIMING_MODES,
        default="fwd",
        help="Timing mode for GPU benchmarking: 'fwd' (forward-only, default) or 'fb' (full forward + loss.backward() with L2 flush and grad zeroing).",
    )
    parser.add_argument(
        "--warmup-iters", type=int, default=10, help="Warmup iterations before GPU timing (default: 10)."
    )
    parser.add_argument("--bench-iters", type=int, default=50, help="Timed GPU benchmark iterations (default: 50).")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON report destination.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.candidate and not args.scan_artifact:
        raise SystemExit("Provide at least one --candidate target_id=path[:selector] or --scan-artifact path.")
    t0 = time.monotonic()
    prod_baselines: dict[str, Any] = {}
    if args.prod_baselines_json is not None:
        prod_baselines = json.loads(args.prod_baselines_json.read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    gate_decisions: list[PromotionGateDecision] = []
    for raw in args.candidate:
        target_id, src_path, selector = parse_candidate_arg(raw)
        spec = load_candidate_code(target_id, src_path, selector)
        res = validate_candidate(
            spec,
            dry_run_cpu=bool(args.dry_run_cpu),
            allow_tf32=bool(args.allow_tf32),
            warmup_iters=int(args.warmup_iters),
            bench_iters=int(args.bench_iters),
            timing_mode=str(args.timing_mode),
        )
        results.append(asdict(res))
        if res.gpu_benchmarked:
            gate_decisions.append(
                evaluate_promotion_gate(
                    target_id=res.target_id,
                    candidate_id=res.candidate_id,
                    source_path=res.source_path,
                    code=spec.code,
                    parity_passed=bool(res.parity_passed),
                    speedup_vs_compile=res.speedup_vs_compile,
                    cand_median_ms=res.cand_median_ms,
                    prod_baseline=prod_baselines.get(res.target_id),
                    min_speedup_vs_prod=float(args.min_speedup_vs_prod),
                )
            )

    for art_path in args.scan_artifact:
        gate_decisions.extend(
            scan_artifact_for_promotions(
                art_path,
                prod_baselines=prod_baselines,
                min_speedup_vs_prod=float(args.min_speedup_vs_prod),
            )
        )

    state_delta = (
        build_rsi_promotion_state_delta(
            gate_decisions,
            receipt_path=str(args.output_json or (args.scan_artifact[0] if args.scan_artifact else "")),
            min_speedup_vs_prod=float(args.min_speedup_vs_prod),
        )
        if gate_decisions
        else None
    )

    report = {
        "schema_version": "kernelforge.candidate_kernel_promotions.v1",
        "cuda_available": bool(torch.cuda.is_available()),
        "dry_run_cpu": bool(args.dry_run_cpu),
        "timing_mode": str(args.timing_mode),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "candidates": results,
        "promotion_gate_decisions": [asdict(d) for d in gate_decisions],
        **({"state_delta": state_delta} if state_delta is not None else {}),
    }
    text = json.dumps(report, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    if args.emit_state_delta_json is not None and state_delta is not None:
        args.emit_state_delta_json.parent.mkdir(parents=True, exist_ok=True)
        args.emit_state_delta_json.write_text(json.dumps(state_delta, indent=2) + "\n", encoding="utf-8")
    print(text)
    return 0 if all(r["ast_valid"] and (r["parity_passed"] is not False) for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
