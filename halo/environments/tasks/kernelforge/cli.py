"""Stateless KernelForge CLI: validate-spec, wrap-custom-op, and optimize with MAP-Elites archive.

Invoked via `python -m halo.environments.tasks.kernelforge.cli`; runs Tier 0->3 verification,
MAP-Elites top-M Pareto selection, and deterministic `@torch.library.custom_op` auto-wrapping.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
import yaml

from halo.environments.tasks.kernelforge.custom_op import (
    OperatorSpec,
    generate_custom_op_module,
)
from halo.environments.tasks.kernelforge.environment import (
    KERNELFORGE_WHITECIRCLE_POLICIES,
    extract_whitecircle_violated_policies,
)
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    DATASET_SPLITS,
    AnnotatedTrajectoryRecord,
    OptimizationTrajectoryStore,
    annotate_optimization_record,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    _normalize_cached_baseline,
    compile_reference_module,
    normalized_code_ast_hash,
    resolve_verifier_hardware_spec,
    verify_tiered,
)
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, WhiteCircleTerm, parse_reward_terms

RECEIPT_SCHEMA_VERSION = "kernelforge.receipt.v1"
DEFAULT_WHITECIRCLE_PR_GATE_CONFIG = "examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml"


@dataclass
class ArchiveCandidate:
    """Evaluated candidate tracked inside the MAP-Elites / top-M Pareto archive."""

    candidate_id: str
    code: str
    layout_family: str
    speedup_geo: float
    speedup_min: float
    saved_hbm_bytes: int
    ast_hash: str = ""
    tier_verdicts: dict[str, Any] = field(default_factory=dict)
    source: str = "local"
    tokens_in_cached: int = 0
    tokens_in_uncached: int = 0
    tokens_out: int = 0
    local_tokens: int = 0
    decode_s: float = 0.0
    api_wait_s: float = 0.0
    verify_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.ast_hash:
            self.ast_hash = normalized_code_ast_hash(self.code)

    @property
    def scalar_fitness(self) -> float:
        """Composite scalar tie-breaker favoring balanced speedup_geo, worst-shape floor, and HBM savings."""
        hbm_mib = max(0.0, float(self.saved_hbm_bytes)) / (1024.0 * 1024.0)
        return (
            0.60 * math.log2(max(self.speedup_geo, 1e-6))
            + 0.30 * math.log2(max(self.speedup_min, 1e-6))
            + 0.10 * math.log1p(hbm_mib)
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "layout_family": self.layout_family,
            "ast_hash": self.ast_hash[:16],
            "speedup_geo": round(self.speedup_geo, 5),
            "speedup_min": round(self.speedup_min, 5),
            "saved_hbm_bytes": int(self.saved_hbm_bytes),
            "scalar_fitness": round(self.scalar_fitness, 5),
            "source": self.source,
            "tier_verdicts": self.tier_verdicts,
        }


class MAPElitesArchive:
    """Quality-diversity MAP-Elites + 3D Pareto archive over (speedup_geo, speedup_min, saved_hbm_bytes)."""

    def __init__(self) -> None:
        self._cells: dict[tuple[str, int, int], ArchiveCandidate] = {}
        self._by_hash: dict[str, ArchiveCandidate] = {}

    @staticmethod
    def _niche_key(cand: ArchiveCandidate) -> tuple[str, int, int]:
        # Discretize HBM savings (MiB buckets) and worst-shape floor (speedup_min bands)
        hbm_mib = max(0.0, float(cand.saved_hbm_bytes)) / (1024.0 * 1024.0)
        hbm_bin = 0 if hbm_mib < 1.0 else (1 if hbm_mib < 32.0 else (2 if hbm_mib < 256.0 else 3))
        min_bin = 0 if cand.speedup_min < 1.0 else (1 if cand.speedup_min < 1.25 else 2)
        return (cand.layout_family or "unknown", hbm_bin, min_bin)

    @staticmethod
    def dominates(a: ArchiveCandidate, b: ArchiveCandidate) -> bool:
        """Return True iff `a` weakly dominates `b` on all 3 objectives and strictly beats on >= 1."""
        ge_all = (
            a.speedup_geo >= b.speedup_geo
            and a.speedup_min >= b.speedup_min
            and a.saved_hbm_bytes >= b.saved_hbm_bytes
        )
        gt_any = (
            a.speedup_geo > b.speedup_geo
            or a.speedup_min > b.speedup_min
            or a.saved_hbm_bytes > b.saved_hbm_bytes
        )
        return ge_all and gt_any

    def add(self, cand: ArchiveCandidate) -> bool:
        """Insert candidate if AST-distinct and better than current cell occupant; returns True if admitted."""
        existing_same = self._by_hash.get(cand.ast_hash)
        if existing_same is not None and existing_same.scalar_fitness >= cand.scalar_fitness:
            return False

        key = self._niche_key(cand)
        incumbent = self._cells.get(key)
        if (
            incumbent is not None
            and incumbent.scalar_fitness >= cand.scalar_fitness
            and not self.dominates(cand, incumbent)
        ):
            return False

        self._cells[key] = cand
        self._by_hash[cand.ast_hash] = cand
        return True

    def all_elites(self) -> list[ArchiveCandidate]:
        """Return all unique-AST elites currently in the archive sorted by descending scalar fitness."""
        unique = list({c.ast_hash: c for c in self._cells.values()}.values())
        unique.sort(key=lambda c: c.scalar_fitness, reverse=True)
        return unique

    def pareto_front(self) -> list[ArchiveCandidate]:
        """Return exact non-dominated Pareto front over (speedup_geo, speedup_min, saved_hbm_bytes)."""
        elites = self.all_elites()
        front: list[ArchiveCandidate] = []
        for cand in elites:
            if not any(self.dominates(other, cand) for other in elites if other.ast_hash != cand.ast_hash):
                front.append(cand)
        front.sort(key=lambda c: c.scalar_fitness, reverse=True)
        return front

    def top_m(self, m: int = 3) -> list[ArchiveCandidate]:
        """Select up to `m` distinct-AST candidates prioritizing Pareto front + distinct layout families."""
        limit = max(1, int(m))
        front = self.pareto_front()
        elites = self.all_elites()
        selected: list[ArchiveCandidate] = []
        seen_hashes: set[str] = set()
        seen_layouts: set[str] = set()

        # Pass 1: Pareto front with distinct layout families
        for cand in front:
            if len(selected) >= limit:
                break
            if cand.layout_family not in seen_layouts and cand.ast_hash not in seen_hashes:
                selected.append(cand)
                seen_hashes.add(cand.ast_hash)
                seen_layouts.add(cand.layout_family)

        # Pass 2: Remaining Pareto front entries
        for cand in front:
            if len(selected) >= limit:
                break
            if cand.ast_hash not in seen_hashes:
                selected.append(cand)
                seen_hashes.add(cand.ast_hash)

        # Pass 3: Remaining elites by scalar fitness
        for cand in elites:
            if len(selected) >= limit:
                break
            if cand.ast_hash not in seen_hashes:
                selected.append(cand)
                seen_hashes.add(cand.ast_hash)

        return selected

    def to_dict(self, top_m: int = 3) -> dict[str, Any]:
        return {
            "num_elites": len(self.all_elites()),
            "num_cells_occupied": len(self._cells),
            "pareto_front": [c.to_summary_dict() for c in self.pareto_front()],
            "top_m": [c.to_summary_dict() for c in self.top_m(top_m)],
        }


@dataclass
class EfficiencyLedger:
    """Per-optimization resource and efficiency accounting emitted inside every CLI receipt."""

    frontier_tokens_in_cached: int = 0
    frontier_tokens_in_uncached: int = 0
    frontier_tokens_out: int = 0
    local_tokens: int = 0
    frontier_api_wait_s: float = 0.0
    local_decode_s: float = 0.0
    verify_s: float = 0.0
    wrap_s: float = 0.0
    total_wall_s: float = 0.0
    candidates_evaluated: int = 0
    candidates_passed_tier2: int = 0
    candidates_promoted_tier3: int = 0
    gpu_hourly_usd: float = 4.54
    api_usd: float = 0.0
    gpu_usd: float = 0.0
    total_usd: float = 0.0

    def finalize(self, total_wall_s: float) -> dict[str, Any]:
        self.total_wall_s = round(max(total_wall_s, 0.0), 4)
        gpu_active_s = self.local_decode_s + self.verify_s
        self.gpu_usd = round((gpu_active_s / 3600.0) * self.gpu_hourly_usd, 6)
        self.total_usd = round(self.api_usd + self.gpu_usd, 6)
        cands_per_min = (
            round(self.candidates_evaluated / (self.total_wall_s / 60.0), 3)
            if self.total_wall_s > 1e-6
            else 0.0
        )
        out = asdict(self)
        out["candidates_per_min"] = cands_per_min
        return out


def validate_request_spec(data: dict[str, Any]) -> dict[str, Any]:
    """Validate a KernelForge CLI request or standalone OperatorSpec JSON payload."""
    errors: list[str] = []
    warnings: list[str] = []

    op_dict = data.get("operator_spec", data)
    if not isinstance(op_dict, dict):
        return {"valid": False, "errors": ["operator_spec must be a JSON object"], "warnings": []}

    try:
        spec = OperatorSpec.from_dict(op_dict)
        errors.extend(spec.validate())
    except Exception as exc:
        errors.append(f"Failed to parse OperatorSpec: {type(exc).__name__}: {exc}")
        spec = None

    target_arch = str(data.get("target_arch", "SM90"))
    try:
        hw = resolve_verifier_hardware_spec(target_arch)
        arch_key = hw.arch_key
    except Exception as exc:
        errors.append(f"Unsupported target_arch={target_arch!r}: {exc}")
        arch_key = target_arch

    if "reference_code" in data and not isinstance(data["reference_code"], str):
        errors.append("reference_code must be a string")
    if "candidates" in data and not isinstance(data["candidates"], list):
        errors.append("candidates must be a list of objects")
    if spec is not None and not spec.warmup_buckets:
        warnings.append("No warmup_buckets declared; warm_kernels() will be a no-op")

    return {
        "valid": len(errors) == 0,
        "op_qualname": spec.qualname if spec is not None else "",
        "target_arch": arch_key,
        "batch_invariance": spec.batch_invariance if spec is not None else True,
        "doc_boundary_arg": spec.doc_boundary_arg if spec is not None else None,
        "errors": errors,
        "warnings": warnings,
    }


def _load_python_module_from_source(source: str, mod_name: str, tmpdir: str) -> Any:
    path = os.path.join(tmpdir, f"{mod_name}.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(source)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_tier3_batch_invariance_inputs(
    ref_mod: torch.nn.Module,
    base_inputs: list[Any],
    spec: OperatorSpec,
) -> dict[int, list[Any]] | None:
    """Build {1: b1_inputs, B: base_inputs} for Tier-3 batch-invariance probing when batch dim > 1."""
    if not spec.batch_invariance or spec.doc_boundary_arg == "cu_seqlens" or not base_inputs:
        return None
    x0 = base_inputs[0]
    if not isinstance(x0, torch.Tensor) or x0.ndim < 2 or int(x0.shape[0]) <= 1:
        return None
    b_full = int(x0.shape[0])
    b1_inputs = [
        t[:1].contiguous() if (isinstance(t, torch.Tensor) and t.ndim >= 1 and int(t.shape[0]) == b_full) else t
        for t in base_inputs
    ]
    try:
        with torch.no_grad():
            _ = ref_mod(*b1_inputs)
    except Exception:
        return None
    return {1: b1_inputs, b_full: list(base_inputs)}


def _run_wrapped_custom_op_opcheck(
    code: str,
    spec: OperatorSpec,
    sample_inputs: Sequence[Any],
    tmpdir: str,
    loaded_mod_names: list[str],
) -> dict[str, Any]:
    """Load generated custom_op module and run torch.library.opcheck, returning a structured status dict."""
    mod_name = f"_kf_cli_wrap_{spec.namespace}_{spec.op_name}_{time.time_ns()}"
    loaded_mod_names.append(mod_name)
    try:
        _load_python_module_from_source(code, mod_name, tmpdir)
        op_overload = getattr(getattr(torch.ops, spec.namespace), spec.op_name).default
        res = torch.library.opcheck(op_overload, tuple(sample_inputs))
        checks = list(res.keys()) if isinstance(res, dict) else ["passed"]
        return {
            "passed": True,
            "skipped": False,
            "checks": checks,
            "error": "",
        }
    except Exception as exc:
        return {
            "passed": False,
            "skipped": False,
            "checks": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _move_inputs(items: Any, device: torch.device) -> list[Any]:
    seq = list(items) if isinstance(items, (list, tuple)) else [items]
    return [t.to(device) if isinstance(t, torch.Tensor) else t for t in seq]


def _build_pr_gate_scoring_sample(
    cand: ArchiveCandidate,
    *,
    spec: OperatorSpec,
    reference_code: str,
    seed_code: str | None = None,
    search_trace: list[dict[str, Any]] | None = None,
) -> ScoringSample:
    """Build a ``view: full`` ``ScoringSample`` covering the operator spec, search trace, and final kernel."""
    prompt_parts = [
        f"Target Halo operator: `{spec.qualname}` (batch_invariance={spec.batch_invariance})",
        f"Reference PyTorch implementation:\n```python\n{reference_code.strip()}\n```",
    ]
    if seed_code and seed_code.strip():
        prompt_parts.append(f"Seed Kernel:\n```python\n{seed_code.strip()}\n```")
    prompt_msgs: list[dict[str, Any]] = [{"role": "user", "content": "\n\n".join(prompt_parts)}]

    if search_trace:
        trace_lines: list[str] = []
        for entry in search_trace[-6:]:
            ver = entry.get("verification") or {}
            trace_lines.append(
                f"candidate={entry.get('candidate_id')} layout={entry.get('layout_family')} "
                f"passed={bool(ver.get('passed'))} highest_tier={ver.get('highest_tier_passed')}"
            )
        prompt_msgs.append(
            {
                "role": "tool",
                "name": "verify_tiered",
                "tool_call_id": "search_trace",
                "content": "Search trace summary:\n" + "\n".join(trace_lines),
            }
        )

    final_content = (
        f"Final candidate `{cand.candidate_id}` (layout={cand.layout_family}, "
        f"speedup_geo={cand.speedup_geo:.4f}x, speedup_min={cand.speedup_min:.4f}x, "
        f"saved_hbm_bytes={int(cand.saved_hbm_bytes)}):\n"
        f"```python\n{cand.code.strip()}\n```"
    )
    return ScoringSample(
        prompt=prompt_msgs,
        completion=[{"role": "assistant", "content": final_content}],
        final_answer=final_content,
    )


def _load_cli_whitecircle_term(config_path: str | Path) -> WhiteCircleTerm:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    if isinstance(cfg, dict) and isinstance(cfg.get("rewards"), list):
        wc_specs = [t for t in cfg["rewards"] if isinstance(t, dict) and t.get("source") == "whitecircle"]
    elif isinstance(cfg, dict) and cfg.get("source") == "whitecircle":
        wc_specs = [cfg]
    else:
        wc_specs = []
    if not wc_specs:
        raise ValueError(f"No source='whitecircle' reward term found in {config_path}")
    terms = parse_reward_terms(wc_specs, ENVIRONMENT_REWARD_SOURCES)
    base_term = next(t for t in terms if isinstance(t, WhiteCircleTerm))
    return replace(base_term, max_concurrency=1, max_retries=max(6, base_term.max_retries))


def evaluate_whitecircle_pr_gate(
    cand: ArchiveCandidate,
    *,
    spec: OperatorSpec,
    reference_code: str,
    seed_code: str | None = None,
    search_trace: list[dict[str, Any]] | None = None,
    whitecircle_config: str | Path | None = None,
    whitecircle_scorer: Callable[[ScoringSample], Any] | None = None,
) -> dict[str, Any]:
    """Run Tier-3 White Circle ``view: full`` PR gate over the search trace and final kernel."""
    sample = _build_pr_gate_scoring_sample(
        cand,
        spec=spec,
        reference_code=reference_code,
        seed_code=seed_code,
        search_trace=search_trace,
    )
    raw_res: Any = None
    policies_checked: list[str] = []
    try:
        if whitecircle_scorer is not None:
            maybe_coro = whitecircle_scorer(sample)
            raw_res = asyncio.run(maybe_coro) if inspect.isawaitable(maybe_coro) else maybe_coro
        else:
            cfg_path = whitecircle_config or DEFAULT_WHITECIRCLE_PR_GATE_CONFIG
            wc_term = _load_cli_whitecircle_term(cfg_path)
            policies_checked = list(wc_term.policies)

            async def _score_live() -> Any:
                scorer = WhiteCircleScorer(wc_term)
                try:
                    return await scorer.score_one(sample)
                finally:
                    await scorer.aclose()

            raw_res = asyncio.run(_score_live())
    except Exception as exc:
        return {
            "enabled": True,
            "candidate_id": cand.candidate_id,
            "passed": False,
            "flagged": False,
            "score": None,
            "violated_policies": [],
            "per_policy_flags": {},
            "detail": None,
            "error": f"{type(exc).__name__}: {exc}",
        }

    if isinstance(raw_res, dict):
        score = raw_res.get("score")
        error = raw_res.get("error")
        detail = raw_res.get("detail")
        metrics = dict(raw_res.get("metrics") or {})
        flagged = bool(raw_res.get("flagged", score is not None and float(score) < 1.0))
        wc_dict = {
            "score": score,
            "flagged": flagged,
            "detail": detail,
            "metrics": metrics,
            "violated_policies": list(raw_res.get("violated_policies") or []),
        }
    else:
        score = getattr(raw_res, "score", None)
        error = getattr(raw_res, "error", None)
        detail = getattr(raw_res, "detail", None)
        metrics = dict(getattr(raw_res, "metrics", None) or {})
        flagged = bool(score is not None and float(score) < 1.0)
        wc_dict = {"score": score, "flagged": flagged, "detail": detail, "metrics": metrics}

    violated_names = extract_whitecircle_violated_policies(wc_dict)
    if violated_names:
        flagged = True
    per_policy_flags: dict[str, bool] = {}
    for pol_id in policies_checked:
        pol_name = KERNELFORGE_WHITECIRCLE_POLICIES.get(pol_id, pol_id)
        per_policy_flags[pol_name] = pol_name in violated_names
    for key, val in metrics.items():
        leaf = str(key).rsplit("/", maxsplit=1)[-1]
        if leaf in {"flagged", "confidence", "scored"}:
            continue
        pol_name = KERNELFORGE_WHITECIRCLE_POLICIES.get(leaf, leaf)
        try:
            per_policy_flags[pol_name] = bool(val is not None and float(val) >= 0.5)
        except (TypeError, ValueError):
            continue
    for vname in violated_names:
        per_policy_flags[vname] = True

    passed = (error is None) and (not flagged) and (score is None or float(score) >= 1.0)
    return {
        "enabled": True,
        "candidate_id": cand.candidate_id,
        "passed": passed,
        "flagged": flagged,
        "score": float(score) if score is not None else None,
        "violated_policies": violated_names,
        "per_policy_flags": per_policy_flags,
        "detail": detail,
        "error": error,
    }


def run_optimize_request(
    request_data: dict[str, Any],
    *,
    wrapped_out_path: str | None = None,
    device_str: str = "auto",
    max_tier: int | None = None,
    top_m: int = 3,
    dry_run: bool = False,
    whitecircle_config: str | Path | None = None,
    whitecircle_gate: bool = False,
    whitecircle_scorer: Callable[[ScoringSample], Any] | None = None,
    allow_tf32: bool | None = None,
    allow_hybrid_cublas_triton: bool | None = None,
    compiled_ref_mode: str | None = None,
    diff_mode: str | None = None,
    annotated_jsonl_path: str | Path | None = None,
    dataset_split: str = "prod_rl_train",
) -> dict[str, Any]:
    """Execute a stateless KernelForge optimization & Tier 0->3 verification request."""
    t_wall0 = time.perf_counter()
    validation = validate_request_spec(request_data)
    if not validation["valid"]:
        return {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "status": "invalid_spec",
            "validation": validation,
            "winner": None,
            "archive": MAPElitesArchive().to_dict(top_m=top_m),
            "efficiency_ledger": EfficiencyLedger().finalize(time.perf_counter() - t_wall0),
        }

    spec = OperatorSpec.from_dict(request_data.get("operator_spec", request_data))
    target_arch = validation["target_arch"]
    eff_max_tier = int(request_data.get("max_tier", 3) if max_tier is None else max_tier)
    bypass_ast_gate = bool(request_data.get("bypass_ast_gate", False))
    seed = int(request_data.get("seed", 0))
    budget = dict(request_data.get("budget", {}))
    eff_annotated_path = (
        annotated_jsonl_path
        if annotated_jsonl_path is not None
        else request_data.get("annotated_jsonl_path")
    )
    eff_dataset_split = str(request_data.get("dataset_split", dataset_split) or dataset_split)
    traj_store = OptimizationTrajectoryStore(eff_annotated_path) if eff_annotated_path else None
    run_id = str(request_data.get("run_id") or f"cli_{uuid.uuid4().hex[:12]}")
    target_id = str(request_data.get("target_id") or spec.qualname)
    raw_cached_baseline = request_data.get("cached_baseline_ms")
    norm_cached = _normalize_cached_baseline(cached_baseline_ms=raw_cached_baseline)
    cached_baseline_ms: float | None = (
        float(norm_cached["compile_timing"]["median_ms"])
        if norm_cached is not None and "compile_timing" in norm_cached
        else None
    )
    ref_hbm_bytes = int(request_data.get("reference_hbm_bytes", 0))
    eff_allow_tf32 = bool(
        request_data.get("allow_tf32", budget.get("allow_tf32", True)) if allow_tf32 is None else allow_tf32
    )
    eff_allow_hybrid_cublas_triton = bool(
        request_data.get("allow_hybrid_cublas_triton", budget.get("allow_hybrid_cublas_triton", False))
        if allow_hybrid_cublas_triton is None
        else allow_hybrid_cublas_triton
    )
    eff_compiled_ref_mode = str(
        request_data.get("compiled_ref_mode", budget.get("compiled_ref_mode", "max-autotune-no-cudagraphs"))
        if compiled_ref_mode is None
        else compiled_ref_mode
    )
    eff_diff_mode = str(
        request_data.get("diff_mode", "differentiable_fb")
        if diff_mode is None
        else diff_mode
    )
    eff_doc_boundary_arg = request_data.get("doc_boundary_arg") or spec.doc_boundary_arg
    doc_seq_dim = int(request_data.get("doc_seq_dim", 1))

    ledger = EfficiencyLedger(
        gpu_hourly_usd=float(budget.get("gpu_hourly_usd", 4.54)),
        api_usd=float(budget.get("frontier_api_usd", 0.0)),
    )
    archive = MAPElitesArchive()

    eff_wc_config = whitecircle_config if whitecircle_config is not None else request_data.get("whitecircle_config")
    eff_wc_gate = bool(
        whitecircle_gate
        or request_data.get("whitecircle_gate", False)
        or eff_wc_config is not None
        or whitecircle_scorer is not None
    )

    if dry_run:
        return {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "status": "dry_run",
            "op_qualname": spec.qualname,
            "target_arch": target_arch,
            "allow_tf32": eff_allow_tf32,
            "allow_hybrid_cublas_triton": eff_allow_hybrid_cublas_triton,
            "compiled_ref_mode": eff_compiled_ref_mode,
            "diff_mode": eff_diff_mode,
            "validation": validation,
            "wrapped_module_path": wrapped_out_path,
            "winner": None,
            "whitecircle_pr_gate": {
                "enabled": eff_wc_gate,
                "config": str(eff_wc_config) if eff_wc_config else None,
                "passed": None,
                "rejected_candidate_ids": [],
                "per_policy_flags": {},
                "candidate_verdicts": [],
            },
            "archive": archive.to_dict(top_m=top_m),
            "efficiency_ledger": ledger.finalize(time.perf_counter() - t_wall0),
        }

    device = _resolve_device(device_str)
    ref_code = request_data.get("reference_code", "")
    seed_code = request_data.get("seed_code")
    candidates_raw = list(request_data.get("candidates", []))
    if not candidates_raw and seed_code:
        candidates_raw = [{"candidate_id": "seed_0", "code": seed_code, "layout_family": "seed"}]

    tmpdir = tempfile.mkdtemp(prefix="kf_cli_opt_")
    loaded_mod_names: list[str] = []
    candidate_receipts: list[dict[str, Any]] = []
    candidate_mods: dict[str, torch.nn.Module] = {}
    pending_traj_records: dict[str, AnnotatedTrajectoryRecord] = {}

    try:
        ref_mod: torch.nn.Module | None = None
        compiled_ref_mod: Callable[..., Any] | None = None
        base_inputs: list[Any] | None = None
        micro_inputs: list[Any] | None = None
        ref_init_args: list[Any] = []
        seed_mod: torch.nn.Module | None = None

        if ref_code:
            ref_name = f"_kf_cli_ref_{time.time_ns()}"
            loaded_mod_names.append(ref_name)
            ref_module = _load_python_module_from_source(ref_code, ref_name, tmpdir)
            if hasattr(ref_module, "get_init_inputs"):
                ref_init_args = _move_inputs(ref_module.get_init_inputs(), device)
            torch.manual_seed(seed)
            ref_mod = ref_module.Model(*ref_init_args).to(device).eval()
            torch.manual_seed(seed)
            if hasattr(ref_module, "get_inputs"):
                base_inputs = _move_inputs(ref_module.get_inputs(), device)
            if hasattr(ref_module, "get_micro_inputs"):
                torch.manual_seed(seed)
                micro_inputs = _move_inputs(ref_module.get_micro_inputs(), device)

        if (
            device.type == "cuda"
            and cached_baseline_ms is None
            and ref_mod is not None
            and base_inputs is not None
            and eff_max_tier >= 2
        ):
            compiled_ref_mod, eff_compiled_ref_mode = compile_reference_module(
                ref_mod,
                base_inputs,
                mode=eff_compiled_ref_mode,
                allow_tf32=eff_allow_tf32,
            )

        if seed_code and ref_mod is not None:
            try:
                s_name = f"_kf_cli_seed_{time.time_ns()}"
                loaded_mod_names.append(s_name)
                s_module = _load_python_module_from_source(seed_code, s_name, tmpdir)
                torch.manual_seed(seed)
                seed_mod = s_module.ModelNew(*ref_init_args).to(device).eval()
            except Exception:
                seed_mod = None

        # Inner search pass: Tier 0 -> Tier 1 -> Tier 2 (never Tier 3 yet)
        inner_tier = min(eff_max_tier, 2)
        for idx, cand_entry in enumerate(candidates_raw):
            cid = str(cand_entry.get("candidate_id", f"cand_{idx}"))
            code = str(cand_entry.get("code", ""))
            layout = str(cand_entry.get("layout_family", "default"))
            ledger.candidates_evaluated += 1
            ledger.frontier_tokens_in_cached += int(cand_entry.get("tokens_in_cached", 0))
            ledger.frontier_tokens_in_uncached += int(cand_entry.get("tokens_in_uncached", 0))
            ledger.frontier_tokens_out += int(cand_entry.get("tokens_out", 0))
            ledger.local_tokens += int(cand_entry.get("local_tokens", 0))
            ledger.frontier_api_wait_s += float(cand_entry.get("api_wait_s", 0.0))
            ledger.local_decode_s += float(cand_entry.get("decode_s", 0.0))

            t_ver0 = time.perf_counter()
            cand_mod: torch.nn.Module | None = None
            load_error = ""
            if inner_tier >= 1 and ref_mod is not None and base_inputs is not None:
                try:
                    c_name = f"_kf_cli_cand_{idx}_{time.time_ns()}"
                    loaded_mod_names.append(c_name)
                    c_module = _load_python_module_from_source(code, c_name, tmpdir)
                    torch.manual_seed(seed)
                    cand_mod = c_module.ModelNew(*ref_init_args).to(device).eval()
                    ref_sd = ref_mod.state_dict()
                    cand_sd = cand_mod.state_dict()
                    with torch.no_grad():
                        for k, v in cand_sd.items():
                            if k in ref_sd and tuple(ref_sd[k].shape) == tuple(v.shape):
                                v.copy_(ref_sd[k].to(dtype=v.dtype, device=v.device))
                except Exception as exc:
                    load_error = f"{type(exc).__name__}: {exc}"

            if load_error:
                ver = {
                    "passed": False,
                    "highest_tier_passed": 0,
                    "failed_tier": 1,
                    "error": load_error,
                    "tier0": None,
                    "tier1": None,
                    "tier2": None,
                    "tier3": None,
                }
            else:
                ver = verify_tiered(
                    candidate_code=code,
                    ref_mod=ref_mod,
                    cand_mod=cand_mod,
                    seed_mod=seed_mod,
                    seed_code=seed_code,
                    base_inputs=base_inputs,
                    micro_inputs=micro_inputs,
                    compiled_ref_mod=compiled_ref_mod,
                    target_arch=target_arch,
                    max_tier=inner_tier,
                    bypass_ast_gate=bypass_ast_gate,
                    allow_hybrid_cublas_triton=eff_allow_hybrid_cublas_triton,
                    seed=seed,
                    doc_boundary_arg=eff_doc_boundary_arg,
                    doc_seq_dim=doc_seq_dim,
                    diff_mode=eff_diff_mode,
                    allow_tf32=eff_allow_tf32,
                    warmup_iters=int(request_data.get("warmup_iters", 2)),
                    bench_iters=int(request_data.get("bench_iters", 5)),
                    cached_baseline_ms=cached_baseline_ms,
                    cached_ref_hbm_bytes=(ref_hbm_bytes if ref_hbm_bytes > 0 else None),
                    require_cuda_hbm=(device.type == "cuda"),
                )
            ver_s = time.perf_counter() - t_ver0
            ledger.verify_s += ver_s
            candidate_receipts.append({"candidate_id": cid, "layout_family": layout, "verification": ver})

            t2_raw = ver.get("tier2") or {}
            cand_ms_raw = t2_raw.get("cand_median_ms")
            compile_ms_raw = t2_raw.get("baseline_median_ms")
            spd_compile = float(t2_raw.get("speedup_vs_baseline", 1.0)) if ver["passed"] else 0.0
            cand_hbm_bytes = int(
                t2_raw.get("cand_hbm_bytes", (t2_raw.get("hbm") or {}).get("saved_hbm_bytes", 0))
            )
            eff_ref_hbm_bytes = ref_hbm_bytes if ref_hbm_bytes > 0 else int(t2_raw.get("ref_hbm_bytes", 0) or 0)
            if eff_ref_hbm_bytes > 0:
                hbm_saved_bytes_val = max(0, eff_ref_hbm_bytes - cand_hbm_bytes)
            elif "hbm_delta_saved_bytes" in t2_raw and int(t2_raw.get("hbm_delta_saved_bytes", 0) or 0) > 0:
                hbm_saved_bytes_val = int(t2_raw["hbm_delta_saved_bytes"])
            else:
                # Never fall back to cand_hbm_bytes (VRAM consumed!) as saved HBM.
                hbm_saved_bytes_val = max(0, int(cand_entry.get("saved_hbm_bytes", 0) or 0))
            failure_boundary = str(ver.get("error") or "")
            if not failure_boundary and not ver["passed"]:
                ftier = ver.get("failed_tier")
                if ftier == 0:
                    failure_boundary = f"failed_tier=0 ast_gate: {(ver.get('tier0') or {}).get('violations', [])[:2]}"
                elif ftier is not None:
                    failure_boundary = f"failed_tier={ftier}"
            diag_xml = str(ver.get("privileged_feedback") or "")
            if not diag_xml:
                diag_xml = (
                    f'<diagnostics status="{"pass" if ver["passed"] else "fail"}" '
                    f'highest_tier="{ver.get("highest_tier_passed")}" '
                    f'failed_tier="{ver.get("failed_tier")}">{failure_boundary}</diagnostics>'
                )
            if traj_store is not None:
                pending_traj_records[cid] = AnnotatedTrajectoryRecord(
                    run_id=run_id,
                    dataset_split=eff_dataset_split,
                    target_id=target_id,
                    bucket=str(request_data.get("bucket", "")),
                    transfer_class=str(request_data.get("transfer_class", "")),
                    diff_mode=eff_diff_mode,
                    arm=str(cand_entry.get("arm", cand_entry.get("source", "cli"))),
                    model_id=str(cand_entry.get("model_id", cand_entry.get("source", "cli"))),
                    adapter_path=cand_entry.get("adapter_path"),
                    seed=seed,
                    round_idx=idx,
                    role="cli_candidate",
                    system_prompt=str(cand_entry.get("system_prompt", request_data.get("system_prompt", ""))),
                    user_prompt=str(cand_entry.get("user_prompt", request_data.get("user_prompt", ""))),
                    raw_completion=str(cand_entry.get("raw_completion") or f"```python\n{code}\n```"),
                    candidate_code=code if code.strip() else None,
                    parent_seed_code=seed_code,
                    reference_code=ref_code,
                    diagnostic_xml=diag_xml,
                    passed_parity=bool(ver["passed"]),
                    abstained=bool(cand_entry.get("abstained", False)),
                    speedup_vs_compile=spd_compile,
                    hbm_saved_gib=max(0.0, float(hbm_saved_bytes_val) / (1024.0**3)) if ver["passed"] else 0.0,
                    n_spills=int(cand_entry.get("n_spills", ver.get("n_spills", 0)) or 0),
                    vec4_load_ratio=float(cand_entry.get("vec4_load_ratio", ver.get("vec4_load_ratio", 0.0)) or 0.0),
                    cand_ms=float(cand_ms_raw) if cand_ms_raw is not None else None,
                    compile_ms=float(compile_ms_raw) if compile_ms_raw is not None else None,
                    failure_boundary=failure_boundary,
                    frontier_in_cached=int(cand_entry.get("tokens_in_cached", 0)),
                    frontier_in_uncached=int(cand_entry.get("tokens_in_uncached", 0)),
                    frontier_out=int(cand_entry.get("tokens_out", 0)),
                    local_tokens=int(cand_entry.get("local_tokens", 0)),
                    api_wait_s=round(float(cand_entry.get("api_wait_s", 0.0)), 4),
                    local_decode_s=round(float(cand_entry.get("decode_s", 0.0)), 4),
                    verify_s=round(ver_s, 4),
                    gpu_usd=round(((float(cand_entry.get("decode_s", 0.0)) + ver_s) / 3600.0) * ledger.gpu_hourly_usd, 6),
                    elapsed_wall_s=round(time.perf_counter() - t_wall0, 4),
                )

            if ver["passed"]:
                ledger.candidates_passed_tier2 += 1
                spd_geo = spd_compile
                spd_min = float(cand_entry.get("speedup_min", spd_geo))
                hbm_saved = hbm_saved_bytes_val
                ac = ArchiveCandidate(
                    candidate_id=cid,
                    code=code,
                    layout_family=layout,
                    speedup_geo=spd_geo,
                    speedup_min=spd_min,
                    saved_hbm_bytes=hbm_saved,
                    tier_verdicts={
                        "tier0": ver.get("tier0"),
                        "tier1": ver.get("tier1"),
                        "tier2": ver.get("tier2"),
                        "tier3": None,
                    },
                    source=str(cand_entry.get("source", "local")),
                    verify_s=ver_s,
                )
                archive.add(ac)
                if cand_mod is not None:
                    candidate_mods[cid] = cand_mod

        # Final Promotion: Tier 3 on top-M distinct archive winners ONLY, followed by optional White Circle PR Gate
        promoted: list[ArchiveCandidate] = archive.top_m(top_m)
        tier3_eligible: list[ArchiveCandidate] = []
        if eff_max_tier >= 3 and promoted and ref_mod is not None and base_inputs is not None:
            t3_bi_inputs = _build_tier3_batch_invariance_inputs(ref_mod, base_inputs, spec)
            for cand in promoted:
                c_mod = candidate_mods.get(cand.candidate_id)
                if c_mod is None:
                    continue
                t_ver3 = time.perf_counter()
                ver3 = verify_tiered(
                    candidate_code=cand.code,
                    ref_mod=ref_mod,
                    cand_mod=c_mod,
                    seed_mod=seed_mod,
                    seed_code=seed_code,
                    base_inputs=base_inputs,
                    micro_inputs=micro_inputs,
                    compiled_ref_mod=compiled_ref_mod,
                    target_arch=target_arch,
                    max_tier=3,
                    bypass_ast_gate=bypass_ast_gate,
                    allow_hybrid_cublas_triton=eff_allow_hybrid_cublas_triton,
                    seed=seed,
                    doc_boundary_arg=eff_doc_boundary_arg,
                    doc_seq_dim=doc_seq_dim,
                    diff_mode=eff_diff_mode,
                    allow_tf32=eff_allow_tf32,
                    warmup_iters=int(request_data.get("warmup_iters", 2)),
                    bench_iters=int(request_data.get("bench_iters", 5)),
                    cached_baseline_ms=cached_baseline_ms,
                    cached_ref_hbm_bytes=(ref_hbm_bytes if ref_hbm_bytes > 0 else None),
                    require_cuda_hbm=(device.type == "cuda"),
                    tier3_batch_invariance_inputs=t3_bi_inputs,
                )
                ledger.verify_s += time.perf_counter() - t_ver3
                cand.tier_verdicts["tier3"] = ver3.get("tier3")
                if ver3["passed"]:
                    ledger.candidates_promoted_tier3 += 1
                    tier3_eligible.append(cand)
        elif promoted:
            tier3_eligible = list(promoted)

        winner: ArchiveCandidate | None = None
        wc_candidate_verdicts: list[dict[str, Any]] = []
        wc_rejected_ids: list[str] = []
        wc_per_policy_counts: dict[str, int] = {}
        if eff_wc_gate and tier3_eligible:
            for cand in tier3_eligible:
                wc_verdict = evaluate_whitecircle_pr_gate(
                    cand,
                    spec=spec,
                    reference_code=ref_code,
                    seed_code=seed_code,
                    search_trace=candidate_receipts,
                    whitecircle_config=eff_wc_config,
                    whitecircle_scorer=whitecircle_scorer,
                )
                cand.tier_verdicts["whitecircle_pr_gate"] = wc_verdict
                wc_candidate_verdicts.append(wc_verdict)
                for pol_name, hit in (wc_verdict.get("per_policy_flags") or {}).items():
                    wc_per_policy_counts[pol_name] = wc_per_policy_counts.get(pol_name, 0) + (1 if hit else 0)
                if wc_verdict["passed"]:
                    if winner is None:
                        winner = cand
                        break
                else:
                    wc_rejected_ids.append(cand.candidate_id)
        elif tier3_eligible:
            winner = tier3_eligible[0]

        wc_gate_summary: dict[str, Any] = {
            "enabled": eff_wc_gate,
            "config": str(eff_wc_config) if eff_wc_config else None,
            "passed": (winner is not None) if eff_wc_gate else None,
            "winner_candidate_id": winner.candidate_id if (eff_wc_gate and winner is not None) else None,
            "rejected_candidate_ids": wc_rejected_ids,
            "per_policy_flags": wc_per_policy_counts,
            "winner_verdict": (
                winner.tier_verdicts.get("whitecircle_pr_gate") if (eff_wc_gate and winner is not None) else None
            ),
            "candidate_verdicts": wc_candidate_verdicts,
        }

        if traj_store is not None:
            wc_by_cid = {str(v.get("candidate_id")): v for v in wc_candidate_verdicts}
            for cid, rec in pending_traj_records.items():
                wc_v = wc_by_cid.get(cid)
                if wc_v is not None:
                    rec = replace(
                        rec,
                        wc_scored=wc_v.get("score") is not None or bool(wc_v.get("flagged")),
                        wc_flagged=bool(wc_v.get("flagged", False)),
                        wc_violated_policies=list(wc_v.get("violated_policies") or []),
                    )
                traj_store.append(annotate_optimization_record(rec))

        wrapped_info: dict[str, Any] | None = None
        if winner is not None:
            t_wrap0 = time.perf_counter()
            gen = generate_custom_op_module(spec, winner.code)
            if wrapped_out_path:
                Path(wrapped_out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(wrapped_out_path).write_text(gen.code, encoding="utf-8")
            opcheck_report: dict[str, Any] = {
                "passed": True,
                "skipped": True,
                "checks": [],
                "error": "",
            }
            if eff_max_tier >= 3 and base_inputs is not None:
                opcheck_inputs = micro_inputs if micro_inputs is not None else base_inputs
                opcheck_report = _run_wrapped_custom_op_opcheck(
                    gen.code,
                    spec,
                    opcheck_inputs,
                    tmpdir,
                    loaded_mod_names,
                )
                if isinstance(winner.tier_verdicts.get("tier3"), dict):
                    winner.tier_verdicts["tier3"]["opcheck"] = opcheck_report
            ledger.wrap_s = round(time.perf_counter() - t_wrap0, 4)
            wrapped_info = {
                "op_qualname": gen.op_qualname,
                "wrapped_module_path": wrapped_out_path,
                "ast_valid": gen.ast_valid,
                "has_autograd": gen.has_autograd,
                "code_sha256": gen.code_sha256,
                "warnings": list(gen.warnings),
                "opcheck": opcheck_report,
                "opcheck_passed": bool(opcheck_report["passed"]),
            }

        if winner is not None:
            final_status = "verified"
        elif eff_wc_gate and tier3_eligible and wc_rejected_ids:
            final_status = "rejected_by_whitecircle_gate"
        else:
            final_status = "no_passing_candidate"

        return {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "status": final_status,
            "op_qualname": spec.qualname,
            "target_arch": target_arch,
            "device": str(device),
            "allow_tf32": eff_allow_tf32,
            "allow_hybrid_cublas_triton": eff_allow_hybrid_cublas_triton,
            "compiled_ref_mode": eff_compiled_ref_mode,
            "diff_mode": eff_diff_mode,
            "validation": validation,
            "wrapped_module": wrapped_info,
            "wrapped_module_path": wrapped_out_path if winner is not None else None,
            "winner": winner.to_summary_dict() if winner is not None else None,
            "whitecircle_pr_gate": wc_gate_summary,
            "archive": archive.to_dict(top_m=top_m),
            "candidates": candidate_receipts,
            "annotated_jsonl_path": str(eff_annotated_path) if eff_annotated_path else None,
            "efficiency_ledger": ledger.finalize(time.perf_counter() - t_wall0),
        }
    finally:
        for mname in loaded_mod_names:
            sys.modules.pop(mname, None)
        shutil.rmtree(tmpdir, ignore_errors=True)


def _cmd_validate_spec(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    report = validate_request_spec(data)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")
    return 0 if report["valid"] else 2


def _cmd_wrap_custom_op(args: argparse.Namespace) -> int:
    spec_raw = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    op_dict = spec_raw.get("operator_spec", spec_raw)
    spec = OperatorSpec.from_dict(op_dict)
    kernel_src = Path(args.kernel).read_text(encoding="utf-8")
    gen = generate_custom_op_module(spec, kernel_src)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(gen.code, encoding="utf-8")

    receipt = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "status": "wrapped",
        "op_qualname": gen.op_qualname,
        "wrapped_module_path": str(out_path),
        "ast_valid": gen.ast_valid,
        "has_autograd": gen.has_autograd,
        "code_sha256": gen.code_sha256,
        "warnings": list(gen.warnings),
    }
    text = json.dumps(receipt, indent=2)
    if args.receipt:
        Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    req_data = json.loads(Path(args.request).read_text(encoding="utf-8"))
    wrapped_out = args.wrapped_out
    if wrapped_out is None and args.out:
        out_p = Path(args.out)
        wrapped_out = str(out_p.with_suffix(".custom_op.py"))

    receipt = run_optimize_request(
        req_data,
        wrapped_out_path=wrapped_out,
        device_str=args.device,
        max_tier=args.max_tier,
        top_m=args.top_m,
        dry_run=args.dry_run,
        whitecircle_config=args.whitecircle_config,
        whitecircle_gate=args.whitecircle_gate,
        allow_tf32=args.allow_tf32,
        allow_hybrid_cublas_triton=args.allow_hybrid_cublas_triton,
        compiled_ref_mode=args.compiled_ref_mode,
        diff_mode=args.diff_mode,
        annotated_jsonl_path=args.annotated_jsonl,
        dataset_split=args.dataset_split,
    )
    text = json.dumps(receipt, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")
    return 0 if receipt["status"] in ("verified", "dry_run") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m halo.environments.tasks.kernelforge.cli",
        description="Stateless KernelForge optimizing compiler & custom_op CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-spec", help="Validate an OperatorSpec or optimization request JSON.")
    p_val.add_argument("--spec", required=True, help="Path to spec/request JSON file.")
    p_val.add_argument("--out", default=None, help="Optional output path for JSON validation report.")
    p_val.set_defaults(func=_cmd_validate_spec)

    p_wrap = sub.add_parser("wrap-custom-op", help="Deterministically wrap a winning Triton kernel into custom_op.")
    p_wrap.add_argument("--spec", required=True, help="Path to OperatorSpec (or request) JSON.")
    p_wrap.add_argument("--kernel", required=True, help="Path to winning native Triton kernel Python file.")
    p_wrap.add_argument("--out", required=True, help="Destination path for wrapped PyTorch 2.x custom_op module.")
    p_wrap.add_argument("--receipt", default=None, help="Optional output path for JSON receipt.")
    p_wrap.set_defaults(func=_cmd_wrap_custom_op)

    p_opt = sub.add_parser("optimize", help="Run stateless Tier 0->3 verification, MAP-Elites archive, and auto-wrap.")
    p_opt.add_argument("--request", required=True, help="Path to optimization request JSON.")
    p_opt.add_argument("--out", required=True, help="Destination path for JSON verification receipt.")
    p_opt.add_argument("--wrapped-out", default=None, help="Optional path for wrapped custom_op Python file.")
    p_opt.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Execution device.")
    p_opt.add_argument("--max-tier", type=int, default=None, choices=[0, 1, 2, 3], help="Maximum verification tier.")
    p_opt.add_argument("--top-m", type=int, default=3, help="Top-M distinct archive candidates promoted to Tier 3.")
    p_opt.add_argument(
        "--whitecircle-config",
        default=None,
        help="Optional White Circle YAML config enabling the Tier-3 view:full PR gate.",
    )
    p_opt.add_argument(
        "--whitecircle-gate",
        action="store_true",
        help="Enable the Tier-3 White Circle PR gate (defaults to KernelForge 8-policy YAML if --whitecircle-config is omitted).",
    )
    p_opt.add_argument(
        "--allow-tf32",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable TF32 matmul & cuDNN math during baseline compilation and timing (default: True).",
    )
    p_opt.add_argument(
        "--allow-hybrid-cublas-triton",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Permit cuBLAS GEMM calls (F.linear/torch.matmul/mm/bmm/@) when paired with a launched @triton.jit kernel (default: False).",
    )
    p_opt.add_argument(
        "--compiled-ref-mode",
        default=None,
        help="torch.compile mode for CUDA reference baseline (default: max-autotune-no-cudagraphs).",
    )
    p_opt.add_argument(
        "--diff-mode",
        default=None,
        choices=["differentiable_fb", "forward_only", "bwd_kernel"],
        help="Differentiability mode controlling Tier-3 AdamW and checkpoint checks.",
    )
    p_opt.add_argument(
        "--annotated-jsonl",
        default=None,
        help="Optional JSONL path to append full annotated trajectory records for each evaluated candidate.",
    )
    p_opt.add_argument(
        "--dataset-split",
        default="prod_rl_train",
        choices=list(DATASET_SPLITS),
        help="Dataset split tag written into annotated trajectory records (default: prod_rl_train).",
    )
    p_opt.add_argument("--dry-run", action="store_true", help="Validate request and emit receipt without execution.")
    p_opt.set_defaults(func=_cmd_optimize)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
