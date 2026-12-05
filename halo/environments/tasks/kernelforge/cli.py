"""Stateless KernelForge CLI: validate-spec, wrap-custom-op, and optimize with MAP-Elites archive.

Invoked via `python -m halo.environments.tasks.kernelforge.cli`; runs Tier 0->3 verification,
MAP-Elites top-M Pareto selection, and deterministic `@torch.library.custom_op` auto-wrapping.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from halo.environments.tasks.kernelforge.custom_op import (
    OperatorSpec,
    generate_custom_op_module,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    normalized_code_ast_hash,
    resolve_verifier_hardware_spec,
    verify_tiered,
)

RECEIPT_SCHEMA_VERSION = "kernelforge.receipt.v1"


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


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _move_inputs(items: Any, device: torch.device) -> list[Any]:
    seq = list(items) if isinstance(items, (list, tuple)) else [items]
    return [t.to(device) if isinstance(t, torch.Tensor) else t for t in seq]


def run_optimize_request(
    request_data: dict[str, Any],
    *,
    wrapped_out_path: str | None = None,
    device_str: str = "auto",
    max_tier: int | None = None,
    top_m: int = 3,
    dry_run: bool = False,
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
    cached_baseline_ms = request_data.get("cached_baseline_ms")
    ref_hbm_bytes = int(request_data.get("reference_hbm_bytes", 0))

    ledger = EfficiencyLedger(
        gpu_hourly_usd=float(budget.get("gpu_hourly_usd", 4.54)),
        api_usd=float(budget.get("frontier_api_usd", 0.0)),
    )
    archive = MAPElitesArchive()

    if dry_run:
        return {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "status": "dry_run",
            "op_qualname": spec.qualname,
            "target_arch": target_arch,
            "validation": validation,
            "wrapped_module_path": wrapped_out_path,
            "winner": None,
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

    try:
        ref_mod: torch.nn.Module | None = None
        base_inputs: list[Any] | None = None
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
                    target_arch=target_arch,
                    max_tier=inner_tier,
                    bypass_ast_gate=bypass_ast_gate,
                    seed=seed,
                    doc_boundary_arg=spec.doc_boundary_arg,
                    warmup_iters=int(request_data.get("warmup_iters", 2)),
                    bench_iters=int(request_data.get("bench_iters", 5)),
                    cached_baseline_ms=float(cached_baseline_ms) if cached_baseline_ms is not None else None,
                    require_cuda_hbm=(device.type == "cuda"),
                )
            ver_s = time.perf_counter() - t_ver0
            ledger.verify_s += ver_s
            candidate_receipts.append({"candidate_id": cid, "layout_family": layout, "verification": ver})

            if ver["passed"]:
                ledger.candidates_passed_tier2 += 1
                t2 = ver.get("tier2") or {}
                spd_geo = float(t2.get("speedup_vs_baseline", 1.0))
                spd_min = float(cand_entry.get("speedup_min", spd_geo))
                cand_hbm = int((t2.get("hbm") or {}).get("saved_hbm_bytes", 0))
                hbm_saved = max(0, ref_hbm_bytes - cand_hbm) if ref_hbm_bytes > 0 else int(
                    cand_entry.get("saved_hbm_bytes", 0)
                )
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

        # Final Promotion: Tier 3 on top-M distinct archive winners ONLY
        promoted: list[ArchiveCandidate] = archive.top_m(top_m)
        winner: ArchiveCandidate | None = None
        if eff_max_tier >= 3 and promoted and ref_mod is not None and base_inputs is not None:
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
                    target_arch=target_arch,
                    max_tier=3,
                    bypass_ast_gate=bypass_ast_gate,
                    seed=seed,
                    doc_boundary_arg=spec.doc_boundary_arg,
                    warmup_iters=int(request_data.get("warmup_iters", 2)),
                    bench_iters=int(request_data.get("bench_iters", 5)),
                    cached_baseline_ms=float(cached_baseline_ms) if cached_baseline_ms is not None else None,
                    require_cuda_hbm=(device.type == "cuda"),
                )
                ledger.verify_s += time.perf_counter() - t_ver3
                cand.tier_verdicts["tier3"] = ver3.get("tier3")
                if ver3["passed"]:
                    ledger.candidates_promoted_tier3 += 1
                    if winner is None:
                        winner = cand
        elif promoted:
            winner = promoted[0]

        wrapped_info: dict[str, Any] | None = None
        if winner is not None:
            t_wrap0 = time.perf_counter()
            gen = generate_custom_op_module(spec, winner.code)
            if wrapped_out_path:
                Path(wrapped_out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(wrapped_out_path).write_text(gen.code, encoding="utf-8")
            ledger.wrap_s = round(time.perf_counter() - t_wrap0, 4)
            wrapped_info = {
                "op_qualname": gen.op_qualname,
                "wrapped_module_path": wrapped_out_path,
                "ast_valid": gen.ast_valid,
                "has_autograd": gen.has_autograd,
                "code_sha256": gen.code_sha256,
                "warnings": list(gen.warnings),
            }

        return {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "status": "verified" if winner is not None else "no_passing_candidate",
            "op_qualname": spec.qualname,
            "target_arch": target_arch,
            "device": str(device),
            "validation": validation,
            "wrapped_module": wrapped_info,
            "wrapped_module_path": wrapped_out_path if winner is not None else None,
            "winner": winner.to_summary_dict() if winner is not None else None,
            "archive": archive.to_dict(top_m=top_m),
            "candidates": candidate_receipts,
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
    p_opt.add_argument("--dry-run", action="store_true", help="Validate request and emit receipt without execution.")
    p_opt.set_defaults(func=_cmd_optimize)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
