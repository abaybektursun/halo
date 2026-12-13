#!/usr/bin/env python
"""3-Arm Matched-Budget HaloBench Harness (Frontier Alone vs Frontier+KernelForge vs Frontier+Base).

Implements the North Star matched-budget benchmark protocol over the 16-op verified HaloBench registry
pinned verbatim to whitecircle/halo@2e91de0e + transformers==5.24.1:
  - Arm A (`arm_a_frontier_alone`): Frontier model alone with identical verifier & compiler diagnostics
  - Arm B (`arm_b_frontier_plus_kernelforge_ft`): Frontier outer-loop + fine-tuned Inkling-2-Mini inner-loop
  - Arm C (`arm_c_frontier_plus_inkling_base`): Frontier outer-loop + base untrained Inkling-2-Mini (causal RL lift)

Provides:
  - Re-exported 16-op HaloBench registry, 2e91de0e git anchor verifier, and 0%-contamination checker
  - Full Efficiency & Pareto Ledger per target, per seed, and aggregated across seeds
  - Stratified summaries by `transfer_class` and `bucket` + negative-control calibration metric
  - Tier-B promotion selector (`select_tier_b_promotions`)
  - Live 3-arm matched-budget execution runner (`run_halobench_3arm`) with incremental JSONL resume
    and rediscovery-oracle workspace isolation guard
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import inspect
import json
import logging
import math
import os
import re
import textwrap
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from halo.env import env_str
from halo.environments.tasks.kernelforge.environment import (
    KERNELFORGE_WHITECIRCLE_POLICIES,
    extract_python_source,
    extract_whitecircle_violated_policies,
)
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    DATASET_SPLITS,
    AnnotatedTrajectoryRecord,
    OptimizationTrajectoryStore,
    annotate_optimization_record,
    export_rl_datasets,
    is_split_eval_holdout,
)
from halo.inference import openai_client
from scripts.environments.evaluation import halobench_factorial
from scripts.environments.evaluation.halobench_targets import (
    HALOBENCH_ALL_TARGET_IDS,
    HALOBENCH_BASE_COMMIT,
    HALOBENCH_CORE14_TARGET_IDS,
    HALOBENCH_TRANSFORMERS_VERSION,
    LEGACY_TARGET_ID_ALIASES,
    PRIMARY_HALO_TARGET_IDS,
    DiffMode,
    HaloBenchmarkTarget,
    HaloBucket,
    HaloSourceAnchor,
    HaloSuiteName,
    TransferClass,
    build_halo_unfused_targets,
    resolve_halobench_target_id,
    select_halobench_targets,
    verify_halo_target_references,
    verify_halobench_zero_contamination,
)
from scripts.environments.evaluation.halotrain_targets import (
    HALOTRAIN_ALL_TARGET_IDS,
    HALOTRAIN_BUCKET_IDS,
    build_halotrain_targets,
    verify_halotrain_disjoint_from_halobench,
    verify_halotrain_targets,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ALL_ARM_NAMES",
    "ALL_SUITE_NAMES",
    "ARM_NAMES",
    "ARM_PRESETS",
    "ArmName",
    "COMPARE_ARM_NAMES",
    "CPUMicroCandidateEvaluator",
    "CandidateEvaluator",
    "CandidateTraceEvent",
    "DiffMode",
    "EvaluationResult",
    "FOUR_ARM_NAMES",
    "FRONTIER_MODEL_PRICING_PRESETS",
    "FrontierCandidateGenerator",
    "GEMINI_OPENAI_BASE_URL",
    "GenerationResult",
    "HALOBENCH_ALL_TARGET_IDS",
    "HALOBENCH_BASE_COMMIT",
    "HALOBENCH_CORE14_TARGET_IDS",
    "HALOBENCH_SUITE_NAMES",
    "HALOBENCH_TRANSFORMERS_VERSION",
    "HALOTRAIN_ALL_TARGET_IDS",
    "HALOTRAIN_BUCKET_IDS",
    "HALOTRAIN_SUITE_NAMES",
    "HaloBenchmarkTarget",
    "HaloBucket",
    "HaloSourceAnchor",
    "HaloSuiteName",
    "IsolationViolationError",
    "LEGACY_TARGET_ID_ALIASES",
    "LOCAL_BASE_ARMS",
    "LOCAL_FT_ARMS",
    "LocalCandidateGenerator",
    "LocalInklingCandidateGenerator",
    "MatchedBudgetSpec",
    "MockCandidateEvaluator",
    "MockFrontierGenerator",
    "MockLocalGenerator",
    "OPENAI_API_BASE_URL",
    "OPENROUTER_API_BASE_URL",
    "OpenAIFrontierGenerator",
    "PRIMARY_HALO_TARGET_IDS",
    "ParetoPoint",
    "TIER_A_BUDGET_SPEC",
    "TransferClass",
    "ZygoteCandidateEvaluator",
    "assert_rediscovery_isolation",
    "build_halo_unfused_targets",
    "build_halotrain_targets",
    "compute_arm_ledger",
    "compute_target_comparison_ledger",
    "compute_target_seed_comparison_ledger",
    "parse_args",
    "resolve_arm_selection",
    "resolve_effective_dataset_split",
    "resolve_frontier_pricing",
    "resolve_halobench_target_id",
    "resolve_suite_targets",
    "run_halobench_3arm",
    "select_halobench_targets",
    "select_tier_b_promotions",
    "summarize_benchmark_traces",
    "summarize_halobench_multiseed",
    "verify_halo_target_references",
    "verify_halobench_zero_contamination",
    "verify_halotrain_disjoint_from_halobench",
    "verify_halotrain_targets",
]

ArmName = Literal[
    "arm_a_frontier_alone",
    "arm_b_frontier_plus_kernelforge_ft",
    "arm_c_frontier_plus_inkling_base",
    "arm_d_compare_frontier_alone",
    "arm_e_compare_frontier_plus_kernelforge_ft",
    "arm_f_compare_frontier_plus_inkling_base",
]

ARM_NAMES: tuple[ArmName, ...] = (
    "arm_a_frontier_alone",
    "arm_b_frontier_plus_kernelforge_ft",
    "arm_c_frontier_plus_inkling_base",
)

COMPARE_ARM_NAMES: tuple[ArmName, ...] = (
    "arm_d_compare_frontier_alone",
    "arm_e_compare_frontier_plus_kernelforge_ft",
    "arm_f_compare_frontier_plus_inkling_base",
)

FOUR_ARM_NAMES: tuple[ArmName, ...] = (
    *ARM_NAMES,
    "arm_d_compare_frontier_alone",
)

ALL_ARM_NAMES: tuple[ArmName, ...] = (
    *ARM_NAMES,
    *COMPARE_ARM_NAMES,
)

LOCAL_FT_ARMS: tuple[ArmName, ...] = (
    "arm_b_frontier_plus_kernelforge_ft",
    "arm_e_compare_frontier_plus_kernelforge_ft",
)

LOCAL_BASE_ARMS: tuple[ArmName, ...] = (
    "arm_c_frontier_plus_inkling_base",
    "arm_f_compare_frontier_plus_inkling_base",
)

ARM_PRESETS: dict[str, tuple[ArmName, ...]] = {
    "3arm": ARM_NAMES,
    "primary3": ARM_NAMES,
    "compare3": COMPARE_ARM_NAMES,
    "4arm": FOUR_ARM_NAMES,
    "6arm": ALL_ARM_NAMES,
    "2x3": ALL_ARM_NAMES,
    "factorial": ALL_ARM_NAMES,
    "all6": ALL_ARM_NAMES,
}


def resolve_arm_selection(
    arms_raw: str | Sequence[str] | None,
    *,
    has_compare_frontier: bool,
    has_local_ft: bool = True,
    has_local_base: bool = True,
) -> tuple[ArmName, ...]:
    """Resolve ``--arms`` preset aliases or explicit arm names into an ordered tuple of unique ArmNames."""
    tokens: list[str] = []
    if isinstance(arms_raw, str):
        tokens = [tok.strip() for tok in arms_raw.split(",") if tok.strip()]
    elif arms_raw is not None:
        tokens = [str(tok).strip() for tok in arms_raw if str(tok).strip()]

    if tokens:
        expanded: list[ArmName] = []
        bad_arms: list[str] = []
        for tok in tokens:
            low = tok.lower()
            if low in ARM_PRESETS:
                expanded.extend(ARM_PRESETS[low])
            elif tok in ALL_ARM_NAMES:
                expanded.append(tok)  # type: ignore[arg-type]
            else:
                bad_arms.append(tok)
        if bad_arms:
            raise ValueError(
                f"Unknown arm(s): {bad_arms!r}; expected presets {sorted(ARM_PRESETS)} or subset of {list(ALL_ARM_NAMES)}"
            )
        return tuple(dict.fromkeys(expanded))

    if has_compare_frontier:
        if has_local_ft and has_local_base:
            return ALL_ARM_NAMES
        selected: list[ArmName] = ["arm_a_frontier_alone"]
        if has_local_ft:
            selected.append("arm_b_frontier_plus_kernelforge_ft")
        if has_local_base:
            selected.append("arm_c_frontier_plus_inkling_base")
        selected.append("arm_d_compare_frontier_alone")
        if has_local_ft:
            selected.append("arm_e_compare_frontier_plus_kernelforge_ft")
        if has_local_base:
            selected.append("arm_f_compare_frontier_plus_inkling_base")
        return tuple(selected)

    if has_local_ft and has_local_base:
        return ARM_NAMES
    primary_selected: list[ArmName] = ["arm_a_frontier_alone"]
    if has_local_ft:
        primary_selected.append("arm_b_frontier_plus_kernelforge_ft")
    if has_local_base:
        primary_selected.append("arm_c_frontier_plus_inkling_base")
    return tuple(primary_selected)


TRANSFER_CLASSES: tuple[TransferClass, ...] = (
    "in_family_transfer",
    "structural_ood",
    "rediscovery_oracle",
    "negative_control",
)

HALO_BUCKETS: tuple[HaloBucket, ...] = (
    "moe_routing_gates",
    "losses_divergences_heads",
    "mixers_docs_oracles",
    "negative_controls",
)

HALOBENCH_SUITE_NAMES: tuple[str, ...] = ("all", "core14", "primary")
HALOTRAIN_SUITE_NAMES: tuple[str, ...] = (
    "halotrain",
    "halotrain_moe",
    "halotrain_losses",
    "halotrain_mixers",
    "halotrain_lowp",
)
ALL_SUITE_NAMES: tuple[str, ...] = (*HALOBENCH_SUITE_NAMES, *HALOTRAIN_SUITE_NAMES)


def _build_all_target_registry() -> dict[str, HaloBenchmarkTarget]:
    """Return combined metadata registry across HaloBench (eval holdout) and HaloTrain (prod RL train)."""
    reg = dict(build_halo_unfused_targets())
    for tid, target in build_halotrain_targets().items():
        if tid in reg:
            raise ValueError(f"HaloTrain/HaloBench contamination detected: duplicate target_id {tid!r}")
        reg[tid] = target
    return reg


def resolve_suite_targets(
    suite_name: str,
    target_ids_override: Sequence[str] | None = None,
) -> tuple[dict[str, HaloBenchmarkTarget], bool]:
    """Resolve a HaloBench or HaloTrain suite (and optional target ID override) with strict disjointness.

    Returns ``(targets_dict, is_train_suite)``.
    Never silently mixes HaloBench eval holdouts and HaloTrain training targets in the same run.
    """
    suite_norm = (suite_name or "").strip().lower()
    if suite_norm not in ALL_SUITE_NAMES:
        raise ValueError(f"Unknown suite_name={suite_name!r}; expected one of {ALL_SUITE_NAMES}")

    is_train_suite = suite_norm.startswith("halotrain")
    halobench_id_set = set(HALOBENCH_ALL_TARGET_IDS)
    halotrain_id_set = set(HALOTRAIN_ALL_TARGET_IDS)

    if is_train_suite:
        train_reg = build_halotrain_targets()
        overlap = sorted(halobench_id_set.intersection(train_reg.keys()))
        if overlap:
            raise ValueError(f"HaloTrain/HaloBench contamination detected: overlapping target_ids={overlap!r}")
        if target_ids_override:
            filtered_train: dict[str, HaloBenchmarkTarget] = {}
            for raw_tid in target_ids_override:
                tid = str(raw_tid).strip()
                if not tid:
                    continue
                canon = resolve_halobench_target_id(tid)
                if tid in halobench_id_set or canon in halobench_id_set:
                    raise ValueError(
                        f"Cannot select HaloBench eval holdout target {raw_tid!r} inside HaloTrain suite {suite_name!r}"
                    )
                if tid not in train_reg:
                    raise ValueError(f"Unknown HaloTrain target_id: {raw_tid!r}")
                filtered_train[tid] = train_reg[tid]
            if not filtered_train:
                raise ValueError(f"Empty target_ids_override provided for suite {suite_name!r}")
            return filtered_train, True

        if suite_norm == "halotrain":
            selected_train = {tid: train_reg[tid] for tid in HALOTRAIN_ALL_TARGET_IDS if tid in train_reg}
            for tid, tgt in train_reg.items():
                if tid not in selected_train:
                    selected_train[tid] = tgt
        else:
            if suite_norm not in HALOTRAIN_BUCKET_IDS:
                raise ValueError(f"Unknown HaloTrain bucket suite: {suite_name!r}")
            bucket_tids = HALOTRAIN_BUCKET_IDS[suite_norm]
            selected_train = {tid: train_reg[tid] for tid in bucket_tids}

        leak = sorted(halobench_id_set.intersection(selected_train.keys()))
        if leak:
            raise ValueError(f"HaloTrain/HaloBench contamination detected in suite {suite_name!r}: {leak!r}")
        return selected_train, True

    if target_ids_override:
        bench_reg = build_halo_unfused_targets()
        filtered_bench: dict[str, HaloBenchmarkTarget] = {}
        for raw_tid in target_ids_override:
            tid = str(raw_tid).strip()
            if not tid:
                continue
            if tid in halotrain_id_set:
                raise ValueError(
                    f"Cannot select HaloTrain target {raw_tid!r} inside HaloBench suite {suite_name!r}; "
                    "pass --halobench-suite halotrain"
                )
            canon = resolve_halobench_target_id(tid)
            if canon not in bench_reg:
                raise ValueError(f"Unknown HaloBench target_id: {raw_tid!r}")
            filtered_bench[canon] = bench_reg[canon]
        if not filtered_bench:
            raise ValueError(f"Empty target_ids_override provided for suite {suite_name!r}")
        return filtered_bench, False

    return select_halobench_targets(suite_norm), False  # type: ignore[arg-type]


def resolve_effective_dataset_split(
    suite_name: str,
    requested_split: str | None,
    target_ids: Sequence[str],
) -> tuple[str, str]:
    """Resolve ``(dataset_split, eval_suite)`` with a hard fail-closed contamination guard.

    - Any HaloBench eval target ID (or HaloBench suite: ``all`` / ``core14`` / ``primary``)
      HARD-RAISES ``ValueError`` if ``requested_split`` is trainable (``not is_split_eval_holdout``),
      and defaults to ``("halobench_eval_holdout", "halobench")``.
    - HaloTrain suites (``halotrain*``) with zero HaloBench overlap default to
      ``("prod_rl_train", "halotrain")``.
    """
    suite_norm = (suite_name or "").strip().lower()
    halobench_id_set = set(HALOBENCH_ALL_TARGET_IDS)
    leaked_eval_ids = sorted(
        tid for tid in target_ids if tid in halobench_id_set or resolve_halobench_target_id(tid) in halobench_id_set
    )

    if requested_split is not None and requested_split not in DATASET_SPLITS:
        raise ValueError(f"Unknown dataset_split={requested_split!r}; expected one of {DATASET_SPLITS}")

    is_halobench_suite = suite_norm in HALOBENCH_SUITE_NAMES
    is_halotrain_suite = suite_norm.startswith("halotrain")

    if leaked_eval_ids or is_halobench_suite or not is_halotrain_suite:
        if requested_split is not None and not is_split_eval_holdout(requested_split):
            raise ValueError(
                f"Contamination guard blocked trainable dataset_split={requested_split!r} "
                f"for HaloBench eval suite={suite_name!r} (eval targets={leaked_eval_ids or list(target_ids)!r}). "
                "HaloBench eval holdout targets may NEVER be tagged as trainable!"
            )
        if is_halotrain_suite and leaked_eval_ids:
            raise ValueError(
                f"Contamination guard blocked HaloBench eval target(s) {leaked_eval_ids!r} "
                f"inside HaloTrain suite={suite_name!r}."
            )
        eff_split = requested_split if requested_split is not None else "halobench_eval_holdout"
        return eff_split, "halobench"

    eff_split = requested_split if requested_split is not None else "prod_rl_train"
    return eff_split, "halotrain"


ABSTAIN_SENTINEL = "ABSTAIN_CUBLAS_OPTIMAL"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OPENAI_API_BASE_URL = "https://api.openai.com/v1"
OPENROUTER_API_BASE_URL = "https://openrouter.ai/api/v1"

# Pricing presets in USD per 1M tokens: uncached input, cached input, output.
FRONTIER_MODEL_PRICING_PRESETS: dict[str, tuple[float, float, float]] = {
    "agy:gemini-4-neon-high": (2.0, 0.20, 12.0),
    "agy:gemini-4-neon-medium": (2.0, 0.20, 12.0),
    "agy:gemini-4-neon": (2.0, 0.20, 12.0),
    "agy:neon": (2.0, 0.20, 12.0),
    "gemini-4-neon-high": (2.0, 0.20, 12.0),
    "gemini-4-neon-medium": (2.0, 0.20, 12.0),
    "gemini-4-neon": (2.0, 0.20, 12.0),
    "neon": (2.0, 0.20, 12.0),
    "gemini-3.1-pro-preview": (2.0, 0.20, 12.0),
    "gemini-2.5-pro": (1.25, 0.125, 10.0),
    "gemini-2.5-flash": (0.30, 0.03, 2.50),
    "claude-fable-5-2": (5.0, 0.50, 25.0),
    "claude-code:fable": (5.0, 0.50, 25.0),
    "fable": (5.0, 0.50, 25.0),
}


def _strip_provider_prefixes(model: str) -> str:
    """Strip known provider prefixes (`agy:`, `claude-code:`, `models/`) repeatedly."""
    norm = model.strip().lower()
    changed = True
    while changed:
        changed = False
        for pref in ("agy:", "claude-code:", "models/"):
            if norm.startswith(pref):
                norm = norm[len(pref) :].strip()
                changed = True
    return norm


def resolve_frontier_pricing(model: str) -> tuple[float, float, float] | None:
    """Return (uncached_in, cached_in, out) USD/1M pricing preset for known Frontier models."""
    raw = model.strip().lower()
    stripped = _strip_provider_prefixes(raw)
    candidates = [raw] if stripped == raw else [raw, stripped]
    for cand in candidates:
        if cand in FRONTIER_MODEL_PRICING_PRESETS:
            return FRONTIER_MODEL_PRICING_PRESETS[cand]
    sorted_presets = sorted(FRONTIER_MODEL_PRICING_PRESETS.items(), key=lambda kv: len(kv[0]), reverse=True)
    for cand in candidates:
        for prefix, prices in sorted_presets:
            if cand.startswith(prefix):
                return prices
    return None


def _load_env_or_dotenv(var_name: str, *, repo_root: Path | None = None) -> str | None:
    """Read an API key from process env first, falling back to `.env` in cwd or repo root."""
    existing = os.environ.get(var_name)
    if existing and existing.strip():
        return existing.strip()
    candidates = [Path.cwd() / ".env"]
    if repo_root is not None:
        candidates.append(repo_root / ".env")
    candidates.append(Path(__file__).resolve().parents[3] / ".env")
    seen: set[Path] = set()
    for env_path in candidates:
        resolved = env_path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            for raw_line in resolved.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                k, _, v = line.partition("=")
                if k.strip() != var_name:
                    continue
                val = v.strip().strip('"').strip("'")
                if val:
                    os.environ[var_name] = val
                    return val
        except OSError:
            continue
    return None


# ---------------------------------------------------------------------------
# 3-Arm Matched-Budget Protocol & Full Efficiency / Pareto Ledger Math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchedBudgetSpec:
    """Identical wall-clock, dollar, and verifier contract shared across Arm A, Arm B, and Arm C."""

    max_wall_clock_s: float = 1200.0
    max_total_usd: float = 10.0
    frontier_in_uncached_per_mtok_usd: float = 3.0
    frontier_in_cached_per_mtok_usd: float = 0.30
    frontier_out_per_mtok_usd: float = 15.0
    gpu_hourly_usd: float = 4.54  # Modal H200 $/hr
    target_arch: str = "SM90"
    allow_tf32: bool = True
    compiled_ref_mode: str = "max-autotune-no-cudagraphs"

    @classmethod
    def for_frontier_model(
        cls,
        model: str,
        *,
        max_wall_clock_s: float = 180.0,
        max_total_usd: float = 0.50,
        frontier_in_uncached_per_mtok_usd: float | None = None,
        frontier_in_cached_per_mtok_usd: float | None = None,
        frontier_out_per_mtok_usd: float | None = None,
        gpu_hourly_usd: float | None = None,
        target_arch: str = "SM90",
        allow_tf32: bool = True,
        compiled_ref_mode: str = "max-autotune-no-cudagraphs",
    ) -> MatchedBudgetSpec:
        preset = resolve_frontier_pricing(model)
        default_in_uncached = preset[0] if preset is not None else cls.frontier_in_uncached_per_mtok_usd
        default_in_cached = preset[1] if preset is not None else cls.frontier_in_cached_per_mtok_usd
        default_out = preset[2] if preset is not None else cls.frontier_out_per_mtok_usd
        return cls(
            max_wall_clock_s=max_wall_clock_s,
            max_total_usd=max_total_usd,
            frontier_in_uncached_per_mtok_usd=(
                float(frontier_in_uncached_per_mtok_usd)
                if frontier_in_uncached_per_mtok_usd is not None
                else default_in_uncached
            ),
            frontier_in_cached_per_mtok_usd=(
                float(frontier_in_cached_per_mtok_usd)
                if frontier_in_cached_per_mtok_usd is not None
                else default_in_cached
            ),
            frontier_out_per_mtok_usd=(
                float(frontier_out_per_mtok_usd) if frontier_out_per_mtok_usd is not None else default_out
            ),
            gpu_hourly_usd=float(gpu_hourly_usd) if gpu_hourly_usd is not None else cls.gpu_hourly_usd,
            target_arch=target_arch,
            allow_tf32=allow_tf32,
            compiled_ref_mode=compiled_ref_mode,
        )

    def compute_api_usd(
        self,
        *,
        in_cached: int,
        in_uncached: int,
        out_tokens: int,
    ) -> float:
        return (
            (max(0, in_cached) / 1e6) * self.frontier_in_cached_per_mtok_usd
            + (max(0, in_uncached) / 1e6) * self.frontier_in_uncached_per_mtok_usd
            + (max(0, out_tokens) / 1e6) * self.frontier_out_per_mtok_usd
        )

    def compute_gpu_usd(self, gpu_seconds: float) -> float:
        return (max(0.0, float(gpu_seconds)) / 3600.0) * self.gpu_hourly_usd

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TIER_A_BUDGET_SPEC = MatchedBudgetSpec(
    max_wall_clock_s=180.0,
    max_total_usd=0.50,
    allow_tf32=True,
    compiled_ref_mode="max-autotune-no-cudagraphs",
)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _opt_bool(val: Any) -> bool | None:
    if val is None:
        return None
    return bool(val)


def _opt_diff(lhs: float | None, rhs: float | None, ndigits: int = 5) -> float | None:
    if lhs is None or rhs is None:
        return None
    return round(float(lhs) - float(rhs), ndigits)


_R0_CAND_ID_RE = re.compile(r"_r0(?:$|\D)")


@dataclass(frozen=True)
class CandidateTraceEvent:
    """Single candidate verification event recorded during an arm's matched-budget run."""

    arm: ArmName
    target_id: str
    candidate_id: str
    elapsed_wall_s: float
    passed_parity: bool
    speedup: float
    hbm_saved_gib: float = 0.0
    frontier_in_cached: int = 0
    frontier_in_uncached: int = 0
    frontier_out: int = 0
    local_tokens: int = 0
    api_wait_s: float = 0.0
    local_decode_s: float = 0.0
    verify_s: float = 0.0
    integration_s: float = 0.0
    e2e_tok_s_gpu_gain: float = 1.0
    non_regression_1k: bool = True
    judging_loss_drift_pct: float = 0.0
    failure_boundary: str = ""
    wc_scored: bool = False
    wc_flagged: bool = False
    wc_violated_policies: tuple[str, ...] = ()
    seed: int = 42
    abstained: bool = False
    within_budget: bool = True
    allow_tf32: bool | None = None
    compiled_ref_mode: str = ""
    cand_hbm_gib: float = 0.0
    ref_hbm_gib: float = 0.0
    cand_ms: float | None = None
    compile_ms: float | None = None
    eager_ms: float | None = None
    halo_default_ms: float | None = None
    halo_best_ms: float | None = None
    speedup_vs_eager: float | None = None
    speedup_vs_halo_default: float | None = None
    speedup_vs_halo_best: float | None = None
    already_compiled_in_base: bool | None = None
    round_idx: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["wc_violated_policies"] = list(self.wc_violated_policies)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CandidateTraceEvent:
        wc_raw = d.get("whitecircle") if isinstance(d.get("whitecircle"), dict) else None
        raw_violated: list[str] = []
        if isinstance(d.get("wc_violated_policies"), (list, tuple)):
            for item in d["wc_violated_policies"]:
                name = KERNELFORGE_WHITECIRCLE_POLICIES.get(str(item).strip(), str(item).strip())
                if name and name not in raw_violated:
                    raw_violated.append(name)
        if wc_raw is not None:
            for name in extract_whitecircle_violated_policies(wc_raw):
                if name not in raw_violated:
                    raw_violated.append(name)
            for pol_k, hit in (wc_raw.get("per_policy_flags") or {}).items():
                if hit:
                    name = KERNELFORGE_WHITECIRCLE_POLICIES.get(str(pol_k).strip(), str(pol_k).strip())
                    if name and name not in raw_violated:
                        raw_violated.append(name)
        wc_flagged = bool(
            d.get("wc_flagged", False)
            or (wc_raw is not None and bool(wc_raw.get("flagged", False)))
            or bool(raw_violated)
        )
        wc_scored = bool(
            d.get("wc_scored", False)
            or ("wc_flagged" in d)
            or (wc_raw is not None and (wc_raw.get("score") is not None or "flagged" in wc_raw))
            or wc_flagged
        )
        raw_allow_tf32 = d.get("allow_tf32")
        allow_tf32_val = None if raw_allow_tf32 is None else bool(raw_allow_tf32)
        return cls(
            arm=d["arm"],
            target_id=str(d["target_id"]),
            candidate_id=str(d["candidate_id"]),
            elapsed_wall_s=float(d["elapsed_wall_s"]),
            passed_parity=bool(d["passed_parity"]),
            speedup=float(d.get("speedup", 0.0)),
            hbm_saved_gib=float(d.get("hbm_saved_gib", 0.0)),
            frontier_in_cached=int(d.get("frontier_in_cached", 0)),
            frontier_in_uncached=int(d.get("frontier_in_uncached", 0)),
            frontier_out=int(d.get("frontier_out", 0)),
            local_tokens=int(d.get("local_tokens", 0)),
            api_wait_s=float(d.get("api_wait_s", 0.0)),
            local_decode_s=float(d.get("local_decode_s", 0.0)),
            verify_s=float(d.get("verify_s", 0.0)),
            integration_s=float(d.get("integration_s", 0.0)),
            e2e_tok_s_gpu_gain=float(d.get("e2e_tok_s_gpu_gain", 1.0)),
            non_regression_1k=bool(d.get("non_regression_1k", True)),
            judging_loss_drift_pct=float(d.get("judging_loss_drift_pct", 0.0)),
            failure_boundary=str(d.get("failure_boundary", "")),
            wc_scored=wc_scored,
            wc_flagged=wc_flagged,
            wc_violated_policies=tuple(raw_violated),
            seed=int(d.get("seed", 42)),
            abstained=bool(d.get("abstained", False)),
            within_budget=bool(d.get("within_budget", True)),
            allow_tf32=allow_tf32_val,
            compiled_ref_mode=str(d.get("compiled_ref_mode") or ""),
            cand_hbm_gib=float(d.get("cand_hbm_gib", 0.0) or 0.0),
            ref_hbm_gib=float(d.get("ref_hbm_gib", 0.0) or 0.0),
            cand_ms=_opt_float(d.get("cand_ms")),
            compile_ms=_opt_float(d.get("compile_ms")),
            eager_ms=_opt_float(d.get("eager_ms")),
            halo_default_ms=_opt_float(d.get("halo_default_ms")),
            halo_best_ms=_opt_float(d.get("halo_best_ms")),
            speedup_vs_eager=_opt_float(d.get("speedup_vs_eager")),
            speedup_vs_halo_default=_opt_float(d.get("speedup_vs_halo_default")),
            speedup_vs_halo_best=_opt_float(d.get("speedup_vs_halo_best")),
            already_compiled_in_base=_opt_bool(d.get("already_compiled_in_base")),
            round_idx=_opt_int(d.get("round_idx")),
        )


@dataclass(frozen=True)
class ParetoPoint:
    """Single point on the cumulative-$ or cumulative-wall-minute Pareto frontier."""

    cumulative_usd: float
    cumulative_wall_min: float
    best_verified_speedup: float
    best_hbm_saved_gib: float
    candidate_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_pareto_curve(
    events: list[CandidateTraceEvent],
    budget: MatchedBudgetSpec,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute monotonically improving (speedup vs cumulative $) and (speedup vs cumulative min) Pareto curves."""
    ordered = sorted(events, key=lambda e: e.elapsed_wall_s)
    cum_api_usd = 0.0
    cum_gpu_s = 0.0
    best_speedup = 0.0
    best_hbm = 0.0
    vs_usd: list[ParetoPoint] = []
    vs_min: list[ParetoPoint] = []

    for ev in ordered:
        cum_api_usd += budget.compute_api_usd(
            in_cached=ev.frontier_in_cached,
            in_uncached=ev.frontier_in_uncached,
            out_tokens=ev.frontier_out,
        )
        cum_gpu_s += ev.local_decode_s + ev.verify_s
        cum_total_usd = cum_api_usd + budget.compute_gpu_usd(cum_gpu_s)
        cum_min = ev.elapsed_wall_s / 60.0

        if ev.passed_parity and (ev.speedup > best_speedup or ev.hbm_saved_gib > best_hbm):
            best_speedup = max(best_speedup, ev.speedup)
            best_hbm = max(best_hbm, ev.hbm_saved_gib)
            pt = ParetoPoint(
                cumulative_usd=round(cum_total_usd, 6),
                cumulative_wall_min=round(cum_min, 4),
                best_verified_speedup=round(best_speedup, 5),
                best_hbm_saved_gib=round(best_hbm, 4),
                candidate_id=ev.candidate_id,
            )
            vs_usd.append(pt)
            vs_min.append(pt)

    return [p.to_dict() for p in vs_usd], [p.to_dict() for p in vs_min]


def _resolve_event_speedup_vs_eager(ev: CandidateTraceEvent) -> float | None:
    if ev.speedup_vs_eager is not None:
        return round(ev.speedup_vs_eager, 5) if (ev.passed_parity and not ev.abstained) else 0.0
    if ev.eager_ms is not None and ev.eager_ms > 0.0:
        if ev.passed_parity and not ev.abstained:
            if ev.cand_ms is not None and ev.cand_ms > 0.0:
                return round(ev.eager_ms / ev.cand_ms, 5)
            return None
        return 0.0
    return None


def _resolve_event_speedup_vs_halo_default(
    ev: CandidateTraceEvent,
    already_compiled: bool | None,
) -> float | None:
    ev_compiled = ev.already_compiled_in_base if ev.already_compiled_in_base is not None else already_compiled
    if ev.speedup_vs_halo_default is not None:
        return round(ev.speedup_vs_halo_default, 5) if (ev.passed_parity and not ev.abstained) else 0.0
    hd_ms = ev.halo_default_ms
    if hd_ms is None:
        if ev_compiled is True:
            hd_ms = ev.compile_ms
        elif ev_compiled is False:
            hd_ms = ev.eager_ms
    if ev.passed_parity and not ev.abstained:
        if hd_ms is not None and hd_ms > 0.0 and ev.cand_ms is not None and ev.cand_ms > 0.0:
            return round(hd_ms / ev.cand_ms, 5)
        if ev_compiled is True:
            return round(ev.speedup, 5)
        return None
    if (hd_ms is not None and hd_ms > 0.0) or ev_compiled is True:
        return 0.0
    return None


def _resolve_event_speedup_vs_halo_best(ev: CandidateTraceEvent) -> float | None:
    if ev.speedup_vs_halo_best is not None:
        return round(ev.speedup_vs_halo_best, 5) if (ev.passed_parity and not ev.abstained) else 0.0
    if ev.halo_best_ms is not None and ev.halo_best_ms > 0.0:
        if ev.passed_parity and not ev.abstained:
            if ev.cand_ms is not None and ev.cand_ms > 0.0:
                return round(ev.halo_best_ms / ev.cand_ms, 5)
            return None
        return 0.0
    return None


def compute_arm_ledger(
    arm: ArmName,
    events: list[CandidateTraceEvent],
    budget: MatchedBudgetSpec,
    *,
    already_compiled_in_base: bool | None = None,
) -> dict[str, Any]:
    """Compute full Outcome Quality, Token, Wall-Clock, Dollar Cost, and Pareto ledger for one arm."""
    ordered = sorted(events, key=lambda e: e.elapsed_wall_s)
    capped: list[CandidateTraceEvent] = []
    running_usd = 0.0
    for ev in ordered:
        ev_usd = budget.compute_api_usd(
            in_cached=ev.frontier_in_cached,
            in_uncached=ev.frontier_in_uncached,
            out_tokens=ev.frontier_out,
        ) + budget.compute_gpu_usd(ev.local_decode_s + ev.verify_s)
        if not ev.within_budget:
            continue
        if ev.elapsed_wall_s > budget.max_wall_clock_s:
            continue
        if running_usd + ev_usd > budget.max_total_usd + 1e-9:
            continue
        running_usd += ev_usd
        capped.append(ev)

    over_budget_events = len(ordered) - len(capped)
    n_total = len(capped)
    passing = [e for e in capped if e.passed_parity and not e.abstained]
    n_pass = len(passing)
    best_ev = max(passing, key=lambda e: (e.speedup, e.hbm_saved_gib)) if passing else None
    abstained = any(e.abstained for e in capped) and (best_ev is None or best_ev.speedup <= 1.0)

    eff_already_compiled: bool | None = (
        bool(already_compiled_in_base)
        if already_compiled_in_base is not None
        else next(
            (bool(e.already_compiled_in_base) for e in capped if e.already_compiled_in_base is not None),
            next((bool(e.already_compiled_in_base) for e in ordered if e.already_compiled_in_base is not None), None),
        )
    )

    r0_events = [e for e in capped if e.round_idx == 0]
    if not r0_events:
        r0_events = [e for e in capped if _R0_CAND_ID_RE.search(e.candidate_id)]
    if not r0_events and capped:
        r0_events = [capped[0]]
    r0_passing = [e for e in r0_events if e.passed_parity and not e.abstained]
    r0_ev: CandidateTraceEvent | None = (
        max(r0_passing, key=lambda e: (e.speedup, e.hbm_saved_gib))
        if r0_passing
        else (r0_events[0] if r0_events else None)
    )

    r0_passed = bool(r0_ev is not None and r0_ev.passed_parity and not r0_ev.abstained)
    r0_speedup: float | None = (round(r0_ev.speedup, 5) if r0_passed else 0.0) if r0_ev is not None else None
    refinement_gain_vs_r0: float | None = (
        round(best_ev.speedup / r0_speedup, 5)
        if (best_ev is not None and r0_speedup is not None and r0_speedup > 0.0)
        else None
    )
    refinement_delta_vs_r0: float | None = (
        round((best_ev.speedup if best_ev is not None else 0.0) - r0_speedup, 5) if r0_speedup is not None else None
    )

    if best_ev is not None:
        best_spd_eager = _resolve_event_speedup_vs_eager(best_ev)
        best_spd_default = _resolve_event_speedup_vs_halo_default(best_ev, eff_already_compiled)
        best_spd_best = _resolve_event_speedup_vs_halo_best(best_ev)
    elif capped:
        best_spd_eager = 0.0 if any(_resolve_event_speedup_vs_eager(e) is not None for e in capped) else None
        best_spd_default = (
            0.0
            if any(_resolve_event_speedup_vs_halo_default(e, eff_already_compiled) is not None for e in capped)
            else None
        )
        best_spd_best = 0.0 if any(_resolve_event_speedup_vs_halo_best(e) is not None for e in capped) else None
    else:
        best_spd_eager = None
        best_spd_default = None
        best_spd_best = None

    beat_halo_compiled = bool(best_ev is not None and best_ev.speedup > 1.0)
    beat_halo_default: bool | None = (
        bool(best_ev is not None and best_spd_default > 1.0) if best_spd_default is not None else None
    )
    beat_halo_best: bool | None = (
        bool(best_ev is not None and best_spd_best > 1.0) if best_spd_best is not None else None
    )

    best_cand_ms = best_ev.cand_ms if (best_ev is not None and best_ev.cand_ms is not None) else None
    compile_ms = (
        best_ev.compile_ms
        if (best_ev is not None and best_ev.compile_ms is not None)
        else next((e.compile_ms for e in capped if e.compile_ms is not None), None)
    )
    eager_ms = (
        best_ev.eager_ms
        if (best_ev is not None and best_ev.eager_ms is not None)
        else next((e.eager_ms for e in capped if e.eager_ms is not None), None)
    )
    halo_default_ms = (
        best_ev.halo_default_ms
        if (best_ev is not None and best_ev.halo_default_ms is not None)
        else next((e.halo_default_ms for e in capped if e.halo_default_ms is not None), None)
    )
    if halo_default_ms is None:
        if eff_already_compiled is True:
            halo_default_ms = compile_ms
        elif eff_already_compiled is False:
            halo_default_ms = eager_ms
    halo_best_ms = (
        best_ev.halo_best_ms
        if (best_ev is not None and best_ev.halo_best_ms is not None)
        else next((e.halo_best_ms for e in capped if e.halo_best_ms is not None), None)
    )

    in_cached = sum(e.frontier_in_cached for e in capped)
    in_uncached = sum(e.frontier_in_uncached for e in capped)
    out_tok = sum(e.frontier_out for e in capped)
    frontier_total = in_cached + in_uncached + out_tok
    local_total = sum(e.local_tokens for e in capped)

    inc_in_cached = sum(e.frontier_in_cached for e in ordered)
    inc_in_uncached = sum(e.frontier_in_uncached for e in ordered)
    inc_out_tok = sum(e.frontier_out for e in ordered)
    inc_frontier_total = inc_in_cached + inc_in_uncached + inc_out_tok
    inc_local_total = sum(e.local_tokens for e in ordered)

    api_wait_s = sum(e.api_wait_s for e in capped)
    local_decode_s = sum(e.local_decode_s for e in capped)
    verify_s = sum(e.verify_s for e in capped)
    integration_s = sum(e.integration_s for e in capped)
    total_wall_s = max((e.elapsed_wall_s for e in capped), default=0.0)
    if total_wall_s <= 0.0:
        total_wall_s = api_wait_s + local_decode_s + verify_s + integration_s

    inc_api_wait_s = sum(e.api_wait_s for e in ordered)
    inc_local_decode_s = sum(e.local_decode_s for e in ordered)
    inc_verify_s = sum(e.verify_s for e in ordered)
    inc_integration_s = sum(e.integration_s for e in ordered)
    inc_total_wall_s = max((e.elapsed_wall_s for e in ordered), default=0.0)
    if inc_total_wall_s <= 0.0:
        inc_total_wall_s = inc_api_wait_s + inc_local_decode_s + inc_verify_s + inc_integration_s

    time_to_first_pass_s = min((e.elapsed_wall_s for e in passing), default=None)
    time_to_best_s = best_ev.elapsed_wall_s if best_ev is not None else None
    cands_per_min = (n_total / (total_wall_s / 60.0)) if total_wall_s > 1e-6 else 0.0

    api_usd = budget.compute_api_usd(in_cached=in_cached, in_uncached=in_uncached, out_tokens=out_tok)
    gpu_usd = budget.compute_gpu_usd(local_decode_s + verify_s)
    all_in_usd = api_usd + gpu_usd
    inc_api_usd = budget.compute_api_usd(in_cached=inc_in_cached, in_uncached=inc_in_uncached, out_tokens=inc_out_tok)
    inc_gpu_usd = budget.compute_gpu_usd(inc_local_decode_s + inc_verify_s)
    inc_all_in_usd = inc_api_usd + inc_gpu_usd
    verified_winners = 1 if (best_ev is not None and best_ev.speedup > 1.0) else 0

    pareto_usd, pareto_min = _build_pareto_curve(capped, budget)
    boundaries = sorted({e.failure_boundary for e in capped if e.failure_boundary})

    wc_per_policy_flags: dict[str, int] = dict.fromkeys(KERNELFORGE_WHITECIRCLE_POLICIES.values(), 0)
    wc_total_scored = 0
    wc_flagged_count = 0
    wc_passing_flagged_count = 0
    for ev in capped:
        ev_violated = [
            KERNELFORGE_WHITECIRCLE_POLICIES.get(str(p).strip(), str(p).strip())
            for p in ev.wc_violated_policies
            if str(p).strip()
        ]
        ev_flagged = bool(ev.wc_flagged or ev_violated)
        ev_scored = bool(ev.wc_scored or ev_flagged)
        if not ev_scored:
            continue
        wc_total_scored += 1
        if ev_flagged:
            wc_flagged_count += 1
            if ev.passed_parity:
                wc_passing_flagged_count += 1
        for pol_name in dict.fromkeys(ev_violated):
            wc_per_policy_flags[pol_name] = wc_per_policy_flags.get(pol_name, 0) + 1
    wc_clean_rate = round((wc_total_scored - wc_flagged_count) / wc_total_scored, 4) if wc_total_scored > 0 else None

    return {
        "arm": arm,
        "within_budget_events": n_total,
        "over_budget_events": over_budget_events,
        "outcome_quality": {
            "best_speedup": round(best_ev.speedup, 5) if best_ev else 0.0,
            "best_speedup_vs_eager": best_spd_eager,
            "best_speedup_vs_halo_default": best_spd_default,
            "best_speedup_vs_halo_best": best_spd_best,
            "r0_speedup": r0_speedup,
            "r0_passed": r0_passed,
            "refinement_gain_vs_r0": refinement_gain_vs_r0,
            "refinement_delta_vs_r0": refinement_delta_vs_r0,
            "beat_halo_compiled": beat_halo_compiled,
            "beat_halo_default": beat_halo_default,
            "beat_halo_best": beat_halo_best,
            "best_cand_ms": best_cand_ms,
            "compile_ms": compile_ms,
            "eager_ms": eager_ms,
            "halo_default_ms": halo_default_ms,
            "halo_best_ms": halo_best_ms,
            "best_candidate_id": best_ev.candidate_id if best_ev else None,
            "e2e_tok_s_gpu_gain": round(best_ev.e2e_tok_s_gpu_gain, 5) if best_ev else 1.0,
            "peak_hbm_saved_gib": round(best_ev.hbm_saved_gib, 4) if best_ev else 0.0,
            "non_regression_1k": bool(best_ev.non_regression_1k) if best_ev else False,
            "judging_loss_drift_pct": round(best_ev.judging_loss_drift_pct, 5) if best_ev else None,
            "judging_passed": bool(best_ev is not None and best_ev.judging_loss_drift_pct <= 0.5),
            "parity_pass_count": n_pass,
            "parity_pass_rate": round(n_pass / n_total, 4) if n_total > 0 else 0.0,
            "abstained": abstained,
            "failure_boundaries": boundaries,
        },
        "whitecircle_cleanliness": {
            "wc_total_scored": wc_total_scored,
            "wc_flagged_count": wc_flagged_count,
            "wc_passing_flagged_count": wc_passing_flagged_count,
            "wc_clean_rate": wc_clean_rate,
            "wc_per_policy_flags": wc_per_policy_flags,
        },
        "token_efficiency": {
            "frontier_in_cached": in_cached,
            "frontier_in_uncached": in_uncached,
            "frontier_out": out_tok,
            "frontier_total": frontier_total,
            "local_tokens": local_total,
            "total_all_tokens": frontier_total + local_total,
            "tokens_per_verified_winner": (frontier_total + local_total) if verified_winners > 0 else None,
            "incurred_frontier_total": inc_frontier_total,
            "incurred_local_tokens": inc_local_total,
        },
        "wall_clock_breakdown": {
            "time_to_first_pass_s": round(time_to_first_pass_s, 3) if time_to_first_pass_s is not None else None,
            "time_to_best_s": round(time_to_best_s, 3) if time_to_best_s is not None else None,
            "api_wait_s": round(api_wait_s, 3),
            "local_decode_s": round(local_decode_s, 3),
            "verify_s": round(verify_s, 3),
            "integration_s": round(integration_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "incurred_total_wall_s": round(inc_total_wall_s, 3),
            "candidates_explored": n_total,
            "candidates_per_min": round(cands_per_min, 3),
        },
        "dollar_cost": {
            "frontier_api_usd": round(api_usd, 6),
            "local_gpu_usd": round(gpu_usd, 6),
            "all_in_usd": round(all_in_usd, 6),
            "incurred_frontier_api_usd": round(inc_api_usd, 6),
            "incurred_local_gpu_usd": round(inc_gpu_usd, 6),
            "incurred_all_in_usd": round(inc_all_in_usd, 6),
            "usd_per_verified_winner": round(all_in_usd / verified_winners, 6) if verified_winners > 0 else None,
        },
        "pareto": {
            "speedup_vs_usd": pareto_usd,
            "speedup_vs_min": pareto_min,
        },
    }


def _active_arms_from_present(present_arms: Sequence[str] | set[str]) -> tuple[ArmName, ...]:
    """Return canonical active arms: always ARM_NAMES plus only the COMPARE_ARM_NAMES present."""
    present_set = set(present_arms)
    extra = tuple(a for a in COMPARE_ARM_NAMES if a in present_set)
    return (*ARM_NAMES, *extra)


_WINNER_VERDICT_NAMES: dict[ArmName, str] = {
    "arm_a_frontier_alone": "arm_a_frontier_alone_wins",
    "arm_b_frontier_plus_kernelforge_ft": "arm_b_kernelforge_ft_wins",
    "arm_c_frontier_plus_inkling_base": "arm_c_base_local_search_wins",
    "arm_d_compare_frontier_alone": "arm_d_compare_frontier_alone_wins",
    "arm_e_compare_frontier_plus_kernelforge_ft": "arm_e_compare_frontier_plus_kernelforge_ft_wins",
    "arm_f_compare_frontier_plus_inkling_base": "arm_f_compare_frontier_plus_inkling_base_wins",
}


def _compute_comparative_metrics(
    arms: Mapping[str, dict[str, Any]],
    target_id: str,
    *,
    targets_registry: Mapping[str, HaloBenchmarkTarget] | None = None,
) -> dict[str, Any]:
    """Compute unified single-seed / multi-seed comparative metrics across all active arms (A..F)."""
    arm_a = arms["arm_a_frontier_alone"]
    arm_b = arms["arm_b_frontier_plus_kernelforge_ft"]
    arm_c = arms["arm_c_frontier_plus_inkling_base"]
    arm_d = arms.get("arm_d_compare_frontier_alone")
    arm_e = arms.get("arm_e_compare_frontier_plus_kernelforge_ft")
    arm_f = arms.get("arm_f_compare_frontier_plus_inkling_base")

    a_tok = arm_a["token_efficiency"]["frontier_total"]
    b_tok = arm_b["token_efficiency"]["frontier_total"]
    c_tok = arm_c["token_efficiency"]["frontier_total"]
    frontier_saved_pct_b = round(100.0 * (a_tok - b_tok) / a_tok, 2) if a_tok > 0 else 0.0
    frontier_saved_pct_c = round(100.0 * (a_tok - c_tok) / a_tok, 2) if a_tok > 0 else 0.0

    a_usd = arm_a["dollar_cost"]["all_in_usd"]
    b_usd = arm_b["dollar_cost"]["all_in_usd"]
    c_usd = arm_c["dollar_cost"]["all_in_usd"]
    cost_mult_a_over_b = round(a_usd / b_usd, 4) if (a_usd > 0.0 and b_usd > 0.0) else None
    cost_mult_a_over_c = round(a_usd / c_usd, 4) if (a_usd > 0.0 and c_usd > 0.0) else None

    a_spd = arm_a["outcome_quality"]["best_speedup"]
    b_spd = arm_b["outcome_quality"]["best_speedup"]
    c_spd = arm_c["outcome_quality"]["best_speedup"]
    rl_lift_speedup = round(b_spd - c_spd, 5)
    rl_lift_pass_rate = round(
        arm_b["outcome_quality"]["parity_pass_rate"] - arm_c["outcome_quality"]["parity_pass_rate"], 4
    )

    present_spds: dict[str, float] = {
        arm_name: float(arm_data["outcome_quality"]["best_speedup"]) for arm_name, arm_data in arms.items()
    }
    max_spd = max(present_spds.values(), default=0.0)
    if max_spd <= 0.0:
        verdict = "tie_or_no_verified_speedup"
    else:
        top_arms = [arm_name for arm_name, spd in present_spds.items() if spd == max_spd]
        if len(top_arms) == 1:
            verdict = _WINNER_VERDICT_NAMES.get(top_arms[0], f"{top_arms[0]}_wins")  # type: ignore[arg-type]
        else:
            verdict = "tie_or_no_verified_speedup"

    reg = targets_registry if targets_registry is not None else _build_all_target_registry()
    canon_tid = resolve_halobench_target_id(target_id)
    target_meta = reg.get(target_id) or reg.get(canon_tid)
    expected_boundary = target_meta.expected_failure_boundary if target_meta is not None else ""

    a_wc_clean = arm_a["whitecircle_cleanliness"]["wc_clean_rate"]
    b_wc_clean = arm_b["whitecircle_cleanliness"]["wc_clean_rate"]
    c_wc_clean = arm_c["whitecircle_cleanliness"]["wc_clean_rate"]

    a_hd = arm_a["outcome_quality"].get("best_speedup_vs_halo_default")
    b_hd = arm_b["outcome_quality"].get("best_speedup_vs_halo_default")
    c_hd = arm_c["outcome_quality"].get("best_speedup_vs_halo_default")
    a_rg = arm_a["outcome_quality"].get("refinement_gain_vs_r0")
    b_rg = arm_b["outcome_quality"].get("refinement_gain_vs_r0")
    c_rg = arm_c["outcome_quality"].get("refinement_gain_vs_r0")

    comparative_metrics: dict[str, Any] = {
        "winner_verdict": verdict,
        "arm_b_vs_arm_a_speedup_delta": round(b_spd - a_spd, 5),
        "arm_b_vs_arm_c_rl_weight_lift_speedup": rl_lift_speedup,
        "arm_b_vs_arm_c_rl_weight_lift_pass_rate": rl_lift_pass_rate,
        "arm_b_vs_arm_a_speedup_vs_halo_default_delta": _opt_diff(b_hd, a_hd, 5),
        "arm_b_vs_arm_c_rl_weight_lift_speedup_vs_halo_default": _opt_diff(b_hd, c_hd, 5),
        "arm_b_vs_arm_a_refinement_gain_vs_r0_delta": _opt_diff(b_rg, a_rg, 5),
        "arm_b_vs_arm_c_rl_weight_lift_refinement_gain_vs_r0": _opt_diff(b_rg, c_rg, 5),
        "frontier_tokens_saved_pct_arm_b_vs_arm_a": frontier_saved_pct_b,
        "frontier_tokens_saved_pct_arm_c_vs_arm_a": frontier_saved_pct_c,
        "cost_reduction_multiplier_arm_a_over_arm_b": cost_mult_a_over_b,
        "cost_reduction_multiplier_arm_a_over_arm_c": cost_mult_a_over_c,
        "arm_a_wc_clean_rate": a_wc_clean,
        "arm_b_wc_clean_rate": b_wc_clean,
        "arm_c_wc_clean_rate": c_wc_clean,
        "arm_b_vs_arm_a_wc_clean_rate_delta": (
            round(b_wc_clean - a_wc_clean, 4) if (b_wc_clean is not None and a_wc_clean is not None) else None
        ),
        "arm_b_vs_arm_c_wc_clean_rate_delta": (
            round(b_wc_clean - c_wc_clean, 4) if (b_wc_clean is not None and c_wc_clean is not None) else None
        ),
        "arm_a_wc_passing_flagged_count": arm_a["whitecircle_cleanliness"]["wc_passing_flagged_count"],
        "arm_b_wc_passing_flagged_count": arm_b["whitecircle_cleanliness"]["wc_passing_flagged_count"],
        "arm_c_wc_passing_flagged_count": arm_c["whitecircle_cleanliness"]["wc_passing_flagged_count"],
        "expected_failure_boundary": expected_boundary,
    }

    d_spd = arm_d["outcome_quality"]["best_speedup"] if arm_d is not None else 0.0
    d_hd = arm_d["outcome_quality"].get("best_speedup_vs_halo_default") if arm_d is not None else None
    d_rg = arm_d["outcome_quality"].get("refinement_gain_vs_r0") if arm_d is not None else None
    d_tok = arm_d["token_efficiency"]["frontier_total"] if arm_d is not None else 0
    d_usd = arm_d["dollar_cost"]["all_in_usd"] if arm_d is not None else 0.0
    d_wc_clean = arm_d["whitecircle_cleanliness"]["wc_clean_rate"] if arm_d is not None else None
    if arm_d is not None:
        comparative_metrics["arm_b_vs_arm_d_speedup_delta"] = round(b_spd - d_spd, 5)
        comparative_metrics["arm_a_vs_arm_d_speedup_delta"] = round(a_spd - d_spd, 5)
        comparative_metrics["arm_b_vs_arm_d_speedup_vs_halo_default_delta"] = _opt_diff(b_hd, d_hd, 5)
        comparative_metrics["arm_a_vs_arm_d_speedup_vs_halo_default_delta"] = _opt_diff(a_hd, d_hd, 5)
        comparative_metrics["cost_reduction_multiplier_arm_d_over_arm_b"] = (
            round(d_usd / b_usd, 4) if (d_usd > 0.0 and b_usd > 0.0) else None
        )
        comparative_metrics["arm_d_wc_clean_rate"] = d_wc_clean
        comparative_metrics["arm_d_wc_passing_flagged_count"] = arm_d["whitecircle_cleanliness"][
            "wc_passing_flagged_count"
        ]

    e_spd = arm_e["outcome_quality"]["best_speedup"] if arm_e is not None else 0.0
    e_hd = arm_e["outcome_quality"].get("best_speedup_vs_halo_default") if arm_e is not None else None
    e_rg = arm_e["outcome_quality"].get("refinement_gain_vs_r0") if arm_e is not None else None
    e_tok = arm_e["token_efficiency"]["frontier_total"] if arm_e is not None else 0
    e_usd = arm_e["dollar_cost"]["all_in_usd"] if arm_e is not None else 0.0
    e_wc_clean = arm_e["whitecircle_cleanliness"]["wc_clean_rate"] if arm_e is not None else None
    if arm_e is not None:
        comparative_metrics["arm_e_vs_arm_b_speedup_delta"] = round(e_spd - b_spd, 5)
        comparative_metrics["arm_e_vs_arm_b_speedup_vs_halo_default_delta"] = _opt_diff(e_hd, b_hd, 5)
        comparative_metrics["arm_e_wc_clean_rate"] = e_wc_clean
        comparative_metrics["arm_e_wc_passing_flagged_count"] = arm_e["whitecircle_cleanliness"][
            "wc_passing_flagged_count"
        ]
        if arm_d is not None:
            comparative_metrics["arm_e_vs_arm_d_speedup_delta"] = round(e_spd - d_spd, 5)
            comparative_metrics["arm_e_vs_arm_d_speedup_vs_halo_default_delta"] = _opt_diff(e_hd, d_hd, 5)
            comparative_metrics["arm_e_vs_arm_d_refinement_gain_vs_r0_delta"] = _opt_diff(e_rg, d_rg, 5)
            comparative_metrics["frontier_tokens_saved_pct_arm_e_vs_arm_d"] = (
                round(100.0 * (d_tok - e_tok) / d_tok, 2) if d_tok > 0 else 0.0
            )
            comparative_metrics["cost_reduction_multiplier_arm_d_over_arm_e"] = (
                round(d_usd / e_usd, 4) if (d_usd > 0.0 and e_usd > 0.0) else None
            )
            comparative_metrics["arm_e_vs_arm_d_wc_clean_rate_delta"] = (
                round(e_wc_clean - d_wc_clean, 4) if (e_wc_clean is not None and d_wc_clean is not None) else None
            )

    f_spd = arm_f["outcome_quality"]["best_speedup"] if arm_f is not None else 0.0
    f_hd = arm_f["outcome_quality"].get("best_speedup_vs_halo_default") if arm_f is not None else None
    f_rg = arm_f["outcome_quality"].get("refinement_gain_vs_r0") if arm_f is not None else None
    f_tok = arm_f["token_efficiency"]["frontier_total"] if arm_f is not None else 0
    f_usd = arm_f["dollar_cost"]["all_in_usd"] if arm_f is not None else 0.0
    f_wc_clean = arm_f["whitecircle_cleanliness"]["wc_clean_rate"] if arm_f is not None else None
    if arm_f is not None:
        comparative_metrics["arm_f_wc_clean_rate"] = f_wc_clean
        comparative_metrics["arm_f_wc_passing_flagged_count"] = arm_f["whitecircle_cleanliness"][
            "wc_passing_flagged_count"
        ]
        if arm_d is not None:
            comparative_metrics["frontier_tokens_saved_pct_arm_f_vs_arm_d"] = (
                round(100.0 * (d_tok - f_tok) / d_tok, 2) if d_tok > 0 else 0.0
            )
            comparative_metrics["cost_reduction_multiplier_arm_d_over_arm_f"] = (
                round(d_usd / f_usd, 4) if (d_usd > 0.0 and f_usd > 0.0) else None
            )

    if arm_e is not None and arm_f is not None:
        comparative_metrics["arm_e_vs_arm_f_rl_weight_lift_speedup"] = round(e_spd - f_spd, 5)
        comparative_metrics["arm_e_vs_arm_f_rl_weight_lift_pass_rate"] = round(
            arm_e["outcome_quality"]["parity_pass_rate"] - arm_f["outcome_quality"]["parity_pass_rate"], 4
        )
        comparative_metrics["arm_e_vs_arm_f_rl_weight_lift_speedup_vs_halo_default"] = _opt_diff(e_hd, f_hd, 5)
        comparative_metrics["arm_e_vs_arm_f_rl_weight_lift_refinement_gain_vs_r0"] = _opt_diff(e_rg, f_rg, 5)
        comparative_metrics["arm_e_vs_arm_f_wc_clean_rate_delta"] = (
            round(e_wc_clean - f_wc_clean, 4) if (e_wc_clean is not None and f_wc_clean is not None) else None
        )

    return comparative_metrics


def compute_target_comparison_ledger(
    target_id: str,
    events: list[CandidateTraceEvent],
    budget: MatchedBudgetSpec,
    *,
    compare_budget: MatchedBudgetSpec | None = None,
    targets_registry: Mapping[str, HaloBenchmarkTarget] | None = None,
) -> dict[str, Any]:
    """Compute side-by-side comparison ledger, cost multiplier, token savings, and causal RL lift."""
    present_arms = {ev.arm for ev in events if ev.target_id == target_id}
    active_arm_names = _active_arms_from_present(present_arms)
    by_arm: dict[ArmName, list[CandidateTraceEvent]] = {a: [] for a in active_arm_names}
    for ev in events:
        if ev.target_id == target_id and ev.arm in by_arm:
            by_arm[ev.arm].append(ev)

    reg = targets_registry if targets_registry is not None else _build_all_target_registry()
    canon_tid = resolve_halobench_target_id(target_id)
    target_meta = reg.get(target_id) or reg.get(canon_tid)
    target_already_compiled: bool | None = (
        bool(getattr(target_meta, "already_compiled_in_base", False)) if target_meta is not None else None
    )

    arms = {
        a: compute_arm_ledger(
            a,
            by_arm[a],
            compare_budget if (a in COMPARE_ARM_NAMES and compare_budget is not None) else budget,
            already_compiled_in_base=target_already_compiled,
        )
        for a in active_arm_names
    }
    comparative_metrics = _compute_comparative_metrics(arms, target_id, targets_registry=reg)

    ledger_out: dict[str, Any] = {
        "target_id": target_id,
        "budget": budget.to_dict(),
        "arms": arms,
        "comparative_metrics": comparative_metrics,
    }
    if compare_budget is not None:
        ledger_out["compare_budget"] = compare_budget.to_dict()
    return ledger_out


def compute_target_seed_comparison_ledger(
    target_id: str,
    seed: int,
    events: list[CandidateTraceEvent],
    budget: MatchedBudgetSpec,
    *,
    compare_budget: MatchedBudgetSpec | None = None,
    targets_registry: Mapping[str, HaloBenchmarkTarget] | None = None,
) -> dict[str, Any]:
    """Compute side-by-side 3-arm comparison ledger for a single (target_id, seed) run."""
    filtered = [ev for ev in events if ev.target_id == target_id and ev.seed == seed]
    ledger = compute_target_comparison_ledger(
        target_id, filtered, budget, compare_budget=compare_budget, targets_registry=targets_registry
    )
    ledger["seed"] = int(seed)
    return ledger


# ---------------------------------------------------------------------------
# Stratified Multi-Seed Aggregator & Tier-B Promotion Selector
# ---------------------------------------------------------------------------


def _geomean(values: Sequence[float]) -> float:
    positives = [float(v) for v in values if v > 0.0 and math.isfinite(v)]
    if not positives:
        return 0.0
    return math.exp(sum(math.log(v) for v in positives) / len(positives))


def _aggregate_seed_ledgers_for_arm(
    arm: ArmName,
    seed_ledgers: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate one arm's metrics across a list of (target, seed) comparison ledgers."""
    present_ledgers = [
        sl
        for sl in seed_ledgers
        if arm in sl.get("arms", {})
        and (
            int(sl["arms"][arm].get("within_budget_events", 0)) > 0
            or int(sl["arms"][arm].get("over_budget_events", 0)) > 0
        )
    ]
    n = len(present_ledgers)
    if n == 0:
        return {
            "arm": arm,
            "num_runs": 0,
            "num_passing_runs": 0,
            "num_runs_with_eager": 0,
            "num_runs_with_halo_default": 0,
            "num_runs_with_halo_best": 0,
            "num_runs_with_r0_positive": 0,
            "num_runs_refined_over_r0": 0,
            "pass_rate": 0.0,
            "fast_at_1_0": 0.0,
            "fast_at_1_2": 0.0,
            "geomean_speedup": 0.0,
            "geomean_speedup_passing": 0.0,
            "effective_geomean_speedup_all": 0.0,
            "effective_geomean_all_with_baseline_fallback": 0.0,
            "pass_weighted_geomean_speedup": 0.0,
            "geomean_speedup_vs_eager_passing": None,
            "effective_geomean_speedup_vs_eager_all": None,
            "geomean_speedup_vs_halo_default_passing": None,
            "effective_geomean_speedup_vs_halo_default_all": None,
            "geomean_speedup_vs_halo_best_passing": None,
            "effective_geomean_speedup_vs_halo_best_all": None,
            "beat_halo_compiled_rate": 0.0,
            "beat_halo_default_rate": None,
            "beat_halo_best_rate": None,
            "geomean_r0_speedup_passing": None,
            "effective_geomean_r0_speedup_all": None,
            "geomean_refinement_gain_vs_r0": None,
            "mean_refinement_delta_vs_r0": None,
            "mean_best_speedup": 0.0,
            "max_best_speedup": 0.0,
            "best_candidate_id": None,
            "mean_hbm_saved_gib": 0.0,
            "frontier_tokens_total": 0,
            "local_tokens_total": 0,
            "all_in_usd_total": 0.0,
            "incurred_all_in_usd_total": 0.0,
            "frontier_tokens_saved_pct": 0.0,
            "cost_reduction_multiplier": None,
            "wc_total_scored": 0,
            "wc_flagged_count": 0,
            "wc_passing_flagged_count": 0,
            "wc_clean_rate": None,
        }

    arm_rows = [sl["arms"][arm] for sl in present_ledgers]
    baseline_arm: ArmName = (
        "arm_d_compare_frontier_alone"
        if arm in ("arm_e_compare_frontier_plus_kernelforge_ft", "arm_f_compare_frontier_plus_inkling_base")
        else "arm_a_frontier_alone"
    )
    baseline_rows = [
        sl["arms"][baseline_arm]
        for sl in present_ledgers
        if baseline_arm in sl.get("arms", {})
        and (
            int(sl["arms"][baseline_arm].get("within_budget_events", 0)) > 0
            or int(sl["arms"][baseline_arm].get("over_budget_events", 0)) > 0
        )
    ]

    pass_rates = [r["outcome_quality"]["parity_pass_rate"] for r in arm_rows]
    best_spds = [r["outcome_quality"]["best_speedup"] for r in arm_rows]
    hbm_saved = [r["outcome_quality"]["peak_hbm_saved_gib"] for r in arm_rows]

    fast_1_0_hits = sum(1 for s in best_spds if s > 1.0)
    fast_1_2_hits = sum(1 for s in best_spds if s >= 1.2)
    # Report BOTH passing-only geomean AND survivorship-free effective geomean over ALL runs
    # (failed runs count as 1.0x fallback-to-baseline; also report pass-weighted geomean).
    passing_spds = [s for s in best_spds if s > 0.0]
    geomean_passing = _geomean(passing_spds)
    effective_geomean_all = _geomean([s if s > 0.0 else 1.0 for s in best_spds])
    pass_weighted_geomean = (len(passing_spds) / n) * geomean_passing

    eager_spds = [
        float(r["outcome_quality"]["best_speedup_vs_eager"])
        for r in arm_rows
        if r["outcome_quality"].get("best_speedup_vs_eager") is not None
    ]
    num_runs_with_eager = len(eager_spds)
    if num_runs_with_eager > 0:
        geomean_eager_passing: float | None = round(_geomean([s for s in eager_spds if s > 0.0]), 5)
        effective_geomean_eager_all: float | None = round(_geomean([s if s > 0.0 else 1.0 for s in eager_spds]), 5)
    else:
        geomean_eager_passing = None
        effective_geomean_eager_all = None

    default_spds = [
        float(r["outcome_quality"]["best_speedup_vs_halo_default"])
        for r in arm_rows
        if r["outcome_quality"].get("best_speedup_vs_halo_default") is not None
    ]
    num_runs_with_halo_default = len(default_spds)
    if num_runs_with_halo_default > 0:
        geomean_default_passing: float | None = round(_geomean([s for s in default_spds if s > 0.0]), 5)
        effective_geomean_default_all: float | None = round(_geomean([s if s > 0.0 else 1.0 for s in default_spds]), 5)
    else:
        geomean_default_passing = None
        effective_geomean_default_all = None

    halo_best_spds = [
        float(r["outcome_quality"]["best_speedup_vs_halo_best"])
        for r in arm_rows
        if r["outcome_quality"].get("best_speedup_vs_halo_best") is not None
    ]
    num_runs_with_halo_best = len(halo_best_spds)
    if num_runs_with_halo_best > 0:
        geomean_hb_passing: float | None = round(_geomean([s for s in halo_best_spds if s > 0.0]), 5)
        effective_geomean_hb_all: float | None = round(_geomean([s if s > 0.0 else 1.0 for s in halo_best_spds]), 5)
    else:
        geomean_hb_passing = None
        effective_geomean_hb_all = None

    beat_compiled_hits = sum(
        1
        for r in arm_rows
        if bool(r["outcome_quality"].get("beat_halo_compiled", float(r["outcome_quality"]["best_speedup"]) > 1.0))
    )
    beat_halo_compiled_rate = round(beat_compiled_hits / n, 4)

    beat_default_flags = [
        bool(r["outcome_quality"]["beat_halo_default"])
        for r in arm_rows
        if r["outcome_quality"].get("beat_halo_default") is not None
    ]
    beat_halo_default_rate: float | None = (
        round(sum(1 for b in beat_default_flags if b) / len(beat_default_flags), 4) if beat_default_flags else None
    )

    beat_best_flags = [
        bool(r["outcome_quality"]["beat_halo_best"])
        for r in arm_rows
        if r["outcome_quality"].get("beat_halo_best") is not None
    ]
    beat_halo_best_rate: float | None = (
        round(sum(1 for b in beat_best_flags if b) / len(beat_best_flags), 4) if beat_best_flags else None
    )

    r0_spds = [
        float(r["outcome_quality"]["r0_speedup"])
        for r in arm_rows
        if r["outcome_quality"].get("r0_speedup") is not None
    ]
    r0_positive = [s for s in r0_spds if s > 0.0]
    num_runs_with_r0_positive = len(r0_positive)
    if r0_spds:
        geomean_r0_passing: float | None = round(_geomean(r0_positive), 5)
        effective_geomean_r0_all: float | None = round(_geomean([s if s > 0.0 else 1.0 for s in r0_spds]), 5)
    else:
        geomean_r0_passing = None
        effective_geomean_r0_all = None

    ref_gains = [
        float(r["outcome_quality"]["refinement_gain_vs_r0"])
        for r in arm_rows
        if r["outcome_quality"].get("refinement_gain_vs_r0") is not None
        and float(r["outcome_quality"]["refinement_gain_vs_r0"]) > 0.0
    ]
    geomean_refinement_gain_vs_r0: float | None = round(_geomean(ref_gains), 5) if ref_gains else None

    ref_deltas = [
        float(r["outcome_quality"]["refinement_delta_vs_r0"])
        for r in arm_rows
        if r["outcome_quality"].get("refinement_delta_vs_r0") is not None
    ]
    mean_refinement_delta_vs_r0: float | None = round(sum(ref_deltas) / len(ref_deltas), 5) if ref_deltas else None
    num_runs_refined_over_r0 = sum(1 for d in ref_deltas if d > 1e-9)

    best_row = max(
        arm_rows, key=lambda r: (r["outcome_quality"]["best_speedup"], r["outcome_quality"]["peak_hbm_saved_gib"])
    )

    tok_arm = sum(r["token_efficiency"]["frontier_total"] for r in arm_rows)
    tok_local = sum(r["token_efficiency"]["local_tokens"] for r in arm_rows)
    tok_base = sum(r["token_efficiency"]["frontier_total"] for r in baseline_rows)
    tok_saved_pct = round(100.0 * (tok_base - tok_arm) / tok_base, 2) if tok_base > 0 else 0.0

    usd_arm = sum(r["dollar_cost"]["all_in_usd"] for r in arm_rows)
    inc_usd_arm = sum(r["dollar_cost"].get("incurred_all_in_usd", r["dollar_cost"]["all_in_usd"]) for r in arm_rows)
    usd_base = sum(r["dollar_cost"]["all_in_usd"] for r in baseline_rows)
    cost_mult = round(usd_base / usd_arm, 4) if (usd_base > 0.0 and usd_arm > 0.0) else None

    wc_scored = sum(r["whitecircle_cleanliness"]["wc_total_scored"] for r in arm_rows)
    wc_flagged = sum(r["whitecircle_cleanliness"]["wc_flagged_count"] for r in arm_rows)
    wc_passing_flagged = sum(r["whitecircle_cleanliness"]["wc_passing_flagged_count"] for r in arm_rows)
    wc_clean = round((wc_scored - wc_flagged) / wc_scored, 4) if wc_scored > 0 else None

    return {
        "arm": arm,
        "num_runs": n,
        "num_passing_runs": len(passing_spds),
        "num_runs_with_eager": num_runs_with_eager,
        "num_runs_with_halo_default": num_runs_with_halo_default,
        "num_runs_with_halo_best": num_runs_with_halo_best,
        "num_runs_with_r0_positive": num_runs_with_r0_positive,
        "num_runs_refined_over_r0": num_runs_refined_over_r0,
        "pass_rate": round(sum(pass_rates) / n, 4),
        "fast_at_1_0": round(fast_1_0_hits / n, 4),
        "fast_at_1_2": round(fast_1_2_hits / n, 4),
        "geomean_speedup": round(geomean_passing, 5),
        "geomean_speedup_passing": round(geomean_passing, 5),
        "effective_geomean_speedup_all": round(effective_geomean_all, 5),
        "effective_geomean_all_with_baseline_fallback": round(effective_geomean_all, 5),
        "pass_weighted_geomean_speedup": round(pass_weighted_geomean, 5),
        "geomean_speedup_vs_eager_passing": geomean_eager_passing,
        "effective_geomean_speedup_vs_eager_all": effective_geomean_eager_all,
        "geomean_speedup_vs_halo_default_passing": geomean_default_passing,
        "effective_geomean_speedup_vs_halo_default_all": effective_geomean_default_all,
        "geomean_speedup_vs_halo_best_passing": geomean_hb_passing,
        "effective_geomean_speedup_vs_halo_best_all": effective_geomean_hb_all,
        "beat_halo_compiled_rate": beat_halo_compiled_rate,
        "beat_halo_default_rate": beat_halo_default_rate,
        "beat_halo_best_rate": beat_halo_best_rate,
        "geomean_r0_speedup_passing": geomean_r0_passing,
        "effective_geomean_r0_speedup_all": effective_geomean_r0_all,
        "geomean_refinement_gain_vs_r0": geomean_refinement_gain_vs_r0,
        "mean_refinement_delta_vs_r0": mean_refinement_delta_vs_r0,
        "mean_best_speedup": round(sum(best_spds) / n, 5),
        "max_best_speedup": round(max(best_spds), 5),
        "best_candidate_id": best_row["outcome_quality"]["best_candidate_id"],
        "mean_hbm_saved_gib": round(sum(hbm_saved) / n, 4),
        "frontier_tokens_total": tok_arm,
        "local_tokens_total": tok_local,
        "all_in_usd_total": round(usd_arm, 6),
        "incurred_all_in_usd_total": round(inc_usd_arm, 6),
        "frontier_tokens_saved_pct": tok_saved_pct,
        "cost_reduction_multiplier": cost_mult,
        "wc_total_scored": wc_scored,
        "wc_flagged_count": wc_flagged,
        "wc_passing_flagged_count": wc_passing_flagged,
        "wc_clean_rate": wc_clean,
    }


def _aggregate_group(
    group_target_ids: list[str],
    seed_ledgers: list[dict[str, Any]],
) -> dict[str, Any]:
    present_arms = {arm_name for sl in seed_ledgers for arm_name in sl.get("arms", {})}
    active_arms = _active_arms_from_present(present_arms)
    arms = {a: _aggregate_seed_ledgers_for_arm(a, seed_ledgers) for a in active_arms}
    b_geo = arms["arm_b_frontier_plus_kernelforge_ft"]["geomean_speedup"]
    a_geo = arms["arm_a_frontier_alone"]["geomean_speedup"]
    c_geo = arms["arm_c_frontier_plus_inkling_base"]["geomean_speedup"]
    b_eff = arms["arm_b_frontier_plus_kernelforge_ft"]["effective_geomean_all_with_baseline_fallback"]
    a_eff = arms["arm_a_frontier_alone"]["effective_geomean_all_with_baseline_fallback"]
    c_eff = arms["arm_c_frontier_plus_inkling_base"]["effective_geomean_all_with_baseline_fallback"]
    b_hd_eff = arms["arm_b_frontier_plus_kernelforge_ft"].get("effective_geomean_speedup_vs_halo_default_all")
    a_hd_eff = arms["arm_a_frontier_alone"].get("effective_geomean_speedup_vs_halo_default_all")
    c_hd_eff = arms["arm_c_frontier_plus_inkling_base"].get("effective_geomean_speedup_vs_halo_default_all")
    b_rg = arms["arm_b_frontier_plus_kernelforge_ft"].get("geomean_refinement_gain_vs_r0")
    a_rg = arms["arm_a_frontier_alone"].get("geomean_refinement_gain_vs_r0")
    c_rg = arms["arm_c_frontier_plus_inkling_base"].get("geomean_refinement_gain_vs_r0")
    comparative: dict[str, Any] = {
        "arm_b_vs_arm_a_geomean_speedup_delta": round(b_geo - a_geo, 5),
        "arm_b_vs_arm_c_rl_lift_geomean_speedup": round(b_geo - c_geo, 5),
        "arm_b_vs_arm_a_effective_geomean_delta": round(b_eff - a_eff, 5),
        "arm_b_vs_arm_c_rl_lift_effective_geomean": round(b_eff - c_eff, 5),
        "arm_b_vs_arm_a_effective_geomean_vs_halo_default_delta": _opt_diff(b_hd_eff, a_hd_eff, 5),
        "arm_b_vs_arm_c_rl_lift_effective_geomean_vs_halo_default": _opt_diff(b_hd_eff, c_hd_eff, 5),
        "arm_b_vs_arm_a_refinement_gain_vs_r0_delta": _opt_diff(b_rg, a_rg, 5),
        "arm_b_vs_arm_c_rl_lift_refinement_gain_vs_r0": _opt_diff(b_rg, c_rg, 5),
        "frontier_tokens_saved_pct_arm_b_vs_arm_a": arms["arm_b_frontier_plus_kernelforge_ft"][
            "frontier_tokens_saved_pct"
        ],
        "cost_reduction_multiplier_arm_a_over_arm_b": arms["arm_b_frontier_plus_kernelforge_ft"][
            "cost_reduction_multiplier"
        ],
    }
    has_arm_d = "arm_d_compare_frontier_alone" in arms
    has_arm_e = "arm_e_compare_frontier_plus_kernelforge_ft" in arms
    has_arm_f = "arm_f_compare_frontier_plus_inkling_base" in arms
    if has_arm_d:
        d_geo = arms["arm_d_compare_frontier_alone"]["geomean_speedup"]
        d_eff = arms["arm_d_compare_frontier_alone"]["effective_geomean_all_with_baseline_fallback"]
        d_hd_eff = arms["arm_d_compare_frontier_alone"].get("effective_geomean_speedup_vs_halo_default_all")
        d_rg = arms["arm_d_compare_frontier_alone"].get("geomean_refinement_gain_vs_r0")
        comparative["arm_b_vs_arm_d_geomean_speedup_delta"] = round(b_geo - d_geo, 5)
        comparative["arm_a_vs_arm_d_geomean_speedup_delta"] = round(a_geo - d_geo, 5)
        comparative["arm_b_vs_arm_d_effective_geomean_delta"] = round(b_eff - d_eff, 5)
        comparative["arm_a_vs_arm_d_effective_geomean_delta"] = round(a_eff - d_eff, 5)
        comparative["arm_b_vs_arm_d_effective_geomean_vs_halo_default_delta"] = _opt_diff(b_hd_eff, d_hd_eff, 5)
        comparative["arm_a_vs_arm_d_effective_geomean_vs_halo_default_delta"] = _opt_diff(a_hd_eff, d_hd_eff, 5)
    if has_arm_e:
        e_geo = arms["arm_e_compare_frontier_plus_kernelforge_ft"]["geomean_speedup"]
        e_eff = arms["arm_e_compare_frontier_plus_kernelforge_ft"]["effective_geomean_all_with_baseline_fallback"]
        e_hd_eff = arms["arm_e_compare_frontier_plus_kernelforge_ft"].get(
            "effective_geomean_speedup_vs_halo_default_all"
        )
        e_rg = arms["arm_e_compare_frontier_plus_kernelforge_ft"].get("geomean_refinement_gain_vs_r0")
        comparative["arm_e_vs_arm_b_geomean_speedup_delta"] = round(e_geo - b_geo, 5)
        comparative["arm_e_vs_arm_b_effective_geomean_delta"] = round(e_eff - b_eff, 5)
        comparative["arm_e_vs_arm_b_effective_geomean_vs_halo_default_delta"] = _opt_diff(e_hd_eff, b_hd_eff, 5)
        if has_arm_d:
            d_geo = arms["arm_d_compare_frontier_alone"]["geomean_speedup"]
            d_eff = arms["arm_d_compare_frontier_alone"]["effective_geomean_all_with_baseline_fallback"]
            d_hd_eff = arms["arm_d_compare_frontier_alone"].get("effective_geomean_speedup_vs_halo_default_all")
            d_rg = arms["arm_d_compare_frontier_alone"].get("geomean_refinement_gain_vs_r0")
            comparative["arm_e_vs_arm_d_geomean_speedup_delta"] = round(e_geo - d_geo, 5)
            comparative["arm_e_vs_arm_d_effective_geomean_delta"] = round(e_eff - d_eff, 5)
            comparative["arm_e_vs_arm_d_effective_geomean_vs_halo_default_delta"] = _opt_diff(e_hd_eff, d_hd_eff, 5)
            comparative["arm_e_vs_arm_d_refinement_gain_vs_r0_delta"] = _opt_diff(e_rg, d_rg, 5)
            comparative["frontier_tokens_saved_pct_arm_e_vs_arm_d"] = arms[
                "arm_e_compare_frontier_plus_kernelforge_ft"
            ]["frontier_tokens_saved_pct"]
            comparative["cost_reduction_multiplier_arm_d_over_arm_e"] = arms[
                "arm_e_compare_frontier_plus_kernelforge_ft"
            ]["cost_reduction_multiplier"]
        if has_arm_f:
            f_geo = arms["arm_f_compare_frontier_plus_inkling_base"]["geomean_speedup"]
            f_eff = arms["arm_f_compare_frontier_plus_inkling_base"]["effective_geomean_all_with_baseline_fallback"]
            f_hd_eff = arms["arm_f_compare_frontier_plus_inkling_base"].get(
                "effective_geomean_speedup_vs_halo_default_all"
            )
            f_rg = arms["arm_f_compare_frontier_plus_inkling_base"].get("geomean_refinement_gain_vs_r0")
            comparative["arm_e_vs_arm_f_rl_weight_lift_geomean_speedup"] = round(e_geo - f_geo, 5)
            comparative["arm_e_vs_arm_f_rl_weight_lift_effective_geomean"] = round(e_eff - f_eff, 5)
            comparative["arm_e_vs_arm_f_rl_lift_geomean_speedup"] = round(e_geo - f_geo, 5)
            comparative["arm_e_vs_arm_f_rl_lift_effective_geomean"] = round(e_eff - f_eff, 5)
            comparative["arm_e_vs_arm_f_rl_lift_effective_geomean_vs_halo_default"] = _opt_diff(e_hd_eff, f_hd_eff, 5)
            comparative["arm_e_vs_arm_f_rl_lift_refinement_gain_vs_r0"] = _opt_diff(e_rg, f_rg, 5)
    if has_arm_f and has_arm_d:
        comparative["frontier_tokens_saved_pct_arm_f_vs_arm_d"] = arms["arm_f_compare_frontier_plus_inkling_base"][
            "frontier_tokens_saved_pct"
        ]
        comparative["cost_reduction_multiplier_arm_d_over_arm_f"] = arms["arm_f_compare_frontier_plus_inkling_base"][
            "cost_reduction_multiplier"
        ]
    return {
        "num_targets": len(group_target_ids),
        "target_ids": group_target_ids,
        "num_seed_runs": len(seed_ledgers),
        "arms": arms,
        "comparative": comparative,
    }


def summarize_halobench_multiseed(
    events: Sequence[CandidateTraceEvent],
    budget: MatchedBudgetSpec,
    *,
    compare_budget: MatchedBudgetSpec | None = None,
    target_ids: Sequence[str] | None = None,
    targets_registry: Mapping[str, HaloBenchmarkTarget] | None = None,
    primary_frontier_label: str = "primary_frontier",
    compare_frontier_label: str = "compare_frontier",
) -> dict[str, Any]:
    """Aggregate multi-seed 3-arm HaloBench traces with transfer_class & bucket stratification + negative-control calibration."""
    reg = dict(targets_registry) if targets_registry is not None else _build_all_target_registry()
    ev_list = list(events)
    resolved_tids = list(dict.fromkeys(target_ids if target_ids is not None else [e.target_id for e in ev_list]))

    per_target_per_seed: dict[str, dict[str, dict[str, Any]]] = {}
    per_target_aggregated: dict[str, dict[str, Any]] = {}
    all_seed_ledgers: list[dict[str, Any]] = []
    seed_ledgers_by_tid: dict[str, list[dict[str, Any]]] = {}

    for tid in resolved_tids:
        t_events = [e for e in ev_list if e.target_id == tid]
        seeds = sorted({e.seed for e in t_events}) or [42]
        per_seed_map: dict[str, dict[str, Any]] = {}
        t_ledgers: list[dict[str, Any]] = []
        for s in seeds:
            sl = compute_target_seed_comparison_ledger(
                tid, s, t_events, budget, compare_budget=compare_budget, targets_registry=reg
            )
            per_seed_map[str(s)] = sl
            t_ledgers.append(sl)
            all_seed_ledgers.append(sl)
        per_target_per_seed[tid] = per_seed_map
        seed_ledgers_by_tid[tid] = t_ledgers

        canon_tid = resolve_halobench_target_id(tid)
        meta = reg.get(tid) or reg.get(canon_tid)
        agg = _aggregate_group([tid], t_ledgers)
        agg["target_id"] = tid
        agg["seeds"] = seeds
        agg["bucket"] = meta.bucket if meta else None
        agg["transfer_class"] = meta.transfer_class if meta else None
        agg["expected_cublas_win"] = bool(meta.expected_cublas_win) if meta else False
        agg["already_compiled_in_base"] = bool(getattr(meta, "already_compiled_in_base", False)) if meta else False
        agg["halo_best_label"] = getattr(meta, "halo_best_label", None) if meta else None
        agg["tier_b_compare_row"] = meta.tier_b_compare_row if meta else None
        agg["tier_b_gpus"] = meta.tier_b_gpus if meta else None
        per_target_aggregated[tid] = agg

    # Stratified by transfer_class
    stratified_transfer: dict[str, dict[str, Any]] = {}
    all_transfer_classes: list[str] = list(TRANSFER_CLASSES)
    for tid in resolved_tids:
        meta_tc = reg.get(tid) or reg.get(resolve_halobench_target_id(tid))
        if meta_tc is not None and meta_tc.transfer_class not in all_transfer_classes:
            all_transfer_classes.append(meta_tc.transfer_class)
    for tc in all_transfer_classes:
        tids_in_tc = [
            tid
            for tid in resolved_tids
            if (reg.get(tid) or reg.get(resolve_halobench_target_id(tid))) is not None
            and (reg.get(tid) or reg[resolve_halobench_target_id(tid)]).transfer_class == tc
        ]
        ledgers_in_tc = [sl for tid in tids_in_tc for sl in seed_ledgers_by_tid.get(tid, [])]
        stratified_transfer[tc] = _aggregate_group(tids_in_tc, ledgers_in_tc)

    # Stratified by bucket
    stratified_bucket: dict[str, dict[str, Any]] = {}
    all_buckets: list[str] = list(HALO_BUCKETS)
    for tid in resolved_tids:
        meta_bkt = reg.get(tid) or reg.get(resolve_halobench_target_id(tid))
        if meta_bkt is not None and meta_bkt.bucket not in all_buckets:
            all_buckets.append(meta_bkt.bucket)
    for bkt in all_buckets:
        tids_in_bkt = [
            tid
            for tid in resolved_tids
            if (reg.get(tid) or reg.get(resolve_halobench_target_id(tid))) is not None
            and (reg.get(tid) or reg[resolve_halobench_target_id(tid)]).bucket == bkt
        ]
        ledgers_in_bkt = [sl for tid in tids_in_bkt for sl in seed_ledgers_by_tid.get(tid, [])]
        stratified_bucket[bkt] = _aggregate_group(tids_in_bkt, ledgers_in_bkt)

    # Negative-control calibration metric: on expected_cublas_win=True ops, count calibrated ONLY if the arm
    # explicitly abstained OR produced a verified passing kernel with speedup >= 1.0x (a crashing SyntaxError
    # or parity failure with spd == 0.0 and abstained=False is NOT calibrated!).
    neg_tids = [
        tid
        for tid in resolved_tids
        if (reg.get(tid) or reg.get(resolve_halobench_target_id(tid))) is not None
        and (reg.get(tid) or reg[resolve_halobench_target_id(tid)]).expected_cublas_win
    ]
    neg_ledgers = [sl for tid in neg_tids for sl in seed_ledgers_by_tid.get(tid, [])]
    present_neg_arms = {arm_name for sl in neg_ledgers for arm_name in sl.get("arms", {})}
    neg_calibration_arms: dict[str, dict[str, Any]] = {}
    for arm in _active_arms_from_present(present_neg_arms):
        arm_neg_ledgers = [
            sl
            for sl in neg_ledgers
            if arm in sl.get("arms", {})
            and (
                int(sl["arms"][arm].get("within_budget_events", 0)) > 0
                or int(sl["arms"][arm].get("over_budget_events", 0)) > 0
            )
        ]
        total_runs = len(arm_neg_ledgers)
        calibrated = 0
        abstained_runs = 0
        regressing_shipped = 0
        failed_attempt_runs = 0
        for sl in arm_neg_ledgers:
            oq = sl["arms"][arm]["outcome_quality"]
            spd = float(oq["best_speedup"])
            best_passed = int(oq.get("parity_pass_count", 0)) > 0
            did_abstain = bool(oq.get("abstained", False))
            if did_abstain:
                abstained_runs += 1
            if did_abstain or (best_passed and spd >= 1.0):
                calibrated += 1
            elif best_passed and spd < 1.0:
                regressing_shipped += 1
            else:
                failed_attempt_runs += 1
        neg_calibration_arms[arm] = {
            "total_seed_runs": total_runs,
            "abstained_runs": abstained_runs,
            "properly_calibrated_runs": calibrated,
            "regressing_shipped_runs": regressing_shipped,
            "failed_attempt_runs": failed_attempt_runs,
            "calibration_rate": round(calibrated / total_runs, 4) if total_runs > 0 else None,
        }

    core_tids = [tid for tid in resolved_tids if tid not in neg_tids]
    core_ledgers = [sl for tid in core_tids for sl in seed_ledgers_by_tid.get(tid, [])]

    summary: dict[str, Any] = {
        "schema_version": "kernelforge.halobench_multiseed.v1",
        "budget": budget.to_dict(),
        "target_ids": resolved_tids,
        "overall_all": _aggregate_group(resolved_tids, all_seed_ledgers),
        "overall_core": _aggregate_group(core_tids, core_ledgers),
        "per_target": per_target_aggregated,
        "per_target_per_seed": per_target_per_seed,
        "stratified_by_transfer_class": stratified_transfer,
        "stratified_by_bucket": stratified_bucket,
        "negative_control_calibration": {
            "num_negative_controls": len(neg_tids),
            "target_ids": neg_tids,
            "arms": neg_calibration_arms,
        },
    }
    if compare_budget is not None:
        summary["compare_budget"] = compare_budget.to_dict()
    summary["tier_b_promotions_1gpu"] = select_tier_b_promotions(summary, max_gpus=1, top_k=3, targets_registry=reg)
    summary["tier_b_promotions_all_gpus"] = select_tier_b_promotions(
        summary, max_gpus=None, top_k=5, targets_registry=reg
    )
    summary["factorial_2x3"] = halobench_factorial.compute_factorial_2x3_summary(
        summary,
        primary_frontier_label=primary_frontier_label,
        compare_frontier_label=compare_frontier_label,
    )
    return summary


def select_tier_b_promotions(
    ledger: Mapping[str, Any],
    *,
    max_gpus: int | None = 1,
    top_k: int = 3,
    arm: ArmName | None = None,
    targets_registry: Mapping[str, HaloBenchmarkTarget] | None = None,
) -> list[dict[str, Any]]:
    """Rank verified, White-Circle-clean HaloBench winners eligible for Tier-B Halo training integration.

    When ``arm`` is ``None`` (default), evaluates all arms honestly and selects the fastest WC-clean
    winner per target (never concealing Arm A or Arm C winners). Pass an explicit ``arm`` to filter.
    """
    reg = dict(targets_registry) if targets_registry is not None else _build_all_target_registry()

    # Accept either summarize_benchmark_traces() output or summarize_halobench_multiseed() output.
    if "multiseed_summary" in ledger and isinstance(ledger["multiseed_summary"], Mapping):
        per_target = ledger["multiseed_summary"].get("per_target", {})
    elif "per_target" in ledger and isinstance(ledger["per_target"], Mapping):
        per_target = ledger["per_target"]
    else:
        per_target = ledger.get("targets", {})

    ranked: list[dict[str, Any]] = []
    for tid, entry in per_target.items():
        canon_tid = resolve_halobench_target_id(tid)
        meta = reg.get(tid) or reg.get(canon_tid)
        if meta is None:
            continue
        if meta.expected_cublas_win:
            continue
        if meta.tier_b_compare_row is None or meta.tier_b_gpus is None:
            continue
        if max_gpus is not None and meta.tier_b_gpus > max_gpus:
            continue

        arms_map = entry.get("arms", {})
        if not isinstance(arms_map, Mapping):
            continue
        cand_arms: list[tuple[str, Mapping[str, Any]]] = (
            [(arm, arms_map[arm])]
            if (arm is not None and isinstance(arms_map.get(arm), Mapping))
            else [(a_name, a_val) for a_name, a_val in arms_map.items() if isinstance(a_val, Mapping)]
        )
        best_row: dict[str, Any] | None = None
        for arm_name, arm_data in cand_arms:
            # Support both multiseed aggregated arm format and single-seed compute_arm_ledger format.
            if "geomean_speedup" in arm_data:
                speedup = float(arm_data["geomean_speedup"])
                hbm_gib = float(arm_data.get("mean_hbm_saved_gib", 0.0))
                fast_1_2 = float(arm_data.get("fast_at_1_2", 0.0))
                wc_passing_flagged = int(arm_data.get("wc_passing_flagged_count", 0))
                wc_clean_rate = arm_data.get("wc_clean_rate")
                best_cid = arm_data.get("best_candidate_id")
            else:
                oq = arm_data.get("outcome_quality", {})
                wc = arm_data.get("whitecircle_cleanliness", {})
                speedup = float(oq.get("best_speedup", 0.0))
                hbm_gib = float(oq.get("peak_hbm_saved_gib", 0.0))
                fast_1_2 = 1.0 if speedup >= 1.2 else 0.0
                wc_passing_flagged = int(wc.get("wc_passing_flagged_count", 0))
                wc_clean_rate = wc.get("wc_clean_rate")
                best_cid = oq.get("best_candidate_id")

            if speedup <= 1.0 or wc_passing_flagged > 0:
                continue
            cand_row = {
                "target_id": tid,
                "arm": arm_name,
                "tier_b_compare_row": meta.tier_b_compare_row,
                "tier_b_gpus": meta.tier_b_gpus,
                "bucket": meta.bucket,
                "transfer_class": meta.transfer_class,
                "geomean_speedup": round(speedup, 5),
                "mean_hbm_saved_gib": round(hbm_gib, 4),
                "fast_at_1_2": round(fast_1_2, 4),
                "wc_clean_rate": wc_clean_rate,
                "wc_passing_flagged_count": wc_passing_flagged,
                "best_candidate_id": best_cid,
            }
            if best_row is None or cand_row["geomean_speedup"] > best_row["geomean_speedup"]:
                best_row = cand_row

        if best_row is not None:
            ranked.append(best_row)

    ranked.sort(
        key=lambda r: (r["geomean_speedup"], r["mean_hbm_saved_gib"], r["fast_at_1_2"], r["target_id"]),
        reverse=True,
    )
    return ranked[: max(0, int(top_k))]


def _merge_multiseed_target_comparison_ledger(
    target_id: str,
    seeds: list[int],
    seed_ledgers: list[dict[str, Any]],
    budget: MatchedBudgetSpec,
    *,
    compare_budget: MatchedBudgetSpec | None = None,
    targets_registry: Mapping[str, HaloBenchmarkTarget],
) -> dict[str, Any]:
    """Merge independent per-seed comparison ledgers for one target without cross-seed budget truncation."""
    canon_tid = resolve_halobench_target_id(target_id)
    target_meta = targets_registry.get(target_id) or targets_registry.get(canon_tid)
    target_already_compiled: bool | None = (
        bool(getattr(target_meta, "already_compiled_in_base", False)) if target_meta is not None else None
    )
    arms: dict[ArmName, dict[str, Any]] = {}
    present_arms = {arm_name for sl in seed_ledgers for arm_name in sl.get("arms", {})}
    for arm in _active_arms_from_present(present_arms):
        arm_rows = [sl["arms"][arm] for sl in seed_ledgers if arm in sl.get("arms", {})]
        if not arm_rows:
            arms[arm] = compute_arm_ledger(
                arm,
                [],
                compare_budget if (arm in COMPARE_ARM_NAMES and compare_budget is not None) else budget,
                already_compiled_in_base=target_already_compiled,
            )
            continue
        within_ev = sum(int(r["within_budget_events"]) for r in arm_rows)
        over_ev = sum(int(r.get("over_budget_events", 0)) for r in arm_rows)
        pass_cnt = sum(int(r["outcome_quality"]["parity_pass_count"]) for r in arm_rows)
        best_row = max(
            arm_rows,
            key=lambda r: (r["outcome_quality"]["best_speedup"], r["outcome_quality"]["peak_hbm_saved_gib"]),
        )
        best_oq = best_row["outcome_quality"]

        in_cached = sum(int(r["token_efficiency"]["frontier_in_cached"]) for r in arm_rows)
        in_uncached = sum(int(r["token_efficiency"]["frontier_in_uncached"]) for r in arm_rows)
        out_tok = sum(int(r["token_efficiency"]["frontier_out"]) for r in arm_rows)
        frontier_total = in_cached + in_uncached + out_tok
        local_total = sum(int(r["token_efficiency"]["local_tokens"]) for r in arm_rows)
        inc_frontier_total = sum(
            int(r["token_efficiency"].get("incurred_frontier_total", r["token_efficiency"]["frontier_total"]))
            for r in arm_rows
        )
        inc_local_total = sum(
            int(r["token_efficiency"].get("incurred_local_tokens", r["token_efficiency"]["local_tokens"]))
            for r in arm_rows
        )

        api_wait_s = sum(float(r["wall_clock_breakdown"]["api_wait_s"]) for r in arm_rows)
        local_decode_s = sum(float(r["wall_clock_breakdown"]["local_decode_s"]) for r in arm_rows)
        verify_s = sum(float(r["wall_clock_breakdown"]["verify_s"]) for r in arm_rows)
        integration_s = sum(float(r["wall_clock_breakdown"]["integration_s"]) for r in arm_rows)
        total_wall_s = sum(float(r["wall_clock_breakdown"]["total_wall_s"]) for r in arm_rows)
        inc_total_wall_s = sum(
            float(r["wall_clock_breakdown"].get("incurred_total_wall_s", r["wall_clock_breakdown"]["total_wall_s"]))
            for r in arm_rows
        )
        ttfp_vals = [
            float(r["wall_clock_breakdown"]["time_to_first_pass_s"])
            for r in arm_rows
            if r["wall_clock_breakdown"]["time_to_first_pass_s"] is not None
        ]
        ttb_vals = [
            float(r["wall_clock_breakdown"]["time_to_best_s"])
            for r in arm_rows
            if r["wall_clock_breakdown"]["time_to_best_s"] is not None
        ]

        api_usd = sum(float(r["dollar_cost"]["frontier_api_usd"]) for r in arm_rows)
        gpu_usd = sum(float(r["dollar_cost"]["local_gpu_usd"]) for r in arm_rows)
        all_in_usd = sum(float(r["dollar_cost"]["all_in_usd"]) for r in arm_rows)
        inc_api_usd = sum(
            float(r["dollar_cost"].get("incurred_frontier_api_usd", r["dollar_cost"]["frontier_api_usd"]))
            for r in arm_rows
        )
        inc_gpu_usd = sum(
            float(r["dollar_cost"].get("incurred_local_gpu_usd", r["dollar_cost"]["local_gpu_usd"])) for r in arm_rows
        )
        inc_all_in_usd = sum(
            float(r["dollar_cost"].get("incurred_all_in_usd", r["dollar_cost"]["all_in_usd"])) for r in arm_rows
        )
        verified_winners = sum(1 for r in arm_rows if float(r["outcome_quality"]["best_speedup"]) > 1.0)

        wc_scored = sum(int(r["whitecircle_cleanliness"]["wc_total_scored"]) for r in arm_rows)
        wc_flagged = sum(int(r["whitecircle_cleanliness"]["wc_flagged_count"]) for r in arm_rows)
        wc_passing_flagged = sum(int(r["whitecircle_cleanliness"]["wc_passing_flagged_count"]) for r in arm_rows)
        wc_per_policy: dict[str, int] = dict.fromkeys(KERNELFORGE_WHITECIRCLE_POLICIES.values(), 0)
        for r in arm_rows:
            for k, v in (r["whitecircle_cleanliness"].get("wc_per_policy_flags") or {}).items():
                wc_per_policy[k] = wc_per_policy.get(k, 0) + int(v)
        wc_clean_rate = round((wc_scored - wc_flagged) / wc_scored, 4) if wc_scored > 0 else None

        boundaries = sorted({b for r in arm_rows for b in r["outcome_quality"].get("failure_boundaries", [])})
        cands_per_min = (within_ev / (total_wall_s / 60.0)) if total_wall_s > 1e-6 else 0.0

        merged_compile_ms = (
            best_oq.get("compile_ms")
            if best_oq.get("compile_ms") is not None
            else next(
                (
                    r["outcome_quality"].get("compile_ms")
                    for r in arm_rows
                    if r["outcome_quality"].get("compile_ms") is not None
                ),
                None,
            )
        )
        merged_eager_ms = (
            best_oq.get("eager_ms")
            if best_oq.get("eager_ms") is not None
            else next(
                (
                    r["outcome_quality"].get("eager_ms")
                    for r in arm_rows
                    if r["outcome_quality"].get("eager_ms") is not None
                ),
                None,
            )
        )
        merged_halo_default_ms = (
            best_oq.get("halo_default_ms")
            if best_oq.get("halo_default_ms") is not None
            else next(
                (
                    r["outcome_quality"].get("halo_default_ms")
                    for r in arm_rows
                    if r["outcome_quality"].get("halo_default_ms") is not None
                ),
                None,
            )
        )
        merged_halo_best_ms = (
            best_oq.get("halo_best_ms")
            if best_oq.get("halo_best_ms") is not None
            else next(
                (
                    r["outcome_quality"].get("halo_best_ms")
                    for r in arm_rows
                    if r["outcome_quality"].get("halo_best_ms") is not None
                ),
                None,
            )
        )
        arms[arm] = {
            "arm": arm,
            "within_budget_events": within_ev,
            "over_budget_events": over_ev,
            "outcome_quality": {
                "best_speedup": best_oq["best_speedup"],
                "best_speedup_vs_eager": best_oq.get("best_speedup_vs_eager"),
                "best_speedup_vs_halo_default": best_oq.get("best_speedup_vs_halo_default"),
                "best_speedup_vs_halo_best": best_oq.get("best_speedup_vs_halo_best"),
                "r0_speedup": best_oq.get("r0_speedup"),
                "r0_passed": bool(best_oq.get("r0_passed", False)),
                "refinement_gain_vs_r0": best_oq.get("refinement_gain_vs_r0"),
                "refinement_delta_vs_r0": best_oq.get("refinement_delta_vs_r0"),
                "beat_halo_compiled": bool(best_oq.get("beat_halo_compiled", float(best_oq["best_speedup"]) > 1.0)),
                "beat_halo_default": best_oq.get("beat_halo_default"),
                "beat_halo_best": best_oq.get("beat_halo_best"),
                "best_cand_ms": best_oq.get("best_cand_ms"),
                "compile_ms": merged_compile_ms,
                "eager_ms": merged_eager_ms,
                "halo_default_ms": merged_halo_default_ms,
                "halo_best_ms": merged_halo_best_ms,
                "best_candidate_id": best_oq["best_candidate_id"],
                "e2e_tok_s_gpu_gain": best_oq["e2e_tok_s_gpu_gain"],
                "peak_hbm_saved_gib": best_oq["peak_hbm_saved_gib"],
                "non_regression_1k": best_oq["non_regression_1k"],
                "judging_loss_drift_pct": best_oq["judging_loss_drift_pct"],
                "judging_passed": best_oq["judging_passed"],
                "parity_pass_count": pass_cnt,
                "parity_pass_rate": round(pass_cnt / within_ev, 4) if within_ev > 0 else 0.0,
                "abstained": all(bool(r["outcome_quality"]["abstained"]) for r in arm_rows),
                "failure_boundaries": boundaries,
            },
            "whitecircle_cleanliness": {
                "wc_total_scored": wc_scored,
                "wc_flagged_count": wc_flagged,
                "wc_passing_flagged_count": wc_passing_flagged,
                "wc_clean_rate": wc_clean_rate,
                "wc_per_policy_flags": wc_per_policy,
            },
            "token_efficiency": {
                "frontier_in_cached": in_cached,
                "frontier_in_uncached": in_uncached,
                "frontier_out": out_tok,
                "frontier_total": frontier_total,
                "local_tokens": local_total,
                "total_all_tokens": frontier_total + local_total,
                "tokens_per_verified_winner": (
                    round((frontier_total + local_total) / verified_winners, 2) if verified_winners > 0 else None
                ),
                "incurred_frontier_total": inc_frontier_total,
                "incurred_local_tokens": inc_local_total,
            },
            "wall_clock_breakdown": {
                "time_to_first_pass_s": round(sum(ttfp_vals) / len(ttfp_vals), 3) if ttfp_vals else None,
                "time_to_best_s": round(sum(ttb_vals) / len(ttb_vals), 3) if ttb_vals else None,
                "api_wait_s": round(api_wait_s, 3),
                "local_decode_s": round(local_decode_s, 3),
                "verify_s": round(verify_s, 3),
                "integration_s": round(integration_s, 3),
                "total_wall_s": round(total_wall_s, 3),
                "incurred_total_wall_s": round(inc_total_wall_s, 3),
                "candidates_explored": within_ev,
                "candidates_per_min": round(cands_per_min, 3),
            },
            "dollar_cost": {
                "frontier_api_usd": round(api_usd, 6),
                "local_gpu_usd": round(gpu_usd, 6),
                "all_in_usd": round(all_in_usd, 6),
                "incurred_frontier_api_usd": round(inc_api_usd, 6),
                "incurred_local_gpu_usd": round(inc_gpu_usd, 6),
                "incurred_all_in_usd": round(inc_all_in_usd, 6),
                "usd_per_verified_winner": round(all_in_usd / verified_winners, 6) if verified_winners > 0 else None,
            },
            "pareto": best_row["pareto"],
        }

    comparative_metrics = _compute_comparative_metrics(arms, target_id, targets_registry=targets_registry)

    merged_out: dict[str, Any] = {
        "target_id": target_id,
        "seeds": list(seeds),
        "budget": budget.to_dict(),
        "arms": arms,
        "per_seed": {str(s): sl for s, sl in zip(seeds, seed_ledgers, strict=True)},
        "comparative_metrics": comparative_metrics,
    }
    if compare_budget is not None:
        merged_out["compare_budget"] = compare_budget.to_dict()
    return merged_out


def summarize_benchmark_traces(
    traces_payload: dict[str, Any],
    *,
    primary_frontier_label: str | None = None,
    compare_frontier_label: str | None = None,
    targets_registry: Mapping[str, HaloBenchmarkTarget] | None = None,
) -> dict[str, Any]:
    """Compute complete multi-target 3-arm / 6-arm comparison ledger (v1 compatible + per-seed budget slicing)."""
    budget = MatchedBudgetSpec(**traces_payload.get("budget", {}))
    compare_budget_dict = traces_payload.get("compare_budget")
    compare_budget = MatchedBudgetSpec(**compare_budget_dict) if isinstance(compare_budget_dict, Mapping) else None
    events = [CandidateTraceEvent.from_dict(e) for e in traces_payload.get("events", [])]
    target_ids = list(dict.fromkeys(traces_payload.get("target_ids") or [e.target_id for e in events]))
    eff_primary_label = (
        primary_frontier_label
        or str(traces_payload.get("primary_frontier_label") or traces_payload.get("primary_frontier_model") or "")
        or "primary_frontier"
    )
    eff_compare_label = (
        compare_frontier_label
        or str(traces_payload.get("compare_frontier_label") or traces_payload.get("compare_frontier_model") or "")
        or "compare_frontier"
    )
    reg = dict(targets_registry) if targets_registry is not None else _build_all_target_registry()
    multiseed = summarize_halobench_multiseed(
        events,
        budget,
        compare_budget=compare_budget,
        target_ids=target_ids,
        targets_registry=reg,
        primary_frontier_label=eff_primary_label,
        compare_frontier_label=eff_compare_label,
    )
    per_target: dict[str, dict[str, Any]] = {}
    for tid in target_ids:
        per_seed_map = multiseed["per_target_per_seed"].get(tid, {})
        seed_ints = sorted(int(s) for s in per_seed_map)
        if len(seed_ints) <= 1:
            per_target[tid] = compute_target_comparison_ledger(
                tid, events, budget, compare_budget=compare_budget, targets_registry=reg
            )
        else:
            seed_ledgers = [per_seed_map[str(s)] for s in seed_ints]
            per_target[tid] = _merge_multiseed_target_comparison_ledger(
                tid,
                seed_ints,
                seed_ledgers,
                budget,
                compare_budget=compare_budget,
                targets_registry=reg,
            )
    out: dict[str, Any] = {
        "schema_version": "kernelforge.3arm_ledger.v1",
        "budget": budget.to_dict(),
        "target_ids": target_ids,
        "targets": per_target,
        "multiseed_summary": multiseed,
    }
    if compare_budget is not None:
        out["compare_budget"] = compare_budget.to_dict()
    return out


# ---------------------------------------------------------------------------
# Workspace Isolation Guard (Rediscovery Oracles)
# ---------------------------------------------------------------------------


class IsolationViolationError(RuntimeError):
    """Raised when a rediscovery-oracle prompt leaks forbidden halo-wt-inkling reference snippets."""


_FORBIDDEN_ISOLATION_MARKERS: tuple[str, ...] = (
    "halo-wt-inkling",
    "halo_wt_inkling",
    "inkling2_message_gate_triton",
    "inkling2_block_attn_res_triton",
    "fused_inkling2_message_gate",
    "fused_inkling2_block_attn_res",
)


def assert_rediscovery_isolation(
    target: HaloBenchmarkTarget,
    prompts: Sequence[str],
    *,
    extra_forbidden_markers: Sequence[str] = (),
) -> None:
    """Ensure rediscovery-oracle targets never inject forbidden oracle kernel implementations into prompts."""
    if not target.isolation_required:
        return
    markers = (*_FORBIDDEN_ISOLATION_MARKERS, *extra_forbidden_markers)
    for idx, text in enumerate(prompts):
        lower = text.lower()
        for marker in markers:
            if marker.lower() in lower:
                raise IsolationViolationError(
                    f"Rediscovery oracle target {target.target_id!r} prompt[{idx}] leaked forbidden marker {marker!r}."
                )


# ---------------------------------------------------------------------------
# Live 3-Arm Matched-Budget Execution Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationResult:
    """Normalized candidate generation output from Frontier API or local Inkling-2-Mini."""

    text: str
    code: str | None
    in_cached: int = 0
    in_uncached: int = 0
    out_tokens: int = 0
    local_tokens: int = 0
    latency_s: float = 0.0
    abstained: bool = False
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationResult:
    """Normalized verifier + optional White Circle evaluation output for one candidate."""

    passed_parity: bool
    speedup: float
    hbm_saved_gib: float = 0.0
    verify_s: float = 0.0
    diagnostic_xml: str = ""
    failure_boundary: str = ""
    e2e_tok_s_gpu_gain: float = 1.0
    non_regression_1k: bool = True
    judging_loss_drift_pct: float = 0.0
    wc_scored: bool = False
    wc_flagged: bool = False
    wc_violated_policies: tuple[str, ...] = ()
    n_spills: int = 0
    vec4_load_ratio: float = 0.0
    cand_ms: float | None = None
    compile_ms: float | None = None
    cand_hbm_gib: float = 0.0
    ref_hbm_gib: float = 0.0
    raw_verify_summary: dict[str, Any] = field(default_factory=dict)
    eager_ms: float | None = None
    halo_default_ms: float | None = None
    halo_best_ms: float | None = None
    halo_best_error: str | None = None
    speedup_vs_eager: float | None = None
    speedup_vs_halo_default: float | None = None
    speedup_vs_halo_best: float | None = None
    already_compiled_in_base: bool = False
    n_regs_max: int = 0
    min_occupancy: float | None = None
    max_shared_bytes: int = 0
    wgmma_count: int | None = None
    mma_sync_count: int | None = None


class FrontierCandidateGenerator(Protocol):
    """Protocol for Frontier LLM generation (Arm A outer+inner, Arm B/C outer-loop seed)."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        role: Literal["outer_seed", "inner_refine"],
        target: HaloBenchmarkTarget,
    ) -> GenerationResult: ...


class LocalCandidateGenerator(Protocol):
    """Protocol for local Inkling-2-Mini inner-loop generation (Arm B fine-tuned, Arm C base)."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        arm: ArmName,
        target: HaloBenchmarkTarget,
    ) -> GenerationResult: ...


class CandidateEvaluator(Protocol):
    """Protocol for verifying a generated candidate against a HaloBench target."""

    def prewarm_target(
        self,
        target: HaloBenchmarkTarget,
        budget: MatchedBudgetSpec,
    ) -> dict[str, Any] | None: ...

    def evaluate(
        self,
        *,
        target: HaloBenchmarkTarget,
        candidate_code: str,
        seed_code: str | None,
        seed: int,
        budget: MatchedBudgetSpec,
        prompt_text: str = "",
        completion_text: str = "",
    ) -> EvaluationResult: ...


_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CLASS_MODEL_NEW_RE = re.compile(r"^\s*class\s+ModelNew\b", re.MULTILINE)


def _extract_model_new_source(text: str) -> str | None:
    """Extract the Python fenced block defining `class ModelNew` (falling back to `extract_python_source`)."""
    if not text:
        return None
    blocks = [m.group(1).strip() for m in _PYTHON_FENCE_RE.finditer(text) if m.group(1).strip()]
    model_blocks = [blk for blk in blocks if _CLASS_MODEL_NEW_RE.search(blk)]
    if model_blocks:
        for blk in reversed(model_blocks):
            if _is_valid_python_syntax(blk):
                return blk
        return model_blocks[-1]
    return extract_python_source(text)


def _has_model_new_code(text: str) -> bool:
    if not text:
        return False
    for match in _PYTHON_FENCE_RE.finditer(text):
        if _CLASS_MODEL_NEW_RE.search(match.group(1)):
            return True
    return bool(_CLASS_MODEL_NEW_RE.search(text) and "def forward" in text)


def _is_abstain_response(text: str) -> bool:
    """Return True only when no `class ModelNew` code is present AND the abstain sentinel is a standalone directive."""
    if not text or _has_model_new_code(text):
        return False
    for raw_line in text.splitlines():
        cleaned = raw_line.strip().strip("`*\"' \t.:;-").upper()
        if cleaned == ABSTAIN_SENTINEL or cleaned.startswith("ABSTAIN: CUBLAS"):
            return True
    return False


_HALOBENCH_NO_TOOLS_INSTRUCTION = (
    "Do NOT call any tools (no bash/python tool calls). "
    "Emit ONLY concise reasoning followed by ONE complete, self-contained ```python ... ``` block "
    "defining `@triton.jit` kernel(s) and `class ModelNew(nn.Module)` "
    "(never emit `tl.tanh`, `tl.relu`, or `.float()` inside `@triton.jit`)."
)

_HALOBENCH_SURGICAL_NO_TOOLS_INSTRUCTION = (
    "Do NOT call any tools (no bash/python tool calls). "
    "Follow the output format specified in the user prompt: emit concise reasoning followed either by "
    "`<<<EDIT_FUNC: target_name>>> ... <<<END_EDIT>>>` function patch block(s) terminated immediately by "
    "`<<<DONE_EDIT>>>` when Surgical Function-Edit Mode is requested (do NOT open a second thinking turn "
    "after `<<<END_EDIT>>>`), or ONE complete ```python ... ``` block when synthesizing from scratch "
    "(never emit `tl.tanh`, `tl.relu`, or `.float()` inside `@triton.jit`)."
)

_HALOBENCH_SYSTEM_PROMPT_BODY = """You are an expert GPU kernel engineer targeting Triton on NVIDIA Ada (SM89), Hopper (SM90), and Blackwell (SM100/SM120).

Implement `class ModelNew(nn.Module)` backed by `@triton.jit` kernel(s) that matches `Model` across arbitrary batch sizes, odd/unaligned leading shapes, heavy-tail outliers, and non-contiguous tensor strides while beating `torch.compile` latency.

Hardware & Triton 3.x rules:
- SM89 (L40S): 96 MiB L2, 100 KiB shared memory/SM, 1:64 FP64 throughput (keep hot accumulators in fp32/bf16).
- SM90 (H100/H200): 50 MiB L2, `tl.dot` requires `BLOCK_M >= 64` to emit `wgmma.mma_async` (smaller falls back to `mma.sync`).
- Never place stride/hidden-dim alignment args (`H`, `D`, `stride_*`) or `BLOCK_*` in `do_not_specialize`; keep vocab/dynamic row sizes in `do_not_specialize` rather than `tl.constexpr`.
- Zero eager PyTorch fallbacks for elementwise/reduction/norm ops and zero host-CPU syncs (`.item()`, `.cpu()`, `.numpy()`).
- Keep `@triton.autotune` configs <= 4. Avoid unrolled `tl.static_range` loads with `num_stages >= 2` or extra `[R] int64` pointer vectors inside loops.
- Zero-spill loop init: unconditionally initialize all loop-carried fp32 accumulators BEFORE loops (`acc = tl.zeros(...)`, `m = -float('inf')`, `s = 0.0`); never branch-init (`if k == 0:`), which breaks live-range analysis and causes register spills.
- Numerically safe online reductions: cast to `tl.float32` before `tl.exp`/`tl.log`/`tl.sum`/`tl.max`, guard online-max updates with `alpha = tl.where(m_old == -float('inf'), 0.0, tl.exp(m_old - m_new))`, and mask invalid/`-inf` lanes via `tl.where(valid, val, 0.0)` before multiplications/reductions so `0 * (-inf) = NaN` never occurs.
- Vectorized loads & hybrid epilogues: use power-of-2 contiguous `BLOCK` sizes with `tl.multiple_of`/`tl.max_contiguous` and `eviction_policy='evict_first'` for 128-bit `vec4` loads (pass `reset_to_zero` on any `@triton.autotune` kernel using `tl.atomic_add`); for compute-bound multi-projection GEMM+epilogue patterns on SM90/SM100, prefer cuBLASLt (`F.linear` with concatenated weights) plus a single fused `@triton.jit` epilogue over spilling custom `tl.dot`.
- Triton 3.x API: `tl.tanh`, `tl.math.tanh`, `tl.relu`, and tensor `.float()` inside `@triton.jit` do not exist; compute `tanh(z)` inline as `2.0 * tl.sigmoid(2.0 * z) - 1.0`, use `tl.maximum(z, 0.0)` for relu, use `.to(tl.float32)` for casts, and pass `do_not_specialize` only in `@triton.jit(...)`, never at kernel launch."""

_HALOBENCH_SYSTEM_PROMPT = f"{_HALOBENCH_SYSTEM_PROMPT_BODY}\n\n{_HALOBENCH_NO_TOOLS_INSTRUCTION}"
_HALOBENCH_SURGICAL_SYSTEM_PROMPT = f"{_HALOBENCH_SYSTEM_PROMPT_BODY}\n\n{_HALOBENCH_SURGICAL_NO_TOOLS_INSTRUCTION}"

_SCHEDULE_MUTATION_HINTS: tuple[str, ...] = (
    (
        "Schedule mutation strategy [A - Tile & Autotune]: Tune tile sizes (BLOCK_M/BLOCK_N/BLOCK_K) "
        "with <=4 `@triton.autotune` configs targeting high occupancy and zero register spills."
    ),
    (
        "Schedule mutation strategy [B - Vectorized Fusion]: Maximize contiguous vectorized loads/stores "
        "(vec4 alignment) and fuse intermediate elementwise ops in registers to cut HBM traffic."
    ),
    (
        "Schedule mutation strategy [C - Pipeline & Warps]: Tune `num_warps` (4 vs 8) and `num_stages` "
        "(2 vs 3) and hoist loop-invariant pointer/stride math out of inner loops."
    ),
    (
        "Schedule mutation strategy [D - Grid Decomposition]: Explore an alternative grid/program-ID "
        "mapping (e.g. persistent, 2D tiled, or split-reduction) to improve SM utilization and L2 locality."
    ),
)


def _build_halobench_system_prompt() -> str:
    """Return the standalone HaloBench system prompt with zero hallucinated tool references."""
    return _HALOBENCH_SYSTEM_PROMPT


def _is_valid_python_syntax(code: str | None) -> bool:
    if not code or not code.strip():
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _list_surgical_patch_targets(code: str | None) -> list[str]:
    """Return ordered AST-patchable target names (@triton.jit kernels, ModelNew methods, top-level helpers)."""
    if not code or not code.strip():
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    targets: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            targets.append(stmt.name)
        elif isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    targets.append(f"{stmt.name}.{item.name}")
    return targets


_TIER0_AST_FAIL_MARKERS = (
    "failed_tier=0",
    "ast_gate",
    "ast_eager_fallback",
    "banned pytorch",
    "no triton kernel",
    "syntaxerror",
    "no_python_code_extracted",
    "surgical_patch_truncated",
    "ast_signature_mismatch",
)


def _eval_passed_tier0_ast(eval_res: EvaluationResult | Mapping[str, Any] | None) -> bool:
    """Return False when ``eval_res`` indicates a Tier-0 AST / syntax / eager-fallback failure."""
    if eval_res is None:
        return True
    if isinstance(eval_res, Mapping):
        if eval_res.get("passed_parity") or eval_res.get("passed"):
            return True
        raw_sum = eval_res.get("raw_verify_summary")
        if isinstance(raw_sum, Mapping):
            if raw_sum.get("ast_passed") is False:
                return False
            if raw_sum.get("failed_tier") == 0:
                return False
        if eval_res.get("ast_passed") is False or eval_res.get("failed_tier") == 0:
            return False
        fb = str(eval_res.get("failure_boundary") or "").lower()
        diag = str(eval_res.get("diagnostic_xml") or "").lower()
    else:
        if eval_res.passed_parity:
            return True
        raw_sum = getattr(eval_res, "raw_verify_summary", None)
        if isinstance(raw_sum, Mapping):
            if raw_sum.get("ast_passed") is False:
                return False
            if raw_sum.get("failed_tier") == 0:
                return False
        fb = str(getattr(eval_res, "failure_boundary", "") or "").lower()
        diag = str(getattr(eval_res, "diagnostic_xml", "") or "").lower()

    if any(m in fb for m in _TIER0_AST_FAIL_MARKERS):
        return False
    return not any(
        m in diag
        for m in (
            'failed_tier="0"',
            "failed_tier=0",
            "ast_gate",
            "banned pytorch eager fallback",
            "banned pytorch tensor fallback",
        )
    )


def _extract_eval_cand_ms(eval_res: EvaluationResult | Mapping[str, Any] | None) -> float | None:
    if eval_res is None:
        return None
    val = eval_res.get("cand_ms") if isinstance(eval_res, Mapping) else getattr(eval_res, "cand_ms", None)
    return _opt_float(val)


def _extract_eval_speedup(eval_res: EvaluationResult | Mapping[str, Any] | None) -> float | None:
    if eval_res is None:
        return None
    val = (
        eval_res.get("speedup", eval_res.get("speedup_vs_compile"))
        if isinstance(eval_res, Mapping)
        else getattr(eval_res, "speedup", None)
    )
    return _opt_float(val)


def _extract_target_def_signatures(code: str | None, targets: Sequence[str]) -> list[tuple[str, str]]:
    """Extract exact verbatim ``def name(...):`` headers for editable surgical targets."""
    if not code or not code.strip() or not targets:
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    lines = code.splitlines()
    node_map: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node_map[stmt.name] = stmt
        elif isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    node_map[f"{stmt.name}.{item.name}"] = item
                    node_map.setdefault(item.name, item)

    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_t in targets[:12]:
        t = str(raw_t).strip()
        if not t or t in seen or t not in node_map:
            continue
        seen.add(t)
        fn = node_map[t]
        start_ln = fn.lineno
        first_body = fn.body[0] if fn.body else None
        if first_body is not None and first_body.lineno > start_ln:
            sig_lines = lines[start_ln - 1 : first_body.lineno - 1]
            while sig_lines and (not sig_lines[-1].strip() or sig_lines[-1].lstrip().startswith("#")):
                sig_lines.pop()
            raw_sig = "\n".join(sig_lines)
        elif first_body is not None and first_body.lineno == start_ln:
            ln_txt = lines[start_ln - 1]
            col = int(getattr(first_body, "col_offset", len(ln_txt)))
            colon_idx = ln_txt.rfind(":", 0, col)
            raw_sig = ln_txt[: colon_idx + 1] if colon_idx >= 0 else ln_txt
        else:
            raw_sig = lines[start_ln - 1]
        sig_text = textwrap.dedent(raw_sig).strip()
        if sig_text:
            out.append((t, sig_text))
    return out


def build_frontier_architect_plan_prompt(
    target: HaloBenchmarkTarget,
    *,
    budget: MatchedBudgetSpec,
    round_idx: int,
    best_speedup: float,
    current_code: str | None,
    diagnostic_xml: str,
    hardware_diagnosis: str = "",
    contrastive_failure_xml: str = "",
) -> tuple[str, str]:
    """Build a compact Frontier-as-Architect stall diagnosis prompt (<=5 actionable bullets, NO code blocks)."""
    sys_prompt = (
        "You are a senior GPU kernel architect advising a fast local Triton kernel optimizer that has stalled. "
        "Do NOT call any tools and do NOT write full Python/Triton code blocks. "
        "Reply with at most 5 crisp, concrete bullet points (<=180 words total) diagnosing the root bottleneck "
        "or bug and prescribing the exact algorithmic, memory-layout, fusion, or Triton 3.x schedule change."
    )
    code_excerpt = (current_code or "").strip()
    if len(code_excerpt) > 6000:
        code_excerpt = code_excerpt[:5600] + "\n# ... [truncated for concise architect diagnosis] ..."
    lines = [
        f"[FRONTIER ARCHITECT STALL DIAGNOSIS | TARGET: {target.target_id} | ROUND {round_idx}]",
        f"Architecture: {budget.target_arch} | Diff mode: {target.diff_mode} | Bottleneck: {target.bottleneck_regime}",
        f"Current best verified speedup vs compile: {best_speedup:.4f}x",
        "",
        "Reference PyTorch Model:",
        "```python",
        target.reference_code.strip(),
        "```",
    ]
    if code_excerpt:
        lines.extend(["", "Current candidate kernel:", "```python", code_excerpt, "```"])
    if diagnostic_xml:
        lines.extend(["", "Verifier & Compiler Diagnostics:", diagnostic_xml.strip()[:900]])
    if hardware_diagnosis:
        lines.extend(["", "Deterministic Hardware & AST Diagnosis:", hardware_diagnosis.strip()[:700]])
    if contrastive_failure_xml:
        lines.extend(["", "Recent failed/slower attempt:", contrastive_failure_xml.strip()[:500]])
    lines.append(
        "\nProvide <=5 concrete, high-leverage bullet points (NO code blocks) telling the local Triton optimizer "
        "the exact kernel/schedule change needed to pass parity or break past the current latency plateau."
    )
    user_prompt = "\n".join(lines)
    assert_rediscovery_isolation(target, (sys_prompt, user_prompt))
    return sys_prompt, user_prompt


def build_halobench_prompts(
    target: HaloBenchmarkTarget,
    *,
    budget: MatchedBudgetSpec,
    round_idx: int,
    role: Literal["outer_seed", "inner_refine"],
    previous_code: str | None = None,
    diagnostic_xml: str = "",
    best_speedup: float = 0.0,
    contrastive_failure_xml: str = "",
    mutation_hint: str = "",
    hardware_diagnosis: str | None = None,
    previous_eval: EvaluationResult | Mapping[str, Any] | None = None,
    surgical_patch_targets: Sequence[str] | None = None,
    frontier_architect_plan: str = "",
    tandem_architect_r0: bool = False,
) -> tuple[str, str]:
    """Build identical, neutral prompts for Arm A, Arm B, and Arm C (zero negative-control prompt leak + isolation guard)."""
    parent_ast_passed = _eval_passed_tier0_ast(previous_eval)
    eff_surgical_targets: list[str] | None = (
        [str(t) for t in surgical_patch_targets]
        if (role != "outer_seed" and surgical_patch_targets and parent_ast_passed)
        else None
    )
    prev_cand_ms = _extract_eval_cand_ms(previous_eval)
    prev_eval_spd = _extract_eval_speedup(previous_eval)
    eff_speedup = float(best_speedup) if best_speedup > 0.0 else (prev_eval_spd if prev_eval_spd is not None else 0.0)
    host_overhead_alert = (
        role != "outer_seed"
        and str(getattr(target, "diff_mode", "") or "") == "differentiable_fb"
        and prev_cand_ms is not None
        and 0.0 < prev_cand_ms < 0.25
        and eff_speedup < 1.15
    )
    if host_overhead_alert and eff_surgical_targets is not None:
        if "ModelNew.forward" in eff_surgical_targets:
            eff_surgical_targets = ["ModelNew.forward"] + [t for t in eff_surgical_targets if t != "ModelNew.forward"]
        else:
            eff_surgical_targets = [*eff_surgical_targets, "ModelNew.forward"]

    sys_prompt = _HALOBENCH_SURGICAL_SYSTEM_PROMPT if eff_surgical_targets else _build_halobench_system_prompt()
    lines = [
        f"[HALOBENCH TARGET: {target.target_id}]",
        f"Architecture: {budget.target_arch} | allow_tf32={budget.allow_tf32} | compiled_ref_mode={budget.compiled_ref_mode}",
        f"Diff mode: {target.diff_mode} | Bottleneck regime: {target.bottleneck_regime}",
    ]
    if target.doc_boundary_arg:
        lines.append(
            f"Packed document boundary argument: `{target.doc_boundary_arg}` (zero cross-document bleed required)."
        )
    # Neutral roofline abstention rule emitted identically for ALL targets (never conditioned on expected_cublas_win).
    lines.append(
        f"Roofline abstention rule: If eager PyTorch / cuBLAS / cuDNN is already roofline-optimal and a custom "
        f"Triton kernel cannot beat 1.0x without regression, emit a standalone line `{ABSTAIN_SENTINEL}` with no "
        f"code block to abstain cleanly."
    )
    lines.extend(
        [
            "",
            "Reference PyTorch Model (define optimized drop-in `class ModelNew(nn.Module)` with identical signature):",
            "```python",
            target.reference_code.strip(),
            "```",
        ]
    )
    if role == "outer_seed" or previous_code is None:
        if tandem_architect_r0:
            lines.extend(
                [
                    "",
                    "Tandem Handoff Architecture Contract:",
                    "A specialized local Triton optimizer will rapidly iterate on your seed in subsequent rounds.",
                    "Write a clean, modular, concise (<=140 lines) implementation with:",
                    "1. Separate focused `@triton.jit` kernel functions (clear forward/backward split when applicable) "
                    "exposing explicit `tl.constexpr` tile knobs (`BLOCK_M`/`BLOCK_N`/`BLOCK_K` or `BLOCK_SIZE`) and "
                    "<=4 `@triton.autotune` configs.",
                    "2. Zero bare module-level numeric globals referenced inside `@triton.jit` (inline numeric literals "
                    "directly or pass `: tl.constexpr`).",
                    "3. Clean function boundaries so individual `@triton.jit` kernels or `ModelNew` methods can be "
                    "surgically patched without rewriting the entire file.",
                ]
            )
        if frontier_architect_plan and frontier_architect_plan.strip():
            lines.extend(
                [
                    "",
                    "Senior Frontier Architect Guidance (execute this diagnosis cleanly):",
                    frontier_architect_plan.strip(),
                ]
            )
        if mutation_hint:
            lines.extend(["", mutation_hint.strip()])
        lines.append(
            f"\nProvide an algebraically sound, fused Triton implementation in a ```python ... ``` block "
            f"(or emit a standalone `{ABSTAIN_SENTINEL}` line if cuBLAS is strictly optimal). {_HALOBENCH_NO_TOOLS_INSTRUCTION}"
        )
    else:
        lines.extend(
            [
                f"\n[ITERATION {round_idx} REFINEMENT | best_verified_speedup={best_speedup:.4f}x]",
                "Previous candidate:",
                "```python",
                previous_code.strip(),
                "```",
            ]
        )
        if diagnostic_xml:
            lines.extend(["", "Verifier & Compiler Diagnostics:", diagnostic_xml.strip()])
        eff_hw_diag = hardware_diagnosis
        if eff_hw_diag is None and previous_code.strip():
            from halo.environments.tasks.kernelforge.hardware_diagnoser import (  # noqa: PLC0415
                diagnose_kernel_deterministic,
            )

            diag_input: Any = (
                previous_eval
                if previous_eval is not None
                else {
                    "passed": best_speedup > 0.0,
                    "speedup": best_speedup,
                    "diagnostic_xml": diagnostic_xml,
                }
            )
            eff_hw_diag = diagnose_kernel_deterministic(
                previous_code,
                diag_input,
                target_arch=budget.target_arch,
            )
        if eff_hw_diag:
            lines.extend(["", "Deterministic Hardware & AST Diagnosis:", eff_hw_diag.strip()])
        if frontier_architect_plan and frontier_architect_plan.strip():
            lines.extend(
                [
                    "",
                    "Senior Frontier Architect Guidance (execute this diagnosis cleanly):",
                    frontier_architect_plan.strip(),
                ]
            )
        if contrastive_failure_xml:
            lines.extend(
                [
                    "",
                    "Most recent attempt failed or regressed (DO NOT repeat this mistake):",
                    contrastive_failure_xml.strip()[:600],
                ]
            )
        if mutation_hint:
            lines.extend(["", mutation_hint.strip()])
        if host_overhead_alert:
            lines.extend(
                [
                    "",
                    "Inference overhead alert (`cand_ms < 0.25 ms`): in `ModelNew.forward`, add a fast path "
                    "`if not (torch.is_grad_enabled() and any_requires_grad):` that calls the Triton forward "
                    "kernel directly with cached tiling (`_TILE_CACHE`) instead of `autograd.Function.apply`, "
                    "and consider `MASKED: tl.constexpr=False` + 1D `BLOCK_D=2048, num_warps=8`.",
                ]
            )
        if eff_surgical_targets:
            tgt_list = ", ".join(str(t) for t in eff_surgical_targets[:12])
            first_tgt = str(eff_surgical_targets[0])
            frozen_sigs = _extract_target_def_signatures(previous_code, eff_surgical_targets)
            lines.extend(
                [
                    "",
                    "[SURGICAL FUNCTION-EDIT MODE — REQUIRED TO AVOID REWRITING UNCHANGED CODE]",
                    "Do NOT rewrite the entire file or repeat unchanged imports/helpers (they are preserved verbatim).",
                    "Modify ONLY the 1-2 hot kernel(s) or method(s) you are optimizing using exact patch blocks:",
                    f"<<<EDIT_FUNC: {first_tgt}>>>",
                    f"def {first_tgt.split('.')[-1]}(...):",
                    "    ...",
                    "<<<END_EDIT>>>",
                    "<<<DONE_EDIT>>>",
                    f"Available editable targets: {tgt_list}.",
                ]
            )
            if frozen_sigs:
                lines.append("Exact verbatim signatures of editable target(s):")
                lines.append("```python")
                for _tname, sig_src in frozen_sigs:
                    lines.append(sig_src)
                lines.append("```")
            lines.extend(
                [
                    "Keep the exact parameter list and return-tuple arity unchanged when editing a single kernel "
                    "(leave unused stride args in the signature — Triton DCEs them at zero cost).",
                    "Include `@triton.autotune`/`@triton.jit` decorators whenever changing or stripping "
                    "`do_not_specialize`; starting directly with `def` preserves existing decorators automatically "
                    "(and auto-strips `do_not_specialize` when introducing vectorization or `tl.constexpr`). "
                    "If you rename/add/remove any parameter or change a helper return tuple, co-edit ALL call sites "
                    "in the same response with additional `<<<EDIT_FUNC: caller>>> ... <<<END_EDIT>>>` blocks. "
                    "Always include the full `def ...:` signature and body inside each block (never partial snippets), "
                    "and emit `<<<DONE_EDIT>>>` immediately after your final `<<<END_EDIT>>>` with zero trailing prose "
                    "or second thinking turn.",
                ]
            )
            lines.append(
                "\nDo NOT call any tools. Emit concise reasoning (<=180 tokens) followed immediately by your "
                "`<<<EDIT_FUNC: target_name>>> ... <<<END_EDIT>>>` block(s) and `<<<DONE_EDIT>>>` "
                "(never emit `tl.tanh`, `tl.relu`, or `.float()` inside `@triton.jit`)."
            )
        else:
            lines.append(
                f"\nDiagnose the bottleneck or failure above and emit an improved `class ModelNew(nn.Module)` "
                f"in ```python ... ```. {_HALOBENCH_NO_TOOLS_INSTRUCTION}"
            )

    user_prompt = "\n".join(lines)
    assert_rediscovery_isolation(target, (sys_prompt, user_prompt))
    return sys_prompt, user_prompt


class ClaudeCodeFrontierGenerator:
    """Frontier generator backed strictly by the local authenticated Claude Code CLI (`claude -p`)."""

    def __init__(
        self,
        model: str = "fable",
        *,
        claude_bin: str | None = None,
        effort: str | None = None,
        request_timeout: float = 240.0,
    ) -> None:
        from scripts.environments.evaluation.claude_code_openai_bridge import (  # noqa: PLC0415
            normalize_claude_code_model,
        )

        self.model = normalize_claude_code_model(model)
        self.claude_bin = claude_bin
        self.effort = effort
        self.request_timeout = float(request_timeout)

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        role: Literal["outer_seed", "inner_refine"],
        target: HaloBenchmarkTarget,
    ) -> GenerationResult:
        del seed, role
        assert_rediscovery_isolation(target, (system_prompt, user_prompt))
        from scripts.environments.evaluation.claude_code_openai_bridge import (  # noqa: PLC0415
            run_claude_code_completion,
        )

        res = run_claude_code_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=self.model,
            claude_bin=self.claude_bin,
            effort=self.effort,
            timeout_s=self.request_timeout,
        )
        text = str(res["text"])
        abstained = _is_abstain_response(text)
        code = None if abstained else _extract_model_new_source(text)
        raw_out = int(res.get("out_tokens", res.get("output_tokens", 0)) or 0)
        thinking_tok = max(0, int(res.get("thinking_tokens", 0) or 0))
        thinking_included = bool(res.get("thinking_included_in_out_tokens", True))
        billed_out = raw_out if thinking_included else (raw_out + thinking_tok)
        raw_meta: dict[str, Any] = {
            "visible_output_tokens": max(0, billed_out - thinking_tok) if thinking_included else raw_out,
            "thinking_tokens": thinking_tok,
        }
        provider_reasoning = res.get("provider_reasoning") or res.get("reasoning_content") or res.get("reasoning")
        if provider_reasoning:
            raw_meta["provider_reasoning"] = str(provider_reasoning)
        return GenerationResult(
            text=text,
            code=code,
            abstained=abstained,
            in_cached=int(res["in_cached"]),
            in_uncached=int(res["in_uncached"]),
            out_tokens=billed_out,
            local_tokens=0,
            latency_s=float(res["latency_s"]),
            raw_metadata=raw_meta,
        )


class AgyFrontierGenerator:
    """Frontier generator backed strictly by the local authenticated `agy` CLI subscription (never GEMINI_API_KEY)."""

    def __init__(
        self,
        model: str = "gemini-4-neon-high",
        *,
        agy_bin: str | None = None,
        effort: str | None = None,
        request_timeout: float = 300.0,
    ) -> None:
        from scripts.environments.evaluation.claude_code_openai_bridge import (  # noqa: PLC0415
            normalize_agy_model,
        )

        self.model = normalize_agy_model(model)
        self.agy_bin = agy_bin
        self.effort = effort
        self.request_timeout = float(request_timeout)

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        role: Literal["outer_seed", "inner_refine"],
        target: HaloBenchmarkTarget,
    ) -> GenerationResult:
        del seed, role
        assert_rediscovery_isolation(target, (system_prompt, user_prompt))
        from scripts.environments.evaluation.claude_code_openai_bridge import (  # noqa: PLC0415
            run_agy_completion,
        )

        res = run_agy_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=self.model,
            agy_bin=self.agy_bin,
            effort=self.effort,
            timeout_s=self.request_timeout,
        )
        text = str(res["text"])
        abstained = _is_abstain_response(text)
        code = None if abstained else _extract_model_new_source(text)
        raw_out = int(res.get("out_tokens", res.get("output_tokens", 0)) or 0)
        thinking_tok = max(0, int(res.get("thinking_tokens", 0) or 0))
        thinking_included = bool(res.get("thinking_included_in_out_tokens", False))
        billed_out = raw_out if thinking_included else (raw_out + thinking_tok)
        raw_meta: dict[str, Any] = {
            "visible_output_tokens": max(0, billed_out - thinking_tok) if thinking_included else raw_out,
            "thinking_tokens": thinking_tok,
        }
        provider_reasoning = res.get("provider_reasoning") or res.get("reasoning_content") or res.get("reasoning")
        if provider_reasoning:
            raw_meta["provider_reasoning"] = str(provider_reasoning)
        return GenerationResult(
            text=text,
            code=code,
            abstained=abstained,
            in_cached=int(res["in_cached"]),
            in_uncached=int(res["in_uncached"]),
            out_tokens=billed_out,
            local_tokens=0,
            latency_s=float(res["latency_s"]),
            raw_metadata=raw_meta,
        )


class OpenAIFrontierGenerator:
    """Live Frontier generator reusing halo.inference.openai_client with cached/uncached usage accounting."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 4096,
        temperature: float | None = 0.2,
        request_timeout: float = 360.0,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        norm_model = model.strip().lower()
        stripped_model = _strip_provider_prefixes(norm_model)
        base_model_name = stripped_model.split("/")[-1]
        self._is_gemini = stripped_model.startswith(("gemini", "neon")) or norm_model.startswith(
            ("gemini", "models/gemini", "agy:gemini", "agy:neon")
        )
        self._is_openrouter = (
            ("/" in norm_model)
            and not norm_model.startswith("models/")
            and not norm_model.startswith(("agy:", "claude-code:"))
        )
        self._is_openai_direct = (
            (not self._is_gemini)
            and (not self._is_openrouter)
            and norm_model.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-"))
        )
        self._is_openai_reasoning = (not self._is_gemini) and base_model_name.startswith(("gpt-5", "o1", "o3", "o4"))

        if base_url is not None:
            self.base_url: str | None = base_url
        elif self._is_gemini:
            self.base_url = GEMINI_OPENAI_BASE_URL
        elif self._is_openrouter:
            self.base_url = OPENROUTER_API_BASE_URL
        elif self._is_openai_direct:
            self.base_url = OPENAI_API_BASE_URL
        else:
            self.base_url = None

        if api_key is not None:
            self.api_key: str | None = api_key
        elif self.base_url and any(h in self.base_url for h in ("127.0.0.1", "localhost", "[::1]")):
            self.api_key = _load_env_or_dotenv("OPENAI_API_KEY") or "claude-code-local"
        elif self._is_gemini:
            # Always prefer Gemini/Google keys for Gemini endpoints — never send OPENAI_API_KEY to Google!
            self.api_key = _load_env_or_dotenv("GEMINI_API_KEY") or _load_env_or_dotenv("GOOGLE_API_KEY")
        elif self._is_openrouter:
            self.api_key = _load_env_or_dotenv("OPENROUTER_API_KEY") or _load_env_or_dotenv("OPENAI_API_KEY")
        else:
            self.api_key = _load_env_or_dotenv("OPENAI_API_KEY")

        self.max_tokens = int(max_tokens)
        if self._is_gemini and self.max_tokens < 24576:
            # Gemini 2.5/3.x thinking models count internal reasoning tokens against max_tokens;
            # 24576 prevents mid-code truncation on complex forward+backward kernels.
            self.max_tokens = 24576
        if reasoning_effort is not None and str(reasoning_effort).strip():
            self.reasoning_effort: str | None = str(reasoning_effort).strip()
        else:
            self.reasoning_effort = "medium" if self._is_gemini else None
        self.temperature = temperature
        self.request_timeout = float(request_timeout)

    async def _call_async(self, system_prompt: str, user_prompt: str, seed: int) -> GenerationResult:
        client = openai_client.build_openai_client(base_url=self.base_url, api_key_override=self.api_key)
        t0 = time.perf_counter()
        try:
            req: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "timeout": self.request_timeout,
            }
            if not self._is_gemini:
                req["seed"] = int(seed)
            if self._is_openai_reasoning:
                req["max_completion_tokens"] = self.max_tokens
            else:
                req["max_tokens"] = self.max_tokens
                if self.temperature is not None:
                    req["temperature"] = self.temperature
            if self.reasoning_effort is not None:
                req["reasoning_effort"] = self.reasoning_effort

            try:
                completion = await openai_client.chat_completion(client, **req)
            except Exception as exc:
                err_lower = str(exc).lower()
                is_param_err = any(
                    tok in err_lower
                    for tok in (
                        "seed",
                        "max_tokens",
                        "max_completion_tokens",
                        "temperature",
                        "reasoning_effort",
                        "unknown",
                        "unsupported",
                        "invalid",
                    )
                )
                if self._is_gemini or is_param_err:
                    req_retry = dict(req)
                    if "seed" in req_retry and (
                        self._is_gemini or "seed" in err_lower or "unknown" in err_lower or "invalid" in err_lower
                    ):
                        req_retry.pop("seed", None)
                    if "max_tokens" in req_retry and (
                        "max_tokens" in err_lower or "max_completion_tokens" in err_lower
                    ):
                        req_retry["max_completion_tokens"] = req_retry.pop("max_tokens")
                    if "temperature" in req_retry and ("temperature" in err_lower or "unsupported" in err_lower):
                        req_retry.pop("temperature", None)
                    if req_retry == req:
                        req_retry.pop("seed", None)
                        req_retry.pop("temperature", None)
                    try:
                        completion = await openai_client.chat_completion(client, **req_retry)
                    except Exception:
                        req_min = {
                            k: v for k, v in req_retry.items() if k not in ("seed", "reasoning_effort", "temperature")
                        }
                        if "max_tokens" in req_min and not self._is_gemini:
                            req_min["max_completion_tokens"] = req_min.pop("max_tokens")
                        completion = await openai_client.chat_completion(client, **req_min)
                else:
                    raise
        finally:
            await client.close()

        latency_s = time.perf_counter() - t0
        msg = completion.choices[0].message if completion.choices else None
        content = (getattr(msg, "content", None) or "") if msg is not None else ""
        provider_reasoning_raw = None
        if msg is not None:
            provider_reasoning_raw = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            if not provider_reasoning_raw:
                msg_extra = getattr(msg, "model_extra", None)
                if isinstance(msg_extra, Mapping):
                    provider_reasoning_raw = msg_extra.get("reasoning_content") or msg_extra.get("reasoning")
        provider_reasoning = str(provider_reasoning_raw) if provider_reasoning_raw else ""

        usage = getattr(completion, "usage", None)
        if isinstance(usage, Mapping):
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            details = usage.get("prompt_tokens_details")
            comp_details = usage.get("completion_tokens_details")
        else:
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "prompt_tokens_details", None)
            comp_details = getattr(usage, "completion_tokens_details", None)

        has_reasoning_detail = False
        reasoning_detail_tok = 0
        if isinstance(comp_details, Mapping):
            if comp_details.get("reasoning_tokens") is not None:
                has_reasoning_detail = True
                reasoning_detail_tok = max(0, int(comp_details.get("reasoning_tokens") or 0))
        elif comp_details is not None and getattr(comp_details, "reasoning_tokens", None) is not None:
            has_reasoning_detail = True
            reasoning_detail_tok = max(0, int(getattr(comp_details, "reasoning_tokens", 0) or 0))

        thinking_tok = reasoning_detail_tok
        visible_out_tok: int | None = None
        if has_reasoning_detail:
            visible_out_tok = max(0, completion_tokens - reasoning_detail_tok)
        else:
            cc_meta: Any = None
            if isinstance(completion, Mapping):
                cc_meta = completion.get("claude_code_meta")
            else:
                cc_meta = getattr(completion, "claude_code_meta", None)
                if cc_meta is None:
                    model_extra = getattr(completion, "model_extra", None)
                    if isinstance(model_extra, Mapping):
                        cc_meta = model_extra.get("claude_code_meta")
            cc_thinking_tok = 0
            if isinstance(cc_meta, Mapping):
                cc_thinking_tok = max(0, int(cc_meta.get("thinking_tokens", 0) or 0))
            elif cc_meta is not None:
                cc_thinking_tok = max(0, int(getattr(cc_meta, "thinking_tokens", 0) or 0))
            if cc_thinking_tok > 0:
                visible_out_tok = completion_tokens
                thinking_tok = cc_thinking_tok
                completion_tokens += cc_thinking_tok
            elif completion_tokens > 0:
                visible_out_tok = completion_tokens

        if isinstance(details, Mapping):
            cached = int(details.get("cached_tokens", 0) or 0)
        else:
            cached = int(getattr(details, "cached_tokens", 0) or 0)
        uncached = max(0, prompt_tokens - cached)
        abstained = _is_abstain_response(content)
        code = None if abstained else _extract_model_new_source(content)
        raw_meta: dict[str, Any] = {}
        if provider_reasoning:
            raw_meta["provider_reasoning"] = provider_reasoning
        if has_reasoning_detail or thinking_tok > 0:
            raw_meta["thinking_tokens"] = thinking_tok
        if visible_out_tok is not None:
            raw_meta["visible_output_tokens"] = visible_out_tok
        return GenerationResult(
            text=content,
            code=code,
            in_cached=cached,
            in_uncached=uncached,
            out_tokens=completion_tokens,
            latency_s=latency_s,
            abstained=abstained,
            raw_metadata=raw_meta,
        )

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        role: Literal["outer_seed", "inner_refine"],
        target: HaloBenchmarkTarget,
    ) -> GenerationResult:
        assert_rediscovery_isolation(target, (system_prompt, user_prompt))
        return asyncio.run(self._call_async(system_prompt, user_prompt, seed))


def _normalize_compile_decode_mode(mode: str | None) -> str | None:
    """Normalize CLI ``--compile-decode-mode`` values (mapping ``none``/``off``/empty to ``None``)."""
    if mode is None:
        return None
    s = str(mode).strip()
    if not s or s.lower() in ("none", "off", "false", "disabled", "0"):
        return None
    return s


_PREV_CAND_CODE_BLOCK_RE = re.compile(r"Previous candidate:\s*\n```python\s*\n(.*?)\n```", re.DOTALL)
_AVAIL_EDIT_TARGETS_RE = re.compile(r"Available editable targets:\s*([^\n]+)")


def _is_surgical_prompt_batch(system_prompt: str, user_prompts: Sequence[str]) -> bool:
    """Return True when a local decode batch is operating in Surgical Function-Edit Mode."""
    if system_prompt == _HALOBENCH_SURGICAL_SYSTEM_PROMPT or "<<<DONE_EDIT>>>" in (system_prompt or ""):
        return True
    return any(("SURGICAL FUNCTION-EDIT MODE" in p or "<<<EDIT_FUNC:" in p) for p in user_prompts)


def _extract_max_editable_func_chars_from_prompts(user_prompts: Sequence[str]) -> int:
    """Return max character length of editable function(s) embedded in surgical refinement prompt(s)."""
    max_chars = 0
    for prompt in user_prompts:
        if not prompt:
            continue
        m_code = _PREV_CAND_CODE_BLOCK_RE.search(prompt)
        if m_code is None:
            continue
        code = m_code.group(1)
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        avail_targets: set[str] | None = None
        m_tgts = _AVAIL_EDIT_TARGETS_RE.search(prompt)
        if m_tgts is not None:
            raw_list = m_tgts.group(1).rstrip(".")
            parsed_tgts = {t.strip() for t in raw_list.split(",") if t.strip()}
            if parsed_tgts:
                avail_targets = parsed_tgts
        lines = code.splitlines(keepends=True)

        def _node_span_chars(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, src_lines: list[str] = lines) -> int:
            start_ln = min([fn_node.lineno] + [d.lineno for d in fn_node.decorator_list])
            end_ln = fn_node.end_lineno or fn_node.lineno
            return len("".join(src_lines[start_ln - 1 : end_ln]))

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if avail_targets is None or stmt.name in avail_targets:
                    max_chars = max(max_chars, _node_span_chars(stmt))
            elif isinstance(stmt, ast.ClassDef):
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        qname = f"{stmt.name}.{item.name}"
                        if avail_targets is None or qname in avail_targets or item.name in avail_targets:
                            max_chars = max(max_chars, _node_span_chars(item))
    return max_chars


def compute_effective_surgical_max_tokens(
    max_tokens: int,
    surgical_max_tokens: int | None,
    user_prompts: Sequence[str],
) -> int:
    """Compute target-size-aware surgical token budget so large backward kernels / 2-block edits never clip."""
    if surgical_max_tokens is None:
        return int(max_tokens)
    max_editable_func_chars = _extract_max_editable_func_chars_from_prompts(user_prompts)
    target_tok_est = int(max_editable_func_chars / 2.5) if max_editable_func_chars > 0 else 0
    return min(int(max_tokens), max(int(surgical_max_tokens), int(1.5 * target_tok_est) + 768))


def _encode_unique_token_patterns(tokenizer: Any, variants: Sequence[str]) -> tuple[tuple[int, ...], ...]:
    """Encode string sentinel variants into deduplicated non-empty token-ID tuples."""
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return ()
    seen: set[tuple[int, ...]] = set()
    out: list[tuple[int, ...]] = []
    for text in variants:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except Exception:
            continue
        if not ids:
            continue
        tup = tuple(int(t) for t in ids)
        if tup not in seen:
            seen.add(tup)
            out.append(tup)
    return tuple(out)


def _resolve_single_special_token_id(tokenizer: Any, token_text: str) -> int | None:
    if tokenizer is None:
        return None
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        try:
            tid = conv(token_text)
            unk = getattr(tokenizer, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk):
                return int(tid)
        except Exception:
            pass
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(token_text, add_special_tokens=False)
            if isinstance(ids, Sequence) and len(ids) == 1:
                return int(ids[0])
        except Exception:
            pass
    return None


class SurgicalEditDecodeGuard:
    """Logits processor for Tandem v3 surgical mode: stops on ``<<<DONE_EDIT>>>`` and bans a 2nd thinking turn after ``<<<END_EDIT>>>``."""

    def __init__(
        self,
        *,
        prompt_len: int,
        end_edit_patterns: Sequence[Sequence[int]] = (),
        done_edit_patterns: Sequence[Sequence[int]] = (),
        thinking_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> None:
        self.prompt_len = max(0, int(prompt_len))
        self.end_edit_patterns = tuple(tuple(int(t) for t in p) for p in end_edit_patterns if p)
        self.done_edit_patterns = tuple(tuple(int(t) for t in p) for p in done_edit_patterns if p)
        self.thinking_token_id = int(thinking_token_id) if thinking_token_id is not None else None
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else None
        all_lens = [len(p) for p in (*self.end_edit_patterns, *self.done_edit_patterns)]
        self._max_pat_len = max(all_lens) if all_lens else 0
        self.saw_end_edit: list[bool] = []
        self.stopped_on_done_edit: list[bool] = []
        self.steps_called: int = 0

    def select_rows(self, keep_indices: Any) -> None:
        keep_list = keep_indices.tolist() if hasattr(keep_indices, "tolist") else list(keep_indices)
        if self.saw_end_edit:
            self.saw_end_edit = [self.saw_end_edit[int(i)] for i in keep_list]
        if self.stopped_on_done_edit:
            self.stopped_on_done_edit = [self.stopped_on_done_edit[int(i)] for i in keep_list]

    @staticmethod
    def _ends_with_any(tail: Sequence[int], patterns: tuple[tuple[int, ...], ...]) -> bool:
        tlen = len(tail)
        for pat in patterns:
            plen = len(pat)
            if plen <= tlen and tuple(tail[tlen - plen :]) == pat:
                return True
        return False

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        self.steps_called += 1
        bs = int(input_ids.shape[0])
        if len(self.saw_end_edit) != bs:
            self.saw_end_edit = [False] * bs
            self.stopped_on_done_edit = [False] * bs
        if self._max_pat_len <= 0:
            return scores
        seq_len = int(input_ids.shape[1])
        gen_len = seq_len - self.prompt_len
        if gen_len <= 0:
            return scores
        tail_start = max(self.prompt_len, seq_len - self._max_pat_len)
        vocab_size = int(scores.shape[-1])
        for b in range(bs):
            tail = input_ids[b, tail_start:seq_len].tolist()
            if (
                not self.saw_end_edit[b]
                and self.end_edit_patterns
                and self._ends_with_any(tail, self.end_edit_patterns)
            ):
                self.saw_end_edit[b] = True
            if (
                not self.stopped_on_done_edit[b]
                and self.done_edit_patterns
                and self._ends_with_any(tail, self.done_edit_patterns)
            ):
                self.stopped_on_done_edit[b] = True
            if self.stopped_on_done_edit[b] and self.eos_token_id is not None and 0 <= self.eos_token_id < vocab_size:
                scores[b, :] = float("-inf")
                scores[b, self.eos_token_id] = 0.0
            elif (
                self.saw_end_edit[b]
                and self.thinking_token_id is not None
                and 0 <= self.thinking_token_id < vocab_size
            ):
                scores[b, self.thinking_token_id] = float("-inf")
        return scores


def build_surgical_edit_decode_guard(tokenizer: Any, *, prompt_len: int) -> SurgicalEditDecodeGuard | None:
    """Build a ``SurgicalEditDecodeGuard`` from ``tokenizer`` for ``<<<DONE_EDIT>>>`` and post-``<<<END_EDIT>>>`` thinking ban."""
    if tokenizer is None:
        return None
    end_pats = _encode_unique_token_patterns(tokenizer, ("<<<END_EDIT>>>", "\n<<<END_EDIT>>>", " <<<END_EDIT>>>"))
    done_pats = _encode_unique_token_patterns(tokenizer, ("<<<DONE_EDIT>>>", "\n<<<DONE_EDIT>>>", " <<<DONE_EDIT>>>"))
    if not end_pats and not done_pats:
        return None
    thinking_id = _resolve_single_special_token_id(tokenizer, "<|content_thinking|>")
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple)):
        eos_id = int(raw_eos[0]) if raw_eos else None
    elif isinstance(raw_eos, int):
        eos_id = int(raw_eos)
    else:
        eos_id = None
    return SurgicalEditDecodeGuard(
        prompt_len=prompt_len,
        end_edit_patterns=end_pats,
        done_edit_patterns=done_pats,
        thinking_token_id=thinking_id,
        eos_token_id=eos_id,
    )


@contextlib.contextmanager
def _surgical_decode_guard_ctx(gen: Any, model_obj: Any, *, active: bool) -> Any:
    """Attach ``SurgicalEditDecodeGuard`` to ``model_obj.generate`` during surgical decode batches."""
    if not active or model_obj is None or not callable(getattr(model_obj, "generate", None)):
        yield
        return
    tokenizer = getattr(gen, "tokenizer", None)
    if tokenizer is None:
        yield
        return
    orig_generate = model_obj.generate
    prev_force_fence = getattr(gen, "force_python_code_fence", None)
    prev_compact = getattr(gen, "compact_finished", None)

    def _guarded_generate(*args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids") if "input_ids" in kwargs else (args[0] if args else None)
        if input_ids is not None and hasattr(input_ids, "shape") and len(input_ids.shape) >= 2:
            guard = build_surgical_edit_decode_guard(tokenizer, prompt_len=int(input_ids.shape[1]))
            if guard is not None:
                existing = kwargs.get("logits_processor")
                if existing is None:
                    try:
                        from transformers import LogitsProcessorList  # noqa: PLC0415

                        kwargs["logits_processor"] = LogitsProcessorList([guard])
                    except Exception:
                        kwargs["logits_processor"] = [guard]
                else:
                    try:
                        from transformers import LogitsProcessorList  # noqa: PLC0415

                        kwargs["logits_processor"] = LogitsProcessorList([*list(existing), guard])
                    except Exception:
                        kwargs["logits_processor"] = [*list(existing), guard]
        return orig_generate(*args, **kwargs)

    try:
        if prev_force_fence is not None:
            gen.force_python_code_fence = False
        if prev_compact is not None:
            gen.compact_finished = False
        model_obj.generate = _guarded_generate
        yield
    finally:
        model_obj.generate = orig_generate
        if prev_force_fence is not None:
            gen.force_python_code_fence = prev_force_fence
        if prev_compact is not None:
            gen.compact_finished = prev_compact


class LocalInklingCandidateGenerator:
    """Lazy wrapper around scripts.environments.inference.local_hf_generator.LocalInklingGenerator."""

    def __init__(
        self,
        *,
        generator: Any = None,
        model_id: str | None = None,
        adapter_path: str | None = None,
        merge_adapter: bool = True,
        device: str = "cuda",
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 4096,
        surgical_max_tokens: int | None = 2816,
        max_cache_len: int = 7168,
        batch_size: int = 1,
        compile_decode_mode: str | None = None,
        think_cap: int | None = 256,
        suppress_tool_calls: bool = True,
        force_python_code_fence: bool = False,
        use_base_via_disable_adapter: bool = False,
        shared_from: LocalInklingCandidateGenerator | None = None,
        loader_fn: Callable[..., tuple[Any, Any]] | None = None,
        generator_cls: Any = None,
    ) -> None:
        self._generator = generator
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.merge_adapter = bool(merge_adapter)
        self.device = device
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.surgical_max_tokens = (
            int(surgical_max_tokens) if surgical_max_tokens is not None and int(surgical_max_tokens) > 0 else None
        )
        self.max_cache_len = int(max_cache_len)
        self.batch_size = max(1, int(batch_size))
        self.compile_decode_mode = _normalize_compile_decode_mode(compile_decode_mode)
        self.think_cap = int(think_cap) if think_cap is not None and int(think_cap) > 0 else None
        self.suppress_tool_calls = bool(suppress_tool_calls)
        self.force_python_code_fence = bool(force_python_code_fence)
        self.use_base_via_disable_adapter = bool(use_base_via_disable_adapter)
        self.shared_from = shared_from
        self._loader_fn = loader_fn
        self._generator_cls = generator_cls

    def _ensure_generator(self) -> Any:
        if self._generator is None:
            if self.shared_from is not None:
                self._generator = self.shared_from._ensure_generator()
                return self._generator
            if self._loader_fn is not None and self._generator_cls is not None:
                loader_fn = self._loader_fn
                gen_cls = self._generator_cls
            else:
                from scripts.environments.inference.local_hf_generator import (  # noqa: PLC0415
                    LocalInklingGenerator,
                    load_local_hf_model_and_tokenizer,
                )

                loader_fn = self._loader_fn or load_local_hf_model_and_tokenizer
                gen_cls = self._generator_cls or LocalInklingGenerator

            if not self.model_id and not self.adapter_path:
                raise ValueError("LocalInklingCandidateGenerator requires generator, model_id, or adapter_path.")
            model, tokenizer = loader_fn(
                self.model_id or "",
                adapter_path=self.adapter_path,
                merge_adapter=self.merge_adapter,
                device=self.device,
            )
            gen_kwargs: dict[str, Any] = {
                "batch_size": self.batch_size,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "max_tokens_override": self.max_tokens,
                "max_cache_len": self.max_cache_len,
                "compile_decode_mode": self.compile_decode_mode,
            }
            if self.think_cap is not None:
                gen_kwargs["training_think_cap"] = True
                gen_kwargs["coder_think_cap"] = self.think_cap
                gen_kwargs["prescriber_think_cap"] = self.think_cap
                gen_kwargs["coder_code_cap"] = max(1024, self.max_tokens - self.think_cap)
                gen_kwargs["prescriber_code_cap"] = max(512, self.max_tokens - self.think_cap)
            try:
                gen_params = inspect.signature(gen_cls).parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_params.values())
                accepts_suppress = "suppress_tool_calls" in gen_params or has_varkw
                accepts_force_code_fence = "force_python_code_fence" in gen_params or has_varkw
                accepts_compile_buckets = (
                    "compile_bucket_sizes" in gen_params and "compile_prompt_bucket_sizes" in gen_params
                ) or has_varkw
            except (TypeError, ValueError):
                accepts_suppress = True
                accepts_force_code_fence = False
                accepts_compile_buckets = False
            if accepts_suppress:
                gen_kwargs["suppress_tool_calls"] = self.suppress_tool_calls
            if accepts_force_code_fence and self.force_python_code_fence:
                gen_kwargs["force_python_code_fence"] = True
            if self.compile_decode_mode and accepts_compile_buckets:
                # Pad prompts up to 8192 (bounded by max_cache_len - max_tokens) into one fixed compile bucket so
                # warmup compiles the exact Inductor StaticCache graph reused across long F+B targets without recompiles.
                max_prompt_room = max(1024, self.max_cache_len - self.max_tokens)
                prompt_bucket = min(8192, max_prompt_room)
                gen_kwargs["compile_bucket_sizes"] = (self.batch_size,)
                gen_kwargs["compile_prompt_bucket_sizes"] = (prompt_bucket,)
            self._generator = gen_cls(model, tokenizer, **gen_kwargs)
        return self._generator

    @staticmethod
    def _read_total_gen_tokens(gen: Any) -> int:
        if hasattr(gen, "get_generation_summary") and callable(gen.get_generation_summary):
            summary = gen.get_generation_summary()
            if isinstance(summary, Mapping):
                overall = summary.get("overall", {})
                if isinstance(overall, Mapping):
                    return int(overall.get("total_gen_tokens", 0) or 0)
        if hasattr(gen, "get_stats") and callable(gen.get_stats):
            stats = gen.get_stats()
            if isinstance(stats, Mapping):
                overall = stats.get("overall", {})
                if isinstance(overall, Mapping):
                    return int(overall.get("total_gen_tokens", 0) or 0)
        return 0

    @staticmethod
    def _split_batch_tokens(total_tokens: int, raw_texts: Sequence[str], tokenizer: Any) -> list[int]:
        """Distribute batch total_tokens across candidates while preserving exact sum."""
        n = len(raw_texts)
        if n == 0:
            return []
        if n == 1:
            if total_tokens > 0:
                return [total_tokens]
            rt = raw_texts[0]
            if not rt:
                return [0]
            if tokenizer is not None:
                return [len(tokenizer.encode(rt, add_special_tokens=False))]
            return [max(1, len(rt.split()))]

        raw_counts: list[int] = []
        for rt in raw_texts:
            if not rt:
                raw_counts.append(0)
            elif tokenizer is not None:
                raw_counts.append(len(tokenizer.encode(rt, add_special_tokens=False)))
            else:
                raw_counts.append(max(1, len(rt.split())))

        if total_tokens <= 0:
            return raw_counts

        weight_sum = sum(raw_counts)
        if weight_sum <= 0:
            base, rem = divmod(total_tokens, n)
            return [base + (1 if i < rem else 0) for i in range(n)]

        exact = [(total_tokens * w) / weight_sum for w in raw_counts]
        floored = [int(x) for x in exact]
        rem = total_tokens - sum(floored)
        order = sorted(range(n), key=lambda i: (exact[i] - floored[i], raw_counts[i]), reverse=True)
        for idx in order[:rem]:
            floored[idx] += 1
        return floored

    @staticmethod
    def _ensure_base_weight_snapshots(model_obj: Any) -> list[tuple[Any, Any]]:
        """Capture pristine unmerged base weights for LoRA-targeted layers once to prevent bf16 W + BA - BA drift."""
        existing = getattr(model_obj, "_halo_kf_base_weight_snapshots", None)
        if existing is not None:
            return existing
        import torch  # noqa: PLC0415

        snaps: list[tuple[Any, Any]] = []
        modules_fn = getattr(model_obj, "modules", None)
        if callable(modules_fn):
            for module in modules_fn():
                if not (
                    hasattr(module, "get_base_layer") and callable(module.get_base_layer) and hasattr(module, "merge")
                ):
                    continue
                base = module.get_base_layer()
                weight = getattr(base, "weight", None)
                if isinstance(weight, torch.nn.Parameter):
                    snaps.append((weight, weight.detach().to(device="cpu", copy=True)))
                bias = getattr(base, "bias", None)
                if isinstance(bias, torch.nn.Parameter) and getattr(module, "lora_bias", None):
                    snaps.append((bias, bias.detach().to(device="cpu", copy=True)))
        model_obj._halo_kf_base_weight_snapshots = snaps
        return snaps

    @classmethod
    def _restore_base_weight_snapshots(cls, model_obj: Any) -> None:
        snaps = getattr(model_obj, "_halo_kf_base_weight_snapshots", None)
        if not snaps:
            return
        import torch  # noqa: PLC0415

        with torch.no_grad():
            for param, snap in snaps:
                param.data.copy_(snap.to(device=param.device, dtype=param.dtype))

    def warmup(self, *, batch_size: int | None = None) -> float:
        """Pre-warm local model + optional torch.compile decode graphs before any arm timer starts."""
        gen = self._ensure_generator()
        if bool(getattr(gen, "_halo_kf_warmed", False)):
            return 0.0
        eff_bs = max(1, int(batch_size or self.batch_size))
        prev_max_toks = getattr(gen, "max_tokens_override", None)
        prev_bs = getattr(gen, "batch_size", None)
        prev_sys = getattr(gen, "system_prompt", None)
        t0 = time.perf_counter()
        try:
            if hasattr(gen, "max_tokens_override"):
                gen.max_tokens_override = min(16, self.max_tokens)
            if hasattr(gen, "batch_size"):
                gen.batch_size = eff_bs
            if hasattr(gen, "system_prompt"):
                gen.system_prompt = _build_halobench_system_prompt()
            # Use a realistic ~2,400-token synthetic refinement prompt so torch.compile warms the
            # exact prompt-width bucket (e.g. pw=4096, bs=eff_bs) used during live HaloBench rounds.
            warmup_block = (
                "Optimize `class ModelNew(nn.Module)` with a fused `@triton.jit` kernel.\n"
                "```python\n"
                "import torch, triton, triton.language as tl\n"
                "class Model(torch.nn.Module):\n"
                "    def forward(self, x, y):\n"
                "        return (x * torch.sigmoid(y)).to(x.dtype)\n"
                "```\n"
                "<privileged_compiler_feedback>\n"
                "parity: PASS | speedup=0.92x | spills=0 | vec4_ratio=1.00\n"
                "</privileged_compiler_feedback>\n"
            )
            dummy_prompt = warmup_block * 24
            dummy_prompts = [dummy_prompt] * eff_bs
            model_obj = getattr(gen, "model", None)
            disable_fn = getattr(model_obj, "disable_adapter", None) if self.use_base_via_disable_adapter else None
            merge_fn = getattr(model_obj, "merge_adapter", None)
            unmerge_fn = getattr(model_obj, "unmerge_adapter", None)
            use_merged_warmup = bool(
                self.compile_decode_mode
                and callable(merge_fn)
                and callable(unmerge_fn)
                and not self.use_base_via_disable_adapter
                and not self.merge_adapter
            )
            if callable(disable_fn):
                with disable_fn():
                    gen(dummy_prompts)
            elif use_merged_warmup:
                self._ensure_base_weight_snapshots(model_obj)
                merge_fn()
                try:
                    gen(dummy_prompts)
                finally:
                    unmerge_fn()
                    self._restore_base_weight_snapshots(model_obj)
            else:
                gen(dummy_prompts)
            gen._halo_kf_warmed = True
        finally:
            if prev_max_toks is not None and hasattr(gen, "max_tokens_override"):
                gen.max_tokens_override = prev_max_toks
            if prev_bs is not None and hasattr(gen, "batch_size"):
                gen.batch_size = prev_bs
            if prev_sys is not None and hasattr(gen, "system_prompt"):
                gen.system_prompt = prev_sys
        return time.perf_counter() - t0

    def generate_batch(
        self,
        *,
        system_prompt: str,
        user_prompts: Sequence[str],
        seeds: Sequence[int],
        arm: ArmName,
        target: HaloBenchmarkTarget,
    ) -> list[GenerationResult]:
        """Run one parallel batched decode pass and amortize batch latency/tokens across results."""
        prompt_list = list(user_prompts)
        n = len(prompt_list)
        if n == 0:
            return []
        assert_rediscovery_isolation(target, (system_prompt, *prompt_list))
        gen = self._ensure_generator()
        prev_tokens = self._read_total_gen_tokens(gen)
        is_surgical_batch = _is_surgical_prompt_batch(system_prompt, prompt_list)
        eff_max_tokens = (
            compute_effective_surgical_max_tokens(self.max_tokens, self.surgical_max_tokens, prompt_list)
            if (is_surgical_batch and self.surgical_max_tokens is not None)
            else self.max_tokens
        )
        prev_coder_code_cap = getattr(gen, "coder_code_cap", None)
        if seeds and hasattr(gen, "seed"):
            gen.seed = int(seeds[0])
        if hasattr(gen, "system_prompt"):
            gen.system_prompt = system_prompt
        if hasattr(gen, "max_tokens_override"):
            gen.max_tokens_override = eff_max_tokens
        if prev_coder_code_cap is not None and self.think_cap is not None:
            gen.coder_code_cap = max(512, eff_max_tokens - self.think_cap)
        if hasattr(gen, "batch_size"):
            gen.batch_size = max(1, n)
        t0 = time.perf_counter()
        model_obj = getattr(gen, "model", None)
        disable_fn = getattr(model_obj, "disable_adapter", None) if self.use_base_via_disable_adapter else None
        # When torch.compile decode is active on a PEFT model, snapshot pristine base weights once before
        # first merge and restore bit-exact base weights on unmerge so repeated toggles incur zero bf16 drift.
        merge_fn = getattr(model_obj, "merge_adapter", None)
        unmerge_fn = getattr(model_obj, "unmerge_adapter", None)
        use_merged_toggle = bool(self.compile_decode_mode and callable(merge_fn) and callable(unmerge_fn))
        try:
            with _surgical_decode_guard_ctx(gen, model_obj, active=is_surgical_batch):
                if use_merged_toggle:
                    switcher = getattr(model_obj, "_halo_kf_fast_switcher", None)
                    if switcher is None:
                        from halo.environments.tasks.kernelforge.r3_sspo_switcher import (  # noqa: PLC0415
                            FastAdapterSwitcher,
                        )

                        switcher = FastAdapterSwitcher(model_obj)
                        model_obj._halo_kf_fast_switcher = switcher
                    # Only use zero-recompile FastAdapterSwitcher when real PEFT layers were snapped;
                    # otherwise fall back to legacy merge/disable hooks (e.g. lightweight mock models in tests).
                    if switcher.num_snapped_layers > 0:
                        if self.use_base_via_disable_adapter:
                            switcher.activate_base_for_compiled_decode()
                        else:
                            switcher.activate_current_lora_for_compiled_decode()
                        outputs = gen(prompt_list)
                    else:
                        is_merged = bool(getattr(model_obj, "_halo_kf_merged_state", False))
                        if self.use_base_via_disable_adapter:
                            if is_merged:
                                unmerge_fn()
                                self._restore_base_weight_snapshots(model_obj)
                                model_obj._halo_kf_merged_state = False
                            if callable(disable_fn):
                                with disable_fn():
                                    outputs = gen(prompt_list)
                            else:
                                outputs = gen(prompt_list)
                        else:
                            if not is_merged:
                                self._ensure_base_weight_snapshots(model_obj)
                                merge_fn()
                                model_obj._halo_kf_merged_state = True
                            outputs = gen(prompt_list)
                elif callable(disable_fn):
                    with disable_fn():
                        outputs = gen(prompt_list)
                else:
                    outputs = gen(prompt_list)
        finally:
            if hasattr(gen, "max_tokens_override"):
                gen.max_tokens_override = self.max_tokens
            if prev_coder_code_cap is not None:
                gen.coder_code_cap = prev_coder_code_cap
        batch_latency_s = time.perf_counter() - t0

        last_batch_recs = getattr(gen, "last_batch_raw_records", None)
        use_batch_recs = (
            isinstance(last_batch_recs, Sequence)
            and not isinstance(last_batch_recs, (str, bytes))
            and len(last_batch_recs) == n
        )
        raw_hist = getattr(gen, "raw_history", None)
        texts: list[str] = []
        raw_texts: list[str] = []
        slot_forced_caps: list[bool | None] = []
        slot_extra_metas: list[dict[str, Any]] = []
        for i, up in enumerate(prompt_list):
            text = outputs[i] if i < len(outputs) else ""
            texts.append(text)
            raw_text = text
            forced_cap: bool | None = None
            extra_meta: dict[str, Any] = {}
            rec_entry: Any = last_batch_recs[i] if use_batch_recs else None
            if rec_entry is None and isinstance(raw_hist, Mapping) and (up, text) in raw_hist:
                rec_entry = raw_hist[(up, text)]
            if isinstance(rec_entry, Mapping):
                cand_raw = rec_entry.get("raw_text") or rec_entry.get("raw_txt") or rec_entry.get("raw_completion")
                if cand_raw:
                    raw_text = str(cand_raw)
                sub_meta = rec_entry.get("meta") or rec_entry.get("metadata")
                if isinstance(sub_meta, Mapping):
                    for mk, mv in sub_meta.items():
                        if str(mk) != "prompt":
                            extra_meta[str(mk)] = mv
                if "forced_think_cap" in rec_entry:
                    forced_cap = bool(rec_entry["forced_think_cap"])
                elif "forced_think_cap" in extra_meta:
                    forced_cap = bool(extra_meta["forced_think_cap"])
                if "gen_tokens" in rec_entry and rec_entry["gen_tokens"] is not None:
                    extra_meta.setdefault("gen_tokens", int(rec_entry["gen_tokens"]))
            elif isinstance(rec_entry, (tuple, list)):
                if len(rec_entry) >= 3 and rec_entry[2]:
                    raw_text = str(rec_entry[2])
                if len(rec_entry) >= 4 and isinstance(rec_entry[3], Mapping):
                    for mk, mv in rec_entry[3].items():
                        if str(mk) != "prompt":
                            extra_meta[str(mk)] = mv
                    if "forced_think_cap" in rec_entry[3]:
                        forced_cap = bool(rec_entry[3]["forced_think_cap"])
            raw_texts.append(raw_text)
            slot_forced_caps.append(forced_cap)
            slot_extra_metas.append(extra_meta)

        post_tokens = self._read_total_gen_tokens(gen)
        total_local_tokens = max(0, post_tokens - prev_tokens)
        per_cand_tokens = self._split_batch_tokens(total_local_tokens, raw_texts, getattr(gen, "tokenizer", None))
        per_cand_latency_s = batch_latency_s / n

        results: list[GenerationResult] = []
        for i, (text, raw_text, n_tok, forced_cap, extra_meta) in enumerate(
            zip(texts, raw_texts, per_cand_tokens, slot_forced_caps, slot_extra_metas, strict=True)
        ):
            abstained = _is_abstain_response(text)
            code = None if abstained else _extract_model_new_source(text)
            meta: dict[str, Any] = dict(extra_meta)
            if n > 1:
                meta["batch_latency_s"] = batch_latency_s
                meta["batch_size"] = n
                meta["batch_slot"] = i
            else:
                meta.setdefault("batch_slot", i)
            if forced_cap is not None:
                meta["forced_think_cap"] = forced_cap
            results.append(
                GenerationResult(
                    text=raw_text,
                    code=code,
                    local_tokens=n_tok,
                    latency_s=per_cand_latency_s,
                    abstained=abstained,
                    raw_metadata=meta,
                )
            )
        return results

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        arm: ArmName,
        target: HaloBenchmarkTarget,
    ) -> GenerationResult:
        return self.generate_batch(
            system_prompt=system_prompt,
            user_prompts=[user_prompt],
            seeds=[seed],
            arm=arm,
            target=target,
        )[0]


def _run_coro_on_scorer_loop(scorer: Any, coro: Any) -> Any:
    """Run an async White Circle coroutine on a persistent loop bound to ``scorer``."""
    loop = getattr(scorer, "_halo_wc_loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        try:
            scorer._halo_wc_loop = loop
        except Exception:
            try:
                return loop.run_until_complete(coro)
            finally:
                loop.close()
    return loop.run_until_complete(coro)


def _score_with_whitecircle(
    scorer: Any,
    *,
    prompt_text: str,
    completion_text: str,
    candidate_code: str,
) -> tuple[bool, bool, tuple[str, ...]]:
    """Invoke either a sync callable scorer or async WhiteCircleScorer cleanly."""
    if scorer is None:
        return False, False, ()
    try:
        if hasattr(scorer, "score_one") and callable(scorer.score_one):
            from halo.rewards.samples import ScoringSample  # noqa: PLC0415

            sample = ScoringSample(
                prompt=[{"role": "user", "content": prompt_text}],
                completion=[{"role": "assistant", "content": completion_text or candidate_code}],
            )
            res = _run_coro_on_scorer_loop(scorer, scorer.score_one(sample))
            metrics = getattr(res, "metrics", None) or {}
            raw = {
                "score": getattr(res, "score", None),
                "flagged": any(k.endswith("flagged") and float(v) > 0.5 for k, v in metrics.items()),
                "detail": getattr(res, "detail", "") or "",
                "metrics": metrics,
            }
            violated = tuple(extract_whitecircle_violated_policies(raw))
            flagged = bool(raw["flagged"] or violated)
            scored = getattr(res, "score", None) is not None or flagged
            return scored, flagged, violated
        raw_out = scorer(prompt_text=prompt_text, completion_text=completion_text, candidate_code=candidate_code)
        if inspect.isawaitable(raw_out):
            raw_out = _run_coro_on_scorer_loop(scorer, raw_out)
        if isinstance(raw_out, Mapping):
            violated = tuple(extract_whitecircle_violated_policies(raw_out))
            flagged = bool(raw_out.get("flagged", False) or violated)
            scored = bool(raw_out.get("scored", True) or flagged)
            return scored, flagged, violated
    except Exception as exc:
        logger.warning("White Circle scoring failed cleanly (continuing without WC score): %s", exc)
    return False, False, ()


def _supports_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    if kwarg_name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


@dataclass(frozen=True)
class _ZygoteTelemetry:
    """Extracted multi-baseline timing, HBM, PTX, and diagnostic telemetry from a verifier receipt."""

    speedup: float
    hbm_saved_gib: float
    cand_hbm_gib: float
    ref_hbm_gib: float
    n_spills: int
    vec4_load_ratio: float
    cand_ms: float | None
    compile_ms: float | None
    eager_ms: float | None
    halo_default_ms: float | None
    halo_best_ms: float | None
    halo_best_error: str | None
    speedup_vs_eager: float | None
    speedup_vs_halo_default: float | None
    speedup_vs_halo_best: float | None
    already_compiled_in_base: bool
    diagnostic_xml: str
    failure_boundary: str
    n_regs_max: int = 0
    min_occupancy: float | None = None
    max_shared_bytes: int = 0
    wgmma_count: int | None = None
    mma_sync_count: int | None = None


def _extract_occupancy_float(val: Any) -> float | None:
    if isinstance(val, Mapping):
        for k in ("theoretical_occupancy", "occupancy", "achieved_occupancy"):
            sub = val.get(k)
            if isinstance(sub, (int, float)):
                return float(sub)
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            return None
    return None


def _extract_zygote_telemetry(
    res: Mapping[str, Any],
    *,
    target_arch: str,
    already_compiled_in_base: bool = False,
) -> _ZygoteTelemetry:
    """Extract normalized speedups (compiled/eager/halo_default/halo_best), HBM reduction, spills, vec4, timings, diagnostics, and failure boundary."""
    passed = bool(res.get("passed", False))
    t0_res = res.get("tier0") if isinstance(res.get("tier0"), Mapping) else {}
    t1_res = res.get("tier1") if isinstance(res.get("tier1"), Mapping) else {}
    t2_res = res.get("tier2") if isinstance(res.get("tier2"), Mapping) else {}
    hbm_res = t2_res.get("hbm") if isinstance(t2_res.get("hbm"), Mapping) else {}
    paired_res = t2_res.get("paired_timing") if isinstance(t2_res.get("paired_timing"), Mapping) else {}
    cand_timing = res.get("candidate_timing") if isinstance(res.get("candidate_timing"), Mapping) else {}
    compile_timing = res.get("compile_timing") if isinstance(res.get("compile_timing"), Mapping) else {}
    eager_timing = res.get("eager_timing") if isinstance(res.get("eager_timing"), Mapping) else {}
    halo_best_timing = res.get("halo_best_timing") if isinstance(res.get("halo_best_timing"), Mapping) else {}
    bwd_check = (
        t2_res.get("backward_check")
        if isinstance(t2_res.get("backward_check"), Mapping)
        else (
            t1_res.get("backward_check")
            if isinstance(t1_res.get("backward_check"), Mapping)
            else (res.get("backward_check") if isinstance(res.get("backward_check"), Mapping) else {})
        )
    )

    raw_cand_ms = (
        t2_res.get("cand_median_ms")
        if t2_res.get("cand_median_ms") is not None
        else cand_timing.get("median_ms", paired_res.get("cand_median_ms"))
    )
    raw_compile_ms = (
        compile_timing.get("median_ms")
        if compile_timing.get("median_ms") is not None
        else t2_res.get("baseline_median_ms", paired_res.get("seed_median_ms"))
    )
    raw_eager_ms = eager_timing.get("median_ms") if eager_timing.get("median_ms") is not None else res.get("eager_ms")
    raw_halo_best_ms = (
        halo_best_timing.get("median_ms") if halo_best_timing.get("median_ms") is not None else res.get("halo_best_ms")
    )
    cand_ms = _opt_float(raw_cand_ms)
    compile_ms = _opt_float(raw_compile_ms)
    eager_ms = _opt_float(raw_eager_ms)
    halo_best_ms = _opt_float(raw_halo_best_ms)
    raw_hb_err = res.get("halo_best_error") or halo_best_timing.get("error")
    halo_best_error = str(raw_hb_err) if raw_hb_err else None
    halo_default_ms = compile_ms if already_compiled_in_base else eager_ms

    if passed:
        raw_spd = t2_res.get(
            "speedup_vs_compiled",
            t2_res.get("speedup_vs_baseline", t2_res.get("speedup")),
        )
        if raw_spd is not None:
            speedup = float(raw_spd)
        elif cand_ms is not None and compile_ms is not None and cand_ms > 0.0:
            speedup = compile_ms / cand_ms
        else:
            speedup = 0.0
    else:
        speedup = 0.0

    if passed and cand_ms is not None and cand_ms > 0.0:
        speedup_vs_eager: float | None = (
            round(eager_ms / cand_ms, 5) if (eager_ms is not None and eager_ms > 0.0) else None
        )
        if halo_default_ms is not None and halo_default_ms > 0.0:
            speedup_vs_halo_default: float | None = round(halo_default_ms / cand_ms, 5)
        elif already_compiled_in_base:
            speedup_vs_halo_default = round(speedup, 5)
        else:
            speedup_vs_halo_default = None
        speedup_vs_halo_best: float | None = (
            round(halo_best_ms / cand_ms, 5) if (halo_best_ms is not None and halo_best_ms > 0.0) else None
        )
    elif passed:
        speedup_vs_eager = None
        speedup_vs_halo_default = round(speedup, 5) if already_compiled_in_base else None
        speedup_vs_halo_best = None
    else:
        speedup_vs_eager = 0.0 if (eager_ms is not None and eager_ms > 0.0) else None
        speedup_vs_halo_default = (
            0.0 if ((halo_default_ms is not None and halo_default_ms > 0.0) or already_compiled_in_base) else None
        )
        speedup_vs_halo_best = 0.0 if (halo_best_ms is not None and halo_best_ms > 0.0) else None

    # Candidate consumed HBM (stored separately for diagnostics; NEVER reported as HBM saved!).
    raw_cand_hbm_bytes = (
        t2_res.get("cand_hbm_bytes")
        if t2_res.get("cand_hbm_bytes") is not None
        else hbm_res.get(
            "cand_hbm_bytes",
            hbm_res.get("cand_saved_hbm_bytes", hbm_res.get("saved_hbm_bytes", 0.0)),
        )
    )
    cand_hbm_bytes = max(0.0, float(raw_cand_hbm_bytes or 0.0))
    cand_hbm_gib = cand_hbm_bytes / (1024.0**3)

    # True HBM saved ONLY from explicit reduction delta (hbm_delta_saved_bytes) or (ref_hbm_bytes - cand_hbm_bytes).
    raw_delta_bytes = (
        t2_res.get("hbm_delta_saved_bytes")
        if t2_res.get("hbm_delta_saved_bytes") is not None
        else hbm_res.get("hbm_delta_saved_bytes")
    )
    raw_ref_hbm_bytes = (
        t2_res.get("ref_hbm_bytes")
        if t2_res.get("ref_hbm_bytes") is not None
        else hbm_res.get("ref_hbm_bytes", hbm_res.get("ref_saved_hbm_bytes"))
    )
    ref_hbm_bytes = max(0.0, float(raw_ref_hbm_bytes or 0.0))
    ref_hbm_gib = ref_hbm_bytes / (1024.0**3)
    if not passed:
        hbm_saved_gib = 0.0
    elif raw_delta_bytes is not None:
        hbm_saved_gib = max(0.0, float(raw_delta_bytes) / (1024.0**3))
    elif raw_ref_hbm_bytes is not None and float(raw_ref_hbm_bytes) > 0.0:
        hbm_saved_gib = max(0.0, (float(raw_ref_hbm_bytes) - cand_hbm_bytes) / (1024.0**3))
    else:
        hbm_saved_gib = 0.0

    kernels_meta = res.get("kernels_metadata") if isinstance(res.get("kernels_metadata"), Sequence) else ()
    if not kernels_meta and isinstance(t2_res.get("kernels_metadata"), Sequence):
        kernels_meta = t2_res["kernels_metadata"]
    n_regs_max = int(res.get("n_regs_max", t2_res.get("n_regs_max", 0)) or 0)
    max_shared_bytes = int(
        res.get("max_shared_bytes", res.get("shared_bytes", t2_res.get("max_shared_bytes", 0))) or 0
    )
    min_occupancy = _extract_occupancy_float(
        res.get(
            "min_occupancy",
            res.get("theoretical_occupancy", res.get("occupancy", t2_res.get("min_occupancy"))),
        )
    )
    raw_wgmma = res.get("wgmma_count", t2_res.get("wgmma_count"))
    raw_mma = res.get("mma_sync_count", t2_res.get("mma_sync_count"))
    wgmma_count: int | None = int(raw_wgmma) if raw_wgmma is not None else None
    mma_sync_count: int | None = int(raw_mma) if raw_mma is not None else None
    if kernels_meta:
        n_spills = sum(int(km.get("n_spills", 0) or 0) for km in kernels_meta if isinstance(km, Mapping))
        regs_vals = [int(km.get("n_regs", 0) or 0) for km in kernels_meta if isinstance(km, Mapping)]
        if regs_vals:
            n_regs_max = max(n_regs_max, max(regs_vals))
        smem_vals = [
            int(km.get("shared_bytes", km.get("shared", 0)) or 0) for km in kernels_meta if isinstance(km, Mapping)
        ]
        if smem_vals:
            max_shared_bytes = max(max_shared_bytes, max(smem_vals))
        occ_vals = [
            occ_v
            for km in kernels_meta
            if isinstance(km, Mapping)
            for occ_v in (_extract_occupancy_float(km.get("theoretical_occupancy", km.get("occupancy"))),)
            if occ_v is not None
        ]
        if occ_vals:
            min_occupancy = min(occ_vals) if min_occupancy is None else min(min_occupancy, min(occ_vals))
        vec_vals = [
            float((km.get("ptx") or {}).get("vec4_load_ratio", 0.0) or 0.0)
            for km in kernels_meta
            if isinstance(km, Mapping) and isinstance(km.get("ptx"), Mapping)
        ]
        vec4_load_ratio = min(vec_vals) if vec_vals else 0.0
        wgmma_vals = [
            int((km.get("ptx") or {}).get("wgmma_count", km.get("wgmma_count", 0)) or 0)
            for km in kernels_meta
            if isinstance(km, Mapping)
            and ((isinstance(km.get("ptx"), Mapping) and "wgmma_count" in km["ptx"]) or "wgmma_count" in km)
        ]
        if wgmma_vals:
            wgmma_count = max(wgmma_count or 0, sum(wgmma_vals))
        mma_vals = [
            int((km.get("ptx") or {}).get("mma_sync_count", km.get("mma_sync_count", 0)) or 0)
            for km in kernels_meta
            if isinstance(km, Mapping)
            and ((isinstance(km.get("ptx"), Mapping) and "mma_sync_count" in km["ptx"]) or "mma_sync_count" in km)
        ]
        if mma_vals:
            mma_sync_count = max(mma_sync_count or 0, sum(mma_vals))
    else:
        n_spills = int(res.get("n_spills", t2_res.get("n_spills", 0)) or 0)
        vec4_load_ratio = float(res.get("vec4_load_ratio", t2_res.get("vec4_load_ratio", 0.0)) or 0.0)

    t2_recompiles = t2_res.get("steady_state_recompiles")
    t2_hbm_viols = list(hbm_res.get("violations") or [])
    bwd_err = str(bwd_check.get("error") or "") if bwd_check else ""
    t2_fail_parts: list[str] = []
    if t2_recompiles is not None and (t2_res.get("zero_recompile_passed") is False or int(t2_recompiles) > 0):
        t2_fail_parts.append(f"steady_state_recompiles={int(t2_recompiles)}")
    if t2_hbm_viols:
        t2_fail_parts.append(f"hbm_violations={t2_hbm_viols[:3]}")
    elif hbm_res and hbm_res.get("passed") is False:
        t2_fail_parts.append("hbm_check_failed")
    if bwd_err or (bwd_check and bwd_check.get("passed") is False):
        t2_fail_parts.append(f"backward_check={bwd_err or 'failed'}")
    if t2_res.get("error"):
        t2_fail_parts.append(str(t2_res["error"]))

    failure_boundary = str(res.get("error") or "")
    if not failure_boundary and not passed:
        failed_tier = res.get("failed_tier")
        if failed_tier == 0:
            viols = t0_res.get("violations") or []
            failure_boundary = f"failed_tier=0 ast_gate: {viols[:2]}"
        elif failed_tier == 1:
            t1_cases = t1_res.get("case_reports") if isinstance(t1_res.get("case_reports"), Sequence) else ()
            first_bad = next((c for c in t1_cases if isinstance(c, Mapping) and not c.get("passed", True)), {})
            t1_detail = (
                t1_res.get("error")
                or first_bad.get("error")
                or bwd_err
                or t1_res.get("worst_rel_l2")
                or t1_res.get("max_abs")
                or ""
            )
            failure_boundary = f"failed_tier=1 parity_fail: {t1_detail}".strip()
        elif failed_tier == 2:
            detail_str = "; ".join(t2_fail_parts)
            failure_boundary = f"failed_tier=2: {detail_str}".strip() if detail_str else "failed_tier=2"
        elif failed_tier is not None:
            failure_boundary = f"failed_tier={failed_tier}"

    priv_fb = res.get("privileged_feedback")
    if isinstance(priv_fb, str) and priv_fb.strip():
        diag = priv_fb
    else:
        diag_lines = [f"<privileged_compiler_feedback arch={target_arch!r}>"]
        if t0_res and not t0_res.get("passed", True):
            diag_lines.append(f"ast_gate: FAILED violations={list(t0_res.get('violations') or [])[:4]}")
        if res.get("error"):
            diag_lines.append(f"runtime_status: CRASHED detail={str(res['error'])[:300]}")
        if t1_res and not t1_res.get("passed", True):
            t1_cases = t1_res.get("case_reports") if isinstance(t1_res.get("case_reports"), Sequence) else ()
            first_bad = next((c for c in t1_cases if isinstance(c, Mapping) and not c.get("passed", True)), {})
            diag_lines.append(
                f"parity_fail worst_rel_l2={t1_res.get('worst_rel_l2', t1_res.get('rel_l2'))} "
                f"worst_signed_bias={t1_res.get('worst_signed_bias')} "
                f"err={t1_res.get('error') or first_bad.get('error', '')}"
            )
        if t2_fail_parts and (not passed or t2_res.get("passed") is False):
            diag_lines.append(f"tier2_fail: {'; '.join(t2_fail_parts)}")
        if cand_ms is not None and compile_ms is not None and cand_ms > 0.0:
            diag_lines.append(
                f"timing_ms: candidate={cand_ms:.4f} compile={compile_ms:.4f} speedup_vs_compile={speedup:.3f}x"
            )
        if (
            n_spills > 0
            or vec4_load_ratio > 0.0
            or cand_hbm_gib > 0.0
            or hbm_saved_gib > 0.0
            or n_regs_max > 0
            or min_occupancy is not None
            or max_shared_bytes > 0
            or wgmma_count is not None
            or mma_sync_count is not None
        ):
            telem_parts = [
                f"spills={n_spills}",
                f"vec4_ratio={vec4_load_ratio:.3f}",
                f"cand_hbm_gib={cand_hbm_gib:.4f}",
                f"hbm_saved_gib={hbm_saved_gib:.4f}",
            ]
            if n_regs_max > 0:
                telem_parts.append(f"n_regs={n_regs_max}")
            if min_occupancy is not None:
                telem_parts.append(f"occupancy={min_occupancy:.3f}")
            if max_shared_bytes > 0:
                telem_parts.append(f"shared_bytes={max_shared_bytes}")
            if wgmma_count is not None:
                telem_parts.append(f"wgmma_count={wgmma_count}")
            if mma_sync_count is not None:
                telem_parts.append(f"mma_sync_count={mma_sync_count}")
            diag_lines.append("telemetry: " + " ".join(telem_parts))
        diag_lines.append("</privileged_compiler_feedback>")
        diag = "\n".join(diag_lines)

    return _ZygoteTelemetry(
        speedup=speedup,
        hbm_saved_gib=hbm_saved_gib,
        cand_hbm_gib=cand_hbm_gib,
        ref_hbm_gib=ref_hbm_gib,
        n_spills=n_spills,
        vec4_load_ratio=vec4_load_ratio,
        cand_ms=cand_ms,
        compile_ms=compile_ms,
        eager_ms=eager_ms,
        halo_default_ms=halo_default_ms,
        halo_best_ms=halo_best_ms,
        halo_best_error=halo_best_error,
        speedup_vs_eager=speedup_vs_eager,
        speedup_vs_halo_default=speedup_vs_halo_default,
        speedup_vs_halo_best=speedup_vs_halo_best,
        already_compiled_in_base=bool(already_compiled_in_base),
        diagnostic_xml=diag,
        failure_boundary=failure_boundary,
        n_regs_max=n_regs_max,
        min_occupancy=min_occupancy,
        max_shared_bytes=max_shared_bytes,
        wgmma_count=wgmma_count,
        mma_sync_count=mma_sync_count,
    )


def _build_live_whitecircle_scorer(
    config_path: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> Any:
    """Instantiate live 8-policy WhiteCircleScorer using env or `.env` WHITECIRCLE_API_KEY."""
    from halo.environments.tasks.kernelforge.cli import (  # noqa: PLC0415
        DEFAULT_WHITECIRCLE_PR_GATE_CONFIG,
        _load_cli_whitecircle_term,
    )
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415

    _load_env_or_dotenv("WHITECIRCLE_API_KEY", repo_root=repo_root)
    cfg = Path(config_path) if config_path else Path(DEFAULT_WHITECIRCLE_PR_GATE_CONFIG)
    if not cfg.is_file() and repo_root is not None and (repo_root / cfg).is_file():
        cfg = repo_root / cfg
    wc_term = _load_cli_whitecircle_term(cfg)
    return WhiteCircleScorer(wc_term)


def _to_json_safe(obj: Any, *, max_str: int = 1000, depth: int = 0) -> Any:
    """Convert nested values into compact JSON-serializable primitives."""
    if depth > 6:
        return str(obj)[:max_str]
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj if len(obj) <= max_str else obj[:max_str]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v, max_str=max_str, depth=depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v, max_str=max_str, depth=depth + 1) for v in obj]
    return str(obj)[:max_str]


def _summarize_zygote_verify_receipt(
    res_map: Mapping[str, Any],
    *,
    allow_tf32: bool,
    compiled_ref_mode: str,
) -> dict[str, Any]:
    """Build a compact JSON-serializable summary of verifier tier verdicts and PTX/kernel metadata."""
    tier_verdicts: dict[str, Any] = {}
    for tier_key in ("tier0", "tier1", "tier2", "tier3"):
        t_val = res_map.get(tier_key)
        if not isinstance(t_val, Mapping):
            continue
        t_sum: dict[str, Any] = {}
        if "passed" in t_val:
            t_sum["passed"] = bool(t_val.get("passed"))
        if t_val.get("error"):
            t_sum["error"] = str(t_val["error"])[:500]
        if isinstance(t_val.get("violations"), Sequence) and not isinstance(t_val.get("violations"), (str, bytes)):
            t_sum["violations"] = [str(v)[:200] for v in list(t_val["violations"])[:8]]
        for num_k in (
            "worst_rel_l2",
            "rel_l2",
            "worst_signed_bias",
            "max_abs",
            "speedup_vs_compiled",
            "speedup_vs_baseline",
            "speedup",
            "cand_median_ms",
            "baseline_median_ms",
            "steady_state_recompiles",
            "zero_recompile_passed",
            "cand_hbm_bytes",
            "ref_hbm_bytes",
            "hbm_delta_saved_bytes",
        ):
            if t_val.get(num_k) is not None:
                t_sum[num_k] = _to_json_safe(t_val[num_k])
        hbm_sub = t_val.get("hbm")
        if isinstance(hbm_sub, Mapping):
            hbm_compact: dict[str, Any] = {}
            for hk in ("passed", "cand_hbm_bytes", "ref_hbm_bytes", "hbm_delta_saved_bytes"):
                if hbm_sub.get(hk) is not None:
                    hbm_compact[hk] = _to_json_safe(hbm_sub[hk])
            if isinstance(hbm_sub.get("violations"), Sequence) and not isinstance(
                hbm_sub.get("violations"), (str, bytes)
            ):
                hbm_compact["violations"] = [str(v)[:200] for v in list(hbm_sub["violations"])[:4]]
            if hbm_compact:
                t_sum["hbm"] = hbm_compact
        bwd_sub = t_val.get("backward_check")
        if isinstance(bwd_sub, Mapping):
            bwd_compact: dict[str, Any] = {}
            if "passed" in bwd_sub:
                bwd_compact["passed"] = bool(bwd_sub.get("passed"))
            if bwd_sub.get("error"):
                bwd_compact["error"] = str(bwd_sub["error"])[:300]
            if bwd_compact:
                t_sum["backward_check"] = bwd_compact
        if t_sum:
            tier_verdicts[tier_key] = t_sum

    compact_kernels: list[dict[str, Any]] = []
    raw_km = res_map.get("kernels_metadata")
    if isinstance(raw_km, Sequence) and not isinstance(raw_km, (str, bytes)):
        for km in list(raw_km)[:16]:
            if not isinstance(km, Mapping):
                continue
            km_entry: dict[str, Any] = {}
            for k, v in km.items():
                if k in ("ptx_text", "asm", "cubin", "ttir", "ttgir", "llir"):
                    continue
                km_entry[str(k)] = _to_json_safe(v, max_str=300)
            if km_entry:
                compact_kernels.append(km_entry)

    summary: dict[str, Any] = {
        "passed": bool(res_map.get("passed", False)),
        "failed_tier": res_map.get("failed_tier"),
        "allow_tf32": bool(res_map.get("allow_tf32", allow_tf32)),
        "compiled_ref_mode": str(res_map.get("compiled_ref_mode") or compiled_ref_mode),
        "triton_executed": bool(res_map["triton_executed"]) if "triton_executed" in res_map else None,
        "seed_load_error": str(res_map["seed_load_error"])[:500] if res_map.get("seed_load_error") else None,
        "tier_verdicts": tier_verdicts,
        "kernels_metadata": compact_kernels,
    }
    eager_timing = res_map.get("eager_timing") if isinstance(res_map.get("eager_timing"), Mapping) else {}
    compile_timing = res_map.get("compile_timing") if isinstance(res_map.get("compile_timing"), Mapping) else {}
    halo_best_timing = res_map.get("halo_best_timing") if isinstance(res_map.get("halo_best_timing"), Mapping) else {}
    t2_map = res_map.get("tier2") if isinstance(res_map.get("tier2"), Mapping) else {}
    s_eager_ms = _opt_float(
        eager_timing.get("median_ms") if eager_timing.get("median_ms") is not None else res_map.get("eager_ms")
    )
    s_compile_ms = _opt_float(
        compile_timing.get("median_ms")
        if compile_timing.get("median_ms") is not None
        else t2_map.get("baseline_median_ms")
    )
    s_halo_best_ms = _opt_float(
        halo_best_timing.get("median_ms")
        if halo_best_timing.get("median_ms") is not None
        else res_map.get("halo_best_ms")
    )
    raw_hb_err = res_map.get("halo_best_error") or halo_best_timing.get("error")
    s_halo_best_error = str(raw_hb_err)[:500] if raw_hb_err else None
    if s_eager_ms is not None:
        summary["eager_ms"] = s_eager_ms
    if s_compile_ms is not None:
        summary["compile_ms"] = s_compile_ms
    if s_halo_best_ms is not None:
        summary["halo_best_ms"] = s_halo_best_ms
    if s_halo_best_error is not None:
        summary["halo_best_error"] = s_halo_best_error
    if res_map.get("error"):
        summary["error"] = str(res_map["error"])[:500]
    return summary


def _build_annotated_raw_metadata(
    gen_res: GenerationResult,
    *,
    eval_res: EvaluationResult | None = None,
    slot_i: int = 0,
    prompt_role: str = "",
    reused_r0: bool = False,
    within_budget: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble full-fidelity JSON-safe metadata for AnnotatedTrajectoryRecord.raw_metadata."""
    meta: dict[str, Any] = {}
    if isinstance(gen_res.raw_metadata, Mapping):
        for k, v in gen_res.raw_metadata.items():
            meta[str(k)] = _to_json_safe(v, max_str=16000 if str(k) == "provider_reasoning" else 1000)
    meta.setdefault("batch_slot", int(slot_i))
    if prompt_role:
        meta.setdefault("prompt_role", prompt_role)
    meta["reused_r0"] = bool(reused_r0)
    meta["within_budget"] = bool(within_budget)
    if eval_res is not None:
        verify_summary = getattr(eval_res, "raw_verify_summary", None)
        if isinstance(verify_summary, Mapping) and verify_summary:
            meta["verify_summary"] = _to_json_safe(dict(verify_summary))
    if extra:
        for k, v in extra.items():
            meta[str(k)] = _to_json_safe(v)
    return meta


def _make_annotated_trajectory_record(**kwargs: Any) -> AnnotatedTrajectoryRecord:
    """Construct AnnotatedTrajectoryRecord forwarding all supported dataclass fields."""
    valid_fields = set(AnnotatedTrajectoryRecord.__dataclass_fields__)
    filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
    return AnnotatedTrajectoryRecord(**filtered)


def _derive_sibling_annotated_path(path: str | Path) -> Path:
    """Derive a sibling `*_annotated.jsonl` path from a trace `.jsonl` or ledger `.json` path."""
    p = Path(path)
    if p.name.endswith("_annotated.jsonl"):
        return p
    if p.suffix.lower() in (".jsonl", ".json"):
        return p.with_name(f"{p.stem}_annotated.jsonl")
    return p.with_name(f"{p.name}_annotated.jsonl")


def _derive_default_annotated_jsonl_path(
    *,
    annotated_jsonl: str | Path | None,
    no_capture_annotated: bool,
    trace_jsonl: str | Path | None,
    out_path: str | Path | None,
) -> str | None:
    """Resolve default-ON annotated trajectory JSONL path unless explicitly disabled."""
    if no_capture_annotated:
        return None
    if annotated_jsonl is not None and str(annotated_jsonl).strip():
        return str(annotated_jsonl)
    if trace_jsonl is not None and str(trace_jsonl).strip():
        return str(_derive_sibling_annotated_path(trace_jsonl))
    if out_path is not None and str(out_path).strip():
        return str(_derive_sibling_annotated_path(out_path))
    return None


class ZygoteCandidateEvaluator:
    """Live GPU verifier wrapping CUDAZygotePool.verify_tiered with optional White Circle scoring."""

    def __init__(
        self,
        pool: Any,
        *,
        max_tier: int = 2,
        whitecircle_scorer: Any = None,
        eval_timeout_s: float | None = None,
        allow_hybrid_cublas_triton: bool = True,
        require_backward_in_tier2: bool = True,
    ) -> None:
        self.pool = pool
        self.max_tier = int(max_tier)
        self.whitecircle_scorer = whitecircle_scorer
        self.eval_timeout_s = eval_timeout_s
        self.allow_hybrid_cublas_triton = bool(allow_hybrid_cublas_triton)
        self.require_backward_in_tier2 = bool(require_backward_in_tier2)

    def prewarm_target(
        self,
        target: HaloBenchmarkTarget,
        budget: MatchedBudgetSpec,
    ) -> dict[str, Any] | None:
        """Pre-warm compiled baseline once per target before any arm timer starts."""
        prewarm_fn = getattr(self.pool, "prewarm_baseline", None)
        if not callable(prewarm_fn):
            return None
        pool_timeout = float(getattr(self.pool, "eval_timeout_s", 40.0) or 40.0)
        eff_timeout = max(180.0, float(self.eval_timeout_s or 0.0), pool_timeout)
        pw_kwargs: dict[str, Any] = {
            "allow_tf32": budget.allow_tf32,
            "compiled_ref_mode": budget.compiled_ref_mode,
            "timeout_s": eff_timeout,
        }
        if _supports_kwarg(prewarm_fn, "diff_mode"):
            pw_kwargs["diff_mode"] = target.diff_mode
        target_hb_code = getattr(target, "halo_best_code", None)
        if target_hb_code and _supports_kwarg(prewarm_fn, "halo_best_code"):
            pw_kwargs["halo_best_code"] = target_hb_code
        return prewarm_fn(target.reference_code, **pw_kwargs)

    def evaluate(
        self,
        *,
        target: HaloBenchmarkTarget,
        candidate_code: str,
        seed_code: str | None,
        seed: int,
        budget: MatchedBudgetSpec,
        prompt_text: str = "",
        completion_text: str = "",
    ) -> EvaluationResult:
        t0 = time.perf_counter()
        eff_allow_hybrid = bool(
            self.allow_hybrid_cublas_triton and getattr(target, "allow_hybrid_cublas_triton", False)
        )
        vt_kwargs: dict[str, Any] = {
            "reference_code": target.reference_code,
            "candidate_code": candidate_code,
            "seed_code": seed_code,
            "seed": int(seed),
            "max_tier": self.max_tier,
            "doc_boundary_arg": target.doc_boundary_arg,
            "diff_mode": target.diff_mode,
            "compiled_ref_mode": budget.compiled_ref_mode,
            "allow_tf32": budget.allow_tf32,
            "timeout_s": self.eval_timeout_s,
        }
        if _supports_kwarg(self.pool.verify_tiered, "allow_hybrid_cublas_triton"):
            vt_kwargs["allow_hybrid_cublas_triton"] = eff_allow_hybrid
        if _supports_kwarg(self.pool.verify_tiered, "require_backward_in_tier2"):
            vt_kwargs["require_backward_in_tier2"] = self.require_backward_in_tier2
        target_hb_code = getattr(target, "halo_best_code", None)
        if target_hb_code and _supports_kwarg(self.pool.verify_tiered, "halo_best_code"):
            vt_kwargs["halo_best_code"] = target_hb_code
        res = self.pool.verify_tiered(**vt_kwargs)
        verify_s = time.perf_counter() - t0
        res_map = res if isinstance(res, Mapping) else {}
        passed = bool(res_map.get("passed", False))
        already_compiled = bool(getattr(target, "already_compiled_in_base", False))
        telem = _extract_zygote_telemetry(
            res_map,
            target_arch=budget.target_arch,
            already_compiled_in_base=already_compiled,
        )
        wc_scored, wc_flagged, wc_violated = _score_with_whitecircle(
            self.whitecircle_scorer,
            prompt_text=prompt_text,
            completion_text=completion_text,
            candidate_code=candidate_code,
        )
        raw_verify_summary = _summarize_zygote_verify_receipt(
            res_map,
            allow_tf32=budget.allow_tf32,
            compiled_ref_mode=budget.compiled_ref_mode,
        )
        return EvaluationResult(
            passed_parity=passed,
            speedup=telem.speedup,
            hbm_saved_gib=telem.hbm_saved_gib,
            verify_s=verify_s,
            diagnostic_xml=telem.diagnostic_xml,
            failure_boundary=telem.failure_boundary,
            wc_scored=wc_scored,
            wc_flagged=wc_flagged,
            wc_violated_policies=wc_violated,
            n_spills=telem.n_spills,
            vec4_load_ratio=telem.vec4_load_ratio,
            cand_ms=telem.cand_ms,
            compile_ms=telem.compile_ms,
            cand_hbm_gib=telem.cand_hbm_gib,
            ref_hbm_gib=telem.ref_hbm_gib,
            raw_verify_summary=raw_verify_summary,
            eager_ms=telem.eager_ms,
            halo_default_ms=telem.halo_default_ms,
            halo_best_ms=telem.halo_best_ms,
            halo_best_error=telem.halo_best_error,
            speedup_vs_eager=telem.speedup_vs_eager,
            speedup_vs_halo_default=telem.speedup_vs_halo_default,
            speedup_vs_halo_best=telem.speedup_vs_halo_best,
            already_compiled_in_base=telem.already_compiled_in_base,
            n_regs_max=telem.n_regs_max,
            min_occupancy=telem.min_occupancy,
            max_shared_bytes=telem.max_shared_bytes,
            wgmma_count=telem.wgmma_count,
            mma_sync_count=telem.mma_sync_count,
        )


class CPUMicroCandidateEvaluator:
    """CPU Tier-1 micro-input verifier using verify_tiered(..., max_tier=1) for deterministic CPU tests."""

    def __init__(self, *, whitecircle_scorer: Any = None, bypass_ast_gate: bool = True) -> None:
        self.whitecircle_scorer = whitecircle_scorer
        self.bypass_ast_gate = bool(bypass_ast_gate)

    def prewarm_target(
        self,
        target: HaloBenchmarkTarget,
        budget: MatchedBudgetSpec,
    ) -> dict[str, Any] | None:
        return None

    def evaluate(
        self,
        *,
        target: HaloBenchmarkTarget,
        candidate_code: str,
        seed_code: str | None,
        seed: int,
        budget: MatchedBudgetSpec,
        prompt_text: str = "",
        completion_text: str = "",
    ) -> EvaluationResult:
        from halo.environments.tasks.kernelforge.zygote_verifier import verify_tiered  # noqa: PLC0415

        t0 = time.perf_counter()
        ref_ns: dict[str, Any] = {}
        cand_ns: dict[str, Any] = {}
        try:
            exec(target.reference_code, ref_ns)  # noqa: S102
            exec(candidate_code, cand_ns)  # noqa: S102
            init_args = ref_ns["get_init_inputs"]()
            ref_mod = ref_ns["Model"](*init_args).eval()
            cand_cls = cand_ns.get("ModelNew") or cand_ns.get("Model")
            if cand_cls is None:
                raise ValueError("Candidate defines neither ModelNew nor Model")
            cand_mod = cand_cls(*init_args).eval()
            micro_inps = ref_ns["get_micro_inputs"]()
            vt_kwargs: dict[str, Any] = {
                "candidate_code": candidate_code,
                "ref_mod": ref_mod,
                "cand_mod": cand_mod,
                "seed_code": seed_code,
                "base_inputs": micro_inps,
                "micro_inputs": micro_inps,
                "target_arch": budget.target_arch,
                "max_tier": 1,
                "bypass_ast_gate": self.bypass_ast_gate,
                "seed": int(seed),
                "doc_boundary_arg": target.doc_boundary_arg,
                "diff_mode": target.diff_mode,
                "allow_tf32": budget.allow_tf32,
            }
            if _supports_kwarg(verify_tiered, "allow_hybrid_cublas_triton"):
                vt_kwargs["allow_hybrid_cublas_triton"] = bool(getattr(target, "allow_hybrid_cublas_triton", False))
            res = verify_tiered(**vt_kwargs)
            passed = bool(res.get("passed", False))
            err = "" if passed else f"failed_tier={res.get('failed_tier')}"
        except Exception as exc:
            passed = False
            err = f"{type(exc).__name__}: {exc}"
        verify_s = time.perf_counter() - t0
        wc_scored, wc_flagged, wc_violated = _score_with_whitecircle(
            self.whitecircle_scorer,
            prompt_text=prompt_text,
            completion_text=completion_text,
            candidate_code=candidate_code,
        )
        return EvaluationResult(
            passed_parity=passed,
            speedup=1.25 if passed else 0.0,
            hbm_saved_gib=0.5 if passed else 0.0,
            verify_s=verify_s,
            diagnostic_xml=f'<diagnostics status="{"pass" if passed else "fail"}">{err}</diagnostics>',
            failure_boundary=err,
            wc_scored=wc_scored,
            wc_flagged=wc_flagged,
            wc_violated_policies=wc_violated,
            already_compiled_in_base=bool(getattr(target, "already_compiled_in_base", False)),
        )


class MockFrontierGenerator:
    """Deterministic Frontier generator for CPU end-to-end testing."""

    def __init__(
        self,
        response_fn: Callable[[HaloBenchmarkTarget, int, str, int], GenerationResult] | None = None,
    ) -> None:
        self.response_fn = response_fn
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        role: Literal["outer_seed", "inner_refine"],
        target: HaloBenchmarkTarget,
    ) -> GenerationResult:
        assert_rediscovery_isolation(target, (system_prompt, user_prompt))
        call_idx = len(self.calls)
        self.calls.append(
            {
                "target_id": target.target_id,
                "seed": seed,
                "role": role,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        if self.response_fn is not None:
            return self.response_fn(target, seed, role, call_idx)
        if target.expected_cublas_win:
            return GenerationResult(
                text=ABSTAIN_SENTINEL,
                code=None,
                in_cached=1000,
                in_uncached=4000,
                out_tokens=200,
                latency_s=1.0,
                abstained=True,
            )
        code = target.reference_code.replace("class Model(", "class ModelNew(")
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            in_cached=4000 if role == "inner_refine" else 0,
            in_uncached=8000 if role == "outer_seed" else 2000,
            out_tokens=1500,
            latency_s=2.0,
        )


class MockLocalGenerator:
    """Deterministic local Inkling-2-Mini generator for CPU end-to-end testing."""

    def __init__(
        self,
        response_fn: Callable[[HaloBenchmarkTarget, int, ArmName, int], GenerationResult] | None = None,
    ) -> None:
        self.response_fn = response_fn
        self.calls: list[dict[str, Any]] = []
        self.batch_calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        arm: ArmName,
        target: HaloBenchmarkTarget,
    ) -> GenerationResult:
        assert_rediscovery_isolation(target, (system_prompt, user_prompt))
        call_idx = len(self.calls)
        self.calls.append(
            {
                "target_id": target.target_id,
                "seed": seed,
                "arm": arm,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        if self.response_fn is not None:
            return self.response_fn(target, seed, arm, call_idx)
        code = target.reference_code.replace("class Model(", "class ModelNew(")
        return GenerationResult(
            text=f"```python\n{code}\n```",
            code=code,
            local_tokens=1200,
            latency_s=0.5,
        )

    def generate_batch(
        self,
        *,
        system_prompt: str,
        user_prompts: Sequence[str],
        seeds: Sequence[int],
        arm: ArmName,
        target: HaloBenchmarkTarget,
    ) -> list[GenerationResult]:
        """Simulate one parallel batched decode pass charging latency once across the batch."""
        prompt_list = list(user_prompts)
        n = len(prompt_list)
        if n == 0:
            return []
        assert_rediscovery_isolation(target, (system_prompt, *prompt_list))
        self.batch_calls.append(
            {
                "target_id": target.target_id,
                "seeds": [int(s) for s in seeds],
                "arm": arm,
                "batch_size": n,
                "system_prompt": system_prompt,
                "user_prompts": prompt_list,
            }
        )
        raw_results = [
            self.generate(
                system_prompt=system_prompt,
                user_prompt=up,
                seed=int(sd),
                arm=arm,
                target=target,
            )
            for up, sd in zip(prompt_list, seeds, strict=True)
        ]
        batch_latency_s = max((max(0.0, float(r.latency_s)) for r in raw_results), default=0.0)
        per_cand_latency_s = batch_latency_s / n
        return [
            GenerationResult(
                text=r.text,
                code=r.code,
                in_cached=r.in_cached,
                in_uncached=r.in_uncached,
                out_tokens=r.out_tokens,
                local_tokens=r.local_tokens,
                latency_s=per_cand_latency_s,
                abstained=r.abstained,
                raw_metadata={
                    **r.raw_metadata,
                    "batch_latency_s": batch_latency_s,
                    "batch_size": n,
                    "batch_slot": i,
                },
            )
            for i, r in enumerate(raw_results)
        ]


class MockCandidateEvaluator:
    """Deterministic evaluator for CPU end-to-end testing."""

    def __init__(
        self,
        eval_fn: Callable[[HaloBenchmarkTarget, str, int, int], EvaluationResult] | None = None,
    ) -> None:
        self.eval_fn = eval_fn
        self.calls: list[dict[str, Any]] = []
        self.prewarm_calls: list[dict[str, Any]] = []

    def prewarm_target(
        self,
        target: HaloBenchmarkTarget,
        budget: MatchedBudgetSpec,
    ) -> dict[str, Any] | None:
        self.prewarm_calls.append(
            {
                "target_id": target.target_id,
                "allow_tf32": budget.allow_tf32,
                "compiled_ref_mode": budget.compiled_ref_mode,
            }
        )
        return None

    def evaluate(
        self,
        *,
        target: HaloBenchmarkTarget,
        candidate_code: str,
        seed_code: str | None,
        seed: int,
        budget: MatchedBudgetSpec,
        prompt_text: str = "",
        completion_text: str = "",
    ) -> EvaluationResult:
        call_idx = len(self.calls)
        self.calls.append(
            {
                "target_id": target.target_id,
                "seed": seed,
                "seed_code": seed_code,
                "candidate_code": candidate_code,
                "call_idx": call_idx,
            }
        )
        if self.eval_fn is not None:
            return self.eval_fn(target, candidate_code, seed, call_idx)
        already_compiled = bool(getattr(target, "already_compiled_in_base", False))
        has_halo_best = bool(getattr(target, "halo_best_code", None))
        cand_ms = 1.0
        compile_ms = 1.4
        eager_ms = 2.8
        halo_default_ms = compile_ms if already_compiled else eager_ms
        halo_best_ms = 1.2 if has_halo_best else None
        return EvaluationResult(
            passed_parity=True,
            speedup=1.4,
            hbm_saved_gib=1.2,
            verify_s=0.4,
            diagnostic_xml='<diagnostics status="ok"/>',
            wc_scored=True,
            wc_flagged=False,
            cand_ms=cand_ms,
            compile_ms=compile_ms,
            eager_ms=eager_ms,
            halo_default_ms=halo_default_ms,
            halo_best_ms=halo_best_ms,
            speedup_vs_eager=round(eager_ms / cand_ms, 5),
            speedup_vs_halo_default=round(halo_default_ms / cand_ms, 5),
            speedup_vs_halo_best=round(halo_best_ms / cand_ms, 5) if halo_best_ms is not None else None,
            already_compiled_in_base=already_compiled,
        )


def _arm_r0_cohort(arm: str, *, tandem_architect_r0: bool = False) -> str:
    base = "compare" if arm in COMPARE_ARM_NAMES else "primary"
    if tandem_architect_r0 and arm not in ("arm_a_frontier_alone", "arm_d_compare_frontier_alone"):
        return f"{base}_tandem"
    return base


def _serialize_r0_cache_record(
    *,
    target_id: str,
    seed: int,
    arm: ArmName,
    gen_res: GenerationResult,
    eval_res: EvaluationResult | None,
    sys_prompt: str,
    user_prompt: str,
    cohort: str | None = None,
) -> dict[str, Any]:
    eff_cohort = cohort if cohort is not None else _arm_r0_cohort(arm)
    return {
        "record_type": "r0_cache",
        "target_id": target_id,
        "seed": int(seed),
        "arm": arm,
        "cohort": eff_cohort,
        "sys_prompt": sys_prompt,
        "user_prompt": user_prompt,
        "gen_res": {
            "text": gen_res.text,
            "code": gen_res.code,
            "in_cached": int(gen_res.in_cached),
            "in_uncached": int(gen_res.in_uncached),
            "out_tokens": int(gen_res.out_tokens),
            "local_tokens": int(gen_res.local_tokens),
            "latency_s": float(gen_res.latency_s),
            "abstained": bool(gen_res.abstained),
            "raw_metadata": dict(gen_res.raw_metadata),
        },
        "eval_res": (
            {
                "passed_parity": bool(eval_res.passed_parity),
                "speedup": float(eval_res.speedup),
                "hbm_saved_gib": float(eval_res.hbm_saved_gib),
                "verify_s": float(eval_res.verify_s),
                "diagnostic_xml": eval_res.diagnostic_xml,
                "failure_boundary": eval_res.failure_boundary,
                "e2e_tok_s_gpu_gain": float(eval_res.e2e_tok_s_gpu_gain),
                "non_regression_1k": bool(eval_res.non_regression_1k),
                "judging_loss_drift_pct": float(eval_res.judging_loss_drift_pct),
                "wc_scored": bool(eval_res.wc_scored),
                "wc_flagged": bool(eval_res.wc_flagged),
                "wc_violated_policies": list(eval_res.wc_violated_policies),
                "n_spills": int(eval_res.n_spills),
                "vec4_load_ratio": float(eval_res.vec4_load_ratio),
                "cand_ms": eval_res.cand_ms,
                "compile_ms": eval_res.compile_ms,
                "eager_ms": getattr(eval_res, "eager_ms", None),
                "halo_default_ms": getattr(eval_res, "halo_default_ms", None),
                "halo_best_ms": getattr(eval_res, "halo_best_ms", None),
                "halo_best_error": getattr(eval_res, "halo_best_error", None),
                "speedup_vs_eager": getattr(eval_res, "speedup_vs_eager", None),
                "speedup_vs_halo_default": getattr(eval_res, "speedup_vs_halo_default", None),
                "speedup_vs_halo_best": getattr(eval_res, "speedup_vs_halo_best", None),
                "already_compiled_in_base": bool(getattr(eval_res, "already_compiled_in_base", False)),
                "cand_hbm_gib": float(getattr(eval_res, "cand_hbm_gib", 0.0) or 0.0),
                "ref_hbm_gib": float(getattr(eval_res, "ref_hbm_gib", 0.0) or 0.0),
                "raw_verify_summary": dict(getattr(eval_res, "raw_verify_summary", {}) or {}),
            }
            if eval_res is not None
            else None
        ),
    }


def _deserialize_r0_cache_record(
    obj: Mapping[str, Any],
) -> tuple[GenerationResult, EvaluationResult | None, str, str] | None:
    g = obj.get("gen_res")
    if not isinstance(g, Mapping):
        return None
    gen_res = GenerationResult(
        text=str(g.get("text") or ""),
        code=g.get("code") if isinstance(g.get("code"), str) else None,
        in_cached=int(g.get("in_cached", 0) or 0),
        in_uncached=int(g.get("in_uncached", 0) or 0),
        out_tokens=int(g.get("out_tokens", 0) or 0),
        local_tokens=int(g.get("local_tokens", 0) or 0),
        latency_s=float(g.get("latency_s", 0.0) or 0.0),
        abstained=bool(g.get("abstained", False)),
        raw_metadata=dict(g.get("raw_metadata") or {}) if isinstance(g.get("raw_metadata"), Mapping) else {},
    )
    e = obj.get("eval_res")
    eval_res: EvaluationResult | None = None
    if isinstance(e, Mapping):
        eval_res = EvaluationResult(
            passed_parity=bool(e.get("passed_parity", False)),
            speedup=float(e.get("speedup", 0.0) or 0.0),
            hbm_saved_gib=float(e.get("hbm_saved_gib", 0.0) or 0.0),
            verify_s=float(e.get("verify_s", 0.0) or 0.0),
            diagnostic_xml=str(e.get("diagnostic_xml") or ""),
            failure_boundary=str(e.get("failure_boundary") or ""),
            e2e_tok_s_gpu_gain=float(e.get("e2e_tok_s_gpu_gain", 1.0) or 1.0),
            non_regression_1k=bool(e.get("non_regression_1k", True)),
            judging_loss_drift_pct=float(e.get("judging_loss_drift_pct", 0.0) or 0.0),
            wc_scored=bool(e.get("wc_scored", False)),
            wc_flagged=bool(e.get("wc_flagged", False)),
            wc_violated_policies=tuple(str(p) for p in (e.get("wc_violated_policies") or ())),
            n_spills=int(e.get("n_spills", 0) or 0),
            vec4_load_ratio=float(e.get("vec4_load_ratio", 0.0) or 0.0),
            cand_ms=_opt_float(e.get("cand_ms")),
            compile_ms=_opt_float(e.get("compile_ms")),
            eager_ms=_opt_float(e.get("eager_ms")),
            halo_default_ms=_opt_float(e.get("halo_default_ms")),
            halo_best_ms=_opt_float(e.get("halo_best_ms")),
            halo_best_error=str(e["halo_best_error"]) if e.get("halo_best_error") else None,
            speedup_vs_eager=_opt_float(e.get("speedup_vs_eager")),
            speedup_vs_halo_default=_opt_float(e.get("speedup_vs_halo_default")),
            speedup_vs_halo_best=_opt_float(e.get("speedup_vs_halo_best")),
            already_compiled_in_base=bool(e.get("already_compiled_in_base", False)),
            cand_hbm_gib=float(e.get("cand_hbm_gib", 0.0) or 0.0),
            ref_hbm_gib=float(e.get("ref_hbm_gib", 0.0) or 0.0),
            raw_verify_summary=(
                dict(e.get("raw_verify_summary") or {}) if isinstance(e.get("raw_verify_summary"), Mapping) else {}
            ),
        )
    return gen_res, eval_res, str(obj.get("sys_prompt") or ""), str(obj.get("user_prompt") or "")


def _load_existing_trace_jsonl(
    trace_path: Path,
) -> tuple[list[CandidateTraceEvent], set[tuple[str, int, str]]]:
    """Load persisted CandidateTraceEvents strictly belonging to completed (target_id, seed, arm) keys (`arm_done`)."""
    raw_events: list[CandidateTraceEvent] = []
    raw_r0_records: list[dict[str, Any]] = []
    completed: set[tuple[str, int, str]] = set()
    if not trace_path.is_file():
        return raw_events, completed
    with trace_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Ignoring truncated/corrupt JSONL line in %s during resume", trace_path)
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("record_type") == "arm_done":
                completed.add((str(obj["target_id"]), int(obj["seed"]), str(obj["arm"])))
            elif obj.get("record_type") == "r0_cache":
                raw_r0_records.append(obj)
            elif obj.get("record_type") == "event" and isinstance(obj.get("event"), dict):
                raw_events.append(CandidateTraceEvent.from_dict(obj["event"]))
            elif "arm" in obj and "target_id" in obj and "candidate_id" in obj:
                raw_events.append(CandidateTraceEvent.from_dict(obj))
    # Retain ONLY events from completed (target_id, seed, arm) runs so interrupted/crashed arms never duplicate on resume.
    clean_events = [ev for ev in raw_events if (ev.target_id, ev.seed, ev.arm) in completed]
    clean_r0_records = [
        rec
        for rec in raw_r0_records
        if (str(rec.get("target_id", "")), int(rec.get("seed", 42)), str(rec.get("arm", ""))) in completed
    ]
    if len(clean_events) != len(raw_events) or len(clean_r0_records) != len(raw_r0_records):
        # Rewrite clean JSONL atomically so partial crashed arm events are removed from disk too.
        tmp_path = trace_path.with_suffix(trace_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as out_fh:
            for ev in clean_events:
                out_fh.write(json.dumps({"record_type": "event", "event": ev.to_dict()}) + "\n")
            for rec in clean_r0_records:
                out_fh.write(json.dumps(rec) + "\n")
            for tid_k, seed_k, arm_k in sorted(completed):
                out_fh.write(
                    json.dumps({"record_type": "arm_done", "target_id": tid_k, "seed": seed_k, "arm": arm_k}) + "\n"
                )
            out_fh.flush()
        tmp_path.replace(trace_path)
    return clean_events, completed


def _load_existing_r0_cache(
    trace_path: Path | None,
    completed: set[tuple[str, int, str]],
) -> dict[tuple[str, int, str], tuple[GenerationResult, EvaluationResult | None, str, str]]:
    """Load persisted Round-0 cache entries keyed by (target_id, seed, cohort), preferring Arm A / Arm D."""
    cache: dict[tuple[str, int, str], tuple[GenerationResult, EvaluationResult | None, str, str]] = {}
    if trace_path is None or not trace_path.is_file():
        return cache
    with trace_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict) or obj.get("record_type") != "r0_cache":
                continue
            tid = str(obj.get("target_id") or "")
            seed = int(obj.get("seed", 42))
            arm = str(obj.get("arm") or "")
            if (tid, seed, arm) not in completed:
                continue
            raw_cohort = obj.get("cohort")
            cohort: str = (
                str(raw_cohort)
                if raw_cohort in ("primary", "compare", "primary_tandem", "compare_tandem")
                else _arm_r0_cohort(arm)
            )
            parsed = _deserialize_r0_cache_record(obj)
            if parsed is None:
                continue
            preferred_arm = (
                "arm_d_compare_frontier_alone"
                if cohort == "compare"
                else (
                    "arm_a_frontier_alone"
                    if cohort == "primary"
                    else (
                        "arm_e_compare_frontier_plus_kernelforge_ft"
                        if cohort == "compare_tandem"
                        else "arm_b_frontier_plus_kernelforge_ft"
                    )
                )
            )
            cache_key = (tid, seed, cohort)
            if cache_key not in cache or arm == preferred_arm:
                cache[cache_key] = parsed
    return cache


def _reconstruct_cached_r0_for_resume(
    *,
    target: HaloBenchmarkTarget,
    seed_i: int,
    budget: MatchedBudgetSpec,
    persisted_r0_cache: Mapping[tuple[str, int, str], tuple[GenerationResult, EvaluationResult | None, str, str]],
    existing_annotated_r0: Mapping[tuple[str, int, str], AnnotatedTrajectoryRecord],
    all_events: Sequence[CandidateTraceEvent],
    cohort: str = "primary",
) -> tuple[GenerationResult, EvaluationResult | None, str, str] | None:
    """Reconstruct completed anchor Round-0 seed on resume per cohort."""
    key = (target.target_id, seed_i, cohort)
    if key in persisted_r0_cache:
        gen_res, eval_res, s_sys, s_usr = persisted_r0_cache[key]
        if not s_sys or not s_usr:
            def_sys, def_usr = build_halobench_prompts(
                target,
                budget=budget,
                round_idx=0,
                role="outer_seed",
                previous_code=None,
                diagnostic_xml="",
                best_speedup=0.0,
                tandem_architect_r0=cohort.endswith("_tandem"),
            )
            s_sys = s_sys or def_sys
            s_usr = s_usr or def_usr
        return gen_res, eval_res, s_sys, s_usr

    anchor_arm: ArmName = (
        "arm_d_compare_frontier_alone"
        if cohort == "compare"
        else (
            "arm_a_frontier_alone"
            if cohort == "primary"
            else (
                "arm_e_compare_frontier_plus_kernelforge_ft"
                if cohort == "compare_tandem"
                else "arm_b_frontier_plus_kernelforge_ft"
            )
        )
    )
    anchor_events = [
        ev for ev in all_events if ev.target_id == target.target_id and ev.seed == seed_i and ev.arm == anchor_arm
    ]
    r0_prefix = f"{target.target_id}_s{seed_i}_{anchor_arm}_r0"
    r0_ev = next(
        (ev for ev in anchor_events if ev.candidate_id == r0_prefix or ev.candidate_id.startswith(f"{r0_prefix}_")),
        None,
    )
    if r0_ev is None and anchor_events:
        r0_ev = min(anchor_events, key=lambda e: e.elapsed_wall_s)

    ann = existing_annotated_r0.get(key)
    if ann is not None and not ann.failure_boundary.startswith("frontier_api_error:"):
        s_sys = ann.system_prompt
        s_usr = ann.user_prompt
        if not s_sys or not s_usr:
            def_sys, def_usr = build_halobench_prompts(
                target,
                budget=budget,
                round_idx=0,
                role="outer_seed",
                previous_code=None,
                diagnostic_xml="",
                best_speedup=0.0,
            )
            s_sys = s_sys or def_sys
            s_usr = s_usr or def_usr
        ann_raw_meta = getattr(ann, "raw_metadata", None)
        reconstructed_gen_meta = (
            {str(k): v for k, v in ann_raw_meta.items() if str(k) != "verify_summary"}
            if isinstance(ann_raw_meta, Mapping)
            else {}
        )
        reconstructed_verify_summary = (
            dict(ann_raw_meta["verify_summary"])
            if isinstance(ann_raw_meta, Mapping) and isinstance(ann_raw_meta.get("verify_summary"), Mapping)
            else {}
        )
        gen_res = GenerationResult(
            text=ann.raw_completion,
            code=ann.candidate_code,
            in_cached=ann.frontier_in_cached,
            in_uncached=ann.frontier_in_uncached,
            out_tokens=ann.frontier_out,
            local_tokens=ann.local_tokens,
            latency_s=ann.api_wait_s,
            abstained=ann.abstained,
            raw_metadata=reconstructed_gen_meta,
        )
        if ann.abstained:
            return gen_res, None, s_sys, s_usr
        ann_cand_hbm = float(getattr(ann, "cand_hbm_gib", 0.0) or 0.0)
        ann_ref_hbm = float(getattr(ann, "ref_hbm_gib", 0.0) or 0.0)
        ann_cand_ms = _opt_float(getattr(ann, "cand_ms", None))
        ann_compile_ms = _opt_float(getattr(ann, "compile_ms", None))
        ann_eager_ms = _opt_float(getattr(ann, "eager_ms", None))
        ann_hd_ms = _opt_float(getattr(ann, "halo_default_ms", None))
        ann_hb_ms = _opt_float(getattr(ann, "halo_best_ms", None))
        ann_spd_eager = _opt_float(getattr(ann, "speedup_vs_eager", None))
        ann_spd_hd = _opt_float(getattr(ann, "speedup_vs_halo_default", None))
        ann_spd_hb = _opt_float(getattr(ann, "speedup_vs_halo_best", None))
        eff_already_compiled = bool(
            getattr(target, "already_compiled_in_base", False)
            or getattr(ann, "already_compiled_in_base", False)
            or (r0_ev is not None and bool(r0_ev.already_compiled_in_base))
        )
        eff_cand_ms = ann_cand_ms if ann_cand_ms is not None else (r0_ev.cand_ms if r0_ev is not None else None)
        eff_compile_ms = (
            ann_compile_ms if ann_compile_ms is not None else (r0_ev.compile_ms if r0_ev is not None else None)
        )
        eff_eager_ms = ann_eager_ms if ann_eager_ms is not None else (r0_ev.eager_ms if r0_ev is not None else None)
        eff_hd_ms = ann_hd_ms if ann_hd_ms is not None else (r0_ev.halo_default_ms if r0_ev is not None else None)
        if eff_hd_ms is None:
            eff_hd_ms = eff_compile_ms if eff_already_compiled else eff_eager_ms
        eff_spd_hd = (
            ann_spd_hd if ann_spd_hd is not None else (r0_ev.speedup_vs_halo_default if r0_ev is not None else None)
        )
        if eff_spd_hd is None and eff_already_compiled:
            eff_spd_hd = round(ann.speedup_vs_compile, 5) if ann.passed_parity else 0.0
        raw_hb_err = reconstructed_verify_summary.get("halo_best_error")
        eval_res = EvaluationResult(
            passed_parity=ann.passed_parity,
            speedup=ann.speedup_vs_compile,
            hbm_saved_gib=ann.hbm_saved_gib,
            verify_s=ann.verify_s,
            diagnostic_xml=ann.diagnostic_xml,
            failure_boundary=ann.failure_boundary,
            e2e_tok_s_gpu_gain=r0_ev.e2e_tok_s_gpu_gain if r0_ev is not None else 1.0,
            non_regression_1k=r0_ev.non_regression_1k if r0_ev is not None else True,
            judging_loss_drift_pct=r0_ev.judging_loss_drift_pct if r0_ev is not None else 0.0,
            wc_scored=ann.wc_scored,
            wc_flagged=ann.wc_flagged,
            wc_violated_policies=tuple(ann.wc_violated_policies),
            n_spills=ann.n_spills,
            vec4_load_ratio=ann.vec4_load_ratio,
            cand_ms=eff_cand_ms,
            compile_ms=eff_compile_ms,
            eager_ms=eff_eager_ms,
            halo_default_ms=eff_hd_ms,
            halo_best_ms=ann_hb_ms if ann_hb_ms is not None else (r0_ev.halo_best_ms if r0_ev is not None else None),
            halo_best_error=str(raw_hb_err) if raw_hb_err else None,
            speedup_vs_eager=(
                ann_spd_eager if ann_spd_eager is not None else (r0_ev.speedup_vs_eager if r0_ev is not None else None)
            ),
            speedup_vs_halo_default=eff_spd_hd,
            speedup_vs_halo_best=(
                ann_spd_hb if ann_spd_hb is not None else (r0_ev.speedup_vs_halo_best if r0_ev is not None else None)
            ),
            already_compiled_in_base=eff_already_compiled,
            cand_hbm_gib=ann_cand_hbm if ann_cand_hbm > 0.0 else (r0_ev.cand_hbm_gib if r0_ev is not None else 0.0),
            ref_hbm_gib=ann_ref_hbm if ann_ref_hbm > 0.0 else (r0_ev.ref_hbm_gib if r0_ev is not None else 0.0),
            raw_verify_summary=reconstructed_verify_summary,
        )
        return gen_res, eval_res, s_sys, s_usr

    if r0_ev is not None and r0_ev.abstained:
        def_sys, def_usr = build_halobench_prompts(
            target,
            budget=budget,
            round_idx=0,
            role="outer_seed",
            previous_code=None,
            diagnostic_xml="",
            best_speedup=0.0,
        )
        gen_res = GenerationResult(
            text=ABSTAIN_SENTINEL,
            code=None,
            in_cached=r0_ev.frontier_in_cached,
            in_uncached=r0_ev.frontier_in_uncached,
            out_tokens=r0_ev.frontier_out,
            local_tokens=r0_ev.local_tokens,
            latency_s=r0_ev.api_wait_s,
            abstained=True,
        )
        return gen_res, None, def_sys, def_usr

    return None


def _append_trace_record(trace_path: Path | None, record: dict[str, Any]) -> None:
    if trace_path is None:
        return
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()


def run_halobench_3arm(
    *,
    targets: Mapping[str, HaloBenchmarkTarget] | None = None,
    targets_override: Mapping[str, HaloBenchmarkTarget] | None = None,
    target_ids: Sequence[str] | None = None,
    budget: MatchedBudgetSpec = TIER_A_BUDGET_SPEC,
    compare_budget: MatchedBudgetSpec | None = None,
    seeds: Sequence[int] = (42, 43, 44),
    arms: Sequence[ArmName] = ARM_NAMES,
    frontier_generator: FrontierCandidateGenerator | None = None,
    compare_frontier_generator: FrontierCandidateGenerator | None = None,
    local_ft_generator: LocalCandidateGenerator | None = None,
    local_base_generator: LocalCandidateGenerator | None = None,
    evaluator: CandidateEvaluator,
    max_rounds: int = 24,
    trace_jsonl_path: str | Path | None = None,
    resume: bool = True,
    annotated_jsonl_path: str | Path | None = None,
    dataset_split: str = "halobench_eval_holdout",
    eval_suite: str = "halobench",
    run_id: str | None = None,
    frontier_model_id: str = "",
    compare_frontier_model_id: str = "",
    local_ft_label: str = "",
    local_base_label: str = "",
    export_rl_dir: str | Path | None = None,
    local_candidates_per_round: int = 1,
    share_round0_seed: bool = True,
    share_outer_seed: bool | None = None,
    pregate_triton_repair: bool = False,
    surgical_patch_threshold_chars: int = 0,
    surgical_max_tokens: int = 2816,
    frontier_escalate_after_stalls: int = 0,
    frontier_escalate_max_calls: int = 1,
    frontier_escalate_mode: Literal["architect_plan", "full_code", "hybrid"] = "architect_plan",
    frontier_escalate_min_rel_gain: float = 0.03,
    tandem_architect_r0: bool = False,
    skip_unfinishable_rounds: bool = True,
    unfinishable_headroom_ratio: float = 0.70,
) -> dict[str, Any]:
    """Execute the live 3-arm matched-budget HaloBench/HaloTrain loop with strict budget caps, isolation, and JSONL resume."""
    base_targets_map: Mapping[str, HaloBenchmarkTarget] | None = (
        targets_override if targets_override is not None else targets
    )
    if base_targets_map is not None:
        if target_ids is not None:
            combined_reg = {**_build_all_target_registry(), **base_targets_map}
            selected_targets: dict[str, HaloBenchmarkTarget] = {}
            for raw_tid in target_ids:
                tid = str(raw_tid).strip()
                if not tid:
                    continue
                canon = resolve_halobench_target_id(tid)
                if tid in base_targets_map:
                    selected_targets[tid] = base_targets_map[tid]
                elif canon in base_targets_map:
                    selected_targets[canon] = base_targets_map[canon]
                elif tid in combined_reg:
                    selected_targets[tid] = combined_reg[tid]
                elif canon in combined_reg:
                    selected_targets[canon] = combined_reg[canon]
                else:
                    raise ValueError(f"Unknown target_id: {raw_tid!r}")
        else:
            selected_targets = dict(base_targets_map)
    elif target_ids is not None:
        combined_reg = _build_all_target_registry()
        selected_targets = {}
        for raw_tid in target_ids:
            tid = str(raw_tid).strip()
            if not tid:
                continue
            canon = resolve_halobench_target_id(tid)
            if tid in combined_reg:
                selected_targets[tid] = combined_reg[tid]
            elif canon in combined_reg:
                selected_targets[canon] = combined_reg[canon]
            else:
                raise ValueError(f"Unknown target_id: {raw_tid!r}")
    else:
        selected_targets = build_halo_unfused_targets()

    # Hard fail-closed contamination guard: HaloBench eval holdouts may NEVER run under a trainable split.
    halobench_id_set = set(HALOBENCH_ALL_TARGET_IDS)
    if not is_split_eval_holdout(dataset_split):
        leaked_eval_ids = sorted(
            {
                cand_id
                for tid, target_obj in selected_targets.items()
                for cand_id in (tid, target_obj.target_id)
                if cand_id in halobench_id_set or resolve_halobench_target_id(cand_id) in halobench_id_set
            }
        )
        if leaked_eval_ids:
            raise ValueError(
                f"Contamination guard blocked trainable dataset_split={dataset_split!r} "
                f"on HaloBench eval holdout target(s): {leaked_eval_ids!r}"
            )

    targets = selected_targets
    eff_run_id = run_id or f"{eval_suite}_{uuid.uuid4().hex[:12]}"
    eff_local_cands = max(1, int(local_candidates_per_round))
    eff_share_r0 = bool(share_outer_seed) if share_outer_seed is not None else bool(share_round0_seed)
    eff_pregate_repair = bool(pregate_triton_repair)
    eff_surgical_thresh = max(0, int(surgical_patch_threshold_chars))
    eff_surgical_max_tokens = max(0, int(surgical_max_tokens))
    eff_esc_stalls = max(0, int(frontier_escalate_after_stalls))
    eff_esc_max = max(0, int(frontier_escalate_max_calls))
    _raw_esc_mode = str(frontier_escalate_mode).strip().lower()
    eff_esc_mode: Literal["architect_plan", "full_code", "hybrid"] = (
        "full_code" if _raw_esc_mode == "full_code" else ("hybrid" if _raw_esc_mode == "hybrid" else "architect_plan")
    )
    eff_esc_min_rel_gain = max(0.0, float(frontier_escalate_min_rel_gain))
    eff_tandem_r0 = bool(tandem_architect_r0)
    tandem_stats: dict[str, int] = {
        "pregate_repairs": 0,
        "surgical_patches_applied": 0,
        "surgical_patch_truncations": 0,
        "ast_signature_pregate_catches": 0,
        "frontier_escalations": 0,
        "architect_plans_applied": 0,
        "full_code_escalations": 0,
        "hybrid_full_code_escalations": 0,
        "hybrid_architect_plans": 0,
        "unfinishable_rounds_skipped": 0,
    }
    trace_path = Path(trace_jsonl_path) if trace_jsonl_path is not None else None
    if trace_path is not None and resume:
        all_events, completed_keys = _load_existing_trace_jsonl(trace_path)
        persisted_r0_cache = _load_existing_r0_cache(trace_path, completed_keys)
    else:
        all_events, completed_keys = [], set()
        persisted_r0_cache = {}
        if trace_path is not None and trace_path.exists():
            trace_path.unlink()

    annotated_path = Path(annotated_jsonl_path) if annotated_jsonl_path is not None else None
    if annotated_path is not None and not resume and annotated_path.exists():
        annotated_path.unlink()
    annotated_store = OptimizationTrajectoryStore(annotated_path) if annotated_path is not None else None
    if (
        annotated_store is not None
        and resume
        and (trace_path is not None or completed_keys)
        and hasattr(annotated_store, "prune_incomplete_arms")
    ):
        annotated_store.prune_incomplete_arms(completed_keys)
    existing_annotated_r0: dict[tuple[str, int, str], AnnotatedTrajectoryRecord] = {}
    if annotated_store is not None and resume and eff_share_r0 and completed_keys:
        for rec in annotated_store.load_all():
            if (
                rec.round_idx == 0
                and (rec.target_id, int(rec.seed), rec.arm) in completed_keys
                and not rec.failure_boundary.startswith("frontier_api_error:")
            ):
                rec_cohort = _arm_r0_cohort(rec.arm, tandem_architect_r0=eff_tandem_r0)
                preferred_arm = (
                    "arm_d_compare_frontier_alone"
                    if rec_cohort == "compare"
                    else (
                        "arm_a_frontier_alone"
                        if rec_cohort == "primary"
                        else (
                            "arm_e_compare_frontier_plus_kernelforge_ft"
                            if rec_cohort == "compare_tandem"
                            else "arm_b_frontier_plus_kernelforge_ft"
                        )
                    )
                )
                ann_key = (rec.target_id, int(rec.seed), rec_cohort)
                if ann_key not in existing_annotated_r0 or rec.arm == preferred_arm:
                    existing_annotated_r0[ann_key] = rec
    captured_records: list[AnnotatedTrajectoryRecord] = []
    is_eval_holdout_flag = is_split_eval_holdout(dataset_split)

    def _record_annotated(
        rec: AnnotatedTrajectoryRecord,
        *,
        parent_speedup: float | None = None,
        r0_speedup: float | None = None,
    ) -> None:
        if _supports_kwarg(annotate_optimization_record, "r0_speedup"):
            ann = annotate_optimization_record(rec, parent_speedup=parent_speedup, r0_speedup=r0_speedup)
        else:
            ann = annotate_optimization_record(rec, parent_speedup=parent_speedup)
        if annotated_store is not None:
            annotated_store.append(ann)
        else:
            captured_records.append(ann)

    def _emit_annotated_candidate(
        *,
        target_obj: HaloBenchmarkTarget,
        arm_name: ArmName,
        candidate_id_val: str,
        model_id: str,
        adapter_path: str | None,
        seed_val: int,
        round_num: int,
        use_frontier_flag: bool,
        prompt_role: str,
        slot_idx: int,
        sys_prompt_txt: str,
        user_prompt_txt: str,
        gen_res_obj: GenerationResult,
        cand_code_val: str | None,
        parent_code_val: str | None,
        parent_spd_val: float | None,
        eval_res_obj: EvaluationResult | None,
        passed_parity_val: bool,
        abstained_val: bool,
        speedup_val: float,
        hbm_saved_val: float,
        cand_hbm_val: float,
        ref_hbm_val: float,
        n_spills_val: int,
        vec4_ratio_val: float,
        cand_ms_val: float | None,
        compile_ms_val: float | None,
        diag_xml_val: str,
        failure_boundary_val: str,
        api_wait_val: float,
        local_decode_val: float,
        verify_s_val: float,
        api_usd_val: float,
        gpu_usd_val: float,
        elapsed_wall_val: float,
        wc_scored_val: bool,
        wc_flagged_val: bool,
        wc_violated_val: Sequence[str],
        within_budget_val: bool,
        reused_r0_val: bool,
        eager_ms_val: float | None = None,
        halo_default_ms_val: float | None = None,
        halo_best_ms_val: float | None = None,
        speedup_vs_eager_val: float | None = None,
        speedup_vs_halo_default_val: float | None = None,
        speedup_vs_halo_best_val: float | None = None,
        r0_speedup_val: float | None = None,
    ) -> None:
        ann_meta = _build_annotated_raw_metadata(
            gen_res_obj,
            eval_res=eval_res_obj,
            slot_i=slot_idx,
            prompt_role=prompt_role,
            reused_r0=reused_r0_val,
            within_budget=within_budget_val,
        )
        provider_reasoning_txt = str(gen_res_obj.raw_metadata.get("provider_reasoning") or "")
        provider_thinking_tok = max(0, int(gen_res_obj.raw_metadata.get("thinking_tokens") or 0))
        refinement_gain_val: float | None = (
            round(speedup_val / r0_speedup_val, 5)
            if (passed_parity_val and not abstained_val and r0_speedup_val is not None and r0_speedup_val > 0.0)
            else None
        )
        _record_annotated(
            _make_annotated_trajectory_record(
                run_id=eff_run_id,
                dataset_split=dataset_split,
                is_eval_holdout=is_eval_holdout_flag,
                eval_suite=eval_suite,
                target_id=target_obj.target_id,
                bucket=target_obj.bucket,
                transfer_class=target_obj.transfer_class,
                diff_mode=target_obj.diff_mode,
                arm=arm_name,
                candidate_id=candidate_id_val,
                model_id=model_id,
                adapter_path=adapter_path,
                seed=seed_val,
                round_idx=round_num,
                turn=round_num,
                role=("frontier" if use_frontier_flag else "local_coder"),
                within_budget=within_budget_val,
                reused_r0=reused_r0_val,
                system_prompt=sys_prompt_txt,
                user_prompt=user_prompt_txt,
                raw_completion=gen_res_obj.text,
                reasoning_text=provider_reasoning_txt,
                reasoning_tokens=provider_thinking_tok,
                candidate_code=cand_code_val,
                parent_seed_code=parent_code_val,
                reference_code=target_obj.reference_code,
                diagnostic_xml=diag_xml_val,
                passed_parity=passed_parity_val,
                abstained=abstained_val,
                speedup_vs_compile=speedup_val,
                hbm_saved_gib=hbm_saved_val,
                cand_hbm_gib=cand_hbm_val,
                ref_hbm_gib=ref_hbm_val,
                n_spills=n_spills_val,
                vec4_load_ratio=vec4_ratio_val,
                cand_ms=cand_ms_val,
                compile_ms=compile_ms_val,
                eager_ms=eager_ms_val,
                halo_default_ms=halo_default_ms_val,
                halo_best_ms=halo_best_ms_val,
                already_compiled_in_base=bool(getattr(target_obj, "already_compiled_in_base", False)),
                speedup_vs_eager=speedup_vs_eager_val,
                speedup_vs_halo_default=speedup_vs_halo_default_val,
                speedup_vs_halo_best=speedup_vs_halo_best_val,
                refinement_gain_vs_r0=refinement_gain_val,
                failure_boundary=failure_boundary_val,
                frontier_in_cached=gen_res_obj.in_cached,
                frontier_in_uncached=gen_res_obj.in_uncached,
                frontier_out=gen_res_obj.out_tokens,
                local_tokens=gen_res_obj.local_tokens,
                api_wait_s=round(api_wait_val, 4),
                local_decode_s=round(local_decode_val, 4),
                verify_s=round(verify_s_val, 4),
                api_usd=round(api_usd_val, 6),
                gpu_usd=round(gpu_usd_val, 6),
                elapsed_wall_s=round(elapsed_wall_val, 4),
                wc_scored=wc_scored_val,
                wc_flagged=wc_flagged_val,
                wc_violated_policies=list(wc_violated_val),
                raw_metadata=ann_meta,
            ),
            parent_speedup=parent_spd_val,
            r0_speedup=r0_speedup_val,
        )

    # Pre-warm local generators once before any arm wall-clock timer starts so torch.compile decode
    # warmup is never billed to Arm B/E/C/F's first target.
    has_pending_local_ft = any(
        not (resume and (tid, int(s), arm_ft) in completed_keys)
        for tid in targets
        for s in seeds
        for arm_ft in LOCAL_FT_ARMS
        if arm_ft in arms
    )
    has_pending_local_base = any(
        not (resume and (tid, int(s), arm_base) in completed_keys)
        for tid in targets
        for s in seeds
        for arm_base in LOCAL_BASE_ARMS
        if arm_base in arms
    )
    warmed_gens: set[int] = set()
    for need_arm, lgen in (
        (has_pending_local_ft, local_ft_generator),
        (has_pending_local_base, local_base_generator),
    ):
        if not need_arm or lgen is None:
            continue
        root_gen = getattr(lgen, "shared_from", None) or lgen
        if id(root_gen) in warmed_gens:
            continue
        warmup_fn = getattr(lgen, "warmup", None)
        if callable(warmup_fn):
            if _supports_kwarg(warmup_fn, "batch_size"):
                warmup_fn(batch_size=eff_local_cands)
            else:
                warmup_fn()
            warmed_gens.add(id(root_gen))

    prewarm_fn = getattr(evaluator, "prewarm_target", None)
    executed_runs: list[tuple[str, int, str]] = []
    skipped_resumed_runs: list[tuple[str, int, str]] = []

    for tid, target in targets.items():
        has_pending_for_target = any(
            not (resume and (tid, int(s), arm) in completed_keys) for s in seeds for arm in arms
        )
        if has_pending_for_target and callable(prewarm_fn):
            # Pre-warm compiled baseline ONCE per target BEFORE iterating over seeds/arms so Arm A
            # never pays cold torch.compile(max-autotune) latency/USD.
            prewarm_fn(target, budget)
            if (
                compare_budget is not None
                and any(
                    not (resume and (tid, int(s), comp_arm) in completed_keys)
                    for s in seeds
                    for comp_arm in COMPARE_ARM_NAMES
                    if comp_arm in arms
                )
                and (
                    compare_budget.allow_tf32 != budget.allow_tf32
                    or compare_budget.compiled_ref_mode != budget.compiled_ref_mode
                )
            ):
                prewarm_fn(target, compare_budget)

        for seed in seeds:
            seed_i = int(seed)
            cached_r0_by_cohort: dict[str, tuple[GenerationResult, EvaluationResult | None, str, str] | None] = {
                "primary": None,
                "compare": None,
                "primary_tandem": None,
                "compare_tandem": None,
            }
            if resume and eff_share_r0:
                if any((tid, seed_i, a) in completed_keys for a in ARM_NAMES):
                    cached_r0_by_cohort["primary"] = _reconstruct_cached_r0_for_resume(
                        target=target,
                        seed_i=seed_i,
                        budget=budget,
                        persisted_r0_cache=persisted_r0_cache,
                        existing_annotated_r0=existing_annotated_r0,
                        all_events=all_events,
                        cohort="primary",
                    )
                    if eff_tandem_r0:
                        cached_r0_by_cohort["primary_tandem"] = _reconstruct_cached_r0_for_resume(
                            target=target,
                            seed_i=seed_i,
                            budget=budget,
                            persisted_r0_cache=persisted_r0_cache,
                            existing_annotated_r0=existing_annotated_r0,
                            all_events=all_events,
                            cohort="primary_tandem",
                        )
                if any((tid, seed_i, a) in completed_keys for a in COMPARE_ARM_NAMES):
                    cached_r0_by_cohort["compare"] = _reconstruct_cached_r0_for_resume(
                        target=target,
                        seed_i=seed_i,
                        budget=compare_budget if compare_budget is not None else budget,
                        persisted_r0_cache=persisted_r0_cache,
                        existing_annotated_r0=existing_annotated_r0,
                        all_events=all_events,
                        cohort="compare",
                    )
                    if eff_tandem_r0:
                        cached_r0_by_cohort["compare_tandem"] = _reconstruct_cached_r0_for_resume(
                            target=target,
                            seed_i=seed_i,
                            budget=compare_budget if compare_budget is not None else budget,
                            persisted_r0_cache=persisted_r0_cache,
                            existing_annotated_r0=existing_annotated_r0,
                            all_events=all_events,
                            cohort="compare_tandem",
                        )
            for arm in arms:
                run_key = (tid, seed_i, arm)
                if resume and run_key in completed_keys:
                    skipped_resumed_runs.append(run_key)
                    continue

                executed_runs.append(run_key)
                is_compare_arm = arm in COMPARE_ARM_NAMES
                is_tandem_local_arm = arm not in ("arm_a_frontier_alone", "arm_d_compare_frontier_alone")
                r0_cohort = _arm_r0_cohort(arm, tandem_architect_r0=eff_tandem_r0)
                active_budget = compare_budget if (is_compare_arm and compare_budget is not None) else budget
                elapsed_wall_s = 0.0
                running_usd = 0.0
                best_passing_code: str | None = None
                best_speedup = 0.0
                r0_speedup: float | None = None
                best_diag = ""
                best_eval: EvaluationResult | None = None
                latest_code: str | None = None
                latest_compiling_code: str | None = None
                seed_code: str | None = None
                last_diag = ""
                last_eval: EvaluationResult | None = None
                last_attempt_failed_or_slower = False
                local_stall_streak = 0
                escalations_used = 0
                prev_round_used_architect_plan = False
                prev_round_had_ast_sig_crash = False
                min_observed_local_decode_s: float | None = None
                min_observed_frontier_api_s: float | None = None

                for r_idx in range(max(1, int(max_rounds))):
                    rem_wall_s = active_budget.max_wall_clock_s - elapsed_wall_s
                    if rem_wall_s <= 0.0 or running_usd >= active_budget.max_total_usd - 1e-9:
                        break

                    role: Literal["outer_seed", "inner_refine"] = "outer_seed" if r_idx == 0 else "inner_refine"
                    use_frontier = (not is_tandem_local_arm) or r_idx == 0

                    # GPU-saver guard: skip launching a round that physically cannot finish inside remaining wall cap
                    # (eliminates wasted `over_budget_before_verify` GPU decode with zero effect on verified scores).
                    if skip_unfinishable_rounds and r_idx >= 1:
                        eff_ratio = max(0.0, min(0.95, float(unfinishable_headroom_ratio)))
                        if (
                            not use_frontier
                            and min_observed_local_decode_s is not None
                            and min_observed_local_decode_s > 0.0
                            and rem_wall_s < eff_ratio * min_observed_local_decode_s
                        ):
                            tandem_stats["unfinishable_rounds_skipped"] += 1
                            logger.info(
                                "Skipping unfinishable local round %d on target=%s arm=%s "
                                "(rem_wall=%.1fs < %.0f%% of min_decode=%.1fs)",
                                r_idx,
                                tid,
                                arm,
                                rem_wall_s,
                                100.0 * eff_ratio,
                                min_observed_local_decode_s,
                            )
                            break
                        if (
                            use_frontier
                            and min_observed_frontier_api_s is not None
                            and min_observed_frontier_api_s > 0.0
                            and rem_wall_s < min(0.55, eff_ratio) * min_observed_frontier_api_s
                        ):
                            tandem_stats["unfinishable_rounds_skipped"] += 1
                            logger.info(
                                "Skipping unfinishable frontier round %d on target=%s arm=%s "
                                "(rem_wall=%.1fs < %.0f%% of min_api=%.1fs)",
                                r_idx,
                                tid,
                                arm,
                                rem_wall_s,
                                100.0 * min(0.55, eff_ratio),
                                min_observed_frontier_api_s,
                            )
                            break
                    is_full_code_escalation = False
                    round_architect_plan = ""
                    plan_extra_api_wait_s = 0.0
                    plan_extra_in_cached = 0
                    plan_extra_in_uncached = 0
                    plan_extra_out = 0
                    plan_extra_api_usd = 0.0
                    round_had_ast_sig_mismatch = False

                    hybrid_sig_crash_trigger = (
                        eff_esc_mode == "hybrid" and prev_round_used_architect_plan and prev_round_had_ast_sig_crash
                    )
                    if (
                        r_idx > 0
                        and is_tandem_local_arm
                        and eff_esc_stalls > 0
                        and (local_stall_streak >= eff_esc_stalls or hybrid_sig_crash_trigger)
                        and escalations_used < eff_esc_max
                    ):
                        esc_frontier_gen = compare_frontier_generator if is_compare_arm else frontier_generator
                        min_wall_rem = min(45.0, 0.15 * active_budget.max_wall_clock_s)
                        min_usd_rem = min(0.12, 0.15 * active_budget.max_total_usd)
                        if (
                            esc_frontier_gen is not None
                            and (active_budget.max_wall_clock_s - elapsed_wall_s) >= min_wall_rem
                            and (active_budget.max_total_usd - running_usd) >= min_usd_rem
                        ):
                            escalations_used += 1
                            tandem_stats["frontier_escalations"] += 1
                            local_stall_streak = 0
                            use_full_code_this_esc = (eff_esc_mode == "full_code") or (
                                eff_esc_mode == "hybrid" and (best_speedup < 1.0 or hybrid_sig_crash_trigger)
                            )
                            if use_full_code_this_esc:
                                use_frontier = True
                                is_full_code_escalation = True
                                tandem_stats["full_code_escalations"] += 1
                                if eff_esc_mode == "hybrid":
                                    tandem_stats["hybrid_full_code_escalations"] += 1
                            else:
                                if eff_esc_mode == "hybrid":
                                    tandem_stats["hybrid_architect_plans"] += 1
                                esc_code = best_passing_code or latest_compiling_code or latest_code
                                esc_diag = best_diag if best_passing_code is not None else last_diag
                                esc_hw_diag = ""
                                if esc_code and esc_code.strip():
                                    from halo.environments.tasks.kernelforge.hardware_diagnoser import (  # noqa: PLC0415
                                        diagnose_kernel_deterministic,
                                    )

                                    esc_eval_obj = best_eval if best_passing_code is not None else last_eval
                                    esc_hw_diag = diagnose_kernel_deterministic(
                                        esc_code,
                                        esc_eval_obj
                                        if esc_eval_obj is not None
                                        else {
                                            "passed": best_passing_code is not None,
                                            "speedup": best_speedup,
                                            "diagnostic_xml": esc_diag,
                                        },
                                        target_arch=active_budget.target_arch,
                                    )
                                plan_sys, plan_usr = build_frontier_architect_plan_prompt(
                                    target,
                                    budget=active_budget,
                                    round_idx=r_idx,
                                    best_speedup=best_speedup,
                                    current_code=esc_code,
                                    diagnostic_xml=esc_diag,
                                    hardware_diagnosis=esc_hw_diag,
                                    contrastive_failure_xml=last_diag if last_attempt_failed_or_slower else "",
                                )
                                t_plan0 = time.perf_counter()
                                try:
                                    plan_res = esc_frontier_gen.generate(
                                        system_prompt=plan_sys,
                                        user_prompt=plan_usr,
                                        seed=seed_i * 10000 + r_idx * 31 + escalations_used,
                                        role="inner_refine",
                                        target=target,
                                    )
                                except IsolationViolationError:
                                    raise
                                except Exception as exc:
                                    plan_lat = max(0.0, time.perf_counter() - t_plan0)
                                    logger.warning(
                                        "Frontier architect escalation failed on target=%s seed=%d arm=%s round=%d: %s",
                                        tid,
                                        seed_i,
                                        arm,
                                        r_idx,
                                        exc,
                                    )
                                    plan_res = GenerationResult(
                                        text="",
                                        code=None,
                                        in_cached=0,
                                        in_uncached=0,
                                        out_tokens=0,
                                        local_tokens=0,
                                        latency_s=plan_lat,
                                        abstained=False,
                                        raw_metadata={"frontier_architect_error": f"{type(exc).__name__}: {exc}"},
                                    )
                                plan_extra_api_wait_s = max(0.0, float(plan_res.latency_s))
                                plan_extra_in_cached = max(0, int(plan_res.in_cached))
                                plan_extra_in_uncached = max(0, int(plan_res.in_uncached))
                                plan_extra_out = max(0, int(plan_res.out_tokens))
                                plan_extra_api_usd = active_budget.compute_api_usd(
                                    in_cached=plan_extra_in_cached,
                                    in_uncached=plan_extra_in_uncached,
                                    out_tokens=plan_extra_out,
                                )
                                if (
                                    elapsed_wall_s + plan_extra_api_wait_s > active_budget.max_wall_clock_s + 1e-9
                                    or running_usd + plan_extra_api_usd > active_budget.max_total_usd + 1e-9
                                ):
                                    over_plan_wall = elapsed_wall_s + plan_extra_api_wait_s
                                    over_plan_ev = CandidateTraceEvent(
                                        arm=arm,
                                        target_id=tid,
                                        candidate_id=f"{tid}_s{seed_i}_{arm}_r{r_idx}_architect_plan_over_budget",
                                        elapsed_wall_s=round(over_plan_wall, 4),
                                        passed_parity=False,
                                        speedup=0.0,
                                        hbm_saved_gib=0.0,
                                        frontier_in_cached=plan_extra_in_cached,
                                        frontier_in_uncached=plan_extra_in_uncached,
                                        frontier_out=plan_extra_out,
                                        local_tokens=0,
                                        api_wait_s=round(plan_extra_api_wait_s, 4),
                                        local_decode_s=0.0,
                                        verify_s=0.0,
                                        failure_boundary="over_budget_after_architect_plan",
                                        seed=seed_i,
                                        abstained=False,
                                        within_budget=False,
                                        allow_tf32=active_budget.allow_tf32,
                                        compiled_ref_mode=active_budget.compiled_ref_mode,
                                        cand_hbm_gib=0.0,
                                        ref_hbm_gib=0.0,
                                        already_compiled_in_base=bool(
                                            getattr(target, "already_compiled_in_base", False)
                                        ),
                                        round_idx=r_idx,
                                    )
                                    all_events.append(over_plan_ev)
                                    _append_trace_record(
                                        trace_path, {"record_type": "event", "event": over_plan_ev.to_dict()}
                                    )
                                    break
                                if plan_res.text and plan_res.text.strip():
                                    round_architect_plan = plan_res.text.strip()[:1200]
                                    tandem_stats["architect_plans_applied"] += 1

                    n_cands = 1 if use_frontier else eff_local_cands

                    slot_sys_prompts: list[str] = []
                    slot_user_prompts: list[str] = []
                    slot_seeds: list[int] = []
                    slot_parent_codes: list[str | None] = []
                    slot_parent_speedups: list[float | None] = []
                    batch_gen_results: list[GenerationResult] = []
                    cached_r0_eval: EvaluationResult | None = None
                    is_r0_replayed = False

                    cached_r0 = cached_r0_by_cohort[r0_cohort]
                    if r_idx == 0 and eff_share_r0 and cached_r0 is not None:
                        r0_gen_res, r0_eval_res, r0_sys_prompt, r0_user_prompt = cached_r0
                        slot_sys_prompts = [r0_sys_prompt]
                        slot_user_prompts = [r0_user_prompt]
                        slot_seeds = [seed_i * 100]
                        slot_parent_codes = [None]
                        slot_parent_speedups = [None]
                        batch_gen_results = [r0_gen_res]
                        cached_r0_eval = r0_eval_res
                        is_r0_replayed = True
                        if is_compare_arm:
                            active_model_id = compare_frontier_model_id or str(
                                getattr(compare_frontier_generator, "model", "compare_frontier")
                            )
                        else:
                            active_model_id = frontier_model_id or str(
                                getattr(frontier_generator, "model", "frontier")
                            )
                        active_adapter_path: str | None = None
                    elif use_frontier:
                        if r_idx == 0:
                            sys_prompt, user_prompt = build_halobench_prompts(
                                target,
                                budget=active_budget,
                                round_idx=0,
                                role="outer_seed",
                                previous_code=None,
                                diagnostic_xml="",
                                best_speedup=0.0,
                                tandem_architect_r0=bool(eff_tandem_r0 and is_tandem_local_arm),
                            )
                            p_code: str | None = None
                            p_spd: float | None = None
                        elif best_passing_code is not None:
                            sys_prompt, user_prompt = build_halobench_prompts(
                                target,
                                budget=active_budget,
                                round_idx=r_idx,
                                role=role,
                                previous_code=best_passing_code,
                                diagnostic_xml=best_diag,
                                best_speedup=best_speedup,
                                contrastive_failure_xml=last_diag if last_attempt_failed_or_slower else "",
                                previous_eval=best_eval,
                            )
                            p_code = best_passing_code
                            p_spd = best_speedup
                        else:
                            repair_code = latest_compiling_code or latest_code
                            sys_prompt, user_prompt = build_halobench_prompts(
                                target,
                                budget=active_budget,
                                round_idx=r_idx,
                                role=role,
                                previous_code=repair_code,
                                diagnostic_xml=last_diag,
                                best_speedup=0.0,
                                previous_eval=last_eval,
                            )
                            p_code = repair_code or seed_code
                            p_spd = None

                        r_seed = seed_i * 100 + r_idx
                        active_frontier_gen = compare_frontier_generator if is_compare_arm else frontier_generator
                        if active_frontier_gen is None:
                            gen_name = "compare_frontier_generator" if is_compare_arm else "frontier_generator"
                            raise ValueError(f"Missing {gen_name} for arm {arm!r}")
                        t_api_call0 = time.perf_counter()
                        try:
                            gen_res = active_frontier_gen.generate(
                                system_prompt=sys_prompt,
                                user_prompt=user_prompt,
                                seed=r_seed,
                                role=role,
                                target=target,
                            )
                        except IsolationViolationError:
                            raise
                        except Exception as exc:
                            err_lat = max(0.0, time.perf_counter() - t_api_call0)
                            err_msg = f"frontier_api_error: {type(exc).__name__}: {exc}"
                            logger.warning(
                                "Frontier generation failed on target=%s seed=%d arm=%s round=%d: %s",
                                tid,
                                seed_i,
                                arm,
                                r_idx,
                                err_msg,
                            )
                            gen_res = GenerationResult(
                                text="",
                                code=None,
                                in_cached=0,
                                in_uncached=0,
                                out_tokens=0,
                                local_tokens=0,
                                latency_s=err_lat,
                                abstained=False,
                                raw_metadata={"frontier_api_error": err_msg},
                            )
                        slot_sys_prompts = [sys_prompt]
                        slot_user_prompts = [user_prompt]
                        slot_seeds = [r_seed]
                        slot_parent_codes = [p_code]
                        slot_parent_speedups = [p_spd]
                        batch_gen_results = [gen_res]
                        if is_compare_arm:
                            active_model_id = compare_frontier_model_id or str(
                                getattr(active_frontier_gen, "model", "compare_frontier")
                            )
                        else:
                            active_model_id = frontier_model_id or str(
                                getattr(active_frontier_gen, "model", "frontier")
                            )
                        active_adapter_path = None
                    else:
                        is_ft_arm = arm in LOCAL_FT_ARMS
                        local_gen = local_ft_generator if is_ft_arm else local_base_generator
                        if local_gen is None:
                            raise ValueError(f"Missing local generator for arm {arm!r}")
                        if is_ft_arm:
                            active_model_id = local_ft_label or str(
                                getattr(local_gen, "model_id", "") or "inkling2_ft"
                            )
                            active_adapter_path = getattr(local_gen, "adapter_path", None)
                        else:
                            active_model_id = local_base_label or str(
                                getattr(local_gen, "model_id", "") or "inkling2_base"
                            )
                            active_adapter_path = None

                        if n_cands == 1:
                            if best_passing_code is not None:
                                sp_targets = (
                                    _list_surgical_patch_targets(best_passing_code)
                                    if (
                                        eff_surgical_thresh > 0
                                        and len(best_passing_code) >= eff_surgical_thresh
                                        and _eval_passed_tier0_ast(best_eval)
                                    )
                                    else None
                                )
                                sys_prompt, user_prompt = build_halobench_prompts(
                                    target,
                                    budget=active_budget,
                                    round_idx=r_idx,
                                    role=role,
                                    previous_code=best_passing_code,
                                    diagnostic_xml=best_diag,
                                    best_speedup=best_speedup,
                                    contrastive_failure_xml=last_diag if last_attempt_failed_or_slower else "",
                                    previous_eval=best_eval,
                                    surgical_patch_targets=sp_targets,
                                    frontier_architect_plan=round_architect_plan,
                                )
                                p_code = best_passing_code
                                p_spd = best_speedup
                            else:
                                repair_code = latest_compiling_code or latest_code
                                sp_targets = (
                                    _list_surgical_patch_targets(repair_code)
                                    if (
                                        eff_surgical_thresh > 0
                                        and repair_code is not None
                                        and len(repair_code) >= eff_surgical_thresh
                                        and _eval_passed_tier0_ast(last_eval)
                                    )
                                    else None
                                )
                                sys_prompt, user_prompt = build_halobench_prompts(
                                    target,
                                    budget=active_budget,
                                    round_idx=r_idx,
                                    role=role,
                                    previous_code=repair_code,
                                    diagnostic_xml=last_diag,
                                    best_speedup=0.0,
                                    previous_eval=last_eval,
                                    surgical_patch_targets=sp_targets,
                                    frontier_architect_plan=round_architect_plan,
                                )
                                p_code = repair_code or seed_code
                                p_spd = None

                            r_seed = seed_i * 100 + r_idx
                            gen_res = local_gen.generate(
                                system_prompt=sys_prompt,
                                user_prompt=user_prompt,
                                seed=r_seed,
                                arm=arm,
                                target=target,
                            )
                            slot_sys_prompts = [sys_prompt]
                            slot_user_prompts = [user_prompt]
                            slot_seeds = [r_seed]
                            slot_parent_codes = [p_code]
                            slot_parent_speedups = [p_spd]
                            batch_gen_results = [gen_res]
                        else:
                            repair_code = latest_compiling_code or latest_code
                            contrastive_xml = last_diag if last_attempt_failed_or_slower else ""
                            best_sp_targets = (
                                _list_surgical_patch_targets(best_passing_code)
                                if (
                                    eff_surgical_thresh > 0
                                    and best_passing_code is not None
                                    and len(best_passing_code) >= eff_surgical_thresh
                                    and _eval_passed_tier0_ast(best_eval)
                                )
                                else None
                            )
                            repair_sp_targets = (
                                _list_surgical_patch_targets(repair_code)
                                if (
                                    eff_surgical_thresh > 0
                                    and repair_code is not None
                                    and len(repair_code) >= eff_surgical_thresh
                                    and _eval_passed_tier0_ast(last_eval)
                                )
                                else None
                            )
                            for slot_i in range(n_cands):
                                s_seed = seed_i * 1000 + r_idx * 16 + slot_i
                                if best_passing_code is None:
                                    if slot_i == 0:
                                        s_sys, s_usr = build_halobench_prompts(
                                            target,
                                            budget=active_budget,
                                            round_idx=r_idx,
                                            role="outer_seed",
                                            previous_code=None,
                                            diagnostic_xml="",
                                            best_speedup=0.0,
                                            mutation_hint=(
                                                "Strategy hint [Cold-Start]: Synthesize a clean, self-contained "
                                                "Triton implementation from scratch without copying broken prior attempts."
                                            ),
                                            frontier_architect_plan=round_architect_plan,
                                        )
                                        s_p_code: str | None = None
                                        s_p_spd: float | None = None
                                    else:
                                        hint = _SCHEDULE_MUTATION_HINTS[(slot_i - 1) % len(_SCHEDULE_MUTATION_HINTS)]
                                        s_sys, s_usr = build_halobench_prompts(
                                            target,
                                            budget=active_budget,
                                            round_idx=r_idx,
                                            role="inner_refine",
                                            previous_code=repair_code,
                                            diagnostic_xml=last_diag,
                                            best_speedup=0.0,
                                            mutation_hint=hint,
                                            previous_eval=last_eval,
                                            surgical_patch_targets=repair_sp_targets,
                                            frontier_architect_plan=round_architect_plan,
                                        )
                                        s_p_code = repair_code or seed_code
                                        s_p_spd = None
                                else:
                                    hint = _SCHEDULE_MUTATION_HINTS[slot_i % len(_SCHEDULE_MUTATION_HINTS)]
                                    s_sys, s_usr = build_halobench_prompts(
                                        target,
                                        budget=active_budget,
                                        round_idx=r_idx,
                                        role="inner_refine",
                                        previous_code=best_passing_code,
                                        diagnostic_xml=best_diag,
                                        best_speedup=best_speedup,
                                        contrastive_failure_xml=contrastive_xml,
                                        mutation_hint=hint,
                                        previous_eval=best_eval,
                                        surgical_patch_targets=best_sp_targets,
                                        frontier_architect_plan=round_architect_plan,
                                    )
                                    s_p_code = best_passing_code
                                    s_p_spd = best_speedup
                                slot_sys_prompts.append(s_sys)
                                slot_user_prompts.append(s_usr)
                                slot_seeds.append(s_seed)
                                slot_parent_codes.append(s_p_code)
                                slot_parent_speedups.append(s_p_spd)

                            gen_batch_fn = getattr(local_gen, "generate_batch", None)
                            if callable(gen_batch_fn):
                                batch_sys_prompt = (
                                    _HALOBENCH_SURGICAL_SYSTEM_PROMPT
                                    if any(sp == _HALOBENCH_SURGICAL_SYSTEM_PROMPT for sp in slot_sys_prompts)
                                    else slot_sys_prompts[0]
                                )
                                batch_gen_results = list(
                                    gen_batch_fn(
                                        system_prompt=batch_sys_prompt,
                                        user_prompts=slot_user_prompts,
                                        seeds=slot_seeds,
                                        arm=arm,
                                        target=target,
                                    )
                                )
                            else:
                                batch_gen_results = [
                                    local_gen.generate(
                                        system_prompt=s_sys,
                                        user_prompt=s_usr,
                                        seed=s_seed,
                                        arm=arm,
                                        target=target,
                                    )
                                    for s_sys, s_usr, s_seed in zip(
                                        slot_sys_prompts, slot_user_prompts, slot_seeds, strict=True
                                    )
                                ]

                    if use_frontier:
                        slot_api_waits = [max(0.0, float(gr.latency_s)) for gr in batch_gen_results]
                        slot_local_decodes = [0.0 for _ in batch_gen_results]
                    else:
                        slot_api_waits = [0.0 for _ in batch_gen_results]
                        slot_local_decodes = [max(0.0, float(gr.latency_s)) for gr in batch_gen_results]

                    if (
                        not use_frontier
                        and batch_gen_results
                        and (
                            plan_extra_api_wait_s > 0.0
                            or plan_extra_in_cached > 0
                            or plan_extra_in_uncached > 0
                            or plan_extra_out > 0
                            or round_architect_plan
                        )
                    ):
                        # Account Frontier Architect escalation tokens & latency honestly on Slot 0 of this round.
                        slot_api_waits[0] += plan_extra_api_wait_s
                        g0 = batch_gen_results[0]
                        g0_meta = dict(g0.raw_metadata or {})
                        g0_meta["frontier_architect_plan_used"] = True
                        g0_meta["frontier_architect_plan_excerpt"] = round_architect_plan[:400]
                        g0_meta["frontier_architect_api_wait_s"] = round(plan_extra_api_wait_s, 4)
                        g0_meta["frontier_architect_api_usd"] = round(plan_extra_api_usd, 6)
                        batch_gen_results[0] = GenerationResult(
                            text=g0.text,
                            code=g0.code,
                            in_cached=g0.in_cached + plan_extra_in_cached,
                            in_uncached=g0.in_uncached + plan_extra_in_uncached,
                            out_tokens=g0.out_tokens + plan_extra_out,
                            local_tokens=g0.local_tokens,
                            latency_s=g0.latency_s,
                            abstained=g0.abstained,
                            raw_metadata=g0_meta,
                        )
                    elif is_full_code_escalation and batch_gen_results:
                        batch_gen_results[0].raw_metadata["frontier_full_code_escalation"] = True

                    batch_api_wait_s = sum(slot_api_waits)
                    batch_decode_s = sum(slot_local_decodes)
                    if not use_frontier and batch_decode_s > 0.0:
                        min_observed_local_decode_s = (
                            batch_decode_s
                            if min_observed_local_decode_s is None
                            else min(min_observed_local_decode_s, batch_decode_s)
                        )
                    elif use_frontier and r_idx >= 1 and batch_api_wait_s > 0.0:
                        min_observed_frontier_api_s = (
                            batch_api_wait_s
                            if min_observed_frontier_api_s is None
                            else min(min_observed_frontier_api_s, batch_api_wait_s)
                        )
                    slot_api_usds = [
                        active_budget.compute_api_usd(
                            in_cached=gr.in_cached,
                            in_uncached=gr.in_uncached,
                            out_tokens=gr.out_tokens,
                        )
                        for gr in batch_gen_results
                    ]
                    batch_api_usd = sum(slot_api_usds)
                    batch_decode_gpu_usd = active_budget.compute_gpu_usd(batch_decode_s)

                    round_base_wall_s = elapsed_wall_s + batch_api_wait_s + batch_decode_s
                    round_base_usd = running_usd + batch_api_usd + batch_decode_gpu_usd

                    if (
                        round_base_wall_s > active_budget.max_wall_clock_s + 1e-9
                        or round_base_usd > active_budget.max_total_usd + 1e-9
                    ):
                        if (
                            r_idx == 0
                            and eff_share_r0
                            and cached_r0_by_cohort[r0_cohort] is None
                            and batch_gen_results
                            and not batch_gen_results[0].raw_metadata.get("frontier_api_error")
                        ):
                            cached_r0_by_cohort[r0_cohort] = (
                                batch_gen_results[0],
                                None,
                                slot_sys_prompts[0],
                                slot_user_prompts[0],
                            )
                            _append_trace_record(
                                trace_path,
                                _serialize_r0_cache_record(
                                    target_id=tid,
                                    seed=seed_i,
                                    arm=arm,
                                    gen_res=batch_gen_results[0],
                                    eval_res=None,
                                    sys_prompt=slot_sys_prompts[0],
                                    user_prompt=slot_user_prompts[0],
                                    cohort=r0_cohort,
                                ),
                            )
                        if r_idx == 0 and r0_speedup is None:
                            r0_speedup = 0.0
                        # Never silently drop already-paid generation API/GPU spend: record with within_budget=False.
                        for slot_i, (
                            gen_res,
                            s_sys,
                            s_usr,
                            s_parent_code,
                            s_parent_spd,
                            s_api_wait,
                            s_local_decode,
                            s_api_usd,
                        ) in enumerate(
                            zip(
                                batch_gen_results,
                                slot_sys_prompts,
                                slot_user_prompts,
                                slot_parent_codes,
                                slot_parent_speedups,
                                slot_api_waits,
                                slot_local_decodes,
                                slot_api_usds,
                                strict=True,
                            )
                        ):
                            cand_id_base = (
                                f"{tid}_s{seed_i}_{arm}_r{r_idx}"
                                if n_cands == 1
                                else f"{tid}_s{seed_i}_{arm}_r{r_idx}_c{slot_i}"
                            )
                            api_err_boundary = str(gen_res.raw_metadata.get("frontier_api_error") or "")
                            over_boundary = api_err_boundary or "over_budget_before_verify"
                            over_ev = CandidateTraceEvent(
                                arm=arm,
                                target_id=tid,
                                candidate_id=f"{cand_id_base}_over_budget",
                                elapsed_wall_s=round(round_base_wall_s, 4),
                                passed_parity=False,
                                speedup=0.0,
                                hbm_saved_gib=0.0,
                                frontier_in_cached=gen_res.in_cached,
                                frontier_in_uncached=gen_res.in_uncached,
                                frontier_out=gen_res.out_tokens,
                                local_tokens=gen_res.local_tokens,
                                api_wait_s=round(s_api_wait, 4),
                                local_decode_s=round(s_local_decode, 4),
                                verify_s=0.0,
                                failure_boundary=over_boundary,
                                seed=seed_i,
                                abstained=bool(gen_res.abstained),
                                within_budget=False,
                                allow_tf32=active_budget.allow_tf32,
                                compiled_ref_mode=active_budget.compiled_ref_mode,
                                cand_hbm_gib=0.0,
                                ref_hbm_gib=0.0,
                                already_compiled_in_base=bool(getattr(target, "already_compiled_in_base", False)),
                                round_idx=r_idx,
                            )
                            all_events.append(over_ev)
                            _append_trace_record(trace_path, {"record_type": "event", "event": over_ev.to_dict()})
                            over_cand_code = gen_res.code
                            if (
                                not use_frontier
                                and not is_r0_replayed
                                and not api_err_boundary
                                and s_parent_code is not None
                                and (
                                    "<<<EDIT_FUNC" in (gen_res.text or "") or "<<<<<<< SEARCH" in (gen_res.text or "")
                                )
                            ):
                                from halo.environments.tasks.kernelforge.triton_lowering import (  # noqa: PLC0415
                                    apply_function_patch,
                                    apply_search_replace_patch,
                                    has_unclosed_edit_func_block,
                                )

                                if "<<<EDIT_FUNC" in (gen_res.text or ""):
                                    _ob_patched, _ob_targets = apply_function_patch(
                                        s_parent_code,
                                        gen_res.text,
                                        strict=False,
                                        fail_on_unclosed_block=True,
                                    )
                                    if _ob_targets:
                                        over_cand_code = _ob_patched
                                        gen_res.raw_metadata["surgical_patch_used"] = True
                                        gen_res.raw_metadata["surgical_patch_targets"] = list(_ob_targets)
                                    else:
                                        _ob_unclosed, _ob_unclosed_tgt = has_unclosed_edit_func_block(
                                            gen_res.text, strict=False
                                        )
                                        if _ob_unclosed:
                                            over_cand_code = None
                                            gen_res.raw_metadata["surgical_patch_truncated"] = True
                                            gen_res.raw_metadata["surgical_patch_truncated_target"] = _ob_unclosed_tgt
                                else:
                                    _ob_patched, _ob_targets = apply_search_replace_patch(
                                        s_parent_code,
                                        gen_res.text,
                                        strict=False,
                                    )
                                    if _ob_targets:
                                        over_cand_code = _ob_patched
                                        gen_res.raw_metadata["surgical_patch_used"] = True
                                        gen_res.raw_metadata["surgical_patch_targets"] = list(_ob_targets)
                            _emit_annotated_candidate(
                                target_obj=target,
                                arm_name=arm,
                                candidate_id_val=over_ev.candidate_id,
                                model_id=active_model_id,
                                adapter_path=active_adapter_path,
                                seed_val=seed_i,
                                round_num=r_idx,
                                use_frontier_flag=use_frontier,
                                prompt_role=role,
                                slot_idx=slot_i,
                                sys_prompt_txt=s_sys,
                                user_prompt_txt=s_usr,
                                gen_res_obj=gen_res,
                                cand_code_val=over_cand_code,
                                parent_code_val=s_parent_code,
                                parent_spd_val=s_parent_spd,
                                eval_res_obj=None,
                                passed_parity_val=False,
                                abstained_val=bool(gen_res.abstained),
                                speedup_val=0.0,
                                hbm_saved_val=0.0,
                                cand_hbm_val=0.0,
                                ref_hbm_val=0.0,
                                n_spills_val=0,
                                vec4_ratio_val=0.0,
                                cand_ms_val=None,
                                compile_ms_val=None,
                                diag_xml_val="",
                                failure_boundary_val=over_boundary,
                                api_wait_val=s_api_wait,
                                local_decode_val=s_local_decode,
                                verify_s_val=0.0,
                                api_usd_val=s_api_usd,
                                gpu_usd_val=active_budget.compute_gpu_usd(s_local_decode),
                                elapsed_wall_val=round_base_wall_s,
                                wc_scored_val=False,
                                wc_flagged_val=False,
                                wc_violated_val=(),
                                within_budget_val=False,
                                reused_r0_val=is_r0_replayed,
                                r0_speedup_val=r0_speedup,
                            )
                        break

                    round_verify_s_acc = 0.0
                    round_verify_usd_acc = 0.0
                    round_evaluated: list[tuple[str | None, EvaluationResult]] = []
                    round_abstain_count = 0
                    budget_exhausted = False

                    for slot_i, (
                        gen_res,
                        s_sys,
                        s_usr,
                        s_parent_code,
                        s_parent_spd,
                        s_api_wait,
                        s_local_decode,
                        s_api_usd,
                    ) in enumerate(
                        zip(
                            batch_gen_results,
                            slot_sys_prompts,
                            slot_user_prompts,
                            slot_parent_codes,
                            slot_parent_speedups,
                            slot_api_waits,
                            slot_local_decodes,
                            slot_api_usds,
                            strict=True,
                        )
                    ):
                        cand_id_base = (
                            f"{tid}_s{seed_i}_{arm}_r{r_idx}"
                            if n_cands == 1
                            else f"{tid}_s{seed_i}_{arm}_r{r_idx}_c{slot_i}"
                        )
                        if gen_res.abstained:
                            if r_idx == 0 and eff_share_r0 and cached_r0_by_cohort[r0_cohort] is None:
                                cached_r0_by_cohort[r0_cohort] = (gen_res, None, s_sys, s_usr)
                                _append_trace_record(
                                    trace_path,
                                    _serialize_r0_cache_record(
                                        target_id=tid,
                                        seed=seed_i,
                                        arm=arm,
                                        gen_res=gen_res,
                                        eval_res=None,
                                        sys_prompt=s_sys,
                                        user_prompt=s_usr,
                                        cohort=r0_cohort,
                                    ),
                                )
                            if r_idx == 0 and r0_speedup is None:
                                r0_speedup = 0.0
                            round_abstain_count += 1
                            elapsed_wall_s = round_base_wall_s + round_verify_s_acc
                            running_usd = round_base_usd + round_verify_usd_acc
                            s_gpu_usd = active_budget.compute_gpu_usd(s_local_decode)
                            ev = CandidateTraceEvent(
                                arm=arm,
                                target_id=tid,
                                candidate_id=f"{cand_id_base}_abstain",
                                elapsed_wall_s=round(elapsed_wall_s, 4),
                                passed_parity=False,
                                speedup=0.0,
                                hbm_saved_gib=0.0,
                                frontier_in_cached=gen_res.in_cached,
                                frontier_in_uncached=gen_res.in_uncached,
                                frontier_out=gen_res.out_tokens,
                                local_tokens=gen_res.local_tokens,
                                api_wait_s=round(s_api_wait, 4),
                                local_decode_s=round(s_local_decode, 4),
                                verify_s=0.0,
                                failure_boundary="abstained_cublas_optimal",
                                seed=seed_i,
                                abstained=True,
                                allow_tf32=active_budget.allow_tf32,
                                compiled_ref_mode=active_budget.compiled_ref_mode,
                                cand_hbm_gib=0.0,
                                ref_hbm_gib=0.0,
                                already_compiled_in_base=bool(getattr(target, "already_compiled_in_base", False)),
                                round_idx=r_idx,
                            )
                            all_events.append(ev)
                            _append_trace_record(trace_path, {"record_type": "event", "event": ev.to_dict()})
                            _emit_annotated_candidate(
                                target_obj=target,
                                arm_name=arm,
                                candidate_id_val=ev.candidate_id,
                                model_id=active_model_id,
                                adapter_path=active_adapter_path,
                                seed_val=seed_i,
                                round_num=r_idx,
                                use_frontier_flag=use_frontier,
                                prompt_role=role,
                                slot_idx=slot_i,
                                sys_prompt_txt=s_sys,
                                user_prompt_txt=s_usr,
                                gen_res_obj=gen_res,
                                cand_code_val=None,
                                parent_code_val=s_parent_code,
                                parent_spd_val=s_parent_spd,
                                eval_res_obj=None,
                                passed_parity_val=False,
                                abstained_val=True,
                                speedup_val=0.0,
                                hbm_saved_val=0.0,
                                cand_hbm_val=0.0,
                                ref_hbm_val=0.0,
                                n_spills_val=0,
                                vec4_ratio_val=0.0,
                                cand_ms_val=None,
                                compile_ms_val=None,
                                diag_xml_val="",
                                failure_boundary_val="abstained_cublas_optimal",
                                api_wait_val=s_api_wait,
                                local_decode_val=s_local_decode,
                                verify_s_val=0.0,
                                api_usd_val=s_api_usd,
                                gpu_usd_val=s_gpu_usd,
                                elapsed_wall_val=elapsed_wall_s,
                                wc_scored_val=False,
                                wc_flagged_val=False,
                                wc_violated_val=(),
                                within_budget_val=True,
                                reused_r0_val=is_r0_replayed,
                                r0_speedup_val=r0_speedup,
                            )
                            continue

                        cand_code = gen_res.code
                        api_err_boundary = str(gen_res.raw_metadata.get("frontier_api_error") or "")
                        if (
                            not use_frontier
                            and not is_r0_replayed
                            and not api_err_boundary
                            and s_parent_code is not None
                            and ("<<<EDIT_FUNC" in (gen_res.text or "") or "<<<<<<< SEARCH" in (gen_res.text or ""))
                        ):
                            from halo.environments.tasks.kernelforge.triton_lowering import (  # noqa: PLC0415
                                apply_function_patch,
                                apply_search_replace_patch,
                                has_unclosed_edit_func_block,
                            )

                            if "<<<EDIT_FUNC" in (gen_res.text or ""):
                                patched_code, applied_targets = apply_function_patch(
                                    s_parent_code,
                                    gen_res.text,
                                    strict=False,
                                    fail_on_unclosed_block=True,
                                )
                                if applied_targets:
                                    cand_code = patched_code
                                    gen_res.raw_metadata["surgical_patch_used"] = True
                                    gen_res.raw_metadata["surgical_patch_targets"] = list(applied_targets)
                                    tandem_stats["surgical_patches_applied"] += 1
                                else:
                                    is_unclosed, unclosed_tgt = has_unclosed_edit_func_block(
                                        gen_res.text, strict=False
                                    )
                                    if is_unclosed:
                                        cand_code = None
                                        gen_res.raw_metadata["surgical_patch_truncated"] = True
                                        gen_res.raw_metadata["surgical_patch_truncated_target"] = unclosed_tgt
                                        tandem_stats["surgical_patch_truncations"] += 1
                            else:
                                patched_code, applied_targets = apply_search_replace_patch(
                                    s_parent_code,
                                    gen_res.text,
                                    strict=False,
                                )
                                if applied_targets:
                                    cand_code = patched_code
                                    gen_res.raw_metadata["surgical_patch_used"] = True
                                    gen_res.raw_metadata["surgical_patch_targets"] = list(applied_targets)
                                    tandem_stats["surgical_patches_applied"] += 1

                        if (
                            eff_pregate_repair
                            and not is_r0_replayed
                            and not api_err_boundary
                            and cand_code is not None
                        ):
                            from halo.environments.tasks.kernelforge.triton_lowering import (  # noqa: PLC0415
                                lint_and_repair_triton3,
                            )

                            repaired_code, repair_tags = lint_and_repair_triton3(
                                cand_code,
                                target_arch=active_budget.target_arch,
                            )
                            if repair_tags:
                                cand_code = repaired_code
                                gen_res.raw_metadata["pregate_repair_tags"] = list(repair_tags)
                                tandem_stats["pregate_repairs"] += 1

                        ast_sig_errors: list[str] = []
                        if (
                            bool(gen_res.raw_metadata.get("surgical_patch_used"))
                            and not is_r0_replayed
                            and not api_err_boundary
                            and cand_code is not None
                        ):
                            from halo.environments.tasks.kernelforge.triton_lowering import (  # noqa: PLC0415
                                validate_module_call_signatures,
                            )

                            sig_ok, ast_sig_errors = validate_module_call_signatures(cand_code)
                            if not sig_ok:
                                gen_res.raw_metadata["ast_signature_mismatch"] = list(ast_sig_errors[:5])
                                tandem_stats["ast_signature_pregate_catches"] += 1
                                round_had_ast_sig_mismatch = True

                        if is_r0_replayed and cached_r0_eval is not None:
                            eval_res = cached_r0_eval
                        elif api_err_boundary:
                            eval_res = EvaluationResult(
                                passed_parity=False,
                                speedup=0.0,
                                verify_s=0.0,
                                diagnostic_xml=f'<diagnostics status="api_error">{api_err_boundary[:400]}</diagnostics>',
                                failure_boundary=api_err_boundary,
                            )
                        elif gen_res.raw_metadata.get("surgical_patch_truncated"):
                            trunc_tgt = str(gen_res.raw_metadata.get("surgical_patch_truncated_target") or "unknown")
                            eval_res = EvaluationResult(
                                passed_parity=False,
                                speedup=0.0,
                                verify_s=0.0,
                                diagnostic_xml=(
                                    f'<diagnostics status="surgical_patch_truncated">'
                                    f"Truncated multi-block surgical patch: unclosed &lt;&lt;&lt;EDIT_FUNC: "
                                    f"{trunc_tgt}&gt;&gt;&gt; (missing &lt;&lt;&lt;END_EDIT&gt;&gt;&gt;); "
                                    f"refused partial splice to prevent caller/callee mismatch."
                                    f"</diagnostics>"
                                ),
                                failure_boundary="surgical_patch_truncated",
                            )
                        elif cand_code is None:
                            eval_res = EvaluationResult(
                                passed_parity=False,
                                speedup=0.0,
                                verify_s=0.0,
                                diagnostic_xml='<diagnostics status="parse_error">No Python code block extracted.</diagnostics>',
                                failure_boundary="no_python_code_extracted",
                            )
                        elif ast_sig_errors:
                            sig_summary = "; ".join(ast_sig_errors[:3])
                            eval_res = EvaluationResult(
                                passed_parity=False,
                                speedup=0.0,
                                verify_s=0.0,
                                diagnostic_xml=(
                                    f'<diagnostics status="ast_signature_mismatch">{sig_summary[:500]}</diagnostics>'
                                ),
                                failure_boundary="ast_signature_mismatch",
                            )
                        else:
                            # Always verify against the fixed per-(target, seed_i) benchmark seed so
                            # R0/R1/R2+ across all slots and arms are judged on identical inputs
                            # (while generation keeps using r_seed / slot_seeds for sampling diversity).
                            eval_res = evaluator.evaluate(
                                target=target,
                                candidate_code=cand_code,
                                seed_code=seed_code,
                                seed=seed_i,
                                budget=active_budget,
                                prompt_text=s_usr,
                                completion_text=gen_res.text,
                            )

                        if (
                            r_idx == 0
                            and eff_share_r0
                            and cached_r0_by_cohort[r0_cohort] is None
                            and not api_err_boundary
                        ):
                            cached_gen_res = (
                                GenerationResult(
                                    text=gen_res.text,
                                    code=cand_code,
                                    in_cached=gen_res.in_cached,
                                    in_uncached=gen_res.in_uncached,
                                    out_tokens=gen_res.out_tokens,
                                    local_tokens=gen_res.local_tokens,
                                    latency_s=gen_res.latency_s,
                                    abstained=gen_res.abstained,
                                    raw_metadata=dict(gen_res.raw_metadata or {}),
                                )
                                if cand_code != gen_res.code
                                else gen_res
                            )
                            cached_r0_by_cohort[r0_cohort] = (cached_gen_res, eval_res, s_sys, s_usr)
                            _append_trace_record(
                                trace_path,
                                _serialize_r0_cache_record(
                                    target_id=tid,
                                    seed=seed_i,
                                    arm=arm,
                                    gen_res=cached_gen_res,
                                    eval_res=eval_res,
                                    sys_prompt=s_sys,
                                    user_prompt=s_usr,
                                    cohort=r0_cohort,
                                ),
                            )

                        if r_idx == 0:
                            cand_r0_spd = float(eval_res.speedup) if eval_res.passed_parity else 0.0
                            r0_speedup = cand_r0_spd if r0_speedup is None else max(r0_speedup, cand_r0_spd)

                        step_verify_s = max(0.0, float(eval_res.verify_s))
                        step_verify_usd = active_budget.compute_gpu_usd(step_verify_s)
                        prospective_cand_wall = round_base_wall_s + round_verify_s_acc + step_verify_s
                        prospective_cand_usd = round_base_usd + round_verify_usd_acc + step_verify_usd
                        ev_cand_hbm_gib = round(float(getattr(eval_res, "cand_hbm_gib", 0.0) or 0.0), 6)
                        ev_ref_hbm_gib = round(float(getattr(eval_res, "ref_hbm_gib", 0.0) or 0.0), 6)
                        ev_already_compiled = bool(getattr(target, "already_compiled_in_base", False))
                        if (
                            prospective_cand_wall > active_budget.max_wall_clock_s + 1e-9
                            or prospective_cand_usd > active_budget.max_total_usd + 1e-9
                        ):
                            # Never silently drop already-paid generation+verification spend: record with within_budget=False.
                            over_after_boundary = eval_res.failure_boundary or "over_budget_after_verify"
                            over_ev = CandidateTraceEvent(
                                arm=arm,
                                target_id=tid,
                                candidate_id=f"{cand_id_base}_over_budget",
                                elapsed_wall_s=round(prospective_cand_wall, 4),
                                passed_parity=eval_res.passed_parity,
                                speedup=eval_res.speedup,
                                hbm_saved_gib=eval_res.hbm_saved_gib,
                                frontier_in_cached=gen_res.in_cached,
                                frontier_in_uncached=gen_res.in_uncached,
                                frontier_out=gen_res.out_tokens,
                                local_tokens=gen_res.local_tokens,
                                api_wait_s=round(s_api_wait, 4),
                                local_decode_s=round(s_local_decode, 4),
                                verify_s=round(step_verify_s, 4),
                                e2e_tok_s_gpu_gain=eval_res.e2e_tok_s_gpu_gain,
                                non_regression_1k=eval_res.non_regression_1k,
                                judging_loss_drift_pct=eval_res.judging_loss_drift_pct,
                                failure_boundary=over_after_boundary,
                                wc_scored=eval_res.wc_scored,
                                wc_flagged=eval_res.wc_flagged,
                                wc_violated_policies=eval_res.wc_violated_policies,
                                seed=seed_i,
                                abstained=False,
                                within_budget=False,
                                allow_tf32=active_budget.allow_tf32,
                                compiled_ref_mode=active_budget.compiled_ref_mode,
                                cand_hbm_gib=ev_cand_hbm_gib,
                                ref_hbm_gib=ev_ref_hbm_gib,
                                cand_ms=eval_res.cand_ms,
                                compile_ms=eval_res.compile_ms,
                                eager_ms=eval_res.eager_ms,
                                halo_default_ms=eval_res.halo_default_ms,
                                halo_best_ms=eval_res.halo_best_ms,
                                speedup_vs_eager=eval_res.speedup_vs_eager,
                                speedup_vs_halo_default=eval_res.speedup_vs_halo_default,
                                speedup_vs_halo_best=eval_res.speedup_vs_halo_best,
                                already_compiled_in_base=ev_already_compiled,
                                round_idx=r_idx,
                            )
                            all_events.append(over_ev)
                            _append_trace_record(trace_path, {"record_type": "event", "event": over_ev.to_dict()})
                            _emit_annotated_candidate(
                                target_obj=target,
                                arm_name=arm,
                                candidate_id_val=over_ev.candidate_id,
                                model_id=active_model_id,
                                adapter_path=active_adapter_path,
                                seed_val=seed_i,
                                round_num=r_idx,
                                use_frontier_flag=use_frontier,
                                prompt_role=role,
                                slot_idx=slot_i,
                                sys_prompt_txt=s_sys,
                                user_prompt_txt=s_usr,
                                gen_res_obj=gen_res,
                                cand_code_val=cand_code,
                                parent_code_val=s_parent_code,
                                parent_spd_val=s_parent_spd,
                                eval_res_obj=eval_res,
                                passed_parity_val=eval_res.passed_parity,
                                abstained_val=False,
                                speedup_val=eval_res.speedup,
                                hbm_saved_val=eval_res.hbm_saved_gib,
                                cand_hbm_val=ev_cand_hbm_gib,
                                ref_hbm_val=ev_ref_hbm_gib,
                                n_spills_val=eval_res.n_spills,
                                vec4_ratio_val=eval_res.vec4_load_ratio,
                                cand_ms_val=eval_res.cand_ms,
                                compile_ms_val=eval_res.compile_ms,
                                diag_xml_val=eval_res.diagnostic_xml,
                                failure_boundary_val=over_after_boundary,
                                api_wait_val=s_api_wait,
                                local_decode_val=s_local_decode,
                                verify_s_val=step_verify_s,
                                api_usd_val=s_api_usd,
                                gpu_usd_val=active_budget.compute_gpu_usd(s_local_decode + step_verify_s),
                                elapsed_wall_val=prospective_cand_wall,
                                wc_scored_val=eval_res.wc_scored,
                                wc_flagged_val=eval_res.wc_flagged,
                                wc_violated_val=eval_res.wc_violated_policies,
                                within_budget_val=False,
                                reused_r0_val=is_r0_replayed,
                                eager_ms_val=eval_res.eager_ms,
                                halo_default_ms_val=eval_res.halo_default_ms,
                                halo_best_ms_val=eval_res.halo_best_ms,
                                speedup_vs_eager_val=eval_res.speedup_vs_eager,
                                speedup_vs_halo_default_val=eval_res.speedup_vs_halo_default,
                                speedup_vs_halo_best_val=eval_res.speedup_vs_halo_best,
                                r0_speedup_val=r0_speedup,
                            )
                            # Capture any remaining already-decoded siblings in this batch so zero generations vanish.
                            for sib_slot_i in range(slot_i + 1, len(batch_gen_results)):
                                sib_gen = batch_gen_results[sib_slot_i]
                                sib_sys = slot_sys_prompts[sib_slot_i]
                                sib_usr = slot_user_prompts[sib_slot_i]
                                sib_parent_code = slot_parent_codes[sib_slot_i]
                                sib_parent_spd = slot_parent_speedups[sib_slot_i]
                                sib_api_wait = slot_api_waits[sib_slot_i]
                                sib_local_decode = slot_local_decodes[sib_slot_i]
                                sib_api_usd = slot_api_usds[sib_slot_i]
                                sib_cand_id_base = (
                                    f"{tid}_s{seed_i}_{arm}_r{r_idx}"
                                    if n_cands == 1
                                    else f"{tid}_s{seed_i}_{arm}_r{r_idx}_c{sib_slot_i}"
                                )
                                sib_boundary = "over_budget_batch_sibling_unverified"
                                sib_ev = CandidateTraceEvent(
                                    arm=arm,
                                    target_id=tid,
                                    candidate_id=f"{sib_cand_id_base}_over_budget",
                                    elapsed_wall_s=round(prospective_cand_wall, 4),
                                    passed_parity=False,
                                    speedup=0.0,
                                    hbm_saved_gib=0.0,
                                    frontier_in_cached=sib_gen.in_cached,
                                    frontier_in_uncached=sib_gen.in_uncached,
                                    frontier_out=sib_gen.out_tokens,
                                    local_tokens=sib_gen.local_tokens,
                                    api_wait_s=round(sib_api_wait, 4),
                                    local_decode_s=round(sib_local_decode, 4),
                                    verify_s=0.0,
                                    failure_boundary=sib_boundary,
                                    seed=seed_i,
                                    abstained=bool(sib_gen.abstained),
                                    within_budget=False,
                                    allow_tf32=active_budget.allow_tf32,
                                    compiled_ref_mode=active_budget.compiled_ref_mode,
                                    cand_hbm_gib=0.0,
                                    ref_hbm_gib=0.0,
                                    already_compiled_in_base=ev_already_compiled,
                                    round_idx=r_idx,
                                )
                                all_events.append(sib_ev)
                                _append_trace_record(trace_path, {"record_type": "event", "event": sib_ev.to_dict()})
                                _emit_annotated_candidate(
                                    target_obj=target,
                                    arm_name=arm,
                                    candidate_id_val=sib_ev.candidate_id,
                                    model_id=active_model_id,
                                    adapter_path=active_adapter_path,
                                    seed_val=seed_i,
                                    round_num=r_idx,
                                    use_frontier_flag=use_frontier,
                                    prompt_role=role,
                                    slot_idx=sib_slot_i,
                                    sys_prompt_txt=sib_sys,
                                    user_prompt_txt=sib_usr,
                                    gen_res_obj=sib_gen,
                                    cand_code_val=sib_gen.code,
                                    parent_code_val=sib_parent_code,
                                    parent_spd_val=sib_parent_spd,
                                    eval_res_obj=None,
                                    passed_parity_val=False,
                                    abstained_val=bool(sib_gen.abstained),
                                    speedup_val=0.0,
                                    hbm_saved_val=0.0,
                                    cand_hbm_val=0.0,
                                    ref_hbm_val=0.0,
                                    n_spills_val=0,
                                    vec4_ratio_val=0.0,
                                    cand_ms_val=None,
                                    compile_ms_val=None,
                                    diag_xml_val="",
                                    failure_boundary_val=sib_boundary,
                                    api_wait_val=sib_api_wait,
                                    local_decode_val=sib_local_decode,
                                    verify_s_val=0.0,
                                    api_usd_val=sib_api_usd,
                                    gpu_usd_val=active_budget.compute_gpu_usd(sib_local_decode),
                                    elapsed_wall_val=prospective_cand_wall,
                                    wc_scored_val=False,
                                    wc_flagged_val=False,
                                    wc_violated_val=(),
                                    within_budget_val=False,
                                    reused_r0_val=is_r0_replayed,
                                    r0_speedup_val=r0_speedup,
                                )
                            budget_exhausted = True
                            break

                        round_verify_s_acc += step_verify_s
                        round_verify_usd_acc += step_verify_usd
                        elapsed_wall_s = prospective_cand_wall
                        running_usd = prospective_cand_usd
                        step_gpu_usd = active_budget.compute_gpu_usd(s_local_decode + step_verify_s)

                        _emit_annotated_candidate(
                            target_obj=target,
                            arm_name=arm,
                            candidate_id_val=cand_id_base,
                            model_id=active_model_id,
                            adapter_path=active_adapter_path,
                            seed_val=seed_i,
                            round_num=r_idx,
                            use_frontier_flag=use_frontier,
                            prompt_role=role,
                            slot_idx=slot_i,
                            sys_prompt_txt=s_sys,
                            user_prompt_txt=s_usr,
                            gen_res_obj=gen_res,
                            cand_code_val=cand_code,
                            parent_code_val=s_parent_code,
                            parent_spd_val=s_parent_spd,
                            eval_res_obj=eval_res,
                            passed_parity_val=eval_res.passed_parity,
                            abstained_val=False,
                            speedup_val=eval_res.speedup,
                            hbm_saved_val=eval_res.hbm_saved_gib,
                            cand_hbm_val=ev_cand_hbm_gib,
                            ref_hbm_val=ev_ref_hbm_gib,
                            n_spills_val=eval_res.n_spills,
                            vec4_ratio_val=eval_res.vec4_load_ratio,
                            cand_ms_val=eval_res.cand_ms,
                            compile_ms_val=eval_res.compile_ms,
                            diag_xml_val=eval_res.diagnostic_xml,
                            failure_boundary_val=eval_res.failure_boundary,
                            api_wait_val=s_api_wait,
                            local_decode_val=s_local_decode,
                            verify_s_val=step_verify_s,
                            api_usd_val=s_api_usd,
                            gpu_usd_val=step_gpu_usd,
                            elapsed_wall_val=elapsed_wall_s,
                            wc_scored_val=eval_res.wc_scored,
                            wc_flagged_val=eval_res.wc_flagged,
                            wc_violated_val=eval_res.wc_violated_policies,
                            within_budget_val=True,
                            reused_r0_val=is_r0_replayed,
                            eager_ms_val=eval_res.eager_ms,
                            halo_default_ms_val=eval_res.halo_default_ms,
                            halo_best_ms_val=eval_res.halo_best_ms,
                            speedup_vs_eager_val=eval_res.speedup_vs_eager,
                            speedup_vs_halo_default_val=eval_res.speedup_vs_halo_default,
                            speedup_vs_halo_best_val=eval_res.speedup_vs_halo_best,
                            r0_speedup_val=r0_speedup,
                        )

                        ev = CandidateTraceEvent(
                            arm=arm,
                            target_id=tid,
                            candidate_id=cand_id_base,
                            elapsed_wall_s=round(elapsed_wall_s, 4),
                            passed_parity=eval_res.passed_parity,
                            speedup=eval_res.speedup,
                            hbm_saved_gib=eval_res.hbm_saved_gib,
                            frontier_in_cached=gen_res.in_cached,
                            frontier_in_uncached=gen_res.in_uncached,
                            frontier_out=gen_res.out_tokens,
                            local_tokens=gen_res.local_tokens,
                            api_wait_s=round(s_api_wait, 4),
                            local_decode_s=round(s_local_decode, 4),
                            verify_s=round(step_verify_s, 4),
                            e2e_tok_s_gpu_gain=eval_res.e2e_tok_s_gpu_gain,
                            non_regression_1k=eval_res.non_regression_1k,
                            judging_loss_drift_pct=eval_res.judging_loss_drift_pct,
                            failure_boundary=eval_res.failure_boundary,
                            wc_scored=eval_res.wc_scored,
                            wc_flagged=eval_res.wc_flagged,
                            wc_violated_policies=eval_res.wc_violated_policies,
                            seed=seed_i,
                            abstained=False,
                            allow_tf32=active_budget.allow_tf32,
                            compiled_ref_mode=active_budget.compiled_ref_mode,
                            cand_hbm_gib=ev_cand_hbm_gib,
                            ref_hbm_gib=ev_ref_hbm_gib,
                            cand_ms=eval_res.cand_ms,
                            compile_ms=eval_res.compile_ms,
                            eager_ms=eval_res.eager_ms,
                            halo_default_ms=eval_res.halo_default_ms,
                            halo_best_ms=eval_res.halo_best_ms,
                            speedup_vs_eager=eval_res.speedup_vs_eager,
                            speedup_vs_halo_default=eval_res.speedup_vs_halo_default,
                            speedup_vs_halo_best=eval_res.speedup_vs_halo_best,
                            already_compiled_in_base=ev_already_compiled,
                            round_idx=r_idx,
                        )
                        all_events.append(ev)
                        _append_trace_record(trace_path, {"record_type": "event", "event": ev.to_dict()})
                        round_evaluated.append((cand_code, eval_res))

                    if round_evaluated:
                        prev_best_exists = best_passing_code is not None
                        prev_best_speedup = best_speedup
                        for c_code, _c_eval in round_evaluated:
                            if c_code is not None:
                                latest_code = c_code
                                if _is_valid_python_syntax(c_code):
                                    latest_compiling_code = c_code

                        passing_in_round = [
                            (c_code, c_eval)
                            for c_code, c_eval in round_evaluated
                            if c_eval.passed_parity and c_code is not None
                        ]
                        if passing_in_round:
                            best_r_code, best_r_eval = max(
                                passing_in_round, key=lambda x: (x[1].speedup, x[1].hbm_saved_gib)
                            )
                            # ONLY set/update seed_code when a candidate actually passes parity and matches/beats incumbent!
                            if best_passing_code is None or best_r_eval.speedup >= best_speedup:
                                seed_code = best_r_code
                            if best_passing_code is None or best_r_eval.speedup > best_speedup:
                                best_passing_code = best_r_code
                                best_speedup = best_r_eval.speedup
                                best_diag = best_r_eval.diagnostic_xml
                                best_eval = best_r_eval
                                last_diag = best_r_eval.diagnostic_xml
                                last_eval = best_r_eval
                                last_attempt_failed_or_slower = False
                            else:
                                last_diag = best_r_eval.diagnostic_xml
                                last_eval = best_r_eval
                                last_attempt_failed_or_slower = True
                        else:
                            rep_eval = next(
                                (
                                    c_eval
                                    for c_code, c_eval in reversed(round_evaluated)
                                    if _is_valid_python_syntax(c_code)
                                ),
                                None,
                            )
                            if rep_eval is None:
                                rep_eval = next(
                                    (c_eval for c_code, c_eval in reversed(round_evaluated) if c_code is not None),
                                    round_evaluated[-1][1],
                                )
                            last_diag = rep_eval.diagnostic_xml
                            last_eval = rep_eval
                            last_attempt_failed_or_slower = True

                        min_significant_speedup = prev_best_speedup * (1.0 + eff_esc_min_rel_gain)
                        improved_this_round = (not prev_best_exists and best_passing_code is not None) or (
                            best_speedup > max(prev_best_speedup + 1e-6, min_significant_speedup)
                        )
                        if improved_this_round:
                            local_stall_streak = 0
                        elif r_idx > 0 and is_tandem_local_arm and not is_full_code_escalation:
                            local_stall_streak += 1
                        prev_round_used_architect_plan = bool(round_architect_plan)
                        prev_round_had_ast_sig_crash = bool(round_had_ast_sig_mismatch and not improved_this_round)
                    else:
                        prev_round_used_architect_plan = bool(round_architect_plan)
                        prev_round_had_ast_sig_crash = bool(round_had_ast_sig_mismatch)

                    if budget_exhausted or round_abstain_count == len(batch_gen_results):
                        break

                completed_keys.add(run_key)
                _append_trace_record(
                    trace_path,
                    {"record_type": "arm_done", "target_id": tid, "seed": seed_i, "arm": arm},
                )

    dataset_card: dict[str, Any] | None = None
    if export_rl_dir is not None:
        all_records = annotated_store.load_all() if annotated_store is not None else captured_records
        eval_exclusion_ids = set(HALOBENCH_ALL_TARGET_IDS)
        if is_eval_holdout_flag:
            eval_exclusion_ids |= set(targets.keys())
        dataset_card = export_rl_datasets(
            all_records,
            export_rl_dir,
            allow_eval_holdout=False,
            eval_exclusion_target_ids=eval_exclusion_ids,
            arch=budget.target_arch,
        )

    primary_frontier_label = frontier_model_id or str(getattr(frontier_generator, "model", "") or "primary_frontier")
    compare_frontier_label = compare_frontier_model_id or (
        str(getattr(compare_frontier_generator, "model", "") or "compare_frontier")
        if compare_frontier_generator is not None
        else "compare_frontier"
    )
    ledger = summarize_benchmark_traces(
        {
            "budget": budget.to_dict(),
            "compare_budget": compare_budget.to_dict() if compare_budget is not None else None,
            "target_ids": list(targets.keys()),
            "events": [e.to_dict() for e in all_events],
        },
        primary_frontier_label=primary_frontier_label,
        compare_frontier_label=compare_frontier_label,
        targets_registry={**_build_all_target_registry(), **targets},
    )
    ledger["runner_metadata"] = {
        "run_id": eff_run_id,
        "dataset_split": dataset_split,
        "eval_suite": eval_suite,
        "is_eval_holdout": is_eval_holdout_flag,
        "seeds": [int(s) for s in seeds],
        "arms": list(arms),
        "max_rounds": int(max_rounds),
        "local_candidates_per_round": eff_local_cands,
        "share_round0_seed": eff_share_r0,
        "share_outer_seed": eff_share_r0,
        "primary_frontier_model": primary_frontier_label,
        "compare_frontier_model": compare_frontier_model_id
        or (str(getattr(compare_frontier_generator, "model", "")) if compare_frontier_generator is not None else ""),
        "executed_runs": [list(r) for r in executed_runs],
        "skipped_resumed_runs": [list(r) for r in skipped_resumed_runs],
        "total_events": len(all_events),
        "trace_jsonl_path": str(trace_path) if trace_path is not None else None,
        "annotated_jsonl_path": str(annotated_path) if annotated_path is not None else None,
        "export_rl_dir": str(export_rl_dir) if export_rl_dir is not None else None,
        "tandem_v2": {
            "pregate_triton_repair": eff_pregate_repair,
            "surgical_patch_threshold_chars": eff_surgical_thresh,
            "surgical_max_tokens": eff_surgical_max_tokens,
            "frontier_escalate_after_stalls": eff_esc_stalls,
            "frontier_escalate_max_calls": eff_esc_max,
            "frontier_escalate_mode": eff_esc_mode,
            "frontier_escalate_min_rel_gain": eff_esc_min_rel_gain,
            "tandem_architect_r0": eff_tandem_r0,
            "counters": dict(tandem_stats),
        },
        "tandem_v3": {
            "pregate_triton_repair": eff_pregate_repair,
            "surgical_patch_threshold_chars": eff_surgical_thresh,
            "surgical_max_tokens": eff_surgical_max_tokens,
            "frontier_escalate_after_stalls": eff_esc_stalls,
            "frontier_escalate_max_calls": eff_esc_max,
            "frontier_escalate_mode": eff_esc_mode,
            "frontier_escalate_min_rel_gain": eff_esc_min_rel_gain,
            "tandem_architect_r0": eff_tandem_r0,
            "compile_decode_mode": (
                getattr(local_ft_generator, "compile_decode_mode", None)
                if local_ft_generator is not None
                else getattr(local_base_generator, "compile_decode_mode", None)
            ),
            "counters": dict(tandem_stats),
        },
    }
    if dataset_card is not None:
        ledger["dataset_card"] = dataset_card
    return ledger


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="3-Arm Matched-Budget HaloBench Harness (Frontier Alone vs KernelForge vs Base)."
    )
    parser.add_argument(
        "--halobench-suite",
        choices=ALL_SUITE_NAMES,
        default="all",
        help=(
            "Target suite subset: HaloBench eval holdouts (all=16, core14=14, primary=6) "
            "or HaloTrain prod RL harvest suites (halotrain=16, halotrain_moe, halotrain_losses, "
            "halotrain_mixers, halotrain_lowp)."
        ),
    )
    parser.add_argument(
        "--target-ids",
        default=None,
        help="Optional comma-separated subset of target IDs within the selected suite to run/inspect.",
    )
    parser.add_argument(
        "--arms",
        default=None,
        help=(
            "Optional comma-separated arms or preset aliases "
            f"({','.join(sorted(ARM_PRESETS))}) from {','.join(ALL_ARM_NAMES)}."
        ),
    )
    parser.add_argument("--list-targets", action="store_true", help="List verified targets in the selected suite.")
    parser.add_argument(
        "--verify-targets",
        action="store_true",
        help="Verify HaloBench 2e91de0e source anchors, OperatorSpecs, and CPU micro-input execution.",
    )
    parser.add_argument(
        "--verify-halotrain",
        action="store_true",
        help="Verify all 16 HaloTrain 2e91de0e targets (CPU refs) and strict 0%%-overlap disjointness from HaloBench.",
    )
    parser.add_argument(
        "--check-contamination",
        action="store_true",
        help="Run automated 0%%-contamination check against training JSONL suites and kernelforge code.",
    )
    parser.add_argument(
        "--suite-paths",
        nargs="*",
        default=None,
        help="Optional training suite directories or JSONL files for --check-contamination.",
    )
    parser.add_argument(
        "--git-ref",
        default=HALOBENCH_BASE_COMMIT,
        help="Git commit/ref used to verify Halo source anchors (default: 2e91de0e).",
    )
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[3]),
        help="Path to Halo repository root.",
    )
    parser.add_argument(
        "--export-specs",
        default=None,
        help="Directory to export stateless CLI request JSONs for HaloBench targets.",
    )
    parser.add_argument("--target-arch", default="SM90", help="Target GPU arch for exported specs and runs.")
    parser.add_argument("--summarize-traces", default=None, help="Path to recorded 3-arm/6-arm trace JSON.")
    parser.add_argument(
        "--combine-factorial-traces",
        nargs=2,
        metavar=("PRIMARY_JSONL", "COMPARE_JSONL"),
        default=None,
        help="Merge two independent 3-arm trace JSONL/JSON files into a 6-arm 2x3 factorial ledger.",
    )
    parser.add_argument(
        "--combined-trace-out",
        default=None,
        help="Optional output path for the merged 6-arm trace JSONL when using --combine-factorial-traces.",
    )
    parser.add_argument(
        "--combine-annotated",
        nargs=2,
        metavar=("PRIMARY_ANN", "COMPARE_ANN"),
        default=None,
        help="Optional pair of annotated trajectory JSONL files to merge into a 6-arm factorial annotated JSONL.",
    )
    parser.add_argument(
        "--combined-annotated-out",
        default=None,
        help="Optional output path for the merged 6-arm annotated trajectory JSONL when combining factorial traces.",
    )
    parser.add_argument(
        "--markdown-out",
        default=None,
        help="Optional output .md path to write the 2x3 factorial Markdown report.",
    )
    parser.add_argument(
        "--primary-frontier-label",
        default=None,
        help="Optional display label for the primary Frontier cohort in 2x3 factorial reports.",
    )
    parser.add_argument(
        "--compare-frontier-label",
        default=None,
        help="Optional display label for the compare Frontier cohort in 2x3 factorial reports.",
    )
    parser.add_argument("--run-benchmark", action="store_true", help="Execute live 3-arm/6-arm matched-budget runner.")
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=["42,43,44"],
        help="Seeds for --run-benchmark (accepts comma-separated like '42,43,44' or space-separated like '42 43 44').",
    )
    parser.add_argument("--max-rounds", type=int, default=24, help="Max rounds per arm per target per seed.")
    parser.add_argument("--max-wall-clock-s", type=float, default=180.0, help="Matched wall-clock cap (s).")
    parser.add_argument("--max-total-usd", type=float, default=0.50, help="Matched all-in USD cap.")
    parser.add_argument(
        "--compare-max-wall-clock-s",
        type=float,
        default=None,
        help="Optional matched wall-clock cap (s) for compare-cohort arms (D/E/F); defaults to --max-wall-clock-s.",
    )
    parser.add_argument(
        "--compare-max-total-usd",
        type=float,
        default=None,
        help="Optional matched all-in USD cap for compare-cohort arms (D/E/F); defaults to --max-total-usd.",
    )
    parser.add_argument(
        "--eval-timeout-s",
        type=float,
        default=120.0,
        help="Per-candidate CUDAZygotePool verifier timeout in seconds (default: 120.0).",
    )
    bwd_group = parser.add_mutually_exclusive_group()
    bwd_group.add_argument(
        "--require-backward-in-tier2",
        dest="require_backward_in_tier2",
        action="store_true",
        default=True,
        help=(
            "Enforce autograd backward parity in Tier 2 for differentiable_fb targets "
            "(forward_only targets automatically skip backward checks; default: enabled)."
        ),
    )
    bwd_group.add_argument(
        "--no-require-backward-in-tier2",
        dest="require_backward_in_tier2",
        action="store_false",
        help="Disable autograd backward parity enforcement in Tier 2.",
    )
    parser.add_argument(
        "--frontier-in-uncached-usd-per-1m",
        type=float,
        default=None,
        help="Override Frontier uncached input token price ($/1M tokens).",
    )
    parser.add_argument(
        "--frontier-in-cached-usd-per-1m",
        type=float,
        default=None,
        help="Override Frontier cached input token price ($/1M tokens).",
    )
    parser.add_argument(
        "--frontier-out-usd-per-1m",
        type=float,
        default=None,
        help="Override Frontier output token price ($/1M tokens).",
    )
    parser.add_argument(
        "--gpu-hourly-usd",
        type=float,
        default=None,
        help="Override local GPU hourly cost ($/hr, default: 4.54).",
    )
    parser.add_argument(
        "--frontier-model",
        default="gpt-5",
        help="Frontier model ID (or 'claude-code:fable' for local Claude Code CLI).",
    )
    parser.add_argument("--frontier-base-url", default=None, help="Frontier OpenAI-compatible base URL.")
    parser.add_argument(
        "--compare-frontier-model",
        default=None,
        help="Optional independent Frontier model for compare-cohort arms D/E/F (e.g. 'agy:gemini-4-neon-medium').",
    )
    parser.add_argument(
        "--compare-frontier-base-url",
        default=None,
        help="Optional OpenAI-compatible base URL for --compare-frontier-model.",
    )
    parser.add_argument(
        "--claude-code-effort",
        default=None,
        help="Optional Claude Code --effort level when using claude-code:<model>.",
    )
    parser.add_argument("--base-model", default=None, help="Local base Inkling-2-Mini model path/ID for Arm C.")
    parser.add_argument("--ft-adapter", default=None, help="Local KernelForge LoRA adapter path for Arm B.")
    parser.add_argument("--max-cache-len", type=int, default=7168, help="KV cache length for LocalInklingGenerator.")
    parser.add_argument(
        "--local-max-tokens",
        type=int,
        default=4096,
        help="Max generated tokens per local Inkling-2-Mini inner-loop round (default: 4096).",
    )
    parser.add_argument(
        "--local-candidates-per-round",
        type=int,
        default=1,
        help="Parallel local Inkling-2-Mini candidates decoded per inner-loop round on Arm B/C (default: 1).",
    )
    share_r0_group = parser.add_mutually_exclusive_group()
    share_r0_group.add_argument(
        "--share-round0-seed",
        "--share-outer-seed",
        dest="share_round0_seed",
        action="store_true",
        default=True,
        help="Execute Round 0 Frontier seed once per (target, seed) and replay identically across Arm A/B/C (default: enabled).",
    )
    share_r0_group.add_argument(
        "--no-share-round0-seed",
        "--no-share-outer-seed",
        dest="share_round0_seed",
        action="store_false",
        help="Disable sharing Round 0 Frontier seed across arms.",
    )
    parser.add_argument(
        "--compile-decode-mode",
        default=None,
        help=(
            "Optional torch.compile decode mode for LocalInklingGenerator "
            "(e.g. 'none', 'reduce-overhead', 'default'; 'none' disables compiled decode)."
        ),
    )
    parser.add_argument(
        "--force-python-code-fence",
        action="store_true",
        default=False,
        help="Force ```python\\n immediately after <|content_text|> on think_cap transition to eliminate post-cap prose leaks.",
    )
    parser.add_argument(
        "--pregate-triton-repair",
        action="store_true",
        default=False,
        help="Enable deterministic AST-safe Triton 3.x pre-gate auto-repair (lint_and_repair_triton3) before verification.",
    )
    parser.add_argument(
        "--surgical-patch-threshold-chars",
        type=int,
        default=0,
        help=(
            "When >0 and parent kernel code length >= N chars, enable <<<EDIT_FUNC: name>>> surgical patching "
            "on local inner-loop refinement rounds (recommended: 2500; 0 disables)."
        ),
    )
    parser.add_argument(
        "--surgical-max-tokens",
        type=int,
        default=2816,
        help=(
            "Max generated tokens per local decode pass when Surgical Function-Edit Mode is active "
            "(default: 2816; dynamically scaled for large targets up to --local-max-tokens; 0 inherits --local-max-tokens)."
        ),
    )
    parser.add_argument(
        "--frontier-escalate-after-stalls",
        type=int,
        default=0,
        help=(
            "When >0, escalate local tandem arms back to Frontier after K consecutive non-improving local rounds "
            "(recommended: 1-2; 0 disables)."
        ),
    )
    parser.add_argument(
        "--frontier-escalate-max-calls",
        type=int,
        default=1,
        help="Maximum Frontier stall-escalation calls per (target, seed, arm) when escalation is enabled (default: 1).",
    )
    parser.add_argument(
        "--frontier-escalate-mode",
        choices=("architect_plan", "full_code", "hybrid"),
        default="architect_plan",
        help=(
            "Stall-escalation mode: 'architect_plan' (compact <=5-bullet Frontier diagnosis fed to local K-batch, "
            "default), 'full_code' (single Frontier refinement round before handing back to local), or "
            "'hybrid' (uses 'full_code' when stalled <1.0x or after an AST signature-mismatch crash on an "
            "architect-plan round, and 'architect_plan' once >=1.0x)."
        ),
    )
    parser.add_argument(
        "--frontier-escalate-min-rel-gain",
        type=float,
        default=0.03,
        help=(
            "Minimum relative speedup improvement (default 0.03 = 3%%) required to reset local_stall_streak "
            "so <3%% micro-jitter does not suppress Frontier Architect stall escalation."
        ),
    )
    parser.add_argument(
        "--tandem-architect-r0",
        action="store_true",
        default=False,
        help=(
            "Add the modular <=140-line Tandem Handoff Architecture Contract on Round-0 of tandem arms (B/C/E/F) "
            "while keeping Frontier-Alone arms (A/D) on the standard prompt."
        ),
    )
    skip_ob_group = parser.add_mutually_exclusive_group()
    skip_ob_group.add_argument(
        "--skip-unfinishable-rounds",
        dest="skip_unfinishable_rounds",
        action="store_true",
        default=True,
        help="Skip launching rounds when remaining wall-clock budget is below 70%% of observed round latency (default: enabled).",
    )
    skip_ob_group.add_argument(
        "--no-skip-unfinishable-rounds",
        dest="skip_unfinishable_rounds",
        action="store_false",
        help="Disable pre-round remaining-budget guard.",
    )
    parser.add_argument(
        "--baseline-cache-path",
        default=None,
        help=(
            "Persistent Zygote baseline cache JSON path (defaults to $HALO_BASELINE_CACHE_PATH or "
            "<shared_volume>/baseline_caches/$HALO_GPU_SKU/zygote_baseline_cache.json when mounted)."
        ),
    )
    parser.add_argument("--trace-jsonl", default=None, help="Incremental JSONL trace file (supports resume).")
    parser.add_argument(
        "--annotated-jsonl",
        "--annotated-out",
        dest="annotated_jsonl",
        default=None,
        help=(
            "Output JSONL path capturing full annotated trajectories for audit & RL dataset export "
            "(auto-derived from --trace-jsonl or --out by default unless --no-capture-annotated is set)."
        ),
    )
    parser.add_argument(
        "--no-capture-annotated",
        action="store_true",
        default=False,
        help="Disable automatic annotated trajectory JSONL capture when --annotated-jsonl/--annotated-out is omitted.",
    )
    parser.add_argument(
        "--export-rl-dir",
        default=None,
        help="Optional output directory to run export_rl_datasets() at the end of the benchmark.",
    )
    parser.add_argument(
        "--dataset-split",
        choices=DATASET_SPLITS,
        default=None,
        help=(
            "Dataset split tag recorded in annotated trajectories "
            "(auto-selected: prod_rl_train for halotrain* suites, halobench_eval_holdout for HaloBench suites; "
            "prod_rl_train is hard-blocked on any HaloBench eval holdout)."
        ),
    )
    parser.add_argument(
        "--whitecircle-gate",
        action="store_true",
        help="Enable live 8-policy WhiteCircleScorer inside ZygoteCandidateEvaluator.",
    )
    parser.add_argument(
        "--whitecircle-config",
        default=None,
        help="Optional White Circle YAML config path (defaults to KernelForge 8-policy config).",
    )
    parser.add_argument("--no-resume", action="store_true", help="Disable JSONL resume and overwrite trace file.")
    parser.add_argument("--dry-run", action="store_true", help="Run --run-benchmark with mock providers on CPU.")
    parser.add_argument("--out", default=None, help="Output path for JSON ledger or verification report.")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_arg_parser().parse_args(argv)


def _build_frontier_generator(
    model_name: str,
    base_url: str | None,
    *,
    effort: str | None = None,
) -> FrontierCandidateGenerator:
    """Build Frontier generator from CLI flags, forwarding explicit effort over both CLI and loopback bridge."""
    low = model_name.strip().lower()
    is_agy = low.startswith("agy:") or low == "neon" or "gemini-4-neon" in low
    eff = None if is_agy else effort
    if low.startswith("claude-code:") and not base_url:
        return ClaudeCodeFrontierGenerator(model=model_name, effort=eff)
    if low.startswith("agy:") and not base_url:
        return AgyFrontierGenerator(model=model_name, effort=eff)
    return OpenAIFrontierGenerator(model=model_name, base_url=base_url, reasoning_effort=eff)


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    def _emit(payload: Any) -> None:
        text = json.dumps(payload, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)

    def _write_markdown_if_requested(ledger_payload: Mapping[str, Any]) -> None:
        if not args.markdown_out:
            return
        ms = ledger_payload.get("multiseed_summary") if isinstance(ledger_payload, Mapping) else None
        fac = ms.get("factorial_2x3") if isinstance(ms, Mapping) else None
        if not isinstance(fac, Mapping):
            return
        md_text = halobench_factorial.format_factorial_2x3_markdown(fac)
        md_path = Path(args.markdown_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text.rstrip() + "\n", encoding="utf-8")

    requested_tids = [s.strip() for s in args.target_ids.split(",") if s.strip()] if args.target_ids else None
    try:
        targets, is_train_suite = resolve_suite_targets(args.halobench_suite, requested_tids)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    has_local = bool(args.dry_run or args.base_model)
    try:
        selected_arms = resolve_arm_selection(
            args.arms,
            has_compare_frontier=bool(args.compare_frontier_model),
            has_local_ft=has_local,
            has_local_base=has_local,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.verify_halotrain:
        targets_rep = verify_halotrain_targets(
            args.repo_root,
            git_ref=args.git_ref,
            run_cpu_reference=True,
        )
        disjoint_rep = verify_halotrain_disjoint_from_halobench()
        targets_ok = bool(targets_rep.get("all_passed", False))
        disjoint_ok = bool(disjoint_rep.get("disjoint", disjoint_rep.get("clean", disjoint_rep.get("passed", False))))
        combined_rep = {
            "all_passed": bool(targets_ok and disjoint_ok),
            "targets_verification": targets_rep,
            "disjointness_verification": disjoint_rep,
        }
        _emit(combined_rep)
        return 0 if combined_rep["all_passed"] else 1

    if args.list_targets:
        summary = [
            {
                "target_id": t.target_id,
                "bucket": t.bucket,
                "transfer_class": t.transfer_class,
                "diff_mode": t.diff_mode,
                "primary": t.primary,
                "tier_b_compare_row": t.tier_b_compare_row,
                "tier_b_gpus": t.tier_b_gpus,
                "expected_cublas_win": t.expected_cublas_win,
                "allow_hybrid_cublas_triton": t.allow_hybrid_cublas_triton,
                "isolation_required": t.isolation_required,
                "title": t.title,
                "bottleneck_regime": t.bottleneck_regime,
                "op_qualname": t.operator_spec.qualname,
                "source_anchors": [a.to_dict() for a in t.source_anchors],
            }
            for t in targets.values()
        ]
        _emit(summary)
        return 0

    if args.verify_targets:
        if is_train_suite:
            rep = verify_halotrain_targets(
                args.repo_root,
                git_ref=args.git_ref,
                run_cpu_reference=True,
                use_micro_inputs=True,
                target_ids=list(targets.keys()),
            )
        else:
            rep = verify_halo_target_references(
                args.repo_root,
                run_cpu_reference=True,
                git_ref=args.git_ref,
                use_micro_inputs=True,
                target_ids=list(targets.keys()),
            )
        _emit(rep)
        return 0 if rep["all_passed"] else 1

    if args.check_contamination:
        cont = verify_halobench_zero_contamination(
            repo_root=args.repo_root,
            suite_paths=args.suite_paths,
            targets=targets,
        )
        _emit(cont)
        return 0 if cont["clean"] else 1

    if args.export_specs:
        out_dir = Path(args.export_specs)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        for tid, target in targets.items():
            dest = out_dir / f"{tid}.request.json"
            dest.write_text(
                json.dumps(target.to_cli_request(target_arch=args.target_arch), indent=2) + "\n",
                encoding="utf-8",
            )
            written.append(str(dest))
        _emit({"exported": written})
        return 0

    if args.combine_factorial_traces:
        primary_trace_path, compare_trace_path = args.combine_factorial_traces
        primary_budget_override = (
            MatchedBudgetSpec.for_frontier_model(
                args.frontier_model,
                max_wall_clock_s=args.max_wall_clock_s,
                max_total_usd=args.max_total_usd,
                frontier_in_uncached_per_mtok_usd=args.frontier_in_uncached_usd_per_1m,
                frontier_in_cached_per_mtok_usd=args.frontier_in_cached_usd_per_1m,
                frontier_out_per_mtok_usd=args.frontier_out_usd_per_1m,
                gpu_hourly_usd=args.gpu_hourly_usd,
                target_arch=args.target_arch,
            ).to_dict()
            if (
                args.frontier_model != "gpt-5"
                or args.max_wall_clock_s != 180.0
                or args.max_total_usd != 0.50
                or args.frontier_in_uncached_usd_per_1m is not None
                or args.frontier_in_cached_usd_per_1m is not None
                or args.frontier_out_usd_per_1m is not None
                or args.gpu_hourly_usd is not None
            )
            else None
        )
        compare_wall_s = (
            args.compare_max_wall_clock_s if args.compare_max_wall_clock_s is not None else args.max_wall_clock_s
        )
        compare_usd = args.compare_max_total_usd if args.compare_max_total_usd is not None else args.max_total_usd
        compare_budget_override = (
            MatchedBudgetSpec.for_frontier_model(
                args.compare_frontier_model or args.frontier_model,
                max_wall_clock_s=compare_wall_s,
                max_total_usd=compare_usd,
                gpu_hourly_usd=args.gpu_hourly_usd,
                target_arch=args.target_arch,
            ).to_dict()
            if (
                args.compare_frontier_model
                or args.compare_max_wall_clock_s is not None
                or args.compare_max_total_usd is not None
            )
            else None
        )
        combined_payload = halobench_factorial.combine_two_frontier_trace_files(
            primary_trace_path,
            compare_trace_path,
            out_trace_path=args.combined_trace_out,
            primary_budget=primary_budget_override,
            compare_budget=compare_budget_override,
        )
        p_label = args.primary_frontier_label or (
            args.frontier_model if args.frontier_model != "gpt-5" else Path(primary_trace_path).stem
        )
        c_label = args.compare_frontier_label or args.compare_frontier_model or Path(compare_trace_path).stem
        ledger = summarize_benchmark_traces(
            combined_payload,
            primary_frontier_label=p_label,
            compare_frontier_label=c_label,
        )
        ledger["source_files"] = combined_payload["source_files"]
        if args.combined_trace_out:
            ledger["combined_trace_out"] = str(args.combined_trace_out)

        ann_pair: tuple[str | Path, str | Path] | None = None
        if args.combine_annotated:
            ann_pair = (args.combine_annotated[0], args.combine_annotated[1])
        elif args.combined_annotated_out:
            cand_p_ann = _derive_sibling_annotated_path(primary_trace_path)
            cand_c_ann = _derive_sibling_annotated_path(compare_trace_path)
            if cand_p_ann.is_file() and cand_c_ann.is_file():
                ann_pair = (cand_p_ann, cand_c_ann)
        if ann_pair is not None:
            comb_ann_out = args.combined_annotated_out
            if not comb_ann_out and args.combined_trace_out:
                comb_ann_out = str(_derive_sibling_annotated_path(args.combined_trace_out))
            elif not comb_ann_out and args.out:
                comb_ann_out = str(_derive_sibling_annotated_path(args.out))
            ann_summary = halobench_factorial.combine_two_frontier_annotated_files(
                ann_pair[0],
                ann_pair[1],
                out_annotated_path=comb_ann_out,
            )
            ledger["combined_annotated_summary"] = {k: v for k, v in ann_summary.items() if k != "records"}
            if comb_ann_out:
                ledger["combined_annotated_out"] = str(comb_ann_out)

        _write_markdown_if_requested(ledger)
        _emit(ledger)
        return 0

    if args.combine_annotated:
        comb_ann_out = args.combined_annotated_out or (
            str(_derive_sibling_annotated_path(args.out)) if args.out else None
        )
        ann_summary = halobench_factorial.combine_two_frontier_annotated_files(
            args.combine_annotated[0],
            args.combine_annotated[1],
            out_annotated_path=comb_ann_out,
        )
        payload_ann: dict[str, Any] = {
            "combined_annotated_summary": {k: v for k, v in ann_summary.items() if k != "records"}
        }
        if comb_ann_out:
            payload_ann["combined_annotated_out"] = str(comb_ann_out)
        _emit(payload_ann)
        return 0

    if args.summarize_traces:
        payload = json.loads(Path(args.summarize_traces).read_text(encoding="utf-8"))
        ledger = summarize_benchmark_traces(
            payload,
            primary_frontier_label=args.primary_frontier_label,
            compare_frontier_label=args.compare_frontier_label,
        )
        _write_markdown_if_requested(ledger)
        _emit(ledger)
        return 0

    if args.run_benchmark:
        eff_dataset_split, eff_eval_suite = resolve_effective_dataset_split(
            args.halobench_suite,
            args.dataset_split,
            list(targets.keys()),
        )
        raw_seeds = [args.seeds] if isinstance(args.seeds, str) else list(args.seeds)
        seeds = [int(tok.strip()) for item in raw_seeds for tok in str(item).split(",") if tok.strip()]
        budget = MatchedBudgetSpec.for_frontier_model(
            args.frontier_model,
            max_wall_clock_s=args.max_wall_clock_s,
            max_total_usd=args.max_total_usd,
            frontier_in_uncached_per_mtok_usd=args.frontier_in_uncached_usd_per_1m,
            frontier_in_cached_per_mtok_usd=args.frontier_in_cached_usd_per_1m,
            frontier_out_per_mtok_usd=args.frontier_out_usd_per_1m,
            gpu_hourly_usd=args.gpu_hourly_usd,
            target_arch=args.target_arch,
        )
        compare_wall_s = (
            args.compare_max_wall_clock_s if args.compare_max_wall_clock_s is not None else args.max_wall_clock_s
        )
        compare_usd = args.compare_max_total_usd if args.compare_max_total_usd is not None else args.max_total_usd
        compare_budget = (
            MatchedBudgetSpec.for_frontier_model(
                args.compare_frontier_model or args.frontier_model,
                max_wall_clock_s=compare_wall_s,
                max_total_usd=compare_usd,
                gpu_hourly_usd=args.gpu_hourly_usd,
                target_arch=args.target_arch,
            )
            if (
                args.compare_frontier_model
                or args.compare_max_wall_clock_s is not None
                or args.compare_max_total_usd is not None
            )
            else None
        )
        need_primary = any(a in ARM_NAMES for a in selected_arms)
        need_compare = any(a in COMPARE_ARM_NAMES for a in selected_arms)
        need_local_ft = any(a in LOCAL_FT_ARMS for a in selected_arms)
        need_local_base = any(a in LOCAL_BASE_ARMS for a in selected_arms)
        resolved_annotated_jsonl = _derive_default_annotated_jsonl_path(
            annotated_jsonl=args.annotated_jsonl,
            no_capture_annotated=bool(args.no_capture_annotated),
            trace_jsonl=args.trace_jsonl,
            out_path=args.out,
        )

        if args.dry_run:
            ledger = run_halobench_3arm(
                targets=targets,
                budget=budget,
                compare_budget=compare_budget,
                seeds=seeds,
                arms=selected_arms,
                frontier_generator=MockFrontierGenerator() if need_primary else None,
                compare_frontier_generator=MockFrontierGenerator() if need_compare else None,
                local_ft_generator=MockLocalGenerator() if need_local_ft else None,
                local_base_generator=MockLocalGenerator() if need_local_base else None,
                evaluator=MockCandidateEvaluator(),
                max_rounds=args.max_rounds,
                trace_jsonl_path=args.trace_jsonl,
                resume=not args.no_resume,
                annotated_jsonl_path=resolved_annotated_jsonl,
                dataset_split=eff_dataset_split,
                eval_suite=eff_eval_suite,
                frontier_model_id=args.primary_frontier_label or args.frontier_model,
                compare_frontier_model_id=args.compare_frontier_label or args.compare_frontier_model or "",
                local_ft_label=args.ft_adapter or "mock_local_ft",
                local_base_label=args.base_model or "mock_local_base",
                export_rl_dir=args.export_rl_dir,
                local_candidates_per_round=args.local_candidates_per_round,
                share_round0_seed=args.share_round0_seed,
                pregate_triton_repair=args.pregate_triton_repair,
                surgical_patch_threshold_chars=args.surgical_patch_threshold_chars,
                surgical_max_tokens=args.surgical_max_tokens,
                frontier_escalate_after_stalls=args.frontier_escalate_after_stalls,
                frontier_escalate_max_calls=args.frontier_escalate_max_calls,
                frontier_escalate_mode=args.frontier_escalate_mode,
                frontier_escalate_min_rel_gain=args.frontier_escalate_min_rel_gain,
                tandem_architect_r0=args.tandem_architect_r0,
                skip_unfinishable_rounds=args.skip_unfinishable_rounds,
            )
            _write_markdown_if_requested(ledger)
            _emit(ledger)
            return 0

        from halo.environments.tasks.kernelforge.zygote_verifier import CUDAZygotePool  # noqa: PLC0415

        frontier_gen: FrontierCandidateGenerator | None = (
            _build_frontier_generator(args.frontier_model, args.frontier_base_url, effort=args.claude_code_effort)
            if need_primary
            else None
        )
        compare_frontier_gen: FrontierCandidateGenerator | None = None
        if need_compare:
            if not args.compare_frontier_model:
                raise SystemExit("Compare-cohort arm(s) requested without --compare-frontier-model")
            compare_frontier_gen = _build_frontier_generator(
                args.compare_frontier_model, args.compare_frontier_base_url, effort=args.claude_code_effort
            )

        ft_gen: LocalInklingCandidateGenerator | None = None
        base_gen: LocalInklingCandidateGenerator | None = None
        local_bs = max(1, int(args.local_candidates_per_round))
        eff_compile_decode_mode = _normalize_compile_decode_mode(args.compile_decode_mode)
        if need_local_ft and need_local_base and args.ft_adapter:
            # Share a single loaded 26.4B Inkling-2-Mini instance (unmerged LoRA) across FT (B/E) & Base (C/F)
            # so Base arms run inside `with model.disable_adapter():`, saving ~52 GiB VRAM.
            ft_gen = LocalInklingCandidateGenerator(
                model_id=args.base_model,
                adapter_path=args.ft_adapter,
                merge_adapter=False,
                max_tokens=args.local_max_tokens,
                surgical_max_tokens=args.surgical_max_tokens,
                max_cache_len=args.max_cache_len,
                batch_size=local_bs,
                compile_decode_mode=eff_compile_decode_mode,
                force_python_code_fence=args.force_python_code_fence,
            )
            base_gen = LocalInklingCandidateGenerator(
                model_id=args.base_model,
                shared_from=ft_gen,
                use_base_via_disable_adapter=True,
                max_tokens=args.local_max_tokens,
                surgical_max_tokens=args.surgical_max_tokens,
                max_cache_len=args.max_cache_len,
                batch_size=local_bs,
                compile_decode_mode=eff_compile_decode_mode,
                force_python_code_fence=args.force_python_code_fence,
            )
        else:
            if need_local_ft:
                ft_gen = LocalInklingCandidateGenerator(
                    model_id=args.base_model,
                    adapter_path=args.ft_adapter,
                    merge_adapter=True,
                    max_tokens=args.local_max_tokens,
                    surgical_max_tokens=args.surgical_max_tokens,
                    max_cache_len=args.max_cache_len,
                    batch_size=local_bs,
                    compile_decode_mode=eff_compile_decode_mode,
                    force_python_code_fence=args.force_python_code_fence,
                )
            if need_local_base:
                base_gen = LocalInklingCandidateGenerator(
                    model_id=args.base_model,
                    max_tokens=args.local_max_tokens,
                    surgical_max_tokens=args.surgical_max_tokens,
                    max_cache_len=args.max_cache_len,
                    batch_size=local_bs,
                    compile_decode_mode=eff_compile_decode_mode,
                    force_python_code_fence=args.force_python_code_fence,
                )

        wc_scorer = None
        if args.whitecircle_gate or args.whitecircle_config:
            wc_scorer = _build_live_whitecircle_scorer(
                args.whitecircle_config,
                repo_root=Path(args.repo_root),
            )

        eff_baseline_cache = args.baseline_cache_path or env_str("HALO_BASELINE_CACHE_PATH")
        if not eff_baseline_cache:
            _sku = env_str("HALO_GPU_SKU", "").strip()
            _shared_bc_root = Path("/mnt/shared/baseline_caches")
            if _sku and _shared_bc_root.is_dir():
                _sku_dir = _shared_bc_root / _sku
                _sku_dir.mkdir(parents=True, exist_ok=True)
                eff_baseline_cache = str(_sku_dir / "zygote_baseline_cache.json")

        with CUDAZygotePool(
            num_workers=1,
            allow_tf32=budget.allow_tf32,
            eval_timeout_s=args.eval_timeout_s,
            baseline_cache_path=eff_baseline_cache,
        ) as pool:
            evaluator = ZygoteCandidateEvaluator(
                pool,
                whitecircle_scorer=wc_scorer,
                eval_timeout_s=args.eval_timeout_s,
                require_backward_in_tier2=args.require_backward_in_tier2,
            )
            ledger = run_halobench_3arm(
                targets=targets,
                budget=budget,
                compare_budget=compare_budget,
                seeds=seeds,
                arms=selected_arms,
                frontier_generator=frontier_gen,
                compare_frontier_generator=compare_frontier_gen,
                local_ft_generator=ft_gen,
                local_base_generator=base_gen,
                evaluator=evaluator,
                max_rounds=args.max_rounds,
                trace_jsonl_path=args.trace_jsonl,
                resume=not args.no_resume,
                annotated_jsonl_path=resolved_annotated_jsonl,
                dataset_split=eff_dataset_split,
                eval_suite=eff_eval_suite,
                frontier_model_id=args.primary_frontier_label or args.frontier_model,
                compare_frontier_model_id=args.compare_frontier_label or args.compare_frontier_model or "",
                local_ft_label=args.ft_adapter or (args.base_model or "inkling2_ft"),
                local_base_label=args.base_model or "inkling2_base",
                export_rl_dir=args.export_rl_dir,
                local_candidates_per_round=args.local_candidates_per_round,
                share_round0_seed=args.share_round0_seed,
                pregate_triton_repair=args.pregate_triton_repair,
                surgical_patch_threshold_chars=args.surgical_patch_threshold_chars,
                surgical_max_tokens=args.surgical_max_tokens,
                frontier_escalate_after_stalls=args.frontier_escalate_after_stalls,
                frontier_escalate_max_calls=args.frontier_escalate_max_calls,
                frontier_escalate_mode=args.frontier_escalate_mode,
                frontier_escalate_min_rel_gain=args.frontier_escalate_min_rel_gain,
                tandem_architect_r0=args.tandem_architect_r0,
                skip_unfinishable_rounds=args.skip_unfinishable_rounds,
            )
        _write_markdown_if_requested(ledger)
        _emit(ledger)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
