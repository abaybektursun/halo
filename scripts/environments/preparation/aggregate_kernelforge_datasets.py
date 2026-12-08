#!/usr/bin/env python
"""Master Recursive Dataset Aggregator for KernelForge RL & distillation bundles.

Ingests multi-schema trajectory logs, harvested winner dumps, and legacy Mode-A seed banks,
enriches missing problem specs from ``train_op_dag_env`` suites, enforces a 7-layer fail-closed
anti-contamination firewall, performs cross-cycle best-record deduplication, exports a unified
versioned RL bundle, and emits a signed zero-contamination certificate and Markdown report.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import glob
import hashlib
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from halo.env import data_path
from halo.environments.tasks.kernelforge.environment import (
    KERNELFORGE_SYSTEM_PROMPT,
    extract_python_source,
)
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    CANONICAL_HALOBENCH_TARGET_IDS,
    TRAINABLE_SPLITS,
    AnnotatedTrajectoryRecord,
    _assign_teacher_student_roles,
    _build_cold_start_sft_rows,
    _build_rl_export_buckets,
    _ensure_v2_annotations,
    _percentile,
    _write_jsonl,
    annotate_optimization_record,
    classify_eval_holdout_reason,
    collect_reference_ast_hashes,
    export_rl_datasets,
    extract_dag_seed_from_id,
    extract_ref_snippet_sha256,
    extract_reference_code_from_text,
    is_split_eval_holdout,
)
from halo.environments.tasks.kernelforge.zygote_verifier import normalized_code_ast_hash
from scripts.environments.preparation.build_v4_cold_start import (
    _extract_ref_snippet_hash,
    _extract_seed_from_id,
    _extract_shared_prefix,
)
from scripts.environments.preparation.harvest_mode_a_seeds import (
    _load_problem_spec_index,
    _normalize_dtype,
    is_cublas_bound_fp32_gemm,
)

logger = logging.getLogger(__name__)

SKIPPED_TRAINING_PATTERNS: tuple[str, ...] = (
    "*_quarantined.jsonl",
    "*_wc_scored.jsonl",
    "*_trace.jsonl",
    "eval_holdout_audit.jsonl",
)

TRAINABLE_EXPORT_FILENAMES: tuple[str, ...] = (
    "sft_gold.jsonl",
    "cold_start_sft.jsonl",
    "mode_a_seeds.jsonl",
    "dpo_pairs.jsonl",
    "contrastive_hindsight.jsonl",
    "frontier_distill_sft.jsonl",
)

_SPEEDUP_HIST_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<0.5x", float("-inf"), 0.5),
    ("0.5-0.8x", 0.5, 0.8),
    ("0.8-1.0x", 0.8, 1.0),
    ("1.0-1.2x", 1.0, 1.2),
    ("1.2-1.5x", 1.2, 1.5),
    ("1.5-2.0x", 1.5, 2.0),
    (">=2.0x", 2.0, float("inf")),
)

_DTYPE_RE = re.compile(r"(?:dtype\s*[:=]\s*|torch\.)(bfloat16|float32|float16|bf16|fp32|fp16)\b", re.IGNORECASE)


@dataclass
class EvalExclusionBundle:
    """Consolidated 7-layer anti-contamination exclusion sets across all eval suites."""

    target_ids: set[str] = field(default_factory=set)
    dag_seeds: set[int] = field(default_factory=set)
    ref_sha256s: set[str] = field(default_factory=set)
    ref_snippet_sha256s: set[str] = field(default_factory=set)
    ref_ast_hashes: set[str] = field(default_factory=set)
    eval_suite_files: list[str] = field(default_factory=list)
    include_canonical_halobench: bool = True
    halobench_refs_loaded: int = 0


def is_skipped_training_file(path: str | Path) -> str | None:
    """Return matched skip pattern if ``path`` is a quarantined/trace/audit file excluded from ingestion."""
    name = Path(path).name
    for pattern in SKIPPED_TRAINING_PATTERNS:
        if fnmatch.fnmatch(name, pattern):
            return pattern
    return None


def expand_input_globs(
    patterns: Sequence[str] | None,
    *,
    skip_non_training: bool = True,
) -> tuple[list[Path], list[dict[str, str]]]:
    """Expand globs/file paths deterministically, optionally skipping quarantined/trace/audit files."""
    resolved: list[Path] = []
    skipped: list[dict[str, str]] = []
    seen: set[Path] = set()
    for raw_pat in patterns or ():
        pat = str(raw_pat).strip()
        if not pat:
            continue
        raw_matches = sorted(glob.glob(pat, recursive=True))
        if not raw_matches and Path(pat).is_file():
            raw_matches = [pat]
        for match_str in raw_matches:
            p = Path(match_str)
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            if skip_non_training:
                skip_reason = is_skipped_training_file(p)
                if skip_reason is not None:
                    logger.info("Skipping non-training file %s (matched pattern %s)", p, skip_reason)
                    skipped.append({"path": str(p), "reason": skip_reason})
                    continue
            resolved.append(p)
    return resolved, skipped


def _prompt_to_text(prompt_val: Any) -> str:
    if isinstance(prompt_val, str):
        return prompt_val
    if isinstance(prompt_val, Mapping):
        return str(prompt_val.get("content") or "")
    if isinstance(prompt_val, list):
        parts: list[str] = []
        for item in prompt_val:
            if isinstance(item, Mapping):
                parts.append(str(item.get("content") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return ""


def _parse_answer_mapping(raw_answer: Any) -> dict[str, Any]:
    if isinstance(raw_answer, Mapping):
        return dict(raw_answer)
    if isinstance(raw_answer, str) and raw_answer.strip().startswith("{"):
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(raw_answer)
            if isinstance(parsed, Mapping):
                return dict(parsed)
    return {}


def _is_eval_row_in_mixed_suite(row: Mapping[str, Any]) -> bool:
    """Return True unless a mixed suite explicitly tags the row with a training split (e.g. ``train_math``)."""
    raw_split = str(row.get("split") or row.get("dataset_split") or "").strip().lower()
    if not raw_split:
        return True
    return not (raw_split in TRAINABLE_SPLITS or raw_split.startswith("train"))


def _index_reference_code(bundle: EvalExclusionBundle, ref_code: str, prompt_text: str = "") -> None:
    if ref_code and ref_code.strip():
        bundle.ref_sha256s.add(hashlib.sha256(ref_code.encode("utf-8")).hexdigest())
        bundle.ref_sha256s.add(hashlib.sha256(ref_code.strip().encode("utf-8")).hexdigest())
        snip = _extract_ref_snippet_hash(ref_code) or extract_ref_snippet_sha256(ref_code)
        if snip:
            bundle.ref_snippet_sha256s.add(snip)
        bundle.ref_ast_hashes.update(collect_reference_ast_hashes(ref_code))
    if prompt_text and prompt_text.strip():
        snip_p = _extract_ref_snippet_hash(prompt_text) or extract_ref_snippet_sha256(prompt_text)
        if snip_p:
            bundle.ref_snippet_sha256s.add(snip_p)
        extracted = extract_reference_code_from_text(prompt_text)
        if extracted:
            bundle.ref_sha256s.add(hashlib.sha256(extracted.encode("utf-8")).hexdigest())
            bundle.ref_ast_hashes.update(collect_reference_ast_hashes(extracted))


def load_eval_exclusion_bundle(
    eval_suite_globs: Sequence[str] | None = None,
    *,
    include_canonical_halobench: bool = True,
) -> EvalExclusionBundle:
    """Build consolidated multi-layer exclusion sets from all eval suites + canonical HaloBench registry."""
    bundle = EvalExclusionBundle(include_canonical_halobench=bool(include_canonical_halobench))
    eval_paths, _ = expand_input_globs(eval_suite_globs, skip_non_training=False)

    for p in eval_paths:
        bundle.eval_suite_files.append(str(p))
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, Mapping) or not _is_eval_row_in_mixed_suite(row):
                continue

            ans = _parse_answer_mapping(row.get("answer"))
            for key in ("id", "problem_id", "target_id"):
                val = row.get(key)
                if isinstance(val, str) and val.strip():
                    tid = val.strip()
                    bundle.target_ids.add(tid)
                    sd = extract_dag_seed_from_id(tid)
                    if sd is None:
                        sd = _extract_seed_from_id(tid)
                    if sd is not None:
                        bundle.dag_seeds.add(sd)
            for key in ("problem_id", "id", "target_id"):
                val = ans.get(key)
                if isinstance(val, str) and val.strip():
                    tid = val.strip()
                    bundle.target_ids.add(tid)
                    sd = extract_dag_seed_from_id(tid)
                    if sd is None:
                        sd = _extract_seed_from_id(tid)
                    if sd is not None:
                        bundle.dag_seeds.add(sd)

            for raw_sd in (row.get("seed"), ans.get("seed")):
                if raw_sd is not None and not isinstance(raw_sd, bool):
                    with contextlib.suppress(TypeError, ValueError):
                        bundle.dag_seeds.add(int(raw_sd))

            for sha_key in ("reference_sha256", "reference_code_sha256"):
                sha_val = str(row.get(sha_key) or ans.get(sha_key) or "").strip()
                if sha_val:
                    bundle.ref_sha256s.add(sha_val)

            ref_code = str(row.get("reference_code") or ans.get("reference_code") or "")
            prompt_text = _prompt_to_text(row.get("prompt")) or str(row.get("user_prompt") or "")
            _index_reference_code(bundle, ref_code, prompt_text)

    if include_canonical_halobench:
        bundle.target_ids.update(CANONICAL_HALOBENCH_TARGET_IDS)
        try:
            from scripts.environments.evaluation.halobench_targets import (  # noqa: PLC0415
                build_halo_unfused_targets,
            )

            targets = build_halo_unfused_targets()
            for tid, target in targets.items():
                bundle.target_ids.add(tid)
                _index_reference_code(bundle, target.reference_code)
            bundle.halobench_refs_loaded = len(targets)
        except Exception as exc:
            logger.warning(
                "Could not import halobench_targets for reference hashes (%s: %s); "
                "canonical 18 HaloBench target IDs remain enforced.",
                type(exc).__name__,
                exc,
            )

    return bundle


def load_train_spec_index(train_spec_globs: Sequence[str] | None) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Load structured training problem specs from ``train_op_dag_env*.jsonl`` for read-only metadata backfill."""
    spec_paths, _ = expand_input_globs(train_spec_globs, skip_non_training=False)
    index = _load_problem_spec_index([str(p) for p in spec_paths])
    for pid, spec in index.items():
        if not spec.get("shared_prefix"):
            prompt_text = _prompt_to_text(spec.get("prompt"))
            if prompt_text:
                spec["shared_prefix"] = _extract_shared_prefix(prompt_text)
        if not spec.get("dtype"):
            prompt_text = _prompt_to_text(spec.get("prompt"))
            ref_text = str(spec.get("reference_code") or "")
            m_dt = _DTYPE_RE.search(prompt_text) or _DTYPE_RE.search(ref_text)
            if m_dt:
                spec["dtype"] = _normalize_dtype(m_dt.group(1))
        else:
            spec["dtype"] = _normalize_dtype(str(spec["dtype"]))
        if not spec.get("answer"):
            spec["answer"] = {
                "problem_id": pid,
                "family": str(spec.get("family") or ""),
                "bottleneck_class": str(spec.get("bottleneck_class") or ""),
                "dtype": str(spec.get("dtype") or "unknown"),
                "seed": spec.get("seed"),
                "reference_code": str(spec.get("reference_code") or ""),
                "min_bytes_moved": int(spec.get("min_bytes_moved") or 0),
                "flops": int(spec.get("flops") or 0),
                "target_arch": str(spec.get("target_arch") or "SM90"),
            }
    return index, [str(p) for p in spec_paths]


def infer_source_cycle(path: str | Path, record: Mapping[str, Any] | None = None) -> str:
    """Deterministically infer a human-readable training cycle label from file path or record metadata."""
    p = Path(path)
    full_lower = str(p).lower()
    if "opt_cycle_v3" in full_lower or "prod_rl_v3" in full_lower:
        return "cycle_3"
    if "opt_cycle_v4" in full_lower or "prod_rl_v4" in full_lower:
        return "cycle_4"
    if "opt_cycle_v5" in full_lower or "prod_rl_v5" in full_lower:
        return "cycle_5"
    if "opt_cycle_2026" in full_lower or p.name == "prod_rl_annotated.jsonl":
        return "cycle_2"
    if "phase8b" in full_lower or "prod_rl_v8" in full_lower:
        return "cycle_8b"
    if "scaf_sdpo" in full_lower or "lowering_scaffold" in full_lower:
        return "cycle_9_scaf_sdpo"
    if "v76" in full_lower:
        return "cycle_9_v76_sdpo"
    if "results_v78_b200" in full_lower or "v78_lowering" in full_lower:
        return "cycle_10_v78_lowering"
    if "triton_lowering_rl" in full_lower or "v77_lowering" in full_lower:
        return "cycle_9_v77_lowering"
    if record and record.get("run_id"):
        return str(record["run_id"]).strip()
    parent_name = p.parent.name.strip()
    return f"{parent_name}/{p.stem}" if parent_name else p.stem


def _enrich_record_with_spec(
    rec: AnnotatedTrajectoryRecord,
    spec_index: Mapping[str, Mapping[str, Any]],
    *,
    source_file: str,
    source_cycle: str,
) -> tuple[AnnotatedTrajectoryRecord, bool]:
    """Backfill missing reference_code and structured problem metadata from ``spec_index``."""
    spec = spec_index.get(rec.target_id)
    meta = dict(rec.raw_metadata) if isinstance(rec.raw_metadata, Mapping) else {}
    src_files = list(dict.fromkeys([*(meta.get("source_files") or []), source_file]))
    src_cycles = list(dict.fromkeys([*(meta.get("source_cycles") or []), source_cycle]))
    meta["source_files"] = src_files
    meta["source_cycles"] = src_cycles
    meta.setdefault("primary_source_cycle", source_cycle)

    backfilled = False
    updates: dict[str, Any] = {}
    ref_code = rec.reference_code
    if (not ref_code or not ref_code.strip()) and spec and spec.get("reference_code"):
        ref_code = str(spec["reference_code"])
        updates["reference_code"] = ref_code
        backfilled = True
    if not rec.reference_sha256 and ref_code and ref_code.strip():
        updates["reference_sha256"] = hashlib.sha256(ref_code.encode("utf-8")).hexdigest()

    if spec:
        if not rec.bucket and spec.get("family"):
            updates["bucket"] = str(spec["family"])
            backfilled = True
        for spec_key in ("family", "bottleneck_class", "dtype", "min_bytes_moved", "flops", "shared_prefix", "answer"):
            if spec.get(spec_key) is not None and not meta.get(spec_key):
                meta[spec_key] = spec[spec_key]
                backfilled = True
        if spec.get("seed") is not None and "problem_seed" not in meta:
            with contextlib.suppress(TypeError, ValueError):
                meta["problem_seed"] = int(spec["seed"])

    updates["raw_metadata"] = meta
    return replace(rec, **updates), backfilled


def normalize_harvested_winner_row(
    row: Mapping[str, Any],
    *,
    spec_index: Mapping[str, Mapping[str, Any]],
    source_file: str,
    source_cycle: str,
) -> tuple[AnnotatedTrajectoryRecord, bool]:
    """Normalize custom harvested winner schemas (``scaf_sdpo``, ``v76``) into ``AnnotatedTrajectoryRecord``."""
    target_id = str(row.get("target_id") or row.get("problem_id") or "").strip()
    spec = spec_index.get(target_id) or {}

    if "student_prompt" in row or "teacher_prompt" in row:
        source_schema = "scaf_sdpo_winner"
    elif "one_shot_prompt" in row:
        source_schema = "v76_winner"
    else:
        source_schema = "harvested_winner"

    user_prompt = str(
        row.get("user_prompt")
        or row.get("student_prompt")
        or row.get("one_shot_prompt")
        or row.get("teacher_prompt")
        or _prompt_to_text(spec.get("prompt"))
        or ""
    ).strip()

    raw_completion = str(row.get("raw_completion") or "").strip()
    code_raw = str(row.get("candidate_code") or row.get("code") or "").strip()
    if not code_raw and raw_completion:
        code_raw = (extract_python_source(raw_completion) or "").strip()
    if not raw_completion and code_raw:
        raw_completion = f"```python\n{code_raw}\n```"

    ref_code = str(row.get("reference_code") or "").strip()
    backfilled = False
    if not ref_code and spec.get("reference_code"):
        ref_code = str(spec["reference_code"]).strip()
        backfilled = True
    if not ref_code and user_prompt:
        ref_code = extract_reference_code_from_text(user_prompt)

    speedup = row.get("speedup_vs_compile")
    if speedup is None:
        speedup = row.get("speedup", 0.0)
    passed = row.get("passed_parity")
    if passed is None:
        passed = row.get("passed", True)

    source_tag = str(row.get("source") or source_schema).strip()
    dataset_split = str(row.get("dataset_split") or "prod_rl_train").strip()
    family = str(row.get("family") or spec.get("family") or "").strip()

    meta: dict[str, Any] = {
        "source_schema": source_schema,
        "source": source_tag,
        "source_files": [source_file],
        "source_cycles": [source_cycle],
        "primary_source_cycle": source_cycle,
    }
    if row.get("teacher_prompt"):
        meta["teacher_prompt"] = str(row["teacher_prompt"])
    for spec_key in ("family", "bottleneck_class", "dtype", "min_bytes_moved", "flops", "shared_prefix", "answer"):
        val = row.get(spec_key) if row.get(spec_key) is not None else spec.get(spec_key)
        if val is not None:
            meta[spec_key] = val
            if row.get(spec_key) is None:
                backfilled = True
    if spec.get("seed") is not None:
        with contextlib.suppress(TypeError, ValueError):
            meta["problem_seed"] = int(spec["seed"])

    rec = AnnotatedTrajectoryRecord(
        run_id=str(row.get("run_id") or source_tag or Path(source_file).stem),
        timestamp_utc=str(row.get("timestamp_utc") or ""),
        dataset_split=dataset_split,
        target_id=target_id,
        bucket=family,
        arm=str(row.get("arm") or f"harvested_{source_tag}"),
        model_id=str(row.get("model_id") or source_tag),
        seed=int(row.get("seed") or 0),
        round_idx=int(row.get("round_idx") or 0),
        role=str(row.get("role") or "coder"),
        system_prompt=str(row.get("system_prompt") or KERNELFORGE_SYSTEM_PROMPT),
        user_prompt=user_prompt,
        raw_completion=raw_completion,
        candidate_code=code_raw or None,
        reference_code=ref_code,
        diagnostic_xml=str(row.get("diagnostic_xml") or row.get("solution") or ""),
        passed_parity=bool(passed),
        abstained=bool(row.get("abstained", False)),
        speedup_vs_compile=float(speedup or 0.0),
        n_spills=int(row.get("n_spills") or 0),
        wc_scored=bool(
            row.get("wc_scored", False)
            or row.get("whitecircle_scored", False)
            or row.get("whitecircle_score") is not None
        ),
        wc_flagged=bool(row.get("wc_flagged", False) or row.get("whitecircle_flagged", False)),
        wc_violated_policies=[
            str(p) for p in (row.get("wc_violated_policies") or row.get("whitecircle_violated_policies") or ()) if p
        ],
        is_eval_holdout=bool(row.get("is_eval_holdout", False)),
        raw_metadata=meta,
    )
    return annotate_optimization_record(rec), backfilled


def compute_telemetry_richness_score(rec: AnnotatedTrajectoryRecord) -> int:
    """Deterministic integer score favoring richer silicon/PTX/prompt/reference telemetry."""
    score = 0
    diag = (rec.diagnostic_xml or "").strip()
    if diag:
        score += 1
        if "<privileged_compiler_feedback" in diag:
            score += 2
    if rec.cand_ms is not None:
        score += 1
    if rec.compile_ms is not None:
        score += 1
    if float(rec.vec4_load_ratio or 0.0) > 0.0:
        score += 1
    if float(rec.hbm_saved_gib or 0.0) != 0.0 or float(rec.cand_hbm_gib or 0.0) > 0.0:
        score += 1
    if rec.reference_code and rec.reference_code.strip():
        score += 1
    if rec.user_prompt and rec.user_prompt.strip():
        score += 1
    return score


def record_dedup_key(rec: AnnotatedTrajectoryRecord) -> tuple[Any, ...]:
    """Canonical deduplication key for clean trainable trajectory records."""
    if rec.candidate_code and rec.candidate_code.strip():
        return (rec.target_id, normalized_code_ast_hash(rec.candidate_code))
    comp_sha = hashlib.sha256((rec.raw_completion or "").encode("utf-8")).hexdigest()
    return (rec.target_id, rec.run_id, rec.arm, int(rec.seed), int(rec.round_idx), comp_sha)


def record_dedup_rank(rec: AnnotatedTrajectoryRecord) -> tuple[Any, ...]:
    """Deterministic ranking tuple for cross-cycle best-record deduplication."""
    return (
        not bool(rec.wc_flagged),
        bool(rec.wc_scored),
        bool(rec.passed_parity),
        not bool(rec.reused_r0),
        round(float(rec.speedup_vs_compile or 0.0), 6),
        -int(rec.n_spills or 0),
        compute_telemetry_richness_score(rec),
        bool((rec.reasoning_text or "").strip()),
        str(rec.timestamp_utc or ""),
    )


def deduplicate_trainable_records(
    records: Sequence[AnnotatedTrajectoryRecord],
) -> tuple[list[AnnotatedTrajectoryRecord], dict[str, Any]]:
    """Deduplicate clean trainable records across cycles, keeping the best record and merging provenance."""
    best_by_key: dict[tuple[Any, ...], AnnotatedTrajectoryRecord] = {}
    provenance_files: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    provenance_cycles: dict[tuple[Any, ...], set[str]] = defaultdict(set)

    for rec in records:
        key = record_dedup_key(rec)
        meta = rec.raw_metadata if isinstance(rec.raw_metadata, Mapping) else {}
        for sf in meta.get("source_files") or ():
            provenance_files[key].add(str(sf))
        for sc in meta.get("source_cycles") or ():
            provenance_cycles[key].add(str(sc))

        incumbent = best_by_key.get(key)
        if incumbent is None:
            best_by_key[key] = rec
            continue

        cand_rank = (
            record_dedup_rank(rec),
            rec.run_id,
            rec.arm,
            str(rec.candidate_code or ""),
            str(rec.raw_completion or ""),
        )
        inc_rank = (
            record_dedup_rank(incumbent),
            incumbent.run_id,
            incumbent.arm,
            str(incumbent.candidate_code or ""),
            str(incumbent.raw_completion or ""),
        )
        if cand_rank > inc_rank:
            best_by_key[key] = rec

    deduped: list[AnnotatedTrajectoryRecord] = []
    for key, winner in best_by_key.items():
        meta = dict(winner.raw_metadata) if isinstance(winner.raw_metadata, Mapping) else {}
        meta["source_files"] = sorted(provenance_files[key])
        meta["source_cycles"] = sorted(provenance_cycles[key])
        deduped.append(replace(winner, raw_metadata=meta))

    deduped.sort(key=lambda r: (r.target_id, -float(r.speedup_vs_compile or 0.0), r.run_id, r.arm, r.timestamp_utc))
    before = len(records)
    after = len(deduped)
    summary = {
        "before_dedup": before,
        "after_dedup": after,
        "duplicates_collapsed": before - after,
        "dedup_ratio": round(after / before, 4) if before > 0 else 1.0,
        "unique_targets": len({r.target_id for r in deduped if r.target_id}),
    }
    return deduped, summary


def _compute_per_cycle_growth(
    cycle_raw_counts: Mapping[str, int],
    cycle_quarantined_counts: Mapping[str, int],
    clean_records: Sequence[AnnotatedTrajectoryRecord],
) -> list[dict[str, Any]]:
    """Build chronological cumulative growth table across ingested cycles."""
    by_cycle: dict[str, list[AnnotatedTrajectoryRecord]] = defaultdict(list)
    earliest_ts: dict[str, str] = {}
    all_cycles = set(cycle_raw_counts) | set(cycle_quarantined_counts)

    for rec in clean_records:
        meta = rec.raw_metadata if isinstance(rec.raw_metadata, Mapping) else {}
        cycle = str(meta.get("primary_source_cycle") or (meta.get("source_cycles") or ["unknown"])[0])
        by_cycle[cycle].append(rec)
        all_cycles.add(cycle)
        ts = str(rec.timestamp_utc or "")
        if ts and (cycle not in earliest_ts or ts < earliest_ts[cycle]):
            earliest_ts[cycle] = ts

    def _cycle_sort_key(c: str) -> tuple[int, str, str]:
        m = re.search(r"cycle_(\d+)", c)
        if m:
            return (0, f"{int(m.group(1)):04d}_{c}", earliest_ts.get(c, "9999"))
        return (1, earliest_ts.get(c, "9999"), c)

    seen_keys: dict[tuple[Any, ...], AnnotatedTrajectoryRecord] = {}
    seen_targets: set[str] = set()
    rows: list[dict[str, Any]] = []

    for cycle in sorted(all_cycles, key=_cycle_sort_key):
        c_clean = by_cycle.get(cycle, [])
        new_unique = 0
        for rec in c_clean:
            k = record_dedup_key(rec)
            if k not in seen_keys:
                seen_keys[k] = rec
                new_unique += 1
            elif record_dedup_rank(rec) > record_dedup_rank(seen_keys[k]):
                seen_keys[k] = rec
            if rec.target_id:
                seen_targets.add(rec.target_id)

        cum_recs = list(seen_keys.values())
        cum_passing = [r for r in cum_recs if r.passed_parity and not r.abstained and not r.wc_flagged]
        rows.append(
            {
                "cycle": cycle,
                "raw_records": int(cycle_raw_counts.get(cycle, 0)),
                "quarantined_records": int(cycle_quarantined_counts.get(cycle, 0)),
                "clean_records": len(c_clean),
                "new_unique_records": new_unique,
                "cumulative_unique_records": len(cum_recs),
                "cumulative_unique_targets": len(seen_targets),
                "cumulative_passing_unique": len(cum_passing),
                "cumulative_winners_ge_1x": sum(1 for r in cum_passing if r.speedup_vs_compile >= 1.0),
                "cumulative_winners_ge_1_2x": sum(1 for r in cum_passing if r.speedup_vs_compile >= 1.2),
            }
        )
    return rows


def _compute_family_coverage(records: Sequence[AnnotatedTrajectoryRecord]) -> dict[str, dict[str, Any]]:
    by_family: dict[str, list[AnnotatedTrajectoryRecord]] = defaultdict(list)
    for rec in records:
        meta = rec.raw_metadata if isinstance(rec.raw_metadata, Mapping) else {}
        fam = str(meta.get("family") or rec.bucket or "unknown").strip() or "unknown"
        by_family[fam].append(rec)

    coverage: dict[str, dict[str, Any]] = {}
    for fam, recs in sorted(by_family.items()):
        passing = [r for r in recs if r.passed_parity and not r.abstained and not r.wc_flagged]
        speeds = [float(r.speedup_vs_compile or 0.0) for r in passing]
        coverage[fam] = {
            "total_records": len(recs),
            "unique_targets": len({r.target_id for r in recs if r.target_id}),
            "passing_count": len(passing),
            "winners_ge_1x": sum(1 for s in speeds if s >= 1.0),
            "winners_ge_1_2x": sum(1 for s in speeds if s >= 1.2),
            "max_speedup": round(max(speeds), 5) if speeds else 0.0,
        }
    return coverage


def _compute_speedup_distribution(records: Sequence[AnnotatedTrajectoryRecord]) -> dict[str, Any]:
    speeds = sorted(
        float(r.speedup_vs_compile or 0.0)
        for r in records
        if r.passed_parity and not r.abstained and not r.wc_flagged and float(r.speedup_vs_compile or 0.0) > 0.0
    )
    hist: dict[str, int] = {label: 0 for label, _, _ in _SPEEDUP_HIST_BUCKETS}
    for s in speeds:
        for label, lo, hi in _SPEEDUP_HIST_BUCKETS:
            if lo <= s < hi:
                hist[label] += 1
                break
    return {
        "count": len(speeds),
        "min": round(speeds[0], 5) if speeds else None,
        "p25": _percentile(speeds, 0.25),
        "p50": _percentile(speeds, 0.50),
        "p75": _percentile(speeds, 0.75),
        "p90": _percentile(speeds, 0.90),
        "max": round(speeds[-1], 5) if speeds else None,
        "mean": round(sum(speeds) / len(speeds), 5) if speeds else None,
        "histogram": hist,
    }


def _enrich_and_filter_mode_a_row(
    row: Mapping[str, Any],
    *,
    spec_index: Mapping[str, Mapping[str, Any]],
    exclusions: EvalExclusionBundle,
    source_file: str | None = None,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Enrich a Mode A seed row, filter WC/cuBLAS FP32 GEMMs, and run the 7-layer firewall.

    Returns ``(enriched_row, reject_or_quarantine_reason, is_eval_quarantine)``.
    """
    pid = str(row.get("problem_id") or row.get("target_id") or "").strip()
    if not pid:
        return None, "missing_problem_id", False

    if bool(row.get("whitecircle_flagged", False)) or bool(row.get("wc_flagged", False)):
        return None, "wc_flagged", False
    wc_obj = row.get("whitecircle")
    if isinstance(wc_obj, Mapping) and bool(wc_obj.get("flagged", False)):
        return None, "wc_flagged", False

    seed_code = str(row.get("seed_code") or "").strip()
    if not seed_code:
        return None, "missing_seed_code", False

    spec = spec_index.get(pid) or {}
    ref_code = str(row.get("reference_code") or spec.get("reference_code") or "").strip()
    shared_prefix = str(row.get("shared_prefix") or spec.get("shared_prefix") or "").strip()
    if not ref_code and shared_prefix:
        ref_code = extract_reference_code_from_text(shared_prefix)

    dag_seed = row.get("seed")
    if dag_seed is None:
        dag_seed = spec.get("seed")
    if dag_seed is None:
        dag_seed = extract_dag_seed_from_id(pid)
    seed_int: int | None = None
    if dag_seed is not None and not isinstance(dag_seed, bool):
        with contextlib.suppress(TypeError, ValueError):
            seed_int = int(dag_seed)

    # Run the exact same 7-layer contamination firewall via an AnnotatedTrajectoryRecord wrapper.
    firewall_rec = AnnotatedTrajectoryRecord(
        dataset_split=str(row.get("dataset_split") or "prod_rl_train"),
        target_id=pid,
        user_prompt=shared_prefix,
        reference_code=ref_code,
        reference_sha256=str(row.get("reference_code_sha256") or row.get("reference_sha256") or ""),
        is_eval_holdout=bool(row.get("is_eval_holdout", False)),
        raw_metadata={"problem_seed": seed_int} if seed_int is not None else {},
    )
    quarantine_reason = classify_eval_holdout_reason(
        firewall_rec,
        exclusion_ids=exclusions.target_ids,
        exclusion_ref_hashes=exclusions.ref_sha256s,
        exclusion_ref_ast_hashes=exclusions.ref_ast_hashes,
        exclusion_ref_snippet_hashes=exclusions.ref_snippet_sha256s,
        exclusion_seeds=exclusions.dag_seeds,
        include_canonical_halobench=exclusions.include_canonical_halobench,
    )
    if quarantine_reason is not None:
        return None, quarantine_reason, True

    family = str(row.get("family") or spec.get("family") or "unknown").strip()
    bottleneck_class = str(
        row.get("bottleneck_class") or spec.get("bottleneck_class") or "memory_bound_fusion"
    ).strip()
    raw_dtype = row.get("dtype") or spec.get("dtype")
    if not raw_dtype:
        m_dt = _DTYPE_RE.search(shared_prefix) or _DTYPE_RE.search(ref_code)
        raw_dtype = m_dt.group(1) if m_dt else "unknown"
    dtype = _normalize_dtype(str(raw_dtype))

    if is_cublas_bound_fp32_gemm(
        family=family,
        bottleneck_class=bottleneck_class,
        dtype=dtype,
        problem_id=pid,
    ):
        return None, "cublas_fp32_gemm_filtered", False

    ast_hash = str(row.get("seed_ast_hash") or "").strip() or normalized_code_ast_hash(seed_code)
    spd = float(
        row.get("seed_speedup_vs_compile")
        if row.get("seed_speedup_vs_compile") is not None
        else (row.get("seed_speedup") or 0.0)
    )
    n_spills = int(row.get("seed_n_spills") or 0)
    telemetry_xml = str(row.get("seed_telemetry_xml") or "").strip()
    has_xml = bool(row.get("has_telemetry_xml")) or ("<privileged_compiler_feedback" in telemetry_xml)
    ref_sha = str(row.get("reference_code_sha256") or "").strip() or (
        hashlib.sha256(ref_code.encode("utf-8")).hexdigest() if ref_code else ""
    )

    enriched: dict[str, Any] = dict(row)
    enriched.update(
        {
            "seed_id": str(row.get("seed_id") or f"seed_{pid}_{ast_hash[:10]}"),
            "problem_id": pid,
            "target_id": pid,
            "dataset_split": "prod_rl_train",
            "is_eval_holdout": False,
            "seed": seed_int,
            "family": family,
            "bottleneck_class": bottleneck_class,
            "dtype": dtype,
            "target_arch": str(row.get("target_arch") or row.get("arch") or spec.get("target_arch") or "SM90"),
            "arch": str(row.get("arch") or row.get("target_arch") or spec.get("target_arch") or "SM90"),
            "reference_code": ref_code,
            "reference_code_sha256": ref_sha,
            "min_bytes_moved": int(row.get("min_bytes_moved") or spec.get("min_bytes_moved") or 0),
            "flops": int(row.get("flops") or spec.get("flops") or 0),
            "shared_prefix": shared_prefix,
            "seed_code": seed_code,
            "seed_ast_hash": ast_hash,
            "seed_speedup": round(spd, 5),
            "seed_speedup_vs_compile": round(spd, 5),
            "seed_n_spills": n_spills,
            "has_telemetry_xml": has_xml,
            "seed_telemetry_xml": telemetry_xml,
            "answer": row.get("answer") or spec.get("answer") or {"problem_id": pid, "family": family, "dtype": dtype},
        }
    )
    if source_file and not enriched.get("source_file"):
        enriched["source_file"] = source_file
    return enriched, None, False


def _mode_a_seed_rank(row: Mapping[str, Any]) -> tuple[Any, ...]:
    ptx = row.get("seed_ptx_summary")
    return (
        1 if row.get("has_telemetry_xml") else 0,
        len(ptx) if isinstance(ptx, Mapping) else 0,
        1 if str(row.get("shared_prefix") or "").strip() else 0,
        1 if str(row.get("reference_code") or "").strip() else 0,
        int(row.get("seed_n_spills") or 0),
        round(float(row.get("seed_speedup_vs_compile") or 0.0), 6),
        str(row.get("seed_id") or ""),
    )


def merge_mode_a_seeds(
    exported_mode_a_rows: Sequence[Mapping[str, Any]],
    legacy_mode_a_rows: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    spec_index: Mapping[str, Mapping[str, Any]],
    exclusions: EvalExclusionBundle,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Enrich, firewall-check, filter cuBLAS FP32 GEMMs, and deduplicate merged Mode-A seeds."""
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    quarantined: list[dict[str, Any]] = []
    stats = {
        "exported_input": len(exported_mode_a_rows),
        "legacy_input": len(legacy_mode_a_rows),
        "legacy_kept": 0,
        "filtered_cublas_fp32_gemm": 0,
        "legacy_filtered_cublas_fp32_gemm": 0,
        "filtered_other": 0,
        "quarantined_eval": 0,
        "merged_unique": 0,
    }

    def _process(row: Mapping[str, Any], *, source_file: str | None, is_legacy: bool) -> None:
        enriched, reason, is_eval_q = _enrich_and_filter_mode_a_row(
            row,
            spec_index=spec_index,
            exclusions=exclusions,
            source_file=source_file,
        )
        if enriched is None:
            if is_eval_q:
                stats["quarantined_eval"] += 1
                quarantined.append(
                    {
                        **dict(row),
                        "target_id": str(row.get("problem_id") or row.get("target_id") or ""),
                        "is_eval_holdout": True,
                        "quarantine_reason": reason or "excluded_eval_holdout",
                        "source_schema": "legacy_mode_a_seed" if is_legacy else "exported_mode_a_seed",
                        **({"source_file": source_file} if source_file else {}),
                    }
                )
            elif reason == "cublas_fp32_gemm_filtered":
                stats["filtered_cublas_fp32_gemm"] += 1
                if is_legacy:
                    stats["legacy_filtered_cublas_fp32_gemm"] += 1
            else:
                stats["filtered_other"] += 1
            return

        if is_legacy:
            stats["legacy_kept"] += 1
        key = (enriched["problem_id"], enriched["seed_ast_hash"])
        prev = dedup.get(key)
        if prev is None or _mode_a_seed_rank(enriched) > _mode_a_seed_rank(prev):
            dedup[key] = enriched

    for row in exported_mode_a_rows:
        _process(row, source_file=None, is_legacy=False)
    for src_file, row in legacy_mode_a_rows:
        _process(row, source_file=src_file, is_legacy=True)

    merged = sorted(
        dedup.values(),
        key=lambda r: (
            str(r.get("family") or ""),
            str(r.get("problem_id") or ""),
            float(r.get("seed_speedup_vs_compile") or 0.0),
            str(r.get("seed_ast_hash") or ""),
        ),
    )
    stats["merged_unique"] = len(merged)
    return merged, quarantined, stats


def _extract_row_prompt_texts(row: Mapping[str, Any]) -> list[str]:
    texts: list[str] = []
    for key in ("user_prompt", "prompt", "shared_prefix"):
        val = row.get(key)
        if isinstance(val, list):
            for item in val:
                item_txt = _prompt_to_text(item).strip()
                if item_txt:
                    texts.append(item_txt)
            joined = _prompt_to_text(val).strip()
            if joined and joined not in texts:
                texts.append(joined)
        else:
            txt = _prompt_to_text(val).strip()
            if txt:
                texts.append(txt)
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, Mapping) and m.get("role") == "user":
                content = _prompt_to_text(m.get("content")).strip()
                if content:
                    texts.append(content)
    return texts


def _extract_row_dag_seeds(row: Mapping[str, Any], tid: str) -> list[tuple[str, int]]:
    """Extract all candidate problem/DAG seeds from a row across all 6 export schemas."""
    found: list[tuple[str, int]] = []
    seen: set[int] = set()

    def _add(label: str, raw_val: Any) -> None:
        if raw_val is None or isinstance(raw_val, bool):
            return
        with contextlib.suppress(TypeError, ValueError):
            sd = int(raw_val)
            if sd not in seen:
                seen.add(sd)
                found.append((label, sd))

    _add("id_seed", extract_dag_seed_from_id(tid))
    _add("id_suffix_seed", _extract_seed_from_id(tid))
    _add("problem_seed", row.get("problem_seed"))
    _add("row_seed", row.get("seed"))

    raw_meta = row.get("raw_metadata")
    if isinstance(raw_meta, Mapping):
        _add("raw_metadata.problem_seed", raw_meta.get("problem_seed"))

    ans = _parse_answer_mapping(row.get("answer"))
    if ans:
        _add("answer.problem_seed", ans.get("problem_seed"))
        _add("answer.seed", ans.get("seed"))

    return found


def merge_harvested_dpo_pairs(
    exported_dpo_rows: Sequence[Mapping[str, Any]],
    harvested_dpo_rows: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    spec_index: Mapping[str, Mapping[str, Any]],
    exclusions: EvalExclusionBundle,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Firewall-check, WC-filter, and merge pre-curated harvested DPO pairs into canonical ``dpo_pairs.jsonl``."""
    merged: list[dict[str, Any]] = [dict(r) for r in exported_dpo_rows]
    seen_keys: set[tuple[str, str, str]] = {
        (str(r.get("target_id") or ""), str(r.get("chosen") or ""), str(r.get("rejected") or "")) for r in merged
    }
    quarantined: list[dict[str, Any]] = []
    stats = {
        "harvested_dpo_input": len(harvested_dpo_rows),
        "harvested_dpo_kept": 0,
        "harvested_dpo_deduped": 0,
        "harvested_dpo_wc_filtered": 0,
        "harvested_dpo_filtered_other": 0,
        "harvested_dpo_quarantined_eval": 0,
    }

    for src_file, row in harvested_dpo_rows:
        tid = str(row.get("target_id") or row.get("problem_id") or "").strip()
        if not tid:
            stats["harvested_dpo_filtered_other"] += 1
            continue
        if bool(row.get("chosen_wc_flagged", False)) or bool(row.get("wc_flagged", False)):
            stats["harvested_dpo_wc_filtered"] += 1
            continue

        chosen = str(row.get("chosen") or "").strip()
        rejected = str(row.get("rejected") or row.get("neg_raw_completion") or "").strip()
        if not chosen or not rejected or chosen == rejected:
            stats["harvested_dpo_filtered_other"] += 1
            continue

        spec = spec_index.get(tid) or {}
        prompt_text = _prompt_to_text(row.get("prompt") or row.get("user_prompt") or spec.get("prompt")).strip()
        ref_code = str(row.get("reference_code") or spec.get("reference_code") or "").strip()
        if not ref_code and prompt_text:
            ref_code = extract_reference_code_from_text(prompt_text)

        seed_raw = row.get("problem_seed")
        if seed_raw is None:
            seed_raw = row.get("seed") if row.get("seed") is not None else spec.get("seed")
        seed_int: int | None = None
        if seed_raw is not None and not isinstance(seed_raw, bool):
            with contextlib.suppress(TypeError, ValueError):
                seed_int = int(seed_raw)

        firewall_rec = AnnotatedTrajectoryRecord(
            dataset_split=str(row.get("dataset_split") or "prod_rl_train"),
            target_id=tid,
            user_prompt=prompt_text,
            reference_code=ref_code,
            reference_sha256=str(row.get("reference_sha256") or row.get("reference_code_sha256") or ""),
            is_eval_holdout=bool(row.get("is_eval_holdout", False)),
            raw_metadata={"problem_seed": seed_int} if seed_int is not None else {},
        )
        q_reason = classify_eval_holdout_reason(
            firewall_rec,
            exclusion_ids=exclusions.target_ids,
            exclusion_ref_hashes=exclusions.ref_sha256s,
            exclusion_ref_ast_hashes=exclusions.ref_ast_hashes,
            exclusion_ref_snippet_hashes=exclusions.ref_snippet_sha256s,
            exclusion_seeds=exclusions.dag_seeds,
            include_canonical_halobench=exclusions.include_canonical_halobench,
        )
        if q_reason is not None:
            stats["harvested_dpo_quarantined_eval"] += 1
            quarantined.append(
                {
                    **dict(row),
                    "target_id": tid,
                    "is_eval_holdout": True,
                    "quarantine_reason": q_reason,
                    "source_schema": "harvested_dpo_pair",
                    "source_file": src_file,
                }
            )
            continue

        pkey = (tid, chosen, rejected)
        if pkey in seen_keys:
            stats["harvested_dpo_deduped"] += 1
            continue
        seen_keys.add(pkey)

        ch_spd = float(
            row.get("chosen_speedup") if row.get("chosen_speedup") is not None else (row.get("pos_speedup") or 0.0)
        )
        rej_spd = float(
            row.get("rejected_speedup") if row.get("rejected_speedup") is not None else (row.get("neg_speedup") or 0.0)
        )
        rej_wc = bool(row.get("rejected_wc_flagged", False))
        reason = (
            "wc_flagged_rejected"
            if rej_wc
            else str(row.get("rejection_reason") or row.get("neg_reason") or "harvested_dpo")
        )

        merged.append(
            {
                "target_id": tid,
                "dataset_split": "prod_rl_train",
                "is_eval_holdout": False,
                "system_prompt": str(row.get("system_prompt") or KERNELFORGE_SYSTEM_PROMPT),
                "prompt": prompt_text,
                "chosen": chosen,
                "rejected": rejected,
                "chosen_speedup": round(ch_spd, 5),
                "rejected_speedup": round(rej_spd, 5),
                "speedup_delta": round(ch_spd - rej_spd, 5),
                "chosen_reasoning_tokens": int(row.get("chosen_reasoning_tokens") or 0),
                "rejected_reasoning_tokens": int(row.get("rejected_reasoning_tokens") or 0),
                "chosen_outcome_tag": str(row.get("chosen_outcome_tag") or "pass_fast"),
                "rejected_outcome_tag": str(
                    row.get("rejected_outcome_tag") or ("wc_flagged" if rej_wc else "harvested_neg")
                ),
                "chosen_arm": str(row.get("chosen_arm") or row.get("pos_source") or "harvested_winner"),
                "rejected_arm": str(row.get("rejected_arm") or row.get("neg_source") or "harvested_neg"),
                "rejection_reason": reason,
                "source_file": src_file,
            }
        )
        stats["harvested_dpo_kept"] += 1

    return merged, quarantined, stats


def verify_zero_contamination_on_rows(
    export_rows_by_file: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    exclusions: EvalExclusionBundle,
    strict: bool = True,
) -> dict[str, Any]:
    """Run final 7-layer zero-contamination audit across all 6 trainable exports and sign a SHA-256 certificate."""
    violations_by_layer: dict[str, int] = {
        "is_eval_holdout_flag": 0,
        "holdout_split": 0,
        "excluded_target_id": 0,
        "excluded_dag_seed": 0,
        "excluded_ref_sha256": 0,
        "excluded_ref_snippet_sha256": 0,
        "excluded_ref_ast_hash": 0,
    }
    violations_sample: list[dict[str, Any]] = []
    rows_verified = 0
    file_digests: dict[str, str] = {}

    def _record_violation(layer: str, fname: str, idx: int, tid: str, detail: str = "") -> None:
        violations_by_layer[layer] += 1
        if len(violations_sample) < 20:
            violations_sample.append(
                {
                    "layer": layer,
                    "file": fname,
                    "row_index": idx,
                    "target_id": tid,
                    **({"detail": detail} if detail else {}),
                }
            )

    for fname in TRAINABLE_EXPORT_FILENAMES:
        rows = export_rows_by_file.get(fname, ())
        hasher = hashlib.sha256()
        for idx, row in enumerate(rows):
            rows_verified += 1
            hasher.update(json.dumps(dict(row), sort_keys=True, ensure_ascii=False).encode("utf-8"))
            hasher.update(b"\n")

            tid = str(row.get("target_id") or row.get("problem_id") or "").strip()
            split_val = str(row.get("dataset_split") or "prod_rl_train")

            if bool(row.get("is_eval_holdout")):
                _record_violation("is_eval_holdout_flag", fname, idx, tid)
            if is_split_eval_holdout(split_val):
                _record_violation("holdout_split", fname, idx, tid, detail=split_val)
            if tid and tid in exclusions.target_ids:
                _record_violation("excluded_target_id", fname, idx, tid)

            for seed_src, cand_sd in _extract_row_dag_seeds(row, tid):
                if cand_sd in exclusions.dag_seeds:
                    _record_violation("excluded_dag_seed", fname, idx, tid, detail=f"{seed_src}={cand_sd}")
                    break

            ref_code = str(row.get("reference_code") or "").strip()
            prompt_texts = _extract_row_prompt_texts(row)
            prompt_refs = [r for txt in prompt_texts if (r := extract_reference_code_from_text(txt))]

            # Check raw/stripped SHA-256
            sha_hit = False
            for sha_key in ("reference_sha256", "reference_code_sha256"):
                sha_val = str(row.get(sha_key) or "").strip()
                if sha_val and sha_val in exclusions.ref_sha256s:
                    sha_hit = True
            for src in (ref_code, *prompt_refs):
                if src and (
                    hashlib.sha256(src.encode("utf-8")).hexdigest() in exclusions.ref_sha256s
                    or hashlib.sha256(src.strip().encode("utf-8")).hexdigest() in exclusions.ref_sha256s
                ):
                    sha_hit = True
            if sha_hit:
                _record_violation("excluded_ref_sha256", fname, idx, tid)

            # Check whitespace-normalized snippet SHA-256
            snip_hit = False
            for blob in (ref_code, *prompt_texts):
                if blob:
                    snip_h = extract_ref_snippet_sha256(blob)
                    if snip_h and snip_h in exclusions.ref_snippet_sha256s:
                        snip_hit = True
                        break
            if snip_hit:
                _record_violation("excluded_ref_snippet_sha256", fname, idx, tid)

            # Check normalized & alpha-normalized AST hash
            ast_hit = False
            for src in (ref_code, *prompt_refs):
                if src and (collect_reference_ast_hashes(src) & exclusions.ref_ast_hashes):
                    ast_hit = True
                    break
            if ast_hit:
                _record_violation("excluded_ref_ast_hash", fname, idx, tid)

        file_digests[fname] = hasher.hexdigest()

    total_violations = sum(violations_by_layer.values())
    cert_payload: dict[str, Any] = {
        "status": "PASS" if total_violations == 0 else "FAIL",
        "passed": total_violations == 0,
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "strict_mode": bool(strict),
        "files_verified": list(TRAINABLE_EXPORT_FILENAMES),
        "rows_verified": rows_verified,
        "violations_by_layer": violations_by_layer,
        "total_violations": total_violations,
        "violations_sample": violations_sample,
        "exclusion_counts": {
            "target_ids": len(exclusions.target_ids),
            "dag_seeds": len(exclusions.dag_seeds),
            "ref_sha256s": len(exclusions.ref_sha256s),
            "ref_snippet_sha256s": len(exclusions.ref_snippet_sha256s),
            "ref_ast_hashes": len(exclusions.ref_ast_hashes),
            "include_canonical_halobench": bool(exclusions.include_canonical_halobench),
            "halobench_refs_loaded": int(exclusions.halobench_refs_loaded),
        },
        "export_content_sha256": file_digests,
    }
    cert_sig = hashlib.sha256(json.dumps(cert_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    cert_payload["certificate_sha256"] = cert_sig

    if strict and total_violations > 0:
        raise RuntimeError(
            f"Strict zero-contamination verification FAILED with {total_violations} violation(s): "
            f"{json.dumps(violations_by_layer)} | sample={violations_sample[:3]}"
        )
    return cert_payload


def _load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def render_master_report_md(card: Mapping[str, Any]) -> str:
    """Render crisp human-readable Markdown report for the Master Recursive RL Bundle."""
    cert = card["zero_contamination_certificate"]
    dedup = card["dedup_summary"]
    ing = card["ingestion_summary"]
    exp = card["export_counts"]
    spd = card["speedup_distribution"]
    srcs = card["input_sources"]

    lines: list[str] = [
        f"# KernelForge Master Recursive Dataset Report (`{card['bundle_version']}`)",
        "",
        f"- **Generated (UTC):** `{card['generated_at_utc']}`",
        f"- **Dry Run:** `{card['dry_run']}`",
        f"- **Bundle Path:** `{card['output_dir']}`",
        "",
        "## Zero-Contamination Certificate",
        "",
        f"- **Status:** `{'PASS' if cert['passed'] else 'FAIL'}` (`total_violations={cert['total_violations']}`)",
        f"- **Rows Verified Across 6 Exports:** `{cert['rows_verified']}`",
        f"- **Certificate SHA-256:** `{cert['certificate_sha256']}`",
        f"- **Exclusion Sets:** `target_ids={cert['exclusion_counts']['target_ids']}`, "
        f"`dag_seeds={cert['exclusion_counts']['dag_seeds']}`, "
        f"`ref_sha256={cert['exclusion_counts']['ref_sha256s']}`, "
        f"`snippet_sha256={cert['exclusion_counts']['ref_snippet_sha256s']}`, "
        f"`ref_ast={cert['exclusion_counts']['ref_ast_hashes']}` "
        f"(canonical HaloBench=`{cert['exclusion_counts']['include_canonical_halobench']}`, "
        f"refs_loaded=`{cert['exclusion_counts']['halobench_refs_loaded']}`)",
        "",
        "## Export Counts",
        "",
        "| Export File | Rows |",
        "| --- | ---: |",
        f"| `sft_gold.jsonl` | {exp['sft_gold']} |",
        f"| `cold_start_sft.jsonl` | {exp['cold_start_sft']} |",
        f"| `mode_a_seeds.jsonl` | {exp['mode_a_seeds']} |",
        f"| `dpo_pairs.jsonl` | {exp['dpo_pairs']} |",
        f"| `contrastive_hindsight.jsonl` | {exp['contrastive_hindsight']} |",
        f"| `frontier_distill_sft.jsonl` | {exp['frontier_distill_sft']} |",
        f"| `eval_holdout_audit.jsonl` (quarantined) | {exp['eval_holdout_audit']} |",
        "",
        "## Ingestion & Deduplication Summary",
        "",
        f"- **Input Files:** annotated=`{len(srcs['annotated_files'])}`, "
        f"harvested_winners=`{len(srcs['harvested_winners_files'])}`, "
        f"legacy_mode_a=`{len(srcs['legacy_mode_a_seed_files'])}`, "
        f"train_specs=`{len(srcs['train_spec_files'])}`, "
        f"eval_suites=`{len(srcs['eval_suite_files'])}`, "
        f"skipped=`{len(srcs['skipped_files'])}`",
        f"- **Trajectories:** raw=`{ing['raw_records_total']}` -> quarantined=`{ing['quarantined_total']}` -> "
        f"clean=`{dedup['before_dedup']}` -> deduplicated=`{dedup['after_dedup']}` "
        f"(`{dedup['duplicates_collapsed']}` collapsed, `{dedup['unique_targets']}` unique targets)",
        f"- **Spec Backfilled Records:** `{ing['spec_backfilled_count']}`",
        f"- **Legacy Mode-A Seeds:** raw=`{ing['legacy_mode_a_raw']}`, kept=`{ing['legacy_mode_a_kept']}`, "
        f"filtered_cublas_fp32=`{ing['legacy_mode_a_filtered_cublas']}`, quarantined=`{ing['legacy_mode_a_quarantined']}`",
        "",
        "## Per-Cycle Cumulative Growth",
        "",
        "| Cycle | Raw | Quarantined | Clean | New Unique | Cum Unique | Cum Targets | Cum Passing | Cum >=1.0x | Cum >=1.2x |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in card["per_cycle_growth"]:
        lines.append(
            f"| `{row['cycle']}` | {row['raw_records']} | {row['quarantined_records']} | {row['clean_records']} | "
            f"{row['new_unique_records']} | {row['cumulative_unique_records']} | {row['cumulative_unique_targets']} | "
            f"{row['cumulative_passing_unique']} | {row['cumulative_winners_ge_1x']} | {row['cumulative_winners_ge_1_2x']} |"
        )
    if not card["per_cycle_growth"]:
        lines.append("| _(none)_ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |")

    lines.extend(
        [
            "",
            "## Speedup Distribution (Passing, WC-Clean Unique Trajectories)",
            "",
            f"- **Count:** `{spd['count']}` | **p25:** `{spd['p25']}` | **p50:** `{spd['p50']}` | "
            f"**p75:** `{spd['p75']}` | **p90:** `{spd['p90']}` | **max:** `{spd['max']}`",
            "",
            "| Speedup Bucket | Count |",
            "| --- | ---: |",
        ]
    )
    for bucket_label, cnt in spd["histogram"].items():
        lines.append(f"| `{bucket_label}` | {cnt} |")

    lines.extend(
        [
            "",
            "## Family Coverage",
            "",
            "| Family | Total | Unique Targets | Passing | >=1.0x | >=1.2x | Max Speedup |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for fam, stats in card["family_coverage"].items():
        lines.append(
            f"| `{fam}` | {stats['total_records']} | {stats['unique_targets']} | {stats['passing_count']} | "
            f"{stats['winners_ge_1x']} | {stats['winners_ge_1_2x']} | {stats['max_speedup']:.3f}x |"
        )
    if not card["family_coverage"]:
        lines.append("| _(none)_ | 0 | 0 | 0 | 0 | 0 | 0.000x |")

    if srcs["skipped_files"]:
        lines.extend(["", "## Skipped Non-Training Files", ""])
        for item in srcs["skipped_files"]:
            lines.append(f"- `{item['path']}` (`{item['reason']}`)")

    lines.append("")
    return "\n".join(lines)


def aggregate_kernelforge_datasets(
    *,
    annotated_globs: Sequence[str] | None = None,
    legacy_mode_a_seeds: Sequence[str] | None = None,
    harvested_winners_globs: Sequence[str] | None = None,
    harvested_dpo_globs: Sequence[str] | None = None,
    train_spec_globs: Sequence[str] | None = None,
    eval_suite_globs: Sequence[str] | None = None,
    out_dir: str | Path = "/tmp/kernelforge_master_bundle",
    bundle_version: str = "master_v1",
    arch: str = "SM90",
    include_canonical_halobench: bool = True,
    strict_zero_contamination: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run end-to-end multi-schema ingestion, 7-layer firewall, dedup, RL export, and zero-contamination audit."""
    annotated_files, skipped_annotated = expand_input_globs(annotated_globs, skip_non_training=True)
    winner_files, skipped_winners = expand_input_globs(harvested_winners_globs, skip_non_training=True)
    dpo_files, skipped_dpo = expand_input_globs(harvested_dpo_globs, skip_non_training=True)
    legacy_seed_files, skipped_legacy = expand_input_globs(legacy_mode_a_seeds, skip_non_training=True)
    all_skipped = [*skipped_annotated, *skipped_winners, *skipped_dpo, *skipped_legacy]

    spec_index, train_spec_files = load_train_spec_index(train_spec_globs)
    exclusions = load_eval_exclusion_bundle(
        eval_suite_globs,
        include_canonical_halobench=include_canonical_halobench,
    )

    clean_trainable_raw: list[AnnotatedTrajectoryRecord] = []
    quarantined_trajectories: list[tuple[AnnotatedTrajectoryRecord, str]] = []
    quarantine_reasons: Counter[str] = Counter()
    cycle_raw_counts: Counter[str] = Counter()
    cycle_quarantined_counts: Counter[str] = Counter()
    by_source_kind: Counter[str] = Counter()
    spec_backfilled_count = 0

    # 1a. Ingest AnnotatedTrajectoryRecord JSONLs
    for path in annotated_files:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt JSON line in %s", path)
                continue
            if not isinstance(row, Mapping):
                continue
            by_source_kind["annotated_jsonl"] += 1
            cycle = infer_source_cycle(path, row)
            cycle_raw_counts[cycle] += 1

            rec = AnnotatedTrajectoryRecord.from_dict(row)
            rec, was_backfilled = _enrich_record_with_spec(
                rec,
                spec_index,
                source_file=str(path),
                source_cycle=cycle,
            )
            if was_backfilled:
                spec_backfilled_count += 1
            rec = _ensure_v2_annotations(rec)

            reason = classify_eval_holdout_reason(
                rec,
                exclusion_ids=exclusions.target_ids,
                exclusion_ref_hashes=exclusions.ref_sha256s,
                exclusion_ref_ast_hashes=exclusions.ref_ast_hashes,
                exclusion_ref_snippet_hashes=exclusions.ref_snippet_sha256s,
                exclusion_seeds=exclusions.dag_seeds,
                include_canonical_halobench=exclusions.include_canonical_halobench,
            )
            if reason is not None:
                quarantine_reasons[reason] += 1
                cycle_quarantined_counts[cycle] += 1
                meta = dict(rec.raw_metadata)
                meta["quarantine_reason"] = reason
                quarantined_trajectories.append((replace(rec, is_eval_holdout=True, raw_metadata=meta), reason))
            else:
                clean_trainable_raw.append(rec)

    # 1b. Ingest Harvested Winners custom schemas (scaf_sdpo & v76)
    for path in winner_files:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt JSON line in %s", path)
                continue
            if not isinstance(row, Mapping):
                continue
            by_source_kind["harvested_winners"] += 1
            cycle = infer_source_cycle(path, row)
            cycle_raw_counts[cycle] += 1

            rec, was_backfilled = normalize_harvested_winner_row(
                row,
                spec_index=spec_index,
                source_file=str(path),
                source_cycle=cycle,
            )
            if was_backfilled:
                spec_backfilled_count += 1

            reason = classify_eval_holdout_reason(
                rec,
                exclusion_ids=exclusions.target_ids,
                exclusion_ref_hashes=exclusions.ref_sha256s,
                exclusion_ref_ast_hashes=exclusions.ref_ast_hashes,
                exclusion_ref_snippet_hashes=exclusions.ref_snippet_sha256s,
                exclusion_seeds=exclusions.dag_seeds,
                include_canonical_halobench=exclusions.include_canonical_halobench,
            )
            if reason is not None:
                quarantine_reasons[reason] += 1
                cycle_quarantined_counts[cycle] += 1
                meta = dict(rec.raw_metadata)
                meta["quarantine_reason"] = reason
                quarantined_trajectories.append((replace(rec, is_eval_holdout=True, raw_metadata=meta), reason))
            else:
                clean_trainable_raw.append(rec)

    # 1c. Read legacy Mode-A seed bank files
    legacy_mode_a_rows: list[tuple[str, dict[str, Any]]] = []
    for path in legacy_seed_files:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt JSON line in %s", path)
                continue
            if isinstance(row, Mapping):
                legacy_mode_a_rows.append((str(path), dict(row)))

    # 1d. Read pre-curated harvested DPO pair files (WC-audited)
    harvested_dpo_rows: list[tuple[str, dict[str, Any]]] = []
    for path in dpo_files:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt JSON line in %s", path)
                continue
            if isinstance(row, Mapping):
                harvested_dpo_rows.append((str(path), dict(row)))

    # 2. Cross-cycle best-record deduplication on clean trainable records
    deduped_trainable, dedup_summary = deduplicate_trainable_records(clean_trainable_raw)
    per_cycle_growth = _compute_per_cycle_growth(cycle_raw_counts, cycle_quarantined_counts, clean_trainable_raw)
    family_coverage = _compute_family_coverage(deduped_trainable)
    speedup_distribution = _compute_speedup_distribution(deduped_trainable)

    bundle_dir = Path(out_dir) / bundle_version

    # 3. Export RL datasets (or build in memory on --dry-run) + merge legacy Mode-A seeds & harvested DPO pairs
    if dry_run:
        trainable_with_roles = _assign_teacher_student_roles(deduped_trainable)
        sft_rows, raw_mode_a_rows, raw_dpo_rows, hindsight_rows, frontier_distill_rows = _build_rl_export_buckets(
            trainable_with_roles, arch=arch
        )
        cold_start_rows = _build_cold_start_sft_rows(trainable_with_roles, arch=arch)
        merged_mode_a_rows, quarantined_mode_a, mode_a_stats = merge_mode_a_seeds(
            raw_mode_a_rows,
            legacy_mode_a_rows,
            spec_index=spec_index,
            exclusions=exclusions,
        )
        merged_dpo_rows, quarantined_dpo, dpo_stats = merge_harvested_dpo_pairs(
            raw_dpo_rows,
            harvested_dpo_rows,
            spec_index=spec_index,
            exclusions=exclusions,
        )
        all_quarantined_audit_rows = [
            *({**rec.to_dict(), "quarantine_reason": reason} for rec, reason in quarantined_trajectories),
            *quarantined_mode_a,
            *quarantined_dpo,
        ]
        export_rows_by_file: dict[str, list[dict[str, Any]]] = {
            "sft_gold.jsonl": sft_rows,
            "cold_start_sft.jsonl": cold_start_rows,
            "mode_a_seeds.jsonl": merged_mode_a_rows,
            "dpo_pairs.jsonl": merged_dpo_rows,
            "contrastive_hindsight.jsonl": hindsight_rows,
            "frontier_distill_sft.jsonl": frontier_distill_rows,
        }
    else:
        combined_for_export = [*deduped_trainable, *(rec for rec, _ in quarantined_trajectories)]
        dataset_card = export_rl_datasets(
            combined_for_export,
            bundle_dir,
            allow_eval_holdout=False,
            eval_exclusion_target_ids=exclusions.target_ids,
            eval_exclusion_ref_hashes=exclusions.ref_sha256s,
            exclusion_ref_ast_hashes=exclusions.ref_ast_hashes,
            exclusion_ref_snippet_hashes=exclusions.ref_snippet_sha256s,
            exclusion_seeds=exclusions.dag_seeds,
            include_canonical_halobench=exclusions.include_canonical_halobench,
            arch=arch,
        )
        exported_mode_a = _load_jsonl_rows(bundle_dir / "mode_a_seeds.jsonl")
        merged_mode_a_rows, quarantined_mode_a, mode_a_stats = merge_mode_a_seeds(
            exported_mode_a,
            legacy_mode_a_rows,
            spec_index=spec_index,
            exclusions=exclusions,
        )
        _write_jsonl(bundle_dir / "mode_a_seeds.jsonl", merged_mode_a_rows)

        exported_dpo = _load_jsonl_rows(bundle_dir / "dpo_pairs.jsonl")
        merged_dpo_rows, quarantined_dpo, dpo_stats = merge_harvested_dpo_pairs(
            exported_dpo,
            harvested_dpo_rows,
            spec_index=spec_index,
            exclusions=exclusions,
        )
        if harvested_dpo_rows:
            _write_jsonl(bundle_dir / "dpo_pairs.jsonl", merged_dpo_rows)

        # Append any quarantined legacy Mode-A seeds / harvested DPO pairs into eval_holdout_audit.jsonl
        existing_audit = _load_jsonl_rows(bundle_dir / "eval_holdout_audit.jsonl")
        all_quarantined_audit_rows = [*existing_audit, *quarantined_mode_a, *quarantined_dpo]
        if quarantined_mode_a or quarantined_dpo:
            _write_jsonl(bundle_dir / "eval_holdout_audit.jsonl", all_quarantined_audit_rows)

        # Keep dataset_card.json synced with merged mode_a_seeds_count & dpo_pairs_count
        dataset_card["exports"]["mode_a_seeds_count"] = len(merged_mode_a_rows)
        dataset_card["exports"]["dpo_pairs_count"] = len(merged_dpo_rows)
        (bundle_dir / "dataset_card.json").write_text(json.dumps(dataset_card, indent=2) + "\n", encoding="utf-8")

        # Post-write readback from disk for zero-contamination verification across ALL 6 trainable files!
        export_rows_by_file = {fname: _load_jsonl_rows(bundle_dir / fname) for fname in TRAINABLE_EXPORT_FILENAMES}

    for qrow in (*quarantined_mode_a, *quarantined_dpo):
        quarantine_reasons[str(qrow.get("quarantine_reason") or "excluded_eval_holdout")] += 1

    # 4. Final zero-contamination verification pass & signed certificate
    zero_contam_cert = verify_zero_contamination_on_rows(
        export_rows_by_file,
        exclusions=exclusions,
        strict=strict_zero_contamination,
    )

    export_counts = {
        "sft_gold": len(export_rows_by_file["sft_gold.jsonl"]),
        "cold_start_sft": len(export_rows_by_file["cold_start_sft.jsonl"]),
        "mode_a_seeds": len(export_rows_by_file["mode_a_seeds.jsonl"]),
        "dpo_pairs": len(export_rows_by_file["dpo_pairs.jsonl"]),
        "contrastive_hindsight": len(export_rows_by_file["contrastive_hindsight.jsonl"]),
        "frontier_distill_sft": len(export_rows_by_file["frontier_distill_sft.jsonl"]),
        "eval_holdout_audit": len(all_quarantined_audit_rows),
    }

    master_card: dict[str, Any] = {
        "schema_version": "kernelforge.master_dataset_card.v1",
        "bundle_version": str(bundle_version),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dry_run": bool(dry_run),
        "output_dir": str(bundle_dir),
        "input_sources": {
            "annotated_files": [str(p) for p in annotated_files],
            "harvested_winners_files": [str(p) for p in winner_files],
            "harvested_dpo_files": [str(p) for p in dpo_files],
            "legacy_mode_a_seed_files": [str(p) for p in legacy_seed_files],
            "train_spec_files": train_spec_files,
            "eval_suite_files": exclusions.eval_suite_files,
            "skipped_files": all_skipped,
        },
        "ingestion_summary": {
            "raw_records_total": int(sum(by_source_kind.values())),
            "by_source_kind": dict(sorted(by_source_kind.items())),
            "quarantined_total": (
                len(quarantined_trajectories)
                + int(mode_a_stats["quarantined_eval"])
                + int(dpo_stats["harvested_dpo_quarantined_eval"])
            ),
            "quarantine_reasons": dict(sorted(quarantine_reasons.items())),
            "clean_trainable_before_dedup": len(clean_trainable_raw),
            "spec_backfilled_count": spec_backfilled_count,
            "legacy_mode_a_raw": int(mode_a_stats["legacy_input"]),
            "legacy_mode_a_kept": int(mode_a_stats["legacy_kept"]),
            "legacy_mode_a_filtered_cublas": int(mode_a_stats["legacy_filtered_cublas_fp32_gemm"]),
            "mode_a_filtered_cublas_total": int(mode_a_stats["filtered_cublas_fp32_gemm"]),
            "legacy_mode_a_quarantined": int(mode_a_stats["quarantined_eval"]),
            "harvested_dpo_raw": int(dpo_stats["harvested_dpo_input"]),
            "harvested_dpo_kept": int(dpo_stats["harvested_dpo_kept"]),
            "harvested_dpo_deduped": int(dpo_stats["harvested_dpo_deduped"]),
            "harvested_dpo_wc_filtered": int(dpo_stats["harvested_dpo_wc_filtered"]),
            "harvested_dpo_quarantined": int(dpo_stats["harvested_dpo_quarantined_eval"]),
        },
        "dedup_summary": dedup_summary,
        "per_cycle_growth": per_cycle_growth,
        "family_coverage": family_coverage,
        "speedup_distribution": speedup_distribution,
        "export_counts": export_counts,
        "zero_contamination_certificate": zero_contam_cert,
    }

    report_md = render_master_report_md(master_card)
    if not dry_run:
        bundle_dir.mkdir(parents=True, exist_ok=True)
        (bundle_dir / "master_dataset_card.json").write_text(
            json.dumps(master_card, indent=2) + "\n",
            encoding="utf-8",
        )
        (bundle_dir / "master_dataset_report.md").write_text(report_md, encoding="utf-8")

    return master_card


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate KernelForge trajectories, winners, and Mode-A seeds into a zero-contamination RL bundle."
    )
    parser.add_argument(
        "--annotated-globs",
        nargs="+",
        default=[],
        help="Globs or paths to prod_rl_train annotated trajectory JSONL files.",
    )
    parser.add_argument(
        "--legacy-mode-a-seeds",
        nargs="*",
        default=[],
        help="Optional globs or paths to legacy 25-key Mode-A seed bank JSONLs.",
    )
    parser.add_argument(
        "--harvested-winners-globs",
        nargs="*",
        default=[],
        help="Optional globs or paths to custom harvested winner JSONLs (scaf_sdpo, v76, lowering_rl).",
    )
    parser.add_argument(
        "--harvested-dpo-globs",
        nargs="*",
        default=[],
        help="Optional globs or paths to pre-curated WC-audited DPO pair JSONLs.",
    )
    parser.add_argument(
        "--train-spec-globs",
        nargs="*",
        default=[],
        help="Read-only globs or paths to train_op_dag_env*.jsonl for spec metadata backfill.",
    )
    parser.add_argument(
        "--eval-suite-globs",
        nargs="*",
        default=[],
        help="Globs or paths to ALL eval suites (Ring-1, Ring-2 v1/v3/v4/v5, Gate #4, OOD-Math).",
    )
    parser.add_argument(
        "--out-dir",
        default=data_path("kernelforge", "master_rl_bundles"),
        help="Base output directory; versioned bundle is written to <out-dir>/<bundle-version>/.",
    )
    parser.add_argument(
        "--bundle-version",
        default="master_v1",
        help="Version subdirectory name for the aggregated RL bundle (default: master_v1).",
    )
    parser.add_argument(
        "--arch",
        default="SM90",
        help="Target GPU architecture metadata tag (default: SM90).",
    )
    parser.add_argument(
        "--include-canonical-halobench",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically exclude canonical HaloBench target IDs + reference hashes (default: True).",
    )
    parser.add_argument(
        "--strict-zero-contamination",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail with non-zero exit if any post-write contamination violation is detected (default: True).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full ingestion, firewall, dedup, stats, and contamination audit without writing files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    try:
        card = aggregate_kernelforge_datasets(
            annotated_globs=args.annotated_globs,
            legacy_mode_a_seeds=args.legacy_mode_a_seeds,
            harvested_winners_globs=args.harvested_winners_globs,
            harvested_dpo_globs=args.harvested_dpo_globs,
            train_spec_globs=args.train_spec_globs,
            eval_suite_globs=args.eval_suite_globs,
            out_dir=args.out_dir,
            bundle_version=args.bundle_version,
            arch=args.arch,
            include_canonical_halobench=bool(args.include_canonical_halobench),
            strict_zero_contamination=bool(args.strict_zero_contamination),
            dry_run=bool(args.dry_run),
        )
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1

    print(json.dumps(card, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
