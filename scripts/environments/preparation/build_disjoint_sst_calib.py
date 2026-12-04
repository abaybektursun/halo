#!/usr/bin/env python
"""Build a 100% disjoint, input-only general-capability calibration JSONL for THM-B3 SST protection.

Samples input-only prompts (NO gold answers, choices, or labels) from public **train** splits of
ARC-Challenge, HellaSwag, and GSM8K, and enforces hard automated contamination assertions against
held-out ``general_check_eval.jsonl`` (and optionally the full public held-out eval splits):
- 0 exact string overlaps
- 0 normalized string overlaps
- 0 normalized 80-character prefix overlaps (both raw and wrapper-stripped core text)
- 0 source ID overlaps
- Strict schema: every row contains ONLY ``{"id", "task", "prompt"}``

Usage:
    python scripts/environments/preparation/build_disjoint_sst_calib.py \
        --eval_jsonl /home/ubuntu/halo-scratch/kf_suites/general_check_eval.jsonl \
        --output_path /home/ubuntu/halo-scratch/kf_suites/sst_calib_disjoint.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_LEADING_QUESTION_RE = re.compile(r"^question:\s*", re.IGNORECASE)
_TRAILING_ANSWER_RE = re.compile(r"\s*answer:\s*$", re.IGNORECASE)
_ALLOWED_ROW_KEYS = frozenset({"id", "task", "prompt"})


def normalize_text(text: str) -> str:
    """Lowercase and collapse all whitespace runs to a single space."""
    return _WS_RE.sub(" ", str(text).strip().lower())


def normalize_core_text(text: str) -> str:
    """Normalize text and strip common Question:/Answer: wrappers for strict prefix comparison."""
    norm = normalize_text(text)
    norm = _LEADING_QUESTION_RE.sub("", norm)
    norm = _TRAILING_ANSWER_RE.sub("", norm)
    return norm.strip()


def _strip_id_prefix(raw_id: str) -> str:
    """Strip dataset/split prefixes (e.g. ``arc_``, ``arc_train_``) to compare underlying source IDs."""
    text = str(raw_id).strip()
    for prefix in ("arc_train_", "hellaswag_train_", "gsm8k_train_", "arc_", "hellaswag_", "gsm8k_"):
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def _extract_row_texts(row: dict[str, Any]) -> list[str]:
    """Extract all prompt/question/context text fields present on an eval or calibration row."""
    texts: list[str] = []
    for key in ("prompt", "context", "question"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val.strip())
    return texts


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def build_contamination_index(
    eval_rows: list[dict[str, Any]],
    *,
    prefix_len: int = 80,
) -> dict[str, set[str]]:
    """Build exact, normalized, prefix, and ID lookup sets from held-out eval rows."""
    exact_strings: set[str] = set()
    norm_strings: set[str] = set()
    core_strings: set[str] = set()
    norm_prefixes: set[str] = set()
    core_prefixes: set[str] = set()
    raw_ids: set[str] = set()
    source_ids: set[str] = set()

    for row in eval_rows:
        row_id = str(row.get("id") or "").strip()
        if row_id:
            raw_ids.add(row_id)
            stripped = _strip_id_prefix(row_id)
            # Only block non-sequential source IDs (ARC Mercury/MCAS IDs and HellaSwag ind);
            # GSM8K eval uses sequential 0..49 indices which collide with train 0..49 by index alone.
            if not row_id.startswith("gsm8k_"):
                source_ids.add(stripped)
        for txt in _extract_row_texts(row):
            exact_strings.add(txt)
            n_raw = normalize_text(txt)
            n_core = normalize_core_text(txt)
            if n_raw:
                norm_strings.add(n_raw)
                norm_prefixes.add(n_raw[:prefix_len])
            if n_core:
                core_strings.add(n_core)
                core_prefixes.add(n_core[:prefix_len])

    return {
        "exact_strings": exact_strings,
        "norm_strings": norm_strings,
        "core_strings": core_strings,
        "norm_prefixes": norm_prefixes,
        "core_prefixes": core_prefixes,
        "raw_ids": raw_ids,
        "source_ids": source_ids,
    }


def _row_overlaps_index(
    row: dict[str, Any],
    index: dict[str, set[str]],
    *,
    prefix_len: int = 80,
) -> list[str]:
    """Return list of contamination reasons if ``row`` overlaps ``index`` (empty means clean)."""
    reasons: list[str] = []
    row_id = str(row.get("id") or "").strip()
    if row_id and row_id in index["raw_ids"]:
        reasons.append("exact_id")
    if row_id and not row_id.startswith("gsm8k_") and _strip_id_prefix(row_id) in index["source_ids"]:
        reasons.append("source_id")

    prompt = str(row.get("prompt") or "").strip()
    n_raw = normalize_text(prompt)
    n_core = normalize_core_text(prompt)

    if prompt in index["exact_strings"]:
        reasons.append("exact_string")
    if n_raw in index["norm_strings"] or n_core in index["core_strings"]:
        reasons.append("normalized_string")
    if n_raw[:prefix_len] in index["norm_prefixes"] or n_core[:prefix_len] in index["core_prefixes"]:
        reasons.append(f"prefix_{prefix_len}")
    return reasons


def verify_disjoint_calibration(
    calib_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    expected_count: int | None = None,
    prefix_len: int = 80,
) -> dict[str, Any]:
    """Assert 0 contamination and strict input-only schema on calibration rows vs held-out eval rows."""
    if expected_count is not None and len(calib_rows) != expected_count:
        raise AssertionError(f"Expected {expected_count} calibration rows, got {len(calib_rows)}")

    eval_index = build_contamination_index(eval_rows, prefix_len=prefix_len)
    exact_overlaps = 0
    norm_overlaps = 0
    prefix_overlaps = 0
    id_overlaps = 0
    schema_errors = 0
    seen_ids: set[str] = set()
    seen_exact_prompts: set[str] = set()
    seen_norm_prefixes: set[str] = set()
    internal_duplicates = 0

    for idx, row in enumerate(calib_rows):
        if frozenset(row.keys()) != _ALLOWED_ROW_KEYS:
            schema_errors += 1
            raise AssertionError(
                f"Row {idx} violates strict input-only schema {_ALLOWED_ROW_KEYS}: got {sorted(row.keys())}"
            )
        row_id = row["id"]
        task = row["task"]
        prompt = row["prompt"]
        if not (isinstance(row_id, str) and row_id.strip()):
            raise AssertionError(f"Row {idx} has empty or non-string id")
        if not (isinstance(task, str) and task.strip()):
            raise AssertionError(f"Row {idx} has empty or non-string task")
        if not (isinstance(prompt, str) and prompt.strip()):
            raise AssertionError(f"Row {idx} has empty or non-string prompt")

        n_core = normalize_core_text(prompt)
        pref = n_core[:prefix_len]
        if row_id in seen_ids or prompt in seen_exact_prompts or pref in seen_norm_prefixes:
            internal_duplicates += 1
        seen_ids.add(row_id)
        seen_exact_prompts.add(prompt)
        seen_norm_prefixes.add(pref)

        reasons = _row_overlaps_index(row, eval_index, prefix_len=prefix_len)
        if "exact_string" in reasons:
            exact_overlaps += 1
        if "normalized_string" in reasons:
            norm_overlaps += 1
        if f"prefix_{prefix_len}" in reasons:
            prefix_overlaps += 1
        if "exact_id" in reasons or "source_id" in reasons:
            id_overlaps += 1

    if exact_overlaps or norm_overlaps or prefix_overlaps or id_overlaps or internal_duplicates or schema_errors:
        raise AssertionError(
            "Contamination or schema assertion failed: "
            f"exact_overlaps={exact_overlaps}, norm_overlaps={norm_overlaps}, "
            f"prefix_{prefix_len}_overlaps={prefix_overlaps}, id_overlaps={id_overlaps}, "
            f"internal_duplicates={internal_duplicates}, schema_errors={schema_errors}"
        )

    task_counts: dict[str, int] = {}
    for row in calib_rows:
        t = str(row["task"])
        task_counts[t] = task_counts.get(t, 0) + 1

    return {
        "calib_rows": len(calib_rows),
        "eval_rows_checked": len(eval_rows),
        "task_counts": task_counts,
        "schema_keys": sorted(_ALLOWED_ROW_KEYS),
        "exact_string_overlaps": exact_overlaps,
        "normalized_string_overlaps": norm_overlaps,
        f"normalized_prefix_{prefix_len}_overlaps": prefix_overlaps,
        "id_overlaps": id_overlaps,
        "internal_duplicates": internal_duplicates,
        "schema_errors": schema_errors,
    }


def _load_heldout_split_rows() -> list[dict[str, Any]]:
    """Load full public held-out eval splits (ARC test, HellaSwag validation, GSM8K test) for extra safety."""
    rows: list[dict[str, Any]] = []
    for item in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"):
        q = str(item["question"]).strip()
        rows.append({"id": f"arc_{item['id']}", "context": f"Question: {q}\nAnswer:", "question": q})
    for idx, item in enumerate(load_dataset("Rowan/hellaswag", split="validation")):
        ctx = f"{item['activity_label']}: {item['ctx']}".strip()
        rows.append({"id": f"hellaswag_{item.get('ind', idx)}", "context": ctx})
    for idx, item in enumerate(load_dataset("openai/gsm8k", "main", split="test")):
        rows.append({"id": f"gsm8k_{idx}", "question": str(item["question"]).strip()})
    return rows


def build_disjoint_sst_calib_rows(
    *,
    eval_rows: list[dict[str, Any]],
    arc_count: int = 171,
    hellaswag_count: int = 171,
    gsm8k_count: int = 170,
    seed: int = 20260401,
    prefix_len: int = 80,
    check_heldout_splits: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic input-only SST calibration rows from public train splits with 0 held-out overlap."""
    all_forbidden_rows = list(eval_rows)
    if check_heldout_splits:
        all_forbidden_rows.extend(_load_heldout_split_rows())
    forbidden_index = build_contamination_index(all_forbidden_rows, prefix_len=prefix_len)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_core_prefixes: set[str] = set()
    filtered_counts = {"arc_challenge_train": 0, "hellaswag_train": 0, "gsm8k_train": 0}

    def _try_accept(candidate: dict[str, Any]) -> bool:
        task_name = str(candidate["task"])
        prompt = str(candidate["prompt"]).strip()
        row_id = str(candidate["id"]).strip()
        if not prompt or not row_id:
            filtered_counts[task_name] += 1
            return False
        if _row_overlaps_index(candidate, forbidden_index, prefix_len=prefix_len):
            filtered_counts[task_name] += 1
            return False
        pref = normalize_core_text(prompt)[:prefix_len]
        if row_id in seen_ids or prompt in seen_prompts or pref in seen_core_prefixes:
            filtered_counts[task_name] += 1
            return False
        seen_ids.add(row_id)
        seen_prompts.add(prompt)
        seen_core_prefixes.add(pref)
        selected.append({"id": row_id, "task": task_name, "prompt": prompt})
        return True

    # 1. ARC-Challenge train split (input-only question stem, NO choices or gold answer)
    arc_train = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"))
    rng.shuffle(arc_train)
    arc_taken = 0
    for item in arc_train:
        if arc_taken >= arc_count:
            break
        q = str(item["question"]).strip()
        cand = {
            "id": f"arc_train_{item['id']}",
            "task": "arc_challenge_train",
            "prompt": f"Question: {q}\nAnswer:",
        }
        if _try_accept(cand):
            arc_taken += 1
    if arc_taken < arc_count:
        raise RuntimeError(f"Could only collect {arc_taken}/{arc_count} disjoint ARC-Challenge train prompts.")

    # 2. HellaSwag train split (input-only context, NO endings or gold label)
    hs_train = list(load_dataset("Rowan/hellaswag", split="train"))
    rng.shuffle(hs_train)
    hs_taken = 0
    for idx, item in enumerate(hs_train):
        if hs_taken >= hellaswag_count:
            break
        ctx = f"{item['activity_label']}: {item['ctx']}".strip()
        cand = {
            "id": f"hellaswag_train_{item.get('ind', idx)}",
            "task": "hellaswag_train",
            "prompt": ctx,
        }
        if _try_accept(cand):
            hs_taken += 1
    if hs_taken < hellaswag_count:
        raise RuntimeError(f"Could only collect {hs_taken}/{hellaswag_count} disjoint HellaSwag train prompts.")

    # 3. GSM8K main train split (input-only math word problem, NO solution or gold number)
    gsm_train = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_train)
    gsm_taken = 0
    for idx, item in enumerate(gsm_train):
        if gsm_taken >= gsm8k_count:
            break
        q = str(item["question"]).strip()
        cand = {
            "id": f"gsm8k_train_{idx}",
            "task": "gsm8k_train",
            "prompt": f"Question: {q}\nAnswer:",
        }
        if _try_accept(cand):
            gsm_taken += 1
    if gsm_taken < gsm8k_count:
        raise RuntimeError(f"Could only collect {gsm_taken}/{gsm8k_count} disjoint GSM8K train prompts.")

    expected_total = arc_count + hellaswag_count + gsm8k_count
    eval_report = verify_disjoint_calibration(
        selected,
        eval_rows,
        expected_count=expected_total,
        prefix_len=prefix_len,
    )
    if check_heldout_splits:
        full_report = verify_disjoint_calibration(
            selected,
            all_forbidden_rows,
            expected_count=expected_total,
            prefix_len=prefix_len,
        )
        eval_report["full_heldout_splits_checked"] = full_report["eval_rows_checked"]
        eval_report["full_heldout_exact_overlaps"] = full_report["exact_string_overlaps"]
        eval_report[f"full_heldout_prefix_{prefix_len}_overlaps"] = full_report[
            f"normalized_prefix_{prefix_len}_overlaps"
        ]
    eval_report["filtered_candidates"] = filtered_counts
    return selected, eval_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for disjoint SST calibration builder."""
    p = argparse.ArgumentParser(
        description="Build a 100% disjoint, input-only THM-B3 SST calibration JSONL from public train splits."
    )
    p.add_argument(
        "--eval_jsonl",
        default="/home/ubuntu/halo-scratch/kf_suites/general_check_eval.jsonl",
        help="Path to held-out general_check_eval.jsonl for strict contamination verification.",
    )
    p.add_argument(
        "--output_path",
        default="/home/ubuntu/halo-scratch/kf_suites/sst_calib_disjoint.jsonl",
        help="Output JSONL path for input-only disjoint SST calibration prompts.",
    )
    p.add_argument("--arc_count", type=int, default=171, help="Number of ARC-Challenge train prompts.")
    p.add_argument("--hellaswag_count", type=int, default=171, help="Number of HellaSwag train prompts.")
    p.add_argument("--gsm8k_count", type=int, default=170, help="Number of GSM8K train prompts.")
    p.add_argument("--seed", type=int, default=20260401, help="Deterministic sampling seed.")
    p.add_argument(
        "--prefix_len",
        type=int,
        default=80,
        help="Normalized prefix length for automated near-duplicate contamination checks.",
    )
    p.add_argument(
        "--check_heldout_splits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also verify 0 overlap against full public held-out ARC test / HellaSwag val / GSM8K test splits.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entrypoint: generate disjoint SST calibration JSONL and verify 0 contamination on disk."""
    configure_cli_logging()
    args = parse_args(argv)

    eval_path = Path(args.eval_jsonl)
    if not eval_path.is_file():
        raise SystemExit(f"Held-out eval JSONL not found: {eval_path}")
    eval_rows = load_jsonl(eval_path)
    if not eval_rows:
        raise SystemExit(f"Held-out eval JSONL is empty: {eval_path}")

    calib_rows, report = build_disjoint_sst_calib_rows(
        eval_rows=eval_rows,
        arc_count=args.arc_count,
        hellaswag_count=args.hellaswag_count,
        gsm8k_count=args.gsm8k_count,
        seed=args.seed,
        prefix_len=args.prefix_len,
        check_heldout_splits=bool(args.check_heldout_splits),
    )

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in calib_rows) + "\n",
        encoding="utf-8",
    )

    # Re-read from disk and re-run hard contamination & schema assertions.
    disk_rows = load_jsonl(out_path)
    expected_total = args.arc_count + args.hellaswag_count + args.gsm8k_count
    disk_report = verify_disjoint_calibration(
        disk_rows,
        eval_rows,
        expected_count=expected_total,
        prefix_len=args.prefix_len,
    )
    report["output_path"] = str(out_path)
    report["sha256_16"] = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
    report["disk_verified_rows"] = disk_report["calib_rows"]

    logger.info("Built disjoint SST calibration dataset: %s", json.dumps(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
