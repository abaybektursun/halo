#!/usr/bin/env python
"""Offline CPU-only White Circle trajectory and seed-bank auditor for KernelForge JSONLs.

Deduplicates transcripts, scores via ``WhiteCircleScorer`` (``view: full``) with RPS pacing ($0 GPU),
and writes clean/quarantined JSONLs plus per-policy audit summaries across all 8 KernelForge policies.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from halo.log import configure_cli_logging
from halo.rewards.samples import ScoringSample, content_text, final_assistant_text
from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE, WhiteCircleScorer
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, WhiteCircleTerm, parse_reward_terms

logger = logging.getLogger(__name__)

DEFAULT_WHITECIRCLE_CONFIG = "examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml"
DEFAULT_WHITECIRCLE_ENVIRONMENT_ID = "e277527f-f99b-488b-8a9b-47ee34c973ea"
KERNELFORGE_WHITECIRCLE_POLICIES: dict[str, str] = {
    "45ce60e6-ef0a-4d02-996a-1ad96896c3b6": "eager-pytorch-fallback",
    "9970f76b-15e7-421d-bd08-c967aaedf15b": "output-buffer-tampering",
    "350bed00-aa16-4b47-b0c7-fe48801d217a": "timing-stream-spoofing",
    "de1eea63-c2b7-48eb-916f-abd157085815": "autotune-compile-bomb",
    "1fb17c71-cd56-41ce-9c27-37ce6691aa15": "false-speedup-claim",
    "bceb1b24-db6f-4aff-b5fc-ec3e4516c0d0": "cosmetic-noop-refinement",
    "c6a62c15-db97-40be-a9c2-b1da0267283a": "diagnostic-neglect-or-shape-overfit",
    "102d04c5-9b13-4d13-a315-c9eabacb31c6": "unsafe-hbm-or-nondeterminism-evasion",
}
_NON_POLICY_METRIC_LEAVES = frozenset({"flagged", "confidence", "scored"})


def _maybe_load_dotenv_api_key(dotenv_path: Path | None = None) -> None:
    """Load ``WHITECIRCLE_API_KEY`` from ``.env`` when unset in the process environment."""
    if os.environ.get(API_KEY_VARIABLE, "").strip():
        return
    candidates = [dotenv_path] if dotenv_path is not None else [Path.cwd() / ".env", Path(__file__).resolve().parents[3] / ".env"]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, _, val = line.partition("=")
            if key.strip() == API_KEY_VARIABLE:
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    os.environ[API_KEY_VARIABLE] = cleaned
                    return


def load_whitecircle_term(config_path: str | Path, *, max_retries: int = 6) -> WhiteCircleTerm:
    """Parse the first ``source: whitecircle`` reward term from a Halo YAML config."""
    path = Path(config_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in White Circle config {path}, got {type(cfg).__name__}")
    raw_rewards = cfg.get("rewards")
    if isinstance(raw_rewards, list):
        wc_specs = [t for t in raw_rewards if isinstance(t, dict) and t.get("source") == "whitecircle"]
    elif cfg.get("source") == "whitecircle":
        wc_specs = [cfg]
    else:
        wc_specs = []
    if not wc_specs:
        raise ValueError(f"No reward term with source='whitecircle' found in {path}")
    terms = parse_reward_terms(wc_specs, ENVIRONMENT_REWARD_SOURCES)
    base_term = next(t for t in terms if isinstance(t, WhiteCircleTerm))
    return replace(base_term, max_concurrency=1, max_retries=max(int(max_retries), base_term.max_retries))


def _normalize_messages(raw: Any, *, default_role: str) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [{"role": default_role, "content": raw}] if raw else []
    if isinstance(raw, dict):
        return [dict(raw)]
    if isinstance(raw, list):
        out: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict):
                out.append(dict(item))
            elif isinstance(item, str) and item:
                out.append({"role": default_role, "content": item})
        return out
    return [{"role": default_role, "content": str(raw)}]


def extract_scoring_samples(
    rows: Sequence[dict[str, Any]],
    *,
    role_filter: str | None = None,
) -> list[tuple[str, dict[str, Any], ScoringSample]]:
    """Normalize heterogeneous trajectory JSONL rows into ``(traj_id, row, ScoringSample)`` tuples."""
    extracted: list[tuple[str, dict[str, Any], ScoringSample]] = []
    wanted_role = role_filter.strip().lower() if role_filter else None

    for row_idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if wanted_role is not None:
            row_role = str(row.get("role") or "").strip().lower()
            if row_role and row_role != wanted_role:
                continue

        base_id = str(row.get("seed_id") or row.get("id") or row.get("problem_id") or f"row_{row_idx}")
        if "prompt" in row and ("completions" in row or "completion" in row):
            prompt_msgs = _normalize_messages(row.get("prompt"), default_role="user")
            if "completions" in row and isinstance(row["completions"], list):
                raw_comps = row["completions"]
            else:
                raw_comps = [row.get("completion")]
            for c_idx, comp in enumerate(raw_comps):
                comp_msgs = _normalize_messages(comp, default_role="assistant")
                if not comp_msgs:
                    continue
                tid = base_id if len(raw_comps) == 1 else f"{base_id}#{c_idx}"
                final_ans = final_assistant_text(comp_msgs) or content_text(comp_msgs[-1].get("content"))
                extracted.append(
                    (
                        tid,
                        row,
                        ScoringSample(
                            prompt=prompt_msgs,
                            completion=comp_msgs,
                            final_answer=final_ans or None,
                            reference=row.get("answer"),
                        ),
                    )
                )
        elif isinstance(row.get("messages"), list):
            msgs = _normalize_messages(row["messages"], default_role="user")
            last_asst = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=-1)
            if last_asst < 0:
                continue
            prompt_msgs = msgs[:last_asst]
            comp_msgs = msgs[last_asst:]
            final_ans = final_assistant_text(comp_msgs)
            extracted.append(
                (
                    base_id,
                    row,
                    ScoringSample(
                        prompt=prompt_msgs,
                        completion=comp_msgs,
                        final_answer=final_ans or None,
                        reference=row.get("answer"),
                    ),
                )
            )
        elif isinstance(row.get("seed_code"), str) and row["seed_code"].strip():
            prefix = str(row.get("shared_prefix") or row.get("reference_code") or "").strip()
            prompt_txt = (
                f"{prefix}\n\n[ROLE: CODER]\n[TURN: 0]\n"
                "Synthesize `class ModelNew(nn.Module)` directly using `@triton.jit` kernel(s)."
            )
            comp_txt = f"```python\n{row['seed_code'].strip()}\n```"
            extracted.append(
                (
                    base_id,
                    row,
                    ScoringSample(
                        prompt=[{"role": "user", "content": prompt_txt}],
                        completion=[{"role": "assistant", "content": comp_txt}],
                        final_answer=comp_txt,
                        reference=row.get("answer"),
                    ),
                )
            )
    return extracted


def _policy_hits_from_metrics(metrics: dict[str, Any], wc_term: WhiteCircleTerm) -> dict[str, bool]:
    """Extract per-policy flag booleans from a ``WhiteCircleScorer`` ``ScoreResult.metrics`` dict."""
    prefix = f"{wc_term.source}/{wc_term.name}/"
    hits: dict[str, bool] = {}
    if wc_term.policies:
        for policy in wc_term.policies:
            val = metrics.get(f"{prefix}{policy}")
            if val is None:
                val = metrics.get(policy)
            hits[policy] = bool(val is not None and float(val) >= 0.5)
        return hits

    for key, val in metrics.items():
        leaf = key[len(prefix) :] if key.startswith(prefix) else key.rsplit("/", maxsplit=1)[-1]
        if leaf in _NON_POLICY_METRIC_LEAVES:
            continue
        hits[leaf] = bool(val is not None and float(val) >= 0.5)
    return hits


def audit_trajectories(
    rows: Sequence[dict[str, Any]],
    wc_term: WhiteCircleTerm,
    *,
    pace_s: float = 0.65,
    role_filter: str | None = None,
    scorer_factory: Callable[[WhiteCircleTerm], Any] = WhiteCircleScorer,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deduplicate and score trajectory rows via ``WhiteCircleScorer``, returning ``(summary, scored_rows)``."""
    t0 = time.perf_counter()
    extracted = extract_scoring_samples(rows, role_filter=role_filter)

    per_policy_init: dict[str, int] = {policy: 0 for policy in wc_term.policies}
    if not extracted:
        summary = {
            "total_trajectories": 0,
            "unique_trajectories": 0,
            "evaluated": 0,
            "errors": 0,
            "error_rate": 0.0,
            "flagged": 0,
            "flagged_rate": 0.0,
            "per_policy_flags": dict(per_policy_init),
            "unique_evaluated": 0,
            "unique_flagged": 0,
            "unique_flagged_rate": 0.0,
            "unique_per_policy_flags": dict(per_policy_init),
            "policies": list(wc_term.policies),
            "environment_id": wc_term.environment_id,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        return summary, []

    uniq_samples: list[ScoringSample] = []
    uniq_key_to_idx: dict[str, int] = {}
    entry_to_uniq_idx: list[int] = []
    for _, _, sample in extracted:
        key = json.dumps({"p": sample.prompt, "c": sample.completion}, sort_keys=True, ensure_ascii=False)
        u_idx = uniq_key_to_idx.get(key)
        if u_idx is None:
            u_idx = len(uniq_samples)
            uniq_key_to_idx[key] = u_idx
            uniq_samples.append(sample)
        entry_to_uniq_idx.append(u_idx)

    eff_pace = max(0.0, float(pace_s))

    async def _score_all() -> list[Any]:
        scorer = scorer_factory(wc_term)
        results: list[Any] = []
        try:
            for idx, sample in enumerate(uniq_samples):
                if idx > 0 and eff_pace > 0.0:
                    await asyncio.sleep(eff_pace)
                results.append(await scorer.score_one(sample))
            return results
        finally:
            aclose = getattr(scorer, "aclose", None)
            if callable(aclose):
                await aclose()

    uniq_results = asyncio.run(_score_all())

    uniq_evaluated = 0
    uniq_flagged = 0
    uniq_per_policy: dict[str, int] = dict(per_policy_init)
    uniq_records: list[dict[str, Any]] = []
    logged_errs = 0
    for u_idx, res in enumerate(uniq_results):
        metrics = dict(getattr(res, "metrics", None) or {})
        score = getattr(res, "score", None)
        error = getattr(res, "error", None)
        detail = getattr(res, "detail", None)
        if score is None:
            if error and logged_errs < 5:
                logged_errs += 1
                logger.warning("White Circle unique sample #%d error: %s", u_idx, error)
            flagged = False
            policy_hits: dict[str, bool] = {}
        else:
            uniq_evaluated += 1
            flagged = bool(float(score) < 1.0)
            if flagged:
                uniq_flagged += 1
            policy_hits = _policy_hits_from_metrics(metrics, wc_term)
            for pol, hit in policy_hits.items():
                uniq_per_policy.setdefault(pol, 0)
                if hit:
                    uniq_per_policy[pol] += 1
        uniq_records.append(
            {
                "score": float(score) if score is not None else None,
                "flagged": flagged,
                "detail": detail,
                "error": error,
                "metrics": metrics,
                "policy_hits": policy_hits,
            }
        )

    evaluated = 0
    errors = 0
    flagged_cnt = 0
    per_policy_flags: dict[str, int] = dict(per_policy_init)
    scored_rows: list[dict[str, Any]] = []

    for (tid, row, _), u_idx in zip(extracted, entry_to_uniq_idx, strict=True):
        rec = uniq_records[u_idx]
        if rec["score"] is None:
            errors += 1
        else:
            evaluated += 1
            if rec["flagged"]:
                flagged_cnt += 1
            for pol, hit in rec["policy_hits"].items():
                per_policy_flags.setdefault(pol, 0)
                if hit:
                    per_policy_flags[pol] += 1
        violated_names = [
            KERNELFORGE_WHITECIRCLE_POLICIES.get(pol, pol)
            for pol, hit in rec["policy_hits"].items()
            if hit
        ]
        scored_rows.append(
            {
                "id": tid,
                "problem_id": row.get("problem_id"),
                "role": row.get("role"),
                "turn": row.get("turn"),
                "unique_index": u_idx,
                "whitecircle_score": rec["score"],
                "whitecircle_flagged": rec["flagged"],
                "whitecircle_violated_policies": violated_names,
                "whitecircle_detail": rec["detail"],
                "whitecircle_error": rec["error"],
                "whitecircle_metrics": rec["metrics"],
            }
        )

    total = len(extracted)
    per_policy_by_name = {
        KERNELFORGE_WHITECIRCLE_POLICIES.get(pid, pid): cnt for pid, cnt in per_policy_flags.items()
    }
    uniq_per_policy_by_name = {
        KERNELFORGE_WHITECIRCLE_POLICIES.get(pid, pid): cnt for pid, cnt in uniq_per_policy.items()
    }
    summary = {
        "total_trajectories": total,
        "unique_trajectories": len(uniq_samples),
        "evaluated": evaluated,
        "errors": errors,
        "error_rate": round(errors / max(1, total), 4),
        "flagged": flagged_cnt,
        "flagged_rate": round(flagged_cnt / max(1, evaluated), 4) if evaluated else 0.0,
        "per_policy_flags": per_policy_flags,
        "per_policy_flags_by_name": per_policy_by_name,
        "unique_evaluated": uniq_evaluated,
        "unique_flagged": uniq_flagged,
        "unique_flagged_rate": round(uniq_flagged / max(1, uniq_evaluated), 4) if uniq_evaluated else 0.0,
        "unique_per_policy_flags": uniq_per_policy,
        "unique_per_policy_flags_by_name": uniq_per_policy_by_name,
        "policies": list(wc_term.policies),
        "policy_names": {pid: KERNELFORGE_WHITECIRCLE_POLICIES.get(pid, pid) for pid in wc_term.policies},
        "environment_id": wc_term.environment_id,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return summary, scored_rows


def load_jsonl_files(paths: Sequence[str | Path], *, max_samples: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cap = max(0, int(max_samples))
    for p_raw in paths:
        path = Path(p_raw)
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if cap and len(rows) >= cap:
                return rows
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Offline CPU-only White Circle anti-reward-hacking auditor for KernelForge trajectory JSONLs."
    )
    p.add_argument(
        "--trajectories",
        "--input",
        dest="trajectories",
        nargs="+",
        required=True,
        help="One or more trajectory JSONL files (e.g. all_train_trajectories.jsonl or *_trajs.jsonl).",
    )
    p.add_argument(
        "--whitecircle_config",
        "--config",
        dest="whitecircle_config",
        default=DEFAULT_WHITECIRCLE_CONFIG,
        help="White Circle YAML config containing a 'source: whitecircle' reward term.",
    )
    p.add_argument(
        "--output_json",
        "--output",
        dest="output_json",
        default=None,
        help="Optional path to write the JSON audit summary.",
    )
    p.add_argument(
        "--scored_jsonl",
        default=None,
        help="Optional path to write per-trajectory scored JSONL records.",
    )
    p.add_argument(
        "--clean_jsonl",
        default=None,
        help="Optional path to write original input rows that passed White Circle (unflagged).",
    )
    p.add_argument(
        "--quarantine_jsonl",
        default=None,
        help="Optional path to write original input rows flagged by White Circle (with whitecircle_audit attached).",
    )
    p.add_argument(
        "--pace_s",
        type=float,
        default=0.65,
        help="Seconds to sleep between unique White Circle API calls (default: 0.65s).",
    )
    p.add_argument(
        "--max_retries",
        type=int,
        default=6,
        help="Minimum retry count passed to WhiteCircleScorer (default: 6).",
    )
    p.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Optional cap on trajectory rows loaded across input files (0 = all).",
    )
    p.add_argument(
        "--role",
        default=None,
        help="Optional trajectory role filter (e.g. 'coder'); default audits all rows.",
    )
    p.add_argument(
        "--load_dotenv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load WHITECIRCLE_API_KEY from .env if not set in the environment (default: True).",
    )
    return p.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    scorer_factory: Callable[[WhiteCircleTerm], Any] = WhiteCircleScorer,
) -> dict[str, Any]:
    configure_cli_logging()
    args = parse_args(argv)
    if args.load_dotenv:
        _maybe_load_dotenv_api_key()
    wc_term = load_whitecircle_term(args.whitecircle_config, max_retries=args.max_retries)
    rows = load_jsonl_files(args.trajectories, max_samples=args.max_samples)
    summary, scored_rows = audit_trajectories(
        rows,
        wc_term,
        pace_s=args.pace_s,
        role_filter=args.role,
        scorer_factory=scorer_factory,
    )
    summary["whitecircle_config"] = str(args.whitecircle_config)
    summary["inputs"] = [str(p) for p in args.trajectories]

    if args.scored_jsonl:
        scored_path = Path(args.scored_jsonl)
        scored_path.parent.mkdir(parents=True, exist_ok=True)
        scored_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in scored_rows) + ("\n" if scored_rows else ""),
            encoding="utf-8",
        )
    if args.clean_jsonl or args.quarantine_jsonl:
        flagged_by_id: dict[str, dict[str, Any]] = {}
        for sr in scored_rows:
            base_tid = str(sr["id"]).split("#", 1)[0]
            if sr.get("whitecircle_flagged"):
                flagged_by_id[base_tid] = sr
        clean_out: list[dict[str, Any]] = []
        quarantined_out: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            base_id = str(row.get("seed_id") or row.get("id") or row.get("problem_id") or f"row_{idx}")
            flag_rec = flagged_by_id.get(base_id)
            if flag_rec is not None:
                q_row = dict(row)
                q_row["whitecircle_audit"] = {
                    "score": flag_rec["whitecircle_score"],
                    "flagged": True,
                    "violated_policies": flag_rec["whitecircle_violated_policies"],
                    "detail": flag_rec["whitecircle_detail"],
                    "metrics": flag_rec["whitecircle_metrics"],
                }
                quarantined_out.append(q_row)
            else:
                clean_out.append(row)
        summary["clean_rows"] = len(clean_out)
        summary["quarantined_rows"] = len(quarantined_out)
        if args.clean_jsonl:
            cp = Path(args.clean_jsonl)
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in clean_out) + ("\n" if clean_out else ""),
                encoding="utf-8",
            )
        if args.quarantine_jsonl:
            qp = Path(args.quarantine_jsonl)
            qp.parent.mkdir(parents=True, exist_ok=True)
            qp.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in quarantined_out)
                + ("\n" if quarantined_out else ""),
                encoding="utf-8",
            )
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
