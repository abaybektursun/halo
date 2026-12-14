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

"""Automated submission manifest, schema/type, file-size, secret, and stale-claim integrity verifier."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TOP_KEYS: tuple[str, ...] = (
    "schema",
    "track",
    "partner_tracks",
    "title",
    "description",
    "base_commit",
    "run",
    "result",
    "optimization",
    "finetune",
    "partner",
    "final_review",
    "trajectories",
    "builds_on",
    "writeup",
    "artifacts",
    "agents",
    "notes",
    "limitations",
    "extra",
)

VALID_TRACKS: frozenset[str] = frozenset(
    {
        "opt-gpt-oss",
        "ft-gpt-oss",
        "opt-gemma",
        "ft-gemma",
        "opt-mistral",
        "ft-mistral",
        "opt-inkling",
        "ft-inkling",
        "opt-meta",
        "ft-meta",
        "opt-nemotron",
        "ft-nemotron",
        "opt-hf",
        "ft-hf",
    }
)

VALID_PARTNER_TRACKS: frozenset[str] = frozenset(
    {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
)

EXPECTED_NESTED_KEYS: dict[str, tuple[str, ...]] = {
    "run": ("command", "config", "gpus", "hardware", "minutes"),
    "result": ("metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"),
    "optimization": ("category", "dataset", "subset", "dataset_reason", "post"),
    "finetune": (
        "checkpoint",
        "recipe",
        "command",
        "dataset",
        "dataset_code",
        "generated_with",
        "eval_command",
        "eval_data",
        "post",
    ),
    "partner": ("used", "url", "video"),
}

SECRET_PATTERNS: tuple[tuple[str, str], ...] = (
    ("openai_or_anthropic_key", r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    ("hf_token", r"\bhf_[A-Za-z0-9]{20,}\b"),
    ("github_pat", r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    ("aws_key", r"\bAKIA[0-9A-Z]{16}\b"),
    ("private_key_block", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("assigned_secret_env", r"(?:API_KEY|SECRET|TOKEN)\s*=\s*['\"]?[A-Za-z0-9_\-]{16,}"),
)

STALE_V75_PATTERN = re.compile(r"\bV7\.5-Soup\b|v75_soup|V7\.5-RL|V7\.5-SDPO", re.IGNORECASE)
HOME_PATH_PATTERN = re.compile(r"/home/" + r"ubuntu\b")

MAX_SINGLE_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_TOTAL_DIFF_BYTES = 100 * 1024 * 1024  # 100 MB
SUBMISSION_MD_HARD_CAP_BYTES = 5120


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def validate_submission_yaml_data(data: Any) -> dict[str, Any]:
    """Validate strict Halo competition ``submission.yaml`` schema, allowed keys, and value types."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return {"passed": False, "errors": [f"Top-level YAML must be a mapping, got {type(data).__name__}."]}

    actual_keys = list(data.keys())
    unknown_top = [k for k in actual_keys if k not in EXPECTED_TOP_KEYS]
    missing_top = [k for k in EXPECTED_TOP_KEYS if k not in data]
    if unknown_top:
        errors.append(f"Unknown top-level keys: {unknown_top}")
    if missing_top:
        errors.append(f"Missing required top-level keys: {missing_top}")

    if data.get("schema") != 1 or isinstance(data.get("schema"), bool):
        errors.append(f"schema must be integer 1, got {data.get('schema')!r}")
    if data.get("track") not in VALID_TRACKS:
        errors.append(f"Invalid track ID: {data.get('track')!r}")

    pt = data.get("partner_tracks")
    if not isinstance(pt, list) or not all(isinstance(x, str) and x in VALID_PARTNER_TRACKS for x in pt):
        errors.append(f"partner_tracks must be a list of valid partner IDs, got {pt!r}")

    for str_key in ("title", "description", "base_commit", "writeup", "notes", "limitations"):
        if str_key in data and not isinstance(data[str_key], str):
            errors.append(f"{str_key} must be str, got {type(data[str_key]).__name__}")

    if not isinstance(data.get("final_review"), bool):
        errors.append(f"final_review must be bool, got {type(data.get('final_review')).__name__}")

    for list_key in ("trajectories", "builds_on", "artifacts"):
        val = data.get(list_key)
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            errors.append(f"{list_key} must be list[str], got {type(val).__name__}")

    agents = data.get("agents")
    if not isinstance(agents, list) or not all(
        isinstance(a, dict) and isinstance(a.get("name"), str) and isinstance(a.get("model"), str) for a in agents
    ):
        errors.append("agents must be a list of {name: str, model: str} mappings")

    extra = data.get("extra")
    if not isinstance(extra, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in extra.items()):
        errors.append("extra must be a mapping of str -> str (all values quoted strings)")

    # Validate nested section keys & types
    for sec, allowed in EXPECTED_NESTED_KEYS.items():
        sec_val = data.get(sec)
        if not isinstance(sec_val, dict):
            errors.append(f"Section {sec!r} must be a mapping")
            continue
        unk = [k for k in sec_val if k not in allowed]
        mis = [k for k in allowed if k not in sec_val]
        if unk:
            errors.append(f"Unknown keys in {sec}: {unk}")
        if mis:
            errors.append(f"Missing keys in {sec}: {mis}")

    run = data.get("run")
    if isinstance(run, dict):
        for k in ("command", "config", "hardware"):
            if k in run and not isinstance(run[k], str):
                errors.append(f"run.{k} must be str")
        for k in ("gpus", "minutes"):
            if k in run and not _is_number(run[k]):
                errors.append(f"run.{k} must be numeric (not quoted string), got {run[k]!r}")

    res = data.get("result")
    if isinstance(res, dict):
        for k in ("metric", "unit", "conditions"):
            if k in res and not isinstance(res[k], str):
                errors.append(f"result.{k} must be str")
        for k in ("baseline", "value", "repeats", "seed"):
            if k in res and not _is_number(res[k]):
                errors.append(f"result.{k} must be numeric (not quoted string), got {res[k]!r}")
        pts = res.get("points")
        def _is_valid_point(x: Any) -> bool:
            if _is_number(x):
                return True
            return (
                isinstance(x, dict)
                and isinstance(x.get("label"), str)
                and _is_number(x.get("baseline"))
                and _is_number(x.get("value"))
            )

        if not isinstance(pts, list) or not all(_is_valid_point(x) for x in pts):
            errors.append(f"result.points must be list[{{label, baseline, value}}] or list[number], got {pts!r}")

    ft = data.get("finetune")
    if isinstance(ft, dict):
        for k in ("checkpoint", "recipe", "command", "dataset", "dataset_code", "eval_command", "eval_data", "post"):
            if k in ft and not isinstance(ft[k], str):
                errors.append(f"finetune.{k} must be str")
        gw = ft.get("generated_with")
        if not isinstance(gw, list) or not all(isinstance(x, str) for x in gw):
            errors.append("finetune.generated_with must be list[str]")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "top_keys_count": len(actual_keys),
        "final_review": data.get("final_review"),
        "track": data.get("track"),
        "extra_key_count": len(extra) if isinstance(extra, dict) else 0,
    }


def scan_text_for_secrets_and_hygiene(text: str) -> dict[str, Any]:
    """Scan text for leaked credentials, local user home paths, and stale ``V7.5-Soup`` claims."""
    secret_hits: list[str] = []
    for name, pat in SECRET_PATTERNS:
        if re.search(pat, text):
            secret_hits.append(name)
    home_hits = len(HOME_PATH_PATTERN.findall(text))
    stale_v75_hits = len(STALE_V75_PATTERN.findall(text))
    return {
        "secret_hits": secret_hits,
        "home_path_hits": home_hits,
        "stale_v75_hits": stale_v75_hits,
    }


def check_repo_file_sizes(
    repo_root: Path,
    *,
    base_commit: str | None = None,
    max_file_bytes: int = MAX_SINGLE_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_DIFF_BYTES,
) -> dict[str, Any]:
    """Verify changed/tracked files stay within Halo competition size limits (<=10 MB file, <=100 MB diff)."""
    paths_to_check: list[Path] = []
    diff_source = "git_diff"
    if base_commit:
        proc = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=ACMR", f"{base_commit}..HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for rel in proc.stdout.splitlines():
                rel = rel.strip()
                if rel:
                    p = repo_root / rel
                    if p.is_file():
                        paths_to_check.append(p)
        else:
            diff_source = "git_ls_files_fallback"
    if not paths_to_check and diff_source != "git_diff":
        proc = subprocess.run(
            ["git", "ls-files"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for rel in proc.stdout.splitlines():
                p = repo_root / rel.strip()
                if p.is_file():
                    paths_to_check.append(p)
    # Also include working-tree modified/untracked files under competition/ and scripts/
    proc_wt = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    seen = {p.resolve() for p in paths_to_check}
    if proc_wt.returncode == 0:
        for line in proc_wt.stdout.splitlines():
            if len(line) > 3:
                rel = line[3:].strip().split(" -> ")[-1]
                p = repo_root / rel
                if p.is_file() and p.resolve() not in seen:
                    paths_to_check.append(p)
                    seen.add(p.resolve())

    oversized: list[dict[str, Any]] = []
    total_bytes = 0
    for p in paths_to_check:
        sz = p.stat().st_size
        total_bytes += sz
        if sz > max_file_bytes:
            oversized.append({"path": str(p.relative_to(repo_root)), "bytes": sz, "limit_bytes": max_file_bytes})

    passed = len(oversized) == 0 and total_bytes <= max_total_bytes
    return {
        "passed": passed,
        "files_checked": len(paths_to_check),
        "total_bytes": total_bytes,
        "max_total_bytes": max_total_bytes,
        "max_file_bytes": max_file_bytes,
        "oversized_files": oversized,
        "diff_source": diff_source,
    }


def verify_submission_integrity(
    *,
    submission_yaml_path: Path,
    submission_md_path: Path | None = None,
    repo_root: Path = REPO_ROOT,
    fail_on_stale_v75: bool = True,
    require_final_review_false: bool = False,
    check_sizes: bool = True,
) -> dict[str, Any]:
    """Run all automated integrity gates over ``submission.yaml``, ``SUBMISSION.md``, and repo hygiene."""
    checks: dict[str, Any] = {}

    if not submission_yaml_path.is_file():
        return {
            "all_passed": False,
            "error": f"submission.yaml not found at {submission_yaml_path}",
            "checks": {},
        }

    raw_yaml = submission_yaml_path.read_text(encoding="utf-8")
    try:
        yaml_data = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        return {
            "all_passed": False,
            "error": f"YAML parse error in {submission_yaml_path}: {exc}",
            "checks": {},
        }

    schema_res = validate_submission_yaml_data(yaml_data)
    if require_final_review_false and yaml_data.get("final_review") is not False:
        schema_res["passed"] = False
        schema_res["errors"].append("final_review must remain false until explicit final submission unlock")
    checks["yaml_schema"] = schema_res

    texts_to_scan: dict[str, str] = {submission_yaml_path.name: raw_yaml}
    if submission_md_path is not None and submission_md_path.is_file():
        md_bytes = submission_md_path.stat().st_size
        md_text = submission_md_path.read_text(encoding="utf-8")
        texts_to_scan[submission_md_path.name] = md_text
        checks["submission_md_size"] = {
            "passed": 0 < md_bytes <= SUBMISSION_MD_HARD_CAP_BYTES,
            "bytes": md_bytes,
            "hard_cap_bytes": SUBMISSION_MD_HARD_CAP_BYTES,
        }

    per_file_hygiene: dict[str, Any] = {}
    total_secrets = 0
    total_home = 0
    total_stale = 0
    for fname, txt in texts_to_scan.items():
        scan = scan_text_for_secrets_and_hygiene(txt)
        per_file_hygiene[fname] = scan
        total_secrets += len(scan["secret_hits"])
        total_home += scan["home_path_hits"]
        total_stale += scan["stale_v75_hits"]

    checks["zero_secrets"] = {
        "passed": total_secrets == 0,
        "total_secret_hits": total_secrets,
        "per_file": {k: v["secret_hits"] for k, v in per_file_hygiene.items()},
    }
    checks["zero_home_paths"] = {
        "passed": total_home == 0,
        "total_home_path_hits": total_home,
        "per_file": {k: v["home_path_hits"] for k, v in per_file_hygiene.items()},
    }
    checks["zero_stale_v75_claims"] = {
        "passed": (total_stale == 0) if fail_on_stale_v75 else True,
        "enforced": bool(fail_on_stale_v75),
        "total_stale_v75_hits": total_stale,
        "per_file": {k: v["stale_v75_hits"] for k, v in per_file_hygiene.items()},
    }

    if check_sizes and (repo_root / ".git").exists():
        base_commit = yaml_data.get("base_commit") if isinstance(yaml_data, dict) else None
        checks["file_size_limits"] = check_repo_file_sizes(repo_root, base_commit=base_commit)

    return {
        "submission_yaml": str(submission_yaml_path),
        "submission_md": str(submission_md_path) if submission_md_path is not None else None,
        "checks": checks,
        "all_passed": all(bool(c.get("passed")) for c in checks.values()),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict integrity checker for Halo competition/submission.yaml, SUBMISSION.md, and repo hygiene."
    )
    parser.add_argument(
        "--submission-yaml",
        default=str(REPO_ROOT / "competition" / "submission.yaml"),
        help="Path to competition/submission.yaml.",
    )
    parser.add_argument(
        "--submission-md",
        default=str(REPO_ROOT / "competition" / "SUBMISSION.md"),
        help="Path to competition/SUBMISSION.md.",
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO_ROOT),
        help="Repository root directory for file-size diff checks.",
    )
    parser.add_argument(
        "--fail-on-stale-v75",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail if stale V7.5-Soup champion claims remain (default: True).",
    )
    parser.add_argument(
        "--require-final-review-false",
        action="store_true",
        default=False,
        help="Require final_review: false (privacy/staging lock).",
    )
    parser.add_argument(
        "--skip-size-check",
        action="store_true",
        default=False,
        help="Skip git file-size (<10MB/<100MB) check.",
    )
    parser.add_argument("--output-json", default=None, help="Optional JSON report output path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    sub_md = Path(args.submission_md) if args.submission_md else None
    report = verify_submission_integrity(
        submission_yaml_path=Path(args.submission_yaml),
        submission_md_path=sub_md if (sub_md is not None and sub_md.is_file()) else None,
        repo_root=Path(args.repo_root),
        fail_on_stale_v75=bool(args.fail_on_stale_v75),
        require_final_review_false=bool(args.require_final_review_false),
        check_sizes=not bool(args.skip_size_check),
    )
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
