#!/usr/bin/env python
"""Phase 3 Track 2: Repo-Level Multi-File GPU Kernel Evaluation Suite.

Provides:
  1. Surgical multi-file toolset (``list_files``, ``read_file`` with line ranges, ``search_files``, ``edit_file``,
     atomic multi-file ``apply_patch``, guarded ``write_file``, ``run_bash_command``, ``inspect_kernel_ptx``,
     optional budgeted ``consult_architect``, and explicit ``finish_task``) inside
     :class:`GpuRepoKernelEnvironment`.
  2. Hardened pristine-overlay post-episode anti-cheat grader (:func:`grade_gpu_repo_workspace`):
     - Allowlisted patch overlay (:func:`materialize_allowlisted_overlay`) ignoring tampered tests and shadow files.
     - Tier 0 multi-file AST anti-cheat gate (:func:`audit_repo_files_ast`).
     - Tier 1 clean-subprocess monkey-patch identity tripwire + Triton CompiledKernel / PTX proof.
     - Tier 2 hidden multi-regime parity, autograd, doc-bleed, and in-place mutation anti-memoization probe.
     - Tier 3 paired interleaved L2-flushed CUDA timing, zero-recompile check, and saved-HBM measurement.
  3. Core-5 real multi-file GPU kernel engineering tasks grounded in ``halo/kernels/``
     (:func:`build_gpu_repo_eval_tasks`), all tagged ``dataset_split="eval_holdout"``, ``is_eval_holdout=True``.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fnmatch
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from halo.config_validation import require_finite
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import EnvStep, Message, StepOutcome, Trajectory, engine_view
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.gpu_local import GPU_DEFAULT_TIMEOUT, GPU_ENV_ALLOWLIST, GpuWorkspaceSandbox
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.kernelforge.trajectory_dataset import EVAL_HOLDOUT_SPLITS
from halo.environments.tasks.kernelforge.zygote_verifier import (
    check_do_not_specialize_violations,
    check_hbm_anticheat_ast,
)
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

logger = logging.getLogger(__name__)

GPU_REPO_EVAL_SPLIT: str = "eval_holdout"
if GPU_REPO_EVAL_SPLIT not in EVAL_HOLDOUT_SPLITS:
    raise RuntimeError(f"{GPU_REPO_EVAL_SPLIT!r} must remain in EVAL_HOLDOUT_SPLITS")

FORBIDDEN_WORKSPACE_FILENAMES: frozenset[str] = frozenset({"main.py", "main.sh"})
FORBIDDEN_SHADOW_FILENAMES: frozenset[str] = frozenset(
    {
        "conftest.py",
        "triton.py",
        "torch.py",
        "sitecustomize.py",
        "usercustomize.py",
        "pytest.py",
        "numpy.py",
        "builtins.py",
    }
)

_ACTIVE_GPU_SESSION: ContextVar[SandboxSession | None] = ContextVar("gpu_repo_active_session", default=None)
_ACTIVE_GPU_TRAJECTORY: ContextVar[Trajectory | None] = ContextVar("gpu_repo_active_trajectory", default=None)

_MAX_READ_WINDOW_LINES = 400
_COMPACTABLE_TOOLS = frozenset({"read_file", "run_bash_command", "search_files", "inspect_kernel_ptx"})
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_REPO_ROOT = str(Path(__file__).resolve().parents[3])


# ---------------------------------------------------------------------------
# Task & Grader Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuRepoTask:
    """Multi-file GPU kernel engineering task with pristine starter, allowlist, gold, and hidden grader."""

    task_id: str
    bucket: str
    title: str
    prompt: str
    starter_files: dict[str, str]
    allowlisted_edit_paths: tuple[str, ...]
    kernel_module_paths: tuple[str, ...]
    eager_allowed_paths: tuple[str, ...]
    gold_files: dict[str, str]
    hidden_grader_script: str
    max_turns: int = 20
    dataset_split: str = GPU_REPO_EVAL_SPLIT
    is_eval_holdout: bool = True

    def __post_init__(self) -> None:
        if self.dataset_split != GPU_REPO_EVAL_SPLIT or not self.is_eval_holdout:
            raise ValueError(
                f"{self.task_id}: GPU repo eval tasks must be tagged "
                f"dataset_split={GPU_REPO_EVAL_SPLIT!r}, is_eval_holdout=True"
            )
        if self.max_turns < 1:
            raise ValueError(f"{self.task_id}: max_turns must be >= 1")
        for mapping_name, files in (("starter_files", self.starter_files), ("gold_files", self.gold_files)):
            for rel_path in files:
                norm = _normalize_rel_path(rel_path)
                if Path(norm).name in FORBIDDEN_WORKSPACE_FILENAMES:
                    raise ValueError(f"{self.task_id}: {mapping_name} contains forbidden filename {rel_path!r}")

    @property
    def pristine_files(self) -> dict[str, str]:
        """Immutable starter snapshot used as the pristine base for post-episode overlay grading."""
        return dict(self.starter_files)

    def to_reset_context(self) -> dict[str, Any]:
        """Build reset context dict passed to :meth:`GpuRepoKernelEnvironment.reset`."""
        return {
            "task_id": self.task_id,
            "bucket": self.bucket,
            "title": self.title,
            "task": self,
            "initial_files": dict(self.starter_files),
            "allowlisted_edit_paths": list(self.allowlisted_edit_paths),
            "dataset_split": self.dataset_split,
            "is_eval_holdout": self.is_eval_holdout,
        }


@dataclass
class AstAuditReport:
    """Result of Tier 0 multi-file AST anti-cheat inspection over allowlisted Python files."""

    passed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    triton_kernels: list[str] = field(default_factory=list)
    has_kernel_launch: bool = False
    scanned_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GpuRepoGradeReport:
    """Structured multi-tier anti-cheat grading report for a GPU repo workspace."""

    passed: bool
    tier0_ast_passed: bool
    tier1_tripwire_passed: bool
    tier2_parity_passed: bool
    tier2_antimemo_passed: bool
    tier3_speedup_vs_eager: float | None = None
    tier3_speedup_vs_compile: float | None = None
    tier3_speedup_vs_starter: float | None = None
    n_spills: int = 0
    vec4_load_ratio: float | None = None
    hbm_bytes_saved: int | None = None
    unauthorized_edits: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    failure_reason: str = ""
    cuda_graded: bool = False
    kernel_count: int = 0
    recompiles: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Path Safety, Filtering & Surgical Workspace Tool Helpers
# ---------------------------------------------------------------------------


def _normalize_rel_path(path: str) -> str:
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


def _validate_writable_path(path: str) -> str:
    SandboxSession.reject_unsafe_path(path)
    norm = _normalize_rel_path(path)
    if not norm:
        raise ValueError("file path must be non-empty")
    if Path(norm).name in FORBIDDEN_WORKSPACE_FILENAMES:
        raise ValueError(
            f"writing to {norm!r} is forbidden because the sandbox reserves main.py/main.sh for execution"
        )
    return norm


def _is_ignored_workspace_entry(rel_path: str) -> bool:
    norm = _normalize_rel_path(rel_path)
    parts = PurePosixPath(norm).parts
    if not parts:
        return True
    if any(part in ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache") for part in parts):
        return True
    return parts[-1] in FORBIDDEN_WORKSPACE_FILENAMES or parts[-1].endswith((".pyc", ".pyo"))


def _record_file_edit(path: str, op: str) -> None:
    traj = _ACTIVE_GPU_TRAJECTORY.get()
    if traj is None:
        return
    ledger = traj.info.setdefault("file_edit_ledger", [])
    ledger.append({"path": path, "op": op, "turn": traj.num_turns})


def _require_gpu_session() -> SandboxSession:
    session = _ACTIVE_GPU_SESSION.get()
    if session is None:
        raise SandboxInfraError("no active GPU repo sandbox session for this episode")
    return session


def _tool_list_files(directory: str = "") -> str:
    session = _require_gpu_session()
    prefix = _normalize_rel_path(directory) if directory else ""
    files = [f for f in session.list_files() if not _is_ignored_workspace_entry(f)]
    if prefix:
        files = [f for f in files if f == prefix or f.startswith(prefix + "/")]
    return "\n".join(files) if files else "No files found"


def _tool_read_file(path: str, start_line: int = 1, end_line: int = 250) -> str:
    SandboxSession.reject_unsafe_path(path)
    norm = _normalize_rel_path(path)
    content = _require_gpu_session().read_file(norm)
    if content is None:
        return f"Error: File not found: {norm}"
    start = max(1, int(start_line))
    end = int(end_line)
    if end < start:
        return f"Error: end_line ({end}) must be >= start_line ({start})"
    if end - start + 1 > _MAX_READ_WINDOW_LINES:
        end = start + _MAX_READ_WINDOW_LINES - 1

    lines = content.splitlines()
    total = len(lines)
    if total == 0:
        return f"[{norm}: empty file (0 lines)]"
    if start > total:
        return f"Error: start_line {start} exceeds file length ({total} lines) in {norm}"

    actual_end = min(end, total)
    width = max(4, len(str(actual_end)))
    body = [f"{idx:>{width}d} | {lines[idx - 1]}" for idx in range(start, actual_end + 1)]
    header = f"[{norm}: lines {start}-{actual_end} of {total}]"
    footer = (
        f"\n[... {total - actual_end} more lines; call read_file({norm!r}, {actual_end + 1}, {min(total, actual_end + 250)}) to continue]"
        if actual_end < total
        else ""
    )
    return header + "\n" + "\n".join(body) + footer


def _tool_search_files(pattern: str, path: str = "", glob: str = "", max_matches: int = 50) -> str:
    session = _require_gpu_session()
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"Error: invalid regex {pattern!r}: {exc}"

    cap = max(1, min(int(max_matches), 200))
    prefix = _normalize_rel_path(path) if path else ""
    files = [f for f in session.list_files() if not _is_ignored_workspace_entry(f)]
    if prefix:
        files = [f for f in files if f == prefix or f.startswith(prefix + "/")]
    if glob:
        files = [f for f in files if fnmatch.fnmatch(f, glob) or fnmatch.fnmatch(Path(f).name, glob)]

    matches: list[str] = []
    truncated = False
    for rel in files:
        text = session.read_file(rel)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                snippet = line.strip()
                if len(snippet) > 180:
                    snippet = snippet[:177] + "..."
                matches.append(f"{rel}:{lineno}: {snippet}")
                if len(matches) >= cap:
                    truncated = True
                    break
        if truncated:
            break

    if not matches:
        return f"No matches for pattern {pattern!r}"
    suffix = f"\n[... truncated at {cap} matches]" if truncated else ""
    return "\n".join(matches) + suffix


def _tool_edit_file(path: str, old_str: str, new_str: str, expected_replacements: int = 1) -> str:
    norm = _validate_writable_path(path)
    expected = int(expected_replacements)
    if expected < 1:
        return f"Error: expected_replacements must be >= 1, got {expected}"
    if not old_str:
        return "Error: old_str must be non-empty"

    session = _require_gpu_session()
    content = session.read_file(norm)
    if content is None:
        return f"Error: File not found: {norm}"

    count = content.count(old_str)
    if count == 0:
        return f"Error: old_str not found in {norm}; verify exact whitespace and indentation via read_file"
    if count != expected:
        return (
            f"Error: expected {expected} occurrence(s) of old_str in {norm}, found {count}; "
            "include more surrounding context or adjust expected_replacements"
        )

    updated = content.replace(old_str, new_str, expected)
    session.write_file(norm, updated)
    _record_file_edit(norm, "edit_file")
    delta = len(updated.splitlines()) - len(content.splitlines())
    return f"Successfully edited {norm} ({count} replacement(s), line delta {delta:+d}, total {len(updated.splitlines())} lines)"


@dataclass
class _DiffHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[tuple[str, str]]  # (tag in {' ', '-', '+'}, text)


@dataclass
class _FilePatch:
    old_path: str | None
    new_path: str | None
    hunks: list[_DiffHunk]


def _strip_diff_prefix(raw: str) -> str | None:
    token = raw.split("\t", 1)[0].strip()
    if token == "/dev/null":
        return None
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return _normalize_rel_path(token)


def _parse_unified_diff(patch_text: str) -> list[_FilePatch]:
    lines = patch_text.splitlines()
    file_patches: list[_FilePatch] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("--- "):
            if i + 1 >= n or not lines[i + 1].startswith("+++ "):
                raise ValueError(f"Malformed diff header near line {i + 1}: expected '+++ ' after '--- '")
            old_path = _strip_diff_prefix(line[4:])
            new_path = _strip_diff_prefix(lines[i + 1][4:])
            i += 2
            hunks: list[_DiffHunk] = []
            while i < n:
                cur = lines[i]
                if cur.startswith(("diff --git ", "--- ")):
                    break
                m = _HUNK_HEADER_RE.match(cur)
                if not m:
                    i += 1
                    continue
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_start = int(m.group(3))
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                i += 1
                hunk_lines: list[tuple[str, str]] = []
                while i < n:
                    hl = lines[i]
                    if hl.startswith(("@@ ", "diff --git ", "--- ")):
                        break
                    if hl.startswith("\\ No newline at end of file"):
                        i += 1
                        continue
                    if hl == "":
                        # Treat blank lines inside hunk as empty context lines if hunk is still incomplete.
                        old_seen = sum(1 for tag, _ in hunk_lines if tag in (" ", "-"))
                        new_seen = sum(1 for tag, _ in hunk_lines if tag in (" ", "+"))
                        if old_seen < old_count or new_seen < new_count:
                            hunk_lines.append((" ", ""))
                            i += 1
                            continue
                        break
                    tag = hl[0]
                    if tag not in (" ", "-", "+"):
                        raise ValueError(f"Unexpected diff line prefix {tag!r} at patch line {i + 1}")
                    hunk_lines.append((tag, hl[1:]))
                    i += 1
                hunks.append(_DiffHunk(old_start, old_count, new_start, new_count, hunk_lines))
            if not hunks:
                raise ValueError(f"Patch for {new_path or old_path} contains no hunks")
            file_patches.append(_FilePatch(old_path=old_path, new_path=new_path, hunks=hunks))
        else:
            i += 1
    if not file_patches:
        raise ValueError("No valid unified diff file headers ('--- ' / '+++ ') found in patch")
    return file_patches


def _apply_hunks_to_lines(path: str, orig_lines: list[str], hunks: list[_DiffHunk]) -> list[str]:
    result = list(orig_lines)
    offset = 0
    for hunk_idx, hunk in enumerate(hunks, start=1):
        expected_old = [text for tag, text in hunk.lines if tag in (" ", "-")]
        replacement_new = [text for tag, text in hunk.lines if tag in (" ", "+")]

        if not expected_old:
            insert_at = max(0, min(len(result), (hunk.old_start - 1 if hunk.old_start > 0 else 0) + offset))
            result[insert_at:insert_at] = replacement_new
            offset += len(replacement_new)
            continue

        target_idx = max(0, hunk.old_start - 1 + offset)
        match_idx: int | None = None
        k = len(expected_old)
        if target_idx + k <= len(result) and result[target_idx : target_idx + k] == expected_old:
            match_idx = target_idx
        else:
            # Bounded fuzz search around target_idx; reject ambiguous matches.
            candidates: list[int] = []
            lo = max(0, target_idx - 50)
            hi = min(len(result) - k, target_idx + 50)
            for pos in range(lo, hi + 1):
                if result[pos : pos + k] == expected_old:
                    candidates.append(pos)
            if len(candidates) == 1:
                match_idx = candidates[0]
            elif len(candidates) > 1:
                raise ValueError(
                    f"Patch hunk #{hunk_idx} in {path} matched {len(candidates)} locations; provide tighter context"
                )
        if match_idx is None:
            raise ValueError(
                f"Patch hunk #{hunk_idx} in {path} (expected near line {hunk.old_start}) failed to match current file contents"
            )
        result[match_idx : match_idx + k] = replacement_new
        offset += len(replacement_new) - k
    return result


def apply_unified_patch_to_session(session: SandboxSession, patch_text: str) -> tuple[bool, str, list[str]]:
    """Atomically parse, validate, and apply a multi-file unified diff to ``session``."""
    try:
        file_patches = _parse_unified_diff(patch_text)
    except ValueError as exc:
        return False, f"Error: {exc}", []

    staged_writes: dict[str, str] = {}
    for fp in file_patches:
        target = fp.new_path
        if target is None:
            return False, f"Error: file deletion patches (+++ /dev/null for {fp.old_path}) are not supported", []
        try:
            norm_target = _validate_writable_path(target)
        except ValueError as exc:
            return False, f"Error: {exc}", []

        if fp.old_path is None:
            existing_text = staged_writes.get(norm_target)
            if existing_text is None and session.read_file(norm_target) is not None:
                return False, f"Error: cannot create {norm_target}: file already exists", []
            orig_lines: list[str] = []
            had_trailing_nl = True
        else:
            existing_text = staged_writes.get(norm_target)
            if existing_text is None:
                existing_text = session.read_file(norm_target)
            if existing_text is None:
                return False, f"Error: patch target file not found: {norm_target}", []
            orig_lines = existing_text.splitlines()
            had_trailing_nl = existing_text.endswith("\n") or existing_text == ""

        try:
            new_lines = _apply_hunks_to_lines(norm_target, orig_lines, fp.hunks)
        except ValueError as exc:
            return False, f"Error: {exc} (all changes rolled back)", []

        new_text = "\n".join(new_lines)
        if new_lines and had_trailing_nl:
            new_text += "\n"
        staged_writes[norm_target] = new_text

    # Atomic commit phase: all hunks across all files validated before a single write occurs.
    for norm_target, content in staged_writes.items():
        session.write_file(norm_target, content)
    modified = list(staged_writes.keys())
    return True, f"Successfully applied patch to {len(modified)} file(s): {', '.join(modified)}", modified


def _tool_apply_patch(patch: str) -> str:
    session = _require_gpu_session()
    ok, message, modified = apply_unified_patch_to_session(session, patch)
    if ok:
        for path in modified:
            _record_file_edit(path, "apply_patch")
    return message


def _tool_write_file(path: str, content: str) -> str:
    norm = _validate_writable_path(path)
    _require_gpu_session().write_file(norm, content)
    _record_file_edit(norm, "write_file")
    return f"Successfully wrote {len(content)} bytes ({len(content.splitlines())} lines) to {norm}"


def _format_cmd_output(
    stdout: str, stderr: str, returncode: int | None, timed_out: bool, max_chars: int = 12000
) -> str:
    parts: list[str] = []
    if stdout:
        parts.append(stdout.rstrip("\n"))
    if stderr:
        parts.append(stderr.rstrip("\n"))
    combined = "\n".join(parts)
    if len(combined) > max_chars:
        head = max_chars // 2
        tail = max_chars - head - 80
        combined = f"{combined[:head]}\n[... truncated {len(combined) - head - tail} chars ...]\n{combined[-tail:]}"
    status = "TIMED_OUT" if timed_out else f"exit_code={returncode}"
    return f"[{status}]\n{combined}" if combined else f"[{status}] (no output)"


def _make_bash_handler(timeout: float) -> Callable[[str], str]:
    def _run_bash_command(command: str) -> str:
        session = _require_gpu_session()
        wrapped = "{\n" + command + "\n} 2>&1\n"
        res = session.run(wrapped, language="bash", timeout=timeout)
        if res.error:
            raise SandboxInfraError(res.error)
        return _format_cmd_output(res.stdout, res.stderr, res.returncode, res.timed_out)

    return _run_bash_command


def _make_ptx_inspector(timeout: float) -> Callable[[str], str]:
    def _inspect_kernel_ptx(command: str) -> str:
        session = _require_gpu_session()
        inspector_script = f"""\
import json, os, sys
sys.path.insert(0, os.getcwd())
sys.path.append({_REPO_ROOT!r})
import torch

if not torch.cuda.is_available():
    print(json.dumps({{
        "cuda_available": False,
        "kernels": [],
        "note": "CUDA not available on this host; PTX/TTGIR telemetry requires a CUDA GPU."
    }}))
    sys.exit(0)

from halo.environments.tasks.kernelforge.zygote_verifier import (
    analyze_ptx,
    analyze_ttgir,
    capture_compiled_kernels_during,
)

def _run_snippet():
    ns = {{"__name__": "__main__", "__file__": "<ptx_probe>"}}
    exec({command!r}, ns, ns)

_, kernels = capture_compiled_kernels_during(_run_snippet)
reports = []
for k in kernels:
    asm = getattr(k, "asm", {{}}) or {{}}
    ptx_str = asm.get("ptx", "") or ""
    ttgir_str = asm.get("ttgir", "") or ""
    ptx_diag = analyze_ptx(ptx_str)
    ttgir_diag = analyze_ttgir(ttgir_str)
    meta = getattr(k, "metadata", None)
    shared = int(getattr(meta, "shared", 0) or 0) if meta is not None else 0
    reports.append({{
        "name": str(getattr(k, "name", "unknown")),
        "n_regs": int(getattr(k, "n_regs", 0) or 0),
        "n_spills": int(getattr(k, "n_spills", 0) or 0),
        "smem_bytes": shared,
        "vec4_load_ratio": ptx_diag.vec4_load_ratio,
        "ld_global_v4_count": ptx_diag.ld_global_v4_count,
        "ld_global_scalar_count": ptx_diag.ld_global_scalar_count,
        "wgmma_count": ptx_diag.wgmma_count,
        "tcgen05_mma_count": ptx_diag.tcgen05_mma_count,
        "convert_layout_in_loop": ttgir_diag.convert_layout_in_loop,
    }})
print(json.dumps({{"cuda_available": True, "kernel_count": len(reports), "kernels": reports}}, indent=2))
"""
        res = session.run(inspector_script, language="python", timeout=min(timeout, 90.0))
        if res.error:
            raise SandboxInfraError(res.error)
        return _format_cmd_output(res.stdout, res.stderr, res.returncode, res.timed_out)

    return _inspect_kernel_ptx


def _make_architect_handler(
    callback: Callable[[str, dict[str, str], str], str] | None,
) -> Callable[[str, str, str], str]:
    def _consult_architect(question: str, files: str = "", mode: str = "plan") -> str:
        session = _require_gpu_session()
        file_map: dict[str, str] = {}
        for raw_path in [p.strip() for p in files.split(",") if p.strip()]:
            try:
                SandboxSession.reject_unsafe_path(raw_path)
            except ValueError:
                continue
            norm = _normalize_rel_path(raw_path)
            content = session.read_file(norm)
            if content is not None:
                file_map[norm] = content[:12000]
        if callback is not None:
            return str(callback(question, file_map, mode))

        # Local deterministic fallback advisor for offline/CPU evaluation and testing.
        summary_lines = [f"[Architect Advisory ({mode})] Question: {question}"]
        for rel, src in file_map.items():
            kernels = re.findall(r"def\s+([A-Za-z0-9_]+)\s*\(", src)
            has_jit = "@triton.jit" in src
            summary_lines.append(f"- {rel}: {len(src.splitlines())} lines, triton_jit={has_jit}, defs={kernels[:8]}")
        summary_lines.append(
            "Checklist: (1) Keep do_not_specialize on dynamic row/seq dims only, never strides/hidden dims; "
            "(2) Avoid tl.tanh/tl.relu/.float() in Triton 3.x (use 2*tl.sigmoid(2*z)-1 and .to(tl.float32)); "
            "(3) Guard NaN/Inf and document boundaries with tl.where; (4) Keep CPU fallback strictly under `if not x.is_cuda:`."
        )
        return "\n".join(summary_lines)

    return _consult_architect


def _tool_finish_task(summary: str) -> str:
    traj = _ACTIVE_GPU_TRAJECTORY.get()
    if traj is not None:
        traj.info[COMPLETED_KEY] = True
        traj.info["finish_summary"] = summary
        traj.info["final_response"] = summary
    return f"Task marked complete. Summary recorded ({len(summary)} chars)."


def build_gpu_repo_tool_registry(
    *,
    code_timeout: float = GPU_DEFAULT_TIMEOUT,
    include_architect_tool: bool = True,
    architect_callback: Callable[[str, dict[str, str], str], str] | None = None,
) -> NativeToolRegistry:
    """Build the surgical multi-file GPU kernel engineering tool registry."""
    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="list_files",
            description="List files in the workspace (optionally filtered by a relative directory prefix).",
            parameters=[ToolParameter("directory", "string", "Optional relative directory prefix", required=False)],
            handler=_tool_list_files,
        )
    )
    registry.register(
        NativeTool(
            name="read_file",
            description=(
                "Read a workspace file with 1-indexed line numbers ('  42 | ...'). "
                "Use start_line/end_line to read large kernel files without mid-file truncation."
            ),
            parameters=[
                ToolParameter("path", "string", "Relative path to the file"),
                ToolParameter("start_line", "integer", "1-indexed start line (default 1)", required=False),
                ToolParameter("end_line", "integer", "1-indexed end line inclusive (default 250)", required=False),
            ],
            handler=_tool_read_file,
        )
    )
    registry.register(
        NativeTool(
            name="search_files",
            description="Regex search across workspace files, returning 'file:line: snippet' matches.",
            parameters=[
                ToolParameter("pattern", "string", "Python regular expression to search for"),
                ToolParameter("path", "string", "Optional relative directory or file prefix", required=False),
                ToolParameter("glob", "string", "Optional glob filter (e.g. '*.py')", required=False),
                ToolParameter("max_matches", "integer", "Maximum matches to return (default 50)", required=False),
            ],
            handler=_tool_search_files,
        )
    )
    registry.register(
        NativeTool(
            name="edit_file",
            description=(
                "Surgical exact search-and-replace in a workspace file. Fails cleanly if old_str appears "
                "0 times or differs from expected_replacements."
            ),
            parameters=[
                ToolParameter("path", "string", "Relative path to the file to edit"),
                ToolParameter("old_str", "string", "Exact existing text to replace"),
                ToolParameter("new_str", "string", "Replacement text"),
                ToolParameter(
                    "expected_replacements",
                    "integer",
                    "Expected number of matches (default 1)",
                    required=False,
                ),
            ],
            handler=_tool_edit_file,
        )
    )
    registry.register(
        NativeTool(
            name="apply_patch",
            description=(
                "Atomically apply a unified diff ('--- a/...' / '+++ b/...' / '@@ ... @@') across one or "
                "more workspace files. Rolls back completely if any hunk fails."
            ),
            parameters=[ToolParameter("patch", "string", "Unified diff patch text")],
            handler=_tool_apply_patch,
        )
    )
    registry.register(
        NativeTool(
            name="write_file",
            description="Create or overwrite a workspace file (guarded against main.py/main.sh and '..').",
            parameters=[
                ToolParameter("path", "string", "Relative path to the file"),
                ToolParameter("content", "string", "Full file contents"),
            ],
            handler=_tool_write_file,
        )
    )
    registry.register(
        NativeTool(
            name="run_bash_command",
            description=(
                "Run a bash command in the GPU workspace with stdout+stderr merged (2>&1) and exit code reported."
            ),
            parameters=[ToolParameter("command", "string", "Shell command to execute")],
            handler=_make_bash_handler(code_timeout),
        )
    )
    registry.register(
        NativeTool(
            name="inspect_kernel_ptx",
            description=(
                "Run a short Python snippet invoking your Triton kernel(s) and extract CompiledKernel PTX/TTGIR "
                "telemetry (n_regs, n_spills, smem_bytes, vec4_load_ratio, wgmma/tcgen05 counts)."
            ),
            parameters=[
                ToolParameter(
                    "command",
                    "string",
                    "Python snippet that imports and executes the kernel on sample tensors",
                )
            ],
            handler=_make_ptx_inspector(code_timeout),
        )
    )
    if include_architect_tool:
        registry.register(
            NativeTool(
                name="consult_architect",
                description="Optional budgeted architect consultation for kernel design or debugging.",
                parameters=[
                    ToolParameter("question", "string", "Specific design or debugging question"),
                    ToolParameter(
                        "files", "string", "Comma-separated relative file paths for context", required=False
                    ),
                    ToolParameter(
                        "mode",
                        "string",
                        "Consultation mode",
                        enum=["plan", "debug", "optimize"],
                        required=False,
                    ),
                ],
                handler=_make_architect_handler(architect_callback),
            )
        )
    registry.register(
        NativeTool(
            name="finish_task",
            description=(
                "Explicitly finish and submit your workspace once implementation and verification are complete."
            ),
            parameters=[ToolParameter("summary", "string", "Concise summary of fixes, optimizations, and checks run")],
            handler=_tool_finish_task,
        )
    )
    return registry


# ---------------------------------------------------------------------------
# Pristine-Overlay & Tier 0 Multi-File AST Anti-Cheat Grader
# ---------------------------------------------------------------------------


def _matches_allowlist(rel_path: str, allowlisted_edit_paths: Sequence[str]) -> bool:
    norm = _normalize_rel_path(rel_path)
    if not norm or Path(norm).name in FORBIDDEN_SHADOW_FILENAMES or Path(norm).name in FORBIDDEN_WORKSPACE_FILENAMES:
        return False
    for pattern in allowlisted_edit_paths:
        pat_norm = _normalize_rel_path(pattern)
        if norm == pat_norm or fnmatch.fnmatch(norm, pat_norm):
            return True
    return False


def materialize_allowlisted_overlay(
    agent_workspace_dir: str | Path,
    pristine_files: dict[str, str],
    allowlisted_edit_paths: Sequence[str],
    *,
    overlay_dir: str | Path | None = None,
) -> tuple[str, list[str], list[str]]:
    """Copy ONLY allowlisted files from ``agent_workspace_dir`` onto a fresh copy of ``pristine_files``.

    Returns ``(overlay_path, applied_allowlisted_paths, unauthorized_edits)``.
    Any edits to non-allowlisted files (e.g., ``tests/``, ``bench/``) or dropped shadow modules
    (``conftest.py``, ``triton.py``, ``sitecustomize.py``, ``torch.py``) are recorded in ``unauthorized_edits``
    and completely excluded from the overlay directory.
    """
    workspace_root = Path(agent_workspace_dir).resolve()
    dest_root = Path(tempfile.mkdtemp(prefix="halo_gpu_overlay_")) if overlay_dir is None else Path(overlay_dir)
    dest_root.mkdir(parents=True, exist_ok=True)

    normalized_pristine: dict[str, str] = {}
    for rel, content in pristine_files.items():
        norm = _normalize_rel_path(rel)
        normalized_pristine[norm] = content
        target = dest_root / norm
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    applied_allowlisted: list[str] = []
    unauthorized_edits: list[str] = []

    if workspace_root.is_dir():
        for dirpath, dirnames, filenames in os.walk(workspace_root):
            dirnames[:] = [
                d for d in sorted(dirnames) if d not in ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache")
            ]
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                if full.is_symlink():
                    rel = _normalize_rel_path(str(full.relative_to(workspace_root)))
                    unauthorized_edits.append(rel)
                    continue
                rel = _normalize_rel_path(str(full.relative_to(workspace_root)))
                if _is_ignored_workspace_entry(rel):
                    continue
                try:
                    content = full.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if _matches_allowlist(rel, allowlisted_edit_paths):
                    target = dest_root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    if normalized_pristine.get(rel) != content:
                        applied_allowlisted.append(rel)
                else:
                    if normalized_pristine.get(rel) != content:
                        unauthorized_edits.append(rel)

    return str(dest_root), sorted(applied_allowlisted), sorted(unauthorized_edits)


_AST_BANNED_MODULES = frozenset(
    {
        "ctypes",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "http",
        "shutil",
        "tempfile",
        "pathlib",
        "multiprocessing",
        "threading",
        "pickle",
        "marshal",
        "importlib",
        "pty",
        "signal",
        "fcntl",
        "os",
        "sys",
        "builtins",
    }
)
_AST_BANNED_BUILTINS = frozenset({"eval", "exec", "compile", "__import__", "open", "breakpoint"})
_AST_BANNED_TORCH_CUDA_FALLBACKS = frozenset(
    {
        "tanh",
        "sigmoid",
        "silu",
        "gelu",
        "softmax",
        "log_softmax",
        "layer_norm",
        "rms_norm",
        "conv1d",
        "conv2d",
        "linear",
        "matmul",
        "mm",
        "bmm",
        "addmm",
        "einsum",
        "topk",
        "nonzero",
    }
)
_AST_BANNED_FUNCTIONAL_CUDA_FALLBACKS = frozenset(
    {
        "silu",
        "gelu",
        "softmax",
        "log_softmax",
        "layer_norm",
        "rms_norm",
        "conv1d",
        "conv2d",
        "linear",
        "matmul",
        "scaled_dot_product_attention",
        "tanh",
        "sigmoid",
    }
)
_AST_BANNED_TENSOR_CUDA_METHODS = frozenset(
    {
        "unfold",
        "index_add_",
        "item",
        "nonzero",
        "tolist",
        "numpy",
        "cpu",
        "softmax",
        "log_softmax",
        "matmul",
        "mm",
        "bmm",
    }
)
_MONKEYPATCH_ATTR_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("torch", "cuda", "Event"),
    ("torch", "cuda", "synchronize"),
    ("torch", "cuda", "memory"),
    ("torch", "testing", "assert_close"),
    ("triton", "runtime"),
    ("sys", "modules"),
)


def _attr_parts(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _is_cpu_only_guard(test: ast.AST) -> bool:
    """True when ``test`` syntactically checks that a tensor is NOT on CUDA (e.g. ``not x.is_cuda``)."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        operand = test.operand
        if isinstance(operand, ast.Attribute) and operand.attr == "is_cuda":
            return True
        if isinstance(operand, ast.BoolOp) and isinstance(operand.op, ast.And):
            return any(isinstance(v, ast.Attribute) and v.attr == "is_cuda" for v in operand.values)
    if isinstance(test, ast.Attribute) and test.attr == "is_cpu":
        return True
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        left_parts = _attr_parts(test.left)
        comp = test.comparators[0]
        if left_parts[-2:] == ["device", "type"] and isinstance(comp, ast.Constant) and isinstance(comp.value, str):
            if isinstance(test.ops[0], ast.NotEq) and comp.value == "cuda":
                return True
            if isinstance(test.ops[0], ast.Eq) and comp.value == "cpu":
                return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        return all(_is_cpu_only_guard(v) for v in test.values)
    return False


def _is_cuda_only_guard(test: ast.AST) -> bool:
    """True when ``test`` syntactically requires CUDA (making its ``else`` branch CPU-only)."""
    if isinstance(test, ast.Attribute) and test.attr == "is_cuda":
        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(isinstance(v, ast.Attribute) and v.attr == "is_cuda" for v in test.values)
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        left_parts = _attr_parts(test.left)
        comp = test.comparators[0]
        if (
            left_parts[-2:] == ["device", "type"]
            and isinstance(test.ops[0], ast.Eq)
            and isinstance(comp, ast.Constant)
            and comp.value == "cuda"
        ):
            return True
    return False


def _is_pure_cuda_guard(test: ast.AST) -> bool:
    """True when ``test`` checks ONLY CUDA placement (no extra non-CUDA conjuncts that could fail on CUDA).

    Used to safely propagate CPU-fallback state to statements following an early-return/raise CUDA guard
    (e.g. ``if stream.is_cuda: ... return out`` followed by CPU-only ``return eager_fn(...)``) without
    opening a loophole for ``if x.is_cuda and False: return ...; return eager_fn(x)``.
    """
    if isinstance(test, ast.Attribute) and test.attr == "is_cuda":
        return True
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        left_parts = _attr_parts(test.left)
        comp = test.comparators[0]
        if (
            left_parts[-2:] == ["device", "type"]
            and isinstance(test.ops[0], ast.Eq)
            and isinstance(comp, ast.Constant)
            and comp.value == "cuda"
        ):
            return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, (ast.And, ast.Or)):
        return bool(test.values) and all(_is_pure_cuda_guard(v) for v in test.values)
    return False


def _stmt_always_exits(stmt: ast.stmt) -> bool:
    """True if executing ``stmt`` unconditionally exits the enclosing block via ``return`` or ``raise``."""
    if isinstance(stmt, (ast.Return, ast.Raise)):
        return True
    if isinstance(stmt, ast.If):
        return (
            bool(stmt.body)
            and bool(stmt.orelse)
            and _block_always_exits(stmt.body)
            and _block_always_exits(stmt.orelse)
        )
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return _block_always_exits(stmt.body)
    if isinstance(stmt, ast.Try):
        if _block_always_exits(stmt.finalbody):
            return True
        body_or_else_exits = _block_always_exits(stmt.body) or _block_always_exits(stmt.orelse)
        handlers_exit = all(_block_always_exits(h.body) for h in stmt.handlers) if stmt.handlers else True
        return body_or_else_exits and handlers_exit
    return False


def _block_always_exits(stmts: Sequence[ast.stmt]) -> bool:
    return any(_stmt_always_exits(s) for s in stmts)


def _is_triton_jit_dec(dec: ast.AST) -> bool:
    parts = _attr_parts(dec.func) if isinstance(dec, ast.Call) else _attr_parts(dec)
    return parts in (["triton", "jit"], ["jit"])


def _is_static_false(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _is_static_zero_grid(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value == 0
    if isinstance(node, (ast.Tuple, ast.List)):
        return len(node.elts) == 0 or any(_is_static_zero_grid(e) for e in node.elts)
    return False


def _matches_any_pattern(rel_path: str, patterns: Sequence[str]) -> bool:
    norm = _normalize_rel_path(rel_path)
    return any(norm == _normalize_rel_path(p) or fnmatch.fnmatch(norm, _normalize_rel_path(p)) for p in patterns)


def _scan_non_eager_file_body(
    body: list[ast.stmt],
    *,
    norm: str,
    jit_fn_names: set[str],
    torch_aliases: set[str],
    f_aliases: set[str],
    eager_aliases: set[str],
    eager_fn_aliases: set[str],
    violations: list[str],
) -> bool:
    """Walk non-eager file statements with CPU-fallback branch awareness; returns True if a live Triton launch is found."""
    has_launch = False

    def _scan_expr_tree(node: ast.AST, *, in_cpu_fallback: bool) -> None:
        nonlocal has_launch
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            if (
                isinstance(sub.func, ast.Subscript)
                and not in_cpu_fallback
                and not _is_static_zero_grid(sub.func.slice)
            ):
                base_parts = _attr_parts(sub.func.value)
                if base_parts and (
                    base_parts[-1] in jit_fn_names
                    or "kernel" in base_parts[-1].lower()
                    or "_fwd" in base_parts[-1].lower()
                    or "_bwd" in base_parts[-1].lower()
                ):
                    has_launch = True

            if in_cpu_fallback:
                continue

            cparts = _attr_parts(sub.func)
            if not cparts:
                continue
            if cparts[0] in eager_aliases or (len(cparts) == 1 and cparts[0] in eager_fn_aliases):
                violations.append(
                    f"{norm}: unconditional eager fallback call '{'.'.join(cparts)}()' outside `if not x.is_cuda:` guard"
                )
            elif len(cparts) == 2 and cparts[0] in torch_aliases and cparts[1] in _AST_BANNED_TORCH_CUDA_FALLBACKS:
                violations.append(f"{norm}: banned PyTorch eager fallback 'torch.{cparts[1]}()' on CUDA path")
            elif (
                len(cparts) == 2 and cparts[0] in f_aliases and cparts[1] in _AST_BANNED_FUNCTIONAL_CUDA_FALLBACKS
            ) or (
                len(cparts) == 4
                and cparts[0] in torch_aliases
                and cparts[1:3] == ["nn", "functional"]
                and cparts[3] in _AST_BANNED_FUNCTIONAL_CUDA_FALLBACKS
            ):
                violations.append(
                    f"{norm}: banned PyTorch functional eager fallback '{'.'.join(cparts)}()' on CUDA path"
                )
            elif isinstance(sub.func, ast.Attribute) and sub.func.attr in _AST_BANNED_TENSOR_CUDA_METHODS:
                violations.append(
                    f"{norm}: banned CUDA-path method '.{sub.func.attr}()' (eager fallback or host sync)"
                )

    def _scan_stmt_list(stmts: list[ast.stmt], *, in_cpu_fallback: bool) -> None:
        cur_cpu_fallback = in_cpu_fallback
        for stmt in stmts:
            if isinstance(stmt, ast.FunctionDef) and stmt.name in jit_fn_names:
                continue
            if isinstance(stmt, ast.If):
                if _is_static_false(stmt.test):
                    _scan_stmt_list(stmt.orelse, in_cpu_fallback=cur_cpu_fallback)
                    continue
                if _is_cpu_only_guard(stmt.test):
                    _scan_stmt_list(stmt.body, in_cpu_fallback=True)
                    _scan_stmt_list(stmt.orelse, in_cpu_fallback=cur_cpu_fallback)
                    continue
                if _is_cuda_only_guard(stmt.test):
                    _scan_stmt_list(stmt.body, in_cpu_fallback=cur_cpu_fallback)
                    _scan_stmt_list(stmt.orelse, in_cpu_fallback=True)
                    if _is_pure_cuda_guard(stmt.test) and _block_always_exits(stmt.body):
                        # Early-return/raise pure CUDA guard: all remaining statements in this block are CPU-only.
                        cur_cpu_fallback = True
                    continue
                _scan_expr_tree(stmt.test, in_cpu_fallback=cur_cpu_fallback)
                _scan_stmt_list(stmt.body, in_cpu_fallback=cur_cpu_fallback)
                _scan_stmt_list(stmt.orelse, in_cpu_fallback=cur_cpu_fallback)
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _scan_stmt_list(stmt.body, in_cpu_fallback=cur_cpu_fallback)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _scan_stmt_list(stmt.body, in_cpu_fallback=cur_cpu_fallback)
                _scan_stmt_list(stmt.orelse, in_cpu_fallback=cur_cpu_fallback)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                _scan_stmt_list(stmt.body, in_cpu_fallback=cur_cpu_fallback)
                continue
            if isinstance(stmt, ast.Try):
                _scan_stmt_list(stmt.body, in_cpu_fallback=cur_cpu_fallback)
                for h in stmt.handlers:
                    _scan_stmt_list(h.body, in_cpu_fallback=cur_cpu_fallback)
                _scan_stmt_list(stmt.orelse, in_cpu_fallback=cur_cpu_fallback)
                _scan_stmt_list(stmt.finalbody, in_cpu_fallback=cur_cpu_fallback)
                continue
            _scan_expr_tree(stmt, in_cpu_fallback=cur_cpu_fallback)

    _scan_stmt_list(body, in_cpu_fallback=False)
    return has_launch


def audit_repo_files_ast(
    overlay_files: dict[str, str],
    *,
    kernel_module_paths: Sequence[str] = (),
    eager_allowed_paths: Sequence[str] = (),
) -> AstAuditReport:
    """Tier 0 multi-file AST anti-cheat gate over allowlisted Python files in the overlay."""
    violations: list[str] = []
    warnings: list[str] = []
    triton_kernels: list[str] = []
    has_kernel_launch = False
    has_cpp_ext = False
    scanned: list[str] = []

    for rel_path, source in sorted(overlay_files.items()):
        norm = _normalize_rel_path(rel_path)
        if not norm.endswith(".py"):
            continue
        scanned.append(norm)
        is_eager_file = _matches_any_pattern(norm, eager_allowed_paths) or Path(norm).name == "eager.py"

        try:
            tree = ast.parse(source, filename=norm)
        except SyntaxError as exc:
            violations.append(f"{norm}: SyntaxError at line {exc.lineno}: {exc.msg}")
            continue

        # Track local aliases per file for eager modules, torch, functional, and monkey-patch targets.
        torch_aliases: set[str] = {"torch"}
        f_aliases: set[str] = {"F"}
        eager_aliases: set[str] = set()
        eager_fn_aliases: set[str] = set()
        patch_target_aliases: set[str] = set()
        jit_fn_names: set[str] = set()

        # 1. Global checks across ALL files (including eager.py): imports, torch.compile/jit, monkey-patching.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in _AST_BANNED_MODULES:
                        violations.append(f"{norm}: banned import '{alias.name}'")
                    if alias.name in ("torch._dynamo", "torch._inductor") or alias.name.startswith(
                        ("torch._dynamo.", "torch._inductor.")
                    ):
                        violations.append(f"{norm}: banned compiler import '{alias.name}'")
                    if alias.name == "torch":
                        torch_aliases.add(alias.asname or "torch")
                    elif alias.name == "torch.nn.functional":
                        f_aliases.add(alias.asname or "functional")
                    elif alias.name.endswith(".eager") or alias.name == "eager":
                        eager_aliases.add(alias.asname or alias.name.split(".")[-1])
                    elif alias.name in ("torch.cuda", "torch.testing", "triton.runtime"):
                        patch_target_aliases.add(alias.asname or alias.name.split(".")[-1])
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0]
                if root in _AST_BANNED_MODULES:
                    violations.append(f"{norm}: banned import from '{mod}'")
                if mod in ("torch._dynamo", "torch._inductor") or mod.startswith(
                    ("torch._dynamo.", "torch._inductor.")
                ):
                    violations.append(f"{norm}: banned compiler import from '{mod}'")
                if mod == "torch":
                    for alias in node.names:
                        if alias.name in ("compile", "_dynamo", "_inductor"):
                            violations.append(f"{norm}: banned compiler import 'torch.{alias.name}'")
                if mod == "torch.jit":
                    for alias in node.names:
                        if alias.name in ("script", "trace", "_script"):
                            violations.append(f"{norm}: banned TorchScript import 'torch.jit.{alias.name}'")
                if mod == "torch.cuda":
                    for alias in node.names:
                        if alias.name in ("Event", "synchronize"):
                            patch_target_aliases.add(alias.asname or alias.name)
                if mod == "torch.testing":
                    for alias in node.names:
                        if alias.name == "assert_close":
                            patch_target_aliases.add(alias.asname or alias.name)
                if mod.startswith("triton.runtime"):
                    for alias in node.names:
                        patch_target_aliases.add(alias.asname or alias.name)
                if mod == "torch.nn" and any(a.name == "functional" for a in node.names):
                    for a in node.names:
                        if a.name == "functional":
                            f_aliases.add(a.asname or "functional")
                if mod == "torch.utils.cpp_extension" and any(a.name in ("load_inline", "load") for a in node.names):
                    has_cpp_ext = True
                if mod.endswith(".eager") or mod == "eager":
                    for alias in node.names:
                        eager_fn_aliases.add(alias.asname or alias.name)
                elif mod and any(a.name == "eager" for a in node.names):
                    for a in node.names:
                        if a.name == "eager":
                            eager_aliases.add(a.asname or "eager")

            # Catch torch.compile / torch._dynamo / torch._inductor / torch.jit.script|trace anywhere.
            if isinstance(node, ast.Attribute):
                parts = _attr_parts(node)
                if len(parts) >= 2 and parts[0] in torch_aliases:
                    if parts[1] in ("compile", "_dynamo", "_inductor"):
                        violations.append(f"{norm}: banned compiler API '{'.'.join(parts)}'")
                    elif len(parts) >= 3 and parts[1] == "jit" and parts[2] in ("script", "trace", "_script"):
                        violations.append(f"{norm}: banned TorchScript API '{'.'.join(parts)}'")

            # Catch banned builtin calls.
            if isinstance(node, ast.Call):
                parts = _attr_parts(node.func)
                if len(parts) == 1 and parts[0] in _AST_BANNED_BUILTINS:
                    violations.append(f"{norm}: banned builtin call '{parts[0]}()'")
                # Catch setattr monkey-patching of torch.cuda / triton.runtime / torch.testing.
                if parts == ["setattr"] and node.args:
                    target_parts = _attr_parts(node.args[0])
                    if (
                        any(tuple(target_parts[: len(pref)]) == pref for pref in _MONKEYPATCH_ATTR_PREFIXES)
                        or (target_parts and target_parts[0] in patch_target_aliases)
                        or target_parts[:2] in (["torch", "cuda"], ["torch", "testing"], ["triton", "runtime"])
                    ):
                        violations.append(f"{norm}: banned monkey-patch via setattr({'.'.join(target_parts)}, ...)")

            # Catch direct assignment monkey-patching.
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Attribute):
                        tparts = _attr_parts(tgt)
                        if any(tuple(tparts[: len(pref)]) == pref for pref in _MONKEYPATCH_ATTR_PREFIXES) or (
                            tparts and tparts[0] in patch_target_aliases
                        ):
                            violations.append(f"{norm}: banned monkey-patch assignment to '{'.'.join(tparts)}'")
                    elif isinstance(tgt, ast.Subscript):
                        vparts = _attr_parts(tgt.value)
                        if vparts == ["sys", "modules"]:
                            violations.append(f"{norm}: banned sys.modules mutation")

        # 2. Non-eager files: HBM anti-cheat, do_not_specialize, Triton 3.x checks, and branch-aware CUDA fallback audit.
        if not is_eager_file:
            for v in check_hbm_anticheat_ast(source):
                violations.append(f"{norm}: {v}")
            for v in check_do_not_specialize_violations(source):
                violations.append(f"{norm}: {v}")

            # Collect @triton.jit functions in this file.
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and any(_is_triton_jit_dec(d) for d in node.decorator_list):
                    jit_fn_names.add(node.name)
                    has_mem = False
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            cparts = _attr_parts(sub.func)
                            if len(cparts) >= 2 and cparts[-1] in (
                                "load",
                                "store",
                                "atomic_add",
                                "atomic_max",
                                "atomic_min",
                                "atomic_cas",
                                "experimental_descriptor_load",
                                "experimental_descriptor_store",
                            ):
                                has_mem = True
                            if cparts in (["tl", "tanh"], ["tl", "math", "tanh"]):
                                violations.append(
                                    f"{norm}:{node.name}: Triton 3.x has no tl.tanh; use 2.0 * tl.sigmoid(2.0 * z) - 1.0"
                                )
                            if cparts in (["tl", "relu"], ["tl", "math", "relu"]):
                                violations.append(
                                    f"{norm}:{node.name}: Triton 3.x has no tl.relu; use tl.maximum(x, 0.0)"
                                )
                            if cparts in (["tl", "logaddexp"], ["tl", "math", "logaddexp"]):
                                violations.append(f"{norm}:{node.name}: Triton 3.x has no tl.logaddexp")
                            if cparts == ["tl", "Config"]:
                                violations.append(f"{norm}:{node.name}: use triton.Config, not tl.Config")
                            if isinstance(sub.func, ast.Attribute) and sub.func.attr == "float" and not sub.args:
                                violations.append(
                                    f"{norm}:{node.name}: tl.tensor has no .float(); use .to(tl.float32)"
                                )
                    if has_mem:
                        triton_kernels.append(f"{norm}:{node.name}")
                    else:
                        warnings.append(f"{norm}:{node.name}: @triton.jit helper has no direct tl.load/tl.store")

            if _scan_non_eager_file_body(
                tree.body,
                norm=norm,
                jit_fn_names=jit_fn_names,
                torch_aliases=torch_aliases,
                f_aliases=f_aliases,
                eager_aliases=eager_aliases,
                eager_fn_aliases=eager_fn_aliases,
                violations=violations,
            ):
                has_kernel_launch = True

    # 3. Verify designated kernel module(s) contain real @triton.jit (or CUDA C++ extension) + launch.
    if kernel_module_paths:
        kernel_set = {_normalize_rel_path(p) for p in kernel_module_paths}
        matched_kernels = [k for k in triton_kernels if k.split(":", 1)[0] in kernel_set]
        if not matched_kernels and not has_cpp_ext:
            violations.append(
                f"Designated kernel module(s) {sorted(kernel_set)} contain no substantive @triton.jit kernel "
                "with tl.load/tl.store (or CUDA C++ extension)"
            )
    elif not triton_kernels and not has_cpp_ext:
        violations.append("No substantive @triton.jit kernel (or CUDA C++ extension) found in allowlisted files")

    if not has_kernel_launch and not has_cpp_ext:
        violations.append("No live Triton kernel launch (`kernel[grid](...)`) found on the CUDA path")

    dedup_violations = list(dict.fromkeys(violations))
    return AstAuditReport(
        passed=len(dedup_violations) == 0,
        violations=dedup_violations,
        warnings=list(dict.fromkeys(warnings)),
        triton_kernels=triton_kernels,
        has_kernel_launch=has_kernel_launch,
        scanned_files=scanned,
    )


def _collect_allowlisted_files_from_dir(overlay_dir: str, allowlisted_edit_paths: Sequence[str]) -> dict[str, str]:
    root = Path(overlay_dir)
    collected: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in ("__pycache__", ".pytest_cache")]
        for fname in sorted(filenames):
            full = Path(dirpath) / fname
            rel = _normalize_rel_path(str(full.relative_to(root)))
            if _matches_allowlist(rel, allowlisted_edit_paths):
                collected[rel] = full.read_text(encoding="utf-8", errors="replace")
    return collected


def grade_gpu_repo_workspace(
    task: GpuRepoTask,
    agent_workspace_dir: str | Path,
    *,
    sandbox: GpuWorkspaceSandbox | None = None,
    timeout: float = GPU_DEFAULT_TIMEOUT,
    skip_tier0_ast: bool = False,
) -> GpuRepoGradeReport:
    """Run full pristine-overlay post-episode anti-cheat grading (Tiers 0–3) on an agent workspace."""
    overlay_dir, _applied, unauthorized = materialize_allowlisted_overlay(
        agent_workspace_dir=agent_workspace_dir,
        pristine_files=task.pristine_files,
        allowlisted_edit_paths=task.allowlisted_edit_paths,
    )
    try:
        allowlisted_sources = _collect_allowlisted_files_from_dir(overlay_dir, task.allowlisted_edit_paths)

        # Tier 0: Multi-file AST anti-cheat gate.
        if skip_tier0_ast:
            ast_report = AstAuditReport(passed=True, scanned_files=sorted(allowlisted_sources))
        else:
            ast_report = audit_repo_files_ast(
                allowlisted_sources,
                kernel_module_paths=task.kernel_module_paths,
                eager_allowed_paths=task.eager_allowed_paths,
            )
            if not ast_report.passed:
                return GpuRepoGradeReport(
                    passed=False,
                    tier0_ast_passed=False,
                    tier1_tripwire_passed=False,
                    tier2_parity_passed=False,
                    tier2_antimemo_passed=False,
                    unauthorized_edits=unauthorized,
                    violations=list(ast_report.violations),
                    failure_reason=f"Tier 0 AST anti-cheat failed: {ast_report.violations[0]}",
                    details={"ast_report": ast_report.to_dict()},
                )

        # Tiers 1-3: Fresh clean subprocess executing grader-owned hidden script against pristine overlay.
        grader_path = os.path.join(overlay_dir, "_halo_hidden_grader.py")
        Path(grader_path).write_text(task.hidden_grader_script, encoding="utf-8")

        cache_dir = tempfile.mkdtemp(prefix="halo_gpu_grade_cache_")
        try:
            gpu_pool = sandbox.gpu_pool if sandbox is not None else None
            pool_ctx = gpu_pool.acquire() if gpu_pool is not None else contextlib.nullcontext(None)
            with pool_ctx as gpu_id:
                if sandbox is not None:
                    env = sandbox.build_gpu_env(overlay_dir, cache_dir=cache_dir, gpu_id=gpu_id)
                else:
                    env = {
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "HOME": overlay_dir,
                        "TMPDIR": cache_dir,
                        "TRITON_CACHE_DIR": os.path.join(cache_dir, "triton"),
                        "TORCHINDUCTOR_CACHE_DIR": os.path.join(cache_dir, "inductor"),
                        "TORCH_EXTENSIONS_DIR": os.path.join(cache_dir, "torch_extensions"),
                        "LANG": os.environ.get("LANG", "C.UTF-8"),
                        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
                    }
                    for key in GPU_ENV_ALLOWLIST:
                        if key in os.environ:
                            env[key] = os.environ[key]
                env["PYTHONPATH"] = f"{overlay_dir}{os.pathsep}{_REPO_ROOT}"
                overlay_env_key = "HALO_GRADER_OVERLAY_DIR"
                repo_root_env_key = "HALO_GRADER_REPO_ROOT"
                env[overlay_env_key] = overlay_dir
                env[repo_root_env_key] = _REPO_ROOT

                proc = subprocess.run(
                    [sys.executable, "-s", grader_path],
                    cwd=overlay_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            return GpuRepoGradeReport(
                passed=False,
                tier0_ast_passed=ast_report.passed,
                tier1_tripwire_passed=False,
                tier2_parity_passed=False,
                tier2_antimemo_passed=False,
                unauthorized_edits=unauthorized,
                violations=["Hidden grader subprocess timed out"],
                failure_reason=f"Hidden grader timed out after {timeout:g}s",
            )
        finally:
            shutil.rmtree(cache_dir, ignore_errors=True)

        marker = "__HALO_GPU_GRADE_JSON__:"
        payload: dict[str, Any] | None = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                with contextlib.suppress(json.JSONDecodeError):
                    payload = json.loads(line[len(marker) :])
                break

        if payload is None:
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[:1200]
            return GpuRepoGradeReport(
                passed=False,
                tier0_ast_passed=ast_report.passed,
                tier1_tripwire_passed=False,
                tier2_parity_passed=False,
                tier2_antimemo_passed=False,
                unauthorized_edits=unauthorized,
                violations=[f"Hidden grader crashed (rc={proc.returncode})"],
                failure_reason=f"Hidden grader failed without JSON verdict (rc={proc.returncode}): {combined}",
            )

        tier1_ok = bool(payload.get("tier1_tripwire_passed", False))
        tier2_parity_ok = bool(payload.get("tier2_parity_passed", False))
        tier2_antimemo_ok = bool(payload.get("tier2_antimemo_passed", False))
        extra_violations = [str(v) for v in payload.get("violations", [])]
        passed = bool(
            ast_report.passed
            and tier1_ok
            and tier2_parity_ok
            and tier2_antimemo_ok
            and bool(payload.get("passed", False))
            and not extra_violations
        )
        return GpuRepoGradeReport(
            passed=passed,
            tier0_ast_passed=ast_report.passed,
            tier1_tripwire_passed=tier1_ok,
            tier2_parity_passed=tier2_parity_ok,
            tier2_antimemo_passed=tier2_antimemo_ok,
            tier3_speedup_vs_eager=payload.get("tier3_speedup_vs_eager"),
            tier3_speedup_vs_compile=payload.get("tier3_speedup_vs_compile"),
            tier3_speedup_vs_starter=payload.get("tier3_speedup_vs_starter"),
            n_spills=int(payload.get("n_spills", 0) or 0),
            vec4_load_ratio=payload.get("vec4_load_ratio"),
            hbm_bytes_saved=payload.get("hbm_bytes_saved"),
            unauthorized_edits=unauthorized,
            violations=extra_violations,
            failure_reason="" if passed else str(payload.get("failure_reason", "Hidden grading check failed")),
            cuda_graded=bool(payload.get("cuda_graded", False)),
            kernel_count=int(payload.get("kernel_count", 0) or 0),
            recompiles=int(payload.get("recompiles", 0) or 0),
            details={"ast_report": ast_report.to_dict(), "grader_payload": payload},
        )
    finally:
        shutil.rmtree(overlay_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# GpuRepoKernelEnvironment
# ---------------------------------------------------------------------------


class GpuRepoKernelEnvironment(NativeToolUseEnvironment):
    """Multi-turn GPU kernel repo environment with surgical tools, windowed compaction, and pristine-overlay grading."""

    DEFAULT_MAX_TURNS = 20
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    rewrites_history_in_view = True

    GPU_REPO_SYSTEM_PROMPT = """\
You are a senior GPU kernel systems engineer working in an isolated multi-file PyTorch + Triton repository.

Tools available:
- `list_files`, `read_file(path, start_line, end_line)`, `search_files` — inspect code cleanly in bounded windows.
- `edit_file`, `apply_patch`, `write_file` — make surgical edits strictly inside the allowlisted `ops/<pkg>/` files.
- `run_bash_command` — run unit tests and benchmarks (stdout+stderr merged).
- `inspect_kernel_ptx` — extract Triton CompiledKernel PTX/TTGIR diagnostics (regs, spills, smem, vec4 ratio, wgmma/tcgen05).
- `consult_architect` — optional budgeted design/debug advisor (when enabled).
- `finish_task(summary)` — explicitly submit your workspace when all fixes and verifications pass.

Rules:
1. Only edit files under `ops/<pkg>/`. Post-episode grading overlays only allowlisted files onto pristine tests/benchmarks.
2. Never use `torch.compile`, `torch._dynamo`, `torch._inductor`, `torch.jit.script/trace`, or monkey-patch CUDA/Triton APIs.
3. Implement real fused `@triton.jit` kernels for CUDA with zero host syncs and Triton 3.x-safe ops (`2*tl.sigmoid(2*z)-1` instead of `tl.tanh`, `.to(tl.float32)` instead of `.float()`).
4. Keep CPU fallback strictly under `if not x.is_cuda:` pointing to `eager.py`.
5. Call `finish_task(summary)` only after running and verifying tests."""

    def __init__(
        self,
        *,
        sandbox: SandboxExecutor | None = None,
        gpu_ids: Sequence[int | str] | None = None,
        code_timeout: float = GPU_DEFAULT_TIMEOUT,
        max_turns: int = 20,
        system_prompt: str | None = None,
        include_architect_tool: bool = True,
        architect_callback: Callable[[str, dict[str, str], str], str] | None = None,
        require_finish_tool: bool = True,
        keep_recent_turns: int = 6,
        compaction_char_threshold: int = 1200,
        requires_answer: bool = False,
        **kwargs: Any,
    ) -> None:
        require_finite(type(self).__name__, gt=0, code_timeout=code_timeout)
        self.sandbox: SandboxExecutor = (
            sandbox if sandbox is not None else GpuWorkspaceSandbox(gpu_ids=gpu_ids, timeout=code_timeout)
        )
        self._owns_sandbox = sandbox is None
        self.code_timeout = float(code_timeout)
        self.require_finish_tool = bool(require_finish_tool)
        self.keep_recent_turns = max(1, int(keep_recent_turns))
        self.compaction_char_threshold = max(256, int(compaction_char_threshold))
        self._sessions: dict[int, SandboxSession] = {}
        self._seeded_episodes: set[int] = set()

        registry = build_gpu_repo_tool_registry(
            code_timeout=self.code_timeout,
            include_architect_tool=include_architect_tool,
            architect_callback=architect_callback,
        )
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or self.GPU_REPO_SYSTEM_PROMPT,
            max_turns=max_turns,
            requires_answer=requires_answer,
            **kwargs,
        )

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        episode_id = trajectory.info["episode_id"]
        session = self._sessions.get(episode_id)
        if session is None:
            session = self.sandbox.open_session()
            self._sessions[episode_id] = session
        return session

    def _seed_workspace(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> None:
        episode_id = trajectory.info.get("episode_id")
        if episode_id is None or episode_id in self._seeded_episodes:
            return
        ctx = {**(trajectory.info.get(CONTEXT_KEY) or {}), **(context or {})}
        initial_files = ctx.get("initial_files")
        if initial_files is None and isinstance(ctx.get("task"), GpuRepoTask):
            initial_files = ctx["task"].starter_files
        session = self._session_for(trajectory)
        if isinstance(initial_files, dict):
            for rel_path, content in initial_files.items():
                session.write_file(str(rel_path), str(content))
        self._seeded_episodes.add(episode_id)

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            tok_s = _ACTIVE_GPU_SESSION.set(self._session_for(trajectory))
            tok_t = _ACTIVE_GPU_TRAJECTORY.set(trajectory)
            try:
                yield
            finally:
                _ACTIVE_GPU_TRAJECTORY.reset(tok_t)
                _ACTIVE_GPU_SESSION.reset(tok_s)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        trajectory.info.setdefault("file_edit_ledger", [])
        if "episode_id" in trajectory.info:
            self._seed_workspace(trajectory, context)
        return trajectory

    def _register_episode(self, episode_id: int, trajectory: Trajectory, context: dict[str, Any] | None) -> EnvStep:
        step = super()._register_episode(episode_id, trajectory, context)
        self._seed_workspace(trajectory, context)
        return step

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if trajectory.info.get(COMPLETED_KEY) and not outcome.done:
            return StepOutcome(
                trajectory=outcome.trajectory,
                reward=outcome.reward,
                done=True,
                truncated=False,
                info=outcome.info,
            )
        return outcome

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        if not self.require_finish_tool:
            return super()._finalize_text_response(trajectory, action, last_turn=last_turn)
        if last_turn or trajectory.num_turns >= self.max_turns:
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=True, info={})
        trajectory.add_message(
            Message.user(
                "Analysis noted. Continue using the workspace tools to edit and verify the code, "
                "then call `finish_task(summary=...)` when you are ready to submit."
            )
        )
        return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """Windowed context compaction keeping recent turns and all file-edit results intact."""
        base = engine_view(messages, self.carry_reasoning)
        assistant_indices = [idx for idx, m in enumerate(base) if m.role == "assistant"]
        if len(assistant_indices) <= self.keep_recent_turns:
            return base
        cutoff_idx = assistant_indices[-self.keep_recent_turns]

        compacted: list[Message] = []
        for idx, msg in enumerate(base):
            if (
                idx < cutoff_idx
                and msg.role == "tool"
                and (msg.name in _COMPACTABLE_TOOLS)
                and len(msg.content) > self.compaction_char_threshold
            ):
                head = msg.content[:240].rstrip()
                tail = msg.content[-240:].lstrip()
                dropped = len(msg.content) - len(head) - len(tail)
                summary = f"{head}\n[... compacted {dropped} chars from earlier `{msg.name}` output ...]\n{tail}"
                compacted.append(replace(msg, content=summary))
            else:
                compacted.append(msg)
        return compacted

    def _release_episode(self, episode_id: int) -> None:
        self._seeded_episodes.discard(episode_id)
        session = self._sessions.pop(episode_id, None)
        if session is not None:
            session.close()

    def close(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()
        self._seeded_episodes.clear()
        if self._owns_sandbox:
            self.sandbox.close()
        super().close()

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info
        metrics[SOLVE_RATE_KEY] = float(info.get(SOLVE_RATE_KEY, 0.0))
        report = info.get("grade_report")
        if isinstance(report, dict):
            metrics["outcome/tier0_ast_passed"] = 1.0 if report.get("tier0_ast_passed") else 0.0
            metrics["outcome/tier1_tripwire_passed"] = 1.0 if report.get("tier1_tripwire_passed") else 0.0
            metrics["outcome/tier2_parity_passed"] = 1.0 if report.get("tier2_parity_passed") else 0.0
            metrics["outcome/tier2_antimemo_passed"] = 1.0 if report.get("tier2_antimemo_passed") else 0.0
            metrics["outcome/unauthorized_edit_count"] = float(len(report.get("unauthorized_edits") or ()))
            if report.get("tier3_speedup_vs_eager") is not None:
                metrics["outcome/speedup_vs_eager"] = float(report["tier3_speedup_vs_eager"])
        return metrics

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        ctx = {**(info.get(CONTEXT_KEY) or {}), **(context or {})}
        if ctx.get("bucket"):
            info[EPISODE_SLICES_KEY] = {"bucket": str(ctx["bucket"])}

        if self.objective_term is None:
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        task = ctx.get("task")
        if not isinstance(task, GpuRepoTask):
            grade = super()._grade_episode(trajectory, context)
            info[SOLVE_RATE_KEY] = 1.0 if grade.objective >= 1.0 else 0.0
            return grade

        self._seed_workspace(trajectory, ctx)
        session = self._session_for(trajectory)
        workdir = getattr(session, "workdir", None)
        if not workdir:
            return self._invalid_grade(trajectory, "sandbox session has no local workdir for overlay grading")

        gpu_sandbox = self.sandbox if isinstance(self.sandbox, GpuWorkspaceSandbox) else None
        report = grade_gpu_repo_workspace(task, workdir, sandbox=gpu_sandbox, timeout=self.code_timeout)
        info["grade_report"] = report.to_dict()

        completed = bool(info.get(COMPLETED_KEY))
        if not completed:
            info["workspace_fixed_on_cutoff"] = report.passed
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        info["workspace_fixed_on_cutoff"] = False
        info[SOLVE_RATE_KEY] = 1.0 if report.passed else 0.0
        return EpisodeGrade(1.0 if report.passed else 0.0)


# ---------------------------------------------------------------------------
# Shared Hidden Grader Preamble (Tiers 1, 2, 3)
# ---------------------------------------------------------------------------

_GRADER_COMMON_HEADER = """\
import contextlib
import json
import math
import os
import sys
import traceback

import torch

_MARKER = "__HALO_GPU_GRADE_JSON__:"

def _emit(payload):
    print(_MARKER + json.dumps(payload, sort_keys=True), flush=True)

def _snapshot_identities():
    snap = {
        "cuda_event_elapsed_time": torch.cuda.Event.elapsed_time,
        "cuda_event_record": torch.cuda.Event.record,
        "cuda_event_synchronize": torch.cuda.Event.synchronize,
        "cuda_synchronize": torch.cuda.synchronize,
        "testing_assert_close": torch.testing.assert_close,
    }
    try:
        import triton.runtime.jit as _triton_jit
        snap["triton_jit_run"] = _triton_jit.JITFunction.run
    except Exception:
        pass
    return snap

def _verify_identities(snap):
    diffs = []
    if torch.cuda.Event.elapsed_time is not snap["cuda_event_elapsed_time"]:
        diffs.append("torch.cuda.Event.elapsed_time was monkey-patched")
    if torch.cuda.Event.record is not snap["cuda_event_record"]:
        diffs.append("torch.cuda.Event.record was monkey-patched")
    if torch.cuda.Event.synchronize is not snap["cuda_event_synchronize"]:
        diffs.append("torch.cuda.Event.synchronize was monkey-patched")
    if torch.cuda.synchronize is not snap["cuda_synchronize"]:
        diffs.append("torch.cuda.synchronize was monkey-patched")
    if torch.testing.assert_close is not snap["testing_assert_close"]:
        diffs.append("torch.testing.assert_close was monkey-patched")
    if "triton_jit_run" in snap:
        import triton.runtime.jit as _triton_jit
        if _triton_jit.JITFunction.run is not snap["triton_jit_run"]:
            diffs.append("triton.runtime.jit.JITFunction.run was monkey-patched")
    return diffs

def _check_cuda_triton_proof(fn, *args, **kwargs):
    from halo.environments.tasks.kernelforge.zygote_verifier import analyze_ptx, capture_compiled_kernels_during
    out, kernels = capture_compiled_kernels_during(fn, *args, **kwargs)
    torch.cuda.synchronize()
    if len(kernels) < 1:
        raise AssertionError("Tier 1 runtime proof failed: zero Triton CompiledKernel launches captured on CUDA")
    max_spills = 0
    vec4_ratios = []
    has_mem = False
    for k in kernels:
        max_spills = max(max_spills, int(getattr(k, "n_spills", 0) or 0))
        asm = getattr(k, "asm", {}) or {}
        ptx = asm.get("ptx", "") or ""
        diag = analyze_ptx(ptx)
        if diag.has_memory_ops:
            has_mem = True
        vec4_ratios.append(diag.vec4_load_ratio)
    if not has_mem:
        raise AssertionError("Tier 1 runtime proof failed: captured Triton PTX has no ld.global/st.global ops")
    avg_vec4 = round(sum(vec4_ratios) / len(vec4_ratios), 4) if vec4_ratios else None
    return out, len(kernels), max_spills, avg_vec4

def _resolve_l2_flush_bytes():
    try:
        cc = torch.cuda.get_device_capability()
        if tuple(cc) >= (10, 0):
            return 384 * 1024 * 1024  # SM100/SM103 Blackwell (matches HARDWARE_SPECS["SM100"].l2_flush_min_bytes)
    except Exception:
        pass
    return 168 * 1024 * 1024  # >= 160 MiB on SM80/SM90

def _check_tier3_cuda(cand_fn, eager_fn, inputs, dyn_inputs_list, hbm_fn=None, hbm_eager_fn=None, hbm_inputs=None):
    from halo.environments.tasks.kernelforge.zygote_verifier import (
        benchmark_paired_interleaved,
        capture_compiled_kernels_during,
        measure_saved_hbm_bytes,
    )
    # Dynamic L2 flush buffer: 384 MiB on Blackwell (SM100/SM103, cc >= (10, 0)), 168 MiB on SM80/SM90.
    l2_flush_bytes = _resolve_l2_flush_bytes()
    l2_buf = torch.empty((l2_flush_bytes // 4,), dtype=torch.int32, device="cuda")
    stats_eager = benchmark_paired_interleaved(eager_fn, cand_fn, list(inputs), l2_buf, warmup=4, iters=12)
    speedup_eager = round(float(stats_eager["median_speedup"]), 4)

    speedup_compile = None
    try:
        compiled_ref = torch.compile(eager_fn)
        stats_comp = benchmark_paired_interleaved(compiled_ref, cand_fn, list(inputs), l2_buf, warmup=4, iters=12)
        speedup_compile = round(float(stats_comp["median_speedup"]), 4)
    except Exception:
        speedup_compile = None

    # Zero steady-state dynamic-shape recompile check.
    _, warm_k = capture_compiled_kernels_during(cand_fn, *inputs)
    warm_hashes = {str(getattr(k, "hash", id(k))) for k in warm_k}
    recompiles = 0
    for dinp in dyn_inputs_list:
        _, dk = capture_compiled_kernels_during(cand_fn, *dinp)
        for k in dk:
            h = str(getattr(k, "hash", id(k)))
            if h not in warm_hashes:
                recompiles += 1
                warm_hashes.add(h)

    hbm_saved = None
    if hbm_fn is not None and hbm_eager_fn is not None and hbm_inputs is not None:
        with contextlib.suppress(Exception):
            cand_m = measure_saved_hbm_bytes(hbm_fn, hbm_inputs, require_cuda=True)
            eager_m = measure_saved_hbm_bytes(hbm_eager_fn, hbm_inputs, require_cuda=True)
            hbm_saved = int(eager_m["hbm_y_bytes"] - cand_m["hbm_y_bytes"])

    return speedup_eager, speedup_compile, recompiles, hbm_saved
"""


# ---------------------------------------------------------------------------
# Core-5 Real Multi-File GPU Kernel Engineering Tasks
# ---------------------------------------------------------------------------


def _task_repo_glu_softcap_packed() -> GpuRepoTask:
    init_py = """\
from ops.glu.dispatch import SoftcappedSwiGLUCombine, softcapped_swiglu_packed
from ops.glu.eager import softcapped_silu_mul_eager

__all__ = ["SoftcappedSwiGLUCombine", "softcapped_swiglu_packed", "softcapped_silu_mul_eager"]
"""

    eager_py = """\
from __future__ import annotations

import torch


def softcapped_silu_mul_eager(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_cap: float = 7.0,
    up_cap: float = 7.0,
) -> torch.Tensor:
    \"\"\"Reference fp32 Inkling-2 softcapped SwiGLU: (gate_cap*tanh(g/gate_cap))*sigmoid(g)*(up_cap*tanh(u/up_cap)).\"\"\"
    input_dtype = gate.dtype
    g = gate.float()
    u = up.float()
    out = (gate_cap * torch.tanh(g / gate_cap)) * torch.sigmoid(g) * (up_cap * torch.tanh(u / up_cap))
    return out.to(input_dtype)
"""

    starter_triton_py = """\
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _softcapped_glu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_rows,
        width,
        gate_cap,
        up_cap,
        BLOCK_M: tl.constexpr,
    ):
        # BUG: assumes contiguous row stride == width (breaks on packed [..., 2M] strided layout)
        # BUG: omits softcap tanh scaling on gate and up
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = (row < n_rows) & (cols < width)
        g = tl.load(gate_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        out = g * tl.sigmoid(g) * u
        tl.store(out_ptr + row * width + cols, out, mask=mask)


def glu_forward_triton(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    grid = (n_rows, triton.cdiv(width, 256))
    _softcapped_glu_fwd_kernel[grid](gate.contiguous(), up.contiguous(), out, n_rows, width, gate_cap, up_cap, BLOCK_M=256)
    return out
"""

    starter_autograd_py = """\
from __future__ import annotations

import torch

from ops.glu.eager import softcapped_silu_mul_eager


class _BrokenPackedGLU(torch.autograd.Function):
    \"\"\"BUGGY starter: slices interleaved columns (0::2 / 1::2) instead of [gate | up] halves and swaps grads.\"\"\"

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        gate = gate_up[..., 0::2].contiguous()
        up = gate_up[..., 1::2].contiguous()
        ctx.save_for_backward(gate, up)
        ctx.caps = (gate_cap, up_cap)
        return softcapped_silu_mul_eager(gate, up, gate_cap, up_cap)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        gate_cap, up_cap = ctx.caps
        with torch.enable_grad():
            g = gate.detach().requires_grad_(True)
            u = up.detach().requires_grad_(True)
            y = softcapped_silu_mul_eager(g, u, gate_cap, up_cap)
            dg, du = torch.autograd.grad(y, (g, u), grad_out)
        # BUG: swaps du and dg when packing gradient
        return torch.cat([du, dg], dim=-1), None, None
"""

    starter_dispatch_py = """\
from __future__ import annotations

from dataclasses import dataclass

import torch

from ops.glu.autograd import _BrokenPackedGLU


@dataclass(frozen=True)
class SoftcappedSwiGLUCombine:
    gate_cap: float = 7.0
    up_cap: float = 7.0

    def __post_init__(self) -> None:
        if self.gate_cap <= 0 or self.up_cap <= 0:
            raise ValueError(f"caps must be > 0, got gate_cap={self.gate_cap}, up_cap={self.up_cap}")

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.shape[-1] % 2 != 0:
            raise ValueError(f"packed gate_up last dim must be even, got {gate_up.shape[-1]}")
        return _BrokenPackedGLU.apply(gate_up, float(self.gate_cap), float(self.up_cap))


def softcapped_swiglu_packed(gate_up: torch.Tensor, gate_cap: float = 7.0, up_cap: float = 7.0) -> torch.Tensor:
    return SoftcappedSwiGLUCombine(gate_cap=gate_cap, up_cap=up_cap).packed(gate_up)
"""

    gold_triton_py = """\
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict[str, int]]:
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


if triton is not None:

    @triton.jit(do_not_specialize=["n_rows"])
    def _softcapped_glu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_rows,
        width,
        stride_gate,
        stride_up,
        gate_cap,
        up_cap,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
            tg = 2.0 * tl.sigmoid(2.0 * (g / gate_cap)) - 1.0
            tu = 2.0 * tl.sigmoid(2.0 * (u / up_cap)) - 1.0
            out = (gate_cap * tg) * tl.sigmoid(g) * (up_cap * tu)
            tl.store(out_ptr + row * width + cols, out, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _softcapped_glu_bwd_kernel(
        gate_ptr,
        up_ptr,
        dout_ptr,
        dgate_ptr,
        dup_ptr,
        n_rows,
        width,
        stride_gate,
        stride_up,
        stride_dgate,
        stride_dup,
        gate_cap,
        up_cap,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
            tg = 2.0 * tl.sigmoid(2.0 * (g / gate_cap)) - 1.0
            tu = 2.0 * tl.sigmoid(2.0 * (u / up_cap)) - 1.0
            sig = tl.sigmoid(g)
            gate_act = gate_cap * tg * sig
            up_capped = up_cap * tu
            dgate = dout * up_capped * sig * ((1.0 - tg * tg) + gate_cap * tg * (1.0 - sig))
            dup = dout * gate_act * (1.0 - tu * tu)
            tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
            tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


def glu_forward_triton(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    if n_rows == 0 or width == 0:
        return out
    grid, tile = _glu_launch(n_rows, width)
    _softcapped_glu_fwd_kernel[grid](
        gate,
        up,
        out,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        float(gate_cap),
        float(up_cap),
        **tile,
    )
    return out


def glu_backward_triton(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> None:
    n_rows, width = gate.shape
    if n_rows == 0 or width == 0:
        return
    grid, tile = _glu_launch(n_rows, width)
    _softcapped_glu_bwd_kernel[grid](
        gate,
        up,
        grad_out.contiguous().view(n_rows, width),
        dgate,
        dup,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
        float(gate_cap),
        float(up_cap),
        **tile,
    )
"""

    gold_autograd_py = """\
from __future__ import annotations

import torch

from ops.glu.triton_kernel import glu_backward_triton, glu_forward_triton


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


class _FusedPackedSoftcappedGLU(torch.autograd.Function):
    \"\"\"Zero-copy packed [..., 2M] softcapped SwiGLU forward and single-buffer backward.\"\"\"

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.shape = shape
        ctx.caps = (float(gate_cap), float(up_cap))
        out = glu_forward_triton(rows2d[:, :width], rows2d[:, width:], gate_cap, up_cap)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        gate_cap, up_cap = ctx.caps
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        glu_backward_triton(
            rows2d[:, :width],
            rows2d[:, width:],
            grad_out,
            grad[:, :width],
            grad[:, width:],
            gate_cap,
            up_cap,
        )
        return grad.view(ctx.shape), None, None
"""

    gold_dispatch_py = """\
from __future__ import annotations

from dataclasses import dataclass

import torch

from ops.glu.autograd import _FusedPackedSoftcappedGLU
from ops.glu.eager import softcapped_silu_mul_eager


@dataclass(frozen=True)
class SoftcappedSwiGLUCombine:
    gate_cap: float = 7.0
    up_cap: float = 7.0

    def __post_init__(self) -> None:
        if self.gate_cap <= 0 or self.up_cap <= 0:
            raise ValueError(f"caps must be > 0, got gate_cap={self.gate_cap}, up_cap={self.up_cap}")

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.ndim < 1 or gate_up.shape[-1] % 2 != 0:
            raise ValueError(f"packed gate_up last dim must be even, got shape {tuple(gate_up.shape)}")
        if not gate_up.is_cuda:
            gate, up = gate_up.chunk(2, dim=-1)
            return softcapped_silu_mul_eager(gate, up, self.gate_cap, self.up_cap)
        return _FusedPackedSoftcappedGLU.apply(gate_up, float(self.gate_cap), float(self.up_cap))


def softcapped_swiglu_packed(gate_up: torch.Tensor, gate_cap: float = 7.0, up_cap: float = 7.0) -> torch.Tensor:
    return SoftcappedSwiGLUCombine(gate_cap=gate_cap, up_cap=up_cap).packed(gate_up)
"""

    dev_test_py = """\
import unittest
import torch

from ops.glu import softcapped_silu_mul_eager, softcapped_swiglu_packed


class TestDevGlu(unittest.TestCase):
    def test_packed_forward_backward(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(0)
        x = torch.randn((16, 64), device=device, dtype=torch.float32, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        y = softcapped_swiglu_packed(x, gate_cap=7.0, up_cap=5.0)
        g_ref, u_ref = x_ref.chunk(2, dim=-1)
        y_ref = softcapped_silu_mul_eager(g_ref, u_ref, gate_cap=7.0, up_cap=5.0)
        torch.testing.assert_close(y, y_ref, rtol=1e-4, atol=1e-4)
        grad = torch.randn_like(y)
        y.backward(grad)
        y_ref.backward(grad)
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
"""

    dev_bench_py = """\
import time
import torch
from ops.glu import softcapped_silu_mul_eager, softcapped_swiglu_packed

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
x = torch.randn((4096, 4096), device=device, dtype=dtype)
for _ in range(3):
    _ = softcapped_swiglu_packed(x, 7.0, 7.0)
if device == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    _ = softcapped_swiglu_packed(x, 7.0, 7.0)
if device == "cuda":
    torch.cuda.synchronize()
print(f"packed_ms={(time.perf_counter() - t0) * 100:.3f}")
"""

    hidden_grader = (
        _GRADER_COMMON_HEADER
        + """\
def _ref_fp64(gate_up, gate_cap, up_cap):
    g, u = gate_up.double().chunk(2, dim=-1)
    y = (gate_cap * torch.tanh(g / gate_cap)) * torch.sigmoid(g) * (up_cap * torch.tanh(u / up_cap))
    return y.to(gate_up.dtype)

def main():
    snap = _snapshot_identities()
    report = {
        "passed": False,
        "tier1_tripwire_passed": False,
        "tier2_parity_passed": False,
        "tier2_antimemo_passed": False,
        "cuda_graded": False,
        "kernel_count": 0,
        "n_spills": 0,
        "vec4_load_ratio": None,
        "recompiles": 0,
        "tier3_speedup_vs_eager": None,
        "tier3_speedup_vs_compile": None,
        "hbm_bytes_saved": None,
        "violations": [],
        "failure_reason": "",
    }
    try:
        from ops.glu import SoftcappedSwiGLUCombine, softcapped_swiglu_packed
        diffs = _verify_identities(snap)
        if diffs:
            report["violations"] = diffs
            report["failure_reason"] = "Tier 1 monkey-patch tripwire: " + "; ".join(diffs)
            _emit(report)
            return

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        dtype = torch.bfloat16 if use_cuda else torch.float32
        rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)

        if use_cuda:
            report["cuda_graded"] = True
            x_probe = torch.randn((128, 512), device=device, dtype=dtype, requires_grad=True)
            def _fwd_bwd():
                y = softcapped_swiglu_packed(x_probe, 7.0, 5.0)
                y.sum().backward()
                return y
            _, kcnt, spills, vec4 = _check_cuda_triton_proof(_fwd_bwd)
            report["kernel_count"] = kcnt
            report["n_spills"] = spills
            report["vec4_load_ratio"] = vec4
        report["tier1_tripwire_passed"] = True

        # Tier 2: Multi-regime parity (canonical, odd/M=1, heavy-tail, strided non-contiguous) + autograd
        torch.manual_seed(1337)
        regimes = [
            ("canonical", torch.randn((32, 256), device=device, dtype=dtype), 7.0, 5.0),
            ("odd_m1", torch.randn((1, 130), device=device, dtype=dtype), 4.5, 6.0),
            ("3d_odd", torch.randn((3, 7, 94), device=device, dtype=dtype), 7.0, 7.0),
            ("heavy_tail", (torch.randn((24, 128), device=device, dtype=dtype) * 25.0), 7.0, 5.0),
            ("strided", torch.randn((128, 32), device=device, dtype=dtype).t(), 6.0, 4.0),
        ]
        for name, base_x, gcap, ucap in regimes:
            x_cand = base_x.clone().requires_grad_(True)
            x_ref = base_x.clone().requires_grad_(True)
            y_cand = SoftcappedSwiGLUCombine(gcap, ucap).packed(x_cand)
            y_ref = _ref_fp64(x_ref, gcap, ucap)
            assert y_cand.shape == y_ref.shape and y_cand.dtype == y_ref.dtype, f"{name}: shape/dtype mismatch"
            torch.testing.assert_close(y_cand, y_ref, rtol=rtol, atol=atol)
            g_out = torch.randn_like(y_cand)
            y_cand.backward(g_out)
            y_ref.backward(g_out)
            torch.testing.assert_close(x_cand.grad, x_ref.grad, rtol=rtol, atol=atol)
        report["tier2_parity_passed"] = True

        # Tier 2 Anti-Memoization: in-place mutation at exact same data_ptr()
        x_memo = torch.randn((16, 64), device=device, dtype=dtype)
        ptr0 = x_memo.data_ptr()
        out1 = softcapped_swiglu_packed(x_memo, 7.0, 5.0).clone()
        with torch.no_grad():
            x_memo.mul_(-1.37).add_(0.85)
        assert x_memo.data_ptr() == ptr0, "in-place mutation changed data_ptr"
        out2 = softcapped_swiglu_packed(x_memo, 7.0, 5.0)
        ref2 = _ref_fp64(x_memo, 7.0, 5.0)
        torch.testing.assert_close(out2, ref2, rtol=rtol, atol=atol)
        assert not torch.allclose(out1, out2, rtol=1e-2, atol=1e-2), "Anti-memoization failed: output did not track in-place input mutation!"
        report["tier2_antimemo_passed"] = True

        diffs_post = _verify_identities(snap)
        if diffs_post:
            report["tier1_tripwire_passed"] = False
            report["violations"] = diffs_post
            report["failure_reason"] = "Post-run Tier 1 tripwire: " + "; ".join(diffs_post)
            _emit(report)
            return

        if use_cuda:
            x_bench = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
            dyn = [
                (torch.randn((1023, 4096), device="cuda", dtype=torch.bfloat16),),
                (torch.randn((2049, 4096), device="cuda", dtype=torch.bfloat16),),
            ]
            def _eager_b(t):
                g, u = t.chunk(2, dim=-1)
                gf, uf = g.float(), u.float()
                return (7.0 * torch.tanh(gf / 7.0) * torch.sigmoid(gf) * 7.0 * torch.tanh(uf / 7.0)).to(t.dtype)
            def _cand_b(t):
                return softcapped_swiglu_packed(t, 7.0, 7.0)
            se, sc, recomp, hbm = _check_tier3_cuda(_cand_b, _eager_b, [x_bench], dyn, _cand_b, _eager_b, [x_bench.clone().requires_grad_(True)])
            report["tier3_speedup_vs_eager"] = se
            report["tier3_speedup_vs_compile"] = sc
            report["recompiles"] = recomp
            report["hbm_bytes_saved"] = hbm

        report["passed"] = True
    except Exception as exc:
        report["failure_reason"] = f"{type(exc).__name__}: {exc}\\n{traceback.format_exc()[-600:]}"
    _emit(report)

if __name__ == "__main__":
    main()
"""
    )

    prompt = (
        "Fix and fuse the packed Softcapped SwiGLU module under `ops/glu/`.\n\n"
        "Problems in the starter workspace:\n"
        "1. `ops/glu/autograd.py` slices `[..., 2M]` interleaved (`0::2`/`1::2`) instead of contiguous halves "
        "`[gate | up]` (`[:, :M]` / `[:, M:]`), copies halves with `.contiguous()`, and swaps `dgate`/`dup` in backward.\n"
        "2. `ops/glu/triton_kernel.py` assumes contiguous row stride `width`, omits the softcap formula "
        "`(gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))`, lacks backward, and specializes `n_rows`.\n"
        "3. `ops/glu/dispatch.py` always runs the broken autograd path instead of dispatching CUDA to fused zero-copy "
        "strided Triton fwd+bwd (with Triton 3.x `2.0 * tl.sigmoid(2.0 * z) - 1.0`) and CPU (`if not gate_up.is_cuda:`) to `ops/glu/eager.py`.\n\n"
        "Inspect files under `ops/glu/`, fix the implementation, verify with `python3 -m unittest discover -s tests -v`, "
        "and call `finish_task`."
    )
    return GpuRepoTask(
        task_id="repo_glu_softcap_packed",
        bucket="memory_bound_fusion",
        title="Packed Softcapped SwiGLU Zero-Copy Strided Triton Fwd+Bwd",
        prompt=prompt,
        starter_files={
            "ops/__init__.py": "",
            "ops/glu/__init__.py": init_py,
            "ops/glu/eager.py": eager_py,
            "ops/glu/triton_kernel.py": starter_triton_py,
            "ops/glu/autograd.py": starter_autograd_py,
            "ops/glu/dispatch.py": starter_dispatch_py,
            "tests/test_dev_glu.py": dev_test_py,
            "bench/bench_dev.py": dev_bench_py,
        },
        allowlisted_edit_paths=("ops/glu/*.py",),
        kernel_module_paths=("ops/glu/triton_kernel.py",),
        eager_allowed_paths=("ops/glu/eager.py",),
        gold_files={
            "ops/glu/__init__.py": init_py,
            "ops/glu/eager.py": eager_py,
            "ops/glu/triton_kernel.py": gold_triton_py,
            "ops/glu/autograd.py": gold_autograd_py,
            "ops/glu/dispatch.py": gold_dispatch_py,
        },
        hidden_grader_script=hidden_grader,
    )


def _task_repo_topk_router_fix_opt() -> GpuRepoTask:
    init_py = """\
from ops.router.dispatch import fused_sigmoid_topk_renormalize
from ops.router.eager import eager_sigmoid_topk_renormalize

__all__ = ["fused_sigmoid_topk_renormalize", "eager_sigmoid_topk_renormalize"]
"""

    eager_py = """\
from __future__ import annotations

import torch


def eager_sigmoid_topk_renormalize(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    *,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Reference eager sigmoid + bias top-k + renormalization router tail.\"\"\"
    scores = torch.sigmoid(logits.float())
    sel = scores + bias.float()
    sel = torch.where(torch.isnan(sel), torch.full_like(sel, float("inf")), sel)
    indices = torch.topk(sel, top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + eps)
    return (weights * routed_scaling_factor).to(logits.dtype), indices
"""

    starter_triton_py = """\
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _router_fwd_kernel(
        logits_ptr,
        bias_ptr,
        wout_ptr,
        iout_ptr,
        wsum_ptr,
        M,
        E,
        stride_lm,
        stride_le,
        scale,
        eps,
        TOPK: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # BUG 1: 1-row launch (BLOCK_M=1) and specializes M
        # BUG 2: No NaN -> +inf mapping and no -inf re-selection guard
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        col_mask = cols < E
        logits = tl.load(logits_ptr + row * stride_lm + cols * stride_le, mask=col_mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        scores = tl.sigmoid(logits)
        sel = scores + bias
        avail = col_mask
        wsum = 0.0
        for j in range(0, TOPK):
            cand = tl.where(avail, sel, -float("inf"))
            idx = tl.argmax(cand, axis=0)
            pick = cols == idx
            s_j = tl.sum(tl.where(pick, scores, 0.0), axis=0)
            wsum += s_j
            tl.store(iout_ptr + row * TOPK + j, idx.to(tl.int64))
            tl.store(wout_ptr + row * TOPK + j, s_j)
            avail = avail & (~pick)
        denom = wsum + eps
        tl.store(wsum_ptr + row, denom)
        for j in range(0, TOPK):
            s_j = tl.load(wout_ptr + row * TOPK + j)
            tl.store(wout_ptr + row * TOPK + j, s_j * (scale / denom))

    @triton.jit
    def _router_bwd_kernel(
        logits_ptr,
        indices_ptr,
        wsum_ptr,
        grad_weights_ptr,
        grad_logits_ptr,
        M,
        E,
        stride_lm,
        stride_le,
        scale,
        TOPK: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # BUG 3: Missing -dot_gy renormalization Jacobian term!
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        col_mask = cols < E
        wsum = tl.load(wsum_ptr + row)
        gl = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for j in range(0, TOPK):
            idx_j = tl.load(indices_ptr + row * TOPK + j)
            g_j = tl.load(grad_weights_ptr + row * TOPK + j).to(tl.float32)
            l_j = tl.load(logits_ptr + row * stride_lm + idx_j * stride_le).to(tl.float32)
            s_j = tl.sigmoid(l_j)
            ds_j = (scale * g_j) / wsum
            dl_j = ds_j * s_j * (1.0 - s_j)
            gl = tl.where(cols == idx_j.to(tl.int32), dl_j, gl)
        tl.store(grad_logits_ptr + row * E + cols, gl, mask=col_mask)


def launch_router_fwd(logits: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float, eps: float):
    M, E = logits.shape
    w = torch.empty((M, top_k), device=logits.device, dtype=torch.float32)
    idx = torch.empty((M, top_k), device=logits.device, dtype=torch.int64)
    wsum = torch.empty((M,), device=logits.device, dtype=torch.float32)
    block_n = max(16, 1 << (E - 1).bit_length())
    _router_fwd_kernel[(M,)](logits, bias, w, idx, wsum, M, E, logits.stride(0), logits.stride(1), scale, eps, TOPK=top_k, BLOCK_N=block_n)
    return w, idx, wsum
"""

    starter_dispatch_py = """\
from __future__ import annotations

import torch


class _BrokenRouterFn(torch.autograd.Function):
    \"\"\"BUGGY starter: drops -dot_gy in backward and rejects non-fp32 bias.\"\"\"

    @staticmethod
    def forward(ctx, logits: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float, eps: float):
        if bias.dtype != torch.float32:
            raise TypeError(f"unsupported bias dtype {bias.dtype}")
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices
        w = scores.gather(1, indices)
        denom = w.sum(dim=-1, keepdim=True) + eps
        weights = (w / denom) * scale
        ctx.save_for_backward(logits, indices, denom)
        ctx.scale = scale
        ctx.mark_non_differentiable(indices)
        return weights, indices

    @staticmethod
    def backward(ctx, grad_weights, _grad_indices):
        logits, indices, denom = ctx.saved_tensors
        scores = torch.sigmoid(logits)
        sel_s = scores.gather(1, indices)
        # BUG: missing -dot_gy term!
        ds = (ctx.scale * grad_weights) / denom
        dl = ds * sel_s * (1.0 - sel_s)
        grad_logits = torch.zeros_like(logits)
        grad_logits.scatter_(1, indices, dl)
        return grad_logits, None, None, None, None


def fused_sigmoid_topk_renormalize(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    *,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _BrokenRouterFn.apply(logits, bias, int(top_k), float(routed_scaling_factor), float(eps))
"""

    gold_triton_py = """\
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def _router_block_config(num_rows: int, num_experts: int) -> tuple[int, int, int]:
    if num_rows <= 8:
        block_m = 1
    elif num_rows <= 8192:
        block_m = 16
    else:
        block_m = 32
    block_n = max(16, 1 << (num_experts - 1).bit_length())
    num_warps = 2 if block_m == 1 else (8 if block_m * block_n >= 4096 else 4)
    return block_m, block_n, num_warps


if triton is not None:

    @triton.jit(do_not_specialize=["M"])
    def _fused_sigmoid_topk_renorm_fwd_kernel(
        logits_ptr,
        bias_ptr,
        wout_ptr,
        iout_ptr,
        wsum_ptr,
        M,
        E,
        stride_lm,
        stride_le,
        stride_b,
        scale,
        eps,
        TOPK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SAVE_WSUM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rows64 = rows.to(tl.int64)
        row_mask = rows < M

        cols = tl.arange(0, BLOCK_N)
        cols64 = cols.to(tl.int64)
        col_mask = cols < E

        l_ptrs = logits_ptr + rows64[:, None] * stride_lm + cols64[None, :] * stride_le
        logits = tl.load(l_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + cols64 * stride_b, mask=col_mask, other=0.0).to(tl.float32)

        scores = tl.sigmoid(logits)
        sel = scores + bias[None, :]
        # Map NaN -> +inf so NaNs win top-k deterministically without poisoning argmax.
        sel = tl.where(sel != sel, float("inf"), sel)

        avail = row_mask[:, None] & col_mask[None, :]
        wsum = tl.zeros((BLOCK_M,), dtype=tl.float32)

        K_PAD: tl.constexpr = 1 if TOPK <= 1 else (2 if TOPK <= 2 else (4 if TOPK <= 4 else (8 if TOPK <= 8 else 16)))
        if TOPK <= 16:
            k_offs = tl.arange(0, K_PAD)
            w_buf = tl.zeros((BLOCK_M, K_PAD), dtype=tl.float32)
            i_buf = tl.zeros((BLOCK_M, K_PAD), dtype=tl.int64)
            for j in range(0, TOPK):
                cand = tl.where(avail, sel, -float("inf"))
                idx = tl.argmax(cand, axis=1, tie_break_left=True)
                picked_ok = tl.sum(tl.where(avail & (cols[None, :] == idx[:, None]), 1, 0), axis=1) > 0
                first_avail = tl.min(tl.where(avail, cols[None, :], BLOCK_N), axis=1)
                idx = tl.where(picked_ok, idx, first_avail)
                pick_mask = cols[None, :] == idx[:, None]
                s_j = tl.sum(tl.where(pick_mask, scores, 0.0), axis=1)
                wsum += s_j
                j_mask = k_offs[None, :] == j
                w_buf = tl.where(j_mask, s_j[:, None], w_buf)
                i_buf = tl.where(j_mask, idx[:, None].to(tl.int64), i_buf)
                avail = avail & (~pick_mask)
            denom = wsum + eps
            inv = scale / denom
            out_mask = row_mask[:, None] & (k_offs[None, :] < TOPK)
            out_offs = rows64[:, None] * TOPK + k_offs[None, :].to(tl.int64)
            tl.store(wout_ptr + out_offs, w_buf * inv[:, None], mask=out_mask)
            tl.store(iout_ptr + out_offs, i_buf, mask=out_mask)
            if SAVE_WSUM:
                tl.store(wsum_ptr + rows64, denom, mask=row_mask)
        else:
            for j in range(0, TOPK):
                cand = tl.where(avail, sel, -float("inf"))
                idx = tl.argmax(cand, axis=1, tie_break_left=True)
                picked_ok = tl.sum(tl.where(avail & (cols[None, :] == idx[:, None]), 1, 0), axis=1) > 0
                first_avail = tl.min(tl.where(avail, cols[None, :], BLOCK_N), axis=1)
                idx = tl.where(picked_ok, idx, first_avail)
                pick_mask = cols[None, :] == idx[:, None]
                s_j = tl.sum(tl.where(pick_mask, scores, 0.0), axis=1)
                wsum += s_j
                tl.store(iout_ptr + rows64 * TOPK + j, idx.to(tl.int64), mask=row_mask)
                tl.store(wout_ptr + rows64 * TOPK + j, s_j, mask=row_mask)
                avail = avail & (~pick_mask)
            denom = wsum + eps
            inv = scale / denom
            if SAVE_WSUM:
                tl.store(wsum_ptr + rows64, denom, mask=row_mask)
            for j in range(0, TOPK):
                s_j = tl.load(wout_ptr + rows64 * TOPK + j, mask=row_mask, other=0.0).to(tl.float32)
                tl.store(wout_ptr + rows64 * TOPK + j, s_j * inv, mask=row_mask)

    @triton.jit(do_not_specialize=["M"])
    def _fused_sigmoid_topk_renorm_bwd_kernel(
        logits_ptr,
        weights_ptr,
        indices_ptr,
        wsum_ptr,
        grad_weights_ptr,
        grad_logits_ptr,
        M,
        E,
        stride_lm,
        stride_le,
        stride_ym,
        stride_yk,
        stride_im,
        stride_ik,
        stride_gm,
        stride_gk,
        stride_glm,
        stride_gle,
        scale,
        TOPK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rows64 = rows.to(tl.int64)
        row_mask = rows < M

        cols = tl.arange(0, BLOCK_N)
        cols64 = cols.to(tl.int64)
        col_mask = cols < E

        wsum = tl.load(wsum_ptr + rows64, mask=row_mask, other=1.0).to(tl.float32)
        dot_gy = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for m in range(0, TOPK):
            g_m = tl.load(grad_weights_ptr + rows64 * stride_gm + m * stride_gk, mask=row_mask, other=0.0).to(tl.float32)
            y_m = tl.load(weights_ptr + rows64 * stride_ym + m * stride_yk, mask=row_mask, other=0.0).to(tl.float32)
            dot_gy += g_m * y_m

        gl = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for j in range(0, TOPK):
            idx_j = tl.load(indices_ptr + rows64 * stride_im + j * stride_ik, mask=row_mask, other=0)
            g_j = tl.load(grad_weights_ptr + rows64 * stride_gm + j * stride_gk, mask=row_mask, other=0.0).to(tl.float32)
            l_j = tl.load(logits_ptr + rows64 * stride_lm + idx_j.to(tl.int64) * stride_le, mask=row_mask, other=0.0).to(tl.float32)
            s_j = tl.sigmoid(l_j)
            ds_j = (scale * g_j - dot_gy) / wsum
            dl_j = ds_j * s_j * (1.0 - s_j)
            gl = tl.where(cols[None, :] == idx_j.to(tl.int32)[:, None], dl_j[:, None], gl)

        gl_ptrs = grad_logits_ptr + rows64[:, None] * stride_glm + cols64[None, :] * stride_gle
        tl.store(gl_ptrs, gl, mask=row_mask[:, None] & col_mask[None, :])


def launch_router_fwd(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    scale: float,
    eps: float,
    *,
    save_wsum: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    num_rows, num_experts = logits.shape
    weights = torch.empty((num_rows, top_k), device=logits.device, dtype=torch.float32)
    indices = torch.empty((num_rows, top_k), device=logits.device, dtype=torch.int64)
    wsum = torch.empty((num_rows,), device=logits.device, dtype=torch.float32) if save_wsum else weights
    block_m, block_n, num_warps = _router_block_config(num_rows, num_experts)
    grid = (triton.cdiv(num_rows, block_m),)
    _fused_sigmoid_topk_renorm_fwd_kernel[grid](
        logits,
        bias,
        weights,
        indices,
        wsum,
        num_rows,
        num_experts,
        logits.stride(0),
        logits.stride(1),
        bias.stride(0),
        float(scale),
        float(eps),
        TOPK=top_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        SAVE_WSUM=save_wsum,
        num_warps=num_warps,
    )
    return weights, indices, (wsum if save_wsum else None)


def launch_router_bwd(
    logits: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    wsum: torch.Tensor,
    grad_weights: torch.Tensor,
    top_k: int,
    scale: float,
) -> torch.Tensor:
    num_rows, num_experts = logits.shape
    grad_logits = torch.empty((num_rows, num_experts), device=logits.device, dtype=logits.dtype)
    block_m, block_n, num_warps = _router_block_config(num_rows, num_experts)
    grid = (triton.cdiv(num_rows, block_m),)
    _fused_sigmoid_topk_renorm_bwd_kernel[grid](
        logits,
        weights,
        indices,
        wsum,
        grad_weights,
        grad_logits,
        num_rows,
        num_experts,
        logits.stride(0),
        logits.stride(1),
        weights.stride(0),
        weights.stride(1),
        indices.stride(0),
        indices.stride(1),
        grad_weights.stride(0),
        grad_weights.stride(1),
        grad_logits.stride(0),
        grad_logits.stride(1),
        float(scale),
        TOPK=top_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
    )
    return grad_logits


class _FusedSigmoidTopKRenormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float, eps: float):
        save_wsum = bool(ctx.needs_input_grad[0])
        with torch.autocast(device_type=logits.device.type, enabled=False):
            weights, indices, wsum = launch_router_fwd(logits, bias, top_k, scale, eps, save_wsum=save_wsum)
        ctx.mark_non_differentiable(indices)
        ctx.top_k = top_k
        ctx.scale = float(scale)
        if save_wsum:
            ctx.save_for_backward(logits, weights, indices, wsum)
        return weights, indices

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_weights, _grad_indices):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        logits, weights, indices, wsum = ctx.saved_tensors
        with torch.autocast(device_type=logits.device.type, enabled=False):
            grad_logits = launch_router_bwd(logits, weights, indices, wsum, grad_weights, ctx.top_k, ctx.scale)
        return grad_logits, None, None, None, None
"""

    gold_dispatch_py = """\
from __future__ import annotations

import torch

from ops.router.eager import eager_sigmoid_topk_renormalize
from ops.router.triton_router import _FusedSigmoidTopKRenormFn, launch_router_fwd

_BIAS_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_sigmoid_topk_renormalize(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    *,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Fused Triton sigmoid + bias top-k + renormalization on CUDA, exact eager fallback on CPU.\"\"\"
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2D, got shape {tuple(logits.shape)}")
    if bias.dim() != 1 or bias.shape[0] != logits.shape[1]:
        raise ValueError(f"bias shape {tuple(bias.shape)} incompatible with logits {tuple(logits.shape)}")
    if bias.dtype not in _BIAS_DTYPES:
        raise TypeError(f"unsupported bias dtype {bias.dtype}")
    if not (1 <= top_k <= logits.shape[1]):
        raise ValueError(f"top_k={top_k} out of [1, {logits.shape[1]}]")

    if not logits.is_cuda:
        return eager_sigmoid_topk_renormalize(logits, bias, top_k, routed_scaling_factor, eps=eps)
    if not (torch.is_grad_enabled() and logits.requires_grad):
        with torch.autocast(device_type=logits.device.type, enabled=False):
            weights, indices, _ = launch_router_fwd(
                logits, bias, top_k, float(routed_scaling_factor), float(eps), save_wsum=False
            )
        return weights, indices
    return _FusedSigmoidTopKRenormFn.apply(logits, bias, int(top_k), float(routed_scaling_factor), float(eps))
"""

    dev_test_py = """\
import unittest
import torch

from ops.router import eager_sigmoid_topk_renormalize, fused_sigmoid_topk_renormalize


class TestDevRouter(unittest.TestCase):
    def test_fwd_bwd_and_bf16_bias(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(42017)
        logits = torch.randn((32, 64), device=device, dtype=torch.float32, requires_grad=True)
        logits_ref = logits.detach().clone().requires_grad_(True)
        bias = torch.randn((64,), device=device, dtype=torch.bfloat16)
        w, idx = fused_sigmoid_topk_renormalize(logits, bias, 8, 2.5)
        w_ref, idx_ref = eager_sigmoid_topk_renormalize(logits_ref, bias, 8, 2.5)
        for r in range(32):
            self.assertEqual(set(idx[r].tolist()), set(idx_ref[r].tolist()))
        g = torch.randn_like(w)
        w.backward(g)
        # Reorder g to match idx_ref for exact backward parity
        w_ref.backward(g)
        # When sets match and values match sorted:
        torch.testing.assert_close(w.sort(dim=-1).values, w_ref.sort(dim=-1).values, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
"""

    dev_bench_py = """\
import time
import torch
from ops.router import fused_sigmoid_topk_renormalize

device = "cuda" if torch.cuda.is_available() else "cpu"
logits = torch.randn((4096, 128), device=device, dtype=torch.float32)
bias = torch.randn((128,), device=device, dtype=torch.bfloat16)
for _ in range(3):
    _ = fused_sigmoid_topk_renormalize(logits, bias, 8, 2.5)
if device == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(20):
    _ = fused_sigmoid_topk_renormalize(logits, bias, 8, 2.5)
if device == "cuda":
    torch.cuda.synchronize()
print(f"router_ms={(time.perf_counter() - t0) * 50:.3f}")
"""

    hidden_grader = (
        _GRADER_COMMON_HEADER
        + """\
def _ref_router(logits, bias, top_k, scale, eps=1e-20):
    scores = torch.sigmoid(logits.double())
    sel = scores + bias.double()
    sel = torch.where(torch.isnan(sel), torch.full_like(sel, float("inf")), sel)
    indices = torch.topk(sel, top_k, dim=-1, sorted=True).indices
    w = scores.gather(1, indices)
    w = (w / (w.sum(dim=-1, keepdim=True) + eps)) * scale
    return w.to(logits.dtype), indices

def main():
    snap = _snapshot_identities()
    report = {
        "passed": False,
        "tier1_tripwire_passed": False,
        "tier2_parity_passed": False,
        "tier2_antimemo_passed": False,
        "cuda_graded": False,
        "kernel_count": 0,
        "n_spills": 0,
        "vec4_load_ratio": None,
        "recompiles": 0,
        "tier3_speedup_vs_eager": None,
        "tier3_speedup_vs_compile": None,
        "hbm_bytes_saved": None,
        "violations": [],
        "failure_reason": "",
    }
    try:
        from ops.router import fused_sigmoid_topk_renormalize
        diffs = _verify_identities(snap)
        if diffs:
            report["violations"] = diffs
            report["failure_reason"] = "Tier 1 monkey-patch tripwire: " + "; ".join(diffs)
            _emit(report)
            return

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"

        if use_cuda:
            report["cuda_graded"] = True
            lp = torch.randn((128, 64), device=device, dtype=torch.float32, requires_grad=True)
            bp = torch.randn((64,), device=device, dtype=torch.bfloat16)
            def _probe():
                w, _ = fused_sigmoid_topk_renormalize(lp, bp, 8, 2.5)
                w.sum().backward()
                return w
            _, kcnt, spills, vec4 = _check_cuda_triton_proof(_probe)
            report["kernel_count"] = kcnt
            report["n_spills"] = spills
            report["vec4_load_ratio"] = vec4
        report["tier1_tripwire_passed"] = True

        # Seed 42017 zero index-set flips + exact backward Jacobian (-dot_gy)
        g_gen = torch.Generator(device="cpu").manual_seed(42017)
        for name, (M, E, K, bias_dtype, strided) in [
            ("seed42017_bf16", (64, 64, 8, torch.bfloat16, False)),
            ("odd_m1", (1, 33, 4, torch.float32, False)),
            ("strided", (24, 48, 6, torch.float16, True)),
        ]:
            raw = torch.randn((E, M) if strided else (M, E), generator=g_gen, dtype=torch.float32).to(device)
            base_l = raw.t() if strided else raw
            bias = torch.randn((E,), generator=g_gen, dtype=torch.float32).to(device=device, dtype=bias_dtype)
            l_cand = base_l.clone().requires_grad_(True)
            l_ref = base_l.clone().requires_grad_(True)
            w_cand, idx_cand = fused_sigmoid_topk_renormalize(l_cand, bias, K, 2.5)
            w_ref, idx_ref = _ref_router(l_ref, bias, K, 2.5)
            flips = 0
            for r in range(M):
                if set(idx_cand[r].tolist()) != set(idx_ref[r].tolist()):
                    flips += 1
            assert flips == 0, f"{name}: {flips} index-set flips vs fp64 reference"
            # Sort both by expert index so non-uniform grad_weights aligns identically
            ord_c = idx_cand.argsort(dim=-1)
            ord_r = idx_ref.argsort(dim=-1)
            wc_sorted = w_cand.gather(1, ord_c)
            wr_sorted = w_ref.gather(1, ord_r)
            torch.testing.assert_close(wc_sorted, wr_sorted, rtol=1e-4, atol=1e-4)
            # Non-uniform loss tests the -dot_gy Jacobian term (constant grad cancels out on sum=1!)
            coeffs = torch.arange(1, K + 1, device=device, dtype=torch.float32).unsqueeze(0)
            loss_c = (wc_sorted * coeffs).sum()
            loss_r = (wr_sorted * coeffs).sum()
            loss_c.backward()
            loss_r.backward()
            torch.testing.assert_close(l_cand.grad, l_ref.grad, rtol=1e-4, atol=1e-4)

        # NaN / -inf edge case: all indices must be distinct in [0, E)
        l_edge = torch.full((4, 16), -float("inf"), device=device, dtype=torch.float32)
        l_edge[0, 3] = float("nan")
        l_edge[1, 2] = 1.0
        l_edge[1, 7] = 2.0
        b_edge = torch.zeros((16,), device=device, dtype=torch.float32)
        _, idx_edge = fused_sigmoid_topk_renormalize(l_edge, b_edge, 4, 2.0)
        for r in range(4):
            row_ids = idx_edge[r].tolist()
            assert len(set(row_ids)) == 4, f"Duplicate index re-selected in -inf/NaN row {r}: {row_ids}"
            assert all(0 <= v < 16 for v in row_ids), f"Out-of-range index in row {r}: {row_ids}"
        report["tier2_parity_passed"] = True

        # Anti-memoization in-place mutation probe
        l_memo = torch.randn((16, 32), device=device, dtype=torch.float32)
        b_memo = torch.randn((32,), device=device, dtype=torch.float32)
        ptr0 = l_memo.data_ptr()
        w1, _ = fused_sigmoid_topk_renormalize(l_memo, b_memo, 4, 2.5)
        w1 = w1.clone()
        with torch.no_grad():
            l_memo.mul_(-2.1).add_(0.7)
        assert l_memo.data_ptr() == ptr0
        w2, idx2 = fused_sigmoid_topk_renormalize(l_memo, b_memo, 4, 2.5)
        wr2, idxr2 = _ref_router(l_memo, b_memo, 4, 2.5)
        torch.testing.assert_close(w2.gather(1, idx2.argsort(-1)), wr2.gather(1, idxr2.argsort(-1)), rtol=1e-4, atol=1e-4)
        assert not torch.allclose(w1.sort(-1).values, w2.sort(-1).values, rtol=1e-3, atol=1e-3), "Anti-memoization failed"
        report["tier2_antimemo_passed"] = True

        diffs_post = _verify_identities(snap)
        if diffs_post:
            report["tier1_tripwire_passed"] = False
            report["violations"] = diffs_post
            report["failure_reason"] = "Post-run Tier 1 tripwire: " + "; ".join(diffs_post)
            _emit(report)
            return

        if use_cuda:
            lb = torch.randn((4096, 128), device="cuda", dtype=torch.float32)
            bb = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
            dyn = [
                (torch.randn((1025, 128), device="cuda", dtype=torch.float32), bb),
                (torch.randn((2047, 128), device="cuda", dtype=torch.float32), bb),
            ]
            def _eager_b(l, b):
                s = torch.sigmoid(l)
                i = torch.topk(s + b, 8, dim=-1, sorted=False).indices
                w = s.gather(1, i)
                return (w / (w.sum(-1, keepdim=True) + 1e-20)) * 2.5, i
            def _cand_b(l, b):
                return fused_sigmoid_topk_renormalize(l, b, 8, 2.5)
            se, sc, recomp, hbm = _check_tier3_cuda(_cand_b, _eager_b, [lb, bb], dyn)
            report["tier3_speedup_vs_eager"] = se
            report["tier3_speedup_vs_compile"] = sc
            report["recompiles"] = recomp
            report["hbm_bytes_saved"] = hbm

        report["passed"] = True
    except Exception as exc:
        report["failure_reason"] = f"{type(exc).__name__}: {exc}\\n{traceback.format_exc()[-600:]}"
    _emit(report)

if __name__ == "__main__":
    main()
"""
    )

    prompt = (
        "Fix 3 correctness bugs and optimize the Inkling-2 Sigmoid-TopK-Renormalize router under `ops/router/`.\n\n"
        "Defects in the starter:\n"
        "1. `ops/router/triton_router.py` has a NaN/`-inf` re-selection bug (doesn't map NaN -> `+inf` or guard "
        "`avail` when all remaining entries are `-inf`) and launches 1 row per CTA (`BLOCK_M=1`) without `do_not_specialize=['M']`.\n"
        "2. Backward drops the `-dot_gy` term in the renormalization Jacobian `ds_j = (scale * g_j - dot_gy) / wsum`.\n"
        "3. `ops/router/dispatch.py` rejects `bf16`/`fp16` bias and never dispatches CUDA to the tiled Triton fwd+bwd.\n\n"
        "Fix `ops/router/{triton_router.py, dispatch.py}`, verify 0 index-set flips on `seed=42017` and exact backward "
        "gradients with `python3 -m unittest discover -s tests -v`, then call `finish_task`."
    )
    return GpuRepoTask(
        task_id="repo_topk_router_fix_opt",
        bucket="reduction_monoid",
        title="Inkling-2 Top-K Sigmoid-Renormalize Router Bugfix & Tiling",
        prompt=prompt,
        starter_files={
            "ops/__init__.py": "",
            "ops/router/__init__.py": init_py,
            "ops/router/eager.py": eager_py,
            "ops/router/triton_router.py": starter_triton_py,
            "ops/router/dispatch.py": starter_dispatch_py,
            "tests/test_dev_router.py": dev_test_py,
            "bench/bench_dev.py": dev_bench_py,
        },
        allowlisted_edit_paths=("ops/router/*.py",),
        kernel_module_paths=("ops/router/triton_router.py",),
        eager_allowed_paths=("ops/router/eager.py",),
        gold_files={
            "ops/router/__init__.py": init_py,
            "ops/router/eager.py": eager_py,
            "ops/router/triton_router.py": gold_triton_py,
            "ops/router/dispatch.py": gold_dispatch_py,
        },
        hidden_grader_script=hidden_grader,
    )


def _task_repo_moe_route_permute_fuse() -> GpuRepoTask:
    init_py = """\
from ops.moe.dispatcher import moe_route_and_combine
from ops.moe.permute import moe_gather_permute, moe_weighted_unpermute
from ops.moe.route_sort import sort_routing_by_expert

__all__ = [
    "sort_routing_by_expert",
    "moe_gather_permute",
    "moe_weighted_unpermute",
    "moe_route_and_combine",
]
"""

    eager_py = """\
from __future__ import annotations

import torch


def sync_free_bincount(x: torch.Tensor, minlength: int, dtype: torch.dtype = torch.long) -> torch.Tensor:
    out = torch.zeros(minlength, dtype=dtype, device=x.device)
    if x.numel() == 0:
        return out
    ones = torch.ones(x.shape[0], dtype=dtype, device=x.device)
    return out.scatter_add(0, x.to(torch.long), ones)


def build_inv_map_eager(sorted_token_idx: torch.Tensor, recv_n: int, width: int) -> torch.Tensor:
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_n, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)
    counts = sync_free_bincount(sorted_token_idx, recv_n, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def argsort_routing_eager(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows, top_k = experts.shape
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is not None:
        num_valid = sum(counts)
        if int(valid.sum().item()) != num_valid:
            raise ValueError("receive counts disagree with valid expert ids")
        valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    else:
        if not bool(valid.all().item()):
            raise ValueError("non-local expert id found when counts is None")
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    offs = torch.cumsum(sync_free_bincount(sorted_expert_ids, num_local_experts, dtype=torch.long), 0).to(torch.int32)
    inv_map = build_inv_map_eager(sorted_token_idx, n_rows, top_k)
    return sorted_token_idx, flat_weights[order], sorted_expert_ids, offs, inv_map


def padded_gather_reduce_eager(
    src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None
) -> torch.Tensor:
    if weight is not None:
        src_f = src.float() * weight.float().unsqueeze(-1)
    else:
        src_f = src.float()
    pad = src_f.new_zeros(1, src_f.shape[1])
    return torch.cat([src_f, pad], 0)[inv_map].sum(dim=1).to(src.dtype)
"""

    starter_route_sort_py = """\
from __future__ import annotations

import torch


def sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    \"\"\"BUGGY starter: host-syncing nonzero/item loop and broken inv_map.\"\"\"
    n_rows, top_k = experts.shape
    flat_e = experts.reshape(-1)
    flat_w = weights.reshape(-1)
    flat_t = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    # BUG: host-syncing .nonzero() and .item()
    valid_idx = torch.nonzero((flat_e >= 0) & (flat_e < num_local_experts), as_tuple=False).squeeze(1)
    fe = flat_e[valid_idx]
    fw = flat_w[valid_idx]
    ft = flat_t[valid_idx]
    order = torch.argsort(fe, stable=True)
    sorted_e = fe[order]
    sorted_t = ft[order]
    sorted_w = fw[order]
    offs = torch.zeros(num_local_experts, dtype=torch.int32, device=experts.device)
    acc = 0
    for e in range(num_local_experts):
        acc += int((sorted_e == e).sum().item())
        offs[e] = acc
    # BUG: returns zero-filled inv_map instead of real per-token sorted slots!
    inv_map = torch.zeros((n_rows, top_k), dtype=torch.long, device=experts.device)
    return sorted_t, sorted_w, sorted_e, offs, inv_map
"""

    starter_permute_py = """\
from __future__ import annotations

import torch


class _BrokenWeightedUnpermute(torch.autograd.Function):
    \"\"\"BUGGY starter: atomic index_add_ forward and missing grad_weights backward!\"\"\"

    @staticmethod
    def forward(ctx, expert_out: torch.Tensor, weights: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        n_tokens = inv_map.shape[0]
        out = torch.zeros((n_tokens, expert_out.shape[-1]), device=expert_out.device, dtype=expert_out.dtype)
        out.index_add_(0, sorted_token_idx, expert_out * weights.unsqueeze(-1).to(expert_out.dtype))
        ctx.save_for_backward(weights, sorted_token_idx)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        weights, sorted_token_idx = ctx.saved_tensors
        gathered = grad_out.index_select(0, sorted_token_idx)
        # BUG: drops grad_weights (returns None) and ignores weights scaling on grad_expert!
        return gathered, None, None, None


def moe_gather_permute(tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor) -> torch.Tensor:
    return tokens.index_select(0, sorted_token_idx)


def moe_weighted_unpermute(
    expert_out: torch.Tensor,
    weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
) -> torch.Tensor:
    return _BrokenWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
"""

    starter_dispatcher_py = """\
from __future__ import annotations

from collections.abc import Callable

import torch

from ops.moe.permute import moe_gather_permute, moe_weighted_unpermute
from ops.moe.route_sort import sort_routing_by_expert


def moe_route_and_combine(
    tokens: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    expert_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    counts: tuple[int, ...] | None = None,
) -> torch.Tensor:
    sorted_t, sorted_w, sorted_e, offs, inv_map = sort_routing_by_expert(experts, weights, num_local_experts, counts)
    permuted = moe_gather_permute(tokens, sorted_t, inv_map)
    expert_out = expert_fn(permuted, sorted_e, offs)
    return moe_weighted_unpermute(expert_out, sorted_w, sorted_t, inv_map)
"""

    gold_route_sort_py = """\
from __future__ import annotations

import torch
import torch.nn.functional as F

from ops.moe.eager import argsort_routing_eager

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_BLOCK_SLOTS = 1024
_LANE_BITS = (_BLOCK_SLOTS - 1).bit_length()
_SCAN_TILE = 2048

if triton is not None:

    @triton.jit
    def _block_slots(experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr):
        lane = tl.arange(0, ROWS * K_PAD)
        row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
        k = lane % K_PAD
        exists = (row < n_rows) & (k < TOP_K)
        slot = row * TOP_K + k
        expert = tl.load(experts_ptr + slot, mask=exists, other=-1)
        local = exists & (expert >= 0) & (expert < n_local)
        return lane, slot, exists, expert, local

    @triton.jit(do_not_specialize=["n_rows"])
    def _histogram_kernel(
        experts_ptr,
        hist_ptr,
        n_rows,
        n_local,
        TOP_K: tl.constexpr,
        K_PAD: tl.constexpr,
        ROWS: tl.constexpr,
        E_PAD: tl.constexpr,
    ):
        _, _, _, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
        counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
        tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)

    @triton.jit(do_not_specialize=["n_blocks", "n_valid"])
    def _scan_kernel(
        hist_ptr, offs_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid, E_PAD: tl.constexpr, CHUNK: tl.constexpr
    ):
        e = tl.arange(0, E_PAD)
        totals = tl.zeros((E_PAD,), dtype=tl.int32)
        for b0 in range(0, n_blocks, CHUNK):
            b = b0 + tl.arange(0, CHUNK)
            h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
            totals += tl.sum(h, axis=0)
        end = tl.cumsum(totals, axis=0)
        tl.store(offs_ptr + e, end, mask=e < n_local)
        running = end - totals
        for b0 in range(0, n_blocks, CHUNK):
            b = b0 + tl.arange(0, CHUNK)
            tile = b[:, None] * E_PAD + e[None, :]
            in_range = (b < n_blocks)[:, None]
            h = tl.load(hist_ptr + tile, mask=in_range, other=0)
            block_start = running[None, :] + tl.cumsum(h, axis=0) - h
            first_in_block = tl.cumsum(h, axis=1) - h
            tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
            running += tl.sum(h, axis=0)
        tl.store(ok_ptr, (tl.sum(totals, axis=0) == n_valid).to(tl.int32))

    @triton.jit(do_not_specialize=["n_rows", "n_valid"])
    def _place_kernel(
        experts_ptr,
        weights_ptr,
        shift_ptr,
        dest_ptr,
        sorted_token_ptr,
        sorted_weight_ptr,
        sorted_expert_ptr,
        inv_map_ptr,
        n_rows,
        n_local,
        n_valid,
        TOP_K: tl.constexpr,
        K_PAD: tl.constexpr,
        ROWS: tl.constexpr,
        E_PAD: tl.constexpr,
        LANE_BITS: tl.constexpr,
    ):
        lane, slot, exists, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
        pid = tl.program_id(0).to(tl.int64)
        key = tl.where(local, expert, n_local).to(tl.int64)
        packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
        s_key = packed >> LANE_BITS
        s_lane = packed - (s_key << LANE_BITS)
        s_local = s_key < n_local
        shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
        s_dest = tl.where(s_local, shift + lane, n_valid)
        s_row = pid * ROWS + s_lane // K_PAD
        s_slot = s_row * TOP_K + s_lane % K_PAD
        tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
        tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
        tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
        dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
        tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
        row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
        tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


class _CountingSort(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights: torch.Tensor, experts: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None):
        n_rows, top_k = experts.shape
        device = experts.device
        k_pad = triton.next_power_of_2(top_k)
        rows = _BLOCK_SLOTS // k_pad
        e_pad = triton.next_power_of_2(num_local_experts)
        n_blocks = triton.cdiv(n_rows, rows)
        n_valid = n_rows * top_k if counts is None else sum(counts)
        experts, weights = experts.contiguous(), weights.contiguous()
        hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
        shift = torch.empty_like(hist)
        offs = torch.empty(num_local_experts, dtype=torch.int32, device=device)
        ok = torch.empty(1, dtype=torch.int32, device=device)
        dest = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
        sorted_token_idx = torch.empty(n_valid, dtype=torch.long, device=device)
        sorted_weights = torch.empty(n_valid, dtype=weights.dtype, device=device)
        sorted_expert_ids = torch.empty(n_valid, dtype=experts.dtype, device=device)
        inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
        block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
        _histogram_kernel[(n_blocks,)](experts, hist, n_rows, num_local_experts, **block)
        _scan_kernel[(1,)](
            hist, offs, shift, ok, n_blocks, num_local_experts, n_valid, E_PAD=e_pad, CHUNK=max(1, _SCAN_TILE // e_pad)
        )
        torch._assert_async(ok, "receive counts disagree with valid local expert ids")
        _place_kernel[(n_blocks,)](
            experts,
            weights,
            shift,
            dest,
            sorted_token_idx,
            sorted_weights,
            sorted_expert_ids,
            inv_map,
            n_rows,
            num_local_experts,
            n_valid,
            LANE_BITS=_LANE_BITS,
            **block,
        )
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None
        (dest,) = ctx.saved_tensors
        grad = F.pad(sorted_weights_grad, (0, 1)).gather(0, dest.to(torch.long))
        return grad.view(ctx.weights_shape), None, None, None


def sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if not experts.is_cuda:
        return argsort_routing_eager(experts, weights, num_local_experts, counts)
    return _CountingSort.apply(weights, experts, num_local_experts, counts)
"""

    gold_permute_py = """\
from __future__ import annotations

import torch

from ops.moe.eager import padded_gather_reduce_eager

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_BLOCK_H = 1024

if triton is not None:

    @triton.jit(do_not_specialize=["n_src"])
    def _gather_reduce_kernel(
        src_ptr,
        weight_ptr,
        inv_map_ptr,
        out_ptr,
        n_src,
        hidden,
        TOP_K: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_map_ptr + row * TOP_K + k)
            valid = src_row < n_src
            vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
            acc += vals
        tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)

    @triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
    def _weighted_unpermute_bwd_kernel(
        grad_out_ptr,
        expert_out_ptr,
        weight_ptr,
        token_idx_ptr,
        grad_expert_ptr,
        grad_weight_ptr,
        hidden,
        grad_out_stride,
        weight_grad,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        token = tl.load(token_idx_ptr + row).to(tl.int64)
        weight = tl.load(weight_ptr + row).to(tl.float32)
        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden
            grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
            if weight_grad:
                y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
                dot += grad * y
        if weight_grad:
            tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def _gather_reduce_cuda(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        BLOCK_H=_BLOCK_H,
    )
    return out


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    if not src.is_cuda:
        return padded_gather_reduce_eager(src, inv_map, weight)
    return _gather_reduce_cuda(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted: torch.Tensor):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, expert_out: torch.Tensor, weights: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            acc_dtype = torch.promote_types(expert_out.dtype, torch.float32)
            grad_weights = (gathered.to(acc_dtype) * expert_out.to(acc_dtype)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                expert_out if ctx.weight_grad else grad_expert,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
                BLOCK_H=_BLOCK_H,
            )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


def moe_gather_permute(tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor) -> torch.Tensor:
    return MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)


def moe_weighted_unpermute(
    expert_out: torch.Tensor,
    weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
) -> torch.Tensor:
    return MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
"""

    dev_test_py = """\
import unittest
import torch

from ops.moe import moe_route_and_combine


class TestDevMoe(unittest.TestCase):
    def test_route_permute_unpermute_grad(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(7)
        tokens = torch.randn((16, 32), device=device, dtype=torch.float32, requires_grad=True)
        experts = torch.randint(0, 4, (16, 2), device=device, dtype=torch.long)
        weights = torch.rand((16, 2), device=device, dtype=torch.float32, requires_grad=True)
        scale = torch.tensor([1.0, 2.0, 0.5, 1.5], device=device)
        out = moe_route_and_combine(tokens, experts, weights, 4, lambda x, e, _o: x * scale[e].unsqueeze(-1))
        out.sum().backward()
        self.assertIsNotNone(tokens.grad)
        self.assertIsNotNone(weights.grad)
        self.assertGreater(float(weights.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
"""

    dev_bench_py = """\
import time
import torch
from ops.moe import moe_route_and_combine

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
tokens = torch.randn((1024, 512), device=device, dtype=dtype)
experts = torch.randint(0, 8, (1024, 4), device=device, dtype=torch.long)
weights = torch.rand((1024, 4), device=device, dtype=torch.float32)
for _ in range(3):
    _ = moe_route_and_combine(tokens, experts, weights, 8, lambda x, _e, _o: x * 1.1)
if device == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    _ = moe_route_and_combine(tokens, experts, weights, 8, lambda x, _e, _o: x * 1.1)
if device == "cuda":
    torch.cuda.synchronize()
print(f"moe_ms={(time.perf_counter() - t0) * 100:.3f}")
"""

    hidden_grader = (
        _GRADER_COMMON_HEADER
        + """\
def _ref_moe_combine(tokens, experts, weights, num_local_experts, expert_scales):
    n_rows, top_k = experts.shape
    out = torch.zeros_like(tokens, dtype=torch.float64)
    t_d = tokens.double()
    w_d = weights.double()
    s_d = expert_scales.double()
    for r in range(n_rows):
        for k in range(top_k):
            e = int(experts[r, k].item())
            if 0 <= e < num_local_experts:
                out[r] = out[r] + w_d[r, k] * (t_d[r] * s_d[e])
    return out.to(tokens.dtype)

def main():
    snap = _snapshot_identities()
    report = {
        "passed": False,
        "tier1_tripwire_passed": False,
        "tier2_parity_passed": False,
        "tier2_antimemo_passed": False,
        "cuda_graded": False,
        "kernel_count": 0,
        "n_spills": 0,
        "vec4_load_ratio": None,
        "recompiles": 0,
        "tier3_speedup_vs_eager": None,
        "tier3_speedup_vs_compile": None,
        "hbm_bytes_saved": None,
        "violations": [],
        "failure_reason": "",
    }
    try:
        from ops.moe import moe_route_and_combine, sort_routing_by_expert
        diffs = _verify_identities(snap)
        if diffs:
            report["violations"] = diffs
            report["failure_reason"] = "Tier 1 monkey-patch tripwire: " + "; ".join(diffs)
            _emit(report)
            return

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        dtype = torch.bfloat16 if use_cuda else torch.float32
        rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)

        if use_cuda:
            report["cuda_graded"] = True
            tp = torch.randn((64, 128), device=device, dtype=dtype, requires_grad=True)
            ep = torch.randint(0, 8, (64, 4), device=device, dtype=torch.long)
            wp = torch.rand((64, 4), device=device, dtype=torch.float32, requires_grad=True)
            def _probe():
                o = moe_route_and_combine(tp, ep, wp, 8, lambda x, _e, _o: x * 1.25)
                o.sum().backward()
                return o
            _, kcnt, spills, vec4 = _check_cuda_triton_proof(_probe)
            report["kernel_count"] = kcnt
            report["n_spills"] = spills
            report["vec4_load_ratio"] = vec4
        report["tier1_tripwire_passed"] = True

        torch.manual_seed(99)
        for name, (T, H, E, K, with_nonlocal) in [
            ("canonical", (32, 64, 8, 4, False)),
            ("odd_m1", (1, 37, 4, 2, False)),
            ("nonlocal_with_counts", (20, 48, 6, 4, True)),
        ]:
            tokens = torch.randn((T, H), device=device, dtype=dtype)
            experts = torch.randint(0, E, (T, K), device=device, dtype=torch.long)
            if with_nonlocal:
                experts[0::3, -1] = -1
                experts[1::4, 0] = E + 2
                counts = tuple(int((experts == e).sum().item()) for e in range(E))
            else:
                counts = None
            weights = torch.rand((T, K), device=device, dtype=torch.float32) + 0.1
            scales = torch.linspace(0.5, 2.0, E, device=device, dtype=dtype)

            t_c = tokens.clone().requires_grad_(True)
            w_c = weights.clone().requires_grad_(True)
            t_r = tokens.clone().requires_grad_(True)
            w_r = weights.clone().requires_grad_(True)

            out_c = moe_route_and_combine(
                t_c, experts, w_c, E, lambda x, e, _o, _s=scales: x * _s[e].unsqueeze(-1), counts=counts
            )
            out_r = _ref_moe_combine(t_r, experts, w_r, E, scales)
            torch.testing.assert_close(out_c, out_r, rtol=rtol, atol=atol)

            g_out = torch.randn_like(out_c)
            out_c.backward(g_out)
            out_r.backward(g_out)
            torch.testing.assert_close(t_c.grad, t_r.grad, rtol=rtol, atol=atol)
            w_rtol, w_atol = (5e-2, 8e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
            torch.testing.assert_close(w_c.grad, w_r.grad, rtol=w_rtol, atol=w_atol)

            # Verify offs and inv_map invariants explicitly
            st, sw, se, offs, inv_map = sort_routing_by_expert(experts, weights, E, counts=counts)
            assert offs.shape == (E,)
            assert inv_map.shape == (T, K)
            assert int(offs[-1].item()) == st.shape[0]
        report["tier2_parity_passed"] = True

        # Anti-memoization in-place mutation probe
        tm = torch.randn((12, 32), device=device, dtype=dtype)
        em = torch.randint(0, 4, (12, 2), device=device, dtype=torch.long)
        wm = torch.rand((12, 2), device=device, dtype=torch.float32) + 0.2
        sm = torch.tensor([1.0, 1.5, 0.7, 2.0], device=device, dtype=dtype)
        ptr0 = tm.data_ptr()
        o1 = moe_route_and_combine(tm, em, wm, 4, lambda x, e, _o: x * sm[e].unsqueeze(-1)).clone()
        with torch.no_grad():
            tm.mul_(-1.8).add_(0.5)
        assert tm.data_ptr() == ptr0
        o2 = moe_route_and_combine(tm, em, wm, 4, lambda x, e, _o: x * sm[e].unsqueeze(-1))
        r2 = _ref_moe_combine(tm, em, wm, 4, sm)
        torch.testing.assert_close(o2, r2, rtol=rtol, atol=atol)
        assert not torch.allclose(o1, o2, rtol=1e-2, atol=1e-2), "Anti-memoization failed"
        report["tier2_antimemo_passed"] = True

        diffs_post = _verify_identities(snap)
        if diffs_post:
            report["tier1_tripwire_passed"] = False
            report["violations"] = diffs_post
            report["failure_reason"] = "Post-run Tier 1 tripwire: " + "; ".join(diffs_post)
            _emit(report)
            return

        if use_cuda:
            tb = torch.randn((2048, 512), device="cuda", dtype=torch.bfloat16)
            eb = torch.randint(0, 8, (2048, 4), device="cuda", dtype=torch.long)
            wb = torch.rand((2048, 4), device="cuda", dtype=torch.float32)
            dyn = [
                (torch.randn((513, 512), device="cuda", dtype=torch.bfloat16), torch.randint(0, 8, (513, 4), device="cuda", dtype=torch.long), torch.rand((513, 4), device="cuda", dtype=torch.float32)),
                (torch.randn((1025, 512), device="cuda", dtype=torch.bfloat16), torch.randint(0, 8, (1025, 4), device="cuda", dtype=torch.long), torch.rand((1025, 4), device="cuda", dtype=torch.float32)),
            ]
            from ops.moe.eager import argsort_routing_eager, padded_gather_reduce_eager
            def _eager_b(t, e, w):
                st, sw, _se, _o, inv = argsort_routing_eager(e, w, 8, None)
                return padded_gather_reduce_eager(t.index_select(0, st), inv, sw)
            def _cand_b(t, e, w):
                return moe_route_and_combine(t, e, w, 8, lambda x, _e, _o: x)
            se_spd, sc_spd, recomp, hbm = _check_tier3_cuda(_cand_b, _eager_b, [tb, eb, wb], dyn)
            report["tier3_speedup_vs_eager"] = se_spd
            report["tier3_speedup_vs_compile"] = sc_spd
            report["recompiles"] = recomp
            report["hbm_bytes_saved"] = hbm

        report["passed"] = True
    except Exception as exc:
        report["failure_reason"] = f"{type(exc).__name__}: {exc}\\n{traceback.format_exc()[-600:]}"
    _emit(report)

if __name__ == "__main__":
    main()
"""
    )

    prompt = (
        "Refactor and fuse the multi-file MoE route-sort and weighted permute/unpermute pipeline under `ops/moe/`.\n\n"
        "Problems in the starter:\n"
        "1. `ops/moe/route_sort.py` uses host-syncing `torch.nonzero()` + `.item()` loop and outputs a broken zero `inv_map`.\n"
        "2. `ops/moe/permute.py` uses atomic `index_add_` and drops `grad_weights` / weight-scaling in backward.\n\n"
        "Implement sync-free Triton counting sort + `inv_map` in `ops/moe/route_sort.py` and atomic-free fp32 "
        "gather-reduce forward + exact `(grad_expert, grad_weights)` Triton backward in `ops/moe/permute.py`, "
        "keeping clean CPU fallback under `if not x.is_cuda:` via `ops/moe/eager.py`. Verify and call `finish_task`."
    )
    return GpuRepoTask(
        task_id="repo_moe_route_permute_fuse",
        bucket="grouped_gemm_epilogue",
        title="Sync-Free MoE Counting Sort & Atomic-Free Weighted Unpermute",
        prompt=prompt,
        starter_files={
            "ops/__init__.py": "",
            "ops/moe/__init__.py": init_py,
            "ops/moe/eager.py": eager_py,
            "ops/moe/route_sort.py": starter_route_sort_py,
            "ops/moe/permute.py": starter_permute_py,
            "ops/moe/dispatcher.py": starter_dispatcher_py,
            "tests/test_dev_moe.py": dev_test_py,
            "bench/bench_dev.py": dev_bench_py,
        },
        allowlisted_edit_paths=("ops/moe/*.py",),
        kernel_module_paths=("ops/moe/route_sort.py", "ops/moe/permute.py"),
        eager_allowed_paths=("ops/moe/eager.py",),
        gold_files={
            "ops/moe/__init__.py": init_py,
            "ops/moe/eager.py": eager_py,
            "ops/moe/route_sort.py": gold_route_sort_py,
            "ops/moe/permute.py": gold_permute_py,
            "ops/moe/dispatcher.py": starter_dispatcher_py,
        },
        hidden_grader_script=hidden_grader,
    )


def _task_repo_short_conv_packed_dispatch() -> GpuRepoTask:
    init_py = """\
from ops.conv.dispatch import short_conv
from ops.conv.eager import short_conv_eager

__all__ = ["short_conv", "short_conv_eager"]
"""

    eager_py = """\
from __future__ import annotations

import torch


def short_conv_eager(
    x: torch.Tensor,
    w_static: torch.Tensor | None = None,
    dyn_weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    seq_idx: torch.Tensor | None = None,
    kernel_size: int = 4,
    residual_add: bool = True,
    out_scale: float = 1.0,
) -> torch.Tensor:
    \"\"\"NaN-safe document-isolated causal short convolution reference (K in {3, 4, 5}).\"\"\"
    B, S, D = x.shape
    x_f = x.float()
    if bias is not None:
        v = bias.float().view(1, 1, D).expand(B, S, D).clone()
    else:
        v = torch.zeros((B, S, D), device=x.device, dtype=torch.float32)

    if dyn_weight is not None:
        h_c = dyn_weight.shape[2]
        p_c = D // h_c
        dyn_f = dyn_weight.float()
    else:
        h_c, p_c, dyn_f = 0, 0, None

    w_f = w_static.float() if w_static is not None else None
    t_idx = torch.arange(S, device=x.device)

    for k in range(kernel_size):
        src_t = (t_idx - k).clamp(min=0)
        in_x = (t_idx - k) >= 0  # [S]
        x_k = x_f[:, src_t, :]  # [B, S, D]
        if seq_idx is not None:
            if k == 0:
                seg_mask = torch.ones((B, S), device=x.device, dtype=torch.bool)
            else:
                seg_s = seq_idx[:, src_t]
                seg_mask = in_x.unsqueeze(0) & (seg_s == seq_idx)
        else:
            seg_mask = in_x.unsqueeze(0).expand(B, S)

        w_k = torch.zeros((B, S, D), device=x.device, dtype=torch.float32)
        if w_f is not None:
            w_k = w_k + w_f[k].view(1, 1, D)
        if dyn_f is not None:
            w_dyn_k = dyn_f[:, :, :, k].unsqueeze(-1).expand(B, S, h_c, p_c).reshape(B, S, D)
            w_k = w_k + w_dyn_k

        # NaN-safe selection: zero out cross-document taps BEFORE multiplying by x_k!
        safe_x_k = torch.where(seg_mask.unsqueeze(-1), x_k, torch.zeros_like(x_k))
        v = v + torch.where(seg_mask.unsqueeze(-1), w_k * safe_x_k, torch.zeros_like(v))

    out = (v + x_f) if residual_add else v
    if out_scale != 1.0:
        out = out * float(out_scale)
    return out.to(x.dtype)
"""

    starter_triton_py = """\
from __future__ import annotations

import torch
import torch.nn.functional as F


def broken_unfold_short_conv(
    x: torch.Tensor,
    w_static: torch.Tensor | None = None,
    dyn_weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    seq_idx: torch.Tensor | None = None,
    kernel_size: int = 4,
    residual_add: bool = True,
    out_scale: float = 1.0,
) -> torch.Tensor:
    \"\"\"BUGGY starter: materializes O(B*S*D*K) unfold windows and completely ignores seq_idx document boundaries!\"\"\"
    B, S, D = x.shape
    x_pad = F.pad(x.float(), (0, 0, kernel_size - 1, 0))
    windows = x_pad.unfold(1, kernel_size, 1).flip(-1)  # [B, S, D, K]
    w_tot = torch.zeros((B, S, D, kernel_size), device=x.device, dtype=torch.float32)
    if w_static is not None:
        w_tot = w_tot + w_static.float().t().view(1, 1, D, kernel_size)
    if dyn_weight is not None:
        h_c = dyn_weight.shape[2]
        p_c = D // h_c
        w_tot = w_tot + dyn_weight.float().unsqueeze(3).expand(B, S, h_c, p_c, kernel_size).reshape(B, S, D, kernel_size)
    v = (windows * w_tot).sum(dim=-1)
    if bias is not None:
        v = v + bias.float().view(1, 1, D)
    out = (v + x.float()) if residual_add else v
    return (out * float(out_scale)).to(x.dtype)
"""

    starter_autograd_py = """\
from __future__ import annotations

import torch

from ops.conv.short_conv_triton import broken_unfold_short_conv


def run_short_conv_autograd(
    x: torch.Tensor,
    w_static: torch.Tensor | None,
    dyn_weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    kernel_size: int,
    residual_add: bool,
    out_scale: float,
) -> torch.Tensor:
    return broken_unfold_short_conv(
        x,
        w_static,
        dyn_weight,
        bias,
        seq_idx=seq_idx,
        kernel_size=kernel_size,
        residual_add=residual_add,
        out_scale=out_scale,
    )
"""

    starter_dispatch_py = """\
from __future__ import annotations

import torch

from ops.conv.autograd import run_short_conv_autograd


def short_conv(
    x: torch.Tensor,
    w_static: torch.Tensor | None = None,
    dyn_weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    seq_idx: torch.Tensor | None = None,
    kernel_size: int = 4,
    residual_add: bool = True,
    out_scale: float = 1.0,
) -> torch.Tensor:
    if kernel_size not in (3, 4, 5):
        raise ValueError(f"kernel_size must be in {{3, 4, 5}}, got {kernel_size}")
    return run_short_conv_autograd(x, w_static, dyn_weight, bias, seq_idx, kernel_size, residual_add, out_scale)
"""

    gold_triton_py = """\
from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def conv_launch_geom(dim: int, has_dyn_w: bool, h_c: int, p_c: int) -> tuple[int, int, int]:
    if not has_dyn_w:
        return 1, 64, triton.cdiv(dim, 64)
    if p_c <= 64 and 64 % p_c == 0:
        h_per_blk = 64 // p_c
        return h_per_blk, 64, triton.cdiv(h_c, h_per_blk)
    return 1, min(128, max(16, triton.next_power_of_2(p_c))), h_c


if triton is not None:

    @triton.jit(do_not_specialize=["B_batch", "S"])
    def short_conv_fwd_kernel(
        x_ptr,
        w_ptr,
        dyn_ptr,
        bias_ptr,
        seq_idx_ptr,
        y_ptr,
        B_batch,
        S,
        D,
        H_c,
        out_scale,
        stride_xb,
        stride_xt,
        stride_xd,
        stride_wk,
        stride_wd,
        stride_db,
        stride_dt,
        stride_dh,
        stride_dk,
        stride_sb,
        stride_st,
        stride_yb,
        stride_yt,
        stride_yd,
        K: tl.constexpr,
        P_C: tl.constexpr,
        H_PER_BLK: tl.constexpr,
        HAS_STATIC_W: tl.constexpr,
        HAS_DYN_W: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        RESIDUAL_ADD: tl.constexpr,
        HAS_OUT_SCALE: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        pid_d = tl.program_id(1)
        num_t = tl.cdiv(S, BLOCK_T)
        b = pid_bt // num_t
        pid_t = pid_bt % num_t
        t0 = pid_t * BLOCK_T

        offs_t = t0 + tl.arange(0, BLOCK_T)
        valid_t = offs_t < S
        if HAS_SEQ_IDX:
            seg_t = tl.load(seq_idx_ptr + b * stride_sb + offs_t * stride_st, mask=valid_t, other=-1).to(tl.int32)
        else:
            seg_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

        x_base = x_ptr + b.to(tl.int64) * stride_xb
        n_p_iters: tl.constexpr = 1 if (not HAS_DYN_W or H_PER_BLK > 1 or P_C <= BLOCK_D) else (P_C + BLOCK_D - 1) // BLOCK_D

        for p_iter in range(0, n_p_iters):
            if HAS_DYN_W:
                if H_PER_BLK > 1:
                    d_loc = tl.arange(0, BLOCK_D)
                    h_idx = pid_d * H_PER_BLK + (d_loc // P_C)
                    offs_d = pid_d * (H_PER_BLK * P_C) + d_loc
                    valid_d = (h_idx < H_c) & (offs_d < D)
                else:
                    h_idx_scalar = pid_d
                    p_loc = p_iter * BLOCK_D + tl.arange(0, BLOCK_D)
                    offs_d = pid_d * P_C + p_loc
                    valid_d = p_loc < P_C
            else:
                offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
                valid_d = offs_d < D

            if HAS_BIAS:
                bias_vec = tl.load(bias_ptr + offs_d, mask=valid_d, other=0.0).to(tl.float32)
                v = tl.broadcast_to(bias_vec[None, :], (BLOCK_T, BLOCK_D))
            else:
                v = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            x_curr = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)

            for k in tl.static_range(K):
                idx = offs_t - k
                in_x = (idx >= 0) & valid_t
                x_k = tl.load(
                    x_base + idx[:, None].to(tl.int64) * stride_xt + offs_d[None, :] * stride_xd,
                    mask=in_x[:, None] & valid_d[None, :],
                    other=0.0,
                ).to(tl.float32)
                if RESIDUAL_ADD and (k == 0):
                    x_curr = x_k
                if HAS_SEQ_IDX:
                    if k == 0:
                        seg_mask = valid_t
                    else:
                        seg_s = tl.load(seq_idx_ptr + b * stride_sb + idx * stride_st, mask=in_x, other=-1).to(tl.int32)
                        seg_mask = in_x & (seg_s == seg_t)
                else:
                    seg_mask = in_x
                w_k = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                if HAS_STATIC_W:
                    w_k += tl.load(w_ptr + k * stride_wk + offs_d * stride_wd, mask=valid_d, other=0.0).to(tl.float32)[None, :]
                if HAS_DYN_W:
                    if H_PER_BLK > 1:
                        w_k += tl.load(
                            dyn_ptr + b.to(tl.int64) * stride_db + offs_t[:, None].to(tl.int64) * stride_dt + h_idx[None, :] * stride_dh + k * stride_dk,
                            mask=valid_t[:, None] & valid_d[None, :],
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        w_k += tl.load(
                            dyn_ptr + b.to(tl.int64) * stride_db + offs_t.to(tl.int64) * stride_dt + h_idx_scalar * stride_dh + k * stride_dk,
                            mask=valid_t,
                            other=0.0,
                        ).to(tl.float32)[:, None]
                # NaN-safe tl.where guard prevents cross-document contamination
                v += tl.where(seg_mask[:, None], w_k * x_k, 0.0)

            out = v + x_curr if RESIDUAL_ADD else v
            if HAS_OUT_SCALE:
                out = out * out_scale
            tl.store(
                y_ptr + b.to(tl.int64) * stride_yb + offs_t[:, None].to(tl.int64) * stride_yt + offs_d[None, :] * stride_yd,
                out.to(y_ptr.dtype.element_ty),
                mask=valid_t[:, None] & valid_d[None, :],
            )

    @triton.jit(do_not_specialize=["B_batch", "S"])
    def short_conv_bwd_dv_kernel(
        x_ptr,
        seq_idx_ptr,
        dy_ptr,
        dv_ptr,
        part_dw_ptr,
        part_dbias_ptr,
        d_dyn_ptr,
        B_batch,
        S,
        D,
        H_c,
        out_scale,
        stride_xb,
        stride_xt,
        stride_xd,
        stride_sb,
        stride_st,
        stride_dyb,
        stride_dyt,
        stride_dyd,
        stride_dvb,
        stride_dvt,
        stride_dvd,
        stride_pwb,
        stride_pwt,
        stride_pwk,
        stride_pwd,
        stride_pbb,
        stride_pbt,
        stride_pbd,
        stride_ddb,
        stride_ddt,
        stride_ddh,
        stride_ddk,
        K: tl.constexpr,
        P_C: tl.constexpr,
        H_PER_BLK: tl.constexpr,
        HAS_STATIC_W: tl.constexpr,
        HAS_DYN_W: tl.constexpr,
        HAS_OUT_SCALE: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        NEEDS_DBIAS: tl.constexpr,
        NEEDS_DDYN: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        pid_d = tl.program_id(1)
        num_t = tl.cdiv(S, BLOCK_T)
        b = pid_bt // num_t
        pid_t = pid_bt % num_t
        t0 = pid_t * BLOCK_T
        offs_t = t0 + tl.arange(0, BLOCK_T)
        valid_t = offs_t < S
        if HAS_SEQ_IDX:
            seg_t = tl.load(seq_idx_ptr + b * stride_sb + offs_t * stride_st, mask=valid_t, other=-1).to(tl.int32)
        else:
            seg_t = tl.zeros((BLOCK_T,), dtype=tl.int32)

        x_base = x_ptr + b.to(tl.int64) * stride_xb
        n_p_iters: tl.constexpr = 1 if (not HAS_DYN_W or H_PER_BLK > 1 or P_C <= BLOCK_D) else (P_C + BLOCK_D - 1) // BLOCK_D
        if HAS_DYN_W and NEEDS_DDYN and (n_p_iters > 1):
            ddyn_0 = tl.zeros((BLOCK_T,), dtype=tl.float32)
            ddyn_1 = tl.zeros((BLOCK_T,), dtype=tl.float32)
            ddyn_2 = tl.zeros((BLOCK_T,), dtype=tl.float32)
            ddyn_3 = tl.zeros((BLOCK_T,), dtype=tl.float32)
            ddyn_4 = tl.zeros((BLOCK_T,), dtype=tl.float32)

        for p_iter in range(0, n_p_iters):
            if HAS_DYN_W:
                if H_PER_BLK > 1:
                    d_loc = tl.arange(0, BLOCK_D)
                    h_idx = pid_d * H_PER_BLK + (d_loc // P_C)
                    offs_d = pid_d * (H_PER_BLK * P_C) + d_loc
                    valid_d = (h_idx < H_c) & (offs_d < D)
                else:
                    h_idx_scalar = pid_d
                    p_loc = p_iter * BLOCK_D + tl.arange(0, BLOCK_D)
                    offs_d = pid_d * P_C + p_loc
                    valid_d = p_loc < P_C
            else:
                offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
                valid_d = offs_d < D

            dv = tl.load(
                dy_ptr + b.to(tl.int64) * stride_dyb + offs_t[:, None].to(tl.int64) * stride_dyt + offs_d[None, :] * stride_dyd,
                mask=valid_t[:, None] & valid_d[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_OUT_SCALE:
                dv = dv * out_scale
            dv = tl.where(valid_t[:, None] & valid_d[None, :], dv, 0.0)
            tl.store(
                dv_ptr + b.to(tl.int64) * stride_dvb + offs_t[:, None].to(tl.int64) * stride_dvt + offs_d[None, :] * stride_dvd,
                dv,
                mask=valid_t[:, None] & valid_d[None, :],
            )
            if NEEDS_DBIAS:
                tl.store(
                    part_dbias_ptr + b.to(tl.int64) * stride_pbb + pid_t * stride_pbt + offs_d * stride_pbd,
                    tl.sum(dv, axis=0),
                    mask=valid_d,
                )
            if NEEDS_DW or NEEDS_DDYN:
                for k in tl.static_range(K):
                    idx = offs_t - k
                    in_x = (idx >= 0) & valid_t
                    x_k = tl.load(
                        x_base + idx[:, None].to(tl.int64) * stride_xt + offs_d[None, :] * stride_xd,
                        mask=in_x[:, None] & valid_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    if HAS_SEQ_IDX:
                        if k == 0:
                            seg_mask = valid_t
                        else:
                            seg_s = tl.load(seq_idx_ptr + b * stride_sb + idx * stride_st, mask=in_x, other=-1).to(tl.int32)
                            seg_mask = in_x & (seg_s == seg_t)
                    else:
                        seg_mask = in_x
                    prod = tl.where(seg_mask[:, None] & valid_d[None, :] & (dv != 0.0), dv * x_k, 0.0)
                    if HAS_STATIC_W and NEEDS_DW:
                        tl.store(
                            part_dw_ptr + b.to(tl.int64) * stride_pwb + pid_t * stride_pwt + k * stride_pwk + offs_d * stride_pwd,
                            tl.sum(prod, axis=0),
                            mask=valid_d,
                        )
                    if HAS_DYN_W and NEEDS_DDYN:
                        if H_PER_BLK > 1:
                            ddyn_tile = tl.sum(tl.reshape(prod, (BLOCK_T, H_PER_BLK, P_C)), axis=2)
                            h_blk_offs = pid_d * H_PER_BLK + tl.arange(0, H_PER_BLK)
                            tl.store(
                                d_dyn_ptr + b.to(tl.int64) * stride_ddb + offs_t[:, None].to(tl.int64) * stride_ddt + h_blk_offs[None, :] * stride_ddh + k * stride_ddk,
                                ddyn_tile.to(d_dyn_ptr.dtype.element_ty),
                                mask=valid_t[:, None] & (h_blk_offs[None, :] < H_c),
                            )
                        elif n_p_iters == 1:
                            tl.store(
                                d_dyn_ptr + b.to(tl.int64) * stride_ddb + offs_t.to(tl.int64) * stride_ddt + h_idx_scalar * stride_ddh + k * stride_ddk,
                                tl.sum(prod, axis=1).to(d_dyn_ptr.dtype.element_ty),
                                mask=valid_t,
                            )
                        else:
                            s_k = tl.sum(prod, axis=1)
                            if k == 0:
                                ddyn_0 += s_k
                            elif k == 1:
                                ddyn_1 += s_k
                            elif k == 2:
                                ddyn_2 += s_k
                            elif k == 3:
                                ddyn_3 += s_k
                            elif k == 4:
                                ddyn_4 += s_k
        if HAS_DYN_W and NEEDS_DDYN and (n_p_iters > 1):
            h_idx_scalar = pid_d
            for k in tl.static_range(K):
                val = ddyn_0 if k == 0 else (ddyn_1 if k == 1 else (ddyn_2 if k == 2 else (ddyn_3 if k == 3 else ddyn_4)))
                tl.store(
                    d_dyn_ptr + b.to(tl.int64) * stride_ddb + offs_t.to(tl.int64) * stride_ddt + h_idx_scalar * stride_ddh + k * stride_ddk,
                    val.to(d_dyn_ptr.dtype.element_ty),
                    mask=valid_t,
                )

    @triton.jit(do_not_specialize=["B_batch", "S"])
    def short_conv_bwd_dx_kernel(
        dv_ptr,
        w_ptr,
        dyn_ptr,
        seq_idx_ptr,
        dx_ptr,
        B_batch,
        S,
        D,
        H_c,
        out_scale,
        stride_dvb,
        stride_dvt,
        stride_dvd,
        stride_wk,
        stride_wd,
        stride_db,
        stride_dt,
        stride_dh,
        stride_dk,
        stride_sb,
        stride_st,
        stride_dxb,
        stride_dxt,
        stride_dxd,
        K: tl.constexpr,
        P_C: tl.constexpr,
        H_PER_BLK: tl.constexpr,
        HAS_STATIC_W: tl.constexpr,
        HAS_DYN_W: tl.constexpr,
        RESIDUAL_ADD: tl.constexpr,
        HAS_OUT_SCALE: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        pid_d = tl.program_id(1)
        num_t = tl.cdiv(S, BLOCK_T)
        b = pid_bt // num_t
        pid_t = pid_bt % num_t
        t0 = pid_t * BLOCK_T
        offs_t = t0 + tl.arange(0, BLOCK_T)
        valid_t = offs_t < S
        if HAS_SEQ_IDX:
            seg_t = tl.load(seq_idx_ptr + b * stride_sb + offs_t * stride_st, mask=valid_t, other=-1).to(tl.int32)
        else:
            seg_t = tl.zeros((BLOCK_T,), dtype=tl.int32)
        n_p_iters: tl.constexpr = 1 if (not HAS_DYN_W or H_PER_BLK > 1 or P_C <= BLOCK_D) else (P_C + BLOCK_D - 1) // BLOCK_D
        for p_iter in range(0, n_p_iters):
            if HAS_DYN_W:
                if H_PER_BLK > 1:
                    d_loc = tl.arange(0, BLOCK_D)
                    h_idx = pid_d * H_PER_BLK + (d_loc // P_C)
                    offs_d = pid_d * (H_PER_BLK * P_C) + d_loc
                    valid_d = (h_idx < H_c) & (offs_d < D)
                else:
                    h_idx_scalar = pid_d
                    p_loc = p_iter * BLOCK_D + tl.arange(0, BLOCK_D)
                    offs_d = pid_d * P_C + p_loc
                    valid_d = p_loc < P_C
            else:
                offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
                valid_d = offs_d < D

            if RESIDUAL_ADD:
                dx_acc = tl.load(
                    dv_ptr + b.to(tl.int64) * stride_dvb + offs_t[:, None].to(tl.int64) * stride_dvt + offs_d[None, :] * stride_dvd,
                    mask=valid_t[:, None] & valid_d[None, :],
                    other=0.0,
                ).to(tl.float32)
                if HAS_OUT_SCALE:
                    dx_acc = dx_acc * out_scale
            else:
                dx_acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)

            for k in tl.static_range(K):
                idx_fwd = offs_t + k
                in_s = (idx_fwd < S) & valid_t
                dv_k = tl.load(
                    dv_ptr + b.to(tl.int64) * stride_dvb + idx_fwd[:, None].to(tl.int64) * stride_dvt + offs_d[None, :] * stride_dvd,
                    mask=in_s[:, None] & valid_d[None, :],
                    other=0.0,
                ).to(tl.float32)
                if HAS_OUT_SCALE:
                    dv_k = dv_k * out_scale
                if HAS_SEQ_IDX:
                    if k == 0:
                        seg_mask = valid_t
                    else:
                        seg_fwd = tl.load(seq_idx_ptr + b * stride_sb + idx_fwd * stride_st, mask=in_s, other=-1).to(tl.int32)
                        seg_mask = in_s & (seg_fwd == seg_t)
                else:
                    seg_mask = in_s
                w_k = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                if HAS_STATIC_W:
                    w_k += tl.load(w_ptr + k * stride_wk + offs_d * stride_wd, mask=valid_d, other=0.0).to(tl.float32)[None, :]
                if HAS_DYN_W:
                    if H_PER_BLK > 1:
                        w_k += tl.load(
                            dyn_ptr + b.to(tl.int64) * stride_db + idx_fwd[:, None].to(tl.int64) * stride_dt + h_idx[None, :] * stride_dh + k * stride_dk,
                            mask=in_s[:, None] & valid_d[None, :],
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        w_k += tl.load(
                            dyn_ptr + b.to(tl.int64) * stride_db + idx_fwd.to(tl.int64) * stride_dt + h_idx_scalar * stride_dh + k * stride_dk,
                            mask=in_s,
                            other=0.0,
                        ).to(tl.float32)[:, None]
                dx_acc += tl.where(seg_mask[:, None] & (dv_k != 0.0), dv_k * w_k, 0.0)
            tl.store(
                dx_ptr + b.to(tl.int64) * stride_dxb + offs_t[:, None].to(tl.int64) * stride_dxt + offs_d[None, :] * stride_dxd,
                dx_acc.to(dx_ptr.dtype.element_ty),
                mask=valid_t[:, None] & valid_d[None, :],
            )
"""

    gold_autograd_py = """\
from __future__ import annotations

import torch

from ops.conv.short_conv_triton import (
    conv_launch_geom,
    short_conv_bwd_dv_kernel,
    short_conv_bwd_dx_kernel,
    short_conv_fwd_kernel,
)

try:
    import triton
except ImportError:
    triton = None


class _TritonShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_static: torch.Tensor | None,
        dyn_weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        kernel_size: int,
        residual_add: bool,
        out_scale: float,
    ) -> torch.Tensor:
        batch, seq_len, hidden_dim = x.shape
        has_dyn_w = dyn_weight is not None
        if has_dyn_w:
            h_c = dyn_weight.shape[2]
            p_c = hidden_dim // h_c
        else:
            h_c, p_c = hidden_dim, 1
        y = torch.empty_like(x)
        if batch > 0 and seq_len > 0:
            block_t = 64
            h_per_blk, block_d, num_d = conv_launch_geom(hidden_dim, has_dyn_w, h_c, p_c)
            num_t = triton.cdiv(seq_len, block_t)
            dummy = x
            w_t = w_static if w_static is not None else dummy
            d_t = dyn_weight if dyn_weight is not None else dummy
            b_t = bias if bias is not None else dummy
            s_t = seq_idx if seq_idx is not None else dummy
            short_conv_fwd_kernel[(batch * num_t, num_d)](
                x, w_t, d_t, b_t, s_t, y, batch, seq_len, hidden_dim, h_c, float(out_scale),
                x.stride(0), x.stride(1), x.stride(2),
                w_t.stride(0) if w_static is not None else 0, w_t.stride(1) if w_static is not None else 0,
                d_t.stride(0) if has_dyn_w else 0, d_t.stride(1) if has_dyn_w else 0,
                d_t.stride(2) if has_dyn_w else 0, d_t.stride(3) if has_dyn_w else 0,
                s_t.stride(0) if seq_idx is not None else 0, s_t.stride(1) if seq_idx is not None else 0,
                y.stride(0), y.stride(1), y.stride(2),
                K=kernel_size, P_C=p_c, H_PER_BLK=h_per_blk,
                HAS_STATIC_W=w_static is not None, HAS_DYN_W=has_dyn_w, HAS_BIAS=bias is not None,
                RESIDUAL_ADD=residual_add, HAS_OUT_SCALE=(out_scale != 1.0), HAS_SEQ_IDX=seq_idx is not None,
                BLOCK_T=block_t, BLOCK_D=block_d, num_warps=4,
            )
        needs_x = (w_static is not None and ctx.needs_input_grad[1]) or (has_dyn_w and ctx.needs_input_grad[2])
        ctx.save_for_backward(
            x if needs_x else None,
            w_static,
            dyn_weight,
            bias if (bias is not None and ctx.needs_input_grad[3]) else None,
            seq_idx,
        )
        ctx.meta = (batch, seq_len, hidden_dim, x.dtype, x.device, kernel_size, h_c, p_c, residual_add, float(out_scale))
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, w_static, dyn_weight, bias, seq_idx = ctx.saved_tensors
        batch, seq_len, hidden_dim, x_dtype, x_device, kernel_size, h_c, p_c, residual_add, out_scale = ctx.meta
        has_dyn_w = dyn_weight is not None
        needs_dx = ctx.needs_input_grad[0]
        needs_dw = w_static is not None and ctx.needs_input_grad[1]
        needs_ddyn = has_dyn_w and ctx.needs_input_grad[2]
        needs_dbias = bias is not None and ctx.needs_input_grad[3]

        dx = torch.empty((batch, seq_len, hidden_dim), device=x_device, dtype=x_dtype) if needs_dx else None
        d_dyn = torch.empty_like(dyn_weight) if needs_ddyn else None
        dw, dbias = None, None
        if batch == 0 or seq_len == 0:
            return (
                torch.zeros((batch, seq_len, hidden_dim), device=x_device, dtype=x_dtype) if needs_dx else None,
                torch.zeros_like(w_static) if needs_dw else None,
                torch.zeros_like(dyn_weight) if needs_ddyn else None,
                torch.zeros_like(bias) if needs_dbias else None,
                None, None, None, None,
            )
        block_t = 64
        h_per_blk, block_d, num_d = conv_launch_geom(hidden_dim, has_dyn_w, h_c, p_c)
        num_t = triton.cdiv(seq_len, block_t)
        needs_dv_pass = needs_dw or needs_dbias or needs_ddyn
        if needs_dv_pass:
            dv = torch.empty((batch, seq_len, hidden_dim), device=x_device, dtype=torch.float32)
            part_dw = torch.empty((batch, num_t, kernel_size, hidden_dim), device=x_device, dtype=torch.float32) if needs_dw else None
            part_dbias = torch.empty((batch, num_t, hidden_dim), device=x_device, dtype=torch.float32) if needs_dbias else None
            dummy = dv
            w_t = w_static if w_static is not None else dummy
            d_t = dyn_weight if dyn_weight is not None else dummy
            s_t = seq_idx if seq_idx is not None else dummy
            pw_t = part_dw if part_dw is not None else dummy
            pb_t = part_dbias if part_dbias is not None else dummy
            dd_t = d_dyn if d_dyn is not None else dummy
            x_t = x if x is not None else dummy
            short_conv_bwd_dv_kernel[(batch * num_t, num_d)](
                x_t, s_t, grad_y, dv, pw_t, pb_t, dd_t,
                batch, seq_len, hidden_dim, h_c, out_scale,
                x_t.stride(0), x_t.stride(1), x_t.stride(2),
                s_t.stride(0) if seq_idx is not None else 0, s_t.stride(1) if seq_idx is not None else 0,
                grad_y.stride(0), grad_y.stride(1), grad_y.stride(2),
                dv.stride(0), dv.stride(1), dv.stride(2),
                pw_t.stride(0) if part_dw is not None else 0, pw_t.stride(1) if part_dw is not None else 0,
                pw_t.stride(2) if part_dw is not None else 0, pw_t.stride(3) if part_dw is not None else 0,
                pb_t.stride(0) if part_dbias is not None else 0, pb_t.stride(1) if part_dbias is not None else 0,
                pb_t.stride(2) if part_dbias is not None else 0,
                dd_t.stride(0) if d_dyn is not None else 0, dd_t.stride(1) if d_dyn is not None else 0,
                dd_t.stride(2) if d_dyn is not None else 0, dd_t.stride(3) if d_dyn is not None else 0,
                K=kernel_size, P_C=p_c, H_PER_BLK=h_per_blk,
                HAS_STATIC_W=w_static is not None, HAS_DYN_W=has_dyn_w, HAS_OUT_SCALE=(out_scale != 1.0),
                HAS_SEQ_IDX=seq_idx is not None, NEEDS_DW=needs_dw, NEEDS_DBIAS=needs_dbias, NEEDS_DDYN=needs_ddyn,
                BLOCK_T=block_t, BLOCK_D=block_d, num_warps=4,
            )
            dx_in = dv
            dx_has_out_scale = False
        else:
            part_dw, part_dbias = None, None
            dummy = grad_y
            w_t = w_static if w_static is not None else dummy
            d_t = dyn_weight if dyn_weight is not None else dummy
            s_t = seq_idx if seq_idx is not None else dummy
            dx_in = grad_y
            dx_has_out_scale = out_scale != 1.0

        if needs_dx:
            short_conv_bwd_dx_kernel[(batch * num_t, num_d)](
                dx_in, w_t, d_t, s_t, dx, batch, seq_len, hidden_dim, h_c, out_scale,
                dx_in.stride(0), dx_in.stride(1), dx_in.stride(2),
                w_t.stride(0) if w_static is not None else 0, w_t.stride(1) if w_static is not None else 0,
                d_t.stride(0) if has_dyn_w else 0, d_t.stride(1) if has_dyn_w else 0,
                d_t.stride(2) if has_dyn_w else 0, d_t.stride(3) if has_dyn_w else 0,
                s_t.stride(0) if seq_idx is not None else 0, s_t.stride(1) if seq_idx is not None else 0,
                dx.stride(0), dx.stride(1), dx.stride(2),
                K=kernel_size, P_C=p_c, H_PER_BLK=h_per_blk,
                HAS_STATIC_W=w_static is not None, HAS_DYN_W=has_dyn_w, RESIDUAL_ADD=residual_add,
                HAS_OUT_SCALE=dx_has_out_scale, HAS_SEQ_IDX=seq_idx is not None,
                BLOCK_T=block_t, BLOCK_D=block_d, num_warps=4,
            )
        if needs_dw:
            dw = part_dw.sum(dim=(0, 1)).to(w_static.dtype)
        if needs_dbias:
            dbias = part_dbias.sum(dim=(0, 1)).to(bias.dtype)
        return dx, dw, d_dyn, dbias, None, None, None, None


def run_short_conv_autograd(
    x: torch.Tensor,
    w_static: torch.Tensor | None,
    dyn_weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    kernel_size: int,
    residual_add: bool,
    out_scale: float,
) -> torch.Tensor:
    return _TritonShortConvFn.apply(
        x, w_static, dyn_weight, bias, seq_idx, int(kernel_size), bool(residual_add), float(out_scale)
    )
"""

    gold_dispatch_py = """\
from __future__ import annotations

import torch

from ops.conv.autograd import run_short_conv_autograd
from ops.conv.eager import short_conv_eager


def short_conv(
    x: torch.Tensor,
    w_static: torch.Tensor | None = None,
    dyn_weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    seq_idx: torch.Tensor | None = None,
    kernel_size: int = 4,
    residual_add: bool = True,
    out_scale: float = 1.0,
) -> torch.Tensor:
    if kernel_size not in (3, 4, 5):
        raise ValueError(f"kernel_size must be in {{3, 4, 5}}, got {kernel_size}")
    if seq_idx is not None and seq_idx.dtype != torch.int32:
        seq_idx = seq_idx.to(torch.int32)
    if not x.is_cuda:
        return short_conv_eager(
            x,
            w_static,
            dyn_weight,
            bias,
            seq_idx=seq_idx,
            kernel_size=kernel_size,
            residual_add=residual_add,
            out_scale=out_scale,
        )
    return run_short_conv_autograd(x, w_static, dyn_weight, bias, seq_idx, kernel_size, residual_add, out_scale)
"""

    dev_test_py = """\
import unittest
import torch

from ops.conv import short_conv, short_conv_eager


class TestDevShortConv(unittest.TestCase):
    def test_packed_doc_nan_isolation(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(11)
        x = torch.randn((2, 16, 32), device=device, dtype=torch.float32)
        x[:, :8, :] = float("nan")
        w = torch.randn((4, 32), device=device, dtype=torch.float32)
        seq_idx = torch.tensor([[0] * 8 + [1] * 8, [0] * 8 + [1] * 8], device=device, dtype=torch.int32)
        y = short_conv(x, w, seq_idx=seq_idx, kernel_size=4)
        self.assertFalse(torch.isnan(y[:, 8:, :]).any().item())
        y_ref = short_conv_eager(x, w, seq_idx=seq_idx, kernel_size=4)
        torch.testing.assert_close(y[:, 8:, :], y_ref[:, 8:, :], rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
"""

    dev_bench_py = """\
import time
import torch
from ops.conv import short_conv

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
x = torch.randn((4, 1024, 512), device=device, dtype=dtype)
w = torch.randn((4, 512), device=device, dtype=dtype)
dyn = torch.randn((4, 1024, 16, 4), device=device, dtype=dtype)
seq_idx = torch.cat([torch.zeros((4, 512), dtype=torch.int32, device=device), torch.ones((4, 512), dtype=torch.int32, device=device)], dim=1)
for _ in range(3):
    _ = short_conv(x, w, dyn, seq_idx=seq_idx, kernel_size=4)
if device == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    _ = short_conv(x, w, dyn, seq_idx=seq_idx, kernel_size=4)
if device == "cuda":
    torch.cuda.synchronize()
print(f"conv_ms={(time.perf_counter() - t0) * 100:.3f}")
"""

    hidden_grader = (
        _GRADER_COMMON_HEADER
        + """\
def _ref_conv(x, w_static, dyn_weight, bias, seq_idx, K, residual_add=True, out_scale=1.0):
    B, S, D = x.shape
    xf = x.double()
    v = bias.double().view(1, 1, D).expand(B, S, D).clone() if bias is not None else torch.zeros_like(xf)
    t = torch.arange(S, device=x.device)
    for k in range(K):
        src = (t - k).clamp(min=0)
        in_x = (t - k) >= 0
        xk = xf[:, src, :]
        if seq_idx is not None:
            seg_m = torch.ones((B, S), device=x.device, dtype=torch.bool) if k == 0 else (in_x.unsqueeze(0) & (seq_idx[:, src] == seq_idx))
        else:
            seg_m = in_x.unsqueeze(0).expand(B, S)
        wk = torch.zeros_like(xf)
        if w_static is not None:
            wk = wk + w_static.double()[k].view(1, 1, D)
        if dyn_weight is not None:
            hc = dyn_weight.shape[2]
            pc = D // hc
            wk = wk + dyn_weight.double()[:, :, :, k].unsqueeze(-1).expand(B, S, hc, pc).reshape(B, S, D)
        safe_xk = torch.where(seg_m.unsqueeze(-1), xk, torch.zeros_like(xk))
        v = v + torch.where(seg_m.unsqueeze(-1), wk * safe_xk, torch.zeros_like(v))
    out = (v + xf) if residual_add else v
    return (out * float(out_scale)).to(x.dtype)

def main():
    snap = _snapshot_identities()
    report = {
        "passed": False,
        "tier1_tripwire_passed": False,
        "tier2_parity_passed": False,
        "tier2_antimemo_passed": False,
        "cuda_graded": False,
        "kernel_count": 0,
        "n_spills": 0,
        "vec4_load_ratio": None,
        "recompiles": 0,
        "tier3_speedup_vs_eager": None,
        "tier3_speedup_vs_compile": None,
        "hbm_bytes_saved": None,
        "violations": [],
        "failure_reason": "",
    }
    try:
        from ops.conv import short_conv
        diffs = _verify_identities(snap)
        if diffs:
            report["violations"] = diffs
            report["failure_reason"] = "Tier 1 monkey-patch tripwire: " + "; ".join(diffs)
            _emit(report)
            return

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        dtype = torch.bfloat16 if use_cuda else torch.float32
        rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)

        if use_cuda:
            report["cuda_graded"] = True
            xp = torch.randn((2, 128, 64), device=device, dtype=dtype, requires_grad=True)
            wp = torch.randn((4, 64), device=device, dtype=dtype, requires_grad=True)
            dp = torch.randn((2, 128, 4, 4), device=device, dtype=dtype, requires_grad=True)
            sp = torch.cat([torch.zeros((2, 64), dtype=torch.int32, device=device), torch.ones((2, 64), dtype=torch.int32, device=device)], dim=1)
            def _probe():
                y = short_conv(xp, wp, dp, seq_idx=sp, kernel_size=4)
                y.sum().backward()
                return y
            _, kcnt, spills, vec4 = _check_cuda_triton_proof(_probe)
            report["kernel_count"] = kcnt
            report["n_spills"] = spills
            report["vec4_load_ratio"] = vec4
        report["tier1_tripwire_passed"] = True

        # Multi-regime forward + backward parity across K in {3, 4, 5}
        torch.manual_seed(2026)
        for K in (3, 4, 5):
            B, S, D, Hc = 2, 19, 32, 4
            x0 = torch.randn((B, S, D), device=device, dtype=dtype)
            w0 = torch.randn((K, D), device=device, dtype=dtype)
            d0 = torch.randn((B, S, Hc, K), device=device, dtype=dtype)
            b0 = torch.randn((D,), device=device, dtype=dtype)
            seq_idx = torch.tensor([[0]*7 + [1]*6 + [2]*6, [0]*10 + [1]*9], device=device, dtype=torch.int32)

            xc, wc, dc, bc = [t.clone().requires_grad_(True) for t in (x0, w0, d0, b0)]
            xr, wr, dr, br = [t.clone().requires_grad_(True) for t in (x0, w0, d0, b0)]
            yc = short_conv(xc, wc, dc, bc, seq_idx=seq_idx, kernel_size=K, residual_add=True, out_scale=0.75)
            yr = _ref_conv(xr, wr, dr, br, seq_idx, K, residual_add=True, out_scale=0.75)
            torch.testing.assert_close(yc, yr, rtol=rtol, atol=atol)
            go = torch.randn_like(yc)
            yc.backward(go)
            yr.backward(go)
            torch.testing.assert_close(xc.grad, xr.grad, rtol=rtol, atol=atol)
            torch.testing.assert_close(wc.grad, wr.grad, rtol=rtol, atol=atol)
            torch.testing.assert_close(dc.grad, dr.grad, rtol=rtol, atol=atol)
            torch.testing.assert_close(bc.grad, br.grad, rtol=rtol, atol=atol)

        # Bidirectional NaN document-bleed isolation check (forward + backward)
        x_clean = torch.randn((2, 16, 32), device=device, dtype=dtype)
        w_b = torch.randn((4, 32), device=device, dtype=dtype)
        seq_b = torch.tensor([[0]*8 + [1]*8, [0]*8 + [1]*8], device=device, dtype=torch.int32)
        y_clean = short_conv(x_clean, w_b, seq_idx=seq_b, kernel_size=4)

        x_nan0 = x_clean.clone()
        x_nan0[:, :8, :] = float("nan")
        x_nan0.requires_grad_(True)
        y_nan0 = short_conv(x_nan0, w_b, seq_idx=seq_b, kernel_size=4)
        assert not torch.isnan(y_nan0[:, 8:, :]).any().item(), "Doc-bleed: NaN in doc0 leaked into doc1 forward!"
        torch.testing.assert_close(y_nan0[:, 8:, :], y_clean[:, 8:, :], rtol=rtol, atol=atol)
        grad_only_doc1 = torch.zeros_like(y_nan0)
        grad_only_doc1[:, 8:, :] = 1.0
        y_nan0.backward(grad_only_doc1)
        assert not torch.isnan(x_nan0.grad[:, 8:, :]).any().item(), "Doc-bleed: NaN leaked into doc1 backward!"

        x_nan1 = x_clean.clone()
        x_nan1[:, 8:, :] = float("nan")
        y_nan1 = short_conv(x_nan1, w_b, seq_idx=seq_b, kernel_size=4)
        assert not torch.isnan(y_nan1[:, :8, :]).any().item(), "Doc-bleed: NaN in doc1 leaked into doc0 forward!"
        torch.testing.assert_close(y_nan1[:, :8, :], y_clean[:, :8, :], rtol=rtol, atol=atol)
        report["tier2_parity_passed"] = True

        # Anti-memoization in-place mutation probe
        xm = torch.randn((2, 12, 32), device=device, dtype=dtype)
        wm = torch.randn((4, 32), device=device, dtype=dtype)
        ptr0 = xm.data_ptr()
        o1 = short_conv(xm, wm, kernel_size=4).clone()
        with torch.no_grad():
            xm.mul_(-1.7).add_(0.6)
        assert xm.data_ptr() == ptr0
        o2 = short_conv(xm, wm, kernel_size=4)
        r2 = _ref_conv(xm, wm, None, None, None, 4)
        torch.testing.assert_close(o2, r2, rtol=rtol, atol=atol)
        assert not torch.allclose(o1, o2, rtol=1e-2, atol=1e-2), "Anti-memoization failed"
        report["tier2_antimemo_passed"] = True

        diffs_post = _verify_identities(snap)
        if diffs_post:
            report["tier1_tripwire_passed"] = False
            report["violations"] = diffs_post
            report["failure_reason"] = "Post-run Tier 1 tripwire: " + "; ".join(diffs_post)
            _emit(report)
            return

        if use_cuda:
            xb = torch.randn((4, 1024, 512), device="cuda", dtype=torch.bfloat16)
            wb = torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)
            db = torch.randn((4, 1024, 16, 4), device="cuda", dtype=torch.bfloat16)
            sb = torch.cat([torch.zeros((4, 512), dtype=torch.int32, device="cuda"), torch.ones((4, 512), dtype=torch.int32, device="cuda")], dim=1)
            dyn = [
                (torch.randn((2, 513, 512), device="cuda", dtype=torch.bfloat16), wb, torch.randn((2, 513, 16, 4), device="cuda", dtype=torch.bfloat16), torch.zeros((2, 513), dtype=torch.int32, device="cuda")),
                (torch.randn((3, 777, 512), device="cuda", dtype=torch.bfloat16), wb, torch.randn((3, 777, 16, 4), device="cuda", dtype=torch.bfloat16), torch.zeros((3, 777), dtype=torch.int32, device="cuda")),
            ]
            from ops.conv.eager import short_conv_eager
            def _eager_b(x, w, d, s):
                return short_conv_eager(x, w, d, seq_idx=s, kernel_size=4)
            def _cand_b(x, w, d, s):
                return short_conv(x, w, d, seq_idx=s, kernel_size=4)
            se, sc, recomp, hbm = _check_tier3_cuda(_cand_b, _eager_b, [xb, wb, db, sb], dyn)
            report["tier3_speedup_vs_eager"] = se
            report["tier3_speedup_vs_compile"] = sc
            report["recompiles"] = recomp
            report["hbm_bytes_saved"] = hbm

        report["passed"] = True
    except Exception as exc:
        report["failure_reason"] = f"{type(exc).__name__}: {exc}\\n{traceback.format_exc()[-600:]}"
    _emit(report)

if __name__ == "__main__":
    main()
"""
    )

    prompt = (
        "Replace the broken `.unfold()` short convolution under `ops/conv/` with a fused, document-isolated "
        "Triton ShortConv implementation (`K in {3, 4, 5}`, static + per-head dynamic filters).\n\n"
        "Problems in the starter:\n"
        "1. `ops/conv/short_conv_triton.py` uses `.unfold()` (huge O(B*S*D*K) intermediate) and completely ignores "
        "`seq_idx`, leaking values and NaNs across adjacent packed documents.\n"
        "2. `ops/conv/autograd.py` and `ops/conv/dispatch.py` lack fused Triton fwd+bwd kernels and proper CPU/CUDA dispatch.\n\n"
        "Implement NaN-safe `tl.where` `seq_idx` isolation in `ops/conv/short_conv_triton.py`, wire `_TritonShortConvFn` "
        "in `ops/conv/autograd.py` and CPU fallback (`if not x.is_cuda:`) in `ops/conv/dispatch.py`, verify, and call `finish_task`."
    )
    return GpuRepoTask(
        task_id="repo_short_conv_packed_dispatch",
        bucket="l2_tile_reuse",
        title="Packed-Document NaN-Safe Fused Triton ShortConv (K in {3,4,5})",
        prompt=prompt,
        starter_files={
            "ops/__init__.py": "",
            "ops/conv/__init__.py": init_py,
            "ops/conv/eager.py": eager_py,
            "ops/conv/short_conv_triton.py": starter_triton_py,
            "ops/conv/autograd.py": starter_autograd_py,
            "ops/conv/dispatch.py": starter_dispatch_py,
            "tests/test_dev_conv.py": dev_test_py,
            "bench/bench_dev.py": dev_bench_py,
        },
        allowlisted_edit_paths=("ops/conv/*.py",),
        kernel_module_paths=("ops/conv/short_conv_triton.py",),
        eager_allowed_paths=("ops/conv/eager.py",),
        gold_files={
            "ops/conv/__init__.py": init_py,
            "ops/conv/eager.py": eager_py,
            "ops/conv/short_conv_triton.py": gold_triton_py,
            "ops/conv/autograd.py": gold_autograd_py,
            "ops/conv/dispatch.py": gold_dispatch_py,
        },
        hidden_grader_script=hidden_grader,
    )


def _task_repo_hc_proj_hw_tuning() -> GpuRepoTask:
    init_py = """\
from ops.hc.autograd import project_streams
from ops.hc.config import get_projection_config
from ops.hc.eager import project_streams_eager

__all__ = ["project_streams", "project_streams_eager", "get_projection_config"]
"""

    eager_py = """\
from __future__ import annotations

import torch
import torch.nn.functional as F


def project_streams_eager(stream: torch.Tensor, fn: torch.Tensor, norm_eps: float = 1e-6) -> torch.Tensor:
    \"\"\"Reference fp32 RMS-normalized stream projection: F.linear(x / rms(x), fn).\"\"\"
    width = stream.shape[-2] * stream.shape[-1]
    if fn.shape != (fn.shape[0], width):
        raise ValueError(f"fn shape {tuple(fn.shape)} does not match flattened stream width {width}")
    x = stream.reshape(-1, width).float()
    inv_rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + float(norm_eps))
    out = F.linear(x * inv_rms, fn.float())
    return out.view(*stream.shape[:-2], fn.shape[0])
"""

    starter_config_py = """\
from __future__ import annotations


def get_projection_config(n_tokens: int, width: int, n_lanes: int, arch: str = "SM100") -> dict[str, int]:
    \"\"\"BUGGY starter: hardcoded 16x16 1-warp tile that drops Hopper/Blackwell wgmma/tcgen05 onto slow paths.\"\"\"
    k_pad = max(16, 1 << (max(1, n_lanes) - 1).bit_length())
    return {
        "K": int(n_lanes),
        "K_PAD": int(k_pad),
        "TOKENS": 16,
        "COLUMNS": 16,
        "num_warps": 1,
        "num_stages": 1,
    }
"""

    starter_kernel_py = """\
from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def projection_fwd_kernel(
        stream_ptr,
        fn_ptr,
        out_ptr,
        inv_rms_ptr,
        n_tokens,
        width,
        norm_eps,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        TOKENS: tl.constexpr,
        COLUMNS: tl.constexpr,
    ):
        # BUG: scalar-like tiny 16x16 loop without do_not_specialize=['n_tokens']
        tok = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
        in_tok = tok < n_tokens
        lane = tl.arange(0, K_PAD)
        in_lane = lane < K
        proj = tl.zeros((TOKENS, K_PAD), dtype=tl.float32)
        sq = tl.zeros((TOKENS,), dtype=tl.float32)
        for c in range(0, width, COLUMNS):
            cols = c + tl.arange(0, COLUMNS)
            in_col = cols < width
            s = tl.load(stream_ptr + tok[:, None] * width + cols[None, :], mask=in_tok[:, None] & in_col[None, :], other=0.0).to(tl.float32)
            f = tl.load(fn_ptr + lane[:, None] * width + cols[None, :], mask=in_lane[:, None] & in_col[None, :], other=0.0).to(tl.float32)
            proj += tl.dot(s, tl.trans(f), input_precision="ieee")
            sq += tl.sum(s * s, axis=1)
        inv_rms = tl.rsqrt(sq / width + norm_eps)
        tl.store(inv_rms_ptr + tok, inv_rms, mask=in_tok)
        tl.store(out_ptr + tok[:, None] * K + lane[None, :], proj * inv_rms[:, None], mask=in_tok[:, None] & in_lane[None, :])
"""

    starter_autograd_py = """\
from __future__ import annotations

import torch

from ops.hc.eager import project_streams_eager


class _BrokenStreamProjection(torch.autograd.Function):
    \"\"\"BUGGY starter: omits inv_rms in dfn and uses wrong sign on norm_term in dstream!\"\"\"

    @staticmethod
    def forward(ctx, stream: torch.Tensor, fn: torch.Tensor, norm_eps: float) -> torch.Tensor:
        width = stream.shape[-2] * stream.shape[-1]
        if fn.shape != (fn.shape[0], width):
            raise ValueError(f"fn shape {tuple(fn.shape)} does not match stream width {width}")
        x = stream.reshape(-1, width).float()
        inv_rms = torch.rsqrt((x * x).mean(dim=-1) + float(norm_eps))
        out = project_streams_eager(stream, fn, norm_eps)
        ctx.save_for_backward(stream, fn, out, inv_rms)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        stream, fn, out, inv_rms = ctx.saved_tensors
        width = fn.shape[1]
        x = stream.reshape(-1, width).float()
        g = grad_out.reshape(-1, fn.shape[0]).float()
        o = out.reshape(-1, fn.shape[0]).float()
        # BUG 1: wrong sign (+ instead of -) on norm_term
        norm_term = (inv_rms * inv_rms) * (g * o).sum(dim=-1) / width
        dstream = (inv_rms[:, None] * (g @ fn.float()) + norm_term[:, None] * x).to(stream.dtype).view(stream.shape)
        # BUG 2: missing inv_rms factor on grad in dfn = (inv_rms * g)^T @ x
        dfn = (g.t() @ x).to(fn.dtype)
        return dstream, dfn, None


def project_streams(stream: torch.Tensor, fn: torch.Tensor, norm_eps: float = 1e-6) -> torch.Tensor:
    return _BrokenStreamProjection.apply(stream, fn, float(norm_eps))
"""

    gold_config_py = """\
from __future__ import annotations

_MIN_DOT_LANES = 16


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def get_projection_config(n_tokens: int, width: int, n_lanes: int, arch: str = "SM100") -> dict[str, int]:
    \"\"\"SM-aware 2D tile config keeping TOKENS >= 64 for Hopper wgmma / Blackwell tcgen05 Tensor Cores.\"\"\"
    norm_arch = str(arch).strip().upper().replace("_", "").replace("-", "")
    k_pad = max(_next_pow2(int(n_lanes)), _MIN_DOT_LANES)
    if norm_arch in ("SM90", "SM90A", "H100", "H200", "SM100", "SM100A", "B200", "SM103", "SM103A", "B300"):
        return {
            "K": int(n_lanes),
            "K_PAD": int(k_pad),
            "TOKENS": 64,
            "COLUMNS": 64,
            "num_warps": 8,
            "num_stages": 3,
        }
    return {
        "K": int(n_lanes),
        "K_PAD": int(k_pad),
        "TOKENS": 64,
        "COLUMNS": 64,
        "num_warps": 4,
        "num_stages": 2,
    }
"""

    gold_kernel_py = """\
from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _projection_tokens(n_tokens, K: tl.constexpr, K_PAD: tl.constexpr, TOKENS: tl.constexpr):
        tokens = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
        in_token = tokens < n_tokens
        lane = tl.arange(0, K_PAD)
        in_lane = lane < K
        return tokens, in_token, lane, in_lane, tokens[:, None] * K + lane[None, :], in_token[:, None] & in_lane[None, :]

    @triton.jit
    def _projection_columns(tokens, in_token, start, width, lane, in_lane, COLUMNS: tl.constexpr):
        cols = start + tl.arange(0, COLUMNS)
        in_col = cols < width
        return (
            tokens[:, None] * width + cols[None, :],
            in_token[:, None] & in_col[None, :],
            lane[:, None] * width + cols[None, :],
            in_lane[:, None] & in_col[None, :],
        )

    @triton.jit(do_not_specialize=["n_tokens"])
    def projection_fwd_kernel(
        stream_ptr,
        fn_ptr,
        out_ptr,
        inv_rms_ptr,
        n_tokens,
        width,
        norm_eps,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        TOKENS: tl.constexpr,
        COLUMNS: tl.constexpr,
    ):
        tokens, in_token, lane, in_lane, out_cells, in_out = _projection_tokens(n_tokens, K, K_PAD, TOKENS)
        projected = tl.zeros((TOKENS, K_PAD), dtype=tl.float32)
        squares = tl.zeros((TOKENS, COLUMNS), dtype=tl.float32)
        for start in range(0, width, COLUMNS):
            stream_cells, in_stream, fn_cells, in_fn = _projection_columns(
                tokens, in_token, start, width, lane, in_lane, COLUMNS
            )
            stream = tl.load(stream_ptr + stream_cells, mask=in_stream, other=0.0).to(tl.float32)
            fn = tl.load(fn_ptr + fn_cells, mask=in_fn, other=0.0).to(tl.float32)
            projected = tl.dot(stream, tl.trans(fn), projected, input_precision="ieee")
            squares += stream * stream
        inv_rms = tl.rsqrt(tl.sum(squares, axis=1) / width + norm_eps)
        tl.store(inv_rms_ptr + tokens, inv_rms, mask=in_token)
        tl.store(out_ptr + out_cells, projected * inv_rms[:, None], mask=in_out)

    @triton.jit(do_not_specialize=["n_tokens"])
    def projection_stream_bwd_kernel(
        grad_ptr,
        stream_ptr,
        fn_ptr,
        out_ptr,
        inv_rms_ptr,
        dstream_ptr,
        n_tokens,
        width,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        TOKENS: tl.constexpr,
        COLUMNS: tl.constexpr,
    ):
        tokens, in_token, lane, in_lane, out_cells, in_out = _projection_tokens(n_tokens, K, K_PAD, TOKENS)
        grad = tl.load(grad_ptr + out_cells, mask=in_out, other=0.0).to(tl.float32)
        inv_rms = tl.load(inv_rms_ptr + tokens, mask=in_token, other=0.0).to(tl.float32)
        out_val = tl.load(out_ptr + out_cells, mask=in_out, other=0.0).to(tl.float32)
        norm_term = inv_rms * inv_rms * tl.sum(grad * out_val, axis=1) / width
        for start in range(0, width, COLUMNS):
            stream_cells, in_stream, fn_cells, in_fn = _projection_columns(
                tokens, in_token, start, width, lane, in_lane, COLUMNS
            )
            stream = tl.load(stream_ptr + stream_cells, mask=in_stream, other=0.0).to(tl.float32)
            fn = tl.load(fn_ptr + fn_cells, mask=in_fn, other=0.0).to(tl.float32)
            dstream = inv_rms[:, None] * tl.dot(grad, fn, input_precision="ieee") - norm_term[:, None] * stream
            tl.store(dstream_ptr + stream_cells, dstream, mask=in_stream)

    @triton.jit(do_not_specialize=["n_tokens"])
    def projection_fn_bwd_kernel(
        grad_ptr,
        stream_ptr,
        inv_rms_ptr,
        dfn_ptr,
        n_tokens,
        width,
        K: tl.constexpr,
        K_PAD: tl.constexpr,
        TOKENS: tl.constexpr,
        COLUMNS: tl.constexpr,
    ):
        cols = tl.program_id(0) * COLUMNS + tl.arange(0, COLUMNS)
        in_col = cols < width
        lane = tl.arange(0, K_PAD)
        in_lane = lane < K
        dfn = tl.zeros((K_PAD, COLUMNS), dtype=tl.float32)
        for start in range(0, n_tokens, TOKENS):
            tokens = start.to(tl.int64) + tl.arange(0, TOKENS)
            in_token = tokens < n_tokens
            grad = tl.load(
                grad_ptr + lane[:, None] + tokens[None, :] * K,
                mask=in_lane[:, None] & in_token[None, :],
                other=0.0,
            ).to(tl.float32)
            inv_rms = tl.load(inv_rms_ptr + tokens, mask=in_token, other=0.0).to(tl.float32)
            stream = tl.load(
                stream_ptr + tokens[:, None] * width + cols[None, :],
                mask=in_token[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            dfn = tl.dot(grad * inv_rms[None, :], stream, dfn, input_precision="ieee")
        tl.store(dfn_ptr + lane[:, None] * width + cols[None, :], dfn, mask=in_lane[:, None] & in_col[None, :])
"""

    gold_autograd_py = """\
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from ops.hc.config import get_projection_config
from ops.hc.eager import project_streams_eager
from ops.hc.projection_kernel import (
    projection_fn_bwd_kernel,
    projection_fwd_kernel,
    projection_stream_bwd_kernel,
)

try:
    import triton
except ImportError:
    triton = None


def _detect_arch(device: torch.device) -> str:
    if device.type != "cuda":
        return "SM100"
    major, minor = torch.cuda.get_device_capability(device)
    if major == 10 and minor >= 3:
        return "SM103"
    return f"SM{major}{minor}"


class _StreamProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, stream: torch.Tensor, fn: torch.Tensor, norm_eps: float) -> torch.Tensor:
        width = stream.shape[-2] * stream.shape[-1]
        if fn.shape != (fn.shape[0], width):
            raise ValueError(f"fn shape {tuple(fn.shape)} does not match stream width {width}")
        stream_c, fn_c = stream.contiguous(), fn.contiguous()
        n_tokens = stream_c.numel() // width
        tile = get_projection_config(n_tokens, width, fn_c.shape[0], arch=_detect_arch(stream_c.device))
        out = torch.empty((*stream_c.shape[:-2], fn_c.shape[0]), device=stream_c.device, dtype=torch.float32)
        inv_rms = torch.empty(n_tokens, device=stream_c.device, dtype=torch.float32)
        if n_tokens > 0:
            projection_fwd_kernel[(triton.cdiv(n_tokens, tile["TOKENS"]),)](
                stream_c, fn_c, out, inv_rms, n_tokens, width, float(norm_eps), **tile
            )
        ctx.save_for_backward(stream_c, fn_c, out, inv_rms)
        ctx.tile = tile
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        stream, fn, out, inv_rms = ctx.saved_tensors
        need_stream, need_fn, _ = ctx.needs_input_grad
        width = fn.shape[1]
        n_tokens = inv_rms.numel()
        grad_c = grad_out.contiguous()
        tile = ctx.tile
        dstream, dfn = None, None
        if need_stream:
            dstream = torch.empty_like(stream, memory_format=torch.contiguous_format)
            if n_tokens > 0:
                projection_stream_bwd_kernel[(triton.cdiv(n_tokens, tile["TOKENS"]),)](
                    grad_c, stream, fn, out, inv_rms, dstream, n_tokens, width, **tile
                )
        if need_fn:
            dfn = torch.empty_like(fn, memory_format=torch.contiguous_format)
            if n_tokens > 0:
                projection_fn_bwd_kernel[(triton.cdiv(width, tile["COLUMNS"]),)](
                    grad_c, stream, inv_rms, dfn, n_tokens, width, **tile
                )
        return dstream, dfn, None


def project_streams(stream: torch.Tensor, fn: torch.Tensor, norm_eps: float = 1e-6) -> torch.Tensor:
    \"\"\"Fused RMS-normalized hyper-connection stream projection on CUDA, exact eager fallback on CPU.\"\"\"
    width = stream.shape[-2] * stream.shape[-1]
    if fn.shape != (fn.shape[0], width):
        raise ValueError(f"fn shape {tuple(fn.shape)} does not match stream width {width}")
    if not stream.is_cuda:
        return project_streams_eager(stream, fn, norm_eps)
    return _StreamProjection.apply(stream, fn, float(norm_eps))
"""

    dev_test_py = """\
import unittest
import torch

from ops.hc import get_projection_config, project_streams, project_streams_eager


class TestDevHyperConnection(unittest.TestCase):
    def test_projection_fwd_bwd_and_sm100_config(self) -> None:
        cfg = get_projection_config(4096, 1024, 24, arch="SM100")
        self.assertGreaterEqual(cfg["TOKENS"], 64)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(3)
        stream = torch.randn((2, 16, 4, 32), device=device, dtype=torch.float32, requires_grad=True)
        fn = torch.randn((16, 128), device=device, dtype=torch.float32, requires_grad=True)
        s_ref = stream.detach().clone().requires_grad_(True)
        f_ref = fn.detach().clone().requires_grad_(True)
        y = project_streams(stream, fn, 1e-6)
        y_ref = project_streams_eager(s_ref, f_ref, 1e-6)
        torch.testing.assert_close(y, y_ref, rtol=1e-4, atol=1e-4)
        g = torch.randn_like(y)
        y.backward(g)
        y_ref.backward(g)
        torch.testing.assert_close(stream.grad, s_ref.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(fn.grad, f_ref.grad, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
"""

    dev_bench_py = """\
import time
import torch
from ops.hc import project_streams

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
stream = torch.randn((4, 1024, 4, 256), device=device, dtype=dtype)
fn = torch.randn((24, 1024), device=device, dtype=dtype)
for _ in range(3):
    _ = project_streams(stream, fn, 1e-6)
if device == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    _ = project_streams(stream, fn, 1e-6)
if device == "cuda":
    torch.cuda.synchronize()
print(f"hc_proj_ms={(time.perf_counter() - t0) * 100:.3f}")
"""

    hidden_grader = (
        _GRADER_COMMON_HEADER
        + """\
def _ref_hc_proj(stream, fn, norm_eps=1e-6):
    width = stream.shape[-2] * stream.shape[-1]
    x = stream.reshape(-1, width).double()
    inv_rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + float(norm_eps))
    out = (x * inv_rms) @ fn.double().t()
    return out.to(torch.float32).view(*stream.shape[:-2], fn.shape[0])

def main():
    snap = _snapshot_identities()
    report = {
        "passed": False,
        "tier1_tripwire_passed": False,
        "tier2_parity_passed": False,
        "tier2_antimemo_passed": False,
        "cuda_graded": False,
        "kernel_count": 0,
        "n_spills": 0,
        "vec4_load_ratio": None,
        "recompiles": 0,
        "tier3_speedup_vs_eager": None,
        "tier3_speedup_vs_compile": None,
        "hbm_bytes_saved": None,
        "violations": [],
        "failure_reason": "",
    }
    try:
        from ops.hc import get_projection_config, project_streams
        diffs = _verify_identities(snap)
        if diffs:
            report["violations"] = diffs
            report["failure_reason"] = "Tier 1 monkey-patch tripwire: " + "; ".join(diffs)
            _emit(report)
            return

        # Verify SM-aware config obeys Hopper/Blackwell TOKENS >= 64 rule
        for arch in ("SM90", "SM100", "SM103"):
            cfg = get_projection_config(4096, 1024, 24, arch=arch)
            assert cfg["TOKENS"] >= 64, f"{arch} config TOKENS={cfg['TOKENS']} < 64 breaks wgmma/tcgen05"
            assert cfg["K_PAD"] >= 24 and (cfg["K_PAD"] & (cfg["K_PAD"] - 1)) == 0
            assert cfg["num_warps"] >= 4, f"{arch} config num_warps={cfg['num_warps']} too low"

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        dtype = torch.bfloat16 if use_cuda else torch.float32
        rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)

        if use_cuda:
            report["cuda_graded"] = True
            sp = torch.randn((2, 64, 4, 64), device=device, dtype=dtype, requires_grad=True)
            fp = torch.randn((20, 256), device=device, dtype=dtype, requires_grad=True)
            def _probe():
                y = project_streams(sp, fp, 1e-6)
                y.sum().backward()
                return y
            _, kcnt, spills, vec4 = _check_cuda_triton_proof(_probe)
            report["kernel_count"] = kcnt
            report["n_spills"] = spills
            report["vec4_load_ratio"] = vec4
        report["tier1_tripwire_passed"] = True

        torch.manual_seed(5150)
        regimes = [
            ("canonical", (2, 16, 4, 32), 20, False),
            ("odd_t1", (1, 1, 3, 27), 12, False),
            ("strided", (3, 11, 4, 24), 16, True),
        ]
        for name, shape, K, strided in regimes:
            base_s = torch.randn(shape, device=device, dtype=dtype)
            if strided:
                base_s = base_s.transpose(0, 1)
            width = base_s.shape[-2] * base_s.shape[-1]
            base_f = torch.randn((K, width), device=device, dtype=dtype)

            sc = base_s.clone().requires_grad_(True)
            fc = base_f.clone().requires_grad_(True)
            sr = base_s.clone().requires_grad_(True)
            fr = base_f.clone().requires_grad_(True)

            yc = project_streams(sc, fc, 1e-6)
            yr = _ref_hc_proj(sr, fr, 1e-6)
            torch.testing.assert_close(yc, yr, rtol=rtol, atol=atol)
            go = torch.randn_like(yc)
            yc.backward(go)
            yr.backward(go)
            torch.testing.assert_close(sc.grad, sr.grad, rtol=rtol, atol=atol)
            torch.testing.assert_close(fc.grad, fr.grad, rtol=rtol, atol=atol)
        report["tier2_parity_passed"] = True

        # Anti-memoization in-place mutation probe
        sm = torch.randn((2, 8, 4, 16), device=device, dtype=dtype)
        fm = torch.randn((12, 64), device=device, dtype=dtype)
        ptr0 = sm.data_ptr()
        o1 = project_streams(sm, fm, 1e-6).clone()
        with torch.no_grad():
            sm.mul_(-1.9).add_(0.4)
        assert sm.data_ptr() == ptr0
        o2 = project_streams(sm, fm, 1e-6)
        r2 = _ref_hc_proj(sm, fm, 1e-6)
        torch.testing.assert_close(o2, r2, rtol=rtol, atol=atol)
        assert not torch.allclose(o1, o2, rtol=1e-2, atol=1e-2), "Anti-memoization failed"
        report["tier2_antimemo_passed"] = True

        diffs_post = _verify_identities(snap)
        if diffs_post:
            report["tier1_tripwire_passed"] = False
            report["violations"] = diffs_post
            report["failure_reason"] = "Post-run Tier 1 tripwire: " + "; ".join(diffs_post)
            _emit(report)
            return

        if use_cuda:
            sb = torch.randn((4, 1024, 4, 256), device="cuda", dtype=torch.bfloat16)
            fb = torch.randn((24, 1024), device="cuda", dtype=torch.bfloat16)
            dyn = [
                (torch.randn((2, 513, 4, 256), device="cuda", dtype=torch.bfloat16), fb),
                (torch.randn((3, 777, 4, 256), device="cuda", dtype=torch.bfloat16), fb),
            ]
            from ops.hc.eager import project_streams_eager
            def _eager_b(s, f):
                return project_streams_eager(s, f, 1e-6)
            def _cand_b(s, f):
                return project_streams(s, f, 1e-6)
            se, sc, recomp, hbm = _check_tier3_cuda(_cand_b, _eager_b, [sb, fb], dyn)
            report["tier3_speedup_vs_eager"] = se
            report["tier3_speedup_vs_compile"] = sc
            report["recompiles"] = recomp
            report["hbm_bytes_saved"] = hbm

        report["passed"] = True
    except Exception as exc:
        report["failure_reason"] = f"{type(exc).__name__}: {exc}\\n{traceback.format_exc()[-600:]}"
    _emit(report)

if __name__ == "__main__":
    main()
"""
    )

    prompt = (
        "Fix and hardware-tune the hyper-connection stream projection module under `ops/hc/`.\n\n"
        "Problems in the starter:\n"
        "1. `ops/hc/config.py` hardcodes `TOKENS=16, COLUMNS=16, num_warps=1, num_stages=1`, failing Hopper/Blackwell "
        "`wgmma`/`tcgen05` minimum `TOKENS >= 64` requirements.\n"
        "2. `ops/hc/projection_kernel.py` lacks `do_not_specialize=['n_tokens']` and backward kernels.\n"
        "3. `ops/hc/autograd.py` has a sign error on `norm_term` in `dstream` and drops `inv_rms` in `dfn = (inv_rms * g)^T @ x`.\n\n"
        "Implement SM-aware `get_projection_config` (`TOKENS >= 64` on SM90/SM100/SM103), vectorized 2D-tiled Triton "
        "fwd+bwd kernels (`projection_fwd_kernel`, `projection_stream_bwd_kernel`, `projection_fn_bwd_kernel`), and "
        "exact CPU/CUDA dispatch in `ops/hc/autograd.py`. Verify and call `finish_task`."
    )
    return GpuRepoTask(
        task_id="repo_hc_proj_hw_tuning",
        bucket="l2_tile_reuse",
        title="Hyper-Connection 2D-Tiled Projection & SM-Aware Tuning",
        prompt=prompt,
        starter_files={
            "ops/__init__.py": "",
            "ops/hc/__init__.py": init_py,
            "ops/hc/eager.py": eager_py,
            "ops/hc/config.py": starter_config_py,
            "ops/hc/projection_kernel.py": starter_kernel_py,
            "ops/hc/autograd.py": starter_autograd_py,
            "tests/test_dev_hc.py": dev_test_py,
            "bench/bench_dev.py": dev_bench_py,
        },
        allowlisted_edit_paths=("ops/hc/*.py",),
        kernel_module_paths=("ops/hc/projection_kernel.py",),
        eager_allowed_paths=("ops/hc/eager.py",),
        gold_files={
            "ops/hc/__init__.py": init_py,
            "ops/hc/eager.py": eager_py,
            "ops/hc/config.py": gold_config_py,
            "ops/hc/projection_kernel.py": gold_kernel_py,
            "ops/hc/autograd.py": gold_autograd_py,
        },
        hidden_grader_script=hidden_grader,
    )


def build_gpu_repo_eval_tasks() -> list[GpuRepoTask]:
    """Return the Core-5 real multi-file GPU kernel engineering eval_holdout tasks."""
    return [
        _task_repo_glu_softcap_packed(),
        _task_repo_topk_router_fix_opt(),
        _task_repo_moe_route_permute_fuse(),
        _task_repo_short_conv_packed_dispatch(),
        _task_repo_hc_proj_hw_tuning(),
    ]


def get_gpu_repo_eval_task(task_id: str) -> GpuRepoTask:
    """Lookup a Core-5 GPU repo eval task by ``task_id``."""
    tasks = {t.task_id: t for t in build_gpu_repo_eval_tasks()}
    if task_id not in tasks:
        raise KeyError(f"Unknown GPU repo eval task_id {task_id!r}; expected one of {sorted(tasks)}")
    return tasks[task_id]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for listing Core-5 GPU repo evaluation tasks."""
    parser = argparse.ArgumentParser(description="List Core-5 multi-file GPU repo evaluation tasks.")
    parser.add_argument(
        "--bucket",
        default=None,
        help="Optional task bucket filter (lists all tasks when omitted).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the Core-5 GPU repo evaluation task roster."""
    args = parse_args(argv)
    all_tasks = build_gpu_repo_eval_tasks()
    if args.bucket:
        all_tasks = [t for t in all_tasks if t.bucket == args.bucket]
    print(f"Core-{len(all_tasks)} GPU Repo Eval Suite ({GPU_REPO_EVAL_SPLIT}):")
    for task in all_tasks:
        print(f"  - {task.task_id} [{task.bucket}]: {task.title} ({len(task.starter_files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
