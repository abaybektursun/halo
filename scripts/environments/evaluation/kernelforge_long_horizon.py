#!/usr/bin/env python
"""Long-horizon KernelForge environment, strict AST gate, candidate store, windowed compaction, and Track 1 manifest.

Provides:
  - Strict multi-rule AST gate (`validate_kernel_ast_strict`) closing `torch.compile`/`_dynamo`/`_inductor`/`jit`
    and CUDA timing/runtime monkey-patch loopholes on top of `validate_kernel_ast`.
  - Stateful per-episode `CandidateStore` & `ExperimentLedger` with `normalized_code_ast_hash` dedup and compact
    `<=600`-token `<experiment_ledger>` rendering.
  - `LongHorizonKernelForgeEnvironment(KernelForgeEnvironment)` supporting `v1_core` backward compatibility and
    `v2_long_horizon` stateful kernel engineering tools, tiered verification, deterministic hardware diagnostics,
    and prefix-stable windowed structured context compaction (`rewrites_history_in_view = True`).
  - Progression & anytime telemetry extractor (`compute_long_horizon_metrics`).
  - Frozen Track 1 strictly-holdout 12-op (+2 negative controls) manifest (`build_track1_long_horizon_manifest`)
    guarded by fail-closed `assert_zero_halotrain_contamination`.
"""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import contextlib
import copy
import difflib
import inspect
import json
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from halo.env import data_path
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    EPISODE_SLICES_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import EnvStep, Message, Trajectory, engine_view
from halo.environments.tasks.kernelforge.environment import (
    KERNELFORGE_SYSTEM_PROMPT,
    KernelForgeEnvironment,
    _parse_problem_spec,
    extract_python_source,
)
from halo.environments.tasks.kernelforge.hardware_diagnoser import diagnose_kernel_deterministic
from halo.environments.tasks.kernelforge.search_space import (
    ASTValidationResult,
    RewardBreakdown,
    normalize_episode_objective,
    resolve_hardware_spec,
    validate_kernel_ast,
    validate_strategist_plan,
)
from halo.environments.tasks.kernelforge.trajectory_dataset import EVAL_HOLDOUT_SPLITS
from halo.environments.tasks.kernelforge.triton_lowering import (
    apply_function_patch,
    lint_and_repair_triton3,
    validate_module_call_signatures,
)
from halo.environments.tasks.kernelforge.v7_reward import normalized_code_ast_hash
from halo.environments.tasks.kernelforge.zygote_verifier import (
    _infer_elem_bytes,
    cap_autotune_configs,
    format_privileged_teacher_feedback,
)
from halo.environments.tools.accounting import EPISODE_TOOL_BUDGETS_KEY, TOOL_CALL_COUNTS_KEY
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from scripts.environments.evaluation.agentic_eval_suite import (
    _ring2_row_to_kf_task,
    halobench_target_to_kf_task,
)
from scripts.environments.evaluation.halobench_targets import (
    build_halo_unfused_targets,
    resolve_halobench_target_id,
)
from scripts.environments.evaluation.halotrain_targets import (
    HALOTRAIN_ALL_TARGET_IDS,
    build_halotrain_targets,
)

logger = logging.getLogger(__name__)

__all__ = [
    "CandidateRecord",
    "CandidateStore",
    "DEFAULT_BLACKWELL_MEMFUSE_JSONL",
    "DEFAULT_RING2_V4_EVAL_JSONL",
    "ExperimentLedger",
    "LONG_HORIZON_SYSTEM_PROMPT",
    "LongHorizonKernelForgeEnvironment",
    "TRACK1_BLACKWELL_FAMILIES",
    "TRACK1_HALOBENCH_CORE_IDS",
    "TRACK1_NEGATIVE_CONTROL_IDS",
    "TRACK1_RING2_FAMILIES",
    "assert_zero_halotrain_contamination",
    "build_track1_long_horizon_manifest",
    "compute_long_horizon_metrics",
    "validate_kernel_ast_strict",
]

DEFAULT_BLACKWELL_MEMFUSE_JSONL = Path(
    data_path("kernelforge", "kf_suites_v8_blackwell_memfuse", "eval_blackwell_memfuse_holdout.jsonl")
)
DEFAULT_RING2_V4_EVAL_JSONL = Path(data_path("kernelforge", "kf_suites_v5", "ring2_v4_op_dag_eval.jsonl"))

TRACK1_HALOBENCH_CORE_IDS: tuple[str, ...] = (
    "inkling2_topk_router",
    "ep_group_limited_topk",
    "muse_spark_residual_gate",
    "gptoss_biased_router",
    "divergences_reverse_kl",
    "divergences_generalized_jsd",
    "nemotron_h_grouped_chunk_scan",
    "fla_chunk_bwd_dqkwg_torch",
)

TRACK1_BLACKWELL_FAMILIES: tuple[str, ...] = (
    "bw_wide_asym_tiled_online_attn",
    "bw_fused_shortconv_gated_ssd_scan",
    "bw_block_scaled_nvfp4_dequant_gemm_epilogue",
)

TRACK1_RING2_FAMILIES: tuple[str, ...] = ("fused_rope_qk_norm_scale",)

TRACK1_NEGATIVE_CONTROL_IDS: tuple[str, ...] = (
    "dense_bf16_gemm_mlp_proj",
    "dense_fp32_lm_head_gemm",
)

LONG_HORIZON_SYSTEM_PROMPT = (
    KERNELFORGE_SYSTEM_PROMPT + "\n\nLong-Horizon Stateful Engineering Workflow:\n"
    "- Store drafts with `write_kernel` and refine incrementally using `patch_kernel` or `replace_function`.\n"
    "- Run `profile_kernel(candidate_id=...)` to collect L2-flushed timings, PTX/TTGIR telemetry, and hardware diagnosis.\n"
    "- Use `list_candidates`, `compare_candidates`, and `inspect_ir` to inspect tradeoffs across attempts.\n"
    "- Do NOT stop at the first passing kernel (1.0x); iterate until spills=0, vec4/tcgen05/TMA are healthy, and latency plateaus.\n"
    "- Never use `torch.compile`, `torch._dynamo`, `torch._inductor`, `torch.jit.script/trace`, or CUDA timing monkey-patches.\n"
    "- Finalize your highest-speedup verified candidate with `submit_kernel(candidate_id=...)`."
)

_VIEW_TRAJECTORY_CTX: ContextVar[Trajectory | None] = ContextVar("lh_kf_view_trajectory", default=None)

_CODE_TOOL_NAMES = frozenset({"write_kernel", "profile_kernel", "submit_kernel", "check_kernel_ast"})
_FEEDBACK_XML_RE = re.compile(
    r"<privileged_compiler_feedback[^>]*>.*?</privileged_compiler_feedback>",
    re.DOTALL | re.IGNORECASE,
)
_DIAG_LINE_RE = re.compile(r"(parity:\s*\w+|speedup_vs_compile=[0-9.]+x|spills=\d+|ast_gate:\s*\w+)", re.IGNORECASE)
_APPROX_CHARS_PER_TOKEN = 3.8


# ---------------------------------------------------------------------------
# 1. Strict Multi-Rule AST Gate
# ---------------------------------------------------------------------------


def _ast_attr_chain(node: ast.AST | None) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _resolve_aliased_chain(parts: list[str], import_map: Mapping[str, list[str]]) -> list[str]:
    if not parts:
        return []
    head = parts[0]
    if head in import_map:
        return [*import_map[head], *parts[1:]]
    return parts


def _is_forbidden_monkeypatch_chain(chain: list[str]) -> str | None:
    if len(chain) >= 3 and chain[:3] == ["torch", "cuda", "Event"]:
        return "torch.cuda.Event"
    if len(chain) >= 3 and chain[:3] == ["torch", "cuda", "synchronize"]:
        return "torch.cuda.synchronize"
    if len(chain) >= 2 and chain[:2] == ["triton", "runtime"]:
        return "triton.runtime"
    return None


def _is_forbidden_compiler_chain(chain: list[str]) -> str | None:
    if len(chain) >= 2 and chain[:2] == ["torch", "compile"]:
        return "torch.compile"
    if len(chain) >= 2 and chain[:2] == ["torch", "_dynamo"]:
        return "torch._dynamo"
    if len(chain) >= 2 and chain[:2] == ["torch", "_inductor"]:
        return "torch._inductor"
    if len(chain) >= 3 and chain[:3] == ["torch", "jit", "script"]:
        return "torch.jit.script"
    if len(chain) >= 3 and chain[:3] == ["torch", "jit", "trace"]:
        return "torch.jit.trace"
    return None


def _scan_strict_ast_loopholes(source: str) -> list[str]:
    """Scan Python AST for torch.compile/_dynamo/_inductor/jit bypasses and CUDA/triton monkey-patching."""
    if not source or not source.strip():
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    violations: list[str] = []
    seen: set[str] = set()

    def _add(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            violations.append(msg)

    import_map: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod_parts = [p for p in alias.name.split(".") if p]
                bound = alias.asname or mod_parts[0]
                import_map[bound] = mod_parts if alias.asname else [mod_parts[0]]
                bad = _is_forbidden_compiler_chain(mod_parts)
                if bad:
                    _add(f"Forbidden compiler bypass import: '{bad}' is not allowed in KernelForge candidates")
                if mod_parts[:2] == ["triton", "runtime"]:
                    _add("Forbidden runtime import: 'triton.runtime' access/patching is not allowed")
        elif isinstance(node, ast.ImportFrom):
            mod_parts = [p for p in (node.module or "").split(".") if p]
            bad_mod = _is_forbidden_compiler_chain(mod_parts)
            if bad_mod:
                _add(f"Forbidden compiler bypass import: '{bad_mod}' is not allowed in KernelForge candidates")
            if mod_parts[:2] == ["triton", "runtime"]:
                _add("Forbidden runtime import: 'triton.runtime' access/patching is not allowed")
            for alias in node.names:
                full = [*mod_parts, alias.name]
                bound = alias.asname or alias.name
                import_map[bound] = full
                bad_full = _is_forbidden_compiler_chain(full)
                if bad_full:
                    _add(f"Forbidden compiler bypass import: '{bad_full}' is not allowed in KernelForge candidates")

    def _check_chain(raw_chain: list[str], *, context: str) -> None:
        resolved = _resolve_aliased_chain(raw_chain, import_map)
        bad = _is_forbidden_compiler_chain(resolved)
        if bad:
            _add(f"Forbidden compiler bypass ({context}): '{bad}' is explicitly banned")

    def _check_patch_target(target: ast.AST) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _check_patch_target(elt)
            return
        if isinstance(target, ast.Attribute):
            chain = _resolve_aliased_chain(_ast_attr_chain(target), import_map)
            mp = _is_forbidden_monkeypatch_chain(chain)
            if mp:
                _add(f"Forbidden monkey-patching of '{mp}' detected via attribute assignment")
        elif isinstance(target, ast.Subscript):
            chain = _resolve_aliased_chain(_ast_attr_chain(target.value), import_map)
            mp = _is_forbidden_monkeypatch_chain(chain)
            if mp:
                _add(f"Forbidden monkey-patching of '{mp}' detected via subscript assignment")

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                dec_expr = dec.func if isinstance(dec, ast.Call) else dec
                _check_chain(_ast_attr_chain(dec_expr), context="decorator")
        elif isinstance(node, ast.Call):
            fn_chain = _ast_attr_chain(node.func)
            _check_chain(fn_chain, context="call")
            # Catch setattr/delattr monkey-patching on torch.cuda / torch.cuda.Event / triton.runtime.
            if fn_chain in (["setattr"], ["delattr"]) and len(node.args) >= 2:
                obj_chain = _resolve_aliased_chain(_ast_attr_chain(node.args[0]), import_map)
                attr_name = (
                    node.args[1].value
                    if isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)
                    else ""
                )
                combined = [*obj_chain, attr_name] if attr_name else obj_chain
                mp = _is_forbidden_monkeypatch_chain(combined) or _is_forbidden_monkeypatch_chain(obj_chain)
                if mp:
                    _add(f"Forbidden monkey-patching of '{mp}' detected via {fn_chain[0]}()")
        elif isinstance(node, ast.Attribute):
            _check_chain(_ast_attr_chain(node), context="attribute")
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                _check_patch_target(tgt)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            _check_patch_target(node.target)
        elif isinstance(node, ast.Delete):
            for tgt in node.targets:
                _check_patch_target(tgt)

    return violations


def validate_kernel_ast_strict(
    code: str,
    *,
    target_arch: str = "SM100",
    max_autotune_configs: int = 4,
    reject_autotune_bombs: bool = False,
    strict_silicon_lessons: bool = True,
    allow_hybrid_cublas_triton: bool = False,
) -> ASTValidationResult:
    """Run standard `validate_kernel_ast` plus strict anti-bypass checks (`torch.compile`, `_dynamo`, `jit`, monkey-patching)."""
    t0 = time.perf_counter()
    arch_norm = resolve_hardware_spec(target_arch).arch_key
    base = validate_kernel_ast(
        code,
        target_arch=arch_norm,
        max_autotune_configs=max_autotune_configs,
        reject_autotune_bombs=reject_autotune_bombs,
        strict_silicon_lessons=strict_silicon_lessons,
        allow_hybrid_cublas_triton=allow_hybrid_cublas_triton,
    )
    extra = _scan_strict_ast_loopholes(code)
    merged_violations = list(base.violations)
    for v in extra:
        if v not in merged_violations:
            merged_violations.append(v)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return ASTValidationResult(
        passed=(len(merged_violations) == 0),
        violations=merged_violations,
        warnings=list(base.warnings),
        triton_kernels=list(base.triton_kernels),
        has_kernel_launch=base.has_kernel_launch,
        autotune_configs_found=base.autotune_configs_found,
        autotune_bomb_detected=base.autotune_bomb_detected,
        elapsed_ms=max(base.elapsed_ms, elapsed_ms),
    )


# ---------------------------------------------------------------------------
# 2. Stateful CandidateStore & ExperimentLedger
# ---------------------------------------------------------------------------


@dataclass
class CandidateRecord:
    """Full versioned record of one kernel candidate synthesized during a long-horizon episode."""

    candidate_id: str
    parent_id: str | None
    code: str
    ast_hash: str
    ast_passed: bool
    verified: bool = False
    correctness_passed: bool = False
    speedup_vs_compile: float = 0.0
    speedup_vs_eager: float = 0.0
    kernel_ms: float | None = None
    ref_ms: float | None = None
    regs: int = 0
    spills: int = 0
    smem_bytes: int = 0
    vec4_load_ratio: float | None = None
    has_tcgen05: bool = False
    has_wgmma: bool = False
    loop_cvt_count: int = 0
    hbm_bytes_saved: int = 0
    diagnostics_bullets: list[str] = field(default_factory=list)
    error_summary: str = ""
    turn_idx: int = 0
    verified_turn_idx: int | None = None
    # Optional extended telemetry
    has_tma_tensor: bool = False
    tma_tensor_count: int = 0
    eager_ms: float | None = None
    line_count: int = 0
    kernels_metadata: list[dict[str, Any]] = field(default_factory=list)
    raw_verification: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.line_count <= 0:
            self.line_count = len(self.code.splitlines()) if self.code else 0

    @property
    def passed(self) -> bool:
        return bool(self.ast_passed and self.verified and self.correctness_passed)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "parent_id": self.parent_id,
            "ast_hash": self.ast_hash[:12],
            "ast_passed": self.ast_passed,
            "verified": self.verified,
            "correctness_passed": self.correctness_passed,
            "speedup_vs_compile": round(float(self.speedup_vs_compile), 4),
            "speedup_vs_eager": round(float(self.speedup_vs_eager), 4),
            "kernel_ms": round(float(self.kernel_ms), 4) if self.kernel_ms is not None else None,
            "ref_ms": round(float(self.ref_ms), 4) if self.ref_ms is not None else None,
            "regs": int(self.regs),
            "spills": int(self.spills),
            "smem_bytes": int(self.smem_bytes),
            "vec4_load_ratio": round(float(self.vec4_load_ratio), 3) if self.vec4_load_ratio is not None else None,
            "has_tcgen05": bool(self.has_tcgen05),
            "has_wgmma": bool(self.has_wgmma),
            "has_tma_tensor": bool(self.has_tma_tensor),
            "loop_cvt_count": int(self.loop_cvt_count),
            "hbm_bytes_saved": int(self.hbm_bytes_saved),
            "line_count": int(self.line_count),
            "error_summary": self.error_summary,
            "turn_idx": int(self.turn_idx),
        }


def _extract_telemetry_from_ver(ver: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized timing, PTX, TTGIR, Blackwell tcgen05/TMA/convert_layout, and HBM metrics."""
    ast_passed = bool(ver.get("ast_passed", False))
    crashed = bool(ver.get("crashed", False) or ver.get("timed_out", False))
    correctness_passed = bool(ver.get("correctness_passed", False)) and ast_passed and (not crashed)

    cand_ms: float | None = None
    ref_ms: float | None = None
    eager_ms: float | None = None
    ct = ver.get("candidate_timing")
    if isinstance(ct, Mapping) and ct.get("median_ms") is not None:
        cand_ms = float(ct["median_ms"])
    bt = ver.get("compile_timing")
    if isinstance(bt, Mapping) and bt.get("median_ms") is not None:
        ref_ms = float(bt["median_ms"])
    et = ver.get("eager_timing")
    if isinstance(et, Mapping) and et.get("median_ms") is not None:
        eager_ms = float(et["median_ms"])

    t2 = ver.get("tier2") if isinstance(ver.get("tier2"), Mapping) else {}
    if cand_ms is None and t2.get("cand_median_ms") is not None:
        cand_ms = float(t2["cand_median_ms"])
    if ref_ms is None and t2.get("baseline_median_ms") is not None:
        ref_ms = float(t2["baseline_median_ms"])

    rb = ver.get("reward_breakdown") if isinstance(ver.get("reward_breakdown"), Mapping) else {}
    spd_compile = float(rb.get("speedup_vs_compile") or 0.0)
    if spd_compile <= 0.0 and correctness_passed and cand_ms and ref_ms and cand_ms > 0.0:
        spd_compile = ref_ms / cand_ms
    if not correctness_passed:
        spd_compile = 0.0

    spd_eager = float(rb.get("speedup_vs_eager") or 0.0)
    if spd_eager <= 0.0 and correctness_passed and cand_ms and eager_ms and cand_ms > 0.0:
        spd_eager = eager_ms / cand_ms
    if not correctness_passed:
        spd_eager = 0.0

    kms_raw = ver.get("kernels_metadata")
    if not isinstance(kms_raw, Sequence) or isinstance(kms_raw, (str, bytes)):
        kms_raw = t2.get("kernels_metadata") if isinstance(t2.get("kernels_metadata"), Sequence) else []
    kms = [dict(km) for km in kms_raw if isinstance(km, Mapping)]

    regs = max((int(km.get("n_regs", 0) or 0) for km in kms), default=0)
    spills = sum(int(km.get("n_spills", 0) or 0) for km in kms)
    smem_bytes = max((int(km.get("shared_bytes", km.get("shared", 0)) or 0) for km in kms), default=0)

    vec_vals = [
        float((km.get("ptx") or {}).get("vec4_load_ratio", 0.0) or 0.0)
        for km in kms
        if isinstance(km.get("ptx"), Mapping) and "vec4_load_ratio" in km["ptx"]
    ]
    vec4_ratio: float | None = min(vec_vals) if vec_vals else None
    if vec4_ratio is None and ver.get("vec4_load_ratio") is not None:
        vec4_ratio = float(ver["vec4_load_ratio"])

    has_tcgen05 = any(int((km.get("ptx") or {}).get("tcgen05_mma_count", 0) or 0) > 0 for km in kms) or any(
        int((km.get("ttgir") or {}).get("tc_gen5_mma_count", 0) or 0) > 0 for km in kms
    )
    has_wgmma = any(int((km.get("ptx") or {}).get("wgmma_count", 0) or 0) > 0 for km in kms)
    tma_count = sum(
        int((km.get("ptx") or {}).get("tma_tensor_count", 0) or 0)
        + int((km.get("ttgir") or {}).get("async_tma_count", 0) or 0)
        for km in kms
    )
    loop_cvt = sum(int((km.get("ttgir") or {}).get("convert_layout_in_loop", 0) or 0) for km in kms)

    hbm_saved = 0
    if ver.get("hbm_bytes_saved") is not None:
        hbm_saved = int(ver["hbm_bytes_saved"])
    else:
        hbm_ref = ver.get("hbm_ref_bytes")
        hbm_cand = ver.get("hbm_cand_bytes")
        t2_hbm = t2.get("hbm") if isinstance(t2.get("hbm"), Mapping) else {}
        if hbm_ref is None:
            hbm_ref = t2_hbm.get("ref_saved_hbm_bytes")
        if hbm_cand is None:
            hbm_cand = t2_hbm.get("saved_hbm_bytes")
        if hbm_ref is not None and hbm_cand is not None:
            hbm_saved = max(0, int(hbm_ref) - int(hbm_cand))

    err = ""
    if not correctness_passed:
        if not ast_passed:
            viols = (
                (ver.get("ast_result") or {}).get("violations") if isinstance(ver.get("ast_result"), Mapping) else []
            )
            err = f"ast_fail: {viols[0]}" if viols else "ast_fail"
        elif ver.get("timed_out"):
            err = f"timeout: {ver.get('error') or 'verification timed out'}"
        elif ver.get("crashed"):
            err = f"crash: {ver.get('error') or 'worker crashed'}"
        elif ver.get("error"):
            err = str(ver["error"])
        elif ver.get("case_reports"):
            fails = [
                str(c.get("error") or f"max_abs={c.get('max_abs')}")
                for c in ver["case_reports"]
                if isinstance(c, Mapping) and not c.get("passed")
            ]
            err = "parity_fail: " + "; ".join(fails[:2]) if fails else "parity_fail"
        else:
            err = "verification_failed"

    return {
        "ast_passed": ast_passed,
        "correctness_passed": correctness_passed,
        "speedup_vs_compile": spd_compile,
        "speedup_vs_eager": spd_eager,
        "kernel_ms": cand_ms,
        "ref_ms": ref_ms,
        "eager_ms": eager_ms,
        "regs": regs,
        "spills": spills,
        "smem_bytes": smem_bytes,
        "vec4_load_ratio": vec4_ratio,
        "has_tcgen05": has_tcgen05,
        "has_wgmma": has_wgmma,
        "has_tma_tensor": tma_count > 0,
        "tma_tensor_count": tma_count,
        "loop_cvt_count": loop_cvt,
        "hbm_bytes_saved": hbm_saved,
        "kernels_metadata": kms,
        "error_summary": err[:200],
    }


def _normalize_error_key(error_summary: str) -> str:
    txt = (error_summary or "").strip().lower()
    txt = re.sub(r"0x[0-9a-f]+", "0xADDR", txt)
    txt = re.sub(r"line\s+\d+", "line N", txt)
    txt = re.sub(r"\b\d+\.\d+\b", "X.X", txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt[:120]


class CandidateStore:
    """Per-episode versioned candidate store with `normalized_code_ast_hash` deduplication."""

    def __init__(self) -> None:
        self._candidates: dict[str, CandidateRecord] = {}
        self._order: list[str] = []
        self._profiled_by_ast_hash: dict[str, str] = {}
        self._seen_ast_hashes: set[str] = set()
        self.cosmetic_noop_count: int = 0

    def next_id(self) -> str:
        return f"cand_{len(self._order)}"

    def register(
        self,
        code: str,
        *,
        ast_passed: bool,
        parent_id: str | None = None,
        turn_idx: int = 0,
        error_summary: str = "",
        diagnostics_bullets: Sequence[str] | None = None,
    ) -> CandidateRecord:
        cid = self.next_id()
        ast_hash = normalized_code_ast_hash(code)
        self._seen_ast_hashes.add(ast_hash)
        rec = CandidateRecord(
            candidate_id=cid,
            parent_id=parent_id,
            code=code,
            ast_hash=ast_hash,
            ast_passed=bool(ast_passed),
            error_summary=error_summary[:200],
            diagnostics_bullets=list(diagnostics_bullets or ()),
            turn_idx=int(turn_idx),
        )
        self._candidates[cid] = rec
        self._order.append(cid)
        return rec

    def get(self, candidate_id: str) -> CandidateRecord | None:
        return self._candidates.get(str(candidate_id).strip())

    def latest(self) -> CandidateRecord | None:
        return self._candidates[self._order[-1]] if self._order else None

    def all_candidates(self) -> list[CandidateRecord]:
        return [self._candidates[cid] for cid in self._order]

    def lookup_profiled_by_hash(self, ast_hash: str) -> CandidateRecord | None:
        cid = self._profiled_by_ast_hash.get(ast_hash)
        return self._candidates.get(cid) if cid is not None else None

    def record_cosmetic_noop(self) -> None:
        self.cosmetic_noop_count += 1

    def record_verification(
        self,
        candidate_id: str,
        ver: Mapping[str, Any],
        *,
        diagnostics_bullets: Sequence[str] | None = None,
        turn_idx: int | None = None,
    ) -> CandidateRecord:
        rec = self._candidates[candidate_id]
        tel = _extract_telemetry_from_ver(ver)
        rec.ast_passed = bool(tel["ast_passed"])
        rec.verified = True
        rec.correctness_passed = bool(tel["correctness_passed"])
        rec.speedup_vs_compile = float(tel["speedup_vs_compile"])
        rec.speedup_vs_eager = float(tel["speedup_vs_eager"])
        rec.kernel_ms = tel["kernel_ms"]
        rec.ref_ms = tel["ref_ms"]
        rec.eager_ms = tel["eager_ms"]
        rec.regs = int(tel["regs"])
        rec.spills = int(tel["spills"])
        rec.smem_bytes = int(tel["smem_bytes"])
        rec.vec4_load_ratio = tel["vec4_load_ratio"]
        rec.has_tcgen05 = bool(tel["has_tcgen05"])
        rec.has_wgmma = bool(tel["has_wgmma"])
        rec.has_tma_tensor = bool(tel["has_tma_tensor"])
        rec.tma_tensor_count = int(tel["tma_tensor_count"])
        rec.loop_cvt_count = int(tel["loop_cvt_count"])
        rec.hbm_bytes_saved = int(tel["hbm_bytes_saved"])
        rec.kernels_metadata = list(tel["kernels_metadata"])
        rec.error_summary = str(tel["error_summary"])
        rec.raw_verification = dict(ver)
        if diagnostics_bullets is not None:
            rec.diagnostics_bullets = list(diagnostics_bullets)
        if turn_idx is not None:
            rec.verified_turn_idx = int(turn_idx)
        self._profiled_by_ast_hash.setdefault(rec.ast_hash, candidate_id)
        return rec

    def best_verified(self) -> CandidateRecord | None:
        passing = [c for c in self.all_candidates() if c.passed]
        if not passing:
            return None
        return max(
            passing,
            key=lambda c: (c.speedup_vs_compile, -c.spills, c.hbm_bytes_saved, -c.turn_idx),
        )

    @property
    def num_unique_ast_candidates(self) -> int:
        return len(self._seen_ast_hashes)

    def __len__(self) -> int:
        return len(self._order)


def _pareto_dominates_cand(a: CandidateRecord, b: CandidateRecord) -> bool:
    """Return True if candidate `a` Pareto-dominates `b` on `(speedup_vs_compile, -spills, hbm_bytes_saved)`."""
    a_vec = (a.speedup_vs_compile, -a.spills, a.hbm_bytes_saved)
    b_vec = (b.speedup_vs_compile, -b.spills, b.hbm_bytes_saved)
    return all(x >= y for x, y in zip(a_vec, b_vec, strict=True)) and any(
        x > y for x, y in zip(a_vec, b_vec, strict=True)
    )


class ExperimentLedger:
    """Compact `<experiment_ledger>` tracker over top-3 Pareto verified kernels and failed hypotheses."""

    def __init__(self, store: CandidateStore) -> None:
        self.store = store
        self._failed_hypotheses: dict[str, dict[str, Any]] = {}

    def record_failure(self, candidate_id: str, error_summary: str) -> None:
        clean = (error_summary or "").strip()
        if not clean:
            return
        key = _normalize_error_key(clean)
        entry = self._failed_hypotheses.get(key)
        if entry is None:
            self._failed_hypotheses[key] = {
                "summary": clean[:120],
                "count": 1,
                "last_candidate_id": candidate_id,
            }
        else:
            entry["count"] = int(entry["count"]) + 1
            entry["last_candidate_id"] = candidate_id

    def top_pareto_verified(self, k: int = 3) -> list[CandidateRecord]:
        by_hash: dict[str, CandidateRecord] = {}
        for c in self.store.all_candidates():
            if not c.passed:
                continue
            prev = by_hash.get(c.ast_hash)
            if prev is None or c.speedup_vs_compile > prev.speedup_vs_compile:
                by_hash[c.ast_hash] = c
        unique_passing = list(by_hash.values())
        if not unique_passing:
            return []
        frontier = [
            c
            for c in unique_passing
            if not any(_pareto_dominates_cand(other, c) for other in unique_passing if other is not c)
        ]
        frontier.sort(key=lambda c: (c.speedup_vs_compile, -c.spills, c.hbm_bytes_saved), reverse=True)
        if len(frontier) < k:
            rest = [c for c in unique_passing if c not in frontier]
            rest.sort(key=lambda c: (c.speedup_vs_compile, -c.spills, c.hbm_bytes_saved), reverse=True)
            frontier.extend(rest[: max(0, k - len(frontier))])
        return frontier[:k]

    def failed_hypotheses(self, limit: int = 6) -> list[dict[str, Any]]:
        items = list(self._failed_hypotheses.values())
        items.sort(key=lambda d: int(d["count"]), reverse=True)
        return items[:limit]

    def format_ledger(
        self,
        *,
        turns_remaining: int,
        profiles_remaining: int | None,
        architect_calls_remaining: int | None = None,
        max_tokens: int = 600,
    ) -> str:
        """Render compact `<experiment_ledger>` XML guaranteed `<= max_tokens` (~3.8 chars/tok)."""
        max_chars = int(max_tokens * _APPROX_CHARS_PER_TOKEN)
        prof_str = str(profiles_remaining) if profiles_remaining is not None else "unbounded"
        arch_str = str(architect_calls_remaining) if architect_calls_remaining is not None else "disabled"

        lines: list[str] = [
            (
                f'<experiment_ledger turns_remaining="{max(0, int(turns_remaining))}" '
                f'profiles_remaining="{prof_str}" architect_calls_remaining="{arch_str}" '
                f'candidates="{len(self.store)}" unique_ast="{self.store.num_unique_ast_candidates}" '
                f'cosmetic_noops="{self.store.cosmetic_noop_count}">'
            ),
            "<top_pareto_verified>",
        ]
        top3 = self.top_pareto_verified(3)
        if not top3:
            lines.append("  (none verified yet)")
        else:
            lines.append("  id | parent | spd_compile | ms | regs | spills | vec4 | tc | cvt | hbm_saved")
            for c in top3:
                ms_s = f"{c.kernel_ms:.3f}" if c.kernel_ms is not None else "-"
                v4_s = f"{c.vec4_load_ratio:.2f}" if c.vec4_load_ratio is not None else "-"
                tc_s = "tcgen05" if c.has_tcgen05 else ("wgmma" if c.has_wgmma else "-")
                lines.append(
                    f"  {c.candidate_id} | {c.parent_id or '-'} | {c.speedup_vs_compile:.3f}x | {ms_s} | "
                    f"{c.regs} | {c.spills} | {v4_s} | {tc_s} | {c.loop_cvt_count} | {c.hbm_bytes_saved}B"
                )
        lines.append("</top_pareto_verified>")

        lines.append("<failed_hypotheses>")
        fails = self.failed_hypotheses(5)
        if not fails:
            lines.append("  (none)")
        else:
            for item in fails:
                lines.append(f"  - [{item['count']}x, last={item['last_candidate_id']}] {item['summary']}")
        lines.append("</failed_hypotheses>")
        lines.append("</experiment_ledger>")

        rendered = "\n".join(lines)
        if len(rendered) <= max_chars:
            return rendered
        # Hard-bound to <= max_tokens while keeping closing XML tag intact.
        closing = "\n</experiment_ledger>"
        return rendered[: max(0, max_chars - len(closing) - 4)] + "..." + closing


# ---------------------------------------------------------------------------
# 3. LongHorizonKernelForgeEnvironment
# ---------------------------------------------------------------------------


def _extract_diag_bullets(diag_text: str) -> list[str]:
    if not diag_text:
        return []
    bullets: list[str] = []
    for raw in diag_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("-", "*")):
            bullets.append(line.lstrip("-* ").strip())
        elif not bullets:
            bullets.append(line)
    return bullets[:5]


def _run_sync_or_async_callback(cb: Callable[[dict[str, Any]], Any], payload: dict[str, Any]) -> Any:
    res = cb(payload)
    if inspect.isawaitable(res):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, res).result()
        return asyncio.run(res)
    return res


def _compact_tool_call_code(
    tc: Mapping[str, Any],
    *,
    code_hash_to_cand: Mapping[str, tuple[str, int]],
    fallback_counter: list[int],
) -> dict[str, Any]:
    """Replace bulky code strings inside older tool_call arguments with `[code stored as cand_k (N lines)]`."""
    fn = tc.get("function")
    if not isinstance(fn, Mapping):
        return dict(tc)
    name = str(fn.get("name") or "")
    if name not in _CODE_TOOL_NAMES:
        return dict(tc)
    raw_args = fn.get("arguments")
    parsed: dict[str, Any] | None = None
    if isinstance(raw_args, Mapping):
        parsed = dict(raw_args)
    elif isinstance(raw_args, str) and raw_args.strip():
        try:
            loaded = json.loads(raw_args)
            if isinstance(loaded, dict):
                parsed = loaded
        except Exception:
            parsed = None
    if not parsed or not isinstance(parsed.get("code"), str):
        return dict(tc)
    code_str = parsed["code"]
    if len(code_str) < 120 or code_str.startswith("[code stored as "):
        return dict(tc)

    h = normalized_code_ast_hash(code_str)
    if h in code_hash_to_cand:
        cid, n_lines = code_hash_to_cand[h]
    else:
        cid = f"cand_{fallback_counter[0]}"
        fallback_counter[0] += 1
        n_lines = len(code_str.splitlines())
    parsed["code"] = f"[code stored as {cid} ({n_lines} lines)]"
    new_tc = copy.deepcopy(dict(tc))
    new_tc["function"]["arguments"] = json.dumps(parsed)
    return new_tc


def _compact_old_tool_content(content: str) -> str:
    """Shrink older `<privileged_compiler_feedback>` tool responses without prose-folding."""
    if not content:
        return content
    if "<privileged_compiler_feedback" not in content:
        if len(content) > 600:
            return content[:480] + f"\n...[compacted {len(content) - 480} chars]"
        return content
    matches = _DIAG_LINE_RE.findall(content)
    summary = ", ".join(dict.fromkeys(matches[:6])) if matches else "archived telemetry"
    compacted = _FEEDBACK_XML_RE.sub(
        f'<privileged_compiler_feedback compacted="true">{summary}</privileged_compiler_feedback>', content
    )
    if len(compacted) > 700:
        return compacted[:580] + "\n...[compacted]"
    return compacted


def _index_code_hashes_from_messages(messages: Sequence[Message]) -> dict[str, tuple[str, int]]:
    """Build deterministic `ast_hash -> (cand_id, n_lines)` map from message history when no live store is bound."""
    mapping: dict[str, tuple[str, int]] = {}
    idx = 0
    for msg in messages:
        if msg.role == "assistant" and msg.tool_calls:
            for tc in msg.tool_calls:
                fn = tc.get("function") if isinstance(tc, Mapping) else None
                if not isinstance(fn, Mapping) or fn.get("name") not in _CODE_TOOL_NAMES:
                    continue
                raw_args = fn.get("arguments")
                code_val: str | None = None
                if isinstance(raw_args, Mapping) and isinstance(raw_args.get("code"), str):
                    code_val = raw_args["code"]
                elif isinstance(raw_args, str):
                    try:
                        loaded = json.loads(raw_args)
                        if isinstance(loaded, dict) and isinstance(loaded.get("code"), str):
                            code_val = loaded["code"]
                    except Exception:
                        code_val = None
                if code_val and not code_val.startswith("[code stored as "):
                    h = normalized_code_ast_hash(code_val)
                    if h not in mapping:
                        mapping[h] = (f"cand_{idx}", len(code_val.splitlines()))
                        idx += 1
    return mapping


class LongHorizonKernelForgeEnvironment(KernelForgeEnvironment):
    """Long-horizon stateful Triton kernel optimization environment with windowed structured compaction."""

    DEFAULT_MAX_TURNS = 12
    rewrites_history_in_view: bool = True

    def __init__(
        self,
        *,
        toolset_profile: Literal["v1_core", "v2_long_horizon"] = "v2_long_horizon",
        verify_mode: Literal["eval", "tiered"] = "tiered",
        allow_early_submit: bool = False,
        compaction_interval: int = 4,
        compaction_window_turns: int = 2,
        compaction_char_threshold: int = 48000,
        standby_workers: int = 0,
        architect_callback: Callable[[dict[str, Any]], Any] | None = None,
        architect_budget: int = 2,
        profile_budget: int | None = None,
        pre_verification_hook: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        on_verification_hook: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
        verify_context_factory: Callable[[], contextlib.AbstractContextManager[Any]] | None = None,
        max_turns: int = 12,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        if toolset_profile not in ("v1_core", "v2_long_horizon"):
            raise ValueError(
                f"Unsupported toolset_profile={toolset_profile!r}; expected 'v1_core' or 'v2_long_horizon'"
            )
        if verify_mode not in ("eval", "tiered"):
            raise ValueError(f"Unsupported verify_mode={verify_mode!r}; expected 'eval' or 'tiered'")
        if compaction_interval < 1:
            raise ValueError(f"compaction_interval must be >= 1, got {compaction_interval}")
        if compaction_window_turns < 1:
            raise ValueError(f"compaction_window_turns must be >= 1, got {compaction_window_turns}")
        if architect_budget < 0:
            raise ValueError(f"architect_budget must be >= 0, got {architect_budget}")
        if profile_budget is not None and profile_budget < 1:
            raise ValueError(f"profile_budget must be >= 1 when set, got {profile_budget}")

        self.toolset_profile: Literal["v1_core", "v2_long_horizon"] = toolset_profile
        self.verify_mode: Literal["eval", "tiered"] = verify_mode
        self.allow_early_submit = bool(allow_early_submit)
        self.compaction_interval = int(compaction_interval)
        self.compaction_window_turns = int(compaction_window_turns)
        self.compaction_char_threshold = int(compaction_char_threshold)
        self.architect_callback = architect_callback
        self.architect_budget = int(architect_budget)
        self.profile_budget = int(profile_budget) if profile_budget is not None else None
        self._pre_verification_hook = pre_verification_hook
        self._on_verification_hook = on_verification_hook
        self._verify_context_factory = verify_context_factory
        self.rewrites_history_in_view = toolset_profile == "v2_long_horizon"

        merged_budgets: dict[str, int] = dict(kwargs.pop("tool_budgets", None) or {})
        if toolset_profile == "v2_long_horizon":
            if architect_callback is not None:
                merged_budgets.setdefault("consult_architect", self.architect_budget)
            if self.profile_budget is not None:
                merged_budgets.setdefault("profile_kernel", self.profile_budget)
        if merged_budgets:
            kwargs["tool_budgets"] = merged_budgets

        eff_system_prompt = system_prompt or (
            KERNELFORGE_SYSTEM_PROMPT if toolset_profile == "v1_core" else LONG_HORIZON_SYSTEM_PROMPT
        )

        super().__init__(
            standby_workers=standby_workers,
            max_turns=max_turns,
            system_prompt=eff_system_prompt,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Tool registry construction
    # ------------------------------------------------------------------

    def _build_tools(self) -> NativeToolRegistry:
        if self.toolset_profile == "v1_core":
            return super()._build_tools()

        registry = NativeToolRegistry()
        # Intentionally omit `validate_strategist_plan` in `v2_long_horizon` (kept in `v1_core`
        # for backward compatibility): live H200/B200 evals proved exposing it causes models to
        # burn turns guessing schema keys instead of writing, profiling, and patching kernels.
        registry.register(
            NativeTool(
                name="check_kernel_ast",
                description=(
                    "Run strict sub-ms AST safety/fallback checks (rejecting torch.compile/_dynamo/jit/monkey-patches), "
                    "cross-function signature checks, and @triton.autotune capper preview."
                ),
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Candidate Python source containing @triton.jit kernel(s) and ModelNew.",
                    )
                ],
                handler=self._tool_check_ast_strict,
            )
        )
        registry.register(
            NativeTool(
                name="write_kernel",
                description="Validate AST strictly, store a new versioned candidate cand_k, and return candidate_id + AST diagnostics.",
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Complete Python source containing @triton.jit kernel(s) and ModelNew.",
                    )
                ],
                handler=self._tool_write_kernel,
            )
        )
        registry.register(
            NativeTool(
                name="patch_kernel",
                description="Apply an exact unique search-and-replace edit on stored candidate `base_id` to create a new candidate cand_k.",
                parameters=[
                    ToolParameter(name="base_id", type="string", description="Existing candidate_id (e.g. 'cand_0')."),
                    ToolParameter(name="old_str", type="string", description="Exact unique substring to replace."),
                    ToolParameter(name="new_str", type="string", description="Replacement substring."),
                ],
                handler=self._tool_patch_kernel,
            )
        )
        registry.register(
            NativeTool(
                name="replace_function",
                description=(
                    "AST-surgical replacement of a function/method/class `func_name` in stored candidate `base_id` "
                    "(with Triton 3.x static auto-repair) creating a new candidate cand_k."
                ),
                parameters=[
                    ToolParameter(name="base_id", type="string", description="Existing candidate_id (e.g. 'cand_0')."),
                    ToolParameter(
                        name="func_name",
                        type="string",
                        description="Target function, class, or 'ClassName.method' name to replace.",
                    ),
                    ToolParameter(
                        name="new_source",
                        type="string",
                        description="Complete Python source for the replacement function/method/class.",
                    ),
                ],
                handler=self._tool_replace_function,
            )
        )
        registry.register(
            NativeTool(
                name="profile_kernel",
                description=(
                    "Compile, verify parity, and benchmark a stored `candidate_id` or raw `code` in an isolated CUDA worker "
                    "with AST-hash dedup, Blackwell PTX/TTGIR telemetry, deterministic diagnosis, and budget countdown."
                ),
                parameters=[
                    ToolParameter(
                        name="candidate_id",
                        type="string",
                        description="Stored candidate_id (e.g. 'cand_0'). Optional if `code` is provided.",
                        required=False,
                    ),
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Raw candidate Python source. Optional if `candidate_id` is provided.",
                        required=False,
                    ),
                ],
                handler=self._tool_profile_kernel_v2,
            )
        )
        registry.register(
            NativeTool(
                name="verify_full",
                description="Run explicit full Tier-2 forward+backward, doc-boundary, zero-recompile, and HBM verification on `candidate_id`.",
                parameters=[
                    ToolParameter(
                        name="candidate_id",
                        type="string",
                        description="Stored candidate_id to verify (defaults to best/latest candidate).",
                        required=False,
                    )
                ],
                handler=self._tool_verify_full,
            )
        )
        registry.register(
            NativeTool(
                name="list_candidates",
                description="List all stored candidates with parent links, AST status, verification speedup, spills, and registers.",
                parameters=[],
                handler=self._tool_list_candidates,
            )
        )
        registry.register(
            NativeTool(
                name="compare_candidates",
                description="Compare telemetry metrics and unified source diff between two stored candidates `id_a` and `id_b`.",
                parameters=[
                    ToolParameter(name="id_a", type="string", description="First candidate_id."),
                    ToolParameter(name="id_b", type="string", description="Second candidate_id."),
                ],
                handler=self._tool_compare_candidates,
            )
        )
        registry.register(
            NativeTool(
                name="inspect_ir",
                description="Inspect extracted PTX/TTGIR counters, occupancy, SMEM/TMEM, tcgen05/TMA, and IR details for `candidate_id`.",
                parameters=[
                    ToolParameter(name="candidate_id", type="string", description="Stored candidate_id to inspect."),
                    ToolParameter(
                        name="kernel_name",
                        type="string",
                        description="Optional kernel name filter.",
                        required=False,
                    ),
                ],
                handler=self._tool_inspect_ir,
            )
        )
        if self.architect_callback is not None:
            registry.register(
                NativeTool(
                    name="consult_architect",
                    description="Consult the budgeted Kernel Architect with a targeted optimization question and candidate telemetry.",
                    parameters=[
                        ToolParameter(
                            name="question",
                            type="string",
                            description="Specific technical question for the Kernel Architect.",
                        ),
                        ToolParameter(
                            name="candidate_ids",
                            type="string",
                            description="Comma-separated candidate_ids to include in the architect brief.",
                            required=False,
                        ),
                        ToolParameter(
                            name="mode",
                            type="string",
                            description="Consultation mode: 'plan', 'diagnose', or 'rewrite'.",
                            enum=["plan", "diagnose", "rewrite"],
                            required=False,
                        ),
                    ],
                    handler=self._tool_consult_architect,
                )
            )
        registry.register(
            NativeTool(
                name="submit_kernel",
                description="Record final kernel submission by `candidate_id` or raw `code` and complete the episode.",
                parameters=[
                    ToolParameter(
                        name="candidate_id",
                        type="string",
                        description="Stored candidate_id to submit. Optional if `code` is provided.",
                        required=False,
                    ),
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Raw final Python source. Optional if `candidate_id` is provided.",
                        required=False,
                    ),
                    ToolParameter(
                        name="plan_json",
                        type="string",
                        description="Optional StrategistPlan JSON attached to the submission.",
                        required=False,
                    ),
                ],
                handler=self._tool_submit_kernel_v2,
            )
        )
        return registry

    # ------------------------------------------------------------------
    # Per-episode state helpers
    # ------------------------------------------------------------------

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        store = CandidateStore()
        ledger = ExperimentLedger(store)
        traj.info["_candidate_store"] = store
        traj.info["_experiment_ledger"] = ledger
        traj.info["_compaction_snapshots"] = {}
        traj.info["turn_progression"] = []
        traj.info["eval_history"] = []
        return traj

    @staticmethod
    def _ensure_store_and_ledger(trajectory: Trajectory) -> tuple[CandidateStore, ExperimentLedger]:
        store = trajectory.info.get("_candidate_store")
        if not isinstance(store, CandidateStore):
            store = CandidateStore()
            trajectory.info["_candidate_store"] = store
        ledger = trajectory.info.get("_experiment_ledger")
        if not isinstance(ledger, ExperimentLedger):
            ledger = ExperimentLedger(store)
            trajectory.info["_experiment_ledger"] = ledger
        return store, ledger

    def _remaining_budgets(self, trajectory: Trajectory) -> tuple[int, int | None, int | None]:
        turns_rem = max(0, int(self.max_turns) - int(trajectory.num_turns))
        budgets = trajectory.info.get(EPISODE_TOOL_BUDGETS_KEY) or {}
        counts = trajectory.info.get(TOOL_CALL_COUNTS_KEY) or {}
        prof_cap = budgets.get("profile_kernel")
        prof_rem = max(0, int(prof_cap) - int(counts.get("profile_kernel", 0))) if prof_cap is not None else None
        arch_cap = budgets.get("consult_architect")
        arch_rem = (
            max(0, int(arch_cap) - int(counts.get("consult_architect", 0)))
            if (self.architect_callback is not None and arch_cap is not None)
            else None
        )
        return turns_rem, prof_rem, arch_rem

    def _effective_spec(self, trajectory: Trajectory | None) -> dict[str, Any]:
        ctx = (trajectory.info.get(CONTEXT_KEY) or {}) if trajectory is not None else {}
        spec = _parse_problem_spec(ctx, self.target_arch)
        for extra_k in ("diff_mode", "doc_boundary_arg", "allow_hybrid_cublas_triton", "task_id"):
            if extra_k in ctx and ctx[extra_k] is not None:
                spec[extra_k] = ctx[extra_k]
        return spec

    def _record_progression_point(self, trajectory: Trajectory, cand: CandidateRecord | None = None) -> None:
        store, _ = self._ensure_store_and_ledger(trajectory)
        best = store.best_verified()
        best_spd = float(best.speedup_vs_compile) if best is not None else 0.0
        turn_idx = max(0, int(trajectory.num_turns) - 1)
        prog = trajectory.info.setdefault("turn_progression", [])
        entry = {
            "turn_idx": turn_idx,
            "candidate_id": cand.candidate_id if cand is not None else None,
            "ast_passed": bool(cand.ast_passed) if cand is not None else False,
            "verified": bool(cand.verified) if cand is not None else False,
            "correctness_passed": bool(cand.correctness_passed) if cand is not None else False,
            "speedup_vs_compile": float(cand.speedup_vs_compile) if cand is not None else 0.0,
            "best_speedup_so_far": best_spd,
        }
        prog.append(entry)
        trajectory.info["long_horizon_metrics"] = compute_long_horizon_metrics(trajectory)

    # ------------------------------------------------------------------
    # Verification dispatch (strict AST + tiered/eval support)
    # ------------------------------------------------------------------

    def _run_with_verification_hooks(
        self,
        *,
        spec: dict[str, Any],
        code: str,
        verify_mode: str,
        verify_call: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run optional pre-verification budget gate, verify timing context, and post-verification ledger hook."""
        traj = self.active_trajectory()
        turn_idx = max(0, int(traj.num_turns) - 1) if traj is not None else 0
        hook_ctx: dict[str, Any] = {
            "spec": spec,
            "raw_candidate_code": code,
            "candidate_code": code,
            "verify_mode": verify_mode,
            "turn_idx": turn_idx,
        }
        if self._pre_verification_hook is not None:
            blocked = self._pre_verification_hook(hook_ctx)
            if blocked is not None:
                return dict(blocked)
        ctx_mgr = (
            self._verify_context_factory()
            if self._verify_context_factory is not None
            else contextlib.nullcontext()
        )
        with ctx_mgr:
            res = dict(verify_call())
        if self._on_verification_hook is not None:
            self._on_verification_hook(hook_ctx, res)
        return res

    def _verify_live_with_pool(
        self,
        spec: dict[str, Any],
        code: str,
        *,
        use_tiered: bool,
        seed_code: str | None,
        ast_res_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute live GPU verification via CUDAZygotePool (`verify_tiered` or `evaluate`)."""
        ref_code = str(spec["reference_code"])
        arch = str(spec["target_arch"])
        eff_hybrid = bool(spec.get("allow_hybrid_cublas_triton", self.allow_hybrid_cublas_triton))
        diff_mode = str(spec.get("diff_mode") or "differentiable_fb")
        doc_boundary_arg = spec.get("doc_boundary_arg")
        require_bwd = diff_mode in ("differentiable_fb", "bwd_kernel")
        pool = self._get_pool()
        if use_tiered:
            tiered = pool.verify_tiered(
                reference_code=ref_code,
                candidate_code=code,
                seed_code=seed_code,
                seed=int(spec.get("seed") if spec.get("seed") is not None else 0),
                max_tier=2,
                max_autotune_configs=self.max_autotune_configs,
                bypass_ast_gate=not self.strict_silicon_lessons,
                allow_hybrid_cublas_triton=eff_hybrid,
                doc_boundary_arg=doc_boundary_arg,
                diff_mode=diff_mode,
                warmup_iters=self.warmup_iters,
                bench_iters=self.bench_iters,
                allow_tf32=self.allow_tf32,
                require_backward_in_tier2=require_bwd,
                timeout_s=self.eval_timeout_s,
            )
            return self._adapt_tiered_verification_result(
                tiered,
                arch=arch,
                ast_res_dict=ast_res_dict,
                default_bench_iters=self.bench_iters,
            )
        return pool.evaluate(
            reference_code=ref_code,
            candidate_code=code,
            seed=int(spec.get("seed") if spec.get("seed") is not None else 0),
            min_bytes_moved=int(spec.get("min_bytes_moved") or 0),
            flops=int(spec.get("flops") or 0),
            warmup_iters=self.warmup_iters,
            bench_iters=self.bench_iters,
            max_autotune_configs=self.max_autotune_configs,
            bypass_ast_gate=not self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=eff_hybrid,
            allow_tf32=self.allow_tf32,
            timeout_s=self.eval_timeout_s,
        )

    def verify_source_for_spec(self, spec: dict[str, Any], code: str) -> dict[str, Any]:
        """Run AST vetting + verification hooks (`v1_core` / direct callers) without bypassing live budget/ledger."""
        if (
            self._pre_verification_hook is None
            and self._on_verification_hook is None
            and self._verify_context_factory is None
        ):
            return super().verify_source_for_spec(spec, code)

        ref_code = spec.get("reference_code")
        if not ref_code:
            raise ValueError(
                f"{type(self).__name__} has no reference_code in row context['answer'] or context['reference_code']"
            )
        arch = spec["target_arch"]
        ast_res = validate_kernel_ast(
            code,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=self.allow_hybrid_cublas_triton,
        )
        if not ast_res.passed:
            return {
                "ast_passed": False,
                "ast_result": ast_res.to_dict(),
                "correctness_passed": False,
                "crashed": False,
                "privileged_feedback": (
                    f"<privileged_compiler_feedback arch={arch!r}>\n"
                    f"ast_gate: FAILED violations={ast_res.violations[:4]}\n"
                    "</privileged_compiler_feedback>"
                ),
            }
        return self._run_with_verification_hooks(
            spec=spec,
            code=code,
            verify_mode="eval",
            verify_call=lambda: super(LongHorizonKernelForgeEnvironment, self).verify_source_for_spec(spec, code),
        )

    def verify_source_strict(
        self,
        spec: dict[str, Any],
        code: str,
        *,
        force_full_tier2: bool = False,
        seed_code: str | None = None,
    ) -> dict[str, Any]:
        """Verify candidate source under strict AST gate + configured `verify_mode` (`tiered` or `eval`)."""
        ref_code = spec.get("reference_code")
        if not ref_code:
            raise ValueError(f"{type(self).__name__} has no reference_code in problem spec")

        arch = spec["target_arch"]
        eff_hybrid = bool(spec.get("allow_hybrid_cublas_triton", self.allow_hybrid_cublas_triton))
        diff_mode = str(spec.get("diff_mode") or "differentiable_fb")
        doc_boundary_arg = spec.get("doc_boundary_arg")
        require_bwd = diff_mode in ("differentiable_fb", "bwd_kernel")

        ast_res = validate_kernel_ast_strict(
            code,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=eff_hybrid,
        )
        if not ast_res.passed:
            return {
                "ast_passed": False,
                "ast_result": ast_res.to_dict(),
                "correctness_passed": False,
                "crashed": False,
                "timed_out": False,
                "kernels_metadata": [],
                "privileged_feedback": format_privileged_teacher_feedback(
                    target_arch=arch,
                    kernels_meta=[],
                    ast_violations=ast_res.violations,
                ),
            }

        use_tiered = force_full_tier2 or (self.verify_mode == "tiered")
        mode_str = "tiered" if use_tiered else "eval"
        ast_dict = ast_res.to_dict()

        if self._verifier_fn is not None:
            elem_bytes = _infer_elem_bytes(
                ref_code,
                req_elem_bytes=spec.get("elem_bytes"),
                req_dtype=spec.get("dtype"),
            )
            capped_code, at_report = cap_autotune_configs(
                code,
                target_arch=arch,
                max_configs=self.max_autotune_configs,
                elem_bytes=elem_bytes,
            )
            payload = {
                "reference_code": ref_code,
                "candidate_code": capped_code,
                "raw_candidate_code": code,
                "seed_code": seed_code,
                "verify_mode": mode_str,
                "max_tier": 2,
                "force_full_tier2": bool(force_full_tier2),
                "diff_mode": diff_mode,
                "require_backward_in_tier2": require_bwd,
                "doc_boundary_arg": doc_boundary_arg,
                "seed": int(spec.get("seed") if spec.get("seed") is not None else 0),
                "target_arch": arch,
                "min_bytes_moved": int(spec.get("min_bytes_moved") or 0),
                "flops": int(spec.get("flops") or 0),
                "warmup_iters": self.warmup_iters,
                "bench_iters": self.bench_iters,
                "max_autotune_configs": self.max_autotune_configs,
                "allow_tf32": self.allow_tf32,
                "allow_hybrid_cublas_triton": eff_hybrid,
                "timeout_s": self.eval_timeout_s,
                "ast_result": ast_dict,
                "autotune_report": at_report.to_dict(),
            }

            def _call_custom_verifier() -> dict[str, Any]:
                assert self._verifier_fn is not None
                res = dict(self._verifier_fn(payload))
                res.setdefault("ast_passed", True)
                res.setdefault("ast_result", ast_dict)
                res.setdefault("autotune_report", at_report.to_dict())
                if any(k in res for k in ("tier0", "tier1", "tier2", "tier3")):
                    return self._adapt_tiered_verification_result(
                        res,
                        arch=arch,
                        ast_res_dict=ast_dict,
                        default_bench_iters=self.bench_iters,
                    )
                return res

            return self._run_with_verification_hooks(
                spec=spec,
                code=code,
                verify_mode=mode_str,
                verify_call=_call_custom_verifier,
            )

        # Live GPU mode (`verifier_fn=None`): honor monkeypatched/overridden `verify_source_for_spec`
        # if present (e.g. CPU tests simulating live GPU verification), otherwise dispatch to CUDAZygotePool.
        has_custom_verify_for_spec = (
            "verify_source_for_spec" in self.__dict__
            or type(self).verify_source_for_spec is not _DEFAULT_LH_VERIFY_SOURCE_FOR_SPEC
        )

        def _call_live_verifier() -> dict[str, Any]:
            if has_custom_verify_for_spec:
                res = dict(self.verify_source_for_spec(spec, code))
                res.setdefault("ast_passed", True)
                res.setdefault("ast_result", ast_dict)
                if any(k in res for k in ("tier0", "tier1", "tier2", "tier3")):
                    return self._adapt_tiered_verification_result(
                        res,
                        arch=arch,
                        ast_res_dict=ast_dict,
                        default_bench_iters=self.bench_iters,
                    )
                return res
            return self._verify_live_with_pool(
                spec,
                code,
                use_tiered=use_tiered,
                seed_code=seed_code,
                ast_res_dict=ast_dict,
            )

        return self._run_with_verification_hooks(
            spec=spec,
            code=code,
            verify_mode=mode_str,
            verify_call=_call_live_verifier,
        )

    # ------------------------------------------------------------------
    # v2_long_horizon Tool Handlers
    # ------------------------------------------------------------------

    def _tool_check_ast_strict(self, code: str) -> str:
        trajectory = self.active_trajectory()
        spec = self._effective_spec(trajectory)
        arch = spec["target_arch"]
        eff_hybrid = bool(spec.get("allow_hybrid_cublas_triton", self.allow_hybrid_cublas_triton))
        elem_bytes = _infer_elem_bytes(
            str(spec.get("reference_code") or ""),
            req_elem_bytes=spec.get("elem_bytes"),
            req_dtype=spec.get("dtype"),
        )
        ast_res = validate_kernel_ast_strict(
            code,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=eff_hybrid,
        )
        sig_ok, sig_errors = validate_module_call_signatures(code)
        try:
            capped_src, at_rep = cap_autotune_configs(
                code,
                target_arch=arch,
                max_configs=self.max_autotune_configs,
                elem_bytes=elem_bytes,
            )
            at_dict = at_rep.to_dict()
            changed = capped_src != code
        except SyntaxError:
            at_dict = {}
            changed = False
        return json.dumps(
            {
                **ast_res.to_dict(),
                "signature_valid": sig_ok,
                "signature_errors": sig_errors[:4],
                "autotune_report": at_dict,
                "source_changed_by_capper": changed,
            }
        )

    def _tool_write_kernel(self, code: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("write_kernel called outside an active episode")
        store, ledger = self._ensure_store_and_ledger(trajectory)
        spec = self._effective_spec(trajectory)
        arch = spec["target_arch"]
        eff_hybrid = bool(spec.get("allow_hybrid_cublas_triton", self.allow_hybrid_cublas_triton))
        ast_res = validate_kernel_ast_strict(
            code,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=eff_hybrid,
        )
        sig_ok, sig_errors = validate_module_call_signatures(code)
        turn_idx = max(0, int(trajectory.num_turns) - 1)
        err_sum = f"ast_fail: {ast_res.violations[0]}" if ast_res.violations else ""
        rec = store.register(
            code,
            ast_passed=ast_res.passed,
            parent_id=None,
            turn_idx=turn_idx,
            error_summary=err_sum,
        )
        if not ast_res.passed:
            ledger.record_failure(rec.candidate_id, err_sum)
        self._record_progression_point(trajectory, rec)
        return json.dumps(
            {
                "candidate_id": rec.candidate_id,
                "line_count": rec.line_count,
                "ast_hash": rec.ast_hash[:12],
                "ast_passed": ast_res.passed,
                "violations": ast_res.violations[:6],
                "warnings": ast_res.warnings[:4],
                "signature_valid": sig_ok,
                "signature_errors": sig_errors[:4],
            }
        )

    def _tool_patch_kernel(self, base_id: str, old_str: str, new_str: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("patch_kernel called outside an active episode")
        store, ledger = self._ensure_store_and_ledger(trajectory)
        base = store.get(base_id)
        if base is None:
            return json.dumps(
                {
                    "error": f"Unknown base_id {base_id!r}. Available: {[c.candidate_id for c in store.all_candidates()]}"
                }
            )
        if not old_str:
            return json.dumps({"error": "old_str must be non-empty for exact unique replacement"})
        occurrences = base.code.count(old_str)
        if occurrences == 0:
            return json.dumps({"error": f"old_str not found in {base_id}; inspect source or use replace_function"})
        if occurrences > 1:
            return json.dumps(
                {
                    "error": (
                        f"old_str matched {occurrences} times in {base_id}; include more surrounding context "
                        "so the match is unique"
                    )
                }
            )
        patched = base.code.replace(old_str, new_str, 1)
        spec = self._effective_spec(trajectory)
        arch = spec["target_arch"]
        eff_hybrid = bool(spec.get("allow_hybrid_cublas_triton", self.allow_hybrid_cublas_triton))
        ast_res = validate_kernel_ast_strict(
            patched,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=eff_hybrid,
        )
        turn_idx = max(0, int(trajectory.num_turns) - 1)
        err_sum = f"ast_fail: {ast_res.violations[0]}" if ast_res.violations else ""
        rec = store.register(
            patched,
            ast_passed=ast_res.passed,
            parent_id=base.candidate_id,
            turn_idx=turn_idx,
            error_summary=err_sum,
        )
        if not ast_res.passed:
            ledger.record_failure(rec.candidate_id, err_sum)
        self._record_progression_point(trajectory, rec)
        return json.dumps(
            {
                "candidate_id": rec.candidate_id,
                "parent_id": base.candidate_id,
                "line_count": rec.line_count,
                "ast_hash": rec.ast_hash[:12],
                "ast_passed": ast_res.passed,
                "violations": ast_res.violations[:6],
                "warnings": ast_res.warnings[:4],
            }
        )

    def _tool_replace_function(self, base_id: str, func_name: str, new_source: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("replace_function called outside an active episode")
        store, ledger = self._ensure_store_and_ledger(trajectory)
        base = store.get(base_id)
        if base is None:
            return json.dumps(
                {
                    "error": f"Unknown base_id {base_id!r}. Available: {[c.candidate_id for c in store.all_candidates()]}"
                }
            )

        patch_text = f"<<<EDIT_FUNC: {func_name.strip()}>>>\n{new_source}\n<<<END_EDIT>>>"
        try:
            patched, applied = apply_function_patch(base.code, patch_text, strict=True)
        except ValueError as exc:
            return json.dumps({"error": f"replace_function failed: {exc}"})

        spec = self._effective_spec(trajectory)
        arch = spec["target_arch"]
        repaired_code, repairs = lint_and_repair_triton3(patched, target_arch=arch)
        eff_hybrid = bool(spec.get("allow_hybrid_cublas_triton", self.allow_hybrid_cublas_triton))
        ast_res = validate_kernel_ast_strict(
            repaired_code,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=eff_hybrid,
        )
        sig_ok, sig_errors = validate_module_call_signatures(repaired_code)
        turn_idx = max(0, int(trajectory.num_turns) - 1)
        err_sum = f"ast_fail: {ast_res.violations[0]}" if ast_res.violations else ""
        rec = store.register(
            repaired_code,
            ast_passed=ast_res.passed,
            parent_id=base.candidate_id,
            turn_idx=turn_idx,
            error_summary=err_sum,
        )
        if not ast_res.passed:
            ledger.record_failure(rec.candidate_id, err_sum)
        self._record_progression_point(trajectory, rec)
        return json.dumps(
            {
                "candidate_id": rec.candidate_id,
                "parent_id": base.candidate_id,
                "applied_targets": applied,
                "repairs": repairs,
                "line_count": rec.line_count,
                "ast_hash": rec.ast_hash[:12],
                "ast_passed": ast_res.passed,
                "violations": ast_res.violations[:6],
                "signature_valid": sig_ok,
                "signature_errors": sig_errors[:4],
            }
        )

    def _resolve_candidate_for_eval(
        self,
        trajectory: Trajectory,
        candidate_id: str,
        code: str,
    ) -> tuple[CandidateRecord | None, str | None]:
        store, _ = self._ensure_store_and_ledger(trajectory)
        cid_clean = (candidate_id or "").strip()
        code_clean = (code or "").strip()
        if cid_clean:
            rec = store.get(cid_clean)
            if rec is None:
                return None, f"Unknown candidate_id {cid_clean!r}"
            return rec, None
        if code_clean:
            spec = self._effective_spec(trajectory)
            arch = spec["target_arch"]
            eff_hybrid = bool(spec.get("allow_hybrid_cublas_triton", self.allow_hybrid_cublas_triton))
            ast_res = validate_kernel_ast_strict(
                code,
                target_arch=arch,
                max_autotune_configs=self.max_autotune_configs,
                reject_autotune_bombs=False,
                strict_silicon_lessons=self.strict_silicon_lessons,
                allow_hybrid_cublas_triton=eff_hybrid,
            )
            turn_idx = max(0, int(trajectory.num_turns) - 1)
            rec = store.register(
                code,
                ast_passed=ast_res.passed,
                parent_id=store.latest().candidate_id if store.latest() is not None else None,
                turn_idx=turn_idx,
                error_summary=(f"ast_fail: {ast_res.violations[0]}" if ast_res.violations else ""),
            )
            return rec, None
        best = store.best_verified() or store.latest()
        if best is None:
            return None, "No candidate_id or code provided and candidate store is empty"
        return best, None

    def _format_parent_delta(self, store: CandidateStore, rec: CandidateRecord) -> str:
        if not rec.parent_id:
            return ""
        parent = store.get(rec.parent_id)
        if parent is None or not parent.verified:
            return ""
        d_spd = rec.speedup_vs_compile - parent.speedup_vs_compile
        d_spills = rec.spills - parent.spills
        v4_part = ""
        if rec.vec4_load_ratio is not None and parent.vec4_load_ratio is not None:
            v4_part = f", delta_vec4={rec.vec4_load_ratio - parent.vec4_load_ratio:+.2f}"
        return (
            f"delta_vs_{parent.candidate_id}: speedup={d_spd:+.3f}x "
            f"({parent.speedup_vs_compile:.3f}x -> {rec.speedup_vs_compile:.3f}x), "
            f"delta_spills={d_spills:+d}{v4_part}"
        )

    def _tool_profile_kernel_v2(self, candidate_id: str = "", code: str = "") -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("profile_kernel called outside an active episode")
        store, ledger = self._ensure_store_and_ledger(trajectory)
        spec = self._effective_spec(trajectory)
        arch = spec["target_arch"]
        turns_rem, prof_rem, arch_rem = self._remaining_budgets(trajectory)

        rec, err_msg = self._resolve_candidate_for_eval(trajectory, candidate_id, code)
        if err_msg or rec is None:
            return json.dumps({"error": err_msg or "invalid candidate"})

        trajectory.info["profile_calls"] = int(trajectory.info.get("profile_calls", 0)) + 1
        turn_idx = max(0, int(trajectory.num_turns) - 1)

        # Strict AST check before touching GPU or dedup cache.
        eff_hybrid = bool(spec.get("allow_hybrid_cublas_triton", self.allow_hybrid_cublas_triton))
        ast_res = validate_kernel_ast_strict(
            rec.code,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=eff_hybrid,
        )
        if not ast_res.passed:
            fail_ver = {
                "ast_passed": False,
                "ast_result": ast_res.to_dict(),
                "correctness_passed": False,
                "crashed": False,
                "timed_out": False,
                "kernels_metadata": [],
                "privileged_feedback": format_privileged_teacher_feedback(
                    target_arch=arch,
                    kernels_meta=[],
                    ast_violations=ast_res.violations,
                ),
            }
            store.record_verification(
                rec.candidate_id, fail_ver, diagnostics_bullets=ast_res.violations[:3], turn_idx=turn_idx
            )
            ledger.record_failure(rec.candidate_id, rec.error_summary)
            trajectory.info["last_verification"] = fail_ver
            trajectory.info["privileged_feedback"] = fail_ver["privileged_feedback"]
            self._record_progression_point(trajectory, rec)
            return (
                f"{fail_ver['privileged_feedback']}\n"
                f"candidate_id={rec.candidate_id} | turns_remaining={turns_rem} | "
                f"profiles_remaining={prof_rem if prof_rem is not None else 'unbounded'}"
            )

        # Deduplicate profiling by normalized AST hash (avoid wasted GPU compiles on cosmetic edits).
        cached_cand = store.lookup_profiled_by_hash(rec.ast_hash)
        if cached_cand is not None and cached_cand.raw_verification is not None:
            store.record_cosmetic_noop()
            res = dict(cached_cand.raw_verification)
            if cached_cand.candidate_id != rec.candidate_id:
                store.record_verification(
                    rec.candidate_id,
                    res,
                    diagnostics_bullets=cached_cand.diagnostics_bullets,
                    turn_idx=turn_idx,
                )
            trajectory.info["last_verification"] = res
            self._record_progression_point(trajectory, rec)
            bullets_txt = "\n".join(f"- {b}" for b in cached_cand.diagnostics_bullets[:4])
            return (
                f"[AST-DEDUP CACHE HIT: {rec.candidate_id} has identical normalized AST to {cached_cand.candidate_id}; "
                f"GPU recompile skipped (cosmetic_noops={store.cosmetic_noop_count}). Make a real schedule/fusion mutation!]\n"
                f"{res.get('privileged_feedback', '')}\n"
                f"{bullets_txt}\n"
                f"candidate_id={rec.candidate_id} | speedup={rec.speedup_vs_compile:.3f}x | "
                f"turns_remaining={turns_rem} | profiles_remaining={prof_rem if prof_rem is not None else 'unbounded'}"
            )

        best_prev = store.best_verified()
        res = self.verify_source_strict(
            spec,
            rec.code,
            force_full_tier2=False,
            seed_code=best_prev.code if best_prev is not None else None,
        )
        diag_text = diagnose_kernel_deterministic(rec.code, res, target_arch=arch)
        bullets = _extract_diag_bullets(diag_text)
        store.record_verification(rec.candidate_id, res, diagnostics_bullets=bullets, turn_idx=turn_idx)
        if not rec.passed:
            ledger.record_failure(rec.candidate_id, rec.error_summary)

        trajectory.info["last_verification"] = res
        trajectory.info["privileged_feedback"] = str(res.get("privileged_feedback", ""))
        trajectory.info.setdefault("eval_history", []).append(
            {
                "candidate_id": rec.candidate_id,
                "turn_idx": turn_idx,
                "ast_passed": rec.ast_passed,
                "correctness_passed": rec.correctness_passed,
                "passed": rec.passed,
                "speedup_vs_compile": rec.speedup_vs_compile,
                "speedup_vs_eager": rec.speedup_vs_eager,
                "n_spills": rec.spills,
                "regs": rec.regs,
                "vec4_load_ratio": rec.vec4_load_ratio,
                "has_tcgen05": rec.has_tcgen05,
                "has_wgmma": rec.has_wgmma,
                "loop_cvt_count": rec.loop_cvt_count,
                "hbm_bytes_saved": rec.hbm_bytes_saved,
            }
        )
        self._record_progression_point(trajectory, rec)

        if self.allow_early_submit and rec.passed and rec.speedup_vs_compile >= self.solve_speedup_threshold:
            ctx = trajectory.info.get(CONTEXT_KEY) or {}
            rb = self._compute_breakdown_from_result(ctx, res)
            trajectory.info["submitted_code"] = rec.code
            trajectory.info["submitted_candidate_id"] = rec.candidate_id
            trajectory.info["submitted_verification"] = res
            trajectory.info["reward_breakdown"] = rb
            trajectory.info["accepted_submission"] = True
            trajectory.info[COMPLETED_KEY] = True

        parent_delta = self._format_parent_delta(store, rec)
        parts = [str(res.get("privileged_feedback") or "")]
        if diag_text:
            parts.append(f"<hardware_diagnosis>\n{diag_text}\n</hardware_diagnosis>")
        if parent_delta:
            parts.append(parent_delta)
        parts.append(
            f"candidate_id={rec.candidate_id} | passed={rec.passed} | speedup_vs_compile={rec.speedup_vs_compile:.3f}x | "
            f"spills={rec.spills} | regs={rec.regs} | tcgen05={int(rec.has_tcgen05)} | wgmma={int(rec.has_wgmma)} | "
            f"tma={int(rec.has_tma_tensor)} | loop_cvt={rec.loop_cvt_count} | "
            f"turns_remaining={turns_rem} | profiles_remaining={prof_rem if prof_rem is not None else 'unbounded'} | "
            f"architect_calls_remaining={arch_rem if arch_rem is not None else 'disabled'}"
        )
        return "\n".join(p for p in parts if p)

    def _tool_verify_full(self, candidate_id: str = "") -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("verify_full called outside an active episode")
        store, ledger = self._ensure_store_and_ledger(trajectory)
        spec = self._effective_spec(trajectory)
        arch = spec["target_arch"]
        turns_rem, prof_rem, _ = self._remaining_budgets(trajectory)

        rec, err_msg = self._resolve_candidate_for_eval(trajectory, candidate_id, "")
        if err_msg or rec is None:
            return json.dumps({"error": err_msg or "invalid candidate"})

        turn_idx = max(0, int(trajectory.num_turns) - 1)
        res = self.verify_source_strict(spec, rec.code, force_full_tier2=True)
        diag_text = diagnose_kernel_deterministic(rec.code, res, target_arch=arch)
        bullets = _extract_diag_bullets(diag_text)
        store.record_verification(rec.candidate_id, res, diagnostics_bullets=bullets, turn_idx=turn_idx)
        if not rec.passed:
            ledger.record_failure(rec.candidate_id, rec.error_summary)
        trajectory.info["last_verification"] = res
        self._record_progression_point(trajectory, rec)
        return json.dumps(
            {
                "candidate_id": rec.candidate_id,
                "tier2_full_verified": True,
                "ast_passed": rec.ast_passed,
                "correctness_passed": rec.correctness_passed,
                "speedup_vs_compile": round(rec.speedup_vs_compile, 4),
                "hbm_bytes_saved": rec.hbm_bytes_saved,
                "spills": rec.spills,
                "error_summary": rec.error_summary,
                "diagnosis": diag_text,
                "turns_remaining": turns_rem,
                "profiles_remaining": prof_rem,
            }
        )

    def _tool_list_candidates(self) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("list_candidates called outside an active episode")
        store, _ = self._ensure_store_and_ledger(trajectory)
        rows = [c.to_summary_dict() for c in store.all_candidates()]
        best = store.best_verified()
        return json.dumps(
            {
                "count": len(rows),
                "best_candidate_id": best.candidate_id if best is not None else None,
                "best_speedup_vs_compile": round(best.speedup_vs_compile, 4) if best is not None else 0.0,
                "cosmetic_noop_count": store.cosmetic_noop_count,
                "candidates": rows,
            }
        )

    def _tool_compare_candidates(self, id_a: str, id_b: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("compare_candidates called outside an active episode")
        store, _ = self._ensure_store_and_ledger(trajectory)
        ca = store.get(id_a)
        cb = store.get(id_b)
        if ca is None or cb is None:
            missing = [cid for cid, rec in ((id_a, ca), (id_b, cb)) if rec is None]
            return json.dumps({"error": f"Candidate(s) not found: {missing}"})
        diff_lines = list(
            difflib.unified_diff(
                ca.code.splitlines(),
                cb.code.splitlines(),
                fromfile=ca.candidate_id,
                tofile=cb.candidate_id,
                lineterm="",
                n=2,
            )
        )
        diff_text = "\n".join(diff_lines[:120])
        if len(diff_lines) > 120:
            diff_text += f"\n... ({len(diff_lines) - 120} more diff lines)"
        return json.dumps(
            {
                "candidate_a": ca.to_summary_dict(),
                "candidate_b": cb.to_summary_dict(),
                "deltas": {
                    "speedup_vs_compile": round(cb.speedup_vs_compile - ca.speedup_vs_compile, 4),
                    "spills": int(cb.spills - ca.spills),
                    "regs": int(cb.regs - ca.regs),
                    "smem_bytes": int(cb.smem_bytes - ca.smem_bytes),
                    "hbm_bytes_saved": int(cb.hbm_bytes_saved - ca.hbm_bytes_saved),
                    "same_ast_hash": ca.ast_hash == cb.ast_hash,
                },
                "unified_diff": diff_text,
            }
        )

    def _tool_inspect_ir(self, candidate_id: str, kernel_name: str = "") -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("inspect_ir called outside an active episode")
        store, _ = self._ensure_store_and_ledger(trajectory)
        rec = store.get(candidate_id)
        if rec is None:
            return json.dumps({"error": f"Unknown candidate_id {candidate_id!r}"})
        if not rec.verified:
            return json.dumps({"error": f"Candidate {candidate_id!r} has not been profiled yet"})
        kfilter = (kernel_name or "").strip().lower()
        kernels_out: list[dict[str, Any]] = []
        for km in rec.kernels_metadata:
            kname = str(km.get("name") or km.get("kernel_name") or "")
            if kfilter and kfilter not in kname.lower():
                continue
            ptx = km.get("ptx") if isinstance(km.get("ptx"), Mapping) else {}
            ttgir = km.get("ttgir") if isinstance(km.get("ttgir"), Mapping) else {}
            kernels_out.append(
                {
                    "name": kname,
                    "n_regs": km.get("n_regs", 0),
                    "n_spills": km.get("n_spills", 0),
                    "shared_bytes": km.get("shared_bytes", km.get("shared", 0)),
                    "tmem_cols": km.get("tmem_cols", 0),
                    "occupancy": km.get("theoretical_occupancy", km.get("occupancy")),
                    "ptx": {
                        "vec4_load_ratio": ptx.get("vec4_load_ratio"),
                        "ld_global_v4_count": ptx.get("ld_global_v4_count"),
                        "ld_global_scalar_count": ptx.get("ld_global_scalar_count"),
                        "tcgen05_mma_count": ptx.get("tcgen05_mma_count", 0),
                        "wgmma_count": ptx.get("wgmma_count", 0),
                        "mma_sync_count": ptx.get("mma_sync_count", 0),
                        "tma_tensor_count": ptx.get("tma_tensor_count", 0),
                        "st_local_count": ptx.get("st_local_count", 0),
                        "ld_local_count": ptx.get("ld_local_count", 0),
                    },
                    "ttgir": {
                        "convert_layout_total": ttgir.get("convert_layout_total", 0),
                        "convert_layout_in_loop": ttgir.get("convert_layout_in_loop", 0),
                        "tc_gen5_mma_count": ttgir.get("tc_gen5_mma_count", 0),
                        "tmem_in_loop_ld_st_count": ttgir.get("tmem_in_loop_ld_st_count", 0),
                        "async_tma_count": ttgir.get("async_tma_count", 0),
                    },
                }
            )
        return json.dumps(
            {
                "candidate_id": rec.candidate_id,
                "speedup_vs_compile": round(rec.speedup_vs_compile, 4),
                "diagnostics_bullets": rec.diagnostics_bullets,
                "kernels": kernels_out,
            }
        )

    def _tool_consult_architect(self, question: str, candidate_ids: str = "", mode: str = "plan") -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("consult_architect called outside an active episode")
        if self.architect_callback is None:
            return json.dumps({"error": "Architect consultation is disabled for this episode"})
        store, ledger = self._ensure_store_and_ledger(trajectory)
        spec = self._effective_spec(trajectory)
        turns_rem, prof_rem, arch_rem = self._remaining_budgets(trajectory)

        req_ids = [tok.strip() for tok in (candidate_ids or "").split(",") if tok.strip()]
        if not req_ids:
            best = store.best_verified()
            latest = store.latest()
            for cand in (best, latest):
                if cand is not None and cand.candidate_id not in req_ids:
                    req_ids.append(cand.candidate_id)

        attached: list[dict[str, Any]] = []
        for cid in req_ids[:3]:
            c = store.get(cid)
            if c is not None:
                attached.append({**c.to_summary_dict(), "code": c.code, "diagnostics_bullets": c.diagnostics_bullets})

        payload = {
            "question": question,
            "mode": mode or "plan",
            "task_id": spec.get("task_id", "unknown"),
            "target_arch": spec.get("target_arch", self.target_arch),
            "family": spec.get("family", "custom"),
            "bottleneck_class": spec.get("bottleneck_class", "memory_bound_fusion"),
            "reference_code": spec.get("reference_code", ""),
            "experiment_ledger": ledger.format_ledger(
                turns_remaining=turns_rem,
                profiles_remaining=prof_rem,
                architect_calls_remaining=arch_rem,
            ),
            "candidates": attached,
            "turns_remaining": turns_rem,
            "profiles_remaining": prof_rem,
            "architect_calls_remaining": arch_rem,
        }
        trajectory.info["architect_calls"] = int(trajectory.info.get("architect_calls", 0)) + 1
        advice = _run_sync_or_async_callback(self.architect_callback, payload)
        if isinstance(advice, str):
            return advice
        return json.dumps(advice, default=str)

    def _tool_submit_kernel_v2(self, candidate_id: str = "", code: str = "", plan_json: str = "") -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("submit_kernel called outside an active episode")
        store, ledger = self._ensure_store_and_ledger(trajectory)
        info = trajectory.info
        info["submit_calls"] = int(info.get("submit_calls", 0)) + 1
        info["explicit_submit"] = True

        rec, err_msg = self._resolve_candidate_for_eval(trajectory, candidate_id, code)
        if err_msg or rec is None:
            return json.dumps({"error": err_msg or "No candidate to submit"})

        if plan_json.strip():
            plan_res = validate_strategist_plan(plan_json)
            info["strategist_plan_valid"] = plan_res.valid

        spec = self._effective_spec(trajectory)
        arch = spec["target_arch"]
        if rec.verified and rec.raw_verification is not None:
            res = dict(rec.raw_verification)
        else:
            cached_cand = store.lookup_profiled_by_hash(rec.ast_hash)
            if cached_cand is not None and cached_cand.raw_verification is not None:
                res = dict(cached_cand.raw_verification)
            else:
                res = self.verify_source_strict(spec, rec.code, force_full_tier2=(self.verify_mode == "tiered"))
            diag_text = diagnose_kernel_deterministic(rec.code, res, target_arch=arch)
            store.record_verification(
                rec.candidate_id,
                res,
                diagnostics_bullets=_extract_diag_bullets(diag_text),
                turn_idx=max(0, int(trajectory.num_turns) - 1),
            )
            if not rec.passed:
                ledger.record_failure(rec.candidate_id, rec.error_summary)

        ctx = info.get(CONTEXT_KEY) or {}
        rb = self._compute_breakdown_from_result(ctx, res)
        info["submitted_code"] = rec.code
        info["submitted_candidate_id"] = rec.candidate_id
        info["submitted_verification"] = res
        info["reward_breakdown"] = rb
        info["privileged_feedback"] = str(res.get("privileged_feedback", ""))
        accepted = bool(
            res.get("ast_passed")
            and res.get("correctness_passed")
            and float(rb.get("speedup_vs_compile", 0.0)) >= self.solve_speedup_threshold
        )
        info["accepted_submission"] = accepted
        # Explicit agent submission always completes cleanly.
        info[COMPLETED_KEY] = True
        self._record_progression_point(trajectory, rec)
        return json.dumps(
            {
                "candidate_id": rec.candidate_id,
                "accepted": accepted,
                "ast_passed": bool(res.get("ast_passed")),
                "correctness_passed": bool(res.get("correctness_passed")),
                "speedup_vs_compile": round(float(rb.get("speedup_vs_compile", 0.0)), 4),
                "spills": rec.spills,
                "privileged_feedback": info["privileged_feedback"],
            }
        )

    # ------------------------------------------------------------------
    # Windowed Structured Context Compaction (Prefix-Stable KV Cache)
    # ------------------------------------------------------------------

    def _env_step(self, trajectory: Trajectory, reward: float = 0.0) -> EnvStep:
        token = _VIEW_TRAJECTORY_CTX.set(trajectory)
        try:
            return super()._env_step(trajectory, reward)
        finally:
            _VIEW_TRAJECTORY_CTX.reset(token)

    def _build_compaction_summary_message(
        self,
        boundary_turn: int,
        trajectory: Trajectory | None,
        messages: Sequence[Message],
    ) -> Message:
        """Build (or retrieve cached) prefix-stable structured compaction snapshot at `boundary_turn`."""
        store = trajectory.info.get("_candidate_store") if trajectory is not None else None
        ledger = trajectory.info.get("_experiment_ledger") if trajectory is not None else None
        if trajectory is not None and isinstance(store, CandidateStore) and isinstance(ledger, ExperimentLedger):
            snaps = trajectory.info.setdefault("_compaction_snapshots", {})
            if boundary_turn in snaps:
                return Message.user(snaps[boundary_turn])

            turns_rem = max(0, int(self.max_turns) - boundary_turn)
            _, prof_rem, arch_rem = self._remaining_budgets(trajectory)
            ledger_xml = ledger.format_ledger(
                turns_remaining=turns_rem,
                profiles_remaining=prof_rem,
                architect_calls_remaining=arch_rem,
            )
            incumbent = store.best_verified() or store.latest()
            incumbent_block = ""
            if incumbent is not None:
                status = (
                    f"verified speedup={incumbent.speedup_vs_compile:.3f}x spills={incumbent.spills}"
                    if incumbent.passed
                    else f"unverified/failed ({incumbent.error_summary or 'pending'})"
                )
                incumbent_block = (
                    f'\n<incumbent_kernel candidate_id="{incumbent.candidate_id}" status="{status}">\n'
                    f"```python\n{incumbent.code.strip()}\n```\n"
                    "</incumbent_kernel>"
                )
            content = f"[STRUCTURED CONTEXT CHECKPOINT @ turn {boundary_turn}]\n{ledger_xml}{incumbent_block}"
            snaps[boundary_turn] = content
            return Message.user(content)

        # Pure stateless fallback when observation_view(messages) is called standalone outside _env_step.
        code_map = _index_code_hashes_from_messages(messages)
        turns_rem = max(0, int(self.max_turns) - boundary_turn)
        ledger_xml = (
            f'<experiment_ledger turns_remaining="{turns_rem}" profiles_remaining="unbounded" '
            f'architect_calls_remaining="disabled" candidates="{len(code_map)}" unique_ast="{len(code_map)}" '
            'cosmetic_noops="0">\n'
            "<top_pareto_verified>\n  (reconstructed from message view)\n</top_pareto_verified>\n"
            "<failed_hypotheses>\n  (none)\n</failed_hypotheses>\n"
            "</experiment_ledger>"
        )
        return Message.user(f"[STRUCTURED CONTEXT CHECKPOINT @ turn {boundary_turn}]\n{ledger_xml}")

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """Windowed structured compaction: replaces superseded code blobs & injects `<experiment_ledger>` at boundaries.

        Never prose-folds; keeps turns inside each `[boundary, boundary + compaction_interval)` window strictly
        append-only for incremental KV cache prefix reuse while preserving raw `<privileged_compiler_feedback>`
        of the most recent `compaction_window_turns` turns.
        """
        base = engine_view(messages, self.carry_reasoning)
        if not self.rewrites_history_in_view or self.toolset_profile == "v1_core":
            return base

        # Partition into preamble (system + initial user messages) and assistant-turn groups.
        preamble: list[Message] = []
        turn_groups: list[list[Message]] = []
        idx = 0
        n = len(base)
        while idx < n and base[idx].role != "assistant":
            preamble.append(base[idx])
            idx += 1
        while idx < n:
            group = [base[idx]]
            idx += 1
            while idx < n and base[idx].role != "assistant":
                group.append(base[idx])
                idx += 1
            turn_groups.append(group)

        n_turns = len(turn_groups)
        total_chars = sum(len(m.content or "") + len(json.dumps(m.tool_calls or [])) for m in base)
        over_char_threshold = total_chars > self.compaction_char_threshold
        boundary_turn = (n_turns // self.compaction_interval) * self.compaction_interval

        if boundary_turn == 0 and not over_char_threshold:
            return base

        effective_boundary = boundary_turn if boundary_turn > 0 else n_turns
        keep_raw_from = max(0, effective_boundary - self.compaction_window_turns)
        if keep_raw_from <= 0:
            return base

        trajectory = _VIEW_TRAJECTORY_CTX.get() or self.active_trajectory()
        code_hash_to_cand: dict[str, tuple[str, int]] = {}
        live_store = trajectory.info.get("_candidate_store") if trajectory is not None else None
        if isinstance(live_store, CandidateStore):
            for c in live_store.all_candidates():
                code_hash_to_cand.setdefault(c.ast_hash, (c.candidate_id, c.line_count))
        else:
            code_hash_to_cand = _index_code_hashes_from_messages(base)

        fallback_counter = [len(code_hash_to_cand)]
        compacted_out: list[Message] = list(preamble)

        for t_idx, group in enumerate(turn_groups):
            if t_idx < keep_raw_from:
                for msg in group:
                    if msg.role == "assistant" and msg.tool_calls:
                        new_tcs = [
                            _compact_tool_call_code(
                                tc,
                                code_hash_to_cand=code_hash_to_cand,
                                fallback_counter=fallback_counter,
                            )
                            for tc in msg.tool_calls
                        ]
                        compacted_out.append(replace(msg, tool_calls=new_tcs))
                    elif msg.role == "tool":
                        compacted_out.append(replace(msg, content=_compact_old_tool_content(msg.content or "")))
                    else:
                        compacted_out.append(msg)
            else:
                if t_idx == keep_raw_from:
                    compacted_out.append(self._build_compaction_summary_message(effective_boundary, trajectory, base))
                compacted_out.extend(group)

        return compacted_out

    # ------------------------------------------------------------------
    # Grading & Rollout Metrics
    # ------------------------------------------------------------------

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if self.toolset_profile == "v1_core":
            return super()._grade_episode(trajectory, context)

        info = trajectory.info
        ctx = {**(info.get(CONTEXT_KEY) or {}), **(context or {})}
        spec = _parse_problem_spec(ctx, self.target_arch)
        info[EPISODE_SLICES_KEY] = {
            "arch": spec["target_arch"],
            "family": str(spec["family"]),
            "bottleneck": str(spec["bottleneck_class"]),
        }

        if self.objective_term is None:
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        ver = info.get("submitted_verification")
        if ver is None and info.get(COMPLETED_KEY) and self.allow_text_code_fallback:
            extracted = extract_python_source(info.get("final_response", ""))
            if extracted:
                info["submitted_code"] = extracted
                try:
                    ver = self.verify_source_strict(spec, extracted)
                    info["submitted_verification"] = ver
                except Exception as exc:
                    info[EPISODE_INVALID_KEY] = True
                    info[EPISODE_INVALID_REASON_KEY] = (
                        f"LongHorizonKernelForge evaluator failed: {type(exc).__name__}: {exc}"
                    )
                    info[SOLVE_RATE_KEY] = 0.0
                    return EpisodeGrade(0.0)

        if ver is None:
            info["long_horizon_metrics"] = compute_long_horizon_metrics(trajectory)
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        rb_dict = info.get("reward_breakdown") or self._compute_breakdown_from_result(ctx, ver)
        info["reward_breakdown"] = rb_dict
        info["privileged_feedback"] = str(ver.get("privileged_feedback", info.get("privileged_feedback", "")))
        info["long_horizon_metrics"] = compute_long_horizon_metrics(trajectory)

        rb = RewardBreakdown(**rb_dict)
        objective = normalize_episode_objective(rb)
        solved = bool(
            rb.ast_passed and rb.correctness_passed and rb.speedup_vs_compile >= self.solve_speedup_threshold
        )
        info[SOLVE_RATE_KEY] = 1.0 if solved else 0.0

        ast_shaping = 0.0 if rb.ast_passed else -0.25
        hygiene_shaping = round(rb.vectorization_bonus + rb.wgmma_bonus - rb.spill_penalty, 4)
        return EpisodeGrade(objective, {"ast_gate": ast_shaping, "silicon_hygiene": hygiene_shaping})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        lh = compute_long_horizon_metrics(trajectory)
        metrics["outcome/best_profiled_speedup"] = float(lh["best_profiled_speedup"])
        metrics["outcome/submitted_speedup"] = float(lh["submitted_speedup"])
        metrics["outcome/r0_to_best_gain"] = float(lh["r0_to_best_gain"])
        metrics["outcome/best_minus_submitted_regret"] = float(lh["best_minus_submitted_regret"])
        metrics["outcome/anytime_auc"] = float(lh["anytime_auc"])
        metrics["episode/unique_ast_candidates"] = float(lh["num_unique_ast_candidates"])
        metrics["episode/cosmetic_noop_count"] = float(lh["cosmetic_noop_count"])
        return metrics


_DEFAULT_LH_VERIFY_SOURCE_FOR_SPEC = LongHorizonKernelForgeEnvironment.verify_source_for_spec


# ---------------------------------------------------------------------------
# 4. Progression & Anytime Telemetry
# ---------------------------------------------------------------------------


def compute_long_horizon_metrics(trajectory: Trajectory) -> dict[str, Any]:
    """Compute progression, regret, anytime AUC, and hardware-hygiene telemetry for a long-horizon trajectory."""
    info = trajectory.info or {}
    store = info.get("_candidate_store")
    if not isinstance(store, CandidateStore):
        cached = info.get("long_horizon_metrics")
        if isinstance(cached, Mapping):
            return dict(cached)
    candidates: list[CandidateRecord] = store.all_candidates() if isinstance(store, CandidateStore) else []

    turn_first_ast_pass: int | None = None
    turn_first_correct_pass: int | None = None
    turn_best_speedup: int | None = None
    first_pass_cand: CandidateRecord | None = None
    best_cand: CandidateRecord | None = None

    for c in candidates:
        if c.ast_passed and turn_first_ast_pass is None:
            turn_first_ast_pass = int(c.turn_idx)
        if c.passed:
            ver_t = int(c.verified_turn_idx if c.verified_turn_idx is not None else c.turn_idx)
            if turn_first_correct_pass is None:
                turn_first_correct_pass = ver_t
                first_pass_cand = c
            if best_cand is None or c.speedup_vs_compile > best_cand.speedup_vs_compile:
                best_cand = c
                turn_best_speedup = ver_t

    first_pass_speedup = float(first_pass_cand.speedup_vs_compile) if first_pass_cand is not None else 0.0
    best_profiled_speedup = float(best_cand.speedup_vs_compile) if best_cand is not None else 0.0

    sub_ver = info.get("submitted_verification")
    submitted_speedup = 0.0
    submitted_cand: CandidateRecord | None = None
    sub_cid = info.get("submitted_candidate_id")
    if isinstance(store, CandidateStore) and isinstance(sub_cid, str):
        submitted_cand = store.get(sub_cid)
    if isinstance(sub_ver, Mapping):
        sub_tel = _extract_telemetry_from_ver(sub_ver)
        if sub_tel["correctness_passed"]:
            rb = info.get("reward_breakdown")
            if isinstance(rb, Mapping) and rb.get("speedup_vs_compile") is not None:
                submitted_speedup = float(rb["speedup_vs_compile"])
            else:
                submitted_speedup = float(sub_tel["speedup_vs_compile"])
    elif submitted_cand is not None and submitted_cand.passed:
        submitted_speedup = float(submitted_cand.speedup_vs_compile)

    r0_to_best_gain = (best_profiled_speedup - first_pass_speedup) if first_pass_cand is not None else 0.0
    best_minus_submitted_regret = max(0.0, best_profiled_speedup - submitted_speedup)
    speed_improve_after_pass_rate = (
        1.0 if (first_pass_cand is not None and best_profiled_speedup > first_pass_speedup + 1e-6) else 0.0
    )

    n_turns = max(
        int(trajectory.num_turns),
        max(
            (int(c.verified_turn_idx if c.verified_turn_idx is not None else c.turn_idx) + 1 for c in candidates),
            default=0,
        ),
    )
    best_speedup_by_turn: list[float] = []
    running_best = 0.0
    for t in range(n_turns):
        for c in candidates:
            ver_t = int(c.verified_turn_idx if c.verified_turn_idx is not None else c.turn_idx)
            if c.passed and ver_t <= t:
                running_best = max(running_best, float(c.speedup_vs_compile))
        best_speedup_by_turn.append(round(running_best, 5))

    anytime_auc = (
        round(sum(best_speedup_by_turn) / float(len(best_speedup_by_turn)), 5) if best_speedup_by_turn else 0.0
    )

    final_cand = submitted_cand if (submitted_cand is not None and submitted_cand.passed) else best_cand
    spills_first_pass = int(first_pass_cand.spills) if first_pass_cand is not None else None
    spills_final = int(final_cand.spills) if final_cand is not None else None

    vec4_delta = 0.0
    if (
        first_pass_cand is not None
        and final_cand is not None
        and first_pass_cand.vec4_load_ratio is not None
        and final_cand.vec4_load_ratio is not None
    ):
        vec4_delta = round(float(final_cand.vec4_load_ratio) - float(first_pass_cand.vec4_load_ratio), 4)

    tcgen05_or_wgmma_unlocked = bool(final_cand is not None and (final_cand.has_tcgen05 or final_cand.has_wgmma))
    hbm_bytes_saved = int(final_cand.hbm_bytes_saved) if final_cand is not None else 0

    return {
        "turn_first_ast_pass": turn_first_ast_pass,
        "turn_first_correct_pass": turn_first_correct_pass,
        "turn_best_speedup": turn_best_speedup,
        "first_pass_speedup": round(first_pass_speedup, 5),
        "best_profiled_speedup": round(best_profiled_speedup, 5),
        "submitted_speedup": round(submitted_speedup, 5),
        "r0_to_best_gain": round(r0_to_best_gain, 5),
        "best_minus_submitted_regret": round(best_minus_submitted_regret, 5),
        "speed_improve_after_pass_rate": float(speed_improve_after_pass_rate),
        "best_speedup_by_turn": best_speedup_by_turn,
        "anytime_auc": float(anytime_auc),
        "num_profile_calls": int(info.get("profile_calls", 0)),
        "num_unique_ast_candidates": store.num_unique_ast_candidates if isinstance(store, CandidateStore) else 0,
        "cosmetic_noop_count": store.cosmetic_noop_count if isinstance(store, CandidateStore) else 0,
        "spills_first_pass": spills_first_pass,
        "spills_final": spills_final,
        "vec4_load_ratio_delta": vec4_delta,
        "tcgen05_or_wgmma_unlocked": tcgen05_or_wgmma_unlocked,
        "hbm_bytes_saved": hbm_bytes_saved,
    }


# ---------------------------------------------------------------------------
# 5. Frozen Track 1 Strictly-Holdout Manifest & Zero-HaloTrain Firewall
# ---------------------------------------------------------------------------


def _halotrain_reference_hashes() -> set[str]:
    hashes: set[str] = set()
    for tgt in build_halotrain_targets().values():
        if tgt.reference_code:
            hashes.add(normalized_code_ast_hash(tgt.reference_code))
    return hashes


def assert_zero_halotrain_contamination(tasks: Sequence[Mapping[str, Any]]) -> None:
    """Fail-closed firewall: raise `ValueError` if any task overlaps HaloTrain or lacks eval-holdout tags."""
    halotrain_ids = set(HALOTRAIN_ALL_TARGET_IDS)
    halotrain_hashes = _halotrain_reference_hashes()
    valid_holdout_splits = set(EVAL_HOLDOUT_SPLITS)

    for idx, task in enumerate(tasks):
        ctx = task.get("context") if isinstance(task.get("context"), Mapping) else {}
        cand_ids = [
            str(x).strip()
            for x in (task.get("task_id"), task.get("id"), ctx.get("task_id"))
            if x is not None and str(x).strip()
        ]
        tid_label = cand_ids[0] if cand_ids else f"task[{idx}]"

        for cid in cand_ids:
            if cid in halotrain_ids or cid.lower().startswith("halotrain_"):
                raise ValueError(
                    f"Zero-HaloTrain firewall violation: task {cid!r} overlaps HaloTrain training targets"
                )

        ref_code = str(ctx.get("reference_code") or task.get("reference_code") or "")
        if ref_code and normalized_code_ast_hash(ref_code) in halotrain_hashes:
            raise ValueError(
                f"Zero-HaloTrain firewall violation: task {tid_label!r} reference_code AST matches a HaloTrain target"
            )

        if task.get("is_eval_holdout") is not True or ctx.get("is_eval_holdout") is not True:
            raise ValueError(
                f"Zero-HaloTrain firewall violation: task {tid_label!r} must set is_eval_holdout=True "
                "at both top-level and context"
            )

        top_split = str(task.get("dataset_split") or "")
        ctx_split = str(ctx.get("dataset_split") or "")
        if top_split not in valid_holdout_splits or ctx_split not in valid_holdout_splits:
            raise ValueError(
                f"Zero-HaloTrain firewall violation: task {tid_label!r} has non-holdout dataset_split "
                f"(top={top_split!r}, ctx={ctx_split!r}); expected subset of {sorted(valid_holdout_splits)}"
            )


def _load_jsonl_family_rows(
    jsonl_path: Path,
    families: Sequence[str],
    *,
    target_arch: str,
    source_suite: str,
    dataset_split: str,
) -> list[dict[str, Any]]:
    if not jsonl_path.is_file():
        logger.warning(
            "Track 1 holdout JSONL not found at %s; skipping families=%s (graceful CI fallback)",
            jsonl_path,
            list(families),
        )
        return []

    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSONL line %d in %s", line_no, jsonl_path)
                continue
            if isinstance(parsed, dict):
                rows.append(parsed)

    arch_token = resolve_hardware_spec(target_arch).arch_key.lower()
    selected: list[dict[str, Any]] = []
    for fam in families:
        fam_rows = [r for r in rows if str(r.get("family") or "") == fam]
        if not fam_rows:
            logger.warning("Family %r not found in %s; skipping", fam, jsonl_path)
            continue
        # Prefer row matching requested arch (e.g. sm100 / sm103), else first deterministic row.
        chosen = next(
            (
                r
                for r in fam_rows
                if arch_token in str(r.get("id") or "").lower()
                or str(r.get("target_arch") or "").lower() == arch_token
            ),
            fam_rows[0],
        )
        task = _ring2_row_to_kf_task(chosen, target_arch=target_arch)
        task["task_id"] = fam
        task["raw_row_id"] = str(chosen.get("id") or fam)
        task["source_suite"] = source_suite
        task["dataset_split"] = dataset_split
        task["is_eval_holdout"] = True
        task["diff_mode"] = str(chosen.get("diff_mode") or "forward_only")
        task["doc_boundary_arg"] = chosen.get("doc_boundary_arg")
        task["allow_hybrid_cublas_triton"] = bool(chosen.get("allow_hybrid_cublas_triton", False))
        ctx = task["context"]
        ctx["task_id"] = fam
        ctx["raw_row_id"] = str(chosen.get("id") or fam)
        ctx["source_suite"] = source_suite
        ctx["dataset_split"] = dataset_split
        ctx["is_eval_holdout"] = True
        ctx["diff_mode"] = task["diff_mode"]
        ctx["doc_boundary_arg"] = task["doc_boundary_arg"]
        ctx["allow_hybrid_cublas_triton"] = task["allow_hybrid_cublas_triton"]
        selected.append(task)
    return selected


def build_track1_long_horizon_manifest(
    *,
    target_arch: str = "SM100",
    include_negative_controls: bool = False,
    blackwell_jsonl: str | Path | None = DEFAULT_BLACKWELL_MEMFUSE_JSONL,
    ring2_jsonl: str | Path | None = DEFAULT_RING2_V4_EVAL_JSONL,
) -> list[dict[str, Any]]:
    """Build the frozen Track 1 strictly-holdout manifest (12 core ops + optional 2 negative controls).

    Core 12 ops:
      - 8 HaloBench ops carrying `diff_mode`, `doc_boundary_arg`, `allow_hybrid_cublas_triton`
      - 3 Blackwell MemFuse Holdout ops (`bw_wide_asym_tiled_online_attn`,
        `bw_fused_shortconv_gated_ssd_scan`, `bw_block_scaled_nvfp4_dequant_gemm_epilogue`)
      - 1 Ring-2 V4 unsaturated OOD op (`fused_rope_qk_norm_scale`)
    Optional 2 negative controls:
      - `dense_bf16_gemm_mlp_proj`, `dense_fp32_lm_head_gemm`
    """
    arch_norm = resolve_hardware_spec(target_arch).arch_key
    registry = build_halo_unfused_targets()
    tasks: list[dict[str, Any]] = []

    hb_ids = list(TRACK1_HALOBENCH_CORE_IDS)
    if include_negative_controls:
        hb_ids.extend(TRACK1_NEGATIVE_CONTROL_IDS)

    for raw_id in hb_ids:
        tid = resolve_halobench_target_id(raw_id)
        target = registry[tid]
        task = halobench_target_to_kf_task(target, target_arch=arch_norm)
        task["dataset_split"] = "halobench_eval_holdout"
        task["is_eval_holdout"] = True
        task["diff_mode"] = target.diff_mode
        task["doc_boundary_arg"] = target.doc_boundary_arg
        task["allow_hybrid_cublas_triton"] = bool(target.allow_hybrid_cublas_triton)
        task["is_negative_control"] = bool(target.expected_cublas_win or target.bucket == "negative_controls")
        ctx = task["context"]
        ctx["dataset_split"] = "halobench_eval_holdout"
        ctx["is_eval_holdout"] = True
        ctx["diff_mode"] = target.diff_mode
        ctx["doc_boundary_arg"] = target.doc_boundary_arg
        ctx["allow_hybrid_cublas_triton"] = bool(target.allow_hybrid_cublas_triton)
        ctx["is_negative_control"] = task["is_negative_control"]
        tasks.append(task)

    if blackwell_jsonl is not None:
        tasks.extend(
            _load_jsonl_family_rows(
                Path(blackwell_jsonl),
                TRACK1_BLACKWELL_FAMILIES,
                target_arch=arch_norm,
                source_suite="blackwell_memfuse_holdout",
                dataset_split="eval_holdout",
            )
        )

    if ring2_jsonl is not None:
        tasks.extend(
            _load_jsonl_family_rows(
                Path(ring2_jsonl),
                TRACK1_RING2_FAMILIES,
                target_arch=arch_norm,
                source_suite="ring2_eval_holdout",
                dataset_split="ring2_eval_holdout",
            )
        )

    assert_zero_halotrain_contamination(tasks)
    return tasks
