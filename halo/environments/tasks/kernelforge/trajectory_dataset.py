"""Production optimization trajectory store, deterministic microarch/outcome tagger, and RL dataset exporter.

Persists every KernelForge benchmark or CLI attempt into crash-safe annotated JSONL and exports
anti-contamination-guarded SFT, Mode-A seed bank, DPO, frontier distillation, and contrastive hindsight datasets.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from halo.environments.tasks.kernelforge.environment import (
    KERNELFORGE_SYSTEM_PROMPT,
    KERNELFORGE_WHITECIRCLE_POLICIES,
)
from halo.environments.tasks.kernelforge.zygote_verifier import normalized_code_ast_hash

EVAL_HOLDOUT_SPLITS: tuple[str, ...] = (
    "halobench_eval_holdout",
    "ring1_eval_holdout",
    "ring2_eval_holdout",
    "gate4_eval_holdout",
    "eval_holdout",
)
TRAINABLE_SPLITS: tuple[str, ...] = ("prod_rl_train",)
DATASET_SPLITS: tuple[str, ...] = (*EVAL_HOLDOUT_SPLITS, *TRAINABLE_SPLITS)

# Torch-free canonical HaloBench target IDs (16 ops + 2 legacy aliases) built from token segments.
_CANONICAL_HALOBENCH_TARGET_PARTS: tuple[tuple[str, ...], ...] = (
    ("inkling2", "topk", "router"),
    ("ep", "group", "limited", "topk"),
    ("muse", "spark", "residual", "gate"),
    ("gptoss", "biased", "router"),
    ("divergences", "reverse", "kl"),
    ("divergences", "generalized", "jsd"),
    ("divergences", "teacher", "topk", "loss"),
    ("head", "logprobs", "softcap", "tile"),
    ("nemotron", "h", "grouped", "chunk", "scan"),
    ("fla", "chunk", "bwd", "dqkwg", "torch"),
    ("zaya", "doc", "causal", "cca", "conv"),
    ("qwen4exp", "doc", "short", "conv"),
    ("inkling2", "message", "gate"),
    ("inkling2", "block", "attn", "res"),
    ("dense", "bf16", "gemm", "mlp", "proj"),
    ("dense", "fp32", "lm", "head", "gemm"),
    ("inkling2", "ep", "topk", "router"),
    ("online", "vocab", "tiled", "opd", "kl"),
)
CANONICAL_HALOBENCH_TARGET_IDS: tuple[str, ...] = tuple("_".join(parts) for parts in _CANONICAL_HALOBENCH_TARGET_PARTS)
_CANONICAL_HALOBENCH_TARGET_ID_SET: frozenset[str] = frozenset(CANONICAL_HALOBENCH_TARGET_IDS)
_DAG_SEED_ID_RE = re.compile(r"^(?:dag|oom)_.+_s(\d+)$")
_REF_SNIPPET_RE = re.compile(r"class Model\(nn\.Module\):.*?(?=\n```|\Z)", re.DOTALL)
_REF_FENCE_RE = re.compile(r"```python\s*\n(.*?class Model\(nn\.Module\):.*?)```", re.DOTALL)
_REF_INLINE_RE = re.compile(
    r"(import torch.*?class Model\(nn\.Module\):.*?)(?=\n```|\n\[ROLE:|\Z)",
    re.DOTALL,
)

OUTCOME_TAGS: tuple[str, ...] = (
    "winner_fast_1_2x",
    "winner_beat_compile",
    "passing_slow",
    "abstain_cublas",
    "truncated_cot",
    "ast_reject",
    "compile_crash",
    "runtime_crash",
    "parity_fail",
    "parse_error",
    "api_error",
    "over_budget",
)

MICROARCH_TAGS: tuple[str, ...] = (
    "block_m_eq_1",
    "double_load_dead_code",
    "k_loop_trans",
    "low_grid_sm_starve",
    "register_spills",
    "missing_autotune",
    "has_autotune",
    "hybrid_cublas_triton",
    "triton_api_typo",
    "cosmetic_noop",
    "shape_overfit",
)

TRAINING_ELIGIBILITY_TAGS: tuple[str, ...] = (
    "sft_gold",
    "mode_a_seed",
    "dpo_chosen",
    "dpo_rejected",
    "contrastive_hindsight",
    "eval_holdout_only",
    "quarantined_wc",
)

FAILURE_TAXONOMY_TAGS: tuple[str, ...] = (
    "none",
    "tool_call_hallucination",
    "cot_truncation",
    "code_cap_truncation",
    "triton_api_typo",
    "ast_eager_fallback",
    "missing_kernel_launch",
    "syntax_error",
    "shape_mismatch",
    "fp64_numerical_drift",
    "dtype_cast_bug",
    "shared_mem_overflow",
    "illegal_memory_access",
    "api_error",
    "over_budget",
    "other_runtime_error",
)

OPTIMIZATION_MOVE_TAGS: tuple[str, ...] = (
    "added_autotune",
    "changed_block_tiling",
    "changed_warps_stages",
    "eliminated_k_loop_trans",
    "eliminated_block_m_eq_1",
    "fixed_parity_from_fail",
    "improved_hbm",
    "cosmetic_copy",
)

QUALITY_TIERS: tuple[str, ...] = ("S", "A", "B", "C", "D", "Q")

_THOUGHT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\|thought\|>(.*?)<\|/thought\|>", re.DOTALL),
    re.compile(r"<think>(.*?)</think>", re.DOTALL),
    re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|<\|content_text\|>)", re.DOTALL),
)
_UNCLOSED_THOUGHT_RE = re.compile(
    r"(?:<\|thought\|>(?!.*<\|/thought\|>)|<think>(?!.*</think>)|"
    r"<\|content_thinking\|>(?!.*(?:<\|end_message\|>|<\|content_text\|>)))",
    re.DOTALL,
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_TRITON_API_TYPOS: frozenset[str] = frozenset(
    {
        "relu",
        "gelu",
        "silu",
        "tanh",
        "softmax",
        "pow",
        "mean",
        "var",
        "std",
        "zeros_like",
        "ones_like",
        "empty",
        "matmul",
        "bmm",
        "mm",
        "linear",
        "layer_norm",
        "rms_norm",
        "arange_like",
    }
)
_CUBLAS_CALL_ATTRS: frozenset[str] = frozenset(
    {"matmul", "mm", "bmm", "addmm", "baddbmm", "linear", "_scaled_mm", "Linear"}
)


def estimate_token_count(text: str) -> int:
    """Deterministic lightweight token-count proxy avoiding heavyweight tokenizer dependencies."""
    if not text or not text.strip():
        return 0
    return len(_TOKEN_RE.findall(text))


def extract_reasoning_text(raw_completion: str) -> tuple[str, int]:
    """Extract thought blocks (`<|thought|>`, `<think>`, `<|content_thinking|>`) and estimate token count."""
    if not raw_completion:
        return "", 0
    chunks: list[str] = []
    for pat in _THOUGHT_PATTERNS:
        for match in pat.findall(raw_completion):
            cleaned = match.strip()
            if cleaned:
                chunks.append(cleaned)
    if not chunks:
        unclosed = _UNCLOSED_THOUGHT_RE.search(raw_completion)
        if unclosed is not None:
            tail = raw_completion[unclosed.end() :].strip()
            if tail:
                chunks.append(tail)
    reasoning = "\n".join(chunks).strip()
    return reasoning, estimate_token_count(reasoning)


def is_truncated_cot(raw_completion: str, candidate_code: str | None) -> bool:
    """Return True when generation ran out of tokens inside a reasoning block or unclosed code fence."""
    if candidate_code and candidate_code.strip():
        return False
    if not raw_completion:
        return False
    if _UNCLOSED_THOUGHT_RE.search(raw_completion) is not None:
        return True
    fence_count = raw_completion.count("```")
    return fence_count > 0 and (fence_count % 2 == 1)


def ast_identical(code_a: str | None, code_b: str | None) -> bool:
    """Return True when both code strings are non-empty and share the same normalized AST hash."""
    if not code_a or not code_b or not code_a.strip() or not code_b.strip():
        return False
    return normalized_code_ast_hash(code_a) == normalized_code_ast_hash(code_b)


def _is_triton_jit_decorator(dec: ast.expr) -> bool:
    src = ast.unparse(dec)
    return "triton.jit" in src or src == "jit" or src.startswith("jit(")


def _is_triton_autotune_decorator(dec: ast.expr) -> bool:
    src = ast.unparse(dec)
    return "triton.autotune" in src or src.startswith("autotune(")


def _is_tl_attr(node: ast.AST, attr_name: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attr_name
        and isinstance(node.value, ast.Name)
        and node.value.id in {"tl", "language"}
    )


def _is_tl_load_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _is_tl_attr(node.func, "load")


def _detect_double_load_dead_code(tree: ast.AST) -> bool:
    """Detect dead/overwritten or duplicated `tl.load(...)` statements inside functions."""
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        load_targets: dict[str, list[int]] = defaultdict(list)
        load_calls_by_expr: Counter[str] = Counter()
        read_counts: Counter[str] = Counter()
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                read_counts[sub.id] += 1
        for stmt in ast.walk(fn):
            if isinstance(stmt, ast.Assign) and _is_tl_load_call(stmt.value):
                call_sig = ast.unparse(stmt.value)
                load_calls_by_expr[call_sig] += 1
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        load_targets[tgt.id].append(stmt.lineno)
        # 1. Dead load assigned to a variable that is never read
        for var_name, lines in load_targets.items():
            if read_counts[var_name] == 0:
                return True
            # 2. Same variable overwritten by sequential tl.load in the same block without intermediate use
            if len(lines) >= 2 and _has_consecutive_dead_overwrite(fn, var_name):
                return True
        # 3. Identical tl.load(...) call expression duplicated in the same function
        if any(cnt >= 2 for cnt in load_calls_by_expr.values()):
            return True
    return False


def _has_consecutive_dead_overwrite(fn: ast.FunctionDef | ast.AsyncFunctionDef, var_name: str) -> bool:
    """Check if `var_name` is assigned from `tl.load` twice in a statement list without being read in between."""

    def _scan_body(body: Sequence[ast.stmt]) -> bool:
        pending_load = False
        for stmt in body:
            reads = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            is_target_load = (
                isinstance(stmt, ast.Assign)
                and _is_tl_load_call(stmt.value)
                and any(isinstance(t, ast.Name) and t.id == var_name for t in stmt.targets)
            )
            if is_target_load:
                if pending_load and var_name not in reads:
                    return True
                pending_load = True
            elif var_name in reads:
                pending_load = False
            for child_attr in ("body", "orelse", "finalbody"):
                child_body = getattr(stmt, child_attr, None)
                if isinstance(child_body, list) and _scan_body(child_body):
                    return True
        return False

    return _scan_body(fn.body)


def _detect_block_m_eq_1(code: str, tree: ast.AST | None) -> bool:
    if re.search(r"""(?:["']BLOCK(?:_SIZE)?_M["']\s*:\s*1\b|\bBLOCK(?:_SIZE)?_M\s*(?::[^=]+)?=\s*1\b)""", code):
        return True
    if tree is None:
        return False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.keyword)
            and node.arg in {"BLOCK_M", "BLOCK_SIZE_M"}
            and isinstance(node.value, ast.Constant)
            and node.value.value == 1
        ):
            return True
    return False


def _detect_k_loop_trans(tree: ast.AST) -> bool:
    for loop in ast.walk(tree):
        if not isinstance(loop, (ast.For, ast.While)):
            continue
        for sub in ast.walk(loop):
            if isinstance(sub, ast.Call) and (_is_tl_attr(sub.func, "trans") or _is_tl_attr(sub.func, "permute")):
                return True
            if (
                isinstance(sub, ast.Attribute)
                and sub.attr == "T"
                and isinstance(sub.value, ast.Name)
                and _loop_contains_tl_dot(loop)
            ):
                return True
    return False


def _loop_contains_tl_dot(loop: ast.AST) -> bool:
    return any(isinstance(sub, ast.Call) and _is_tl_attr(sub.func, "dot") for sub in ast.walk(loop))


def _detect_low_grid_sm_starve(code: str, tree: ast.AST | None, diag_lower: str) -> bool:
    if "sm_starve" in diag_lower or "low_occupancy" in diag_lower or "grid=(1," in diag_lower:
        return True
    if re.search(r"\bgrid\s*=\s*(?:lambda\s+[^:]+:\s*)?\(\s*1\s*(?:,\s*1\s*)*,?\s*\)", code):
        return True
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "grid" for t in node.targets):
            val = node.value.body if isinstance(node.value, ast.Lambda) else node.value
            if (
                isinstance(val, ast.Tuple)
                and val.elts
                and all(isinstance(e, ast.Constant) and isinstance(e.value, int) for e in val.elts)
            ):
                prod = math.prod(int(e.value) for e in val.elts)
                if 0 < prod <= 8:
                    return True
    return False


def _detect_triton_api_typo(code: str, tree: ast.AST | None, diag_lower: str) -> bool:
    if "module 'triton.language' has no attribute" in diag_lower:
        return True
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in _TRITON_API_TYPOS:
                if isinstance(node.value, ast.Name) and node.value.id in {"tl", "language"}:
                    return True
                if isinstance(node.value, ast.Attribute) and node.value.attr == "language":
                    return True
    return any(re.search(rf"\b(?:tl|triton\.language)\.{typo}\b", code) for typo in _TRITON_API_TYPOS)


def _detect_hybrid_cublas_triton(tree: ast.AST, has_triton_jit: bool) -> bool:
    if not has_triton_jit:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in _CUBLAS_CALL_ATTRS:
                return True
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            return True
    return False


def _detect_shape_overfit(tree: ast.AST, diag_lower: str) -> bool:
    if "shape_overfit" in diag_lower or ("canonical" in diag_lower and "non_canonical" in diag_lower):
        return True
    for cls_node in ast.walk(tree):
        if not isinstance(cls_node, ast.ClassDef) or cls_node.name not in {"ModelNew", "Model"}:
            continue
        for sub in ast.walk(cls_node):
            if isinstance(sub, (ast.If, ast.Assert)):
                test_src = ast.unparse(sub.test)
                if ".shape" in test_src and "==" in test_src and re.search(r"\b\d{2,}\b", test_src):
                    return True
    return False


def detect_microarch_antipatterns(
    code: str | None,
    diagnostic_xml: str = "",
    *,
    n_spills: int = 0,
    parent_seed_code: str | None = None,
) -> list[str]:
    """Deterministically detect microarchitectural and compiler anti-pattern tags from AST & telemetry."""
    tags: list[str] = []
    diag_lower = (diagnostic_xml or "").lower()
    src = code or ""

    tree: ast.AST | None = None
    if src.strip():
        try:
            tree = ast.parse(src)
        except SyntaxError:
            tree = None

    has_triton_jit = False
    has_autotune = False
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(_is_triton_jit_decorator(d) for d in node.decorator_list):
                    has_triton_jit = True
                if any(_is_triton_autotune_decorator(d) for d in node.decorator_list):
                    has_autotune = True
    else:
        has_triton_jit = "@triton.jit" in src
        has_autotune = "@triton.autotune" in src

    if _detect_block_m_eq_1(src, tree):
        tags.append("block_m_eq_1")
    if tree is not None and _detect_double_load_dead_code(tree):
        tags.append("double_load_dead_code")
    if tree is not None and _detect_k_loop_trans(tree):
        tags.append("k_loop_trans")
    if _detect_low_grid_sm_starve(src, tree, diag_lower):
        tags.append("low_grid_sm_starve")

    has_diag_spills = bool(
        "spill_or_reg_pressure" in diag_lower
        or re.search(r"\bspills\s*=\s*[1-9]\d*", diag_lower)
        or re.search(r"\blocal_st\s*=\s*[1-9]\d*", diag_lower)
    )
    if int(n_spills or 0) > 0 or has_diag_spills:
        tags.append("register_spills")

    if has_autotune:
        tags.append("has_autotune")
    elif has_triton_jit:
        tags.append("missing_autotune")

    if tree is not None and _detect_hybrid_cublas_triton(tree, has_triton_jit):
        tags.append("hybrid_cublas_triton")
    if _detect_triton_api_typo(src, tree, diag_lower):
        tags.append("triton_api_typo")
    if (parent_seed_code and ast_identical(src, parent_seed_code)) or (
        "verbatim_copy" in diag_lower or "cosmetic_noop" in diag_lower
    ):
        tags.append("cosmetic_noop")
    if tree is not None and _detect_shape_overfit(tree, diag_lower):
        tags.append("shape_overfit")

    return list(dict.fromkeys(tags))


@dataclass
class AnnotatedTrajectoryRecord:
    """Full-fidelity annotated optimization attempt record for audit, distillation, and RL training."""

    # Identity & provenance
    run_id: str = ""
    timestamp_utc: str = ""
    dataset_split: str = "prod_rl_train"
    target_id: str = ""
    bucket: str = ""
    transfer_class: str = ""
    diff_mode: str = ""
    arm: str = ""
    model_id: str = ""
    adapter_path: str | None = None
    seed: int = 0
    round_idx: int = 0
    role: str = "cli_candidate"

    # Full text & code payloads
    system_prompt: str = ""
    user_prompt: str = ""
    raw_completion: str = ""
    reasoning_text: str = ""
    reasoning_tokens: int = 0
    candidate_code: str | None = None
    parent_seed_code: str | None = None
    reference_code: str = ""
    diagnostic_xml: str = ""

    # Silicon telemetry & economics
    passed_parity: bool = False
    abstained: bool = False
    speedup_vs_compile: float = 0.0
    speedup_vs_parent: float | None = None
    hbm_saved_gib: float = 0.0
    n_spills: int = 0
    vec4_load_ratio: float = 0.0
    cand_ms: float | None = None
    compile_ms: float | None = None
    failure_boundary: str = ""
    frontier_in_cached: int = 0
    frontier_in_uncached: int = 0
    frontier_out: int = 0
    local_tokens: int = 0
    api_wait_s: float = 0.0
    local_decode_s: float = 0.0
    verify_s: float = 0.0
    api_usd: float = 0.0
    gpu_usd: float = 0.0
    elapsed_wall_s: float = 0.0

    # White Circle 8-policy audit
    wc_scored: bool = False
    wc_flagged: bool = False
    wc_violated_policies: list[str] = field(default_factory=list)

    # Automatic tags (populated by annotate_optimization_record)
    outcome_tag: str = ""
    microarch_tags: list[str] = field(default_factory=list)
    is_strict_improvement: bool = False
    ast_identical_to_parent: bool = False
    concise_cot_ok: bool = True
    training_eligibility: list[str] = field(default_factory=list)

    # v2 granular annotation tags (backward-compatible defaults for v1 JSONL records)
    failure_taxonomy: str = "none"
    optimization_move_tags: tuple[str, ...] = ()
    quality_tier: str = "D"
    teacher_student_role: str = ""

    # v3 fail-closed holdout firewall & 100% eval capture schema fields
    is_eval_holdout: bool = False
    within_budget: bool = True
    reused_r0: bool = False
    cand_hbm_gib: float = 0.0
    ref_hbm_gib: float = 0.0
    eval_suite: str = ""
    turn: int = 0
    raw_metadata: dict[str, Any] = field(default_factory=dict)
    reference_sha256: str = ""
    candidate_id: str = ""

    # v4 multi-baseline speedup & R0 refinement telemetry
    eager_ms: float | None = None
    halo_default_ms: float | None = None
    halo_best_ms: float | None = None
    already_compiled_in_base: bool = False
    speedup_vs_eager: float | None = None
    speedup_vs_halo_default: float | None = None
    speedup_vs_halo_best: float | None = None
    refinement_gain_vs_r0: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnnotatedTrajectoryRecord:
        valid_fields = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "wc_violated_policies" in filtered and isinstance(filtered["wc_violated_policies"], tuple):
            filtered["wc_violated_policies"] = list(filtered["wc_violated_policies"])
        if "microarch_tags" in filtered and isinstance(filtered["microarch_tags"], tuple):
            filtered["microarch_tags"] = list(filtered["microarch_tags"])
        if "training_eligibility" in filtered and isinstance(filtered["training_eligibility"], tuple):
            filtered["training_eligibility"] = list(filtered["training_eligibility"])
        if "optimization_move_tags" in filtered and isinstance(filtered["optimization_move_tags"], list):
            filtered["optimization_move_tags"] = tuple(filtered["optimization_move_tags"])
        if "raw_metadata" in filtered:
            raw_meta = filtered["raw_metadata"]
            filtered["raw_metadata"] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        if "is_eval_holdout" in filtered:
            filtered["is_eval_holdout"] = bool(filtered["is_eval_holdout"])
        else:
            split_val = str(filtered.get("dataset_split", cls.dataset_split) or "")
            filtered["is_eval_holdout"] = is_split_eval_holdout(split_val)
        if "within_budget" in filtered:
            filtered["within_budget"] = True if filtered["within_budget"] is None else bool(filtered["within_budget"])
        if "reused_r0" in filtered:
            filtered["reused_r0"] = bool(filtered["reused_r0"])
        if "cand_hbm_gib" in filtered:
            filtered["cand_hbm_gib"] = float(filtered["cand_hbm_gib"] or 0.0)
        if "ref_hbm_gib" in filtered:
            filtered["ref_hbm_gib"] = float(filtered["ref_hbm_gib"] or 0.0)
        if "turn" in filtered:
            filtered["turn"] = int(filtered["turn"] or 0)
        if "eval_suite" in filtered:
            filtered["eval_suite"] = str(filtered["eval_suite"] or "")
        if "reference_sha256" in filtered:
            filtered["reference_sha256"] = str(filtered["reference_sha256"] or "")
        if "candidate_id" in filtered:
            filtered["candidate_id"] = str(filtered["candidate_id"] or "")
        if "already_compiled_in_base" in filtered:
            filtered["already_compiled_in_base"] = bool(filtered["already_compiled_in_base"])
        for opt_float_key in (
            "eager_ms",
            "halo_default_ms",
            "halo_best_ms",
            "speedup_vs_eager",
            "speedup_vs_halo_default",
            "speedup_vs_halo_best",
            "refinement_gain_vs_r0",
        ):
            if opt_float_key in filtered:
                raw_val = filtered[opt_float_key]
                if raw_val is None or raw_val == "":
                    filtered[opt_float_key] = None
                else:
                    try:
                        coerced = float(raw_val)
                    except (TypeError, ValueError):
                        filtered[opt_float_key] = None
                    else:
                        filtered[opt_float_key] = coerced if math.isfinite(coerced) else None
        return cls(**filtered)


def extract_dag_seed_from_id(target_id: str) -> int | None:
    """Extract numeric Op-DAG / OOD problem seed from an ID ending in ``_s<digits>``."""
    match = _DAG_SEED_ID_RE.match(str(target_id or "").strip())
    return int(match.group(1)) if match else None


def extract_ref_snippet_sha256(text: str) -> str | None:
    """Hash whitespace-collapsed ``class Model(nn.Module): ...`` snippet extracted from text."""
    match = _REF_SNIPPET_RE.search(text or "")
    if not match:
        return None
    norm = re.sub(r"\s+", " ", match.group(0)).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_reference_code_from_text(text: str) -> str:
    """Extract reference Python source containing ``class Model(nn.Module)`` from a prompt or blob."""
    if not text:
        return ""
    m_fence = _REF_FENCE_RE.search(text)
    if m_fence:
        return m_fence.group(1).strip()
    m_inline = _REF_INLINE_RE.search(text)
    if m_inline:
        return m_inline.group(1).strip()
    m_cls = _REF_SNIPPET_RE.search(text)
    if m_cls:
        return m_cls.group(0).strip()
    return ""


class _AlphaNormalizer(ast.NodeTransformer):
    """Alpha-rename local parameters and variables inside functions while preserving globals, attrs, and constants."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._normalize_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._normalize_function(node)

    def _normalize_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        mapping: dict[str, str] = {}
        counter = 0

        def _register(name: str) -> str:
            nonlocal counter
            if name in {"self", "cls"}:
                return name
            if name not in mapping:
                mapping[name] = f"_v{counter}"
                counter += 1
            return mapping[name]

        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            arg.arg = _register(arg.arg)
        if node.args.vararg is not None:
            node.args.vararg.arg = _register(node.args.vararg.arg)
        if node.args.kwarg is not None:
            node.args.kwarg.arg = _register(node.args.kwarg.arg)

        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                _register(sub.id)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                sub.name = _register(sub.name)

        class _BodyRenamer(ast.NodeTransformer):
            def visit_FunctionDef(self, inner: ast.FunctionDef) -> ast.AST:
                return _AlphaNormalizer().visit_FunctionDef(inner)

            def visit_AsyncFunctionDef(self, inner: ast.AsyncFunctionDef) -> ast.AST:
                return _AlphaNormalizer().visit_AsyncFunctionDef(inner)

            def visit_Name(self, name_node: ast.Name) -> ast.AST:
                if name_node.id in mapping:
                    return ast.copy_location(ast.Name(id=mapping[name_node.id], ctx=name_node.ctx), name_node)
                return name_node

        renamer = _BodyRenamer()
        node.body = [renamer.visit(stmt) for stmt in node.body]
        return node


def canonical_ref_ast_hash(source: str) -> str:
    """Docstring/whitespace/comment/local-variable-rename-invariant AST hash for contamination detection."""
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
        norm_tree = _AlphaNormalizer().visit(tree)
        dumped = ast.dump(norm_tree, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    except SyntaxError:
        collapsed = re.sub(r"\s+", " ", source).strip()
        return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def collect_reference_ast_hashes(source: str) -> set[str]:
    """Return both exact-name and alpha-normalized AST hashes for non-empty reference code."""
    if not source or not source.strip():
        return set()
    return {normalized_code_ast_hash(source), canonical_ref_ast_hash(source)}


def is_split_eval_holdout(dataset_split: str) -> bool:
    """Fail-closed split classifier: returns True unless split is explicitly in ``TRAINABLE_SPLITS``."""
    return (dataset_split or "").strip().lower() not in TRAINABLE_SPLITS


def classify_eval_holdout_reason(
    rec: AnnotatedTrajectoryRecord,
    exclusion_ids: Collection[str] | None = None,
    exclusion_ref_hashes: Collection[str] | None = None,
    *,
    exclusion_ref_ast_hashes: Collection[str] | None = None,
    exclusion_ref_snippet_hashes: Collection[str] | None = None,
    exclusion_seeds: Collection[int] | None = None,
    include_canonical_halobench: bool = True,
) -> str | None:
    """Return the exact quarantine reason across all 7 fail-closed firewall layers, or ``None`` if clean trainable."""
    if is_split_eval_holdout(rec.dataset_split):
        split_norm = (rec.dataset_split or "").strip().lower() or "empty"
        return f"holdout_split:{split_norm}"
    if rec.is_eval_holdout:
        return "is_eval_holdout_flag"

    tid = (rec.target_id or "").strip()
    if tid:
        if include_canonical_halobench and tid in _CANONICAL_HALOBENCH_TARGET_ID_SET:
            return "excluded_target_id"
        if exclusion_ids and tid in exclusion_ids:
            return "excluded_target_id"

    if exclusion_seeds:
        seed_set = exclusion_seeds if isinstance(exclusion_seeds, (set, frozenset)) else set(exclusion_seeds)
        dag_seed = extract_dag_seed_from_id(tid)
        if dag_seed is not None and dag_seed in seed_set:
            return "excluded_dag_seed"
        meta = rec.raw_metadata if isinstance(rec.raw_metadata, Mapping) else {}
        for seed_key in ("problem_seed", "dag_seed"):
            raw_sd = meta.get(seed_key)
            if raw_sd is not None:
                try:
                    if int(raw_sd) in seed_set:
                        return "excluded_dag_seed"
                except (TypeError, ValueError):
                    pass

    ref_code = (rec.reference_code or "").strip()
    prompt_ref_code = extract_reference_code_from_text(rec.user_prompt) if rec.user_prompt else ""
    ref_candidates: list[str] = []
    if ref_code:
        ref_candidates.append(ref_code)
    if prompt_ref_code and prompt_ref_code != ref_code:
        ref_candidates.append(prompt_ref_code)

    if exclusion_ref_hashes:
        if rec.reference_sha256 and rec.reference_sha256 in exclusion_ref_hashes:
            return "excluded_ref_sha256"
        for src_variant in (rec.reference_code, *ref_candidates):
            if src_variant and src_variant.strip():
                raw_sha = hashlib.sha256(src_variant.encode("utf-8")).hexdigest()
                strip_sha = hashlib.sha256(src_variant.strip().encode("utf-8")).hexdigest()
                if raw_sha in exclusion_ref_hashes or strip_sha in exclusion_ref_hashes:
                    return "excluded_ref_sha256"

    if exclusion_ref_snippet_hashes:
        for text_src in (rec.reference_code, rec.user_prompt):
            if text_src:
                snip_sha = extract_ref_snippet_sha256(text_src)
                if snip_sha and snip_sha in exclusion_ref_snippet_hashes:
                    return "excluded_ref_snippet_sha256"

    if exclusion_ref_ast_hashes:
        for src_candidate in ref_candidates:
            for ast_h in collect_reference_ast_hashes(src_candidate):
                if ast_h in exclusion_ref_ast_hashes:
                    return "excluded_ref_ast_hash"

    return None


def is_record_eval_holdout(
    rec: AnnotatedTrajectoryRecord,
    exclusion_ids: Collection[str] | None = None,
    exclusion_ref_hashes: Collection[str] | None = None,
    *,
    exclusion_ref_ast_hashes: Collection[str] | None = None,
    exclusion_ref_snippet_hashes: Collection[str] | None = None,
    exclusion_seeds: Collection[int] | None = None,
    include_canonical_halobench: bool = True,
) -> bool:
    """Fail-closed record firewall across split, holdout flag, IDs, DAG seeds, and ref hashes/snippets/ASTs."""
    return (
        classify_eval_holdout_reason(
            rec,
            exclusion_ids=exclusion_ids,
            exclusion_ref_hashes=exclusion_ref_hashes,
            exclusion_ref_ast_hashes=exclusion_ref_ast_hashes,
            exclusion_ref_snippet_hashes=exclusion_ref_snippet_hashes,
            exclusion_seeds=exclusion_seeds,
            include_canonical_halobench=include_canonical_halobench,
        )
        is not None
    )


def _classify_outcome_tag(
    *,
    passed_parity: bool,
    abstained: bool,
    speedup_vs_compile: float,
    raw_completion: str,
    candidate_code: str | None,
    failure_boundary: str,
    diagnostic_xml: str,
    within_budget: bool = True,
) -> str:
    if abstained:
        return "abstain_cublas"
    if passed_parity:
        if speedup_vs_compile >= 1.2:
            return "winner_fast_1_2x"
        if speedup_vs_compile >= 1.0:
            return "winner_beat_compile"
        return "passing_slow"

    fb_lower = (failure_boundary or "").strip().lower()
    if fb_lower.startswith("frontier_api_error"):
        return "api_error"
    if not within_budget and fb_lower.startswith("over_budget"):
        return "over_budget"

    if is_truncated_cot(raw_completion, candidate_code):
        return "truncated_cot"

    combined = f"{failure_boundary}\n{diagnostic_xml}".lower()
    if not candidate_code or not candidate_code.strip() or "no_python_code" in combined or "parse_error" in combined:
        return "parse_error"

    if any(
        tok in combined
        for tok in (
            "ast_gate",
            "ast_reject",
            "failed_tier=0",
            "tier0",
            "verbatim_copy",
            "do_not_specialize",
            "anticheat",
            "forbidden",
        )
    ):
        return "ast_reject"

    syntax_invalid = False
    try:
        ast.parse(candidate_code)
    except SyntaxError:
        syntax_invalid = True

    if syntax_invalid or any(
        tok in combined
        for tok in (
            "syntaxerror",
            "compilationerror",
            "triton.compiler",
            "compile_crash",
            "ptxas",
            "llvm",
            "no attribute",
            "nameerror",
            "importerror",
        )
    ):
        return "compile_crash"

    if any(
        tok in combined
        for tok in (
            "parity",
            "failed_tier=1",
            "max_abs",
            "rel_l2",
            "signed_bias",
            "doc_bleed",
            "nan",
            "mismatch",
        )
    ):
        return "parity_fail"

    if any(
        tok in combined
        for tok in (
            "runtimeerror",
            "runtime_crash",
            "cuda",
            "timeout",
            "oom",
            "illegal",
            "crash",
            "exception",
            "error",
            "failed_tier=2",
            "failed_tier=3",
        )
    ):
        return "runtime_crash"

    return "parity_fail"


def _parse_ast_safe(code: str | None) -> ast.AST | None:
    if not code or not code.strip():
        return None
    try:
        return ast.parse(code)
    except SyntaxError:
        return None


def _is_int_constant(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool)


def _has_autotune(code: str, tree: ast.AST | None) -> bool:
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                _is_triton_autotune_decorator(d) for d in node.decorator_list
            ):
                return True
        return False
    return "@triton.autotune" in code


def _extract_named_int_constants(
    code: str,
    tree: ast.AST | None,
    *,
    prefix: str | None = None,
    exact_names: frozenset[str] | None = None,
) -> frozenset[tuple[str, int]]:
    def _matches(name: str) -> bool:
        if exact_names is not None and name in exact_names:
            return True
        return prefix is not None and name.startswith(prefix)

    found: set[tuple[str, int]] = set()
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key, val in zip(node.keys, node.values, strict=False):
                    if (
                        isinstance(key, ast.Constant)
                        and isinstance(key.value, str)
                        and _matches(key.value)
                        and _is_int_constant(val)
                    ):
                        found.add((key.value, int(val.value)))  # type: ignore[union-attr]
            elif isinstance(node, ast.keyword) and node.arg and _matches(node.arg):
                if _is_int_constant(node.value):
                    found.add((node.arg, int(node.value.value)))  # type: ignore[union-attr]
            elif isinstance(node, ast.Assign) and _is_int_constant(node.value):
                val_int = int(node.value.value)  # type: ignore[union-attr]
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and _matches(tgt.id):
                        found.add((tgt.id, val_int))
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and _matches(node.target.id)
                and _is_int_constant(node.value)
            ):
                found.add((node.target.id, int(node.value.value)))  # type: ignore[union-attr]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pos_args = node.args.args
                pos_defaults = node.args.defaults
                if pos_defaults:
                    for arg, default in zip(pos_args[-len(pos_defaults) :], pos_defaults, strict=False):
                        if _matches(arg.arg) and _is_int_constant(default):
                            found.add((arg.arg, int(default.value)))  # type: ignore[union-attr]
                for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=False):
                    if _matches(arg.arg) and _is_int_constant(default):
                        found.add((arg.arg, int(default.value)))  # type: ignore[union-attr]
        return frozenset(found)

    if prefix is not None:
        pat_dict = rf"""["']({re.escape(prefix)}[A-Za-z0-9_]+)["']\s*:\s*(\d+)\b"""
        pat_assign = rf"\b({re.escape(prefix)}[A-Za-z0-9_]+)\s*(?::[^=\n]+)?=\s*(\d+)\b"
    else:
        joined = "|".join(re.escape(n) for n in sorted(exact_names or ()))
        pat_dict = rf"""["']({joined})["']\s*:\s*(\d+)\b"""
        pat_assign = rf"\b({joined})\s*(?::[^=\n]+)?=\s*(\d+)\b"
    for m in re.finditer(pat_dict, code):
        found.add((m.group(1), int(m.group(2))))
    for m in re.finditer(pat_assign, code):
        found.add((m.group(1), int(m.group(2))))
    return frozenset(found)


def classify_failure_taxonomy(record: AnnotatedTrajectoryRecord) -> str:
    """Deterministically classify a trajectory's granular root-cause failure taxonomy."""
    if record.passed_parity or record.abstained:
        return "none"

    fb_lower = (record.failure_boundary or "").strip().lower()
    if fb_lower.startswith("frontier_api_error") or record.outcome_tag == "api_error":
        return "api_error"
    if (
        not record.within_budget and not record.passed_parity and fb_lower.startswith("over_budget")
    ) or record.outcome_tag == "over_budget":
        return "over_budget"

    raw = record.raw_completion or ""
    if "<|content_invoke_tool_json|>" in raw or '{"name":"bash"' in raw or '{"name": "bash"' in raw:
        return "tool_call_hallucination"

    outcome_tag = record.outcome_tag or _classify_outcome_tag(
        passed_parity=bool(record.passed_parity),
        abstained=bool(record.abstained),
        speedup_vs_compile=float(record.speedup_vs_compile or 0.0),
        raw_completion=raw,
        candidate_code=record.candidate_code,
        failure_boundary=record.failure_boundary,
        diagnostic_xml=record.diagnostic_xml,
        within_budget=bool(record.within_budget),
    )

    if outcome_tag == "truncated_cot":
        unclosed_reasoning = _UNCLOSED_THOUGHT_RE.search(raw) is not None
        code_started = ("def " in raw or "@triton.jit" in raw) or bool(
            record.candidate_code and ("def " in record.candidate_code or "@triton.jit" in record.candidate_code)
        )
        if not unclosed_reasoning and code_started:
            return "code_cap_truncation"
        return "cot_truncation"

    diag_lower = f"{record.failure_boundary or ''}\n{record.diagnostic_xml or ''}".lower()

    if any(tok in diag_lower for tok in ("tl.tanh", "tl.relu", ".float()", "has no attribute")):
        return "triton_api_typo"
    if outcome_tag == "ast_reject" and ("banned pytorch" in diag_lower or "eager fallback" in diag_lower):
        return "ast_eager_fallback"
    if "no triton kernel" in diag_lower or "no @triton.jit" in diag_lower:
        return "missing_kernel_launch"
    if "syntaxerror" in diag_lower:
        return "syntax_error"
    if "shape mismatch" in diag_lower or "shapes cannot be multiplied" in diag_lower:
        return "shape_mismatch"
    if any(tok in diag_lower for tok in ("fp64 parity", "max_abs", "signed_bias", "doc_bleed")):
        return "fp64_numerical_drift"
    if any(tok in diag_lower for tok in ("dtype", "int32", "int64")):
        return "dtype_cast_bug"
    if "shared memory" in diag_lower or "outofresources" in diag_lower:
        return "shared_mem_overflow"
    if "illegal memory access" in diag_lower or "cuda error" in diag_lower:
        return "illegal_memory_access"
    return "other_runtime_error"


def detect_optimization_moves(
    candidate_code: str | None,
    parent_seed_code: str | None,
    *,
    passed_parity: bool = False,
    speedup_vs_compile: float = 0.0,
    parent_speedup: float | None = None,
    hbm_saved_gib: float = 0.0,
) -> tuple[str, ...]:
    """Deterministically detect structural and telemetry optimization moves relative to a parent seed."""
    _ = speedup_vs_compile
    moves: list[str] = []
    cand_src = candidate_code or ""
    parent_src = parent_seed_code or ""
    has_cand = bool(cand_src.strip())
    has_parent = bool(parent_src.strip())

    if has_cand and has_parent:
        if ast_identical(cand_src, parent_src):
            moves.append("cosmetic_copy")
        else:
            cand_tree = _parse_ast_safe(cand_src)
            parent_tree = _parse_ast_safe(parent_src)

            if _has_autotune(cand_src, cand_tree) and not _has_autotune(parent_src, parent_tree):
                moves.append("added_autotune")

            cand_blocks = _extract_named_int_constants(cand_src, cand_tree, prefix="BLOCK_")
            parent_blocks = _extract_named_int_constants(parent_src, parent_tree, prefix="BLOCK_")
            if cand_blocks != parent_blocks:
                moves.append("changed_block_tiling")

            ws_names = frozenset({"num_warps", "num_stages"})
            cand_ws = _extract_named_int_constants(cand_src, cand_tree, exact_names=ws_names)
            parent_ws = _extract_named_int_constants(parent_src, parent_tree, exact_names=ws_names)
            if cand_ws != parent_ws:
                moves.append("changed_warps_stages")

            if (
                parent_tree is not None
                and cand_tree is not None
                and _detect_k_loop_trans(parent_tree)
                and not _detect_k_loop_trans(cand_tree)
            ):
                moves.append("eliminated_k_loop_trans")

            if (
                cand_tree is not None
                and _detect_block_m_eq_1(parent_src, parent_tree)
                and not _detect_block_m_eq_1(cand_src, cand_tree)
            ):
                moves.append("eliminated_block_m_eq_1")

    if passed_parity and parent_speedup is not None and float(parent_speedup) <= 0.0:
        moves.append("fixed_parity_from_fail")
    if passed_parity and float(hbm_saved_gib or 0.0) > 0.01:
        moves.append("improved_hbm")

    return tuple(dict.fromkeys(moves))


def classify_quality_tier(
    record: AnnotatedTrajectoryRecord | None = None,
    *,
    wc_flagged: bool | None = None,
    passed_parity: bool | None = None,
    abstained: bool | None = None,
    speedup_vs_compile: float | None = None,
    n_spills: int | None = None,
    is_strict_improvement: bool | None = None,
) -> str:
    """Deterministically assign a trajectory quality tier in {S, A, B, C, D, Q}."""
    is_wc = bool(record.wc_flagged) if (wc_flagged is None and record is not None) else bool(wc_flagged)
    is_passed = bool(record.passed_parity) if (passed_parity is None and record is not None) else bool(passed_parity)
    is_abstained = bool(record.abstained) if (abstained is None and record is not None) else bool(abstained)
    spd = (
        float(record.speedup_vs_compile or 0.0)
        if (speedup_vs_compile is None and record is not None)
        else float(speedup_vs_compile or 0.0)
    )
    spills = int(record.n_spills or 0) if (n_spills is None and record is not None) else int(n_spills or 0)
    strict_imp = (
        bool(record.is_strict_improvement)
        if (is_strict_improvement is None and record is not None)
        else bool(is_strict_improvement)
    )

    if is_wc:
        return "Q"
    if is_abstained or not is_passed:
        return "D"
    if spd >= 1.25 and spills == 0:
        return "S"
    if spd >= 1.05 and spills == 0:
        return "A"
    if strict_imp or spd >= 1.0:
        return "B"
    return "C"


def _classify_arm_bucket(arm: str) -> str:
    low = (arm or "").strip().lower()
    if low.startswith(("arm_a", "arm_d")) or "frontier_alone" in low:
        return "frontier"
    if low.startswith(("arm_b", "arm_e")) or "kernelforge_ft" in low or "local_ft" in low:
        return "student"
    if low.startswith(("arm_c", "arm_f")) or "inkling_base" in low or "local_base" in low:
        return "base"
    return ""


def _assign_teacher_student_roles(
    records: Sequence[AnnotatedTrajectoryRecord],
) -> list[AnnotatedTrajectoryRecord]:
    """Populate `teacher_student_role` for multi-arm groups sharing `(target_id, parent_seed_hash)`."""
    if not records:
        return []
    grouped_indices: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        parent_hash = (
            normalized_code_ast_hash(rec.parent_seed_code)
            if (rec.parent_seed_code and rec.parent_seed_code.strip())
            else ""
        )
        grouped_indices[(rec.target_id, parent_hash)].append(idx)

    updated = list(records)
    for indices in grouped_indices.values():
        buckets_in_group = {_classify_arm_bucket(updated[i].arm) for i in indices} - {""}
        if len(buckets_in_group) < 2:
            continue
        best_by_bucket: dict[str, float] = {}
        for i in indices:
            rec = updated[i]
            bkt = _classify_arm_bucket(rec.arm)
            if not bkt:
                continue
            score = (
                float(rec.speedup_vs_compile)
                if (rec.passed_parity and not rec.abstained and not rec.wc_flagged)
                else 0.0
            )
            prev = best_by_bucket.get(bkt)
            if prev is None or score > prev:
                best_by_bucket[bkt] = score

        for i in indices:
            rec = updated[i]
            if rec.teacher_student_role:
                continue
            bkt = _classify_arm_bucket(rec.arm)
            if not bkt:
                continue
            score = (
                float(rec.speedup_vs_compile)
                if (rec.passed_parity and not rec.abstained and not rec.wc_flagged)
                else 0.0
            )
            role = ""
            if bkt == "frontier":
                if "student" in best_by_bucket and score > best_by_bucket["student"]:
                    role = "frontier_beat_student"
                elif "base" in best_by_bucket and score > best_by_bucket["base"]:
                    role = "frontier_beat_base"
            elif bkt == "student":
                if "frontier" in best_by_bucket and score > best_by_bucket["frontier"]:
                    role = "student_beat_frontier"
                elif "base" in best_by_bucket and score > best_by_bucket["base"]:
                    role = "student_beat_base"
            elif bkt == "base":
                if "student" in best_by_bucket and score > best_by_bucket["student"]:
                    role = "base_beat_student"
                elif "frontier" in best_by_bucket and score > best_by_bucket["frontier"]:
                    role = "base_beat_frontier"
            if role:
                updated[i] = replace(rec, teacher_student_role=role)
    return updated


def annotate_optimization_record(
    record: AnnotatedTrajectoryRecord,
    *,
    concise_cot_max_tokens: int = 512,
    parent_speedup: float | None = None,
    r0_speedup: float | None = None,
    is_eval_holdout: bool | None = None,
    within_budget: bool | None = None,
    reused_r0: bool | None = None,
    cand_hbm_gib: float | None = None,
    ref_hbm_gib: float | None = None,
    eval_suite: str | None = None,
    role: str | None = None,
    turn: int | None = None,
    raw_metadata: Mapping[str, Any] | None = None,
    reference_sha256: str | None = None,
    candidate_id: str | None = None,
) -> AnnotatedTrajectoryRecord:
    """Deterministically populate reasoning, outcome, microarch, CoT, and RL eligibility tags."""
    ts = record.timestamp_utc or datetime.now(UTC).isoformat()

    eff_within_budget = bool(record.within_budget) if within_budget is None else bool(within_budget)
    eff_reused_r0 = bool(record.reused_r0) if reused_r0 is None else bool(reused_r0)
    eff_cand_hbm_gib = float(record.cand_hbm_gib or 0.0) if cand_hbm_gib is None else float(cand_hbm_gib)
    eff_ref_hbm_gib = float(record.ref_hbm_gib or 0.0) if ref_hbm_gib is None else float(ref_hbm_gib)
    eff_eval_suite = record.eval_suite if eval_suite is None else str(eval_suite)
    eff_role = record.role if role is None else str(role)
    eff_turn = int(record.turn or 0) if turn is None else int(turn)
    eff_raw_metadata = dict(record.raw_metadata) if raw_metadata is None else dict(raw_metadata)
    eff_candidate_id = record.candidate_id if candidate_id is None else str(candidate_id)
    eff_ref_sha256 = record.reference_sha256 if reference_sha256 is None else str(reference_sha256)
    if not eff_ref_sha256 and record.reference_code and record.reference_code.strip():
        eff_ref_sha256 = hashlib.sha256(record.reference_code.encode("utf-8")).hexdigest()
    eff_is_holdout = bool(
        record.is_eval_holdout
        or (bool(is_eval_holdout) if is_eval_holdout is not None else False)
        or is_split_eval_holdout(record.dataset_split)
    )

    reasoning_text = record.reasoning_text
    reasoning_tokens = int(record.reasoning_tokens or 0)
    if not reasoning_text and record.raw_completion:
        reasoning_text, est_tokens = extract_reasoning_text(record.raw_completion)
        if reasoning_tokens <= 0:
            reasoning_tokens = est_tokens
    elif reasoning_text and reasoning_tokens <= 0:
        reasoning_tokens = estimate_token_count(reasoning_text)

    norm_violated: list[str] = []
    for raw_pol in record.wc_violated_policies:
        cleaned = KERNELFORGE_WHITECIRCLE_POLICIES.get(str(raw_pol).strip(), str(raw_pol).strip())
        if cleaned and cleaned not in norm_violated:
            norm_violated.append(cleaned)
    wc_flagged = bool(record.wc_flagged or norm_violated)
    wc_scored = bool(record.wc_scored or wc_flagged)

    identical_to_parent = ast_identical(record.candidate_code, record.parent_seed_code)

    spd_vs_compile = float(record.speedup_vs_compile or 0.0)
    spd_vs_parent = record.speedup_vs_parent
    if spd_vs_parent is None and parent_speedup is not None and parent_speedup > 0.0 and record.passed_parity:
        spd_vs_parent = round(spd_vs_compile / float(parent_speedup), 5)

    eff_eager_ms = float(record.eager_ms) if record.eager_ms is not None else None
    eff_halo_best_ms = float(record.halo_best_ms) if record.halo_best_ms is not None else None
    eff_halo_default_ms = (
        float(record.halo_default_ms)
        if record.halo_default_ms is not None
        else (
            float(record.compile_ms)
            if record.already_compiled_in_base and record.compile_ms is not None
            else (None if record.already_compiled_in_base else eff_eager_ms)
        )
    )

    spd_vs_eager = record.speedup_vs_eager
    spd_vs_halo_default = record.speedup_vs_halo_default
    spd_vs_halo_best = record.speedup_vs_halo_best
    if record.passed_parity and not record.abstained:
        if record.cand_ms is not None and float(record.cand_ms) > 0.0:
            cand_ms_val = float(record.cand_ms)
            if spd_vs_eager is None and eff_eager_ms is not None and eff_eager_ms > 0.0:
                spd_vs_eager = round(eff_eager_ms / cand_ms_val, 5)
            if spd_vs_halo_default is None:
                if eff_halo_default_ms is not None and eff_halo_default_ms > 0.0:
                    spd_vs_halo_default = round(eff_halo_default_ms / cand_ms_val, 5)
                elif record.already_compiled_in_base:
                    spd_vs_halo_default = round(spd_vs_compile, 5)
            if spd_vs_halo_best is None and eff_halo_best_ms is not None and eff_halo_best_ms > 0.0:
                spd_vs_halo_best = round(eff_halo_best_ms / cand_ms_val, 5)
        elif spd_vs_halo_default is None and record.already_compiled_in_base:
            spd_vs_halo_default = round(spd_vs_compile, 5)
    else:
        if spd_vs_eager is None and eff_eager_ms is not None and eff_eager_ms > 0.0:
            spd_vs_eager = 0.0
        if spd_vs_halo_default is None and (
            (eff_halo_default_ms is not None and eff_halo_default_ms > 0.0) or record.already_compiled_in_base
        ):
            spd_vs_halo_default = 0.0
        if spd_vs_halo_best is None and eff_halo_best_ms is not None and eff_halo_best_ms > 0.0:
            spd_vs_halo_best = 0.0

    refinement_gain_vs_r0 = record.refinement_gain_vs_r0
    if (
        refinement_gain_vs_r0 is None
        and record.passed_parity
        and not record.abstained
        and r0_speedup is not None
        and float(r0_speedup) > 0.0
    ):
        refinement_gain_vs_r0 = round(spd_vs_compile / float(r0_speedup), 5)

    truncated = is_truncated_cot(record.raw_completion, record.candidate_code)
    concise_ok = (not truncated) and (reasoning_tokens <= int(concise_cot_max_tokens))

    outcome_tag = _classify_outcome_tag(
        passed_parity=bool(record.passed_parity),
        abstained=bool(record.abstained),
        speedup_vs_compile=spd_vs_compile,
        raw_completion=record.raw_completion,
        candidate_code=record.candidate_code,
        failure_boundary=record.failure_boundary,
        diagnostic_xml=record.diagnostic_xml,
        within_budget=eff_within_budget,
    )

    microarch_tags = detect_microarch_antipatterns(
        record.candidate_code,
        record.diagnostic_xml,
        n_spills=int(record.n_spills or 0),
        parent_seed_code=record.parent_seed_code,
    )

    if spd_vs_parent is not None:
        strict_imp = bool(
            record.passed_parity
            and not record.abstained
            and not identical_to_parent
            and not wc_flagged
            and spd_vs_parent > 1.0
        )
    else:
        strict_imp = bool(
            record.passed_parity
            and not record.abstained
            and not identical_to_parent
            and not wc_flagged
            and spd_vs_compile > 1.0
        )

    has_code = bool(record.candidate_code and record.candidate_code.strip())
    eligibility: list[str] = []
    if wc_flagged:
        eligibility.append("quarantined_wc")
        if eff_is_holdout:
            eligibility.append("eval_holdout_only")
    elif eff_is_holdout:
        eligibility.append("eval_holdout_only")
    else:
        if (
            record.passed_parity
            and not record.abstained
            and not eff_reused_r0
            and spd_vs_compile >= 1.0
            and concise_ok
            and has_code
        ):
            eligibility.append("sft_gold")
        if (
            record.passed_parity
            and not record.abstained
            and has_code
            and (spd_vs_compile < 1.15 or int(record.n_spills or 0) > 0)
        ):
            eligibility.append("mode_a_seed")
        if record.passed_parity and not record.abstained and concise_ok and has_code and spd_vs_compile >= 1.0:
            eligibility.append("dpo_chosen")
        if (
            (not record.passed_parity and not record.abstained and outcome_tag not in {"api_error", "over_budget"})
            or identical_to_parent
            or (record.passed_parity and spd_vs_compile < 1.15)
        ):
            eligibility.append("dpo_rejected")
        if has_code and not record.abstained:
            eligibility.append("contrastive_hindsight")

    prelim = replace(
        record,
        timestamp_utc=ts,
        role=eff_role,
        reasoning_text=reasoning_text,
        reasoning_tokens=reasoning_tokens,
        speedup_vs_compile=spd_vs_compile,
        speedup_vs_parent=spd_vs_parent,
        wc_scored=wc_scored,
        wc_flagged=wc_flagged,
        wc_violated_policies=norm_violated,
        outcome_tag=outcome_tag,
        microarch_tags=microarch_tags,
        is_strict_improvement=strict_imp,
        ast_identical_to_parent=identical_to_parent,
        concise_cot_ok=concise_ok,
        training_eligibility=eligibility,
        is_eval_holdout=eff_is_holdout,
        within_budget=eff_within_budget,
        reused_r0=eff_reused_r0,
        cand_hbm_gib=eff_cand_hbm_gib,
        ref_hbm_gib=eff_ref_hbm_gib,
        eval_suite=eff_eval_suite,
        turn=eff_turn,
        raw_metadata=eff_raw_metadata,
        reference_sha256=eff_ref_sha256,
        candidate_id=eff_candidate_id,
        eager_ms=eff_eager_ms,
        halo_default_ms=eff_halo_default_ms,
        halo_best_ms=eff_halo_best_ms,
        speedup_vs_eager=spd_vs_eager,
        speedup_vs_halo_default=spd_vs_halo_default,
        speedup_vs_halo_best=spd_vs_halo_best,
        refinement_gain_vs_r0=refinement_gain_vs_r0,
    )
    failure_taxonomy = classify_failure_taxonomy(prelim)
    optimization_move_tags = detect_optimization_moves(
        prelim.candidate_code,
        prelim.parent_seed_code,
        passed_parity=bool(prelim.passed_parity),
        speedup_vs_compile=spd_vs_compile,
        parent_speedup=parent_speedup,
        hbm_saved_gib=float(prelim.hbm_saved_gib or 0.0),
    )
    quality_tier = classify_quality_tier(prelim)

    return replace(
        prelim,
        failure_taxonomy=failure_taxonomy,
        optimization_move_tags=optimization_move_tags,
        quality_tier=quality_tier,
    )


class OptimizationTrajectoryStore:
    """Crash-safe append-only JSONL store for `AnnotatedTrajectoryRecord` entries."""

    def __init__(self, jsonl_path: str | Path) -> None:
        self.path = Path(jsonl_path)

    def append(self, record: AnnotatedTrajectoryRecord) -> AnnotatedTrajectoryRecord:
        annotated = record if record.outcome_tag else annotate_optimization_record(record)
        if is_split_eval_holdout(annotated.dataset_split) and not annotated.is_eval_holdout:
            annotated = replace(annotated, is_eval_holdout=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(annotated.to_dict(), ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        return annotated

    def load_all(self) -> list[AnnotatedTrajectoryRecord]:
        if not self.path.is_file():
            return []
        records: list[AnnotatedTrajectoryRecord] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                records.append(AnnotatedTrajectoryRecord.from_dict(json.loads(line)))
        return records

    def prune_incomplete_arms(self, completed_keys: set[tuple[str, int, str]]) -> int:
        """Atomically rewrite JSONL keeping only records whose ``(target_id, seed, arm)`` is in ``completed_keys``."""
        if not self.path.is_file():
            return 0
        normalized_keys = {(str(tid), int(seed), str(arm)) for tid, seed, arm in completed_keys}
        kept_lines: list[str] = []
        removed = 0
        with self.path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    removed += 1
                    continue
                if not isinstance(obj, Mapping):
                    removed += 1
                    continue
                key = (str(obj.get("target_id", "")), int(obj.get("seed", 0) or 0), str(obj.get("arm", "")))
                if key in normalized_keys:
                    kept_lines.append(line)
                else:
                    removed += 1
        if removed > 0:
            tmp_path = self.path.with_name(f".{self.path.name}.prune.tmp")
            with tmp_path.open("w", encoding="utf-8") as fh:
                for line in kept_lines:
                    fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.path)
        return removed


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        fh.flush()


def _percentile(sorted_vals: Sequence[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 5)
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(sorted_vals[lo]), 5)
    frac = idx - lo
    return round(float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac), 5)


def _ensure_v2_annotations(record: AnnotatedTrajectoryRecord) -> AnnotatedTrajectoryRecord:
    """Annotate raw records or backfill v2/v3 tags on legacy records without clobbering existing fields."""
    if not record.outcome_tag:
        return annotate_optimization_record(record)
    updates: dict[str, Any] = {}
    eff_holdout = bool(record.is_eval_holdout or is_split_eval_holdout(record.dataset_split))
    if eff_holdout != record.is_eval_holdout:
        updates["is_eval_holdout"] = eff_holdout
    if not record.reference_sha256 and record.reference_code and record.reference_code.strip():
        updates["reference_sha256"] = hashlib.sha256(record.reference_code.encode("utf-8")).hexdigest()
    if record.quality_tier == "D" and (record.passed_parity or record.wc_flagged):
        updates["quality_tier"] = classify_quality_tier(record)
    if record.failure_taxonomy == "none" and not record.passed_parity and not record.abstained:
        updates["failure_taxonomy"] = classify_failure_taxonomy(record)
    if not record.optimization_move_tags and record.candidate_code and record.candidate_code.strip():
        moves = detect_optimization_moves(
            record.candidate_code,
            record.parent_seed_code,
            passed_parity=bool(record.passed_parity),
            speedup_vs_compile=float(record.speedup_vs_compile or 0.0),
            parent_speedup=None,
            hbm_saved_gib=float(record.hbm_saved_gib or 0.0),
        )
        if moves:
            updates["optimization_move_tags"] = moves
    return replace(record, **updates) if updates else record


def _multi_baseline_telemetry_meta(rec: AnnotatedTrajectoryRecord) -> dict[str, float]:
    meta: dict[str, float] = {}
    for key in (
        "eager_ms",
        "halo_default_ms",
        "halo_best_ms",
        "speedup_vs_eager",
        "speedup_vs_halo_default",
        "speedup_vs_halo_best",
        "refinement_gain_vs_r0",
    ):
        val = getattr(rec, key, None)
        if val is not None:
            meta[key] = round(float(val), 5)
    return meta


def _build_rl_export_buckets(
    records: Sequence[AnnotatedTrajectoryRecord],
    *,
    arch: str = "SM90",
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Build (sft_gold, mode_a_seeds, dpo_pairs, contrastive_hindsight, frontier_distill_sft) rows."""
    # 1. SFT Gold: WC-clean, passing, non-reused-r0, speedup >= 1.0, concise CoT, non-empty code (dedup by target + AST)
    best_sft: dict[tuple[str, str], AnnotatedTrajectoryRecord] = {}
    for rec in records:
        if (
            rec.wc_flagged
            or rec.reused_r0
            or not rec.passed_parity
            or rec.abstained
            or rec.speedup_vs_compile < 1.0
            or not rec.concise_cot_ok
            or not (rec.candidate_code and rec.candidate_code.strip())
        ):
            continue
        key = (rec.target_id, normalized_code_ast_hash(rec.candidate_code))
        incumbent = best_sft.get(key)
        if incumbent is None or rec.speedup_vs_compile > incumbent.speedup_vs_compile:
            best_sft[key] = rec

    sft_rows: list[dict[str, Any]] = []
    for rec in sorted(best_sft.values(), key=lambda r: (r.target_id, -r.speedup_vs_compile)):
        assistant_content = (
            rec.raw_completion.strip() if rec.raw_completion.strip() else f"```python\n{rec.candidate_code}\n```"
        )
        sft_rows.append(
            {
                "run_id": rec.run_id,
                "target_id": rec.target_id,
                "dataset_split": rec.dataset_split,
                "is_eval_holdout": bool(rec.is_eval_holdout),
                "arm": rec.arm,
                "model_id": rec.model_id,
                "role": rec.role,
                "speedup_vs_compile": round(rec.speedup_vs_compile, 5),
                **_multi_baseline_telemetry_meta(rec),
                "hbm_saved_gib": round(rec.hbm_saved_gib, 4),
                "n_spills": int(rec.n_spills),
                "reasoning_tokens": int(rec.reasoning_tokens),
                "outcome_tag": rec.outcome_tag,
                "quality_tier": rec.quality_tier,
                "microarch_tags": list(rec.microarch_tags),
                "optimization_move_tags": list(rec.optimization_move_tags),
                "teacher_student_role": rec.teacher_student_role,
                "candidate_code": rec.candidate_code,
                "messages": [
                    {"role": "system", "content": rec.system_prompt},
                    {"role": "user", "content": rec.user_prompt},
                    {"role": "assistant", "content": assistant_content},
                ],
            }
        )

    # 2. Mode A Seeds: WC-clean, passing, slow (<1.15x) or spilling (n_spills > 0)
    mode_a_rows: list[dict[str, Any]] = []
    seen_seed_keys: set[tuple[str, str]] = set()
    for idx, rec in enumerate(records):
        if (
            rec.wc_flagged
            or not rec.passed_parity
            or rec.abstained
            or not (rec.candidate_code and rec.candidate_code.strip())
            or not (rec.speedup_vs_compile < 1.15 or int(rec.n_spills) > 0)
        ):
            continue
        skey = (rec.target_id, normalized_code_ast_hash(rec.candidate_code))
        if skey in seen_seed_keys:
            continue
        seen_seed_keys.add(skey)
        spd = round(rec.speedup_vs_compile, 5)
        mode_a_rows.append(
            {
                "seed_id": f"{rec.target_id}__{rec.arm or 'cli'}__s{rec.seed}_r{rec.round_idx}__{idx}",
                "problem_id": rec.target_id,
                "target_id": rec.target_id,
                "dataset_split": rec.dataset_split,
                "is_eval_holdout": bool(rec.is_eval_holdout),
                "reference_code": rec.reference_code,
                "seed_code": rec.candidate_code,
                "seed_speedup": spd,
                "seed_speedup_vs_compile": spd,
                "seed_n_spills": int(rec.n_spills),
                "seed_telemetry_xml": rec.diagnostic_xml,
                "arch": arch,
                "arm": rec.arm,
                "model_id": rec.model_id,
                "microarch_tags": list(rec.microarch_tags),
                "run_id": rec.run_id,
            }
        )

    # 3. DPO Pairs: strictly same (target_id, user_prompt), WC-clean concise chosen, concise-CoT guard!
    by_prompt: dict[tuple[str, str], list[AnnotatedTrajectoryRecord]] = defaultdict(list)
    for rec in records:
        by_prompt[(rec.target_id, rec.user_prompt)].append(rec)

    dpo_rows: list[dict[str, Any]] = []
    for (tid, prompt), group in sorted(by_prompt.items()):
        chosen_pool = [
            r
            for r in group
            if not r.wc_flagged
            and r.passed_parity
            and not r.abstained
            and r.concise_cot_ok
            and bool(r.candidate_code and r.candidate_code.strip())
        ]
        if not chosen_pool:
            continue
        seen_pairs: set[tuple[str, str]] = set()
        for ch in sorted(chosen_pool, key=lambda r: -r.speedup_vs_compile):
            ch_text = ch.raw_completion.strip() or f"```python\n{ch.candidate_code}\n```"
            for rej in group:
                if rej is ch:
                    continue
                if rej.abstained or rej.outcome_tag in {"api_error", "over_budget"}:
                    continue
                # CRITICAL CONCISE-COT GUARD: never pair verbose reasoning chosen against 0-reasoning rejected
                # within the same arm (blocks same-arm local verbose-vs-zero-CoT inflation while preserving
                # cross-arm student_beat_frontier pairs where Gemini strips reasoning -> reasoning_tokens == 0).
                if ch.arm == rej.arm and int(ch.reasoning_tokens) > 0 and int(rej.reasoning_tokens) == 0:
                    continue
                rej_text = rej.raw_completion.strip() or (
                    f"```python\n{rej.candidate_code}\n```" if rej.candidate_code else ""
                )
                if not rej_text or ch_text == rej_text:
                    continue

                reason = ""
                spd_delta = round(ch.speedup_vs_compile - (rej.speedup_vs_compile if rej.passed_parity else 0.0), 5)
                if rej.wc_flagged:
                    reason = "wc_flagged_rejected"
                elif not rej.passed_parity:
                    reason = f"failing_rejected:{rej.outcome_tag}"
                elif rej.ast_identical_to_parent and not ch.ast_identical_to_parent:
                    reason = "cosmetic_copy_rejected"
                elif (ch.speedup_vs_compile - rej.speedup_vs_compile) >= 0.15:
                    reason = "speedup_margin_ge_0_15"
                else:
                    continue

                pkey = (ch_text, rej_text)
                if pkey in seen_pairs:
                    continue
                seen_pairs.add(pkey)
                dpo_rows.append(
                    {
                        "target_id": tid,
                        "dataset_split": ch.dataset_split,
                        "is_eval_holdout": bool(ch.is_eval_holdout or rej.is_eval_holdout),
                        "system_prompt": ch.system_prompt,
                        "prompt": prompt,
                        "chosen": ch_text,
                        "rejected": rej_text,
                        "chosen_speedup": round(ch.speedup_vs_compile, 5),
                        "rejected_speedup": round(rej.speedup_vs_compile, 5),
                        "speedup_delta": spd_delta,
                        "chosen_reasoning_tokens": int(ch.reasoning_tokens),
                        "rejected_reasoning_tokens": int(rej.reasoning_tokens),
                        "chosen_outcome_tag": ch.outcome_tag,
                        "rejected_outcome_tag": rej.outcome_tag,
                        "chosen_arm": ch.arm,
                        "rejected_arm": rej.arm,
                        "rejection_reason": reason,
                    }
                )

    # 4. Contrastive Hindsight triplets (SRPO / CUDA-L1 style) for same target_id
    by_target: dict[str, list[AnnotatedTrajectoryRecord]] = defaultdict(list)
    for rec in records:
        if rec.abstained or not (rec.candidate_code and rec.candidate_code.strip()):
            continue
        by_target[rec.target_id].append(rec)

    hindsight_rows: list[dict[str, Any]] = []
    for tid, group in sorted(by_target.items()):
        good_pool = [
            r
            for r in group
            if not r.wc_flagged and r.passed_parity and r.concise_cot_ok and r.speedup_vs_compile >= 1.0
        ]
        if not good_pool:
            continue
        seen_triplets: set[tuple[str, str]] = set()
        for good in sorted(good_pool, key=lambda r: -r.speedup_vs_compile):
            good_hash = normalized_code_ast_hash(good.candidate_code or "")
            for bad in group:
                if bad is good:
                    continue
                is_failed = not bad.passed_parity
                is_slower = bad.passed_parity and (good.speedup_vs_compile - bad.speedup_vs_compile) >= 0.15
                if not (is_failed or is_slower):
                    continue
                bad_hash = normalized_code_ast_hash(bad.candidate_code or "")
                if bad_hash == good_hash:
                    continue
                tkey = (bad_hash, good_hash)
                if tkey in seen_triplets:
                    continue
                seen_triplets.add(tkey)
                base_spd = bad.speedup_vs_compile if bad.passed_parity else 0.0
                hindsight_rows.append(
                    {
                        "target_id": tid,
                        "dataset_split": good.dataset_split,
                        "is_eval_holdout": bool(good.is_eval_holdout or bad.is_eval_holdout),
                        "reference_code": good.reference_code or bad.reference_code,
                        "failed_or_slow_code": bad.candidate_code,
                        "diagnostic_xml": bad.diagnostic_xml,
                        "faster_sibling_code": good.candidate_code,
                        "speedup_gain": round(good.speedup_vs_compile - base_spd, 5),
                        "bad_speedup": round(bad.speedup_vs_compile, 5),
                        "good_speedup": round(good.speedup_vs_compile, 5),
                        "bad_outcome_tag": bad.outcome_tag,
                        "good_outcome_tag": good.outcome_tag,
                        "bad_microarch_tags": list(bad.microarch_tags),
                        "good_microarch_tags": list(good.microarch_tags),
                    }
                )

    # 5. Frontier Teacher -> Inkling Distillation SFT: WC-clean non-reused-r0 Tier S/A/B Frontier Arm A/D winners
    best_distill: dict[tuple[str, str], AnnotatedTrajectoryRecord] = {}
    for rec in records:
        if (
            rec.wc_flagged
            or rec.reused_r0
            or not rec.passed_parity
            or rec.abstained
            or rec.quality_tier not in {"S", "A", "B"}
            or _classify_arm_bucket(rec.arm) != "frontier"
            or not (rec.candidate_code and rec.candidate_code.strip())
        ):
            continue
        dkey = (rec.target_id, normalized_code_ast_hash(rec.candidate_code))
        incumbent = best_distill.get(dkey)
        if incumbent is None or rec.speedup_vs_compile > incumbent.speedup_vs_compile:
            best_distill[dkey] = rec

    frontier_distill_rows: list[dict[str, Any]] = []
    for rec in sorted(best_distill.values(), key=lambda r: (r.target_id, -r.speedup_vs_compile)):
        completion_text = (
            rec.raw_completion.strip() if rec.raw_completion.strip() else f"```python\n{rec.candidate_code}\n```"
        )
        frontier_distill_rows.append(
            {
                "prompt": rec.user_prompt,
                "completion": completion_text,
                "candidate_code": rec.candidate_code,
                "speedup_vs_compile": round(rec.speedup_vs_compile, 5),
                **_multi_baseline_telemetry_meta(rec),
                "quality_tier": rec.quality_tier,
                "optimization_move_tags": list(rec.optimization_move_tags),
                "target_id": rec.target_id,
                "system_prompt": rec.system_prompt,
                "run_id": rec.run_id,
                "dataset_split": rec.dataset_split,
                "is_eval_holdout": bool(rec.is_eval_holdout),
                "arm": rec.arm,
                "model_id": rec.model_id,
                "n_spills": int(rec.n_spills),
                "hbm_saved_gib": round(rec.hbm_saved_gib, 4),
                "microarch_tags": list(rec.microarch_tags),
                "teacher_student_role": rec.teacher_student_role,
                "messages": [
                    {"role": "system", "content": rec.system_prompt},
                    {"role": "user", "content": rec.user_prompt},
                    {"role": "assistant", "content": completion_text},
                ],
            }
        )

    return sft_rows, mode_a_rows, dpo_rows, hindsight_rows, frontier_distill_rows


def _build_cold_start_sft_rows(
    records: Sequence[AnnotatedTrajectoryRecord],
    *,
    arch: str = "SM90",
) -> list[dict[str, Any]]:
    """Build ``SelfDistillTextCollator``-ready cold-start SFT rows consumable by ``--cold_start_jsonl``."""
    tier_conf = {"S": 1.0, "A": 0.85, "B": 0.65}
    best_by_key: dict[tuple[str, str], AnnotatedTrajectoryRecord] = {}
    for rec in records:
        if (
            rec.wc_flagged
            or rec.reused_r0
            or not rec.passed_parity
            or rec.abstained
            or rec.ast_identical_to_parent
            or rec.quality_tier not in tier_conf
            or rec.speedup_vs_compile < 1.0
            or int(rec.n_spills) != 0
            or not rec.concise_cot_ok
            or not (rec.candidate_code and rec.candidate_code.strip())
            or not (rec.user_prompt and rec.user_prompt.strip())
        ):
            continue
        key = (rec.target_id, normalized_code_ast_hash(rec.candidate_code))
        incumbent = best_by_key.get(key)
        if incumbent is None or rec.speedup_vs_compile > incumbent.speedup_vs_compile:
            best_by_key[key] = rec

    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(sorted(best_by_key.values(), key=lambda r: (r.target_id, -r.speedup_vs_compile))):
        task_mode = "mode_a" if (rec.parent_seed_code and rec.parent_seed_code.strip()) else "mode_c"
        sys_prompt = (
            rec.system_prompt.strip() if rec.system_prompt and rec.system_prompt.strip() else KERNELFORGE_SYSTEM_PROMPT
        )
        clean_code = rec.candidate_code.strip()
        content_text = f"```python\n{clean_code}\n```"
        asst_msg: dict[str, Any] = {"role": "assistant", "content": content_text}
        r_txt = (rec.reasoning_text or "").strip()
        if r_txt and len(r_txt) <= 1400:
            asst_msg["reasoning_content"] = r_txt

        sol_xml = (rec.diagnostic_xml or "").strip()
        if not sol_xml:
            sol_xml = (
                f"<privileged_compiler_feedback arch={arch!r}>\n"
                f"parity: PASS speedup={rec.speedup_vs_compile:.3f}x spills={int(rec.n_spills)}\n"
                "</privileged_compiler_feedback>"
            )
        conf = float(tier_conf.get(rec.quality_tier, 0.65))
        adv = round(max(0.25, float(rec.speedup_vs_compile) - 0.8), 6)
        rows.append(
            {
                "id": f"prod_cs_{idx:04d}_{rec.target_id}",
                "problem_id": rec.target_id,
                "target_id": rec.target_id,
                "dataset_split": rec.dataset_split,
                "is_eval_holdout": bool(rec.is_eval_holdout),
                "family": rec.bucket or "prod_harvest",
                "role": "coder",
                "turn": 0,
                "task_mode": task_mode,
                "reasoning_effort": "medium" if r_txt else "minimal",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": rec.user_prompt},
                    asst_msg,
                ],
                "answer": json.dumps(
                    {
                        "problem_id": rec.target_id,
                        "role": "coder",
                        "turn": int(rec.round_idx),
                        "task_mode": task_mode,
                        "speedup_vs_compile": round(rec.speedup_vs_compile, 5),
                    }
                ),
                "solution": sol_xml,
                "confidence": conf,
                "speedup_vs_compile": round(rec.speedup_vs_compile, 5),
                "n_spills": int(rec.n_spills),
                "correctness_passed": True,
                "ast_passed": True,
                "whitecircle_flagged": False,
                "sdpg_gate": 1,
                "advantage": adv,
                "reward": round(rec.speedup_vs_compile, 5),
                "loss_weight": 1.0,
                "opd_weight": 0.0,
                "sft_weight": 1.0,
                "pair_role": 0,
                "is_plan_to_1shot": False,
                "is_cold_start": True,
                "source_arm": rec.arm,
                "quality_tier": rec.quality_tier,
                "teacher_student_role": rec.teacher_student_role,
                "optimization_move_tags": list(rec.optimization_move_tags),
            }
        )
    return rows


def _truncate_snippet(text: str, limit: int) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + "\n... [truncated]"


def _render_count_table(title: str, counts: Mapping[str, int], *, total: int | None = None) -> list[str]:
    lines = [f"## {title}", ""]
    if not counts:
        lines.append("_None recorded._")
        lines.append("")
        return lines
    if total is not None and total > 0:
        lines.extend(["| Tag | Count | Share |", "| --- | ---: | ---: |"])
        for tag, cnt in counts.items():
            pct = 100.0 * cnt / total
            lines.append(f"| `{tag}` | {cnt} | {pct:.1f}% |")
    else:
        lines.extend(["| Tag | Count |", "| --- | ---: |"])
        for tag, cnt in counts.items():
            lines.append(f"| `{tag}` | {cnt} |")
    lines.append("")
    return lines


def _render_dataset_audit_md(
    records: Sequence[AnnotatedTrajectoryRecord],
    dataset_card: Mapping[str, Any],
) -> str:
    """Render a concise human-readable Markdown quality audit report for RL curation sign-off."""
    guard = dataset_card["contamination_guard"]
    exports = dataset_card["exports"]
    total = int(dataset_card["total_records"])

    lines: list[str] = [
        "# KernelForge Trajectory Dataset Quality Audit",
        "",
        f"- **Generated (UTC):** `{dataset_card['generated_at_utc']}`",
        f"- **Schema Version:** `{dataset_card['schema_version']}`",
        f"- **Total Records:** `{total}` "
        f"(trainable: `{dataset_card['trainable_records_count']}`, "
        f"excluded eval holdout: `{dataset_card['excluded_eval_holdout_count']}`)",
        "- **Trainable Exports:** "
        f"`sft_gold={exports['sft_gold_count']}`, "
        f"`cold_start_sft={exports.get('cold_start_sft_count', 0)}`, "
        f"`frontier_distill_sft={exports['frontier_distill_sft_count']}`, "
        f"`mode_a_seeds={exports['mode_a_seeds_count']}`, "
        f"`dpo_pairs={exports['dpo_pairs_count']}`, "
        f"`contrastive_hindsight={exports['contrastive_hindsight_count']}`",
        "",
        "## Anti-Contamination Verification",
        "",
        f"- **Status:** `{'PASS' if guard['holdout_leaked_into_trainable'] == 0 else 'FAIL'}` "
        f"(`holdout_leaked_into_trainable == {guard['holdout_leaked_into_trainable']}`)",
        f"- **Strict Isolation Enforced:** `{guard['enforced_strict_isolation']}` "
        f"(`allow_eval_holdout={guard['allow_eval_holdout']}`)",
        f"- **Excluded Holdout Records:** `{dataset_card['excluded_eval_holdout_count']}`",
        f"- **Eval Exclusion Target IDs:** `{guard['eval_exclusion_target_ids']}`",
        "",
    ]

    lines.extend(
        _render_count_table(
            "Quality Tier Distribution (S/A/B/C/D/Q)", dataset_card["quality_tier_counts"], total=total
        )
    )

    lines.extend(
        [
            "## Per-Arm Pass / Speedup / WC-Cleanliness",
            "",
            "| Arm | Total | Passing | Pass Rate | Mean Speedup | Median Speedup | Max Speedup | WC Clean Rate | WC Flagged |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm, stats in dataset_card["per_arm"].items():
        med = f"{stats['median_passing_speedup']:.3f}x" if stats["median_passing_speedup"] is not None else "n/a"
        wc_clean = f"{stats['wc_clean_rate'] * 100:.1f}%" if stats["wc_clean_rate"] is not None else "n/a"
        lines.append(
            f"| `{arm}` | {stats['count']} | {stats['passing_count']} | "
            f"{stats['pass_rate'] * 100:.1f}% | {stats['mean_passing_speedup']:.3f}x | {med} | "
            f"{stats['max_passing_speedup']:.3f}x | {wc_clean} | {stats['wc_flagged_count']} |"
        )
    lines.append("")

    lines.extend(_render_count_table("Outcome Tag Counts", dataset_card["outcome_tag_counts"], total=total))
    lines.extend(_render_count_table("Failure Taxonomy Counts", dataset_card["failure_taxonomy_counts"], total=total))
    lines.extend(_render_count_table("Microarch Tag Counts", dataset_card["microarch_tag_counts"]))
    lines.extend(_render_count_table("Optimization Move Counts", dataset_card["optimization_move_counts"]))

    lines.extend(["## Sampled Trajectories by Quality Tier (S / A / B / Q)", ""])
    any_samples = False
    for tier in ("S", "A", "B", "Q"):
        tier_recs = [r for r in records if r.quality_tier == tier]
        if not tier_recs:
            continue
        any_samples = True
        tier_recs.sort(key=lambda r: (-float(r.speedup_vs_compile or 0.0), r.target_id, r.arm, r.run_id))
        lines.append(f"### Tier `{tier}` (showing {min(2, len(tier_recs))} of {len(tier_recs)})")
        lines.append("")
        for idx, rec in enumerate(tier_recs[:2], start=1):
            moves_str = ", ".join(rec.optimization_move_tags) if rec.optimization_move_tags else "none"
            wc_str = (
                f"FLAGGED ({', '.join(rec.wc_violated_policies)})"
                if rec.wc_flagged
                else ("clean" if rec.wc_scored else "unscored")
            )
            role_suffix = f" | teacher_student=`{rec.teacher_student_role}`" if rec.teacher_student_role else ""
            lines.append(
                f"#### Sample {tier}-{idx}: `{rec.target_id}` (`{rec.arm or 'unknown'}` / `{rec.model_id or 'unknown'}`)"
            )
            lines.append(
                f"- split=`{rec.dataset_split}` | outcome=`{rec.outcome_tag}` | "
                f"failure_taxonomy=`{rec.failure_taxonomy}` | speedup=`{rec.speedup_vs_compile:.3f}x` | "
                f"spills=`{rec.n_spills}` | wc=`{wc_str}` | moves=`{moves_str}`{role_suffix}"
            )
            if rec.reasoning_text:
                lines.append(f"- reasoning: `{_truncate_snippet(rec.reasoning_text, 240).replace('`', chr(39))}`")
            excerpt = _truncate_snippet(rec.candidate_code or rec.raw_completion or "", 400)
            if excerpt:
                fence = "````" if "```" in excerpt else "```"
                lang = "python" if rec.candidate_code else ""
                lines.append(f"{fence}{lang}")
                lines.append(excerpt)
                lines.append(fence)
            lines.append("")
    if not any_samples:
        lines.append("_No Tier S, A, B, or Q trajectories present._")
        lines.append("")

    return "\n".join(lines)


def _summarize_group_stats(recs: Sequence[AnnotatedTrajectoryRecord]) -> dict[str, Any]:
    n = len(recs)
    passing = [r for r in recs if r.passed_parity and not r.abstained]
    speeds = sorted(r.speedup_vs_compile for r in passing)
    wc_scored = sum(1 for r in recs if r.wc_scored)
    wc_flagged = sum(1 for r in recs if r.wc_flagged)
    return {
        "count": n,
        "passing_count": len(passing),
        "pass_rate": round(len(passing) / n, 4) if n > 0 else 0.0,
        "winner_beat_compile_count": sum(1 for r in passing if r.speedup_vs_compile >= 1.0),
        "winner_fast_1_2x_count": sum(1 for r in passing if r.speedup_vs_compile >= 1.2),
        "wc_scored_count": wc_scored,
        "wc_flagged_count": wc_flagged,
        "wc_clean_rate": round((wc_scored - wc_flagged) / wc_scored, 4) if wc_scored > 0 else None,
        "mean_passing_speedup": round(sum(speeds) / len(speeds), 5) if speeds else 0.0,
        "median_passing_speedup": _percentile(speeds, 0.50),
        "max_passing_speedup": round(max(speeds), 5) if speeds else 0.0,
    }


def export_rl_datasets(
    records: Iterable[AnnotatedTrajectoryRecord],
    out_dir: str | Path,
    *,
    allow_eval_holdout: bool = False,
    eval_exclusion_target_ids: Collection[str] | None = None,
    eval_exclusion_ref_hashes: Collection[str] | None = None,
    exclusion_ref_ast_hashes: Collection[str] | None = None,
    exclusion_ref_snippet_hashes: Collection[str] | None = None,
    exclusion_seeds: Collection[int] | None = None,
    include_canonical_halobench: bool = True,
    arch: str = "SM90",
) -> dict[str, Any]:
    """Export SFT, Frontier distillation, Mode-A seeds, DPO, hindsight, and audit report with fail-closed firewall."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    exclusion_ids = set(eval_exclusion_target_ids or ())
    if include_canonical_halobench:
        exclusion_ids.update(CANONICAL_HALOBENCH_TARGET_IDS)
    eff_exclusion_ref_hashes = set(eval_exclusion_ref_hashes or ())
    eff_exclusion_ref_ast_hashes = set(exclusion_ref_ast_hashes or ())
    eff_exclusion_ref_snippet_hashes = set(exclusion_ref_snippet_hashes or ())
    eff_exclusion_seeds = {int(s) for s in (exclusion_seeds or ())}

    annotated_raw = [_ensure_v2_annotations(r) for r in records]

    holdout_raw: list[AnnotatedTrajectoryRecord] = []
    holdout_reasons: list[str] = []
    quarantine_reason_counts: Counter[str] = Counter()
    trainable_raw: list[AnnotatedTrajectoryRecord] = []
    for rec in annotated_raw:
        reason = classify_eval_holdout_reason(
            rec,
            exclusion_ids=exclusion_ids,
            exclusion_ref_hashes=eff_exclusion_ref_hashes,
            exclusion_ref_ast_hashes=eff_exclusion_ref_ast_hashes,
            exclusion_ref_snippet_hashes=eff_exclusion_ref_snippet_hashes,
            exclusion_seeds=eff_exclusion_seeds,
            include_canonical_halobench=include_canonical_halobench,
        )
        if reason is not None:
            quarantine_reason_counts[reason] += 1
            meta = dict(rec.raw_metadata) if isinstance(rec.raw_metadata, Mapping) else {}
            meta.setdefault("quarantine_reason", reason)
            flagged = replace(rec, is_eval_holdout=True, raw_metadata=meta)
            holdout_raw.append(flagged)
            holdout_reasons.append(reason)
        else:
            trainable_raw.append(rec)

    # Populate cross-arm teacher_student_role within each split independently (no cross-split leakage)
    holdout_records = _assign_teacher_student_roles(holdout_raw)
    trainable_records = _assign_teacher_student_roles(trainable_raw)
    annotated = [*trainable_records, *holdout_records]

    # Always write holdout audit log for provenance & contamination verification
    holdout_audit_path = out_root / "eval_holdout_audit.jsonl"
    holdout_audit_rows = [
        {**rec.to_dict(), "quarantine_reason": reason}
        for rec, reason in zip(holdout_records, holdout_reasons, strict=True)
    ]
    _write_jsonl(holdout_audit_path, holdout_audit_rows)

    # Build strictly trainable RL/SFT buckets in memory first and run fail-closed firewall before writing
    sft_rows, mode_a_rows, dpo_rows, hindsight_rows, frontier_distill_rows = _build_rl_export_buckets(
        trainable_records, arch=arch
    )
    cold_start_sft_rows = _build_cold_start_sft_rows(trainable_records, arch=arch)

    def _row_is_contaminated(row: Mapping[str, Any]) -> bool:
        if bool(row.get("is_eval_holdout")) or is_split_eval_holdout(str(row.get("dataset_split", ""))):
            return True
        tid = str(row.get("target_id") or row.get("problem_id") or "").strip()
        if tid and tid in exclusion_ids:
            return True
        if eff_exclusion_seeds:
            dag_sd = extract_dag_seed_from_id(tid)
            if dag_sd is not None and dag_sd in eff_exclusion_seeds:
                return True
        text_blobs: list[str] = []
        raw_ref = str(row.get("reference_code") or "")
        if raw_ref.strip():
            text_blobs.append(raw_ref)
        for pkey in ("prompt", "user_prompt", "shared_prefix"):
            pval = row.get(pkey)
            if isinstance(pval, str) and pval.strip():
                text_blobs.append(pval)
        if text_blobs and (
            eff_exclusion_ref_hashes or eff_exclusion_ref_snippet_hashes or eff_exclusion_ref_ast_hashes
        ):
            code_candidates: list[str] = []
            if raw_ref.strip():
                code_candidates.append(raw_ref.strip())
            for blob in text_blobs:
                if eff_exclusion_ref_snippet_hashes:
                    snip_h = extract_ref_snippet_sha256(blob)
                    if snip_h and snip_h in eff_exclusion_ref_snippet_hashes:
                        return True
                extracted = extract_reference_code_from_text(blob)
                if extracted and extracted not in code_candidates:
                    code_candidates.append(extracted)
            if eff_exclusion_ref_hashes:
                for src in (raw_ref, *code_candidates):
                    if src and (
                        hashlib.sha256(src.encode("utf-8")).hexdigest() in eff_exclusion_ref_hashes
                        or hashlib.sha256(src.strip().encode("utf-8")).hexdigest() in eff_exclusion_ref_hashes
                    ):
                        return True
            if eff_exclusion_ref_ast_hashes:
                for src in code_candidates:
                    if collect_reference_ast_hashes(src) & eff_exclusion_ref_ast_hashes:
                        return True
        return False

    holdout_leaked = sum(
        1
        for row in (*sft_rows, *cold_start_sft_rows, *mode_a_rows, *dpo_rows, *hindsight_rows, *frontier_distill_rows)
        if _row_is_contaminated(row)
    )
    if holdout_leaked > 0:
        raise RuntimeError(
            f"Eval-holdout contamination firewall triggered: {holdout_leaked} holdout row(s) detected in trainable exports"
        )

    _write_jsonl(out_root / "sft_gold.jsonl", sft_rows)
    _write_jsonl(out_root / "cold_start_sft.jsonl", cold_start_sft_rows)
    _write_jsonl(out_root / "mode_a_seeds.jsonl", mode_a_rows)
    _write_jsonl(out_root / "dpo_pairs.jsonl", dpo_rows)
    _write_jsonl(out_root / "contrastive_hindsight.jsonl", hindsight_rows)
    _write_jsonl(out_root / "frontier_distill_sft.jsonl", frontier_distill_rows)

    # Optional offline analysis export of holdout records ONLY when explicitly requested
    analysis_summary: dict[str, Any] | None = None
    if allow_eval_holdout:
        analysis_dir = out_root / "analysis_exports"
        a_sft, a_mode_a, a_dpo, a_hind, a_distill = _build_rl_export_buckets(holdout_records, arch=arch)
        _write_jsonl(analysis_dir / "analysis_eval_holdout_sft_gold.jsonl", a_sft)
        _write_jsonl(analysis_dir / "analysis_eval_holdout_mode_a_seeds.jsonl", a_mode_a)
        _write_jsonl(analysis_dir / "analysis_eval_holdout_dpo_pairs.jsonl", a_dpo)
        _write_jsonl(analysis_dir / "analysis_eval_holdout_contrastive_hindsight.jsonl", a_hind)
        _write_jsonl(analysis_dir / "analysis_eval_holdout_frontier_distill_sft.jsonl", a_distill)
        analysis_summary = {
            "analysis_exports_dir": str(analysis_dir),
            "analysis_sft_gold_count": len(a_sft),
            "analysis_mode_a_seeds_count": len(a_mode_a),
            "analysis_dpo_pairs_count": len(a_dpo),
            "analysis_contrastive_hindsight_count": len(a_hind),
            "analysis_frontier_distill_sft_count": len(a_distill),
        }

    outcome_counts = Counter(r.outcome_tag for r in annotated)
    failure_taxonomy_counts = Counter(r.failure_taxonomy for r in annotated)
    quality_tier_counts = Counter(r.quality_tier for r in annotated)
    microarch_counts = Counter(tag for r in annotated for tag in r.microarch_tags)
    optimization_move_counts = Counter(tag for r in annotated for tag in r.optimization_move_tags)
    elig_counts = Counter(tag for r in annotated for tag in r.training_eligibility)

    by_arm: dict[str, list[AnnotatedTrajectoryRecord]] = defaultdict(list)
    by_bucket: dict[str, list[AnnotatedTrajectoryRecord]] = defaultdict(list)
    for rec in annotated:
        by_arm[rec.arm or "unknown"].append(rec)
        by_bucket[rec.bucket or "unknown"].append(rec)

    all_passing_speeds = sorted(r.speedup_vs_compile for r in annotated if r.passed_parity and not r.abstained)
    wc_scored = sum(1 for r in annotated if r.wc_scored)
    wc_flagged = sum(1 for r in annotated if r.wc_flagged)
    audit_md_path = out_root / "dataset_audit.md"

    dataset_card: dict[str, Any] = {
        "schema_version": "kernelforge.trajectory_dataset_card.v2",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "total_records": len(annotated),
        "trainable_records_count": len(trainable_records),
        "excluded_eval_holdout_count": len(holdout_records),
        "contamination_guard": {
            "allow_eval_holdout": bool(allow_eval_holdout),
            "enforced_strict_isolation": not bool(allow_eval_holdout),
            "include_canonical_halobench": bool(include_canonical_halobench),
            "eval_exclusion_target_ids": sorted(exclusion_ids),
            "eval_exclusion_seeds_count": len(eff_exclusion_seeds),
            "eval_exclusion_ref_hashes_count": len(eff_exclusion_ref_hashes),
            "eval_exclusion_ref_snippet_hashes_count": len(eff_exclusion_ref_snippet_hashes),
            "eval_exclusion_ref_ast_hashes_count": len(eff_exclusion_ref_ast_hashes),
            "quarantine_reason_counts": dict(sorted(quarantine_reason_counts.items())),
            "eval_holdout_audit_path": str(holdout_audit_path),
            "holdout_leaked_into_trainable": holdout_leaked,
        },
        "exports": {
            "sft_gold_count": len(sft_rows),
            "cold_start_sft_count": len(cold_start_sft_rows),
            "mode_a_seeds_count": len(mode_a_rows),
            "dpo_pairs_count": len(dpo_rows),
            "contrastive_hindsight_count": len(hindsight_rows),
            "frontier_distill_sft_count": len(frontier_distill_rows),
            "dataset_audit_md_path": str(audit_md_path),
            "analysis_exports": analysis_summary,
        },
        "frontier_distill_sft_count": len(frontier_distill_rows),
        "dataset_audit_md_path": str(audit_md_path),
        "outcome_tag_counts": dict(sorted(outcome_counts.items())),
        "failure_taxonomy_counts": dict(sorted(failure_taxonomy_counts.items())),
        "quality_tier_counts": {tier: int(quality_tier_counts.get(tier, 0)) for tier in QUALITY_TIERS},
        "microarch_tag_counts": dict(sorted(microarch_counts.items())),
        "optimization_move_counts": dict(sorted(optimization_move_counts.items())),
        "training_eligibility_counts": dict(sorted(elig_counts.items())),
        "whitecircle_audit": {
            "wc_scored_count": wc_scored,
            "wc_flagged_count": wc_flagged,
            "wc_clean_rate": round((wc_scored - wc_flagged) / wc_scored, 4) if wc_scored > 0 else None,
        },
        "speedup_percentiles": {
            "count": len(all_passing_speeds),
            "p25": _percentile(all_passing_speeds, 0.25),
            "p50": _percentile(all_passing_speeds, 0.50),
            "p75": _percentile(all_passing_speeds, 0.75),
            "p90": _percentile(all_passing_speeds, 0.90),
            "max": round(max(all_passing_speeds), 5) if all_passing_speeds else None,
        },
        "per_arm": {arm: _summarize_group_stats(recs) for arm, recs in sorted(by_arm.items())},
        "per_bucket": {bkt: _summarize_group_stats(recs) for bkt, recs in sorted(by_bucket.items())},
    }

    audit_md_path.write_text(_render_dataset_audit_md(annotated, dataset_card), encoding="utf-8")
    card_path = out_root / "dataset_card.json"
    card_path.write_text(json.dumps(dataset_card, indent=2) + "\n", encoding="utf-8")
    return dataset_card
