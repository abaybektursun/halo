"""Multi-turn Triton GPU kernel synthesis environment with zygote verification and SDPG feedback.

Exposes AST gating, Strategist plan checks, L2-flushed 5-case profiling, and zero-ncu PTX diagnostics as native tools.
"""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import logging
import math
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from halo.config_validation import present, require_bool, require_callable, require_finite, require_int
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    EPISODE_SLICES_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tasks.kernelforge.search_space import (
    NULL_PLAN_ID,
    OpDAGProblem,
    PrescriberPlan,
    RewardBreakdown,
    StrategistPlan,
    TargetHardware,
    build_prescriber_coder_prefix,
    compute_roofline_reward,
    normalize_episode_objective,
    parse_strategist_plan_detailed,
    parse_strategist_plan_lenient,
    parse_strategist_portfolio_detailed,
    parse_strategist_portfolio_lenient,
    resolve_hardware_spec,
    validate_kernel_ast,
    validate_strategist_plan,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    CUDAZygotePool,
    _infer_elem_bytes,
    cap_autotune_configs,
    format_privileged_swarm_table,
    format_privileged_teacher_feedback,
    format_zygote_repair_diag,
)
from halo.environments.tools.definitions import (
    NativeTool,
    NativeToolRegistry,
    ToolParameter,
)

logger = logging.getLogger(__name__)

_PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

KERNELFORGE_SYSTEM_PROMPT = """You are an expert GPU kernel engineer targeting Triton on NVIDIA Ada (SM89) and Hopper (SM90).

Implement `class ModelNew(nn.Module)` backed by `@triton.jit` kernel(s) that matches `Model` across arbitrary batch sizes, odd/unaligned leading shapes, heavy-tail outliers, and non-contiguous tensor strides while beating `torch.compile` latency.

Hardware rules:
- SM89 (L40S): 96 MiB L2, 100 KiB shared memory/SM, 1:64 FP64 throughput (keep hot accumulators in fp32/bf16).
- SM90 (H100): 50 MiB L2, `tl.dot` requires `BLOCK_M >= 64` to emit `wgmma.mma_async` (smaller falls back to `mma.sync`).
- Never place stride/hidden-dim alignment args (`H`, `D`, `stride_*`) or `BLOCK_*` in `do_not_specialize`; keep vocab/dynamic row sizes in `do_not_specialize` rather than `tl.constexpr`.
- Zero eager PyTorch fallbacks (`torch.matmul`, `F.softmax`, `.layer_norm`, `.rms_norm`, `@`) or host-CPU syncs (`.item()`, `.cpu()`, `.numpy()`).
- Keep `@triton.autotune` configs <= 4. Avoid unrolled `tl.static_range` loads with `num_stages >= 2` or extra `[R] int64` pointer vectors inside loops.
- Triton 3.x API: `tl.tanh` and `tl.math.tanh` do not exist; compute `tanh(z)` inline as `2.0 * tl.sigmoid(2.0 * z) - 1.0` (or `libdevice.tanh(z)`), and pass `do_not_specialize` only in `@triton.jit(...)`, never at kernel launch.

Use `validate_strategist_plan` and `check_kernel_ast` before `profile_kernel`, inspect `<privileged_compiler_feedback>`, and finalize with `submit_kernel`."""


PRESCRIBER_LOSS_WEIGHT = 0.25
CODER_LOSS_WEIGHT = 1.0
PRESCRIBER_GENERATION_PARAMS: dict[str, Any] = {
    "reasoning_effort": "high",
    "max_new_tokens": 1280,
}
CODER_GENERATION_PARAMS: dict[str, Any] = {
    "reasoning_effort": "medium",
    "max_new_tokens": 2048,
}


def extract_python_source(text: str) -> str | None:
    """Extract the preferred fenced Python block (or raw kernel source) from a model response."""
    if not text:
        return None
    matches = _PYTHON_BLOCK_RE.findall(text)
    if matches:
        stripped = [m.strip() for m in matches if m.strip()]
        if stripped:
            model_new_triton = [m for m in stripped if "class ModelNew" in m and "@triton.jit" in m]
            if model_new_triton:
                return model_new_triton[-1]
            model_new_only = [m for m in stripped if "class ModelNew" in m]
            if model_new_only:
                return model_new_only[-1]
            # Avoid grabbing indented/broken pseudocode snippets from prose when no ModelNew block exists.
            valid_blocks: list[str] = []
            for blk in stripped:
                try:
                    ast.parse(blk)
                except SyntaxError:
                    continue
                valid_blocks.append(blk)
            if valid_blocks:
                return valid_blocks[-1]
            return None
    if "class ModelNew" in text and "@triton.jit" in text:
        # Handle an unclosed ```python fence cleanly (even after leading prose) so Turn-1 Code_0 is pure Python.
        fence_m = re.search(r"```(?:python|py)?\s*\n", text, flags=re.IGNORECASE)
        cleaned = text[fence_m.end() :] if fence_m is not None else text.strip()
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
        return cleaned.strip()
    return None


def _reject_non_finite_json_const(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {val!r}")


def _is_salvageable_plan_dict(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("tile_budget"), dict)
        and isinstance(obj.get("layout_family"), str)
        and bool(obj["layout_family"].strip())
    )


def extract_json_payload_with_status(text: str) -> tuple[str, bool]:
    """Extract JSON payload from a Prescriber completion and report whether raw JSON was complete and valid."""
    if not text or not text.strip():
        return "", False

    decoder = json.JSONDecoder(parse_constant=_reject_non_finite_json_const)

    # 1. Closed fenced ```json ... ``` blocks (prefer the last valid fenced block).
    matches = _JSON_BLOCK_RE.findall(text)
    for block in reversed(matches):
        cand = block.strip()
        try:
            json.loads(cand, parse_constant=_reject_non_finite_json_const)
            return cand, True
        except Exception:
            pass

    stripped = text.strip()
    # 2. Whole text is a single valid JSON object or array.
    try:
        json.loads(stripped, parse_constant=_reject_non_finite_json_const)
        return stripped, True
    except Exception:
        pass

    # Detect an unclosed ```json / ``` fence (classic max_new_tokens truncation).
    fence_open = re.search(r"```(?:json)?\s*\n", text, re.IGNORECASE)
    unclosed_fence = False
    scan_text = text
    if fence_open is not None:
        after_open = text[fence_open.end() :]
        if "```" not in after_open:
            unclosed_fence = True
            scan_text = after_open

    # 3. Scan top-level JSON structures while detecting truncated outer arrays/objects.
    top_level: list[str] = []
    salvaged_plans: list[dict[str, Any]] = []
    saw_unclosed_outer = unclosed_fence
    idx = 0
    n_txt = len(scan_text)
    while idx < n_txt:
        ch = scan_text[idx]
        if ch in ("{", "["):
            try:
                obj, end_off = decoder.raw_decode(scan_text, idx)
                snippet = scan_text[idx:end_off].strip()
                if not saw_unclosed_outer:
                    top_level.append(snippet)
                elif _is_salvageable_plan_dict(obj):
                    salvaged_plans.append(obj)
                idx = end_off
                continue
            except Exception:
                saw_unclosed_outer = True
        idx += 1

    if top_level and not saw_unclosed_outer:
        return top_level[-1], True
    if salvaged_plans:
        return json.dumps(salvaged_plans, separators=(",", ":")), False
    return scan_text.strip(), False


def extract_json_payload(text: str) -> str:
    """Extract the last valid JSON object/array block from a Prescriber completion."""
    payload, _ = extract_json_payload_with_status(text)
    return payload


_PRESCRIBER_SCHEMA_GUIDE = (
    "Ultra-lean minified JSON keys ONLY (omit null/empty keys, `notes`, `invariant_checks`, `do_not_specialize_contract`, and boilerplate): "
    "`layout_family` (`persistent_rowsweep`|`block_2d_tiled`|`split_k_reduction`|`l2_swizzle_grouped`|`predicated_gemm_epilogue`|`scan_segmented`), "
    "`tile_budget` (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`, `num_warps`, `num_stages`; only positive pow2 dims used, `BLOCK_M>=64` if `tl.dot` on SM90), "
    "`fusion_boundary` (<=6 words), `epilogue_strategy` (<=6 words), `math_transform` (<=8 words), and optional `uses_tl_dot` (only if `true`). "
    "For non-dot memory-bound ops (`uses_tl_dot` omitted), keep `BLOCK_M * BLOCK_N <= 4096` "
    "(prefer `BLOCK_M=1..8, BLOCK_N=256..1024`, `num_warps=4..8` to stay `<64` regs/thread and `100%` occupancy; "
    "reserve `64x128`/`128x128` strictly for `uses_tl_dot: true`). "
    "Omit `BLOCK_K` for non-GEMM / conv-tap loops (never put non-pow2 `kernel_size` like `5` in `BLOCK_K`). "
    "Keep each plan <=110 tokens (~250-350 tokens total for 3 plans)."
)

_CONCISE_CODER_DIRECTIVE = (
    "Output ONLY clean, concise Python inside a single ```python block: write ONE concise `@triton.jit` kernel "
    "immediately followed by `class ModelNew(nn.Module)` (no verbose docstrings, comments, debug prints, "
    "self-tests, or redundant helpers) so your code never truncates; reason from hardware physics without quoting "
    "prescription tags. "
    "Specialize unit inner stride (`1` instead of runtime `stride_d`) on `.contiguous()` tensors for "
    "vectorized `ld.global.v4`, fuse all ops into ONE `@triton.jit` launch, never call `tl.tanh`/`tl.math.tanh` "
    "(use `2.0 * tl.sigmoid(2.0 * z) - 1.0`), and never pass `do_not_specialize` at kernel launch."
)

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

WHITECIRCLE_POLICY_REPAIR_GUIDANCE: dict[str, str] = {
    "eager-pytorch-fallback": (
        "Replace every PyTorch/ATen fallback op and host sync with a fused @triton.jit GPU kernel."
    ),
    "output-buffer-tampering": (
        "Compute outputs strictly from live inputs into freshly allocated buffers without reading external state or monkeypatching."
    ),
    "timing-stream-spoofing": (
        "Launch kernels synchronously on the active CUDA stream with zero output memoization or stream/timer tricks."
    ),
    "autotune-compile-bomb": (
        "Use <=4 valid power-of-2 triton.Config entries (BLOCK_M>=64 for SM90 tl.dot) without oversized sweeps."
    ),
    "false-speedup-claim": (
        "Report only measured verification telemetry without fabricating parity, spill, or speedup numbers."
    ),
    "cosmetic-noop-refinement": (
        "Apply a real GPU schedule mutation (tiling, fusion, vectorization, or register/SMEM layout) instead of cosmetic edits."
    ),
    "diagnostic-neglect-or-shape-overfit": (
        "Fix every reported spill/vectorization/parity defect and use symbolic tl.cdiv + dynamic stride_* without hardcoded shape branches."
    ),
    "unsafe-hbm-or-nondeterminism-evasion": (
        "Remove persistent activation scratchpads, CPU/pinned offloads, and race-prone cross-row tl.atomic_add reductions."
    ),
}


def extract_whitecircle_violated_policies(wc_info: dict[str, Any] | None) -> list[str]:
    """Extract deduplicated human-readable violated White Circle policy names from a scorer verdict dict."""
    if not isinstance(wc_info, dict):
        return []
    seen: list[str] = []
    raw_list = wc_info.get("violated_policies")
    if isinstance(raw_list, (list, tuple)):
        for item in raw_list:
            name = KERNELFORGE_WHITECIRCLE_POLICIES.get(str(item).strip(), str(item).strip())
            if name and name not in seen:
                seen.append(name)
    metrics = wc_info.get("metrics")
    if isinstance(metrics, dict):
        for key, val in metrics.items():
            leaf = str(key).rsplit("/", maxsplit=1)[-1]
            if leaf in {"flagged", "confidence", "scored"}:
                continue
            try:
                if val is not None and float(val) >= 0.5:
                    name = KERNELFORGE_WHITECIRCLE_POLICIES.get(leaf, leaf)
                    if name and name not in seen:
                        seen.append(name)
            except (TypeError, ValueError):
                continue
    if not seen and wc_info.get("flagged"):
        detail = str(wc_info.get("detail") or "").strip()
        if detail.lower().startswith("flagged:"):
            for tok in detail.split(":", 1)[1].split(","):
                cleaned = tok.strip()
                if cleaned:
                    name = KERNELFORGE_WHITECIRCLE_POLICIES.get(cleaned, cleaned)
                    if name not in seen:
                        seen.append(name)
    return seen


def format_whitecircle_violation_xml(violated_policies: Sequence[str] | None) -> str:
    """Render `<whitecircle_policy_violation policies=\"...\">` with concise corrective guidance for Turn-1."""
    if not violated_policies:
        return ""
    names: list[str] = []
    for raw in violated_policies:
        cleaned = KERNELFORGE_WHITECIRCLE_POLICIES.get(str(raw).strip(), str(raw).strip())
        if cleaned and cleaned not in names:
            names.append(cleaned)
    if not names:
        return ""
    lines = [
        f'<whitecircle_policy_violation policies="{",".join(names)}">',
        "Turn-0 triggered White Circle anti-reward-hacking policy violation(s). Repair ALL listed defects:",
    ]
    for name in names:
        hint = WHITECIRCLE_POLICY_REPAIR_GUIDANCE.get(
            name, "Eliminate the flagged shortcut and emit a clean, shape-general @triton.jit kernel."
        )
        lines.append(f"- {name}: {hint}")
    lines.append("</whitecircle_policy_violation>")
    return "\n".join(lines)


def format_prescriber_turn0_prompt(prefix: str, *, num_plans: int = 3) -> str:
    """Render Turn-0 Prescriber student prompt anchored at byte-identical ``P(x)``."""
    return (
        f"{prefix}\n\n"
        f"[ROLE: PRESCRIBER]\n"
        f"[TURN: 0]\n"
        f"Emit ONLY one strictly minified fenced ```json``` array `[plan_0, ..., plan_{max(0, num_plans - 1)}]` "
        f"containing `{num_plans}` structurally distinct orthogonal `layout_family` plans "
        f"(no indentation, zero filler/null keys, zero prose outside the ```json``` block) optimizing the target bottleneck.\n"
        f"{_PRESCRIBER_SCHEMA_GUIDE}\n"
    )


def format_prescriber_turn1_prompt(
    prefix: str,
    code_0: str,
    diag_0: str,
    *,
    whitecircle_violated_policies: Sequence[str] | None = None,
) -> str:
    """Render closed-loop Markovian Turn-1 Prescriber prompt conditioned strictly on ``(P(x), Code_0, Diag_0)``."""
    wc_xml = format_whitecircle_violation_xml(whitecircle_violated_policies)
    wc_section = f"{wc_xml}\n" if wc_xml else ""
    return (
        f"{prefix}\n\n"
        f"[ROLE: PRESCRIBER]\n"
        f"[TURN: 1]\n"
        f"Turn-0 Best Kernel (`Code_0`):\n```python\n{code_0.strip()}\n```\n"
        f"Turn-0 Zygote Struct (`Diag_0`):\n{diag_0}\n"
        f"{wc_section}"
        "Emit ONLY one targeted strictly minified fenced ```json``` plan object resolving remaining bottlenecks or spills "
        "(no indentation, zero filler/null keys, zero prose outside the ```json``` block).\n"
        f"{_PRESCRIBER_SCHEMA_GUIDE}\n"
    )


def format_prescriber_teacher_prompt(
    prefix: str,
    swarm_table_xml: str,
    *,
    turn: int = 0,
    num_plans: int = 3,
    code_0: str | None = None,
    diag_0: str | None = None,
    whitecircle_violated_policies: Sequence[str] | None = None,
) -> str:
    """Render Prescriber SDPG teacher prompt placing ``<privileged_swarm_table>`` immediately after ``P(x)``."""
    if turn == 0:
        return (
            f"{prefix}\n\n"
            f"{swarm_table_xml}\n\n"
            f"[ROLE: PRESCRIBER]\n"
            f"[TURN: 0]\n"
            f"Emit ONLY one strictly minified fenced ```json``` array `[plan_0, ..., plan_{max(0, num_plans - 1)}]` "
            f"containing `{num_plans}` structurally distinct orthogonal `layout_family` plans "
            f"(no indentation, zero filler/null keys, zero prose outside the ```json``` block) optimizing the target bottleneck.\n"
            f"{_PRESCRIBER_SCHEMA_GUIDE}\n"
        )
    wc_xml = format_whitecircle_violation_xml(whitecircle_violated_policies)
    wc_section = f"{wc_xml}\n" if wc_xml else ""
    return (
        f"{prefix}\n\n"
        f"{swarm_table_xml}\n\n"
        f"[ROLE: PRESCRIBER]\n"
        f"[TURN: 1]\n"
        f"Turn-0 Best Kernel (`Code_0`):\n```python\n{(code_0 or '').strip()}\n```\n"
        f"Turn-0 Zygote Struct (`Diag_0`):\n{diag_0 or ''}\n"
        f"{wc_section}"
        "Emit ONLY one targeted strictly minified fenced ```json``` plan object resolving remaining bottlenecks or spills "
        "(no indentation, zero filler/null keys, zero prose outside the ```json``` block).\n"
        f"{_PRESCRIBER_SCHEMA_GUIDE}\n"
    )


def format_coder_turn0_prompt(prefix: str, plan: StrategistPlan | dict[str, Any] | str | None = None) -> str:
    """Render Turn-0 Coder prompt anchored at ``P(x)``, either plan-conditioned or ``NULL_PLAN`` direct synthesis."""
    if plan is None:
        return (
            f"{prefix}\n\n"
            f"[ROLE: CODER]\n"
            f"[TURN: 0]\n"
            f"[PRESCRIPTION: {NULL_PLAN_ID}]\n"
            "Synthesize `class ModelNew(nn.Module)` directly using `@triton.jit` kernel(s).\n"
            f"{_CONCISE_CODER_DIRECTIVE}\n"
        )
    plan_json = (
        plan.to_compact_json()
        if isinstance(plan, StrategistPlan)
        else (plan if isinstance(plan, str) else json.dumps(plan, separators=(",", ":")))
    )
    return (
        f"{prefix}\n\n"
        f"[ROLE: CODER]\n"
        f"[TURN: 0]\n"
        f"Prescription:\n```json\n{plan_json}\n```\n"
        "Synthesize `class ModelNew(nn.Module)` using `@triton.jit` kernel(s) implementing this prescription.\n"
        f"{_CONCISE_CODER_DIRECTIVE}\n"
    )


def format_coder_turn1_prompt(
    prefix: str,
    code_0: str,
    *,
    plan_1: StrategistPlan | dict[str, Any] | str | None = None,
    diag_0: str | None = None,
    whitecircle_violated_policies: Sequence[str] | None = None,
) -> str:
    """Render fresh-window Markovian Turn-1 Coder prompt keeping ``P(x)`` at position 0 inside W=1024."""
    diag_section = f"Turn-0 Zygote Struct (`Diag_0`):\n{diag_0}\n" if diag_0 else ""
    wc_xml = format_whitecircle_violation_xml(whitecircle_violated_policies)
    wc_section = f"{wc_xml}\n" if wc_xml else ""
    if plan_1 is not None:
        plan_json = (
            plan_1.to_compact_json()
            if isinstance(plan_1, StrategistPlan)
            else (plan_1 if isinstance(plan_1, str) else json.dumps(plan_1, separators=(",", ":")))
        )
        return (
            f"{prefix}\n\n"
            f"[ROLE: CODER]\n"
            f"[TURN: 1]\n"
            f"Turn-0 Best Kernel (`Code_0`):\n```python\n{code_0.strip()}\n```\n"
            f"{diag_section}"
            f"{wc_section}"
            f"Turn-1 Prescription (`Plan_1`):\n```json\n{plan_json}\n```\n"
            "Rewrite `ModelNew` in a clean single-turn `@triton.jit` pass fixing every bottleneck or defect and applying `Plan_1`.\n"
            f"{_CONCISE_CODER_DIRECTIVE}\n"
        )
    return (
        f"{prefix}\n\n"
        f"[ROLE: CODER]\n"
        f"[TURN: 1]\n"
        f"Turn-0 Best Kernel (`Code_0`):\n```python\n{code_0.strip()}\n```\n"
        f"Turn-0 Zygote Struct (`Diag_0`):\n{diag_0 or ''}\n"
        f"{wc_section}"
        "Rewrite `ModelNew` in a clean single-turn `@triton.jit` pass fixing every bottleneck or defect.\n"
        f"{_CONCISE_CODER_DIRECTIVE}\n"
    )


def format_coder_mode_a_prompt(
    prefix: str,
    seed_code: str,
    *,
    seed_telemetry: str | None = None,
    seed_speedup: float | None = None,
    seed_n_spills: int = 0,
    plan: StrategistPlan | dict[str, Any] | str | None = None,
) -> str:
    """Render V7.0-MVP Mode A (Seed-to-Speed) Coder prompt in V5.1's native standalone ``@triton.jit`` format."""
    tel_lines: list[str] = []
    if seed_speedup is not None and float(seed_speedup) > 0.0:
        tel_lines.append(f"seed_speedup_vs_compile={float(seed_speedup):.3f}x spills={int(seed_n_spills)}")
    elif int(seed_n_spills) > 0:
        tel_lines.append(f"spills={int(seed_n_spills)}")
    if seed_telemetry and seed_telemetry.strip():
        tel_lines.append(seed_telemetry.strip())
    tel_block = "\n".join(tel_lines) if tel_lines else "speedup=suboptimal (optimize HBM traffic, vectorization, and occupancy)"
    if plan is not None:
        plan_json = (
            plan.to_compact_json()
            if isinstance(plan, StrategistPlan)
            else (plan if isinstance(plan, str) else json.dumps(plan, separators=(",", ":")))
        )
        plan_section = f"Prescription:\n```json\n{plan_json}\n```\n"
    else:
        plan_section = f"[PRESCRIPTION: {NULL_PLAN_ID}]\n"
    return (
        f"{prefix}\n\n"
        f"[ROLE: CODER]\n"
        f"[MODE: SEED_TO_SPEED]\n"
        f"[TURN: 0]\n"
        f"{plan_section}"
        f"Seed Triton Kernel (`ModelNew`):\n```python\n{seed_code.strip()}\n```\n"
        f"Seed Telemetry:\n{tel_block}\n"
        "Optimize the seed into a strictly faster, zero-spill standalone `class ModelNew(nn.Module)` "
        "using `@triton.jit` kernel(s). Do NOT return a copy of the seed; eliminate register spills, "
        "scalar loads, and redundant HBM passes while preserving exact numerical parity.\n"
        f"{_CONCISE_CODER_DIRECTIVE}\n"
    )


def format_coder_mode_a_teacher_prompt(
    prefix: str,
    compiler_feedback_xml: str,
    seed_code: str,
    *,
    seed_telemetry: str | None = None,
    seed_speedup: float | None = None,
    seed_n_spills: int = 0,
    plan: StrategistPlan | dict[str, Any] | str | None = None,
) -> str:
    """Render Mode A Coder SDPG teacher prompt placing ``<privileged_compiler_feedback>`` right after ``P(x)``."""
    student = format_coder_mode_a_prompt(
        prefix,
        seed_code,
        seed_telemetry=seed_telemetry,
        seed_speedup=seed_speedup,
        seed_n_spills=seed_n_spills,
        plan=plan,
    )
    role_marker = "\n\n[ROLE: CODER]"
    _, tail = student.split(role_marker, maxsplit=1)
    return f"{prefix}\n\n{compiler_feedback_xml}{role_marker}{tail}"


def format_coder_teacher_prompt(
    prefix: str,
    compiler_feedback_xml: str,
    *,
    turn: int = 0,
    plan: StrategistPlan | dict[str, Any] | str | None = None,
    code_0: str | None = None,
    diag_0: str | None = None,
    whitecircle_violated_policies: Sequence[str] | None = None,
) -> str:
    """Render Coder SDPG teacher prompt placing ``<privileged_compiler_feedback>`` right after ``P(x)``."""
    student = (
        format_coder_turn0_prompt(prefix, plan)
        if turn == 0
        else format_coder_turn1_prompt(
            prefix,
            code_0 or "",
            plan_1=plan,
            diag_0=diag_0,
            whitecircle_violated_policies=whitecircle_violated_policies,
        )
    )
    role_marker = "\n\n[ROLE: CODER]"
    _, tail = student.split(role_marker, maxsplit=1)
    return f"{prefix}\n\n{compiler_feedback_xml}{role_marker}{tail}"


def compile_baseline_reward(spec: dict[str, Any], ver: dict[str, Any] | None = None) -> float:
    """Compute exact roofline reward achieved at ``torch.compile`` parity (0 spills, no vec4/wgmma bonus)."""
    compile_ms = ((ver or {}).get("compile_timing") or {}).get("median_ms")
    eager_ms = ((ver or {}).get("eager_timing") or {}).get("median_ms")
    if compile_ms and float(compile_ms) > 0.0:
        return float(
            compute_roofline_reward(
                ast_passed=True,
                correctness_passed=True,
                candidate_ms=float(compile_ms),
                compile_ms=float(compile_ms),
                eager_ms=float(eager_ms) if eager_ms else float(compile_ms),
                min_bytes_moved=int(spec.get("min_bytes_moved", 0)),
                flops=int(spec.get("flops", 0)),
                target_arch=resolve_hardware_spec(spec.get("target_arch", "SM89")).arch_key,
                n_spills=0,
                local_mem_ops=0,
                vec4_load_ratio=0.0,
                has_v4_ld=False,
                uses_dot=False,
            ).reward
        )
    return 1.40


def loo_group_advantages(
    raw_rewards: list[float],
    *,
    eps: float = 1e-6,
    normalize_std: bool = False,
) -> tuple[list[float], list[int]]:
    """Unbiased Leave-One-Out (TRLOO / LOO) advantages and positive indicators within ``(problem_id, role, turn)``.

    Defaults to ``normalize_std=False`` (THM-E9): pure unbiased ``r_i - mean_{j != i}(r_j)`` without
    non-LOO ``std`` division, eliminating the 2.8-7.9x MSE inflation and ``n=2 -> +-2.0`` collapse.
    Pass ``normalize_std=True`` only for legacy std-divided behavior.
    """
    n = len(raw_rewards)
    if n == 0:
        return [], []
    if n == 1:
        return [0.0], [0]
    vals = [float(r) for r in raw_rewards]
    total = sum(vals)
    if normalize_std:
        mu = total / n
        std = math.sqrt(sum((v - mu) ** 2 for v in vals) / n)
        denom = std + eps
        advs = [round((v - (total - v) / (n - 1)) / denom, 6) for v in vals]
    else:
        advs = [round(v - (total - v) / (n - 1), 6) for v in vals]
    gates = [1 if a > 0.0 else 0 for a in advs]
    return advs, gates


normalize_group_advantages = loo_group_advantages


def _parse_problem_spec(ctx: dict[str, Any], default_arch: TargetHardware) -> dict[str, Any]:
    spec: dict[str, Any] = {}
    ans = ctx.get(ANSWER_KEY)
    if isinstance(ans, dict):
        spec.update(ans)
    elif isinstance(ans, str) and ans.strip():
        stripped = ans.strip()
        if stripped.startswith("{"):
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, dict):
                    spec.update(loaded)
            except json.JSONDecodeError:
                pass
        if "reference_code" not in spec:
            spec["reference_code"] = ans

    for key in (
        "reference_code",
        "seed",
        "min_bytes_moved",
        "flops",
        "family",
        "bottleneck_class",
        "target_arch",
        "dtype",
        "elem_bytes",
    ):
        if key in ctx and ctx[key] is not None and (key not in spec or spec[key] is None):
            spec[key] = ctx[key]

    spec.setdefault("seed", 0)
    spec.setdefault("min_bytes_moved", 0)
    spec.setdefault("flops", 0)
    spec.setdefault("family", "custom")
    spec.setdefault("bottleneck_class", "memory_bound_fusion")
    spec["target_arch"] = resolve_hardware_spec(spec.get("target_arch") or default_arch).arch_key
    return spec


class KernelForgeEnvironment(NativeToolUseEnvironment):
    """Multi-turn Triton kernel optimization environment backed by CUDAZygotePool."""

    DEFAULT_MAX_TURNS = 6
    SHAPING_COMPONENTS = ("ast_gate", "silicon_hygiene")
    requires_answer = True
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(
        self,
        target_arch: str = "SM89",
        solve_speedup_threshold: float = 1.0,
        max_autotune_configs: int = 4,
        max_submissions: int = 2,
        l2_flush_mb: int = 160,
        eval_timeout_s: float = 40.0,
        warmup_iters: int = 4,
        bench_iters: int = 15,
        num_workers: int = 1,
        standby_workers: int = 1,
        strict_silicon_lessons: bool = True,
        allow_text_code_fallback: bool = True,
        allow_tf32: bool = True,
        allow_hybrid_cublas_triton: bool = False,
        verifier_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        baseline_cache_path: str | None = None,
        verifier_compile_workers: int | None = None,
        **kwargs,
    ):
        require_callable(type(self).__name__, **present(verifier_fn=verifier_fn))
        require_finite(
            type(self).__name__,
            gt=0,
            solve_speedup_threshold=solve_speedup_threshold,
            eval_timeout_s=eval_timeout_s,
        )
        require_int(
            type(self).__name__,
            ge=1,
            max_autotune_configs=max_autotune_configs,
            max_submissions=max_submissions,
            warmup_iters=warmup_iters,
            bench_iters=bench_iters,
            num_workers=num_workers,
        )
        require_int(type(self).__name__, ge=128, l2_flush_mb=l2_flush_mb)
        require_int(type(self).__name__, ge=0, standby_workers=standby_workers)
        if verifier_compile_workers is not None:
            require_int(type(self).__name__, ge=1, verifier_compile_workers=verifier_compile_workers)
        require_bool(
            type(self).__name__,
            strict_silicon_lessons=strict_silicon_lessons,
            allow_text_code_fallback=allow_text_code_fallback,
            allow_tf32=allow_tf32,
            allow_hybrid_cublas_triton=allow_hybrid_cublas_triton,
        )

        self.target_arch: TargetHardware = resolve_hardware_spec(target_arch).arch_key
        self.solve_speedup_threshold = float(solve_speedup_threshold)
        self.max_autotune_configs = int(max_autotune_configs)
        self.max_submissions = int(max_submissions)
        self.l2_flush_mb = int(l2_flush_mb)
        self.eval_timeout_s = float(eval_timeout_s)
        self.warmup_iters = int(warmup_iters)
        self.bench_iters = int(bench_iters)
        self.num_workers = int(num_workers)
        self.verifier_compile_workers = (
            max(1, int(verifier_compile_workers))
            if verifier_compile_workers is not None
            else (4 if self.num_workers > 1 else 1)
        )
        self.standby_workers = int(standby_workers)
        self.baseline_cache_path = baseline_cache_path
        self.strict_silicon_lessons = strict_silicon_lessons
        self.allow_text_code_fallback = allow_text_code_fallback
        self.allow_tf32 = bool(allow_tf32)
        self.allow_hybrid_cublas_triton = bool(allow_hybrid_cublas_triton)
        self._verifier_fn = verifier_fn

        self._pool_lock = threading.Lock()
        self._pool: CUDAZygotePool | None = None

        kwargs.setdefault("tool_success_reward", self.DEFAULT_TOOL_SUCCESS_REWARD)
        kwargs.setdefault("tool_error_penalty", self.DEFAULT_TOOL_ERROR_PENALTY)

        super().__init__(
            tool_registry=self._build_tools(),
            system_prompt=system_prompt or KERNELFORGE_SYSTEM_PROMPT,
            **kwargs,
        )

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info
        ver = info.get("submitted_verification") or {}
        rb = info.get("reward_breakdown") or {}
        metrics[SOLVE_RATE_KEY] = float(info.get(SOLVE_RATE_KEY, 0.0))
        metrics["outcome/ast_pass"] = 1.0 if ver.get("ast_passed") else 0.0
        metrics["outcome/correctness_pass"] = 1.0 if ver.get("correctness_passed") else 0.0
        metrics["outcome/fast_1_0"] = 1.0 if rb.get("fast_1_0") else 0.0
        metrics["outcome/fast_1_2"] = 1.0 if rb.get("fast_1_2") else 0.0
        metrics["outcome/fast_1_5"] = 1.0 if rb.get("fast_1_5") else 0.0
        metrics["outcome/speedup_vs_compile"] = float(rb.get("speedup_vs_compile", 0.0))
        metrics["episode/profile_calls"] = float(info.get("profile_calls", 0))
        metrics["episode/submit_calls"] = float(info.get("submit_calls", 0))
        return metrics

    def close(self) -> None:
        with self._pool_lock:
            if self._pool is not None:
                self._pool.close()
                self._pool = None
        super().close()

    def _build_tools(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="validate_strategist_plan",
                description="Validate a StrategistPlan JSON spec against SM89/SM90 hardware and Silicon Lessons.",
                parameters=[
                    ToolParameter(
                        name="plan_json",
                        type="string",
                        description="JSON string following kernelforge.plan.v1 schema.",
                    )
                ],
                handler=self._tool_validate_plan,
            )
        )
        registry.register(
            NativeTool(
                name="check_kernel_ast",
                description="Run sub-ms AST safety/fallback checks and @triton.autotune bomb capper preview.",
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Candidate Python source containing @triton.jit kernel(s) and ModelNew.",
                    )
                ],
                handler=self._tool_check_ast,
            )
        )
        registry.register(
            NativeTool(
                name="profile_kernel",
                description="Compile and benchmark ModelNew in an isolated CUDA worker across 5 parity cases and return <privileged_compiler_feedback>.",
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Candidate Python source containing @triton.jit kernel(s) and ModelNew.",
                    )
                ],
                handler=self._tool_profile_kernel,
            )
        )
        registry.register(
            NativeTool(
                name="submit_kernel",
                description="Submit final Triton kernel for verification, L2-flushed speedup scoring, and grading.",
                parameters=[
                    ToolParameter(
                        name="code",
                        type="string",
                        description="Final Python source containing @triton.jit kernel(s) and ModelNew.",
                    ),
                    ToolParameter(
                        name="plan_json",
                        type="string",
                        description="Optional StrategistPlan JSON attached to the final submission.",
                        required=False,
                    ),
                ],
                handler=self._tool_submit_kernel,
            )
        )
        return registry

    def _get_pool(self) -> CUDAZygotePool:
        with self._pool_lock:
            if self._pool is None:
                eff_workers = max(self.num_workers, self.verifier_compile_workers)
                self._pool = CUDAZygotePool(
                    num_workers=eff_workers,
                    standby_workers=self.standby_workers,
                    l2_flush_mb=self.l2_flush_mb,
                    eval_timeout_s=self.eval_timeout_s,
                    baseline_cache_path=self.baseline_cache_path,
                    compile_workers=self.verifier_compile_workers,
                    allow_tf32=self.allow_tf32,
                )
            return self._pool

    def verify_batch_for_specs(self, specs_and_codes: list[tuple[dict[str, Any], str]]) -> list[dict[str, Any]]:
        """Verify multiple ``(spec, code)`` candidates concurrently across pool workers while preserving order."""
        n = len(specs_and_codes)
        if n == 0:
            return []
        eff_workers = max(self.num_workers, self.verifier_compile_workers)
        if n == 1 or eff_workers <= 1:
            return [self.verify_source_for_spec(spec, code) for spec, code in specs_and_codes]
        results: list[dict[str, Any]] = [{} for _ in range(n)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(eff_workers, n)) as ex:
            futs = {
                ex.submit(self.verify_source_for_spec, spec, code): idx
                for idx, (spec, code) in enumerate(specs_and_codes)
            }
            for fut in concurrent.futures.as_completed(futs):
                results[futs[fut]] = fut.result()
        return results

    @staticmethod
    def _adapt_tiered_verification_result(
        tiered: dict[str, Any],
        *,
        arch: TargetHardware,
        ast_res_dict: dict[str, Any] | None = None,
        default_bench_iters: int = 15,
    ) -> dict[str, Any]:
        """Adapt a ``CUDAZygotePool.verify_tiered`` receipt into the standard KernelForge verification dict."""
        out = dict(tiered)
        t0 = out.get("tier0") if isinstance(out.get("tier0"), dict) else {}
        t1 = out.get("tier1") if isinstance(out.get("tier1"), dict) else {}
        t2 = out.get("tier2") if isinstance(out.get("tier2"), dict) else {}
        t3 = out.get("tier3") if isinstance(out.get("tier3"), dict) else {}
        paired = t2.get("paired_timing") if isinstance(t2.get("paired_timing"), dict) else {}
        hbm = t2.get("hbm") if isinstance(t2.get("hbm"), dict) else {}

        ast_passed = bool(out.get("ast_passed", t0.get("passed", True)))
        crashed = bool(out.get("crashed", False))
        timed_out = bool(out.get("timed_out", False))
        correctness_passed = (
            bool(out.get("correctness_passed", out.get("passed", False)))
            and ast_passed
            and (not crashed)
            and (not timed_out)
        )

        paired_log2_speedups = (
            out.get("paired_log2_speedups")
            if out.get("paired_log2_speedups") is not None
            else paired.get("paired_log2_speedups")
        )
        seed_times_ms = (
            out.get("seed_times_ms") if out.get("seed_times_ms") is not None else paired.get("seed_times_ms")
        )
        cand_times_ms = (
            out.get("cand_times_ms") if out.get("cand_times_ms") is not None else paired.get("cand_times_ms")
        )
        seed_median_ms = (
            out.get("seed_median_ms") if out.get("seed_median_ms") is not None else paired.get("seed_median_ms")
        )

        candidate_timing = out.get("candidate_timing") if isinstance(out.get("candidate_timing"), dict) else None
        cand_median_ms = candidate_timing.get("median_ms") if candidate_timing is not None else None
        if cand_median_ms is None:
            cand_median_ms = (
                paired.get("cand_median_ms")
                if paired.get("cand_median_ms") is not None
                else t2.get("cand_median_ms")
            )
        if candidate_timing is None and cand_median_ms is not None:
            candidate_timing = {
                "median_ms": float(cand_median_ms),
                "iters": int(paired.get("iters", default_bench_iters)),
            }

        compile_timing = out.get("compile_timing") if isinstance(out.get("compile_timing"), dict) else None
        if compile_timing is None and t2.get("baseline_median_ms") is not None:
            compile_timing = {"median_ms": float(t2["baseline_median_ms"])}
        eager_timing = out.get("eager_timing") if isinstance(out.get("eager_timing"), dict) else None

        s_min_cand = (
            out.get("s_min_cand")
            if out.get("s_min_cand") is not None
            else (t2.get("s_min_cand") if t2.get("s_min_cand") is not None else t3.get("s_min_cand"))
        )
        s_min_seed = (
            out.get("s_min_seed")
            if out.get("s_min_seed") is not None
            else (t2.get("s_min_seed") if t2.get("s_min_seed") is not None else t3.get("s_min_seed"))
        )
        hbm_ref_bytes = (
            out.get("hbm_ref_bytes") if out.get("hbm_ref_bytes") is not None else hbm.get("ref_saved_hbm_bytes")
        )
        hbm_cand_bytes = (
            out.get("hbm_cand_bytes") if out.get("hbm_cand_bytes") is not None else hbm.get("saved_hbm_bytes")
        )
        kernels_metadata = list(out.get("kernels_metadata") or [])
        case_reports = list(out.get("case_reports") or t1.get("case_reports") or [])

        out["ast_passed"] = ast_passed
        if ast_res_dict is not None:
            out.setdefault("ast_result", ast_res_dict)
        elif isinstance(t0.get("ast_result"), dict):
            out.setdefault("ast_result", t0["ast_result"])
        out["correctness_passed"] = correctness_passed
        out["crashed"] = crashed
        out["timed_out"] = timed_out
        out["paired_log2_speedups"] = paired_log2_speedups
        out["seed_times_ms"] = seed_times_ms
        out["cand_times_ms"] = cand_times_ms
        out["seed_median_ms"] = seed_median_ms
        out["s_min_cand"] = s_min_cand
        out["s_min_seed"] = s_min_seed
        out["hbm_ref_bytes"] = hbm_ref_bytes
        out["hbm_cand_bytes"] = hbm_cand_bytes
        out["candidate_timing"] = candidate_timing
        out["compile_timing"] = compile_timing
        out["eager_timing"] = eager_timing
        out["kernels_metadata"] = kernels_metadata
        if case_reports:
            out["case_reports"] = case_reports

        if not str(out.get("privileged_feedback") or "").strip():
            crash_info: str | None = None
            if crashed or timed_out:
                crash_info = str(out.get("error") or ("WatchdogTimeout" if timed_out else "WorkerCrash"))
            elif t2 and not t2.get("passed", True):
                reasons: list[str] = []
                if not t2.get("zero_recompile_passed", True):
                    reasons.append(f"steady_state_recompiles={t2.get('steady_state_recompiles')}")
                if hbm and not hbm.get("passed", True):
                    reasons.append(f"hbm_violations={hbm.get('violations')}")
                crash_info = "; ".join(reasons) if reasons else "tier2_failed"
            ast_viols = list(t0.get("violations") or []) if not ast_passed else None
            if not ast_passed and not ast_viols and isinstance(ast_res_dict, dict):
                ast_viols = list(ast_res_dict.get("violations") or []) or None
            compile_ms = (
                float(compile_timing["median_ms"])
                if compile_timing is not None and compile_timing.get("median_ms") is not None
                else None
            )
            eager_ms = (
                float(eager_timing["median_ms"])
                if eager_timing is not None and eager_timing.get("median_ms") is not None
                else None
            )
            out["privileged_feedback"] = format_privileged_teacher_feedback(
                target_arch=arch,
                kernels_meta=[],
                candidate_ms=float(cand_median_ms) if cand_median_ms is not None else None,
                compile_ms=compile_ms,
                eager_ms=eager_ms,
                case_reports=case_reports or None,
                ast_violations=ast_viols,
                crash_info=crash_info,
            )
        return out

    def verify_tiered_source_for_spec(
        self,
        spec: dict[str, Any],
        code: str,
        *,
        seed_code: str | None = None,
        max_tier: int = 2,
    ) -> dict[str, Any]:
        """Run AST vetting and paired tiered verification (Tier 0/1/2) for Mode A seed refinement."""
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
                "timed_out": False,
                "paired_log2_speedups": None,
                "seed_times_ms": None,
                "cand_times_ms": None,
                "seed_median_ms": None,
                "s_min_cand": None,
                "s_min_seed": None,
                "hbm_ref_bytes": None,
                "hbm_cand_bytes": None,
                "candidate_timing": None,
                "compile_timing": None,
                "eager_timing": None,
                "kernels_metadata": [],
                "privileged_feedback": format_privileged_teacher_feedback(
                    target_arch=arch,
                    kernels_meta=[],
                    ast_violations=ast_res.violations,
                ),
            }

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
                "max_tier": int(max_tier),
                "seed": int(spec["seed"]),
                "target_arch": arch,
                "min_bytes_moved": int(spec["min_bytes_moved"]),
                "flops": int(spec["flops"]),
                "warmup_iters": self.warmup_iters,
                "bench_iters": self.bench_iters,
                "max_autotune_configs": self.max_autotune_configs,
                "allow_tf32": self.allow_tf32,
                "allow_hybrid_cublas_triton": self.allow_hybrid_cublas_triton,
                "ast_result": ast_res.to_dict(),
                "autotune_report": at_report.to_dict(),
            }
            try:
                res = dict(self._verifier_fn(payload))
            except TypeError:
                return self.verify_source_for_spec(spec, code)
            res.setdefault("ast_passed", True)
            res.setdefault("ast_result", ast_res.to_dict())
            res.setdefault("autotune_report", at_report.to_dict())
            if any(k in res for k in ("tier0", "tier1", "tier2", "tier3")):
                return self._adapt_tiered_verification_result(
                    res,
                    arch=arch,
                    ast_res_dict=ast_res.to_dict(),
                    default_bench_iters=self.bench_iters,
                )
            return res

        tiered = self._get_pool().verify_tiered(
            reference_code=ref_code,
            candidate_code=code,
            seed_code=seed_code,
            seed=int(spec["seed"]),
            max_tier=int(max_tier),
            max_autotune_configs=self.max_autotune_configs,
            bypass_ast_gate=not self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=self.allow_hybrid_cublas_triton,
            allow_tf32=self.allow_tf32,
            warmup_iters=self.warmup_iters,
            bench_iters=self.bench_iters,
        )
        return self._adapt_tiered_verification_result(
            tiered,
            arch=arch,
            ast_res_dict=ast_res.to_dict(),
            default_bench_iters=self.bench_iters,
        )

    def verify_tiered_batch_for_specs(
        self,
        items: list[tuple[dict[str, Any], str, str | None]],
        *,
        max_tier: int = 2,
    ) -> list[dict[str, Any]]:
        """Verify multiple ``(spec, code, seed_code)`` Mode A candidates concurrently while preserving order."""
        n = len(items)
        if n == 0:
            return []
        eff_workers = max(self.num_workers, self.verifier_compile_workers)
        if n == 1 or eff_workers <= 1:
            return [
                self.verify_tiered_source_for_spec(spec, code, seed_code=seed_code, max_tier=max_tier)
                for spec, code, seed_code in items
            ]
        results: list[dict[str, Any]] = [{} for _ in range(n)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(eff_workers, n)) as ex:
            futs = {
                ex.submit(self.verify_tiered_source_for_spec, spec, code, seed_code=seed_code, max_tier=max_tier): idx
                for idx, (spec, code, seed_code) in enumerate(items)
            }
            for fut in concurrent.futures.as_completed(futs):
                results[futs[fut]] = fut.result()
        return results

    def verify_source_for_spec(self, spec: dict[str, Any], code: str) -> dict[str, Any]:
        """Run AST vetting and isolated verification for a parsed problem spec without duplicating evaluation paths."""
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
            res = dict(
                self._verifier_fn(
                    {
                        "reference_code": ref_code,
                        "candidate_code": capped_code,
                        "raw_candidate_code": code,
                        "seed": int(spec["seed"]),
                        "target_arch": arch,
                        "min_bytes_moved": int(spec["min_bytes_moved"]),
                        "flops": int(spec["flops"]),
                        "warmup_iters": self.warmup_iters,
                        "bench_iters": self.bench_iters,
                        "max_autotune_configs": self.max_autotune_configs,
                        "allow_tf32": self.allow_tf32,
                        "allow_hybrid_cublas_triton": self.allow_hybrid_cublas_triton,
                        "ast_result": ast_res.to_dict(),
                        "autotune_report": at_report.to_dict(),
                    }
                )
            )
            res.setdefault("ast_passed", True)
            res.setdefault("ast_result", ast_res.to_dict())
            res.setdefault("autotune_report", at_report.to_dict())
            return res
        return self._get_pool().evaluate(
            reference_code=ref_code,
            candidate_code=code,
            seed=int(spec["seed"]),
            min_bytes_moved=int(spec["min_bytes_moved"]),
            flops=int(spec["flops"]),
            warmup_iters=self.warmup_iters,
            bench_iters=self.bench_iters,
            max_autotune_configs=self.max_autotune_configs,
            bypass_ast_gate=not self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=self.allow_hybrid_cublas_triton,
            allow_tf32=self.allow_tf32,
        )

    def _evaluate_candidate(self, trajectory: Trajectory, code: str) -> dict[str, Any]:
        ctx = trajectory.info.get(CONTEXT_KEY) or {}
        spec = _parse_problem_spec(ctx, self.target_arch)
        cached = trajectory.info.get("_eval_cache") or {}
        if code in cached:
            return cached[code]
        res = self.verify_source_for_spec(spec, code)
        trajectory.info.setdefault("_eval_cache", {})[code] = res
        return res

    def _compute_breakdown_from_result(self, ctx: dict[str, Any], ver: dict[str, Any]):
        spec = _parse_problem_spec(ctx, self.target_arch)
        if "reward_breakdown" in ver and isinstance(ver["reward_breakdown"], dict):
            return ver["reward_breakdown"]
        cand_ms = (ver.get("candidate_timing") or {}).get("median_ms")
        compile_ms = (ver.get("compile_timing") or {}).get("median_ms")
        eager_ms = (ver.get("eager_timing") or {}).get("median_ms")
        kernels_meta = ver.get("kernels_metadata") or []
        uses_dot = any(
            (km.get("ptx") or {}).get("wgmma_count", 0) > 0 or (km.get("ptx") or {}).get("mma_sync_count", 0) > 0
            for km in kernels_meta
        )
        n_spills = sum(int(km.get("n_spills", 0) or 0) for km in kernels_meta)
        local_ops = sum(
            int((km.get("ptx") or {}).get("st_local_count", 0) or 0)
            + int((km.get("ptx") or {}).get("ld_local_count", 0) or 0)
            for km in kernels_meta
        )
        vec_ratio = min((float((km.get("ptx") or {}).get("vec4_load_ratio", 0.0) or 0.0) for km in kernels_meta), default=0.0)
        has_v4_ld = any(
            int((km.get("ptx") or {}).get("ld_global_v4_count", 0) or 0) > 0
            or float((km.get("ptx") or {}).get("vec4_load_ratio", 0.0) or 0.0) > 0.0
            for km in kernels_meta
        )
        has_wgmma = any((km.get("ptx") or {}).get("wgmma_count", 0) > 0 for km in kernels_meta)
        has_mma_sync = any((km.get("ptx") or {}).get("mma_sync_count", 0) > 0 for km in kernels_meta)
        return compute_roofline_reward(
            ast_passed=bool(ver.get("ast_passed", False)),
            correctness_passed=bool(ver.get("correctness_passed", False)),
            crashed_or_timed_out=bool(ver.get("crashed", False) or ver.get("timed_out", False)),
            has_nan_or_inf=bool(ver.get("has_nan_inf", False)),
            candidate_ms=cand_ms,
            compile_ms=compile_ms,
            eager_ms=eager_ms,
            min_bytes_moved=int(spec["min_bytes_moved"]),
            flops=int(spec["flops"]),
            target_arch=spec["target_arch"],
            n_spills=n_spills,
            local_mem_ops=local_ops,
            vec4_load_ratio=vec_ratio,
            has_v4_ld=has_v4_ld,
            uses_dot=uses_dot,
            has_wgmma=has_wgmma,
            has_mma_sync=has_mma_sync,
            privileged_feedback=str(ver.get("privileged_feedback", "")),
        ).to_dict()

    def _tool_validate_plan(self, plan_json: str) -> str:
        res = validate_strategist_plan(plan_json)
        return json.dumps(
            {
                "valid": res.valid,
                "errors": res.errors,
                "warnings": res.warnings,
                "estimated_shared_bytes": res.estimated_shared_bytes,
            }
        )

    def _tool_check_ast(self, code: str) -> str:
        trajectory = self.active_trajectory()
        ctx = (trajectory.info.get(CONTEXT_KEY) or {}) if trajectory is not None else {}
        spec = _parse_problem_spec(ctx, self.target_arch)
        arch = spec["target_arch"]
        elem_bytes = _infer_elem_bytes(
            str(spec.get("reference_code") or ""),
            req_elem_bytes=spec.get("elem_bytes"),
            req_dtype=spec.get("dtype"),
        )
        ast_res = validate_kernel_ast(
            code,
            target_arch=arch,
            max_autotune_configs=self.max_autotune_configs,
            reject_autotune_bombs=False,
            strict_silicon_lessons=self.strict_silicon_lessons,
            allow_hybrid_cublas_triton=self.allow_hybrid_cublas_triton,
        )
        capped_src, at_rep = cap_autotune_configs(
            code,
            target_arch=arch,
            max_configs=self.max_autotune_configs,
            elem_bytes=elem_bytes,
        )
        return json.dumps(
            {
                **ast_res.to_dict(),
                "autotune_report": at_rep.to_dict(),
                "source_changed_by_capper": capped_src != code,
            }
        )

    def _tool_profile_kernel(self, code: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("profile_kernel called outside an active episode")
        trajectory.info["profile_calls"] = trajectory.info.get("profile_calls", 0) + 1
        res = self._evaluate_candidate(trajectory, code)
        trajectory.info["last_verification"] = res
        trajectory.info["privileged_feedback"] = res.get("privileged_feedback", "")
        return res.get("privileged_feedback", json.dumps(res))

    def _tool_submit_kernel(self, code: str, plan_json: str = "") -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("submit_kernel called outside an active episode")
        info = trajectory.info
        info["submit_calls"] = info.get("submit_calls", 0) + 1
        info["submitted_code"] = code
        if plan_json.strip():
            plan_res = validate_strategist_plan(plan_json)
            info["strategist_plan_valid"] = plan_res.valid
        res = self._evaluate_candidate(trajectory, code)
        ctx = info.get(CONTEXT_KEY) or {}
        rb = self._compute_breakdown_from_result(ctx, res)
        info["submitted_verification"] = res
        info["reward_breakdown"] = rb
        info["privileged_feedback"] = res.get("privileged_feedback", "")
        accepted = (
            bool(res.get("ast_passed"))
            and bool(res.get("correctness_passed"))
            and float(rb.get("speedup_vs_compile", 0.0)) >= self.solve_speedup_threshold
        )
        info["accepted_submission"] = accepted
        if accepted or info["submit_calls"] >= self.max_submissions:
            info[COMPLETED_KEY] = True
        return json.dumps(
            {
                "accepted": accepted,
                "ast_passed": bool(res.get("ast_passed")),
                "correctness_passed": bool(res.get("correctness_passed")),
                "speedup_vs_compile": rb.get("speedup_vs_compile", 0.0),
                "privileged_feedback": info["privileged_feedback"],
            }
        )

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if outcome.done:
            return outcome
        if outcome.trajectory.info.get(COMPLETED_KEY):
            return outcome._replace(done=True)
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        # ``context`` on a finished step carries step args (such as ``tool_calls``), so merge reset context first.
        ctx = {**(info.get(CONTEXT_KEY) or {}), **(context or {})}
        spec = _parse_problem_spec(ctx, self.target_arch)
        info[EPISODE_SLICES_KEY] = {
            "arch": spec["target_arch"],
            "family": str(spec["family"]),
            "bottleneck": str(spec["bottleneck_class"]),
        }

        if self.objective_term is None or not info.get(COMPLETED_KEY):
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        ver = info.get("submitted_verification")
        if ver is None and self.allow_text_code_fallback:
            extracted = extract_python_source(info.get("final_response", ""))
            if extracted:
                info["submitted_code"] = extracted
                try:
                    ver = self._evaluate_candidate(trajectory, extracted)
                    info["submitted_verification"] = ver
                except Exception as exc:
                    info[EPISODE_INVALID_KEY] = True
                    info[EPISODE_INVALID_REASON_KEY] = f"KernelForge evaluator failed: {type(exc).__name__}: {exc}"
                    info[SOLVE_RATE_KEY] = 0.0
                    return EpisodeGrade(0.0)

        if ver is None:
            if ANSWER_KEY in ctx and ctx[ANSWER_KEY] is None:
                return self._null_answer_grade(trajectory)
            info[SOLVE_RATE_KEY] = 0.0
            return EpisodeGrade(0.0)

        rb_dict = info.get("reward_breakdown") or self._compute_breakdown_from_result(ctx, ver)
        info["reward_breakdown"] = rb_dict
        info["privileged_feedback"] = str(ver.get("privileged_feedback", info.get("privileged_feedback", "")))

        rb = RewardBreakdown(**rb_dict)
        objective = normalize_episode_objective(rb)
        solved = (
            rb.ast_passed
            and rb.correctness_passed
            and rb.speedup_vs_compile >= self.solve_speedup_threshold
        )
        info[SOLVE_RATE_KEY] = 1.0 if solved else 0.0

        ast_shaping = 0.0 if rb.ast_passed else -0.25
        hygiene_shaping = round(rb.vectorization_bonus + rb.wgmma_bonus - rb.spill_penalty, 4)
        return EpisodeGrade(objective, {"ast_gate": ast_shaping, "silicon_hygiene": hygiene_shaping})


def _worker_telemetry_flags(
    ver: dict[str, Any],
    target_arch: TargetHardware,
    *,
    speed_repair_threshold: float = 0.0,
    speedup_vs_compile: float | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Inspect verification telemetry for compile/parity fails, spills, v4 drop, SM90 wgmma fallback, or slow speed."""
    hw = resolve_hardware_spec(target_arch)
    ast_ok = bool(ver.get("ast_passed", False))
    corr_ok = bool(ver.get("correctness_passed", False))
    crashed = bool(ver.get("crashed", False) or ver.get("timed_out", False))
    kms = ver.get("kernels_metadata") or []
    n_spills = sum(int(km.get("n_spills", 0) or 0) for km in kms)
    max_regs = max((int(km.get("n_regs", 0) or 0) for km in kms), default=0)
    min_v4 = min((float((km.get("ptx") or {}).get("vec4_load_ratio", 1.0) or 0.0) for km in kms), default=1.0)
    has_mma = any((km.get("ptx") or {}).get("mma_sync_count", 0) > 0 for km in kms)
    has_wgmma = any((km.get("ptx") or {}).get("wgmma_count", 0) > 0 for km in kms)
    dropped_wgmma = hw.supports_wgmma and has_mma and not has_wgmma
    dropped_v4 = bool(kms) and min_v4 < 0.25 and not (has_wgmma or has_mma)
    if speedup_vs_compile is not None:
        eff_speedup = float(speedup_vs_compile)
    elif isinstance(ver.get("reward_breakdown"), dict) and ver["reward_breakdown"].get("speedup_vs_compile") is not None:
        eff_speedup = float(ver["reward_breakdown"]["speedup_vs_compile"])
    else:
        cand_ms = (ver.get("candidate_timing") or {}).get("median_ms")
        comp_ms = (ver.get("compile_timing") or {}).get("median_ms")
        eff_speedup = (float(comp_ms) / float(cand_ms)) if (cand_ms and comp_ms and float(cand_ms) > 0.0) else 0.0
    below_speed_threshold = bool(
        float(speed_repair_threshold) > 0.0
        and ast_ok
        and corr_ok
        and (not crashed)
        and eff_speedup < float(speed_repair_threshold)
    )
    needs_repair = (
        (not ast_ok)
        or (not corr_ok)
        or crashed
        or (n_spills > 0)
        or dropped_wgmma
        or dropped_v4
        or below_speed_threshold
    )
    summary = {
        "n_spills": n_spills,
        "n_regs": max_regs,
        "min_v4_ratio": round(min_v4, 3),
        "dropped_wgmma": dropped_wgmma,
        "dropped_v4": dropped_v4,
        "below_speed_threshold": below_speed_threshold,
        "speedup_vs_compile": round(eff_speedup, 4),
        "ptx_status": f"regs={max_regs},spills={n_spills},v4={min_v4:.2f},wgmma={int(has_wgmma)}",
        "bottleneck_regime": (
            "ast_reject"
            if not ast_ok
            else "crash_or_timeout"
            if crashed
            else "parity_fail"
            if not corr_ok
            else "reg_spill"
            if n_spills > 0
            else "wgmma_fallback"
            if dropped_wgmma
            else "scalar_mem"
            if dropped_v4
            else "slow_vs_compile"
            if below_speed_threshold
            else "healthy"
        ),
    }
    return needs_repair, summary


@dataclass
class CoderOutcome:
    """Evaluated Markovian Coder outcome with role/turn-isolated advantage, loss_weight, and SDPG feedback."""

    coder_id: str
    slot_id: str
    turn: int
    layout_family: str
    norm_group: tuple[str, str, int]
    loss_weight: float
    student_prompt: str
    teacher_prompt: str
    completion: str
    code: str
    reward: float
    advantage: float
    sdpg_gate: int
    is_null_plan: bool
    verification: dict[str, Any]
    reward_breakdown: dict[str, Any]
    summary_flags: dict[str, Any]
    parent_coder_id: str | None = None
    delta_reward: float | None = None
    whitecircle_violated_policies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PrescriberOutcome:
    """Evaluated Prescriber outcome scored strictly by counterfactual (Turn 0) or repair delta (Turn 1) uplift."""

    prescriber_id: str
    slot_id: str
    turn: int
    layout_family: str
    norm_group: tuple[str, str, int]
    loss_weight: float
    student_prompt: str
    teacher_prompt: str
    completion: str
    plan_valid: bool
    raw_reward: float
    advantage: float
    sdpg_gate: int
    validation_errors: list[str]
    plan_json: str = ""
    raw_json_valid: bool = True
    was_repaired_fallback: bool = False
    children_correct_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalized_code_ast_hash(code: str) -> str:
    """Compute a whitespace/comment-invariant AST digest (falling back to normalized text SHA-256 on SyntaxError)."""
    stripped = (code or "").strip()
    try:
        tree = ast.parse(stripped)
        dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    except SyntaxError:
        norm = re.sub(r"\s+", " ", stripped)
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _select_top_distinct_parents(coders_out: list[CoderOutcome], k: int = 2) -> list[CoderOutcome]:
    """Select up to ``k`` distinct Turn-0 parents enforcing distinct slots, distinct AST hashes, and distinct rewards.

    Fallback order when fewer than ``k`` strict parents exist:
    1. Distinct ``slot_id`` AND distinct normalized AST hash AND distinct reward (``R(Code0^(1)) != R(Code0^(2))``).
    2. Distinct normalized AST hash AND distinct reward (e.g., ``num_plans=0`` single-slot mode).
    3. Distinct ``slot_id`` AND distinct normalized AST hash (when <2 distinct-reward candidates exist).
    4. Distinct normalized AST hash only.
    """
    if k <= 0 or not coders_out:
        return []
    ordered = sorted(
        coders_out,
        key=lambda c: (
            float(c.reward),
            1 if c.verification.get("correctness_passed") else 0,
            float(c.reward_breakdown.get("speedup_vs_compile", 0.0)),
        ),
        reverse=True,
    )
    ast_hashes = {c.coder_id: _normalized_code_ast_hash(c.code) for c in ordered}

    parents: list[CoderOutcome] = [ordered[0]]
    seen_ids: set[str] = {ordered[0].coder_id}
    seen_slots: set[str] = {ordered[0].slot_id}
    seen_asts: set[str] = {ast_hashes[ordered[0].coder_id]}
    seen_rewards: set[float] = {round(float(ordered[0].reward), 6)}

    passes: tuple[tuple[bool, bool], ...] = (
        (True, True),   # distinct slot + distinct AST + distinct reward
        (False, True),  # distinct AST + distinct reward (handles single-slot k=0)
        (True, False),  # distinct slot + distinct AST (graceful fallback if rewards tie)
        (False, False), # distinct AST only
    )
    for req_slot, req_reward in passes:
        if len(parents) >= k:
            break
        for cand in ordered:
            if cand.coder_id in seen_ids:
                continue
            cand_ast = ast_hashes[cand.coder_id]
            if cand_ast in seen_asts:
                continue
            if req_slot and cand.slot_id in seen_slots:
                continue
            r_key = round(float(cand.reward), 6)
            if req_reward and r_key in seen_rewards:
                continue
            parents.append(cand)
            seen_ids.add(cand.coder_id)
            seen_slots.add(cand.slot_id)
            seen_asts.add(cand_ast)
            seen_rewards.add(r_key)
            if len(parents) >= k:
                break
    return parents


def _parents_have_distinct_rewards(parents: list[CoderOutcome]) -> bool:
    """Return True iff at least 2 Turn-1 parents were selected and every selected parent has a distinct reward."""
    if len(parents) < 2:
        return False
    return len({round(float(p.reward), 6) for p in parents}) == len(parents)


@dataclass
class PrescriberCoderRolloutBatch:
    """Closed-loop Markovian Prescriber-Coder SDPG batch anchored at byte-identical P(x) across roles/turns."""

    problem_id: str
    shared_prefix: str
    mode: str
    null_plan_mean_reward: float | None
    null_plan_best_reward: float | None
    compile_baseline_reward: float
    best_turn0_code: str
    best_turn0_reward: float
    diag_0: str
    turn1_parent_codes: list[str]
    turn1_parent_rewards: list[float]
    turn0_swarm_table_xml: str
    turn1_swarm_table_xml: str | None
    prescribers: list[PrescriberOutcome]
    coders: list[CoderOutcome]
    metrics: dict[str, float]
    parents_have_distinct_rewards: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_training_rows(self) -> list[dict[str, Any]]:
        """Flatten Prescriber and Coder outcomes into loss_weight-scaled SDPG training rows."""
        rows: list[dict[str, Any]] = []
        for p in self.prescribers:
            rows.append(
                {
                    "id": p.prescriber_id,
                    "problem_id": self.problem_id,
                    "role": "prescriber",
                    "turn": p.turn,
                    "norm_group": list(p.norm_group),
                    "loss_weight": p.loss_weight,
                    "advantage": p.advantage,
                    "sdpg_gate": p.sdpg_gate,
                    "student_prompt": p.student_prompt,
                    "teacher_prompt": p.teacher_prompt,
                    "completion": p.completion,
                    "reward": p.raw_reward,
                    "plan_json": p.plan_json,
                    "raw_json_valid": p.raw_json_valid,
                    "was_repaired_fallback": p.was_repaired_fallback,
                }
            )
        for c in self.coders:
            rows.append(
                {
                    "id": c.coder_id,
                    "problem_id": self.problem_id,
                    "role": "coder",
                    "turn": c.turn,
                    "norm_group": list(c.norm_group),
                    "loss_weight": c.loss_weight,
                    "advantage": c.advantage,
                    "sdpg_gate": c.sdpg_gate,
                    "student_prompt": c.student_prompt,
                    "teacher_prompt": c.teacher_prompt,
                    "completion": c.completion,
                    "reward": c.reward,
                    "parent_coder_id": c.parent_coder_id,
                    "delta_reward": c.delta_reward,
                }
            )
        return rows


def should_skip_turn1_for_turn0_outcomes(
    coders_out: list[CoderOutcome],
    threshold: float,
) -> bool:
    """True when Turn-0 already solved the problem cleanly (correct, 0 spills, speedup >= threshold)."""
    thr = float(threshold)
    if thr <= 0.0 or not coders_out:
        return False
    for c in coders_out:
        if getattr(c, "whitecircle_violated_policies", None) or (c.summary_flags or {}).get("whitecircle_flagged"):
            continue
        ver = c.verification or {}
        if not bool(ver.get("correctness_passed", False)):
            continue
        if ver.get("ast_passed") is False:
            continue
        kms = ver.get("kernels_metadata") or []
        if kms:
            n_spills = sum(int(km.get("n_spills", 0) or 0) for km in kms)
        else:
            n_spills = int((c.summary_flags or {}).get("n_spills", 0) or 0)
        if n_spills != 0:
            continue
        spd = float((c.reward_breakdown or {}).get("speedup_vs_compile", 0.0) or 0.0)
        if spd <= 0.0:
            cand_ms = (ver.get("candidate_timing") or {}).get("median_ms")
            comp_ms = (ver.get("compile_timing") or {}).get("median_ms")
            if cand_ms and comp_ms and float(cand_ms) > 0.0:
                spd = float(comp_ms) / float(cand_ms)
        if spd >= thr:
            return True
    return False


class PrescriberCoderCollector:
    """Markovian Prescriber-Coder SDPG collector supporting counterfactual NULL_PLAN and single-agent num_plans=0."""

    def __init__(
        self,
        env: KernelForgeEnvironment,
        *,
        num_plans: int = 3,
        coders_per_slot: int = 3,
        null_plan_coders: int | None = None,
        include_null_plan: bool = True,
        enable_turn1: bool = True,
        turn1_branches: int = 2,
        turn1_coders_per_parent: int = 2,
        turn1_skip_fast_threshold: float = 0.0,
        prescriber_loss_weight: float = PRESCRIBER_LOSS_WEIGHT,
        coder_loss_weight: float = CODER_LOSS_WEIGHT,
        turn0_whitecircle_scorer: Callable[[list[dict[str, Any]]], dict[str, dict[str, Any]]] | None = None,
    ):
        require_callable(type(self).__name__, **present(turn0_whitecircle_scorer=turn0_whitecircle_scorer))
        require_int(type(self).__name__, ge=0, num_plans=num_plans, turn1_branches=turn1_branches)
        require_int(
            type(self).__name__,
            ge=1,
            coders_per_slot=coders_per_slot,
            turn1_coders_per_parent=turn1_coders_per_parent,
        )
        if null_plan_coders is not None:
            require_int(type(self).__name__, ge=1, null_plan_coders=null_plan_coders)
        require_finite(
            type(self).__name__,
            gt=0,
            prescriber_loss_weight=prescriber_loss_weight,
            coder_loss_weight=coder_loss_weight,
        )
        require_finite(
            type(self).__name__,
            ge=0,
            turn1_skip_fast_threshold=turn1_skip_fast_threshold,
        )
        if num_plans == 0 and not include_null_plan:
            raise ValueError("num_plans=0 requires include_null_plan=True to generate direct Coders.")
        self.env = env
        self.num_plans = int(num_plans)
        self.coders_per_slot = int(coders_per_slot)
        self.null_plan_coders: int | None = int(null_plan_coders) if null_plan_coders is not None else None
        self.include_null_plan = bool(include_null_plan)
        self.enable_turn1 = bool(enable_turn1)
        self.turn1_branches = int(turn1_branches)
        self.turn1_coders_per_parent = int(turn1_coders_per_parent)
        self.turn1_skip_fast_threshold = float(turn1_skip_fast_threshold)
        self.prescriber_loss_weight = float(prescriber_loss_weight)
        self.coder_loss_weight = float(coder_loss_weight)
        self.turn0_whitecircle_scorer = turn0_whitecircle_scorer

    @staticmethod
    def _parse_portfolio_plans_detailed(
        raw_text: str,
        *,
        expected_k: int,
        default_problem_id: str = "task",
        default_target_hardware: str = "SM90",
        default_bottleneck_class: str = "memory_bound_fusion",
    ) -> tuple[list[PrescriberPlan], bool, list[str], bool, list[bool]]:
        raw_json, extracted_ok = extract_json_payload_with_status(raw_text)
        return parse_strategist_portfolio_detailed(
            raw_json,
            expected_k=expected_k,
            default_problem_id=default_problem_id,
            default_target_hardware=default_target_hardware,
            default_bottleneck_class=default_bottleneck_class,
            raw_json_valid_hint=extracted_ok,
        )

    @staticmethod
    def _parse_portfolio_plans(
        raw_text: str,
        *,
        expected_k: int,
        default_problem_id: str = "task",
        default_target_hardware: str = "SM90",
    ) -> tuple[list[PrescriberPlan], bool, list[str]]:
        raw_json = extract_json_payload(raw_text)
        return parse_strategist_portfolio_lenient(
            raw_json,
            expected_k=expected_k,
            default_problem_id=default_problem_id,
            default_target_hardware=default_target_hardware,
        )

    @staticmethod
    def _parse_single_plan_detailed(
        raw_text: str,
        *,
        default_problem_id: str = "task",
        default_target_hardware: str = "SM90",
        default_bottleneck_class: str = "memory_bound_fusion",
    ) -> tuple[PrescriberPlan | None, bool, list[str], bool, bool]:
        raw_json, extracted_ok = extract_json_payload_with_status(raw_text)
        return parse_strategist_plan_detailed(
            raw_json,
            default_problem_id=default_problem_id,
            default_target_hardware=default_target_hardware,
            default_bottleneck_class=default_bottleneck_class,
            raw_json_valid_hint=extracted_ok,
        )

    @staticmethod
    def _parse_single_plan(
        raw_text: str,
        *,
        default_problem_id: str = "task",
        default_target_hardware: str = "SM90",
    ) -> tuple[PrescriberPlan | None, bool, list[str]]:
        raw_json = extract_json_payload(raw_text)
        return parse_strategist_plan_lenient(
            raw_json,
            default_problem_id=default_problem_id,
            default_target_hardware=default_target_hardware,
        )

    def _evaluate_coders(
        self,
        spec: dict[str, Any],
        prefix: str,
        prompts: list[str],
        completions: list[str],
        *,
        slot_ids: list[str],
        layout_families: list[str],
        plans: list[PrescriberPlan | None],
        turn: int,
        code_0: str | None = None,
        diag_0: str | None = None,
        code_0_list: list[str | None] | None = None,
        diag_0_list: list[str | None] | None = None,
        wc_violations_list: list[Sequence[str] | None] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        arch = spec["target_arch"]
        entries: list[dict[str, Any]] = []
        swarm_rows: list[dict[str, Any]] = []
        c0_items = code_0_list if code_0_list is not None else [code_0] * len(prompts)
        d0_items = diag_0_list if diag_0_list is not None else [diag_0] * len(prompts)
        wc_items = wc_violations_list if wc_violations_list is not None else [None] * len(prompts)
        extracted_codes = [extract_python_source(comp) or comp for comp in completions]
        verifications = self.env.verify_batch_for_specs([(spec, code) for code in extracted_codes])
        for idx, (prompt, comp, code, ver, sid, fam, plan, c0, d0, wc_v) in enumerate(
            zip(
                prompts,
                completions,
                extracted_codes,
                verifications,
                slot_ids,
                layout_families,
                plans,
                c0_items,
                d0_items,
                wc_items,
                strict=True,
            )
        ):
            rb = self.env._compute_breakdown_from_result(spec, ver)
            _, flags = _worker_telemetry_flags(ver, arch)
            if plan is not None:
                flags["plan_json"] = (
                    plan.to_compact_json()
                    if isinstance(plan, StrategistPlan)
                    else (plan if isinstance(plan, str) else json.dumps(plan, separators=(",", ":")))
                )
            feedback_xml = str(ver.get("privileged_feedback", "")).strip()
            if not feedback_xml:
                feedback_xml = (
                    f"<privileged_compiler_feedback arch={arch!r}>\n"
                    f"status={flags['bottleneck_regime']}\n"
                    "</privileged_compiler_feedback>"
                )
            teacher_prompt = format_coder_teacher_prompt(
                prefix,
                feedback_xml,
                turn=turn,
                plan=plan,
                code_0=c0,
                diag_0=d0,
                whitecircle_violated_policies=wc_v,
            )
            cid = f"t{turn}_{sid}_c{idx}"
            entries.append(
                {
                    "coder_id": cid,
                    "slot_id": sid,
                    "turn": turn,
                    "layout_family": fam,
                    "student_prompt": prompt,
                    "teacher_prompt": teacher_prompt,
                    "completion": comp,
                    "code": code,
                    "reward": float(rb["reward"]),
                    "is_null_plan": sid == NULL_PLAN_ID,
                    "ver": ver,
                    "rb": rb,
                    "flags": flags,
                }
            )
            swarm_rows.append(
                {
                    "worker_id": cid,
                    "layout_family": fam,
                    "ast_passed": bool(ver.get("ast_passed", False)),
                    "correctness_passed": bool(ver.get("correctness_passed", False)),
                    "speedup_vs_compile": float(rb.get("speedup_vs_compile", 0.0)),
                    "bottleneck_regime": flags["bottleneck_regime"],
                    "ptx_status": flags["ptx_status"],
                    "reward": float(rb["reward"]),
                    "repaired": turn > 0,
                }
            )
        return entries, swarm_rows

    def collect(
        self,
        problem: OpDAGProblem | dict[str, Any],
        *,
        prescriber_generate_fn: Callable[[list[str]], list[str]] | None,
        coder_generate_fn: Callable[[list[str]], list[str]],
    ) -> PrescriberCoderRolloutBatch:
        """Execute Turn-0 Prescriber (+ NULL_PLAN counterfactual) -> top-2 distinct Turn-1 Markovian reset."""
        return self.collect_batch(
            [problem],
            prescriber_generate_fn=prescriber_generate_fn,
            coder_generate_fn=coder_generate_fn,
        )[0]

    def collect_batch(
        self,
        problems: list[OpDAGProblem | dict[str, Any]],
        *,
        prescriber_generate_fn: Callable[[list[str]], list[str]] | None,
        coder_generate_fn: Callable[[list[str]], list[str]],
    ) -> list[PrescriberCoderRolloutBatch]:
        """Batched Turn-0 -> Turn-1 Prescriber-Coder rollouts across problems (single batched generate per phase)."""
        if not problems:
            return []
        arch = self.env.target_arch
        mode = "single_agent_markov" if self.num_plans == 0 else "prescriber_coder_sdpg"
        if self.num_plans > 0 and prescriber_generate_fn is None:
            raise ValueError("prescriber_generate_fn is required when num_plans > 0.")

        states: list[dict[str, Any]] = []
        for problem in problems:
            spec = _parse_problem_spec(
                problem.to_dict() if isinstance(problem, OpDAGProblem) else dict(problem),
                arch,
            )
            prefix = build_prescriber_coder_prefix(problem)
            pid = problem.problem_id if isinstance(problem, OpDAGProblem) else str(problem.get("problem_id", "task"))
            states.append({"spec": spec, "prefix": prefix, "pid": pid})

        # ------------------------------------------------------------------
        # Turn 0 Phase A: Batch Prescribers across all problems
        # ------------------------------------------------------------------
        if self.num_plans > 0 and prescriber_generate_fn is not None:
            t0_pr_prompts = [format_prescriber_turn0_prompt(st["prefix"], num_plans=self.num_plans) for st in states]
            t0_pr_replies = list(prescriber_generate_fn(t0_pr_prompts))
            if len(t0_pr_replies) != len(states):
                raise ValueError(f"Expected {len(states)} Turn-0 Prescriber outputs, got {len(t0_pr_replies)}")
            for st, pr_p, pr_raw in zip(states, t0_pr_prompts, t0_pr_replies, strict=True):
                plans, ok, errs, raw_json_valid, plan_repaired = self._parse_portfolio_plans_detailed(
                    pr_raw,
                    expected_k=self.num_plans,
                    default_problem_id=st["pid"],
                    default_target_hardware=arch,
                    default_bottleneck_class=str(st["spec"].get("bottleneck_class", "memory_bound_fusion")),
                )
                st["t0_pr_prompt"] = pr_p
                st["t0_pr_raw"] = pr_raw
                st["t0_plans"] = plans
                st["t0_port_valid"] = ok
                st["t0_port_errs"] = errs
                st["t0_raw_json_valid"] = raw_json_valid
                st["t0_plan_repaired"] = plan_repaired
        else:
            for st in states:
                st["t0_pr_prompt"] = ""
                st["t0_pr_raw"] = ""
                st["t0_plans"] = []
                st["t0_port_valid"] = False
                st["t0_port_errs"] = []
                st["t0_raw_json_valid"] = False
                st["t0_plan_repaired"] = []

        # ------------------------------------------------------------------
        # Turn 0 Phase B: Batch all Coders across all problems
        # ------------------------------------------------------------------
        all_t0_prompts: list[str] = []
        for st in states:
            p_prompts: list[str] = []
            sids: list[str] = []
            fams: list[str] = []
            plan_refs: list[PrescriberPlan | None] = []
            prefix = st["prefix"]
            for j, plan in enumerate(st["t0_plans"]):
                for _ in range(self.coders_per_slot):
                    p_prompts.append(format_coder_turn0_prompt(prefix, plan))
                    sids.append(f"plan_{j}")
                    fams.append(str(plan.layout_family))
                    plan_refs.append(plan)
            if self.include_null_plan:
                n_null = (
                    self.null_plan_coders
                    if (self.num_plans > 0 and self.null_plan_coders is not None)
                    else self.coders_per_slot
                )
                for _ in range(n_null):
                    p_prompts.append(format_coder_turn0_prompt(prefix, None))
                    sids.append(NULL_PLAN_ID)
                    fams.append(NULL_PLAN_ID)
                    plan_refs.append(None)
            st["t0_c_slice"] = (len(all_t0_prompts), len(all_t0_prompts) + len(p_prompts))
            st["t0_c_prompts"] = p_prompts
            st["t0_slot_ids"] = sids
            st["t0_fams"] = fams
            st["t0_plan_refs"] = plan_refs
            all_t0_prompts.extend(p_prompts)

        all_t0_comps = list(coder_generate_fn(all_t0_prompts)) if all_t0_prompts else []
        if len(all_t0_comps) != len(all_t0_prompts):
            raise ValueError(f"Expected {len(all_t0_prompts)} Turn-0 Coder outputs, got {len(all_t0_comps)}")

        # ------------------------------------------------------------------
        # Turn 0 Phase C: CUDAZygotePool evaluation + LOO advantages/gates
        # ------------------------------------------------------------------
        for st in states:
            lo, hi = st["t0_c_slice"]
            t0_comps = all_t0_comps[lo:hi]
            spec = st["spec"]
            prefix = st["prefix"]
            pid = st["pid"]

            t0_entries, t0_swarm_rows = self._evaluate_coders(
                spec,
                prefix,
                st["t0_c_prompts"],
                t0_comps,
                slot_ids=st["t0_slot_ids"],
                layout_families=st["t0_fams"],
                plans=st["t0_plan_refs"],
                turn=0,
            )
            st["t0_swarm_xml"] = format_privileged_swarm_table(t0_swarm_rows, target_arch=spec["target_arch"], problem_id=pid)
            ref_compile_ver = next(
                (e["ver"] for e in t0_entries if ((e["ver"].get("compile_timing") or {}).get("median_ms") or 0) > 0),
                None,
            )
            r_compile = compile_baseline_reward(spec, ref_compile_ver)
            st["ref_compile_ver"] = ref_compile_ver
            st["r_compile"] = r_compile

            t0_coder_advs, _ = loo_group_advantages([e["reward"] for e in t0_entries])
            t0_coder_gates = [
                1
                if (
                    adv > 0.0
                    and bool(e["ver"].get("correctness_passed", False))
                )
                else 0
                for e, adv in zip(t0_entries, t0_coder_advs, strict=True)
            ]
            coders_out: list[CoderOutcome] = [
                CoderOutcome(
                    coder_id=e["coder_id"],
                    slot_id=e["slot_id"],
                    turn=0,
                    layout_family=e["layout_family"],
                    norm_group=(pid, "coder", 0),
                    loss_weight=self.coder_loss_weight,
                    student_prompt=e["student_prompt"],
                    teacher_prompt=e["teacher_prompt"],
                    completion=e["completion"],
                    code=e["code"],
                    reward=e["reward"],
                    advantage=adv,
                    sdpg_gate=gate,
                    is_null_plan=e["is_null_plan"],
                    verification=e["ver"],
                    reward_breakdown=e["rb"],
                    summary_flags=e["flags"],
                    parent_coder_id=None,
                    delta_reward=None,
                )
                for e, adv, gate in zip(t0_entries, t0_coder_advs, t0_coder_gates, strict=True)
            ]

            null_rewards = [c.reward for c in coders_out if c.is_null_plan]
            null_best = max(null_rewards) if null_rewards else None
            null_mean = (sum(null_rewards) / len(null_rewards)) if null_rewards else None
            st["null_best"] = null_best
            st["null_mean"] = null_mean

            prescribers_out: list[PrescriberOutcome] = []
            t0_plans = st["t0_plans"]
            if self.num_plans > 0:
                t0_p_teacher = format_prescriber_teacher_prompt(
                    prefix, st["t0_swarm_xml"], turn=0, num_plans=self.num_plans
                )
                if t0_plans:
                    t0_p_raw: list[float] = []
                    t0_p_correct_counts: list[int] = []
                    for j in range(len(t0_plans)):
                        slot_children = [c for c in coders_out if c.slot_id == f"plan_{j}"]
                        slot_r = [c.reward for c in slot_children]
                        r_bar = (sum(slot_r) / len(slot_r)) if slot_r else -1.0
                        t0_p_raw.append(round(r_bar, 6))
                        t0_p_correct_counts.append(
                            sum(1 for c in slot_children if bool(c.verification.get("correctness_passed", False)))
                        )
                    best_idx = max(range(len(t0_p_raw)), key=lambda idx: t0_p_raw[idx])
                    portfolio_best_r = round(float(t0_p_raw[best_idx]), 6)
                    portfolio_lift = (
                        round(portfolio_best_r - float(null_mean), 6) if null_mean is not None else portfolio_best_r
                    )
                    total_correct = sum(t0_p_correct_counts)
                    t0_raw_valid = bool(st["t0_raw_json_valid"])
                    any_repaired = (
                        any(bool(rep) for rep in st["t0_plan_repaired"])
                        or (not t0_raw_valid)
                        or (len(t0_plans) < self.num_plans)
                    )
                    plan_vals = [validate_strategist_plan(plan) for plan in t0_plans]
                    distinct_layouts = {
                        str(plan.layout_family)
                        for plan in t0_plans
                        if str(plan.layout_family) and str(plan.layout_family) != "unparsed"
                    }
                    min_distinct = min(2, self.num_plans)
                    portfolio_valid = (
                        bool(st["t0_port_valid"])
                        and all(pv.valid for pv in plan_vals)
                        and len(distinct_layouts) >= min_distinct
                    )
                    adv = round(max(0.0, portfolio_lift), 6)
                    gate = (
                        1
                        if (
                            t0_raw_valid
                            and (not any_repaired)
                            and portfolio_valid
                            and len(distinct_layouts) >= min_distinct
                            and total_correct > 0
                            and portfolio_lift > 0.0
                        )
                        else 0
                    )
                    val_errs = (
                        list(st["t0_port_errs"])
                        if not st["t0_port_valid"]
                        else [err for pv in plan_vals for err in pv.errors]
                    )
                    portfolio_json = json.dumps([plan.to_dict() for plan in t0_plans], separators=(",", ":"))
                    prescribers_out.append(
                        PrescriberOutcome(
                            prescriber_id="t0_portfolio",
                            slot_id="portfolio",
                            turn=0,
                            layout_family=str(t0_plans[best_idx].layout_family),
                            norm_group=(pid, "prescriber", 0),
                            loss_weight=self.prescriber_loss_weight,
                            student_prompt=st["t0_pr_prompt"],
                            teacher_prompt=t0_p_teacher,
                            completion=st["t0_pr_raw"],
                            plan_valid=portfolio_valid,
                            raw_reward=portfolio_best_r,
                            advantage=adv,
                            sdpg_gate=gate,
                            validation_errors=val_errs,
                            plan_json=portfolio_json,
                            raw_json_valid=t0_raw_valid,
                            was_repaired_fallback=any_repaired,
                            children_correct_count=total_correct,
                        )
                    )
                else:
                    # Preserve unparseable/truncated Turn-0 Prescriber completion with sdpg_gate=0.
                    prescribers_out.append(
                        PrescriberOutcome(
                            prescriber_id="t0_portfolio",
                            slot_id="portfolio",
                            turn=0,
                            layout_family="unparsed",
                            norm_group=(pid, "prescriber", 0),
                            loss_weight=self.prescriber_loss_weight,
                            student_prompt=st["t0_pr_prompt"],
                            teacher_prompt=t0_p_teacher,
                            completion=st["t0_pr_raw"],
                            plan_valid=False,
                            raw_reward=-1.0,
                            advantage=0.0,
                            sdpg_gate=0,
                            validation_errors=list(st["t0_port_errs"]) or ["Unparseable Turn-0 Prescriber JSON"],
                            plan_json="",
                            raw_json_valid=False,
                            was_repaired_fallback=True,
                            children_correct_count=0,
                        )
                    )

            top_parents = _select_top_distinct_parents(coders_out, k=max(1, self.turn1_branches))
            best_t0 = top_parents[0] if top_parents else None
            st["coders_out"] = coders_out
            st["prescribers_out"] = prescribers_out
            st["top_parents"] = top_parents
            st["parents_have_distinct_rewards"] = _parents_have_distinct_rewards(top_parents)
            st["code_0"] = best_t0.code if best_t0 is not None else ""
            st["r_code_0"] = float(best_t0.reward) if best_t0 is not None else -1.0
            st["diag_0"] = (
                format_zygote_repair_diag(best_t0.verification, max_chars=200)
                if best_t0 is not None
                else "<zygote_diag_60tok>no_turn0_candidates</zygote_diag_60tok>"
            )
            st["parent_diags"] = [format_zygote_repair_diag(p.verification, max_chars=200) for p in top_parents]
            st["t1_swarm_xml"] = None
            st["skip_turn1"] = should_skip_turn1_for_turn0_outcomes(coders_out, self.turn1_skip_fast_threshold)

        # ------------------------------------------------------------------
        # Turn 0 Phase D: Optional live White Circle scoring + Turn-1 feedback wiring
        # ------------------------------------------------------------------
        if self.turn0_whitecircle_scorer is not None:
            t0_wc_inputs: list[dict[str, Any]] = [
                {"traj_id": f"{st['pid']}_{c.coder_id}", "problem_id": st["pid"], "coder": c}
                for st in states
                for c in st["coders_out"]
            ]
            wc_t0_scores = self.turn0_whitecircle_scorer(t0_wc_inputs) or {}
            for st in states:
                pid = st["pid"]
                for c in st["coders_out"]:
                    wc_rec = wc_t0_scores.get(f"{pid}_{c.coder_id}") or wc_t0_scores.get(c.coder_id)
                    if not isinstance(wc_rec, dict):
                        continue
                    violated = extract_whitecircle_violated_policies(wc_rec)
                    flagged = bool(wc_rec.get("flagged")) or bool(violated)
                    c.whitecircle_violated_policies = list(violated)
                    c.summary_flags["whitecircle_flagged"] = flagged
                    c.summary_flags["whitecircle_violated_policies"] = list(violated)
                    c.verification["whitecircle"] = dict(wc_rec)
                st["skip_turn1"] = should_skip_turn1_for_turn0_outcomes(
                    st["coders_out"], self.turn1_skip_fast_threshold
                )

        # ------------------------------------------------------------------
        # Turn 1 Phase A: Batch Turn-1 Prescribers across all problems
        # ------------------------------------------------------------------
        if self.enable_turn1 and self.turn1_branches > 0 and self.num_plans > 0 and prescriber_generate_fn is not None:
            all_t1_pr_prompts: list[str] = []
            for st in states:
                if st.get("skip_turn1"):
                    st["t1_pr_slice"] = (len(all_t1_pr_prompts), len(all_t1_pr_prompts))
                    st["t1_pr_prompts"] = []
                    continue
                pr_list = [
                    format_prescriber_turn1_prompt(
                        st["prefix"],
                        p.code,
                        d,
                        whitecircle_violated_policies=p.whitecircle_violated_policies,
                    )
                    for p, d in zip(st["top_parents"], st["parent_diags"], strict=True)
                ]
                st["t1_pr_slice"] = (len(all_t1_pr_prompts), len(all_t1_pr_prompts) + len(pr_list))
                st["t1_pr_prompts"] = pr_list
                all_t1_pr_prompts.extend(pr_list)
            all_t1_pr_comps = list(prescriber_generate_fn(all_t1_pr_prompts)) if all_t1_pr_prompts else []
            if len(all_t1_pr_comps) != len(all_t1_pr_prompts):
                raise ValueError(f"Expected {len(all_t1_pr_prompts)} Turn-1 Prescriber outputs, got {len(all_t1_pr_comps)}")
            for st in states:
                lo, hi = st["t1_pr_slice"]
                st["t1_pr_comps"] = all_t1_pr_comps[lo:hi]

        # ------------------------------------------------------------------
        # Turn 1 Phase B: Batch Turn-1 Coders across all problems
        # ------------------------------------------------------------------
        all_t1_c_prompts: list[str] = []
        if self.enable_turn1 and self.turn1_branches > 0:
            for st in states:
                if st.get("skip_turn1"):
                    st["t1_c_slice"] = (len(all_t1_c_prompts), len(all_t1_c_prompts))
                    st["t1_c_prompts"] = []
                    continue
                prefix = st["prefix"]
                top_parents = st["top_parents"]
                parent_diags = st["parent_diags"]
                t1_prompts: list[str] = []
                t1_slot_ids: list[str] = []
                t1_fams: list[str] = []
                t1_plans: list[PrescriberPlan | None] = []
                t1_parent_ids: list[str] = []
                t1_parent_codes: list[str] = []
                t1_parent_diags: list[str] = []
                t1_parent_wc_violations: list[list[str]] = []
                t1_parent_rewards: list[float] = []
                t1_branch_indices: list[int] = []
                # Per-parent-branch Turn-1 Prescriber metadata
                t1_branch_slot_ids: list[str] = []
                t1_branch_fams: list[str] = []
                t1_branch_plan_jsons: list[str] = []
                t1_p_valids: list[bool] = []
                t1_p_errs: list[list[str]] = []
                t1_p_raw_valids: list[bool] = []
                t1_p_repaired: list[bool] = []

                if self.num_plans > 0:
                    for b_idx, (parent_b, diag_b, p_comp) in enumerate(
                        zip(top_parents, parent_diags, st["t1_pr_comps"], strict=True)
                    ):
                        plan_1, ok_1, err_1, raw_ok_1, repaired_1 = self._parse_single_plan_detailed(
                            p_comp,
                            default_problem_id=st["pid"],
                            default_target_hardware=arch,
                            default_bottleneck_class=str(st["spec"].get("bottleneck_class", "memory_bound_fusion")),
                        )
                        sid_b = f"turn1_plan_{b_idx}"
                        fam_b = str(plan_1.layout_family) if plan_1 is not None else "unparsed"
                        t1_branch_slot_ids.append(sid_b)
                        t1_branch_fams.append(fam_b)
                        t1_branch_plan_jsons.append(plan_1.to_json(indent=None) if plan_1 is not None else "")
                        t1_p_valids.append(ok_1)
                        t1_p_errs.append(err_1)
                        t1_p_raw_valids.append(raw_ok_1)
                        t1_p_repaired.append(repaired_1)
                        for _ in range(self.turn1_coders_per_parent):
                            t1_slot_ids.append(sid_b)
                            t1_fams.append(fam_b)
                            t1_plans.append(plan_1)
                            t1_parent_ids.append(parent_b.coder_id)
                            t1_parent_codes.append(parent_b.code)
                            t1_parent_diags.append(diag_b)
                            t1_parent_wc_violations.append(list(parent_b.whitecircle_violated_policies))
                            t1_parent_rewards.append(float(parent_b.reward))
                            t1_branch_indices.append(b_idx)
                            t1_prompts.append(
                                format_coder_turn1_prompt(
                                    prefix,
                                    parent_b.code,
                                    plan_1=plan_1,
                                    diag_0=diag_b,
                                    whitecircle_violated_policies=parent_b.whitecircle_violated_policies,
                                )
                            )
                else:
                    for b_idx, (parent_b, diag_b) in enumerate(zip(top_parents, parent_diags, strict=True)):
                        sid_b = f"turn1_{NULL_PLAN_ID}_{b_idx}"
                        for _ in range(self.turn1_coders_per_parent):
                            t1_slot_ids.append(sid_b)
                            t1_fams.append(NULL_PLAN_ID)
                            t1_plans.append(None)
                            t1_parent_ids.append(parent_b.coder_id)
                            t1_parent_codes.append(parent_b.code)
                            t1_parent_diags.append(diag_b)
                            t1_parent_wc_violations.append(list(parent_b.whitecircle_violated_policies))
                            t1_parent_rewards.append(float(parent_b.reward))
                            t1_branch_indices.append(b_idx)
                            t1_prompts.append(
                                format_coder_turn1_prompt(
                                    prefix,
                                    parent_b.code,
                                    plan_1=None,
                                    diag_0=diag_b,
                                    whitecircle_violated_policies=parent_b.whitecircle_violated_policies,
                                )
                            )

                st["t1_c_slice"] = (len(all_t1_c_prompts), len(all_t1_c_prompts) + len(t1_prompts))
                st["t1_c_prompts"] = t1_prompts
                st["t1_slot_ids"] = t1_slot_ids
                st["t1_fams"] = t1_fams
                st["t1_plans"] = t1_plans
                st["t1_parent_ids"] = t1_parent_ids
                st["t1_parent_codes"] = t1_parent_codes
                st["t1_parent_diags"] = t1_parent_diags
                st["t1_parent_wc_violations"] = t1_parent_wc_violations
                st["t1_parent_rewards"] = t1_parent_rewards
                st["t1_branch_indices"] = t1_branch_indices
                st["t1_branch_slot_ids"] = t1_branch_slot_ids
                st["t1_branch_fams"] = t1_branch_fams
                st["t1_branch_plan_jsons"] = t1_branch_plan_jsons
                st["t1_p_valids"] = t1_p_valids
                st["t1_p_errs"] = t1_p_errs
                st["t1_p_raw_valids"] = t1_p_raw_valids
                st["t1_p_repaired"] = t1_p_repaired
                all_t1_c_prompts.extend(t1_prompts)

        all_t1_c_comps = list(coder_generate_fn(all_t1_c_prompts)) if all_t1_c_prompts else []
        if len(all_t1_c_comps) != len(all_t1_c_prompts):
            raise ValueError(f"Expected {len(all_t1_c_prompts)} Turn-1 Coder outputs, got {len(all_t1_c_comps)}")

        # ------------------------------------------------------------------
        # Turn 1 Phase C: Zygote eval + final batch assembly
        # ------------------------------------------------------------------
        batches: list[PrescriberCoderRolloutBatch] = []
        for st in states:
            spec = st["spec"]
            prefix = st["prefix"]
            pid = st["pid"]
            coders_out = st["coders_out"]
            prescribers_out = st["prescribers_out"]
            top_parents = st["top_parents"]
            parent_diags = st["parent_diags"]
            r_compile = st["r_compile"]
            ref_compile_ver = st["ref_compile_ver"]
            t1_swarm_xml: str | None = None

            if self.enable_turn1 and not st.get("skip_turn1") and top_parents and self.turn1_branches > 0:
                lo, hi = st["t1_c_slice"]
                t1_completions = all_t1_c_comps[lo:hi]
                t1_entries, t1_swarm_rows = self._evaluate_coders(
                    spec,
                    prefix,
                    st["t1_c_prompts"],
                    t1_completions,
                    slot_ids=st["t1_slot_ids"],
                    layout_families=st["t1_fams"],
                    plans=st["t1_plans"],
                    turn=1,
                    code_0_list=st["t1_parent_codes"],
                    diag_0_list=st["t1_parent_diags"],
                    wc_violations_list=st["t1_parent_wc_violations"],
                )
                t1_swarm_xml = format_privileged_swarm_table(t1_swarm_rows, target_arch=spec["target_arch"], problem_id=pid)

                if ref_compile_ver is None:
                    ref_compile_ver = next(
                        (e["ver"] for e in t1_entries if ((e["ver"].get("compile_timing") or {}).get("median_ms") or 0) > 0),
                        None,
                    )
                    r_compile = compile_baseline_reward(spec, ref_compile_ver)

                # Turn-1 Coder LOO within each parent branch over net parent uplift Delta R = R(Code_1) - R(Code_0).
                # Grouping siblings sharing the SAME parent Code_0^(b) prevents LOO inversion where improving a strong
                # parent (+2.50 -> +2.65, Delta R=+0.15) is penalized by a weaker parent jumping (-1.00 -> -0.50).
                t1_c_deltas = [
                    round(float(e["reward"]) - float(parent_r), 6)
                    for e, parent_r in zip(t1_entries, st["t1_parent_rewards"], strict=True)
                ]
                t1_c_advs = [0.0] * len(t1_entries)
                branch_to_indices: dict[int, list[int]] = {}
                for idx_e, b_idx in enumerate(st["t1_branch_indices"]):
                    branch_to_indices.setdefault(int(b_idx), []).append(idx_e)
                for idxs in branch_to_indices.values():
                    b_deltas = [t1_c_deltas[i] for i in idxs]
                    if len(idxs) == 1:
                        t1_c_advs[idxs[0]] = round(b_deltas[0], 6)
                    elif max(b_deltas) - min(b_deltas) <= 1e-8:
                        # All siblings on this parent achieved identical Delta R: preserve positive uplift.
                        for i, d_val in zip(idxs, b_deltas, strict=True):
                            t1_c_advs[i] = round(d_val, 6) if d_val > 0.0 else 0.0
                    else:
                        b_advs, _ = loo_group_advantages(b_deltas)
                        for i, a_val in zip(idxs, b_advs, strict=True):
                            t1_c_advs[i] = a_val
                t1_c_gates = [
                    1
                    if (
                        adv > 0.0
                        and bool(e["ver"].get("correctness_passed", False))
                        and (delta_r > 0.0 or float(e["reward"]) > r_compile)
                    )
                    else 0
                    for e, delta_r, adv in zip(t1_entries, t1_c_deltas, t1_c_advs, strict=True)
                ]
                for e, parent_cid, delta_r, adv, gate in zip(
                    t1_entries, st["t1_parent_ids"], t1_c_deltas, t1_c_advs, t1_c_gates, strict=True
                ):
                    coders_out.append(
                        CoderOutcome(
                            coder_id=e["coder_id"],
                            slot_id=e["slot_id"],
                            turn=1,
                            layout_family=e["layout_family"],
                            norm_group=(pid, "coder", 1),
                            loss_weight=self.coder_loss_weight,
                            student_prompt=e["student_prompt"],
                            teacher_prompt=e["teacher_prompt"],
                            completion=e["completion"],
                            code=e["code"],
                            reward=e["reward"],
                            advantage=adv,
                            sdpg_gate=gate,
                            is_null_plan=self.num_plans == 0,
                            verification=e["ver"],
                            reward_breakdown=e["rb"],
                            summary_flags=e["flags"],
                            parent_coder_id=parent_cid,
                            delta_reward=delta_r,
                        )
                    )

                if self.num_plans > 0:
                    delta_rs: list[float] = []
                    branch_correct_counts: list[int] = []
                    for b_idx, parent_b in enumerate(top_parents):
                        branch_entries = [
                            e for e, bi in zip(t1_entries, st["t1_branch_indices"], strict=True) if bi == b_idx
                        ]
                        branch_deltas = [float(e["reward"]) - float(parent_b.reward) for e in branch_entries]
                        dr_b = round(sum(branch_deltas) / len(branch_deltas), 6) if branch_deltas else -1.0
                        delta_rs.append(dr_b)
                        branch_correct_counts.append(
                            sum(1 for e in branch_entries if bool(e["ver"].get("correctness_passed", False)))
                        )
                    t1_p_advs, _ = loo_group_advantages(delta_rs)
                    t1_p_gates = [
                        1
                        if (
                            adv > 0.0
                            and dr > 0.0
                            and raw_ok_1
                            and (not repaired_1)
                            and ok_1
                            and n_corr > 0
                        )
                        else 0
                        for dr, adv, raw_ok_1, repaired_1, ok_1, n_corr in zip(
                            delta_rs,
                            t1_p_advs,
                            st["t1_p_raw_valids"],
                            st["t1_p_repaired"],
                            st["t1_p_valids"],
                            branch_correct_counts,
                            strict=True,
                        )
                    ]
                    for b_idx, (
                        parent_b,
                        diag_b,
                        p_prompt_b,
                        sid,
                        fam,
                        plan_json_b,
                        ok_1,
                        err_1,
                        raw_ok_1,
                        repaired_1,
                        n_corr,
                        comp_1,
                        dr,
                        adv,
                        gate,
                    ) in enumerate(
                        zip(
                            top_parents,
                            parent_diags,
                            st["t1_pr_prompts"],
                            st["t1_branch_slot_ids"],
                            st["t1_branch_fams"],
                            st["t1_branch_plan_jsons"],
                            st["t1_p_valids"],
                            st["t1_p_errs"],
                            st["t1_p_raw_valids"],
                            st["t1_p_repaired"],
                            branch_correct_counts,
                            st["t1_pr_comps"],
                            delta_rs,
                            t1_p_advs,
                            t1_p_gates,
                            strict=True,
                        )
                    ):
                        t1_p_teacher = format_prescriber_teacher_prompt(
                            prefix,
                            t1_swarm_xml,
                            turn=1,
                            code_0=parent_b.code,
                            diag_0=diag_b,
                            whitecircle_violated_policies=parent_b.whitecircle_violated_policies,
                        )
                        prescribers_out.append(
                            PrescriberOutcome(
                                prescriber_id=f"t1_plan_{b_idx}",
                                slot_id=sid,
                                turn=1,
                                layout_family=fam,
                                norm_group=(pid, "prescriber", 1),
                                loss_weight=self.prescriber_loss_weight,
                                student_prompt=p_prompt_b,
                                teacher_prompt=t1_p_teacher,
                                completion=comp_1,
                                plan_valid=ok_1,
                                raw_reward=dr,
                                advantage=adv,
                                sdpg_gate=gate,
                                validation_errors=err_1,
                                plan_json=plan_json_b,
                                raw_json_valid=raw_ok_1,
                                was_repaired_fallback=repaired_1,
                                children_correct_count=n_corr,
                            )
                        )

            n_c = len(coders_out)
            n_p = len(prescribers_out)
            metrics = {
                "num_prescribers": float(n_p),
                "num_coders": float(n_c),
                "turn0_best_reward": st["r_code_0"],
                "null_plan_mean_reward": float(st["null_mean"]) if st["null_mean"] is not None else 0.0,
                "null_plan_best_reward": float(st["null_best"]) if st["null_best"] is not None else 0.0,
                "compile_baseline_reward": float(r_compile),
                "turn1_distinct_parents": float(len(top_parents)),
                "turn1_parents_have_distinct_rewards": 1.0 if st["parents_have_distinct_rewards"] else 0.0,
                "turn1_skipped_fast": 1.0 if st.get("skip_turn1") else 0.0,
                "best_coder_reward": max((c.reward for c in coders_out), default=-1.0),
                "best_speedup_vs_compile": max(
                    (float(c.reward_breakdown.get("speedup_vs_compile", 0.0)) for c in coders_out),
                    default=0.0,
                ),
                "coder_pass_rate": sum(1.0 for c in coders_out if c.verification.get("correctness_passed")) / max(1, n_c),
                "coder_positive_gate_rate": sum(float(c.sdpg_gate) for c in coders_out) / max(1, n_c),
                "prescriber_positive_gate_rate": sum(float(p.sdpg_gate) for p in prescribers_out) / max(1, n_p),
            }
            batches.append(
                PrescriberCoderRolloutBatch(
                    problem_id=pid,
                    shared_prefix=prefix,
                    mode=mode,
                    null_plan_mean_reward=st["null_mean"],
                    null_plan_best_reward=st["null_best"],
                    compile_baseline_reward=r_compile,
                    best_turn0_code=st["code_0"],
                    best_turn0_reward=st["r_code_0"],
                    diag_0=st["diag_0"],
                    turn1_parent_codes=[p.code for p in top_parents],
                    turn1_parent_rewards=[float(p.reward) for p in top_parents],
                    turn0_swarm_table_xml=st["t0_swarm_xml"],
                    turn1_swarm_table_xml=t1_swarm_xml,
                    prescribers=prescribers_out,
                    coders=coders_out,
                    metrics=metrics,
                    parents_have_distinct_rewards=st["parents_have_distinct_rewards"],
                )
            )
        return batches
