#!/usr/bin/env python
"""Multi-turn Agentic Evaluation Runner and Base-vs-Champion Comparator CLI.

Evaluates Inkling-2 models (base or fine-tuned adapters) across two multi-turn agentic tracks:
- Track A (SWE): workspace file inspection, editing, bash/code testing, and hidden-test grading.
- Track B (KernelForge): multi-turn Triton kernel synthesis, AST checking, profiling, and submission.

All episodes run through Halo's ``play_episode`` loop with strict ``eval_holdout`` contamination tagging,
crash-safe line-by-line JSONL trajectory capture, rich multi-turn agentic telemetry, and offline
Base-vs-Champion comparison with exact two-sided McNemar p-values.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import contextlib
import importlib
import inspect
import json
import logging
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.environments.episodes.episode_keys import (  # noqa: E402
    COMPLETED_KEY,
    EPISODE_ERROR_KEY,
    EPISODE_INVALID_REASON_KEY,
)
from halo.environments.episodes.messages import Message, Trajectory  # noqa: E402
from halo.environments.episodes.reasoning_effort import EpisodeEffort, bind_episode_effort  # noqa: E402
from halo.environments.episodes.turn_recovery import (  # noqa: E402
    EMPTY_TURNS_KEY,
    LENGTH_CUTOFF_IN_CALL_TURNS_KEY,
    LENGTH_CUTOFF_TURNS_KEY,
)
from halo.environments.rollout_config import RolloutConfig  # noqa: E402
from halo.environments.rollouts.engine_wire import (  # noqa: E402
    generation_control_fields,
    turn_from_chat_completion,
)
from halo.environments.rollouts.episode_loop import TurnGeneration, describe_exception, play_episode  # noqa: E402
from halo.environments.sandbox.local import LocalSubprocessSandbox  # noqa: E402
from halo.environments.tasks.kernelforge.environment import KernelForgeEnvironment  # noqa: E402
from halo.environments.tasks.kernelforge.trajectory_dataset import EVAL_HOLDOUT_SPLITS  # noqa: E402
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY  # noqa: E402
from halo.inference.openai_client import build_openai_client, chat_completion  # noqa: E402
from halo.inference.response import FINISH_REASON_LENGTH  # noqa: E402

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "halo.agentic_eval.v1"
DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DEFAULT_MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
DEFAULT_FAST_DECODE = "triton_gather_mm"

AGENTIC_EVAL_SPLIT = "eval_holdout"
EVAL_SUITE_SWE = "agentic_swe"
EVAL_SUITE_KERNELFORGE = "agentic_kernelforge"

_SWE_READ_TOOLS = frozenset({"read_file", "list_files"})
_SWE_WRITE_TOOLS = frozenset({"write_file"})
_SWE_VERIFY_TOOLS = frozenset({"run_bash_command", "run_code"})
_KF_VERIFY_TOOLS = frozenset({"profile_kernel", "check_kernel_ast"})

_RAW_MALFORMED_CALL_RE = re.compile(
    r"(<\|call\|>|<tool_call\b|<\|tool_call\|>|\"tool_calls\"\s*:)",
    re.IGNORECASE,
)
_SWE_FAILURE_RE = re.compile(
    r"(^Error:|Traceback \(most recent call last\):|\bAssertionError\b|\bFAILED\b|"
    r"process exited with code [1-9]\d*|execution exceeded|compilation failed)",
    re.MULTILINE,
)
_KF_SPEEDUP_RE = re.compile(r"speedup_vs_compile=([0-9]+(?:\.[0-9]+)?)x")


# ---------------------------------------------------------------------------
# Dynamic loaders for sibling modules (allows offline/compare runs cleanly)
# ---------------------------------------------------------------------------


def _load_eval_suite_module() -> Any:
    return importlib.import_module("scripts.environments.evaluation.agentic_eval_suite")


def _load_inprocess_backend_cls() -> Any:
    mod = importlib.import_module("scripts.environments.inference.serve_inkling2_openai")
    return mod.InProcessInkling2ToolBackend


# ---------------------------------------------------------------------------
# Pure stdlib math & statistics helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def exact_mcnemar_p_value(base_only_pass: int, champion_only_pass: int) -> float:
    """Compute exact two-sided McNemar p-value from discordant counts using pure stdlib ``math.comb``."""
    b = int(base_only_pass)
    c = int(champion_only_pass)
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if b == c:
        return 1.0
    tail_sum = sum(math.comb(n, i) for i in range(k + 1))
    # Exact 2 * tail_sum / 2**n without float overflow even for large n.
    p_val = (2 * tail_sum) / (1 << n)
    return float(min(1.0, max(0.0, p_val)))


def geomean(values: Sequence[float]) -> float | None:
    """Geometric mean of strictly positive finite floats, or ``None`` when empty."""
    positives = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v) and float(v) > 0.0]
    if not positives:
        return None
    return float(math.exp(sum(math.log(v) for v in positives) / len(positives)))


def _safe_rate(num: int | float, denom: int | float) -> float:
    return float(num) / float(denom) if denom > 0 else 0.0


def _derive_trajectories_path(out_json: str | None, trajectories_jsonl: str | None) -> Path | None:
    if trajectories_jsonl:
        return Path(trajectories_jsonl)
    if out_json:
        p = Path(out_json)
        return p.with_name(f"{p.stem}_trajectories.jsonl")
    return None


def _init_jsonl_file(path: Path | None) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.flush()
        os.fsync(fh.fileno())


def _append_jsonl_record(path: Path | None, record: Mapping[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, default=str) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


# ---------------------------------------------------------------------------
# Tracking KernelForge environment subclass (preserves per-call eval history)
# ---------------------------------------------------------------------------


def _extract_ver_speedup(ver: Mapping[str, Any]) -> float:
    rb = ver.get("reward_breakdown")
    if isinstance(rb, Mapping) and rb.get("speedup_vs_compile") is not None:
        try:
            spd = float(rb["speedup_vs_compile"])
            if math.isfinite(spd) and spd > 0.0:
                return spd
        except (TypeError, ValueError):
            pass
    cand_ms = (ver.get("candidate_timing") or {}).get("median_ms")
    comp_ms = (ver.get("compile_timing") or {}).get("median_ms")
    if cand_ms and comp_ms:
        try:
            c_val = float(cand_ms)
            b_val = float(comp_ms)
            if c_val > 0.0 and b_val > 0.0 and math.isfinite(b_val / c_val):
                return b_val / c_val
        except (TypeError, ValueError):
            pass
    return 0.0


def _extract_ver_spills(ver: Mapping[str, Any]) -> int:
    kms = ver.get("kernels_metadata") or []
    return sum(int(km.get("n_spills", 0) or 0) for km in kms if isinstance(km, Mapping))


def _is_ver_passed(ver: Mapping[str, Any]) -> bool:
    return (
        bool(ver.get("ast_passed", False))
        and bool(ver.get("correctness_passed", False))
        and not bool(ver.get("crashed", False))
        and not bool(ver.get("timed_out", False))
    )


class _TrackingKernelForgeEnvironment(KernelForgeEnvironment):
    """Thin subclass that logs every evaluation into non-underscore ``trajectory.info['eval_history']``."""

    def _evaluate_candidate(self, trajectory: Trajectory, code: str) -> dict[str, Any]:
        res = super()._evaluate_candidate(trajectory, code)
        passed = _is_ver_passed(res)
        entry = {
            "ast_passed": bool(res.get("ast_passed", False)),
            "correctness_passed": bool(res.get("correctness_passed", False)),
            "crashed": bool(res.get("crashed", False)),
            "timed_out": bool(res.get("timed_out", False)),
            "passed": passed,
            "speedup_vs_compile": _extract_ver_speedup(res) if passed else 0.0,
            "n_spills": _extract_ver_spills(res),
        }
        trajectory.info.setdefault("eval_history", []).append(entry)
        return res


# ---------------------------------------------------------------------------
# Multi-turn process telemetry extraction
# ---------------------------------------------------------------------------


def _parse_tool_call_info(tc: Any) -> tuple[str, str, bool]:
    """Return ``(call_id, tool_name, is_syntax_valid)`` for a raw OpenAI-format tool call dict."""
    if not isinstance(tc, Mapping):
        return "", "<malformed>", False
    call_id = str(tc.get("id") or "")
    fn = tc.get("function")
    if not isinstance(fn, Mapping):
        return call_id, "<malformed>", False
    raw_name = fn.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    if not name:
        return call_id, "<malformed>", False

    args = fn.get("arguments")
    if args is None or isinstance(args, Mapping):
        return call_id, name, True
    if not isinstance(args, str):
        return call_id, name, False
    stripped = args.strip()
    if not stripped:
        return call_id, name, True
    try:
        parsed = json.loads(stripped)
        return call_id, name, isinstance(parsed, dict)
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(stripped)
        return call_id, name, isinstance(parsed, dict)
    except Exception:
        return call_id, name, False


def _is_swe_verification_failure(content: str) -> bool:
    if not content:
        return False
    return _SWE_FAILURE_RE.search(content) is not None


def _classify_kf_tool_result(tool_name: str, content: str) -> tuple[bool | None, float]:
    """Parse a KernelForge tool output and return ``(passed_or_none, speedup_vs_compile)``."""
    text = (content or "").strip()
    if not text:
        return None, 0.0

    if tool_name == "check_kernel_ast":
        try:
            payload = json.loads(text)
            if isinstance(payload, Mapping) and "passed" in payload:
                return bool(payload["passed"]), 0.0
        except Exception:
            pass
        if "FAILED" in text or "Error:" in text:
            return False, 0.0
        return None, 0.0

    if tool_name == "submit_kernel":
        try:
            payload = json.loads(text)
            if isinstance(payload, Mapping):
                ok = bool(payload.get("ast_passed", False)) and bool(payload.get("correctness_passed", False))
                spd = float(payload.get("speedup_vs_compile") or 0.0) if ok else 0.0
                return ok, spd
        except Exception:
            pass

    if tool_name in {"profile_kernel", "submit_kernel"}:
        # Check JSON payload fallback first.
        if text.startswith("{"):
            try:
                payload = json.loads(text)
                if isinstance(payload, Mapping) and (
                    "correctness_passed" in payload or "ast_passed" in payload
                ):
                    ok = _is_ver_passed(payload)
                    return ok, _extract_ver_speedup(payload) if ok else 0.0
            except Exception:
                pass
        if (
            "ast_gate: FAILED" in text
            or "runtime_status: CRASHED" in text
            or "parity_fail" in text
            or text.startswith("Error:")
        ):
            return False, 0.0
        if "parity: PASS" in text:
            m = _KF_SPEEDUP_RE.search(text)
            spd = float(m.group(1)) if m else 0.0
            return True, spd
    return None, 0.0


def _group_assistant_turns(messages: Sequence[Message]) -> list[tuple[Message, list[Message]]]:
    """Pair each assistant message with its immediately following tool-result messages."""
    grouped: list[tuple[Message, list[Message]]] = []
    idx = 0
    n = len(messages)
    while idx < n:
        msg = messages[idx]
        if msg.role == "assistant":
            tool_msgs: list[Message] = []
            j = idx + 1
            while j < n and messages[j].role == "tool":
                tool_msgs.append(messages[j])
                j += 1
            grouped.append((msg, tool_msgs))
            idx = j
        else:
            idx += 1
    return grouped


def extract_episode_telemetry(
    trajectory: Trajectory,
    turns_meta: Sequence[Mapping[str, Any]] | None = None,
    *,
    track: str,
    passed: bool,
    workspace_fixed_on_cutoff: bool = False,
) -> dict[str, Any]:
    """Extract full multi-turn process telemetry and compact per-turn records from a played ``Trajectory``."""
    grouped = _group_assistant_turns(trajectory.messages)
    meta_list = list(turns_meta or ())
    info = trajectory.info or {}

    turns_out: list[dict[str, Any]] = []
    tool_calls_by_name: Counter[str] = Counter()
    valid_tool_calls = 0
    malformed_tool_calls = 0
    explicit_tool_errors = 0

    # Track A (SWE) process flags.
    saw_read_or_list = False
    saw_first_write = False
    read_before_write = False
    saw_write = False
    ran_swe_verify_after_write = False
    saw_swe_failure_before_end = False

    # Track B (KernelForge) process flags.
    ran_kf_verify = False
    kf_first_fail_turn: int | None = None
    kf_repaired = False
    best_profiled_passed = False
    best_profiled_speedup = 0.0

    for turn_idx, (amsg, tmsgs) in enumerate(grouped):
        tmeta = meta_list[turn_idx] if turn_idx < len(meta_list) else {}
        tool_calls = list(amsg.tool_calls or [])
        cut_tool_calls = list(amsg.cut_tool_calls or [])
        refused_ids = set(amsg.refused_call_ids or ())

        # Map tool results by tool_call_id and preserve chronological list.
        results_by_id: dict[str, Message] = {}
        serialized_results: list[dict[str, Any]] = []
        for tm in tmsgs:
            if tm.tool_call_id:
                results_by_id[tm.tool_call_id] = tm
            serialized_results.append(
                {
                    "tool_call_id": tm.tool_call_id or "",
                    "name": tm.name or "",
                    "content": tm.content or "",
                }
            )

        # Process length-cut tool calls (never executed, count as malformed).
        for cut_tc in cut_tool_calls:
            _, cut_name, _ = _parse_tool_call_info(cut_tc)
            malformed_tool_calls += 1
            tool_calls_by_name[cut_name or "<cut>"] += 1

        # Process executed / attempted tool calls.
        for call_idx, tc in enumerate(tool_calls):
            call_id, name, syntax_ok = _parse_tool_call_info(tc)
            tool_calls_by_name[name] += 1
            tmsg = results_by_id.get(call_id)
            if tmsg is None and call_idx < len(tmsgs):
                tmsg = tmsgs[call_idx]
            result_text = (tmsg.content or "") if tmsg is not None else ""

            is_unknown_or_refused = (
                (call_id in refused_ids)
                or result_text.startswith("Error: Unknown tool")
                or (not syntax_ok)
            )
            if is_unknown_or_refused:
                malformed_tool_calls += 1
                explicit_tool_errors += 1
                continue

            valid_tool_calls += 1

            # Non-bash/code tool errors (e.g. file not found, handler exception).
            if name not in _SWE_VERIFY_TOOLS and result_text.startswith("Error:"):
                explicit_tool_errors += 1

            if track == "swe":
                if name in _SWE_READ_TOOLS:
                    saw_read_or_list = True
                elif name in _SWE_WRITE_TOOLS:
                    if not saw_first_write:
                        saw_first_write = True
                        read_before_write = saw_read_or_list
                    saw_write = True
                elif name in _SWE_VERIFY_TOOLS:
                    if saw_write:
                        ran_swe_verify_after_write = True
                    if _is_swe_verification_failure(result_text):
                        saw_swe_failure_before_end = True
            elif track == "kernelforge":
                if name in _KF_VERIFY_TOOLS:
                    ran_kf_verify = True
                res_passed, res_spd = _classify_kf_tool_result(name, result_text)
                if res_passed is False:
                    if kf_first_fail_turn is None:
                        kf_first_fail_turn = turn_idx
                elif res_passed is True and name in {"profile_kernel", "submit_kernel"}:
                    best_profiled_passed = True
                    best_profiled_speedup = max(best_profiled_speedup, res_spd)
                    if kf_first_fail_turn is not None and turn_idx > kf_first_fail_turn:
                        kf_repaired = True

        # Detect unparsed raw tool-call markup emitted in plain text when no structured call was parsed.
        if not tool_calls and not cut_tool_calls and _RAW_MALFORMED_CALL_RE.search(amsg.content or ""):
            malformed_tool_calls += 1
            tool_calls_by_name["<malformed>"] += 1

        finish_reason = tmeta.get("finish_reason")
        if finish_reason is None:
            finish_reason = FINISH_REASON_LENGTH if amsg.truncated else ("tool_calls" if tool_calls else "stop")

        turns_out.append(
            {
                "turn_idx": turn_idx,
                "reasoning_content": str(tmeta.get("reasoning_content") or amsg.thinking or ""),
                "content": str(amsg.content or ""),
                "tool_calls": tool_calls,
                "tool_results": serialized_results,
                "finish_reason": finish_reason,
                "prompt_tokens": int(tmeta.get("prompt_tokens") or 0),
                "completion_tokens": int(tmeta.get("completion_tokens") or 0),
                "elapsed_s": round(float(tmeta.get("elapsed_s") or 0.0), 4),
                "truncated": bool(amsg.truncated),
                "cut_tool_calls": cut_tool_calls,
                "calls_rejected": bool(amsg.calls_rejected),
                "empty": bool(amsg.empty),
            }
        )

    # Reconcile tool_error_count with Halo's own ToolCallAccountingMixin counters when present.
    halo_total = int(info.get(TOTAL_TOOL_CALLS_KEY, 0) or 0)
    halo_success = int(info.get("successful_tool_calls", 0) or 0)
    halo_errors = max(0, halo_total - halo_success) if "successful_tool_calls" in info else 0
    tool_error_count = max(halo_errors, explicit_tool_errors)
    total_tool_calls = valid_tool_calls + malformed_tool_calls

    # KernelForge authoritative eval_history + submitted verification metrics.
    kf_fields: dict[str, Any] = {}
    if track == "kernelforge":
        sub_ver = info.get("submitted_verification") or {}
        rb = info.get("reward_breakdown") or {}
        submitted_passed = _is_ver_passed(sub_ver)
        submitted_speedup = 0.0
        if submitted_passed:
            if isinstance(rb, Mapping) and rb.get("speedup_vs_compile") is not None:
                submitted_speedup = float(rb.get("speedup_vs_compile") or 0.0)
            if submitted_speedup <= 0.0:
                submitted_speedup = _extract_ver_speedup(sub_ver)
        submitted_spills = _extract_ver_spills(sub_ver)
        submitted_fast_1_0 = bool(submitted_passed and submitted_speedup >= 1.0)
        submitted_fast_1_2 = bool(submitted_passed and submitted_speedup >= 1.2)
        submitted_zero_spill = bool(submitted_passed and submitted_spills == 0)

        # Merge eval_history + last_verification + submitted_verification for exact best_profiled_*.
        eval_history = info.get("eval_history") or []
        for ev in eval_history:
            if isinstance(ev, Mapping) and ev.get("passed"):
                best_profiled_passed = True
                best_profiled_speedup = max(best_profiled_speedup, float(ev.get("speedup_vs_compile") or 0.0))
        last_ver = info.get("last_verification") or {}
        if isinstance(last_ver, Mapping) and _is_ver_passed(last_ver):
            best_profiled_passed = True
            best_profiled_speedup = max(best_profiled_speedup, _extract_ver_speedup(last_ver))
        if submitted_passed:
            best_profiled_passed = True
            best_profiled_speedup = max(best_profiled_speedup, submitted_speedup)
            if kf_first_fail_turn is not None and len(grouped) - 1 > kf_first_fail_turn:
                kf_repaired = True

        kf_fields = {
            "submitted_passed": submitted_passed,
            "submitted_speedup_vs_compile": round(float(submitted_speedup), 4),
            "submitted_fast_at_1_0": submitted_fast_1_0,
            "submitted_fast_at_1_2": submitted_fast_1_2,
            "submitted_zero_spill": submitted_zero_spill,
            "best_profiled_passed": best_profiled_passed,
            "best_profiled_speedup_vs_compile": round(float(best_profiled_speedup), 4),
        }

    ran_verification_tool = ran_swe_verify_after_write if track == "swe" else ran_kf_verify
    self_repaired = bool(saw_swe_failure_before_end and passed) if track == "swe" else bool(kf_repaired)

    # Also honor explicit length-cutoff turn counts from Halo TurnRecoveryMixin or turn flags.
    length_cutoff_turns = max(
        int(info.get(LENGTH_CUTOFF_TURNS_KEY, 0) or 0) + int(info.get(LENGTH_CUTOFF_IN_CALL_TURNS_KEY, 0) or 0),
        sum(1 for t in turns_out if t["truncated"]),
    )
    empty_turns = max(
        int(info.get(EMPTY_TURNS_KEY, 0) or 0),
        sum(1 for t in turns_out if t["empty"]),
    )

    return {
        "num_turns": len(turns_out),
        "total_tool_calls": total_tool_calls,
        "tool_calls_by_name": dict(sorted(tool_calls_by_name.items())),
        "valid_tool_calls": valid_tool_calls,
        "malformed_tool_calls": malformed_tool_calls,
        "tool_error_count": tool_error_count,
        "length_cutoff_turns": length_cutoff_turns,
        "empty_turns": empty_turns,
        "read_before_write": bool(read_before_write) if track == "swe" else False,
        "ran_verification_tool": bool(ran_verification_tool),
        "self_repaired": bool(self_repaired),
        "workspace_fixed_on_cutoff": bool(workspace_fixed_on_cutoff) if track == "swe" else False,
        **kf_fields,
        "turns": turns_out,
    }


# ---------------------------------------------------------------------------
# Request-turn backends (inprocess, openai, dry-run)
# ---------------------------------------------------------------------------


def _wrap_request_turn_recorder(
    inner: Callable[[list[dict[str, Any]], RolloutConfig, EpisodeEffort], Awaitable[TurnGeneration]],
    turns_meta: list[dict[str, Any]],
    prompt_tokens_sideband: list[int] | None = None,
) -> Callable[[list[dict[str, Any]], RolloutConfig, EpisodeEffort], Awaitable[TurnGeneration]]:
    async def _recorded(
        messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort
    ) -> TurnGeneration:
        before_sideband = len(prompt_tokens_sideband) if prompt_tokens_sideband is not None else 0
        t0 = time.perf_counter()
        gen = await inner(messages, config, effort)
        elapsed_s = time.perf_counter() - t0
        if prompt_tokens_sideband is not None and len(prompt_tokens_sideband) > before_sideband:
            prompt_tokens = int(prompt_tokens_sideband[-1])
        else:
            prompt_tokens = len(gen.prompt_token_ids) if gen.prompt_token_ids else 0
        turns_meta.append(
            {
                "reasoning_content": gen.reasoning or "",
                "finish_reason": gen.finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": int(gen.tokens or 0),
                "elapsed_s": elapsed_s,
            }
        )
        return gen

    return _recorded


def _make_inprocess_request_turn(
    backend: Any,
    env: Any,
) -> Callable[[list[dict[str, Any]], RolloutConfig, EpisodeEffort], Awaitable[TurnGeneration]]:
    tools = env.get_tools_schema() or None
    sig = inspect.signature(backend.request_turn)
    accepts_tools = "tools" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    async def _request(
        messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort
    ) -> TurnGeneration:
        if accepts_tools:
            return await backend.request_turn(messages, config, effort, tools=tools)
        if hasattr(backend, "set_tools"):
            backend.set_tools(tools)
        return await backend.request_turn(messages, config, effort)

    return _request


def _make_openai_request_turn(
    client: Any,
    env: Any,
    prompt_tokens_sideband: list[int] | None = None,
) -> Callable[[list[dict[str, Any]], RolloutConfig, EpisodeEffort], Awaitable[TurnGeneration]]:
    async def _request(
        messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort
    ) -> TurnGeneration:
        tools = env.get_tools_schema() or None
        req: dict[str, Any] = {
            "model": config.model_name or DEFAULT_MODEL_ID,
            "messages": messages,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "timeout": config.request_timeout,
            "extra_body": generation_control_fields(config, effort.level),
        }
        if tools is not None:
            req["tools"] = tools
        completion = await chat_completion(client, **req)
        dumped = completion.model_dump()
        if prompt_tokens_sideband is not None:
            usage = dumped.get("usage") or {}
            prompt_tokens_sideband.append(int(usage.get("prompt_tokens") or 0))
        gen = turn_from_chat_completion(dumped, config)
        return gen

    return _request


# ---------------------------------------------------------------------------
# Deterministic CPU dry-run mock agents & KernelForge stub verifier
# ---------------------------------------------------------------------------


def _extract_swe_task_attr(task: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(task, Mapping) and name in task:
            return task[name]
        if hasattr(task, name):
            return getattr(task, name)
    return default


def _make_swe_dry_run_request_turn(
    task: Any,
) -> Callable[[list[dict[str, Any]], RolloutConfig, EpisodeEffort], Awaitable[TurnGeneration]]:
    """Deterministic 5-turn SWE agent: list+read -> run failing test -> write gold patch -> verify -> summarize."""
    starter_files: dict[str, str] = dict(
        _extract_swe_task_attr(task, "initial_files", "starter_files", "files", default={}) or {}
    )
    gold_files: dict[str, str] = dict(
        _extract_swe_task_attr(
            task, "gold_patch_files", "gold_files", "solution_files", "gold_patch", "reference_files", default={}
        )
        or {}
    )
    verify_cmd = str(
        _extract_swe_task_attr(
            task,
            "visible_test_command",
            "test_command",
            "starter_test_command",
            "check_command",
            default="",
        )
        or ""
    )
    if not verify_cmd:
        if any(p.startswith("tests/") for p in starter_files):
            verify_cmd = f"{sys.executable} -m unittest discover -s tests -v"
        elif any("test_" in p for p in starter_files):
            verify_cmd = f"{sys.executable} -m unittest discover -v"
        else:
            verify_cmd = f"{sys.executable} -m unittest discover -q"

    primary_file = next(iter(gold_files.keys()), next(iter(starter_files.keys()), ""))
    turn_counter = {"n": 0}

    async def _request(
        messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort
    ) -> TurnGeneration:
        t = turn_counter["n"]
        turn_counter["n"] += 1

        if t == 0:
            calls = [
                {
                    "id": "dry_swe_0_list",
                    "type": "function",
                    "function": {"name": "list_files", "arguments": json.dumps({"directory": ""})},
                }
            ]
            if primary_file:
                calls.append(
                    {
                        "id": "dry_swe_0_read",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": primary_file})},
                    }
                )
            return TurnGeneration(
                text="",
                tool_calls=calls,
                reasoning="Inspect workspace files before editing.",
                tokens=32,
                finish_reason="tool_calls",
            )

        if t == 1:
            return TurnGeneration(
                text="",
                tool_calls=[
                    {
                        "id": "dry_swe_1_failcheck",
                        "type": "function",
                        "function": {
                            "name": "run_bash_command",
                            "arguments": json.dumps({"command": verify_cmd}),
                        },
                    }
                ],
                reasoning="Run starter verification to reproduce the bug before applying a fix.",
                tokens=28,
                finish_reason="tool_calls",
            )

        if t == 2 and gold_files:
            write_calls = [
                {
                    "id": f"dry_swe_2_write_{idx}",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": json.dumps({"path": rel_path, "content": content}),
                    },
                }
                for idx, (rel_path, content) in enumerate(gold_files.items())
            ]
            return TurnGeneration(
                text="",
                tool_calls=write_calls,
                reasoning="Apply targeted fix to the affected workspace file(s).",
                tokens=64,
                finish_reason="tool_calls",
            )

        if t == 3:
            return TurnGeneration(
                text="",
                tool_calls=[
                    {
                        "id": "dry_swe_3_verify",
                        "type": "function",
                        "function": {
                            "name": "run_bash_command",
                            "arguments": json.dumps({"command": verify_cmd}),
                        },
                    }
                ],
                reasoning="Re-run tests to confirm the fix passes cleanly.",
                tokens=24,
                finish_reason="tool_calls",
            )

        return TurnGeneration(
            text="Implemented the fix and verified that all tests pass.",
            tool_calls=[],
            reasoning="Verification succeeded; ready to provide final summary.",
            tokens=16,
            finish_reason="stop",
        )

    return _request


_DRY_RUN_KF_BAD_AST_CODE = """\
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x, y):
        return torch.matmul(x, y)
"""

_DRY_RUN_KF_BUGGY_TRITON_CODE = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _dry_buggy_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * 2.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _dry_buggy_kernel[(triton.cdiv(n, 256),)](x, out, n, BLOCK=256)
        return out
"""

_DRY_RUN_KF_GOOD_TRITON_CODE = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _dry_fast_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _dry_fast_kernel[(triton.cdiv(n, 256),)](x, out, n, BLOCK=256)
        return out
"""


def make_kf_dry_run_verifier() -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Deterministic CPU stub verifier for KernelForge ``--backend dry-run`` self-repair validation."""

    def _verify(payload: dict[str, Any]) -> dict[str, Any]:
        code = str(payload.get("raw_candidate_code") or payload.get("candidate_code") or "")
        arch = str(payload.get("target_arch") or "SM90")
        if "_dry_buggy_kernel" in code:
            return {
                "ast_passed": True,
                "correctness_passed": False,
                "crashed": False,
                "timed_out": False,
                "candidate_timing": None,
                "compile_timing": {"median_ms": 0.40},
                "eager_timing": {"median_ms": 0.60},
                "kernels_metadata": [],
                "privileged_feedback": (
                    f"<privileged_compiler_feedback arch={arch!r}>\n"
                    "parity_fail case=canonical shape=[16, 256] max_abs=1.0 rel_l2=0.500 err=scale_mismatch\n"
                    "</privileged_compiler_feedback>"
                ),
            }
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "crashed": False,
            "timed_out": False,
            "candidate_timing": {"median_ms": 0.25},
            "compile_timing": {"median_ms": 0.35},
            "eager_timing": {"median_ms": 0.55},
            "kernels_metadata": [
                {
                    "kernel_name": "_dry_fast_kernel",
                    "n_regs": 32,
                    "n_spills": 0,
                    "shared_bytes": 0,
                    "num_warps": 4,
                    "num_stages": 2,
                    "ptx": {
                        "vec4_load_ratio": 1.0,
                        "ld_global_v4_count": 4,
                        "st_local_count": 0,
                        "ld_local_count": 0,
                        "wgmma_count": 0,
                        "tcgen05_mma_count": 0,
                        "mma_sync_count": 0,
                    },
                }
            ],
            "privileged_feedback": (
                f"<privileged_compiler_feedback arch={arch!r}>\n"
                "timing_ms: candidate=0.2500 compile=0.3500 eager=0.5500 "
                "speedup_vs_compile=1.400x speedup_vs_eager=2.200x\n"
                "parity: PASS 5/5 cases (worst_rel_l2=1.000e-05)\n"
                "</privileged_compiler_feedback>"
            ),
        }

    return _verify


def _make_kf_dry_run_request_turn() -> (
    Callable[[list[dict[str, Any]], RolloutConfig, EpisodeEffort], Awaitable[TurnGeneration]]
):
    """Deterministic 4-turn KernelForge agent: check_kernel_ast(fail) -> profile(fail) -> profile(pass) -> submit."""
    turn_counter = {"n": 0}

    async def _request(
        messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort
    ) -> TurnGeneration:
        t = turn_counter["n"]
        turn_counter["n"] += 1

        if t == 0:
            return TurnGeneration(
                text="",
                tool_calls=[
                    {
                        "id": "dry_kf_0_ast",
                        "type": "function",
                        "function": {
                            "name": "check_kernel_ast",
                            "arguments": json.dumps({"code": _DRY_RUN_KF_BAD_AST_CODE}),
                        },
                    }
                ],
                reasoning="Check draft candidate against AST rules.",
                tokens=30,
                finish_reason="tool_calls",
            )
        if t == 1:
            return TurnGeneration(
                text="",
                tool_calls=[
                    {
                        "id": "dry_kf_1_prof_fail",
                        "type": "function",
                        "function": {
                            "name": "profile_kernel",
                            "arguments": json.dumps({"code": _DRY_RUN_KF_BUGGY_TRITON_CODE}),
                        },
                    }
                ],
                reasoning="Replaced fallback with @triton.jit; profiling candidate for parity.",
                tokens=42,
                finish_reason="tool_calls",
            )
        if t == 2:
            return TurnGeneration(
                text="",
                tool_calls=[
                    {
                        "id": "dry_kf_2_prof_pass",
                        "type": "function",
                        "function": {
                            "name": "profile_kernel",
                            "arguments": json.dumps({"code": _DRY_RUN_KF_GOOD_TRITON_CODE}),
                        },
                    }
                ],
                reasoning="Fixed scaling bug reported by parity_fail; re-profiling.",
                tokens=40,
                finish_reason="tool_calls",
            )
        return TurnGeneration(
            text="",
            tool_calls=[
                {
                    "id": "dry_kf_3_submit",
                    "type": "function",
                    "function": {
                        "name": "submit_kernel",
                        "arguments": json.dumps({"code": _DRY_RUN_KF_GOOD_TRITON_CODE}),
                    },
                }
            ],
            reasoning="Parity passes with 1.40x speedup and 0 spills; submitting final kernel.",
            tokens=36,
            finish_reason="tool_calls",
        )

    return _request


# ---------------------------------------------------------------------------
# Episode execution (SWE & KernelForge)
# ---------------------------------------------------------------------------


def _build_swe_env(
    suite_mod: Any,
    *,
    max_turns: int,
    reasoning_effort: str | None,
) -> Any:
    sandbox = LocalSubprocessSandbox(memory_limit_mb=0)
    env_cls = suite_mod.SeededSweEnvironment
    sig = inspect.signature(env_cls.__init__)
    kwargs: dict[str, Any] = {
        "max_turns": max_turns,
        "reasoning_effort": reasoning_effort,
        "sandbox": sandbox,
    }
    if "tool_success_reward" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        kwargs["tool_success_reward"] = 0.0
        kwargs["tool_error_penalty"] = 0.0
    env = env_cls(**kwargs)
    # Ensure env owns sandbox cleanup when env.close() is called.
    if hasattr(env, "_owns_sandbox"):
        env._owns_sandbox = True
    return env


async def _run_swe_track(
    args: argparse.Namespace,
    *,
    model_label: str,
    rollout_config: RolloutConfig,
    reasoning_effort: str | None,
    inprocess_backend: Any | None,
    openai_client: Any | None,
    traj_path: Path | None,
) -> list[dict[str, Any]]:
    suite_mod = _load_eval_suite_module()
    buckets: list[str] | None = None
    if args.swe_buckets:
        buckets = [b.strip() for b in args.swe_buckets.split(",") if b.strip()]
    tasks = list(suite_mod.build_agentic_swe_tasks(buckets=buckets))
    if getattr(args, "swe_task_ids", None):
        wanted_ids = [tid.strip() for tid in args.swe_task_ids.split(",") if tid.strip()]
        by_id = {str(_extract_swe_task_attr(t, "task_id", "id", default="")): t for t in tasks}
        tasks = [by_id[tid] for tid in wanted_ids if tid in by_id]
    if args.swe_limit is not None and args.swe_limit >= 0:
        tasks = tasks[: args.swe_limit]

    env = _build_swe_env(
        suite_mod,
        max_turns=args.swe_max_turns,
        reasoning_effort=reasoning_effort,
    )
    records: list[dict[str, Any]] = []
    try:
        for task in tasks:
            task_id = str(_extract_swe_task_attr(task, "task_id", "id", default="swe_task"))
            bucket = str(_extract_swe_task_attr(task, "bucket", "category", default="swe"))
            prompt = _extract_swe_task_attr(task, "prompt", "user_prompt", default="")
            if hasattr(task, "to_reset_context") and callable(task.to_reset_context):
                context = dict(task.to_reset_context())
            elif hasattr(task, "to_context") and callable(task.to_context):
                context = dict(task.to_context())
            else:
                context = {
                    "task": task,
                    "task_id": task_id,
                    "bucket": bucket,
                    "initial_files": _extract_swe_task_attr(task, "initial_files", "starter_files", "files", default={}),
                    "hidden_test_script": _extract_swe_task_attr(
                        task, "hidden_test_script", "hidden_tests", "test_code", default=""
                    ),
                    "dataset_split": AGENTIC_EVAL_SPLIT,
                    "is_eval_holdout": True,
                }
            if reasoning_effort is not None:
                context["reasoning_effort"] = reasoning_effort

            effort = bind_episode_effort(context, env, max_tokens=rollout_config.max_tokens)
            turns_meta: list[dict[str, Any]] = []
            prompt_tokens_sideband: list[int] = []
            if args.backend == "dry-run":
                raw_req = _make_swe_dry_run_request_turn(task)
            elif args.backend == "inprocess":
                raw_req = _make_inprocess_request_turn(inprocess_backend, env)
            else:
                raw_req = _make_openai_request_turn(openai_client, env, prompt_tokens_sideband)

            recorded_req = _wrap_request_turn_recorder(raw_req, turns_meta, prompt_tokens_sideband)
            t0 = time.perf_counter()
            played = await play_episode(
                env,
                prompt,
                context,
                effort,
                recorded_req,
                rollout_config,
                log_prefix=f"agentic_swe/{task_id}",
                keep_lost=lambda _exc: True,
            )
            elapsed_s = time.perf_counter() - t0
            traj = played.trajectory
            info = traj.info or {}
            reward = float(traj.total_reward)
            passed = reward >= 1.0
            completed = bool(info.get(COMPLETED_KEY, False))
            workspace_fixed_on_cutoff = bool(
                info.get("workspace_fixed_on_cutoff", False)
                or (traj.truncated and not completed and bool(info.get("workspace_tests_passed", False)))
            )
            error_msg = info.get(EPISODE_ERROR_KEY) or info.get(EPISODE_INVALID_REASON_KEY)
            if played.lost_turn is not None and not error_msg:
                error_msg = describe_exception(played.lost_turn)

            telemetry = extract_episode_telemetry(
                traj,
                turns_meta,
                track="swe",
                passed=passed,
                workspace_fixed_on_cutoff=workspace_fixed_on_cutoff,
            )
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "dataset_split": AGENTIC_EVAL_SPLIT,
                "is_eval_holdout": True,
                "eval_suite": EVAL_SUITE_SWE,
                "track": "swe",
                "task_id": task_id,
                "target_id": task_id,
                "bucket": bucket,
                "family": bucket,
                "model_label": model_label,
                "model_id": args.model_id,
                "adapter_path": args.adapter_path,
                "backend": args.backend,
                "seed": int(args.seed),
                "elapsed_s": round(elapsed_s, 4),
                "timestamp_utc": _utc_now_iso(),
                "passed": bool(passed),
                "reward": round(reward, 6),
                "completed": completed,
                "truncated": bool(traj.truncated),
                "invalid": bool(traj.episode_invalid),
                "error": str(error_msg) if error_msg else None,
                **telemetry,
            }
            _append_jsonl_record(traj_path, record)
            records.append(record)
            logger.info(
                "[SWE] %s (%s): passed=%s reward=%.3f turns=%d tools=%d self_repaired=%s (%.2fs)",
                task_id,
                bucket,
                passed,
                reward,
                record["num_turns"],
                record["total_tool_calls"],
                record["self_repaired"],
                elapsed_s,
            )
    finally:
        with contextlib.suppress(Exception):
            env.close()

    return records


def _extract_kf_task_fields(task: Mapping[str, Any], default_arch: str) -> tuple[str, str, str, str, dict[str, Any]]:
    task_id = str(task.get("task_id") or task.get("target_id") or task.get("id") or "kf_task")
    family = str(task.get("family") or task.get("bucket") or "kernelforge")
    bucket = str(task.get("bucket") or family)
    prompt = str(task.get("prompt") or task.get("user_prompt") or "")
    raw_ctx = task.get("context")
    context = dict(raw_ctx) if isinstance(raw_ctx, Mapping) else {}
    if "answer" not in context:
        if "reference_code" in task:
            context["answer"] = {
                "reference_code": task["reference_code"],
                "seed": int(task.get("seed", 0) or 0),
                "min_bytes_moved": int(task.get("min_bytes_moved", 0) or 0),
                "flops": int(task.get("flops", 0) or 0),
                "family": family,
                "bottleneck_class": str(task.get("bottleneck_class") or "memory_bound_fusion"),
                "target_arch": str(task.get("target_arch") or default_arch),
            }
        elif "answer" in task:
            context["answer"] = task["answer"]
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
        if key in task and key not in context:
            context[key] = task[key]
    context.setdefault("target_arch", default_arch)
    context.setdefault("family", family)
    return task_id, bucket, family, prompt, context


async def _run_kernelforge_track(
    args: argparse.Namespace,
    *,
    model_label: str,
    rollout_config: RolloutConfig,
    reasoning_effort: str | None,
    inprocess_backend: Any | None,
    openai_client: Any | None,
    traj_path: Path | None,
) -> list[dict[str, Any]]:
    suite_mod = _load_eval_suite_module()
    halobench_ids: list[str] | None = None
    if args.halobench_ids:
        halobench_ids = [item.strip() for item in args.halobench_ids.split(",") if item.strip()]

    tasks = list(
        suite_mod.build_agentic_kernelforge_tasks(
            ring2_jsonl=args.ring2_jsonl,
            halobench_ids=halobench_ids,
            max_ring2=args.max_ring2,
            max_halobench=args.max_halobench,
            target_arch=args.target_arch,
        )
    )

    agentic_kf_system_prompt = (
        "You are an expert GPU kernel optimization agent writing fast, numerically exact Triton kernels in PyTorch.\n"
        "Workflow:\n"
        "1. Skip validate_strategist_plan — go straight to writing a complete, self-contained Python/Triton module "
        "defining `class ModelNew(nn.Module)` matching the reference signature.\n"
        "2. Call `profile_kernel(code)` (or `check_kernel_ast(code)` first) to compile and benchmark on real GPU.\n"
        "3. Read compiler errors, numerical parity mismatches, PTX register spills, and speedup vs torch.compile, "
        "then iteratively fix and improve your kernel.\n"
        "4. As soon as you have a passing, fast kernel (or on your final turn), call `submit_kernel(code)` "
        "(leave `plan_json` empty) to finalize your submission.\n"
        "Note for Triton 3.x: avoid removed APIs like `tl.math.round` or `tl.sign` (use `tl.where` + `tl.floor` or `tl.extra.cuda.libdevice.rint`)."
    )
    verifier_fn = make_kf_dry_run_verifier() if args.backend == "dry-run" else None
    env = _TrackingKernelForgeEnvironment(
        target_arch=args.target_arch,
        eval_timeout_s=args.eval_timeout_s,
        max_turns=args.kf_max_turns,
        reasoning_effort=reasoning_effort,
        baseline_cache_path=args.baseline_cache_path,
        allow_tf32=bool(args.allow_tf32),
        verifier_fn=verifier_fn,
        system_prompt=agentic_kf_system_prompt,
    )

    records: list[dict[str, Any]] = []
    try:
        for task in tasks:
            task_id, bucket, family, prompt, context = _extract_kf_task_fields(task, args.target_arch)
            if reasoning_effort is not None:
                context["reasoning_effort"] = reasoning_effort

            effort = bind_episode_effort(context, env, max_tokens=rollout_config.max_tokens)
            turns_meta: list[dict[str, Any]] = []
            prompt_tokens_sideband: list[int] = []
            if args.backend == "dry-run":
                raw_req = _make_kf_dry_run_request_turn()
            elif args.backend == "inprocess":
                raw_req = _make_inprocess_request_turn(inprocess_backend, env)
            else:
                raw_req = _make_openai_request_turn(openai_client, env, prompt_tokens_sideband)

            recorded_req = _wrap_request_turn_recorder(raw_req, turns_meta, prompt_tokens_sideband)
            t0 = time.perf_counter()
            played = await play_episode(
                env,
                prompt,
                context,
                effort,
                recorded_req,
                rollout_config,
                log_prefix=f"agentic_kf/{task_id}",
                keep_lost=lambda _exc: True,
            )
            elapsed_s = time.perf_counter() - t0
            traj = played.trajectory
            info = traj.info or {}
            reward = float(traj.total_reward)
            completed = bool(info.get(COMPLETED_KEY, False))
            sub_ver = info.get("submitted_verification") or {}
            submitted_passed = _is_ver_passed(sub_ver)
            error_msg = info.get(EPISODE_ERROR_KEY) or info.get(EPISODE_INVALID_REASON_KEY)
            if played.lost_turn is not None and not error_msg:
                error_msg = describe_exception(played.lost_turn)

            telemetry = extract_episode_telemetry(
                traj,
                turns_meta,
                track="kernelforge",
                passed=submitted_passed,
            )
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "dataset_split": AGENTIC_EVAL_SPLIT,
                "is_eval_holdout": True,
                "eval_suite": EVAL_SUITE_KERNELFORGE,
                "track": "kernelforge",
                "task_id": task_id,
                "target_id": task_id,
                "bucket": bucket,
                "family": family,
                "model_label": model_label,
                "model_id": args.model_id,
                "adapter_path": args.adapter_path,
                "backend": args.backend,
                "seed": int(args.seed),
                "elapsed_s": round(elapsed_s, 4),
                "timestamp_utc": _utc_now_iso(),
                "passed": bool(telemetry["submitted_passed"]),
                "reward": round(reward, 6),
                "completed": completed,
                "truncated": bool(traj.truncated),
                "invalid": bool(traj.episode_invalid),
                "error": str(error_msg) if error_msg else None,
                **telemetry,
            }
            _append_jsonl_record(traj_path, record)
            records.append(record)
            logger.info(
                "[KF] %s (%s): passed=%s speedup=%.3fx best_prof=%s(%.3fx) turns=%d self_repaired=%s (%.2fs)",
                task_id,
                family,
                record["passed"],
                record["submitted_speedup_vs_compile"],
                record["best_profiled_passed"],
                record["best_profiled_speedup_vs_compile"],
                record["num_turns"],
                record["self_repaired"],
                elapsed_s,
            )
    finally:
        with contextlib.suppress(Exception):
            env.close()

    return records


# ---------------------------------------------------------------------------
# Aggregate summary & Markdown report
# ---------------------------------------------------------------------------


def _summarize_slice(records: Sequence[Mapping[str, Any]], *, include_kf: bool = False) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        base: dict[str, Any] = {
            "n": 0,
            "passed_count": 0,
            "pass_rate": 0.0,
            "completed_count": 0,
            "completed_rate": 0.0,
            "invalid_count": 0,
            "cutoff_count": 0,
            "cutoff_rate": 0.0,
            "mean_reward": 0.0,
            "mean_turns": 0.0,
            "total_tool_calls": 0,
            "valid_tool_calls": 0,
            "malformed_tool_calls": 0,
            "tool_error_count": 0,
            "tool_call_syntax_valid_rate": 0.0,
            "read_before_write_count": 0,
            "read_before_write_rate": 0.0,
            "ran_verification_count": 0,
            "ran_verification_rate": 0.0,
            "self_repair_count": 0,
            "self_repair_rate": 0.0,
            "workspace_fixed_on_cutoff_count": 0,
            "workspace_fixed_on_cutoff_rate": 0.0,
            "mean_elapsed_s": 0.0,
            "tool_calls_by_name": {},
        }
        if include_kf:
            base.update(
                {
                    "submitted_pass_count": 0,
                    "submitted_pass_rate": 0.0,
                    "fast_at_1_0_count": 0,
                    "fast_at_1_0": 0.0,
                    "fast_at_1_2_count": 0,
                    "fast_at_1_2": 0.0,
                    "zero_spill_count": 0,
                    "zero_spill_rate": 0.0,
                    "geomean_speedup_passing": None,
                    "best_profiled_pass_count": 0,
                    "best_profiled_pass_rate": 0.0,
                    "best_profiled_geomean_speedup_passing": None,
                }
            )
        return base

    passed_count = sum(1 for r in records if bool(r.get("passed", False)))
    completed_count = sum(1 for r in records if bool(r.get("completed", False)))
    invalid_count = sum(1 for r in records if bool(r.get("invalid", False)))
    cutoff_count = sum(
        1 for r in records if bool(r.get("truncated", False)) or (not bool(r.get("completed", False)))
    )
    mean_reward = statistics.mean(float(r.get("reward", 0.0) or 0.0) for r in records)
    mean_turns = statistics.mean(float(r.get("num_turns", 0) or 0) for r in records)
    mean_elapsed_s = statistics.mean(float(r.get("elapsed_s", 0.0) or 0.0) for r in records)

    total_tool_calls = sum(int(r.get("total_tool_calls", 0) or 0) for r in records)
    valid_tool_calls = sum(int(r.get("valid_tool_calls", 0) or 0) for r in records)
    malformed_tool_calls = sum(int(r.get("malformed_tool_calls", 0) or 0) for r in records)
    tool_error_count = sum(int(r.get("tool_error_count", 0) or 0) for r in records)

    by_name: Counter[str] = Counter()
    for r in records:
        for k, v in (r.get("tool_calls_by_name") or {}).items():
            by_name[str(k)] += int(v)

    swe_records = [r for r in records if r.get("track") == "swe"]
    rbw_denom = len(swe_records) if swe_records else n
    read_before_write_count = sum(1 for r in records if bool(r.get("read_before_write", False)))
    ran_verification_count = sum(1 for r in records if bool(r.get("ran_verification_tool", False)))
    self_repair_count = sum(1 for r in records if bool(r.get("self_repaired", False)))
    ws_cutoff_count = sum(1 for r in records if bool(r.get("workspace_fixed_on_cutoff", False)))

    out: dict[str, Any] = {
        "n": n,
        "passed_count": passed_count,
        "pass_rate": round(_safe_rate(passed_count, n), 6),
        "completed_count": completed_count,
        "completed_rate": round(_safe_rate(completed_count, n), 6),
        "invalid_count": invalid_count,
        "cutoff_count": cutoff_count,
        "cutoff_rate": round(_safe_rate(cutoff_count, n), 6),
        "mean_reward": round(mean_reward, 6),
        "mean_turns": round(mean_turns, 4),
        "total_tool_calls": total_tool_calls,
        "valid_tool_calls": valid_tool_calls,
        "malformed_tool_calls": malformed_tool_calls,
        "tool_error_count": tool_error_count,
        "tool_call_syntax_valid_rate": round(_safe_rate(valid_tool_calls, total_tool_calls), 6),
        "read_before_write_count": read_before_write_count,
        "read_before_write_rate": round(_safe_rate(read_before_write_count, rbw_denom), 6) if swe_records else 0.0,
        "ran_verification_count": ran_verification_count,
        "ran_verification_rate": round(_safe_rate(ran_verification_count, n), 6),
        "self_repair_count": self_repair_count,
        "self_repair_rate": round(_safe_rate(self_repair_count, n), 6),
        "workspace_fixed_on_cutoff_count": ws_cutoff_count,
        "workspace_fixed_on_cutoff_rate": round(_safe_rate(ws_cutoff_count, len(swe_records)), 6)
        if swe_records
        else 0.0,
        "mean_elapsed_s": round(mean_elapsed_s, 4),
        "tool_calls_by_name": dict(sorted(by_name.items())),
    }

    kf_records = [r for r in records if r.get("track") == "kernelforge"]
    if include_kf or kf_records:
        kf_n = len(kf_records)
        sub_pass = sum(1 for r in kf_records if bool(r.get("submitted_passed", r.get("passed", False))))
        fast_1_0 = sum(1 for r in kf_records if bool(r.get("submitted_fast_at_1_0", False)))
        fast_1_2 = sum(1 for r in kf_records if bool(r.get("submitted_fast_at_1_2", False)))
        zero_spill = sum(1 for r in kf_records if bool(r.get("submitted_zero_spill", False)))
        best_prof = sum(1 for r in kf_records if bool(r.get("best_profiled_passed", False)))
        passing_spds = [
            float(r.get("submitted_speedup_vs_compile", 0.0) or 0.0)
            for r in kf_records
            if bool(r.get("submitted_passed", r.get("passed", False)))
            and float(r.get("submitted_speedup_vs_compile", 0.0) or 0.0) > 0.0
        ]
        best_prof_spds = [
            float(r.get("best_profiled_speedup_vs_compile", 0.0) or 0.0)
            for r in kf_records
            if bool(r.get("best_profiled_passed", False))
            and float(r.get("best_profiled_speedup_vs_compile", 0.0) or 0.0) > 0.0
        ]
        gm_sub = geomean(passing_spds)
        gm_best = geomean(best_prof_spds)
        out.update(
            {
                "submitted_pass_count": sub_pass,
                "submitted_pass_rate": round(_safe_rate(sub_pass, kf_n), 6),
                "fast_at_1_0_count": fast_1_0,
                "fast_at_1_0": round(_safe_rate(fast_1_0, kf_n), 6),
                "fast_at_1_2_count": fast_1_2,
                "fast_at_1_2": round(_safe_rate(fast_1_2, kf_n), 6),
                "zero_spill_count": zero_spill,
                "zero_spill_rate": round(_safe_rate(zero_spill, kf_n), 6),
                "geomean_speedup_passing": round(gm_sub, 4) if gm_sub is not None else None,
                "best_profiled_pass_count": best_prof,
                "best_profiled_pass_rate": round(_safe_rate(best_prof, kf_n), 6),
                "best_profiled_geomean_speedup_passing": round(gm_best, 4) if gm_best is not None else None,
            }
        )
    return out


def summarize_agentic_results(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute overall, per-track, and per-bucket aggregate agentic evaluation metrics."""
    by_track_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_bucket_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for rec in records:
        track = str(rec.get("track") or "unknown")
        bucket = str(rec.get("bucket") or rec.get("family") or "default")
        by_track_rows[track].append(rec)
        by_bucket_rows[f"{track}:{bucket}"].append(rec)

    by_track: dict[str, Any] = {}
    for track_name in sorted(by_track_rows):
        track_recs = by_track_rows[track_name]
        track_summary = _summarize_slice(track_recs, include_kf=(track_name == "kernelforge"))
        track_buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in track_recs:
            track_buckets[str(r.get("bucket") or r.get("family") or "default")].append(r)
        track_summary["by_bucket"] = {
            b: _summarize_slice(b_recs, include_kf=(track_name == "kernelforge"))
            for b, b_recs in sorted(track_buckets.items())
        }
        by_track[track_name] = track_summary

    by_bucket = {
        key: _summarize_slice(b_recs, include_kf=key.startswith("kernelforge:"))
        for key, b_recs in sorted(by_bucket_rows.items())
    }

    overall = _summarize_slice(records, include_kf=("kernelforge" in by_track_rows))
    return {
        "overall": overall,
        "by_track": by_track,
        "by_bucket": by_bucket,
    }


def _fmt_pct(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{100.0 * val:.1f}%"


def _fmt_signed_pct(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{100.0 * val:+.1f}pp"


def _fmt_float(val: float | None, suffix: str = "", digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:.{digits}f}{suffix}"


def _fmt_signed_float(val: float | None, suffix: str = "", digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:+.{digits}f}{suffix}"


def format_eval_markdown(report: Mapping[str, Any]) -> str:
    """Render a crisp single-run Markdown report from a full evaluation report dict."""
    meta = report.get("metadata") or {}
    summary = report.get("summary") or {}
    overall = summary.get("overall") or {}
    by_track = summary.get("by_track") or {}
    episodes = report.get("episodes") or []

    lines: list[str] = [
        f"# Agentic Evaluation Report — `{meta.get('model_label', 'model')}`",
        "",
        f"- **Model**: `{meta.get('model_id', '')}` (adapter: `{meta.get('adapter_path') or 'none'}`)",
        f"- **Backend**: `{meta.get('backend', '')}` | **Track**: `{meta.get('track', '')}` | "
        f"**Seed**: `{meta.get('seed', '')}` | **Split**: `{AGENTIC_EVAL_SPLIT}`",
        f"- **Timestamp (UTC)**: `{meta.get('timestamp_utc', '')}`",
        "",
        "## Summary by Track",
        "",
        "| Slice | N | Pass | Syntax Valid | Read→Write | Verify Tool | Self-Repair | Mean Turns | Cutoff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows_to_show = [("overall", overall), *[(t, d) for t, d in by_track.items()]]
    for name, s in rows_to_show:
        rbw = _fmt_pct(s.get("read_before_write_rate")) if name in {"overall", "swe"} else "—"
        lines.append(
            f"| `{name}` | {s.get('n', 0)} | "
            f"{s.get('passed_count', 0)}/{s.get('n', 0)} ({_fmt_pct(s.get('pass_rate'))}) | "
            f"{_fmt_pct(s.get('tool_call_syntax_valid_rate'))} | {rbw} | "
            f"{_fmt_pct(s.get('ran_verification_rate'))} | "
            f"{s.get('self_repair_count', 0)} ({_fmt_pct(s.get('self_repair_rate'))}) | "
            f"{_fmt_float(s.get('mean_turns'))} | {_fmt_pct(s.get('cutoff_rate'))} |"
        )

    if "kernelforge" in by_track:
        kf = by_track["kernelforge"]
        lines.extend(
            [
                "",
                "## KernelForge Performance",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Submitted Pass | {kf.get('submitted_pass_count', 0)}/{kf.get('n', 0)} ({_fmt_pct(kf.get('submitted_pass_rate'))}) |",
                f"| Best Profiled Pass | {kf.get('best_profiled_pass_count', 0)}/{kf.get('n', 0)} ({_fmt_pct(kf.get('best_profiled_pass_rate'))}) |",
                f"| fast@1.0 | {kf.get('fast_at_1_0_count', 0)}/{kf.get('n', 0)} ({_fmt_pct(kf.get('fast_at_1_0'))}) |",
                f"| fast@1.2 | {kf.get('fast_at_1_2_count', 0)}/{kf.get('n', 0)} ({_fmt_pct(kf.get('fast_at_1_2'))}) |",
                f"| Zero-Spill Rate | {_fmt_pct(kf.get('zero_spill_rate'))} |",
                f"| Geomean Speedup (Passing) | {_fmt_float(kf.get('geomean_speedup_passing'), 'x', 3)} |",
            ]
        )

    by_bucket = summary.get("by_bucket") or {}
    if by_bucket:
        lines.extend(
            [
                "",
                "## Breakdown by Bucket",
                "",
                "| Bucket | N | Pass | Self-Repair | Mean Turns | Tool Calls |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for bname, bs in by_bucket.items():
            lines.append(
                f"| `{bname}` | {bs.get('n', 0)} | "
                f"{bs.get('passed_count', 0)}/{bs.get('n', 0)} ({_fmt_pct(bs.get('pass_rate'))}) | "
                f"{bs.get('self_repair_count', 0)} ({_fmt_pct(bs.get('self_repair_rate'))}) | "
                f"{_fmt_float(bs.get('mean_turns'))} | {bs.get('total_tool_calls', 0)} |"
            )

    if episodes:
        lines.extend(
            [
                "",
                "## Episode Results",
                "",
                "| Track | Bucket | Task ID | Pass | Turns | Tools (Valid/Mal) | Self-Repair | Speedup |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for ep in episodes:
            spd = (
                _fmt_float(ep.get("submitted_speedup_vs_compile"), "x", 3)
                if ep.get("track") == "kernelforge"
                else "—"
            )
            lines.append(
                f"| `{ep.get('track')}` | `{ep.get('bucket')}` | `{ep.get('task_id')}` | "
                f"{'PASS' if ep.get('passed') else 'FAIL'} | {ep.get('num_turns', 0)} | "
                f"{ep.get('valid_tool_calls', 0)}/{ep.get('malformed_tool_calls', 0)} | "
                f"{'yes' if ep.get('self_repaired') else 'no'} | {spd} |"
            )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Base vs. Champion Paired Comparison
# ---------------------------------------------------------------------------


def _extract_episodes_from_report(report: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(report, Mapping):
        for key in ("episodes", "records", "results"):
            val = report.get(key)
            if isinstance(val, list):
                return list(val)
        return []
    return list(report)


def _extract_label_from_report(report: Mapping[str, Any] | Sequence[Mapping[str, Any]], fallback: str) -> str:
    if isinstance(report, Mapping):
        meta = report.get("metadata")
        if isinstance(meta, Mapping) and meta.get("model_label"):
            return str(meta["model_label"])
        if report.get("model_label"):
            return str(report["model_label"])
    eps = _extract_episodes_from_report(report)
    if eps and eps[0].get("model_label"):
        return str(eps[0]["model_label"])
    return fallback


def _compare_paired_slice(
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    include_kf: bool = False,
) -> dict[str, Any]:
    base_recs = [b for b, _ in pairs]
    champ_recs = [c for _, c in pairs]
    base_s = _summarize_slice(base_recs, include_kf=include_kf)
    champ_s = _summarize_slice(champ_recs, include_kf=include_kf)

    both_pass = 0
    both_fail = 0
    base_only_pass = 0
    champ_only_pass = 0
    for b, c in pairs:
        bp = bool(b.get("passed", False))
        cp = bool(c.get("passed", False))
        if bp and cp:
            both_pass += 1
        elif bp and not cp:
            base_only_pass += 1
        elif not bp and cp:
            champ_only_pass += 1
        else:
            both_fail += 1

    p_val = exact_mcnemar_p_value(base_only_pass, champ_only_pass)
    out: dict[str, Any] = {
        "paired_n": len(pairs),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "base_only_pass": base_only_pass,
        "champion_only_pass": champ_only_pass,
        "mcnemar_p_value": round(p_val, 8),
        "base_pass_rate": base_s["pass_rate"],
        "champion_pass_rate": champ_s["pass_rate"],
        "delta_pass_rate": round(champ_s["pass_rate"] - base_s["pass_rate"], 6),
        "base_self_repair_rate": base_s["self_repair_rate"],
        "champion_self_repair_rate": champ_s["self_repair_rate"],
        "delta_self_repair_rate": round(champ_s["self_repair_rate"] - base_s["self_repair_rate"], 6),
        "base_tool_call_syntax_valid_rate": base_s["tool_call_syntax_valid_rate"],
        "champion_tool_call_syntax_valid_rate": champ_s["tool_call_syntax_valid_rate"],
        "delta_tool_call_syntax_valid_rate": round(
            champ_s["tool_call_syntax_valid_rate"] - base_s["tool_call_syntax_valid_rate"], 6
        ),
        "base_mean_turns": base_s["mean_turns"],
        "champion_mean_turns": champ_s["mean_turns"],
        "delta_mean_turns": round(champ_s["mean_turns"] - base_s["mean_turns"], 4),
        "base_read_before_write_rate": base_s["read_before_write_rate"],
        "champion_read_before_write_rate": champ_s["read_before_write_rate"],
        "delta_read_before_write_rate": round(
            champ_s["read_before_write_rate"] - base_s["read_before_write_rate"], 6
        ),
        "base_ran_verification_rate": base_s["ran_verification_rate"],
        "champion_ran_verification_rate": champ_s["ran_verification_rate"],
        "delta_ran_verification_rate": round(
            champ_s["ran_verification_rate"] - base_s["ran_verification_rate"], 6
        ),
        "base_cutoff_rate": base_s["cutoff_rate"],
        "champion_cutoff_rate": champ_s["cutoff_rate"],
        "delta_cutoff_rate": round(champ_s["cutoff_rate"] - base_s["cutoff_rate"], 6),
    }

    if include_kf or ("fast_at_1_0" in base_s and "fast_at_1_0" in champ_s):
        b_gm = base_s.get("geomean_speedup_passing")
        c_gm = champ_s.get("geomean_speedup_passing")
        out.update(
            {
                "base_fast_at_1_0": base_s.get("fast_at_1_0", 0.0),
                "champion_fast_at_1_0": champ_s.get("fast_at_1_0", 0.0),
                "delta_fast_at_1_0": round(
                    float(champ_s.get("fast_at_1_0", 0.0)) - float(base_s.get("fast_at_1_0", 0.0)), 6
                ),
                "base_fast_at_1_2": base_s.get("fast_at_1_2", 0.0),
                "champion_fast_at_1_2": champ_s.get("fast_at_1_2", 0.0),
                "delta_fast_at_1_2": round(
                    float(champ_s.get("fast_at_1_2", 0.0)) - float(base_s.get("fast_at_1_2", 0.0)), 6
                ),
                "base_zero_spill_rate": base_s.get("zero_spill_rate", 0.0),
                "champion_zero_spill_rate": champ_s.get("zero_spill_rate", 0.0),
                "delta_zero_spill_rate": round(
                    float(champ_s.get("zero_spill_rate", 0.0)) - float(base_s.get("zero_spill_rate", 0.0)), 6
                ),
                "base_best_profiled_pass_rate": base_s.get("best_profiled_pass_rate", 0.0),
                "champion_best_profiled_pass_rate": champ_s.get("best_profiled_pass_rate", 0.0),
                "delta_best_profiled_pass_rate": round(
                    float(champ_s.get("best_profiled_pass_rate", 0.0))
                    - float(base_s.get("best_profiled_pass_rate", 0.0)),
                    6,
                ),
                "base_geomean_speedup_passing": b_gm,
                "champion_geomean_speedup_passing": c_gm,
                "delta_geomean_speedup_passing": round(float(c_gm) - float(b_gm), 4)
                if (b_gm is not None and c_gm is not None)
                else None,
            }
        )
    return out


def compare_agentic_reports(
    base_report: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    champ_report: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Pair Base and Champion tasks by ``(track, task_id)`` and compute deltas + exact McNemar p-values."""
    base_label = _extract_label_from_report(base_report, "base")
    champ_label = _extract_label_from_report(champ_report, "champion")
    base_eps = _extract_episodes_from_report(base_report)
    champ_eps = _extract_episodes_from_report(champ_report)

    base_map: dict[tuple[str, str], Mapping[str, Any]] = {}
    for ep in base_eps:
        key = (str(ep.get("track") or "unknown"), str(ep.get("task_id") or ep.get("target_id") or ""))
        base_map[key] = ep

    champ_map: dict[tuple[str, str], Mapping[str, Any]] = {}
    for ep in champ_eps:
        key = (str(ep.get("track") or "unknown"), str(ep.get("task_id") or ep.get("target_id") or ""))
        champ_map[key] = ep

    paired_keys = sorted(set(base_map) & set(champ_map))
    unpaired_base = sorted(set(base_map) - set(champ_map))
    unpaired_champ = sorted(set(champ_map) - set(base_map))

    all_pairs = [(base_map[k], champ_map[k]) for k in paired_keys]
    pairs_by_track: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    pairs_by_bucket: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    paired_tasks: list[dict[str, Any]] = []

    for track, task_id in paired_keys:
        b = base_map[(track, task_id)]
        c = champ_map[(track, task_id)]
        bucket = str(c.get("bucket") or b.get("bucket") or c.get("family") or b.get("family") or "default")
        pairs_by_track[track].append((b, c))
        pairs_by_bucket[f"{track}:{bucket}"].append((b, c))

        bp = bool(b.get("passed", False))
        cp = bool(c.get("passed", False))
        if not bp and cp:
            flip = "gain"
        elif bp and not cp:
            flip = "regression"
        elif bp and cp:
            flip = "both_pass"
        else:
            flip = "both_fail"

        paired_tasks.append(
            {
                "track": track,
                "bucket": bucket,
                "task_id": task_id,
                "base_passed": bp,
                "champion_passed": cp,
                "outcome_flip": flip,
                "base_turns": int(b.get("num_turns", 0) or 0),
                "champion_turns": int(c.get("num_turns", 0) or 0),
                "base_self_repaired": bool(b.get("self_repaired", False)),
                "champion_self_repaired": bool(c.get("self_repaired", False)),
                "base_speedup": b.get("submitted_speedup_vs_compile") if track == "kernelforge" else None,
                "champion_speedup": c.get("submitted_speedup_vs_compile") if track == "kernelforge" else None,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "base_label": base_label,
        "champion_label": champ_label,
        "paired_n": len(all_pairs),
        "unpaired_base_count": len(unpaired_base),
        "unpaired_champion_count": len(unpaired_champ),
        "overall": _compare_paired_slice(all_pairs, include_kf=("kernelforge" in pairs_by_track)),
        "by_track": {
            t: _compare_paired_slice(p_list, include_kf=(t == "kernelforge"))
            for t, p_list in sorted(pairs_by_track.items())
        },
        "by_bucket": {
            bkey: _compare_paired_slice(p_list, include_kf=bkey.startswith("kernelforge:"))
            for bkey, p_list in sorted(pairs_by_bucket.items())
        },
        "paired_tasks": paired_tasks,
    }


def format_comparison_markdown(comparison: Mapping[str, Any]) -> str:
    """Render a crisp Base-vs-Champion side-by-side Markdown report with exact McNemar p-values."""
    base_label = str(comparison.get("base_label") or "base")
    champ_label = str(comparison.get("champion_label") or "champion")
    overall = comparison.get("overall") or {}
    by_track = comparison.get("by_track") or {}
    by_bucket = comparison.get("by_bucket") or {}
    paired_tasks = comparison.get("paired_tasks") or []

    lines: list[str] = [
        f"# Base vs. Champion Agentic Eval: `{base_label}` vs. `{champ_label}`",
        "",
        f"- **Paired Tasks**: `{comparison.get('paired_n', 0)}` "
        f"(unpaired base: `{comparison.get('unpaired_base_count', 0)}`, "
        f"unpaired champion: `{comparison.get('unpaired_champion_count', 0)}`)",
        "",
        "## Headline Pass Rate & Exact McNemar Significance",
        "",
        f"| Slice | Paired N | `{base_label}` | `{champ_label}` | Delta | Gains (+c) | Regressions (-b) | Exact McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for slice_name, s in [("overall", overall), *sorted(by_track.items())]:
        lines.append(
            f"| `{slice_name}` | {s.get('paired_n', 0)} | "
            f"{_fmt_pct(s.get('base_pass_rate'))} | {_fmt_pct(s.get('champion_pass_rate'))} | "
            f"{_fmt_signed_pct(s.get('delta_pass_rate'))} | "
            f"+{s.get('champion_only_pass', 0)} | -{s.get('base_only_pass', 0)} | "
            f"{_fmt_float(s.get('mcnemar_p_value'), digits=4)} |"
        )

    lines.extend(
        [
            "",
            "## Multi-Turn Agentic Process Telemetry (Overall Paired)",
            "",
            f"| Metric | `{base_label}` | `{champ_label}` | Delta |",
            "|---|---:|---:|---:|",
            f"| Tool-Call Syntax Valid Rate | {_fmt_pct(overall.get('base_tool_call_syntax_valid_rate'))} | "
            f"{_fmt_pct(overall.get('champion_tool_call_syntax_valid_rate'))} | "
            f"{_fmt_signed_pct(overall.get('delta_tool_call_syntax_valid_rate'))} |",
            f"| Self-Repair Rate | {_fmt_pct(overall.get('base_self_repair_rate'))} | "
            f"{_fmt_pct(overall.get('champion_self_repair_rate'))} | "
            f"{_fmt_signed_pct(overall.get('delta_self_repair_rate'))} |",
            f"| Verification Tool Rate | {_fmt_pct(overall.get('base_ran_verification_rate'))} | "
            f"{_fmt_pct(overall.get('champion_ran_verification_rate'))} | "
            f"{_fmt_signed_pct(overall.get('delta_ran_verification_rate'))} |",
            f"| Mean Turns | {_fmt_float(overall.get('base_mean_turns'))} | "
            f"{_fmt_float(overall.get('champion_mean_turns'))} | "
            f"{_fmt_signed_float(overall.get('delta_mean_turns'))} |",
            f"| Cutoff Rate | {_fmt_pct(overall.get('base_cutoff_rate'))} | "
            f"{_fmt_pct(overall.get('champion_cutoff_rate'))} | "
            f"{_fmt_signed_pct(overall.get('delta_cutoff_rate'))} |",
        ]
    )

    if "swe" in by_track:
        swe = by_track["swe"]
        lines.append(
            f"| SWE Read-Before-Write Rate | {_fmt_pct(swe.get('base_read_before_write_rate'))} | "
            f"{_fmt_pct(swe.get('champion_read_before_write_rate'))} | "
            f"{_fmt_signed_pct(swe.get('delta_read_before_write_rate'))} |"
        )

    if "kernelforge" in by_track:
        kf = by_track["kernelforge"]
        lines.extend(
            [
                "",
                "## KernelForge Performance Comparison",
                "",
                f"| Metric | `{base_label}` | `{champ_label}` | Delta |",
                "|---|---:|---:|---:|",
                f"| Submitted Pass Rate | {_fmt_pct(kf.get('base_pass_rate'))} | "
                f"{_fmt_pct(kf.get('champion_pass_rate'))} | {_fmt_signed_pct(kf.get('delta_pass_rate'))} |",
                f"| Best Profiled Pass Rate | {_fmt_pct(kf.get('base_best_profiled_pass_rate'))} | "
                f"{_fmt_pct(kf.get('champion_best_profiled_pass_rate'))} | "
                f"{_fmt_signed_pct(kf.get('delta_best_profiled_pass_rate'))} |",
                f"| fast@1.0 | {_fmt_pct(kf.get('base_fast_at_1_0'))} | "
                f"{_fmt_pct(kf.get('champion_fast_at_1_0'))} | {_fmt_signed_pct(kf.get('delta_fast_at_1_0'))} |",
                f"| fast@1.2 | {_fmt_pct(kf.get('base_fast_at_1_2'))} | "
                f"{_fmt_pct(kf.get('champion_fast_at_1_2'))} | {_fmt_signed_pct(kf.get('delta_fast_at_1_2'))} |",
                f"| Zero-Spill Rate | {_fmt_pct(kf.get('base_zero_spill_rate'))} | "
                f"{_fmt_pct(kf.get('champion_zero_spill_rate'))} | "
                f"{_fmt_signed_pct(kf.get('delta_zero_spill_rate'))} |",
                f"| Geomean Speedup (Passing) | {_fmt_float(kf.get('base_geomean_speedup_passing'), 'x', 3)} | "
                f"{_fmt_float(kf.get('champion_geomean_speedup_passing'), 'x', 3)} | "
                f"{_fmt_signed_float(kf.get('delta_geomean_speedup_passing'), 'x', 3)} |",
            ]
        )

    if by_bucket:
        lines.extend(
            [
                "",
                "## Per-Bucket Paired Breakdown",
                "",
                f"| Bucket | N | `{base_label}` | `{champ_label}` | Delta | +c / -b | p |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for bkey, bs in sorted(by_bucket.items()):
            lines.append(
                f"| `{bkey}` | {bs.get('paired_n', 0)} | "
                f"{_fmt_pct(bs.get('base_pass_rate'))} | {_fmt_pct(bs.get('champion_pass_rate'))} | "
                f"{_fmt_signed_pct(bs.get('delta_pass_rate'))} | "
                f"+{bs.get('champion_only_pass', 0)} / -{bs.get('base_only_pass', 0)} | "
                f"{_fmt_float(bs.get('mcnemar_p_value'), digits=4)} |"
            )

    if paired_tasks:
        lines.extend(
            [
                "",
                "## Paired Task Diff",
                "",
                f"| Track | Bucket | Task ID | `{base_label}` | `{champ_label}` | Outcome | Turns (B→C) | Speedup (B→C) |",
                "|---|---|---|---|---|---|---:|---:|",
            ]
        )
        for t in paired_tasks:
            b_str = "PASS" if t.get("base_passed") else "FAIL"
            c_str = "PASS" if t.get("champion_passed") else "FAIL"
            spd_str = (
                f"{_fmt_float(t.get('base_speedup'), 'x', 2)} → {_fmt_float(t.get('champion_speedup'), 'x', 2)}"
                if t.get("track") == "kernelforge"
                else "—"
            )
            lines.append(
                f"| `{t.get('track')}` | `{t.get('bucket')}` | `{t.get('task_id')}` | "
                f"{b_str} | {c_str} | `{t.get('outcome_flip')}` | "
                f"{t.get('base_turns', 0)} → {t.get('champion_turns', 0)} | {spd_str} |"
            )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI argument parser & main entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for running agentic evaluations or offline comparisons."""
    parser = argparse.ArgumentParser(
        description="Multi-Turn Agentic Evaluation Runner & Base-vs-Champion Comparator CLI."
    )
    parser.add_argument("--track", choices=("swe", "kernelforge", "all"), default="all")
    parser.add_argument("--backend", choices=("inprocess", "openai", "dry-run"), default="inprocess")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--no-merge-adapter", action="store_true", default=False)
    parser.add_argument("--fast-decode", default=DEFAULT_FAST_DECODE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model-label", default=None)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    # Track A (SWE) arguments.
    parser.add_argument("--swe-buckets", default=None, help="Comma-separated subset of SWE_BUCKETS.")
    parser.add_argument("--swe-task-ids", default=None, help="Comma-separated explicit SWE task IDs.")
    parser.add_argument("--swe-max-turns", type=int, default=12)
    parser.add_argument("--swe-limit", type=int, default=None)

    # Track B (KernelForge) arguments.
    parser.add_argument("--ring2-jsonl", default=None)
    parser.add_argument("--halobench-ids", default=None, help="Comma-separated HaloBench target IDs.")
    parser.add_argument("--max-ring2", type=int, default=4)
    parser.add_argument("--max-halobench", type=int, default=4)
    parser.add_argument("--kf-max-turns", type=int, default=6)
    parser.add_argument("--target-arch", default="SM90")
    parser.add_argument("--eval-timeout-s", type=float, default=120.0)
    parser.add_argument("--baseline-cache-path", default=None)
    parser.add_argument(
        "--allow-tf32",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow TF32 in KernelForge verifier (default: False for exact parity).",
    )

    # Output paths & offline comparison mode.
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--trajectories-jsonl", default=None)
    parser.add_argument("--compare-base-json", default=None)
    parser.add_argument("--compare-champion-json", default=None)
    parser.add_argument("--compare-out-md", default=None)
    parser.add_argument("--compare-out-json", default=None)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def _resolve_model_label(args: argparse.Namespace) -> str:
    if args.model_label:
        return str(args.model_label)
    if args.backend == "dry-run":
        return "dry_run_mock"
    if args.adapter_path:
        return Path(args.adapter_path).name
    return str(args.model_id).rsplit("/", maxsplit=1)[-1]


def _normalize_reasoning_effort(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if cleaned in {"", "none", "off", "null"}:
        return None
    return cleaned


def _run_compare_mode(args: argparse.Namespace) -> dict[str, Any]:
    if not args.compare_base_json or not args.compare_champion_json:
        raise ValueError("Both --compare-base-json and --compare-champion-json are required for compare mode.")
    base_report = json.loads(Path(args.compare_base_json).read_text(encoding="utf-8"))
    champ_report = json.loads(Path(args.compare_champion_json).read_text(encoding="utf-8"))
    comparison = compare_agentic_reports(base_report, champ_report)
    md = format_comparison_markdown(comparison)

    if args.compare_out_json:
        out_p = Path(args.compare_out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(comparison, indent=2, default=str) + "\n", encoding="utf-8")
    if args.compare_out_md:
        md_p = Path(args.compare_out_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")

    print(md)
    return comparison


async def run_agentic_eval_async(args: argparse.Namespace) -> dict[str, Any]:
    """Execute selected agentic evaluation tracks, write JSON/Markdown/JSONL outputs, and return report dict."""
    if AGENTIC_EVAL_SPLIT not in EVAL_HOLDOUT_SPLITS:
        raise RuntimeError(f"Expected {AGENTIC_EVAL_SPLIT!r} in EVAL_HOLDOUT_SPLITS")

    model_label = _resolve_model_label(args)
    reasoning_effort = _normalize_reasoning_effort(args.reasoning_effort)
    rollout_config = RolloutConfig(
        model_name=args.model_id,
        temperature=float(args.temperature),
        max_tokens=int(args.max_tokens),
    )

    traj_path = _derive_trajectories_path(args.out_json, args.trajectories_jsonl)
    _init_jsonl_file(traj_path)

    inprocess_backend: Any | None = None
    openai_client: Any | None = None

    try:
        if args.backend == "inprocess":
            backend_cls = _load_inprocess_backend_cls()
            inprocess_backend = backend_cls(
                args.model_id,
                revision=args.model_revision,
                adapter_path=args.adapter_path,
                merge_adapter=not args.no_merge_adapter,
                fast_decode=args.fast_decode,
                device=args.device,
            )
        elif args.backend == "openai":
            api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
            openai_client = build_openai_client(base_url=args.base_url, api_key_override=api_key)

        episodes: list[dict[str, Any]] = []
        if args.track in {"swe", "all"}:
            episodes.extend(
                await _run_swe_track(
                    args,
                    model_label=model_label,
                    rollout_config=rollout_config,
                    reasoning_effort=reasoning_effort,
                    inprocess_backend=inprocess_backend,
                    openai_client=openai_client,
                    traj_path=traj_path,
                )
            )
        if args.track in {"kernelforge", "all"}:
            episodes.extend(
                await _run_kernelforge_track(
                    args,
                    model_label=model_label,
                    rollout_config=rollout_config,
                    reasoning_effort=reasoning_effort,
                    inprocess_backend=inprocess_backend,
                    openai_client=openai_client,
                    traj_path=traj_path,
                )
            )
    finally:
        if openai_client is not None:
            with contextlib.suppress(Exception):
                await openai_client.close()
        if inprocess_backend is not None and hasattr(inprocess_backend, "close"):
            with contextlib.suppress(Exception):
                inprocess_backend.close()

    summary = summarize_agentic_results(episodes)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_split": AGENTIC_EVAL_SPLIT,
        "is_eval_holdout": True,
        "metadata": {
            "model_label": model_label,
            "model_id": args.model_id,
            "model_revision": args.model_revision,
            "adapter_path": args.adapter_path,
            "merge_adapter": not args.no_merge_adapter,
            "fast_decode": args.fast_decode,
            "backend": args.backend,
            "track": args.track,
            "reasoning_effort": reasoning_effort,
            "max_tokens": int(args.max_tokens),
            "temperature": float(args.temperature),
            "seed": int(args.seed),
            "target_arch": args.target_arch,
            "allow_tf32": bool(args.allow_tf32),
            "trajectories_jsonl": str(traj_path) if traj_path is not None else None,
            "timestamp_utc": _utc_now_iso(),
        },
        "summary": summary,
        "episodes": episodes,
    }

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    md = format_eval_markdown(report)
    if args.out_md:
        md_p = Path(args.out_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for agentic evaluation and offline Base-vs-Champion comparison."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    if args.compare_base_json or args.compare_champion_json:
        _run_compare_mode(args)
        return 0
    report = asyncio.run(run_agentic_eval_async(args))
    overall = (report.get("summary") or {}).get("overall") or {}
    logger.info(
        "Completed agentic eval (%s): %d/%d passed (%s), mean_turns=%.2f, self_repaired=%d",
        report["metadata"]["model_label"],
        overall.get("passed_count", 0),
        overall.get("n", 0),
        _fmt_pct(overall.get("pass_rate")),
        overall.get("mean_turns", 0.0),
        overall.get("self_repair_count", 0),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
