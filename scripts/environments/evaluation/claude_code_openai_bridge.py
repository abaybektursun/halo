#!/usr/bin/env python
"""Local loopback-only OpenAI-compatible HTTP bridge backed by the local Claude Code CLI.

Routes `/v1/chat/completions` requests to `claude -p --output-format json` on the host where
Claude Code is authenticated, avoiding any OAuth credential transfer to remote GPU VMs (use an
SSH reverse tunnel such as `ssh -R 18765:127.0.0.1:18765` from the host to the GPU runner).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CLAUDE_BIN = os.path.expanduser("~/.local/bin/claude")
DEFAULT_AGY_BIN = os.path.expanduser("~/.local/bin/agy")


def resolve_claude_bin(claude_bin: str | None = None) -> str:
    """Resolve the local Claude Code binary without relying on shell login PATH."""
    candidates = [
        claude_bin,
        os.environ.get("CLAUDE_CODE_BIN"),
        shutil.which("claude"),
        DEFAULT_CLAUDE_BIN,
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Claude Code CLI binary not found (checked CLAUDE_CODE_BIN, PATH, and ~/.local/bin/claude)."
    )


def resolve_agy_bin(agy_bin: str | None = None) -> str:
    """Resolve the local Antigravity (`agy`) CLI binary."""
    candidates = [
        agy_bin,
        os.environ.get("AGY_BIN"),
        shutil.which("agy"),
        DEFAULT_AGY_BIN,
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("agy CLI binary not found (checked AGY_BIN, PATH, and ~/.local/bin/agy).")


def normalize_claude_code_model(model: str) -> str:
    """Normalize prefixes like `claude-code:fable` -> `fable`."""
    cleaned = model.strip()
    if cleaned.lower().startswith("claude-code:"):
        cleaned = cleaned.split(":", 1)[1].strip()
    return cleaned or "fable"


def normalize_agy_model(model: str) -> str:
    """Normalize prefixes like `agy:gemini-4-neon-high` or `neon` -> `gemini-4-neon-high`."""
    cleaned = model.strip()
    if cleaned.lower().startswith("agy:"):
        cleaned = cleaned.split(":", 1)[1].strip()
    low = cleaned.lower()
    if low in ("", "neon", "gemini-4-neon"):
        return "gemini-4-neon-high"
    return cleaned


def is_agy_model(model: str) -> bool:
    """Return True if model should be routed through the local `agy` subscription CLI."""
    low = model.strip().lower()
    return low.startswith("agy:") or low == "neon" or "gemini-4-neon" in low


def run_agy_completion(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str = "gemini-4-neon-high",
    agy_bin: str | None = None,
    effort: str | None = None,
    timeout_s: float = 360.0,
) -> dict[str, Any]:
    """Invoke local `agy` CLI in print JSON mode using the logged-in agy subscription (never GEMINI_API_KEY)."""
    bin_path = resolve_agy_bin(agy_bin)
    resolved_model = normalize_agy_model(model)
    combined_parts: list[str] = []
    if system_prompt:
        combined_parts.append(f"[SYSTEM INSTRUCTIONS]\n{system_prompt.strip()}")
    combined_parts.append(
        "[IMPORTANT EXECUTION CONSTRAINT]\n"
        "Do NOT invoke any tools, shell commands, or file operations. Respond directly with text/code only."
    )
    combined_parts.append(user_prompt)
    combined_prompt = "\n\n".join(combined_parts)

    cmd: list[str] = [
        bin_path,
        "--model",
        resolved_model,
        "--disable-slash-commands",
        "--output-format",
        "json",
    ]
    if effort:
        cmd.extend(["--effort", effort])
    cmd.append(f"-p={combined_prompt}")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd="/tmp",
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        err_snip = (proc.stderr or proc.stdout or "").strip()[:500]
        raise RuntimeError(f"agy -p failed (exit {proc.returncode}): {err_snip}")

    raw_out = proc.stdout.strip()
    # Strip any leading spinner/status lines before the final JSON line.
    json_line = raw_out
    for ln in reversed(raw_out.splitlines()):
        stripped = ln.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            json_line = stripped
            break
    try:
        payload = json.loads(json_line)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse agy JSON output: {exc}: {raw_out[:300]}") from exc

    status = str(payload.get("status") or "").upper()
    if status and status != "SUCCESS":
        raise RuntimeError(f"agy returned non-SUCCESS status={status}: {raw_out[:400]}")

    usage = payload.get("usage") or {}
    in_cached = int(usage.get("cache_read_tokens") or 0)
    in_total = int(usage.get("input_tokens") or 0)
    in_uncached = max(0, in_total - in_cached)
    out_tokens = int(usage.get("output_tokens") or 0)
    thinking_tokens = int(usage.get("thinking_tokens") or 0)
    raw_total = int(usage.get("total_tokens") or 0)
    thinking_included = bool(
        thinking_tokens > 0
        and raw_total > 0
        and raw_total == in_total + out_tokens
        and raw_total != in_total + out_tokens + thinking_tokens
    )
    dur_s = float(payload.get("duration_seconds") or elapsed_s)

    return {
        "text": str(payload.get("response") or ""),
        "canonical_model": resolved_model,
        "in_uncached": in_uncached,
        "in_cached": in_cached,
        "out_tokens": out_tokens,
        "total_cost_usd": 0.0,
        "cache_creation_input_tokens": 0,
        "thinking_tokens": thinking_tokens,
        "thinking_included_in_out_tokens": thinking_included,
        "duration_api_ms": dur_s * 1000.0,
        "latency_s": elapsed_s,
    }


def run_claude_code_completion(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str = "fable",
    claude_bin: str | None = None,
    effort: str | None = None,
    timeout_s: float = 360.0,
) -> dict[str, Any]:
    """Invoke local Claude Code CLI in lean print mode (no tools, no CLAUDE.md/MCP bloat)."""
    bin_path = resolve_claude_bin(claude_bin)
    resolved_model = normalize_claude_code_model(model)
    cmd: list[str] = [
        bin_path,
        "-p",
        "--model",
        resolved_model,
        "--tools",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--output-format",
        "json",
    ]
    if system_prompt:
        cmd.extend(["--system-prompt", system_prompt])
    if effort:
        cmd.extend(["--effort", effort])
    cmd.extend(["--", user_prompt])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        err_snip = (proc.stderr or proc.stdout or "").strip()[:500]
        raise RuntimeError(f"claude -p failed (exit {proc.returncode}): {err_snip}")

    raw_out = proc.stdout.strip()
    try:
        payload = json.loads(raw_out)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse claude -p JSON output: {exc}: {raw_out[:300]}") from exc

    if payload.get("is_error"):
        raise RuntimeError(f"Claude Code returned is_error=true: {str(payload.get('result', ''))[:400]}")

    usage = payload.get("usage") or {}
    in_uncached = int(usage.get("input_tokens") or 0) + int(usage.get("cache_creation_input_tokens") or 0)
    in_cached = int(usage.get("cache_read_input_tokens") or 0)
    out_tokens = int(usage.get("output_tokens") or 0)
    model_usage = payload.get("modelUsage") or {}
    canonical_model = resolved_model
    if isinstance(model_usage, dict) and model_usage:
        first_key = next(iter(model_usage))
        first_val = model_usage.get(first_key) or {}
        canonical_model = str(first_val.get("canonicalModel") or first_key)

    return {
        "text": str(payload.get("result") or ""),
        "canonical_model": canonical_model,
        "in_uncached": in_uncached,
        "in_cached": in_cached,
        "out_tokens": out_tokens,
        "total_cost_usd": float(payload.get("total_cost_usd") or 0.0),
        "cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens") or 0),
        "thinking_tokens": int((usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0),
        "thinking_included_in_out_tokens": True,
        "duration_api_ms": float(payload.get("duration_api_ms") or 0.0),
        "latency_s": elapsed_s,
    }


def _messages_to_prompts(messages: list[dict[str, Any]]) -> tuple[str, str]:
    sys_parts: list[str] = []
    user_parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        if isinstance(content, list):
            text = "\n".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        else:
            text = str(content or "")
        if role == "system":
            sys_parts.append(text)
        elif role == "assistant":
            user_parts.append(f"[Previous Assistant Reply]\n{text}")
        else:
            user_parts.append(text)
    return "\n\n".join(p for p in sys_parts if p), "\n\n".join(p for p in user_parts if p)


def build_openai_response(res: dict[str, Any]) -> dict[str, Any]:
    prompt_tokens = int(res["in_uncached"]) + int(res["in_cached"])
    out_tokens = int(res["out_tokens"])
    thinking_tokens = max(0, int(res.get("thinking_tokens") or 0))
    thinking_included = bool(res.get("thinking_included_in_out_tokens", False))
    if thinking_included:
        billable_completion_tokens = out_tokens
        visible_output_tokens = max(0, out_tokens - thinking_tokens)
    else:
        billable_completion_tokens = out_tokens + thinking_tokens
        visible_output_tokens = out_tokens
    return {
        "id": f"chatcmpl-cc-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": res["canonical_model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": res["text"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": billable_completion_tokens,
            "total_tokens": prompt_tokens + billable_completion_tokens,
            "prompt_tokens_details": {"cached_tokens": int(res["in_cached"])},
            "completion_tokens_details": {"reasoning_tokens": thinking_tokens},
        },
        "claude_code_meta": {
            "total_cost_usd": res["total_cost_usd"],
            "cache_creation_input_tokens": res["cache_creation_input_tokens"],
            "thinking_tokens": thinking_tokens,
            "visible_output_tokens": visible_output_tokens,
            "duration_api_ms": res["duration_api_ms"],
        },
    }


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 18765,
    default_model: str = "fable",
    claude_bin: str | None = None,
    effort: str | None = None,
    timeout_s: float = 360.0,
) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Refusing non-loopback bind host {host!r}; use SSH reverse tunneling instead.")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            logger.info("claude-code-bridge %s - %s", self.address_string(), fmt % args)

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in ("/v1/models", "/models", "/health"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": default_model, "object": "model", "owned_by": "claude-code-local"}],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = body.get("messages") or []
                req_model = str(body.get("model") or default_model)
                raw_effort = body.get("reasoning_effort")
                if raw_effort is None or (isinstance(raw_effort, str) and not raw_effort.strip()):
                    raw_effort = body.get("effort")
                if isinstance(raw_effort, str):
                    req_effort: str | None = raw_effort.strip() or effort
                elif raw_effort is not None:
                    req_effort = str(raw_effort)
                else:
                    req_effort = effort
                sys_prompt, user_prompt = _messages_to_prompts(messages)
                if is_agy_model(req_model):
                    res = run_agy_completion(
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        model=req_model,
                        effort=str(req_effort) if req_effort else None,
                        timeout_s=timeout_s,
                    )
                else:
                    res = run_claude_code_completion(
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        model=req_model,
                        claude_bin=claude_bin,
                        effort=str(req_effort) if req_effort else None,
                        timeout_s=timeout_s,
                    )
                self._send_json(200, build_openai_response(res))
            except Exception as exc:
                logger.exception("Claude Code bridge request failed")
                self._send_json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})

    return ThreadingHTTPServer((host, port), _Handler)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Loopback OpenAI-compatible bridge backed by local Claude Code CLI.")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=18765, help="Loopback bind port (default: 18765).")
    parser.add_argument("--default-model", default="fable", help="Default Claude Code model alias (default: fable).")
    parser.add_argument("--claude-bin", default=None, help="Optional explicit path to claude binary.")
    parser.add_argument(
        "--effort", default=None, help="Optional Claude Code --effort level (low/medium/high/xhigh/max)."
    )
    parser.add_argument("--timeout-s", type=float, default=360.0, help="Per-call subprocess timeout in seconds.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = create_server(
        host=args.host,
        port=args.port,
        default_model=args.default_model,
        claude_bin=args.claude_bin,
        effort=args.effort,
        timeout_s=args.timeout_s,
    )
    logger.info(
        "Serving Claude Code OpenAI bridge on http://%s:%d/v1 (default_model=%s, claude_bin=%s)",
        args.host,
        args.port,
        args.default_model,
        resolve_claude_bin(args.claude_bin),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
