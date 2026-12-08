#!/usr/bin/env python
"""Inkling-2-Mini native tool-calling parser, prompt canonicalizer, in-process backend, and OpenAI HTTP server."""

from __future__ import annotations

import argparse
import asyncio
import copy
import gc
import inspect
import json
import logging
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import torch

from halo.data.conversation import parse_tool_call_arguments
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration
from scripts.environments.inference.local_hf_generator import load_local_hf_model_and_tokenizer

logger = logging.getLogger(__name__)

# Inkling-2-Mini stop tokens: <|content_model_end_sampling|> (200006) and <|endoftext|> (199999).
# Never include <|end_message|> (200010), which terminates individual thinking/text/tool blocks within a turn.
INKLING2_EOS_TOKEN_IDS: tuple[int, ...] = (200006, 199999)
_INKLING2_END_MESSAGE_TOKEN = "<|end_message|>"
_INKLING2_END_MESSAGE_TOKEN_ID = 200010

_THINKING_BLOCK_RE = re.compile(
    r"(?:<\|message_model\|>[^<]*)?<\|content_thinking\|>(.*?)"
    r"(?=<\|end_message\|>|<\|content_model_end_sampling\|>|<\|endoftext\|>|$)",
    re.DOTALL,
)
_CONTENT_BLOCK_RE = re.compile(
    r"(?:<\|message_model\|>[^<]*)?<\|content_(?:text|tool_error|invoke_tool_text)\|>(.*?)"
    r"(?=<\|end_message\|>|<\|content_model_end_sampling\|>|<\|endoftext\|>|$)",
    re.DOTALL,
)
_TOOL_CALL_BLOCK_RE = re.compile(
    r"(?:<\|message_model\|>([^<]*))?<\|content_invoke_tool_json\|>(.*?)"
    r"(?=<\|end_message\|>|<\|content_model_end_sampling\|>|<\|endoftext\|>|$)",
    re.DOTALL,
)


@dataclass
class ParsedInkling2Turn:
    """Structured representation of a parsed Inkling-2-Mini assistant turn."""

    reasoning_content: str | None
    content: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str
    raw_text: str
    malformed_tool_calls: int = 0
    had_unclosed_thinking: bool = False


def _to_plain_obj(value: Any) -> Any:
    """Recursively convert mappings, sequences, and Pydantic-like objects into deep-copied plain Python objects."""
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _to_plain_obj(model_dump())
    if isinstance(value, Mapping):
        return {k: _to_plain_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain_obj(v) for v in value]
    if isinstance(value, tuple):
        return [_to_plain_obj(v) for v in value]
    return copy.deepcopy(value)


def _normalize_tool_content(content: Any) -> str:
    """Ensure a tool-role message carries string content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if all(
            isinstance(part, Mapping) and part.get("type") == "text" and isinstance(part.get("text"), str)
            for part in content
        ):
            return "".join(part["text"] for part in content)
        return json.dumps(content, ensure_ascii=False)
    if isinstance(content, Mapping):
        return json.dumps(dict(content), ensure_ascii=False)
    return str(content)


def _normalize_single_tool_call(call: Any) -> dict[str, Any]:
    """Ensure a single tool call has OpenAI nested ``function`` shape and a parsed ``dict`` for ``arguments``."""
    plain = _to_plain_obj(call)
    if not isinstance(plain, dict):
        return {
            "id": f"call_0_{uuid4().hex[:8]}",
            "type": "function",
            "function": {"name": "unknown_tool", "arguments": {"_raw": str(plain)}},
        }

    if isinstance(plain.get("function"), dict):
        tc = plain
        fn = tc["function"]
    else:
        fn = {
            "name": plain.get("name", "unknown_tool"),
            "arguments": plain.get("arguments", {}),
        }
        tc = {
            "id": plain.get("id") or f"call_0_{uuid4().hex[:8]}",
            "type": plain.get("type") or "function",
            "function": fn,
        }

    raw_name = fn.get("name")
    fn["name"] = raw_name if isinstance(raw_name, str) and raw_name else str(raw_name or "unknown_tool")

    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            parsed_msgs = parse_tool_call_arguments([{"role": "assistant", "tool_calls": [tc]}])
            tc = parsed_msgs[0]["tool_calls"][0]
            fn = tc["function"]
            args = fn.get("arguments")
        except ValueError:
            stripped = args.strip()
            fn["arguments"] = {"_raw": args} if stripped else {}
            args = fn["arguments"]

    if args is None:
        fn["arguments"] = {}
    elif not isinstance(args, dict):
        fn["arguments"] = {"_raw": args}

    return tc


def canonicalize_messages_for_inkling2(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deep-copy and canonicalize OpenAI-format messages for Inkling-2-Mini's Jinja chat template.

    Guarantees:
    - Input messages are never mutated.
    - Historical ``tool_calls[i]["function"]["arguments"]`` are parsed into ``dict`` via
      :func:`halo.data.conversation.parse_tool_call_arguments`, falling back gracefully on malformed JSON strings.
    - Assistant ``thinking`` is copied to ``reasoning_content`` whenever ``reasoning_content`` is absent/None and
      ``thinking`` is non-empty.
    - Tool-role messages always carry string ``content`` and preserve ``name`` and ``tool_call_id``.
    """
    canonical: list[dict[str, Any]] = []
    for raw_msg in messages:
        msg = _to_plain_obj(raw_msg)
        if not isinstance(msg, dict):
            raise TypeError(f"Expected message mapping, got {type(raw_msg).__name__}")

        role = msg.get("role")
        if role == "assistant":
            thinking = msg.get("thinking")
            if not msg.get("reasoning_content") and isinstance(thinking, str) and thinking:
                msg["reasoning_content"] = thinking
            if msg.get("content") is None:
                msg["content"] = ""
        elif role == "tool":
            msg["content"] = _normalize_tool_content(msg.get("content"))

        canonical.append(msg)

    # Fast path: run Halo's shared wire-argument parser across the full conversation.
    try:
        parsed_conv = parse_tool_call_arguments(canonical)
        if isinstance(parsed_conv, list):
            canonical = parsed_conv
    except ValueError:
        # At least one historical tool call holds malformed/non-object JSON; normalize individually below.
        pass

    for msg in canonical:
        raw_calls = msg.get("tool_calls")
        if isinstance(raw_calls, list) and raw_calls:
            msg["tool_calls"] = [_normalize_single_tool_call(call) for call in raw_calls]

    return canonical


def render_inkling2_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    reasoning_effort: str | float | None = "low",
) -> str:
    """Canonicalize messages and render an Inkling-2-Mini generation prompt via ``tokenizer.apply_chat_template``."""
    canon = canonicalize_messages_for_inkling2(messages)
    apply_fn = tokenizer.apply_chat_template
    full_kwargs: dict[str, Any] = {
        "tools": list(tools) if tools else None,
        "tokenize": False,
        "add_generation_prompt": True,
        "reasoning_effort": reasoning_effort,
    }

    try:
        sig = inspect.signature(apply_fn)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not has_var_kw:
            accepted = set(sig.parameters)
            filtered_kwargs = {k: v for k, v in full_kwargs.items() if k in accepted}
            return str(apply_fn(canon, **filtered_kwargs))

    try:
        return str(apply_fn(canon, **full_kwargs))
    except TypeError as first_err:
        if "unexpected keyword argument" not in str(first_err):
            raise
        for drop_keys in (("reasoning_effort",), ("tools",), ("tools", "reasoning_effort")):
            reduced = {k: v for k, v in full_kwargs.items() if k not in drop_keys}
            try:
                return str(apply_fn(canon, **reduced))
            except TypeError as retry_err:
                if "unexpected keyword argument" not in str(retry_err):
                    raise
        raise


def parse_inkling2_turn(
    raw_text: str,
    *,
    completion_tokens: int,
    max_tokens: int,
    hit_eos: bool,
) -> ParsedInkling2Turn:
    """Parse an Inkling-2-Mini raw completion into reasoning, visible text, OpenAI tool calls, and finish reason."""
    thinking_parts: list[str] = []
    had_unclosed_thinking = False
    for match in _THINKING_BLOCK_RE.finditer(raw_text):
        thinking_parts.append(match.group(1))
        if not raw_text.startswith(_INKLING2_END_MESSAGE_TOKEN, match.end()):
            had_unclosed_thinking = True

    reasoning_joined = "".join(thinking_parts)
    reasoning_content: str | None = reasoning_joined if reasoning_joined else None

    content = "".join(match.group(1) for match in _CONTENT_BLOCK_RE.finditer(raw_text))

    tool_calls: list[dict[str, Any]] = []
    malformed_tool_calls = 0
    for idx, match in enumerate(_TOOL_CALL_BLOCK_RE.finditer(raw_text)):
        header_name = (match.group(1) or "").strip()
        payload = match.group(2)

        parsed_obj: Any = None
        json_ok = False
        try:
            parsed_obj = json.loads(payload)
            json_ok = (
                isinstance(parsed_obj, dict) and isinstance(parsed_obj.get("name"), str) and bool(parsed_obj["name"])
            )
        except json.JSONDecodeError:
            json_ok = False

        if json_ok:
            fn_name = parsed_obj["name"]
            if "args" in parsed_obj:
                raw_args = parsed_obj["args"]
            elif "arguments" in parsed_obj:
                raw_args = parsed_obj["arguments"]
            else:
                raw_args = {}

            if raw_args is None:
                args_json = "{}"
            elif isinstance(raw_args, dict):
                args_json = json.dumps(raw_args, ensure_ascii=False)
            elif isinstance(raw_args, str):
                args_json = raw_args
            else:
                args_json = json.dumps(raw_args, ensure_ascii=False)
        else:
            malformed_tool_calls += 1
            fn_name = header_name if header_name else "unknown_tool"
            args_json = payload

        tool_calls.append(
            {
                "id": f"call_{idx}_{uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": args_json,
                },
            }
        )

    if completion_tokens >= max_tokens and not hit_eos:
        finish_reason = "length"
    elif tool_calls:
        finish_reason = "tool_calls"
    else:
        finish_reason = "stop"

    return ParsedInkling2Turn(
        reasoning_content=reasoning_content,
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        raw_text=raw_text,
        malformed_tool_calls=malformed_tool_calls,
        had_unclosed_thinking=had_unclosed_thinking,
    )


def _resolve_end_message_token_id(tokenizer: Any) -> int:
    """Resolve ``<|end_message|>`` token id from tokenizer vocab, falling back to Inkling-2's 200010."""
    convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert_fn):
        try:
            tid = convert_fn(_INKLING2_END_MESSAGE_TOKEN)
            unk = getattr(tokenizer, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                return tid
        except Exception:
            pass
    return _INKLING2_END_MESSAGE_TOKEN_ID


def _resolve_eos_token_ids(tokenizer: Any, stop_token_ids: Sequence[int] | None = None) -> list[int]:
    """Build stop token ID list anchored on ``INKLING2_EOS_TOKEN_IDS`` while strictly excluding ``<|end_message|>``."""
    end_message_id = _resolve_end_message_token_id(tokenizer)
    eos_ids: list[int] = list(INKLING2_EOS_TOKEN_IDS)

    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        if tok_eos not in eos_ids:
            eos_ids.append(tok_eos)
    elif isinstance(tok_eos, Sequence) and not isinstance(tok_eos, (str, bytes)):
        for tid in tok_eos:
            if isinstance(tid, int) and tid not in eos_ids:
                eos_ids.append(tid)

    if stop_token_ids:
        for tid in stop_token_ids:
            tid_int = int(tid)
            if tid_int not in eos_ids:
                eos_ids.append(tid_int)

    return [tid for tid in eos_ids if tid != end_message_id]


def _resolve_model_device(model: Any, fallback_device: str) -> torch.device:
    """Infer execution device from loaded model parameters/device attribute, falling back cleanly."""
    model_device = getattr(model, "device", None)
    if isinstance(model_device, torch.device):
        return model_device
    if isinstance(model_device, str):
        return torch.device(model_device)
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        try:
            first_param = next(iter(params_fn()))
            return first_param.device
        except StopIteration:
            pass
    if str(fallback_device).startswith("cuda") and torch.cuda.is_available():
        return torch.device(fallback_device)
    return torch.device("cpu")


def _filter_generate_kwargs(generate_fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter ``model.generate`` kwargs only when ``generate`` has a closed signature without ``**kwargs``."""
    try:
        sig = inspect.signature(generate_fn)
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    accepted = set(sig.parameters)
    return {k: v for k, v in kwargs.items() if k in accepted}


class InProcessInkling2ToolBackend:
    """In-process Inkling-2-Mini tool-calling backend compatible with ``episode_loop.play_episode`` and HTTP serving."""

    def __init__(
        self,
        model_id: str = "",
        *,
        revision: str | None = None,
        adapter_path: str | None = None,
        merge_adapter: bool = True,
        merge_mode: str = "rtn",
        sr_seed: int = 42,
        dtype_name: str = "bfloat16",
        device: str = "cuda",
        fast_decode: str = "triton_gather_mm",
        loop_cd_alpha: float = 0.0,
        tools: Sequence[Mapping[str, Any]] | None = None,
        default_reasoning_effort: str | float | None = "low",
        served_model_name: str | None = None,
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.adapter_path = adapter_path
        self.merge_adapter = merge_adapter
        self.merge_mode = merge_mode
        self.sr_seed = sr_seed
        self.dtype_name = dtype_name
        self.device = device
        self.fast_decode = fast_decode
        self.loop_cd_alpha = loop_cd_alpha
        self.tools: list[dict[str, Any]] | None = [dict(t) for t in tools] if tools else None
        self.default_reasoning_effort = default_reasoning_effort
        self.served_model_name = served_model_name or adapter_path or model_id or "inkling2-mini"
        self.model = model
        self.tokenizer = tokenizer
        self._lock = threading.Lock()

    def ensure_loaded(self) -> tuple[Any, Any]:
        """Lazily load model and tokenizer if not already present."""
        if self.model is not None and self.tokenizer is not None:
            return self.model, self.tokenizer
        with self._lock:
            if self.model is None or self.tokenizer is None:
                if not self.model_id and not self.adapter_path:
                    raise ValueError(
                        "InProcessInkling2ToolBackend requires model_id, adapter_path, or preloaded model/tokenizer"
                    )
                logger.info(
                    "Loading Inkling-2-Mini backend (model_id=%r, adapter_path=%r, merge_adapter=%s, fast_decode=%r)",
                    self.model_id,
                    self.adapter_path,
                    self.merge_adapter,
                    self.fast_decode,
                )
                self.model, self.tokenizer = load_local_hf_model_and_tokenizer(
                    self.model_id,
                    revision=self.revision,
                    adapter_path=self.adapter_path,
                    merge_adapter=self.merge_adapter,
                    merge_mode=self.merge_mode,
                    sr_seed=self.sr_seed,
                    dtype_name=self.dtype_name,
                    device=self.device,
                    fast_decode=self.fast_decode,
                    loop_cd_alpha=self.loop_cd_alpha,
                )
        return self.model, self.tokenizer

    def load(self) -> tuple[Any, Any]:
        """Eagerly load model and tokenizer."""
        return self.ensure_loaded()

    def set_tools(self, tools: Sequence[Mapping[str, Any]] | None) -> None:
        """Update the default tool schemas used by subsequent ``generate_turn`` / ``request_turn`` calls."""
        self.tools = [dict(t) for t in tools] if tools else None

    def detokenize(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs without stripping Inkling-2 special tokens."""
        _, tokenizer = self.ensure_loaded()
        return str(tokenizer.decode([int(t) for t in token_ids], skip_special_tokens=False))

    def _encode_prompt(self, tokenizer: Any, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        except TypeError:
            enc = tokenizer(prompt, return_tensors="pt")
        input_ids = enc["input_ids"]
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        attention_mask = enc.get("attention_mask") if isinstance(enc, Mapping) else None
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        elif not isinstance(attention_mask, torch.Tensor):
            attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        if attention_mask.ndim == 1:
            attention_mask = attention_mask.unsqueeze(0)
        return input_ids, attention_mask

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        reasoning_effort: str | float | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        stop_token_ids: Sequence[int] | None = None,
        capture_token_ids: bool = False,
    ) -> tuple[ParsedInkling2Turn, dict[str, Any]]:
        """Run a single synchronous HF ``model.generate`` turn with ``DynamicCache`` and parse Inkling-2 output."""
        if int(max_tokens) <= 0:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")

        model, tokenizer = self.ensure_loaded()
        effective_tools = list(tools) if tools is not None else self.tools
        effective_effort = reasoning_effort if reasoning_effort is not None else self.default_reasoning_effort
        prompt = render_inkling2_prompt(
            tokenizer,
            messages,
            tools=effective_tools,
            reasoning_effort=effective_effort,
        )

        input_ids, attention_mask = self._encode_prompt(tokenizer, prompt)
        prompt_len = int(input_ids.shape[1])
        prompt_token_ids = [int(t) for t in input_ids[0].tolist()]

        eos_ids = _resolve_eos_token_ids(tokenizer, stop_token_ids=stop_token_ids)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_ids[-1] if eos_ids else INKLING2_EOS_TOKEN_IDS[-1]

        do_sample = bool(temperature is not None and float(temperature) > 0.0)
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_tokens),
            "use_cache": True,
            "cache_implementation": "dynamic",
            "eos_token_id": eos_ids,
            "pad_token_id": int(pad_id),
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            if top_p is not None and float(top_p) < 1.0:
                gen_kwargs["top_p"] = float(top_p)
            if top_k is not None and int(top_k) > 0:
                gen_kwargs["top_k"] = int(top_k)
            if min_p is not None and float(min_p) > 0.0:
                gen_kwargs["min_p"] = float(min_p)
        if repetition_penalty is not None and float(repetition_penalty) != 1.0:
            gen_kwargs["repetition_penalty"] = float(repetition_penalty)

        t0 = time.perf_counter()
        with self._lock:
            exec_device = _resolve_model_device(model, self.device)
            gen_kwargs["input_ids"] = input_ids.to(exec_device)
            gen_kwargs["attention_mask"] = attention_mask.to(exec_device)
            call_kwargs = _filter_generate_kwargs(model.generate, gen_kwargs)
            with torch.inference_mode():
                out = model.generate(**call_kwargs)
        elapsed_s = time.perf_counter() - t0

        sequences = out.sequences if hasattr(out, "sequences") else out
        seq = sequences[0]
        gen_ids = [int(t) for t in seq[prompt_len:].tolist()]

        eos_set = set(eos_ids)
        hit_eos = False
        for idx, tid in enumerate(gen_ids):
            if tid in eos_set:
                hit_eos = True
                gen_ids = gen_ids[: idx + 1]
                break

        completion_tokens = len(gen_ids)
        raw_text = str(tokenizer.decode(gen_ids, skip_special_tokens=False))
        parsed = parse_inkling2_turn(
            raw_text,
            completion_tokens=completion_tokens,
            max_tokens=int(max_tokens),
            hit_eos=hit_eos,
        )
        meta: dict[str, Any] = {
            "prompt_tokens": prompt_len,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_len + completion_tokens,
            "hit_eos": hit_eos,
            "eos_token_ids": list(eos_ids),
            "elapsed_s": elapsed_s,
            "prompt": prompt,
            "token_ids": gen_ids if capture_token_ids else None,
            "prompt_token_ids": prompt_token_ids if capture_token_ids else None,
            "generated_token_ids": gen_ids,
            "raw_prompt_token_ids": prompt_token_ids,
        }
        return parsed, meta

    async def request_turn(
        self,
        messages: Sequence[Mapping[str, Any]],
        config: RolloutConfig,
        effort: EpisodeEffort | None = None,
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> TurnGeneration:
        """Async ``episode_loop.play_episode`` turn callback returning a Halo :class:`TurnGeneration`."""
        effective_effort: str | float | None = None
        if effort is not None and effort.level is not None:
            effective_effort = effort.level
        elif config.chat_template_kwargs and "reasoning_effort" in config.chat_template_kwargs:
            effective_effort = config.chat_template_kwargs["reasoning_effort"]
        else:
            effective_effort = self.default_reasoning_effort

        parsed, meta = await asyncio.to_thread(
            self.generate_turn,
            messages,
            tools=tools,
            reasoning_effort=effective_effort,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            min_p=config.min_p,
            repetition_penalty=config.repetition_penalty,
            stop_token_ids=config.stop_token_ids,
            capture_token_ids=config.capture_token_ids,
        )
        return TurnGeneration(
            text=parsed.content,
            tool_calls=parsed.tool_calls,
            reasoning=parsed.reasoning_content or "",
            tokens=int(meta["completion_tokens"]),
            finish_reason=parsed.finish_reason,
            token_ids=meta["token_ids"] if config.capture_token_ids else None,
            prompt_token_ids=meta["prompt_token_ids"] if config.capture_token_ids else None,
        )

    def close(self) -> None:
        """Release model references and free CUDA memory."""
        with self._lock:
            model = self.model
            self.model = None
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> InProcessInkling2ToolBackend:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _build_chat_completion_response(
    parsed: ParsedInkling2Turn,
    meta: Mapping[str, Any],
    *,
    model_name: str,
    include_token_ids: bool = False,
) -> dict[str, Any]:
    """Serialize a parsed turn into an OpenAI ``/v1/chat/completions`` JSON response."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": parsed.content,
    }
    if parsed.reasoning_content is not None:
        message["reasoning_content"] = parsed.reasoning_content
    if parsed.tool_calls:
        message["tool_calls"] = parsed.tool_calls

    choice: dict[str, Any] = {
        "index": 0,
        "message": message,
        "finish_reason": parsed.finish_reason,
    }
    if include_token_ids:
        gen_ids = meta.get("generated_token_ids") or []
        choice["logprobs"] = {
            "content": [{"token": f"token_id:{tid}", "logprob": 0.0, "top_logprobs": []} for tid in gen_ids]
        }

    response: dict[str, Any] = {
        "id": f"chatcmpl-{uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [choice],
        "usage": {
            "prompt_tokens": int(meta["prompt_tokens"]),
            "completion_tokens": int(meta["completion_tokens"]),
            "total_tokens": int(meta["total_tokens"]),
        },
    }
    if include_token_ids:
        response["prompt_token_ids"] = meta.get("raw_prompt_token_ids") or []
    return response


def build_openai_app(
    backend: InProcessInkling2ToolBackend,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a localhost OpenAI-compatible ``ThreadingHTTPServer`` backed by ``backend``."""

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.debug("HTTP %s - " + format, self.address_string(), *args)

        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any] | None:
            length_header = self.headers.get("Content-Length")
            try:
                length = int(length_header) if length_header is not None else 0
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid Content-Length header"}})
                return None
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON body: {exc}"}})
                return None
            if not isinstance(data, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Request body must be a JSON object"}})
                return None
            return data

        def do_GET(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "model": backend.served_model_name})
                return
            if path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [{"id": backend.served_model_name, "object": "model", "owned_by": "local"}],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})

        def do_POST(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path.rstrip("/") or "/"
            body = self._read_json_body()
            if body is None:
                return

            if path == "/detokenize":
                tokens = body.get("tokens")
                if not isinstance(tokens, list):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "'tokens' must be a list of ints"}})
                    return
                try:
                    text = backend.detokenize(tokens)
                except Exception as exc:
                    logger.exception("detokenize failed")
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                    return
                self._send_json(HTTPStatus.OK, {"prompt": text})
                return

            if path == "/v1/chat/completions":
                messages = body.get("messages")
                if not isinstance(messages, list):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": {"message": "'messages' must be a list of message objects"}},
                    )
                    return
                tools = body.get("tools")
                if tools is not None and not isinstance(tools, list):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "'tools' must be a list or null"}})
                    return

                chat_template_kwargs = body.get("chat_template_kwargs")
                effort = body.get("reasoning_effort")
                if effort is None and isinstance(chat_template_kwargs, Mapping):
                    effort = chat_template_kwargs.get("reasoning_effort")

                max_tokens = body.get("max_tokens")
                if max_tokens is None:
                    max_tokens = body.get("max_completion_tokens", 2048)

                temperature = body.get("temperature", 0.0)
                if temperature is None:
                    temperature = 0.0
                top_p = body.get("top_p", 1.0)
                if top_p is None:
                    top_p = 1.0
                top_k = body.get("top_k")
                min_p = body.get("min_p")
                repetition_penalty = body.get("repetition_penalty")
                stop_token_ids = body.get("stop_token_ids")
                include_token_ids = bool(body.get("return_token_ids") or body.get("logprobs"))

                try:
                    parsed, meta = backend.generate_turn(
                        messages,
                        tools=tools,
                        reasoning_effort=effort,
                        max_tokens=int(max_tokens),
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k) if top_k is not None else None,
                        min_p=float(min_p) if min_p is not None else None,
                        repetition_penalty=float(repetition_penalty) if repetition_penalty is not None else None,
                        stop_token_ids=stop_token_ids,
                        capture_token_ids=include_token_ids,
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
                    return
                except Exception as exc:
                    logger.exception("chat completion generation failed")
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                    return

                model_name = str(body.get("model") or backend.served_model_name)
                payload = _build_chat_completion_response(
                    parsed,
                    meta,
                    model_name=model_name,
                    include_token_ids=include_token_ids,
                )
                self._send_json(HTTPStatus.OK, payload)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})

    server = ThreadingHTTPServer((host, port), _Handler)
    server.daemon_threads = True
    return server


def serve_http(
    backend: InProcessInkling2ToolBackend,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Eagerly load the backend and serve the localhost OpenAI-compatible HTTP API until interrupted."""
    backend.ensure_loaded()
    server = build_openai_app(backend, host=host, port=port)
    bound_host, bound_port = server.server_address[:2]
    logger.info(
        "Serving Inkling-2-Mini OpenAI endpoint at http://%s:%s/v1 (model=%s)",
        bound_host,
        bound_port,
        backend.served_model_name,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down Inkling-2-Mini OpenAI server.")
    finally:
        server.server_close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve Inkling-2-Mini over a localhost OpenAI-compatible HTTP API.")
    parser.add_argument(
        "--model_id", default="thinkingmachines/Inkling-2-Mini", help="Base HF model ID or local path."
    )
    parser.add_argument("--revision", default=None, help="Optional HF model revision.")
    parser.add_argument("--adapter_path", default=None, help="Optional PEFT adapter directory.")
    parser.add_argument("--no_merge_adapter", action="store_true", help="Do not merge PEFT adapter into base weights.")
    parser.add_argument("--merge_mode", default="rtn", help="Adapter merge mode (rtn, m8_fast, sr).")
    parser.add_argument("--dtype", default="bfloat16", help="Model dtype name (default: bfloat16).")
    parser.add_argument("--device", default="cuda", help="Target device (default: cuda).")
    parser.add_argument("--fast_decode", default="triton_gather_mm", help="Fast decode mode.")
    parser.add_argument("--reasoning_effort", default="low", help="Default reasoning effort level.")
    parser.add_argument("--served_model_name", default=None, help="Model name reported by /health and /v1/models.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    backend = InProcessInkling2ToolBackend(
        model_id=args.model_id,
        revision=args.revision,
        adapter_path=args.adapter_path,
        merge_adapter=not args.no_merge_adapter,
        merge_mode=args.merge_mode,
        dtype_name=args.dtype,
        device=args.device,
        fast_decode=args.fast_decode,
        default_reasoning_effort=args.reasoning_effort,
        served_model_name=args.served_model_name,
    )
    try:
        serve_http(backend, host=args.host, port=args.port)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
