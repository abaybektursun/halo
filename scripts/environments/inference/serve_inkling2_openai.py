#!/usr/bin/env python
"""Inkling-2-Mini native tool-calling parser, prompt canonicalizer, in-process backend, and OpenAI HTTP server."""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import copy
import gc
import inspect
import json
import logging
import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import torch
from transformers import Cache, LogitsProcessor, LogitsProcessorList

from halo.data.conversation import parse_tool_call_arguments
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration
from halo.environments.tasks.kernelforge.option_a_loader import (
    load_inkling2_option_a,
    restore_option_a_fp32_down_proj,
)
from halo.models.inkling2_prefix_cache import ZeroCopyPrefixStaticCache, get_static_cache_full_capacity
from scripts.environments.inference.fast_inkling2_decode import (
    _resolve_single_special_token_id,
    build_compile_decode_config,
    build_unclosed_fence_eos_processor,
    enable_fast_inkling2_decode,
    validate_compile_decode_mode,
)
from scripts.environments.inference.local_hf_generator import (
    ThinkCapTransitionProcessor,
    _eager_prefill_only,
    _GenerationTimingProcessor,
    load_local_hf_model_and_tokenizer,
)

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


class CompileFallbackError(RuntimeError):
    """Raised when compiled StaticCache decode would silently fall back to uncompiled eager execution."""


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


def _normalize_compile_decode_mode(mode: str | None) -> str:
    """Normalize optional compile decode mode, accepting ``'none'``/``None``/``''`` or valid HF compile modes."""
    if mode is None:
        return "none"
    norm = str(mode).strip()
    if not norm or norm.lower() == "none":
        return "none"
    validated = validate_compile_decode_mode(norm)
    return validated if validated is not None else "none"


def _extract_output_cache(outputs: Any) -> Any | None:
    """Extract KV/conv cache from ``model.generate`` outputs, preferring HF v5 ``.cache`` over ``.past_key_values``."""
    if outputs is None or isinstance(outputs, torch.Tensor):
        return None
    cache = getattr(outputs, "cache", None)
    if cache is not None:
        return cache
    return getattr(outputs, "past_key_values", None)


def _get_cache_seq_length(cache: Any) -> int | None:
    """Return cached sequence length for ``DynamicCache``/``StaticCache``/legacy tuple caches, or ``None``."""
    if cache is None:
        return None
    get_seq_len = getattr(cache, "get_seq_length", None)
    if callable(get_seq_len):
        try:
            length = int(get_seq_len())
            return length if length >= 0 else None
        except Exception:
            pass
    key_cache = getattr(cache, "key_cache", None)
    if isinstance(key_cache, Sequence) and key_cache:
        first_k = key_cache[0]
        if torch.is_tensor(first_k) and first_k.ndim >= 3:
            return int(first_k.shape[-2])
    if isinstance(cache, tuple) and cache:
        first_entry = cache[0]
        if (
            isinstance(first_entry, tuple)
            and first_entry
            and torch.is_tensor(first_entry[0])
            and first_entry[0].ndim >= 3
        ):
            return int(first_entry[0].shape[-2])
    return None


def _get_static_cache_max_len(cache: Any) -> int | None:
    """Return full-attention static capacity when ``cache`` is a ``StaticCache`` (ignoring sliding-window caps)."""
    return get_static_cache_full_capacity(cache)


def _clone_state_container(val: Any) -> Any:
    """Deep-clone nested tensor/dict/list state containers (e.g. Inkling-2 ``conv_states`` / ``recurrent_states``)."""
    if val is None:
        return None
    if torch.is_tensor(val):
        return val.detach().clone()
    if isinstance(val, dict):
        return {k: _clone_state_container(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clone_state_container(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_clone_state_container(v) for v in val)
    return copy.deepcopy(val)


def _clone_kv_cache(cache: Any) -> Any:
    """Clone a KV/conv cache safely without sharing mutable tensors or dicts with the cached snapshot."""
    if cache is None:
        return None
    layers = getattr(cache, "layers", None)
    if isinstance(layers, list):
        cloned = copy.copy(cache)
        new_layers: list[Any] = []
        for layer in layers:
            new_layer = copy.copy(layer)
            for tensor_attr in ("keys", "values", "cumulative_length", "_sliding_window_tensor"):
                val = getattr(layer, tensor_attr, None)
                if torch.is_tensor(val):
                    setattr(new_layer, tensor_attr, val.detach().clone())
            for state_attr in ("conv_states", "recurrent_states"):
                state = getattr(layer, state_attr, None)
                if state is not None:
                    setattr(new_layer, state_attr, _clone_state_container(state))
            for meta_dict_attr in (
                "is_conv_states_initialized",
                "is_recurrent_states_initialized",
                "has_previous_state",
                "conv_kernel_size",
            ):
                meta_dict = getattr(layer, meta_dict_attr, None)
                if isinstance(meta_dict, dict):
                    setattr(new_layer, meta_dict_attr, dict(meta_dict))
            new_layers.append(new_layer)
        cloned.layers = new_layers
        return cloned
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        cloned = copy.copy(cache)
        for attr in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
            val = getattr(cache, attr, None)
            if val is not None:
                setattr(cloned, attr, _clone_state_container(val))
        return cloned
    if isinstance(cache, (tuple, dict, list)) or torch.is_tensor(cache):
        return _clone_state_container(cache)
    return copy.deepcopy(cache)


def _select_state_container_row(val: Any, idx: torch.Tensor) -> Any:
    if val is None:
        return None
    if torch.is_tensor(val) and val.numel() > 0:
        return val.index_select(0, idx.to(val.device)).detach().clone()
    if isinstance(val, dict):
        return {k: _select_state_container_row(v, idx) for k, v in val.items()}
    if isinstance(val, list):
        return [_select_state_container_row(v, idx) for v in val]
    if isinstance(val, tuple):
        return tuple(_select_state_container_row(v, idx) for v in val)
    return copy.deepcopy(val)


def _select_cache_row(cache: Any, row_idx: int) -> Any | None:
    """Slice a single batch row ``row_idx`` (as batch size 1) from a batched KV/conv cache, or return ``None``."""
    if cache is None:
        return None
    idx = torch.tensor([int(row_idx)], dtype=torch.long)
    try:
        layers = getattr(cache, "layers", None)
        if isinstance(layers, list):
            cloned = copy.copy(cache)
            new_layers: list[Any] = []
            for layer in layers:
                new_layer = copy.copy(layer)
                for tensor_attr in ("keys", "values"):
                    val = getattr(layer, tensor_attr, None)
                    if torch.is_tensor(val) and val.numel() > 0:
                        setattr(new_layer, tensor_attr, val.index_select(0, idx.to(val.device)).detach().clone())
                for scalar_attr in ("cumulative_length", "_sliding_window_tensor"):
                    val = getattr(layer, scalar_attr, None)
                    if torch.is_tensor(val):
                        setattr(new_layer, scalar_attr, val.detach().clone())
                for state_attr in ("conv_states", "recurrent_states"):
                    state = getattr(layer, state_attr, None)
                    if state is not None:
                        setattr(new_layer, state_attr, _select_state_container_row(state, idx))
                for meta_dict_attr in (
                    "is_conv_states_initialized",
                    "is_recurrent_states_initialized",
                    "has_previous_state",
                    "conv_kernel_size",
                ):
                    meta_dict = getattr(layer, meta_dict_attr, None)
                    if isinstance(meta_dict, dict):
                        setattr(new_layer, meta_dict_attr, dict(meta_dict))
                new_layers.append(new_layer)
            cloned.layers = new_layers
            return cloned
        if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
            cloned = copy.copy(cache)
            for attr in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
                val = getattr(cache, attr, None)
                if val is not None:
                    setattr(cloned, attr, _select_state_container_row(val, idx))
            return cloned
        if isinstance(cache, tuple):
            return _select_state_container_row(cache, idx)
    except Exception:
        return None
    return None


def _resolve_generate_cache_kwarg(model: Any) -> str:
    """Choose ``'cache'`` for HF v5 models declaring ``forward(..., cache=...)``, else ``'past_key_values'``."""
    target = model
    if hasattr(target, "get_base_model") and callable(target.get_base_model):
        with contextlib.suppress(Exception):
            target = target.get_base_model()
    elif hasattr(target, "peft_config") and hasattr(target, "base_model"):
        base = target.base_model
        target = getattr(base, "model", base)
    forward_fn = getattr(target, "forward", None)
    if callable(forward_fn):
        try:
            params = inspect.signature(forward_fn).parameters
            if "cache" in params:
                return "cache"
            if "past_key_values" in params:
                return "past_key_values"
        except (TypeError, ValueError):
            pass
    return "past_key_values"


def _maybe_enable_fast_decode_for_preloaded(model: Any, fast_decode: str) -> None:
    """Apply Inkling-2 fast decode patches to a preloaded Inkling-2 model if not already patched."""
    if model is None or getattr(model, "_preserve_fast_experts", False):
        return
    base_cfg = getattr(getattr(model, "base_model", model), "config", getattr(model, "config", None))
    if base_cfg is None:
        return
    model_types: set[str] = set()
    for cfg in (base_cfg, getattr(base_cfg, "text_config", None)):
        mt = getattr(cfg, "model_type", None)
        if isinstance(mt, str):
            model_types.add(mt)
    if not (model_types & {"inkling2", "inkling2_loop", "inkling2_loop_text"}):
        return
    try:
        enable_fast_inkling2_decode(model, mode=fast_decode)
    except Exception as exc:
        logger.warning("Fast decode setup skipped on preloaded model: %s", exc)


@dataclass
class _SessionCacheEntry:
    token_ids: tuple[int, ...]
    cache_state: Any


class SessionPrefixCache:
    """Thread-safe bounded LRU cache storing per-session ``(token_ids, past_key_values_snapshot)``."""

    def __init__(self, *, max_sessions: int = 32) -> None:
        if int(max_sessions) < 1:
            raise ValueError(f"max_sessions must be >= 1, got {max_sessions}")
        self.max_sessions = int(max_sessions)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _SessionCacheEntry] = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    def get_matching_prefix(
        self,
        session_id: str,
        prompt_token_ids: Sequence[int],
        *,
        max_new_tokens: int = 0,
    ) -> tuple[Any, int] | None:
        """Return ``(cloned_cache, prefix_len)`` if ``prompt_token_ids`` strictly extends cached prefix, else ``None``."""
        with self._lock:
            entry = self._entries.get(session_id)
            if entry is None:
                self._misses += 1
                return None
            cached_len = len(entry.token_ids)
            prompt_len = len(prompt_token_ids)
            if cached_len <= 0 or prompt_len <= cached_len:
                self._misses += 1
                return None
            if tuple(int(t) for t in prompt_token_ids[:cached_len]) != entry.token_ids:
                self._misses += 1
                return None
            static_cap = _get_static_cache_max_len(entry.cache_state)
            if static_cap is not None and prompt_len + max(0, int(max_new_tokens)) > static_cap:
                self._misses += 1
                return None
            self._entries.move_to_end(session_id)
            self._hits += 1
            cloned = _clone_kv_cache(entry.cache_state)
            return cloned, cached_len

    def put(self, session_id: str, token_ids: Sequence[int], cache_state: Any) -> None:
        """Store a cloned KV/conv cache snapshot for ``session_id``, evicting the LRU session if full."""
        if not session_id or cache_state is None:
            return
        tok_tuple = tuple(int(t) for t in token_ids)
        if not tok_tuple:
            return
        cloned = _clone_kv_cache(cache_state)
        with self._lock:
            if session_id in self._entries:
                self._entries[session_id] = _SessionCacheEntry(token_ids=tok_tuple, cache_state=cloned)
                self._entries.move_to_end(session_id)
            else:
                self._entries[session_id] = _SessionCacheEntry(token_ids=tok_tuple, cache_state=cloned)
                while len(self._entries) > self.max_sessions:
                    self._entries.popitem(last=False)
                    self._evictions += 1

    def clear(self, session_id: str | None = None) -> int:
        """Clear a single ``session_id`` or all sessions; returns number of entries removed."""
        with self._lock:
            if session_id is None:
                count = len(self._entries)
                self._entries.clear()
                return count
            removed = self._entries.pop(session_id, None)
            return 1 if removed is not None else 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "sessions": len(self._entries),
                "max_sessions": self.max_sessions,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
                "evictions": self._evictions,
            }


@dataclass
class _PendingBatchRequest:
    prompt: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_token_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int | None
    min_p: float | None
    repetition_penalty: float | None
    eos_ids: list[int]
    pad_id: int
    capture_token_ids: bool
    session_id: str | None
    batch_key: tuple[Any, ...]
    submitted_at: float
    future: concurrent.futures.Future[tuple[ParsedInkling2Turn, dict[str, Any]]]


class MicroBatchScheduler:
    """Thread-safe micro-batching scheduler coalescing concurrent requests within ``batch_wait_ms``."""

    def __init__(
        self,
        execute_batch_fn: Callable[[list[_PendingBatchRequest]], None],
        *,
        max_batch_size: int = 8,
        batch_wait_ms: float = 25.0,
    ) -> None:
        self._execute_batch_fn = execute_batch_fn
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_wait_ms = max(0.0, float(batch_wait_ms))
        self._cond = threading.Condition()
        self._queue: deque[_PendingBatchRequest] = deque()
        self._closed = False
        self._worker: threading.Thread | None = None

    def _ensure_worker_locked(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="inkling2-microbatch-worker",
                daemon=True,
            )
            self._worker.start()

    def submit(
        self,
        req: _PendingBatchRequest,
    ) -> concurrent.futures.Future[tuple[ParsedInkling2Turn, dict[str, Any]]]:
        """Enqueue a request and return a Future resolved once its batch completes."""
        with self._cond:
            if self._closed:
                req.future.set_exception(RuntimeError("MicroBatchScheduler is closed"))
                return req.future
            self._ensure_worker_locked()
            self._queue.append(req)
            self._cond.notify_all()
        return req.future

    def _count_compatible_locked(self, key: tuple[Any, ...]) -> int:
        return sum(1 for item in self._queue if item.batch_key == key)

    def _pop_compatible_batch_locked(self) -> list[_PendingBatchRequest]:
        head = self._queue.popleft()
        batch = [head]
        if self.max_batch_size <= 1 or not self._queue:
            return batch
        remaining: deque[_PendingBatchRequest] = deque()
        while self._queue:
            item = self._queue.popleft()
            if len(batch) < self.max_batch_size and item.batch_key == head.batch_key:
                batch.append(item)
            else:
                remaining.append(item)
        self._queue = remaining
        return batch

    def _worker_loop(self) -> None:
        wait_s = self.batch_wait_ms / 1000.0
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue and self._closed:
                    return

                head = self._queue[0]
                if self.max_batch_size > 1 and wait_s > 0.0:
                    deadline = head.submitted_at + wait_s
                    while not self._closed:
                        if self._count_compatible_locked(head.batch_key) >= self.max_batch_size:
                            break
                        remaining_s = deadline - time.monotonic()
                        if remaining_s <= 0.0:
                            break
                        self._cond.wait(timeout=remaining_s)

                if not self._queue:
                    continue
                batch = self._pop_compatible_batch_locked()

            try:
                self._execute_batch_fn(batch)
            except Exception as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)

    def close(self) -> None:
        """Stop accepting requests, fail any unstarted queued futures, and join the worker thread."""
        with self._cond:
            self._closed = True
            while self._queue:
                pending = self._queue.popleft()
                if not pending.future.done():
                    pending.future.set_exception(RuntimeError("InProcessInkling2ToolBackend closed"))
            self._cond.notify_all()
            worker = self._worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=5.0)
        with self._cond:
            self._worker = None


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
        compile_decode_mode: str = "none",
        fail_on_compile_fallback: bool = False,
        max_cache_len: int = 8192,
        max_batch_size: int = 1,
        batch_wait_ms: float = 25.0,
        enable_prefix_cache: bool = False,
        max_prefix_sessions: int = 32,
        think_cap_tokens: int | None = None,
        guard_unclosed_fence: bool = False,
        mimimo_control_plane_path: str | None = None,
        use_option_a_loader: bool = False,
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.compile_decode_mode = _normalize_compile_decode_mode(compile_decode_mode)
        self.fail_on_compile_fallback = bool(fail_on_compile_fallback)
        if int(max_cache_len) <= 0:
            raise ValueError(f"max_cache_len must be >= 1, got {max_cache_len}")
        if int(max_batch_size) <= 0:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if float(batch_wait_ms) < 0.0:
            raise ValueError(f"batch_wait_ms must be >= 0, got {batch_wait_ms}")
        if think_cap_tokens is not None and int(think_cap_tokens) <= 0:
            raise ValueError(f"think_cap_tokens must be >= 1 or None, got {think_cap_tokens}")

        self.model_id = model_id
        self.revision = revision
        self.adapter_path = adapter_path
        self.active_adapter: str | None = adapter_path
        self.merge_adapter = merge_adapter
        self.merge_mode = merge_mode
        self.sr_seed = sr_seed
        self.dtype_name = dtype_name
        self.device = device
        self.fast_decode = fast_decode
        self.loop_cd_alpha = loop_cd_alpha
        self.tools: list[dict[str, Any]] | None = [dict(t) for t in tools] if tools else None
        self.default_reasoning_effort = default_reasoning_effort
        self._explicit_served_model_name = served_model_name
        self.served_model_name = served_model_name or adapter_path or model_id or "inkling2-mini"
        self.max_cache_len = int(max_cache_len)
        self.max_batch_size = int(max_batch_size)
        self.batch_wait_ms = float(batch_wait_ms)
        self.enable_prefix_cache = bool(enable_prefix_cache)
        self.think_cap_tokens: int | None = int(think_cap_tokens) if think_cap_tokens is not None else None
        self.guard_unclosed_fence: bool = bool(guard_unclosed_fence)
        self.mimimo_control_plane_path: str | None = mimimo_control_plane_path
        self.use_option_a_loader: bool = bool(use_option_a_loader)

        self.model = model
        self.tokenizer = tokenizer
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._prefix_cache = SessionPrefixCache(max_sessions=max_prefix_sessions)
        self._static_prefix_caches: dict[str, tuple[tuple[int, ...], ZeroCopyPrefixStaticCache]] = {}
        self._adapter_switcher: Any | None = None
        self._weight_switcher: Any | None = None
        self._adapter_name_by_path: dict[str, str] = {}
        self._scheduler: MicroBatchScheduler | None = (
            MicroBatchScheduler(
                self._execute_batch,
                max_batch_size=self.max_batch_size,
                batch_wait_ms=self.batch_wait_ms,
            )
            if self.max_batch_size > 1
            else None
        )
        self._init_stats()
        if self.model is not None:
            _maybe_enable_fast_decode_for_preloaded(self.model, self.fast_decode)

    def _init_stats(self) -> None:
        with self._stats_lock:
            self._total_requests: int = 0
            self._total_batches: int = 0
            self._max_batch_size_observed: int = 0
            self._total_prompt_tokens: int = 0
            self._total_completion_tokens: int = 0
            self._total_prefill_ms: float = 0.0
            self._total_decode_ms: float = 0.0
            self._prefix_cache_hits: int = 0
            self._prefix_cache_misses: int = 0
            self._prefix_tokens_reused: int = 0
            self._compile_fallbacks: int = 0
            self._adapter_switches: int = 0

    def reset_stats(self) -> None:
        """Reset cumulative serving telemetry counters."""
        self._init_stats()

    def get_stats(self) -> dict[str, Any]:
        """Return cumulative serving telemetry and prefix cache statistics."""
        cache_stats = self._prefix_cache.stats()
        with self._stats_lock:
            total_reqs = self._total_requests
            total_batches = self._total_batches
            total_decode_s = self._total_decode_ms / 1000.0
            avg_decode_tok_s = (self._total_completion_tokens / total_decode_s) if total_decode_s > 0.0 else 0.0
            prefix_lookups = self._prefix_cache_hits + self._prefix_cache_misses
            return {
                "total_requests": total_reqs,
                "total_batches": total_batches,
                "avg_batch_size": round(total_reqs / total_batches, 3) if total_batches > 0 else 0.0,
                "max_batch_size_observed": self._max_batch_size_observed,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "total_prefill_ms": round(self._total_prefill_ms, 3),
                "total_decode_ms": round(self._total_decode_ms, 3),
                "avg_decode_tok_s": round(avg_decode_tok_s, 2),
                "prefix_cache_enabled": self.enable_prefix_cache,
                "prefix_cache_hits": self._prefix_cache_hits,
                "prefix_cache_misses": self._prefix_cache_misses,
                "prefix_cache_hit_rate": round(self._prefix_cache_hits / prefix_lookups, 4)
                if prefix_lookups > 0
                else 0.0,
                "prefix_tokens_reused": self._prefix_tokens_reused,
                "prefix_cache_sessions": int(cache_stats["sessions"]),
                "prefix_cache_evictions": int(cache_stats["evictions"]),
                "compile_decode_mode": self.compile_decode_mode,
                "fail_on_compile_fallback": self.fail_on_compile_fallback,
                "compile_fallbacks": self._compile_fallbacks,
                "active_adapter": self.active_adapter,
                "adapter_switches": self._adapter_switches,
                "think_cap_tokens": self.think_cap_tokens,
                "guard_unclosed_fence": self.guard_unclosed_fence,
                "weight_switcher_policies": (
                    list(self._weight_switcher.policy_names) if self._weight_switcher is not None else []
                ),
            }

    def clear_session_cache(self, session_id: str | None = None) -> int:
        """Clear one session (or all sessions when ``session_id is None``) from the incremental prefix cache."""
        if session_id is None:
            self._static_prefix_caches.clear()
        else:
            self._static_prefix_caches.pop(session_id, None)
        return self._prefix_cache.clear(session_id)

    def _get_or_init_adapter_switcher_locked(self) -> Any | None:
        if self._adapter_switcher is not None:
            return self._adapter_switcher
        if self.model is None or not callable(getattr(self.model, "modules", None)):
            return None
        has_peft_layers = any(
            hasattr(mod, "get_base_layer") and callable(mod.get_base_layer) and hasattr(mod, "merge")
            for mod in self.model.modules()
        )
        if not has_peft_layers:
            return None
        try:
            from halo.environments.tasks.kernelforge.r3_sspo_switcher import FastAdapterSwitcher  # noqa: PLC0415

            switcher = FastAdapterSwitcher(self.model)
            if switcher.num_snapped_layers > 0:
                self._adapter_switcher = switcher
                return switcher
        except Exception as exc:
            logger.warning("FastAdapterSwitcher initialization skipped: %s", exc)
        return None

    def _load_lora_state_from_dir(self, adapter_dir: Path) -> dict[str, torch.Tensor] | None:
        safetensors_path = adapter_dir / "adapter_model.safetensors"
        if safetensors_path.is_file():
            try:
                from safetensors.torch import load_file as safetensors_load_file  # noqa: PLC0415

                return dict(safetensors_load_file(str(safetensors_path), device="cpu"))
            except Exception as exc:
                logger.warning("Failed reading safetensors adapter %s: %s", safetensors_path, exc)
        bin_path = adapter_dir / "adapter_model.bin"
        if bin_path.is_file():
            try:
                loaded = torch.load(str(bin_path), map_location="cpu", weights_only=True)
                if isinstance(loaded, Mapping):
                    return {str(k): v for k, v in loaded.items() if torch.is_tensor(v)}
            except Exception as exc:
                logger.warning("Failed reading bin adapter %s: %s", bin_path, exc)
        return None

    def _resolve_peft_adapter_name(self, target: str, peft_cfg: Any) -> tuple[str, bool]:
        """Map an adapter name or filesystem path to a PyTorch ``ModuleDict``-safe PEFT adapter name."""
        if isinstance(peft_cfg, Mapping) and target in peft_cfg:
            return target, True
        mapped = self._adapter_name_by_path.get(target)
        if mapped is not None and isinstance(peft_cfg, Mapping) and mapped in peft_cfg:
            return mapped, True
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", target).strip("_")
        if not safe_name:
            safe_name = f"adapter_{len(self._adapter_name_by_path)}"
        if isinstance(peft_cfg, Mapping) and safe_name in peft_cfg and mapped != safe_name:
            safe_name = f"{safe_name}_{len(self._adapter_name_by_path)}"
        self._adapter_name_by_path[target] = safe_name
        return safe_name, False

    def _current_policy_key(self) -> str:
        return self.active_adapter if self.active_adapter else "base"

    def _get_or_init_weight_switcher_locked(self) -> Any | None:
        if self._weight_switcher is not None:
            return self._weight_switcher
        if self.model is None or not isinstance(self.model, torch.nn.Module):
            return None
        try:
            from halo.environments.tasks.kernelforge.r3_sspo_switcher import (  # noqa: PLC0415
                UnloadedFastWeightSwitcher,
            )

            self._weight_switcher = UnloadedFastWeightSwitcher.from_model(
                self.model,
                initial_policy=self._current_policy_key(),
                snap_device="cpu",
                pin_memory=True,
            )
            return self._weight_switcher
        except Exception as exc:
            logger.warning("UnloadedFastWeightSwitcher initialization skipped: %s", exc)
            return None

    def register_policy(
        self,
        policy_name: str,
        state_dict_or_path: Mapping[str, torch.Tensor] | str | Path,
        *,
        merge_mode: str | None = None,
    ) -> dict[str, Any]:
        """Register a named policy snapshot for ~11 ms in-place switching with 0 extra GPU VRAM."""
        self.ensure_loaded()
        with self._lock:
            switcher = self._get_or_init_weight_switcher_locked()
            if switcher is None:
                raise RuntimeError("UnloadedFastWeightSwitcher requires a loaded torch.nn.Module")
            if isinstance(state_dict_or_path, Mapping):
                return switcher.register_policy(policy_name, state_dict_or_path)
            target_path = Path(state_dict_or_path)
            if target_path.is_dir() and (target_path / "adapter_config.json").is_file():
                eff_merge = merge_mode or (
                    self.merge_mode if self.merge_mode in ("m8_fast", "faircast_sr", "rtn") else "m8_fast"
                )
                base_policy = "base" if "base" in switcher.policy_names else switcher.current_mode
                return switcher.register_lora_policy(
                    policy_name,
                    target_path,
                    base_policy=base_policy,
                    merge_mode=eff_merge,
                    sr_seed=self.sr_seed,
                )
            return switcher.register_checkpoint_policy(policy_name, target_path)

    def _try_register_local_policy_locked(self, switcher: Any, target: str) -> bool:
        target_path = Path(target)
        if not target_path.exists():
            return False
        if target_path.is_dir() and (target_path / "adapter_config.json").is_file():
            eff_merge = self.merge_mode if self.merge_mode in ("m8_fast", "faircast_sr", "rtn") else "m8_fast"
            base_policy = "base" if "base" in switcher.policy_names else switcher.current_mode
            switcher.register_lora_policy(
                target,
                target_path,
                base_policy=base_policy,
                merge_mode=eff_merge,
                sr_seed=self.sr_seed,
            )
            return True
        if target_path.is_file() or target_path.is_dir():
            switcher.register_checkpoint_policy(target, target_path, only_changed=True)
            return True
        return False

    def switch_adapter(self, adapter_path: str | None) -> dict[str, Any]:
        """Hot-switch the active LoRA adapter / merged policy (or restore base weights when ``None``)."""
        target = str(adapter_path).strip() if adapter_path else None
        t0 = time.perf_counter()
        with self._lock:
            prev_adapter = self.active_adapter
            self._static_prefix_caches.clear()
            cleared_sessions = self._prefix_cache.clear()
            method = "metadata_only"

            if self.model is None:
                method = "deferred_load"
            else:
                switcher = self._get_or_init_adapter_switcher_locked()
                peft_cfg = getattr(self.model, "peft_config", None)
                has_peft_api = (
                    callable(getattr(self.model, "load_adapter", None))
                    or callable(getattr(self.model, "set_adapter", None))
                    or callable(getattr(self.model, "disable_adapter_layers", None))
                    or callable(getattr(self.model, "unmerge_adapter", None))
                )

                if target is None:
                    if self._weight_switcher is not None and "base" in self._weight_switcher.policy_names:
                        self._weight_switcher.switch_to("base")
                        method = "unloaded_fast_weight_switcher_base"
                    elif switcher is not None:
                        switcher.activate_base_for_compiled_decode()
                        method = "fast_adapter_switcher_base"
                    elif callable(getattr(self.model, "unmerge_adapter", None)) or callable(
                        getattr(self.model, "disable_adapter_layers", None)
                    ):
                        unmerge_fn = getattr(self.model, "unmerge_adapter", None)
                        if callable(unmerge_fn):
                            with contextlib.suppress(Exception):
                                unmerge_fn()
                        disable_fn = getattr(self.model, "disable_adapter_layers", None)
                        if callable(disable_fn):
                            disable_fn()
                        method = "peft_disable_adapter"
                    elif self.model_id and prev_adapter is not None:
                        self.model, self.tokenizer = load_local_hf_model_and_tokenizer(
                            self.model_id,
                            revision=self.revision,
                            adapter_path=None,
                            merge_adapter=self.merge_adapter,
                            merge_mode=self.merge_mode,
                            sr_seed=self.sr_seed,
                            dtype_name=self.dtype_name,
                            device=self.device,
                            fast_decode=self.fast_decode,
                            loop_cd_alpha=self.loop_cd_alpha,
                        )
                        self._adapter_switcher = None
                        self._weight_switcher = None
                        self._adapter_name_by_path.clear()
                        method = "reload_base"
                else:
                    if self._weight_switcher is not None and target in self._weight_switcher.policy_names:
                        self._weight_switcher.switch_to(target)
                        method = "unloaded_fast_weight_switcher"
                    elif switcher is not None:
                        switcher.restore_trainable_lora()
                        adapter_name, already_loaded = self._resolve_peft_adapter_name(target, peft_cfg)
                        if already_loaded and callable(getattr(self.model, "set_adapter", None)):
                            self.model.set_adapter(adapter_name)
                        elif callable(getattr(self.model, "load_adapter", None)):
                            self.model.load_adapter(target, adapter_name=adapter_name)
                            if callable(getattr(self.model, "set_adapter", None)):
                                self.model.set_adapter(adapter_name)
                        else:
                            state_cpu = self._load_lora_state_from_dir(Path(target))
                            if state_cpu is not None:
                                switcher.load_lora_state(state_cpu)
                        if self.merge_adapter:
                            switcher.activate_current_lora_for_compiled_decode()
                        method = "fast_adapter_switcher"
                    elif callable(getattr(self.model, "load_adapter", None)) or callable(
                        getattr(self.model, "set_adapter", None)
                    ):
                        unmerge_fn = getattr(self.model, "unmerge_adapter", None)
                        if callable(unmerge_fn):
                            with contextlib.suppress(Exception):
                                unmerge_fn()
                        enable_fn = getattr(self.model, "enable_adapter_layers", None)
                        if callable(enable_fn):
                            enable_fn()
                        adapter_name, already_loaded = self._resolve_peft_adapter_name(target, peft_cfg)
                        if already_loaded and callable(getattr(self.model, "set_adapter", None)):
                            self.model.set_adapter(adapter_name)
                        elif callable(getattr(self.model, "load_adapter", None)):
                            self.model.load_adapter(target, adapter_name=adapter_name)
                            if callable(getattr(self.model, "set_adapter", None)):
                                self.model.set_adapter(adapter_name)
                        elif callable(getattr(self.model, "set_adapter", None)):
                            self.model.set_adapter(target)
                        if self.merge_adapter and callable(getattr(self.model, "merge_adapter", None)):
                            self.model.merge_adapter()
                        method = "peft_adapter_swap"
                    elif (not has_peft_api) and isinstance(self.model, torch.nn.Module) and Path(target).exists():
                        # Fast ~11 ms in-place CPU-pinned swap for unloaded/merged checkpoints instead of 192s reload!
                        w_switcher = self._get_or_init_weight_switcher_locked()
                        registered = False
                        if w_switcher is not None:
                            try:
                                registered = self._try_register_local_policy_locked(w_switcher, target)
                            except Exception as exc:
                                logger.warning(
                                    "In-place policy registration failed for %r (%s); falling back to reload.",
                                    target,
                                    exc,
                                )
                        if registered and w_switcher is not None:
                            w_switcher.switch_to(target)
                            method = "unloaded_fast_weight_switcher"
                        elif self.model_id:
                            self.model, self.tokenizer = load_local_hf_model_and_tokenizer(
                                self.model_id,
                                revision=self.revision,
                                adapter_path=target,
                                merge_adapter=self.merge_adapter,
                                merge_mode=self.merge_mode,
                                sr_seed=self.sr_seed,
                                dtype_name=self.dtype_name,
                                device=self.device,
                                fast_decode=self.fast_decode,
                                loop_cd_alpha=self.loop_cd_alpha,
                            )
                            self._adapter_switcher = None
                            self._weight_switcher = None
                            self._adapter_name_by_path.clear()
                            method = "reload_adapter"
                    elif self.model_id and Path(target).exists():
                        self.model, self.tokenizer = load_local_hf_model_and_tokenizer(
                            self.model_id,
                            revision=self.revision,
                            adapter_path=target,
                            merge_adapter=self.merge_adapter,
                            merge_mode=self.merge_mode,
                            sr_seed=self.sr_seed,
                            dtype_name=self.dtype_name,
                            device=self.device,
                            fast_decode=self.fast_decode,
                            loop_cd_alpha=self.loop_cd_alpha,
                        )
                        self._adapter_switcher = None
                        self._weight_switcher = None
                        self._adapter_name_by_path.clear()
                        method = "reload_adapter"

            self.adapter_path = target
            self.active_adapter = target
            if self._explicit_served_model_name is None:
                self.served_model_name = target or self.model_id or "inkling2-mini"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._stats_lock:
            self._adapter_switches += 1
        logger.info(
            "Switched adapter %r -> %r via %s (cleared %d cached session(s), %.2f ms)",
            prev_adapter,
            target,
            method,
            cleared_sessions,
            elapsed_ms,
        )
        return {
            "previous_adapter": prev_adapter,
            "active_adapter": self.active_adapter,
            "served_model_name": self.served_model_name,
            "cleared_sessions": cleared_sessions,
            "method": method,
            "elapsed_ms": round(elapsed_ms, 3),
        }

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
                if self.use_option_a_loader and not self.adapter_path and self.model_id:
                    from halo.model_loading.dtype import DTYPE_BY_NAME  # noqa: PLC0415

                    self.model, self.tokenizer = load_inkling2_option_a(
                        self.model_id,
                        dtype=DTYPE_BY_NAME[self.dtype_name],
                        device_map=self.device,
                        revision=self.revision,
                        attach_control_plane=True,
                        control_plane_path=self.mimimo_control_plane_path,
                        verify_option_a_counts=True,
                        load_tokenizer=True,
                    )
                    self.model.eval()
                else:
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
                        mimimo_control_plane_path=self.mimimo_control_plane_path,
                    )
                    if not self.adapter_path and self.model_id and isinstance(self.model, torch.nn.Module):
                        with contextlib.suppress(FileNotFoundError):
                            restore_option_a_fp32_down_proj(self.model, self.model_id, revision=self.revision)
                _maybe_enable_fast_decode_for_preloaded(self.model, self.fast_decode)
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

    def _can_use_compiled_decode(
        self,
        exec_device: torch.device,
        prompt_width: int,
        max_new_tokens: int,
    ) -> bool:
        if self.compile_decode_mode == "none":
            return False
        if exec_device.type != "cuda" or not torch.cuda.is_available():
            return False
        return (int(prompt_width) + int(max_new_tokens)) <= self.max_cache_len

    def _build_think_cap_processor(
        self,
        tokenizer: Any,
        *,
        prompt_len: int,
        max_new_tokens: int,
        eos_ids: Sequence[int],
    ) -> ThinkCapTransitionProcessor | None:
        if self.think_cap_tokens is None or self.think_cap_tokens <= 0 or self.think_cap_tokens >= max_new_tokens:
            return None
        ct_id = _resolve_single_special_token_id(tokenizer, "<|content_text|>")
        if ct_id is None:
            return None
        end_msg_id = _resolve_single_special_token_id(tokenizer, _INKLING2_END_MESSAGE_TOKEN)
        msg_model_id = _resolve_single_special_token_id(tokenizer, "<|message_model|>")
        transition_ids = [tid for tid in (end_msg_id, msg_model_id, ct_id) if tid is not None]
        if not transition_ids:
            return None
        return ThinkCapTransitionProcessor(
            prompt_len=prompt_len,
            think_cap=self.think_cap_tokens,
            content_text_id=ct_id,
            transition_ids=transition_ids,
            end_msg_id=end_msg_id,
            eos_token_id=eos_ids,
        )

    def _prepare_request(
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
        session_id: str | None = None,
    ) -> _PendingBatchRequest:
        if int(max_tokens) <= 0:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")

        _, tokenizer = self.ensure_loaded()
        effective_tools = list(tools) if tools is not None else self.tools
        effective_effort = reasoning_effort if reasoning_effort is not None else self.default_reasoning_effort
        prompt = render_inkling2_prompt(
            tokenizer,
            messages,
            tools=effective_tools,
            reasoning_effort=effective_effort,
        )
        input_ids, attention_mask = self._encode_prompt(tokenizer, prompt)
        prompt_token_ids = [int(t) for t in input_ids[0].tolist()]

        eos_ids = _resolve_eos_token_ids(tokenizer, stop_token_ids=stop_token_ids)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_ids[-1] if eos_ids else INKLING2_EOS_TOKEN_IDS[-1]
        pad_id_int = int(pad_id)

        do_sample = bool(temperature is not None and float(temperature) > 0.0)
        norm_temp = round(float(temperature), 6) if do_sample else 0.0
        norm_top_p = round(float(top_p), 6) if do_sample and top_p is not None and float(top_p) < 1.0 else 1.0
        norm_top_k = int(top_k) if do_sample and top_k is not None and int(top_k) > 0 else None
        norm_min_p = round(float(min_p), 6) if do_sample and min_p is not None and float(min_p) > 0.0 else None
        norm_rep = (
            round(float(repetition_penalty), 6)
            if repetition_penalty is not None and float(repetition_penalty) != 1.0
            else 1.0
        )
        norm_session = str(session_id).strip() if session_id else None
        batch_key = (
            do_sample,
            norm_temp,
            norm_top_p,
            norm_top_k,
            norm_min_p,
            norm_rep,
            tuple(eos_ids),
            pad_id_int,
            self.think_cap_tokens,
            self.guard_unclosed_fence,
        )
        return _PendingBatchRequest(
            prompt=prompt,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_token_ids=prompt_token_ids,
            max_tokens=int(max_tokens),
            temperature=float(temperature) if temperature is not None else 0.0,
            top_p=float(top_p) if top_p is not None else 1.0,
            top_k=int(top_k) if top_k is not None else None,
            min_p=float(min_p) if min_p is not None else None,
            repetition_penalty=float(repetition_penalty) if repetition_penalty is not None else None,
            eos_ids=eos_ids,
            pad_id=pad_id_int,
            capture_token_ids=bool(capture_token_ids),
            session_id=norm_session,
            batch_key=batch_key,
            submitted_at=time.monotonic(),
            future=concurrent.futures.Future(),
        )

    def _left_pad_batch(
        self,
        batch: Sequence[_PendingBatchRequest],
    ) -> tuple[torch.Tensor, torch.Tensor, list[int], int]:
        if len(batch) == 1:
            req = batch[0]
            return req.input_ids, req.attention_mask, [0], int(req.input_ids.shape[1])

        pad_id = batch[0].pad_id
        max_prompt_len = max(int(req.input_ids.shape[1]) for req in batch)
        batch_size = len(batch)
        batched_ids = torch.full((batch_size, max_prompt_len), pad_id, dtype=torch.long)
        batched_mask = torch.zeros((batch_size, max_prompt_len), dtype=torch.long)
        pad_lens: list[int] = []
        for idx, req in enumerate(batch):
            seq_len = int(req.input_ids.shape[1])
            pad_len = max_prompt_len - seq_len
            pad_lens.append(pad_len)
            batched_ids[idx, pad_len:] = req.input_ids[0]
            batched_mask[idx, pad_len:] = req.attention_mask[0]
        return batched_ids, batched_mask, pad_lens, max_prompt_len

    def _seed_zero_copy_static_prefix_locked(
        self,
        *,
        session_id: str | None,
        prefix_token_ids: tuple[int, ...],
        cached_pkv: Any,
        model: Any,
        exec_device: torch.device,
    ) -> Any | None:
        """Seed a reusable ``ZeroCopyPrefixStaticCache`` for compiled StaticCache decode with prefix reuse."""
        if not isinstance(cached_pkv, Cache):
            return None
        model_cfg = getattr(model, "config", None)
        if model_cfg is None or not getattr(cached_pkv, "layers", None):
            return None
        prefix_len = len(prefix_token_ids)
        if prefix_len <= 0 or prefix_len > self.max_cache_len:
            return None

        if session_id is not None:
            existing = self._static_prefix_caches.get(session_id)
            if (
                existing is not None
                and existing[0] == prefix_token_ids
                and existing[1].max_cache_len == self.max_cache_len
            ):
                return existing[1].seed_in_place(active_batch_size=1)

        try:
            zcp = ZeroCopyPrefixStaticCache.from_cache(
                model_cfg,
                cached_pkv,
                prefix_len=prefix_len,
                prefix_ids=prefix_token_ids,
                batch_size=1,
                max_cache_len=self.max_cache_len,
                device=exec_device,
                decode_compatible=True,
            )
            if session_id is not None:
                if len(self._static_prefix_caches) >= self._prefix_cache.max_sessions:
                    oldest_key = next(iter(self._static_prefix_caches))
                    self._static_prefix_caches.pop(oldest_key, None)
                self._static_prefix_caches[session_id] = (prefix_token_ids, zcp)
            return zcp.seed_in_place(active_batch_size=1)
        except Exception as exc:
            logger.debug("ZeroCopyPrefixStaticCache seeding skipped (%s: %s)", type(exc).__name__, exc)
            return None

    def _build_fence_guard_processor(
        self,
        tokenizer: Any,
        *,
        prompt_len: int,
        max_new_tokens: int,
        eos_ids: Sequence[int],
    ) -> LogitsProcessor | None:
        if not self.guard_unclosed_fence:
            return None
        ct_id = _resolve_single_special_token_id(tokenizer, "<|content_text|>")
        return build_unclosed_fence_eos_processor(
            prompt_len=prompt_len,
            mask_eos_in_unclosed_fence=True,
            tokenizer=tokenizer,
            eos_token_ids=eos_ids,
            content_text_id=ct_id,
            max_new_tokens=max_new_tokens,
        )

    def _execute_batch(self, batch: list[_PendingBatchRequest]) -> None:
        """Execute a coalesced micro-batch (size 1..max_batch_size) and resolve every request Future."""
        if not batch:
            return
        model, tokenizer = self.ensure_loaded()
        batch_size = len(batch)
        head = batch[0]
        batch_max_tokens = max(req.max_tokens for req in batch)
        eos_ids = head.eos_ids
        pad_id = head.pad_id
        do_sample = bool(head.temperature > 0.0)

        batched_ids, batched_mask, pad_lens, prompt_width = self._left_pad_batch(batch)

        any_session_cache = bool(self.enable_prefix_cache and any(req.session_id is not None for req in batch))
        prefix_cache_hit = False
        prefix_tokens_reused = 0
        cached_pkv: Any | None = None
        prefix_miss_recorded = False

        if self.enable_prefix_cache and batch_size == 1 and head.session_id is not None:
            match = self._prefix_cache.get_matching_prefix(
                head.session_id,
                head.prompt_token_ids,
                max_new_tokens=head.max_tokens,
            )
            if match is not None:
                cached_pkv, prefix_tokens_reused = match
                prefix_cache_hit = True
            else:
                prefix_miss_recorded = True
        elif any_session_cache:
            # Batched multi-request call with potentially mismatched prefixes falls back cleanly to full prefill.
            prefix_miss_recorded = True

        effective_compile_mode = "none"
        batch_compile_fallbacks = 0

        with self._lock:
            exec_device = _resolve_model_device(model, self.device)
            is_cuda = exec_device.type == "cuda" and torch.cuda.is_available()
            input_ids_dev = batched_ids.to(exec_device)
            attention_mask_dev = batched_mask.to(exec_device)

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids_dev,
                "attention_mask": attention_mask_dev,
                "max_new_tokens": batch_max_tokens,
                "use_cache": True,
                "eos_token_id": eos_ids,
                "pad_token_id": pad_id,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = head.temperature
                if head.top_p < 1.0:
                    gen_kwargs["top_p"] = head.top_p
                if head.top_k is not None and head.top_k > 0:
                    gen_kwargs["top_k"] = head.top_k
                if head.min_p is not None and head.min_p > 0.0:
                    gen_kwargs["min_p"] = head.min_p
            if head.repetition_penalty is not None and head.repetition_penalty != 1.0:
                gen_kwargs["repetition_penalty"] = head.repetition_penalty
            if any_session_cache:
                gen_kwargs["return_dict_in_generate"] = True

            timer_proc = _GenerationTimingProcessor(sync_cuda=is_cuda)
            processors: list[LogitsProcessor] = [timer_proc]
            think_proc = self._build_think_cap_processor(
                tokenizer,
                prompt_len=prompt_width,
                max_new_tokens=batch_max_tokens,
                eos_ids=eos_ids,
            )
            if think_proc is not None:
                processors.append(think_proc)
            fence_proc = self._build_fence_guard_processor(
                tokenizer,
                prompt_len=prompt_width,
                max_new_tokens=batch_max_tokens,
                eos_ids=eos_ids,
            )
            if fence_proc is not None:
                processors.append(fence_proc)
            gen_kwargs["logits_processor"] = LogitsProcessorList(processors)

            using_static_compile = False
            cache_kw_used: str | None = None
            if prefix_cache_hit and cached_pkv is not None:
                cache_kw_used = _resolve_generate_cache_kwarg(model)
                can_compile_with_prefix = self.compile_decode_mode != "none" and self._can_use_compiled_decode(
                    exec_device, prompt_width, batch_max_tokens
                )
                compile_cfg = (
                    build_compile_decode_config(self.compile_decode_mode, fullgraph=False)
                    if can_compile_with_prefix
                    else None
                )
                seeded_static: Any | None = None
                if compile_cfg is not None:
                    prefix_tok_tuple = tuple(int(t) for t in head.prompt_token_ids[:prefix_tokens_reused])
                    seeded_static = self._seed_zero_copy_static_prefix_locked(
                        session_id=head.session_id,
                        prefix_token_ids=prefix_tok_tuple,
                        cached_pkv=cached_pkv,
                        model=model,
                        exec_device=exec_device,
                    )
                if seeded_static is not None and compile_cfg is not None:
                    gen_kwargs[cache_kw_used] = seeded_static
                    gen_kwargs["compile_config"] = compile_cfg
                    using_static_compile = True
                    effective_compile_mode = self.compile_decode_mode
                elif bool(getattr(cached_pkv, "is_compileable", False)) and compile_cfg is not None:
                    gen_kwargs[cache_kw_used] = cached_pkv
                    gen_kwargs["compile_config"] = compile_cfg
                    using_static_compile = True
                    effective_compile_mode = self.compile_decode_mode
                else:
                    if self.compile_decode_mode != "none":
                        batch_compile_fallbacks += 1
                        if self.fail_on_compile_fallback:
                            with self._stats_lock:
                                self._compile_fallbacks += batch_compile_fallbacks
                            raise CompileFallbackError(
                                f"Compiled prefix-reuse decode fallback blocked (fail_on_compile_fallback=True): "
                                f"compile_decode_mode={self.compile_decode_mode!r}, device={exec_device}, "
                                f"batch_size={batch_size}, prompt_width={prompt_width}, "
                                f"max_new_tokens={batch_max_tokens}, max_cache_len={self.max_cache_len}."
                            )
                    gen_kwargs[cache_kw_used] = cached_pkv
            elif self.compile_decode_mode != "none":
                if self._can_use_compiled_decode(exec_device, prompt_width, batch_max_tokens):
                    compile_cfg = build_compile_decode_config(self.compile_decode_mode, fullgraph=False)
                    if compile_cfg is not None:
                        gen_kwargs["cache_implementation"] = "static"
                        gen_kwargs["max_cache_len"] = self.max_cache_len
                        gen_kwargs["compile_config"] = compile_cfg
                        using_static_compile = True
                        effective_compile_mode = self.compile_decode_mode
                    else:
                        batch_compile_fallbacks += 1
                        if self.fail_on_compile_fallback:
                            with self._stats_lock:
                                self._compile_fallbacks += batch_compile_fallbacks
                            raise CompileFallbackError(
                                f"Compiled decode config unavailable (fail_on_compile_fallback=True): "
                                f"compile_decode_mode={self.compile_decode_mode!r}, batch_size={batch_size}."
                            )
                        gen_kwargs["cache_implementation"] = "dynamic"
                else:
                    batch_compile_fallbacks += 1
                    if self.fail_on_compile_fallback:
                        with self._stats_lock:
                            self._compile_fallbacks += batch_compile_fallbacks
                        raise CompileFallbackError(
                            f"Compiled StaticCache decode fallback blocked (fail_on_compile_fallback=True): "
                            f"compile_decode_mode={self.compile_decode_mode!r}, device={exec_device}, "
                            f"batch_size={batch_size}, prompt_width={prompt_width}, "
                            f"max_new_tokens={batch_max_tokens}, max_cache_len={self.max_cache_len}."
                        )
                    gen_kwargs["cache_implementation"] = "dynamic"
            else:
                gen_kwargs["cache_implementation"] = "dynamic"

            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            out: Any = None
            with torch.inference_mode():
                try:
                    call_kwargs = _filter_generate_kwargs(model.generate, gen_kwargs)
                    prefill_ctx = _eager_prefill_only(model) if using_static_compile else contextlib.nullcontext()
                    with prefill_ctx:
                        out = model.generate(**call_kwargs)
                except Exception as exc:
                    if using_static_compile and prefix_cache_hit and cache_kw_used is not None:
                        batch_compile_fallbacks += 1
                        if self.fail_on_compile_fallback:
                            with self._stats_lock:
                                self._compile_fallbacks += batch_compile_fallbacks
                            raise CompileFallbackError(
                                f"Compiled StaticCache prefix-reuse decode ({self.compile_decode_mode!r}) failed "
                                f"with fail_on_compile_fallback=True (batch_size={batch_size}): "
                                f"{type(exc).__name__}: {exc}"
                            ) from exc
                        logger.warning(
                            "Compiled StaticCache prefix-reuse decode (%s) failed (%s: %s); retrying eager prefix cache.",
                            self.compile_decode_mode,
                            type(exc).__name__,
                            exc,
                        )
                        effective_compile_mode = "none"
                        fallback_kwargs = dict(gen_kwargs)
                        fallback_kwargs.pop("compile_config", None)
                        fallback_kwargs.pop("max_cache_len", None)
                        fallback_kwargs[cache_kw_used] = cached_pkv
                        timer_proc.t_first_token = None
                        t0 = time.perf_counter()
                        try:
                            out = model.generate(**_filter_generate_kwargs(model.generate, fallback_kwargs))
                        except Exception as prefix_exc:
                            logger.warning(
                                "Eager prefix cache retry failed (%s: %s); falling back to full prefill.",
                                type(prefix_exc).__name__,
                                prefix_exc,
                            )
                            if head.session_id is not None:
                                self._static_prefix_caches.pop(head.session_id, None)
                                self._prefix_cache.clear(head.session_id)
                            prefix_cache_hit = False
                            prefix_tokens_reused = 0
                            prefix_miss_recorded = True
                            fallback_kwargs.pop(cache_kw_used, None)
                            fallback_kwargs["cache_implementation"] = "dynamic"
                            timer_proc.t_first_token = None
                            t0 = time.perf_counter()
                            out = model.generate(**_filter_generate_kwargs(model.generate, fallback_kwargs))
                    elif using_static_compile:
                        batch_compile_fallbacks += 1
                        if self.fail_on_compile_fallback:
                            with self._stats_lock:
                                self._compile_fallbacks += batch_compile_fallbacks
                            raise CompileFallbackError(
                                f"Compiled StaticCache decode ({self.compile_decode_mode!r}) failed "
                                f"with fail_on_compile_fallback=True (batch_size={batch_size}): "
                                f"{type(exc).__name__}: {exc}"
                            ) from exc
                        logger.warning(
                            "Compiled StaticCache decode (%s) failed (%s: %s); falling back to eager DynamicCache.",
                            self.compile_decode_mode,
                            type(exc).__name__,
                            exc,
                        )
                        effective_compile_mode = "none"
                        fallback_kwargs = dict(gen_kwargs)
                        fallback_kwargs.pop("compile_config", None)
                        fallback_kwargs.pop("max_cache_len", None)
                        fallback_kwargs["cache_implementation"] = "dynamic"
                        timer_proc.t_first_token = None
                        t0 = time.perf_counter()
                        out = model.generate(**_filter_generate_kwargs(model.generate, fallback_kwargs))
                    elif prefix_cache_hit and cache_kw_used is not None:
                        logger.warning(
                            "Prefix cache reuse failed (%s: %s); falling back to full prefill.",
                            type(exc).__name__,
                            exc,
                        )
                        if head.session_id is not None:
                            self._static_prefix_caches.pop(head.session_id, None)
                            self._prefix_cache.clear(head.session_id)
                        prefix_cache_hit = False
                        prefix_tokens_reused = 0
                        prefix_miss_recorded = True
                        fallback_kwargs = dict(gen_kwargs)
                        fallback_kwargs.pop(cache_kw_used, None)
                        fallback_kwargs["cache_implementation"] = "dynamic"
                        timer_proc.t_first_token = None
                        t0 = time.perf_counter()
                        out = model.generate(**_filter_generate_kwargs(model.generate, fallback_kwargs))
                    else:
                        raise

            if is_cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()

        elapsed_s = max(0.0, t1 - t0)
        if timer_proc.t_first_token is not None:
            prefill_s = max(0.0, timer_proc.t_first_token - t0)
            decode_s = max(0.0, t1 - timer_proc.t_first_token)
        else:
            prefill_s = 0.0
            decode_s = elapsed_s
        prefill_ms = prefill_s * 1000.0
        decode_ms = decode_s * 1000.0

        sequences = out.sequences if hasattr(out, "sequences") else out
        out_cache = _extract_output_cache(out) if any_session_cache else None
        out_cache_seq_len = _get_cache_seq_length(out_cache) if out_cache is not None else None
        eos_set = set(eos_ids)

        batch_prompt_tokens = 0
        batch_completion_tokens = 0
        batch_prefix_hits = 0
        batch_prefix_misses = 0
        batch_prefix_reused = 0

        for idx, req in enumerate(batch):
            seq = sequences[idx]
            raw_seq_ids = [int(t) for t in seq.tolist()]
            raw_gen = raw_seq_ids[prompt_width:]
            gen_ids = raw_gen[: req.max_tokens]

            hit_eos = False
            for pos, tid in enumerate(gen_ids):
                if tid in eos_set:
                    hit_eos = True
                    gen_ids = gen_ids[: pos + 1]
                    break
            if not hit_eos and pad_id not in eos_set:
                while gen_ids and gen_ids[-1] == pad_id:
                    gen_ids.pop()

            prompt_len = len(req.prompt_token_ids)
            completion_tokens = len(gen_ids)
            raw_text = str(tokenizer.decode(gen_ids, skip_special_tokens=False))
            parsed = parse_inkling2_turn(
                raw_text,
                completion_tokens=completion_tokens,
                max_tokens=req.max_tokens,
                hit_eos=hit_eos,
            )

            row_hit = prefix_cache_hit if batch_size == 1 else False
            row_reused = prefix_tokens_reused if row_hit else 0
            row_decode_tok_s = (completion_tokens / max(decode_s, 1e-9)) if completion_tokens > 0 else 0.0

            if self.enable_prefix_cache and req.session_id is not None and out_cache is not None:
                if batch_size == 1:
                    if out_cache_seq_len is not None and 0 < out_cache_seq_len <= len(raw_seq_ids):
                        cache_toks = raw_seq_ids[:out_cache_seq_len]
                    elif out_cache_seq_len is None:
                        cache_toks = req.prompt_token_ids
                    else:
                        cache_toks = []
                    if cache_toks:
                        self._prefix_cache.put(req.session_id, cache_toks, out_cache)
                elif pad_lens[idx] == 0:
                    row_cache = _select_cache_row(out_cache, idx)
                    if row_cache is not None:
                        if out_cache_seq_len is not None and 0 < out_cache_seq_len <= len(raw_seq_ids):
                            cache_toks = raw_seq_ids[:out_cache_seq_len]
                        elif out_cache_seq_len is None:
                            cache_toks = req.prompt_token_ids
                        else:
                            cache_toks = []
                        if cache_toks:
                            self._prefix_cache.put(req.session_id, cache_toks, row_cache)

            metrics: dict[str, Any] = {
                "prefill_ms": round(prefill_ms, 3),
                "decode_ms": round(decode_ms, 3),
                "decode_tok_s": round(row_decode_tok_s, 2),
                "batch_size": batch_size,
                "prefix_cache_hit": row_hit,
                "prefix_tokens_reused": row_reused,
                "compile_decode_mode": effective_compile_mode,
            }
            meta: dict[str, Any] = {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_len + completion_tokens,
                "hit_eos": hit_eos,
                "eos_token_ids": list(eos_ids),
                "elapsed_s": elapsed_s,
                "prompt": req.prompt,
                "token_ids": gen_ids if req.capture_token_ids else None,
                "prompt_token_ids": req.prompt_token_ids if req.capture_token_ids else None,
                "generated_token_ids": gen_ids,
                "raw_prompt_token_ids": req.prompt_token_ids,
                "metrics": metrics,
            }

            batch_prompt_tokens += prompt_len
            batch_completion_tokens += completion_tokens
            if self.enable_prefix_cache and req.session_id is not None:
                if row_hit:
                    batch_prefix_hits += 1
                    batch_prefix_reused += row_reused
                elif prefix_miss_recorded:
                    batch_prefix_misses += 1

            if not req.future.done():
                req.future.set_result((parsed, meta))

        with self._stats_lock:
            self._total_requests += batch_size
            self._total_batches += 1
            self._max_batch_size_observed = max(self._max_batch_size_observed, batch_size)
            self._total_prompt_tokens += batch_prompt_tokens
            self._total_completion_tokens += batch_completion_tokens
            self._total_prefill_ms += prefill_ms
            self._total_decode_ms += decode_ms
            self._prefix_cache_hits += batch_prefix_hits
            self._prefix_cache_misses += batch_prefix_misses
            self._prefix_tokens_reused += batch_prefix_reused
            self._compile_fallbacks += batch_compile_fallbacks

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
        session_id: str | None = None,
    ) -> tuple[ParsedInkling2Turn, dict[str, Any]]:
        """Run a synchronous HF ``model.generate`` turn (micro-batched when ``max_batch_size > 1``) and parse output."""
        req = self._prepare_request(
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=stop_token_ids,
            capture_token_ids=capture_token_ids,
            session_id=session_id,
        )
        if self._scheduler is not None:
            return self._scheduler.submit(req).result()
        self._execute_batch([req])
        return req.future.result()

    async def generate_turn_async(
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
        session_id: str | None = None,
    ) -> tuple[ParsedInkling2Turn, dict[str, Any]]:
        """Async turn generation that coalesces concurrent coroutines via ``MicroBatchScheduler`` when enabled."""
        if self._scheduler is not None:
            req = self._prepare_request(
                messages,
                tools=tools,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                stop_token_ids=stop_token_ids,
                capture_token_ids=capture_token_ids,
                session_id=session_id,
            )
            fut = self._scheduler.submit(req)
            return await asyncio.wrap_future(fut)
        return await asyncio.to_thread(
            self.generate_turn,
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=stop_token_ids,
            capture_token_ids=capture_token_ids,
            session_id=session_id,
        )

    def create_chat_completion(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        reasoning_effort: str | float | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        stop_token_ids: Sequence[int] | None = None,
        include_token_ids: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Run a synchronous turn and return an OpenAI ``/v1/chat/completions`` JSON-compatible dict."""
        parsed, meta = self.generate_turn(
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=stop_token_ids,
            capture_token_ids=include_token_ids,
            session_id=session_id,
        )
        return _build_chat_completion_response(
            parsed,
            meta,
            model_name=str(model or self.served_model_name),
            include_token_ids=include_token_ids,
        )

    def chat_completion(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        reasoning_effort: str | float | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        min_p: float | None = None,
        repetition_penalty: float | None = None,
        stop_token_ids: Sequence[int] | None = None,
        include_token_ids: bool = False,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Compatibility alias for :meth:`create_chat_completion` returning an OpenAI chat completion dict."""
        return self.create_chat_completion(
            messages,
            model=model,
            tools=tools,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=stop_token_ids,
            include_token_ids=include_token_ids,
            session_id=session_id,
        )

    async def request_turn(
        self,
        messages: Sequence[Mapping[str, Any]],
        config: RolloutConfig,
        effort: EpisodeEffort | None = None,
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        session_id: str | None = None,
    ) -> TurnGeneration:
        """Async ``episode_loop.play_episode`` turn callback returning a Halo :class:`TurnGeneration`."""
        effective_effort: str | float | None = None
        if effort is not None and effort.level is not None:
            effective_effort = effort.level
        elif config.chat_template_kwargs and "reasoning_effort" in config.chat_template_kwargs:
            effective_effort = config.chat_template_kwargs["reasoning_effort"]
        else:
            effective_effort = self.default_reasoning_effort

        parsed, meta = await self.generate_turn_async(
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
            session_id=session_id,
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
        """Stop micro-batch scheduler, clear session caches, release model references, and free CUDA memory."""
        if self._scheduler is not None:
            self._scheduler.close()
        self._static_prefix_caches.clear()
        self._prefix_cache.clear()
        with self._lock:
            self._adapter_switcher = None
            self._weight_switcher = None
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
    if isinstance(meta.get("metrics"), Mapping):
        response["metrics"] = dict(meta["metrics"])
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
            if path == "/v1/stats":
                self._send_json(HTTPStatus.OK, backend.get_stats())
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

            if path == "/v1/switch_adapter":
                adapter_path = body.get("adapter_path")
                if adapter_path is not None and not isinstance(adapter_path, str):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": {"message": "'adapter_path' must be a string or null"}},
                    )
                    return
                try:
                    result = backend.switch_adapter(adapter_path)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
                    return
                except Exception as exc:
                    logger.exception("switch_adapter failed")
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                    return
                self._send_json(HTTPStatus.OK, {"status": "ok", **result})
                return

            if path == "/v1/clear_session_cache":
                session_id = body.get("session_id")
                if session_id is not None and not isinstance(session_id, str):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": {"message": "'session_id' must be a string or null"}},
                    )
                    return
                cleared = backend.clear_session_cache(session_id)
                self._send_json(HTTPStatus.OK, {"status": "ok", "cleared_sessions": cleared})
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

                extra_body = body.get("extra_body")
                raw_session_id = body.get("session_id")
                if raw_session_id is None and isinstance(extra_body, Mapping):
                    raw_session_id = extra_body.get("session_id")
                if raw_session_id is not None and not isinstance(raw_session_id, str):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": {"message": "'session_id' must be a string or null"}},
                    )
                    return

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
                        session_id=raw_session_id,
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


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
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
    parser.add_argument(
        "--compile-decode-mode",
        "--compile_decode_mode",
        dest="compile_decode_mode",
        choices=("none", "reduce-overhead", "default"),
        default="none",
        help="Optional torch.compile StaticCache decode mode on CUDA (default: none).",
    )
    parser.add_argument(
        "--fail-on-compile-fallback",
        "--fail_on_compile_fallback",
        dest="fail_on_compile_fallback",
        action="store_true",
        default=False,
        help="Raise CompileFallbackError instead of silently falling back to uncompiled eager decode.",
    )
    parser.add_argument(
        "--max-cache-len",
        "--max_cache_len",
        dest="max_cache_len",
        type=int,
        default=8192,
        help="StaticCache max sequence length when compile-decode-mode is enabled (default: 8192).",
    )
    parser.add_argument(
        "--max-batch-size",
        "--max_batch_size",
        dest="max_batch_size",
        type=int,
        default=1,
        help="Max concurrent requests coalesced per micro-batch (default: 1).",
    )
    parser.add_argument(
        "--batch-wait-ms",
        "--batch_wait_ms",
        dest="batch_wait_ms",
        type=float,
        default=25.0,
        help="Max wait window in milliseconds to coalesce a micro-batch (default: 25.0).",
    )
    parser.add_argument(
        "--enable-prefix-cache",
        "--enable_prefix_cache",
        dest="enable_prefix_cache",
        action="store_true",
        help="Enable session-keyed incremental KV/conv prefix caching across multi-turn requests.",
    )
    parser.add_argument(
        "--think-cap-tokens",
        "--think_cap_tokens",
        dest="think_cap_tokens",
        type=int,
        default=None,
        help="Optional thinking token cap enforced via ThinkCapTransitionProcessor.",
    )
    parser.add_argument(
        "--guard-unclosed-fence",
        "--guard_unclosed_fence",
        dest="guard_unclosed_fence",
        action="store_true",
        default=False,
        help="Opt-in UnclosedFenceEOSMaskProcessor to prevent premature EOS inside open code fences (default: False).",
    )
    parser.add_argument(
        "--mimimo-control-plane-path",
        "--mimimo_control_plane_path",
        dest="mimimo_control_plane_path",
        default=None,
        help="Optional MiMiMo pass-untied control plane sidecar path or HF repo ID.",
    )
    parser.add_argument(
        "--use-option-a-loader",
        "--use_option_a_loader",
        dest="use_option_a_loader",
        action="store_true",
        default=False,
        help="Load merged Option-A checkpoint directly via load_inkling2_option_a with FP32 down_proj verification.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    return parser.parse_args(argv)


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
        compile_decode_mode=args.compile_decode_mode,
        fail_on_compile_fallback=bool(args.fail_on_compile_fallback),
        max_cache_len=args.max_cache_len,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        enable_prefix_cache=args.enable_prefix_cache,
        think_cap_tokens=args.think_cap_tokens,
        guard_unclosed_fence=args.guard_unclosed_fence,
        mimimo_control_plane_path=args.mimimo_control_plane_path,
        use_option_a_loader=bool(args.use_option_a_loader),
    )
    try:
        serve_http(backend, host=args.host, port=args.port)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
