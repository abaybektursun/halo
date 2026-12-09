"""CPU tests for Inkling-2-Mini native tool-calling parser, prompt canonicalizer, in-process backend, and HTTP server."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.request import Request, urlopen

import pytest
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration, play_episode, step_context_from_generation
from halo.rewards.samples import CUT_TOOL_CALLS_KEY
from scripts.environments.inference.local_hf_generator import ThinkCapTransitionProcessor
from scripts.environments.inference.serve_inkling2_openai import (
    INKLING2_EOS_TOKEN_IDS,
    InProcessInkling2ToolBackend,
    ParsedInkling2Turn,
    SessionPrefixCache,
    _parse_args,
    build_openai_app,
    canonicalize_messages_for_inkling2,
    parse_inkling2_turn,
    render_inkling2_prompt,
)

_CACHED_INKLING2_SNAPSHOTS = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots"
)


def _find_cached_inkling2_snapshot() -> Path | None:
    if not _CACHED_INKLING2_SNAPSHOTS.is_dir():
        return None
    snapshots = sorted(p for p in _CACHED_INKLING2_SNAPSHOTS.iterdir() if p.is_dir())
    return snapshots[0] if snapshots else None


# ---------------------------------------------------------------------------
# 1. parse_inkling2_turn tests
# ---------------------------------------------------------------------------


def test_parse_thinking_and_single_tool_call() -> None:
    raw = (
        "<|message_model|><|content_thinking|>Let me look that up.<|end_message|>"
        '<|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","args":{"query":"halo"}}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    parsed = parse_inkling2_turn(raw, completion_tokens=32, max_tokens=256, hit_eos=True)
    assert isinstance(parsed, ParsedInkling2Turn)
    assert parsed.reasoning_content == "Let me look that up."
    assert parsed.content == ""
    assert parsed.finish_reason == "tool_calls"
    assert parsed.malformed_tool_calls == 0
    assert parsed.had_unclosed_thinking is False
    assert parsed.raw_text == raw
    assert len(parsed.tool_calls) == 1
    tc = parsed.tool_calls[0]
    assert tc["id"].startswith("call_0_")
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "web_search"
    assert json.loads(tc["function"]["arguments"]) == {"query": "halo"}


def test_parse_thinking_and_parallel_two_tool_calls() -> None:
    raw = (
        "<|message_model|><|content_thinking|>Run both lookups in parallel.<|end_message|>"
        '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"NYC"}}<|end_message|>'
        '<|message_model|>get_time<|content_invoke_tool_json|>{"name":"get_time","arguments":{"tz":"UTC"}}<|end_message|>'
        "<|content_model_end_sampling|>"
    )
    parsed = parse_inkling2_turn(raw, completion_tokens=48, max_tokens=256, hit_eos=True)
    assert parsed.reasoning_content == "Run both lookups in parallel."
    assert parsed.content == ""
    assert parsed.finish_reason == "tool_calls"
    assert parsed.malformed_tool_calls == 0
    assert parsed.had_unclosed_thinking is False
    assert len(parsed.tool_calls) == 2
    assert parsed.tool_calls[0]["id"] != parsed.tool_calls[1]["id"]
    assert parsed.tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(parsed.tool_calls[0]["function"]["arguments"]) == {"city": "NYC"}
    assert parsed.tool_calls[1]["function"]["name"] == "get_time"
    assert json.loads(parsed.tool_calls[1]["function"]["arguments"]) == {"tz": "UTC"}


def test_parse_thinking_and_text_final_answer() -> None:
    raw = (
        "<|message_model|><|content_thinking|>2 + 2 = 4.<|end_message|>"
        "<|message_model|><|content_text|>The answer is 4.<|end_message|>"
        "<|content_model_end_sampling|>"
    )
    parsed = parse_inkling2_turn(raw, completion_tokens=20, max_tokens=256, hit_eos=True)
    assert parsed.reasoning_content == "2 + 2 = 4."
    assert parsed.content == "The answer is 4."
    assert parsed.tool_calls == []
    assert parsed.finish_reason == "stop"
    assert parsed.malformed_tool_calls == 0
    assert parsed.had_unclosed_thinking is False


def test_parse_unclosed_thinking_on_length_cutoff_never_leaks_to_content() -> None:
    raw = "<|message_model|><|content_thinking|>Still reasoning deeply when token budget expired..."
    parsed = parse_inkling2_turn(raw, completion_tokens=128, max_tokens=128, hit_eos=False)
    assert parsed.reasoning_content == "Still reasoning deeply when token budget expired..."
    assert parsed.content == ""
    assert parsed.tool_calls == []
    assert parsed.had_unclosed_thinking is True
    assert parsed.finish_reason == "length"


def test_parse_truncated_tool_call_json_on_length_cutoff() -> None:
    truncated_payload = '{"name":"write_file","args":{"path":"app.py","content":"def main():'
    raw = (
        "<|message_model|><|content_thinking|>Writing patch.<|end_message|>"
        f"<|message_model|>write_file<|content_invoke_tool_json|>{truncated_payload}"
    )
    parsed = parse_inkling2_turn(raw, completion_tokens=200, max_tokens=200, hit_eos=False)
    assert parsed.reasoning_content == "Writing patch."
    assert parsed.content == ""
    assert parsed.had_unclosed_thinking is False
    assert parsed.finish_reason == "length"
    assert parsed.malformed_tool_calls == 1
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0]["function"]["name"] == "write_file"
    assert parsed.tool_calls[0]["function"]["arguments"] == truncated_payload


def test_parse_truncated_tool_call_without_header_falls_back_to_unknown_tool() -> None:
    raw = '<|content_invoke_tool_json|>{"name":"broken","args":'
    parsed = parse_inkling2_turn(raw, completion_tokens=64, max_tokens=64, hit_eos=False)
    assert parsed.finish_reason == "length"
    assert parsed.malformed_tool_calls == 1
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0]["function"]["name"] == "unknown_tool"
    assert parsed.tool_calls[0]["function"]["arguments"] == '{"name":"broken","args":'


def test_parse_content_tool_error_and_invoke_tool_text_blocks() -> None:
    raw = (
        "<|message_model|><|content_tool_error|>Tool invocation rejected.<|end_message|>"
        "<|message_model|><|content_invoke_tool_text|> Retry carefully.<|end_message|>"
        "<|content_model_end_sampling|>"
    )
    parsed = parse_inkling2_turn(raw, completion_tokens=18, max_tokens=128, hit_eos=True)
    assert parsed.reasoning_content is None
    assert parsed.content == "Tool invocation rejected. Retry carefully."
    assert parsed.tool_calls == []
    assert parsed.finish_reason == "stop"


def test_parse_stop_on_eos_even_when_completion_tokens_equals_max_tokens() -> None:
    text_raw = "<|message_model|><|content_text|>Exact budget fit.<|end_message|><|content_model_end_sampling|>"
    parsed_text = parse_inkling2_turn(text_raw, completion_tokens=50, max_tokens=50, hit_eos=True)
    assert parsed_text.finish_reason == "stop"
    assert parsed_text.content == "Exact budget fit."

    tool_raw = (
        '<|message_model|>calc<|content_invoke_tool_json|>{"name":"calc","args":{"expr":"1+1"}}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    parsed_tool = parse_inkling2_turn(tool_raw, completion_tokens=50, max_tokens=50, hit_eos=True)
    assert parsed_tool.finish_reason == "tool_calls"
    assert len(parsed_tool.tool_calls) == 1


# ---------------------------------------------------------------------------
# 2. canonicalize_messages_for_inkling2 + render_inkling2_prompt tests
# ---------------------------------------------------------------------------


def test_canonicalize_messages_deep_copies_parses_args_and_maps_thinking() -> None:
    original = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Run search."},
        {
            "role": "assistant",
            "content": None,
            "thinking": "Need to invoke web_search.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query": "inkling2"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "broken_call", "arguments": '{"query": "truncated'},
                },
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "empty_call", "arguments": "   "},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "web_search", "content": {"hits": 3}},
    ]
    snapshot = copy.deepcopy(original)

    canon = canonicalize_messages_for_inkling2(original)

    # Original input must never be mutated.
    assert original == snapshot

    assistant = canon[2]
    assert assistant["reasoning_content"] == "Need to invoke web_search."
    assert assistant["content"] == ""
    assert assistant["tool_calls"][0]["function"]["arguments"] == {"query": "inkling2"}
    assert assistant["tool_calls"][1]["function"]["arguments"] == {"_raw": '{"query": "truncated'}
    assert assistant["tool_calls"][2]["function"]["arguments"] == {}

    tool_msg = canon[3]
    assert tool_msg["role"] == "tool"
    assert tool_msg["name"] == "web_search"
    assert tool_msg["tool_call_id"] == "call_1"
    assert isinstance(tool_msg["content"], str)
    assert json.loads(tool_msg["content"]) == {"hits": 3}


def test_canonicalize_does_not_overwrite_existing_reasoning_content() -> None:
    msgs = [
        {
            "role": "assistant",
            "content": "Hi",
            "thinking": "ignored thinking",
            "reasoning_content": "kept reasoning",
        }
    ]
    canon = canonicalize_messages_for_inkling2(msgs)
    assert canon[0]["reasoning_content"] == "kept reasoning"


def test_render_inkling2_prompt_falls_back_on_minimal_mock_tokenizer() -> None:
    class _MinimalTokenizer:
        def __init__(self) -> None:
            self.last_messages: list[dict[str, Any]] | None = None

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            assert tokenize is False
            assert add_generation_prompt is True
            self.last_messages = messages
            return f"rendered:{len(messages)}"

    tok = _MinimalTokenizer()
    rendered = render_inkling2_prompt(
        tok,
        [{"role": "user", "content": "Hello"}],
        tools=[{"type": "function", "function": {"name": "ping", "parameters": {}}}],
        reasoning_effort="low",
    )
    assert rendered == "rendered:1"
    assert tok.last_messages == [{"role": "user", "content": "Hello"}]


def test_render_inkling2_prompt_with_real_cached_tokenizer() -> None:
    snapshot_dir = _find_cached_inkling2_snapshot()
    if snapshot_dir is None:
        pytest.skip("Cached Inkling-2-Mini tokenizer snapshot not found locally")

    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_dir), local_files_only=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What is Halo?"},
        {
            "role": "assistant",
            "content": "",
            "thinking": "Let me search for Halo.",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query": "Halo framework"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_abc",
            "name": "web_search",
            "content": "Halo is an RL/SFT framework.",
        },
    ]

    rendered = render_inkling2_prompt(tokenizer, messages, tools=tools, reasoning_effort="low")
    assert "<|message_system|>tool_declare<|content_xml|>" in rendered
    assert "Thinking effort level: 0.2" in rendered
    assert "<|content_thinking|>Let me search for Halo.<|end_message|>" in rendered
    assert (
        '<|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","args":{"query":"Halo framework"}}<|end_message|>'
        in rendered
    )
    assert "<|message_tool|>web_search<|content_text|>Halo is an RL/SFT framework.<|end_message|>" in rendered

    # Also verify malformed historical JSON arguments render cleanly without TemplateError.
    malformed_messages = copy.deepcopy(messages)
    malformed_messages[2]["tool_calls"][0]["function"]["arguments"] = '{"query": "unterminated'
    rendered_malformed = render_inkling2_prompt(tokenizer, malformed_messages, tools=tools, reasoning_effort="low")
    assert "<|content_invoke_tool_json|>" in rendered_malformed
    assert '"_raw":"{\\"query\\": \\"unterminated"' in rendered_malformed


# ---------------------------------------------------------------------------
# 3. InProcessInkling2ToolBackend + episode_loop.play_episode tests
# ---------------------------------------------------------------------------


class _TinyMockTokenizer:
    """Deterministic character/token mock tokenizer supporting Inkling-2 special tokens."""

    def __init__(self, responses: list[str]) -> None:
        self.eos_token_id = INKLING2_EOS_TOKEN_IDS[0]
        self.pad_token_id = INKLING2_EOS_TOKEN_IDS[1]
        self.unk_token_id = 0
        self._id_to_str: dict[int, str] = {
            INKLING2_EOS_TOKEN_IDS[0]: "<|content_model_end_sampling|>",
            INKLING2_EOS_TOKEN_IDS[1]: "<|endoftext|>",
            200010: "<|end_message|>",
        }
        self._str_to_id: dict[str, int] = {v: k for k, v in self._id_to_str.items()}
        self._next_id = 100
        self.encoded_responses: list[list[int]] = [self._register_response(r) for r in responses]
        self.applied_calls: list[dict[str, Any]] = []

    def _alloc(self, piece: str) -> int:
        if piece not in self._str_to_id:
            tid = self._next_id
            self._next_id += 1
            self._str_to_id[piece] = tid
            self._id_to_str[tid] = piece
        return self._str_to_id[piece]

    def _register_response(self, text: str) -> list[int]:
        eos_marker = "<|content_model_end_sampling|>"
        if text.endswith(eos_marker):
            body = text[: -len(eos_marker)]
            return [self._alloc(body), INKLING2_EOS_TOKEN_IDS[0]]
        return [self._alloc(text)]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._str_to_id.get(token, self.unk_token_id)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        reasoning_effort: str | float | None = None,
    ) -> str:
        self.applied_calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "reasoning_effort": reasoning_effort,
            }
        )
        return f"PROMPT(turns={len(messages)},effort={reasoning_effort})"

    def __call__(self, prompt: str, *, return_tensors: str = "pt", add_special_tokens: bool = False) -> dict[str, Any]:
        del return_tensors, add_special_tokens
        ids = [10, 11, 12]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        }

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(self._id_to_str.get(int(tid), f"<tok:{tid}>") for tid in token_ids)


class _TinyMockModel:
    """Mock HF CausalLM returning scripted token IDs and recording ``generate`` kwargs."""

    def __init__(self, scripted_token_ids: list[list[int]]) -> None:
        self.device = torch.device("cpu")
        self._scripted = list(scripted_token_ids)
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.generate_calls.append(dict(kwargs))
        input_ids: torch.Tensor = kwargs["input_ids"]
        max_new = int(kwargs["max_new_tokens"])
        next_ids = self._scripted.pop(0)[:max_new]
        gen_tensor = torch.tensor([next_ids], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen_tensor], dim=1)


class _TwoTurnToolEnv(EnvironmentBase):
    """Minimal multi-turn tool environment exercising ``episode_loop.play_episode``."""

    def __init__(self) -> None:
        super().__init__(max_turns=4, carry_reasoning=True)

    def get_tools_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "lookup_secret",
                    "description": "Look up a secret value.",
                    "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
                },
            }
        ]

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        return self._init_trajectory(prompt, context)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        tool_calls = ctx.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                args = json.loads(tc["function"]["arguments"])
                trajectory.add_message(
                    Message.tool(
                        f"secret_for_{args['key']}=42",
                        tool_call_id=tc["id"],
                        name=tc["function"]["name"],
                    )
                )
            return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        del context
        last_text = trajectory.last_assistant_message().content
        return EpisodeGrade(objective=1.0 if "42" in last_text else 0.0)


def test_inprocess_backend_request_turn_and_play_episode() -> None:
    turn1_raw = (
        "<|message_model|><|content_thinking|>Call lookup_secret.<|end_message|>"
        '<|message_model|>lookup_secret<|content_invoke_tool_json|>{"name":"lookup_secret","args":{"key":"alpha"}}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    turn2_raw = (
        "<|message_model|><|content_thinking|>Got 42.<|end_message|>"
        "<|message_model|><|content_text|>The secret value is 42.<|end_message|>"
        "<|content_model_end_sampling|>"
    )
    tok = _TinyMockTokenizer([turn1_raw, turn2_raw])
    model = _TinyMockModel(tok.encoded_responses)
    env = _TwoTurnToolEnv()

    backend = InProcessInkling2ToolBackend(
        model=model,
        tokenizer=tok,
        tools=env.get_tools_schema(),
        default_reasoning_effort="low",
        device="cpu",
    )

    rollout = RolloutConfig(
        temperature=0.0,
        max_tokens=128,
        capture_token_ids=True,
        # Even if a caller passes <|end_message|> (200010), backend must exclude it from eos_token_id.
        stop_token_ids=[200010, 200006],
    )
    effort = EpisodeEffort(level="medium", thinking_cap=None, max_tokens=128)

    played = asyncio.run(
        play_episode(
            env,
            "Find secret alpha",
            None,
            effort,
            backend.request_turn,
            rollout,
            log_prefix="test_inkling2",
            keep_lost=lambda _exc: False,
        )
    )

    assert played.lost_turn is None
    assert played.trajectory.done is True
    assert played.trajectory.truncated is False
    assert played.trajectory.total_reward == 1.0
    assert len(played.turns) == 2
    assert isinstance(played.turns[0], TurnGeneration)
    assert played.turns[0].finish_reason == "tool_calls"
    assert played.turns[0].reasoning == "Call lookup_secret."
    assert played.turns[0].tool_calls[0]["function"]["name"] == "lookup_secret"
    assert played.turns[0].token_ids is not None
    assert played.turns[0].prompt_token_ids == [10, 11, 12]

    assert played.turns[1].finish_reason == "stop"
    assert played.turns[1].text == "The secret value is 42."
    assert played.turns[1].reasoning == "Got 42."

    # Verify HF generate used DynamicCache and NEVER stopped on <|end_message|> (200010).
    for call in model.generate_calls:
        assert call["use_cache"] is True
        assert call["cache_implementation"] == "dynamic"
        assert set(INKLING2_EOS_TOKEN_IDS).issubset(set(call["eos_token_id"]))
        assert 200010 not in call["eos_token_id"]

    # Verify turn 2 canonicalized turn 1's wire-form JSON arguments into a dict before template rendering.
    turn2_rendered_msgs = tok.applied_calls[1]["messages"]
    assert turn2_rendered_msgs[1]["role"] == "assistant"
    assert turn2_rendered_msgs[1]["reasoning_content"] == "Call lookup_secret."
    assert turn2_rendered_msgs[1]["tool_calls"][0]["function"]["arguments"] == {"key": "alpha"}
    assert tok.applied_calls[1]["reasoning_effort"] == "medium"

    backend.close()
    assert backend.model is None


def test_truncated_tool_call_routes_to_cut_tool_calls_key() -> None:
    truncated_raw = (
        "<|message_model|><|content_thinking|>Start editing.<|end_message|>"
        '<|message_model|>edit_file<|content_invoke_tool_json|>{"name":"edit_file","args":{"path":"x.py"'
    )
    tok = _TinyMockTokenizer([truncated_raw])
    model = _TinyMockModel(tok.encoded_responses)
    backend = InProcessInkling2ToolBackend(model=model, tokenizer=tok, device="cpu")
    rollout = RolloutConfig(temperature=0.0, max_tokens=1)
    effort = EpisodeEffort(level="low", thinking_cap=None, max_tokens=1)

    gen = asyncio.run(backend.request_turn([{"role": "user", "content": "Edit x.py"}], rollout, effort))
    assert gen.finish_reason == "length"
    assert len(gen.tool_calls) == 1
    assert gen.tool_calls[0]["function"]["name"] == "edit_file"

    step_ctx = step_context_from_generation({}, gen)
    assert "tool_calls" not in step_ctx
    assert CUT_TOOL_CALLS_KEY in step_ctx
    assert step_ctx[CUT_TOOL_CALLS_KEY][0]["function"]["name"] == "edit_file"


# ---------------------------------------------------------------------------
# 4. Localhost OpenAI HTTP server tests
# ---------------------------------------------------------------------------


def _http_json(url: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_localhost_openai_http_server_endpoints() -> None:
    reply_raw = (
        "<|message_model|><|content_thinking|>Checking.<|end_message|>"
        '<|message_model|>ping<|content_invoke_tool_json|>{"name":"ping","args":{"host":"127.0.0.1"}}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    tok = _TinyMockTokenizer([reply_raw])
    model = _TinyMockModel(tok.encoded_responses)
    backend = InProcessInkling2ToolBackend(
        model=model,
        tokenizer=tok,
        served_model_name="inkling2-mini-test",
        device="cpu",
    )
    server = build_openai_app(backend, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        status, health = _http_json(f"{base}/health")
        assert status == 200
        assert health == {"status": "ok", "model": "inkling2-mini-test"}

        status, models = _http_json(f"{base}/v1/models")
        assert status == 200
        assert models["data"][0]["id"] == "inkling2-mini-test"

        status, completion = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "inkling2-mini-test",
                "messages": [{"role": "user", "content": "Ping localhost"}],
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {}}}],
                "max_tokens": 64,
                "temperature": 0.0,
                "reasoning_effort": "low",
                "return_token_ids": True,
            },
        )
        assert status == 200
        choice = completion["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["reasoning_content"] == "Checking."
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "ping"
        assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"host": "127.0.0.1"}
        assert completion["prompt_token_ids"] == [10, 11, 12]
        assert completion["usage"]["prompt_tokens"] == 3
        assert completion["usage"]["completion_tokens"] == 2

        status, detok = _http_json(
            f"{base}/detokenize",
            {"model": "inkling2-mini-test", "tokens": [INKLING2_EOS_TOKEN_IDS[0]]},
        )
        assert status == 200
        assert detok == {"prompt": "<|content_model_end_sampling|>"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# ---------------------------------------------------------------------------
# 5. Micro-batching, SessionPrefixCache, Adapter Hot-Switching, Compile Fallback & CLI tests
# ---------------------------------------------------------------------------


class _VarLenPromptTokenizer:
    """Mock tokenizer that encodes prompts to variable-length deterministic token sequences."""

    def __init__(self) -> None:
        self.eos_token_id = INKLING2_EOS_TOKEN_IDS[0]
        self.pad_token_id = 999
        self.unk_token_id = 0
        self._str_to_id: dict[str, int] = {
            "<|content_model_end_sampling|>": INKLING2_EOS_TOKEN_IDS[0],
            "<|endoftext|>": INKLING2_EOS_TOKEN_IDS[1],
            "<|end_message|>": 200010,
            "<|message_model|>": 200011,
            "<|content_text|>": 200012,
        }
        self._id_to_str: dict[int, str] = {v: k for k, v in self._str_to_id.items()}
        self._next_id = 100

    def _alloc(self, token: str) -> int:
        if token not in self._str_to_id:
            tid = self._next_id
            self._next_id += 1
            self._str_to_id[token] = tid
            self._id_to_str[tid] = token
        return self._str_to_id[token]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._str_to_id.get(token, self.unk_token_id)

    def register_text(self, text: str) -> int:
        return self._alloc(text)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        reasoning_effort: str | float | None = None,
    ) -> str:
        del tools, tokenize, add_generation_prompt, reasoning_effort
        return " ".join(f"{m['role']}:{m.get('content', '')}" for m in messages)

    def __call__(self, prompt: str, *, return_tensors: str = "pt", add_special_tokens: bool = False) -> dict[str, Any]:
        del return_tensors, add_special_tokens
        ids = [self._alloc(part) for part in prompt.split()]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(self._id_to_str.get(int(tid), f"<tok:{tid}>") for tid in token_ids)


class _BatchedEchoMockModel:
    """Mock model inspecting left-padded batches and emitting a distinct response per row's last prompt token."""

    def __init__(self, tok: _VarLenPromptTokenizer, reply_by_last_tok: dict[int, list[int]]) -> None:
        self.device = torch.device("cpu")
        self._tok = tok
        self._reply_by_last_tok = reply_by_last_tok
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.generate_calls.append(
            {
                "input_ids": kwargs["input_ids"].clone(),
                "attention_mask": kwargs["attention_mask"].clone(),
                "max_new_tokens": kwargs["max_new_tokens"],
                "cache_implementation": kwargs.get("cache_implementation"),
                "logits_processor": kwargs.get("logits_processor"),
            }
        )
        input_ids: torch.Tensor = kwargs["input_ids"]
        max_new = int(kwargs["max_new_tokens"])
        batch_size = int(input_ids.shape[0])
        pad_id = int(kwargs.get("pad_token_id", self._tok.pad_token_id))

        rows: list[list[int]] = []
        max_gen = 0
        for i in range(batch_size):
            last_tok = int(input_ids[i, -1].item())
            gen = list(self._reply_by_last_tok[last_tok])[:max_new]
            rows.append(gen)
            max_gen = max(max_gen, len(gen))

        gen_mat = torch.full((batch_size, max_gen), pad_id, dtype=torch.long, device=input_ids.device)
        for i, gen in enumerate(rows):
            if gen:
                gen_mat[i, : len(gen)] = torch.tensor(gen, dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen_mat], dim=1)


def test_micro_batch_coalesces_four_concurrent_threads_with_left_padding() -> None:
    tok = _VarLenPromptTokenizer()
    prompts = [
        "a b",
        "c d e f",
        "g h i",
        "j k l m n",
    ]
    reply_map: dict[int, list[int]] = {}
    for idx, text in enumerate(prompts):
        last_piece = text.split()[-1]
        last_id = tok.register_text(last_piece)
        body_id = tok.register_text(f"<|message_model|><|content_text|>resp_{idx}<|end_message|>")
        reply_map[last_id] = [body_id, INKLING2_EOS_TOKEN_IDS[0]]

    model = _BatchedEchoMockModel(tok, reply_map)
    backend = InProcessInkling2ToolBackend(
        model=model,
        tokenizer=tok,
        device="cpu",
        max_batch_size=4,
        batch_wait_ms=200.0,
    )
    barrier = threading.Barrier(4)

    def _run_one(idx: int) -> tuple[ParsedInkling2Turn, dict[str, Any]]:
        barrier.wait(timeout=2.0)
        return backend.generate_turn([{"role": "user", "content": prompts[idx]}], max_tokens=16)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_run_one, i) for i in range(4)]
            results = [f.result(timeout=5.0) for f in futs]

        assert len(model.generate_calls) == 1
        call = model.generate_calls[0]
        assert call["input_ids"].shape == (4, 5)
        assert call["attention_mask"].shape == (4, 5)

        # Verify left-padding alignment (leading 0s in attention_mask match pad_token_id in input_ids).
        for row_i in range(4):
            mask_row = call["attention_mask"][row_i].tolist()
            ids_row = call["input_ids"][row_i].tolist()
            first_one = mask_row.index(1)
            assert all(m == 0 for m in mask_row[:first_one])
            assert all(m == 1 for m in mask_row[first_one:])
            assert all(tid == tok.pad_token_id for tid in ids_row[:first_one])

        for idx, (parsed, meta) in enumerate(results):
            assert parsed.content == f"resp_{idx}"
            assert parsed.finish_reason == "stop"
            assert meta["metrics"]["batch_size"] == 4
            assert meta["metrics"]["compile_decode_mode"] == "none"

        stats = backend.get_stats()
        assert stats["total_requests"] == 4
        assert stats["total_batches"] == 1
        assert stats["avg_batch_size"] == 4.0
        assert stats["max_batch_size_observed"] == 4
    finally:
        backend.close()


def test_micro_batch_coalesces_concurrent_async_coroutines_with_per_row_max_tokens() -> None:
    tok = _VarLenPromptTokenizer()
    prompts = ["alpha", "beta gamma", "delta epsilon zeta", "eta"]
    reply_map: dict[int, list[int]] = {}
    for idx, text in enumerate(prompts):
        rendered = tok.apply_chat_template([{"role": "user", "content": text}])
        last_id = int(tok(rendered)["input_ids"][0, -1].item())
        t1 = tok.register_text(f"<|message_model|><|content_text|>out_{idx}")
        t2 = tok.register_text("_tail<|end_message|>")
        reply_map[last_id] = [t1, t2, INKLING2_EOS_TOKEN_IDS[0]]

    model = _BatchedEchoMockModel(tok, reply_map)
    backend = InProcessInkling2ToolBackend(
        model=model,
        tokenizer=tok,
        device="cpu",
        max_batch_size=4,
        batch_wait_ms=150.0,
    )

    async def _run_all() -> list[tuple[ParsedInkling2Turn, dict[str, Any]]]:
        return await asyncio.gather(
            backend.generate_turn_async([{"role": "user", "content": prompts[0]}], max_tokens=1),
            backend.generate_turn_async([{"role": "user", "content": prompts[1]}], max_tokens=8),
            backend.generate_turn_async([{"role": "user", "content": prompts[2]}], max_tokens=8),
            backend.generate_turn_async([{"role": "user", "content": prompts[3]}], max_tokens=8),
        )

    try:
        results = asyncio.run(_run_all())
        assert len(model.generate_calls) == 1
        assert model.generate_calls[0]["max_new_tokens"] == 8

        # Row 0 had max_tokens=1 -> truncated cleanly to 1 token with finish_reason="length".
        assert results[0][0].content == "out_0"
        assert results[0][0].finish_reason == "length"
        assert results[0][1]["completion_tokens"] == 1

        # Rows 1..3 had max_tokens=8 -> full completion + EOS stop.
        for idx in (1, 2, 3):
            assert results[idx][0].content == f"out_{idx}_tail"
            assert results[idx][0].finish_reason == "stop"
            assert results[idx][1]["metrics"]["batch_size"] == 4
    finally:
        backend.close()


class _FakeInklingCacheLayer:
    def __init__(self, seq_len: int) -> None:
        self.keys = torch.arange(seq_len, dtype=torch.float32).view(1, 1, seq_len, 1)
        self.values = self.keys * 2.0
        self.conv_states = {0: torch.full((1, 4, 4), float(seq_len))}
        self.recurrent_states = {0: None}
        self.is_conv_states_initialized = {0: True}


class _FakeInklingCache:
    """Minimal cache mimicking Inkling-2 ``DynamicCache`` with KV tensors and ``conv_states``."""

    def __init__(self, seq_len: int) -> None:
        self.layers = [_FakeInklingCacheLayer(seq_len)]

    def get_seq_length(self) -> int:
        return int(self.layers[0].keys.shape[2])


class _PrefixCacheMockModel:
    """Mock model returning ``_FakeInklingCache`` and verifying cached prefix reuse without mutation."""

    def __init__(self, tok: _VarLenPromptTokenizer, reply_texts: list[str]) -> None:
        self.device = torch.device("cpu")
        self._tok = tok
        self._replies = [[tok.register_text(txt), INKLING2_EOS_TOKEN_IDS[0]] for txt in reply_texts]
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> Any:
        pkv = kwargs.get("past_key_values") or kwargs.get("cache")
        received_len = pkv.get_seq_length() if pkv is not None else 0
        # Deliberately mutate incoming cache tensors to prove SessionPrefixCache cloned its snapshot safely.
        if pkv is not None:
            pkv.layers[0].keys.zero_()
            pkv.layers[0].conv_states[0].zero_()

        self.calls.append(
            {
                "input_len": int(kwargs["input_ids"].shape[1]),
                "had_cache": pkv is not None,
                "received_cache_len": received_len,
                "cache_implementation": kwargs.get("cache_implementation"),
                "return_dict_in_generate": kwargs.get("return_dict_in_generate"),
            }
        )
        input_ids: torch.Tensor = kwargs["input_ids"]
        gen = self._replies.pop(0)
        gen_t = torch.tensor([gen], dtype=torch.long, device=input_ids.device)
        seq = torch.cat([input_ids, gen_t], dim=1)
        # Match HF generate semantics: cache holds seq_len - 1 tokens (prompt + generated[:-1]).
        out_cache = _FakeInklingCache(int(seq.shape[1]) - 1)
        if kwargs.get("return_dict_in_generate"):
            return SimpleNamespace(sequences=seq, past_key_values=out_cache)
        return seq


def test_session_prefix_cache_hit_miss_compaction_and_immutability() -> None:
    tok = _VarLenPromptTokenizer()
    replies = [
        "<|message_model|><|content_text|>t0<|end_message|>",
        "<|message_model|><|content_text|>t1<|end_message|>",
        "<|message_model|><|content_text|>t2<|end_message|>",
        "<|message_model|><|content_text|>t3<|end_message|>",
    ]
    model = _PrefixCacheMockModel(tok, replies)
    backend = InProcessInkling2ToolBackend(
        model=model,
        tokenizer=tok,
        device="cpu",
        enable_prefix_cache=True,
    )

    # Turn 0: cold miss, populates cache with prompt + first generated token (prompt_len + 1 = 3).
    p0, m0 = backend.generate_turn([{"role": "user", "content": "one two"}], session_id="ep-1")
    assert p0.content == "t0"
    assert m0["metrics"]["prefix_cache_hit"] is False
    assert m0["metrics"]["prefix_tokens_reused"] == 0
    assert model.calls[0]["had_cache"] is False
    assert model.calls[0]["cache_implementation"] == "dynamic"

    # Turn 1: append-only growth extending exact Turn 0 cached prefix (prompt + t0 token + new user turn).
    p1, m1 = backend.generate_turn(
        [
            {"role": "user", "content": "one two"},
            {"role": "assistant", "content": "t0"},
        ],
        session_id="ep-1",
    )
    # Note: _VarLenPromptTokenizer encodes Turn 0 prompt as ["user:one", "two"] (2 tokens),
    # and Turn 0 generated [tok("...t0..."), EOS]; to ensure exact token prefix match on Turn 1,
    # also test exact prefix extension below via direct message alignment!
    assert p1.content == "t1"

    # Now drive exact append-only token match using matching prefix tokens:
    backend.clear_session_cache()
    model2 = _PrefixCacheMockModel(tok, replies)
    # Override apply_chat_template to emit space-separated tokens matching exact append-only growth.
    backend2 = InProcessInkling2ToolBackend(
        model=model2,
        tokenizer=tok,
        device="cpu",
        enable_prefix_cache=True,
    )
    # Turn 0: 3 prompt tokens -> generates 2 tokens ([body, EOS]) -> cache stores first 4 tokens.
    # For a clean append-only test, make model cache exactly prompt_len tokens (3) and check Turn 1 (5 tokens).
    orig_gen = model2.generate

    def _prompt_len_cache_gen(**kwargs: Any) -> Any:
        res = orig_gen(**kwargs)
        prompt_len = int(kwargs["input_ids"].shape[1])
        return SimpleNamespace(sequences=res.sequences, past_key_values=_FakeInklingCache(prompt_len))

    model2.generate = _prompt_len_cache_gen  # type: ignore[method-assign]

    _, meta0 = backend2.generate_turn([{"role": "user", "content": "alpha beta"}], session_id="sess-1")
    assert meta0["metrics"]["prefix_cache_hit"] is False
    assert meta0["metrics"]["prefix_tokens_reused"] == 0
    assert model2.calls[0]["had_cache"] is False

    # Turn 1 appends a second message -> prompt starts with exact Turn 0 prompt tokens -> HIT!
    _, meta1 = backend2.generate_turn(
        [
            {"role": "user", "content": "alpha beta"},
            {"role": "user", "content": "gamma delta"},
        ],
        session_id="sess-1",
    )
    assert meta1["metrics"]["prefix_cache_hit"] is True
    assert meta1["metrics"]["prefix_tokens_reused"] == 2
    assert model2.calls[1]["had_cache"] is True
    assert model2.calls[1]["received_cache_len"] == 2
    assert model2.calls[1]["cache_implementation"] is None

    # Turn 2 compacts/rewrites history (prefix changed) -> MISS + clean cache refresh!
    _, meta2 = backend2.generate_turn(
        [{"role": "user", "content": "compacted summary"}],
        session_id="sess-1",
    )
    assert meta2["metrics"]["prefix_cache_hit"] is False
    assert meta2["metrics"]["prefix_tokens_reused"] == 0
    assert model2.calls[2]["had_cache"] is False
    assert model2.calls[2]["cache_implementation"] == "dynamic"

    # Turn 3 extends Turn 2's compacted history -> HIT again!
    _, meta3 = backend2.generate_turn(
        [
            {"role": "user", "content": "compacted summary"},
            {"role": "user", "content": "next step"},
        ],
        session_id="sess-1",
    )
    assert meta3["metrics"]["prefix_cache_hit"] is True
    assert meta3["metrics"]["prefix_tokens_reused"] == 2

    stats = backend2.get_stats()
    assert stats["prefix_cache_hits"] == 2
    assert stats["prefix_cache_misses"] == 2
    assert stats["prefix_tokens_reused"] == 4
    assert stats["prefix_cache_sessions"] == 1


def test_session_prefix_cache_real_gpt2_exact_continuation() -> None:
    """Verify SessionPrefixCache continuation matches fresh prefill bit-for-bit on a real HF CausalLM."""
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=128, n_embd=32, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=2)
    hf_model = GPT2LMHeadModel(cfg).eval()

    class _IntTokenizer:
        eos_token_id = 2
        pad_token_id = 0
        unk_token_id = 3

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tools: Any = None,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            reasoning_effort: Any = None,
        ) -> str:
            del tools, tokenize, add_generation_prompt, reasoning_effort
            return " ".join(str(m["content"]) for m in messages)

        def __call__(
            self, prompt: str, *, return_tensors: str = "pt", add_special_tokens: bool = False
        ) -> dict[str, Any]:
            del return_tensors, add_special_tokens
            ids = [int(tok) for tok in prompt.split()]
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }

        def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return " ".join(str(t) for t in token_ids)

    tok = _IntTokenizer()
    cached_backend = InProcessInkling2ToolBackend(
        model=hf_model,
        tokenizer=tok,
        device="cpu",
        enable_prefix_cache=True,
    )
    fresh_backend = InProcessInkling2ToolBackend(
        model=hf_model,
        tokenizer=tok,
        device="cpu",
        enable_prefix_cache=False,
    )

    _, m0 = cached_backend.generate_turn([{"role": "user", "content": "10 11 12 13"}], max_tokens=3, session_id="gpt2")
    assert m0["metrics"]["prefix_cache_hit"] is False
    turn0_gen = " ".join(str(t) for t in m0["generated_token_ids"])

    # Turn 1 appends Turn 0's generated tokens + new user tokens "20 21".
    turn1_msgs = [
        {"role": "user", "content": "10 11 12 13"},
        {"role": "assistant", "content": turn0_gen},
        {"role": "user", "content": "20 21"},
    ]
    _, m1_cached = cached_backend.generate_turn(turn1_msgs, max_tokens=4, session_id="gpt2")
    _, m1_fresh = fresh_backend.generate_turn(turn1_msgs, max_tokens=4)

    assert m1_cached["metrics"]["prefix_cache_hit"] is True
    assert m1_cached["metrics"]["prefix_tokens_reused"] == 4 + len(m0["generated_token_ids"]) - 1
    assert m1_cached["generated_token_ids"] == m1_fresh["generated_token_ids"]


def test_session_prefix_cache_lru_eviction_and_clear() -> None:
    cache = SessionPrefixCache(max_sessions=2)
    cache.put("s1", [1, 2], _FakeInklingCache(2))
    cache.put("s2", [3, 4], _FakeInklingCache(2))
    assert cache.size == 2

    # Touch s1 so s2 becomes LRU, and verify mutating returned clone never corrupts stored KV or conv_states.
    hit = cache.get_matching_prefix("s1", [1, 2, 99])
    assert hit is not None
    cloned_cache, reused = hit
    assert reused == 2
    cloned_cache.layers[0].keys.zero_()
    cloned_cache.layers[0].conv_states[0].zero_()
    hit_again = cache.get_matching_prefix("s1", [1, 2, 99])
    assert hit_again is not None
    assert float(hit_again[0].layers[0].keys.sum().item()) > 0.0
    assert float(hit_again[0].layers[0].conv_states[0].sum().item()) > 0.0

    # Inserting s3 must evict s2 (LRU), keeping s1 and s3.
    cache.put("s3", [5, 6], _FakeInklingCache(2))
    assert cache.size == 2
    assert cache.evictions == 1
    assert cache.get_matching_prefix("s2", [3, 4, 99]) is None
    assert cache.get_matching_prefix("s1", [1, 2, 100]) is not None
    assert cache.get_matching_prefix("s3", [5, 6, 100]) is not None

    assert cache.clear("s1") == 1
    assert cache.clear("s1") == 0
    assert cache.size == 1
    assert cache.clear() == 1
    assert cache.size == 0


def test_switch_adapter_clears_prefix_cache_and_updates_active_adapter() -> None:
    class _MockPeftModel:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.peft_config: dict[str, Any] = {}
            self.events: list[tuple[str, Any]] = []

        def unmerge_adapter(self) -> None:
            self.events.append(("unmerge", None))

        def enable_adapter_layers(self) -> None:
            self.events.append(("enable", None))

        def disable_adapter_layers(self) -> None:
            self.events.append(("disable", None))

        def load_adapter(self, path: str, adapter_name: str = "default") -> None:
            assert "." not in adapter_name
            self.peft_config[adapter_name] = {"path": path}
            self.events.append(("load", (path, adapter_name)))

        def set_adapter(self, adapter_name: str) -> None:
            self.events.append(("set", adapter_name))

        def merge_adapter(self) -> None:
            self.events.append(("merge", None))

        def generate(self, **kwargs: Any) -> Any:
            inp = kwargs["input_ids"]
            gen = torch.tensor([[INKLING2_EOS_TOKEN_IDS[0]]], dtype=torch.long)
            seq = torch.cat([inp, gen], dim=1)
            return SimpleNamespace(sequences=seq, past_key_values=_FakeInklingCache(int(inp.shape[1])))

    tok = _VarLenPromptTokenizer()
    model = _MockPeftModel()
    backend = InProcessInkling2ToolBackend(
        model=model,
        tokenizer=tok,
        device="cpu",
        merge_adapter=True,
        enable_prefix_cache=True,
    )

    backend.generate_turn([{"role": "user", "content": "hello world"}], session_id="s-adapter")
    assert backend.get_stats()["prefix_cache_sessions"] == 1

    res1 = backend.switch_adapter("/tmp/ckpt.v1/lora_a")
    assert res1["previous_adapter"] is None
    assert res1["active_adapter"] == "/tmp/ckpt.v1/lora_a"
    assert res1["cleared_sessions"] == 1
    assert res1["method"] == "peft_adapter_swap"
    assert backend.active_adapter == "/tmp/ckpt.v1/lora_a"
    assert backend.served_model_name == "/tmp/ckpt.v1/lora_a"
    assert backend.get_stats()["prefix_cache_sessions"] == 0
    assert any(ev[0] == "load" and ev[1][0] == "/tmp/ckpt.v1/lora_a" for ev in model.events)
    assert ("merge", None) in model.events

    # Switching back to None restores base weights and disables adapter layers.
    res2 = backend.switch_adapter(None)
    assert res2["previous_adapter"] == "/tmp/ckpt.v1/lora_a"
    assert res2["active_adapter"] is None
    assert res2["method"] == "peft_disable_adapter"
    assert ("disable", None) in model.events
    assert backend.get_stats()["adapter_switches"] == 2


def test_compile_decode_fallback_on_cpu_and_runtime_error() -> None:
    reply_raw = "<|message_model|><|content_text|>Fallback works.<|end_message|><|content_model_end_sampling|>"
    tok = _TinyMockTokenizer([reply_raw, reply_raw])
    model = _TinyMockModel(tok.encoded_responses)

    # 1. Non-CUDA CPU backend gracefully falls back to eager DynamicCache.
    backend = InProcessInkling2ToolBackend(
        model=model,
        tokenizer=tok,
        device="cpu",
        compile_decode_mode="reduce-overhead",
        max_cache_len=4096,
    )
    parsed, meta = backend.generate_turn([{"role": "user", "content": "hi"}], max_tokens=16)
    assert parsed.content == "Fallback works."
    assert meta["metrics"]["compile_decode_mode"] == "none"
    assert model.generate_calls[0]["cache_implementation"] == "dynamic"
    assert "compile_config" not in model.generate_calls[0]
    assert backend.get_stats()["compile_fallbacks"] == 1

    # 2. Runtime compile/StaticCache error automatically retries with eager DynamicCache.
    class _FailStaticModel:
        def __init__(self, scripted: list[int]) -> None:
            self.device = torch.device("cpu")
            self._scripted = scripted
            self.attempts: list[dict[str, Any]] = []

        def generate(self, **kwargs: Any) -> torch.Tensor:
            self.attempts.append(
                {
                    "cache_implementation": kwargs.get("cache_implementation"),
                    "has_compile_config": "compile_config" in kwargs,
                }
            )
            if kwargs.get("cache_implementation") == "static":
                raise RuntimeError("mock torch.compile failure")
            inp = kwargs["input_ids"]
            gen = torch.tensor([self._scripted], dtype=torch.long)
            return torch.cat([inp, gen], dim=1)

    fail_model = _FailStaticModel(tok.encoded_responses[0])
    backend2 = InProcessInkling2ToolBackend(
        model=fail_model,
        tokenizer=tok,
        device="cpu",
        compile_decode_mode="default",
        max_cache_len=4096,
    )
    backend2._can_use_compiled_decode = lambda *_a, **_kw: True  # type: ignore[method-assign]
    parsed2, meta2 = backend2.generate_turn([{"role": "user", "content": "hi"}], max_tokens=16)
    assert parsed2.content == "Fallback works."
    assert meta2["metrics"]["compile_decode_mode"] == "none"
    assert fail_model.attempts == [
        {"cache_implementation": "static", "has_compile_config": True},
        {"cache_implementation": "dynamic", "has_compile_config": False},
    ]
    assert backend2.get_stats()["compile_fallbacks"] == 1


def test_http_switch_adapter_stats_and_session_id_endpoints() -> None:
    tok = _VarLenPromptTokenizer()
    replies = [
        "<|message_model|><|content_text|>first<|end_message|>",
        "<|message_model|><|content_text|>second<|end_message|>",
    ]
    model = _PrefixCacheMockModel(tok, replies)
    orig_gen = model.generate

    def _prompt_cache_gen(**kwargs: Any) -> Any:
        res = orig_gen(**kwargs)
        return SimpleNamespace(
            sequences=res.sequences, past_key_values=_FakeInklingCache(int(kwargs["input_ids"].shape[1]))
        )

    model.generate = _prompt_cache_gen  # type: ignore[method-assign]
    backend = InProcessInkling2ToolBackend(
        model=model,
        tokenizer=tok,
        device="cpu",
        enable_prefix_cache=True,
    )
    server = build_openai_app(backend, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        status, r0 = _http_json(
            f"{base}/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "one two"}],
                "max_tokens": 16,
                "extra_body": {"session_id": "http-sess"},
            },
        )
        assert status == 200
        assert r0["choices"][0]["message"]["content"] == "first"
        assert r0["metrics"]["prefix_cache_hit"] is False

        status, r1 = _http_json(
            f"{base}/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "one two"},
                    {"role": "user", "content": "three"},
                ],
                "max_tokens": 16,
                "session_id": "http-sess",
            },
        )
        assert status == 200
        assert r1["choices"][0]["message"]["content"] == "second"
        assert r1["metrics"]["prefix_cache_hit"] is True
        assert r1["metrics"]["prefix_tokens_reused"] == 2

        status, stats = _http_json(f"{base}/v1/stats")
        assert status == 200
        assert stats["total_requests"] == 2
        assert stats["prefix_cache_hits"] == 1
        assert stats["prefix_cache_sessions"] == 1

        status, sw = _http_json(f"{base}/v1/switch_adapter", {"adapter_path": "lora_hot_v2"})
        assert status == 200
        assert sw["status"] == "ok"
        assert sw["active_adapter"] == "lora_hot_v2"
        assert sw["cleared_sessions"] == 1

        status, stats_after = _http_json(f"{base}/v1/stats")
        assert status == 200
        assert stats_after["active_adapter"] == "lora_hot_v2"
        assert stats_after["prefix_cache_sessions"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_think_cap_tokens_wires_logits_processor() -> None:
    tok = _VarLenPromptTokenizer()
    rendered = tok.apply_chat_template([{"role": "user", "content": "hello"}])
    last_id = int(tok(rendered)["input_ids"][0, -1].item())
    body_id = tok.register_text("<|message_model|><|content_text|>done<|end_message|>")
    model = _BatchedEchoMockModel(tok, {last_id: [body_id, INKLING2_EOS_TOKEN_IDS[0]]})
    backend = InProcessInkling2ToolBackend(
        model=model,
        tokenizer=tok,
        device="cpu",
        think_cap_tokens=8,
    )
    parsed, _ = backend.generate_turn([{"role": "user", "content": "hello"}], max_tokens=32)
    assert parsed.content == "done"
    procs = model.generate_calls[0]["logits_processor"]
    assert any(isinstance(p, ThinkCapTransitionProcessor) for p in procs)


def test_cli_parse_args_fast_serving_flags() -> None:
    defaults = _parse_args([])
    assert defaults.compile_decode_mode == "none"
    assert defaults.max_cache_len == 8192
    assert defaults.max_batch_size == 1
    assert defaults.batch_wait_ms == 25.0
    assert defaults.enable_prefix_cache is False
    assert defaults.think_cap_tokens is None

    parsed = _parse_args(
        [
            "--compile-decode-mode",
            "reduce-overhead",
            "--max-cache-len",
            "16384",
            "--max-batch-size",
            "8",
            "--batch-wait-ms",
            "15.5",
            "--enable-prefix-cache",
            "--think-cap-tokens",
            "512",
        ]
    )
    assert parsed.compile_decode_mode == "reduce-overhead"
    assert parsed.max_cache_len == 16384
    assert parsed.max_batch_size == 8
    assert parsed.batch_wait_ms == 15.5
    assert parsed.enable_prefix_cache is True
    assert parsed.think_cap_tokens == 512


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
