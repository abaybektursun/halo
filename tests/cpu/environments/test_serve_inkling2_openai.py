"""CPU tests for Inkling-2-Mini native tool-calling parser, prompt canonicalizer, in-process backend, and HTTP server."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pytest
import torch
from transformers import AutoTokenizer

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration, play_episode, step_context_from_generation
from halo.rewards.samples import CUT_TOOL_CALLS_KEY
from scripts.environments.inference.serve_inkling2_openai import (
    INKLING2_EOS_TOKEN_IDS,
    InProcessInkling2ToolBackend,
    ParsedInkling2Turn,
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
