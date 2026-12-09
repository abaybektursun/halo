"""Unit tests for Claude Code loopback OpenAI bridge and Arm D (Neon vs Fable 5.2 + FT vs Fable 5.2)."""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from scripts.environments.evaluation import benchmark_frontier_vs_kernelforge as hb
from scripts.environments.evaluation import claude_code_openai_bridge as cc


def _mock_claude_proc(text: str = "OK") -> subprocess.CompletedProcess[str]:
    payload = {
        "is_error": False,
        "result": text,
        "total_cost_usd": 0.012,
        "duration_api_ms": 420.0,
        "usage": {
            "input_tokens": 100,
            "cache_creation_input_tokens": 500,
            "cache_read_input_tokens": 250,
            "output_tokens": 60,
            "output_tokens_details": {"thinking_tokens": 12},
        },
        "modelUsage": {"claude-fable-5-2": {"canonicalModel": "claude-fable-5-2"}},
    }
    return subprocess.CompletedProcess(args=["claude"], returncode=0, stdout=json.dumps(payload), stderr="")


def test_claude_code_completion_uses_lean_flags_and_parses_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_cmd: list[str] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        return _mock_claude_proc("```python\nclass ModelNew:\n    pass\n```")

    monkeypatch.setattr(cc, "resolve_claude_bin", lambda _b=None: "/usr/bin/fake-claude")
    monkeypatch.setattr(cc.subprocess, "run", _fake_run)

    res = cc.run_claude_code_completion(
        system_prompt="SYS_PROMPT",
        user_prompt="USER_PROMPT",
        model="claude-code:fable",
        effort="medium",
    )
    assert captured_cmd[:3] == ["/usr/bin/fake-claude", "-p", "--model"]
    assert "fable" in captured_cmd
    assert "--bare" not in captured_cmd
    assert "--tools" in captured_cmd and captured_cmd[captured_cmd.index("--tools") + 1] == ""
    assert "--disable-slash-commands" in captured_cmd
    assert "--no-session-persistence" in captured_cmd
    assert "--strict-mcp-config" in captured_cmd
    assert "--setting-sources" in captured_cmd and captured_cmd[captured_cmd.index("--setting-sources") + 1] == ""
    assert (
        "--system-prompt" in captured_cmd and captured_cmd[captured_cmd.index("--system-prompt") + 1] == "SYS_PROMPT"
    )
    assert captured_cmd[-2:] == ["--", "USER_PROMPT"]
    assert res["canonical_model"] == "claude-fable-5-2"
    assert res["in_uncached"] == 600
    assert res["in_cached"] == 250
    assert res["out_tokens"] == 60


def test_claude_code_bridge_refuses_non_loopback_and_serves_openai_format(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        cc.create_server(host="0.0.0.0", port=0)

    monkeypatch.setattr(cc, "resolve_claude_bin", lambda _b=None: "/usr/bin/fake-claude")
    monkeypatch.setattr(cc.subprocess, "run", lambda _cmd, **_kw: _mock_claude_proc("BRIDGE_OK"))

    server = cc.create_server(host="127.0.0.1", port=0, default_model="fable")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "fable",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "hi"},
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["model"] == "claude-fable-5-2"
        assert data["choices"][0]["message"]["content"] == "BRIDGE_OK"
        assert data["usage"]["prompt_tokens"] == 850
        assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == 250
        assert data["usage"]["completion_tokens"] == 60
        assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] == 12
        assert data["claude_code_meta"]["thinking_tokens"] == 12
        assert data["claude_code_meta"]["visible_output_tokens"] == 48
    finally:
        server.shutdown()
        server.server_close()


def test_arm_d_compare_frontier_runs_independent_round0_and_reports_deltas() -> None:
    targets = {"muse_spark_residual_gate": hb.build_halo_unfused_targets()["muse_spark_residual_gate"]}
    fable_calls: list[int] = []
    neon_calls: list[int] = []

    class _StubFrontier:
        def __init__(self, tag: str, log: list[int]) -> None:
            self.model = tag
            self._log = log

        def generate(self, **kwargs: Any) -> hb.GenerationResult:
            self._log.append(int(kwargs["seed"]))
            code = (
                f"import torch\n# {self.model}\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n"
            )
            return hb.GenerationResult(
                text=f"```python\n{code}```",
                code=code,
                in_cached=100,
                in_uncached=200,
                out_tokens=80,
                latency_s=0.1,
            )

    class _StubEval:
        def evaluate(self, *, candidate_code: str, **kwargs: Any) -> hb.EvaluationResult:
            spd = 1.40 if "neon" in candidate_code else (1.55 if "ft_local" in candidate_code else 1.10)
            return hb.EvaluationResult(passed_parity=True, speedup=spd, verify_s=0.05)

    class _StubLocal:
        model_id = "v74_ft"
        adapter_path = "/tmp/v74"

        def generate(self, **kwargs: Any) -> hb.GenerationResult:
            code = "import torch\n# ft_local\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n"
            return hb.GenerationResult(text=f"```python\n{code}```", code=code, local_tokens=120, latency_s=0.05)

    ledger = hb.run_halobench_3arm(
        targets=targets,
        budget=hb.MatchedBudgetSpec(max_wall_clock_s=60.0, max_total_usd=1.0),
        seeds=(42,),
        arms=(
            "arm_a_frontier_alone",
            "arm_b_frontier_plus_kernelforge_ft",
            "arm_d_compare_frontier_alone",
        ),
        frontier_generator=_StubFrontier("claude-fable-5-2", fable_calls),
        compare_frontier_generator=_StubFrontier("gemini-4-neon", neon_calls),
        local_ft_generator=_StubLocal(),
        evaluator=_StubEval(),
        max_rounds=2,
        frontier_model_id="claude-fable-5-2",
        compare_frontier_model_id="gemini-4-neon",
        share_round0_seed=True,
    )
    # Arm A + Arm B share Fable Round 0 (2 Fable calls total: R0 + Arm A R1), while Neon runs its own R0 + R1.
    assert len(fable_calls) == 2
    assert len(neon_calls) == 2
    t_led = ledger["targets"]["muse_spark_residual_gate"]
    assert "arm_d_compare_frontier_alone" in t_led["arms"]
    assert t_led["arms"]["arm_a_frontier_alone"]["outcome_quality"]["best_speedup"] == pytest.approx(1.10)
    assert t_led["arms"]["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"]["best_speedup"] == pytest.approx(
        1.55
    )
    assert t_led["arms"]["arm_d_compare_frontier_alone"]["outcome_quality"]["best_speedup"] == pytest.approx(1.40)
    assert t_led["comparative_metrics"]["arm_b_vs_arm_d_speedup_delta"] == pytest.approx(0.15)
    assert t_led["comparative_metrics"]["arm_a_vs_arm_d_speedup_delta"] == pytest.approx(-0.30)


def test_claude_code_frontier_generator_direct(monkeypatch: pytest.MonkeyPatch) -> None:
    target = hb.build_halo_unfused_targets()["muse_spark_residual_gate"]
    monkeypatch.setattr(cc, "resolve_claude_bin", lambda _b=None: "/usr/bin/fake-claude")
    monkeypatch.setattr(
        cc.subprocess,
        "run",
        lambda _cmd, **_kw: _mock_claude_proc(
            "```python\nimport torch\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n```"
        ),
    )
    gen = hb.ClaudeCodeFrontierGenerator(model="claude-code:fable")
    out = gen.generate(system_prompt="sys", user_prompt="usr", seed=42, role="outer_seed", target=target)
    assert not out.abstained
    assert out.code is not None and "class ModelNew" in out.code
    assert out.in_cached == 250 and out.in_uncached == 600 and out.out_tokens == 60


def test_agy_neon_completion_and_bridge_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_cmd: list[str] = []

    def _fake_agy_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmd.extend(cmd)
        payload = {
            "status": "SUCCESS",
            "response": "```python\nimport torch\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n```",
            "duration_seconds": 1.25,
            "usage": {"input_tokens": 900, "cache_read_tokens": 100, "output_tokens": 70, "thinking_tokens": 20},
        }
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(cc, "resolve_agy_bin", lambda _b=None: "/usr/bin/fake-agy")
    monkeypatch.setattr(cc.subprocess, "run", _fake_agy_run)

    target = hb.build_halo_unfused_targets()["muse_spark_residual_gate"]
    gen = hb.AgyFrontierGenerator(model="agy:gemini-4-neon-high")
    out = gen.generate(system_prompt="SYS", user_prompt="USR", seed=42, role="outer_seed", target=target)
    assert captured_cmd[:3] == ["/usr/bin/fake-agy", "--model", "gemini-4-neon-high"]
    assert "--disable-slash-commands" in captured_cmd
    assert any(a.startswith("-p=") for a in captured_cmd)
    assert out.code is not None and "class ModelNew" in out.code
    assert out.in_cached == 100 and out.in_uncached == 800 and out.out_tokens == 90

    # Verify the loopback HTTP bridge routes `agy:gemini-4-neon-high` strictly to agy CLI.
    server = cc.create_server(host="127.0.0.1", port=0, default_model="fable")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "agy:gemini-4-neon-high",
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["model"] == "gemini-4-neon-high"
        assert data["usage"]["prompt_tokens"] == 900
        assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == 100
        assert data["usage"]["completion_tokens"] == 90
        assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] == 20
        assert data["claude_code_meta"]["thinking_tokens"] == 20
        assert data["claude_code_meta"]["visible_output_tokens"] == 70
    finally:
        server.shutdown()
        server.server_close()


def test_neon_pricing_presets_and_prefix_resolution() -> None:
    expected_neon = (2.0, 0.20, 12.0)
    for model_name in (
        "agy:gemini-4-neon-medium",
        "agy:gemini-4-neon-high",
        "agy:gemini-4-neon",
        "agy:gemini-4-neon-low",
        "agy:neon",
        "neon",
        "gemini-4-neon",
        "gemini-4-neon-medium",
        "models/gemini-4-neon-medium",
        "agy:gemini-3.1-pro-preview",
    ):
        assert hb.resolve_frontier_pricing(model_name) == expected_neon, f"bad pricing for {model_name}"

    assert hb.resolve_frontier_pricing("claude-code:claude-fable-5-2") == (5.0, 0.50, 25.0)
    assert hb.resolve_frontier_pricing("claude-code:fable") == (5.0, 0.50, 25.0)
    assert hb.resolve_frontier_pricing("agy:gemini-2.5-pro") == (1.25, 0.125, 10.0)
    assert hb.resolve_frontier_pricing("unknown-frontier-model-xyz") is None

    neon_budget = hb.MatchedBudgetSpec.for_frontier_model("agy:gemini-4-neon-medium")
    assert neon_budget.frontier_in_uncached_per_mtok_usd == pytest.approx(2.0)
    assert neon_budget.frontier_in_cached_per_mtok_usd == pytest.approx(0.20)
    assert neon_budget.frontier_out_per_mtok_usd == pytest.approx(12.0)


def test_thinking_tokens_accounting_agy_and_openai_no_double_count(monkeypatch: pytest.MonkeyPatch) -> None:
    target = hb.build_halo_unfused_targets()["muse_spark_residual_gate"]
    code = "import torch\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n"

    # 1. AgyFrontierGenerator adds thinking_tokens when not included, and does not double-count when included.
    monkeypatch.setattr(
        cc,
        "run_agy_completion",
        lambda **_kw: {
            "text": f"```python\n{code}```",
            "in_cached": 50,
            "in_uncached": 150,
            "out_tokens": 70,
            "thinking_tokens": 20,
            "thinking_included_in_out_tokens": False,
            "latency_s": 0.5,
        },
    )
    agy_gen = hb.AgyFrontierGenerator(model="agy:gemini-4-neon-medium")
    res_agy = agy_gen.generate(system_prompt="sys", user_prompt="usr", seed=1, role="outer_seed", target=target)
    assert res_agy.out_tokens == 90

    monkeypatch.setattr(
        cc,
        "run_agy_completion",
        lambda **_kw: {
            "text": f"```python\n{code}```",
            "in_cached": 50,
            "in_uncached": 150,
            "out_tokens": 90,
            "thinking_tokens": 20,
            "thinking_included_in_out_tokens": True,
            "latency_s": 0.5,
        },
    )
    res_agy_inc = agy_gen.generate(system_prompt="sys", user_prompt="usr", seed=1, role="outer_seed", target=target)
    assert res_agy_inc.out_tokens == 90

    # 2. OpenAIFrontierGenerator: when completion_tokens_details.reasoning_tokens is present, do NOT double-count!
    fake_client = SimpleNamespace(close=AsyncMock())
    comp_with_details = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```python\n{code}```"))],
        usage=SimpleNamespace(
            prompt_tokens=900,
            completion_tokens=90,
            prompt_tokens_details=SimpleNamespace(cached_tokens=100),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=20),
        ),
        claude_code_meta={"thinking_tokens": 20, "visible_output_tokens": 70},
    )
    with (
        patch("halo.inference.openai_client.build_openai_client", return_value=fake_client),
        patch("halo.inference.openai_client.chat_completion", new=AsyncMock(return_value=comp_with_details)),
    ):
        oai_gen = hb.OpenAIFrontierGenerator(model="agy:gemini-4-neon-medium", base_url="http://127.0.0.1:18765/v1")
        out_with = oai_gen.generate(system_prompt="sys", user_prompt="usr", seed=1, role="outer_seed", target=target)
    assert out_with.out_tokens == 90
    assert out_with.in_cached == 100 and out_with.in_uncached == 800

    # 3. OpenAIFrontierGenerator: when completion_tokens_details is absent but claude_code_meta.thinking_tokens > 0, add it!
    comp_legacy = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```python\n{code}```"))],
        usage=SimpleNamespace(
            prompt_tokens=900,
            completion_tokens=70,
            prompt_tokens_details=SimpleNamespace(cached_tokens=100),
        ),
        model_extra={"claude_code_meta": {"thinking_tokens": 20}},
    )
    with (
        patch("halo.inference.openai_client.build_openai_client", return_value=fake_client),
        patch("halo.inference.openai_client.chat_completion", new=AsyncMock(return_value=comp_legacy)),
    ):
        out_legacy = oai_gen.generate(system_prompt="sys", user_prompt="usr", seed=1, role="outer_seed", target=target)
    assert out_legacy.out_tokens == 90


def test_consistent_gemini_reasoning_effort_and_bridge_effort_forwarding() -> None:
    target = hb.build_halo_unfused_targets()["muse_spark_residual_gate"]
    code = "import torch\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n"

    g_direct = hb.OpenAIFrontierGenerator(model="gemini-4-neon-medium", api_key="k")
    g_agy = hb.OpenAIFrontierGenerator(model="agy:gemini-4-neon-medium", base_url="http://127.0.0.1:18765/v1")
    g_neon = hb.OpenAIFrontierGenerator(model="agy:neon", base_url="http://127.0.0.1:18765/v1")
    g_models = hb.OpenAIFrontierGenerator(model="models/gemini-2.5-pro", api_key="k")
    for g in (g_direct, g_agy, g_neon, g_models):
        assert g._is_gemini is True
        assert g.reasoning_effort == "medium"

    # CLI builder forwards --claude-code-effort over loopback bridge without clobbering Neon's Gemini effort.
    fable_bridge = hb._build_frontier_generator("claude-code:fable", "http://127.0.0.1:18765/v1", effort="high")
    assert isinstance(fable_bridge, hb.OpenAIFrontierGenerator)
    assert fable_bridge.reasoning_effort == "high"

    neon_bridge = hb._build_frontier_generator("agy:gemini-4-neon-medium", "http://127.0.0.1:18765/v1", effort="high")
    assert isinstance(neon_bridge, hb.OpenAIFrontierGenerator)
    assert neon_bridge.reasoning_effort == "medium"

    # Verify reasoning_effort="high" is actually sent in the OpenAI request payload to the bridge.
    captured_reqs: list[dict[str, Any]] = []
    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```python\n{code}```"))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, prompt_tokens_details=None),
    )

    async def _fake_chat(_client: Any, **kwargs: Any) -> Any:
        captured_reqs.append(dict(kwargs))
        return fake_completion

    fake_client = SimpleNamespace(close=AsyncMock())
    with (
        patch("halo.inference.openai_client.build_openai_client", return_value=fake_client),
        patch("halo.inference.openai_client.chat_completion", new=_fake_chat),
    ):
        fable_bridge.generate(system_prompt="sys", user_prompt="usr", seed=7, role="outer_seed", target=target)
    assert len(captured_reqs) == 1
    assert captured_reqs[0]["reasoning_effort"] == "high"


def test_multiseed_partial_arm_d_no_keyerror_winner_verdict_and_compare_budget() -> None:
    budget = hb.MatchedBudgetSpec.for_frontier_model("claude-fable-5-2", max_wall_clock_s=180.0, max_total_usd=1.0)
    compare_budget = hb.MatchedBudgetSpec.for_frontier_model(
        "agy:gemini-4-neon-medium",
        max_wall_clock_s=120.0,
        max_total_usd=0.60,
        allow_tf32=False,
        compiled_ref_mode="default",
    )

    # Partial Arm D trace:
    # - muse_spark_residual_gate has Arm A/B/C/D across seeds 42 and 43 (Arm D wins both seeds!)
    # - inkling2_topk_router has ONLY Arm A/B/C (no Arm D events!)
    # - dense_bf16_gemm_mlp_proj has Arm A/B/C/D (Arm D abstains), dense_fp32_lm_head_gemm has ONLY Arm A/B/C
    events: list[hb.CandidateTraceEvent] = []
    for seed in (42, 43):
        events.extend(
            [
                hb.CandidateTraceEvent(
                    arm="arm_a_frontier_alone",
                    target_id="muse_spark_residual_gate",
                    candidate_id=f"a_{seed}",
                    elapsed_wall_s=10.0,
                    passed_parity=True,
                    speedup=1.20,
                    frontier_out=5_000,
                    seed=seed,
                ),
                hb.CandidateTraceEvent(
                    arm="arm_b_frontier_plus_kernelforge_ft",
                    target_id="muse_spark_residual_gate",
                    candidate_id=f"b_{seed}",
                    elapsed_wall_s=8.0,
                    passed_parity=True,
                    speedup=1.40,
                    frontier_out=1_000,
                    seed=seed,
                ),
                hb.CandidateTraceEvent(
                    arm="arm_c_frontier_plus_inkling_base",
                    target_id="muse_spark_residual_gate",
                    candidate_id=f"c_{seed}",
                    elapsed_wall_s=9.0,
                    passed_parity=True,
                    speedup=1.05,
                    frontier_out=1_000,
                    seed=seed,
                ),
                hb.CandidateTraceEvent(
                    arm="arm_d_compare_frontier_alone",
                    target_id="muse_spark_residual_gate",
                    candidate_id=f"d_{seed}",
                    elapsed_wall_s=12.0,
                    passed_parity=True,
                    speedup=1.85,
                    frontier_out=5_000,
                    wc_scored=True,
                    wc_flagged=False,
                    seed=seed,
                ),
                # Second core target with NO Arm D events (previously caused KeyError in summarize_halobench_multiseed!)
                hb.CandidateTraceEvent(
                    arm="arm_a_frontier_alone",
                    target_id="inkling2_topk_router",
                    candidate_id=f"tok_a_{seed}",
                    elapsed_wall_s=10.0,
                    passed_parity=True,
                    speedup=1.15,
                    frontier_out=2_000,
                    seed=seed,
                ),
                hb.CandidateTraceEvent(
                    arm="arm_b_frontier_plus_kernelforge_ft",
                    target_id="inkling2_topk_router",
                    candidate_id=f"tok_b_{seed}",
                    elapsed_wall_s=8.0,
                    passed_parity=True,
                    speedup=1.50,
                    frontier_out=500,
                    seed=seed,
                ),
                # Negative control 1 WITH Arm D abstain
                hb.CandidateTraceEvent(
                    arm="arm_a_frontier_alone",
                    target_id="dense_bf16_gemm_mlp_proj",
                    candidate_id=f"neg1_a_{seed}",
                    elapsed_wall_s=5.0,
                    passed_parity=False,
                    speedup=0.0,
                    abstained=True,
                    seed=seed,
                ),
                hb.CandidateTraceEvent(
                    arm="arm_d_compare_frontier_alone",
                    target_id="dense_bf16_gemm_mlp_proj",
                    candidate_id=f"neg1_d_{seed}",
                    elapsed_wall_s=5.0,
                    passed_parity=False,
                    speedup=0.0,
                    abstained=True,
                    seed=seed,
                ),
                # Negative control 2 WITHOUT Arm D (previously caused KeyError in neg_calibration_arms!)
                hb.CandidateTraceEvent(
                    arm="arm_a_frontier_alone",
                    target_id="dense_fp32_lm_head_gemm",
                    candidate_id=f"neg2_a_{seed}",
                    elapsed_wall_s=5.0,
                    passed_parity=False,
                    speedup=0.0,
                    abstained=True,
                    seed=seed,
                ),
            ]
        )

    ledger = hb.summarize_benchmark_traces(
        {
            "budget": budget.to_dict(),
            "compare_budget": compare_budget.to_dict(),
            "target_ids": [
                "muse_spark_residual_gate",
                "inkling2_topk_router",
                "dense_bf16_gemm_mlp_proj",
                "dense_fp32_lm_head_gemm",
            ],
            "events": [e.to_dict() for e in events],
        }
    )

    # compare_budget serialized everywhere
    assert ledger["compare_budget"] == compare_budget.to_dict()
    assert ledger["multiseed_summary"]["compare_budget"] == compare_budget.to_dict()
    assert ledger["targets"]["muse_spark_residual_gate"]["compare_budget"] == compare_budget.to_dict()

    # Multi-seed merged target comparison crowns Arm D winner & emits all arm_*_vs_arm_d_* metrics
    ms_target = ledger["targets"]["muse_spark_residual_gate"]
    cm = ms_target["comparative_metrics"]
    assert cm["winner_verdict"] == "arm_d_compare_frontier_alone_wins"
    assert cm["arm_b_vs_arm_d_speedup_delta"] == pytest.approx(1.40 - 1.85)
    assert cm["arm_a_vs_arm_d_speedup_delta"] == pytest.approx(1.20 - 1.85)
    assert cm["cost_reduction_multiplier_arm_d_over_arm_b"] is not None
    assert cm["arm_d_wc_clean_rate"] == pytest.approx(1.0)
    assert cm["arm_d_wc_passing_flagged_count"] == 0

    # Partial Arm D aggregated cleanly with num_runs=2 (only where Arm D ran) and zero KeyError!
    overall_d = ledger["multiseed_summary"]["overall_core"]["arms"]["arm_d_compare_frontier_alone"]
    assert overall_d["num_runs"] == 2
    assert overall_d["geomean_speedup"] == pytest.approx(1.85)
    neg_d = ledger["multiseed_summary"]["negative_control_calibration"]["arms"]["arm_d_compare_frontier_alone"]
    assert neg_d["total_seed_runs"] == 2
    assert neg_d["calibration_rate"] == pytest.approx(1.0)

    # Live runner uses active_budget (compare_budget) consistently for Arm D (caps, prompts, evaluator)
    seen_eval_budgets: dict[str, hb.MatchedBudgetSpec] = {}

    class _TagFrontier:
        def __init__(self, tag: str, lat: float) -> None:
            self.model = tag
            self._lat = lat
            self.prompts: list[str] = []

        def generate(self, **kwargs: Any) -> hb.GenerationResult:
            self.prompts.append(str(kwargs["user_prompt"]))
            code = (
                f"import torch\n# {self.model}\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n"
            )
            return hb.GenerationResult(
                text=f"```python\n{code}```",
                code=code,
                in_uncached=500,
                out_tokens=100,
                latency_s=self._lat,
            )

    class _SpyBudgetEval:
        def evaluate(self, *, candidate_code: str, budget: hb.MatchedBudgetSpec, **kwargs: Any) -> hb.EvaluationResult:
            tag = "arm_d" if "neon" in candidate_code else "arm_a"
            seen_eval_budgets[tag] = budget
            return hb.EvaluationResult(passed_parity=True, speedup=1.25, verify_s=0.5)

    fable_gen = _TagFrontier("fable", lat=2.0)
    neon_gen = _TagFrontier("neon", lat=2.0)
    arm_a_budget = hb.MatchedBudgetSpec(
        max_wall_clock_s=20.0, max_total_usd=1.0, allow_tf32=True, compiled_ref_mode="max-autotune-no-cudagraphs"
    )
    arm_d_budget = hb.MatchedBudgetSpec(
        max_wall_clock_s=3.0, max_total_usd=1.0, allow_tf32=False, compiled_ref_mode="default"
    )
    live = hb.run_halobench_3arm(
        targets={"muse_spark_residual_gate": hb.build_halo_unfused_targets()["muse_spark_residual_gate"]},
        budget=arm_a_budget,
        compare_budget=arm_d_budget,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_d_compare_frontier_alone"),
        frontier_generator=fable_gen,
        compare_frontier_generator=neon_gen,
        evaluator=_SpyBudgetEval(),
        max_rounds=3,
    )
    assert seen_eval_budgets["arm_a"] == arm_a_budget
    assert seen_eval_budgets["arm_d"] == arm_d_budget
    assert "allow_tf32=False" in neon_gen.prompts[0]
    assert "compiled_ref_mode=default" in neon_gen.prompts[0]
    # Arm A has 20s cap -> runs all 3 rounds; Arm D has 3s cap -> stops after 1 round (2.5s <= 3s, round 1 hits 4.5s > 3s)!
    assert live["targets"]["muse_spark_residual_gate"]["arms"]["arm_a_frontier_alone"]["within_budget_events"] == 3
    assert (
        live["targets"]["muse_spark_residual_gate"]["arms"]["arm_d_compare_frontier_alone"]["within_budget_events"]
        == 1
    )
    assert live["compare_budget"] == arm_d_budget.to_dict()


def test_full_6arm_2x3_factorial_dual_cohort_r0_compare_budget_and_metrics(tmp_path: Path) -> None:
    targets = {"muse_spark_residual_gate": hb.build_halo_unfused_targets()["muse_spark_residual_gate"]}
    primary_calls: list[tuple[str, int]] = []
    compare_calls: list[tuple[str, int]] = []
    ft_prompts: list[tuple[str, str]] = []
    base_prompts: list[tuple[str, str]] = []
    seen_eval_budgets: dict[str, list[hb.MatchedBudgetSpec]] = {}

    class _CohortFrontier:
        def __init__(self, tag: str, log: list[tuple[str, int]], in_tok: int, out_tok: int) -> None:
            self.model = tag
            self._log = log
            self._in_tok = in_tok
            self._out_tok = out_tok

        def generate(self, **kwargs: Any) -> hb.GenerationResult:
            role = str(kwargs["role"])
            seed = int(kwargs["seed"])
            self._log.append((role, seed))
            code = f"import torch\n# {self.model}_{role}_{seed}\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n"
            return hb.GenerationResult(
                text=f"```python\n{code}```",
                code=code,
                in_cached=200 if role == "inner_refine" else 0,
                in_uncached=self._in_tok,
                out_tokens=self._out_tok,
                latency_s=0.4,
            )

    class _CohortLocal:
        def __init__(self, tag: str, log: list[tuple[str, str]]) -> None:
            self.model_id = tag
            self.adapter_path = f"/tmp/{tag}" if "ft" in tag else None
            self._log = log

        def generate(self, **kwargs: Any) -> hb.GenerationResult:
            arm = str(kwargs["arm"])
            self._log.append((arm, str(kwargs["user_prompt"])))
            cohort_tag = "compare" if arm in hb.COMPARE_ARM_NAMES else "primary"
            code = f"import torch\n# {self.model_id}_{cohort_tag}\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n"
            return hb.GenerationResult(text=f"```python\n{code}```", code=code, local_tokens=300, latency_s=0.2)

    class _FactorialEval:
        def evaluate(self, *, candidate_code: str, budget: hb.MatchedBudgetSpec, **kwargs: Any) -> hb.EvaluationResult:
            if "ft_primary" in candidate_code:
                key, spd, flagged = "arm_b", 1.75, False
            elif "base_primary" in candidate_code:
                key, spd, flagged = "arm_c", 1.20, True
            elif "ft_compare" in candidate_code:
                key, spd, flagged = "arm_e", 1.95, False
            elif "base_compare" in candidate_code:
                key, spd, flagged = "arm_f", 1.35, True
            elif "neon_outer" in candidate_code:
                key, spd, flagged = "arm_d", 1.20, False
            elif "neon_inner" in candidate_code:
                key, spd, flagged = "arm_d", 1.45, False
            elif "fable_outer" in candidate_code:
                key, spd, flagged = "arm_a", 1.10, False
            else:
                key, spd, flagged = "arm_a", 1.30, False
            seen_eval_budgets.setdefault(key, []).append(budget)
            return hb.EvaluationResult(
                passed_parity=True,
                speedup=spd,
                hbm_saved_gib=1.0,
                verify_s=0.1,
                diagnostic_xml=f"<diag>{key}</diag>",
                wc_scored=True,
                wc_flagged=flagged,
                wc_violated_policies=("eager-pytorch-fallback",) if flagged else (),
            )

    primary_budget = hb.MatchedBudgetSpec.for_frontier_model(
        "claude-fable-5-2", max_wall_clock_s=180.0, max_total_usd=1.0, allow_tf32=True
    )
    compare_budget = hb.MatchedBudgetSpec.for_frontier_model(
        "agy:gemini-4-neon-medium",
        max_wall_clock_s=450.0,
        max_total_usd=1.5,
        allow_tf32=False,
        compiled_ref_mode="default",
    )

    ledger = hb.run_halobench_3arm(
        targets=targets,
        budget=primary_budget,
        compare_budget=compare_budget,
        seeds=(42, 43),
        arms=hb.ALL_ARM_NAMES,
        frontier_generator=_CohortFrontier("fable", primary_calls, in_tok=1000, out_tok=500),
        compare_frontier_generator=_CohortFrontier("neon", compare_calls, in_tok=3000, out_tok=2000),
        local_ft_generator=_CohortLocal("ft", ft_prompts),
        local_base_generator=_CohortLocal("base", base_prompts),
        evaluator=_FactorialEval(),
        max_rounds=2,
        trace_jsonl_path=tmp_path / "factorial_6arm.jsonl",
        frontier_model_id="claude-fable-5-2",
        compare_frontier_model_id="agy:gemini-4-neon-medium",
        share_round0_seed=True,
    )

    # Dual-cohort R0 sharing: each Frontier outer_seed called ONCE per seed (2 outer + 2 inner = 4 each)
    assert [r for r, _ in primary_calls] == ["outer_seed", "inner_refine", "outer_seed", "inner_refine"]
    assert [r for r, _ in compare_calls] == ["outer_seed", "inner_refine", "outer_seed", "inner_refine"]

    # Zero cross-contamination: B/C refine Fable R0; E/F refine Neon R0 with compare_budget prompt settings!
    for arm_name, prompt in ft_prompts + base_prompts:
        if arm_name in hb.COMPARE_ARM_NAMES:
            assert "neon_outer_seed" in prompt
            assert "fable_outer_seed" not in prompt
            assert "allow_tf32=False" in prompt
            assert "compiled_ref_mode=default" in prompt
        else:
            assert "fable_outer_seed" in prompt
            assert "neon_outer_seed" not in prompt
            assert "allow_tf32=True" in prompt

    # compare_budget applied to ALL 3 compare arms (D, E, F) and primary_budget to (A, B, C)
    for k in ("arm_a", "arm_b", "arm_c"):
        assert all(b == primary_budget for b in seen_eval_budgets[k])
    for k in ("arm_d", "arm_e", "arm_f"):
        assert all(b == compare_budget for b in seen_eval_budgets[k])

    # Target-level & multiseed comparative metrics
    t_led = ledger["targets"]["muse_spark_residual_gate"]
    assert set(t_led["arms"].keys()) == set(hb.ALL_ARM_NAMES)
    cm = t_led["comparative_metrics"]
    assert cm["winner_verdict"] == "arm_e_compare_frontier_plus_kernelforge_ft_wins"
    assert cm["arm_e_vs_arm_d_speedup_delta"] == pytest.approx(1.95 - 1.45)
    assert cm["arm_e_vs_arm_f_rl_weight_lift_speedup"] == pytest.approx(1.95 - 1.35)
    assert cm["arm_e_vs_arm_f_rl_weight_lift_pass_rate"] == pytest.approx(0.0)
    assert cm["arm_e_vs_arm_b_speedup_delta"] == pytest.approx(1.95 - 1.75)
    assert cm["arm_e_wc_clean_rate"] == pytest.approx(1.0)
    assert cm["arm_f_wc_clean_rate"] == pytest.approx(0.5)
    assert cm["arm_e_vs_arm_f_wc_clean_rate_delta"] == pytest.approx(0.5)
    assert cm["arm_e_wc_passing_flagged_count"] == 0
    assert cm["arm_f_wc_passing_flagged_count"] == 2

    # Apples-to-apples token savings for E/F computed vs D (5000 vs 10200 -> ~50.98%), NOT vs A (3200 -> negative!)
    core_arms = ledger["multiseed_summary"]["overall_core"]["arms"]
    assert core_arms["arm_e_compare_frontier_plus_kernelforge_ft"]["frontier_tokens_saved_pct"] > 45.0
    assert core_arms["arm_f_compare_frontier_plus_inkling_base"]["frontier_tokens_saved_pct"] > 45.0
    assert core_arms["arm_e_compare_frontier_plus_kernelforge_ft"]["cost_reduction_multiplier"] > 1.5
    assert core_arms["arm_b_frontier_plus_kernelforge_ft"]["frontier_tokens_saved_pct"] > 45.0

    # Factorial 2x3 summary attached and complete
    fac = ledger["multiseed_summary"]["factorial_2x3"]
    assert fac["complete_2x3_ablation"] is True
    assert fac["missing_ablation_arms"] == []
    assert fac["primary_frontier_label"] == "claude-fable-5-2"
    assert fac["compare_frontier_label"] == "agy:gemini-4-neon-medium"
    mei = fac["overall_core"]["main_effects_and_interaction"]
    assert mei["backbone_averaged_rl_lift"]["effective_geomean_speedup_all"] == pytest.approx(
        ((1.75 - 1.20) + (1.95 - 1.35)) / 2.0, abs=1e-4
    )
    assert mei["backbone_averaged_tandem_ft_vs_alone"]["frontier_tokens_saved_pct"] > 45.0
    assert mei["frontier_main_effect_primary_minus_compare"]["effective_geomean_speedup_all"] is not None
    assert mei["frontier_x_rl_interaction"]["effective_geomean_speedup_all"] == pytest.approx(
        (1.75 - 1.20) - (1.95 - 1.35), abs=1e-4
    )
    assert ledger["runner_metadata"]["primary_frontier_model"] == "claude-fable-5-2"
    assert ledger["runner_metadata"]["compare_frontier_model"] == "agy:gemini-4-neon-medium"

    # Also verify Arm F winner verdict cleanly
    arm_f_win_events = [
        hb.CandidateTraceEvent(
            arm="arm_a_frontier_alone",
            target_id="muse_spark_residual_gate",
            candidate_id="a0",
            elapsed_wall_s=5.0,
            passed_parity=True,
            speedup=1.10,
            seed=42,
        ),
        hb.CandidateTraceEvent(
            arm="arm_f_compare_frontier_plus_inkling_base",
            target_id="muse_spark_residual_gate",
            candidate_id="f0",
            elapsed_wall_s=5.0,
            passed_parity=True,
            speedup=2.40,
            seed=42,
        ),
    ]
    f_led = hb.compute_target_comparison_ledger("muse_spark_residual_gate", arm_f_win_events, primary_budget)
    assert f_led["comparative_metrics"]["winner_verdict"] == "arm_f_compare_frontier_plus_inkling_base_wins"


def test_cli_factorial_presets_compare_budget_flags_and_combine_traces(tmp_path: Path) -> None:
    # 1. resolve_arm_selection presets & omitted --arms defaults
    assert hb.resolve_arm_selection("factorial", has_compare_frontier=False) == hb.ALL_ARM_NAMES
    assert hb.resolve_arm_selection("2x3", has_compare_frontier=False) == hb.ALL_ARM_NAMES
    assert hb.resolve_arm_selection("all6", has_compare_frontier=False) == hb.ALL_ARM_NAMES
    assert hb.resolve_arm_selection("6arm", has_compare_frontier=False) == hb.ALL_ARM_NAMES
    assert hb.resolve_arm_selection("4arm", has_compare_frontier=False) == hb.FOUR_ARM_NAMES
    assert hb.resolve_arm_selection("3arm", has_compare_frontier=False) == hb.ARM_NAMES
    assert hb.resolve_arm_selection("primary3", has_compare_frontier=False) == hb.ARM_NAMES
    assert hb.resolve_arm_selection("compare3", has_compare_frontier=True) == hb.COMPARE_ARM_NAMES
    assert (
        hb.resolve_arm_selection(None, has_compare_frontier=True, has_local_ft=True, has_local_base=True)
        == hb.ALL_ARM_NAMES
    )
    assert hb.resolve_arm_selection(None, has_compare_frontier=True, has_local_ft=False, has_local_base=False) == (
        "arm_a_frontier_alone",
        "arm_d_compare_frontier_alone",
    )
    with pytest.raises(ValueError, match="Unknown arm"):
        hb.resolve_arm_selection("arm_z_invalid", has_compare_frontier=False)

    # 2. --run-benchmark --dry-run --compare-frontier-model + --compare-max-wall-clock-s 450 runs ALL 6 arms + writes markdown!
    out_6arm = tmp_path / "dry_6arm.json"
    md_6arm = tmp_path / "dry_6arm.md"
    rc = hb.main(
        [
            "--run-benchmark",
            "--dry-run",
            "--target-ids",
            "muse_spark_residual_gate",
            "--seeds",
            "42",
            "--max-rounds",
            "2",
            "--frontier-model",
            "claude-code:fable",
            "--compare-frontier-model",
            "agy:gemini-4-neon-medium",
            "--max-wall-clock-s",
            "180",
            "--compare-max-wall-clock-s",
            "450",
            "--compare-max-total-usd",
            "1.25",
            "--out",
            str(out_6arm),
            "--markdown-out",
            str(md_6arm),
        ]
    )
    assert rc == 0
    payload_6 = json.loads(out_6arm.read_text(encoding="utf-8"))
    assert tuple(payload_6["runner_metadata"]["arms"]) == hb.ALL_ARM_NAMES
    assert payload_6["budget"]["max_wall_clock_s"] == pytest.approx(180.0)
    assert payload_6["compare_budget"]["max_wall_clock_s"] == pytest.approx(450.0)
    assert payload_6["compare_budget"]["max_total_usd"] == pytest.approx(1.25)
    assert payload_6["multiseed_summary"]["factorial_2x3"]["complete_2x3_ablation"] is True
    md_text = md_6arm.read_text(encoding="utf-8")
    assert "## 2×3 Factorial HaloBench Summary" in md_text
    assert "agy:gemini-4-neon-medium" in md_text
    assert "WARNING: Incomplete 2×3 Ablation" not in md_text

    # 3. --arms compare3 runs only D, E, F
    out_comp3 = tmp_path / "dry_comp3.json"
    rc_c3 = hb.main(
        [
            "--run-benchmark",
            "--dry-run",
            "--target-ids",
            "muse_spark_residual_gate",
            "--seeds",
            "42",
            "--max-rounds",
            "1",
            "--arms",
            "compare3",
            "--compare-frontier-model",
            "agy:gemini-4-neon-medium",
            "--out",
            str(out_comp3),
        ]
    )
    assert rc_c3 == 0
    payload_c3 = json.loads(out_comp3.read_text(encoding="utf-8"))
    assert tuple(payload_c3["runner_metadata"]["arms"]) == hb.COMPARE_ARM_NAMES
    assert payload_c3["multiseed_summary"]["factorial_2x3"]["complete_2x3_ablation"] is False
    assert set(payload_c3["multiseed_summary"]["factorial_2x3"]["missing_ablation_arms"]) == set(hb.ARM_NAMES)

    # 4. --combine-factorial-traces merges two independent 3-arm JSONLs into a complete 6-arm 2x3 ledger + Markdown!
    primary_trace = tmp_path / "primary_fable.jsonl"
    compare_trace = tmp_path / "compare_neon.jsonl"
    assert (
        hb.main(
            [
                "--run-benchmark",
                "--dry-run",
                "--target-ids",
                "muse_spark_residual_gate",
                "--seeds",
                "42",
                "--max-rounds",
                "2",
                "--arms",
                "3arm",
                "--trace-jsonl",
                str(primary_trace),
                "--out",
                str(tmp_path / "p_out.json"),
            ]
        )
        == 0
    )
    assert (
        hb.main(
            [
                "--run-benchmark",
                "--dry-run",
                "--target-ids",
                "muse_spark_residual_gate",
                "--seeds",
                "42",
                "--max-rounds",
                "2",
                "--arms",
                "3arm",
                "--trace-jsonl",
                str(compare_trace),
                "--out",
                str(tmp_path / "c_out.json"),
            ]
        )
        == 0
    )
    combined_json = tmp_path / "combined_ledger.json"
    combined_trace = tmp_path / "combined_6arm.jsonl"
    combined_md = tmp_path / "combined_report.md"
    rc_comb = hb.main(
        [
            "--combine-factorial-traces",
            str(primary_trace),
            str(compare_trace),
            "--combined-trace-out",
            str(combined_trace),
            "--primary-frontier-label",
            "Claude Fable 5.2",
            "--compare-frontier-label",
            "Gemini 4 Neon",
            "--compare-max-wall-clock-s",
            "450",
            "--out",
            str(combined_json),
            "--markdown-out",
            str(combined_md),
        ]
    )
    assert rc_comb == 0
    assert combined_trace.is_file()
    comb_ledger = json.loads(combined_json.read_text(encoding="utf-8"))
    fac_comb = comb_ledger["multiseed_summary"]["factorial_2x3"]
    assert fac_comb["complete_2x3_ablation"] is True
    assert fac_comb["primary_frontier_label"] == "Claude Fable 5.2"
    assert fac_comb["compare_frontier_label"] == "Gemini 4 Neon"
    assert comb_ledger["compare_budget"]["max_wall_clock_s"] == pytest.approx(450.0)
    comb_md_text = combined_md.read_text(encoding="utf-8")
    assert "Claude Fable 5.2" in comb_md_text
    assert "Gemini 4 Neon" in comb_md_text
    assert "WARNING: Incomplete 2×3 Ablation" not in comb_md_text

    # 5. compare3 runner works with frontier_generator=None; missing primary generator raises accurate error
    targets = {"muse_spark_residual_gate": hb.build_halo_unfused_targets()["muse_spark_residual_gate"]}
    ledger_c3_none = hb.run_halobench_3arm(
        targets=targets,
        seeds=(42,),
        arms=hb.COMPARE_ARM_NAMES,
        frontier_generator=None,
        compare_frontier_generator=hb.MockFrontierGenerator(),
        local_ft_generator=hb.MockLocalGenerator(),
        local_base_generator=hb.MockLocalGenerator(),
        evaluator=hb.MockCandidateEvaluator(),
        max_rounds=2,
    )
    assert set(ledger_c3_none["multiseed_summary"]["factorial_2x3"]["present_arms"]) == set(hb.COMPARE_ARM_NAMES)
    with pytest.raises(ValueError, match="Missing frontier_generator"):
        hb.run_halobench_3arm(
            targets=targets,
            seeds=(42,),
            arms=("arm_a_frontier_alone",),
            frontier_generator=None,
            evaluator=hb.MockCandidateEvaluator(),
            max_rounds=1,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
