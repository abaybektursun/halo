"""Unit tests for Claude Code loopback OpenAI bridge and Arm D (Neon vs Fable 5.2 + FT vs Fable 5.2)."""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from typing import Any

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
    assert "--system-prompt" in captured_cmd and captured_cmd[captured_cmd.index("--system-prompt") + 1] == "SYS_PROMPT"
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
            code = f"import torch\n# {self.model}\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n"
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
    assert t_led["arms"]["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"]["best_speedup"] == pytest.approx(1.55)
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
    assert out.in_cached == 100 and out.in_uncached == 800 and out.out_tokens == 70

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
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
