"""Regression CPU tests for shared-GPU BudgetTracker billing, compile-fallback guard, chat_completion alias, and heartbeats."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import TurnGeneration
from scripts.environments.evaluation import run_agentic_eval as runner_mod
from scripts.environments.evaluation.kernelforge_long_horizon import LongHorizonKernelForgeEnvironment
from scripts.environments.evaluation.multi_agent_kernel_orchestrator import (
    BudgetSpec,
    BudgetTracker,
    DryRunArchitect,
    LocalModelArchitect,
    _DynamicAsyncBarrier,
    _make_architect_callback,
    run_parallel_islands_episode,
)
from scripts.environments.inference import eval_kernelforge as eval_kf_mod
from scripts.environments.inference.serve_inkling2_openai import (
    INKLING2_EOS_TOKEN_IDS,
    CompileFallbackError,
    InProcessInkling2ToolBackend,
)

_REF_CODE = """\
import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 2.0 + 1.0

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(16, 64)]
"""


def _make_kernel(block_size: int, tag: str = "k") -> str:
    return f"""\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def k_{tag}(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * 2.0 + 1.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        k_{tag}[grid](x, out, n, BLOCK_SIZE={block_size})
        return out
"""


def _tc(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class _StubTokenizer:
    eos_token_id = INKLING2_EOS_TOKEN_IDS[0]
    pad_token_id = INKLING2_EOS_TOKEN_IDS[1]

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
        return " | ".join(f"{m.get('role')}:{m.get('content')}" for m in messages)

    def __call__(self, prompt: str, return_tensors: str = "pt", add_special_tokens: bool = False) -> dict[str, Any]:
        del prompt, return_tensors, add_special_tokens
        ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del token_ids, skip_special_tokens
        return "<|message_model|><|content_text|>Hello from Inkling.<|end_message|><|content_model_end_sampling|>"


class _StubModel:
    device = torch.device("cpu")

    def __init__(self, *, fail_on_compile_config: bool = False) -> None:
        self.fail_on_compile_config = fail_on_compile_config
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.generate_calls.append(dict(kwargs))
        if self.fail_on_compile_config and kwargs.get("compile_config") is not None:
            raise RuntimeError("Simulated B=4 StaticCache compile failure")
        input_ids = kwargs["input_ids"]
        bsz = int(input_ids.shape[0])
        gen = torch.tensor([[42, INKLING2_EOS_TOKEN_IDS[0]]] * bsz, dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen], dim=1)


# ---------------------------------------------------------------------------
# 1. BudgetTracker concurrent-island shared-GPU billing tests
# ---------------------------------------------------------------------------


def test_budget_tracker_four_concurrent_islands_no_quadruple_billing() -> None:
    """4 concurrent islands sharing 1 GPU must bill 1x wall-clock GPU USD while preserving summed_island_decode_s."""
    now = [0.0]
    spec = BudgetSpec(wall_clock_cap_s=900.0, usd_cap=2.00, profile_cap=32, gpu_hourly_usd=4.54)
    tracker = BudgetTracker(spec, clock_fn=lambda: now[0])

    # Simulate 4 islands decoding concurrently for 300s of real wall-clock time on 1 GPU.
    ctxs = [tracker.track_local_decode() for _ in range(4)]
    for ctx in ctxs:
        ctx.__enter__()

    # Mid-flight check at t=150s: live shared GPU wall time is 150s (not 600s).
    now[0] = 150.0
    assert tracker.shared_gpu_wall_s() == pytest.approx(150.0, abs=1e-6)
    assert tracker.gpu_usd() == pytest.approx(spec.compute_gpu_usd(150.0), abs=1e-6)

    # Overlapping verification [150, 200] on the same shared GPU must not double-bill on top of decode.
    with tracker.track_verify():
        now[0] = 200.0

    # All 4 decode calls finish at t=300s.
    now[0] = 300.0
    for ctx in ctxs:
        ctx.__exit__(None, None, None)

    snap = tracker.snapshot()
    assert snap["local_decode_s"] == pytest.approx(300.0, abs=1e-4)
    assert snap["summed_island_decode_s"] == pytest.approx(1200.0, abs=1e-4)
    assert snap["shared_gpu_wall_s"] == pytest.approx(300.0, abs=1e-4)
    assert snap["verify_s"] == pytest.approx(50.0, abs=1e-4)
    assert snap["summed_verify_s"] == pytest.approx(50.0, abs=1e-4)
    assert snap["peak_concurrent_gpu_ops"] == 5
    # Must bill 300s ($0.378333) — NOT 4x 1200s ($1.513333) or 1250s ($1.576389)!
    assert snap["gpu_usd"] == pytest.approx(spec.compute_gpu_usd(300.0), abs=1e-5)
    assert tracker.is_exhausted() is False

    # Also verify explicit active_concurrent_islands divisor on record_gpu_time.
    t_manual = BudgetTracker(spec, clock_fn=lambda: 0.0)
    for _ in range(4):
        t_manual.record_gpu_time(local_decode_s=100.0, active_concurrent_islands=4)
    m_snap = t_manual.snapshot()
    assert m_snap["summed_island_decode_s"] == pytest.approx(400.0, abs=1e-4)
    assert m_snap["local_decode_s"] == pytest.approx(100.0, abs=1e-4)
    assert m_snap["shared_gpu_wall_s"] == pytest.approx(100.0, abs=1e-4)
    assert m_snap["gpu_usd"] == pytest.approx(spec.compute_gpu_usd(100.0), abs=1e-5)


def test_parallel_islands_reaches_sync_barrier_without_premature_usd_kill() -> None:
    """Under M5 (4 concurrent islands, usd_cap=$2.00, sync_interval_turns=3), shared-GPU billing reaches crossover."""
    now = [0.0]
    spec = BudgetSpec(wall_clock_cap_s=900.0, usd_cap=2.00, profile_cap=32, gpu_hourly_usd=4.54)
    tracker = BudgetTracker(spec, clock_fn=lambda: now[0])
    architect = DryRunArchitect(simulated_in_tokens=500, simulated_out_tokens=150, bill_as_frontier=True)

    task = {
        "task_id": "m5_billing_regression",
        "target_arch": "SM100",
        "prompt": "Optimize the reference PyTorch kernel into Triton.",
        "context": {
            "answer": _REF_CODE,
            "reference_code": _REF_CODE,
            "target_arch": "SM100",
            "family": "test_family",
            "bottleneck_class": "memory_bound_fusion",
            "dataset_split": "eval_holdout",
            "is_eval_holdout": True,
        },
    }

    def _verify(payload: dict[str, Any]) -> dict[str, Any]:
        src = str(payload.get("raw_candidate_code") or payload.get("candidate_code") or "")
        spd = 2.0 if "BLOCK_SIZE=128" in src else 1.2
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "crashed": False,
            "timed_out": False,
            "candidate_timing": {"median_ms": 1.0 / spd},
            "compile_timing": {"median_ms": 1.0},
            "kernels_metadata": [{"name": "k", "n_regs": 32, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}],
            "privileged_feedback": f"<privileged_compiler_feedback>parity: PASS speedup_vs_compile={spd:.3f}x</privileged_compiler_feedback>",
        }

    # Simulate 4 islands synchronizing per turn on a shared micro-batch where each turn takes 150s of wall time.
    # Under the old 4x bug: 3 turns * 4 islands * 150s = 1800s -> $2.27 > $2.00 cap -> killed BEFORE turn 3 barrier!
    # Under shared wall-clock billing: 3 turns * 150s = 450s -> $0.5675 << $2.00 -> reaches barrier & architect_calls>=1!
    turn_arrivals: dict[int, int] = {}
    turn_events: dict[int, asyncio.Event] = {}

    def _factory(island_id: str, idx: int):
        state = {"t": 0}

        async def _req(messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort) -> TurnGeneration:
            del messages, config, effort
            t = state["t"]
            state["t"] += 1
            ev = turn_events.setdefault(t, asyncio.Event())
            turn_arrivals[t] = turn_arrivals.get(t, 0) + 1
            if turn_arrivals[t] == 4:
                now[0] += 150.0
                ev.set()
            else:
                await ev.wait()

            if t == 0:
                return TurnGeneration(
                    text="",
                    tool_calls=[
                        _tc(f"{island_id}_w0", "write_kernel", {"code": _make_kernel(128 + 64 * idx, f"i{idx}")})
                    ],
                    reasoning="Write baseline.",
                    tokens=20,
                    finish_reason="tool_calls",
                )
            if t == 1:
                return TurnGeneration(
                    text="",
                    tool_calls=[_tc(f"{island_id}_p1", "profile_kernel", {"candidate_id": "cand_0"})],
                    reasoning="Profile baseline.",
                    tokens=20,
                    finish_reason="tool_calls",
                )
            if t == 2:
                return TurnGeneration(
                    text="",
                    tool_calls=[_tc(f"{island_id}_l2", "list_candidates", {})],
                    reasoning="Inspect before barrier.",
                    tokens=15,
                    finish_reason="tool_calls",
                )
            return TurnGeneration(
                text="",
                tool_calls=[_tc(f"{island_id}_sub", "submit_kernel", {"candidate_id": "cand_0"})],
                reasoning="Submit after crossover.",
                tokens=15,
                finish_reason="tool_calls",
            )

        return _req

    res = asyncio.run(
        run_parallel_islands_episode(
            task,
            _factory,
            architect=architect,
            arm_id="M5_multi_frontier_ft",
            num_islands=4,
            sync_interval_turns=3,
            max_turns_per_island=4,
            budget=spec,
            budget_tracker=tracker,
            verifier_fn=_verify,
        )
    )
    snap = res.budget_snapshot
    assert len(res.crossover_rounds) == 1
    assert snap["architect_calls"] >= 1
    assert snap["exhaustion_reason"] is None
    assert snap["summed_island_decode_s"] == pytest.approx(2400.0, abs=1e-2)
    assert snap["local_decode_s"] == pytest.approx(600.0, abs=1e-2)
    assert snap["gpu_usd"] == pytest.approx(spec.compute_gpu_usd(600.0), abs=1e-4)


# ---------------------------------------------------------------------------
# 2. InProcessInkling2ToolBackend.chat_completion alias test
# ---------------------------------------------------------------------------


def test_inprocess_backend_chat_completion_alias_matches_create_chat_completion() -> None:
    """chat_completion must be a clean compatibility alias delegating directly to create_chat_completion."""
    backend = InProcessInkling2ToolBackend(
        model=_StubModel(),
        tokenizer=_StubTokenizer(),
        device="cpu",
        served_model_name="inkling2-test",
    )
    messages = [{"role": "user", "content": "Say hello."}]
    try:
        resp_create = backend.create_chat_completion(messages, max_tokens=16, temperature=0.0)
        resp_alias = backend.chat_completion(messages, max_tokens=16, temperature=0.0)

        assert resp_create["object"] == "chat.completion"
        assert resp_alias["object"] == resp_create["object"]
        assert resp_alias["model"] == resp_create["model"] == "inkling2-test"
        assert resp_alias["choices"][0]["message"] == resp_create["choices"][0]["message"]
        assert resp_alias["choices"][0]["finish_reason"] == resp_create["choices"][0]["finish_reason"] == "stop"
        assert resp_alias["usage"] == resp_create["usage"]
        assert resp_alias["choices"][0]["message"]["content"] == "Hello from Inkling."

        # Verify direct delegation when create_chat_completion is overridden/spied.
        captured: dict[str, Any] = {}

        def _spy(msgs: Any, **kwargs: Any) -> dict[str, Any]:
            captured["messages"] = msgs
            captured["kwargs"] = kwargs
            return {"id": "spy-1", "object": "chat.completion", "choices": []}

        backend.create_chat_completion = _spy  # type: ignore[method-assign]
        out = backend.chat_completion(messages, model="custom-m", max_tokens=32, session_id="s1")
        assert out["id"] == "spy-1"
        assert captured["messages"] == messages
        assert captured["kwargs"]["model"] == "custom-m"
        assert captured["kwargs"]["max_tokens"] == 32
        assert captured["kwargs"]["session_id"] == "s1"
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# 3. Hard-fail compile fallback guard tests (backend + run_agentic_eval CLI)
# ---------------------------------------------------------------------------


def test_inprocess_backend_fail_on_compile_fallback_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """fail_on_compile_fallback=True must raise CompileFallbackError loudly while False preserves debug fallback."""
    messages = [{"role": "user", "content": "Write a kernel."}]

    # (a) CPU fallback when compile_decode_mode="reduce-overhead": raises loudly when strict, succeeds when allowed.
    strict_backend = InProcessInkling2ToolBackend(
        model=_StubModel(),
        tokenizer=_StubTokenizer(),
        device="cpu",
        compile_decode_mode="reduce-overhead",
        fail_on_compile_fallback=True,
    )
    try:
        with pytest.raises(CompileFallbackError, match="fail_on_compile_fallback=True"):
            strict_backend.generate_turn(messages, max_tokens=16)
        assert strict_backend.get_stats()["compile_fallbacks"] == 1
    finally:
        strict_backend.close()

    permissive_backend = InProcessInkling2ToolBackend(
        model=_StubModel(),
        tokenizer=_StubTokenizer(),
        device="cpu",
        compile_decode_mode="reduce-overhead",
        fail_on_compile_fallback=False,
    )
    try:
        parsed, meta = permissive_backend.generate_turn(messages, max_tokens=16)
        assert parsed.content == "Hello from Inkling."
        assert meta["metrics"]["compile_decode_mode"] == "none"
        assert permissive_backend.get_stats()["compile_fallbacks"] == 1
    finally:
        permissive_backend.close()

    # (b) Runtime compiled StaticCache failure (e.g. B=4 compile smoke failure): raises loudly when strict.
    monkeypatch.setattr(
        InProcessInkling2ToolBackend,
        "_can_use_compiled_decode",
        lambda self, dev, pw, mnt: True,
    )
    b4_strict = InProcessInkling2ToolBackend(
        model=_StubModel(fail_on_compile_config=True),
        tokenizer=_StubTokenizer(),
        device="cpu",
        compile_decode_mode="reduce-overhead",
        fail_on_compile_fallback=True,
    )
    try:
        with pytest.raises(CompileFallbackError, match="Simulated B=4 StaticCache compile failure"):
            b4_strict.generate_turn(messages, max_tokens=16)
        assert b4_strict.get_stats()["compile_fallbacks"] == 1
    finally:
        b4_strict.close()

    b4_permissive = InProcessInkling2ToolBackend(
        model=_StubModel(fail_on_compile_config=True),
        tokenizer=_StubTokenizer(),
        device="cpu",
        compile_decode_mode="reduce-overhead",
        fail_on_compile_fallback=False,
    )
    try:
        parsed, meta = b4_permissive.generate_turn(messages, max_tokens=16)
        assert parsed.content == "Hello from Inkling."
        assert meta["metrics"]["compile_decode_mode"] == "none"
        assert b4_permissive.get_stats()["compile_fallbacks"] == 1
    finally:
        b4_permissive.close()


def test_run_agentic_eval_compile_fallback_cli_flags_and_enforcement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_agentic_eval must fail fast on compile fallback unless --allow-uncompiled-fallback is passed."""
    assert runner_mod._should_fail_on_compile_fallback(runner_mod.parse_args([])) is False
    assert (
        runner_mod._should_fail_on_compile_fallback(
            runner_mod.parse_args(["--compile-decode-mode", "reduce-overhead"])
        )
        is True
    )
    assert (
        runner_mod._should_fail_on_compile_fallback(
            runner_mod.parse_args(["--compile-decode-mode", "reduce-overhead", "--allow-uncompiled-fallback"])
        )
        is False
    )
    assert runner_mod._should_fail_on_compile_fallback(runner_mod.parse_args(["--fail-on-compile-fallback"])) is True

    seen_flags: list[bool] = []

    class _FallbackReportingBackend:
        def __init__(self, model_id: str, **kwargs: Any) -> None:
            del model_id
            self.fail_on_compile_fallback = bool(kwargs.get("fail_on_compile_fallback", False))
            seen_flags.append(self.fail_on_compile_fallback)

        async def request_turn(
            self,
            messages: list[dict[str, Any]],
            config: RolloutConfig,
            effort: Any = None,
            *,
            tools: list[dict[str, Any]] | None = None,
        ) -> TurnGeneration:
            del messages, config, effort, tools
            return TurnGeneration(text="Done.", tool_calls=[], reasoning="", tokens=4, finish_reason="stop")

        def get_stats(self) -> dict[str, Any]:
            return {
                "compile_decode_mode": "none",
                "compile_fallbacks": 1,
                "total_requests": 1,
                "total_batches": 1,
            }

        def close(self) -> None:
            pass

    monkeypatch.setattr(runner_mod, "_load_inprocess_backend_cls", lambda: _FallbackReportingBackend)

    with pytest.raises(RuntimeError, match="Compiled decode fallback detected"):
        runner_mod.main(
            [
                "--track",
                "swe",
                "--backend",
                "inprocess",
                "--swe-buckets",
                "python_debug",
                "--swe-limit",
                "1",
                "--compile-decode-mode",
                "reduce-overhead",
                "--out-json",
                str(tmp_path / "strict_fail.json"),
            ]
        )
    assert seen_flags[-1] is True

    # Explicit --allow-uncompiled-fallback allows the debug/CPU run to complete cleanly.
    out_ok = tmp_path / "allowed_fallback.json"
    rc = runner_mod.main(
        [
            "--track",
            "swe",
            "--backend",
            "inprocess",
            "--swe-buckets",
            "python_debug",
            "--swe-limit",
            "1",
            "--compile-decode-mode",
            "reduce-overhead",
            "--allow-uncompiled-fallback",
            "--out-json",
            str(out_ok),
        ]
    )
    assert rc == 0
    assert seen_flags[-1] is False
    report = json.loads(out_ok.read_text(encoding="utf-8"))
    assert report["metadata"]["fail_on_compile_fallback"] is False
    assert report["metadata"]["allow_uncompiled_fallback"] is True


# ---------------------------------------------------------------------------
# 4. Unbuffered heartbeat output verification
# ---------------------------------------------------------------------------


def test_unbuffered_progress_heartbeats_printed_per_episode_and_batch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify both run_agentic_eval and eval_kernelforge print flushed progress heartbeats with elapsed_s."""
    rc = runner_mod.main(
        [
            "--track",
            "swe",
            "--backend",
            "dry-run",
            "--swe-buckets",
            "python_debug",
            "--swe-limit",
            "1",
            "--out-json",
            str(tmp_path / "hb.json"),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[HEARTBEAT][agentic_eval]" in out
    assert "completed=1/1" in out
    assert "elapsed_s=" in out

    # Also verify eval_kernelforge per-batch + per-episode heartbeats.
    class _MiniEnv:
        target_arch = "SM90"
        system_prompt = "sys"
        solve_speedup_threshold = 1.0

        def verify_source_for_spec(self, spec: dict[str, Any], code: str) -> dict[str, Any]:
            del spec, code
            return {
                "ast_passed": True,
                "correctness_passed": True,
                "kernels_metadata": [{"n_spills": 0}],
                "candidate_timing": {"median_ms": 0.5},
                "compile_timing": {"median_ms": 1.0},
            }

        def _compute_breakdown_from_result(self, spec: dict[str, Any], ver: dict[str, Any]) -> dict[str, Any]:
            del spec, ver
            return {
                "reward": 1.0,
                "solve_rate": 1.0,
                "fast_1_0": True,
                "fast_1_2": True,
                "fast_1_5": True,
                "speedup_vs_compile": 2.0,
            }

    rows = [
        {"id": "op_a", "reference_code": _REF_CODE, "family": "fam"},
        {"id": "op_b", "reference_code": _REF_CODE, "family": "fam"},
    ]
    eval_kf_mod.evaluate_prescriber_coder_mode(
        _MiniEnv(),  # type: ignore[arg-type]
        rows,
        mode="single_agent",
        generate_fn=lambda prompts: [_make_kernel(256, "hb") for _ in prompts],
        prompt_batch_size=1,
        seed=7,
    )
    kf_out = capsys.readouterr().out
    assert "[HEARTBEAT][eval_kernelforge]" in kf_out
    assert "stage=coder_t0 batch=1/2" in kf_out
    assert "stage=coder_t0 batch=2/2" in kf_out
    assert "stage=verify_t0 episode=1/2" in kf_out
    assert "stage=verify_t0 episode=2/2" in kf_out
    assert "elapsed_s=" in kf_out


# ---------------------------------------------------------------------------
# 5. P0-1, P1-1, P1-2 Regression Tests (verifier_fn=None, Barrier Race, LocalModelArchitect)
# ---------------------------------------------------------------------------


def test_live_gpu_verifier_none_enforces_budget_and_populates_ledger_before_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even when verifier_fn=None (live GPU mode), profiles_used, verify_s, anytime_events, and
    mid-episode ParetoKernelLedger crossover BEFORE barrier t=3 must all execute cleanly."""
    now = [0.0]
    spec = BudgetSpec(wall_clock_cap_s=600.0, usd_cap=2.50, profile_cap=16, gpu_hourly_usd=4.54)
    tracker = BudgetTracker(spec, clock_fn=lambda: now[0])
    architect = DryRunArchitect(simulated_in_tokens=400, simulated_out_tokens=100, bill_as_frontier=False)

    live_calls: list[str] = []

    def _fake_live_verify(self: Any, prob_spec: dict[str, Any], code: str) -> dict[str, Any]:
        del self, prob_spec
        live_calls.append(code)
        now[0] += 5.0
        if "BLOCK_SIZE=128" in code:
            return {
                "ast_passed": True,
                "correctness_passed": False,
                "crashed": False,
                "timed_out": False,
                "error": "parity_fail: max_abs=0.42 on tile boundary",
                "kernels_metadata": [],
                "privileged_feedback": "<privileged_compiler_feedback>parity: FAIL max_abs=0.42</privileged_compiler_feedback>",
            }
        spd = 2.20 if "BLOCK_SIZE=256" in code else 1.25
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "crashed": False,
            "timed_out": False,
            "candidate_timing": {"median_ms": 1.0 / spd},
            "compile_timing": {"median_ms": 1.0},
            "hbm_ref_bytes": 4_000_000,
            "hbm_cand_bytes": 2_000_000,
            "kernels_metadata": [{"name": "k", "n_regs": 32, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}],
            "privileged_feedback": f"<privileged_compiler_feedback>parity: PASS speedup_vs_compile={spd:.3f}x</privileged_compiler_feedback>",
        }

    monkeypatch.setattr(LongHorizonKernelForgeEnvironment, "verify_source_for_spec", _fake_live_verify)

    task = {
        "task_id": "p0_1_live_gpu_verifier_none",
        "target_arch": "SM90",
        "prompt": "Optimize the reference PyTorch kernel into Triton.",
        "context": {
            "answer": _REF_CODE,
            "reference_code": _REF_CODE,
            "target_arch": "SM90",
            "family": "test_family",
            "bottleneck_class": "memory_bound_fusion",
            "dataset_split": "eval_holdout",
            "is_eval_holdout": True,
        },
    }

    saw_leader_at_t3: dict[str, bool] = {}
    saw_failed_hyp_at_t3: dict[str, bool] = {}

    def _factory(island_id: str, idx: int):
        state = {"t": 0}
        init_bs = [128, 256, 512, 1024][idx]

        async def _req(messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort) -> TurnGeneration:
            del config, effort
            t = state["t"]
            state["t"] += 1
            joined = "\n".join(str(m.get("content") or "") for m in messages)
            if t == 0:
                return TurnGeneration(
                    text="",
                    tool_calls=[_tc(f"{island_id}_w0", "write_kernel", {"code": _make_kernel(init_bs, f"live{idx}")})],
                    reasoning="Write initial kernel.",
                    tokens=20,
                    finish_reason="tool_calls",
                )
            if t == 1:
                return TurnGeneration(
                    text="",
                    tool_calls=[_tc(f"{island_id}_p1", "profile_kernel", {"candidate_id": "cand_0"})],
                    reasoning="Profile live GPU candidate.",
                    tokens=20,
                    finish_reason="tool_calls",
                )
            if t == 2:
                return TurnGeneration(
                    text="",
                    tool_calls=[_tc(f"{island_id}_l2", "list_candidates", {})],
                    reasoning="Inspect before barrier.",
                    tokens=15,
                    finish_reason="tool_calls",
                )
            # Turn 3: after crossover barrier round 1!
            saw_leader_at_t3[island_id] = (
                "island_1" in joined
                and "2.200x" in joined
                and "(no verified kernels across islands yet)" not in joined
            )
            saw_failed_hyp_at_t3[island_id] = "parity_fail" in joined
            return TurnGeneration(
                text="",
                tool_calls=[_tc(f"{island_id}_sub", "submit_kernel", {"candidate_id": "cand_0"})],
                reasoning="Submit after crossover.",
                tokens=15,
                finish_reason="tool_calls",
            )

        return _req

    res = asyncio.run(
        run_parallel_islands_episode(
            task,
            _factory,
            architect=architect,
            arm_id="M4_multi_ft_self",
            num_islands=4,
            sync_interval_turns=3,
            max_turns_per_island=4,
            budget=spec,
            budget_tracker=tracker,
            verifier_fn=None,
        )
    )
    snap = res.budget_snapshot
    assert len(live_calls) == 4
    assert snap["profiles_used"] == 4
    assert snap["verify_s"] > 0.0
    assert snap["verify_s"] == pytest.approx(20.0, abs=1e-4)
    assert len(res.anytime_events) == 4
    assert all("turn" in ev and "profiles_used" in ev and "total_usd" in ev for ev in res.anytime_events)
    assert len(res.crossover_rounds) == 1
    assert res.crossover_rounds[0]["ledger_entries"] == 3
    assert res.crossover_rounds[0]["ledger_failed_hypotheses"] >= 1
    assert res.crossover_rounds[0]["profiles_used_at_barrier"] == 4
    assert res.crossover_rounds[0]["global_best_speedup"] == pytest.approx(2.20, abs=1e-3)
    assert all(saw_leader_at_t3.values()), f"Islands missed live leader at barrier t=3: {saw_leader_at_t3}"
    assert all(saw_failed_hyp_at_t3.values()), (
        f"Islands missed failed hypothesis at barrier t=3: {saw_failed_hyp_at_t3}"
    )
    assert res.winning_island_id == "island_1"
    assert res.speedup_vs_compile == pytest.approx(2.20, abs=1e-3)

    # Also enforce profile_cap=2 in verifier_fn=None mode: 3rd live GPU call must be blocked BEFORE launching!
    live_calls.clear()
    cap_spec = BudgetSpec(wall_clock_cap_s=600.0, usd_cap=2.50, profile_cap=2, gpu_hourly_usd=4.54)
    cap_tracker = BudgetTracker(cap_spec, clock_fn=lambda: now[0])
    assert cap_tracker.can_profile() is True
    cap_res = asyncio.run(
        run_parallel_islands_episode(
            task,
            _factory,
            architect=architect,
            arm_id="M4_multi_ft_self",
            num_islands=4,
            sync_interval_turns=3,
            max_turns_per_island=3,
            budget=cap_spec,
            budget_tracker=cap_tracker,
            verifier_fn=None,
        )
    )
    assert cap_res.budget_snapshot["profiles_used"] == 2
    assert len(live_calls) == 2
    assert cap_tracker.can_profile() is False
    assert cap_res.exhaustion_reason == "profile_cap"


def test_dynamic_async_barrier_concurrent_leave_no_double_release() -> None:
    """Concurrent leave() calls while on_release_by_round is awaiting must NEVER double-release the same round."""

    async def _run() -> None:
        barrier = _DynamicAsyncBarrier(["i0", "i1", "i2", "i3"])
        release_calls: list[int] = []

        async def _slow_supervisor(round_idx: int) -> dict[str, str]:
            release_calls.append(round_idx)
            await asyncio.sleep(0.03)
            return {"i0": f"directive_r{round_idx}", "i1": f"directive_r{round_idx}"}

        # i0 and i1 arrive at round 1 and wait for i2 and i3.
        t_i0 = asyncio.create_task(barrier.arrive(1, "i0", lambda: _slow_supervisor(1)))
        t_i1 = asyncio.create_task(barrier.arrive(1, "i1", lambda: _slow_supervisor(1)))
        await asyncio.sleep(0.01)

        # i2 and i3 leave concurrently; i2 still sees i3 active, i3 triggers round 1 release,
        # and a racing duplicate/additional leave must never invoke _slow_supervisor(1) twice.
        await asyncio.gather(
            barrier.leave("i2", _slow_supervisor),
            barrier.leave("i3", _slow_supervisor),
            barrier.leave("i3", _slow_supervisor),
        )
        res0, res1 = await asyncio.gather(t_i0, t_i1)
        assert release_calls == [1], f"Expected single supervisor release for round 1, got {release_calls}"
        assert res0 == {"i0": "directive_r1", "i1": "directive_r1"}
        assert res1 == {"i0": "directive_r1", "i1": "directive_r1"}

        # Also test arrive-as-leader racing with concurrent leave on round 2:
        release_calls.clear()
        t2_i0 = asyncio.create_task(barrier.arrive(2, "i0", lambda: _slow_supervisor(2)))
        await asyncio.sleep(0.01)
        t2_i1 = asyncio.create_task(barrier.arrive(2, "i1", lambda: _slow_supervisor(2)))
        await asyncio.sleep(0.005)
        # While i1 is awaiting _slow_supervisor(2), i0 leaves concurrently -> must NOT double-fire round 2!
        await barrier.leave("i0", _slow_supervisor)
        r2_0, r2_1 = await asyncio.gather(t2_i0, t2_i1)
        assert release_calls == [2], f"Expected single supervisor release for round 2, got {release_calls}"
        assert r2_0 == {"i0": "directive_r2", "i1": "directive_r2"}
        assert r2_1 == {"i0": "directive_r2", "i1": "directive_r2"}

    asyncio.run(_run())


def test_local_model_architect_uses_track_local_decode_no_overlap_overcount() -> None:
    """LocalModelArchitect overlapping peer island decode must deduplicate GPU wall time via track_local_decode()."""
    now = [0.0]
    spec = BudgetSpec(wall_clock_cap_s=600.0, usd_cap=2.50, profile_cap=16, gpu_hourly_usd=4.54)
    tracker = BudgetTracker(spec, clock_fn=lambda: now[0])

    async def _local_backend(
        messages: list[dict[str, Any]], config: RolloutConfig, effort: EpisodeEffort
    ) -> TurnGeneration:
        del messages, config, effort
        now[0] += 40.0
        return TurnGeneration(text="Use BLOCK_SIZE=256 and 2 stages.", tool_calls=[], reasoning="", tokens=24)

    arch = LocalModelArchitect(_local_backend)
    cb = _make_architect_callback(arch, tracker)

    async def _run() -> None:
        # Simulate 3 peer islands actively decoding across [0, 100] on the same GPU.
        peer_ctxs = [tracker.track_local_decode() for _ in range(3)]
        for c in peer_ctxs:
            c.__enter__()
        now[0] = 20.0
        # LocalModelArchitect runs during [20, 60], fully overlapped with the 3 peer islands.
        advice = await cb({"mode": "diagnose", "task_id": "op_x", "target_arch": "SM90", "question": "Spills?"})
        assert "BLOCK_SIZE=256" in advice
        now[0] = 100.0
        for c in peer_ctxs:
            c.__exit__(None, None, None)

    asyncio.run(_run())
    snap = tracker.snapshot()
    # Deduplicated GPU wall-clock must be EXACTLY 100.0s (not 100 + 40/4 = 110.0s!).
    assert snap["shared_gpu_wall_s"] == pytest.approx(100.0, abs=1e-4)
    assert snap["local_decode_s"] == pytest.approx(100.0, abs=1e-4)
    assert snap["summed_island_decode_s"] == pytest.approx(340.0, abs=1e-4)
    assert snap["gpu_usd"] == pytest.approx(spec.compute_gpu_usd(100.0), abs=1e-5)
    assert snap["frontier_api_usd"] == 0.0
    assert snap["architect_calls"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
