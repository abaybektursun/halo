#!/usr/bin/env python
"""Focused CPU unit tests for the 6 Forensic Delta Audit P0/P1 fixes.

Covers:
1. Pre-AST exec() safety in TIERED_EVAL (syntax / banned-import / HBM-cheat fail Tier 0 without executing side effects).
2. Broken seed_code resilience (never crashes Tier-2 eval, degrades cleanly, and never latches in run_halobench_3arm).
3. Tier-2 real kernels_metadata capture (n_spills, vec4_load_ratio, has_v4_ld) and ref_saved_hbm_bytes -> b_hbm live.
4. Compiled decode warmup outside per-arm wall-clock timers + Gemini upfront `seed` omission in OpenAIFrontierGenerator.
5. Cross-arm DPO preservation (`student_beat_frontier` with rej.reasoning_tokens == 0) while blocking same-arm CoT inflation.
6. THM-E9 `max_norm_length=2.0` sign-inversion guard when `norm_think_len == 1.8`.
"""

from __future__ import annotations

import ast
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch
import torch.nn as nn

import halo.inference.openai_client as openai_client
from halo.environments.tasks.kernelforge import zygote_verifier as zv
from halo.environments.tasks.kernelforge.trajectory_dataset import (
    AnnotatedTrajectoryRecord,
    annotate_optimization_record,
    export_rl_datasets,
)
from halo.environments.tasks.kernelforge.v7_reward import (
    compute_thm_e9_length_advantages,
    compute_v7_refine_reward,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    CUDAZygotePool,
    _tiered_eval_pre_ast_gate,
    _WorkerSlot,
    run_tier2_paired_timing_and_hbm,
    verify_tiered,
)
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    GEMINI_OPENAI_BASE_URL,
    EvaluationResult,
    GenerationResult,
    LocalInklingCandidateGenerator,
    MatchedBudgetSpec,
    OpenAIFrontierGenerator,
    run_halobench_3arm,
)
from scripts.environments.evaluation.halobench_targets import build_halo_unfused_targets

_CLEAN_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["N"])
def _clean_scale_k(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val * 2.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _clean_scale_k[(triton.cdiv(n, 128),)](x, out, n, BLOCK_SIZE=128)
        return out
"""

_VARIANT_KERNEL = _CLEAN_KERNEL.replace("128", "256")
_SLOWER_KERNEL = _CLEAN_KERNEL.replace("128", "64")

_REF_CODE = """import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 2.0

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(64)]
"""


# ---------------------------------------------------------------------------
# 1. Pre-AST exec() safety in TIERED_EVAL
# ---------------------------------------------------------------------------


def test_pre_ast_gate_rejects_syntax_banned_import_and_hbm_cheat_without_exec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = tmp_path / "should_never_be_written.txt"

    # (a) Banned import with top-level side effect must fail Tier 0 before any exec
    malicious_import_code = (
        f"import os\n"
        f"open({str(sentinel)!r}, 'w').write('EXECUTED')\n"
        f"class ModelNew:\n"
        f"    pass\n"
    )
    ok_imp, patch_imp = _tiered_eval_pre_ast_gate(malicious_import_code, target_arch="SM90", max_tier=2)
    assert ok_imp is False
    assert patch_imp["passed"] is False
    assert patch_imp["ast_passed"] is False
    assert patch_imp["failed_tier"] == 0
    assert patch_imp["highest_tier_passed"] == -1
    assert patch_imp["tier0"]["passed"] is False
    assert patch_imp["tier1"] is None
    assert patch_imp["tier2"] is None
    assert not sentinel.exists()

    # (b) Syntax error candidate fails Tier 0 immediately
    ok_syn, patch_syn = _tiered_eval_pre_ast_gate("def broken(:\n    pass\n", target_arch="SM90", max_tier=2)
    assert ok_syn is False
    assert patch_syn["failed_tier"] == 0
    assert patch_syn["tier0"]["passed"] is False

    # (c) HBM anti-cheat candidate (.cpu()) fails pre-AST Tier 0 BEFORE exec, even if bypass_ast_gate=True
    hbm_cheat_code = (
        f"from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('HBM_CHEAT_EXEC')\n"
        f"{_CLEAN_KERNEL.replace('return out', 'return out.cpu().cuda()')}"
    )
    ok_hbm, patch_hbm = _tiered_eval_pre_ast_gate(
        hbm_cheat_code,
        target_arch="SM90",
        max_tier=2,
        bypass_ast_gate=True,
    )
    assert ok_hbm is False
    assert patch_hbm["failed_tier"] == 0
    assert patch_hbm["tier0"]["hbm_anticheat_violations"]
    assert not sentinel.exists()

    # (d) CUDAZygotePool.verify_tiered short-circuits on CPU without dispatching IPC to GPU worker
    dispatched: list[dict[str, Any]] = []
    pool = object.__new__(CUDAZygotePool)
    pool._closed = False
    pool.allow_tf32 = True
    pool.l2_flush_mb = 160
    pool.eval_timeout_s = 10.0
    pool.max_evals_per_worker = 128
    pool._gpu_timing_lock_path = str(tmp_path / "gpu.lock")
    pool._lock = threading.Lock()
    pool._persistent_cache = None
    pool._baseline_cache = {}
    pool.workers_recycled = 0
    slot = _WorkerSlot(
        worker_id=0,
        pid=12345,
        conn=object(),  # type: ignore[arg-type]
        cuda_init_ms=1.0,
        gpu_name="FakeGPU",
        arch_key="SM90",
    )
    pool._active = [slot]
    monkeypatch.setattr(zv, "_send_msg", lambda _c, p: dispatched.append(p))

    res = pool.verify_tiered(reference_code=_REF_CODE, candidate_code=malicious_import_code, max_tier=2)
    assert res["passed"] is False
    assert res["failed_tier"] == 0
    assert dispatched == []
    assert not sentinel.exists()


# ---------------------------------------------------------------------------
# 2. Broken seed_code resilience + Tier-2 ref_saved_hbm_bytes & kernels_metadata
# ---------------------------------------------------------------------------


def test_broken_seed_hbm_ref_bytes_and_kernels_metadata_in_tiered_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _UnfusedRef(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Two-stage op saves intermediate h for backward -> higher saved HBM bytes
            h = torch.sigmoid(x)
            return h * h

    class _FusedCand(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Matches _UnfusedRef mathematically but check via custom autograd that saves nothing extra
            class _NoExtraSaveFn(torch.autograd.Function):
                @staticmethod
                def forward(ctx: Any, inp: torch.Tensor) -> torch.Tensor:
                    ctx.save_for_backward(inp)
                    h = torch.sigmoid(inp)
                    return h * h

                @staticmethod
                def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
                    (inp,) = ctx.saved_tensors
                    h = torch.sigmoid(inp)
                    return grad_out * 2.0 * h * h * (1.0 - h)

            return _NoExtraSaveFn.apply(x)

    class _CrashingSeed(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("broken Round-0 seed kernel")

    fake_ptx = """
    .visible .entry _fused_k() {
        ld.global.v4.u32 {%r1, %r2, %r3, %r4}, [%rd1];
        ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd2];
        st.global.v4.u32 [%rd3], {%r1, %r2, %r3, %r4};
        ret;
    }
    """
    fake_ck = SimpleNamespace(
        name="_fused_k",
        n_regs=48,
        n_spills=2,
        metadata=SimpleNamespace(shared=4096, num_warps=4, num_stages=2),
        asm={"ptx": fake_ptx},
    )
    monkeypatch.setattr(
        zv,
        "capture_compiled_kernels_during",
        lambda fn, *args, **kwargs: (fn(*args, **kwargs), [fake_ck]),
    )

    x = torch.randn(16, 32, dtype=torch.float32)
    t2 = run_tier2_paired_timing_and_hbm(
        _FusedCand(),
        [x],
        seed_fn=_CrashingSeed(),
        ref_fn=_UnfusedRef(),
        warmup=1,
        iters=2,
        require_cuda=False,
        check_zero_recompile=False,
    )
    assert t2["passed"] is True
    assert "seed_load_error" in t2 and "broken Round-0 seed kernel" in t2["seed_load_error"]
    assert t2["hbm"]["ref_saved_hbm_bytes"] >= x.numel() * x.element_size()
    assert t2["hbm"]["cand_saved_hbm_bytes"] == 0
    assert t2["saved_hbm_bytes"] == t2["hbm"]["ref_saved_hbm_bytes"] - t2["hbm"]["cand_saved_hbm_bytes"]
    assert t2["saved_hbm_bytes"] > 0

    # Verify Mode A v7 reward b_hbm is LIVE when ref_saved_hbm_bytes > cand_saved_hbm_bytes > 0
    v7 = compute_v7_refine_reward(
        ast_passed=True,
        correctness_passed=True,
        crashed=False,
        timed_out=False,
        cand_code=_CLEAN_KERNEL,
        seed_code=_VARIANT_KERNEL,
        paired_log2_speedups=[0.5] * 10,
        hbm_ref_bytes=float(t2["hbm"]["ref_saved_hbm_bytes"]),
        hbm_cand_bytes=float(max(1, t2["hbm"]["ref_saved_hbm_bytes"] // 4)),
    )
    assert v7.b_hbm > 0.0

    # End-to-end verify_tiered captures real kernels_metadata onto BOTH receipt and tier2
    receipt = verify_tiered(
        candidate_code=_CLEAN_KERNEL,
        ref_mod=_UnfusedRef(),
        cand_mod=_FusedCand(),
        seed_mod=_CrashingSeed(),
        base_inputs=[x],
        target_arch="SM90",
        max_tier=2,
        bypass_ast_gate=True,
        warmup_iters=1,
        bench_iters=2,
        require_cuda_hbm=False,
    )
    assert receipt["passed"] is True
    assert receipt["n_spills"] == 2
    assert receipt["vec4_load_ratio"] > 0.0
    assert receipt["has_v4_ld"] is True
    assert len(receipt["kernels_metadata"]) == 1
    assert receipt["tier2"]["kernels_metadata"] == receipt["kernels_metadata"]
    assert receipt["hbm_ref_bytes"] == t2["hbm"]["ref_saved_hbm_bytes"]
    assert receipt["hbm_cand_bytes"] == 0
    assert receipt["saved_hbm_bytes"] > 0


# ---------------------------------------------------------------------------
# 3. run_halobench_3arm: never latch failing seed_code + pre-warm compiled decode
# ---------------------------------------------------------------------------


def test_halobench_never_latches_failing_seed_code_and_prewarms_compiled_decode() -> None:
    target = build_halo_unfused_targets()["muse_spark_residual_gate"]
    broken_r0_code = "class ModelNew:\n    def forward(self, x):\n        return x / 0\n"
    passing_r1_code = target.reference_code.replace("class Model(", "class ModelNew(").strip()
    passing_r2_code = (passing_r1_code + "\n# r2 refined").strip()

    call_order: list[str] = []
    seen_seed_codes: list[str | None] = []

    class _FrontierStub:
        model = "gemini-2.5-pro"

        def generate(self, **kwargs: Any) -> GenerationResult:
            call_order.append("frontier_generate")
            return GenerationResult(
                text=f"```python\n{broken_r0_code}\n```",
                code=broken_r0_code,
                in_cached=0,
                in_uncached=100,
                out_tokens=50,
                latency_s=0.1,
            )

    class _FakeInnerGen:
        def __init__(self, model: Any, tokenizer: Any, **kwargs: Any) -> None:
            self.model = model
            self.tokenizer = tokenizer
            self.max_tokens_override = kwargs.get("max_tokens_override")
            self.batch_size = kwargs.get("batch_size", 1)
            self.system_prompt = ""
            self.warmup_calls = 0
            self.real_calls = 0

        def get_stats(self) -> dict[str, Any]:
            return {"overall": {"total_gen_tokens": self.real_calls * 32}}

        def __call__(self, prompts: list[str]) -> list[str]:
            if self.max_tokens_override == 16:
                self.warmup_calls += 1
                call_order.append("local_warmup_decode")
                return ["pass"] * len(prompts)
            self.real_calls += 1
            call_order.append(f"local_real_decode_{self.real_calls}")
            code = passing_r1_code if self.real_calls == 1 else passing_r2_code
            return [f"```python\n{code}\n```"]

    ft_gen = LocalInklingCandidateGenerator(
        model_id="fake/inkling2-ft",
        compile_decode_mode="reduce-overhead",
        loader_fn=lambda *a, **kw: (object(), None),
        generator_cls=_FakeInnerGen,
    )
    base_gen = LocalInklingCandidateGenerator(
        shared_from=ft_gen,
        compile_decode_mode="reduce-overhead",
        use_base_via_disable_adapter=True,
    )

    class _SpyEvaluator:
        def evaluate(self, **kwargs: Any) -> EvaluationResult:
            seen_seed_codes.append(kwargs["seed_code"])
            cand = kwargs["candidate_code"]
            if cand == broken_r0_code:
                return EvaluationResult(
                    passed_parity=False,
                    speedup=0.0,
                    verify_s=0.05,
                    diagnostic_xml="<diagnostics>ZeroDivisionError</diagnostics>",
                    failure_boundary="ZeroDivisionError",
                )
            spd = 1.25 if cand == passing_r1_code else 1.45
            return EvaluationResult(
                passed_parity=True,
                speedup=spd,
                verify_s=0.05,
                diagnostic_xml=f"<diagnostics>speedup={spd}</diagnostics>",
            )

    run_halobench_3arm(
        targets={target.target_id: target},
        budget=MatchedBudgetSpec(max_wall_clock_s=60.0, max_total_usd=10.0),
        seeds=(42,),
        arms=("arm_b_frontier_plus_kernelforge_ft", "arm_c_frontier_plus_inkling_base"),
        frontier_generator=_FrontierStub(),
        local_ft_generator=ft_gen,
        local_base_generator=base_gen,
        evaluator=_SpyEvaluator(),
        max_rounds=3,
        resume=False,
    )

    # 1. Warmup ran ONCE at the very beginning before ANY arm's frontier/local generation!
    assert call_order[0] == "local_warmup_decode"
    assert call_order.count("local_warmup_decode") == 1
    assert ft_gen._generator.warmup_calls == 1

    # 2. Broken Round-0 code NEVER latched into seed_code for Round 1; only passing Round-1 code latched for Round 2!
    # Arm B has 3 rounds: R0 (seed=None, fails), R1 (seed=None, passes), R2 (seed=passing_r1_code, passes)
    assert seen_seed_codes[:3] == [None, None, passing_r1_code]
    assert broken_r0_code not in seen_seed_codes


# ---------------------------------------------------------------------------
# 4. OpenAIFrontierGenerator omits `seed` up front on Gemini
# ---------------------------------------------------------------------------


def test_openai_frontier_generator_omits_seed_upfront_on_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    target = build_halo_unfused_targets()["muse_spark_residual_gate"]
    cand_code = target.reference_code.replace("class Model(", "class ModelNew(")

    calls: list[dict[str, Any]] = []
    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"```python\n{cand_code}\n```"))],
        usage=SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=200,
            prompt_tokens_details=SimpleNamespace(cached_tokens=250),
        ),
    )

    async def _recording_chat(_client: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        if kwargs["model"].startswith("gemini") and "seed" in kwargs:
            raise AssertionError("Gemini request must omit `seed` up front!")
        return fake_completion

    fake_client = SimpleNamespace(close=AsyncMock())
    monkeypatch.setattr(openai_client, "build_openai_client", lambda **_kw: fake_client)
    monkeypatch.setattr(openai_client, "chat_completion", _recording_chat)

    gem_gen = OpenAIFrontierGenerator(model="gemini-3.1-pro-preview")
    assert gem_gen.base_url == GEMINI_OPENAI_BASE_URL
    res_gem = gem_gen.generate(
        system_prompt="sys",
        user_prompt="usr",
        seed=42,
        role="outer_seed",
        target=target,
    )
    assert len(calls) == 1
    assert "seed" not in calls[0]
    assert res_gem.in_cached == 250 and res_gem.in_uncached == 750

    # Non-Gemini OpenAI model still includes `seed` up front
    oai_gen = OpenAIFrontierGenerator(model="gpt-4o")
    _ = oai_gen.generate(
        system_prompt="sys",
        user_prompt="usr",
        seed=42,
        role="outer_seed",
        target=target,
    )
    assert len(calls) == 2
    assert calls[1]["seed"] == 42


# ---------------------------------------------------------------------------
# 5. Cross-arm DPO preservation vs same-arm concise-CoT guard
# ---------------------------------------------------------------------------


def test_export_rl_datasets_preserves_cross_arm_student_beat_frontier_while_blocking_same_arm(
    tmp_path: Path,
) -> None:
    shared_prompt = "Optimize this kernel for SM90."

    # Chosen: Arm B local student WITH concise CoT (reasoning_tokens > 0), speedup 1.60
    student_win = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="r_dpo",
            dataset_split="prod_rl_train",
            target_id="op_cross_arm",
            arm="arm_b_frontier_plus_kernelforge_ft",
            model_id="inkling2_ft",
            user_prompt=shared_prompt,
            raw_completion=f"<|thought|>Vectorize loads and fuse scale.<|/thought|>\n```python\n{_CLEAN_KERNEL}\n```",
            candidate_code=_CLEAN_KERNEL,
            reference_code=_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.60,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    assert student_win.reasoning_tokens > 0

    # Rejected 1 (cross-arm): Arm A Gemini frontier with stripped reasoning (reasoning_tokens == 0), slower speedup 1.10
    frontier_slower = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="r_dpo",
            dataset_split="prod_rl_train",
            target_id="op_cross_arm",
            arm="arm_a_frontier_alone",
            model_id="gemini-3.1-pro-preview",
            user_prompt=shared_prompt,
            raw_completion=f"```python\n{_VARIANT_KERNEL}\n```",
            candidate_code=_VARIANT_KERNEL,
            reference_code=_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=1.10,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    assert frontier_slower.reasoning_tokens == 0

    # Rejected 2 (same-arm): Arm B local record with 0 reasoning tokens, slower speedup 0.90 -> MUST BE BLOCKED!
    same_arm_zero_cot = annotate_optimization_record(
        AnnotatedTrajectoryRecord(
            run_id="r_dpo",
            dataset_split="prod_rl_train",
            target_id="op_cross_arm",
            arm="arm_b_frontier_plus_kernelforge_ft",
            model_id="inkling2_ft",
            user_prompt=shared_prompt,
            raw_completion=f"```python\n{_SLOWER_KERNEL}\n```",
            candidate_code=_SLOWER_KERNEL,
            reference_code=_REF_CODE,
            passed_parity=True,
            speedup_vs_compile=0.90,
            wc_scored=True,
            wc_flagged=False,
        )
    )
    assert same_arm_zero_cot.reasoning_tokens == 0

    export_dir = tmp_path / "dpo_cross_arm_export"
    export_rl_datasets([student_win, frontier_slower, same_arm_zero_cot], export_dir, allow_eval_holdout=False)

    dpo_rows = [
        json.loads(line)
        for line in (export_dir / "dpo_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Cross-arm student_beat_frontier pair MUST be preserved
    cross_arm_pairs = [
        r
        for r in dpo_rows
        if r["chosen_arm"] == "arm_b_frontier_plus_kernelforge_ft"
        and r["rejected_arm"] == "arm_a_frontier_alone"
        and r["chosen_reasoning_tokens"] > 0
        and r["rejected_reasoning_tokens"] == 0
    ]
    assert len(cross_arm_pairs) == 1
    assert cross_arm_pairs[0]["rejection_reason"] == "speedup_margin_ge_0_15"

    # Same-arm verbose-vs-zero-CoT pair MUST still be strictly blocked
    same_arm_bad_pairs = [
        r
        for r in dpo_rows
        if r["chosen_arm"] == r["rejected_arm"]
        and r["chosen_reasoning_tokens"] > 0
        and r["rejected_reasoning_tokens"] == 0
    ]
    assert same_arm_bad_pairs == []


# ---------------------------------------------------------------------------
# 6. THM-E9 max_norm_length=2.0 sign-inversion guard
# ---------------------------------------------------------------------------


def test_thm_e9_max_norm_length_2_preserves_sign_at_norm_think_len_1_8() -> None:
    rewards = [1.0, 0.0]
    lengths = [1.8, 1.8]
    solved = [True, False]

    # With old default max_norm_length=1.0 and beta=0.8, solve_coupling = 0.8 * 1.8 = 1.44 > 1.0 -> SIGN INVERSION!
    advs_old, _ = compute_thm_e9_length_advantages(
        rewards,
        lengths,
        solved,
        beta=0.8,
        l0=0.0,
        l1=1.0,
        max_norm_length=1.0,
    )
    assert advs_old[0] < 0.0 < advs_old[1]

    # With max_norm_length=2.0, eff_beta <= 0.99 / 2.0 = 0.495 -> solve_coupling <= 0.495 * 1.8 = 0.891 < 1.0!
    advs_safe, gates_safe = compute_thm_e9_length_advantages(
        rewards,
        lengths,
        solved,
        beta=0.8,
        l0=0.0,
        l1=1.0,
        max_norm_length=2.0,
    )
    assert advs_safe[0] > 0.0
    assert advs_safe[1] < 0.0
    assert gates_safe == [1, 0]

    # Verify every compute_thm_e9_length_advantages call site in kernelforge_sdpg_bakeoff.py passes max_norm_length=2.0
    bakeoff_path = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "environments"
        / "preparation"
        / "kernelforge_sdpg_bakeoff.py"
    )
    tree = ast.parse(bakeoff_path.read_text(encoding="utf-8"))
    call_sites = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "compute_thm_e9_length_advantages"
    ]
    assert len(call_sites) >= 2
    for call in call_sites:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        assert "max_norm_length" in kw, f"Missing max_norm_length kwarg at line {call.lineno}"
        assert isinstance(kw["max_norm_length"], ast.Constant) and float(kw["max_norm_length"].value) == 2.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
