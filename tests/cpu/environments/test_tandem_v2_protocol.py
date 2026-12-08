# Copyright 2026 Halo Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Tandem v2 & v3 Frontier <-> KernelForge Co-Optimization protocol."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from halo.environments.tasks.kernelforge.search_space import validate_kernel_ast
from halo.environments.tasks.kernelforge.triton_lowering import lint_and_repair_triton3
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    _HALOBENCH_SURGICAL_SYSTEM_PROMPT,
    EvaluationResult,
    GenerationResult,
    LocalInklingCandidateGenerator,
    MatchedBudgetSpec,
    SurgicalEditDecodeGuard,
    _normalize_compile_decode_mode,
    build_halobench_prompts,
    build_surgical_edit_decode_guard,
    parse_args,
    run_halobench_3arm,
)
from scripts.environments.evaluation.halobench_targets import build_halo_unfused_targets


def test_lint_and_repair_triton3_inlines_numeric_globals_and_round_sign_tanh_relu() -> None:
    bad_code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

_FMIN = -3.4028235e38
_TINY = 1.175e-38
_NEG_INF = float("-inf")
_MASKED_LOGIT_FLOOR = torch.finfo(torch.float32).min
_INV_LN2 = 1.0 / math.log(2.0)
_SHADOWED = 99.0

@triton.jit
def kernel_fn(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    _SHADOWED = 2.0
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=_NEG_INF)
    x = tl.maximum(x, _FMIN)
    x = tl.maximum(x, _MASKED_LOGIT_FLOOR) * _INV_LN2
    r = tl.math.round(x)
    s = tl.sign(r)
    t = tl.tanh(s)
    u = tl.relu(t + _TINY) + _SHADOWED
    tl.store(out_ptr + offs, u, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        # Host still references _FMIN as normal Python float!
        _ = float(_FMIN)
        out = torch.empty_like(x)
        kernel_fn[(1,)](x, out, x.numel(), BLOCK=128)
        return out
"""
    pre = validate_kernel_ast(bad_code, target_arch="SM100")
    assert not pre.passed
    assert any("Non-constexpr module global '_FMIN'" in v for v in pre.violations)

    repaired, tags = lint_and_repair_triton3(bad_code, target_arch="SM100")
    assert "inline_numeric_module_global:_FMIN" in tags
    assert "inline_numeric_module_global:_TINY" in tags
    assert "inline_numeric_module_global:_NEG_INF" in tags
    assert "inline_numeric_module_global:_MASKED_LOGIT_FLOOR" in tags
    assert "inline_numeric_module_global:_INV_LN2" in tags
    assert "inline_numeric_module_global:_SHADOWED" not in tags
    assert "rewrite_tl_round_to_libdevice_rint" in tags
    assert "rewrite_tl_sign_to_where" in tags
    assert "rewrite_tl_tanh_to_sigmoid" in tags
    assert "rewrite_tl_relu_to_maximum" in tags
    # Host reference to _FMIN preserved untouched while JIT body inlined it.
    assert "_FMIN = -3.4028235e+38" in repaired or "_FMIN = -3.4028235e38" in repaired
    assert "tl.extra.cuda.libdevice.rint" in repaired

    post = validate_kernel_ast(repaired, target_arch="SM100")
    assert post.passed, f"Expected AST pass after repair, got violations={post.violations}"


_BROKEN_R0_SEED = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

_FMIN = -3.4028235e38

@triton.jit
def seed_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)
    y = tl.maximum(x, _FMIN)
    tl.store(out_ptr + offs, y, mask=offs < N)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        seed_kernel[(1,)](x, out, x.numel(), BLOCK=128)
        return out
""" + ("\n# " + "padding " * 80)


def test_tandem_v2_pregate_surgical_patch_and_architect_plan_escalation(tmp_path: Any) -> None:
    all_targets = build_halo_unfused_targets()
    first_tid = next(iter(all_targets))
    targets = {first_tid: all_targets[first_tid]}
    budget = MatchedBudgetSpec(
        max_wall_clock_s=600.0,
        max_total_usd=5.0,
        frontier_in_uncached_per_mtok_usd=5.0,
        frontier_in_cached_per_mtok_usd=0.5,
        frontier_out_per_mtok_usd=25.0,
        gpu_hourly_usd=2.0,
        target_arch="SM100",
    )

    class _FrontierMock:
        model = "mock-fable"

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            seed: int,
            role: str,
            target: Any,
        ) -> GenerationResult:
            self.calls.append({"role": role, "user_prompt": user_prompt, "system_prompt": system_prompt})
            if "FRONTIER ARCHITECT STALL DIAGNOSIS" in user_prompt:
                return GenerationResult(
                    text="- Switch BLOCK to 256 and fuse vectorized epilogue.\n- Avoid redundant loads.",
                    code=None,
                    in_cached=100,
                    in_uncached=400,
                    out_tokens=60,
                    local_tokens=0,
                    latency_s=3.5,
                )
            return GenerationResult(
                text=f"```python\n{_BROKEN_R0_SEED}\n```",
                code=_BROKEN_R0_SEED,
                in_cached=200,
                in_uncached=800,
                out_tokens=300,
                local_tokens=0,
                latency_s=8.0,
            )

    class _LocalMock:
        model_id = "mock-kf-ft"
        adapter_path = "mock_adapter"

        def __init__(self) -> None:
            self.round_calls = 0
            self.saw_surgical_prompt = False
            self.saw_architect_plan = False

        def generate_batch(
            self,
            *,
            system_prompt: str,
            user_prompts: list[str],
            seeds: list[int],
            arm: str,
            target: Any,
        ) -> list[GenerationResult]:
            self.round_calls += 1
            if any("SURGICAL FUNCTION-EDIT MODE" in p for p in user_prompts):
                self.saw_surgical_prompt = True
                assert "ONE complete, self-contained" not in system_prompt
                assert all(
                    "ONE complete, self-contained" not in p for p in user_prompts if "SURGICAL FUNCTION-EDIT MODE" in p
                )
            has_plan = any("Senior Frontier Architect Guidance" in p for p in user_prompts)
            if has_plan:
                self.saw_architect_plan = True
            out: list[GenerationResult] = []
            for idx in range(len(user_prompts)):
                if has_plan and idx == 0:
                    # Emit a surgical <<<EDIT_FUNC>>> patch after receiving the Architect Plan!
                    patch_txt = (
                        "Applying architect guidance via surgical patch:\n"
                        "<<<EDIT_FUNC: seed_kernel>>>\n"
                        "def seed_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):\n"
                        "    # ARCHITECT_FAST_PATCH\n"
                        "    offs = tl.arange(0, BLOCK)\n"
                        "    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)\n"
                        "    tl.store(out_ptr + offs, x * 2.0, mask=offs < N)\n"
                        "<<<END_EDIT>>>\n"
                    )
                    out.append(
                        GenerationResult(
                            text=patch_txt,
                            code=None,
                            local_tokens=180,
                            latency_s=1.2,
                        )
                    )
                else:
                    # Stalled candidate (same speedup as R0).
                    out.append(
                        GenerationResult(
                            text=f"```python\n{_BROKEN_R0_SEED}\n```",
                            code=_BROKEN_R0_SEED,
                            local_tokens=220,
                            latency_s=1.2,
                        )
                    )
            return out

    class _EvaluatorMock:
        def evaluate(
            self,
            *,
            target: Any,
            candidate_code: str,
            seed_code: str | None,
            seed: int,
            budget: MatchedBudgetSpec,
            prompt_text: str = "",
            completion_text: str = "",
        ) -> EvaluationResult:
            # Verify AST actually passes (would FAIL if pregate_triton_repair didn't inline _FMIN!).
            ast_res = validate_kernel_ast(candidate_code, target_arch=budget.target_arch)
            if not ast_res.passed:
                return EvaluationResult(
                    passed_parity=False,
                    speedup=0.0,
                    verify_s=0.5,
                    diagnostic_xml=f"<diagnostics>{ast_res.violations}</diagnostics>",
                    failure_boundary="ast_gate_failed",
                )
            if "ARCHITECT_FAST_PATCH" in candidate_code:
                return EvaluationResult(
                    passed_parity=True,
                    speedup=1.65,
                    verify_s=0.5,
                    diagnostic_xml='<diagnostics status="pass" speedup="1.65" />',
                    cand_ms=0.6,
                    compile_ms=0.99,
                    eager_ms=1.5,
                    halo_default_ms=1.5,
                    halo_best_ms=0.99,
                    speedup_vs_eager=2.5,
                    speedup_vs_halo_default=2.5,
                    speedup_vs_halo_best=1.65,
                )
            return EvaluationResult(
                passed_parity=True,
                speedup=1.05,
                verify_s=0.5,
                diagnostic_xml='<diagnostics status="pass" speedup="1.05" />',
                cand_ms=0.95,
                compile_ms=1.0,
                eager_ms=1.5,
                halo_default_ms=1.5,
                halo_best_ms=1.0,
                speedup_vs_eager=1.58,
                speedup_vs_halo_default=1.58,
                speedup_vs_halo_best=1.05,
            )

    f_mock = _FrontierMock()
    l_mock = _LocalMock()
    trace_path = tmp_path / "trace.jsonl"
    ledger = run_halobench_3arm(
        targets=targets,
        budget=budget,
        seeds=(42,),
        arms=("arm_a_frontier_alone", "arm_b_frontier_plus_kernelforge_ft"),
        frontier_generator=f_mock,
        local_ft_generator=l_mock,
        evaluator=_EvaluatorMock(),
        max_rounds=4,
        trace_jsonl_path=trace_path,
        resume=False,
        local_candidates_per_round=2,
        share_round0_seed=True,
        pregate_triton_repair=True,
        surgical_patch_threshold_chars=200,
        frontier_escalate_after_stalls=2,
        frontier_escalate_max_calls=1,
        frontier_escalate_mode="architect_plan",
    )

    t_meta = ledger["runner_metadata"]["tandem_v2"]
    assert t_meta["pregate_triton_repair"] is True
    assert t_meta["counters"]["pregate_repairs"] >= 1
    assert t_meta["counters"]["frontier_escalations"] == 1
    assert t_meta["counters"]["architect_plans_applied"] == 1
    assert t_meta["counters"]["surgical_patches_applied"] == 1
    assert l_mock.saw_surgical_prompt
    assert l_mock.saw_architect_plan

    # Arm B should have escalated at Round 3 (after R1 & R2 stalled), applied the surgical patch, and reached 1.65x!
    arm_b_summary = ledger["targets"][first_tid]["arms"]["arm_b_frontier_plus_kernelforge_ft"]
    assert arm_b_summary["outcome_quality"]["best_speedup"] > 1.6
    # Verify architect plan API tokens & latency were billed honestly into Arm B's trace events!
    import json  # noqa: PLC0415

    trace_events = [
        json.loads(line)["event"]
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("record_type") == "event"
    ]
    arm_b_events = [e for e in trace_events if e["arm"] == "arm_b_frontier_plus_kernelforge_ft"]
    r3_slot0 = next(e for e in arm_b_events if e["round_idx"] == 3 and e["candidate_id"].endswith("_c0"))
    assert r3_slot0["api_wait_s"] == 3.5
    assert r3_slot0["frontier_in_uncached"] == 400
    assert r3_slot0["frontier_out"] == 60


def test_tandem_v2_architect_r0_isolates_arm_a_and_shares_bc_and_full_code_escalation() -> None:
    all_targets = build_halo_unfused_targets()
    first_tid = next(iter(all_targets))
    targets = {first_tid: all_targets[first_tid]}
    budget = MatchedBudgetSpec(max_wall_clock_s=600.0, max_total_usd=5.0, target_arch="SM100")

    r0_prompts_seen: list[str] = []

    class _FrontierMock:
        model = "mock-fable"

        def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            seed: int,
            role: str,
            target: Any,
        ) -> GenerationResult:
            if role == "outer_seed":
                r0_prompts_seen.append(user_prompt)
            tag = "ESCALATED_FULL_CODE" if role == "inner_refine" else "BASE_R0"
            code = f"# {tag}\nclass ModelNew:\n    pass\n"
            return GenerationResult(
                text=f"```python\n{code}\n```",
                code=code,
                in_cached=100,
                in_uncached=500,
                out_tokens=200,
                latency_s=2.0,
            )

    class _StallLocalMock:
        model_id = "mock-local"

        def generate(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            seed: int,
            arm: str,
            target: Any,
        ) -> GenerationResult:
            code = "# LOCAL_STALL\nclass ModelNew:\n    pass\n"
            return GenerationResult(text=f"```python\n{code}\n```", code=code, local_tokens=100, latency_s=1.0)

    class _EvalMock:
        def evaluate(
            self,
            *,
            target: Any,
            candidate_code: str,
            seed_code: str | None,
            seed: int,
            budget: MatchedBudgetSpec,
            prompt_text: str = "",
            completion_text: str = "",
        ) -> EvaluationResult:
            spd = 1.5 if "ESCALATED_FULL_CODE" in candidate_code else 1.0
            return EvaluationResult(passed_parity=True, speedup=spd, verify_s=0.2)

    ledger = run_halobench_3arm(
        targets=targets,
        budget=budget,
        seeds=(42,),
        arms=(
            "arm_a_frontier_alone",
            "arm_b_frontier_plus_kernelforge_ft",
            "arm_c_frontier_plus_inkling_base",
        ),
        frontier_generator=_FrontierMock(),
        local_ft_generator=_StallLocalMock(),
        local_base_generator=_StallLocalMock(),
        evaluator=_EvalMock(),
        max_rounds=3,
        share_round0_seed=True,
        tandem_architect_r0=True,
        frontier_escalate_after_stalls=1,
        frontier_escalate_max_calls=1,
        frontier_escalate_mode="full_code",
    )

    # Exactly 2 outer_seed calls: Arm A (no tandem contract) + Arm B (with tandem contract, then shared with Arm C)!
    assert len(r0_prompts_seen) == 2
    assert "Tandem Handoff Architecture Contract" not in r0_prompts_seen[0]
    assert "Tandem Handoff Architecture Contract" in r0_prompts_seen[1]

    # Both Arm B and Arm C stalled at R1 -> full_code escalation at R2 -> both reached 1.5x!
    t_meta = ledger["runner_metadata"]["tandem_v2"]
    assert t_meta["counters"]["full_code_escalations"] == 2
    assert (
        ledger["targets"][first_tid]["arms"]["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"]["best_speedup"]
        == 1.5
    )
    assert (
        ledger["targets"][first_tid]["arms"]["arm_c_frontier_plus_inkling_base"]["outcome_quality"]["best_speedup"]
        == 1.5
    )


def test_apply_function_patch_interleaved_thinking_last_write_wins_and_partial_guard() -> None:
    from halo.environments.tasks.kernelforge.triton_lowering import apply_function_patch  # noqa: PLC0415

    parent = """
def helper(a):
    return a + 1

def kernel(x):
    return helper(x)
"""
    interleaved_patch = (
        "<|content_thinking|>Draft:\n"
        "<<<EDIT_FUNC: helper>>>\n"
        "def helper(a):\n"
        "    return a + 999\n"
        "<<<END_EDIT>>>\n"
        "<|end_message|><|content_text|>"
        "<<<EDIT_FUNC: helper>>>\n"
        "def helper(a):\n"
        "    return a + 2\n"
        "<<<END_EDIT>>>\n"
        "<|end_message|><|content_thinking|>Actually make it +3.<|end_message|><|content_text|>"
        "<<<EDIT_FUNC: helper>>>\n"
        "def helper(a):\n"
        "    return a + 3\n"
        "<<<END_EDIT>>>\n"
        "<|end_message|><|content_text|>"
        "<<<EDIT_FUNC: kernel>>>\n"
        "return helper(x) * 2\n"
        "<<<END_EDIT>>>\n"
        "<|end_message|>"
    )
    patched, targets = apply_function_patch(parent, interleaved_patch, strict=False)
    assert targets == ["helper"]
    assert "return a + 3" in patched
    assert "return a + 999" not in patched
    assert "def kernel(x):" in patched


def test_tandem_v22_micro_jitter_triggers_stall_escalation() -> None:
    all_targets = build_halo_unfused_targets()
    first_tid = next(iter(all_targets))
    targets = {first_tid: all_targets[first_tid]}
    budget = MatchedBudgetSpec(max_wall_clock_s=600.0, max_total_usd=5.0, target_arch="SM100")

    class _FrontierMock:
        model = "mock-fable"

        def generate(self, **kwargs: Any) -> GenerationResult:
            if "FRONTIER ARCHITECT STALL DIAGNOSIS" in kwargs["user_prompt"]:
                return GenerationResult(
                    text="- Fuse backward reduction too.",
                    code=None,
                    in_uncached=200,
                    out_tokens=30,
                    latency_s=1.0,
                )
            code = "# R0\nclass ModelNew:\n    pass\n"
            return GenerationResult(
                text=f"```python\n{code}\n```", code=code, in_uncached=200, out_tokens=50, latency_s=1.0
            )

    class _JitterLocalMock:
        model_id = "mock-local"

        def __init__(self) -> None:
            self.step = 0
            self.saw_plan = False

        def generate(self, **kwargs: Any) -> GenerationResult:
            self.step += 1
            if "Senior Frontier Architect Guidance" in kwargs["user_prompt"]:
                self.saw_plan = True
                code = "# BREAKTHROUGH\nclass ModelNew:\n    pass\n"
            else:
                code = f"# JITTER_{self.step}\nclass ModelNew:\n    pass\n"
            return GenerationResult(text=f"```python\n{code}\n```", code=code, local_tokens=100, latency_s=1.0)

    class _EvalMock:
        def evaluate(self, **kwargs: Any) -> EvaluationResult:
            c = kwargs["candidate_code"]
            if "BREAKTHROUGH" in c:
                spd = 1.45
            elif "JITTER_1" in c:
                spd = 0.805  # +0.6% micro-jitter (< 3% min_rel_gain -> counts as stall!)
            elif "JITTER_2" in c:
                spd = 0.810  # +0.6% micro-jitter (< 3% -> 2nd stall -> triggers escalation!)
            else:
                spd = 0.800
            return EvaluationResult(passed_parity=True, speedup=spd, verify_s=0.1)

    l_mock = _JitterLocalMock()
    ledger = run_halobench_3arm(
        targets=targets,
        budget=budget,
        seeds=(42,),
        arms=("arm_b_frontier_plus_kernelforge_ft",),
        frontier_generator=_FrontierMock(),
        local_ft_generator=l_mock,
        evaluator=_EvalMock(),
        max_rounds=4,
        frontier_escalate_after_stalls=2,
        frontier_escalate_max_calls=1,
        frontier_escalate_mode="architect_plan",
        frontier_escalate_min_rel_gain=0.03,
    )
    assert l_mock.saw_plan
    assert ledger["runner_metadata"]["tandem_v2"]["counters"]["architect_plans_applied"] == 1
    assert (
        ledger["targets"][first_tid]["arms"]["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"]["best_speedup"]
        == 1.45
    )


_VALID_MULTI_FUNC_SEED = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _mix_fwd_kernel(x_ptr, out_ptr, N, BLOCK_M: tl.constexpr):
    offs = tl.arange(0, 128)
    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)
    tl.store(out_ptr + offs, x, mask=offs < N)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _mix_fwd_kernel[(1,)](x, out, x.numel(), BLOCK_M=1)
        return out
""" + ("\n# " + "pad " * 80)


def test_tandem_v3_hybrid_escalation_sub1x_full_code_and_above1x_sig_crash_recovery() -> None:
    all_targets = build_halo_unfused_targets()
    first_tid = next(iter(all_targets))
    targets = {first_tid: all_targets[first_tid]}
    budget = MatchedBudgetSpec(max_wall_clock_s=600.0, max_total_usd=5.0, target_arch="SM90")

    # Case A: Stalled with best_speedup < 1.0 -> hybrid mode MUST escalate directly with full_code!
    frontier_roles_a: list[str] = []

    class _FrontierSub1x:
        model = "mock-fable"

        def generate(self, **kwargs: Any) -> GenerationResult:
            is_plan = "FRONTIER ARCHITECT STALL DIAGNOSIS" in kwargs["user_prompt"]
            frontier_roles_a.append("architect_plan" if is_plan else kwargs["role"])
            code = (
                "# HYBRID_FULL_CODE_RESCUE\n" + _VALID_MULTI_FUNC_SEED
                if kwargs["role"] == "inner_refine"
                else _VALID_MULTI_FUNC_SEED
            )
            return GenerationResult(
                text=f"```python\n{code}\n```", code=code, in_uncached=300, out_tokens=150, latency_s=2.0
            )

    class _LocalStallSub1x:
        model_id = "mock-local"

        def generate(self, **kwargs: Any) -> GenerationResult:
            return GenerationResult(
                text=f"```python\n{_VALID_MULTI_FUNC_SEED}\n```",
                code=_VALID_MULTI_FUNC_SEED,
                local_tokens=120,
                latency_s=1.0,
            )

    class _EvalSub1x:
        def evaluate(self, **kwargs: Any) -> EvaluationResult:
            spd = 1.38 if "HYBRID_FULL_CODE_RESCUE" in kwargs["candidate_code"] else 0.85
            return EvaluationResult(passed_parity=True, speedup=spd, verify_s=0.1)

    ledger_a = run_halobench_3arm(
        targets=targets,
        budget=budget,
        seeds=(42,),
        arms=("arm_b_frontier_plus_kernelforge_ft",),
        frontier_generator=_FrontierSub1x(),
        local_ft_generator=_LocalStallSub1x(),
        evaluator=_EvalSub1x(),
        max_rounds=3,
        frontier_escalate_after_stalls=1,
        frontier_escalate_max_calls=2,
        frontier_escalate_mode="hybrid",
    )
    assert frontier_roles_a == ["outer_seed", "inner_refine"]
    t3_a = ledger_a["runner_metadata"]["tandem_v3"]
    assert t3_a["frontier_escalate_mode"] == "hybrid"
    assert t3_a["counters"]["hybrid_full_code_escalations"] == 1
    assert t3_a["counters"]["hybrid_architect_plans"] == 0
    assert (
        ledger_a["targets"][first_tid]["arms"]["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"]["best_speedup"]
        == 1.38
    )

    # Case B: best_speedup >= 1.0 -> hybrid mode escalates with cheap architect_plan first; when the local
    # surgical patch crashes the <1ms AST signature pre-gate (0 GPU verify calls!), the next round escalates
    # immediately with full_code structural rewrite!
    frontier_events_b: list[str] = []
    gpu_eval_calls_b: list[str] = []

    class _FrontierAbove1x:
        model = "mock-fable"

        def generate(self, **kwargs: Any) -> GenerationResult:
            if "FRONTIER ARCHITECT STALL DIAGNOSIS" in kwargs["user_prompt"]:
                frontier_events_b.append("architect_plan")
                return GenerationResult(
                    text="- Rename BLOCK_M to ROWS=16 and amortize gate SFU across rows.",
                    code=None,
                    in_uncached=200,
                    out_tokens=40,
                    latency_s=1.5,
                )
            tag = "HYBRID_POST_CRASH_FULL_CODE" if kwargs["role"] == "inner_refine" else "R0_FAST"
            frontier_events_b.append(tag)
            code = f"# {tag}\n" + _VALID_MULTI_FUNC_SEED
            return GenerationResult(
                text=f"```python\n{code}\n```", code=code, in_uncached=300, out_tokens=150, latency_s=2.0
            )

    class _LocalSigCrashAfterPlan:
        model_id = "mock-local"

        def generate(self, **kwargs: Any) -> GenerationResult:
            if "Senior Frontier Architect Guidance" in kwargs["user_prompt"]:
                # Surgical patch renames BLOCK_M -> ROWS without updating ModelNew.forward!
                broken_patch = (
                    "<<<EDIT_FUNC: _mix_fwd_kernel>>>\n"
                    "def _mix_fwd_kernel(x_ptr, out_ptr, N, ROWS: tl.constexpr):\n"
                    "    offs = tl.arange(0, 128)\n"
                    "    x = tl.load(x_ptr + offs, mask=offs < N, other=0.0)\n"
                    "    tl.store(out_ptr + offs, x, mask=offs < N)\n"
                    "<<<END_EDIT>>>\n"
                    "<<<DONE_EDIT>>>\n"
                )
                return GenerationResult(text=broken_patch, code=None, local_tokens=140, latency_s=1.0)
            return GenerationResult(
                text=f"```python\n{_VALID_MULTI_FUNC_SEED}\n```",
                code=_VALID_MULTI_FUNC_SEED,
                local_tokens=120,
                latency_s=1.0,
            )

    class _EvalAbove1x:
        def evaluate(self, **kwargs: Any) -> EvaluationResult:
            c = kwargs["candidate_code"]
            gpu_eval_calls_b.append(c)
            if "HYBRID_POST_CRASH_FULL_CODE" in c:
                return EvaluationResult(passed_parity=True, speedup=1.42, verify_s=0.1)
            return EvaluationResult(passed_parity=True, speedup=1.08, verify_s=0.1)

    ledger_b = run_halobench_3arm(
        targets=targets,
        budget=budget,
        seeds=(42,),
        arms=("arm_b_frontier_plus_kernelforge_ft",),
        frontier_generator=_FrontierAbove1x(),
        local_ft_generator=_LocalSigCrashAfterPlan(),
        evaluator=_EvalAbove1x(),
        max_rounds=4,
        surgical_patch_threshold_chars=100,
        frontier_escalate_after_stalls=1,
        frontier_escalate_max_calls=2,
        frontier_escalate_mode="hybrid",
    )
    # R0=R0_FAST (1.08x) -> R1 stalls -> R2 architect_plan + AST sig crash (0 GPU eval!) -> R3 full_code (1.42x)!
    assert frontier_events_b == ["R0_FAST", "architect_plan", "HYBRID_POST_CRASH_FULL_CODE"]
    # Verify the AST-signature-broken surgical patch NEVER reached evaluator.evaluate()!
    assert all("ROWS: tl.constexpr" not in code for code in gpu_eval_calls_b)
    t3_b = ledger_b["runner_metadata"]["tandem_v3"]
    assert t3_b["counters"]["ast_signature_pregate_catches"] == 1
    assert t3_b["counters"]["hybrid_architect_plans"] == 1
    assert t3_b["counters"]["hybrid_full_code_escalations"] == 1
    assert (
        ledger_b["targets"][first_tid]["arms"]["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"]["best_speedup"]
        == 1.42
    )


def test_tandem_v3_cli_flags_surgical_cap_decode_guard_and_compile_mode() -> None:
    # 1. CLI defaults and hybrid / surgical-max-tokens / compile-decode-mode parsing.
    args_default = parse_args([])
    assert args_default.surgical_max_tokens == 1792
    assert args_default.frontier_escalate_mode == "architect_plan"
    assert args_default.compile_decode_mode is None

    args_v3 = parse_args(
        [
            "--frontier-escalate-mode",
            "hybrid",
            "--surgical-max-tokens",
            "1536",
            "--compile-decode-mode",
            "reduce-overhead",
        ]
    )
    assert args_v3.frontier_escalate_mode == "hybrid"
    assert args_v3.surgical_max_tokens == 1536
    assert args_v3.compile_decode_mode == "reduce-overhead"
    assert _normalize_compile_decode_mode("none") is None
    assert _normalize_compile_decode_mode("NONE") is None
    assert _normalize_compile_decode_mode("reduce-overhead") == "reduce-overhead"

    # 2. Surgical system prompt & user prompt advertise <<<DONE_EDIT>>> stop sentinel.
    assert "<<<DONE_EDIT>>>" in _HALOBENCH_SURGICAL_SYSTEM_PROMPT
    all_targets = build_halo_unfused_targets()
    first_target = next(iter(all_targets.values()))
    sys_p, usr_p = build_halobench_prompts(
        first_target,
        budget=MatchedBudgetSpec(target_arch="SM90"),
        round_idx=1,
        role="inner_refine",
        previous_code=_VALID_MULTI_FUNC_SEED,
        best_speedup=1.05,
        surgical_patch_targets=["_mix_fwd_kernel", "ModelNew.forward"],
    )
    assert "<<<DONE_EDIT>>>" in sys_p
    assert "<<<DONE_EDIT>>>" in usr_p

    # 3. SurgicalEditDecodeGuard bans 2nd <|content_thinking|> after <<<END_EDIT>>> and forces EOS on <<<DONE_EDIT>>>.
    class _Tok:
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            mapping = {
                "<|content_thinking|>": [13],
                "<<<END_EDIT>>>": [41, 42],
                "\n<<<END_EDIT>>>": [41, 42],
                " <<<END_EDIT>>>": [41, 42],
                "<<<DONE_EDIT>>>": [51, 52],
                "\n<<<DONE_EDIT>>>": [51, 52],
                " <<<DONE_EDIT>>>": [51, 52],
            }
            return list(mapping.get(text, [30]))

    guard = build_surgical_edit_decode_guard(_Tok(), prompt_len=4)
    assert isinstance(guard, SurgicalEditDecodeGuard)
    # Before <<<END_EDIT>>>: thinking token 13 is allowed.
    ids_before = torch.tensor([[1, 2, 3, 4, 30, 31]], dtype=torch.long)
    scores = torch.zeros((1, 64))
    out_before = guard(ids_before, scores.clone())
    assert float(out_before[0, 13]) == 0.0

    # After <<<END_EDIT>>> ([41, 42]): thinking token 13 is banned (-inf), normal tokens still allowed (multi-block safe!).
    ids_after_end = torch.tensor([[1, 2, 3, 4, 30, 41, 42]], dtype=torch.long)
    out_after_end = guard(ids_after_end, scores.clone())
    assert float(out_after_end[0, 13]) == float("-inf")
    assert float(out_after_end[0, 30]) == 0.0
    assert float(out_after_end[0, 2]) == 0.0

    # After <<<DONE_EDIT>>> ([51, 52]): forces EOS (token 2) immediately!
    ids_after_done = torch.tensor([[1, 2, 3, 4, 30, 41, 42, 51, 52]], dtype=torch.long)
    out_after_done = guard(ids_after_done, scores.clone())
    assert int(out_after_done[0].argmax().item()) == 2
    assert float(out_after_done[0, 30]) == float("-inf")

    # 4. LocalInklingCandidateGenerator applies surgical_max_tokens (1792) only on surgical batches,
    #    attaches SurgicalEditDecodeGuard to model.generate, and normalizes compile_decode_mode.
    recorded_caps: list[int] = []
    recorded_guards: list[int] = []
    captured_init: dict[str, Any] = {}

    class _StubModel:
        def generate(self, **kwargs: Any) -> torch.Tensor:
            procs = list(kwargs.get("logits_processor") or [])
            recorded_guards.append(sum(1 for p in procs if isinstance(p, SurgicalEditDecodeGuard)))
            return kwargs["input_ids"]

    class _StubLocalGen:
        def __init__(self, model: Any, tokenizer: Any, **kw: Any) -> None:
            captured_init.update(kw)
            self.model = model
            self.tokenizer = tokenizer
            self.max_tokens_override = kw.get("max_tokens_override", 3072)
            self.coder_code_cap = kw.get("coder_code_cap", 2816)
            self.force_python_code_fence = True
            self.compact_finished = True

        def __call__(self, prompts: list[str]) -> list[str]:
            recorded_caps.append(int(self.max_tokens_override))
            self.model.generate(input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
            return ["ok"] * len(prompts)

    cand_gen = LocalInklingCandidateGenerator(
        model_id="dummy",
        max_tokens=3072,
        surgical_max_tokens=1792,
        max_cache_len=12288,
        batch_size=2,
        compile_decode_mode="reduce-overhead",
        loader_fn=lambda *a, **kw: (_StubModel(), _Tok()),
        generator_cls=_StubLocalGen,
    )
    cand_gen.generate_batch(
        system_prompt=_HALOBENCH_SURGICAL_SYSTEM_PROMPT,
        user_prompts=[usr_p],
        seeds=[42],
        arm="arm_b_frontier_plus_kernelforge_ft",
        target=first_target,
    )
    cand_gen.generate_batch(
        system_prompt="Standard system prompt",
        user_prompts=["Synthesize full kernel"],
        seeds=[43],
        arm="arm_b_frontier_plus_kernelforge_ft",
        target=first_target,
    )
    assert captured_init["compile_decode_mode"] == "reduce-overhead"
    assert captured_init["compile_bucket_sizes"] == (2,)
    assert recorded_caps == [1792, 3072]
    assert recorded_guards == [1, 0]

    # Verify compile_decode_mode="none" disables compiled decode cleanly.
    cand_gen_none = LocalInklingCandidateGenerator(
        model_id="dummy",
        compile_decode_mode="none",
        loader_fn=lambda *a, **kw: (_StubModel(), _Tok()),
        generator_cls=_StubLocalGen,
    )
    assert cand_gen_none.compile_decode_mode is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
