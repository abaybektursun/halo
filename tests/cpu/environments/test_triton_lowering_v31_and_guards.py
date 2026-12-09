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

"""Comprehensive CPU unit & real-log regression tests for Tandem v3.1 and standalone_guards v2."""

from __future__ import annotations

import ast
import glob
import json
from pathlib import Path
from typing import Any

import pytest

from halo.env import data_path
from halo.environments.tasks.kernelforge.search_space import validate_kernel_ast
from halo.environments.tasks.kernelforge.standalone_guards import repair_standalone_triton3_and_shmem
from halo.environments.tasks.kernelforge.triton_lowering import (
    apply_function_patch,
    apply_search_replace_patch,
    has_unclosed_edit_func_block,
    validate_module_call_signatures,
)
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    _HALOBENCH_SURGICAL_SYSTEM_PROMPT,
    EvaluationResult,
    GenerationResult,
    LocalInklingCandidateGenerator,
    MatchedBudgetSpec,
    _eval_passed_tier0_ast,
    _extract_target_def_signatures,
    _list_surgical_patch_targets,
    build_halobench_prompts,
    compute_effective_surgical_max_tokens,
    parse_args,
    run_halobench_3arm,
)
from scripts.environments.evaluation.halobench_targets import build_halo_unfused_targets

# ---------------------------------------------------------------------------
# Part 1: Tandem v3.1 Tests
# ---------------------------------------------------------------------------

_REV_KL_PARENT = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rev_kl_kernel(
    p_ptr, q_ptr, out_ptr,
    stride_pm, stride_qm,
    M, N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    p = tl.load(p_ptr + row * stride_pm + offs, mask=mask, other=0.0)
    q = tl.load(q_ptr + row * stride_qm + offs, mask=mask, other=0.0)
    tl.store(out_ptr + row * N + offs, p - q, mask=mask)


class ModelNew(nn.Module):
    def forward(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(p)
        M, N = p.shape
        _rev_kl_kernel[(M,)](p, q, out, p.stride(0), q.stride(0), M, N, BLOCK_N=1024)
        return out
"""


def test_apply_function_patch_fail_closed_on_truncated_multiblock() -> None:
    """Truncated multi-block surgical output must refuse partial splicing (never splice Block 1 without Block 2)."""
    truncated_multiblock = (
        "<<<EDIT_FUNC: _rev_kl_kernel>>>\n"
        "@triton.jit\n"
        "def _rev_kl_kernel(p_ptr, q_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):\n"
        "    row = tl.program_id(0)\n"
        "    offs = tl.arange(0, BLOCK_N)\n"
        "    mask = offs < N\n"
        "    p = tl.load(p_ptr + row * N + offs, mask=mask, other=0.0)\n"
        "    q = tl.load(q_ptr + row * N + offs, mask=mask, other=0.0)\n"
        "    tl.store(out_ptr + row * N + offs, p - q, mask=mask)\n"
        "<<<END_EDIT>>>\n"
        "<<<EDIT_FUNC: ModelNew.forward>>>\n"
        "def forward(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:\n"
        "    out = torch.empty_like(p)\n"
        "    M, N = p.shape\n"
        "    _rev_kl_kernel[(M,)](p, q, out, M, N, BLOCK_N="
    )

    is_unclosed, target_name = has_unclosed_edit_func_block(truncated_multiblock, strict=False)
    assert is_unclosed is True
    assert target_name == "ModelNew.forward"

    # Default fail_on_unclosed_block=True with strict=False refuses partial splicing cleanly.
    patched, applied = apply_function_patch(_REV_KL_PARENT, truncated_multiblock, strict=False)
    assert applied == []
    assert patched == _REV_KL_PARENT

    # Strict mode raises a clear surgical_patch_truncated ValueError.
    with pytest.raises(ValueError, match="surgical_patch_truncated"):
        apply_function_patch(_REV_KL_PARENT, truncated_multiblock, strict=True, fail_on_unclosed_block=True)

    # Explicit opt-out preserves legacy behavior if ever needed.
    patched_legacy, applied_legacy = apply_function_patch(
        _REV_KL_PARENT, truncated_multiblock, strict=False, fail_on_unclosed_block=False
    )
    assert applied_legacy == ["_rev_kl_kernel"]
    assert "stride_pm" not in patched_legacy

    # Truncated draft inside <|content_thinking|> must NOT trigger failure when <|content_text|> is complete.
    with_thinking_draft = (
        "<|content_thinking|>Draft:\n<<<EDIT_FUNC: _rev_kl_kernel>>>\ndef _rev_kl_kernel(broken\n"
        "<|end_message|><|content_text|>"
        "<<<EDIT_FUNC: _rev_kl_kernel>>>\n"
        "def _rev_kl_kernel(\n"
        "    p_ptr, q_ptr, out_ptr,\n"
        "    stride_pm, stride_qm,\n"
        "    M, N,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "):\n"
        "    row = tl.program_id(0)\n"
        "    offs = tl.arange(0, BLOCK_N)\n"
        "    mask = offs < N\n"
        "    p = tl.load(p_ptr + row * stride_pm + offs, mask=mask, other=0.0)\n"
        "    q = tl.load(q_ptr + row * stride_qm + offs, mask=mask, other=0.0)\n"
        "    tl.store(out_ptr + row * N + offs, (p - q) * 2.0, mask=mask)\n"
        "<<<END_EDIT>>>\n<<<DONE_EDIT>>>"
    )
    is_unc_ok, _ = has_unclosed_edit_func_block(with_thinking_draft, strict=False)
    assert is_unc_ok is False
    patched_ok, applied_ok = apply_function_patch(_REV_KL_PARENT, with_thinking_draft, strict=False)
    assert applied_ok == ["_rev_kl_kernel"]
    assert "(p - q) * 2.0" in patched_ok


def test_apply_search_replace_patch_micro_hunks_and_safety() -> None:
    """Localized SEARCH/REPLACE micro-hunks apply cleanly and fail closed on truncation, ambiguity, or bad syntax."""
    patch_ok = (
        "<<<<<<< SEARCH\n"
        "    tl.store(out_ptr + row * N + offs, p - q, mask=mask)\n"
        "=======\n"
        "    tl.store(out_ptr + row * N + offs, p - q + 1.0, mask=mask)\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n"
        "        _rev_kl_kernel[(M,)](p, q, out, p.stride(0), q.stride(0), M, N, BLOCK_N=1024)\n"
        "=======\n"
        "        _rev_kl_kernel[(M,)](p, q, out, p.stride(0), q.stride(0), M, N, BLOCK_N=2048)\n"
        ">>>>>>> REPLACE\n"
    )
    patched, labels = apply_search_replace_patch(_REV_KL_PARENT, patch_ok)
    assert labels == ["_rev_kl_kernel", "ModelNew.forward"]
    assert "p - q + 1.0" in patched
    assert "BLOCK_N=2048" in patched
    ast.parse(patched)

    # Unclosed SEARCH block fails closed.
    patch_unclosed = "<<<<<<< SEARCH\n    mask = offs < N\n=======\n    mask = offs < N\n"
    p_unc, l_unc = apply_search_replace_patch(_REV_KL_PARENT, patch_unclosed)
    assert l_unc == []
    assert p_unc == _REV_KL_PARENT
    with pytest.raises(ValueError, match="surgical_patch_truncated"):
        apply_search_replace_patch(_REV_KL_PARENT, patch_unclosed, strict=True)

    # Syntax-breaking replacement fails closed.
    patch_bad_syntax = "<<<<<<< SEARCH\n    mask = offs < N\n=======\n    mask = ((offs < N\n>>>>>>> REPLACE\n"
    p_bad, l_bad = apply_search_replace_patch(_REV_KL_PARENT, patch_bad_syntax)
    assert l_bad == []
    assert p_bad == _REV_KL_PARENT

    # Ambiguous match fails closed.
    dup_parent = "def f(x):\n    y = x + 1\n    y = x + 1\n    return y\n"
    patch_ambig = "<<<<<<< SEARCH\n    y = x + 1\n=======\n    y = x + 2\n>>>>>>> REPLACE\n"
    p_amb, l_amb = apply_search_replace_patch(dup_parent, patch_ambig)
    assert l_amb == []
    assert p_amb == dup_parent


def test_dynamic_surgical_token_budget_and_cli_default() -> None:
    """CLI default is 2816 and dynamic cap scales up to ~3500-4096 for large backward kernels."""
    assert parse_args([]).surgical_max_tokens == 2816
    assert LocalInklingCandidateGenerator(model_id="dummy").surgical_max_tokens == 2816

    # Build a synthetic ~4,522-char backward kernel mimicking fla_chunk_bwd_dqkwg_torch.
    body_lines = [f"    acc_{i:02d} = tl.load(x_ptr + offs + {i} * 64, mask=mask, other=0.0)" for i in range(66)]
    big_bwd_code = (
        "import torch\nimport torch.nn as nn\nimport triton\nimport triton.language as tl\n\n"
        "@triton.jit\n"
        "def _chunk_bwd_dqkwg_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):\n"
        "    offs = tl.arange(0, BLOCK)\n"
        "    mask = offs < N\n" + "\n".join(body_lines) + "\n    tl.store(out_ptr + offs, acc_00, mask=mask)\n\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, x):\n"
        "        out = torch.empty_like(x)\n"
        "        _chunk_bwd_dqkwg_kernel[(1,)](x, out, x.numel(), BLOCK=128)\n"
        "        return out\n"
    )
    assert 4300 <= len(big_bwd_code) <= 5000

    targets = build_halo_unfused_targets()
    tgt = next(iter(targets.values()))
    _sys_p, usr_p = build_halobench_prompts(
        tgt,
        budget=MatchedBudgetSpec(target_arch="SM90"),
        round_idx=1,
        role="inner_refine",
        previous_code=big_bwd_code,
        best_speedup=3.28,
        surgical_patch_targets=_list_surgical_patch_targets(big_bwd_code),
    )
    eff_cap = compute_effective_surgical_max_tokens(4096, 2816, [usr_p])
    assert 3300 <= eff_cap <= 4096

    # Verify small kernels stay at base surgical_max_tokens and max_tokens acts as upper bound.
    small_cap = compute_effective_surgical_max_tokens(4096, 2816, ["No code block here"])
    assert small_cap == 2816
    clamped_cap = compute_effective_surgical_max_tokens(3072, 2816, [usr_p])
    assert clamped_cap == 3072


def test_frozen_signature_stub_ast_gate_and_host_overhead_hint() -> None:
    """Verify frozen signatures, Tier-0 AST surgical gating, and differentiable_fb host-overhead hint."""
    targets = build_halo_unfused_targets()
    muse_tgt = targets["muse_spark_residual_gate"]
    assert muse_tgt.diff_mode == "differentiable_fb"

    # 1. Verbatim frozen signatures + crisp 1-line rule + host-overhead alert (cand_ms=0.12 < 0.25, speedup=1.05 < 1.15).
    sigs = _extract_target_def_signatures(_REV_KL_PARENT, ["_rev_kl_kernel", "ModelNew.forward"])
    assert len(sigs) == 2
    assert "stride_pm, stride_qm," in sigs[0][1]
    assert "def forward(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:" in sigs[1][1]

    pass_eval_low_ms = EvaluationResult(passed_parity=True, speedup=1.05, cand_ms=0.120)
    sys_p, usr_p = build_halobench_prompts(
        muse_tgt,
        budget=MatchedBudgetSpec(target_arch="SM90"),
        round_idx=2,
        role="inner_refine",
        previous_code=_REV_KL_PARENT,
        best_speedup=1.05,
        previous_eval=pass_eval_low_ms,
        surgical_patch_targets=["_rev_kl_kernel"],
    )
    assert sys_p == _HALOBENCH_SURGICAL_SYSTEM_PROMPT
    assert "Exact verbatim signatures of editable target(s):" in usr_p
    assert "stride_pm, stride_qm," in usr_p
    assert "leave unused stride args in the signature" in usr_p
    assert "Inference overhead alert (`cand_ms < 0.25 ms`)" in usr_p
    assert "_TILE_CACHE" in usr_p
    assert "ModelNew.forward" in usr_p

    # Host-overhead alert must NOT fire when cand_ms >= 0.25 or speedup >= 1.15.
    _, usr_fast = build_halobench_prompts(
        muse_tgt,
        budget=MatchedBudgetSpec(target_arch="SM90"),
        round_idx=2,
        role="inner_refine",
        previous_code=_REV_KL_PARENT,
        best_speedup=1.40,
        previous_eval=EvaluationResult(passed_parity=True, speedup=1.40, cand_ms=0.120),
        surgical_patch_targets=["_rev_kl_kernel"],
    )
    assert "Inference overhead alert" not in usr_fast
    _, usr_slow_ms = build_halobench_prompts(
        muse_tgt,
        budget=MatchedBudgetSpec(target_arch="SM90"),
        round_idx=2,
        role="inner_refine",
        previous_code=_REV_KL_PARENT,
        best_speedup=1.05,
        previous_eval=EvaluationResult(passed_parity=True, speedup=1.05, cand_ms=0.85),
        surgical_patch_targets=["_rev_kl_kernel"],
    )
    assert "Inference overhead alert" not in usr_slow_ms

    # 2. Tier-0 AST failure MUST disable surgical mode and fall back cleanly to full-file synthesis.
    ast_fail_eval = EvaluationResult(
        passed_parity=False,
        speedup=0.0,
        failure_boundary="failed_tier=0 ast_gate: [\"Banned PyTorch tensor fallback method: '.sum()'\"]",
    )
    assert _eval_passed_tier0_ast(ast_fail_eval) is False
    sys_fb, usr_fb = build_halobench_prompts(
        muse_tgt,
        budget=MatchedBudgetSpec(target_arch="SM90"),
        round_idx=1,
        role="inner_refine",
        previous_code=_REV_KL_PARENT,
        best_speedup=0.0,
        previous_eval=ast_fail_eval,
        surgical_patch_targets=["_rev_kl_kernel", "ModelNew.forward"],
    )
    assert sys_fb != _HALOBENCH_SURGICAL_SYSTEM_PROMPT
    assert "SURGICAL FUNCTION-EDIT MODE" not in usr_fb


def test_runner_tier0_ast_gate_and_truncated_patch_end_to_end(tmp_path: Path) -> None:
    """End-to-end runner test: Tier-0 AST fail skips surgical mode, and truncated patch reports surgical_patch_truncated."""
    targets_reg = build_halo_unfused_targets()
    tid = "divergences_reverse_kl"
    targets = {tid: targets_reg[tid]}
    budget = MatchedBudgetSpec(max_wall_clock_s=600.0, max_total_usd=5.0, target_arch="SM90")

    seen_prompts: list[tuple[str, str]] = []

    class _FrontierMock:
        model = "mock-fable"

        def generate(self, **kwargs: Any) -> GenerationResult:
            return GenerationResult(
                text=f"```python\n{_REV_KL_PARENT}\n```",
                code=_REV_KL_PARENT,
                in_uncached=100,
                out_tokens=100,
                latency_s=0.1,
            )

    class _LocalMock:
        model_id = "mock-local"

        def generate(self, **kwargs: Any) -> GenerationResult:
            seen_prompts.append((kwargs["system_prompt"], kwargs["user_prompt"]))
            # Emit a truncated 2-block surgical response when in surgical mode.
            if "SURGICAL FUNCTION-EDIT MODE" in kwargs["user_prompt"]:
                trunc = (
                    "<<<EDIT_FUNC: _rev_kl_kernel>>>\n"
                    "def _rev_kl_kernel(p_ptr, q_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):\n"
                    "    pass\n"
                    "<<<END_EDIT>>>\n"
                    "<<<EDIT_FUNC: ModelNew.forward>>>\n"
                    "def forward(self, p, q):\n"
                )
                return GenerationResult(text=trunc, code=None, local_tokens=1792, latency_s=0.1)
            return GenerationResult(
                text=f"```python\n{_REV_KL_PARENT}\n```",
                code=_REV_KL_PARENT,
                local_tokens=200,
                latency_s=0.1,
            )

    # Case A: R0 fails Tier-0 AST -> R1 local must NOT enter surgical mode.
    class _AstFailEval:
        def __init__(self) -> None:
            self.calls = 0

        def evaluate(self, **kwargs: Any) -> EvaluationResult:
            self.calls += 1
            if self.calls == 1:
                return EvaluationResult(
                    passed_parity=False,
                    speedup=0.0,
                    verify_s=0.05,
                    failure_boundary='failed_tier=0 ast_gate: ["Banned PyTorch eager fallback"]',
                )
            return EvaluationResult(passed_parity=True, speedup=1.2, verify_s=0.05, cand_ms=0.5)

    run_halobench_3arm(
        targets=targets,
        budget=budget,
        seeds=(42,),
        arms=("arm_b_frontier_plus_kernelforge_ft",),
        frontier_generator=_FrontierMock(),
        local_ft_generator=_LocalMock(),
        evaluator=_AstFailEval(),
        max_rounds=2,
        trace_jsonl_path=tmp_path / "trace_ast.jsonl",
        resume=False,
        surgical_patch_threshold_chars=100,
    )
    assert len(seen_prompts) == 1
    assert "SURGICAL FUNCTION-EDIT MODE" not in seen_prompts[0][1]

    # Case B: R0 passes -> R1 enters surgical mode -> truncated 2-block yields surgical_patch_truncated!
    seen_prompts.clear()

    class _PassEval:
        def evaluate(self, **kwargs: Any) -> EvaluationResult:
            return EvaluationResult(passed_parity=True, speedup=1.1, verify_s=0.05, cand_ms=0.5)

    trace_trunc = tmp_path / "trace_trunc.jsonl"
    ledger = run_halobench_3arm(
        targets=targets,
        budget=budget,
        seeds=(42,),
        arms=("arm_b_frontier_plus_kernelforge_ft",),
        frontier_generator=_FrontierMock(),
        local_ft_generator=_LocalMock(),
        evaluator=_PassEval(),
        max_rounds=2,
        trace_jsonl_path=trace_trunc,
        resume=False,
        surgical_patch_threshold_chars=100,
    )
    assert len(seen_prompts) == 1
    assert "SURGICAL FUNCTION-EDIT MODE" in seen_prompts[0][1]
    assert ledger["runner_metadata"]["tandem_v2"]["counters"]["surgical_patch_truncations"] == 1
    events = [json.loads(ln)["event"] for ln in trace_trunc.read_text().splitlines() if '"record_type": "event"' in ln]
    assert any(ev["failure_boundary"] == "surgical_patch_truncated" for ev in events)


# ---------------------------------------------------------------------------
# Part 2: standalone_guards.py v2 AST Repair Tests (Real Extracted Failures)
# ---------------------------------------------------------------------------


def test_guard_v2_config_hoist_keys() -> None:
    """Rule 1: Hoist num_warps/num_stages/num_ctas/maxnreg out of triton.Config meta-dict (real dual_proj fail)."""
    code = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({'BM': 128, 'BN': 128, 'BK': 32, 'num_warps': 8, 'num_stages': 3}),
        triton.Config({'BM': 64, 'BN': 64, 'BK': 64, 'num_warps': 4, 'num_stages': 2}, num_warps=4),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def _dual_proj_kernel(x, out, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    offs = tl.arange(0, BM)
    tl.store(out + offs, tl.load(x + offs))

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _dual_proj_kernel[(1,)](x, out, 64, 64, 64)
        return out
"""
    assert not validate_kernel_ast(code, target_arch="SM90").passed
    repaired, tags = repair_standalone_triton3_and_shmem(code, target_arch="SM90")
    assert any(t.startswith("hoist_triton_config_kwargs") for t in tags)
    assert "'num_warps'" not in repaired
    assert "'num_stages'" not in repaired
    assert "num_warps=8" in repaired
    assert "num_stages=3" in repaired
    assert validate_kernel_ast(repaired, target_arch="SM90").passed


def test_guard_v2_pointer_param_shadowing() -> None:
    """Rule 2: Rename shadowed pointer param `out` -> `_out_ptr` while preserving tensor value (real dual_norm fail)."""
    code = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _dual_norm_kernel(x, res, w_post, out, H, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    base = row.to(tl.int64) * H
    x = tl.load(x + base + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res + base + offs, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(w_post + offs, mask=mask, other=0.0).to(tl.float32)
    h = x + res
    rms = tl.rsqrt(tl.sum(h * h, axis=0) / H + eps)
    out = h * rms * w_post
    tl.store(out + base + offs, out.to(out.dtype.element_ty), mask=mask)

class ModelNew(nn.Module):
    def forward(self, x, res, w_post):
        out = torch.empty_like(x)
        _dual_norm_kernel[(x.shape[0],)](x, res, w_post, out, x.shape[1], 1e-5, BLOCK=256)
        return out
"""
    repaired, tags = repair_standalone_triton3_and_shmem(code, target_arch="SM90")
    assert tags == ["ptr_param_shadow_rename(1)"]
    assert "def _dual_norm_kernel(x, res, w_post, _out_ptr, H, eps, BLOCK: tl.constexpr):" in repaired
    assert "tl.store(_out_ptr + base + offs, out.to(_out_ptr.dtype.element_ty), mask=mask)" in repaired
    # Non-shadowed input pointers `x`, `res`, `w_post` must NOT be needlessly renamed.
    assert "_x_ptr" not in repaired
    assert validate_kernel_ast(repaired, target_arch="SM90").passed
    sig_ok, sig_errs = validate_module_call_signatures(repaired)
    assert sig_ok, sig_errs


def test_guard_v2_arange_non_pow2_rope() -> None:
    """Rule 3: Rewrite `tl.arange(0, HALF)` -> `tl.arange(0, BLOCK_D // 2)` or `BLOCK_HALF` (real RoPE fail)."""
    code_block_d = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _fused_rope_qk_kernel(
    q_ptr, cos_ptr, q_out,
    S, H, D: tl.constexpr, HALF: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    s = (row // H) % S
    offs_h = tl.arange(0, HALF)
    hmask = offs_h < HALF
    cos = tl.load(cos_ptr + s * HALF + offs_h, mask=hmask, other=0.0)
    q1 = tl.load(q_ptr + row * D + offs_h, mask=hmask, other=0.0)
    tl.store(q_out + row * D + offs_h, q1 * cos, mask=hmask)

class ModelNew(nn.Module):
    def forward(self, q, cos):
        out = torch.empty_like(q)
        _fused_rope_qk_kernel[(q.shape[0],)](q, cos, out, 16, 4, 96, 48, BLOCK_D=128)
        return out
"""
    repaired, tags = repair_standalone_triton3_and_shmem(code_block_d, target_arch="SM90")
    assert tags == ["arange_non_pow2_to_block(1)"]
    assert "tl.arange(0, BLOCK_D // 2)" in repaired
    assert "tl.arange(0, HALF)" not in repaired
    assert validate_kernel_ast(repaired, target_arch="SM90").passed

    code_block_half = code_block_d.replace("BLOCK_D: tl.constexpr", "BLOCK_HALF: tl.constexpr").replace(
        "BLOCK_D=128", "BLOCK_HALF=64"
    )
    repaired_h, tags_h = repair_standalone_triton3_and_shmem(code_block_half, target_arch="SM90")
    assert tags_h == ["arange_non_pow2_to_block(1)"]
    assert "tl.arange(0, BLOCK_HALF)" in repaired_h


def test_guard_v2_2d_broadcast_row_expand() -> None:
    """Rule 4: Wrap 1D row operands in `[:, None]` against `[None, :]` col broadcasts (real shortconv fail)."""
    code = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _fused_kernel(
    x_ptr, z_ptr, dw_ptr, cw_ptr, cb_ptr, out_ptr,
    S, D, H, P, K, res_scale,
    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    h_idx = offs_d // P
    rows = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = rows < S
    base = rows.to(tl.int64) * D + offs_d[None, :]
    acc = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)
    for k in range(0, K):
        src = rows - (K - 1) + k
        m = mask_s & (src >= 0)
        src_c = tl.where(m, src, 0)
        x_ptr_off = src_c.to(tl.int64) * D + offs_d[None, :]
        xv = tl.load(x_ptr + x_ptr_off, mask=m[:, None] & mask_d[None, :], other=0.0)
        cw = tl.load(cw_ptr + k * D + offs_d, mask=mask_d, other=0.0)
        dw = tl.load(dw_ptr + (rows.to(tl.int64) * H + h_idx[None, :]) * K + k,
                    mask=mask_s[:, None] & mask_d[None, :], other=0.0)
        acc += xv * (cw[None, :] + dw)
    cb = tl.load(cb_ptr + offs_d, mask=mask_d, other=0.0)
    conv_out = acc + cb[None, :]
    tl.store(out_ptr + base, conv_out, mask=mask_s[:, None] & mask_d[None, :])

class ModelNew(nn.Module):
    def forward(self, x, z, dw, cw, cb):
        out = torch.empty_like(x)
        _fused_kernel[(1, 1)](x, z, dw, cw, cb, out, 16, 64, 4, 16, 4, 1.0, BLOCK_S=4, BLOCK_D=64)
        return out
"""
    repaired, tags = repair_standalone_triton3_and_shmem(code, target_arch="SM90")
    assert tags == ["broadcast_2d_row_expand(3)"]
    assert "(rows.to(tl.int64) * D)[:, None] + offs_d[None, :]" in repaired
    assert "(src_c.to(tl.int64) * D)[:, None] + offs_d[None, :]" in repaired
    assert "(rows.to(tl.int64) * H)[:, None] + h_idx[None, :]" in repaired
    # 2D accumulator + 1D col broadcast must NOT be wrapped!
    assert "conv_out = acc + cb[None, :]" in repaired
    assert validate_kernel_ast(repaired, target_arch="SM90").passed


def test_guard_v2_ssa_tensor_to_scalar_loop() -> None:
    """Rule 5: Demote 1D tensor init -> scalar when loop body reduces to scalar, and don't over-promote scalar init."""
    code_max = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _fused_ce_kernel(logits_ptr, targets_ptr, out_ptr, M, V, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    if row < M:
        base = row.to(tl.int64) * V
        tgt = tl.load(targets_ptr + row)
        tgt_logit = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for start in range(0, V, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(logits_ptr + base + offs, mask=mask, other=-float('inf'))
            tgt_logit = tl.where(offs == tgt, x, tgt_logit)
            tgt_logit = tl.max(tgt_logit, axis=0)
        tl.store(out_ptr + row, tgt_logit)

class ModelNew(nn.Module):
    def forward(self, logits, targets):
        out = torch.empty(logits.shape[0], device=logits.device)
        _fused_ce_kernel[(logits.shape[0],)](logits, targets, out, logits.shape[0], logits.shape[1], BLOCK_V=128)
        return out
"""
    repaired_max, tags_max = repair_standalone_triton3_and_shmem(code_max, target_arch="SM90")
    assert tags_max == ["ssa_loop_tensor_to_scalar(1)"]
    assert "tgt_logit = -float('inf')" in repaired_max
    assert validate_kernel_ast(repaired_max, target_arch="SM90").passed

    # Sum reduction demotes to 0.0.
    code_sum = code_max.replace("tl.max(tgt_logit, axis=0)", "tl.sum(tgt_logit, axis=0)")
    repaired_sum, tags_sum = repair_standalone_triton3_and_shmem(code_sum, target_arch="SM90")
    assert tags_sum == ["ssa_loop_tensor_to_scalar(1)"]
    assert "tgt_logit = 0.0" in repaired_sum

    # Already-scalar init reduced back to scalar inside the loop must NOT be falsely promoted to tensor!
    code_already_scalar = code_max.replace("tl.zeros((BLOCK_V,), dtype=tl.float32)", "-float('inf')")
    repaired_noop, tags_noop = repair_standalone_triton3_and_shmem(code_already_scalar, target_arch="SM90")
    assert tags_noop == []
    assert repaired_noop == code_already_scalar


def test_guard_v2_unused_ptr_param_auto_prune() -> None:
    """Rule 6: Drop unused `w_ptr` param when every launch passes len(pos)-1 args (real dynamic_shortconv fail)."""
    code = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _fused_kernel(
    x_ptr, z_ptr, w_ptr, dyn_ptr, conv_w_ptr, conv_b_ptr, out_ptr,
    S, D, H, P, K,
    res_scale,
    BLOCK_D: tl.constexpr,
):
    pid_row = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    x = tl.load(x_ptr + pid_row * D + offs_d, mask=mask_d, other=0.0)
    z = tl.load(z_ptr + pid_row * D + offs_d, mask=mask_d, other=0.0)
    dyn = tl.load(dyn_ptr + pid_row * H + offs_d // P, mask=mask_d, other=0.0)
    cw = tl.load(conv_w_ptr + offs_d, mask=mask_d, other=0.0)
    cb = tl.load(conv_b_ptr + offs_d, mask=mask_d, other=0.0)
    tl.store(out_ptr + pid_row * D + offs_d, x * z + dyn + cw + cb + res_scale, mask=mask_d)

class ModelNew(nn.Module):
    def forward(self, x, z, dyn_w, conv_w, conv_b):
        B, S, D = x.shape
        out = torch.empty_like(x)
        _fused_kernel[(B * S,)](
            x, z, dyn_w, conv_w, conv_b, out,
            S, D, 4, D // 4, 4, 1.15,
            BLOCK_D=128,
        )
        return out
"""
    sig_ok_before, _ = validate_module_call_signatures(code)
    assert sig_ok_before is False

    repaired, tags = repair_standalone_triton3_and_shmem(code, target_arch="SM90")
    assert tags == ["prune_unused_ptr_param(_fused_kernel:w_ptr)"]
    repaired_tree = ast.parse(repaired)
    kern_fn = next(n for n in repaired_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_fused_kernel")
    assert "w_ptr" not in [a.arg for a in kern_fn.args.args]
    assert "conv_w_ptr" in [a.arg for a in kern_fn.args.args]
    sig_ok_after, sig_errs = validate_module_call_signatures(repaired)
    assert sig_ok_after, sig_errs
    assert validate_kernel_ast(repaired, target_arch="SM90").passed

    # Must NOT drop unused ptr when launch call arg count already matches!
    code_matching_arity = code.replace(
        "x, z, dyn_w, conv_w, conv_b, out,",
        "x, z, dyn_w, dyn_w, conv_w, conv_b, out,",
    )
    rep_keep, tags_keep = repair_standalone_triton3_and_shmem(code_matching_arity, target_arch="SM90")
    assert tags_keep == []
    assert rep_keep == code_matching_arity


def test_guard_v2_pass2_oob_sum_exp_mask() -> None:
    """Rule 7: Guard unmasked Pass-2 `tl.sum(tl.exp(...))` without touching already-masked Pass-1 (real softcap_kl fail)."""
    code = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _softcap_kl_kernel(
    p_ptr, q_ptr, rkl_ptr, ent_ptr,
    M, N, softcap, inv_temp,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row < M:
        base = row.to(tl.int64) * N
        m_p = -float('inf')
        m_q = -float('inf')
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            p = tl.load(p_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.load(q_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            p_cap = softcap * (2.0 * tl.sigmoid(2.0 * p / softcap) - 1.0) * inv_temp
            q_cap = softcap * (2.0 * tl.sigmoid(2.0 * q / softcap) - 1.0) * inv_temp
            p_cap = tl.where(mask, p_cap, -float('inf'))
            q_cap = tl.where(mask, q_cap, -float('inf'))
            m_p = tl.maximum(m_p, tl.max(p_cap, axis=0))
            m_q = tl.maximum(m_q, tl.max(q_cap, axis=0))
        s_p = 0.0
        s_q = 0.0
        for start in range(0, N, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N
            p = tl.load(p_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.load(q_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            p_cap = softcap * (2.0 * tl.sigmoid(2.0 * p / softcap) - 1.0) * inv_temp
            q_cap = softcap * (2.0 * tl.sigmoid(2.0 * q / softcap) - 1.0) * inv_temp
            s_p += tl.sum(tl.exp(p_cap - m_p), axis=0)
            s_q += tl.sum(tl.exp(q_cap - m_q), axis=0)
        tl.store(rkl_ptr + row, m_p + tl.log(s_p))
        tl.store(ent_ptr + row, m_q + tl.log(s_q))

class ModelNew(nn.Module):
    def forward(self, p, q):
        rkl = torch.empty(p.shape[0], device=p.device)
        ent = torch.empty(p.shape[0], device=p.device)
        _softcap_kl_kernel[(p.shape[0],)](p, q, rkl, ent, p.shape[0], p.shape[1], 30.0, 1.0, BLOCK=128)
        return rkl, ent
"""
    repaired, tags = repair_standalone_triton3_and_shmem(code, target_arch="SM90")
    assert tags == ["loop_oob_sum_exp_mask(2)"]
    assert "tl.sum(tl.where(mask, tl.exp(p_cap - m_p), 0.0), axis=0)" in repaired
    assert "tl.sum(tl.where(mask, tl.exp(q_cap - m_q), 0.0), axis=0)" in repaired
    assert validate_kernel_ast(repaired, target_arch="SM90").passed

    # Single-pass online softmax where p_cap/q_cap ARE masked with -inf in the same loop must NOT be touched!
    code_masked_single_pass = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _online_kernel(p_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    m = -float('inf')
    s = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        p = tl.load(p_ptr + row * N + offs, mask=mask, other=0.0)
        pc = tl.where(mask, p, -float('inf'))
        m_new = tl.maximum(m, tl.max(pc, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(pc - m_new), axis=0)
        m = m_new
    tl.store(out_ptr + row, m + tl.log(s))

class ModelNew(nn.Module):
    def forward(self, p):
        out = torch.empty(p.shape[0], device=p.device)
        _online_kernel[(p.shape[0],)](p, out, p.shape[0], p.shape[1], BLOCK=128)
        return out
"""
    rep_ok, tags_ok = repair_standalone_triton3_and_shmem(code_masked_single_pass, target_arch="SM90")
    assert tags_ok == []
    assert rep_ok == code_masked_single_pass


def test_guard_v21_strip_triton_config_prune_configs_by_surgical_and_preserves_autotune() -> None:
    """v2.1: Strip invalid `prune_configs_by=...` from `triton.Config(...)` while preserving `@triton.autotune` & formatting."""
    code = """\
# Preserve header comment and formatting
import torch
import torch.nn as nn
import triton
import triton.language as tl


def _prune(configs, named_args, **kwargs):
    return configs


@triton.autotune(
    configs=[
        # Single-line last kwarg
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4, prune_configs_by={'early_config_prune': _prune}),
        # Single-line middle kwarg
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, prune_configs_by={'early_config_prune': _prune}, num_warps=8),
        # Single-line trailing comma
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128}, num_warps=4, prune_configs_by=_prune,),
        # Multi-line dict kwarg with comment on previous line
        triton.Config(
            {'BLOCK_M': 32, 'BLOCK_N': 64},
            num_warps=2,  # keep inline comment
            prune_configs_by={
                'early_config_prune': _prune,
                'perf_model': None,
            },
        ),
    ],
    key=['M', 'N'],
    prune_configs_by={'early_config_prune': _prune},
)
@triton.jit
def _k(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_M)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=offs < M, other=0.0), mask=offs < M)


class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, out, x.shape[0], x.shape[1])
        return out
"""
    repaired, tags = repair_standalone_triton3_and_shmem(code, target_arch="SM120")
    assert tags == ["strip_triton_config_prune_configs_by(4)"]
    # Formatting and comments must be preserved verbatim.
    assert "# Preserve header comment and formatting" in repaired
    assert "# Single-line last kwarg" in repaired
    assert "num_warps=2,  # keep inline comment" in repaired
    assert "triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4)," in repaired
    assert "triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, num_warps=8)," in repaired
    assert "triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128}, num_warps=4,)," in repaired
    # Valid `@triton.autotune(..., prune_configs_by=...)` MUST remain intact!
    assert "    prune_configs_by={'early_config_prune': _prune},\n)" in repaired
    assert repaired.count("prune_configs_by") == 1
    assert validate_kernel_ast(repaired, target_arch="SM90").passed


def test_guard_v21_prune_configs_by_aliases_combined_repairs_and_zero_false_positives() -> None:
    """v2.1: Handle `from triton import Config as TConfig`, combined `tl.Config` + SM120 repairs, and never touch valid code."""
    # 1. Valid `@triton.autotune(..., prune_configs_by=...)` with clean `triton.Config` -> byte-for-byte no-op.
    clean_autotune = """\
import torch
import torch.nn as nn
import triton
import triton.language as tl

def _prune(configs, named_args, **kwargs):
    return configs

@triton.autotune(
    configs=[triton.Config({'BLOCK': 128}, num_warps=4)],
    key=['N'],
    prune_configs_by={'early_config_prune': _prune},
)
@triton.jit
def _k(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=offs < N, other=0.0), mask=offs < N)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, out, x.numel())
        return out
"""
    rep_clean, tags_clean = repair_standalone_triton3_and_shmem(clean_autotune, target_arch="SM120")
    assert tags_clean == []
    assert rep_clean == clean_autotune

    # 2. Local non-Triton `class Config` accepting `prune_configs_by` must NEVER be rewritten.
    local_cfg_code = """\
class Config:
    def __init__(self, prune_configs_by=None):
        self.prune_configs_by = prune_configs_by

cfg = Config(prune_configs_by={'early_config_prune': None})
"""
    rep_local, tags_local = repair_standalone_triton3_and_shmem(local_cfg_code, target_arch="SM120")
    assert tags_local == []
    assert rep_local == local_cfg_code

    # 3. Aliased `from triton import Config as TConfig` strips invalid kwarg while preserving formatting.
    aliased_code = """\
from triton import Config as TConfig
import triton

# keep comment
CFGS = [TConfig({'BLOCK': 64}, prune_configs_by=None, num_warps=4)]
"""
    rep_alias, tags_alias = repair_standalone_triton3_and_shmem(aliased_code, target_arch="SM120")
    assert tags_alias == ["strip_triton_config_prune_configs_by(1)"]
    assert "# keep comment" in rep_alias
    assert "CFGS = [TConfig({'BLOCK': 64}, num_warps=4)]" in rep_alias

    # 4. Combined with `tl.Config` -> `triton.Config` + SM120 clamp (AST fallback path).
    combined_code = """\
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        tl.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64}, num_warps=8, num_stages=3, prune_configs_by=None),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def _k(a, b1, b2, c, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    g = tl.dot(a, b1, input_precision='ieee')
    u = tl.dot(a, b2, input_precision='ieee')
    tl.store(c, g + u)
"""
    rep_comb, tags_comb = repair_standalone_triton3_and_shmem(combined_code, target_arch="SM120")
    assert "tl_config_to_triton_config(1)" in tags_comb
    assert "strip_triton_config_prune_configs_by(1)" in tags_comb
    assert any("sm120_shmem_autotune_clamp" in t for t in tags_comb)
    assert "prune_configs_by" not in rep_comb
    assert "triton.Config" in rep_comb
    assert "num_stages=3" not in rep_comb


# ---------------------------------------------------------------------------
# Part 3: Real-Log Zero-False-Positive & Cycle 12 Regression Suite
# ---------------------------------------------------------------------------


def test_standalone_guards_v2_zero_false_positives_on_real_ring2_passing_kernels() -> None:
    """Run standalone_guards v2 on >=100 actual PASSING Cycle 11 Ring-2 kernels and assert 0 regressions."""
    stage2_dir = Path(data_path("kernelforge", "cycle11_h100_v80", "stage2_eval"))
    if not stage2_dir.is_dir():
        pytest.skip("Cycle 11 Ring-2 stage2_eval logs not present in this environment")

    files = sorted(glob.glob(str(stage2_dir / "*_all_generations.jsonl")))
    passing_kernels: list[tuple[str, str]] = []
    for fp in files:
        with open(fp) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                metrics = rec.get("metrics") or {}
                vr = rec.get("verifier_receipt") or {}
                if not (metrics.get("correctness_passed") or vr.get("passed")):
                    continue
                code = rec.get("extracted_code") or ""
                if code.strip():
                    passing_kernels.append((str(rec.get("problem_id") or ""), code))

    assert len(passing_kernels) >= 100

    spurious_rules = (
        "hoist_triton_config_kwargs",
        "strip_triton_config_prune_configs_by",
        "ptr_param_shadow_rename",
        "arange_non_pow2_to_block",
        "broadcast_2d_row_expand",
        "ssa_loop_scalar_to_tensor",
        "ssa_loop_tensor_to_scalar",
        "prune_unused_ptr_param",
    )
    for pid, code in passing_kernels:
        repaired, tags = repair_standalone_triton3_and_shmem(code, target_arch="SM90")
        ast.parse(repaired)
        ast_res = validate_kernel_ast(repaired, target_arch="SM90")
        assert ast_res.passed, (
            f"Passing kernel {pid} failed validate_kernel_ast after repair {tags}: {ast_res.violations}"
        )
        for tag in tags:
            assert not tag.startswith(spurious_rules), f"Spurious rewrite {tag} on passing kernel {pid}"
            if tag.startswith("loop_oob_sum_exp_mask"):
                # Only permissible on real latent Pass-2 OOB unmasked `tl.sum(tl.exp(...))` in softcap_kl.
                assert "softcap_kl" in pid and "tl.where(mask, tl.exp(" in repaired


def test_tandem_v31_against_real_cycle12_annotated_traces() -> None:
    """Validate Tandem v3.1 fixes directly on real Cycle 12 tandem_v3_v80soup_primary_6op_annotated.jsonl records."""
    trace_file = Path(
        data_path(
            "kernelforge",
            "cycle12_h200_v80soup_tandem_and_s44",
            "task1_tandem",
            "tandem_v3_v80soup_primary_6op_annotated.jsonl",
        )
    )
    if not trace_file.is_file():
        pytest.skip("Cycle 12 Tandem v3 annotated trace not present in this environment")

    rows = [json.loads(ln) for ln in trace_file.read_text().splitlines() if ln.strip()]
    targets_reg = build_halo_unfused_targets()

    # 1. All 5 divergences_reverse_kl truncated multi-block patches caught fail-closed.
    rev_kl_trunc = [
        r
        for r in rows
        if r["target_id"] == "divergences_reverse_kl" and r["failure_boundary"] == "ast_signature_mismatch"
    ]
    assert len(rev_kl_trunc) >= 5
    for r in rev_kl_trunc:
        is_unc, _ = has_unclosed_edit_func_block(r["raw_completion"], strict=False)
        assert is_unc is True
        patched, applied = apply_function_patch(r["parent_seed_code"], r["raw_completion"], strict=False)
        assert applied == []
        assert patched == r["parent_seed_code"]

    # 2. fla_chunk_bwd_dqkwg_torch dynamic surgical cap scales to ~3,400-4,096.
    fla_r1 = next(
        r
        for r in rows
        if r["target_id"] == "fla_chunk_bwd_dqkwg_torch" and r["round_idx"] == 1 and "arm_b" in r["arm"]
    )
    pcode_fla = fla_r1["parent_seed_code"]
    _, usr_fla = build_halobench_prompts(
        targets_reg["fla_chunk_bwd_dqkwg_torch"],
        budget=MatchedBudgetSpec(target_arch="SM90"),
        round_idx=1,
        role="inner_refine",
        previous_code=pcode_fla,
        best_speedup=3.29,
        surgical_patch_targets=_list_surgical_patch_targets(pcode_fla),
    )
    dyn_cap = compute_effective_surgical_max_tokens(4096, 2816, [usr_fla])
    assert 3400 <= dyn_cap <= 4096

    # 3. inkling2_topk_router R0 Tier-0 AST fail gates surgical mode off.
    topk_r0 = next(
        r for r in rows if r["target_id"] == "inkling2_topk_router" and r["round_idx"] == 0 and "arm_b" in r["arm"]
    )
    assert _eval_passed_tier0_ast(EvaluationResult(False, 0.0, failure_boundary=topk_r0["failure_boundary"])) is False

    # 4. muse_spark_residual_gate low-latency differentiable_fb triggers host-overhead alert + frozen signatures.
    muse_r1 = next(
        r
        for r in rows
        if r["target_id"] == "muse_spark_residual_gate"
        and r["round_idx"] == 1
        and "arm_b" in r["arm"]
        and r["passed_parity"]
    )
    _, usr_muse = build_halobench_prompts(
        targets_reg["muse_spark_residual_gate"],
        budget=MatchedBudgetSpec(target_arch="SM90"),
        round_idx=2,
        role="inner_refine",
        previous_code=muse_r1["candidate_code"],
        best_speedup=1.05,
        previous_eval=EvaluationResult(passed_parity=True, speedup=1.05, cand_ms=muse_r1["cand_ms"]),
        surgical_patch_targets=_list_surgical_patch_targets(muse_r1["candidate_code"]),
    )
    assert "Inference overhead alert" in usr_muse
    assert "Exact verbatim signatures" in usr_muse


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
