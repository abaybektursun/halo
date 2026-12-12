#!/usr/bin/env python
"""CPU unit tests for HaloBench verifier hardening in zygote_verifier and cli.

Covers all 6 hardening fixes:
1. None-safe output flattening & optional tuple parity
2. Exact integer/bool output parity without float metric distortion
3. Domain-preserving perturbations (-inf, non-positive, positive), ref-NaN rescue, dim-1 slicing, get_micro_inputs()
4. All 4 packed-document boundary conventions (seq_idx, position_ids, starts, cu_seqlens) + positional arg replacement
5. Tier-3 diff_mode (differentiable_fb / forward_only / bwd_kernel), tuple outputs, and batch-invariance fallback
6. Compiled baseline fallback, TF32 context, CUDAZygotePool.verify_tiered caching, and cli.py integration
"""

from __future__ import annotations

import inspect
import json
import threading
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from halo.environments.tasks.kernelforge import cli as kf_cli
from halo.environments.tasks.kernelforge import zygote_verifier as zv
from halo.environments.tasks.kernelforge.cli import main as cli_main
from halo.environments.tasks.kernelforge.cli import run_optimize_request
from halo.environments.tasks.kernelforge.custom_op import (
    OperatorSpec,
    OutputSpec,
    ScalarArgSpec,
    TensorArgSpec,
    WarmupShapeBucket,
    generate_custom_op_module,
    verify_custom_op_module_cpu,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    CompiledKernelMetadata,
    CUDAZygotePool,
    OccupancyEstimate,
    PersistentBaselineCache,
    _check_fp64_parity_and_signed_bias,
    _flatten_outputs,
    _flatten_outputs_with_optional,
    _perturb_tensor_for_case,
    _slice_micro_inputs,
    _tf32_context,
    _WorkerSlot,
    analyze_ptx,
    check_tensor_parity,
    compile_reference_module,
    enforce_compiled_kernel_execution,
    run_5step_adamw_drift_check,
    run_batch_invariance_probe,
    run_tier0_ast_gate,
    run_tier1_doc_bleed_check,
    run_tier1_micro_fp64_parity,
    run_tier2_paired_timing_and_hbm,
    run_tier3_promotion_checks,
    verify_tiered,
)
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    LocalInklingCandidateGenerator,
    MatchedBudgetSpec,
    ZygoteCandidateEvaluator,
)
from scripts.environments.evaluation.halobench_targets import build_halo_unfused_targets
from scripts.environments.inference.local_hf_generator import (
    LocalInklingGenerator,
    ThinkCapTransitionProcessor,
    ToolCallSuppressionProcessor,
)

# ---------------------------------------------------------------------------
# 1. None-Safe Output Flattening & Optional Tuple Parity
# ---------------------------------------------------------------------------


def test_none_safe_flatten_and_optional_tuple_parity() -> None:
    dq = torch.randn(4, 8, dtype=torch.float32)
    dk = torch.randn(4, 8, dtype=torch.float32)
    dg = torch.randn(4, 8, dtype=torch.float32)

    opt_flat = _flatten_outputs_with_optional((dq, dk, None, dg))
    assert len(opt_flat) == 4 and opt_flat[2] is None
    concrete_flat = _flatten_outputs((dq, dk, None, dg))
    assert len(concrete_flat) == 3

    with pytest.raises(TypeError, match="Unexpected None"):
        _flatten_outputs((dq, None), allow_none=False)

    # Matching None positions pass cleanly in both check_tensor_parity and fp64 parity
    ok, max_abs, rel_l2, nan_inf, err = check_tensor_parity(
        (dq, dk, None, dg), (dq.clone(), dk.clone(), None, dg.clone())
    )
    assert ok is True and max_abs == 0.0 and rel_l2 == 0.0 and nan_inf is False and err == ""

    fp64_ok = _check_fp64_parity_and_signed_bias(
        (dq, dk, None, dg),
        (dq.double(), dk.double(), None, dg.double()),
    )
    assert fp64_ok["passed"] is True and fp64_ok["error"] == ""

    # Mismatched None vs Tensor fails loudly in both parity checkers
    ok_mis, _, _, _, err_mis = check_tensor_parity((dq, dk, torch.zeros_like(dq), dg), (dq, dk, None, dg))
    assert ok_mis is False and "Optional output mismatch" in err_mis

    fp64_mis = _check_fp64_parity_and_signed_bias((dq, None, None, dg), (dq.double(), dk.double(), None, dg.double()))
    assert fp64_mis["passed"] is False and "Optional output mismatch" in fp64_mis["error"]

    # End-to-end Tier 0->3 verification for a bwd kernel returning (dq, dk, None, dg)
    class _ChunkBwdOp(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, g: torch.Tensor):
            return q * 0.5, k * 0.25, None, g * 0.1

    base_in = [
        torch.randn(2, 16, 8, dtype=torch.float32),
        torch.randn(2, 16, 8, dtype=torch.float32),
        -torch.abs(torch.randn(2, 16, 8, dtype=torch.float32)) - 1e-2,
    ]
    res = verify_tiered(
        candidate_code="class ModelNew: pass",
        ref_mod=_ChunkBwdOp(),
        cand_mod=_ChunkBwdOp(),
        base_inputs=base_in,
        target_arch="SM90",
        max_tier=3,
        bypass_ast_gate=True,
        diff_mode="bwd_kernel",
        warmup_iters=1,
        bench_iters=2,
        require_cuda_hbm=False,
    )
    assert res["passed"] is True
    assert res["highest_tier_passed"] == 3
    assert res["tier3"]["adamw_5step"]["skipped"] is True
    assert res["tier3"]["autocast_checkpoint"]["skipped_backward"] is True


# ---------------------------------------------------------------------------
# 2. Exact Integer / Bool Output Parity
# ---------------------------------------------------------------------------


def test_exact_integer_and_bool_output_parity() -> None:
    idx_ref = torch.tensor([[3, 1, 7, 2], [5, 0, 6, 4]], dtype=torch.int64)
    w_ref = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.5, 0.2, 0.2, 0.1]], dtype=torch.float32)
    mask_ref = torch.tensor([[True, False, True, False], [False, True, True, True]], dtype=torch.bool)

    # Exact match passes with zero float metric distortion (even across compatible int32/int64)
    ok, max_abs, rel_l2, nan_inf, err = check_tensor_parity(
        (idx_ref.to(torch.int32), w_ref.clone(), mask_ref.clone()),
        (idx_ref, w_ref, mask_ref),
    )
    assert ok is True and max_abs == 0.0 and rel_l2 == 0.0 and nan_inf is False and err == ""

    fp64_ok = _check_fp64_parity_and_signed_bias(
        (idx_ref.clone(), w_ref.clone(), mask_ref.clone()),
        (idx_ref.clone(), w_ref.double(), mask_ref.clone()),
    )
    assert fp64_ok["passed"] is True
    assert fp64_ok["rel_l2"] == 0.0
    assert fp64_ok["signed_bias"] == 0.0

    # Single element mismatch in topk_indices fails cleanly with count & mismatch rate
    idx_bad = idx_ref.clone()
    idx_bad[0, 2] = 0
    ok_bad, _, rate_bad, _, err_bad = check_tensor_parity((idx_bad, w_ref), (idx_ref, w_ref))
    assert ok_bad is False
    assert rate_bad == pytest.approx(1.0 / 8.0)
    assert "1/8" in err_bad

    fp64_bad = _check_fp64_parity_and_signed_bias((idx_bad, w_ref), (idx_ref, w_ref.double()))
    assert fp64_bad["passed"] is False
    assert "1/8" in fp64_bad["error"]

    # Bool mismatch fails cleanly
    mask_bad = mask_ref.clone()
    mask_bad[1, 0] = True
    ok_mb, _, _, _, err_mb = check_tensor_parity(mask_bad, mask_ref)
    assert ok_mb is False and "1/8" in err_mb

    # Incompatible dtype family (bool vs int64, int64 vs float32) fails loudly
    ok_fam1, _, _, _, err_fam1 = check_tensor_parity(mask_ref, idx_ref.bool().to(torch.int64))
    assert ok_fam1 is False and "Dtype mismatch" in err_fam1

    fp64_fam2 = _check_fp64_parity_and_signed_bias(idx_ref, idx_ref.double())
    assert fp64_fam2["passed"] is False and "Dtype mismatch" in fp64_fam2["error"]

    # Baseline-relative calibration: bf16 matmul->softmax amplification passes when matching ref_native, fails on bug
    class _Bf16RouterLike(nn.Module):
        def __init__(self, scale_bug: float = 1.0) -> None:
            super().__init__()
            self.scale_bug = scale_bug

        def forward(self, x: torch.Tensor, w: torch.Tensor):
            logits = torch.nn.functional.linear(x, w)
            probs = torch.softmax(logits.float() * self.scale_bug, dim=-1)
            _, idx = torch.topk(probs, k=2, dim=-1)
            return logits, probs, idx

    rx = torch.randn(16, 64, dtype=torch.bfloat16)
    rw = torch.randn(8, 64, dtype=torch.bfloat16) * 0.02
    assert run_tier1_micro_fp64_parity(_Bf16RouterLike(1.0), _Bf16RouterLike(1.0), [rx, rw], seed=0)["passed"] is True
    assert run_tier1_micro_fp64_parity(_Bf16RouterLike(1.0), _Bf16RouterLike(3.0), [rx, rw], seed=0)["passed"] is False


# ---------------------------------------------------------------------------
# 3. Domain-Preserving Perturbations, -inf Preservation, Dim-1 Slice & get_micro_inputs()
# ---------------------------------------------------------------------------


def test_domain_preserving_perturbations_neginf_ref_nan_rescue_and_micro_inputs() -> None:
    torch.manual_seed(0)
    # Strictly non-positive log-decay (A < 0, g <= 0)
    neg_log_decay = -torch.abs(torch.randn(2, 16, 8, dtype=torch.float32)) - 1e-2
    for case_idx in (2, 3, 4):
        p = _perturb_tensor_for_case(neg_log_decay, case_idx, seed=7)
        assert bool((p <= 0).all().item()), f"case {case_idx} violated non-positive domain"
        assert torch.isfinite(torch.exp(p)).all(), f"case {case_idx} caused exp overflow"

    # Strictly positive dt > 0 and unit-bounded beta in (0, 1)
    dt_pos = torch.nn.functional.softplus(torch.randn(2, 16, 8, dtype=torch.float32)) + 0.1
    beta_unit = torch.sigmoid(torch.randn(2, 16, 8, dtype=torch.float32))
    for case_idx in (2, 3, 4):
        p_dt = _perturb_tensor_for_case(dt_pos, case_idx, seed=7)
        p_beta = _perturb_tensor_for_case(beta_unit, case_idx, seed=7)
        assert bool((p_dt > 0).all().item()), f"case {case_idx} violated positive dt domain"
        assert bool((p_beta > 0).all().item()) and bool((p_beta <= 1.0).all().item())

    # Distillation logits with -inf masked token locations preserved across all perturbations
    logits = torch.randn(4, 16, dtype=torch.float32)
    logits[:, 0] = float("-inf")
    logits[2, 5] = float("-inf")
    orig_neginf = torch.isneginf(logits)
    for case_idx in (2, 3, 4):
        p_log = _perturb_tensor_for_case(logits, case_idx, seed=11)
        assert torch.equal(torch.isneginf(p_log), orig_neginf), f"case {case_idx} lost -inf mask"

    # Ref-NaN/Inf on synthetic heavy-tail perturbation (while canonical is finite) does NOT falsely blame candidate
    class _SensitiveExpOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Finite for |x| < 1, overflows fp64 for |x| > 10 (e.g., 12x heavy_tail spike -> exp(1000)=inf)
            return torch.exp(x * 100.0)

    small_x = [torch.randn(4, 8, dtype=torch.float32) * 0.05]
    t1_res = run_tier1_micro_fp64_parity(_SensitiveExpOp(), _SensitiveExpOp(), small_x, seed=0)
    assert t1_res["passed"] is True

    # Buggy candidate producing NaN when ref is finite MUST still fail loudly
    class _NanCandOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full_like(x, float("nan"))

    t1_nan = run_tier1_micro_fp64_parity(nn.Identity(), _NanCandOp(), small_x, seed=0)
    assert t1_nan["passed"] is False and t1_nan["case_reports"][0]["has_nan_inf"] is True

    # Fallback _slice_micro_inputs slices dim 1 when dim 0 <= max_micro_n and dim 1 > max_micro_n
    big_seq = torch.randn(1, 2048, 16, dtype=torch.float32)
    pos_1d = torch.arange(2048, dtype=torch.int64)
    weight_1d = torch.randn(16, dtype=torch.float32)
    sliced = _slice_micro_inputs([big_seq, pos_1d, weight_1d], max_micro_n=256)
    assert tuple(sliced[0].shape) == (1, 256, 16)
    assert tuple(sliced[1].shape) == (256,)
    assert tuple(sliced[2].shape) == (16,)

    # Explicit micro_inputs bypasses heuristic slicing and preserves domain-valid shapes
    seen_shapes: list[tuple[int, ...]] = []

    class _ShapeRecordingOp(nn.Module):
        def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
            seen_shapes.append(tuple(x.shape))
            assert int(cu_seqlens[-1].item()) == int(x.shape[0])
            return x * 1.5

    prod_in = [torch.randn(1024, 8), torch.tensor([0, 512, 1024], dtype=torch.int64)]
    micro_in = [torch.randn(32, 8), torch.tensor([0, 16, 32], dtype=torch.int64)]
    t1_micro = run_tier1_micro_fp64_parity(
        _ShapeRecordingOp(),
        _ShapeRecordingOp(),
        prod_in,
        micro_inputs=micro_in,
    )
    assert t1_micro["passed"] is True
    assert t1_micro["used_explicit_micro_inputs"] is True
    assert all(s == (32, 8) for s in seen_shapes)


# ---------------------------------------------------------------------------
# 4. Packed-Document Bleed: All 4 Conventions, Positional Replacement & Multi-Output
# ---------------------------------------------------------------------------


def test_doc_bleed_all_four_conventions_positional_and_multi_output() -> None:
    torch.manual_seed(42)

    # 1. Positional position_ids (B, S) restarting at 0 at doc boundary
    class _PosIdsIsolated(nn.Module):
        def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            not_start = position_ids[:, 1:] > 0
            out[:, 1:] = out[:, 1:] + torch.where(
                not_start.unsqueeze(-1), 0.5 * x[:, :-1], torch.zeros_like(x[:, :-1])
            )
            return out

    class _PosIdsLeaky(nn.Module):
        def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            out[:, 1:] = out[:, 1:] + 0.5 * x[:, :-1]
            return out

    x_bs = torch.randn(2, 16, 8)
    pos_in = [x_bs, torch.arange(16, dtype=torch.int64).unsqueeze(0).expand(2, 16).clone()]
    rep_pos_ok = run_tier1_doc_bleed_check(_PosIdsIsolated(), pos_in, doc_boundary_arg="position_ids", seq_dim=1)
    assert rep_pos_ok["passed"] is True and rep_pos_ok["positional_arg_idx"] == 1
    rep_pos_bad = run_tier1_doc_bleed_check(_PosIdsLeaky(), pos_in, doc_boundary_arg="position_ids", seq_dim=1)
    assert rep_pos_bad["passed"] is False and rep_pos_bad["forward_bleed_max_abs"] > 0.1

    # 2. Positional starts (B, S) with 0 on [:mid] and mid on [mid:]
    class _StartsIsolated(nn.Module):
        def forward(self, x: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            same_doc = starts[:, 1:] == starts[:, :-1]
            out[:, 1:] = out[:, 1:] + torch.where(same_doc.unsqueeze(-1), 0.5 * x[:, :-1], torch.zeros_like(x[:, :-1]))
            return out

    starts_in = [x_bs, torch.zeros((2, 16), dtype=torch.int64)]
    rep_starts_ok = run_tier1_doc_bleed_check(_StartsIsolated(), starts_in, doc_boundary_arg="starts", seq_dim=1)
    assert rep_starts_ok["passed"] is True and rep_starts_ok["positional_arg_idx"] == 1

    # 3. Positional cu_seqlens (int64 dtype preserved) on packed 1D varlen layout (T, D)
    class _CuSeqlensIsolated(nn.Module):
        def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
            assert cu_seqlens.dtype == torch.int64
            out = x.clone()
            for i in range(cu_seqlens.numel() - 1):
                s, e = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
                if e - s > 1:
                    out[s + 1 : e] = out[s + 1 : e] + 0.5 * x[s : e - 1]
            return out

    x_varlen = torch.randn(16, 8)
    cu_in = [x_varlen, torch.tensor([0, 16], dtype=torch.int64)]
    rep_cu_ok = run_tier1_doc_bleed_check(_CuSeqlensIsolated(), cu_in, doc_boundary_arg="cu_seqlens", seq_dim=0)
    assert rep_cu_ok["passed"] is True and rep_cu_ok["positional_arg_idx"] == 1

    # 4. Multi-output (clean_out, None, leaky_out) must catch bleed in leaky_out!
    class _MultiOutLeakySecond(nn.Module):
        def forward(self, x: torch.Tensor, seq_idx: torch.Tensor):
            clean = x.clone()
            leaky = x.clone()
            leaky[:, 1:] = leaky[:, 1:] + 0.5 * x[:, :-1]
            return clean, None, leaky

    seq_in = [x_bs, torch.zeros((2, 16), dtype=torch.int32)]
    rep_multi = run_tier1_doc_bleed_check(_MultiOutLeakySecond(), seq_in, doc_boundary_arg="seq_idx", seq_dim=1)
    assert rep_multi["passed"] is False
    assert rep_multi["checked_outputs"] == 2
    assert rep_multi["forward_bleed_max_abs"] > 0.1


# ---------------------------------------------------------------------------
# 5. Tier-3 diff_mode, Router Tuple Outputs, Non-Differentiable Guard & Batch-Invariance Fallback
# ---------------------------------------------------------------------------


def test_tier3_diff_mode_tuple_outputs_and_batch_invariance_fallback() -> None:
    torch.manual_seed(0)

    # Router tuple output: (int64 topk_indices, float32 topk_weights)
    class _RouterOp(nn.Module):
        def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            probs = torch.sigmoid(logits)
            vals, idx = torch.topk(probs, k=4, dim=-1)
            return idx, vals

    logits_in = [torch.randn(8, 16, dtype=torch.float32)]
    adamw_router = run_5step_adamw_drift_check(_RouterOp(), _RouterOp(), logits_in, steps=3)
    assert adamw_router["passed"] is True and adamw_router["skipped"] is False

    t3_router = run_tier3_promotion_checks(
        _RouterOp(),
        _RouterOp(),
        {"canonical": logits_in},
        adamw_steps=3,
        mad_runs=1,
    )
    assert t3_router["passed"] is True
    assert t3_router["adamw_5step"]["passed"] is True
    assert t3_router["autocast_checkpoint"]["passed"] is True

    # Non-differentiable candidate in differentiable_fb mode returns structured error (no uncaught RuntimeError)
    class _RefDiff(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    class _CandDetached(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x * 2.0).detach()

    x_in = [torch.randn(8, 16, dtype=torch.float32)]
    adamw_nodiff = run_5step_adamw_drift_check(_RefDiff(), _CandDetached(), x_in, steps=3)
    assert adamw_nodiff["passed"] is False
    assert adamw_nodiff["error"] == "candidate_output_not_differentiable"

    # Same non-differentiable candidate passes cleanly when diff_mode="forward_only"
    t3_fwd = run_tier3_promotion_checks(
        _RefDiff(),
        _CandDetached(),
        {"canonical": x_in},
        diff_mode="forward_only",
        mad_runs=1,
    )
    assert t3_fwd["passed"] is True
    assert t3_fwd["adamw_5step"]["skipped"] is True
    assert t3_fwd["adamw_5step"]["reason"] == "diff_mode=forward_only"
    assert t3_fwd["autocast_checkpoint"]["passed"] is True
    assert t3_fwd["autocast_checkpoint"]["skipped_backward"] is True

    # Batch-invariance probe: ignores 0D scalars/non-batch tensors, checks int exact equality, and falls back on bf16-only
    class _Bf16OnlyTupleOp(nn.Module):
        def forward(self, x: torch.Tensor):
            if x.dtype != torch.bfloat16:
                raise TypeError("Kernel requires bfloat16 input")
            idx = torch.argmax(x, dim=-1)
            scalar = x.sum()
            return idx, x * 2.0, None, scalar

    row0_bf16 = torch.randn(1, 8, dtype=torch.bfloat16)
    bi_inputs = {
        1: [row0_bf16.clone()],
        4: [torch.cat([row0_bf16, torch.randn(3, 8, dtype=torch.bfloat16)], dim=0)],
    }
    bi_res = run_batch_invariance_probe(_Bf16OnlyTupleOp(), bi_inputs, tol=1e-4)
    assert bi_res["passed"] is True
    assert bi_res["fallback_native_dtype"] is True
    assert bi_res["probe_dtype"] == "native"
    assert "fp32_probe_error" in bi_res

    # Batch-invariance probe catches integer output non-invariance
    def _bad_int_batch_op(x: torch.Tensor):
        idx = torch.zeros((x.shape[0], 2), dtype=torch.int64)
        if x.shape[0] > 2:
            idx[0, 0] = 1
        return idx, x * 2.0

    bi_int_bad = run_batch_invariance_probe(
        _bad_int_batch_op,
        {1: [torch.ones(1, 4)], 4: [torch.ones(4, 4)]},
        tol=1e-4,
    )
    assert bi_int_bad["passed"] is False and bi_int_bad["int_mismatches"] == 1

    # Tier-3 sub-check exception isolation: crashing batch probe does NOT crash Tier-3 receipt
    def _crashing_bi_probe(_x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("simulated probe failure")

    t3_isolated = run_tier3_promotion_checks(
        _RefDiff(),
        _RefDiff(),
        {"canonical": x_in},
        batch_invariance_inputs={1: [torch.ones(1, 16)], 4: [torch.ones(4, 16)]},
        overflow_32k_check_fn=lambda: (_ for _ in ()).throw(RuntimeError("32k boom")),
        mad_runs=1,
    )
    assert t3_isolated["passed"] is False
    assert "32k boom" in t3_isolated["overflow_32k"]["error"]
    assert t3_isolated["adamw_5step"]["passed"] is True
    assert t3_isolated["batch_invariance"]["passed"] is True

    # Verify crashing cand_mod during batch_invariance_probe is caught inside run_tier3_promotion_checks
    class _CrashOnBatch4(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.shape[0] == 4:
                raise RuntimeError("batch4_boom")
            return x * 2.0

    t3_bi_err = run_tier3_promotion_checks(
        _RefDiff(),
        _CrashOnBatch4(),
        {"canonical": x_in},
        diff_mode="forward_only",
        batch_invariance_inputs={1: [torch.ones(1, 16)], 4: [torch.ones(4, 16)]},
        mad_runs=1,
    )
    assert t3_bi_err["passed"] is False
    assert "batch4_boom" in t3_bi_err["batch_invariance"]["error"]


# ---------------------------------------------------------------------------
# 6. Compiled Baseline Fallback, TF32 Context, Pool TIERED_EVAL Caching & CLI Integration
# ---------------------------------------------------------------------------


def test_compiled_ref_tf32_pool_tiered_cache_and_cli_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _tf32_context sets and restores flags cleanly even on exception
    orig_mm = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    with _tf32_context(True):
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    assert torch.backends.cuda.matmul.allow_tf32 == orig_mm
    assert torch.backends.cudnn.allow_tf32 == orig_cudnn

    with pytest.raises(RuntimeError, match="boom"), _tf32_context(False):
        assert torch.backends.cuda.matmul.allow_tf32 is False
        raise RuntimeError("boom")
    assert torch.backends.cuda.matmul.allow_tf32 == orig_mm
    assert torch.backends.cudnn.allow_tf32 == orig_cudnn

    # 2. compile_reference_module tries max-autotune-no-cudagraphs -> default -> eager under allow_tf32
    tried_modes: list[tuple[str, bool]] = []

    def _fake_compile_fail_first(mod: nn.Module, *, mode: str = "default"):
        tried_modes.append((mode, bool(torch.backends.cuda.matmul.allow_tf32)))
        if mode == "max-autotune-no-cudagraphs":
            raise RuntimeError("autotune unsupported")
        return mod

    monkeypatch.setattr(torch, "compile", _fake_compile_fail_first)
    ref_m = nn.Linear(4, 4)
    _, eff_mode = compile_reference_module(
        ref_m, [torch.randn(2, 4)], mode="max-autotune-no-cudagraphs", allow_tf32=True
    )
    assert eff_mode == "default"
    assert tried_modes == [("max-autotune-no-cudagraphs", True), ("default", True)]

    monkeypatch.undo()

    # 3. CUDAZygotePool.verify_tiered payload, baseline cache reuse, and persistent cache update
    sig = inspect.signature(CUDAZygotePool.verify_tiered)
    for param in ("allow_tf32", "compiled_ref_mode", "diff_mode", "doc_boundary_arg"):
        assert param in sig.parameters

    sent_payloads: list[dict[str, Any]] = []
    cache_file = tmp_path / "tiered_baselines.json"
    pool = object.__new__(CUDAZygotePool)
    pool._closed = False
    pool.allow_tf32 = True
    pool.l2_flush_mb = 160
    pool.eval_timeout_s = 30.0
    pool.max_evals_per_worker = 128
    pool._gpu_timing_lock_path = str(tmp_path / "gpu_timing.lock")
    pool._lock = threading.Lock()
    pool._persistent_cache = PersistentBaselineCache(cache_file)
    pool._baseline_cache = {}
    pool.workers_recycled = 0
    slot = _WorkerSlot(
        worker_id=0,
        pid=12345,
        conn=object(),  # type: ignore[arg-type]
        cuda_init_ms=10.0,
        gpu_name="FakeGPU",
        arch_key="SM90",
        eval_count=0,
    )
    pool._active = [slot]
    pool._checkout_slot = lambda timeout_s=None: slot  # type: ignore[method-assign]
    pool._checkin_slot = lambda s: None  # type: ignore[method-assign]

    def _fake_send(_conn: Any, payload: dict[str, Any]) -> None:
        sent_payloads.append(payload)

    def _fake_recv(_conn: Any, timeout: float | None = None) -> dict[str, Any]:
        last = sent_payloads[-1]
        is_cached = last.get("cached_baseline") is not None
        return {
            "passed": True,
            "highest_tier_passed": 2,
            "failed_tier": None,
            "baseline_cached": is_cached,
            "eager_timing": {"median_ms": 2.0},
            "compile_timing": {"median_ms": 0.9, "mode": last["compiled_ref_mode"]},
            "allow_tf32": last["allow_tf32"],
            "compiled_ref_mode": last["compiled_ref_mode"],
            "diff_mode": last["diff_mode"],
        }

    monkeypatch.setattr(zv, "_send_msg", _fake_send)
    monkeypatch.setattr(zv, "_recv_msg", _fake_recv)

    res1 = pool.verify_tiered(
        reference_code="class Model: pass",
        candidate_code="class ModelNew: pass",
        bypass_ast_gate=True,
        max_tier=2,
        diff_mode="forward_only",
        compiled_ref_mode="max-autotune-no-cudagraphs",
        doc_boundary_arg="position_ids",
    )
    assert res1["passed"] is True
    assert sent_payloads[0]["cached_baseline"] is None
    assert sent_payloads[0]["allow_tf32"] is True
    assert sent_payloads[0]["compiled_ref_mode"] == "max-autotune-no-cudagraphs"
    assert sent_payloads[0]["diff_mode"] == "forward_only"
    assert sent_payloads[0]["gpu_timing_lock_path"] == str(tmp_path / "gpu_timing.lock")
    assert cache_file.is_file()

    # Second call with same reference hits _baseline_cache automatically!
    res2 = pool.verify_tiered(
        reference_code="class Model: pass",
        candidate_code="class ModelNew: pass",
        bypass_ast_gate=True,
        max_tier=2,
        diff_mode="forward_only",
    )
    assert res2["passed"] is True
    assert sent_payloads[1]["cached_baseline"] is not None
    assert sent_payloads[1]["cached_baseline"]["compile_timing"]["median_ms"] == pytest.approx(0.9)

    monkeypatch.undo()

    # 4. cli.py end-to-end: get_micro_inputs() + diff_mode + allow_tf32 + compiled_ref_mode in receipt
    spec = OperatorSpec(
        op_name="halobench_cli_micro",
        namespace="halo_kf_hb",
        tensor_args=(TensorArgSpec(name="x", dtype="float32", shape_expr=("B", "D")),),
        outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
        warmup_buckets=(WarmupShapeBucket(shapes={"x": (4, 8)}, label="b4"),),
    )
    ref_code = """import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 1.25

def get_inputs():
    return [torch.randn(16, 8, dtype=torch.float32)]

def get_micro_inputs():
    return [torch.randn(4, 8, dtype=torch.float32)]
"""
    cand_code = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x):
        return (x * 1.25).detach()
"""
    req_payload = {
        "target_arch": "SM90",
        "operator_spec": spec.to_dict(),
        "reference_code": ref_code,
        "bypass_ast_gate": True,
        "max_tier": 3,
        "allow_tf32": True,
        "compiled_ref_mode": "max-autotune-no-cudagraphs",
        "diff_mode": "forward_only",
        "cached_baseline_ms": 0.4,
        "candidates": [{"candidate_id": "c0", "layout_family": "tiled", "code": cand_code}],
    }
    receipt = run_optimize_request(req_payload, device_str="cpu")
    assert receipt["status"] == "verified"
    assert receipt["allow_tf32"] is True
    assert receipt["compiled_ref_mode"] == "max-autotune-no-cudagraphs"
    assert receipt["diff_mode"] == "forward_only"
    assert receipt["candidates"][0]["verification"]["tier1"]["used_explicit_micro_inputs"] is True
    assert receipt["winner"]["tier_verdicts"]["tier3"]["adamw_5step"]["skipped"] is True

    # Verify CUDA path in cli.py invokes compile_reference_module when cached_baseline_ms is None
    compile_calls: list[tuple[str, bool]] = []

    def _spy_compile_ref(
        mod: nn.Module, sample_inputs: Any, *, mode: str = "max-autotune-no-cudagraphs", allow_tf32: bool = True
    ):
        compile_calls.append((mode, allow_tf32))
        return mod, mode

    monkeypatch.setattr(kf_cli, "compile_reference_module", _spy_compile_ref)
    monkeypatch.setattr(
        kf_cli, "_resolve_device", lambda _d: type("_FakeDev", (), {"type": "cuda", "__str__": lambda self: "cuda"})()
    )
    monkeypatch.setattr(
        kf_cli, "_move_inputs", lambda items, _dev: list(items) if isinstance(items, (list, tuple)) else [items]
    )
    monkeypatch.setattr(nn.Module, "to", lambda self, *a, **kw: self)

    req_cuda = dict(req_payload)
    req_cuda.pop("cached_baseline_ms")
    req_cuda["max_tier"] = 2
    # Mock verify_tiered inside cli so we don't require real CUDA HBM on CPU machine
    orig_vt = kf_cli.verify_tiered
    monkeypatch.setattr(
        kf_cli,
        "verify_tiered",
        lambda **kw: orig_vt(**{**kw, "require_cuda_hbm": False}),
    )
    cuda_receipt = run_optimize_request(req_cuda, device_str="cuda")
    assert cuda_receipt["status"] == "verified"
    assert compile_calls == [("max-autotune-no-cudagraphs", True)]

    monkeypatch.undo()

    # Verify CLI flags (--no-allow-tf32, --diff-mode, --compiled-ref-mode) work in dry-run
    req_path = tmp_path / "hb_req.json"
    out_path = tmp_path / "hb_out.json"
    req_path.write_text(json.dumps(req_payload), encoding="utf-8")
    rc = cli_main(
        [
            "optimize",
            "--request",
            str(req_path),
            "--out",
            str(out_path),
            "--device",
            "cpu",
            "--no-allow-tf32",
            "--diff-mode",
            "bwd_kernel",
            "--compiled-ref-mode",
            "default",
            "--dry-run",
        ]
    )
    assert rc == 0
    dry_rcpt = json.loads(out_path.read_text(encoding="utf-8"))
    assert dry_rcpt["allow_tf32"] is False
    assert dry_rcpt["diff_mode"] == "bwd_kernel"
    assert dry_rcpt["compiled_ref_mode"] == "default"

    # Budget-nested allow_tf32 / compiled_ref_mode must also be honored when omitted at top level
    req_budget_only = dict(req_payload)
    req_budget_only.pop("allow_tf32", None)
    req_budget_only.pop("compiled_ref_mode", None)
    req_budget_only["budget"] = {"allow_tf32": False, "compiled_ref_mode": "reduce-overhead"}
    budget_dry = run_optimize_request(req_budget_only, dry_run=True)
    assert budget_dry["allow_tf32"] is False
    assert budget_dry["compiled_ref_mode"] == "reduce-overhead"

    # Baseline cache keys must differentiate compiled_ref_mode without breaking default key
    k_default_implicit = zv.make_persistent_baseline_key(reference_code=ref_code, target_arch="SM90")
    k_default_explicit = zv.make_persistent_baseline_key(
        reference_code=ref_code,
        target_arch="SM90",
        compiled_ref_mode="max-autotune-no-cudagraphs",
    )
    k_other_mode = zv.make_persistent_baseline_key(
        reference_code=ref_code,
        target_arch="SM90",
        compiled_ref_mode="default",
    )
    assert k_default_implicit == k_default_explicit
    assert k_other_mode != k_default_explicit


def test_verify_tiered_never_calls_len_on_compiled_ref_mod() -> None:
    """PyTorch 2.11 OptimizedModule.__len__ raises TypeError when Model has no __len__; avoid bool(compiled_ref_mod)."""

    class _NoLenCompiledProxy:
        def __init__(self, mod: nn.Module) -> None:
            self._mod = mod

        def __len__(self) -> int:
            raise TypeError("Model does not support len()")

        def __call__(self, *args: torch.Tensor) -> torch.Tensor:
            return self._mod(*args)

    ref_mod = nn.Identity()
    cand_mod = nn.Identity()
    x = [torch.randn(16, 16)]
    res = zv.verify_tiered(
        candidate_code="import torch\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x\n",
        ref_mod=ref_mod,
        cand_mod=cand_mod,
        base_inputs=x,
        compiled_ref_mod=_NoLenCompiledProxy(ref_mod),
        max_tier=2,
        bypass_ast_gate=True,
        warmup_iters=1,
        bench_iters=2,
        require_cuda_hbm=False,
    )
    assert res["passed"] is True


# ---------------------------------------------------------------------------
# 7. Hybrid cuBLAS+Triton End-to-End Wiring (Tier 0, verify_tiered, Pool, CLI, Evaluator)
# ---------------------------------------------------------------------------


_HYBRID_CUBLAS_TRITON_CODE = """import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _post_linear_silu_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * tl.sigmoid(x)
    tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int = 16, out_features: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = F.linear(x, self.weight, self.bias)
        out = torch.empty_like(proj)
        n = proj.numel()
        grid = (triton.cdiv(n, 128),)
        _post_linear_silu_kernel[grid](proj, out, n, BLOCK_SIZE=128)
        return out
"""

_PURE_CUBLAS_NO_TRITON_CODE = """import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self, in_features: int = 16, out_features: int = 16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)
"""


def test_hybrid_cublas_triton_tier0_verify_tiered_pool_cli_and_evaluator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Default strict mode (allow_hybrid_cublas_triton=False) rejects hybrid F.linear + @triton.jit
    t0_strict = run_tier0_ast_gate(_HYBRID_CUBLAS_TRITON_CODE, target_arch="SM90")
    assert t0_strict["passed"] is False
    assert t0_strict["allow_hybrid_cublas_triton"] is False

    vt_strict = verify_tiered(candidate_code=_HYBRID_CUBLAS_TRITON_CODE, target_arch="SM90", max_tier=0)
    assert vt_strict["passed"] is False
    assert vt_strict["failed_tier"] == 0

    # 2. Hybrid mode (allow_hybrid_cublas_triton=True) PASSES F.linear + launched @triton.jit
    t0_hybrid = run_tier0_ast_gate(
        _HYBRID_CUBLAS_TRITON_CODE,
        target_arch="SM90",
        allow_hybrid_cublas_triton=True,
    )
    assert t0_hybrid["passed"] is True, f"unexpected violations: {t0_hybrid['violations']}"
    assert t0_hybrid["allow_hybrid_cublas_triton"] is True

    vt_hybrid = verify_tiered(
        candidate_code=_HYBRID_CUBLAS_TRITON_CODE,
        target_arch="SM90",
        max_tier=0,
        allow_hybrid_cublas_triton=True,
    )
    assert vt_hybrid["passed"] is True
    assert vt_hybrid["highest_tier_passed"] == 0
    assert vt_hybrid["allow_hybrid_cublas_triton"] is True

    # 3. Pure cuBLAS (F.linear with zero @triton.jit kernels) STILL FAILS Tier 0 even with allow_hybrid_cublas_triton=True
    t0_pure = run_tier0_ast_gate(
        _PURE_CUBLAS_NO_TRITON_CODE,
        target_arch="SM90",
        allow_hybrid_cublas_triton=True,
    )
    assert t0_pure["passed"] is False

    vt_pure = verify_tiered(
        candidate_code=_PURE_CUBLAS_NO_TRITON_CODE,
        target_arch="SM90",
        max_tier=0,
        allow_hybrid_cublas_triton=True,
    )
    assert vt_pure["passed"] is False
    assert vt_pure["failed_tier"] == 0

    # 4. CUDAZygotePool.verify_tiered forwards allow_hybrid_cublas_triton in TIERED_EVAL payload
    assert inspect.signature(CUDAZygotePool.verify_tiered).parameters["allow_hybrid_cublas_triton"].default is False
    sent_payloads: list[dict[str, Any]] = []
    pool = object.__new__(CUDAZygotePool)
    pool._closed = False
    pool.allow_tf32 = True
    pool.l2_flush_mb = 160
    pool.eval_timeout_s = 30.0
    pool.max_evals_per_worker = 128
    pool._gpu_timing_lock_path = str(tmp_path / "gpu_timing.lock")
    pool._lock = threading.Lock()
    pool._persistent_cache = None
    pool._baseline_cache = {}
    pool.workers_recycled = 0
    slot = _WorkerSlot(
        worker_id=0,
        pid=99999,
        conn=object(),  # type: ignore[arg-type]
        cuda_init_ms=10.0,
        gpu_name="FakeGPU",
        arch_key="SM90",
        eval_count=0,
    )
    pool._active = [slot]
    pool._checkout_slot = lambda timeout_s=None: slot  # type: ignore[method-assign]
    pool._checkin_slot = lambda s: None  # type: ignore[method-assign]
    monkeypatch.setattr(zv, "_send_msg", lambda _c, p: sent_payloads.append(p))
    monkeypatch.setattr(
        zv,
        "_recv_msg",
        lambda _c, timeout=None: {"passed": True, "highest_tier_passed": 2, "failed_tier": None},
    )

    pool_res = pool.verify_tiered(
        reference_code="class Model: pass",
        candidate_code=_HYBRID_CUBLAS_TRITON_CODE,
        max_tier=2,
        allow_hybrid_cublas_triton=True,
    )
    assert pool_res["passed"] is True
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["op"] == "TIERED_EVAL"
    assert sent_payloads[0]["allow_hybrid_cublas_triton"] is True

    # Pure cuBLAS fails fast on CPU Tier 0 before touching worker
    pool_pure = pool.verify_tiered(
        reference_code="class Model: pass",
        candidate_code=_PURE_CUBLAS_NO_TRITON_CODE,
        max_tier=2,
        allow_hybrid_cublas_triton=True,
    )
    assert pool_pure["passed"] is False
    assert pool_pure["failed_tier"] == 0
    assert len(sent_payloads) == 1  # No worker dispatch

    monkeypatch.undo()

    # 5. CLI --allow-hybrid-cublas-triton flag & default False in run_optimize_request
    spec = OperatorSpec(
        op_name="hybrid_cli_op",
        namespace="halo_kf_hb",
        tensor_args=(TensorArgSpec(name="x", dtype="float32", shape_expr=("B", "D")),),
        outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
        warmup_buckets=(WarmupShapeBucket(shapes={"x": (4, 16)}, label="b4"),),
    )
    req_payload = {
        "target_arch": "SM90",
        "operator_spec": spec.to_dict(),
        "max_tier": 0,
        "candidates": [{"candidate_id": "h0", "layout_family": "tiled", "code": _HYBRID_CUBLAS_TRITON_CODE}],
    }
    rcpt_default = run_optimize_request(req_payload, device_str="cpu")
    assert rcpt_default["allow_hybrid_cublas_triton"] is False
    assert rcpt_default["status"] == "no_passing_candidate"

    req_path = tmp_path / "hybrid_req.json"
    out_path = tmp_path / "hybrid_out.json"
    req_path.write_text(json.dumps(req_payload), encoding="utf-8")
    rc = cli_main(
        [
            "optimize",
            "--request",
            str(req_path),
            "--out",
            str(out_path),
            "--device",
            "cpu",
            "--allow-hybrid-cublas-triton",
        ]
    )
    assert rc == 0
    rcpt_cli = json.loads(out_path.read_text(encoding="utf-8"))
    assert rcpt_cli["allow_hybrid_cublas_triton"] is True
    assert rcpt_cli["status"] == "verified"

    # 6. ZygoteCandidateEvaluator defaults to allow_hybrid_cublas_triton=True and passes it to pool.verify_tiered
    captured: dict[str, Any] = {}

    class _SpyPool:
        def verify_tiered(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                "passed": True,
                "highest_tier_passed": 2,
                "failed_tier": None,
                "tier2": {"speedup_vs_baseline": 1.5},
            }

    target = next(iter(build_halo_unfused_targets().values()))
    ev = ZygoteCandidateEvaluator(_SpyPool())
    assert ev.allow_hybrid_cublas_triton is True
    ev_res = ev.evaluate(
        target=target,
        candidate_code=_HYBRID_CUBLAS_TRITON_CODE,
        seed_code=None,
        seed=0,
        budget=MatchedBudgetSpec(),
    )
    assert ev_res.passed_parity is True
    assert captured["allow_hybrid_cublas_triton"] is True


# ---------------------------------------------------------------------------
# 8. Tool-Call Token Suppression in local_hf_generator & HaloBench Wrapper
# ---------------------------------------------------------------------------


def test_tool_call_suppression_in_local_hf_generator_and_halobench_wrapper() -> None:
    vocab = {
        "<|endoftext|>": 0,
        "<|end_message|>": 1,
        "<|message_model|>": 2,
        "<|content_text|>": 3,
        "<|content_thinking|>": 4,
        "<|content_invoke_tool_json|>": 5,
        "<|content_invoke_tool|>": 6,
        "<|tool_call|>": 7,
        "<|custom_invoke_tool_ext|>": 8,
        "def": 9,
        "return": 10,
        "x": 11,
    }
    inv_vocab = {v: k for k, v in vocab.items()}

    class _FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0
        padding_side = "left"
        chat_template = None
        all_special_tokens = [
            "<|endoftext|>",
            "<|end_message|>",
            "<|message_model|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_invoke_tool_json|>",
            "<|content_invoke_tool|>",
            "<|tool_call|>",
            "<|custom_invoke_tool_ext|>",
        ]
        added_tokens_encoder = {k: v for k, v in vocab.items() if k.startswith("<|")}

        def get_vocab(self) -> dict[str, int]:
            return dict(vocab)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text in vocab:
                return [vocab[text]]
            return [vocab.get(tok, 9) for tok in text.split()] or [9]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(inv_vocab.get(int(i), "") for i in ids)

        def __call__(self, texts: list[str], **_kw: Any) -> dict[str, torch.Tensor]:
            bs = len(texts)
            return {
                "input_ids": torch.full((bs, 4), 9, dtype=torch.long),
                "attention_mask": torch.ones((bs, 4), dtype=torch.long),
            }

    class _RecordingModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.recorded_scores: list[torch.Tensor] = []

        def generate(self, **kwargs: Any) -> torch.Tensor:
            inp = kwargs["input_ids"]
            procs = kwargs.get("logits_processor") or []
            cur = inp.clone()
            for _step in range(min(4, int(kwargs.get("max_new_tokens", 4)))):
                raw_scores = torch.zeros((cur.shape[0], len(vocab)), dtype=torch.float32)
                raw_scores[:, 5] = 10.0  # <|content_invoke_tool_json|> wants to fire!
                raw_scores[:, 9] = 2.0  # Normal Python token "def"
                raw_scores[:, 10] = 1.5  # Normal Python token "return"
                scores = raw_scores
                for proc in procs:
                    scores = proc(cur, scores)
                self.recorded_scores.append(scores.clone())
                next_tok = scores.argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, next_tok], dim=1)
            return cur

    tok = _FakeTokenizer()

    # 1. Direct processor unit check: <|content_invoke_tool_json|> -> -inf, normal Python tokens untouched
    base_scores = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 9.9, 8.8, 7.7, 6.6, 2.5, 1.5, 0.7]])
    inp_ids = torch.full((1, 4), 9, dtype=torch.long)

    tool_proc = ToolCallSuppressionProcessor([5, 6, 7, 8])
    masked = tool_proc(inp_ids, base_scores)
    for bad_id in (5, 6, 7, 8):
        assert masked[0, bad_id].item() == float("-inf")
    for py_id in (9, 10, 11):
        assert masked[0, py_id].item() == pytest.approx(base_scores[0, py_id].item())

    think_proc = ThinkCapTransitionProcessor(
        prompt_len=4,
        think_cap=2,
        content_text_id=3,
        transition_ids=[1, 2, 3],
        end_msg_id=1,
        eos_token_id=0,
        banned_token_ids=[5, 6, 7, 8],
    )
    # Before think_cap (gen_len=0 < 2): tool tokens masked, normal Python tokens untouched
    tp_pre = think_proc(inp_ids, base_scores)
    assert tp_pre[0, 5].item() == float("-inf")
    assert tp_pre[0, 9].item() == pytest.approx(2.5)
    # After think_cap + transition (gen_len=5 >= 5): tool tokens still masked, Python untouched
    tp_post = think_proc(torch.full((1, 9), 9, dtype=torch.long), base_scores)
    assert tp_post[0, 5].item() == float("-inf")
    assert tp_post[0, 9].item() == pytest.approx(2.5)

    # 2. LocalInklingGenerator resolves all tool-invocation IDs and respects suppress_tool_calls flag
    model_off = _RecordingModel()
    gen_off = LocalInklingGenerator(
        model_off,
        tok,
        temperature=0.0,
        max_tokens_override=4,
        training_think_cap=False,
        compact_finished=False,
    )
    assert gen_off.suppress_tool_calls is False
    assert gen_off._tool_invoke_ids == (5, 6, 7, 8)
    gen_off(["Write a kernel"])
    assert model_off.recorded_scores[0][0, 5].item() == pytest.approx(10.0)

    # With suppress_tool_calls=True and training_think_cap=False (uses ToolCallSuppressionProcessor)
    model_on_nocap = _RecordingModel()
    gen_on_nocap = LocalInklingGenerator(
        model_on_nocap,
        tok,
        temperature=0.0,
        max_tokens_override=4,
        training_think_cap=False,
        compact_finished=False,
        suppress_tool_calls=True,
    )
    out_nocap = gen_on_nocap(["Write a kernel"])
    assert all(s[0, 5].item() == float("-inf") for s in model_on_nocap.recorded_scores)
    assert all(s[0, 9].item() == pytest.approx(2.0) for s in model_on_nocap.recorded_scores)
    assert "<|content_invoke_tool_json|>" not in out_nocap[0]
    assert "def" in out_nocap[0]

    # With suppress_tool_calls=True and training_think_cap=True (uses ThinkCapTransitionProcessor)
    model_on_cap = _RecordingModel()
    gen_on_cap = LocalInklingGenerator(
        model_on_cap,
        tok,
        temperature=0.0,
        max_tokens_override=6,
        training_think_cap=True,
        coder_think_cap=2,
        coder_code_cap=4,
        compact_finished=False,
        suppress_tool_calls=True,
    )
    gen_on_cap(["Write a kernel"])
    assert all(s[0, 5].item() == float("-inf") for s in model_on_cap.recorded_scores)
    # Step 0 and Step 1 (before think_cap=2) keep normal Python logits untouched
    assert model_on_cap.recorded_scores[0][0, 9].item() == pytest.approx(2.0)
    assert model_on_cap.recorded_scores[1][0, 9].item() == pytest.approx(2.0)

    # 3. LocalInklingCandidateGenerator defaults (max_tokens=4096, think_cap=256, suppress_tool_calls=True)
    #    AND graceful guard for custom mock generator_cls without suppress_tool_calls
    default_wrap = LocalInklingCandidateGenerator(model_id="fake/model")
    assert default_wrap.max_tokens == 4096
    assert default_wrap.think_cap == 256
    assert default_wrap.suppress_tool_calls is True

    class _StrictMockGenCls:
        def __init__(
            self,
            model: Any,
            tokenizer: Any,
            *,
            batch_size: int = 1,
            temperature: float = 0.6,
            top_p: float = 0.95,
            max_tokens_override: int | None = None,
            max_cache_len: int = 7168,
            compile_decode_mode: str | None = None,
            training_think_cap: bool = False,
            coder_think_cap: int = 256,
            prescriber_think_cap: int = 256,
            coder_code_cap: int = 3840,
            prescriber_code_cap: int = 3840,
        ) -> None:
            self.coder_think_cap = coder_think_cap
            self.coder_code_cap = coder_code_cap
            self.max_tokens_override = max_tokens_override

    strict_wrap = LocalInklingCandidateGenerator(
        model_id="fake/model",
        loader_fn=lambda *a, **kw: (object(), tok),
        generator_cls=_StrictMockGenCls,
    )
    inst = strict_wrap._ensure_generator()
    assert isinstance(inst, _StrictMockGenCls)
    assert inst.coder_think_cap == 256
    assert inst.coder_code_cap == 3840
    assert inst.max_tokens_override == 4096

    kwargs_seen: dict[str, Any] = {}

    class _KwargsMockGenCls:
        def __init__(self, model: Any, tokenizer: Any, **kwargs: Any) -> None:
            kwargs_seen.update(kwargs)

    kw_wrap = LocalInklingCandidateGenerator(
        model_id="fake/model",
        loader_fn=lambda *a, **kw: (object(), tok),
        generator_cls=_KwargsMockGenCls,
    )
    kw_wrap._ensure_generator()
    assert kwargs_seen["suppress_tool_calls"] is True
    assert kwargs_seen["coder_think_cap"] == 256
    assert kwargs_seen["coder_code_cap"] == 3840


# ---------------------------------------------------------------------------
# 9. P0-1: PTX Memory-Ops Enforcement & Privileged Feedback on All Tiers
# ---------------------------------------------------------------------------


def test_ptx_noop_kernel_rejection_and_privileged_feedback() -> None:
    real_ptx = analyze_ptx(
        "ld.global.v4.b32 {%r0,%r1,%r2,%r3}, [%rd0];\nst.global.v4.b32 [%rd1], {%r0,%r1,%r2,%r3};\n"
    )
    assert real_ptx.ld_global_count == 1
    assert real_ptx.st_global_count == 1
    assert real_ptx.has_memory_ops is True
    assert real_ptx.to_dict()["has_memory_ops"] is True

    noop_ptx = analyze_ptx(".visible .entry _noop_k() {\n  ret;\n}\n")
    assert noop_ptx.ptx_bytes > 0
    assert noop_ptx.ld_global_count == 0
    assert noop_ptx.st_global_count == 0
    assert noop_ptx.has_memory_ops is False

    occ_stub = OccupancyEstimate(4, 16, 64, 0.25, "registers", 4, 8, 16, 16)
    km_noop = CompiledKernelMetadata("_noop_k", "sm90", 16, 0, 0, 4, 2, occ_stub, noop_ptx, 0.1)
    km_real = CompiledKernelMetadata("_real_k", "sm90", 32, 0, 0, 4, 2, occ_stub, real_ptx, 0.1)

    # Empty compiled_kernels fails
    reports_empty: list[dict[str, Any]] = []
    ok_empty, no_exec_empty = enforce_compiled_kernel_execution([], reports_empty)
    assert ok_empty is False and no_exec_empty is True

    # Non-empty compiled_kernels with zero global memory ops in PTX fails (runtime no-op caught!)
    reports_noop: list[dict[str, Any]] = []
    ok_noop, no_exec_noop = enforce_compiled_kernel_execution([object()], reports_noop, kernels_meta=[km_noop])
    assert ok_noop is False and no_exec_noop is True
    assert "no-op" in reports_noop[0]["error"].lower()

    # Non-empty compiled_kernels with real global memory ops passes
    reports_real: list[dict[str, Any]] = []
    ok_real, no_exec_real = enforce_compiled_kernel_execution([object()], reports_real, kernels_meta=[km_real])
    assert ok_real is True and no_exec_real is False

    # verify_tiered populates privileged_feedback on Tier-0, Tier-1, and Tier-2 failures
    bad_hbm_src = "import torch\nclass ModelNew:\n    def forward(self, x): return x.cpu()\n"
    vt_t0 = verify_tiered(
        candidate_code=bad_hbm_src,
        ref_mod=nn.Identity(),
        cand_mod=nn.Identity(),
        base_inputs=[torch.randn(4, 8)],
        max_tier=2,
        bypass_ast_gate=True,
        warmup_iters=1,
        bench_iters=2,
        require_cuda_hbm=False,
    )
    assert vt_t0["passed"] is False and vt_t0["failed_tier"] == 0
    assert "<privileged_compiler_feedback" in vt_t0["privileged_feedback"]
    assert "ast_gate: FAILED" in vt_t0["privileged_feedback"]


# ---------------------------------------------------------------------------
# 10. P0-2: HBM Sign-Inversion Regression (Lower VRAM Candidate Must Win!)
# ---------------------------------------------------------------------------


def test_hbm_sign_inversion_lower_vram_beats_bloated_candidate() -> None:
    torch.manual_seed(0)

    class _RefTwoStage(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.sigmoid(x)
            return h * h

    class _FusedSigmoidSqFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(x)
            return torch.sigmoid(x) ** 2

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
            (x,) = ctx.saved_tensors
            s = torch.sigmoid(x)
            return grad_out * (2.0 * s * s * (1.0 - s))

    class _LeanCand(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _FusedSigmoidSqFn.apply(x)

    class _BloatedCand(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = torch.sin(x)
            b = torch.cos(a)
            c = torch.tanh(b)
            d = torch.sigmoid(c)
            return (torch.sigmoid(x) ** 2) + 0.0 * (a + b + c + d)

    x = [torch.randn(16, 32, dtype=torch.float32)]
    t2_lean = run_tier2_paired_timing_and_hbm(
        _LeanCand(),
        x,
        ref_fn=_RefTwoStage(),
        warmup=1,
        iters=2,
        require_cuda=False,
    )
    t2_bloat = run_tier2_paired_timing_and_hbm(
        _BloatedCand(),
        x,
        ref_fn=_RefTwoStage(),
        warmup=1,
        iters=2,
        require_cuda=False,
    )
    assert t2_lean["ref_hbm_bytes"] > 0
    assert t2_lean["cand_hbm_bytes"] < t2_lean["ref_hbm_bytes"]
    assert t2_lean["hbm_reduction_bytes"] > 0
    assert t2_lean["hbm_delta_saved_bytes"] == t2_lean["hbm_reduction_bytes"]
    assert t2_lean["hbm"]["saved_hbm_bytes"] == t2_lean["cand_hbm_bytes"]

    assert t2_bloat["cand_hbm_bytes"] > t2_bloat["ref_hbm_bytes"]
    assert t2_bloat["hbm_reduction_bytes"] < 0
    assert t2_bloat["hbm_delta_saved_bytes"] == 0

    # End-to-end cli.py MAPElitesArchive: lean candidate MUST beat bloated candidate (no VRAM-bloat maximization!)
    spec = OperatorSpec(
        op_name="hbm_sign_regression",
        namespace="halo_kf_hb",
        tensor_args=(TensorArgSpec(name="x", dtype="float32", shape_expr=("B", "D")),),
        outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
    )
    ref_code = """import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        h = torch.sigmoid(x)
        return h * h

def get_inputs():
    return [torch.randn(16, 32, dtype=torch.float32)]
"""
    lean_code = """import torch
import torch.nn as nn

class _FusedSigmoidSqFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.sigmoid(x) ** 2

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        s = torch.sigmoid(x)
        return grad_out * (2.0 * s * s * (1.0 - s))

class ModelNew(nn.Module):
    def forward(self, x):
        return _FusedSigmoidSqFn.apply(x)
"""
    bloat_code = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x):
        a = torch.sin(x)
        b = torch.cos(a)
        c = torch.tanh(b)
        d = torch.sigmoid(c)
        return (torch.sigmoid(x) ** 2) + 0.0 * (a + b + c + d)
"""
    req = {
        "target_arch": "SM90",
        "operator_spec": spec.to_dict(),
        "reference_code": ref_code,
        "bypass_ast_gate": True,
        "max_tier": 2,
        "diff_mode": "differentiable_fb",
        "cached_baseline_ms": 1.0,
        "warmup_iters": 1,
        "bench_iters": 2,
        "candidates": [
            {"candidate_id": "bloated", "layout_family": "tiled", "code": bloat_code, "speedup_min": 1.0},
            {"candidate_id": "lean", "layout_family": "tiled", "code": lean_code, "speedup_min": 1.0},
        ],
    }
    rcpt = run_optimize_request(req, device_str="cpu")
    assert rcpt["status"] == "verified"
    elites_by_id = {e["candidate_id"]: e for e in rcpt["archive"]["top_m"]}
    assert rcpt["winner"]["candidate_id"] == "lean"
    assert elites_by_id["lean"]["saved_hbm_bytes"] > 0

    # When reference consumes 0 saved HBM, a bloated candidate NEVER falls back to cand_hbm_bytes!
    ref_zero_code = """import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 2.0

def get_inputs():
    return [torch.randn(16, 32, dtype=torch.float32)]
"""
    bloat_zero_code = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x):
        a = torch.sin(x)
        b = torch.cos(a)
        return (x * 2.0) + 0.0 * (a + b)
"""
    rcpt_zero = run_optimize_request(
        {
            "target_arch": "SM90",
            "operator_spec": spec.to_dict(),
            "reference_code": ref_zero_code,
            "bypass_ast_gate": True,
            "max_tier": 2,
            "cached_baseline_ms": 1.0,
            "warmup_iters": 1,
            "bench_iters": 2,
            "candidates": [{"candidate_id": "bloat_only", "layout_family": "tiled", "code": bloat_zero_code}],
        },
        device_str="cpu",
    )
    assert rcpt_zero["status"] == "verified"
    assert rcpt_zero["winner"]["saved_hbm_bytes"] == 0


# ---------------------------------------------------------------------------
# 11. P0-3: Broken seed_code Poison Pill Guard
# ---------------------------------------------------------------------------


def test_broken_seed_mod_falls_back_cleanly_without_crashing_valid_candidate() -> None:
    class _CrashingSeed(nn.Module):
        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("seed kernel poison pill crash")

    x = [torch.randn(8, 16, dtype=torch.float32)]
    t2 = run_tier2_paired_timing_and_hbm(
        nn.Identity(),
        x,
        seed_fn=_CrashingSeed(),
        ref_fn=nn.Identity(),
        warmup=1,
        iters=2,
        require_cuda=False,
    )
    assert t2["passed"] is True
    assert "seed kernel poison pill crash" in t2["seed_load_error"]

    vt = verify_tiered(
        candidate_code="class ModelNew: pass",
        ref_mod=nn.Identity(),
        cand_mod=nn.Identity(),
        seed_mod=_CrashingSeed(),
        base_inputs=x,
        max_tier=2,
        bypass_ast_gate=True,
        warmup_iters=1,
        bench_iters=2,
        require_cuda_hbm=False,
    )
    assert vt["passed"] is True
    assert "seed kernel poison pill crash" in vt["seed_load_error"]
    assert "seed_fallback" in vt["privileged_feedback"]


# ---------------------------------------------------------------------------
# 12. P0-4: Baseline Pre-Warming API & Cold-Compile Timeout Safety
# ---------------------------------------------------------------------------


def test_pool_prewarm_baseline_and_cold_compile_timeout_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent_payloads: list[dict[str, Any]] = []
    recv_timeouts: list[float | None] = []
    cache_file = tmp_path / "prewarm_baselines.json"

    pool = object.__new__(CUDAZygotePool)
    pool._closed = False
    pool.allow_tf32 = True
    pool.l2_flush_mb = 160
    pool.eval_timeout_s = 30.0
    pool.max_evals_per_worker = 128
    pool._gpu_timing_lock_path = str(tmp_path / "gpu_timing.lock")
    pool._lock = threading.Lock()
    pool._persistent_cache = PersistentBaselineCache(cache_file)
    pool._baseline_cache = {}
    pool.workers_recycled = 0
    slot = _WorkerSlot(
        worker_id=0,
        pid=22222,
        conn=object(),  # type: ignore[arg-type]
        cuda_init_ms=10.0,
        gpu_name="FakeGPU",
        arch_key="SM90",
        eval_count=0,
    )
    pool._active = [slot]
    pool._checkout_slot = lambda timeout_s=None: slot  # type: ignore[method-assign]
    pool._checkin_slot = lambda s: None  # type: ignore[method-assign]

    def _fake_send(_conn: Any, payload: dict[str, Any]) -> None:
        sent_payloads.append(payload)

    def _fake_recv(_conn: Any, timeout: float | None = None) -> dict[str, Any]:
        recv_timeouts.append(timeout)
        last = sent_payloads[-1]
        if last["op"] == "PREWARM_BASELINE":
            return {
                "baseline_ms": 1.25,
                "eager_ms": 2.50,
                "ref_hbm_bytes": 65536,
                "compiled_ref_mode": last["compiled_ref_mode"],
                "cached": False,
                "eager_timing": {"median_ms": 2.50},
                "compile_timing": {"median_ms": 1.25, "mode": last["compiled_ref_mode"]},
            }
        return {
            "passed": True,
            "highest_tier_passed": 2,
            "failed_tier": None,
            "baseline_cached": last.get("cached_baseline") is not None,
            "eager_timing": {"median_ms": 2.50},
            "compile_timing": {"median_ms": 1.25, "mode": last["compiled_ref_mode"]},
            "tier2": {"ref_hbm_bytes": 65536},
        }

    monkeypatch.setattr(zv, "_send_msg", _fake_send)
    monkeypatch.setattr(zv, "_recv_msg", _fake_recv)

    # 1. Cold verify_tiered without cached baseline bumps timeout to >= 180s
    res_cold = pool.verify_tiered(
        reference_code="class Model: pass  # cold_ref",
        candidate_code="class ModelNew: pass",
        bypass_ast_gate=True,
        max_tier=2,
        require_backward_in_tier2=True,
    )
    assert res_cold["passed"] is True
    assert recv_timeouts[-1] == pytest.approx(180.0)
    assert sent_payloads[-1]["require_backward_in_tier2"] is True

    # 2. Warm verify_tiered (now in _baseline_cache) uses normal eval_timeout_s (30.0s)
    res_warm = pool.verify_tiered(
        reference_code="class Model: pass  # cold_ref",
        candidate_code="class ModelNew: pass",
        bypass_ast_gate=True,
        max_tier=2,
    )
    assert res_warm["passed"] is True
    assert recv_timeouts[-1] == pytest.approx(30.0)
    assert sent_payloads[-1]["cached_baseline"]["ref_hbm_bytes"] == 65536

    # 3. prewarm_baseline dispatches PREWARM_BASELINE once, persists to cache, and second call returns cached=True
    n_before = len(sent_payloads)
    pw1 = pool.prewarm_baseline(
        "class Model: pass  # prewarm_target",
        compiled_ref_mode="max-autotune-no-cudagraphs",
        timeout_s=210.0,
    )
    assert pw1["baseline_ms"] == pytest.approx(1.25)
    assert pw1["ref_hbm_bytes"] == 65536
    assert pw1["compiled_ref_mode"] == "max-autotune-no-cudagraphs"
    assert pw1["cached"] is False
    assert sent_payloads[-1]["op"] == "PREWARM_BASELINE"
    assert recv_timeouts[-1] == pytest.approx(210.0)
    assert len(sent_payloads) == n_before + 1

    pw2 = pool.prewarm_baseline(
        "class Model: pass  # prewarm_target",
        compiled_ref_mode="max-autotune-no-cudagraphs",
    )
    assert pw2["cached"] is True
    assert pw2["baseline_ms"] == pytest.approx(1.25)
    assert pw2["ref_hbm_bytes"] == 65536
    assert len(sent_payloads) == n_before + 1


# ---------------------------------------------------------------------------
# 13. P0-6: Tier-2 Backward / Differentiability Check
# ---------------------------------------------------------------------------


def test_tier2_require_backward_check_differentiable_vs_detached() -> None:
    class _DiffOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0 + 1.0

    class _DetachedOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x * 2.0 + 1.0).detach()

    x = [torch.randn(8, 16, dtype=torch.float32)]

    # Default require_backward_in_tier2=False: detached candidate still passes Tier 2, backward_check reports False
    vt_relaxed = verify_tiered(
        candidate_code="class ModelNew: pass",
        ref_mod=_DiffOp(),
        cand_mod=_DetachedOp(),
        base_inputs=x,
        max_tier=2,
        bypass_ast_gate=True,
        diff_mode="differentiable_fb",
        require_backward_in_tier2=False,
        warmup_iters=1,
        bench_iters=2,
        require_cuda_hbm=False,
    )
    assert vt_relaxed["passed"] is True
    assert vt_relaxed["tier2"]["backward_check"]["checked"] is True
    assert vt_relaxed["tier2"]["backward_check"]["has_requires_grad_output"] is False

    # require_backward_in_tier2=True: detached candidate FAILS Tier 2 with clear error
    vt_strict_fail = verify_tiered(
        candidate_code="class ModelNew: pass",
        ref_mod=_DiffOp(),
        cand_mod=_DetachedOp(),
        base_inputs=x,
        max_tier=2,
        bypass_ast_gate=True,
        diff_mode="differentiable_fb",
        require_backward_in_tier2=True,
        warmup_iters=1,
        bench_iters=2,
        require_cuda_hbm=False,
    )
    assert vt_strict_fail["passed"] is False
    assert vt_strict_fail["failed_tier"] == 2
    assert vt_strict_fail["tier2"]["backward_check"]["passed"] is False
    assert "requires_grad" in vt_strict_fail["error"]
    assert "tier2_backward: FAILED" in vt_strict_fail["privileged_feedback"]

    # require_backward_in_tier2=True: differentiable candidate PASSES with finite grads
    vt_strict_pass = verify_tiered(
        candidate_code="class ModelNew: pass",
        ref_mod=_DiffOp(),
        cand_mod=_DiffOp(),
        base_inputs=x,
        max_tier=2,
        bypass_ast_gate=True,
        diff_mode="differentiable_fb",
        require_backward_in_tier2=True,
        warmup_iters=1,
        bench_iters=2,
        require_cuda_hbm=False,
    )
    assert vt_strict_pass["passed"] is True
    assert vt_strict_pass["tier2"]["backward_check"]["passed"] is True
    assert vt_strict_pass["tier2"]["backward_check"]["grads_finite"] is True
    assert vt_strict_pass["tier2"]["backward_check"]["num_grad_inputs_populated"] == 1


# ---------------------------------------------------------------------------
# 14. P0-7: custom_op __future__ Hoisting, Aliasing/Offset Materialization & Packed-Doc Warmup
# ---------------------------------------------------------------------------


def test_custom_op_future_hoist_aliased_unbind_nonzero_offset_and_packed_warmup() -> None:
    # 1. __future__ hoisting + compile() validation + aliased .unbind(-2) + non-zero storage_offset
    kernel_unbind = '''"""Candidate kernel with __future__ import."""
from __future__ import annotations

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a, b = (x * self.scale).unbind(-2)
        last_slice = x[:, -1]
        return a, b, last_slice
'''
    spec_unbind = OperatorSpec(
        op_name="p07_unbind_and_offset",
        namespace="halo_kf_hb",
        tensor_args=(TensorArgSpec(name="x", dtype="float32", shape_expr=("B", "T", 2, "D")),),
        outputs=(
            OutputSpec(name="a", shape_expr="(x.shape[0], x.shape[1], x.shape[3])", dtype_expr="x.dtype"),
            OutputSpec(name="b", shape_expr="(x.shape[0], x.shape[1], x.shape[3])", dtype_expr="x.dtype"),
            OutputSpec(name="last", shape_expr="(x.shape[0], 2, x.shape[3])", dtype_expr="x.dtype"),
        ),
        warmup_buckets=(WarmupShapeBucket(shapes={"x": (2, 4, 2, 8)}, label="b2t4"),),
        model_init_kwargs={"scale": 2.0},
    )
    gen_unbind = generate_custom_op_module(spec_unbind, kernel_unbind)
    assert gen_unbind.ast_valid is True
    assert gen_unbind.code.splitlines()[0] == "from __future__ import annotations"
    assert gen_unbind.code.count("from __future__ import") == 1
    compile(gen_unbind.code, "<test_custom_op>", "exec")

    x_in = torch.randn(2, 4, 2, 8, dtype=torch.float32)
    ver_unbind = verify_custom_op_module_cpu(
        gen_unbind,
        (x_in,),
        check_meta=True,
        check_opcheck=True,
        check_warmup=True,
    )
    assert ver_unbind["passed"] is True, f"opcheck failed: {ver_unbind}"
    assert ver_unbind["opcheck_passed"] is True
    assert ver_unbind["warmed_buckets"] == 1

    # 2. Packed-doc warm_kernels() builds non-zero monotonic cu_seqlens (chunks actually execute!)
    kernel_packed = """from __future__ import annotations

import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_ids: torch.Tensor,
        starts: torch.Tensor,
        seq_idx: torch.Tensor,
    ) -> torch.Tensor:
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        assert bool((lengths > 0).all().item()), f"Expected positive doc lengths, got {cu_seqlens.tolist()}"
        assert int(cu_seqlens[0].item()) == 0 and int(cu_seqlens[-1].item()) == int(x.shape[1])
        assert int(position_ids[0, 0].item()) == 0 and int(position_ids.max().item()) > 0
        assert int(starts[0, 0].item()) == 0 and int(starts[0, -1].item()) > 0
        assert int(seq_idx[0, 0].item()) == 0 and int(seq_idx[0, -1].item()) == 1
        return x * 1.5
"""
    spec_packed = OperatorSpec(
        op_name="p07_packed_warmup",
        namespace="halo_kf_hb",
        tensor_args=(
            TensorArgSpec(name="x", dtype="float32", shape_expr=(1, "T", "D")),
            TensorArgSpec(name="cu_seqlens", dtype="int64", shape_expr=(3,)),
            TensorArgSpec(name="position_ids", dtype="int64", shape_expr=(1, "T")),
            TensorArgSpec(name="starts", dtype="int64", shape_expr=(1, "T")),
            TensorArgSpec(name="seq_idx", dtype="int32", shape_expr=(1, "T")),
        ),
        outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
        warmup_buckets=(
            WarmupShapeBucket(
                shapes={
                    "x": (1, 16, 8),
                    "cu_seqlens": (3,),
                    "position_ids": (1, 16),
                    "starts": (1, 16),
                    "seq_idx": (1, 16),
                },
                label="t16",
            ),
        ),
    )
    gen_packed = generate_custom_op_module(spec_packed, kernel_packed)
    ver_packed = verify_custom_op_module_cpu(
        gen_packed,
        (
            torch.randn(1, 16, 8, dtype=torch.float32),
            torch.tensor([0, 8, 16], dtype=torch.int64),
            torch.cat([torch.arange(8), torch.arange(8)]).unsqueeze(0),
            torch.cat([torch.zeros(8, dtype=torch.int64), torch.full((8,), 8, dtype=torch.int64)]).unsqueeze(0),
            torch.cat([torch.zeros(8, dtype=torch.int32), torch.ones(8, dtype=torch.int32)]).unsqueeze(0),
        ),
        check_meta=True,
        check_opcheck=True,
        check_warmup=True,
    )
    assert ver_packed["passed"] is True, f"packed warmup/opcheck failed: {ver_packed}"
    assert ver_packed["warmed_buckets"] == 1

    # 3. Optional tensor arg BEFORE a required scalar arg compiles cleanly (no default-before-nondefault SyntaxError)
    kernel_opt = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor, bias: torch.Tensor | None, scale: float) -> torch.Tensor:
        out = x * scale
        if bias is not None:
            out = out + bias
        return out
"""
    spec_opt = OperatorSpec(
        op_name="p07_opt_before_scalar",
        namespace="halo_kf_hb",
        tensor_args=(
            TensorArgSpec(name="x", dtype="float32", shape_expr=("B", "D")),
            TensorArgSpec(name="bias", dtype="float32", shape_expr=("D",), optional=True),
        ),
        scalar_args=(ScalarArgSpec(name="scale", py_type="float", default=None),),
        outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
        warmup_buckets=(WarmupShapeBucket(shapes={"x": (4, 8)}, scalar_kwargs={"scale": 2.0}, label="b4"),),
    )
    gen_opt = generate_custom_op_module(spec_opt, kernel_opt)
    ver_opt = verify_custom_op_module_cpu(
        gen_opt,
        (torch.randn(4, 8, dtype=torch.float32), None, 2.0),
        check_meta=True,
        check_opcheck=True,
        check_warmup=True,
    )
    assert ver_opt["passed"] is True, f"optional arg custom_op failed: {ver_opt}"


# ---------------------------------------------------------------------------
# 15. CLI Tier-3 Real opcheck & Batch-Invariance Wiring
# ---------------------------------------------------------------------------


def test_cli_tier3_runs_real_opcheck_and_batch_invariance() -> None:
    spec = OperatorSpec(
        op_name="cli_t3_opcheck_bi",
        namespace="halo_kf_hb",
        tensor_args=(TensorArgSpec(name="x", dtype="float32", shape_expr=("B", "D")),),
        outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
        warmup_buckets=(WarmupShapeBucket(shapes={"x": (4, 8)}, label="b4"),),
        batch_invariance=True,
    )
    ref_code = """import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 3.0

def get_inputs():
    return [torch.randn(8, 16, dtype=torch.float32)]
"""
    cand_code = """from __future__ import annotations
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x):
        return x * 3.0
"""
    rcpt = run_optimize_request(
        {
            "target_arch": "SM90",
            "operator_spec": spec.to_dict(),
            "reference_code": ref_code,
            "bypass_ast_gate": True,
            "max_tier": 3,
            "cached_baseline_ms": 0.5,
            "warmup_iters": 1,
            "bench_iters": 2,
            "candidates": [{"candidate_id": "c_t3", "layout_family": "tiled", "code": cand_code}],
        },
        device_str="cpu",
    )
    assert rcpt["status"] == "verified"
    assert rcpt["wrapped_module"]["opcheck"]["skipped"] is False
    assert rcpt["wrapped_module"]["opcheck_passed"] is True
    assert rcpt["winner"]["tier_verdicts"]["tier3"]["opcheck"]["skipped"] is False
    assert rcpt["winner"]["tier_verdicts"]["tier3"]["opcheck"]["passed"] is True
    assert rcpt["winner"]["tier_verdicts"]["tier3"]["batch_invariance"]["skipped"] is False
    assert rcpt["winner"]["tier_verdicts"]["tier3"]["batch_invariance"]["passed"] is True


# ---------------------------------------------------------------------------
# 16. Multi-Baseline Speedup Reporting: Halo-Best Timing, Caching & Isolation
# ---------------------------------------------------------------------------


def test_make_halo_best_timing_key_determinism_and_separation() -> None:
    ref_a = "import torch\nclass Model(torch.nn.Module):\n    def forward(self, x): return x * 2\n"
    ref_a_ws = (
        "import torch\n# comment\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return x * 2\n"
    )
    hb_1 = "import torch\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x + x\n"
    hb_2 = "import torch\nclass ModelNew(torch.nn.Module):\n    def forward(self, x): return x * 2.0\n"

    k1 = zv.make_halo_best_timing_key(reference_code=ref_a, halo_best_code=hb_1, target_arch="SM90", device_sku="h100")
    k1_ws = zv.make_halo_best_timing_key(
        reference_code=ref_a_ws, halo_best_code=hb_1, target_arch="SM90", device_sku="h100"
    )
    assert len(k1) == 64
    assert all(ch in "0123456789abcdef" for ch in k1)
    assert k1 == k1_ws

    # Separate from make_persistent_baseline_key (which remains unchanged)
    base_k = zv.make_persistent_baseline_key(reference_code=ref_a, target_arch="SM90", device_sku="h100")
    assert len(base_k) == 24
    assert k1 != base_k

    # Sensitive to halo_best_code and every timing regime parameter
    assert k1 != zv.make_halo_best_timing_key(
        reference_code=ref_a, halo_best_code=hb_2, target_arch="SM90", device_sku="h100"
    )
    assert k1 != zv.make_halo_best_timing_key(
        reference_code=ref_a, halo_best_code=hb_1, target_arch="SM100", device_sku="h100"
    )
    assert k1 != zv.make_halo_best_timing_key(
        reference_code=ref_a, halo_best_code=hb_1, target_arch="SM90", allow_tf32=False, device_sku="h100"
    )
    assert k1 != zv.make_halo_best_timing_key(
        reference_code=ref_a, halo_best_code=hb_1, target_arch="SM90", warmup_iters=8, device_sku="h100"
    )
    assert k1 != zv.make_halo_best_timing_key(
        reference_code=ref_a, halo_best_code=hb_1, target_arch="SM90", bench_iters=30, device_sku="h100"
    )
    assert k1 != zv.make_halo_best_timing_key(
        reference_code=ref_a, halo_best_code=hb_1, target_arch="SM90", l2_flush_mb=256, device_sku="h100"
    )
    assert k1 != zv.make_halo_best_timing_key(
        reference_code=ref_a, halo_best_code=hb_1, target_arch="SM90", dtype="float32", device_sku="h100"
    )
    assert k1 != zv.make_halo_best_timing_key(
        reference_code=ref_a, halo_best_code=hb_1, target_arch="SM90", device_sku="b200"
    )


def test_pool_prewarm_and_verify_tiered_halo_best_and_object_new_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent_payloads: list[dict[str, Any]] = []
    # Deliberately omit _halo_best_cache on object.__new__(CUDAZygotePool) to verify defensive init!
    pool = object.__new__(CUDAZygotePool)
    pool._closed = False
    pool.allow_tf32 = True
    pool.l2_flush_mb = 160
    pool.eval_timeout_s = 30.0
    pool.max_evals_per_worker = 128
    pool._gpu_timing_lock_path = str(tmp_path / "gpu_timing.lock")
    pool._lock = threading.Lock()
    pool._persistent_cache = PersistentBaselineCache(tmp_path / "hb_baselines.json")
    pool._baseline_cache = {}
    pool.workers_recycled = 0
    slot = _WorkerSlot(
        worker_id=0,
        pid=22222,
        conn=object(),  # type: ignore[arg-type]
        cuda_init_ms=10.0,
        gpu_name="FakeGPU",
        arch_key="SM90",
        eval_count=0,
    )
    pool._active = [slot]
    pool._checkout_slot = lambda timeout_s=None: slot  # type: ignore[method-assign]
    pool._checkin_slot = lambda s: None  # type: ignore[method-assign]

    def _fake_send(_conn: Any, payload: dict[str, Any]) -> None:
        sent_payloads.append(payload)

    def _fake_recv(_conn: Any, timeout: float | None = None) -> dict[str, Any]:
        last = sent_payloads[-1]
        if last["op"] == "PREWARM_BASELINE":
            res: dict[str, Any] = {
                "baseline_ms": 0.9,
                "eager_ms": 2.4,
                "ref_hbm_bytes": 1024,
                "compiled_ref_mode": last["compiled_ref_mode"],
                "cached": False,
                "eager_timing": {"median_ms": 2.4},
                "compile_timing": {"median_ms": 0.9, "mode": last["compiled_ref_mode"]},
            }
            if last.get("halo_best_code"):
                res["halo_best_timing"] = {"median_ms": 0.55, "iters": 15}
                res["halo_best_ms"] = 0.55
                res["halo_best_cached"] = last.get("cached_halo_best_timing") is not None
            return res
        return {
            "passed": True,
            "highest_tier_passed": 2,
            "failed_tier": None,
            "baseline_cached": last.get("cached_baseline") is not None,
            "eager_timing": {"median_ms": 2.4},
            "compile_timing": {"median_ms": 0.9, "mode": last["compiled_ref_mode"]},
            "halo_best_timing": {"median_ms": 0.55, "iters": 15} if last.get("halo_best_code") else None,
            "halo_best_ms": 0.55 if last.get("halo_best_code") else None,
            "halo_best_cached": last.get("cached_halo_best_timing") is not None,
        }

    monkeypatch.setattr(zv, "_send_msg", _fake_send)
    monkeypatch.setattr(zv, "_recv_msg", _fake_recv)

    ref_code = "class Model: pass"
    hb_code_1 = "class ModelNew:\n    def forward(self, x): return x * 2\n"
    hb_code_2 = "class ModelNew:\n    def forward(self, x): return x * 3\n"

    # 1. Prewarm without halo_best_code returns eager_ms and None halo_best fields
    pw0 = pool.prewarm_baseline(ref_code)
    assert pw0["baseline_ms"] == pytest.approx(0.9)
    assert pw0["eager_ms"] == pytest.approx(2.4)
    assert pw0["halo_best_ms"] is None
    assert pw0["halo_best_timing"] is None
    assert pw0["halo_best_error"] is None
    assert len(sent_payloads) == 1

    # 2. Second prewarm without halo_best_code hits baseline cache (no IPC) and STILL returns eager_ms
    pw0_cached = pool.prewarm_baseline(ref_code)
    assert pw0_cached["cached"] is True
    assert pw0_cached["eager_ms"] == pytest.approx(2.4)
    assert pw0_cached["halo_best_ms"] is None
    assert len(sent_payloads) == 1

    # 3. Prewarm WITH halo_best_code does NOT fast-return since hb is uncached; sends IPC and caches hb_timing
    pw1 = pool.prewarm_baseline(ref_code, halo_best_code=hb_code_1)
    assert len(sent_payloads) == 2
    assert sent_payloads[-1]["halo_best_code"] == hb_code_1
    assert sent_payloads[-1]["cached_halo_best_timing"] is None
    assert pw1["eager_ms"] == pytest.approx(2.4)
    assert pw1["halo_best_ms"] == pytest.approx(0.55)
    assert pw1["halo_best_timing"] == {"median_ms": 0.55, "iters": 15}
    assert pw1["halo_best_error"] is None

    # 4. Repeat prewarm with same halo_best_code hits BOTH caches (no IPC)
    pw1_cached = pool.prewarm_baseline(ref_code, halo_best_code=hb_code_1)
    assert len(sent_payloads) == 2
    assert pw1_cached["cached"] is True
    assert pw1_cached["eager_ms"] == pytest.approx(2.4)
    assert pw1_cached["halo_best_ms"] == pytest.approx(0.55)
    assert pw1_cached["halo_best_timing"] == {"median_ms": 0.55, "iters": 15}

    # 5. verify_tiered forwards cached_halo_best_timing for hb_code_1 and caches hb_code_2 on miss
    vt1 = pool.verify_tiered(
        reference_code=ref_code,
        candidate_code="class ModelNew: pass",
        halo_best_code=hb_code_1,
        bypass_ast_gate=True,
        max_tier=2,
    )
    assert vt1["passed"] is True
    assert sent_payloads[-1]["halo_best_code"] == hb_code_1
    assert sent_payloads[-1]["cached_halo_best_timing"] == {"median_ms": 0.55, "iters": 15}

    vt2 = pool.verify_tiered(
        reference_code=ref_code,
        candidate_code="class ModelNew: pass",
        halo_best_code=hb_code_2,
        bypass_ast_gate=True,
        max_tier=2,
    )
    assert vt2["passed"] is True
    assert sent_payloads[-1]["halo_best_code"] == hb_code_2
    assert sent_payloads[-1]["cached_halo_best_timing"] is None

    # Subsequent call with hb_code_2 now hits pool._halo_best_cache
    pool.verify_tiered(
        reference_code=ref_code,
        candidate_code="class ModelNew: pass",
        halo_best_code=hb_code_2,
        bypass_ast_gate=True,
        max_tier=2,
    )
    assert sent_payloads[-1]["cached_halo_best_timing"] == {"median_ms": 0.55, "iters": 15}


def test_worker_eval_or_load_halo_best_happy_broken_and_zero_prompt_leakage(tmp_path: Path) -> None:
    class _LinearRef(nn.Module):
        def __init__(self, in_f: int = 8, out_f: int = 4) -> None:
            super().__init__()
            self.linear = nn.Linear(in_f, out_f)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x)

    ref_mod = _LinearRef(8, 4).eval()
    ref_src = "class Model(nn.Module): pass"
    base_inputs = [torch.randn(2, 8, dtype=torch.float32)]
    local_hb: dict[str, dict[str, Any]] = {}

    # 1. Empty / None returns (None, None, False)
    t_none, err_none, cached_none = zv._eval_or_load_halo_best(
        req={},
        ref_src=ref_src,
        ref_mod=ref_mod,
        ref_init_args=[8, 4],
        base_inputs=base_inputs,
        eval_dir=str(tmp_path),
        local_halo_best_timings=local_hb,
        arch_key="SM90",
        device=torch.device("cpu"),
        l2_flush_buf=None,
        l2_flush_mb=160,
        seed=0,
        warmup=1,
        iters=2,
        allow_tf32=True,
        elem_bytes=4,
        max_at_cfg=4,
    )
    assert (t_none, err_none, cached_none) == (None, None, False)

    # 2. Happy path: loads ModelNew, copies ref_mod state_dict, runs benchmark_fn, caches locally
    hb_good_code = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, in_f: int = 8, out_f: int = 4):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
"""
    bench_calls: list[float] = []

    def _fake_bench(
        mod: nn.Module, inputs: list[torch.Tensor], _buf: Any, *, warmup: int, iters: int
    ) -> dict[str, Any]:
        # Verify ref_mod state_dict was copied accurately into hb_mod
        assert torch.allclose(mod.state_dict()["linear.weight"], ref_mod.state_dict()["linear.weight"])
        with torch.no_grad():
            out = mod(*inputs)
            ref_out = ref_mod(*inputs)
            assert torch.allclose(out, ref_out)
        bench_calls.append(0.37123)
        return {"median_ms": 0.37123, "iters": iters}

    hb_t1, hb_e1, hb_c1 = zv._eval_or_load_halo_best(
        req={"halo_best_code": hb_good_code},
        ref_src=ref_src,
        ref_mod=ref_mod,
        ref_init_args=[8, 4],
        base_inputs=base_inputs,
        eval_dir=str(tmp_path),
        local_halo_best_timings=local_hb,
        arch_key="SM90",
        device=torch.device("cpu"),
        l2_flush_buf=None,
        l2_flush_mb=160,
        seed=0,
        warmup=1,
        iters=2,
        allow_tf32=True,
        elem_bytes=4,
        max_at_cfg=4,
        benchmark_fn=_fake_bench,
    )
    assert hb_e1 is None and hb_c1 is False
    assert hb_t1 is not None and hb_t1["median_ms"] == pytest.approx(0.37123)
    assert len(bench_calls) == 1

    # Second call hits worker-local cache without re-running benchmark_fn
    hb_t2, hb_e2, hb_c2 = zv._eval_or_load_halo_best(
        req={"halo_best_code": hb_good_code},
        ref_src=ref_src,
        ref_mod=ref_mod,
        ref_init_args=[8, 4],
        base_inputs=base_inputs,
        eval_dir=str(tmp_path),
        local_halo_best_timings=local_hb,
        arch_key="SM90",
        device=torch.device("cpu"),
        l2_flush_buf=None,
        l2_flush_mb=160,
        seed=0,
        warmup=1,
        iters=2,
        allow_tf32=True,
        elem_bytes=4,
        max_at_cfg=4,
        benchmark_fn=_fake_bench,
    )
    assert hb_e2 is None and hb_c2 is True
    assert hb_t2 is not None and hb_t2["median_ms"] == pytest.approx(0.37123)
    assert len(bench_calls) == 1

    # Explicit cached_halo_best_timing in req takes priority
    hb_t3, hb_e3, hb_c3 = zv._eval_or_load_halo_best(
        req={"halo_best_code": hb_good_code, "cached_halo_best_timing": {"median_ms": 0.41234}},
        ref_src=ref_src,
        ref_mod=ref_mod,
        ref_init_args=[8, 4],
        base_inputs=base_inputs,
        eval_dir=str(tmp_path),
        local_halo_best_timings=local_hb,
        arch_key="SM90",
        device=torch.device("cpu"),
        l2_flush_buf=None,
        l2_flush_mb=160,
        seed=0,
        warmup=1,
        iters=2,
        allow_tf32=True,
        elem_bytes=4,
        max_at_cfg=4,
        benchmark_fn=_fake_bench,
    )
    assert hb_e3 is None and hb_c3 is True
    assert hb_t3 is not None and hb_t3["median_ms"] == pytest.approx(0.41234)

    # 3. Broken halo_best_code returns graceful halo_best_error without raising
    for bad_code, expected_exc in (
        ("def broken(:", "SyntaxError"),
        ("import torch\nclass SomethingElse: pass\n", "AttributeError"),
        (
            "import torch\nclass ModelNew(torch.nn.Module):\n    def __init__(self, *a):\n        raise RuntimeError('hb_boom')\n",
            "RuntimeError",
        ),
    ):
        bt, berr, bcached = zv._eval_or_load_halo_best(
            req={"halo_best_code": bad_code},
            ref_src=ref_src,
            ref_mod=ref_mod,
            ref_init_args=[8, 4],
            base_inputs=base_inputs,
            eval_dir=str(tmp_path),
            local_halo_best_timings=local_hb,
            arch_key="SM90",
            device=torch.device("cpu"),
            l2_flush_buf=None,
            l2_flush_mb=160,
            seed=0,
            warmup=1,
            iters=2,
            allow_tf32=True,
            elem_bytes=4,
            max_at_cfg=4,
            benchmark_fn=_fake_bench,
        )
        assert bt is None and bcached is False
        assert berr is not None and expected_exc in berr

    # 4. Critical isolation check: privileged feedback MUST NEVER leak halo_best timing or error
    tiered_rcpt = {
        "passed": True,
        "tier0": {"passed": True},
        "tier1": {"passed": True, "case_reports": [{"case": "canonical", "passed": True, "rel_l2": 1e-4}]},
        "tier2": {"passed": True, "cand_median_ms": 0.60, "baseline_median_ms": 0.90},
        "halo_best_ms": 0.37123,
        "halo_best_timing": {"median_ms": 0.37123},
        "halo_best_error": "RuntimeError: secret_oracle_err",
    }
    fb = zv._build_tiered_privileged_feedback(
        target_arch="SM90",
        tiered_receipt=tiered_rcpt,
        compile_timing={"median_ms": 0.90},
        eager_timing={"median_ms": 2.40},
    )
    assert "halo_best" not in fb.lower()
    assert "0.3712" not in fb
    assert "secret_oracle_err" not in fb

    # Also verify HaloBenchmarkTarget defaults and to_cli_request() forwarding
    all_targets = build_halo_unfused_targets()
    assert len(all_targets) == 16
    for tgt in all_targets.values():
        assert tgt.halo_best_code is None
        assert tgt.halo_best_label is None
        req_dict = tgt.to_cli_request(target_arch="SM90")
        assert req_dict["halo_best_code"] is None
        assert req_dict["halo_best_label"] is None

    sample_tgt = next(iter(all_targets.values()))
    oracle_tgt = dc_replace(sample_tgt, halo_best_code=hb_good_code, halo_best_label="halo_triton_v1")
    oracle_req = oracle_tgt.to_cli_request(target_arch="SM90")
    assert oracle_req["halo_best_code"] == hb_good_code
    assert oracle_req["halo_best_label"] == "halo_triton_v1"


def test_gpu_clock_ramp_warmup_runs_only_when_baseline_cached(monkeypatch: pytest.MonkeyPatch):
    """Regression test for CAV-SM120-CACHED-PSTATE-CONFOUND: clock-ramp warmup runs when
    ``baseline_cached=True`` on CUDA and is skipped when ``baseline_cached=False``."""
    # 1. Direct helper test with monkeypatched CUDA + matmul timer.
    sync_calls: list[object] = []
    ones_calls: list[tuple[tuple[int, ...], object, torch.dtype]] = []
    real_ones = torch.ones
    clock = [0.0]

    def fake_sync(device=None):
        sync_calls.append(device)
        clock[0] += 0.04  # advance 40 ms per sync so loop terminates after 2 iterations (~80 ms)

    def fake_ones(size, *, device=None, dtype=None, **kwargs):
        ones_calls.append((tuple(size), device, dtype))
        return real_ones((16, 16), device="cpu", dtype=torch.float32)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", fake_sync)
    monkeypatch.setattr(zv.torch, "ones", fake_ones)
    monkeypatch.setattr(zv.time, "perf_counter", lambda: clock[0])

    # baseline_cached=False -> skipped completely (0 syncs, 0 allocs).
    assert zv.gpu_clock_ramp_warmup(baseline_cached=False, device="cuda") is False
    assert sync_calls == []
    assert ones_calls == []

    # baseline_cached=True on CUDA -> runs 4096x4096 matmul loop and synchronizes the exact target device.
    assert zv.gpu_clock_ramp_warmup(baseline_cached=True, device="cuda:1", duration_ms=75.0) is True
    assert len(ones_calls) == 2
    assert ones_calls[0][0] == (4096, 4096)
    assert len(sync_calls) >= 2
    assert all(d == torch.device("cuda:1") for d in sync_calls)

    # Non-CUDA device -> skipped cleanly.
    sync_calls.clear()
    ones_calls.clear()
    assert zv.gpu_clock_ramp_warmup(baseline_cached=True, device="cpu") is False
    assert sync_calls == []
    assert ones_calls == []

    # CUDA unavailable -> skipped cleanly.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert zv.gpu_clock_ramp_warmup(baseline_cached=True, device="cuda") is False
    assert sync_calls == []

    # 2. Tier-2 timing hook test: warmup invoked iff baseline_cached=True (or cached_baseline_ms is set).
    ramp_calls: list[tuple[bool, object]] = []

    def spy_ramp(*, baseline_cached: bool, device=None, duration_ms: float = 75.0) -> bool:
        ramp_calls.append((baseline_cached, device))
        return baseline_cached

    monkeypatch.setattr(zv, "gpu_clock_ramp_warmup", spy_ramp)
    x = torch.randn(4, 8)

    def fn(t):
        return t * 2.0

    # baseline_cached=False -> clock-ramp helper NOT called.
    zv.run_tier2_paired_timing_and_hbm(
        fn,
        [x],
        ref_fn=fn,
        warmup=1,
        iters=2,
        cached_baseline_ms=None,
        baseline_cached=False,
        require_cuda=False,
        check_zero_recompile=False,
    )
    assert ramp_calls == []

    # baseline_cached=True -> clock-ramp helper called before candidate timing.
    zv.run_tier2_paired_timing_and_hbm(
        fn,
        [x],
        ref_fn=fn,
        warmup=1,
        iters=2,
        cached_baseline_ms=0.25,
        baseline_cached=True,
        require_cuda=False,
        check_zero_recompile=False,
    )
    assert len(ramp_calls) == 1
    assert ramp_calls[0][0] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
