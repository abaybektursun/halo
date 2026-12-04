#!/usr/bin/env python
"""CPU tests for KernelForge V5 Curriculum, Verifier timeout, Prefix invariants, and Static AST Guardrails."""

from __future__ import annotations

import inspect
import json
import pathlib
import time

import pytest
import torch

from halo.environments.tasks.kernelforge.environment import KernelForgeEnvironment, extract_python_source
from halo.environments.tasks.kernelforge.search_space import (
    DAG_FAMILIES,
    LayoutFamily,
    build_op_dag,
    build_prescriber_coder_prefix,
    validate_kernel_ast,
    validate_strategist_plan,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    CUDAZygotePool,
    iter_five_verified_cases,
)

BASE_V5_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["M"])
def _v5_kernel(x_ptr, out_ptr, M, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(K):
        acc += tl.load(x_ptr + offs + k, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, acc, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        M = x.shape[0]
        out = torch.empty_like(x)
        _v5_kernel[(triton.cdiv(M, 64),)](x, out, M, K=4, BLOCK=64)
        return out
"""


def _exec_op_dag_on_cpu(prob) -> tuple[torch.nn.Module, list[object], object]:
    cpu_code = prob.reference_code.replace('device="cuda"', 'device="cpu"')
    ns: dict[str, object] = {}
    exec(cpu_code, ns)  # noqa: S102
    model = ns["Model"](*ns["get_init_inputs"]())
    inputs = ns["get_inputs"]()
    out = model(*inputs)
    return model, inputs, out


def _spec_key(prob):
    params = tuple(sorted((k, v) for k, v in prob.shape_params.items() if k != "split"))
    return (prob.family, params, prob.dtype)


def _shape_key(prob):
    dims = {
        k: v
        for k, v in prob.shape_params.items()
        if k in ("B", "V", "S", "D", "K", "M", "H", "W", "C", "G", "N_tok", "n_segs", "H_q", "N")
    }
    return (prob.family, tuple(sorted(dims.items())))


def test_v5_swizzled_gemm_nn_linear_fp32_bf16_and_five_cases():
    """50% of 2d_linear_t train seeds use real nn.Linear(bias=True) and run all 5 cases cleanly in fp32 & bf16."""
    # Check sequential round-robin V5 train seeds (202600..203199) cover all 4 shape modes & ~50% nn.Linear on 2d_linear_t
    v5_train_sw = [
        build_op_dag(seed=s, target_arch="SM90", scale_profile="bench")
        for s in range(202600, 203200)
        if DAG_FAMILIES[s % len(DAG_FAMILIES)] == "swizzled_gemm_residual_epilogue"
    ]
    assert len(v5_train_sw) == 60
    lin2d_train = [p for p in v5_train_sw if p.shape_params["shape_mode"] == "2d_linear_t"]
    nn_lin_train = [p for p in lin2d_train if p.shape_params["use_nn_linear"]]
    raw_lin_train = [p for p in lin2d_train if not p.shape_params["use_nn_linear"]]
    assert len(lin2d_train) == 15
    assert 6 <= len(nn_lin_train) <= 9  # ~50% deterministic parity
    assert len(raw_lin_train) >= 6

    for p in nn_lin_train:
        assert "self.linear = nn.Linear(" in p.reference_code
        assert "bias=True" in p.reference_code
        assert "self.linear(x)" in p.reference_code
        assert "self.weight" not in p.reference_code
        assert "self.bias" not in p.reference_code

    for p in raw_lin_train:
        assert "self.weight =" in p.reference_code
        assert "self.bias =" in p.reference_code
        assert "nn.Linear(" not in p.reference_code

    # Eval split (split="test" and >= 300000) never uses train nn.Linear flag and stays 0% overlapping
    v5_eval_sw = [
        build_op_dag(seed=s, target_arch="SM90", family="swizzled_gemm_residual_epilogue", scale_profile="bench", split="test")
        for s in range(302600, 302640)
    ]
    assert all(p.shape_params["split"] == "eval" and not p.shape_params["use_nn_linear"] for p in v5_eval_sw)

    # Execute nn.Linear variants across all 3 epilogues in BOTH float32 and bfloat16 through all 5 verifier cases
    seen_epilogues: set[str] = set()
    for seed in range(202600, 202760):
        prob_probe = build_op_dag(
            seed=seed,
            target_arch="SM90",
            family="swizzled_gemm_residual_epilogue",
            dtype="float32",
            scale_profile="small",
        )
        if not prob_probe.shape_params["use_nn_linear"]:
            continue
        epi = prob_probe.shape_params["epilogue"]
        if epi in seen_epilogues:
            continue
        seen_epilogues.add(epi)

        for dtype in ("float32", "bfloat16"):
            prob = build_op_dag(
                seed=seed,
                target_arch="SM90",
                family="swizzled_gemm_residual_epilogue",
                dtype=dtype,
                scale_profile="small",
            )
            assert validate_strategist_plan(prob.recommended_plan).valid
            model, inputs, out = _exec_op_dag_on_cpu(prob)
            assert isinstance(model.linear, torch.nn.Linear)
            assert model.linear.bias is not None
            assert isinstance(out, torch.Tensor) and out.dtype == getattr(torch, dtype)
            assert torch.isfinite(out).all() and float(out.float().abs().max().item()) > 0.0

            cases_seen = 0
            for _, case_inputs in iter_five_verified_cases(model, inputs, seed=seed):
                case_out = model(*case_inputs)
                assert isinstance(case_out, torch.Tensor) and torch.isfinite(case_out).all()
                assert case_out.dtype == getattr(torch, dtype)
                cases_seen += 1
            assert cases_seen == 5
        if len(seen_epilogues) == 3:
            break
    assert seen_epilogues == {"new_gelu_res", "mish_clamp_res", "clamp_leaky_relu_res"}


def test_v5_non_pow2_train_diversity_and_zero_eval_overlap():
    """Verify non-pow2 head_dim in RoPE and k_tap=9 in shortconv with 0% train/eval overlap and clean CPU runs."""
    rope_train_dims: set[int] = set()
    rope_eval_dims: set[int] = set()
    for s in range(202600, 202800):
        p_tr = build_op_dag(seed=s, target_arch="SM90", family="fused_rope_qk_norm_scale", scale_profile="bench", split="train")
        p_ev = build_op_dag(seed=s, target_arch="SM90", family="fused_rope_qk_norm_scale", scale_profile="bench", split="test")
        rope_train_dims.add(p_tr.shape_params["D"])
        rope_eval_dims.add(p_ev.shape_params["D"])
        assert validate_strategist_plan(p_tr.recommended_plan).valid
        assert validate_strategist_plan(p_ev.recommended_plan).valid

    assert rope_train_dims == {64, 80, 128, 160, 224, 256}
    assert rope_eval_dims == {96, 192}
    assert rope_train_dims.isdisjoint(rope_eval_dims)
    # Non-pow2 HALF values {40, 80, 112}
    assert {40, 80, 112}.issubset({d // 2 for d in rope_train_dims})

    # Execute a non-pow2 head_dim RoPE problem on CPU in fp32 & bf16 across all 5 cases
    nonpow2_rope_seed = next(
        s
        for s in range(202600, 202700)
        if build_op_dag(seed=s, target_arch="SM90", family="fused_rope_qk_norm_scale", scale_profile="small").shape_params["D"]
        in (40, 80)
    )
    for dtype in ("float32", "bfloat16"):
        prob = build_op_dag(
            seed=nonpow2_rope_seed,
            target_arch="SM90",
            family="fused_rope_qk_norm_scale",
            dtype=dtype,
            scale_profile="small",
        )
        model, inputs, out = _exec_op_dag_on_cpu(prob)
        assert isinstance(out, tuple) and len(out) == 2
        assert all(torch.isfinite(t).all() for t in out)
        cases_seen = 0
        for _, case_inputs in iter_five_verified_cases(model, inputs, seed=nonpow2_rope_seed):
            q_out, k_out = model(*case_inputs)
            assert torch.isfinite(q_out).all() and torch.isfinite(k_out).all()
            cases_seen += 1
        assert cases_seen == 5

    # Shortconv non-pow2 taps [3, 5, 7, 9] vs test [4, 6, 8]
    sc_train_k: set[int] = set()
    sc_eval_k: set[int] = set()
    for s in range(202600, 202750):
        p_tr = build_op_dag(
            seed=s, target_arch="SM90", family="dynamic_shortconv_gated_fuse", scale_profile="bench", split="train"
        )
        p_ev = build_op_dag(
            seed=s, target_arch="SM90", family="dynamic_shortconv_gated_fuse", scale_profile="bench", split="test"
        )
        sc_train_k.add(p_tr.shape_params["K"])
        sc_eval_k.add(p_ev.shape_params["K"])
    assert sc_train_k == {3, 5, 7, 9}
    assert sc_eval_k == {4, 6, 8}
    assert sc_train_k.isdisjoint(sc_eval_k)

    k9_seed = next(
        s
        for s in range(202600, 202700)
        if build_op_dag(
            seed=s, target_arch="SM90", family="dynamic_shortconv_gated_fuse", scale_profile="small"
        ).shape_params["K"]
        == 9
    )
    for dtype in ("float32", "bfloat16"):
        prob = build_op_dag(
            seed=k9_seed, target_arch="SM90", family="dynamic_shortconv_gated_fuse", dtype=dtype, scale_profile="small"
        )
        model, inputs, out = _exec_op_dag_on_cpu(prob)
        assert isinstance(out, torch.Tensor) and torch.isfinite(out).all()
        assert sum(1 for _, ci in iter_five_verified_cases(model, inputs, seed=k9_seed) if torch.isfinite(model(*ci)).all()) == 5


def test_v5_extreme_aspect_wide_row_reduction_shapes():
    """~25% of train seeds in l2_tile_reuse_dual_norm & grouped_segmented_reduction emit wide-row shapes cleanly."""
    for fam, row_key, col_key in (
        ("l2_tile_reuse_dual_norm", "M", "H"),
        ("grouped_segmented_reduction", "N_tok", "D"),
    ):
        train_probs = [
            build_op_dag(seed=s, target_arch="SM90", family=fam, scale_profile="bench", split="train")
            for s in range(202600, 202800)
        ]
        eval_probs = [
            build_op_dag(seed=s, target_arch="SM90", family=fam, scale_profile="bench", split="test")
            for s in range(302600, 302660)
        ]
        wide_train = [p for p in train_probs if p.shape_params[col_key] >= 16384]
        wide_eval = [p for p in eval_probs if p.shape_params[col_key] >= 16384]
        wide_frac = len(wide_train) / len(train_probs)
        assert 0.15 <= wide_frac <= 0.35, f"{fam} wide_frac={wide_frac:.3f}"
        assert len(wide_eval) == 0

        assert {p.shape_params[row_key] for p in wide_train}.issubset({12, 24, 36})
        assert {p.shape_params[col_key] for p in wide_train}.issubset({16384, 32768, 49152})
        for wp in wide_train:
            assert wp.recommended_plan.tile_budget.block_size == 4096
            assert wp.recommended_plan.layout_family == LayoutFamily.SPLIT_K_REDUCTION.value
            assert validate_strategist_plan(wp.recommended_plan).valid
            assert validate_strategist_plan(
                build_op_dag(seed=wp.seed, target_arch="SM89", family=fam, scale_profile="bench", split="train").recommended_plan
            ).valid

        # Verify bench wide-row executes cleanly & fast on CPU, and small wide-row passes all 5 verifier cases in fp32 & bf16
        t0 = time.perf_counter()
        _, _, bench_out = _exec_op_dag_on_cpu(wide_train[0])
        assert isinstance(bench_out, torch.Tensor) and torch.isfinite(bench_out).all()
        assert (time.perf_counter() - t0) < 2.0

        small_wide_seed = next(
            s
            for s in range(202600, 202700)
            if build_op_dag(seed=s, target_arch="SM90", family=fam, scale_profile="small").shape_params[col_key] >= 1024
        )
        for dtype in ("float32", "bfloat16"):
            sp = build_op_dag(seed=small_wide_seed, target_arch="SM90", family=fam, dtype=dtype, scale_profile="small")
            model, inputs, out = _exec_op_dag_on_cpu(sp)
            assert isinstance(out, torch.Tensor) and torch.isfinite(out).all()
            cases_ok = sum(
                1 for _, ci in iter_five_verified_cases(model, inputs, seed=small_wide_seed) if torch.isfinite(model(*ci)).all()
            )
            assert cases_ok == 5


def test_v5_zero_overlap_train_vs_eval_v3_ring2_and_ring1():
    """Verify 0% spec and shape overlap between V5 train (202600..203199) and eval (302600..302659, V3 0..59, Ring-1)."""
    train_v5 = [build_op_dag(seed=s, target_arch="SM90", scale_profile="bench") for s in range(202600, 203200)]
    eval_v5 = [build_op_dag(seed=s, target_arch="SM90", scale_profile="bench") for s in range(302600, 302660)]
    eval_v3 = [build_op_dag(seed=s, target_arch="SM90", scale_profile="bench") for s in range(0, 60)]
    eval_test = [build_op_dag(seed=s, target_arch="SM90", scale_profile="bench", split="test") for s in range(202600, 202660)]

    assert all(p.shape_params["split"] == "train" for p in train_v5)
    assert all(p.shape_params["split"] == "eval" for p in eval_v5 + eval_v3 + eval_test)

    train_specs = {_spec_key(p) for p in train_v5}
    train_shapes = {_shape_key(p) for p in train_v5}
    for eval_probs in (eval_v5, eval_v3, eval_test):
        assert train_specs.isdisjoint({_spec_key(p) for p in eval_probs})
        assert train_shapes.isdisjoint({_shape_key(p) for p in eval_probs})

    ring1_path = pathlib.Path("/home/ubuntu/halo-scratch/kf_suites_v4/ring1_kernelbench_eval.jsonl")
    if ring1_path.exists():
        ring1_rows = [json.loads(line) for line in ring1_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ring1_refs = {row["reference_code"].strip() for row in ring1_rows}
        assert {p.reference_code.strip() for p in train_v5}.isdisjoint(ring1_refs)


def test_v5_ast_guardrails_and_zero_false_positives():
    """Verify all 4 V5 AST guardrails catch invalid patterns and have 0 false positives on 183 verified replay kernels."""
    # Baseline passes cleanly
    base_res = validate_kernel_ast(BASE_V5_KERNEL, target_arch="SM90")
    assert base_res.passed and not base_res.violations

    # 1. Nested def inside @triton.jit rejected
    nested_def_src = BASE_V5_KERNEL.replace(
        "    acc = tl.zeros((BLOCK,), dtype=tl.float32)",
        "    def _helper(v):\n        return v * 2.0\n    acc = _helper(tl.zeros((BLOCK,), dtype=tl.float32))",
    )
    res_nested = validate_kernel_ast(nested_def_src, target_arch="SM90")
    assert not res_nested.passed
    assert any("Nested def '_helper'" in v and "@triton.jit" in v for v in res_nested.violations)

    # 2. tl.static_range with non-constexpr kernel parameter rejected (bound & step)
    non_ce_bound = BASE_V5_KERNEL.replace("K: tl.constexpr, ", "K, ")
    res_sr_bound = validate_kernel_ast(non_ce_bound, target_arch="SM90")
    assert not res_sr_bound.passed
    assert any("tl.static_range()" in v and "'K'" in v and "tl.constexpr" in v for v in res_sr_bound.violations)

    non_ce_step = BASE_V5_KERNEL.replace(
        "def _v5_kernel(x_ptr, out_ptr, M, K: tl.constexpr, BLOCK: tl.constexpr):",
        "def _v5_kernel(x_ptr, out_ptr, M, K: tl.constexpr, STEP, BLOCK: tl.constexpr):",
    ).replace(
        "for k in tl.static_range(K):",
        "for k in tl.static_range(0, K, STEP):",
    )
    res_sr_step = validate_kernel_ast(non_ce_step, target_arch="SM90")
    assert not res_sr_step.passed
    assert any("tl.static_range()" in v and "'STEP'" in v for v in res_sr_step.violations)

    # 3. tl.arange(0, C) with non-pow2 positive integer literal rejected; pow2 passes
    for bad_c in (6, 48, 80):
        bad_arange = BASE_V5_KERNEL.replace("tl.arange(0, BLOCK)", f"tl.arange(0, {bad_c})")
        res_ar = validate_kernel_ast(bad_arange, target_arch="SM90")
        assert not res_ar.passed, f"Expected rejection for tl.arange(0, {bad_c})"
        assert any("triton.next_power_of_2(dim)" in v and "mask = offs < dim" in v for v in res_ar.violations)

    ok_pow2_arange = BASE_V5_KERNEL.replace("tl.arange(0, BLOCK)", "tl.arange(0, 64)")
    assert validate_kernel_ast(ok_pow2_arange, target_arch="SM90").passed

    # 4. ModelNew nn.Linear(bias=True) without reading .bias in forward() rejected; bias=False or reading .bias passes
    linear_missing_bias = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _lin_k(x_ptr, w_ptr, out_ptr, M, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=offs < M, other=0.0), mask=offs < M)

class ModelNew(nn.Module):
    def __init__(self, in_f=64, out_f=64):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=True)

    def forward(self, x):
        out = torch.empty_like(x)
        _lin_k[(1,)](x, self.linear.weight, out, x.shape[0], BLOCK=64)
        return out
"""
    res_no_bias = validate_kernel_ast(linear_missing_bias, target_arch="SM90")
    assert not res_no_bias.passed
    assert any(
        "ModelNew instantiates nn.Linear(bias=True) without reading .bias in forward()" in v
        for v in res_no_bias.violations
    )

    # Implicit default bias=True also rejected when .bias is never read
    linear_default_bias = linear_missing_bias.replace("nn.Linear(in_f, out_f, bias=True)", "nn.Linear(in_f, out_f)")
    res_def_bias = validate_kernel_ast(linear_default_bias, target_arch="SM90")
    assert not res_def_bias.passed
    assert any("nn.Linear(bias=True)" in v for v in res_def_bias.violations)

    # Reading self.linear.bias in forward() passes cleanly
    linear_with_bias = linear_missing_bias.replace(
        "def _lin_k(x_ptr, w_ptr, out_ptr, M, BLOCK: tl.constexpr):",
        "def _lin_k(x_ptr, w_ptr, b_ptr, out_ptr, M, BLOCK: tl.constexpr):",
    ).replace(
        "_lin_k[(1,)](x, self.linear.weight, out, x.shape[0], BLOCK=64)",
        "_lin_k[(1,)](x, self.linear.weight, self.linear.bias, out, x.shape[0], BLOCK=64)",
    )
    assert validate_kernel_ast(linear_with_bias, target_arch="SM90").passed

    # Explicit bias=False (keyword or 3rd positional arg) passes cleanly without reading .bias
    linear_bias_false_kw = linear_missing_bias.replace("bias=True", "bias=False")
    assert validate_kernel_ast(linear_bias_false_kw, target_arch="SM90").passed
    linear_bias_false_pos = linear_missing_bias.replace("nn.Linear(in_f, out_f, bias=True)", "nn.Linear(in_f, out_f, False)")
    assert validate_kernel_ast(linear_bias_false_pos, target_arch="SM90").passed

    # Critical zero-false-positive gate on all 183 verified passing replay kernels
    replay_path = pathlib.Path("/home/ubuntu/halo-scratch/kf_suites_v4/v42_onpolicy_replay_seed.jsonl")
    if replay_path.exists():
        rows = [json.loads(line) for line in replay_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 183
        failures = []
        for row in rows:
            code = extract_python_source(row["messages"][-1]["content"])
            assert code is not None
            res = validate_kernel_ast(code, target_arch="SM90")
            if not res.passed:
                failures.append((row["id"], res.violations))
        assert not failures, f"False positives on replay kernels: {failures[:5]}"


def test_v5_prefix_invariants_and_verifier_timeout_default():
    """Verify V5 concise prefix Rules 8/12/13 and default eval_timeout_s == 40.0."""
    prob = build_op_dag(seed=202604, target_arch="SM90", family="fused_rope_qk_norm_scale", scale_profile="small")
    prefix = build_prescriber_coder_prefix(prob)

    # Rule 8 non-pow2 mandate
    assert "BLOCK = triton.next_power_of_2(dim)" in prefix
    assert "mask = offs < dim" in prefix
    # Rule 12 IEEE-754 masked reduction safety & exact transcendentals
    assert "tl.where(mask, term, 0.0)" in prefix
    assert "0.0 * (-inf) = NaN" in prefix
    assert "softplus(x) = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))" in prefix
    assert "mish(x) = x * tanh(softplus(x))" in prefix
    assert "gelu_tanh(x) = 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))" in prefix
    # Rule 13 CTA occupancy & wide-row / large-K split-reduction
    assert "grid >= 2 * SMs" in prefix
    assert "SPLIT_K" in prefix
    assert "BLOCK=4096, num_warps=8..16" in prefix

    # Verifier default eval_timeout_s == 40.0 on both CUDAZygotePool and KernelForgeEnvironment
    pool_sig = inspect.signature(CUDAZygotePool.__init__)
    assert pool_sig.parameters["eval_timeout_s"].default == 40.0
    env_sig = inspect.signature(KernelForgeEnvironment.__init__)
    assert env_sig.parameters["eval_timeout_s"].default == 40.0
    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=lambda _: {})
    try:
        assert env.eval_timeout_s == 40.0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
