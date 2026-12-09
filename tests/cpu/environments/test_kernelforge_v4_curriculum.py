#!/usr/bin/env python
"""CPU tests for KernelForge V4 10-family curriculum, 50/50 fp32/bf16 dtype mix,
AST speed/non-truncation traps (do_not_specialize, triton.Config dict keys, duplicate params),
Section-3 prefix contracts, and float32-aware SMEM autotune config capping."""

from __future__ import annotations

import pytest
import torch

from halo.environments.tasks.kernelforge.search_space import (
    DAG_FAMILIES,
    build_op_dag,
    build_prescriber_coder_prefix,
    validate_kernel_ast,
    validate_strategist_plan,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    _infer_elem_bytes,
    cap_autotune_configs,
    iter_five_verified_cases,
    runtime_cap_autotune_configs,
)

V4_NEW_FAMILIES = (
    "swizzled_gemm_residual_epilogue",
    "fused_spatial_groupnorm_silu_res",
    "online_temperature_softmax_ce_label_smooth",
    "multi_branch_transcendental_fuse",
)

BASE_VALID_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=3),
    ],
    key=["M"],
)
@triton.jit(do_not_specialize=["M"])
def _v4_kernel(x_ptr, out_ptr, M, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val * 2.0, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        M = x.shape[0]
        out = torch.empty_like(x)
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
        _v4_kernel[grid](x, out, M)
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


def test_v4_ten_families_cpu_execution_fp32_bf16_and_five_cases():
    """All 10 Op-DAG families instantiate, run cleanly on CPU in fp32 & bf16, and pass 5-case streaming."""
    assert len(DAG_FAMILIES) == 10
    for fam in V4_NEW_FAMILIES:
        assert fam in DAG_FAMILIES

    for fam in DAG_FAMILIES:
        for dtype in ("float32", "bfloat16"):
            prob = build_op_dag(seed=1007, target_arch="SM90", family=fam, dtype=dtype, scale_profile="small")
            assert prob.min_bytes_moved > 0 and prob.flops > 0
            assert validate_strategist_plan(prob.recommended_plan).valid
            assert validate_strategist_plan(
                build_op_dag(
                    seed=1007, target_arch="SM89", family=fam, dtype=dtype, scale_profile="small"
                ).recommended_plan
            ).valid

            model, inputs, out = _exec_op_dag_on_cpu(prob)
            out_tensors = list(out) if isinstance(out, tuple) else [out]
            assert out_tensors
            for t in out_tensors:
                assert isinstance(t, torch.Tensor)
                assert torch.isfinite(t).all()
                assert float(t.float().abs().max().item()) > 0.0

            # Verify all 4 new families return a single float tensor and run all 5 verifier cases cleanly
            if fam in V4_NEW_FAMILIES:
                assert isinstance(out, torch.Tensor) and out.is_floating_point()
                cases_seen = 0
                for _, case_inputs in iter_five_verified_cases(model, inputs, seed=1007):
                    case_out = model(*case_inputs)
                    assert isinstance(case_out, torch.Tensor) and torch.isfinite(case_out).all()
                    cases_seen += 1
                assert cases_seen == 5


def test_swizzled_gemm_cycles_all_epilogues_and_shape_modes():
    """Verify swizzled_gemm_residual_epilogue covers all 3 epilogues and all 4 shape modes cleanly on CPU."""
    seen_epilogues: set[str] = set()
    seen_shape_modes: set[str] = set()
    for seed in range(1000, 1012):
        prob = build_op_dag(
            seed=seed,
            target_arch="SM90",
            family="swizzled_gemm_residual_epilogue",
            dtype="float32",
            scale_profile="small",
        )
        assert prob.bottleneck_class == "grouped_gemm_epilogue"
        assert prob.recommended_plan.uses_tl_dot is True
        seen_epilogues.add(prob.shape_params["epilogue"])
        seen_shape_modes.add(prob.shape_params["shape_mode"])
        _, _, out = _exec_op_dag_on_cpu(prob)
        assert isinstance(out, torch.Tensor) and torch.isfinite(out).all()

    assert seen_epilogues == {"new_gelu_res", "mish_clamp_res", "clamp_leaky_relu_res"}
    assert seen_shape_modes == {"2d_standard", "3d_batched", "large_k_splitk", "2d_linear_t"}


def test_v4_fifty_fifty_dtype_and_zero_train_eval_overlap():
    """Verify ~50/50 fp32/bf16 mix across train & eval and 0% spec/shape overlap across all 10 families."""

    def _spec_key(p):
        params_no_split = tuple(sorted((k, v) for k, v in p.shape_params.items() if k != "split"))
        return (p.family, params_no_split, p.dtype)

    def _shape_key(p):
        dims = {
            k: v
            for k, v in p.shape_params.items()
            if k in ("B", "V", "S", "D", "K", "M", "H", "W", "C", "G", "N_tok", "n_segs", "H_q", "N")
        }
        return (p.family, tuple(sorted(dims.items())))

    train_probs = [build_op_dag(seed=s, target_arch="SM90", scale_profile="bench") for s in range(1000, 1600)]
    eval_probs_hi = [build_op_dag(seed=s, target_arch="SM90", scale_profile="bench") for s in range(20000, 20060)]
    eval_probs_lo = [build_op_dag(seed=s, target_arch="SM90", scale_profile="bench") for s in range(0, 60)]

    # Overall and per-family ~50/50 float32/bfloat16 ratio
    for label, probs in (("train", train_probs), ("eval_hi", eval_probs_hi), ("eval_lo", eval_probs_lo)):
        fp32_frac = sum(1 for p in probs if p.dtype == "float32") / len(probs)
        assert 0.45 <= fp32_frac <= 0.55, f"{label} fp32_frac={fp32_frac:.3f}"
        for fam in DAG_FAMILIES:
            fam_probs = [p for p in probs if p.family == fam]
            assert fam_probs, f"{label} missing family {fam}"
            fam_fp32 = sum(1 for p in fam_probs if p.dtype == "float32") / len(fam_probs)
            assert 0.40 <= fam_fp32 <= 0.60, f"{label}/{fam} fp32_frac={fam_fp32:.3f}"

    # 0% exact-spec and structural shape overlap between train and both eval seed ranges
    train_specs = {_spec_key(p) for p in train_probs}
    train_shapes = {_shape_key(p) for p in train_probs}
    for eval_probs in (eval_probs_hi, eval_probs_lo):
        eval_specs = {_spec_key(p) for p in eval_probs}
        eval_shapes = {_shape_key(p) for p in eval_probs}
        assert train_specs.isdisjoint(eval_specs)
        assert train_shapes.isdisjoint(eval_shapes)


def test_v4_ast_traps_triton_config_duplicate_params_and_do_not_specialize():
    """Verify validate_kernel_ast catches Trap 1 & Trap 2 antipatterns while passing clean Triton code."""
    # Valid baseline with triton.Config({'BLOCK_M': 64}, num_warps=4, num_stages=3) and do_not_specialize=['M']
    ok_res = validate_kernel_ast(BASE_VALID_KERNEL, target_arch="SM90")
    assert ok_res.passed and not ok_res.violations

    # Trap 2a: num_warps / num_stages / key / num_ctas placed inside first dict of triton.Config(...)
    for bad_key, bad_val in (
        ("num_warps", "4"),
        ("num_stages", "3"),
        ("key", '["M"]'),
        ("num_ctas", "1"),
    ):
        bad_cfg_src = BASE_VALID_KERNEL.replace(
            'triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=3)',
            f'triton.Config({{"BLOCK_M": 64, "{bad_key}": {bad_val}}})',
        )
        res = validate_kernel_ast(bad_cfg_src, target_arch="SM90")
        assert not res.passed, f"Expected violation for triton.Config dict key {bad_key!r}"
        assert any(bad_key in v and "triton.Config" in v for v in res.violations)

    # Trap 2b: Duplicate parameter names caught immediately by compile() with SyntaxError hint
    dup_param_src = BASE_VALID_KERNEL.replace(
        "def _v4_kernel(x_ptr, out_ptr, M, BLOCK_M: tl.constexpr):",
        "def _v4_kernel(x_ptr, out_ptr, M, M, BLOCK_M: tl.constexpr):",
    )
    res_dup = validate_kernel_ast(dup_param_src, target_arch="SM90")
    assert not res_dup.passed
    assert any("SyntaxError" in v and "duplicate argument" in v for v in res_dup.violations)

    # Trap 1: do_not_specialize containing 1D elementwise n/numel/n_elements or H/head_dim/hidden_size
    for bad_dns in ("n", "numel", "n_elements", "H", "head_dim", "hidden_size"):
        bad_dns_src = BASE_VALID_KERNEL.replace(
            '@triton.jit(do_not_specialize=["M"])',
            f'@triton.jit(do_not_specialize=["{bad_dns}"])',
        )
        res_dns = validate_kernel_ast(bad_dns_src, target_arch="SM90")
        assert not res_dns.passed, f"Expected violation for do_not_specialize=[{bad_dns!r}]"
        assert any("do_not_specialize" in v and "ld.global.v4" in v for v in res_dns.violations)

    # Prefix carries updated Section-3 Rule #2 and Rule #11
    prob = build_op_dag(seed=1001, target_arch="SM90", family="swizzled_gemm_residual_epilogue", scale_profile="small")
    prefix = build_prescriber_coder_prefix(prob)
    assert "NEVER put 1D elementwise `n`/`numel`, inner dimension `N`/`K`/`D`, `H`" in prefix
    assert "preserves Triton `% 16 == 0` proofs for `ld.global.v4`" in prefix
    assert (
        "ALWAYS add `bias` to the matmul accumulator BEFORE applying nonlinear activations/clamps/residuals" in prefix
    )


def test_v4_smem_capper_prunes_fp32_oversized_configs():
    """Trap 3: cap_autotune_configs(..., elem_bytes=4) prunes 128x128x64 num_stages=4 (262KB > 233KB) on SM90."""
    gemm_src = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _fp32_gemm(a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    acc = tl.dot(tl.load(a_ptr), tl.load(b_ptr), input_precision="ieee")
    tl.store(c_ptr, acc)

class ModelNew(nn.Module):
    def forward(self, a, b):
        _fp32_gemm[(1,)](a, b, a, 64, 64, 32)
        return a
"""
    # Default elem_bytes=2 (bf16/fp16): 128x128x64x4*2 = 131,072B <= 233,472B -> both configs kept
    _, rep_bf16 = cap_autotune_configs(gemm_src, target_arch="SM90", max_configs=4, elem_bytes=2)
    assert rep_bf16.kept_configs == 2 and rep_bf16.dropped_invalid_configs == 0

    # elem_bytes=4 (fp32): 128x128x64x4*4 = 262,144B > 233,472B -> oversized pruned, 64x64x32x3 kept!
    capped_fp32, rep_fp32 = cap_autotune_configs(gemm_src, target_arch="SM90", max_configs=4, elem_bytes=4)
    assert rep_fp32.was_capped is True
    assert rep_fp32.dropped_invalid_configs == 1
    assert rep_fp32.kept_configs == 1
    assert any("262144B" in r for r in rep_fp32.dropped_reasons)
    assert "'BLOCK_M': 64" in capped_fp32 or '"BLOCK_M": 64' in capped_fp32
    assert "128" not in capped_fp32

    # Runtime capper respects elem_bytes=4 identically
    class _Cfg:
        def __init__(self, kwargs, num_warps, num_stages):
            self.kwargs = kwargs
            self.num_warps = num_warps
            self.num_stages = num_stages

    cfgs = [
        _Cfg({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, 8, 4),
        _Cfg({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, 4, 3),
    ]
    kept_rt = runtime_cap_autotune_configs(cfgs, max_configs=4, target_arch="SM90", uses_tl_dot=True, elem_bytes=4)
    assert len(kept_rt) == 1 and kept_rt[0].kwargs["BLOCK_M"] == 64

    # Element-byte inference helper distinguishes fp32 (4) vs bf16 (2)
    assert _infer_elem_bytes(base_inputs=[torch.zeros(4, dtype=torch.float32)]) == 4
    assert _infer_elem_bytes(base_inputs=[torch.zeros(4, dtype=torch.bfloat16)]) == 2
    assert _infer_elem_bytes("x = torch.randn(4, dtype=torch.float32)") == 4
    assert _infer_elem_bytes("x = torch.randn(4, dtype=torch.bfloat16)") == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
