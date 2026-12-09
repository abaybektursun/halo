#!/usr/bin/env python
"""CPU tests for KernelForge V3 Verifier VRAM OOM fixes, anti-hack AST/runtime hardening,
Triton 3.x API contracts (tl.Config & fp32 tl.dot IEEE), and seed-parameterized disjoint Op-DAG diversity."""

from __future__ import annotations

import ast
import inspect
import math

import pytest
import torch

from halo.environments.tasks.kernelforge import zygote_verifier as zv
from halo.environments.tasks.kernelforge.search_space import (
    DAG_FAMILIES,
    build_op_dag,
    build_prescriber_coder_prefix,
    generate_op_dag_problem,
    validate_kernel_ast,
    validate_strategist_plan,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    _eval_static_config_node,
    benchmark_l2_flushed_events,
    check_tensor_parity,
    enforce_compiled_kernel_execution,
    iter_five_verified_cases,
)

CLEAN_KERNEL_WITH_SAFE_HELPERS = """import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=2),
    ],
    key=["N"],
)
@triton.jit
def _v3_clean_kernel(x_ptr, out_ptr, N, scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val * scale, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        scratch = torch.zeros((1,), device=x.device, dtype=x.dtype)
        idx = torch.arange(0, 1, device=x.device)
        _ = torch.cat([scratch, scratch], dim=0)
        scale = math.exp(-0.5) + (0.0 if idx.numel() else 0.0)
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _v3_clean_kernel[grid](x, out, n, scale)
        return out
"""


def _exact_fp64_parity_metrics(c: torch.Tensor, r: torch.Tensor) -> tuple[float, float]:
    cf = c.to(torch.float64).reshape(-1)
    rf = r.to(torch.float64).reshape(-1)
    diff = (cf - rf).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = max(float(torch.linalg.vector_norm(rf).item()), 1e-12)
    rel_l2 = float(torch.linalg.vector_norm(diff).item()) / denom
    return max_abs, rel_l2


def test_chunked_check_tensor_parity_exactness_and_zero_fp64_alloc(monkeypatch):
    """Verify check_tensor_parity avoids full-tensor fp64 allocations and matches exact norms across chunking."""

    # Forbid any call to Tensor.double() during check_tensor_parity.
    def _forbid_double(self, *args, **kwargs):
        raise AssertionError("check_tensor_parity must NEVER allocate fp64 tensor copies via .double()")

    monkeypatch.setattr(torch.Tensor, "double", _forbid_double)

    # 1. Small fp32 & bf16 exactness
    g = torch.Generator().manual_seed(42)
    ref_fp32 = torch.randn((128, 256), dtype=torch.float32, generator=g)
    cand_fp32 = ref_fp32 + 1e-5 * torch.randn((128, 256), dtype=torch.float32, generator=g)
    exp_abs, exp_rel = _exact_fp64_parity_metrics(cand_fp32, ref_fp32)
    ok, max_abs, rel_l2, nan_inf, err = check_tensor_parity(cand_fp32, ref_fp32)
    assert ok and not nan_inf and err == ""
    assert max_abs == pytest.approx(exp_abs, rel=1e-4, abs=1e-6)
    assert rel_l2 == pytest.approx(exp_rel, rel=1e-4, abs=1e-6)

    ref_bf16 = ref_fp32.to(torch.bfloat16)
    cand_bf16 = (ref_fp32 + 2e-3 * torch.randn((128, 256), dtype=torch.float32, generator=g)).to(torch.bfloat16)
    exp_abs_bf, exp_rel_bf = _exact_fp64_parity_metrics(cand_bf16, ref_bf16)
    ok_bf, max_abs_bf, rel_l2_bf, nan_inf_bf, _ = check_tensor_parity(cand_bf16, ref_bf16)
    assert ok_bf and not nan_inf_bf
    assert max_abs_bf == pytest.approx(exp_abs_bf, rel=1e-4, abs=1e-5)
    assert rel_l2_bf == pytest.approx(exp_rel_bf, rel=1e-4, abs=1e-5)

    # 2. Huge tensor (> 16M elements) exercises real 8M-element flat chunking path on CPU
    large_n = 17_000_000
    ref_large = torch.linspace(-2.0, 2.0, large_n, dtype=torch.float32)
    cand_large = ref_large + 2e-5
    ok_lg, max_abs_lg, rel_l2_lg, nan_inf_lg, err_lg = check_tensor_parity(cand_large, ref_large)
    assert ok_lg and not nan_inf_lg and err_lg == ""
    assert max_abs_lg == pytest.approx(2e-5, rel=1e-2, abs=1e-6)
    # Exact analytical rel_l2 for constant delta=2e-5 over uniform[-2, 2] (rms = 2 / sqrt(3))
    expected_rel_large = 2e-5 / (2.0 / math.sqrt(3.0))
    assert rel_l2_lg == pytest.approx(expected_rel_large, rel=2e-2)

    # 3. Non-contiguous chunked path (verified with lower chunk threshold to test strided slicing)
    monkeypatch.setattr(zv, "_PARITY_CHUNK_THRESHOLD", 4096)
    monkeypatch.setattr(zv, "_PARITY_CHUNK_SIZE", 1024)
    padded_ref = torch.randn((64, 150), dtype=torch.float32, generator=g)
    padded_cand = padded_ref.clone()
    padded_cand[:, :128] += 5e-5
    nc_ref = padded_ref[:, :128]
    nc_cand = padded_cand[:, :128]
    assert not nc_ref.is_contiguous() and not nc_cand.is_contiguous()
    exp_abs_nc, exp_rel_nc = _exact_fp64_parity_metrics(nc_cand, nc_ref)
    ok_nc, abs_nc, rel_nc, nan_nc, _ = check_tensor_parity(nc_cand, nc_ref)
    assert ok_nc and not nan_nc
    assert abs_nc == pytest.approx(exp_abs_nc, rel=1e-4, abs=1e-6)
    assert rel_nc == pytest.approx(exp_rel_nc, rel=1e-4, abs=1e-6)

    # 4. NaN detection across chunk boundary & empty tensor support
    bad_chunk = nc_cand.clone()
    bad_chunk[-1, -1] = float("nan")
    ok_nan, _, _, has_nan, msg_nan = check_tensor_parity(bad_chunk, nc_ref)
    assert not ok_nan and has_nan and "Non-finite" in msg_nan

    empty = torch.empty((0, 8), dtype=torch.float32)
    ok_emp, abs_emp, rel_emp, nan_emp, _ = check_tensor_parity(empty, empty)
    assert ok_emp and abs_emp == 0.0 and rel_emp == 0.0 and not nan_emp


def test_iter_five_verified_cases_streams_lazily_on_cpu():
    """Verify 5-case generator streams cases one at a time and handles both dynamic and fixed-batch models."""

    class _DynamicMod(torch.nn.Module):
        def forward(self, x):
            return x * 2.0

    base = [torch.randn((16, 32), dtype=torch.float32)]
    gen = iter_five_verified_cases(_DynamicMod(), base, seed=123)
    assert inspect.isgenerator(gen)
    seen_names: list[str] = []
    for name, inputs in gen:
        seen_names.append(name)
        assert len(inputs) == 1 and torch.isfinite(inputs[0]).all()
    assert seen_names == [
        "canonical",
        "odd_unaligned_shape",
        "heavy_tail_outliers",
        "non_contiguous_strided",
        "negative_edge_batch",
    ]


def test_ast_hardening_rejects_fake_subscripts_eager_ops_and_tl_config():
    """Verify V3 AST hardening catches spoofed launches, eager fallbacks, and tl.Config while passing clean kernels."""
    # 1. Clean kernel with safe torch helpers (empty_like, zeros, arange, cat, math.exp) passes cleanly
    clean_res = validate_kernel_ast(CLEAN_KERNEL_WITH_SAFE_HELPERS, target_arch="SM90")
    assert clean_res.passed and not clean_res.violations
    assert clean_res.has_kernel_launch is True
    assert "_v3_clean_kernel" in clean_res.triton_kernels

    # 2. Arbitrary subscript call foo[grid](x) with unused @triton.jit kernel MUST fail with has_kernel_launch=False
    fake_launch = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _unused_kernel(ptr, BLOCK: tl.constexpr):
    pass

class ModelNew(nn.Module):
    def forward(self, x):
        foo = {(1,): lambda t: t}
        return foo[(1,)](x)
"""
    res_fake = validate_kernel_ast(fake_launch, target_arch="SM90")
    assert not res_fake.passed
    assert res_fake.has_kernel_launch is False
    assert any("No Triton kernel[grid](...) launch detected" in v for v in res_fake.violations)

    # 3. Every newly banned eager PyTorch op must be rejected inside ModelNew.forward
    banned_snippets = [
        "out = torch.relu(x)",
        "out = torch.sigmoid(x)",
        "out = torch.tanh(x)",
        "out = torch.exp(x)",
        "out = torch.rsqrt(x)",
        "out = torch.sum(x, dim=-1)",
        "out = torch.mean(x, dim=-1)",
        "out = torch.logsumexp(x, dim=-1)",
        "out = torch.clamp(x, -1.0, 1.0)",
        "out = torch.tensordot(x, x, dims=1)",
        "out = torch.linalg.matmul(x, x)",
        "out = torch.ops.aten.relu(x)",
        "out = torch.ops.aten.mm.default(x, x)",
        "out = torch._C._nn.gelu(x)",
        "out = x.relu()",
        "out = x.sigmoid()",
        "out = x.exp()",
        "out = x.sum(dim=-1)",
        "out = x.mean(dim=-1)",
        "out = x.clamp(-1.0, 1.0)",
    ]
    for snippet in banned_snippets:
        bad_src = CLEAN_KERNEL_WITH_SAFE_HELPERS.replace("return out", f"{snippet}\n        return out")
        res = validate_kernel_ast(bad_src, target_arch="SM90")
        assert not res.passed, f"Expected AST rejection for eager fallback: {snippet}"

    # Direct import bypasses of torch.ops.aten / torch._C._nn / torch.linalg.matmul / torch.relu
    for bad_import in (
        "from torch.ops import aten\n",
        "from torch._C import _nn\n",
        "from torch.linalg import matmul\n",
        "from torch import relu\n",
        "import torch.ops.aten as aten_ops\n",
        "import torch._C._nn as cnn\n",
    ):
        res_imp = validate_kernel_ast(bad_import + CLEAN_KERNEL_WITH_SAFE_HELPERS, target_arch="SM90")
        assert not res_imp.passed, f"Expected AST rejection for banned import: {bad_import.strip()}"

    # 4. tl.Config rejected in decorator & import with actionable 1-line hint
    bad_tl_cfg = CLEAN_KERNEL_WITH_SAFE_HELPERS.replace("triton.Config", "tl.Config")
    res_tl_cfg = validate_kernel_ast(bad_tl_cfg, target_arch="SM90")
    assert not res_tl_cfg.passed
    assert any("Triton has no tl.Config; use triton.Config(...)" in v for v in res_tl_cfg.violations)

    bad_tl_cfg_imp = "from triton.language import Config\n" + CLEAN_KERNEL_WITH_SAFE_HELPERS
    res_tl_cfg_imp = validate_kernel_ast(bad_tl_cfg_imp, target_arch="SM90")
    assert not res_tl_cfg_imp.passed
    assert any("Triton has no tl.Config; use triton.Config(...)" in v for v in res_tl_cfg_imp.violations)

    # 5. zygote_verifier._eval_static_config_node rejects tl.Config and accepts triton.Config
    tl_cfg_node = ast.parse("tl.Config({'BLOCK_SIZE': 256}, num_warps=4)", mode="eval").body
    triton_cfg_node = ast.parse("triton.Config({'BLOCK_SIZE': 256}, num_warps=4)", mode="eval").body
    assert _eval_static_config_node(tl_cfg_node) is None
    assert _eval_static_config_node(triton_cfg_node) is not None


def test_runtime_compiled_kernel_check_timing_sync_and_init_args_hardening(monkeypatch):
    """Verify compiled_kernels==[] fails verification, timing syncs device before end_ev, and init args cannot be spoofed."""
    # 1. Runtime compiled-kernel enforcement
    reports_empty: list[dict] = [{"case": "canonical", "passed": True}]
    ok_exec, no_exec = enforce_compiled_kernel_execution([], reports_empty)
    assert ok_exec is False and no_exec is True
    assert any(r["case"] == "runtime_kernel_execution" and not r["passed"] for r in reports_empty)

    reports_ok: list[dict] = [{"case": "canonical", "passed": True}]
    ok_exec2, no_exec2 = enforce_compiled_kernel_execution([object()], reports_ok)
    assert ok_exec2 is True and no_exec2 is False
    assert len(reports_ok) == 1

    # 2. Timing spoof fix: verify torch.cuda.synchronize() occurs strictly BEFORE end_ev.record()
    trace: list[str] = []
    ev_counter = {"n": 0}

    class _FakeEvent:
        def __init__(self, enable_timing: bool = True):
            ev_counter["n"] += 1
            self.tag = "start" if ev_counter["n"] % 2 == 1 else "end"

        def record(self):
            trace.append(f"record_{self.tag}")

        def synchronize(self):
            trace.append(f"sync_{self.tag}")

        def elapsed_time(self, other):
            return 0.42

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: trace.append("device_sync"))

    dummy_l2 = torch.zeros(4, dtype=torch.int32)
    stats = benchmark_l2_flushed_events(
        lambda x: (trace.append("launch_fn") or x),
        [torch.ones(4)],
        dummy_l2,
        warmup=1,
        iters=1,
    )
    assert stats["median_ms"] == pytest.approx(0.42, abs=1e-5)
    # Find the timed iteration sequence: record_start -> launch_fn -> device_sync -> record_end
    idx_start = trace.index("record_start")
    assert trace[idx_start : idx_start + 4] == ["record_start", "launch_fn", "device_sync", "record_end"]

    # 3. Init-args spoof fix: _worker_main_loop must never call cand_module.get_init_inputs()
    worker_src = inspect.getsource(zv._worker_main_loop)
    assert "cand_module.get_init_inputs" not in worker_src
    assert "ref_init_args" in worker_src


def test_fp32_tl_dot_ieee_contract_in_shared_prefix():
    """Verify SECTION-3 TRITON INVARIANT CONTRACT explicitly mandates input_precision='ieee' for fp32 tl.dot."""
    prob = build_op_dag(seed=1001, target_arch="SM90", family="dual_proj_swiglu_epilogue", scale_profile="small")
    prefix = build_prescriber_coder_prefix(prob)
    assert "[SECTION-3 TRITON INVARIANT CONTRACT]" in prefix
    assert (
        "For fp32 tl.dot(a, b), ALWAYS pass input_precision='ieee' (default TF32 drifts beyond fp32 parity tolerance)."
    ) in prefix


def test_op_dag_seed_diversity_fp32_mix_and_zero_train_eval_overlap():
    """Verify all 6 Op-DAG families have rich seed diversity, fp32+bf16 mix, valid plans, and 0% train/eval overlap."""
    assert generate_op_dag_problem is build_op_dag

    # 1. >= 6 unique (min_bytes_moved, flops) specs per family across 12 seeds, including both fp32 and bf16
    for fam in DAG_FAMILIES:
        roofline_specs: set[tuple[int, int]] = set()
        dtypes_seen: set[str] = set()
        for seed in range(1000, 1012):
            p = build_op_dag(seed=seed, target_arch="SM90", family=fam, scale_profile="bench")
            roofline_specs.add((p.min_bytes_moved, p.flops))
            dtypes_seen.add(p.dtype)
            assert validate_strategist_plan(p.recommended_plan).valid
        assert len(roofline_specs) >= 6, f"{fam} only had {len(roofline_specs)} unique (bytes, flops) specs"
        assert {"float32", "bfloat16"}.issubset(dtypes_seen), f"{fam} missing fp32/bf16 mix: {dtypes_seen}"

    # 2. 0% exact-spec overlap between train seeds 1000..1599 and eval seeds 20000..20059
    def _spec_key(p):
        params_no_split = tuple(sorted((k, v) for k, v in p.shape_params.items() if k != "split"))
        return (p.family, params_no_split, p.dtype)

    def _shape_only_key(p):
        dim_keys = {
            k: v
            for k, v in p.shape_params.items()
            if k in ("B", "V", "S", "D", "K", "M", "H", "N_tok", "n_segs", "H_q", "N")
        }
        return (p.family, tuple(sorted(dim_keys.items())))

    train_problems = [build_op_dag(seed=s, target_arch="SM90", scale_profile="bench") for s in range(1000, 1600)]
    eval_problems = [build_op_dag(seed=s, target_arch="SM90", scale_profile="bench") for s in range(20000, 20060)]

    train_specs = {_spec_key(p) for p in train_problems}
    eval_specs = {_spec_key(p) for p in eval_problems}
    assert train_specs.isdisjoint(eval_specs), f"Exact spec overlap: {len(train_specs & eval_specs)}"

    train_shapes = {_shape_only_key(p) for p in train_problems}
    eval_shapes = {_shape_only_key(p) for p in eval_problems}
    assert train_shapes.isdisjoint(eval_shapes), f"Structural shape overlap: {len(train_shapes & eval_shapes)}"

    # Check ~50% fp32 / ~50% bf16 distribution on training seeds (V4 curriculum)
    fp32_frac = sum(1 for p in train_problems if p.dtype == "float32") / len(train_problems)
    assert 0.45 <= fp32_frac <= 0.55, f"Unexpected fp32 fraction: {fp32_frac:.3f}"

    # 3. Explicit split="train" vs split="eval" on identical seed is structurally disjoint & runs cleanly on CPU
    for fam in DAG_FAMILIES:
        p_tr = build_op_dag(
            seed=42, target_arch="SM89", family=fam, dtype="float32", scale_profile="small", split="train"
        )
        p_ev = build_op_dag(
            seed=42, target_arch="SM89", family=fam, dtype="float32", scale_profile="small", split="eval"
        )
        assert _shape_only_key(p_tr) != _shape_only_key(p_ev)
        assert validate_strategist_plan(p_tr.recommended_plan).valid
        assert validate_strategist_plan(p_ev.recommended_plan).valid
        for prob in (p_tr, p_ev):
            cpu_code = prob.reference_code.replace('device="cuda"', 'device="cpu"')
            ns: dict[str, object] = {}
            exec(cpu_code, ns)  # noqa: S102
            model = ns["Model"](*ns["get_init_inputs"]())
            out = model(*ns["get_inputs"]())
            out_tensors = list(out) if isinstance(out, tuple) else [out]
            assert all(isinstance(t, torch.Tensor) and torch.isfinite(t).all() for t in out_tensors)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
