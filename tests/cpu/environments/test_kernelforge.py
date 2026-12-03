#!/usr/bin/env python
"""CPU tests for KernelForge Workstreams 2 & 3: Strategist schema, <1ms AST gate, autotune bomb capper,
procedural --seed Op-DAG generator, PTX/occupancy metadata extractor, roofline reward shaper,
KernelForgeEnvironment lifecycle, dataset prep, and evaluator."""

import json
import sys
import types
from pathlib import Path
from typing import get_args

import pytest
import torch

from halo.environments.episodes.episode_keys import EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.registry import build_environment
from halo.environments.tasks.kernelforge.environment import KernelForgeEnvironment
from halo.environments.tasks.kernelforge.search_space import (
    DAG_FAMILIES,
    HARDWARE_SPECS,
    STRATEGIST_PLAN_JSON_SCHEMA,
    DoNotSpecializeContract,
    StrategistPlan,
    TargetHardware,
    TileBudget,
    build_op_dag,
    compute_roofline_reward,
    normalize_episode_objective,
    resolve_hardware_spec,
    validate_kernel_ast,
    validate_strategist_plan,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    AutotuneBombReport,
    analyze_ptx,
    cap_autotune_configs,
    check_tensor_parity,
    compute_theoretical_occupancy,
    extract_kernel_metadata,
    format_privileged_teacher_feedback,
    runtime_cap_autotune_configs,
)
from scripts.environments.inference.eval_kernelforge import evaluate_predictions_offline
from scripts.environments.preparation.generate_kernelforge_dataset import (
    assert_disjoint_seed_ranges,
    build_dataset_splits,
)
from scripts.environments.preparation.generate_kernelforge_dataset import (
    main as generate_dataset_main,
)

CLEAN_TRITON_KERNEL = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["B", "V"])
def _clean_row_kernel(p_ptr, q_ptr, out_ptr, B, V, stride_pb: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= B:
        return
    offs = tl.arange(0, BLOCK_V)
    mask = offs < V
    x = tl.load(p_ptr + pid * stride_pb + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(q_ptr + pid * stride_pb + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid + offs, x + y, mask=mask)

class ModelNew(nn.Module):
    def forward(self, p, q):
        B, V = p.shape
        out = torch.empty((B,), device=p.device, dtype=torch.float32)
        _clean_row_kernel[(B,)](p, q, out, B, V, p.stride(0), BLOCK_V=1024)
        return out
"""


def test_hardware_specs_cover_target_literals():
    assert set(HARDWARE_SPECS) == set(get_args(TargetHardware))
    assert resolve_hardware_spec("L40S").arch_key == "SM89"
    assert resolve_hardware_spec((8, 9)).l2_cache_bytes == 96 * 1024 * 1024
    assert resolve_hardware_spec("H100!").supports_wgmma is True
    assert resolve_hardware_spec((9, 0)).min_dot_bm == 64
    with pytest.raises(ValueError, match="Unsupported hardware spec"):
        resolve_hardware_spec("SM70")


def test_strategist_plan_validation_enforces_silicon_lessons():
    assert STRATEGIST_PLAN_JSON_SCHEMA["properties"]["schema_version"]["const"] == "kernelforge.plan.v1"
    valid_plan = StrategistPlan(
        problem_id="dag_rkl_s1",
        bottleneck_class="reduction_monoid",
        target_hardware="SM90",
        tile_budget=TileBudget(block_m=64, block_n=64, block_k=32, num_warps=4, num_stages=3),
        do_not_specialize_contract=DoNotSpecializeContract(
            dynamic_scalar_args=["B", "V"],
            aligned_static_args=["BLOCK_V", "stride_pb"],
            require_vocab_unspecialized=True,
        ),
        uses_tl_dot=True,
        math_transform="online_lse_monoid",
        expected_bytes_moved=8_000_000,
    )
    res = validate_strategist_plan(valid_plan.to_json())
    assert res.valid and not res.errors

    # Silicon Lesson #2: tl.dot with BLOCK_M < 64 on SM90 drops onto mma.sync.
    bad_bm = valid_plan.to_dict()
    bad_bm["tile_budget"]["block_m"] = 32
    res_bm = validate_strategist_plan(bad_bm)
    assert not res_bm.valid and any("Lesson #2" in err for err in res_bm.errors)

    # Silicon Lesson #16: stride_* in do_not_specialize destroys % 16 vectorization proof.
    bad_dns = valid_plan.to_dict()
    bad_dns["do_not_specialize_contract"]["dynamic_scalar_args"] = ["B", "stride_xm"]
    res_dns = validate_strategist_plan(bad_dns)
    assert not res_dns.valid and any("Lesson #16" in err for err in res_dns.errors)

    # Non-finite JSON constant rejected safely.
    assert not validate_strategist_plan('{"expected_bytes_moved": NaN}').valid


def test_ast_gate_rejects_fallbacks_syncs_escapes_and_silicon_antipatterns():
    clean = validate_kernel_ast(CLEAN_TRITON_KERNEL, target_arch="SM89")
    assert clean.passed and not clean.violations
    assert clean.elapsed_ms < 20.0

    # Eager PyTorch fallback
    eager_bad = CLEAN_TRITON_KERNEL.replace(
        "_clean_row_kernel[(B,)](p, q, out, B, V, p.stride(0), BLOCK_V=1024)",
        "return torch.nn.functional.softmax(p, dim=-1)",
    )
    assert not validate_kernel_ast(eager_bad).passed

    # Matrix multiply @ fallback inside ModelNew.forward
    matmul_bad = CLEAN_TRITON_KERNEL.replace(
        "_clean_row_kernel[(B,)](p, q, out, B, V, p.stride(0), BLOCK_V=1024)",
        "out = p @ q.T",
    )
    assert not validate_kernel_ast(matmul_bad).passed

    # Host-CPU sync via chained call (x.sum().item()) and .cpu()
    sync_bad = CLEAN_TRITON_KERNEL.replace(
        "B, V = p.shape",
        "s = p.sum().item()\n        B, V = p.shape",
    )
    assert not validate_kernel_ast(sync_bad).passed
    assert not validate_kernel_ast(CLEAN_TRITON_KERNEL.replace("return out", "return out.cpu()")).passed

    # Sandbox escape
    escape_bad = "import os\n" + CLEAN_TRITON_KERNEL
    res_esc = validate_kernel_ast(escape_bad)
    assert not res_esc.passed and any("ctypes" in v or "os" in v for v in res_esc.violations)

    # SM90 tl.dot with BLOCK_M < 64 (Lesson #2) + SM89 FP64 warning
    sm90_dot = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.autotune(configs=[triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4)], key=["M"])
@triton.jit
def _gemm(a_ptr, b_ptr, c_ptr, M, do_gate, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, 2):
        a = tl.load(a_ptr + tl.arange(0, BLOCK_M)[:, None])
        b = tl.load(b_ptr + tl.arange(0, BLOCK_N)[None, :])
        if do_gate:
            acc += tl.dot(a, b)
    tl.store(c_ptr + tl.arange(0, BLOCK_M)[:, None], acc)

class ModelNew(nn.Module):
    def forward(self, a, b):
        _gemm[(1,)](a, b, a, 32, 1, BLOCK_M=32, BLOCK_N=64)
        return a
"""
    res_sm90 = validate_kernel_ast(sm90_dot, target_arch="SM90")
    assert not res_sm90.passed and any("Lesson #2" in v for v in res_sm90.violations)
    res_sm89 = validate_kernel_ast(sm90_dot, target_arch="SM89")
    assert any("Lesson #3" in w for w in res_sm89.warnings)

    # Lesson #18 (unrolled static_range slice load with num_stages >= 2) & Lesson #19 ([R] int64 ptrs)
    unrolled_and_ptrs = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _tricky(ptr, idx, K, BLOCK: tl.constexpr):
    r = tl.arange(0, 64)
    p1 = r.to(tl.int64) * 8
    p2 = r.to(tl.int64) * 16
    p3 = r.to(tl.int64) * 32
    acc = tl.zeros((64,), dtype=tl.float32)
    for k in tl.static_range(4):
        v = tl.load(ptr + p1 + k)
        acc += v + p2 * 0 + p3 * 0
    tl.store(ptr + r, acc)

class ModelNew(nn.Module):
    def forward(self, x):
        _tricky[(1,)](x, 0, 4, BLOCK=64, num_stages=3)
        return x
"""
    res_18_19 = validate_kernel_ast(unrolled_and_ptrs, target_arch="SM90")
    assert any("Lesson #18" in w for w in res_18_19.warnings)
    assert any("Lesson #19" in w for w in res_18_19.warnings)


def test_autotune_bomb_capper_prunes_32_configs_and_strips_invalid():
    cfg_lines = []
    for bm in (32, 64, 128, 192):  # 192 is non-pow2; 32 violates SM90 tl.dot BM >= 64
        for bn in (32, 64):
            for nw in (2, 4, 8, 16):
                cfg_lines.append(f"triton.Config({{'BLOCK_M': {bm}, 'BLOCK_N': {bn}, 'BLOCK_K': 32}}, num_warps={nw}, num_stages=2)")
    bomb_src = (
        "import triton\nimport triton.language as tl\nimport torch\nimport torch.nn as nn\n"
        f"@triton.autotune(configs=[{', '.join(cfg_lines)}], key=['M'])\n"
        "@triton.jit\ndef _k(a, b, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):\n"
        "    acc = tl.dot(tl.load(a), tl.load(b))\n"
        "class ModelNew(nn.Module):\n    def forward(self, a, b):\n        return a\n"
    )
    capped_src, report = cap_autotune_configs(bomb_src, target_arch="SM90", max_configs=4)
    assert isinstance(report, AutotuneBombReport)
    assert report.original_configs == 32
    assert report.kept_configs == 4
    assert report.dropped_invalid_configs > 0
    assert report.was_capped and not report.used_runtime_capper
    assert validate_kernel_ast(capped_src, target_arch="SM90").autotune_configs_found == 4

    # List comprehension autotune pattern
    listcomp_src = (
        "import triton\nimport triton.language as tl\nimport torch.nn as nn\n"
        "@triton.autotune(configs=[triton.Config({'BLOCK': b}, num_warps=w) for b in [256, 512, 1024, 2048] for w in [4, 8]], key=['N'])\n"
        "@triton.jit\ndef _k2(p, BLOCK: tl.constexpr):\n    pass\n"
        "class ModelNew(nn.Module):\n    def forward(self, x):\n        return x\n"
    )
    capped_lc, rep_lc = cap_autotune_configs(listcomp_src, target_arch="SM89", max_configs=4)
    assert rep_lc.original_configs == 8 and rep_lc.kept_configs == 4
    assert validate_kernel_ast(capped_lc, target_arch="SM89").autotune_configs_found == 4

    # Runtime fallback capper
    class _Cfg:
        def __init__(self, kwargs, num_warps):
            self.kwargs = kwargs
            self.num_warps = num_warps

    objs = [_Cfg({"BLOCK_M": 32 if i == 0 else 64, "BLOCK_N": 64}, 4) for i in range(10)]
    kept = runtime_cap_autotune_configs(objs, target_arch="SM90", uses_tl_dot=True, max_configs=4)
    assert len(kept) == 4 and all(c.kwargs["BLOCK_M"] >= 64 for c in kept)


@pytest.mark.parametrize("family", DAG_FAMILIES)
def test_op_dag_generator_deterministic_and_runs_cpu_reference(family):
    p1 = build_op_dag(seed=101, target_arch="SM89", family=family, dtype="float32", scale_profile="small")
    p2 = build_op_dag(seed=101, target_arch="SM89", family=family, dtype="float32", scale_profile="small")
    assert p1.problem_id == p2.problem_id
    assert p1.reference_code == p2.reference_code
    assert p1.min_bytes_moved > 0 and p1.flops > 0
    assert validate_strategist_plan(p1.recommended_plan).valid

    # Execute generated reference Model cleanly on CPU by rewriting CUDA generator/tensors to CPU.
    cpu_code = p1.reference_code.replace('device="cuda"', 'device="cpu"')
    ns: dict[str, object] = {}
    exec(cpu_code, ns)  # noqa: S102
    model = ns["Model"](*ns["get_init_inputs"]())
    inputs = ns["get_inputs"]()
    out = model(*inputs)
    out_tensors = list(out) if isinstance(out, tuple) else [out]
    assert all(isinstance(t, torch.Tensor) and torch.isfinite(t).all() for t in out_tensors)


def test_ptx_occupancy_feedback_and_roofline_reward():
    ptx_sample = """
    .local .align 8 .b8 __local_depot0[128];
    ld.global.b16 %rs1, [%rd1];
    ld.global.b16 %rs2, [%rd2];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f1}, {%r1}, {%r2}, {%f1};
    st.local.f32 [%rd3], %f1;
    ld.local.f32 %f2, [%rd3];
    bra $L_BB0_1;
    """
    diag = analyze_ptx(ptx_sample)
    assert diag.mma_sync_count == 1 and diag.wgmma_count == 0
    assert diag.ld_global_scalar_count == 2 and diag.st_local_count == 1 and diag.local_decl_bytes == 128

    occ_ada = compute_theoretical_occupancy(n_regs=48, shared_bytes=0, num_warps=4, arch="SM89")
    assert occ_ada.max_warps_per_sm == 48 and 0.0 < occ_ada.theoretical_occupancy <= 1.0
    occ_hopper = compute_theoretical_occupancy(n_regs=128, shared_bytes=49152, num_warps=8, arch="SM90")
    assert occ_hopper.max_warps_per_sm == 64

    fake_ck = types.SimpleNamespace(
        n_regs=250,
        n_spills=3,
        name="_trap_dot",
        asm={"ptx": ptx_sample},
        metadata=types.SimpleNamespace(arch="sm90", shared=163840, num_warps=4, num_stages=3, name="_trap_dot"),
    )
    km = extract_kernel_metadata(fake_ck, target_arch="SM90")
    feedback = format_privileged_teacher_feedback(
        target_arch="SM90",
        kernels_meta=[km],
        candidate_ms=0.25,
        compile_ms=0.30,
        eager_ms=1.50,
        case_reports=[{"case": "nominal", "passed": True, "rel_l2": 1e-4}],
    )
    assert "<privileged_compiler_feedback arch='SM90'>" in feedback
    assert "SPILL_OR_REG_PRESSURE" in feedback
    assert "SMEM_BLOAT" in feedback
    assert "VECTORIZATION_TRAP" in feedback
    assert "HOPPER_WGMMA_FALLBACK" in feedback

    # Parity check + Roofline reward monotonicity & [0, 1] objective normalization
    a = torch.ones((4, 8))
    b = torch.ones((4, 8))
    ok, max_abs, rel_l2, nan_inf, _ = check_tensor_parity(a, b)
    assert ok and max_abs == 0.0 and rel_l2 == 0.0 and not nan_inf

    r_ast_fail = compute_roofline_reward(
        ast_passed=False, correctness_passed=False, candidate_ms=None, compile_ms=None, eager_ms=None,
        min_bytes_moved=1000, flops=1000,
    )
    r_fast = compute_roofline_reward(
        ast_passed=True, correctness_passed=True, candidate_ms=0.10, compile_ms=0.16, eager_ms=1.0,
        min_bytes_moved=64 * 1024 * 1024, flops=100_000_000, target_arch="SM90",
        n_spills=0, vec4_load_ratio=1.0, uses_dot=True, has_wgmma=True,
    )
    r_slow_spill = compute_roofline_reward(
        ast_passed=True, correctness_passed=True, candidate_ms=0.25, compile_ms=0.16, eager_ms=1.0,
        min_bytes_moved=64 * 1024 * 1024, flops=100_000_000, target_arch="SM90",
        n_spills=4, local_mem_ops=8, uses_dot=True, has_mma_sync=True,
    )
    assert r_ast_fail.reward == -1.0 and normalize_episode_objective(r_ast_fail) == 0.0
    assert r_fast.fast_1_5 and r_fast.reward > r_slow_spill.reward
    assert 0.0 < normalize_episode_objective(r_slow_spill) < normalize_episode_objective(r_fast) <= 1.0


def test_kernelforge_environment_lifecycle_dataset_prep_and_eval(tmp_path: Path, monkeypatch):
    def _stub_verifier(payload: dict) -> dict:
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "crashed": False,
            "timed_out": False,
            "has_nan_inf": False,
            "candidate_timing": {"median_ms": 0.10},
            "compile_timing": {"median_ms": 0.14},
            "eager_timing": {"median_ms": 1.00},
            "kernels_metadata": [
                {
                    "kernel_name": "_clean_row_kernel",
                    "n_regs": 40,
                    "n_spills": 0,
                    "shared_bytes": 0,
                    "ptx": {"st_local_count": 0, "ld_local_count": 0, "vec4_load_ratio": 1.0},
                }
            ],
            "privileged_feedback": "<privileged_compiler_feedback arch='SM89'>\nparity: PASS 5/5\n</privileged_compiler_feedback>",
        }

    env = build_environment("kernelforge", {"target_arch": "SM89", "verifier_fn": _stub_verifier})
    assert isinstance(env, KernelForgeEnvironment)
    prob = build_op_dag(seed=202, target_arch="SM89", family="online_softcap_kl_reduction", scale_profile="small")
    ctx = {
        "answer": {
            "reference_code": prob.reference_code,
            "seed": prob.seed,
            "family": prob.family,
            "bottleneck_class": prob.bottleneck_class,
            "target_arch": prob.target_arch,
            "min_bytes_moved": prob.min_bytes_moved,
            "flops": prob.flops,
        }
    }
    eids, _ = env.reset(["Synthesize Triton kernel"], [ctx])
    try:
        # Step 1: Validate StrategistPlan & AST check + profile
        step1 = env.step(
            eids,
            [""],
            [
                {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "validate_strategist_plan", "arguments": json.dumps({"plan_json": prob.recommended_plan.to_json()})},
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "check_kernel_ast", "arguments": json.dumps({"code": CLEAN_TRITON_KERNEL})},
                        },
                        {
                            "id": "call_3",
                            "type": "function",
                            "function": {"name": "submit_kernel", "arguments": json.dumps({"code": CLEAN_TRITON_KERNEL})},
                        },
                    ]
                }
            ],
        )[0]
        assert step1.done
        metrics = env.rollout_metrics(step1.trajectory)
        assert metrics[SOLVE_RATE_KEY] == 1.0
        assert metrics["outcome/fast_1_2"] == 1.0
        assert step1.trajectory.info[EPISODE_SLICES_KEY]["family"] == "online_softcap_kl_reduction"
    finally:
        env.cleanup(eids)
        env.close()

    # Disjointness guard + CLI dataset generator + offline evaluator
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint_seed_ranges(100, 50, 140, 10)

    train_rows, eval_rows = build_dataset_splits(
        train_seed_start=1000,
        train_count=6,
        eval_seed_start=50000,
        eval_count=6,
        target_arch="SM89",
        scale_profile="small",
        fmt="self_distill",
    )
    assert len(train_rows) == 6 and len(eval_rows) == 6
    assert {r["seed"] for r in train_rows}.isdisjoint({r["seed"] for r in eval_rows})
    assert all("messages" in r and "answer" in r and "solution" in r and "confidence" in r for r in train_rows)

    out_dir = tmp_path / "kf_ds"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_kernelforge_dataset.py",
            "--train_seed_start", "100",
            "--train_count", "3",
            "--eval_seed_start", "900",
            "--eval_count", "2",
            "--scale_profile", "small",
            "--format", "env",
            "--output_dir", str(out_dir),
        ],
    )
    generate_dataset_main()
    eval_loaded = [json.loads(line) for line in (out_dir / "test.jsonl").read_text().splitlines() if line.strip()]
    preds = {r["id"]: CLEAN_TRITON_KERNEL for r in eval_loaded}

    eval_env = KernelForgeEnvironment(target_arch="SM89", verifier_fn=_stub_verifier)
    try:
        summary, recs = evaluate_predictions_offline(eval_env, eval_loaded, preds)
    finally:
        eval_env.close()
    assert summary["count"] == 2 and summary["ast_pass_rate"] == 1.0 and summary["fast_1_2"] == 1.0
    assert len(recs) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
