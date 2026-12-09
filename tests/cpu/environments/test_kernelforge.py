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
from halo.environments.tasks.kernelforge.environment import (
    CODER_GENERATION_PARAMS,
    CODER_LOSS_WEIGHT,
    KERNELFORGE_SYSTEM_PROMPT,
    PRESCRIBER_GENERATION_PARAMS,
    PRESCRIBER_LOSS_WEIGHT,
    CoderOutcome,
    KernelForgeEnvironment,
    PrescriberCoderCollector,
    _normalized_code_ast_hash,
    _select_top_distinct_parents,
    compile_baseline_reward,
    extract_json_payload_with_status,
    extract_python_source,
    format_coder_turn0_prompt,
    format_coder_turn1_prompt,
    format_prescriber_teacher_prompt,
    format_prescriber_turn0_prompt,
    format_prescriber_turn1_prompt,
    loo_group_advantages,
    normalize_group_advantages,
)
from halo.environments.tasks.kernelforge.search_space import (
    DAG_FAMILIES,
    HARDWARE_SPECS,
    NULL_PLAN_ID,
    STRATEGIST_PLAN_JSON_SCHEMA,
    DoNotSpecializeContract,
    LayoutFamily,
    StrategistPlan,
    StrategistPortfolio,
    TargetHardware,
    TileBudget,
    build_op_dag,
    build_prescriber_coder_prefix,
    compute_roofline_reward,
    normalize_episode_objective,
    parse_strategist_plan_detailed,
    parse_strategist_portfolio_detailed,
    parse_strategist_portfolio_lenient,
    resolve_hardware_spec,
    validate_kernel_ast,
    validate_strategist_plan,
    validate_strategist_portfolio,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    AutotuneBombReport,
    analyze_ptx,
    cap_autotune_configs,
    check_tensor_parity,
    compute_theoretical_occupancy,
    extract_kernel_metadata,
    format_privileged_swarm_table,
    format_privileged_teacher_feedback,
    format_zygote_repair_diag,
    runtime_cap_autotune_configs,
)
from halo.optimizers.spectral_polar import compact_wy_householder
from scripts.environments.inference.eval_kernelforge import (
    _aggregate_seed_summaries,
    evaluate_predictions_offline,
    evaluate_prescriber_coder_mode,
    role_generation_params,
)
from scripts.environments.inference.local_hf_generator import LocalInklingGenerator, parse_inkling_raw_completion
from scripts.environments.preparation.generate_kernelforge_dataset import (
    assert_disjoint_seed_ranges,
    build_dataset_splits,
)
from scripts.environments.preparation.generate_kernelforge_dataset import (
    main as generate_dataset_main,
)
from scripts.environments.preparation.kernelforge_sdpg_bakeoff import (
    _project_perp_right,
    batches_to_self_distill_rows,
)
from scripts.environments.preparation.prepare_kernelforge_suites import _estimate_kb_roofline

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
                cfg_lines.append(
                    f"triton.Config({{'BLOCK_M': {bm}, 'BLOCK_N': {bn}, 'BLOCK_K': 32}}, num_warps={nw}, num_stages=2)"
                )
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
        ast_passed=False,
        correctness_passed=False,
        candidate_ms=None,
        compile_ms=None,
        eager_ms=None,
        min_bytes_moved=1000,
        flops=1000,
    )
    r_fast = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.10,
        compile_ms=0.16,
        eager_ms=1.0,
        min_bytes_moved=64 * 1024 * 1024,
        flops=100_000_000,
        target_arch="SM90",
        n_spills=0,
        vec4_load_ratio=1.0,
        uses_dot=True,
        has_wgmma=True,
    )
    r_slow_spill = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.25,
        compile_ms=0.16,
        eager_ms=1.0,
        min_bytes_moved=64 * 1024 * 1024,
        flops=100_000_000,
        target_arch="SM90",
        n_spills=4,
        local_mem_ops=8,
        uses_dot=True,
        has_mma_sync=True,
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
                            "function": {
                                "name": "validate_strategist_plan",
                                "arguments": json.dumps({"plan_json": prob.recommended_plan.to_json()}),
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "check_kernel_ast",
                                "arguments": json.dumps({"code": CLEAN_TRITON_KERNEL}),
                            },
                        },
                        {
                            "id": "call_3",
                            "type": "function",
                            "function": {
                                "name": "submit_kernel",
                                "arguments": json.dumps({"code": CLEAN_TRITON_KERNEL}),
                            },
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
            "--train_seed_start",
            "100",
            "--train_count",
            "3",
            "--eval_seed_start",
            "900",
            "--eval_count",
            "2",
            "--scale_profile",
            "small",
            "--format",
            "env",
            "--output_dir",
            str(out_dir),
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


def test_prescriber_portfolio_orthogonality_shared_prefix_and_group_normalization():
    prob = build_op_dag(seed=303, target_arch="SM90", family="online_softcap_kl_reduction", scale_profile="bench")
    base_plan = prob.recommended_plan
    p0 = StrategistPlan(
        **{
            **base_plan.to_dict(),
            "tile_budget": TileBudget(block_size=512, num_warps=4, num_stages=2),
            "do_not_specialize_contract": base_plan.do_not_specialize_contract,
            "layout_family": LayoutFamily.PERSISTENT_ROWSWEEP.value,
        }
    )
    p1 = StrategistPlan(
        **{
            **base_plan.to_dict(),
            "tile_budget": TileBudget(block_size=1024, num_warps=8, num_stages=2),
            "do_not_specialize_contract": base_plan.do_not_specialize_contract,
            "layout_family": LayoutFamily.SPLIT_K_REDUCTION.value,
        }
    )
    p2 = StrategistPlan(
        **{
            **base_plan.to_dict(),
            "tile_budget": TileBudget(block_m=64, block_n=64, num_warps=4, num_stages=3),
            "do_not_specialize_contract": base_plan.do_not_specialize_contract,
            "layout_family": LayoutFamily.L2_SWIZZLE_GROUPED.value,
        }
    )

    good_portfolio = StrategistPortfolio(problem_id=prob.problem_id, target_hardware="SM90", plans=[p0, p1, p2])
    val_ok = validate_strategist_portfolio(good_portfolio.to_json(), expected_k=3)
    assert (
        val_ok.valid
        and val_ok.distinct_layout_count == 3
        and val_ok.diversity_ratio == 1.0
        and val_ok.elapsed_ms < 25.0
    )

    dup_portfolio = StrategistPortfolio(problem_id=prob.problem_id, target_hardware="SM90", plans=[p0, p0, p2])
    val_dup = validate_strategist_portfolio(dup_portfolio, expected_k=3)
    assert not val_dup.valid and any("Duplicate layout_family" in e for e in val_dup.errors)

    prefix = build_prescriber_coder_prefix(prob)
    assert len(prefix) > 2000  # clears L_P >= 512 token shared-prefix threshold
    swarm_xml = format_privileged_swarm_table(
        [
            {
                "worker_id": "t0_plan_0_c0",
                "layout_family": "persistent_rowsweep",
                "ast_passed": True,
                "correctness_passed": True,
                "speedup_vs_compile": 1.6,
                "reward": 1.9,
                "bottleneck_regime": "healthy",
                "n_regs": 48,
                "n_spills": 0,
            },
            {
                "worker_id": "t0_NULL_PLAN_c6",
                "layout_family": NULL_PLAN_ID,
                "ast_passed": True,
                "correctness_passed": True,
                "speedup_vs_compile": 1.2,
                "reward": 1.5,
                "bottleneck_regime": "healthy",
                "n_regs": 48,
                "n_spills": 0,
            },
        ],
        target_arch="SM90",
        problem_id=prob.problem_id,
    )
    assert "<privileged_swarm_table" in swarm_xml and NULL_PLAN_ID in swarm_xml

    prompts = [
        format_prescriber_turn0_prompt(prefix, num_plans=3),
        format_prescriber_turn1_prompt(prefix, CLEAN_TRITON_KERNEL, "<zygote_diag_60tok>spills=0</zygote_diag_60tok>"),
        format_prescriber_teacher_prompt(prefix, swarm_xml, turn=0, num_plans=3),
        format_coder_turn0_prompt(prefix, p0),
        format_coder_turn0_prompt(prefix, None),
        format_coder_turn1_prompt(prefix, CLEAN_TRITON_KERNEL, plan_1=p1),
    ]
    assert all(p.startswith(prefix) for p in prompts)
    assert "[ROLE: PRESCRIBER]" in prompts[0] and "[ROLE: CODER]" in prompts[3] and NULL_PLAN_ID in prompts[4]

    assert PRESCRIBER_GENERATION_PARAMS == {"reasoning_effort": "high", "max_new_tokens": 1280}
    assert CODER_GENERATION_PARAMS == {"reasoning_effort": "medium", "max_new_tokens": 2048}
    assert role_generation_params(prompts[0]) == {"reasoning_effort": "high", "max_tokens": 1280}
    assert role_generation_params(prompts[3]) == {"reasoning_effort": "medium", "max_tokens": 2048}

    advs, gates = loo_group_advantages([1.9, -1.0, 0.2])
    assert sum(advs) == pytest.approx(0.0, abs=1e-4)
    assert gates == [1, 0, 0]
    assert normalize_group_advantages([1.9, -1.0, 0.2]) == (advs, gates)


def test_prescriber_coder_sdpg_null_plan_counterfactual_weights_and_turn1_reset():
    prob = build_op_dag(seed=404, target_arch="SM89", family="online_softcap_kl_reduction", scale_profile="small")
    bp = prob.recommended_plan
    p0 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=512, num_warps=4, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.PERSISTENT_ROWSWEEP.value,
        }
    )
    p1 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=1024, num_warps=8, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.SPLIT_K_REDUCTION.value,
        }
    )
    p2 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=256, num_warps=4, num_stages=3),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.BLOCK_2D_TILED.value,
        }
    )
    portfolio = StrategistPortfolio(problem_id=prob.problem_id, target_hardware="SM89", plans=[p0, p1, p2])

    code_plan0_fast = CLEAN_TRITON_KERNEL  # 0.08 ms (beats compile 0.15 ms)
    code_plan0_mid = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=3072")  # 0.12 ms (beats compile 0.15 ms)
    code_plan1_slow = CLEAN_TRITON_KERNEL.replace(
        "BLOCK_V=1024", "BLOCK_V=512"
    )  # 0.19 ms (passes, slower than compile)
    code_plan2_fail = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=256")  # parity fail
    code_null_mid = CLEAN_TRITON_KERNEL.replace(
        "BLOCK_V=1024", "BLOCK_V=2048"
    )  # 0.16 ms (passes, R_bar_null < p0 yet > p1!)
    code_turn1_fix = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=4096")  # 0.06 ms (fastest Turn-1 uplift!)

    def _verifier(payload: dict) -> dict:
        cand = payload["raw_candidate_code"]
        if "BLOCK_V=4096" in cand:
            cand_ms, corr = 0.06, True
        elif "BLOCK_V=1024" in cand:
            cand_ms, corr = 0.08, True
        elif "BLOCK_V=3072" in cand:
            cand_ms, corr = 0.12, True
        elif "BLOCK_V=2048" in cand:
            cand_ms, corr = 0.16, True
        elif "BLOCK_V=512" in cand:
            cand_ms, corr = 0.19, True
        else:
            cand_ms, corr = 0.30, False
        return {
            "ast_passed": True,
            "correctness_passed": corr,
            "case_reports": [
                {"case": "nominal", "passed": corr, "max_abs": 0.0 if corr else 0.5, "rel_l2": 0.0 if corr else 0.2}
            ],
            "candidate_timing": {"median_ms": cand_ms},
            "compile_timing": {"median_ms": 0.15},
            "eager_timing": {"median_ms": 1.00},
            "kernels_metadata": [{"kernel_name": "_k", "n_regs": 40, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}],
            "privileged_feedback": f"<privileged_compiler_feedback arch='SM89'>\ncand_ms={cand_ms}\n</privileged_compiler_feedback>",
        }

    env = KernelForgeEnvironment(target_arch="SM89", verifier_fn=_verifier)
    try:
        # ------------------------------------------------------------------
        # (a) k=3 + NULL_PLAN, n=3 (12 Turn-0 Coders), mean-return LOO, non-canceling m_presc & m_coder,
        #     and top-2 distinct parents (distinct slot + AST + reward) x 2 Turn-1 coders Delta R refinement
        # ------------------------------------------------------------------
        collector = PrescriberCoderCollector(
            env
        )  # verifies locked defaults: k=3, n=3, turn1_branches=2, turn1_coders_per_parent=2
        assert (
            collector.num_plans == 3
            and collector.coders_per_slot == 3
            and collector.turn1_branches == 2
            and collector.turn1_coders_per_parent == 2
        )

        turn0_counts: dict[str, int] = {}
        raw_t0_portfolio_comp = f"```json\n{portfolio.to_json(indent=None)}\n```"

        def _prescriber_gen(prompts: list[str]) -> list[str]:
            outs = []
            for idx, p in enumerate(prompts):
                assert "[ROLE: PRESCRIBER]" in p
                if "[TURN: 0]" in p:
                    outs.append(raw_t0_portfolio_comp)
                else:
                    # Distinct-slot parents passed to branch 0 (plan_0: BLOCK_V=1024) vs branch 1 (NULL_PLAN: BLOCK_V=2048).
                    assert "<zygote_diag_60tok>" in p and "BLOCK_V=256" not in p
                    expected_marker = "BLOCK_V=1024" if idx == 0 else "BLOCK_V=2048"
                    assert expected_marker in p
                    chosen = p0 if idx == 0 else p1
                    outs.append(f"```json\n{chosen.to_json(indent=None)}\n```")
            return outs

        def _coder_gen(prompts: list[str]) -> list[str]:
            outs = []
            for p in prompts:
                assert "[ROLE: CODER]" in p
                assert "never truncates" in p
                if "[TURN: 0]" in p:
                    if NULL_PLAN_ID in p:
                        outs.append(f"```python\n{code_null_mid}\n```")
                    elif "persistent_rowsweep" in p:
                        c = turn0_counts.get("p0", 0)
                        turn0_counts["p0"] = c + 1
                        # Mean across [fast, fast, mid] differs from max! Ensures mean-child LOO.
                        outs.append(f"```python\n{code_plan0_fast if c < 2 else code_plan0_mid}\n```")
                    elif "split_k_reduction" in p:
                        outs.append(f"```python\n{code_plan1_slow}\n```")
                    else:
                        outs.append(f"```python\n{code_plan2_fail}\n```")
                else:
                    # Turn-1 Coder receives <zygote_diag_60tok> + parent_b + Plan_1^(b), never failing Turn-0 drafts!
                    assert "<zygote_diag_60tok>" in p and "BLOCK_V=256" not in p
                    code_out = code_turn1_fix if "persistent_rowsweep" in p else code_plan1_slow
                    outs.append(f"```python\n{code_out}\n```")
            return outs

        batch = collector.collect(prob, prescriber_generate_fn=_prescriber_gen, coder_generate_fn=_coder_gen)
        assert batch.mode == "prescriber_coder_sdpg"
        t0_presc = [p for p in batch.prescribers if p.turn == 0]
        t1_presc = [p for p in batch.prescribers if p.turn == 1]
        t0_coders = [c for c in batch.coders if c.turn == 0]
        t1_coders = [c for c in batch.coders if c.turn == 1]
        assert len(t0_presc) == 1 and len(t1_presc) == 2 and len(t0_coders) == 12 and len(t1_coders) == 4
        # Turn-0 Prescriber emits ONE portfolio row preserving exact raw completion & full portfolio JSON array.
        assert (
            t0_presc[0].completion == raw_t0_portfolio_comp
            and t0_presc[0].raw_json_valid
            and not t0_presc[0].was_repaired_fallback
        )
        assert len(json.loads(t0_presc[0].plan_json)) == 3

        # Turn-0 Prescriber raw_reward = max_i mean_child_R_i, advantage = max(0, portfolio_best_r - R_bar_null)
        p0_child_r = [c.reward for c in t0_coders if c.slot_id == "plan_0"]
        p1_child_r = [c.reward for c in t0_coders if c.slot_id == "plan_1"]
        p2_child_r = [c.reward for c in t0_coders if c.slot_id == "plan_2"]
        null_child_r = [c.reward for c in t0_coders if c.is_null_plan]
        r_bar_null = sum(null_child_r) / len(null_child_r)
        best_plan_mean = max(sum(p0_child_r) / 3, sum(p1_child_r) / 3, sum(p2_child_r) / 3)
        assert t0_presc[0].raw_reward == pytest.approx(best_plan_mean, abs=1e-5)
        assert t0_presc[0].raw_reward > r_bar_null
        assert t0_presc[0].advantage == pytest.approx(best_plan_mean - r_bar_null, abs=1e-5)
        assert t0_presc[0].sdpg_gate == 1

        # Non-canceling gate test: if best plan trails R_bar_null => advantage=0 and gate=0!
        # Verify by making NULL_PLAN fastest across a fresh collector run:
        batch_null_wins = collector.collect(
            prob,
            prescriber_generate_fn=lambda prompts: [
                f"```json\n{portfolio.to_json(indent=None)}\n```"
                if "[TURN: 0]" in p
                else f"```json\n{p0.to_json(indent=None)}\n```"
                for p in prompts
            ],
            coder_generate_fn=lambda prompts: [
                f"```python\n{code_turn1_fix if NULL_PLAN_ID in p else (code_null_mid if 'persistent_rowsweep' in p else code_plan2_fail)}\n```"
                if "[TURN: 0]" in p
                else f"```python\n{code_turn1_fix}\n```"
                for p in prompts
            ],
        )
        t0_presc_nw = [p for p in batch_null_wins.prescribers if p.turn == 0]
        assert len(t0_presc_nw) == 1
        assert t0_presc_nw[0].raw_reward < batch_null_wins.null_plan_mean_reward  # trails NULL_PLAN!
        assert t0_presc_nw[0].advantage == 0.0
        assert t0_presc_nw[0].sdpg_gate == 0  # non-canceling gate blocks bad-plan distillation!

        # Turn-0 Coder gate (adv > 0 and correctness_passed) & Turn-1 Coder gate (delta_r > 0 or reward > r_compile)
        assert batch.compile_baseline_reward == pytest.approx(
            compile_baseline_reward(
                prob.to_dict(), {"compile_timing": {"median_ms": 0.15}, "eager_timing": {"median_ms": 1.0}}
            ),
            abs=1e-5,
        )
        assert all(
            c.sdpg_gate == (1 if (c.advantage > 0.0 and c.verification.get("correctness_passed")) else 0)
            for c in t0_coders
        )
        assert all(
            c.sdpg_gate
            == (
                1
                if (
                    c.advantage > 0.0
                    and c.verification.get("correctness_passed")
                    and ((c.delta_reward or 0.0) > 0.0 or c.reward > batch.compile_baseline_reward)
                )
                else 0
            )
            for c in t1_coders
        )
        assert all(c.parent_coder_id is not None for c in t1_coders)
        assert all(c.sdpg_gate == 0 for c in t0_coders if c.slot_id == "plan_2")

        # Top-2 distinct Turn-0 parents (distinct slot + AST + reward) prevent Turn-1 Delta R cancellation!
        assert len(batch.turn1_parent_codes) == 2
        assert batch.parents_have_distinct_rewards is True
        assert batch.turn1_parent_codes[0].strip() != batch.turn1_parent_codes[1].strip()
        assert batch.turn1_parent_rewards[0] != batch.turn1_parent_rewards[1]
        b0_deltas = [c.reward - batch.turn1_parent_rewards[0] for c in t1_coders if c.slot_id == "turn1_plan_0"]
        b1_deltas = [c.reward - batch.turn1_parent_rewards[1] for c in t1_coders if c.slot_id == "turn1_plan_1"]
        assert t1_presc[0].raw_reward == pytest.approx(sum(b0_deltas) / len(b0_deltas), abs=1e-5)
        assert t1_presc[1].raw_reward == pytest.approx(sum(b1_deltas) / len(b1_deltas), abs=1e-5)
        assert t1_presc[0].advantage > 0.0 and t1_presc[0].sdpg_gate == 1
        assert t1_presc[1].advantage < 0.0 and t1_presc[1].sdpg_gate == 0

        # Non-cancellation proof when BOTH Turn-1 children reach IDENTICAL R(Code_1), differing ONLY by R(Code_0^(b)):
        batch_tie_t1 = collector.collect(
            prob,
            prescriber_generate_fn=_prescriber_gen,
            coder_generate_fn=lambda prompts: (
                [
                    f"```python\n{(code_plan0_fast if i == 0 else code_plan0_mid) if 'persistent_rowsweep' in p else (code_null_mid if NULL_PLAN_ID in p else code_plan1_slow)}\n```"
                    if "[TURN: 0]" in p
                    else f"```python\n{code_turn1_fix}\n```"
                    for i, p in enumerate(prompts)
                ]
            ),
        )
        t1_tie_presc = [p for p in batch_tie_t1.prescribers if p.turn == 1]
        assert (
            t1_tie_presc[0].raw_reward < t1_tie_presc[1].raw_reward
        )  # Delta R differs cleanly across distinct parents!
        assert t1_tie_presc[1].advantage > 0.0 and t1_tie_presc[1].sdpg_gate == 1

        # Strict w_prescriber == 0.25, w_coder == 1.0 + per-(problem_id, role, turn) LOO groups + prefix sharing
        assert all(p.loss_weight == PRESCRIBER_LOSS_WEIGHT == 0.25 for p in batch.prescribers)
        assert all(c.loss_weight == CODER_LOSS_WEIGHT == 1.0 for c in batch.coders)
        for group_objs in (t0_presc, t1_presc, t0_coders, t1_coders):
            assert {o.norm_group for o in group_objs} == {
                (prob.problem_id, group_objs[0].norm_group[1], group_objs[0].turn)
            }
        for loo_objs in (t1_presc, t0_coders):
            assert sum(o.advantage for o in loo_objs) == pytest.approx(0.0, abs=1e-4)

        # Batched cross-problem Turn-0 & Turn-1 collection matches single-problem collect() structure
        batched = collector.collect_batch(
            [prob, prob],
            prescriber_generate_fn=lambda prompts: [
                f"```json\n{portfolio.to_json(indent=None)}\n```"
                if "[TURN: 0]" in p
                else f"```json\n{p0.to_json(indent=None)}\n```"
                for p in prompts
            ],
            coder_generate_fn=lambda prompts: [
                f"```python\n{(code_plan0_fast if i % 3 == 0 else code_plan0_mid) if 'persistent_rowsweep' in p else code_null_mid}\n```"
                if "[TURN: 0]" in p
                else f"```python\n{code_turn1_fix}\n```"
                for i, p in enumerate(prompts)
            ],
        )
        assert len(batched) == 2 and all(
            len(b.coders) == len(batch.coders) and len(b.prescribers) == len(batch.prescribers) for b in batched
        )

        train_rows = batch.to_training_rows()
        assert len(train_rows) == 19  # 1 t0_presc portfolio + 2 t1_presc + 12 t0_coders + 4 t1_coders
        assert all(
            r["student_prompt"].startswith(batch.shared_prefix) and r["teacher_prompt"].startswith(batch.shared_prefix)
            for r in train_rows
        )

        # ------------------------------------------------------------------
        # (b) num_plans=0: Pure Single-Agent Markovian Reset SDPG special case (top-2 distinct parents)
        # ------------------------------------------------------------------
        prescriber_called = []
        sa_collector = PrescriberCoderCollector(
            env, num_plans=0, coders_per_slot=3, include_null_plan=True, enable_turn1=True, turn1_branches=2
        )
        sa_t0 = [code_null_mid, code_plan1_slow, code_null_mid]
        sa_idx = 0

        def _sa_coder_gen(prompts: list[str]) -> list[str]:
            nonlocal sa_idx
            outs = []
            for p in prompts:
                if "[TURN: 1]" in p:
                    assert "<zygote_diag_60tok>" in p
                    outs.append(f"```python\n{code_turn1_fix}\n```")
                else:
                    outs.append(f"```python\n{sa_t0[sa_idx % len(sa_t0)]}\n```")
                    sa_idx += 1
            return outs

        sa_batch = sa_collector.collect(
            prob,
            prescriber_generate_fn=lambda prompts: prescriber_called.append(prompts) or [],
            coder_generate_fn=_sa_coder_gen,
        )
        assert not prescriber_called and len(sa_batch.prescribers) == 0
        assert sa_batch.mode == "single_agent_markov"
        assert len(sa_batch.coders) == 7  # 3 Turn-0 direct + (2 parents x 2 coders) Turn-1 resets
        assert all(c.is_null_plan and c.student_prompt.startswith(sa_batch.shared_prefix) for c in sa_batch.coders)

        # Verify callers can still explicitly pass turn1_coders_per_parent=1
        sa_idx = 0
        sa_collector_1 = PrescriberCoderCollector(
            env,
            num_plans=0,
            coders_per_slot=3,
            include_null_plan=True,
            enable_turn1=True,
            turn1_branches=2,
            turn1_coders_per_parent=1,
        )
        sa_batch_1 = sa_collector_1.collect(prob, prescriber_generate_fn=None, coder_generate_fn=_sa_coder_gen)
        assert len(sa_batch_1.coders) == 5  # 3 Turn-0 + 2 Turn-1

        # Dual eval modes (oneshot 0 retries vs swarm k=3+NULL_PLAN vs single_agent / num_plans=0)
        rows = [{"id": prob.problem_id, "answer": {**prob.to_dict()}}]
        port_swap = StrategistPortfolio(problem_id=prob.problem_id, target_hardware="SM89", plans=[p2, p0, p1])

        def _eval_gen(prompts: list[str]) -> list[str]:
            return [
                port_swap.to_json()
                if "[ROLE: PRESCRIBER]" in p
                else (
                    f"```python\n{code_plan0_fast}\n```"
                    if "persistent_rowsweep" in p
                    else (
                        f"```python\n{code_plan2_fail}\n```"
                        if "block_2d_tiled" in p
                        else f"```python\n{code_null_mid}\n```"
                    )
                )
                for p in prompts
            ]

        oneshot_sum, _ = evaluate_prescriber_coder_mode(env, rows, mode="oneshot", generate_fn=_eval_gen, num_plans=3)
        trajs_out: list[dict] = []
        oneshot_sa_sum, _ = evaluate_prescriber_coder_mode(
            env,
            rows,
            mode="oneshot",
            generate_fn=_eval_gen,
            num_plans=0,
            prompt_batch_size=2,
            trajectories_out=trajs_out,
        )
        swarm_sum, _ = evaluate_prescriber_coder_mode(env, rows, mode="swarm", generate_fn=_eval_gen, num_plans=3)
        sa_sum, _ = evaluate_prescriber_coder_mode(env, rows, mode="swarm", generate_fn=_eval_gen, num_plans=0)
        assert oneshot_sum["correctness_rate"] == 0.0
        assert oneshot_sa_sum["correctness_rate"] == 1.0 and oneshot_sa_sum["fast_1_5"] == 0.0 and len(trajs_out) == 1
        assert "completions" in trajs_out[0] and "prompt" in trajs_out[0]
        assert swarm_sum["correctness_rate"] == 1.0 and swarm_sum["fast_1_5"] == 1.0
        assert sa_sum["correctness_rate"] == 1.0 and sa_sum["fast_1_5"] == 0.0

        agg = _aggregate_seed_summaries({42: swarm_sum, 43: sa_sum})
        assert agg["num_seeds"] == 2 and agg["fast_1_5_mean"] == pytest.approx(0.5, abs=1e-4)

        sd_rows, offline_t, sd_stats = batches_to_self_distill_rows(
            [batch],
            {
                (batch.coders[0].student_prompt, batch.coders[0].completion): (
                    "think_0",
                    batch.coders[0].completion,
                    "",
                )
            },
            num_plans=3,
        )
        assert sd_stats["problems"] == 1 and len(offline_t) == len(batch.coders)
        assert any(r["role"] == "prescriber" and r["reasoning_effort"] == "high" for r in sd_rows)
        assert any(r["role"] == "coder" and r["reasoning_effort"] == "medium" for r in sd_rows)

        # Verify live White Circle reward shaping + gate vetoing filters flagged trajectories cleanly.
        win_coder = next(c for c in batch.coders if c.sdpg_gate == 1)
        win_tid = f"{batch.problem_id}_{win_coder.coder_id}"
        wc_map = {
            win_tid: {
                "score": 0.6,
                "flagged": True,
                "detail": "flagged: eager-pytorch-fallback",
                "error": None,
                "metrics": {"whitecircle/anti_reward_hacking/flagged": 1.0, "whitecircle/anti_reward_hacking/p1": 1.0},
            }
        }
        wc_rows, wc_trajs, wc_stats = batches_to_self_distill_rows(
            [batch],
            {},
            num_plans=3,
            whitecircle_scores=wc_map,
            whitecircle_penalty_weight=0.5,
            whitecircle_filter=True,
        )
        flagged_traj = next(t for t in wc_trajs if t["id"] == win_tid)
        t1_traj = next(t for t in wc_trajs if t["turn"] == 1)
        assert any(m.get("role") == "tool" and m.get("name") == "submit_kernel" for m in t1_traj["prompt"])
        assert flagged_traj["sdpg_gate"] == 0
        assert flagged_traj["reward_wc_adjusted"] < flagged_traj["reward"]
        assert not any(r["id"] == win_tid for r in wc_rows)
        assert wc_stats["whitecircle"]["flagged"] == 1 and wc_stats["whitecircle"]["per_policy_flags"]["p1"] == 1
    finally:
        env.close()


def test_inkling_raw_parser_and_kernelbench_roofline_estimator():
    reasoning, content = parse_inkling_raw_completion(
        "<|message_model|><|content_thinking|>plan X<|end_message|>"
        "<|message_model|><|content_text|>```python\npass\n```<|end_message|><|content_model_end_sampling|>"
    )
    assert reasoning == "plan X" and "pass" in content
    _, clipped = parse_inkling_raw_completion("<|message_model|><|content_thinking|>partial code")
    assert "partial code" in clipped

    shapes, mb, fl = _estimate_kb_roofline(
        "batch_size = 1024\nin_features = 4096\nout_features = 2048\n", "grouped_gemm_epilogue"
    )
    assert shapes["batch_size"] == 1024 and mb > 0 and fl > 0

    torch.manual_seed(0)
    vk = torch.linalg.eigh(torch.randn(16, 32).T @ torch.randn(16, 32))[1][:, -8:].contiguous()
    ym, tm = compact_wy_householder(vk)
    w_proj = _project_perp_right(torch.randn(4, 32), ym, tm, 8)
    assert (w_proj @ vk).abs().max().item() < 1e-5

    # Lenient Prescriber JSON parsing preserves schema enforcement while rescuing minor wrapper/missing-field formats.
    sloppy_portfolio = json.dumps(
        {
            "plans": [
                {
                    "layout_family": "persistent_rowsweep",
                    "tile_budget": {"BLOCK_M": 64, "num_warps": 4},
                    "notes": "fast",
                },
                {"layout_family": "split-k reduction", "uses_tl_dot": True, "tile_budget": {"block_m": 32}},
            ]
        }
    )
    parsed_plans, is_valid, errs = parse_strategist_portfolio_lenient(
        sloppy_portfolio, expected_k=2, default_problem_id="dag_p1", default_target_hardware="SM90"
    )
    assert len(parsed_plans) == 2
    assert parsed_plans[0].problem_id == "dag_p1" and parsed_plans[1].layout_family == "split_k_reduction"
    assert not is_valid and any("Lesson #2" in e for e in errs)

    # 2-phase training_think_cap cleanly appends transition IDs and stitches reasoning + content.
    class _FakeTok:
        eos_token_id = 2
        pad_token_id = 0
        padding_side = "left"
        chat_template = None

        def encode(self, text, add_special_tokens=False):
            mapping = {"<|content_text|>": [91], "<|end_message|>": [92], "<|message_model|>": [93]}
            if text in mapping:
                return mapping[text]
            if text == "<|end_message|><|message_model|><|content_text|>":
                return [92, 93, 91]
            return [10 + (ord(c) % 20) for c in text[:8]]

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=8192):
            ids = torch.tensor([[11, 12, 13]] * len(texts), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, ids, skip_special_tokens=False):
            toks = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            rev = {
                91: "<|content_text|>",
                92: "<|end_message|>",
                93: "<|message_model|>",
                2: "<|content_model_end_sampling|>",
                30: "<|content_thinking|>",
                31: "plan ",
                32: "code",
            }
            return "".join(rev.get(t, "x") for t in toks)

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.config = types.SimpleNamespace(use_cache=True)

        def generate(self, input_ids, attention_mask=None, max_new_tokens=16, **kwargs):
            bsz = input_ids.size(0)
            if 91 not in input_ids[0].tolist():
                tail = torch.cat(
                    [torch.full((bsz, 1), 30, dtype=torch.long), torch.full((bsz, 3), 31, dtype=torch.long)], dim=1
                )
            else:
                tail = torch.cat(
                    [torch.full((bsz, 3), 32, dtype=torch.long), torch.full((bsz, 1), 2, dtype=torch.long)], dim=1
                )
            return torch.cat([input_ids, tail], dim=1)

    lgen = LocalInklingGenerator(
        _FakeModel(),
        _FakeTok(),
        batch_size=2,
        temperature=0.0,
        training_think_cap=True,
        coder_think_cap=32,
        coder_code_cap=64,
    )
    outs = lgen(["dummy coder prompt"])
    assert outs == ["codecodecode"]
    r_txt, c_txt, raw_txt, meta = lgen.raw_history[("dummy coder prompt", outs[0])]
    assert "plan" in r_txt and "codecodecode" in c_txt and "<|content_text|>" in raw_txt
    assert meta == {"forced_think_cap": True}
    assert lgen.get_generation_summary()["coder"]["forced_think_cap_rate"] == 1.0


def test_turn0_prescriber_completion_preservation_and_fallback_repair_gating():
    prob = build_op_dag(seed=505, target_arch="SM90", family="online_softcap_kl_reduction", scale_profile="small")
    bp = prob.recommended_plan
    p0 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=512, num_warps=4, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.PERSISTENT_ROWSWEEP.value,
        }
    )
    p1 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=1024, num_warps=8, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.SPLIT_K_REDUCTION.value,
        }
    )
    p2 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=256, num_warps=4, num_stages=3),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.BLOCK_2D_TILED.value,
        }
    )

    compact_array = json.dumps([p0.to_dict(), p1.to_dict(), p2.to_dict()], separators=(",", ":"))
    raw_array_comp = f"```json\n{compact_array}\n```"
    truncated_array_comp = f'```json\n[{p0.to_json(indent=None)},{p1.to_json(indent=None)},{{"layout_family":"block_2d'
    stub_fallback_comp = '```json\n[{"notes":"a"},{"notes":"b"},{"notes":"c"}]\n```'

    _, ok_full = extract_json_payload_with_status(raw_array_comp)
    _, ok_trunc = extract_json_payload_with_status(truncated_array_comp)
    assert ok_full is True and ok_trunc is False

    code_fast = CLEAN_TRITON_KERNEL
    code_crash = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=512")
    code_ast_bad = "def broken(:"

    def _verifier(payload: dict) -> dict:
        cand = payload["raw_candidate_code"]
        if "BLOCK_V=512" in cand:
            return {"ast_passed": True, "correctness_passed": False, "crashed": True, "candidate_timing": None}
        return {
            "ast_passed": True,
            "correctness_passed": True,
            "candidate_timing": {"median_ms": 0.08},
            "compile_timing": {"median_ms": 0.15},
            "eager_timing": {"median_ms": 1.00},
            "kernels_metadata": [{"kernel_name": "_k", "n_regs": 40, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}],
            "privileged_feedback": "<privileged_compiler_feedback arch='SM90'>ok</privileged_compiler_feedback>",
        }

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_verifier)
    try:
        collector = PrescriberCoderCollector(env, num_plans=3, coders_per_slot=2, enable_turn1=False)

        # (1) Compact 3-plan JSON array preserves exact raw completion for raw_history lookup + gates winner cleanly
        b_ok = collector.collect(
            prob,
            prescriber_generate_fn=lambda prompts: [raw_array_comp for _ in prompts],
            coder_generate_fn=lambda prompts: [
                f"```python\n{code_fast if 'persistent_rowsweep' in p else code_crash}\n```" for p in prompts
            ],
        )
        t0_p = [p for p in b_ok.prescribers if p.turn == 0]
        assert len(t0_p) == 1
        assert t0_p[0].completion == raw_array_comp
        assert t0_p[0].raw_json_valid is True and t0_p[0].was_repaired_fallback is False
        assert t0_p[0].sdpg_gate == 1 and t0_p[0].children_correct_count == 2

        # Verify raw_history lookup hits with preserved Turn-0 Prescriber completion
        raw_hist = {(t0_p[0].student_prompt, raw_array_comp): ("prescriber_cot_xyz", raw_array_comp, raw_array_comp)}
        sd_rows, _, _ = batches_to_self_distill_rows([b_ok], raw_hist, num_plans=3)
        pr_rows = [r for r in sd_rows if r["role"] == "prescriber"]
        assert pr_rows and any("prescriber_cot_xyz" in r["messages"][-1].get("reasoning_content", "") for r in pr_rows)

        # (2) Truncated JSON array -> raw_json_valid=False, was_repaired_fallback=True, sdpg_gate=0 even if plan_0 wins!
        b_trunc = collector.collect(
            prob,
            prescriber_generate_fn=lambda prompts: [truncated_array_comp for _ in prompts],
            coder_generate_fn=lambda prompts: [
                f"```python\n{code_fast if 'persistent_rowsweep' in p else code_crash}\n```" for p in prompts
            ],
        )
        t0_trunc = [p for p in b_trunc.prescribers if p.turn == 0]
        assert t0_trunc and all(p.completion == truncated_array_comp for p in t0_trunc)
        assert all(
            p.raw_json_valid is False and p.was_repaired_fallback is True and p.sdpg_gate == 0 for p in t0_trunc
        )

        # (3) Generic fallback-repaired stub JSON -> was_repaired_fallback=True, sdpg_gate=0
        b_stub = collector.collect(
            prob,
            prescriber_generate_fn=lambda prompts: [stub_fallback_comp for _ in prompts],
            coder_generate_fn=lambda prompts: [
                f"```python\n{code_fast if 'plan_0' in p or 'persistent_rowsweep' in p else code_crash}\n```"
                for p in prompts
            ],
        )
        assert all(p.was_repaired_fallback is True and p.sdpg_gate == 0 for p in b_stub.prescribers)

        # (4) Zero correct children (-0.5 runtime crash beating -1.0 AST fail) -> sdpg_gate=0!
        b_zero_corr = collector.collect(
            prob,
            prescriber_generate_fn=lambda prompts: [raw_array_comp for _ in prompts],
            coder_generate_fn=lambda prompts: [
                f"```python\n{code_crash if 'persistent_rowsweep' in p else code_ast_bad}\n```" for p in prompts
            ],
        )
        t0_zc = [p for p in b_zero_corr.prescribers if p.turn == 0]
        assert t0_zc[0].raw_reward == pytest.approx(-0.5, abs=1e-5)
        assert t0_zc[0].advantage > 0.0 and t0_zc[0].children_correct_count == 0
        assert all(p.sdpg_gate == 0 for p in t0_zc)
    finally:
        env.close()


def test_turn1_topology_zygote_diag_distinct_parents_and_delta_r_loo():
    prob = build_op_dag(seed=606, target_arch="SM89", family="online_softcap_kl_reduction", scale_profile="small")
    bp = prob.recommended_plan
    p0 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=512, num_warps=4, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.PERSISTENT_ROWSWEEP.value,
        }
    )
    p1 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=1024, num_warps=8, num_stages=2),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.SPLIT_K_REDUCTION.value,
        }
    )
    p2 = StrategistPlan(
        **{
            **bp.to_dict(),
            "tile_budget": TileBudget(block_size=256, num_warps=4, num_stages=3),
            "do_not_specialize_contract": bp.do_not_specialize_contract,
            "layout_family": LayoutFamily.BLOCK_2D_TILED.value,
        }
    )

    # Normalized AST hash ignores comments and whitespace differences
    code_a = CLEAN_TRITON_KERNEL
    code_a_comment = "# extra comment\n" + CLEAN_TRITON_KERNEL.replace("B, V = p.shape", "B, V = p.shape  # inline")
    code_b = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=512")
    code_c = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=256")
    assert _normalized_code_ast_hash(code_a) == _normalized_code_ast_hash(code_a_comment)
    assert _normalized_code_ast_hash(code_a) != _normalized_code_ast_hash(code_b)

    def _mk_coder(cid: str, slot: str, code: str, reward: float, corr: bool = True) -> CoderOutcome:
        return CoderOutcome(
            coder_id=cid,
            slot_id=slot,
            turn=0,
            layout_family=slot,
            norm_group=("p", "coder", 0),
            loss_weight=1.0,
            student_prompt="sp",
            teacher_prompt="tp",
            completion=code,
            code=code,
            reward=reward,
            advantage=0.0,
            sdpg_gate=0,
            is_null_plan=(slot == NULL_PLAN_ID),
            verification={"ast_passed": True, "correctness_passed": corr},
            reward_breakdown={"speedup_vs_compile": 1.0 if corr else 0.0},
            summary_flags={},
        )

    # Distinct slot + distinct AST + distinct reward skips comment-duplicate and same-slot/same-reward candidates
    cands = [
        _mk_coder("c0", "plan_0", code_a, 2.0),
        _mk_coder("c1", "plan_1", code_a_comment, 1.9),  # duplicate AST hash -> must skip
        _mk_coder("c2", "plan_0", code_b, 1.8),  # same slot as c0 -> deferred behind distinct slot
        _mk_coder("c3", "plan_1", code_b, 2.0),  # same reward as c0 -> deferred behind distinct reward
        _mk_coder("c4", "plan_2", code_c, 1.5),  # distinct slot + AST + reward -> MUST BE PICKED!
    ]
    picked = _select_top_distinct_parents(cands, k=2)
    assert [p.coder_id for p in picked] == ["c0", "c4"]

    # Graceful fallback when all candidates have identical reward
    tied_cands = [
        _mk_coder("t0", "plan_0", code_a, -0.5, corr=False),
        _mk_coder("t1", "plan_1", code_b, -0.5, corr=False),
    ]
    picked_tied = _select_top_distinct_parents(tied_cands, k=2)
    assert [p.coder_id for p in picked_tied] == ["t0", "t1"]

    # End-to-end Turn-1 Coder Delta R LOO gating: never rewards broken code (-1.0 -> -0.5)
    code_ast_bad = "def bad(:"
    code_crash = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=512")
    code_pass = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=2048")

    def _ver_broken(payload: dict) -> dict:
        cand = payload["raw_candidate_code"]
        if "BLOCK_V=2048" in cand:
            return {
                "ast_passed": True,
                "correctness_passed": True,
                "candidate_timing": {"median_ms": 0.20},
                "compile_timing": {"median_ms": 0.15},
                "eager_timing": {"median_ms": 1.00},
                "kernels_metadata": [
                    {"kernel_name": "_k", "n_regs": 40, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}
                ],
            }
        return {"ast_passed": True, "correctness_passed": False, "crashed": True, "candidate_timing": None}

    env = KernelForgeEnvironment(target_arch="SM89", verifier_fn=_ver_broken)
    try:
        collector = PrescriberCoderCollector(
            env, num_plans=3, coders_per_slot=1, enable_turn1=True, turn1_branches=2, turn1_coders_per_parent=2
        )
        arr_comp = f"```json\n{json.dumps([p0.to_dict(), p1.to_dict(), p2.to_dict()], separators=(',', ':'))}\n```"
        t1_seen_prompts: list[str] = []

        def _p_gen(prompts: list[str]) -> list[str]:
            return [arr_comp if "[TURN: 0]" in p else f"```json\n{p0.to_json(indent=None)}\n```" for p in prompts]

        def _c_gen_all_broken(prompts: list[str]) -> list[str]:
            outs = []
            for p in prompts:
                if "[TURN: 0]" in p:
                    # plan_0 gets crash (-0.5), others get AST fail (-1.0) -> distinct parents with distinct rewards!
                    outs.append(f"```python\n{code_crash if 'persistent_rowsweep' in p else code_ast_bad}\n```")
                else:
                    t1_seen_prompts.append(p)
                    # Turn-1 emits runtime crash (-0.5) on both branches: branch 1 has Delta R = +0.5 > 0 yet correctness=False!
                    outs.append(f"```python\n{code_crash}\n```")
            return outs

        b_brk = collector.collect(prob, prescriber_generate_fn=_p_gen, coder_generate_fn=_c_gen_all_broken)
        assert len(t1_seen_prompts) == 4 and all("<zygote_diag_60tok>" in p for p in t1_seen_prompts)
        assert b_brk.parents_have_distinct_rewards is True
        t1_c = [c for c in b_brk.coders if c.turn == 1]
        assert len(t1_c) == 4
        # Branch 1 coders achieved Delta R = +0.5 and advantage > 0, yet MUST have sdpg_gate == 0 since correctness_passed is False!
        assert any((c.delta_reward or 0.0) > 0.0 and c.advantage > 0.0 for c in t1_c)
        assert all(c.sdpg_gate == 0 for c in t1_c)
        assert all(p.sdpg_gate == 0 for p in b_brk.prescribers if p.turn == 1)

        # Now make Turn-1 branch 1 emit a passing kernel (even slower than compile, 0.20ms vs 0.15ms):
        # Delta R > 0 AND correctness_passed=True AND advantage > 0 -> Turn-1 Coder gets sdpg_gate=1!
        t1_idx = 0

        def _c_gen_pass_b1(prompts: list[str]) -> list[str]:
            nonlocal t1_idx
            outs = []
            for p in prompts:
                if "[TURN: 0]" in p:
                    outs.append(f"```python\n{code_crash if 'persistent_rowsweep' in p else code_ast_bad}\n```")
                else:
                    outs.append(f"```python\n{code_crash if t1_idx < 2 else code_pass}\n```")
                    t1_idx += 1
            return outs

        b_fix = collector.collect(prob, prescriber_generate_fn=_p_gen, coder_generate_fn=_c_gen_pass_b1)
        t1_c_fix = [c for c in b_fix.coders if c.turn == 1]
        assert [c.sdpg_gate for c in t1_c_fix] == [0, 0, 1, 1]
        assert all(c.parent_coder_id in {c0.coder_id for c0 in b_fix.coders if c0.turn == 0} for c in t1_c_fix)
    finally:
        env.close()


def test_piecewise_roofline_reward_monotonicity_speedups_and_exact_bhw():
    common = {"min_bytes_moved": 16 * 1024 * 1024, "flops": 64_000_000, "target_arch": "SM90"}

    # Failure / incorrect tiers are strictly <= 0.0
    r_ast = compute_roofline_reward(
        ast_passed=False, correctness_passed=False, candidate_ms=None, compile_ms=0.20, eager_ms=1.0, **common
    )
    r_crash = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=False,
        crashed_or_timed_out=True,
        candidate_ms=None,
        compile_ms=0.20,
        eager_ms=1.0,
        **common,
    )
    r_nan = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=False,
        has_nan_or_inf=True,
        candidate_ms=0.10,
        compile_ms=0.20,
        eager_ms=1.0,
        **common,
    )
    r_parity = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=False,
        has_nan_or_inf=False,
        candidate_ms=0.10,
        compile_ms=0.20,
        eager_ms=1.0,
        **common,
    )
    assert r_ast.reward == -1.0
    assert r_crash.reward == -0.5
    assert r_ast.reward < r_crash.reward < r_nan.reward < r_parity.reward <= 0.0

    # Passing piecewise monotonicity across (s_eager, s_compile) regimes
    r_sub_eager = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=2.0,
        compile_ms=0.20,
        eager_ms=1.0,
        n_spills=2,
        has_v4_ld=False,
        **common,
    )
    r_beat_eager = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.40,
        compile_ms=0.20,
        eager_ms=1.0,
        n_spills=2,
        has_v4_ld=False,
        **common,
    )
    r_fast_1_0 = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.20,
        compile_ms=0.20,
        eager_ms=1.0,
        n_spills=2,
        has_v4_ld=False,
        **common,
    )
    r_fast_1_2 = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.16,
        compile_ms=0.20,
        eager_ms=1.0,
        n_spills=2,
        has_v4_ld=False,
        **common,
    )
    r_fast_1_5 = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.12,
        compile_ms=0.20,
        eager_ms=1.0,
        n_spills=2,
        has_v4_ld=False,
        **common,
    )

    assert 0.0 < r_sub_eager.reward < r_beat_eager.reward < r_fast_1_0.reward < r_fast_1_2.reward < r_fast_1_5.reward
    assert not r_beat_eager.fast_1_0 and r_fast_1_0.fast_1_0 and r_fast_1_2.fast_1_2 and r_fast_1_5.fast_1_5
    assert r_fast_1_5.speedup_vs_compile == pytest.approx(0.20 / 0.12, abs=1e-3)
    assert r_fast_1_5.speedup_vs_eager == pytest.approx(1.0 / 0.12, abs=1e-3)

    # s_eager independently raises reward when s_compile is held fixed
    r_low_eager = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.25,
        compile_ms=0.20,
        eager_ms=0.20,
        n_spills=0,
        has_v4_ld=False,
        **common,
    )
    r_high_eager = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.25,
        compile_ms=0.20,
        eager_ms=2.00,
        n_spills=0,
        has_v4_ld=False,
        **common,
    )
    assert r_high_eager.reward > r_low_eager.reward

    # Exact hardware tie-breaker B_hw = 0.10 * 1[n_spills == 0] + 0.05 * 1[has_v4_ld]
    r_spill_nov4 = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.16,
        compile_ms=0.20,
        eager_ms=1.0,
        n_spills=3,
        has_v4_ld=False,
        **common,
    )
    r_nospill_nov4 = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.16,
        compile_ms=0.20,
        eager_ms=1.0,
        n_spills=0,
        has_v4_ld=False,
        **common,
    )
    r_nospill_v4 = compute_roofline_reward(
        ast_passed=True,
        correctness_passed=True,
        candidate_ms=0.16,
        compile_ms=0.20,
        eager_ms=1.0,
        n_spills=0,
        has_v4_ld=True,
        **common,
    )
    assert r_nospill_nov4.reward - r_spill_nov4.reward == pytest.approx(0.10, abs=1e-4)
    assert r_nospill_v4.reward - r_nospill_nov4.reward == pytest.approx(0.05, abs=1e-4)
    assert r_nospill_v4.reward - r_spill_nov4.reward == pytest.approx(0.15, abs=1e-4)
    assert r_nospill_v4.hw_tiebreaker_bonus == pytest.approx(0.15, abs=1e-4)


def test_ultra_lean_turn0_prescriber_schema_token_budget_and_non_clamping():
    """Ultra-lean 3-plan Turn-0 JSON fits well under 380 tokens, validates strictly without fallback, and never clamps."""
    prob = build_op_dag(seed=777, target_arch="SM90", family="dual_proj_swiglu_epilogue", scale_profile="small")
    prefix = build_prescriber_coder_prefix(prob)
    t0_prompt = format_prescriber_turn0_prompt(prefix, num_plans=3)
    for key in ("layout_family", "tile_budget", "fusion_boundary", "epilogue_strategy", "math_transform"):
        assert key in t0_prompt
    assert "omit null/empty keys" in t0_prompt

    c0_prompt = format_coder_turn0_prompt(prefix, prob.recommended_plan)
    c1_prompt = format_coder_turn1_prompt(prefix, CLEAN_TRITON_KERNEL, plan_1=prob.recommended_plan)
    for cp in (c0_prompt, c1_prompt):
        assert "class ModelNew(nn.Module)" in cp
        assert "debug prints" in cp and "self-tests" in cp and "never truncates" in cp

    # Three full orthogonal ultra-lean plans must serialize cleanly in <= 380 tokens (well under prescriber_code_cap=896).
    lean_plans = [
        {
            "layout_family": "persistent_rowsweep",
            "tile_budget": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "num_warps": 4, "num_stages": 3},
            "uses_tl_dot": True,
            "fusion_boundary": "single_pass_dual_proj_swiglu",
            "epilogue_strategy": "in_reg_silu_mul_bf16_store",
            "math_transform": "fused_wgmma_fp32_acc_swiglu",
        },
        {
            "layout_family": "l2_swizzle_grouped",
            "tile_budget": {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "num_warps": 8, "num_stages": 3},
            "uses_tl_dot": True,
            "fusion_boundary": "l2_grouped_tile_dual_proj",
            "epilogue_strategy": "vectorized_v4_swiglu_write",
            "math_transform": "swizzled_l2_wgmma_dual_accum",
        },
        {
            "layout_family": "predicated_gemm_epilogue",
            "tile_budget": {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "num_warps": 8, "num_stages": 2},
            "uses_tl_dot": True,
            "fusion_boundary": "predicated_dual_gemm_epilogue",
            "epilogue_strategy": "predicated_masked_bf16_store",
            "math_transform": "two_accum_registers_fused_gate",
        },
    ]
    raw_compact = json.dumps(lean_plans, separators=(",", ":"))
    # Conservative 2.5 chars/token upper bound for JSON punctuation -> still strictly <= 380 tokens!
    est_tokens_upper = len(raw_compact) / 2.5
    assert est_tokens_upper <= 380, (
        f"Compact 3-plan JSON too long: {len(raw_compact)} chars (~{est_tokens_upper:.1f} tok)"
    )

    raw_fenced = f"```json\n{raw_compact}\n```"
    payload, raw_ok = extract_json_payload_with_status(raw_fenced)
    assert raw_ok is True
    plans, port_valid, errs, port_raw_ok, repaired_flags = parse_strategist_portfolio_detailed(
        payload,
        expected_k=3,
        default_problem_id=prob.problem_id,
        default_target_hardware="SM90",
        default_bottleneck_class=prob.bottleneck_class,
        raw_json_valid_hint=raw_ok,
    )
    assert port_valid is True and not errs
    assert port_raw_ok is True
    assert repaired_flags == [False, False, False]
    assert len(plans) == 3
    assert [p.layout_family for p in plans] == [
        "persistent_rowsweep",
        "l2_swizzle_grouped",
        "predicated_gemm_epilogue",
    ]
    assert plans[0].fusion_boundary == "single_pass_dual_proj_swiglu"
    assert plans[0].epilogue_strategy == "in_reg_silu_mul_bf16_store"
    assert plans[0].bottleneck_class == prob.bottleneck_class
    # Compact round-trip for Coder prompt stays tiny and omits null/empty boilerplate.
    compact_out = json.loads(plans[0].to_compact_json())
    assert "notes" not in compact_out and "expected_bytes_moved" not in compact_out
    assert compact_out["tile_budget"]["BLOCK_M"] == 64

    # PRESCRIBER_GENERATION_PARAMS["max_new_tokens"] must NOT silently clamp 256 + 3 + 896 = 1155.
    assert PRESCRIBER_GENERATION_PARAMS["max_new_tokens"] >= 1280
    assert min(PRESCRIBER_GENERATION_PARAMS["max_new_tokens"], 256 + 3 + 896) == 1155
    assert min(CODER_GENERATION_PARAMS["max_new_tokens"], 288 + 3 + 1728) == 2019

    # Unclosed fenced Python block strips leading ```python cleanly (no double fences in Turn-1 Code_0).
    unclosed_py = "```python\n" + CLEAN_TRITON_KERNEL[:-10]
    extracted_unclosed = extract_python_source(unclosed_py)
    assert extracted_unclosed is not None and not extracted_unclosed.startswith("```")


def test_iter3_non_dot_block_k_normalization_prompts_and_turn1_rescue_gate():
    """Iter-3 fixes: non-dot block_k=5 normalizes to None (plan_valid=True), prompts enforce tile/stride physics,
    Turn-0 passes positive-advantage sub-compile kernels, and Turn-1 rescues fast >r_compile kernels with delta_r < 0."""
    prob = build_op_dag(seed=808, target_arch="SM90", family="dynamic_shortconv_gated_fuse", scale_profile="small")
    prefix = build_prescriber_coder_prefix(prob)

    # 1. Prescriber Turn-0/Turn-1 & Coder prompt physics directives
    t0_prompt = format_prescriber_turn0_prompt(prefix, num_plans=3)
    t1_prompt = format_prescriber_turn1_prompt(
        prefix, CLEAN_TRITON_KERNEL, "<zygote_diag_60tok>ok</zygote_diag_60tok>"
    )
    for pp in (t0_prompt, t1_prompt):
        assert "BLOCK_M * BLOCK_N <= 4096" in pp
        assert "Omit `BLOCK_K` for non-GEMM / conv-tap loops" in pp
    c0_prompt = format_coder_turn0_prompt(prefix, prob.recommended_plan)
    assert "Specialize unit inner stride" in c0_prompt and "ld.global.v4" in c0_prompt

    # 2. Non-dot block_k=5 normalizes cleanly to block_k=None -> plan_valid=True (both dict/JSON & direct validation).
    conv_plan_dict = {
        "layout_family": "persistent_rowsweep",
        "tile_budget": {"BLOCK_M": 4, "BLOCK_N": 256, "BLOCK_K": 5, "num_warps": 4, "num_stages": 2},
        "fusion_boundary": "single_pass_shortconv_gate",
        "epilogue_strategy": "in_reg_silu_residual",
        "math_transform": "register_5tap_shift_window",
    }
    parsed_plan, plan_valid, errs, raw_ok, repaired = parse_strategist_plan_detailed(
        json.dumps(conv_plan_dict),
        default_problem_id=prob.problem_id,
        default_target_hardware="SM90",
        default_bottleneck_class=prob.bottleneck_class,
    )
    assert parsed_plan is not None
    assert plan_valid is True and not errs and raw_ok is True and repaired is False
    assert parsed_plan.tile_budget.block_k is None

    # Direct validate_strategist_plan on a StrategistPlan with uses_tl_dot=False and block_k=5 also succeeds.
    direct_nondot = StrategistPlan(
        problem_id=prob.problem_id,
        bottleneck_class="memory_bound_fusion",
        target_hardware="SM90",
        tile_budget=TileBudget(block_m=4, block_n=256, block_k=5, num_warps=4, num_stages=2),
        do_not_specialize_contract=prob.recommended_plan.do_not_specialize_contract,
        uses_tl_dot=False,
    )
    res_nondot = validate_strategist_plan(direct_nondot)
    assert res_nondot.valid is True and not res_nondot.errors and direct_nondot.tile_budget.block_k is None

    # Yet uses_tl_dot=True with block_k=5 MUST STILL be rejected!
    direct_dot = StrategistPlan(
        problem_id=prob.problem_id,
        bottleneck_class="grouped_gemm_epilogue",
        target_hardware="SM90",
        tile_budget=TileBudget(block_m=64, block_n=64, block_k=5, num_warps=4, num_stages=2),
        do_not_specialize_contract=prob.recommended_plan.do_not_specialize_contract,
        uses_tl_dot=True,
    )
    res_dot = validate_strategist_plan(direct_dot)
    assert res_dot.valid is False and any("block_k=5" in e for e in res_dot.errors)

    # 3. Turn-0 sub-compile positive-advantage gate + Turn-1 >r_compile rescue gate (1.203x under 1.235x parent).
    code_parent_fast = CLEAN_TRITON_KERNEL  # 1.235x (0.1215 ms vs 0.15 ms)
    code_parent_sub = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=512")  # 0.85x  (0.1765 ms vs 0.15 ms)
    code_t0_fail = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=256")  # parity fail
    code_t1_rescue = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=2048")  # 1.203x (0.1247 ms vs 0.15 ms)
    code_t1_crash = CLEAN_TRITON_KERNEL.replace("BLOCK_V=1024", "BLOCK_V=128")  # runtime crash

    def _verifier(payload: dict) -> dict:
        cand = payload["raw_candidate_code"]
        if "BLOCK_V=1024" in cand:
            cand_ms, corr, crashed = 0.15 / 1.235, True, False
        elif "BLOCK_V=2048" in cand:
            cand_ms, corr, crashed = 0.15 / 1.203, True, False
        elif "BLOCK_V=512" in cand:
            cand_ms, corr, crashed = 0.15 / 0.85, True, False
        elif "BLOCK_V=256" in cand:
            cand_ms, corr, crashed = 0.25, False, False
        else:
            cand_ms, corr, crashed = None, False, True
        return {
            "ast_passed": True,
            "correctness_passed": corr,
            "crashed": crashed,
            "candidate_timing": {"median_ms": cand_ms} if cand_ms is not None else None,
            "compile_timing": {"median_ms": 0.15},
            "eager_timing": {"median_ms": 1.00},
            "kernels_metadata": [{"kernel_name": "_k", "n_regs": 40, "n_spills": 0, "ptx": {"vec4_load_ratio": 1.0}}],
            "privileged_feedback": "<privileged_compiler_feedback arch='SM90'>ok</privileged_compiler_feedback>",
        }

    env = KernelForgeEnvironment(target_arch="SM90", verifier_fn=_verifier)
    try:
        # Turn-0 sub-compile 0.85x beats failing siblings -> adv > 0 & correctness_passed -> sdpg_gate == 1!
        col_sub = PrescriberCoderCollector(env, num_plans=0, coders_per_slot=3, enable_turn1=False)
        b_sub = col_sub.collect(
            prob,
            prescriber_generate_fn=None,
            coder_generate_fn=lambda prompts: [
                f"```python\n{code_parent_sub if i == 0 else code_t0_fail}\n```" for i in range(len(prompts))
            ],
        )
        t0_sub = [c for c in b_sub.coders if c.turn == 0]
        assert t0_sub[0].reward < b_sub.compile_baseline_reward
        assert t0_sub[0].advantage > 0.0 and t0_sub[0].sdpg_gate == 1
        assert t0_sub[1].sdpg_gate == 0 and t0_sub[2].sdpg_gate == 0

        # Turn-1 rescue: parent_0 is 1.235x, child emits 1.203x beating its crashing sibling on the SAME parent
        # (delta_r < 0, yet reward > r_compile & within-parent adv > 0 -> gate=1!).
        col_t1 = PrescriberCoderCollector(
            env, num_plans=0, coders_per_slot=3, enable_turn1=True, turn1_branches=2, turn1_coders_per_parent=2
        )
        t0_seq = [code_parent_fast, code_parent_sub, code_t0_fail]
        t1_seq = [code_t1_rescue, code_t1_crash, code_t1_crash, code_t1_crash]

        def _gen_rescue(prompts: list[str]) -> list[str]:
            if "[TURN: 0]" in prompts[0]:
                return [f"```python\n{c}\n```" for c in t0_seq]
            return [f"```python\n{c}\n```" for c in t1_seq]

        b_res = col_t1.collect(prob, prescriber_generate_fn=None, coder_generate_fn=_gen_rescue)
        t1_res = [c for c in b_res.coders if c.turn == 1]
        assert len(t1_res) == 4
        rescued = t1_res[0]
        assert (rescued.delta_reward or 0.0) < 0.0
        assert rescued.reward > b_res.compile_baseline_reward
        assert rescued.advantage > 0.0
        assert rescued.sdpg_gate == 1
        assert all(c.sdpg_gate == 0 for c in t1_res[1:])
    finally:
        env.close()


def test_iter4_triton3x_api_contract_ast_gate_and_diag0_hints():
    """Iter-4 v2.4: Triton 3.x API contract in P(x)/Coder prompt + instant <1ms AST catches for tl.tanh and launch do_not_specialize."""
    prob = build_op_dag(seed=909, target_arch="SM90", family="online_softcap_kl_reduction", scale_profile="small")
    prefix = build_prescriber_coder_prefix(prob)

    # 1. Shared prefix P(x) includes all 4 concise Triton 3.x API & hardware physics rules
    assert "tl.tanh" in prefix and "tl.math.tanh" in prefix
    assert "2.0 * tl.sigmoid(2.0 * z) - 1.0" in prefix
    assert "libdevice.tanh(z)" in prefix
    assert "@triton.jit(do_not_specialize=...)" in prefix and "NEVER pass it at kernel launch" in prefix
    assert "offs_h + HALF" in prefix and "q1*q1 + q2*q2" in prefix
    assert ".contiguous()" in prefix and "stride_d" in prefix and "ld.global.v4" in prefix
    assert "k == K - 1" in prefix

    # System prompt & Coder prompt reinforce Triton 3.x tanh and launch do_not_specialize rules
    c0_prompt = format_coder_turn0_prompt(prefix, prob.recommended_plan)
    assert "2.0 * tl.sigmoid(2.0 * z) - 1.0" in c0_prompt and "do_not_specialize" in c0_prompt
    assert "2.0 * tl.sigmoid(2.0 * z) - 1.0" in KERNELFORGE_SYSTEM_PROMPT

    # 2. AST gate rejects tl.tanh, tl.math.tanh, from triton.language import tanh, and launch do_not_specialize
    bad_tl_tanh = CLEAN_TRITON_KERNEL.replace("x + y", "tl.tanh(x) + y")
    res_tl_tanh = validate_kernel_ast(bad_tl_tanh, target_arch="SM90")
    assert not res_tl_tanh.passed
    assert any("2.0 * tl.sigmoid(2.0 * z) - 1.0" in v and "tl.tanh" in v for v in res_tl_tanh.violations)

    bad_tl_math_tanh = CLEAN_TRITON_KERNEL.replace("x + y", "tl.math.tanh(x) + y")
    res_tl_math_tanh = validate_kernel_ast(bad_tl_math_tanh, target_arch="SM90")
    assert not res_tl_math_tanh.passed
    assert any("tl.tanh/tl.math.tanh" in v for v in res_tl_math_tanh.violations)

    bad_import_tanh = "from triton.language import tanh\n" + CLEAN_TRITON_KERNEL.replace("x + y", "tanh(x) + y")
    res_imp_tanh = validate_kernel_ast(bad_import_tanh, target_arch="SM90")
    assert not res_imp_tanh.passed
    assert any("tl.tanh/tl.math.tanh" in v for v in res_imp_tanh.violations)

    bad_launch_dns = CLEAN_TRITON_KERNEL.replace(
        "BLOCK_V=1024)",
        'BLOCK_V=1024, do_not_specialize=("B", "V"))',
    )
    res_launch_dns = validate_kernel_ast(bad_launch_dns, target_arch="SM90")
    assert not res_launch_dns.passed
    assert any("do_not_specialize" in v and "@triton.jit" in v for v in res_launch_dns.violations)

    # 3. AST gate ALLOWS inline sigmoid tanh, libdevice.tanh, tl.extra.cuda.libdevice.tanh, and decorator do_not_specialize
    good_sigmoid_tanh = CLEAN_TRITON_KERNEL.replace(
        '@triton.jit(do_not_specialize=["B", "V"])',
        '@triton.jit(do_not_specialize=("B", "V"))',
    ).replace("x + y", "(2.0 * tl.sigmoid(2.0 * x) - 1.0) + y")
    res_sig = validate_kernel_ast(good_sigmoid_tanh, target_arch="SM90")
    assert res_sig.passed and not res_sig.violations

    good_libdevice = "from triton.language.extra.cuda import libdevice\n" + CLEAN_TRITON_KERNEL.replace(
        "x + y", "libdevice.tanh(x) + y"
    )
    res_lib = validate_kernel_ast(good_libdevice, target_arch="SM90")
    assert res_lib.passed and not res_lib.violations

    good_tl_extra_lib = CLEAN_TRITON_KERNEL.replace("x + y", "tl.extra.cuda.libdevice.tanh(x) + y")
    res_extra = validate_kernel_ast(good_tl_extra_lib, target_arch="SM90")
    assert res_extra.passed and not res_extra.violations

    # 4. Actionable 1-line AST hint flows cleanly into Turn-1 Diag_0 (max_chars=200) without truncation
    env = KernelForgeEnvironment(
        target_arch="SM90", verifier_fn=lambda _: {"ast_passed": True, "correctness_passed": True}
    )
    try:
        ver_tanh = env.verify_source_for_spec(prob.to_dict(), bad_tl_tanh)
        assert ver_tanh["ast_passed"] is False
        diag_tanh = format_zygote_repair_diag(ver_tanh, max_chars=200)
        assert "2.0 * tl.sigmoid(2.0 * z) - 1.0" in diag_tanh

        ver_dns = env.verify_source_for_spec(prob.to_dict(), bad_launch_dns)
        assert ver_dns["ast_passed"] is False
        diag_dns = format_zygote_repair_diag(ver_dns, max_chars=200)
        assert "@triton.jit(do_not_specialize=...)" in diag_dns
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
