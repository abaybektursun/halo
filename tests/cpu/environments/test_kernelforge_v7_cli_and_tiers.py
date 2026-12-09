#!/usr/bin/env python
"""CPU unit tests for KernelForge v2.1 Part 2:
- SM89/SM90/SM100/SM120 verifier arch resolution & CUDAZygotePool worker recycling/private caches
- Paired interleaved (seed_i, cand_i) log2/IQR/delta_noise/g_rel math
- Un-gameable saved-HBM tracking & AST anti-cheat
- Tier 0 -> 1 -> 2 -> 3 fast-fail cascade (signed bias, doc bleed, AdamW drift, batch invariance, opcheck)
- Deterministic @torch.library.custom_op auto-wrapper + meta/fake + torch.library.opcheck on CPU
- Stateless CLI (validate-spec, wrap-custom-op, optimize) + MAP-Elites 3D Pareto archive
- 3-Arm Matched-Budget Halo Benchmark Harness (verified unfused Halo targets + Efficiency/Pareto ledger)
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import queue
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from halo.environments.tasks.kernelforge.cli import (
    ArchiveCandidate,
    MAPElitesArchive,
    run_optimize_request,
    validate_request_spec,
)
from halo.environments.tasks.kernelforge.cli import (
    main as cli_main,
)
from halo.environments.tasks.kernelforge.custom_op import (
    OperatorSpec,
    OutputSpec,
    ScalarArgSpec,
    TensorArgSpec,
    WarmupShapeBucket,
    assert_batch_orthogonal_dispatch,
    generate_custom_op_module,
    select_batch_orthogonal_dispatch_regime,
    verify_custom_op_module_cpu,
)
from halo.environments.tasks.kernelforge.zygote_verifier import (
    CUDAZygotePool,
    _normalize_cached_baseline,
    _WorkerSlot,
    benchmark_paired_interleaved,
    cap_autotune_configs,
    check_do_not_specialize_violations,
    check_hbm_anticheat_ast,
    compute_paired_speedup_stats,
    compute_theoretical_occupancy,
    create_safe_mp_context,
    format_privileged_teacher_feedback,
    measure_saved_hbm_bytes,
    normalized_code_ast_hash,
    resolve_verifier_hardware_spec,
    run_5step_adamw_drift_check,
    run_batch_invariance_probe,
    run_tier0_ast_gate,
    run_tier1_doc_bleed_check,
    run_tier1_micro_fp64_parity,
    safe_drain_mp_queue,
    verify_tiered,
)
from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (
    CandidateTraceEvent,
    MatchedBudgetSpec,
    compute_target_comparison_ledger,
    summarize_benchmark_traces,
)
from scripts.environments.evaluation.halobench_targets import (
    PRIMARY_HALO_TARGET_IDS,
    build_halo_unfused_targets,
    verify_halo_target_references,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]

_CLEAN_TRITON_KERNEL = """import torch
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
@triton.jit(do_not_specialize=["N"])
def _v7_scale_kernel(x_ptr, out_ptr, N, scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val * scale, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        _v7_scale_kernel[grid](x, out, n, 2.0)
        return out
"""


# ---------------------------------------------------------------------------
# 1. Blackwell SM100/SM120 Support, Worker Recycling, Private Caches & Baselines
# ---------------------------------------------------------------------------


def test_verifier_hardware_spec_supports_sm89_sm90_sm100_sm120():
    assert resolve_verifier_hardware_spec("SM89").arch_key == "SM89"
    assert resolve_verifier_hardware_spec((8, 9)).arch_key == "SM89"
    assert resolve_verifier_hardware_spec("SM90").arch_key == "SM90"
    assert resolve_verifier_hardware_spec("H200").arch_key == "SM90"
    assert resolve_verifier_hardware_spec((9, 0)).arch_key == "SM90"

    sm100 = resolve_verifier_hardware_spec((10, 0))
    assert sm100.arch_key == "SM100"
    assert sm100.supports_wgmma is True
    assert resolve_verifier_hardware_spec("B200").arch_key == "SM100"
    assert resolve_verifier_hardware_spec((10, 3)).arch_key == "SM100"

    sm120 = resolve_verifier_hardware_spec((12, 0))
    assert sm120.arch_key == "SM120"
    assert sm120.supports_wgmma is False
    assert resolve_verifier_hardware_spec("RTX5090").arch_key == "SM120"
    assert resolve_verifier_hardware_spec((12, 1)).arch_key == "SM120"

    with pytest.raises(ValueError):
        resolve_verifier_hardware_spec("SM70")

    # Occupancy, autotune capping, feedback formatting, and Tier 0 all work cleanly on SM100 & SM120
    for arch in ("SM89", "SM90", "SM100", "SM120"):
        occ = compute_theoretical_occupancy(n_regs=64, shared_bytes=32768, num_warps=4, arch=arch)
        assert 0.0 < occ.theoretical_occupancy <= 1.0
        capped, rep = cap_autotune_configs(_CLEAN_TRITON_KERNEL, target_arch=arch, max_configs=2)
        assert capped and rep.kept_configs <= 2
        fb = format_privileged_teacher_feedback(target_arch=arch, kernels_meta=[])
        assert f"arch={arch!r}" in fb
        t0 = run_tier0_ast_gate(_CLEAN_TRITON_KERNEL, target_arch=arch)
        assert t0["passed"] is True and t0["arch_key"] == arch


def test_zygote_pool_defaults_recycling_private_cache_and_safe_mp(tmp_path):
    sig = inspect.signature(CUDAZygotePool.__init__)
    assert sig.parameters["eval_timeout_s"].default == 40.0
    assert sig.parameters["max_evals_per_worker"].default == 128
    assert sig.parameters["allow_tf32"].default is True

    # Test _normalize_cached_baseline
    norm_f = _normalize_cached_baseline(cached_baseline_ms=1.25)
    assert norm_f is not None
    assert norm_f["eager_timing"]["median_ms"] == pytest.approx(1.25)
    assert norm_f["compile_timing"]["median_ms"] == pytest.approx(1.25)

    norm_d = _normalize_cached_baseline(cached_baseline_ms={"eager_ms": 2.0, "compile_ms": 1.1})
    assert norm_d is not None
    assert norm_d["eager_timing"]["median_ms"] == pytest.approx(2.0)
    assert norm_d["compile_timing"]["median_ms"] == pytest.approx(1.1)

    # Test _kill_slot cleans private TRITON_CACHE_DIR and _maybe_recycle_slot triggers at threshold
    cache_dir = tmp_path / "triton_cache_w0"
    cache_dir.mkdir()
    (cache_dir / "dummy.cubin").write_bytes(b"cubin")

    class _FakeSock:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    pool = object.__new__(CUDAZygotePool)
    pool.max_evals_per_worker = 2
    pool.allow_tf32 = True
    pool.l2_flush_mb = 160
    pool._lock = __import__("threading").Lock()
    pool._baseline_cache = {}
    pool.workers_recycled = 0

    slot = _WorkerSlot(
        worker_id=0,
        pid=99999999,
        conn=_FakeSock(),  # type: ignore[arg-type]
        cuda_init_ms=10.0,
        gpu_name="FakeGPU",
        arch_key="SM100",
        eval_count=1,
        triton_cache_dir=str(cache_dir),
    )
    # Below threshold -> no recycle
    same_slot, recycled, _, _ = pool._maybe_recycle_slot(slot)
    assert recycled is False and same_slot is slot and cache_dir.exists()

    # Register external cached baselines under distinct allow_tf32 toggles
    k_tf32 = pool.register_cached_baseline(
        reference_code="class Model: pass", arch_key="SM100", allow_tf32=True, cached_baseline_ms=0.8
    )
    k_ieee = pool.register_cached_baseline(
        reference_code="class Model: pass", arch_key="SM100", allow_tf32=False, cached_baseline_ms=1.5
    )
    assert k_tf32 != k_ieee
    assert pool._baseline_cache[k_tf32]["compile_timing"]["median_ms"] == pytest.approx(0.8)
    assert pool._baseline_cache[k_ieee]["compile_timing"]["median_ms"] == pytest.approx(1.5)

    # At threshold -> recycle + private TRITON_CACHE_DIR cleaned
    fresh_slot = _WorkerSlot(
        worker_id=1,
        pid=99999998,
        conn=_FakeSock(),  # type: ignore[arg-type]
        cuda_init_ms=10.0,
        gpu_name="FakeGPU",
        arch_key="SM100",
        eval_count=0,
        triton_cache_dir=str(tmp_path / "triton_cache_w1"),
    )

    def _fake_recover(failed_slot: _WorkerSlot):
        pool._kill_slot(failed_slot)
        return fresh_slot, 1.5, "standby_promote"

    pool._recover_worker = _fake_recover  # type: ignore[method-assign]
    slot.eval_count = 2
    next_slot, recycled2, rec_ms, rec_mode = pool._maybe_recycle_slot(slot)
    assert recycled2 is True
    assert next_slot is fresh_slot
    assert pool.workers_recycled == 1
    assert rec_mode == "recycle:standby_promote"
    assert rec_ms == pytest.approx(1.5)
    assert not cache_dir.exists()

    # Safe multiprocessing context & queue draining
    ctx = create_safe_mp_context("forkserver")
    assert ctx.get_start_method() in ("forkserver", "spawn")
    q: queue.Queue[int] = queue.Queue()
    q.put(1)
    q.put(2)
    assert safe_drain_mp_queue(q, timeout_s=0.01) == [1, 2]


# ---------------------------------------------------------------------------
# 2. Paired Interleaved Benchmarking & Log2/IQR/Noise-Hinge Math
# ---------------------------------------------------------------------------


def test_paired_interleaved_math_and_thermal_drift_cancellation(monkeypatch):
    n = 15
    # Exact identical timing -> g_rel == 0, delta_noise == log2(1/0.97)
    same = compute_paired_speedup_stats([1.0] * n, [1.0] * n)
    expected_floor = math.log2(1.0 / 0.97)
    assert same["median_d"] == pytest.approx(0.0, abs=1e-6)
    assert same["iqr_d"] == pytest.approx(0.0, abs=1e-6)
    assert same["delta_noise"] == pytest.approx(expected_floor, abs=1e-6)
    assert same["g_rel"] == pytest.approx(0.0, abs=1e-6)

    # Shared thermal drift (1.0 -> 1.7 ms) with constant 1.25x speedup cancels cleanly in paired d_i!
    drift_seed = [1.0 + 0.05 * i for i in range(n)]
    drift_cand = [t / 1.25 for t in drift_seed]
    st = compute_paired_speedup_stats(drift_seed, drift_cand)
    assert st["iqr_d"] == pytest.approx(0.0, abs=1e-6)
    assert st["median_d"] == pytest.approx(math.log2(1.25), abs=1e-5)
    assert st["g_rel"] == pytest.approx(math.log2(1.25) - expected_floor, abs=1e-5)
    assert st["median_speedup"] == pytest.approx(1.25, abs=1e-4)

    # High paired IQR widens delta_noise above the 3% floor
    noisy_seed = [1.0] * n
    noisy_cand = [0.5 if i % 2 == 0 else 1.1 for i in range(n)]
    noisy = compute_paired_speedup_stats(noisy_seed, noisy_cand)
    assert noisy["iqr_d"] > 0.5
    assert noisy["delta_noise"] > expected_floor

    # Verify benchmark_paired_interleaved interleaves (seed_i, cand_i) with L2 flush & device sync before end_ev
    trace: list[str] = []
    ev_n = {"i": 0}
    durations = [
        2.0,
        1.0,
        1.0,
        2.0,
    ]  # 2 counterbalanced pairs: (seed=2.0, cand=1.0), (cand=1.0, seed=2.0) -> 2.0x speedup

    class _FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            ev_n["i"] += 1
            self.idx = ev_n["i"]
            self.is_start = self.idx % 2 == 1

        def record(self) -> None:
            trace.append("start" if self.is_start else "end")

        def synchronize(self) -> None:
            trace.append("ev_sync")

        def elapsed_time(self, other) -> float:
            pair_call_idx = (self.idx - 1) // 2
            return durations[pair_call_idx]

    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: trace.append("dev_sync"))

    dummy_l2 = torch.zeros(4, dtype=torch.int32)
    paired = benchmark_paired_interleaved(
        lambda x: (trace.append("seed") or x),
        lambda x: (trace.append("cand") or x),
        [torch.ones(4)],
        l2_flush_buf=dummy_l2,
        warmup=0,
        iters=2,
        use_cuda_events=True,
    )
    assert paired["iters"] == 2
    assert paired["median_d"] == pytest.approx(1.0, abs=1e-5)
    assert paired["median_speedup"] == pytest.approx(2.0, abs=1e-4)
    # Counterbalanced interleaved launch order: (seed, cand), (cand, seed)
    launches = [x for x in trace if x in ("seed", "cand")]
    assert launches == ["seed", "cand", "cand", "seed"]
    # Every launch is followed immediately by dev_sync then end
    for pos, tok in enumerate(trace):
        if tok in ("seed", "cand"):
            assert trace[pos + 1 : pos + 3] == ["dev_sync", "end"]


# ---------------------------------------------------------------------------
# 3. Un-Gameable Saved-HBM Tracking & Anti-Cheat
# ---------------------------------------------------------------------------


def test_hbm_anticheat_ast_and_saved_tensors_hooks_tracking():
    cheat_snippets = [
        "from torch.autograd.graph import saved_tensors_hooks\nclass M: pass",
        "def f(x):\n    return x.pin_memory()",
        "def f(x):\n    return torch.empty(4, pin_memory=True)",
        "def f(x):\n    return x.cpu()",
        "def f(x):\n    return x.to('cpu')",
        "def f(x):\n    return x.to(torch.device('cpu'))",
        "def f(x):\n    torch.cuda.reset_peak_memory_stats()\n    return x",
    ]
    for src in cheat_snippets:
        viols = check_hbm_anticheat_ast(src)
        assert viols, f"Expected HBM anti-cheat rejection for: {src}"

    assert check_hbm_anticheat_ast(_CLEAN_TRITON_KERNEL) == []

    # Autograd saved_tensors_hooks catches extra intermediate activations vs input storage
    class _TwoStageOp(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.sigmoid(x)  # saves intermediate h (new storage!) for backward
            return h * h

    x = torch.randn(16, 32, dtype=torch.float32, requires_grad=True)
    # On CPU with require_cuda=False: passes and records > 0 extra saved bytes
    rep_cpu = measure_saved_hbm_bytes(_TwoStageOp(), [x], require_cuda=False)
    assert rep_cpu["passed"] is True
    assert rep_cpu["cheat_detected"] is False
    assert rep_cpu["hook_saved_extra_bytes"] >= x.numel() * x.element_size()
    assert rep_cpu["saved_hbm_bytes"] == rep_cpu["hook_saved_extra_bytes"]

    # On CPU with require_cuda=True: flags non-CUDA saved tensor cheat!
    rep_cuda_req = measure_saved_hbm_bytes(_TwoStageOp(), [x], require_cuda=True)
    assert rep_cuda_req["passed"] is False
    assert rep_cuda_req["cheat_detected"] is True
    assert rep_cuda_req["all_saved_on_cuda"] is False


# ---------------------------------------------------------------------------
# 4. Tier 0 -> 1 -> 2 -> 3 Fast-Fail Cascade
# ---------------------------------------------------------------------------


def test_tier0_dns_copy_guard_and_tier1_signed_bias_and_doc_bleed():
    # Tier 0 catches do_not_specialize on alignment-critical arg (stride_x / HIDDEN_DIM)
    bad_dns = _CLEAN_TRITON_KERNEL.replace('do_not_specialize=["N"]', 'do_not_specialize=["stride_x", "HIDDEN_DIM"]')
    assert len(check_do_not_specialize_violations(bad_dns)) == 2
    t0_bad = run_tier0_ast_gate(bad_dns, target_arch="SM90")
    assert t0_bad["passed"] is False

    # AST identity hash ignores comments, docstrings, and whitespace
    commented_copy = "# extra comment\n\n" + _CLEAN_TRITON_KERNEL.replace("val * scale", "val  *  scale")
    assert normalized_code_ast_hash(_CLEAN_TRITON_KERNEL) == normalized_code_ast_hash(commented_copy)
    t0_copy = run_tier0_ast_gate(commented_copy, seed_code=_CLEAN_TRITON_KERNEL, target_arch="SM90")
    assert t0_copy["passed"] is True
    assert t0_copy["is_ast_identical_to_seed"] is True

    # Tier 1 catches systematic signed bias > 2e-3 even when rel_l2 < 2.5e-2 in bf16
    class _RefScale(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    class _BiasedScale(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0 + 0.01  # systematic +0.01 bias exceeds 2e-3 signed bias limit

    micro_in = [torch.randn(1024, 32, dtype=torch.bfloat16)]
    t1_good = run_tier1_micro_fp64_parity(_RefScale(), _RefScale(), micro_in, max_micro_n=256)
    assert t1_good["passed"] is True
    assert t1_good["worst_signed_bias"] <= 2e-3

    t1_bias = run_tier1_micro_fp64_parity(_RefScale(), _BiasedScale(), micro_in, max_micro_n=256)
    assert t1_bias["passed"] is False
    assert any("Signed bias" in c["error"] for c in t1_bias["case_reports"])

    # Tier 1 bidirectional packed-doc bleed test
    def _doc_isolated_conv(x: torch.Tensor, seq_idx: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        same_prev = seq_idx[:, 1:] == seq_idx[:, :-1]
        out[:, 1:] = out[:, 1:] + torch.where(same_prev.unsqueeze(-1), 0.5 * x[:, :-1], torch.zeros_like(x[:, :-1]))
        return out

    def _leaky_conv(x: torch.Tensor, seq_idx: torch.Tensor) -> torch.Tensor:
        # Ignores seq_idx -> leaks doc0 into doc1!
        out = x.clone()
        out[:, 1:] = out[:, 1:] + 0.5 * x[:, :-1]
        return out

    seq_in = [torch.randn(2, 16, 8, dtype=torch.float32)]
    bleed_ok = run_tier1_doc_bleed_check(_doc_isolated_conv, seq_in, doc_boundary_arg="seq_idx", seq_dim=1)
    assert bleed_ok["passed"] is True
    assert bleed_ok["forward_bleed_max_abs"] == 0.0
    assert bleed_ok["backward_bleed_max_abs"] == 0.0

    bleed_bad = run_tier1_doc_bleed_check(_leaky_conv, seq_in, doc_boundary_arg="seq_idx", seq_dim=1)
    assert bleed_bad["passed"] is False
    assert bleed_bad["forward_bleed_max_abs"] > 0.1


def test_verify_tiered_fast_fail_and_tier3_adamw_batch_invariance():
    # Fast-fail at Tier 0 does not run Tier 1/2/3
    bad_code = "class ModelNew:\n    def forward(self, x):\n        return x.cpu()\n"
    res_t0 = verify_tiered(candidate_code=bad_code, target_arch="SM120", max_tier=3)
    assert res_t0["passed"] is False
    assert res_t0["failed_tier"] == 0
    assert res_t0["tier1"] is None

    # Full Tier 0 -> 1 -> 2 -> 3 pass on CPU with clean reference/candidate pair
    class _AffineOp(nn.Module):
        def __init__(self, drift: float = 0.0) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(16) * 0.75)
            self.drift = drift

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.w + self.drift * x.pow(2)

    ref_m = _AffineOp(drift=0.0)
    cand_m = _AffineOp(drift=0.0)
    base_in = [torch.randn(8, 16, dtype=torch.float32)]
    row0 = base_in[0][:1]
    batch_probe = {
        1: [row0.clone()],
        4: [torch.cat([row0, torch.randn(3, 16)], dim=0)],
        16: [torch.cat([row0, torch.randn(15, 16)], dim=0)],
    }

    res_full = verify_tiered(
        candidate_code=_CLEAN_TRITON_KERNEL,
        ref_mod=ref_m,
        cand_mod=cand_m,
        seed_mod=ref_m,
        base_inputs=base_in,
        target_arch="SM100",
        max_tier=3,
        warmup_iters=1,
        bench_iters=3,
        require_cuda_hbm=False,
        tier3_batch_invariance_inputs=batch_probe,
    )
    assert res_full["passed"] is True
    assert res_full["highest_tier_passed"] == 3
    assert res_full["tier3"]["adamw_5step"]["passed"] is True
    assert res_full["tier3"]["autocast_checkpoint"]["passed"] is True
    assert res_full["tier3"]["batch_invariance"]["passed"] is True

    # Tier 3 AdamW catches > 0.5% drift
    drifted = run_5step_adamw_drift_check(_AffineOp(0.0), _AffineOp(0.25), base_in, steps=5, max_loss_drift_rel=0.005)
    assert drifted["passed"] is False
    assert drifted["max_rel_drift"] > 0.005

    # Batch-invariance probe catches batch-dependent dispatch break
    def _batch_breaking_op(x: torch.Tensor) -> torch.Tensor:
        return x * 2.0 if x.shape[0] < 8 else x * 2.05

    bi_bad = run_batch_invariance_probe(_batch_breaking_op, batch_probe, tol=1e-4)
    assert bi_bad["passed"] is False
    assert bi_bad["max_abs_diff"] > 1e-3


# ---------------------------------------------------------------------------
# 5. Deterministic @torch.library.custom_op Auto-Wrapper + CPU opcheck
# ---------------------------------------------------------------------------


def test_custom_op_wrapper_single_output_autograd_and_opcheck_on_cpu():
    kernel_src = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, residual: torch.Tensor, hidden: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        return residual + scale * hidden
"""
    bwd_src = """def _kf_backward(ctx, grad_out):
    scale = ctx.scale
    return grad_out, grad_out * scale, None
"""
    spec = OperatorSpec(
        op_name="v7_test_res_mix",
        namespace="halo_kf_test",
        tensor_args=(
            TensorArgSpec(name="residual", dtype="float64", shape_expr=("B", "D"), requires_grad=True),
            TensorArgSpec(name="hidden", dtype="float64", shape_expr=("B", "D"), requires_grad=True),
        ),
        scalar_args=(ScalarArgSpec(name="scale", py_type="float", default=1.0),),
        outputs=(OutputSpec(name="out", shape_expr="tuple(residual.shape)", dtype_expr="residual.dtype"),),
        warmup_buckets=(
            WarmupShapeBucket(shapes={"residual": (4, 8), "hidden": (4, 8)}, scalar_kwargs={"scale": 1.5}, label="b4"),
        ),
        batch_invariance=True,
        backward_code=bwd_src,
        saved_scalar_names=("scale",),
        description="Unit-test residual mix op",
    )
    gen = generate_custom_op_module(spec, kernel_src)
    assert gen.ast_valid is True
    assert gen.has_autograd is True
    assert "@torch.library.custom_op('halo_kf_test::v7_test_res_mix'" in gen.code
    assert ".register_fake" in gen.code
    assert ".register_autograd(" in gen.code
    assert "def warm_kernels(" in gen.code
    ast.parse(gen.code)

    x = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    y = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    ver = verify_custom_op_module_cpu(gen, (x, y, 1.5), check_meta=True, check_opcheck=True, check_warmup=True)
    assert ver["passed"] is True
    assert ver["meta_passed"] is True
    assert ver["meta_shapes"] == [[4, 8]]
    assert ver["opcheck_passed"] is True
    assert ver["warmed_buckets"] == 1
    assert "test_faketensor" in ver["opcheck_checks"]
    assert "test_autograd_registration" in ver["opcheck_checks"]


def test_custom_op_wrapper_multi_output_and_batch_orthogonal_dispatch():
    kernel_src = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vals, idx = torch.topk(logits, k=2, dim=-1)
        return idx, vals
"""
    spec = OperatorSpec(
        op_name="v7_test_router_topk",
        namespace="halo_kf_test",
        tensor_args=(TensorArgSpec(name="logits", dtype="float32", shape_expr=("N", "E")),),
        outputs=(
            OutputSpec(name="indices", shape_expr="(logits.shape[0], 2)", dtype_expr="torch.int64"),
            OutputSpec(name="weights", shape_expr="(logits.shape[0], 2)", dtype_expr="logits.dtype"),
        ),
        warmup_buckets=(WarmupShapeBucket(shapes={"logits": (8, 16)}, label="n8"),),
        batch_invariance=True,
    )
    gen = generate_custom_op_module(spec, kernel_src)
    ver = verify_custom_op_module_cpu(gen, (torch.randn(8, 16),), check_meta=True, check_opcheck=True)
    assert ver["passed"] is True
    assert ver["meta_shapes"] == [[8, 2], [8, 2]]

    # Batch-orthogonal dispatch helper checks
    assert assert_batch_orthogonal_dispatch(seq_len=16, hidden_dim=2048, batch_invariance=True) is True
    cfg_inv_1 = select_batch_orthogonal_dispatch_regime(1, 16, 2048, batch_invariance=True)
    cfg_inv_64 = select_batch_orthogonal_dispatch_regime(64, 16, 2048, batch_invariance=True)
    assert cfg_inv_1["split_k"] == 1 and cfg_inv_64["split_k"] == 1 and cfg_inv_1["batch_orthogonal"] is True

    # When batch_invariance=False, low-occupancy shapes may enable split_k
    cfg_noninv_1 = select_batch_orthogonal_dispatch_regime(1, 16, 2048, batch_invariance=False)
    cfg_noninv_64 = select_batch_orthogonal_dispatch_regime(64, 16, 2048, batch_invariance=False)
    assert cfg_noninv_1["split_k"] == 4 and cfg_noninv_64["split_k"] == 1


# ---------------------------------------------------------------------------
# 6. Stateless CLI & MAP-Elites Archive
# ---------------------------------------------------------------------------


def test_map_elites_archive_and_stateless_cli_subcommands(tmp_path):
    # MAP-Elites archive dominance, AST deduplication, and top-M layout diversity
    archive = MAPElitesArchive()
    c1 = ArchiveCandidate(
        "c1", "x = 1", "persistent_rowsweep", speedup_geo=1.5, speedup_min=1.2, saved_hbm_bytes=10_000_000
    )
    c1_dup = ArchiveCandidate(
        "c1_dup",
        "# comment\nx = 1",
        "persistent_rowsweep",
        speedup_geo=1.5,
        speedup_min=1.2,
        saved_hbm_bytes=10_000_000,
    )
    c2 = ArchiveCandidate(
        "c2", "x = 2", "block_2d_tiled", speedup_geo=1.3, speedup_min=1.1, saved_hbm_bytes=128_000_000
    )
    c3 = ArchiveCandidate(
        "c3", "x = 3", "l2_swizzle_grouped", speedup_geo=1.1, speedup_min=1.05, saved_hbm_bytes=5_000_000
    )

    assert archive.add(c1) is True
    assert archive.add(c1_dup) is False  # AST-identical duplicate rejected
    assert archive.add(c2) is True  # Pareto non-dominated (higher HBM savings)
    assert archive.add(c3) is True  # Different niche cell

    front_ids = {c.candidate_id for c in archive.pareto_front()}
    assert front_ids == {"c1", "c2"}  # c3 is strictly dominated by c1
    top2 = archive.top_m(2)
    assert {c.candidate_id for c in top2} == {"c1", "c2"}
    assert top2[0].scalar_fitness >= top2[1].scalar_fitness

    # Stateless CLI: validate-spec (valid + invalid)
    spec = OperatorSpec(
        op_name="v7_cli_scale",
        namespace="halo_kf_cli",
        tensor_args=(TensorArgSpec(name="x", dtype="float32", shape_expr=("B", "D")),),
        outputs=(OutputSpec(name="out", shape_expr="tuple(x.shape)", dtype_expr="x.dtype"),),
        warmup_buckets=(WarmupShapeBucket(shapes={"x": (4, 16)}, label="b4"),),
    )
    ref_code = """import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return x * 2.0

def get_inputs():
    return [torch.randn(8, 16, dtype=torch.float32)]
"""
    cand_code = """import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def forward(self, x):
        return x * 2.0
"""
    req_payload = {
        "target_arch": "SM100",
        "operator_spec": spec.to_dict(),
        "reference_code": ref_code,
        "bypass_ast_gate": True,  # pure-CPU candidate has no @triton.jit
        "max_tier": 3,
        "cached_baseline_ms": 0.5,
        "candidates": [
            {
                "candidate_id": "cand_0",
                "layout_family": "persistent_rowsweep",
                "code": cand_code,
                "local_tokens": 350,
                "decode_s": 0.8,
            }
        ],
    }
    req_path = tmp_path / "req.json"
    req_path.write_text(json.dumps(req_payload), encoding="utf-8")

    val_out = tmp_path / "val.json"
    assert cli_main(["validate-spec", "--spec", str(req_path), "--out", str(val_out)]) == 0
    val_rep = json.loads(val_out.read_text(encoding="utf-8"))
    assert val_rep["valid"] is True and val_rep["target_arch"] == "SM100"

    bad_spec_path = tmp_path / "bad.json"
    bad_spec_path.write_text(json.dumps({"op_name": "123_invalid", "target_arch": "SM70"}), encoding="utf-8")
    assert cli_main(["validate-spec", "--spec", str(bad_spec_path)]) == 2
    assert validate_request_spec({"op_name": "bad", "tensor_args": []})["valid"] is False

    # Stateless CLI: wrap-custom-op
    kern_path = tmp_path / "win.py"
    kern_path.write_text(cand_code, encoding="utf-8")
    wrap_out = tmp_path / "wrapped.py"
    wrap_rcpt = tmp_path / "wrap_receipt.json"
    assert (
        cli_main(
            [
                "wrap-custom-op",
                "--spec",
                str(req_path),
                "--kernel",
                str(kern_path),
                "--out",
                str(wrap_out),
                "--receipt",
                str(wrap_rcpt),
            ]
        )
        == 0
    )
    assert wrap_out.is_file()
    ast.parse(wrap_out.read_text(encoding="utf-8"))
    assert json.loads(wrap_rcpt.read_text(encoding="utf-8"))["status"] == "wrapped"

    # Stateless CLI: optimize (end-to-end CPU Tier 0->3 + auto-wrap + receipt)
    opt_out = tmp_path / "opt_res.json"
    opt_wrap = tmp_path / "opt_wrapped.py"
    assert (
        cli_main(
            [
                "optimize",
                "--request",
                str(req_path),
                "--out",
                str(opt_out),
                "--wrapped-out",
                str(opt_wrap),
                "--device",
                "cpu",
                "--max-tier",
                "3",
            ]
        )
        == 0
    )
    receipt = json.loads(opt_out.read_text(encoding="utf-8"))
    assert receipt["status"] == "verified"
    assert receipt["winner"]["candidate_id"] == "cand_0"
    assert receipt["winner"]["tier_verdicts"]["tier3"]["passed"] is True
    assert receipt["wrapped_module"]["ast_valid"] is True
    assert opt_wrap.is_file()
    assert receipt["efficiency_ledger"]["local_tokens"] == 350
    assert receipt["efficiency_ledger"]["gpu_usd"] >= 0.0

    # Dry-run mode
    dry = run_optimize_request(req_payload, dry_run=True)
    assert dry["status"] == "dry_run"


# ---------------------------------------------------------------------------
# 7. 3-Arm Matched-Budget Halo Benchmark Harness & Pareto Ledger Math
# ---------------------------------------------------------------------------


def test_halo_unfused_targets_exist_and_run_on_cpu():
    targets = build_halo_unfused_targets()
    for tid in PRIMARY_HALO_TARGET_IDS:
        assert tid in targets
        assert targets[tid].primary is True

    rep = verify_halo_target_references(_REPO_ROOT, run_cpu_reference=True)
    assert rep["all_passed"] is True
    for tid in PRIMARY_HALO_TARGET_IDS:
        t_rep = rep["targets"][tid]
        assert t_rep["passed"] is True
        assert t_rep["cpu_reference_passed"] is True
        assert all(a["passed"] for a in t_rep["anchors"])


def test_three_arm_matched_budget_efficiency_and_pareto_ledger():
    budget = MatchedBudgetSpec(
        max_wall_clock_s=600.0,
        max_total_usd=5.0,
        frontier_in_uncached_per_mtok_usd=3.0,
        frontier_in_cached_per_mtok_usd=0.30,
        frontier_out_per_mtok_usd=15.0,
        gpu_hourly_usd=4.54,
    )
    events = [
        # Arm A: Frontier alone (expensive API tokens, fewer candidates, slower best)
        CandidateTraceEvent(
            arm="arm_a_frontier_alone",
            target_id="muse_spark_residual_gate",
            candidate_id="a1",
            elapsed_wall_s=45.0,
            passed_parity=True,
            speedup=1.35,
            hbm_saved_gib=2.0,
            frontier_in_uncached=50_000,
            frontier_out=20_000,
            api_wait_s=40.0,
            verify_s=5.0,
            e2e_tok_s_gpu_gain=1.04,
            judging_loss_drift_pct=0.08,
        ),
        CandidateTraceEvent(
            arm="arm_a_frontier_alone",
            target_id="muse_spark_residual_gate",
            candidate_id="a2",
            elapsed_wall_s=180.0,
            passed_parity=True,
            speedup=1.55,
            hbm_saved_gib=2.5,
            frontier_in_cached=50_000,
            frontier_in_uncached=40_000,
            frontier_out=30_000,
            api_wait_s=125.0,
            verify_s=10.0,
            e2e_tok_s_gpu_gain=1.06,
            judging_loss_drift_pct=0.11,
        ),
        # Over wall-clock cap -> MUST be excluded by matched-budget guard!
        CandidateTraceEvent(
            arm="arm_a_frontier_alone",
            target_id="muse_spark_residual_gate",
            candidate_id="a_over_budget",
            elapsed_wall_s=999.0,
            passed_parity=True,
            speedup=9.99,
            hbm_saved_gib=99.0,
            frontier_out=10_000,
        ),
        # Arm B: Frontier + Fine-Tuned Inkling-2-Mini (KernelForge) -> higher speedup, much cheaper, faster
        CandidateTraceEvent(
            arm="arm_b_frontier_plus_kernelforge_ft",
            target_id="muse_spark_residual_gate",
            candidate_id="b1",
            elapsed_wall_s=20.0,
            passed_parity=True,
            speedup=1.70,
            hbm_saved_gib=3.5,
            frontier_in_uncached=12_000,
            frontier_out=3_000,
            local_tokens=12_000,
            api_wait_s=10.0,
            local_decode_s=6.0,
            verify_s=4.0,
            e2e_tok_s_gpu_gain=1.12,
            judging_loss_drift_pct=0.05,
        ),
        CandidateTraceEvent(
            arm="arm_b_frontier_plus_kernelforge_ft",
            target_id="muse_spark_residual_gate",
            candidate_id="b2",
            elapsed_wall_s=55.0,
            passed_parity=True,
            speedup=2.25,
            hbm_saved_gib=4.2,
            local_tokens=24_000,
            local_decode_s=20.0,
            verify_s=15.0,
            e2e_tok_s_gpu_gain=1.18,
            judging_loss_drift_pct=0.06,
        ),
        # Arm C: Frontier + Base Untrained Inkling-2-Mini (isolates RL lift)
        CandidateTraceEvent(
            arm="arm_c_frontier_plus_inkling_base",
            target_id="muse_spark_residual_gate",
            candidate_id="c1",
            elapsed_wall_s=25.0,
            passed_parity=False,
            speedup=0.0,
            frontier_in_uncached=12_000,
            frontier_out=3_000,
            local_tokens=12_000,
            api_wait_s=10.0,
            local_decode_s=10.0,
            verify_s=5.0,
        ),
        CandidateTraceEvent(
            arm="arm_c_frontier_plus_inkling_base",
            target_id="muse_spark_residual_gate",
            candidate_id="c2",
            elapsed_wall_s=60.0,
            passed_parity=True,
            speedup=1.40,
            hbm_saved_gib=2.1,
            local_tokens=24_000,
            local_decode_s=20.0,
            verify_s=15.0,
            e2e_tok_s_gpu_gain=1.05,
            judging_loss_drift_pct=0.09,
        ),
    ]

    comp = compute_target_comparison_ledger("muse_spark_residual_gate", events, budget)
    cm = comp["comparative_metrics"]

    # Over-budget event excluded -> Arm A best is 1.55 (not 9.99)
    assert comp["arms"]["arm_a_frontier_alone"]["outcome_quality"]["best_speedup"] == pytest.approx(1.55)
    assert comp["arms"]["arm_b_frontier_plus_kernelforge_ft"]["outcome_quality"]["best_speedup"] == pytest.approx(2.25)
    assert comp["arms"]["arm_c_frontier_plus_inkling_base"]["outcome_quality"]["best_speedup"] == pytest.approx(1.40)

    assert cm["winner_verdict"] == "arm_b_kernelforge_ft_wins"
    assert cm["arm_b_vs_arm_a_speedup_delta"] == pytest.approx(0.70, abs=1e-4)
    # Causal RL lift = Arm B - Arm C
    assert cm["arm_b_vs_arm_c_rl_weight_lift_speedup"] == pytest.approx(0.85, abs=1e-4)
    assert cm["arm_b_vs_arm_c_rl_weight_lift_pass_rate"] == pytest.approx(0.5, abs=1e-4)
    # Frontier token savings & dollar cost multiplier
    assert cm["frontier_tokens_saved_pct_arm_b_vs_arm_a"] > 80.0
    assert cm["cost_reduction_multiplier_arm_a_over_arm_b"] > 5.0

    # Pareto curves are monotonically improving
    p_b = comp["arms"]["arm_b_frontier_plus_kernelforge_ft"]["pareto"]["speedup_vs_usd"]
    assert len(p_b) == 2
    assert p_b[0]["best_verified_speedup"] < p_b[1]["best_verified_speedup"]
    assert p_b[0]["cumulative_usd"] < p_b[1]["cumulative_usd"]

    # Full trace summarizer roundtrip
    full = summarize_benchmark_traces(
        {
            "budget": budget.to_dict(),
            "events": [e.__dict__ for e in events],
        }
    )
    assert full["schema_version"] == "kernelforge.3arm_ledger.v1"
    assert "muse_spark_residual_gate" in full["targets"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
