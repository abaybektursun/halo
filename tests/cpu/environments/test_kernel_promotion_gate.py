#!/usr/bin/env python
"""CPU tests for the automatic RSI kernel-promotion gate helper and Theseus fused Forward-KL wiring."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from halo.environments.tasks.kernelforge.search_space import resolve_hardware_spec
from halo.environments.tasks.kernelforge.theseus_spec_decode import forward_kl_mixture_loss
from halo.kernels.distillation_divergences import fused_forward_kl_vocab_sum
from scripts.environments.preparation.bench_candidate_kernel_promotions import (
    DEFAULT_MIN_SPEEDUP_VS_PROD,
    CandidateKernelSpec,
    benchmark_candidate_fb_vs_baselines,
    benchmark_fb_l2_flushed,
    build_arg_parser,
    build_rsi_promotion_state_delta,
    code_has_backward_support,
    evaluate_promotion_gate,
    main,
    resolve_promotion_target_arch,
    scan_artifact_for_promotions,
    validate_candidate,
)

_VALID_FB_CODE = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr):
    pass

class _Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        return g

class ModelNew(nn.Module):
    def forward(self, x):
        return _Fn.apply(x)
"""

_FWD_ONLY_CODE = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr):
    pass

class ModelNew(nn.Module):
    def forward(self, x):
        return x
"""


def test_code_has_backward_support_distinguishes_fb_vs_fwd_only() -> None:
    assert code_has_backward_support(_VALID_FB_CODE) is True
    assert code_has_backward_support(_FWD_ONLY_CODE) is False
    assert code_has_backward_support("def broken(:") is False


def test_evaluate_promotion_gate_enforces_speedup_and_fb_parity() -> None:
    # 1. Passing F+B candidate >= 1.10x over prod -> PROMOTE.
    dec_ok = evaluate_promotion_gate(
        target_id="divergences_reverse_kl",
        candidate_id="cand_rkl_14838",
        source_path="tandem.jsonl",
        code=_VALID_FB_CODE,
        parity_passed=True,
        speedup_vs_compile=1.433,
        cand_median_ms=0.3042,
        prod_baseline={"prod_halo_ms": 0.4049},
        min_speedup_vs_prod=DEFAULT_MIN_SPEEDUP_VS_PROD,
    )
    assert dec_ok.eligible is True
    assert dec_ok.reason == "PROMOTE"
    assert dec_ok.speedup_vs_prod == pytest.approx(1.331, abs=1e-3)

    # 2. Forward-only candidate on an F+B target -> REJECT_NO_BACKWARD_PASS.
    dec_fwd = evaluate_promotion_gate(
        target_id="muse_spark_residual_gate",
        candidate_id="cand_18403",
        source_path="audit.json",
        code=_FWD_ONLY_CODE,
        parity_passed=True,
        speedup_vs_prod=1.799,
        speedup_vs_compile=1.772,
    )
    assert dec_fwd.eligible is False
    assert dec_fwd.reason == "REJECT_NO_BACKWARD_PASS"

    # 3. Passing F+B candidate below 1.10x threshold -> REJECT_BELOW_MIN_SPEEDUP.
    dec_slow = evaluate_promotion_gate(
        target_id="ep_group_limited_topk",
        candidate_id="cand_marginal",
        source_path="tandem.jsonl",
        code=_VALID_FB_CODE,
        parity_passed=True,
        speedup_vs_prod=1.04,
        speedup_vs_compile=1.60,
    )
    assert dec_slow.eligible is False
    assert dec_slow.reason.startswith("REJECT_BELOW_MIN_SPEEDUP")


def test_scan_jsonl_and_audit_json_emit_ready_state_delta(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "tandem_annotated.jsonl"
    rows = [
        {
            "target_id": "divergences_reverse_kl",
            "candidate_id": "rkl_win",
            "candidate_code": _VALID_FB_CODE,
            "passed_parity": True,
            "speedup_vs_compile": 1.433,
            "cand_median_ms": 0.3042,
        },
        {
            "target_id": "ep_group_limited_topk",
            "candidate_id": "ep_win",
            "candidate_code": _VALID_FB_CODE,
            "passed_parity": True,
            "speedup_vs_compile": 1.8148,
            "cand_median_ms": 0.2640,
        },
        {
            "target_id": "muse_spark_residual_gate",
            "candidate_id": "muse_fwd_only",
            "candidate_code": _FWD_ONLY_CODE,
            "passed_parity": True,
            "speedup_vs_compile": 1.772,
            "cand_median_ms": 0.0382,
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    baselines_path = tmp_path / "prod_baselines.json"
    baselines_path.write_text(
        json.dumps(
            {
                "divergences_reverse_kl": {"prod_halo_ms": 0.4049},
                "ep_group_limited_topk": {"prod_halo_ms": 0.3077},
                "muse_spark_residual_gate": {"prod_halo_ms": 0.0687},
            }
        ),
        encoding="utf-8",
    )
    delta_out = tmp_path / "state_delta.json"

    rc = main(
        [
            "--scan-artifact",
            str(jsonl_path),
            "--prod-baselines-json",
            str(baselines_path),
            "--min-speedup-vs-prod",
            "1.10",
            "--emit-state-delta-json",
            str(delta_out),
        ]
    )
    assert rc == 0
    delta = json.loads(delta_out.read_text(encoding="utf-8"))
    assert delta["schema_version"] == "rsi.kernel_promotion_gate.v1"
    assert delta["promoted_count"] == 2
    assert delta["rejected_count"] == 1
    assert {d["target_id"] for d in delta["promoted_candidates"]} == {
        "divergences_reverse_kl",
        "ep_group_limited_topk",
    }
    assert delta["rejected_candidates"][0]["target_id"] == "muse_spark_residual_gate"
    assert delta["gates_update"][0]["id"] == "G-KERNELS"
    assert delta["standing_rules_update"][0]["id"] == "R02"

    # Also verify audit-JSON schema directly.
    audit_path = tmp_path / "e2e_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "candidate_kernel_audits": {
                    "divergences_reverse_kl": {
                        "candidate_file": "cand_rkl.py",
                        "parity": {
                            "bf16": {"cand_vs_ref_fwd": {"max_abs": 3.5e-6, "all_finite": True}},
                            "fp32": {"cand_vs_ref_fwd": {"max_abs": 3.5e-6, "all_finite": True}},
                        },
                        "speed_ms_fb_canonical": {"cand_vs_prod_x": 1.3313, "cand_vs_compile_x": 1.433},
                    },
                    "muse_spark_residual_gate": {
                        "candidate_file": "cand_18403.py",
                        "parity": {
                            "bf16": {
                                "cand_vs_ref_fwd": {"max_abs": float("nan"), "all_finite": False},
                                "cand_supports_backward": False,
                            }
                        },
                        "speed_ms_bf16": {"fwd_plus_bwd": {"cand_18403_ms": None}},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    audit_decisions = scan_artifact_for_promotions(audit_path)
    delta2 = build_rsi_promotion_state_delta(audit_decisions, op_id="op_test", commit_sha="abc12345")
    assert delta2["promoted_count"] == 1
    assert delta2["rejected_count"] == 1
    assert delta2["commit_sha"] == "abc12345"
    assert delta2["ops_update"][0]["id"] == "op_test"


def test_theseus_forward_kl_mixture_loss_matches_fused_scaling() -> None:
    torch.manual_seed(17)
    s = torch.randn(2, 6, 37, dtype=torch.float32, requires_grad=True)
    t = torch.randn(2, 6, 37, dtype=torch.float32)

    loss_eager, stats = forward_kl_mixture_loss(s, t, w_t10=0.4, w_t07=0.6)
    (g_eager,) = torch.autograd.grad(loss_eager, s)

    s2 = s.detach().clone().requires_grad_(True)
    kl_10 = fused_forward_kl_vocab_sum(s2.reshape(-1, 37), t.reshape(-1, 37), temperature=1.0).mean()
    kl_07 = (fused_forward_kl_vocab_sum(s2.reshape(-1, 37), t.reshape(-1, 37), temperature=0.7) / (0.7 * 0.7)).mean()
    loss_fused = 0.4 * kl_10 + 0.6 * kl_07
    (g_fused,) = torch.autograd.grad(loss_fused, s2)

    torch.testing.assert_close(loss_fused, loss_eager, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(g_fused, g_eager, rtol=1e-5, atol=1e-6)
    assert stats["kl_t10"] == pytest.approx(float(kl_10.item()), rel=1e-5, abs=1e-6)
    assert stats["kl_t07"] == pytest.approx(float(kl_07.item()), rel=1e-5, abs=1e-6)


def test_validate_candidate_populates_required_parsed_spec_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: GPU validation ``parsed_spec`` must include ``target_arch``, ``seed``, ``min_bytes_moved``, and ``flops``."""
    captured_specs: list[dict[str, object]] = []

    class _FakeEnv:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def verify_batch_for_specs(self, pairs):
            for parsed_spec, _code in pairs:
                captured_specs.append(parsed_spec)
            return [
                {
                    "correctness_passed": True,
                    "candidate_timing": {"median_ms": 0.35},
                    "compile_timing": {"median_ms": 0.70},
                    "speedup_vs_compile": 2.0,
                    "error": None,
                }
            ]

        def close(self) -> None:
            return None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: types.SimpleNamespace(major=9, minor=0))

    spec = CandidateKernelSpec(
        target_id="inkling2_message_gate",
        candidate_id="cand_k11",
        source_path="cand_k11.py",
        selector="file",
        code=_VALID_FB_CODE,
        code_sha256="0" * 64,
        reported_speedup=1.4,
    )
    res = validate_candidate(
        spec, dry_run_cpu=False, allow_tf32=False, warmup_iters=3, bench_iters=5, env_cls=_FakeEnv
    )
    assert res.gpu_benchmarked is True
    assert res.parity_passed is True
    assert res.speedup_vs_compile == pytest.approx(2.0)
    assert len(captured_specs) == 1
    parsed = captured_specs[0]
    assert parsed["problem_id"] == "inkling2_message_gate"
    assert parsed["target_arch"] == "SM90"
    assert parsed["seed"] == 42
    assert parsed["min_bytes_moved"] == 0
    assert parsed["flops"] == 0
    assert parsed["warmup_iters"] == 3
    assert parsed["bench_iters"] == 5


@pytest.mark.parametrize(
    ("cc", "expected_arch"),
    [
        ((8, 9), "SM89"),
        ((9, 0), "SM90"),
        ((10, 0), "SM100"),
        ((10, 3), "SM100"),
        ((12, 0), "SM120_MAPPED"),
        ((12, 1), "SM120_MAPPED"),
    ],
)
def test_resolve_promotion_target_arch_handles_sm100_and_sm120_without_value_error(
    monkeypatch: pytest.MonkeyPatch,
    cc: tuple[int, int],
    expected_arch: str,
) -> None:
    """Blackwell SM120/SM121 and SM100/SM103 map cleanly to valid ``resolve_hardware_spec()`` keys."""
    major, minor = cc
    expected = "SM100" if expected_arch == "SM120_MAPPED" else expected_arch
    arch = resolve_promotion_target_arch(major, minor)
    assert arch == expected
    # Must resolve cleanly in search_space.resolve_hardware_spec without raising ValueError.
    assert resolve_hardware_spec(arch).arch_key == expected

    captured_arches: list[str] = []

    class _FakeEnv:
        def __init__(self, **kwargs):
            # Mirror KernelForgeEnvironment.__init__ validation against resolve_hardware_spec.
            resolved = resolve_hardware_spec(kwargs["target_arch"]).arch_key
            captured_arches.append(resolved)

        def verify_batch_for_specs(self, pairs):
            for parsed_spec, _code in pairs:
                assert resolve_hardware_spec(parsed_spec["target_arch"]).arch_key == expected
            return [
                {
                    "correctness_passed": True,
                    "candidate_timing": {"median_ms": 0.40},
                    "compile_timing": {"median_ms": 0.80},
                    "speedup_vs_compile": 2.0,
                    "error": None,
                }
            ]

        def close(self) -> None:
            return None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _idx: types.SimpleNamespace(major=major, minor=minor)
    )

    spec = CandidateKernelSpec(
        target_id="inkling2_message_gate",
        candidate_id="cand_sm120",
        source_path="cand_sm120.py",
        selector="file",
        code=_VALID_FB_CODE,
        code_sha256="1" * 64,
        reported_speedup=1.5,
    )
    res = validate_candidate(spec, dry_run_cpu=False, env_cls=_FakeEnv)
    assert res.gpu_benchmarked is True
    assert res.parity_passed is True
    assert captured_arches == [expected]


def test_scan_audit_json_uses_dtype_aware_bf16_and_strict_fp32_tolerances(tmp_path: Path) -> None:
    """BF16 allows 1-2 ULP (<=2e-2 or matching ``prod_vs_ref_fwd``) while FP32 stays strict (<=1e-4)."""
    audit_path = tmp_path / "bf16_fp32_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "candidate_kernel_audits": {
                    # 1. BF16 max_abs=0.015625 (1 ULP at |x|~2.0, >1e-2) + strict FP32 5e-5 -> PROMOTE.
                    "bf16_1ulp_within_2e2": {
                        "candidate_file": "cand_ok1.py",
                        "parity": {
                            "bf16": {"cand_vs_ref_fwd": {"max_abs": 0.015625, "all_finite": True}},
                            "fp32": {"cand_vs_ref_fwd": {"max_abs": 5e-5, "all_finite": True}},
                        },
                        "speed_ms_fb_canonical": {"cand_vs_prod_x": 1.45, "cand_vs_compile_x": 1.70},
                    },
                    # 2. BF16 max_abs=0.03125 matching prod_vs_ref_fwd=0.03125 (1 ULP at |x|~4.0) -> PROMOTE.
                    "bf16_matches_prod_ulp": {
                        "candidate_file": "cand_ok2.py",
                        "parity": {
                            "bf16": {
                                "cand_vs_ref_fwd": {"max_abs": 0.03125, "all_finite": True},
                                "prod_vs_ref_fwd": {"max_abs": 0.03125, "all_finite": True},
                            },
                            "fp32": {"cand_vs_ref_fwd": {"max_abs": 1e-5, "all_finite": True}},
                        },
                        "speed_ms_fb_canonical": {"cand_vs_prod_x": 1.35, "cand_vs_compile_x": 1.60},
                    },
                    # 3. BF16 max_abs=0.05 without matching prod ULP -> REJECT_PARITY_FAILED.
                    "bf16_divergent": {
                        "candidate_file": "cand_bad_bf16.py",
                        "parity": {
                            "bf16": {
                                "cand_vs_ref_fwd": {"max_abs": 0.05, "all_finite": True},
                                "prod_vs_ref_fwd": {"max_abs": 0.0078125, "all_finite": True},
                            },
                            "fp32": {"cand_vs_ref_fwd": {"max_abs": 1e-5, "all_finite": True}},
                        },
                        "speed_ms_fb_canonical": {"cand_vs_prod_x": 1.80, "cand_vs_compile_x": 2.00},
                    },
                    # 4. FP32 max_abs=5e-3 (>1e-4, even though <1e-2) -> REJECT_PARITY_FAILED.
                    "fp32_too_loose": {
                        "candidate_file": "cand_bad_fp32.py",
                        "parity": {
                            "bf16": {"cand_vs_ref_fwd": {"max_abs": 0.0078125, "all_finite": True}},
                            "fp32": {"cand_vs_ref_fwd": {"max_abs": 5e-3, "all_finite": True}},
                        },
                        "speed_ms_fb_canonical": {"cand_vs_prod_x": 1.50, "cand_vs_compile_x": 1.75},
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    decisions = {d.target_id: d for d in scan_artifact_for_promotions(audit_path)}
    assert decisions["bf16_1ulp_within_2e2"].eligible is True
    assert decisions["bf16_1ulp_within_2e2"].reason == "PROMOTE"
    assert decisions["bf16_matches_prod_ulp"].eligible is True
    assert decisions["bf16_matches_prod_ulp"].reason == "PROMOTE"
    assert decisions["bf16_divergent"].eligible is False
    assert decisions["bf16_divergent"].reason == "REJECT_PARITY_FAILED"
    assert decisions["fp32_too_loose"].eligible is False
    assert decisions["fp32_too_loose"].reason == "REJECT_PARITY_FAILED"


def test_timing_mode_fb_cli_grad_zeroing_l2_flush_and_validate_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify ``--timing-mode {fwd,fb}`` defaults to ``fwd``, zeroes grads + flushes L2 on every
    timed F+B iteration, benchmarks ref/compile/candidate cleanly, and scores F+B candidates accurately."""
    parser = build_arg_parser()
    assert parser.parse_args([]).timing_mode == "fwd"
    assert parser.parse_args(["--timing-mode", "fb"]).timing_mode == "fb"
    with pytest.raises(SystemExit):
        parser.parse_args(["--timing-mode", "invalid"])

    # 1. Direct benchmark_fb_l2_flushed test: verify grad zeroing + L2 flush per timed iter!
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 8)
    x = torch.randn(4, 8, requires_grad=True)
    # Pre-seed stale non-zero grads to verify they are zeroed before iter 0.
    x.grad = torch.full_like(x, 999.0)
    lin.weight.grad = torch.full_like(lin.weight, 999.0)

    seen_pre_grad_is_none: list[bool] = []
    flush_calls = 0

    class _TrackingFlushBuf(torch.Tensor):
        def zero_(self):
            nonlocal flush_calls
            flush_calls += 1
            return super().zero_()

    flush_buf = torch.empty((1024,), dtype=torch.uint8).as_subclass(_TrackingFlushBuf)

    def _fn(inp: torch.Tensor) -> torch.Tensor:
        seen_pre_grad_is_none.append(inp.grad is None and lin.weight.grad is None)
        return lin(inp)

    fb_stats = benchmark_fb_l2_flushed(
        _fn,
        [x],
        params=tuple(lin.parameters()),
        l2_flush_buf=flush_buf,
        warmup=2,
        iters=5,
        use_cuda_events=False,
    )
    assert fb_stats["iters"] == 5
    assert fb_stats["median_ms"] >= 0.0
    assert flush_calls == 5
    assert seen_pre_grad_is_none == [True] * 7
    # After the final iteration, grads were populated by loss.backward() (not stale 999.0).
    assert x.grad is not None and not torch.allclose(x.grad, torch.full_like(x, 999.0))
    assert lin.weight.grad is not None

    # 2. Direct benchmark_candidate_fb_vs_baselines CPU end-to-end test.
    ref_code = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.proj = nn.Linear(d, d)
    def forward(self, x, idx):
        return self.proj(x) * 2.0

def get_init_inputs():
    return [8]

def get_inputs():
    torch.manual_seed(0)
    return [torch.randn(4, 8), torch.arange(4, dtype=torch.int64)]
"""
    cand_code = """
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.proj = nn.Linear(d, d)
    def forward(self, x, idx):
        return self.proj(x) * 2.0
"""
    fb_cmp = benchmark_candidate_fb_vs_baselines(
        ref_code,
        cand_code,
        device="cpu",
        warmup_iters=1,
        bench_iters=3,
        compile_ref=False,
        l2_flush_bytes=1024,
    )
    assert fb_cmp["cand_median_ms"] is not None and fb_cmp["cand_median_ms"] > 0.0
    assert fb_cmp["ref_median_ms"] is not None and fb_cmp["ref_median_ms"] > 0.0
    assert fb_cmp["compile_median_ms"] is not None and fb_cmp["compile_median_ms"] > 0.0
    assert fb_cmp["speedup_vs_compile"] is not None and fb_cmp["speedup_vs_compile"] > 0.0
    assert fb_cmp["speedup_vs_ref"] is not None and fb_cmp["speedup_vs_ref"] > 0.0

    # 3. validate_candidate(..., timing_mode="fb") scores F+B speedup instead of under-scoring FWD-only!
    class _FakeEnv:
        def __init__(self, **_kwargs):
            pass

        def verify_batch_for_specs(self, _pairs):
            # Simulate Zaya: 0.946x FWD-only vs compile, while F+B is 1.5061x!
            return [
                {
                    "correctness_passed": True,
                    "candidate_timing": {"median_ms": 0.1057},
                    "compile_timing": {"median_ms": 0.1000},
                    "speedup_vs_compile": 0.9461,
                    "error": None,
                }
            ]

        def close(self) -> None:
            return None

    fb_calls: list[dict[str, object]] = []

    def _fake_fb_bench(*_args, **kwargs):
        fb_calls.append(kwargs)
        return {
            "cand_median_ms": 0.3120,
            "compile_median_ms": 0.4699,
            "ref_median_ms": 0.9200,
            "speedup_vs_compile": 1.5061,
            "speedup_vs_ref": 2.9487,
        }

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: types.SimpleNamespace(major=9, minor=0))

    spec_fb = CandidateKernelSpec(
        target_id="zaya_doc_causal_cca_conv",
        candidate_id="zaya_w52",
        source_path="zaya_w52.py",
        selector=None,
        code=_VALID_FB_CODE,
        code_sha256="a" * 64,
        reported_speedup=1.5061,
    )
    res_fwd = validate_candidate(
        spec_fb, dry_run_cpu=False, timing_mode="fwd", env_cls=_FakeEnv, fb_bench_fn=_fake_fb_bench
    )
    assert res_fwd.timing_mode == "fwd"
    assert res_fwd.speedup_vs_compile == pytest.approx(0.9461, abs=1e-3)
    assert fb_calls == []

    res_fb = validate_candidate(
        spec_fb, dry_run_cpu=False, timing_mode="fb", env_cls=_FakeEnv, fb_bench_fn=_fake_fb_bench
    )
    assert res_fb.timing_mode == "fb"
    assert len(fb_calls) == 1
    assert res_fb.cand_median_ms == pytest.approx(0.3120)
    assert res_fb.compile_median_ms == pytest.approx(0.4699)
    assert res_fb.ref_median_ms == pytest.approx(0.9200)
    assert res_fb.speedup_vs_compile == pytest.approx(1.5061)
    assert res_fb.speedup_vs_ref == pytest.approx(2.9487)
    assert res_fb.fwd_speedup_vs_compile == pytest.approx(0.9461, abs=1e-3)

    # Candidate lacking backward support does not crash under --timing-mode fb.
    fb_calls.clear()
    spec_nobwd = CandidateKernelSpec(
        target_id="zaya_doc_causal_cca_conv",
        candidate_id="zaya_fwd_only",
        source_path="zaya_fwd_only.py",
        selector=None,
        code=_FWD_ONLY_CODE,
        code_sha256="b" * 64,
        reported_speedup=1.2,
    )
    res_nobwd = validate_candidate(
        spec_nobwd, dry_run_cpu=False, timing_mode="fb", env_cls=_FakeEnv, fb_bench_fn=_fake_fb_bench
    )
    assert fb_calls == []
    assert res_nobwd.error is not None and "backward" in res_nobwd.error.lower()

    # Dry-run CLI with --timing-mode fb records timing_mode in report JSON.
    cand_file = tmp_path / "cand_fb.py"
    cand_file.write_text(_VALID_FB_CODE, encoding="utf-8")
    out_json = tmp_path / "report_fb.json"
    rc = main(
        [
            "--candidate",
            f"zaya_doc_causal_cca_conv={cand_file}",
            "--dry-run-cpu",
            "--timing-mode",
            "fb",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["timing_mode"] == "fb"
    assert rep["candidates"][0]["timing_mode"] == "fb"


_TRITON_FB_INTERP_PROBE = r"""
import torch
from scripts.environments.preparation.bench_candidate_kernel_promotions import (
    benchmark_candidate_fb_vs_baselines,
)

ref_code = '''
import torch
import torch.nn as nn

def get_init_inputs():
    return []

def get_inputs():
    return [torch.randn(16, dtype=torch.float32)]

class Model(nn.Module):
    def forward(self, x):
        return x * 2.0 + 1.0
'''

cand_code = '''
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _scale_shift_fwd_k(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, x * 2.0 + 1.0, mask=mask)

@triton.jit
def _scale_shift_bwd_k(dy_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0)
    tl.store(dx_ptr + offs, dy * 2.0, mask=mask)

class _ScaleShiftFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = torch.empty_like(x)
        n = x.numel()
        _scale_shift_fwd_k[(triton.cdiv(n, 16),)](x, y, n, BLOCK=16)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        dx = torch.empty_like(grad_output)
        n = grad_output.numel()
        _scale_shift_bwd_k[(triton.cdiv(n, 16),)](grad_output.contiguous(), dx, n, BLOCK=16)
        return dx

class ModelNew(nn.Module):
    def forward(self, x):
        return _ScaleShiftFn.apply(x)
'''

res = benchmark_candidate_fb_vs_baselines(
    ref_code,
    cand_code,
    device="cpu",
    warmup_iters=1,
    bench_iters=2,
    compile_ref=False,
)
assert res["cand_median_ms"] is not None and res["cand_median_ms"] > 0.0
assert res["ref_median_ms"] is not None and res["ref_median_ms"] > 0.0
assert res["speedup_vs_ref"] is not None and res["speedup_vs_ref"] > 0.0
print("TRITON_FB_PROMOTION_GATE_OK")
"""


def test_benchmark_candidate_fb_vs_baselines_runs_real_triton_jit_under_interpreter() -> None:
    """Regression test: ``benchmark_candidate_fb_vs_baselines`` must load modules from temp ``.py`` files
    so ``@triton.jit`` never crashes with ``ValueError: @jit functions should be defined in a Python file``."""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", _TRITON_FB_INTERP_PROBE],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0 and "TRITON_FB_PROMOTION_GATE_OK" in proc.stdout, (
        f"Triton F+B promotion gate check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
