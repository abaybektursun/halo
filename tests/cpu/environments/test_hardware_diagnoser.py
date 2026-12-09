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

"""CPU unit tests for the zero-LLM deterministic hardware diagnoser."""

from __future__ import annotations

import pytest

from halo.environments.tasks.kernelforge.hardware_diagnoser import (
    diagnose_kernel_deterministic,
    inspect_triton_ast,
)


def test_diagnose_truncated_and_empty_code() -> None:
    empty_diag = diagnose_kernel_deterministic("", {"passed": False, "error": "no_code"})
    assert "EMPTY/MISSING CODE" in empty_diag

    trunc_code = "import triton\nimport triton.language as tl\n@triton.jit\ndef k(x_ptr):\n    a = tl.load(x_ptr"
    trunc_diag = diagnose_kernel_deterministic(trunc_code, {"passed": False, "error": "SyntaxError"})
    assert "TRUNCATED" in trunc_diag


def test_diagnose_spills_vec4_multipass_and_autotune() -> None:
    code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["V"])
def _two_pass_kernel(x_ptr, out_ptr, V, BLOCK: tl.constexpr):
    acc = 0.0
    for i in range(0, V, BLOCK):
        acc += i
    for j in range(0, V, BLOCK):
        acc += j

class ModelNew(nn.Module):
    def forward(self, x):
        _two_pass_kernel[(1,)](x, x, x.shape[-1], BLOCK=128)
        return x
"""
    info = inspect_triton_ast(code)
    assert info["syntax_ok"] is True
    assert info["has_model_new"] is True
    assert info["do_not_specialize_args"] == ["V"]
    assert info["fwd_reduction_loops"] == 2
    assert info["has_autotune"] is False

    ev = {
        "passed": True,
        "speedup": 0.92,
        "cand_ms": 0.21,
        "comp_ms": 0.193,
        "n_spills": 4,
        "vec4_load_ratio": 0.0,
    }
    diag = diagnose_kernel_deterministic(code, ev, target_arch="SM90")
    assert "REGISTER SPILLS" in diag
    assert "VECTORIZATION BOTTLENECK" in diag
    assert "MULTI-PASS REDUCTION DETECTED" in diag


def test_diagnose_ast_gate_and_no_triton_executed() -> None:
    code = "import torch\nimport torch.nn as nn\nclass ModelNew(nn.Module):\n    def forward(self, x): return x + 1\n"
    diag_ast = diagnose_kernel_deterministic(code, {"passed": False, "ast_passed": False, "error": "failed_tier=0"})
    assert "AST GATE VIOLATION" in diag_ast

    diag_notrit = diagnose_kernel_deterministic(
        code, {"passed": False, "triton_executed": False, "error": "no_triton_kernel_executed"}
    )
    assert "NO TRITON KERNEL EXECUTED" in diag_notrit


def test_diagnose_evaluation_result_and_xml_fallback() -> None:
    from scripts.environments.evaluation.benchmark_frontier_vs_kernelforge import (  # noqa: PLC0415
        EvaluationResult,
        MatchedBudgetSpec,
        build_halobench_prompts,
    )
    from scripts.environments.evaluation.halobench_targets import select_halobench_targets  # noqa: PLC0415

    code = (
        "import torch\nimport torch.nn as nn\nimport triton\nimport triton.language as tl\n"
        "@triton.jit\ndef k(x_ptr): pass\nclass ModelNew(nn.Module):\n    def forward(self, x): return x\n"
    )
    ev = EvaluationResult(
        passed_parity=True,
        speedup=0.88,
        n_spills=6,
        vec4_load_ratio=0.0,
        cand_ms=0.45,
        compile_ms=0.396,
        diagnostic_xml='<ptx spills="6" vec4_load_ratio="0.0" n_regs="196"/>',
    )
    target = select_halobench_targets("all")["inkling2_topk_router"]
    budget = MatchedBudgetSpec(target_arch="SM90", allow_tf32=False)
    _, usr = build_halobench_prompts(
        target,
        budget=budget,
        round_idx=1,
        role="inner_refine",
        previous_code=code,
        diagnostic_xml=ev.diagnostic_xml,
        best_speedup=ev.speedup,
        previous_eval=ev,
    )
    assert "REGISTER SPILLS (n_spills=6 | max_regs=196)" in usr
    assert "VECTORIZATION BOTTLENECK (vec4_load_ratio=0.00" in usr
    assert "cand=0.4500ms vs compile=0.3960ms" in usr

    # XML-only fallback when EvaluationResult is not passed directly
    diag_xml_only = diagnose_kernel_deterministic(
        code,
        {
            "passed": True,
            "speedup": 0.90,
            "diagnostic_xml": '<ptx n_spills="3" vec4_load_ratio="0.05" cand_ms="0.40" compile_ms="0.36"/>',
        },
        target_arch="SM90",
    )
    assert "REGISTER SPILLS (n_spills=3" in diag_xml_only
    assert "VECTORIZATION BOTTLENECK (vec4_load_ratio=0.05" in diag_xml_only

    bad_api_code = (
        "import torch\nimport torch.nn as nn\nimport triton\nimport triton.language as tl\n"
        "@triton.jit\ndef k(x_ptr):\n    y = tl.math.expm1(tl.load(x_ptr))\n"
        "class ModelNew(nn.Module):\n    def forward(self, x): return x\n"
    )
    diag_api = diagnose_kernel_deterministic(bad_api_code, {"passed": False, "error": "AttributeError: expm1"})
    assert "INVALID TRITON 3.x API" in diag_api
    assert "libdevice.expm1" in diag_api

    # Low occupancy 2D tile rule via raw_verify_summary.kernels_metadata + conflicting autotune meta-param rule
    ev_occ = EvaluationResult(
        passed_parity=True,
        speedup=0.90,
        n_spills=0,
        vec4_load_ratio=1.0,
        cand_ms=0.30,
        compile_ms=0.27,
        raw_verify_summary={
            "kernels_metadata": [
                {
                    "n_regs": 68,
                    "n_spills": 0,
                    "occupancy": {"theoretical_occupancy": 0.44, "limiter": "registers"},
                    "shared_bytes": 4096,
                }
            ]
        },
    )
    diag_occ = diagnose_kernel_deterministic(code, ev_occ, target_arch="SM100")
    assert "LOW OCCUPANCY / 2D TILE PRESSURE" in diag_occ
    assert "occ=0.44" in diag_occ

    # Must NOT fire on already-fast (>=1.05x) 0-spill kernels relying on register-resident ILP!
    ev_fast_occ = EvaluationResult(
        passed_parity=True,
        speedup=1.38,
        n_spills=0,
        vec4_load_ratio=1.0,
        cand_ms=0.20,
        compile_ms=0.276,
        raw_verify_summary={
            "kernels_metadata": [{"n_regs": 77, "n_spills": 0, "occupancy": {"theoretical_occupancy": 0.375}}]
        },
    )
    diag_fast_occ = diagnose_kernel_deterministic(code, ev_fast_occ, target_arch="SM100")
    assert "LOW OCCUPANCY / 2D TILE PRESSURE" not in diag_fast_occ

    diag_meta = diagnose_kernel_deterministic(
        code, {"passed": False, "error": "ValueError: Conflicting meta-parameters: BLOCK"}
    )
    assert "CONFLICTING `@triton.autotune` META-PARAMETER" in diag_meta


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
