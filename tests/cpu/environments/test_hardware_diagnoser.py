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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
