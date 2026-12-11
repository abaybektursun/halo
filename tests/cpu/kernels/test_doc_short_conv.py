#!/usr/bin/env python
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

"""Deterministic CPU + ``TRITON_INTERPRET=1`` unit tests for ``halo.kernels.doc_short_conv`` and its
wiring into ``halo.models.families.qwen4_exp.documents.document_short_conv``."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
from torch import nn

import halo.models.families.qwen4_exp.documents as qwen4_docs
from halo.kernels.doc_short_conv import (
    _can_use_triton_doc_short_conv,
    eager_doc_short_conv,
    fused_doc_short_conv,
    fused_doc_short_conv_enabled,
)


def _packed_starts(doc_lens: list[int], batch: int = 1) -> torch.Tensor:
    row: list[int] = []
    pos = 0
    for ln in doc_lens:
        row.extend([pos] * ln)
        pos += ln
    return torch.tensor(row, dtype=torch.long).unsqueeze(0).expand(batch, -1).contiguous()


@pytest.mark.parametrize("use_starts", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("kernel", "dilation"), [(4, 3), (3, 2), (4, 1)])
def test_cpu_fallback_parity_and_zero_cross_doc_bleed(
    use_starts: bool, dtype: torch.dtype, kernel: int, dilation: int
):
    torch.manual_seed(17 + kernel * 7 + dilation)
    doc_lens = [7, 19, 13]
    T = sum(doc_lens)
    B, C = 2, 32
    x = torch.randn(B, T, C, dtype=dtype)
    w = torch.randn(C, 1, kernel, dtype=dtype) * 0.5
    starts = _packed_starts(doc_lens, batch=B) if use_starts else None
    gy = torch.randn(B, T, C, dtype=dtype)

    x_ref, w_ref = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    y_ref = eager_doc_short_conv(x_ref, w_ref, starts, dilation=dilation)
    gx_ref, gw_ref = torch.autograd.grad(y_ref, (x_ref, w_ref), gy)

    x_dut, w_dut = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    y_dut = fused_doc_short_conv(x_dut, w_dut, starts, dilation=dilation)
    gx_dut, gw_dut = torch.autograd.grad(y_dut, (x_dut, w_dut), gy)

    assert torch.equal(y_dut, y_ref)
    assert torch.equal(gx_dut, gx_ref)
    assert torch.equal(gw_dut, gw_ref)

    if use_starts:
        # Exact 0.0 cross-document bleed in forward (packed == per-document alone) and backward!
        d2_start = doc_lens[0] + doc_lens[1]
        y_alone = fused_doc_short_conv(x[:, d2_start:], w, None, dilation=dilation)
        assert (y_dut[:, d2_start:].detach() - y_alone).abs().max().item() == 0.0

        x_bleed = x.clone().requires_grad_(True)
        y_bleed = fused_doc_short_conv(x_bleed, w, starts, dilation=dilation)
        (g_bleed,) = torch.autograd.grad(y_bleed[:, d2_start:].sum(), x_bleed)
        assert g_bleed[:, :d2_start].abs().max().item() == 0.0
        assert g_bleed[:, d2_start:].abs().max().item() > 0.0


def test_env_flag_defaults_on_and_opt_out(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_DOC_SHORT_CONV", raising=False)
    assert fused_doc_short_conv_enabled() is True
    monkeypatch.setenv("HALO_FUSED_DOC_SHORT_CONV", "0")
    assert fused_doc_short_conv_enabled() is False
    monkeypatch.delenv("HALO_FUSED_DOC_SHORT_CONV", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    assert fused_doc_short_conv_enabled() is False
    monkeypatch.setenv("HALO_FUSED_DOC_SHORT_CONV", "1")
    assert fused_doc_short_conv_enabled() is True


def test_empty_and_compile_guards(monkeypatch: pytest.MonkeyPatch):
    x = torch.empty((1, 0, 16), dtype=torch.bfloat16)
    w = torch.randn(16, 1, 4, dtype=torch.bfloat16)
    out = fused_doc_short_conv(x, w, None, dilation=3)
    assert out.shape == (1, 0, 16) and out.dtype == torch.bfloat16
    assert not _can_use_triton_doc_short_conv(x, w, None, 3)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not _can_use_triton_doc_short_conv(torch.randn(1, 8, 16), w, None, 3)


def test_qwen4_exp_document_short_conv_wires_fused_kernel(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(9)
    conv = nn.Conv1d(16, 16, kernel_size=4, dilation=3, groups=16, bias=False)
    x = torch.randn(1, 20, 16)
    starts = _packed_starts([8, 12])
    calls: list[int] = []

    def spy_fused(hidden_states, conv_weight, st=None, *, dilation=1):
        calls.append(int(dilation))
        return eager_doc_short_conv(hidden_states, conv_weight, st, dilation=dilation)

    monkeypatch.setattr(qwen4_docs, "fused_doc_short_conv", spy_fused)
    out = qwen4_docs.document_short_conv(conv, x, starts)
    assert calls == [3]
    torch.testing.assert_close(out, eager_doc_short_conv(x, conv.weight, starts, dilation=3))


_INTERP_PROBE = r"""
import torch
from halo.kernels import doc_short_conv as dsc

def packed_starts(doc_lens, batch=1):
    row = []
    pos = 0
    for ln in doc_lens:
        row.extend([pos] * ln)
        pos += ln
    return torch.tensor(row, dtype=torch.long).unsqueeze(0).expand(batch, -1).contiguous()

torch.manual_seed(42)

# 1. Packed multi-document AND starts=None exact F+B parity across FP32 & BF16 + non-pow2 C/T.
for B, doc_lens, C, K, dil in [
    (1, [9, 25, 17], 64, 4, 3),
    (2, [5, 14, 11], 70, 4, 3),
    (1, [12, 20], 128, 3, 2),
]:
    T = sum(doc_lens)
    starts_packed = packed_starts(doc_lens, batch=B)
    for dtype in (torch.float32, torch.bfloat16):
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        x = torch.randn(B, T, C, dtype=dtype)
        w = torch.randn(C, 1, K, dtype=dtype) * 0.5
        gy = torch.randn(B, T, C, dtype=dtype)

        for starts in (starts_packed, None):
            x_ref, w_ref = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            y_ref = dsc.eager_doc_short_conv(x_ref, w_ref, starts, dilation=dil)
            gx_ref, gw_ref = torch.autograd.grad(y_ref, (x_ref, w_ref), gy)

            x_tri, w_tri = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            y_tri = dsc._DocShortConvFn.apply(x_tri, w_tri, starts, K, dil, True)
            gx_tri, gw_tri = torch.autograd.grad(y_tri, (x_tri, w_tri), gy)

            torch.testing.assert_close(y_tri.float(), y_ref.float(), rtol=tol, atol=tol)
            torch.testing.assert_close(gx_tri.float(), gx_ref.float(), rtol=tol, atol=tol)
            if dtype == torch.bfloat16:
                torch.testing.assert_close(gw_tri.float(), gw_ref.float(), rtol=3e-2, atol=1.5e-1)
                cos = torch.nn.functional.cosine_similarity(
                    gw_tri.float().flatten(), gw_ref.float().flatten(), dim=0
                ).item()
                assert cos > 0.9995, f"bf16 gw cosine similarity too low: {cos}"
            else:
                torch.testing.assert_close(gw_tri.float(), gw_ref.float(), rtol=tol, atol=tol)

            # Exact 0.0 cross-document bleed check in BOTH forward and backward when packed!
            if starts is not None:
                d0, d1, *_ = doc_lens
                # Forward: perturbing doc 0 must cause EXACT 0.0 diff in doc 1 & beyond.
                x_pert = x.clone()
                x_pert[:, :d0] = x_pert[:, :d0] + 100.0
                y_pert = dsc._DocShortConvFn.apply(x_pert, w, starts, K, dil, False)
                assert (y_pert[:, d0:].float() - y_tri[:, d0:].detach().float()).abs().max().item() == 0.0

                # Forward: packed doc 1 must equal running doc 1 alone with starts=None (exact 0.0 diff!).
                y_doc1_alone = dsc._DocShortConvFn.apply(x[:, d0 : d0 + d1], w, None, K, dil, False)
                assert (y_tri[:, d0 : d0 + d1].detach().float() - y_doc1_alone.float()).abs().max().item() == 0.0

                # Backward: loss purely on doc 1..end must produce EXACT 0.0 grad on doc 0!
                x_b = x.clone().requires_grad_(True)
                y_b = dsc._DocShortConvFn.apply(x_b, w, starts, K, dil, True)
                (gx_b,) = torch.autograd.grad(y_b[:, d0:].sum(), x_b)
                assert gx_b[:, :d0].abs().max().item() == 0.0
                assert gx_b[:, d0:].abs().max().item() > 0.0

                # Backward: loss purely on doc 0 must produce EXACT 0.0 grad on doc 1..end!
                x_b2 = x.clone().requires_grad_(True)
                y_b2 = dsc._DocShortConvFn.apply(x_b2, w, starts, K, dil, True)
                (gx_b2,) = torch.autograd.grad(y_b2[:, :d0].sum(), x_b2)
                assert gx_b2[:, d0:].abs().max().item() == 0.0
                assert gx_b2[:, :d0].abs().max().item() > 0.0

print("DOC_SHORT_CONV_INTERP_OK")
"""


def test_triton_kernel_parity_and_zero_bleed_under_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "DOC_SHORT_CONV_INTERP_OK" in proc.stdout, (
        f"Triton interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
