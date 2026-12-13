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

"""CPU + ``TRITON_INTERPRET=1`` + offline SM90 ptxas tests for cross-model Halo Kernels #21–#24:
selective log-probs, Qwen4 PLE gate-norm, Nemotron-H grouped gated RMSNorm, and EP softmax top-k router."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.qwen4_exp.modeling_qwen4_exp as qwen4_exp_modeling
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.distributed.expert_parallel.families.qwen3_5 as qwen3_5_ep_mod
import halo.distributed.expert_parallel.moe_layer.routing as routing_mod
import halo.kernels.ep_softmax_topk_router as k24_mod
import halo.kernels.logprobs as logprobs_mod
import halo.kernels.nemotron_h_gated_rmsnorm as k23_mod
import halo.kernels.qwen4_ple_gate_norm as k22_mod
import halo.kernels.selective_logprobs as k21_mod
import halo.models.families.nemotron_h as nemotron_h_mod
import halo.models.families.qwen4_exp.documents as qwen4_docs_mod
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from halo.distributed.expert_parallel.families.qwen3_5 import EPQwen3_5MoELayer
from halo.distributed.expert_parallel.families.qwen3_next import EPQwen3NextMoELayer
from halo.distributed.expert_parallel.moe_layer.routing import EPRoutingMixin
from halo.kernels.fused_profile import (
    ALL_PROMOTED_ENV_VAR,
    DEFAULT_ON_FUSED_KERNEL_FLAGS,
    FUSED_KERNEL_SPECS,
    get_fused_kernel_spec,
)
from tests.common.qwen4_exp import tiny_qwen4_exp_text_config


class _FakeDTensor(torch.Tensor):
    """Minimal Tensor subclass simulating DTensor to verify plain-Tensor fallback guards."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)


def test_k21_k24_registry_and_runtime_all_promoted_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_specs = (
        ("HALO_FUSED_SELECTIVE_LOGPROBS", "halo.kernels.selective_logprobs", k21_mod.fused_selective_logprobs_enabled),
        (
            "HALO_FUSED_QWEN4_PLE_GATE_NORM",
            "halo.kernels.qwen4_ple_gate_norm",
            k22_mod.fused_qwen4_ple_gate_norm_enabled,
        ),
        (
            "HALO_FUSED_NEMOTRON_H_GATED_RMSNORM",
            "halo.kernels.nemotron_h_gated_rmsnorm",
            k23_mod.fused_nemotron_h_gated_rmsnorm_enabled,
        ),
        (
            "HALO_FUSED_EP_SOFTMAX_TOPK_ROUTER",
            "halo.kernels.ep_softmax_topk_router",
            k24_mod.fused_ep_softmax_topk_router_enabled,
        ),
    )
    assert len(DEFAULT_ON_FUSED_KERNEL_FLAGS) == 26
    assert len(FUSED_KERNEL_SPECS) == 27

    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    for flag, mod_name, fn in expected_specs:
        monkeypatch.delenv(flag, raising=False)
        spec = get_fused_kernel_spec(flag)
        assert spec.module == mod_name
        assert spec.default_on is True
        assert spec.read_at_import is False
        assert flag in DEFAULT_ON_FUSED_KERNEL_FLAGS
        assert fn() is True

    monkeypatch.setenv(ALL_PROMOTED_ENV_VAR, "0")
    for _flag, _mod_name, fn in expected_specs:
        assert fn() is False

    for flag, _mod_name, fn in expected_specs:
        monkeypatch.setenv(flag, "1")
        assert fn() is True
        monkeypatch.delenv(flag, raising=False)
        assert fn() is False

    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)
    for _flag, _mod_name, fn in expected_specs:
        assert fn() is True


def test_k21_k24_ast_zero_atomics_and_do_not_specialize() -> None:
    modules = (k21_mod, k22_mod, k23_mod, k24_mod)
    for mod in modules:
        src = inspect.getsource(mod)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("atomic_"):
                raise AssertionError(f"{mod.__name__} uses forbidden atomic op: tl.{node.attr}")

    jit_kernels = [
        k21_mod._selective_logprobs_fwd_kernel,
        k21_mod._selective_logprobs_bwd_kernel,
        k22_mod._ple_fwd_kernel,
        k22_mod._ple_bwd_stats_kernel,
        k22_mod._ple_bwd_dk_dq_dw_kernel,
        k22_mod._ple_bwd_dv_kernel,
        k22_mod._ple_reduce_dw_kernel,
        k23_mod._nemotron_gated_rmsnorm_fwd_kernel,
        k23_mod._nemotron_gated_rmsnorm_bwd_kernel,
        k23_mod._nemotron_reduce_dw_kernel,
        k24_mod._ep_softmax_topk_fwd_kernel,
        k24_mod._ep_softmax_topk_bwd_kernel,
    ]
    for fn in jit_kernels:
        dns = set(fn.do_not_specialize)
        assert dns, f"{fn.__name__} missing do_not_specialize"
        constexpr_names = {p.name for p in fn.params if p.is_constexpr}
        assert not (dns & constexpr_names), f"{fn.__name__} overlaps constexpr in do_not_specialize"


def test_k21_k24_sm90_ptxas_zero_spill() -> None:
    """Offline SM90 ptxas-blackwell check: 0 B stack frame, 0 B spill stores, 0 B spill loads across K21–K24."""
    target = GPUTarget("cuda", 90, 32)
    ptxas_bin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    assert ptxas_bin.is_file(), f"ptxas-blackwell not found at {ptxas_bin}"

    configs = [
        # K21: Selective LogProbs (fwd + bwd, masked & unmasked)
        (
            k21_mod._selective_logprobs_fwd_kernel,
            {
                "logits_ptr": "*bf16",
                "index_ptr": "*i64",
                "row_mask_ptr": "*u8",
                "out_ptr": "*fp32",
                "lse_ptr": "*fp32",
                "M": "i32",
                "T": "i32",
                "V": "i32",
                "stride_b": "i64",
                "stride_t": "i64",
                "stride_v": "i64",
            },
            {"HAS_ROW_MASK": True, "BLOCK_V": 2048},
            {"num_warps": 8, "num_stages": 2},
        ),
        (
            k21_mod._selective_logprobs_fwd_kernel,
            {
                "logits_ptr": "*bf16",
                "index_ptr": "*i64",
                "row_mask_ptr": "*i64",
                "out_ptr": "*fp32",
                "lse_ptr": "*fp32",
                "M": "i32",
                "T": "i32",
                "V": "i32",
                "stride_b": "i64",
                "stride_t": "i64",
                "stride_v": "i64",
            },
            {"HAS_ROW_MASK": False, "BLOCK_V": 2048},
            {"num_warps": 8, "num_stages": 2},
        ),
        (
            k21_mod._selective_logprobs_bwd_kernel,
            {
                "dout_ptr": "*fp32",
                "logits_ptr": "*bf16",
                "index_ptr": "*i64",
                "row_mask_ptr": "*u8",
                "lse_ptr": "*fp32",
                "dlogits_ptr": "*bf16",
                "M": "i32",
                "T": "i32",
                "V": "i32",
                "stride_lb": "i64",
                "stride_lt": "i64",
                "stride_lv": "i64",
                "stride_dm": "i64",
                "stride_dv": "i64",
            },
            {"HAS_ROW_MASK": True, "BLOCK_V": 2048},
            {"num_warps": 8, "num_stages": 2},
        ),
        # K22: Qwen4 PLE Gate-Norm (all 5 kernels)
        (
            k22_mod._ple_fwd_kernel,
            {
                "key_ptr": "*bf16",
                "query_ptr": "*bf16",
                "val_ptr": "*bf16",
                "mask_ptr": "*u8",
                "wk_ptr": "*bf16",
                "wq_ptr": "*bf16",
                "wc_ptr": "*bf16",
                "out_flat_ptr": "*bf16",
                "out_normed_ptr": "*bf16",
                "rstd_k_ptr": "*fp32",
                "rstd_q_ptr": "*fp32",
                "g0_ptr": "*fp32",
                "rstd_c_ptr": "*fp32",
                "M": "i32",
                "C": "i32",
                "H": "i32",
                "eps": "fp32",
                "inv_h": "fp32",
                "inv_sqrt_h": "fp32",
            },
            {"HAS_MASK": True, "BLOCK_H": 256},
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            k22_mod._ple_bwd_stats_kernel,
            {
                "dout_flat_ptr": "*bf16",
                "dout_normed_ptr": "*bf16",
                "val_ptr": "*bf16",
                "mask_ptr": "*u8",
                "wc_ptr": "*bf16",
                "g0_ptr": "*fp32",
                "rstd_c_ptr": "*fp32",
                "dot_conv_ptr": "*fp32",
                "dg0_ptr": "*fp32",
                "M": "i32",
                "C": "i32",
                "H": "i32",
                "eps": "fp32",
                "inv_h": "fp32",
            },
            {"HAS_MASK": True, "BLOCK_H": 256},
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            k22_mod._ple_bwd_dk_dq_dw_kernel,
            {
                "key_ptr": "*bf16",
                "query_ptr": "*bf16",
                "val_ptr": "*bf16",
                "mask_ptr": "*u8",
                "dout_normed_ptr": "*bf16",
                "wk_ptr": "*bf16",
                "wq_ptr": "*bf16",
                "rstd_k_ptr": "*fp32",
                "rstd_q_ptr": "*fp32",
                "g0_ptr": "*fp32",
                "rstd_c_ptr": "*fp32",
                "dg0_ptr": "*fp32",
                "dkey_ptr": "*bf16",
                "dquery_ptr": "*bf16",
                "dw_k_part_ptr": "*fp32",
                "dw_q_part_ptr": "*fp32",
                "dw_c_part_ptr": "*fp32",
                "M": "i32",
                "C": "i32",
                "H": "i32",
                "inv_h": "fp32",
                "inv_sqrt_h": "fp32",
                "rows_per_split": "i32",
            },
            {"HAS_MASK": True, "BLOCK_H": 128},
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            k22_mod._ple_bwd_dv_kernel,
            {
                "dout_flat_ptr": "*bf16",
                "dout_normed_ptr": "*bf16",
                "val_ptr": "*bf16",
                "mask_ptr": "*u8",
                "wc_ptr": "*bf16",
                "g0_ptr": "*fp32",
                "rstd_c_ptr": "*fp32",
                "dot_conv_ptr": "*fp32",
                "dval_ptr": "*bf16",
                "M": "i32",
                "C": "i32",
                "H": "i32",
            },
            {"HAS_MASK": True, "BLOCK_H": 256},
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            k22_mod._ple_reduce_dw_kernel,
            {
                "dw_k_part_ptr": "*fp32",
                "dw_q_part_ptr": "*fp32",
                "dw_c_part_ptr": "*fp32",
                "dw_k_ptr": "*bf16",
                "dw_q_ptr": "*bf16",
                "dw_c_ptr": "*bf16",
                "C": "i32",
                "H": "i32",
                "N_SPLITS": "i32",
            },
            {"BLOCK_H": 256},
            {"num_warps": 4, "num_stages": 2},
        ),
        # K23: Nemotron-H Grouped Gated RMSNorm (SINGLE_TILE=True and False + reduce)
        (
            k23_mod._nemotron_gated_rmsnorm_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "w_ptr": "*bf16",
                "out_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "M": "i32",
                "D": "i32",
                "G": "i32",
                "GROUP_SIZE": "i32",
                "eps": "fp32",
            },
            {"BLOCK_G": 1024, "SINGLE_TILE": True},
            {"num_warps": 8, "num_stages": 2},
        ),
        (
            k23_mod._nemotron_gated_rmsnorm_fwd_kernel,
            {
                "x_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "w_ptr": "*bf16",
                "out_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "M": "i32",
                "D": "i32",
                "G": "i32",
                "GROUP_SIZE": "i32",
                "eps": "fp32",
            },
            {"BLOCK_G": 512, "SINGLE_TILE": False},
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            k23_mod._nemotron_gated_rmsnorm_bwd_kernel,
            {
                "x_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "dout_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "dgate_ptr": "*bf16",
                "dw_part_ptr": "*fp32",
                "M": "i32",
                "D": "i32",
                "G": "i32",
                "GROUP_SIZE": "i32",
                "N_SPLITS": "i32",
            },
            {"BLOCK_G": 1024, "SINGLE_TILE": True},
            {"num_warps": 8, "num_stages": 2},
        ),
        (
            k23_mod._nemotron_gated_rmsnorm_bwd_kernel,
            {
                "x_ptr": "*bf16",
                "gate_ptr": "*bf16",
                "w_ptr": "*bf16",
                "rstd_ptr": "*fp32",
                "dout_ptr": "*bf16",
                "dx_ptr": "*bf16",
                "dgate_ptr": "*bf16",
                "dw_part_ptr": "*fp32",
                "M": "i32",
                "D": "i32",
                "G": "i32",
                "GROUP_SIZE": "i32",
                "N_SPLITS": "i32",
            },
            {"BLOCK_G": 512, "SINGLE_TILE": False},
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            k23_mod._nemotron_reduce_dw_kernel,
            {
                "dw_part_ptr": "*fp32",
                "dw_ptr": "*bf16",
                "N_SPLITS": "i32",
                "D": "i32",
            },
            {"BLOCK_D": 256},
            {"num_warps": 4, "num_stages": 2},
        ),
        # K24: EP Softmax Top-K Router (fwd + bwd, E=128/256, K=8)
        (
            k24_mod._ep_softmax_topk_fwd_kernel,
            {
                "logits_ptr": "*bf16",
                "bias_ptr": "*fp32",
                "out_weights_ptr": "*fp32",
                "out_indices_ptr": "*i64",
                "lse_ptr": "*fp32",
                "logits_stride_m": "i64",
                "out_stride_m": "i64",
                "M": "i32",
                "E": "i32",
                "top_k": "i32",
                "eps": "fp32",
            },
            {"HAS_BIAS": True, "NORM_TOPK": True, "BLOCK_E": 128, "TOP_K": 8},
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            k24_mod._ep_softmax_topk_bwd_kernel,
            {
                "dout_ptr": "*fp32",
                "logits_ptr": "*bf16",
                "lse_ptr": "*fp32",
                "topk_indices_ptr": "*i64",
                "dlogits_ptr": "*bf16",
                "logits_stride_m": "i64",
                "dlogits_stride_m": "i64",
                "dout_stride_m": "i64",
                "M": "i32",
                "E": "i32",
                "top_k": "i32",
                "eps": "fp32",
            },
            {"NORM_TOPK": True, "BLOCK_E": 128, "TOP_K": 8},
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            k24_mod._ep_softmax_topk_fwd_kernel,
            {
                "logits_ptr": "*bf16",
                "bias_ptr": "*bf16",
                "out_weights_ptr": "*fp32",
                "out_indices_ptr": "*i64",
                "lse_ptr": "*fp32",
                "logits_stride_m": "i64",
                "out_stride_m": "i64",
                "M": "i32",
                "E": "i32",
                "top_k": "i32",
                "eps": "fp32",
            },
            {"HAS_BIAS": False, "NORM_TOPK": False, "BLOCK_E": 256, "TOP_K": 8},
            {"num_warps": 4, "num_stages": 2},
        ),
        (
            k24_mod._ep_softmax_topk_bwd_kernel,
            {
                "dout_ptr": "*fp32",
                "logits_ptr": "*bf16",
                "lse_ptr": "*fp32",
                "topk_indices_ptr": "*i64",
                "dlogits_ptr": "*bf16",
                "logits_stride_m": "i64",
                "dlogits_stride_m": "i64",
                "dout_stride_m": "i64",
                "M": "i32",
                "E": "i32",
                "top_k": "i32",
                "eps": "fp32",
            },
            {"NORM_TOPK": False, "BLOCK_E": 256, "TOP_K": 8},
            {"num_warps": 4, "num_stages": 2},
        ),
    ]

    for fn, sig, consts, opts in configs:
        compiled = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=target,
            options=opts,
        )
        assert compiled.asm.get("ptx")
        with (
            tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as ptx_f,
            tempfile.NamedTemporaryFile(suffix=".cubin") as cubin_f,
        ):
            ptx_f.write(compiled.asm["ptx"])
            ptx_f.flush()
            proc = subprocess.run(
                [str(ptxas_bin), "-arch=sm_90a", "-v", ptx_f.name, "-o", cubin_f.name],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            assert Path(cubin_f.name).stat().st_size > 0
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in proc.stderr, (
                f"{fn.__name__} ({consts}) spilled:\n{proc.stderr}"
            )


def test_k21_k24_dtensor_empty_and_compile_fallback_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)

    # Plain CUDA gate refuses CPU and _FakeDTensor even when is_cuda is patched.
    fake_dt = _FakeDTensor(torch.randn(2, 4, 16))
    assert k21_mod._is_plain_cuda_tensor(fake_dt) is False
    assert k22_mod._is_plain_cuda_tensor(fake_dt) is False
    assert k23_mod._is_plain_cuda_tensor(fake_dt) is False
    assert k24_mod._is_plain_cuda_tensor(fake_dt) is False

    # Patch _is_plain_cuda_tensor to accept plain CPU tensors while still rejecting _FakeDTensor.
    def _plain_only(t: torch.Tensor) -> bool:
        return type(t) is torch.Tensor or (type(t) is nn.Parameter and type(t.data) is torch.Tensor)

    for mod in (k21_mod, k22_mod, k23_mod, k24_mod):
        monkeypatch.setattr(mod, "_is_plain_cuda_tensor", _plain_only)

    # K21: DTensor, empty B=0/T=0, compile bypass
    lg = torch.randn(2, 5, 32)
    idx = torch.randint(0, 32, (2, 5))
    rm = torch.ones(2, 5, dtype=torch.bool)
    assert k21_mod.can_use_triton_selective_logprobs(lg, idx, rm) is True
    assert k21_mod.can_use_triton_selective_logprobs(_FakeDTensor(lg), idx, rm) is False
    assert (
        k21_mod.can_use_triton_selective_logprobs(torch.empty(0, 5, 32), torch.empty(0, 5, dtype=torch.long)) is False
    )
    assert (
        k21_mod.can_use_triton_selective_logprobs(torch.empty(2, 0, 32), torch.empty(2, 0, dtype=torch.long)) is False
    )
    assert k21_mod.fused_selective_logprobs(torch.empty(0, 5, 32), torch.empty(0, 5, dtype=torch.long)).shape == (0, 5)

    # K22: DTensor, empty B=0/S=0
    k = torch.randn(2, 4, 32)
    q = torch.randn(2, 4, 32)
    v = torch.randn(2, 4, 16)
    wk, wq, wc = torch.zeros(32), torch.zeros(32), torch.zeros(32)
    assert k22_mod.can_use_triton_qwen4_ple_gate_norm(k, q, v, wk, wq, wc, hc_count=2, hidden_size=16) is True
    assert (
        k22_mod.can_use_triton_qwen4_ple_gate_norm(_FakeDTensor(k), q, v, wk, wq, wc, hc_count=2, hidden_size=16)
        is False
    )
    assert (
        k22_mod.can_use_triton_qwen4_ple_gate_norm(k, q, v, _FakeDTensor(wk), wq, wc, hc_count=2, hidden_size=16)
        is False
    )
    assert (
        k22_mod.can_use_triton_qwen4_ple_gate_norm(
            torch.empty(0, 4, 32), torch.empty(0, 4, 32), torch.empty(0, 4, 16), wk, wq, wc, hc_count=2, hidden_size=16
        )
        is False
    )
    of0, on0 = k22_mod.fused_qwen4_ple_gate_norm(
        torch.empty(2, 0, 32), torch.empty(2, 0, 32), torch.empty(2, 0, 16), wk, wq, wc, hc_count=2, hidden_size=16
    )
    assert of0.shape == (2, 0, 32) and on0.shape == (2, 0, 32)

    # K23: DTensor, empty, non-divisible group_size
    x = torch.randn(2, 4, 64)
    g = torch.randn(2, 4, 64)
    w = torch.ones(64)
    assert k23_mod.can_use_triton_nemotron_h_gated_rmsnorm(x, g, w, group_size=16) is True
    assert k23_mod.can_use_triton_nemotron_h_gated_rmsnorm(_FakeDTensor(x), g, w, group_size=16) is False
    assert k23_mod.can_use_triton_nemotron_h_gated_rmsnorm(x, g, w, group_size=12) is False
    assert (
        k23_mod.can_use_triton_nemotron_h_gated_rmsnorm(torch.empty(0, 4, 64), torch.empty(0, 4, 64), w, group_size=16)
        is False
    )
    assert k23_mod.fused_nemotron_h_gated_rmsnorm(
        torch.empty(2, 0, 64), torch.empty(2, 0, 64), w, group_size=16
    ).shape == (
        2,
        0,
        64,
    )

    # K24: DTensor, empty, E > 256, 2D bias
    rl = torch.randn(8, 32)
    b = torch.zeros(32)
    assert k24_mod.can_use_triton_ep_softmax_topk_router(rl, b, top_k=4) is True
    assert k24_mod.can_use_triton_ep_softmax_topk_router(_FakeDTensor(rl), b, top_k=4) is False
    assert k24_mod.can_use_triton_ep_softmax_topk_router(torch.empty(0, 32), b, top_k=4) is False
    assert k24_mod.can_use_triton_ep_softmax_topk_router(torch.randn(4, 257), None, top_k=4) is False
    assert k24_mod.can_use_triton_ep_softmax_topk_router(rl, torch.zeros(8, 32), top_k=4) is False
    w0, i0 = k24_mod.fused_ep_softmax_topk_router(torch.empty(0, 32), b, top_k=4)
    assert w0.shape == (0, 4) and i0.shape == (0, 4)

    # torch.compiler.is_compiling() disables all 4
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert k21_mod.can_use_triton_selective_logprobs(lg, idx, rm) is False
    assert k22_mod.can_use_triton_qwen4_ple_gate_norm(k, q, v, wk, wq, wc, hc_count=2, hidden_size=16) is False
    assert k23_mod.can_use_triton_nemotron_h_gated_rmsnorm(x, g, w, group_size=16) is False
    assert k24_mod.can_use_triton_ep_softmax_topk_router(rl, b, top_k=4) is False


def test_drop_in_production_caller_wiring_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    def _plain_only(t: torch.Tensor) -> bool:
        return type(t) is torch.Tensor or (type(t) is nn.Parameter and type(t.data) is torch.Tensor)

    for mod in (k21_mod, k22_mod, k23_mod, k24_mod):
        monkeypatch.setattr(mod, "_is_plain_cuda_tensor", _plain_only)
    monkeypatch.delenv(ALL_PROMOTED_ENV_VAR, raising=False)

    # 1. K21 -> halo.kernels.logprobs.selective_logprobs
    k21_hits: list[tuple] = []

    def _spy_k21(logits, index, row_mask=None):
        k21_hits.append((tuple(logits.shape), row_mask is not None))
        return k21_mod.eager_selective_logprobs(logits, index, row_mask)

    monkeypatch.setattr(logprobs_mod, "fused_selective_logprobs", _spy_k21)
    torch.manual_seed(21)
    lg = torch.randn(2, 7, 41, dtype=torch.bfloat16)
    idx = torch.randint(0, 41, (2, 6))
    rm = torch.randint(0, 2, (2, 6))
    out_fused = logprobs_mod.selective_logprobs(lg[:, :-1], idx, row_mask=rm)
    assert len(k21_hits) == 1
    monkeypatch.setenv("HALO_FUSED_SELECTIVE_LOGPROBS", "0")
    out_eager = logprobs_mod.selective_logprobs(lg[:, :-1], idx, row_mask=rm)
    assert len(k21_hits) == 1
    torch.testing.assert_close(out_fused, out_eager, rtol=0.0, atol=0.0)
    monkeypatch.delenv("HALO_FUSED_SELECTIVE_LOGPROBS", raising=False)

    # 2. K22 -> halo.models.families.qwen4_exp.documents.document_ple_forward
    k22_hits: list[tuple] = []

    def _spy_k22(*args, **kwargs):
        k22_hits.append((kwargs["hc_count"], kwargs["hidden_size"], kwargs.get("conv_mask") is not None))
        return k22_mod.eager_qwen4_ple_gate_norm(*args, **kwargs)

    monkeypatch.setattr(qwen4_docs_mod, "fused_qwen4_ple_gate_norm", _spy_k22)
    cfg = tiny_qwen4_exp_text_config()
    torch.manual_seed(22)
    ple = qwen4_exp_modeling.Qwen4ExpTextPLELayer(cfg, layer_idx=1, ple_layer_index=0).eval()
    with torch.no_grad():
        for p in ple.parameters():
            p.normal_(std=0.25)
    hidden = torch.randn(2, 12, cfg.hc_count * cfg.hidden_size)
    ids = torch.randint(8, 256, (2, 12))
    cm = torch.ones(2, 12, dtype=torch.long)
    cm[0, 9:] = 0

    with torch.no_grad():
        y_k22 = qwen4_docs_mod.document_ple_forward(ple, hidden, ids, None, conv_mask=cm)
        assert len(k22_hits) == 1

        # Hook on norm_key must fall back to eager!
        hook_fired = []
        handle = ple.norm_key.register_forward_hook(lambda _m, _i, o: (hook_fired.append(True), o)[1])
        try:
            y_hooked = qwen4_docs_mod.document_ple_forward(ple, hidden, ids, None, conv_mask=cm)
        finally:
            handle.remove()
        assert hook_fired == [True]
        assert len(k22_hits) == 1
        torch.testing.assert_close(y_k22, y_hooked, rtol=1e-5, atol=1e-5)

        # _fsdp_state on norm_conv must fall back to eager!
        ple.norm_conv._fsdp_state = object()
        try:
            _ = qwen4_docs_mod.document_ple_forward(ple, hidden, ids, None, conv_mask=cm)
        finally:
            delattr(ple.norm_conv, "_fsdp_state")
        assert len(k22_hits) == 1

    # 3. K23 -> halo.models.families.nemotron_h.apply_nemotron_h_patches (NemotronHRMSNormGated)
    orig_norm_fwd = nemotron_modeling.NemotronHRMSNormGated.forward
    orig_scan = nemotron_modeling.mamba2_chunk_scan
    orig_fused_scan = nemotron_modeling.mamba2_split_conv1d_scan_combined
    orig_mixer_init = nemotron_modeling.NemotronHMamba2Mixer.__init__
    orig_mixer_fwd = nemotron_modeling.NemotronHMamba2Mixer.forward
    try:
        nemotron_h_mod.apply_nemotron_h_patches()
        k23_hits: list[int] = []

        def _spy_k23(hidden_states, gate, weight, group_size, eps=1e-6):
            k23_hits.append(group_size)
            return k23_mod.eager_nemotron_h_gated_rmsnorm(hidden_states, gate, weight, group_size, eps)

        monkeypatch.setattr(nemotron_h_mod, "fused_nemotron_h_gated_rmsnorm", _spy_k23)
        norm = nemotron_modeling.NemotronHRMSNormGated(hidden_size=64, group_size=16, eps=1e-6)
        with torch.no_grad():
            norm.weight.normal_(mean=1.0, std=0.2)
        x = torch.randn(2, 5, 64)
        g = torch.randn(2, 5, 64)
        y_k23 = norm(x, gate=g)
        assert k23_hits == [16]

        # gate=None must fall back
        _ = norm(x, gate=None)
        assert k23_hits == [16]

        # norm_before_gate=True must fall back
        norm.norm_before_gate = True
        _ = norm(x, gate=g)
        norm.norm_before_gate = False
        assert k23_hits == [16]

        # hook must fall back
        h_n = norm.register_forward_hook(lambda _m, _i, o: o)
        try:
            y_ref = norm(x, gate=g)
        finally:
            h_n.remove()
        assert k23_hits == [16]
        torch.testing.assert_close(y_k23, y_ref, rtol=0.0, atol=0.0)
    finally:
        nemotron_modeling.NemotronHRMSNormGated.forward = orig_norm_fwd
        nemotron_modeling.mamba2_chunk_scan = orig_scan
        nemotron_modeling.mamba2_split_conv1d_scan_combined = orig_fused_scan
        nemotron_modeling.NemotronHMamba2Mixer.__init__ = orig_mixer_init
        nemotron_modeling.NemotronHMamba2Mixer.forward = orig_mixer_fwd

    # 4. K24 -> EPRoutingMixin & Qwen3/Qwen3Next/Qwen3.5 routers
    k24_hits: list[tuple] = []

    def _spy_k24(router_logits, balancing_bias=None, *, top_k=8, norm_topk_prob=True, eps=0.0):
        k24_hits.append((top_k, norm_topk_prob, balancing_bias is not None))
        return k24_mod.eager_ep_softmax_topk_router(
            router_logits, balancing_bias, top_k=top_k, norm_topk_prob=norm_topk_prob, eps=eps
        )

    monkeypatch.setattr(routing_mod, "fused_ep_softmax_topk_router", _spy_k24)
    monkeypatch.setattr(qwen3_5_ep_mod, "fused_ep_softmax_topk_router", _spy_k24)

    class _DummySoftmaxRouter(EPRoutingMixin, nn.Module):
        _TOPK_WEIGHT_NORM_EPS = 0.0

        def __init__(self, *, norm_topk_prob: bool = True, n_group: int = 1):
            super().__init__()
            self.top_k = 4
            self.n_group = n_group
            self._forced_topk_indices = None
            self.gate = SimpleNamespace(norm_topk_prob=norm_topk_prob)
            self._bias = torch.randn(16) * 0.05

        def _transient_balancing_bias(self, _logits):
            return self._bias

        def _softmax_biased_route_normalize(self):
            return self.gate.norm_topk_prob

        def _gate_weights_at(self, router_logits, indices):
            return self._softmax_gate_weights_at(router_logits, indices, normalize=self.gate.norm_topk_prob)

    router = _DummySoftmaxRouter(norm_topk_prob=True)
    r_logits = torch.randn(12, 16)
    idx_f, w_f = router._biased_route(r_logits)
    assert len(k24_hits) == 1

    # Routing replay armed must bypass fused kernel
    router._forced_topk_indices = idx_f.clone()
    router._forced_cursor = 0
    router._forced_consumed_total = 0
    router._replay_flip_counts = None
    idx_rep, w_rep = router._biased_route(r_logits)
    assert len(k24_hits) == 1
    assert torch.equal(idx_f, idx_rep)
    torch.testing.assert_close(w_f, w_rep, rtol=1e-6, atol=1e-6)
    router._forced_topk_indices = None

    # n_group > 1 must bypass fused kernel
    router.n_group = 4
    _ = router._biased_route(r_logits)
    assert len(k24_hits) == 1
    router.n_group = 1

    # Verify EPQwen3MoELayer / EPQwen3NextMoELayer declare _softmax_biased_route_normalize
    assert EPQwen3MoELayer._softmax_biased_route_normalize is not EPRoutingMixin._softmax_biased_route_normalize
    assert EPQwen3NextMoELayer._softmax_biased_route_normalize is not EPRoutingMixin._softmax_biased_route_normalize

    # Verify EPQwen3_5MoELayer._biased_route calls K24 when eligible
    q35_dummy = SimpleNamespace(
        top_k=4,
        _forced_topk_indices=None,
        _transient_balancing_bias=lambda _x: router._bias,
        _biased_topk=lambda _x: idx_f,
    )
    idx_35, w_35 = EPQwen3_5MoELayer._biased_route(q35_dummy, r_logits)
    assert len(k24_hits) == 2
    assert torch.equal(idx_35, idx_f)
    torch.testing.assert_close(w_35, w_f.float(), rtol=1e-6, atol=1e-6)


_INTERP_PROBE = r"""
import torch
import halo.kernels.selective_logprobs as k21
import halo.kernels.qwen4_ple_gate_norm as k22
import halo.kernels.nemotron_h_gated_rmsnorm as k23
import halo.kernels.ep_softmax_topk_router as k24

torch.manual_seed(1234)

# ---- Kernel #21: Selective LogProbs (FP32 & BF16, with & without row_mask, sliced non-contiguous inputs & dout) ----
for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
    base = torch.randn(2, 7, 137, dtype=dtype)
    idx = torch.randint(0, 137, (2, 6))
    rm = torch.tensor([[1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 1, 1]], dtype=torch.bool)
    dout_full = torch.randn(2, 12, dtype=torch.float32)
    dout = dout_full[:, ::2]  # non-contiguous grad_output!

    for use_mask in (True, False):
        mask_arg = rm if use_mask else None
        x_ref = base.clone().requires_grad_(True)
        y_ref = k21.eager_selective_logprobs(x_ref[:, :-1], idx, mask_arg)
        (dx_ref,) = torch.autograd.grad(y_ref, (x_ref,), dout)

        x_tri = base.clone().requires_grad_(True)
        y_tri = k21._run_triton_selective_logprobs(x_tri[:, :-1], idx, mask_arg)
        (dx_tri,) = torch.autograd.grad(y_tri, (x_tri,), dout)

        assert y_tri.dtype == torch.float32
        assert dx_tri.dtype == dtype
        torch.testing.assert_close(y_tri, y_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(dx_tri.float(), dx_ref.float(), rtol=tol, atol=tol)
        if use_mask:
            assert torch.equal(y_tri[~rm], torch.zeros_like(y_tri[~rm]))
            assert torch.equal(dx_tri[:, :-1][~rm], torch.zeros_like(dx_tri[:, :-1][~rm]))

# ---- Kernel #22: Qwen4 PLE Gate-Norm (FP32 & BF16, with & without conv_mask, non-contiguous dout) ----
for dtype, tol in ((torch.float32, 2e-4), (torch.bfloat16, 3e-2)):
    B, S, C, H = 2, 5, 3, 48
    k0 = torch.randn(B, S, C * H, dtype=dtype)
    q0 = torch.randn(B, S, C * H, dtype=dtype)
    v0 = torch.randn(B, S, H, dtype=dtype)
    wk0 = torch.randn(C * H, dtype=dtype) * 0.2
    wq0 = torch.randn(C * H, dtype=dtype) * 0.2
    wc0 = torch.randn(C * H, dtype=dtype) * 0.2
    cm = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 1, 1]], dtype=torch.bool)
    df = torch.randn(B, S * 2, C * H, dtype=dtype)[:, ::2, :]  # non-contiguous
    dn = torch.randn(B, S * 2, C * H, dtype=dtype)[:, ::2, :]  # non-contiguous

    for use_mask in (True, False):
        m_arg = cm if use_mask else None
        k_r, q_r, v_r = k0.clone().requires_grad_(True), q0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        wk_r, wq_r, wc_r = wk0.clone().requires_grad_(True), wq0.clone().requires_grad_(True), wc0.clone().requires_grad_(True)
        of_r, on_r = k22.eager_qwen4_ple_gate_norm(
            k_r, q_r, v_r, wk_r, wq_r, wc_r, hc_count=C, hidden_size=H, eps=1e-6, conv_mask=m_arg
        )
        grads_r = torch.autograd.grad((of_r, on_r), (k_r, q_r, v_r, wk_r, wq_r, wc_r), (df, dn))

        k_t, q_t, v_t = k0.clone().requires_grad_(True), q0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        wk_t, wq_t, wc_t = wk0.clone().requires_grad_(True), wq0.clone().requires_grad_(True), wc0.clone().requires_grad_(True)
        of_t, on_t = k22._run_triton_qwen4_ple_gate_norm(
            k_t, q_t, v_t, wk_t, wq_t, wc_t, hc_count=C, hidden_size=H, eps=1e-6, conv_mask=m_arg
        )
        grads_t = torch.autograd.grad((of_t, on_t), (k_t, q_t, v_t, wk_t, wq_t, wc_t), (df, dn))

        torch.testing.assert_close(of_t.float(), of_r.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(on_t.float(), on_r.float(), rtol=tol, atol=tol)
        for gt, gr in zip(grads_t, grads_r, strict=True):
            torch.testing.assert_close(gt.float(), gr.float(), rtol=tol, atol=tol)

# ---- Kernel #23: Nemotron-H Grouped Gated RMSNorm (FP32 & BF16, SINGLE_TILE=True and False, non-contiguous dout) ----
for group_size, D in ((48, 96), (1152, 1152)):
    for dtype, tol in ((torch.float32, 2e-4), (torch.bfloat16, 3e-2)):
        B, S = 2, 4
        x0 = torch.randn(B, S, D, dtype=dtype)
        g0 = torch.randn(B, S, D, dtype=dtype)
        w0 = torch.randn(D, dtype=dtype) * 0.5 + 1.0
        dy = torch.randn(B, S * 2, D, dtype=dtype)[:, ::2, :]  # non-contiguous

        x_r, g_r, w_r = x0.clone().requires_grad_(True), g0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        y_r = k23.eager_nemotron_h_gated_rmsnorm(x_r, g_r, w_r, group_size, eps=1e-6)
        dx_r, dg_r, dw_r = torch.autograd.grad(y_r, (x_r, g_r, w_r), dy)

        x_t, g_t, w_t = x0.clone().requires_grad_(True), g0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        y_t = k23._run_triton_nemotron_h_gated_rmsnorm(x_t, g_t, w_t, group_size, eps=1e-6)
        dx_t, dg_t, dw_t = torch.autograd.grad(y_t, (x_t, g_t, w_t), dy)

        torch.testing.assert_close(y_t.float(), y_r.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(dx_t.float(), dx_r.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(dg_t.float(), dg_r.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(dw_t.float(), dw_r.float(), rtol=tol, atol=tol)

# ---- Kernel #24: EP Softmax Top-K Router (FP32 & BF16, HAS_BIAS True/False, NORM_TOPK True/False, 3D + non-contig) ----
for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
    M, E, K = 12, 24, 4
    lg0 = torch.randn(2, 6, E, dtype=dtype)
    b0 = torch.randn(E, dtype=torch.float32) * 0.03
    dw = torch.randn(2, 12, K, dtype=dtype)[:, ::2, :]  # non-contiguous

    for use_bias in (True, False):
        for norm_topk in (True, False):
            b_arg = b0 if use_bias else None
            l_r = lg0.clone().requires_grad_(True)
            w_r, i_r = k24.eager_ep_softmax_topk_router(l_r, b_arg, top_k=K, norm_topk_prob=norm_topk, eps=1e-20)
            (dl_r,) = torch.autograd.grad(w_r, (l_r,), dw)

            l_t = lg0.clone().requires_grad_(True)
            w_t, i_t = k24._run_triton_ep_softmax_topk_router(l_t, b_arg, top_k=K, norm_topk_prob=norm_topk, eps=1e-20)
            (dl_t,) = torch.autograd.grad(w_t, (l_t,), dw)

            assert w_t.dtype == dtype
            assert dl_t.dtype == dtype
            assert torch.equal(i_t, i_r)
            torch.testing.assert_close(w_t.float(), w_r.float(), rtol=tol, atol=tol)
            torch.testing.assert_close(dl_t.float(), dl_r.float(), rtol=tol, atol=tol)

print("CROSS_MODEL_K21_K24_INTERP_OK")
"""


def test_k21_k24_triton_interpreter_fb_parity() -> None:
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "CROSS_MODEL_K21_K24_INTERP_OK" in proc.stdout, (
        f"K21–K24 interpreter parity failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
