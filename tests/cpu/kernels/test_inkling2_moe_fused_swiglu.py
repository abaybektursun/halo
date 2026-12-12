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

"""Deterministic CPU + ``TRITON_INTERPRET=1`` unit tests for ``halo.kernels.inkling2_moe_fused_swiglu``
and its wiring into ``halo.models.families.inkling2``."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import triton
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2Experts
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.kernels.inkling2_moe_fused_swiglu as moe_mod
import halo.models.families.inkling2 as inkling2_mod
from halo.kernels.fused_profile import PROMOTED_FUSED_KERNEL_FLAGS
from halo.kernels.inkling2_moe_fused_swiglu import (
    _can_use_triton_moe_swiglu,
    eager_inkling2_moe_swiglu,
    fused_inkling2_moe_swiglu,
    fused_moe_swiglu_compiled_enabled,
    fused_moe_swiglu_enabled,
    fused_moe_swiglu_recompute_act_enabled,
)
from halo.models.families.inkling2 import apply_inkling2_patches


@pytest.mark.parametrize("M", [1, 8, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_fallback_parity_values_and_grads(M: int, dtype: torch.dtype):
    torch.manual_seed(101 + M)
    H, I, E, K = 32, 16, 4, 2
    x = torch.randn(M, H, dtype=dtype)
    idx = torch.stack([torch.randperm(E)[:K] for _ in range(M)], dim=0)
    wts = torch.softmax(torch.randn(M, K, dtype=torch.float32), dim=-1).to(dtype)
    gup = torch.randn(E, 2 * I, H, dtype=dtype) * 0.1
    dn = torch.randn(E, H, I, dtype=dtype) * 0.1
    gout = torch.randn(M, H, dtype=dtype)

    x_r, w_r, gu_r, dn_r = (t.clone().requires_grad_(True) for t in (x, wts, gup, dn))
    y_r = eager_inkling2_moe_swiglu(x_r, idx, w_r, gu_r, dn_r, gate_softcap=4.0, up_softcap=25.0)
    grads_r = torch.autograd.grad(y_r, (x_r, w_r, gu_r, dn_r), gout)

    x_d, w_d, gu_d, dn_d = (t.clone().requires_grad_(True) for t in (x, wts, gup, dn))
    y_d = fused_inkling2_moe_swiglu(x_d, idx, w_d, gu_d, dn_d, gate_softcap=4.0, up_softcap=25.0)
    grads_d = torch.autograd.grad(y_d, (x_d, w_d, gu_d, dn_d), gout)

    assert torch.equal(y_d, y_r)
    for gd, gr in zip(grads_d, grads_r, strict=True):
        assert torch.equal(gd, gr)


def test_env_flag_defaults_on_and_opt_out(monkeypatch: pytest.MonkeyPatch):
    # Pin CPU/no-CUDA here so defaults stay host-independent; arch-aware CUDA dispatch is tested separately below.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU_COMPILED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT", raising=False)
    assert fused_moe_swiglu_enabled() is True
    assert fused_moe_swiglu_compiled_enabled() is False
    assert fused_moe_swiglu_recompute_act_enabled() is False
    assert "HALO_FUSED_MOE_SWIGLU_COMPILED" not in PROMOTED_FUSED_KERNEL_FLAGS
    assert "HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT" not in PROMOTED_FUSED_KERNEL_FLAGS

    # Strict opt-in: HALO_FUSED_ALL_PROMOTED=1 must NOT enable HALO_FUSED_MOE_SWIGLU_COMPILED or RECOMPUTE_ACT.
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "1")
    assert fused_moe_swiglu_enabled() is True
    assert fused_moe_swiglu_compiled_enabled() is False
    assert fused_moe_swiglu_recompute_act_enabled() is False

    # Explicit opt-in enables compiled custom_op and recompute_act paths independently.
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU_COMPILED", "1")
    assert fused_moe_swiglu_compiled_enabled() is True
    assert fused_moe_swiglu_recompute_act_enabled() is False

    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT", "1")
    assert fused_moe_swiglu_recompute_act_enabled() is True

    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU_COMPILED", "0")
    assert fused_moe_swiglu_compiled_enabled() is False

    # Disabling base kernel overrides both opt-ins.
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU_COMPILED", "1")
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU", "0")
    assert fused_moe_swiglu_enabled() is False
    assert fused_moe_swiglu_compiled_enabled() is False
    assert fused_moe_swiglu_recompute_act_enabled() is False

    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    assert fused_moe_swiglu_enabled() is False
    assert fused_moe_swiglu_compiled_enabled() is False
    assert fused_moe_swiglu_recompute_act_enabled() is False

    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU", "1")
    assert fused_moe_swiglu_enabled() is True
    assert fused_moe_swiglu_compiled_enabled() is True
    assert fused_moe_swiglu_recompute_act_enabled() is True


def test_compiled_arch_aware_blackwell_vs_hopper_dispatch(monkeypatch: pytest.MonkeyPatch):
    """Unset HALO_FUSED_MOE_SWIGLU_COMPILED auto-dispatches on Blackwell (major >= 10) and stays off on Hopper/older."""
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU_COMPILED", raising=False)

    # CUDA unavailable -> safe False.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fused_moe_swiglu_compiled_enabled() is False
    assert fused_moe_swiglu_compiled_enabled(device=torch.device("cpu")) is False

    # Hopper (9, 0) & older (8, 0) with unset env -> False (zero Hopper regression).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for cap in ((8, 0), (9, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None, c=cap: c)
        assert fused_moe_swiglu_compiled_enabled() is False
        assert fused_moe_swiglu_compiled_enabled(device=torch.device("cuda", 0)) is False
        assert fused_moe_swiglu_compiled_enabled(device="cuda:0") is False
        assert fused_moe_swiglu_compiled_enabled(device=0) is False

    # Blackwell (10, 0) and (12, 0) with unset env (or blank env) -> True on CUDA devices, False on CPU.
    for cap in ((10, 0), (12, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None, c=cap: c)
        monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU_COMPILED", raising=False)
        assert fused_moe_swiglu_compiled_enabled() is True
        assert fused_moe_swiglu_compiled_enabled(device=torch.device("cuda", 0)) is True
        assert fused_moe_swiglu_compiled_enabled(device="cuda:0") is True
        assert fused_moe_swiglu_compiled_enabled(device=0) is True
        assert fused_moe_swiglu_compiled_enabled(device=torch.device("cpu")) is False

        monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU_COMPILED", "")
        assert fused_moe_swiglu_compiled_enabled() is True
        assert fused_moe_swiglu_compiled_enabled(device=torch.device("cuda", 0)) is True

    # Explicit override =0 on Blackwell (12, 0) -> False.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU_COMPILED", "0")
    assert fused_moe_swiglu_compiled_enabled() is False
    assert fused_moe_swiglu_compiled_enabled(device=torch.device("cuda", 0)) is False

    # Explicit override =1 on Hopper (9, 0) -> True.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU_COMPILED", "1")
    assert fused_moe_swiglu_compiled_enabled() is True
    assert fused_moe_swiglu_compiled_enabled(device=torch.device("cuda", 0)) is True

    # HALO_FUSED_ALL_PROMOTED=1 on Hopper (9, 0) with unset COMPILED stays False.
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU_COMPILED", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "1")
    assert fused_moe_swiglu_compiled_enabled() is False

    # Disabling HALO_FUSED_MOE_SWIGLU=0 or HALO_FUSED_ALL_PROMOTED=0 overrides Blackwell (12, 0) auto-default.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU_COMPILED", raising=False)
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU", "0")
    assert fused_moe_swiglu_compiled_enabled() is False
    assert fused_moe_swiglu_compiled_enabled(device=torch.device("cuda", 0)) is False

    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    assert fused_moe_swiglu_compiled_enabled() is False
    assert fused_moe_swiglu_compiled_enabled(device=torch.device("cuda", 0)) is False


def test_compile_and_shape_guards(monkeypatch: pytest.MonkeyPatch):
    x = torch.randn(4, 32)
    idx = torch.randint(0, 4, (4, 2))
    wts = torch.ones(4, 2) * 0.5
    gup = torch.randn(4, 32, 32)
    dn = torch.randn(4, 32, 16)
    assert not _can_use_triton_moe_swiglu(x, idx, wts, gup, dn, 4.0, 25.0)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not _can_use_triton_moe_swiglu(x, idx, wts, gup, dn, 4.0, 25.0)


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data.detach(), require_grad=data.requires_grad)

    @property
    def is_cuda(self) -> bool:
        return True


@pytest.mark.parametrize("is_loop", [False, True])
def test_inkling2_experts_wiring_dispatch_opt_out_and_guards(monkeypatch: pytest.MonkeyPatch, is_loop: bool):
    apply_inkling2_patches()
    torch.manual_seed(23)
    if is_loop:
        cfg = Inkling2LoopTextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=16,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=2,
            loop_gate_rank=8,
            n_layers_per_attn_res_block=2,
        )
        experts = Inkling2LoopExperts(cfg).eval()
    else:
        cfg = Inkling2TextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=16,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_layers_per_attn_res_block=2,
        )
        experts = Inkling2Experts(cfg).eval()

    with torch.no_grad():
        experts.gate_up_proj.normal_(std=0.1)
        experts.down_proj.normal_(std=0.1)

    x_cpu = torch.randn(4, 32)
    idx = torch.stack([torch.randperm(4)[:2] for _ in range(4)], dim=0)
    wts = torch.softmax(torch.randn(4, 2), dim=-1)
    ref = eager_inkling2_moe_swiglu(x_cpu, idx, wts, experts.gate_up_proj, experts.down_proj)

    calls: list[tuple[float, float]] = []

    def spy_fused(hs, tk_idx, tk_w, gup, dn, *, gate_softcap=4.0, up_softcap=25.0):
        calls.append((gate_softcap, up_softcap))
        return eager_inkling2_moe_swiglu(
            hs.as_subclass(torch.Tensor),
            tk_idx,
            tk_w,
            gup,
            dn,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
        )

    monkeypatch.setattr(inkling2_mod, "fused_inkling2_moe_swiglu", spy_fused)

    # CPU stays on upstream path.
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    out_cpu = experts(x_cpu, idx, wts)
    torch.testing.assert_close(out_cpu, ref, rtol=1e-5, atol=1e-5)
    assert calls == []

    # Fake CUDA routes through fused_inkling2_moe_swiglu when enabled.
    x_cuda = _FakeCudaTensor(x_cpu)
    out_on = experts(x_cuda, idx, wts)
    torch.testing.assert_close(out_on, ref, rtol=1e-5, atol=1e-5)
    assert len(calls) == 1

    # Opt-out via HALO_FUSED_MOE_SWIGLU=0 skips fused kernel.
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU", "0")
    out_off = experts(x_cpu, idx, wts)
    torch.testing.assert_close(out_off, ref, rtol=1e-5, atol=1e-5)
    assert len(calls) == 1

    # Opt-out via HALO_FUSED_ALL_PROMOTED=0 skips fused kernel.
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    out_all_off = experts(x_cpu, idx, wts)
    torch.testing.assert_close(out_all_off, ref, rtol=1e-5, atol=1e-5)
    assert len(calls) == 1

    # Compiling guard bypasses fused kernel cleanly (0 graph breaks).
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    _ = experts(x_cpu, idx, wts)
    assert len(calls) == 1
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # FSDP2 / EP markers bypass fused kernel cleanly.
    experts._is_expert_parallel = True
    _ = experts(x_cpu, idx, wts)
    assert len(calls) == 1
    experts._is_expert_parallel = False
    experts._fsdp_state = object()
    _ = experts(x_cpu, idx, wts)
    assert len(calls) == 1
    delattr(experts, "_fsdp_state")


@pytest.mark.parametrize("is_loop", [False, True])
def test_inkling2_experts_decode_threshold_dispatch(monkeypatch: pytest.MonkeyPatch, is_loop: bool):
    """Eager decode (M >= 1, including 1, 5, 8, 16, 30, 64) and training (torch.is_grad_enabled())
    route to fused_inkling2_moe_swiglu; torch.compile(fullgraph=True) bypasses per compiler law K11."""
    assert inkling2_mod._MOE_SWIGLU_MIN_INFER_TOKENS == 1
    apply_inkling2_patches()
    torch.manual_seed(29)
    if is_loop:
        cfg = Inkling2LoopTextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=16,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=2,
            loop_gate_rank=8,
            n_layers_per_attn_res_block=2,
        )
        experts = Inkling2LoopExperts(cfg).eval()
    else:
        cfg = Inkling2TextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=16,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_layers_per_attn_res_block=2,
        )
        experts = Inkling2Experts(cfg).eval()

    with torch.no_grad():
        experts.gate_up_proj.normal_(std=0.1)
        experts.down_proj.normal_(std=0.1)

    calls: list[int] = []

    def spy_fused(hs, tk_idx, tk_w, gup, dn, *, gate_softcap=4.0, up_softcap=25.0):
        calls.append(int(hs.shape[0]))
        return eager_inkling2_moe_swiglu(
            hs.as_subclass(torch.Tensor),
            tk_idx,
            tk_w,
            gup,
            dn,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
        )

    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.setattr(inkling2_mod, "fused_inkling2_moe_swiglu", spy_fused)
    # Prevent SoftcappedSwiGLU inside upstream fallback from launching CUDA Triton on _FakeCudaTensor.
    monkeypatch.setattr(inkling2_mod, "fused_glu_enabled", lambda: False)

    def _make_inputs(m_tokens: int):
        x = torch.randn(m_tokens, 32)
        idx = torch.stack([torch.randperm(4)[:2] for _ in range(m_tokens)], dim=0)
        wts = torch.softmax(torch.randn(m_tokens, 2), dim=-1)
        ref = eager_inkling2_moe_swiglu(x, idx, wts, experts.gate_up_proj, experts.down_proj)
        return _FakeCudaTensor(x), idx, wts, ref

    # 1. Eager decode across M in (1, 5, 8, 16, 30, 64) under no_grad and inference_mode routes to fused kernel.
    with torch.no_grad():
        for m_tokens in (1, 5, 8, 16, 30, 64):
            x_cuda, idx, wts, ref = _make_inputs(m_tokens)
            out = experts(x_cuda, idx, wts)
            torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert calls == [1, 5, 8, 16, 30, 64]

    with torch.inference_mode():
        x_cuda, idx, wts, ref = _make_inputs(16)
        out = experts(x_cuda, idx, wts)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert calls == [1, 5, 8, 16, 30, 64, 16]

    # 2. Training (grad enabled) routes through fused_inkling2_moe_swiglu.
    with torch.enable_grad():
        x_cuda, idx, wts, ref = _make_inputs(4)
        out = experts(x_cuda, idx, wts)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert calls == [1, 5, 8, 16, 30, 64, 16, 4]

    # 3. Opt-out via HALO_FUSED_MOE_SWIGLU=0 and HALO_FUSED_ALL_PROMOTED=0 skips fused kernel even for M=1..30.
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU", "0")
    with torch.no_grad():
        x_cuda, idx, wts, ref = _make_inputs(8)
        out = experts(x_cuda, idx, wts)
        torch.testing.assert_close(out.as_subclass(torch.Tensor), ref, rtol=1e-5, atol=1e-5)
    assert len(calls) == 8

    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    with torch.no_grad():
        x_cuda, idx, wts, ref = _make_inputs(1)
        out = experts(x_cuda, idx, wts)
        torch.testing.assert_close(out.as_subclass(torch.Tensor), ref, rtol=1e-5, atol=1e-5)
    assert len(calls) == 8

    # 4. torch.compile(fullgraph=True) bypasses fused kernel cleanly per K11 (zero graph breaks).
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    experts.config._experts_implementation = "batched_mm"
    torch._dynamo.reset()
    compiled_experts = torch.compile(experts, fullgraph=True, backend="eager")
    with torch.no_grad():
        x_plain = torch.randn(4, 32)
        idx = torch.stack([torch.randperm(4)[:2] for _ in range(4)], dim=0)
        wts = torch.softmax(torch.randn(4, 2), dim=-1)
        ref = eager_inkling2_moe_swiglu(x_plain, idx, wts, experts.gate_up_proj, experts.down_proj)
        out_comp = compiled_experts(x_plain, idx, wts)
        torch.testing.assert_close(out_comp, ref, rtol=1e-5, atol=1e-5)
    assert len(calls) == 8


def test_fused_moe_swiglu_internal_decode_vs_train_dispatch(monkeypatch: pytest.MonkeyPatch):
    """Verify internal routing: 1 <= M <= 32 no-grad BF16/FP16 -> _decode_forward; M > 32, grad_enabled, or FP32 -> _MoESwiGLUFn."""
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.setattr(moe_mod, "_can_use_triton_moe_swiglu", lambda *args, **kwargs: True)

    routes: list[tuple[str, int, torch.dtype]] = []

    def spy_decode(x, idx, wts, gup, dn, g_cap, u_cap):
        routes.append(("decode", int(x.shape[0]), x.dtype))
        return eager_inkling2_moe_swiglu(x, idx, wts, gup, dn, gate_softcap=g_cap, up_softcap=u_cap)

    def spy_apply(x, idx, wts, gup, dn, g_cap, u_cap):
        routes.append(("train_fn", int(x.shape[0]), x.dtype))
        return eager_inkling2_moe_swiglu(x, idx, wts, gup, dn, gate_softcap=g_cap, up_softcap=u_cap)

    monkeypatch.setattr(moe_mod, "_decode_forward", spy_decode)
    monkeypatch.setattr(moe_mod._MoESwiGLUFn, "apply", staticmethod(spy_apply))

    H, I, E, K = 32, 16, 4, 2
    for m_tokens in (1, 5, 8, 16, 30, 64):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            x = torch.randn(m_tokens, H, dtype=dtype)
            idx = torch.stack([torch.randperm(E)[:K] for _ in range(m_tokens)], dim=0)
            wts = torch.softmax(torch.randn(m_tokens, K, dtype=torch.float32), dim=-1).to(dtype)
            gup = torch.randn(E, 2 * I, H, dtype=dtype) * 0.1
            dn = torch.randn(E, H, I, dtype=dtype) * 0.1
            with torch.no_grad():
                fused_inkling2_moe_swiglu(x, idx, wts, gup, dn)

    for m_tokens in (1, 8, 30):
        x = torch.randn(m_tokens, H, dtype=torch.bfloat16, requires_grad=True)
        idx = torch.stack([torch.randperm(E)[:K] for _ in range(m_tokens)], dim=0)
        wts = torch.softmax(torch.randn(m_tokens, K, dtype=torch.float32), dim=-1).to(torch.bfloat16)
        gup = torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.1
        dn = torch.randn(E, H, I, dtype=torch.bfloat16) * 0.1
        with torch.enable_grad():
            fused_inkling2_moe_swiglu(x, idx, wts, gup, dn)

    expected = []
    for m_tokens in (1, 5, 8, 16, 30, 64):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            route = "decode" if (1 <= m_tokens <= 32 and dtype in (torch.bfloat16, torch.float16)) else "train_fn"
            expected.append((route, m_tokens, dtype))
    for m_tokens in (1, 8, 30):
        expected.append(("train_fn", m_tokens, torch.bfloat16))
    assert routes == expected


def test_decode_kernels_do_not_specialize_dynamic_dims():
    """AST check: all dynamic-dim decode kernels must set do_not_specialize on dynamic S / M args."""
    src = inspect.getsource(moe_mod)
    tree = ast.parse(src)
    expected_dns = {
        "_decode_gemv_gu_swiglu_k": {"S"},
        "_decode_gemv_dn_k": {"S"},
        "_unpermute_combine_k": {"M"},
        "_swiglu_recompute_k": {"S"},
        "_weighted_unpermute_bwd_2d_k": {"M"},
    }
    found: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_dns:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
                            found[node.name] = {
                                elt.value
                                for elt in kw.value.elts
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                            }
    assert found == expected_dns


def _make_tiny_experts(is_loop: bool, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Module:
    apply_inkling2_patches()
    if is_loop:
        cfg = Inkling2LoopTextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=16,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=2,
            loop_gate_rank=8,
            n_layers_per_attn_res_block=2,
        )
        experts = Inkling2LoopExperts(cfg).eval().to(dtype=dtype)
    else:
        cfg = Inkling2TextConfig(
            vocab_size=64,
            unpadded_vocab_size=64,
            hidden_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=16,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_layers_per_attn_res_block=2,
        )
        experts = Inkling2Experts(cfg).eval().to(dtype=dtype)
    experts.config._experts_implementation = "batched_mm"
    with torch.no_grad():
        experts.gate_up_proj.normal_(std=0.1)
        experts.down_proj.normal_(std=0.1)
    return experts


@pytest.mark.parametrize("is_loop", [False, True])
def test_compiled_default_off_emits_zero_halo_moe_custom_ops(monkeypatch: pytest.MonkeyPatch, is_loop: bool):
    """Under default env (unset or HALO_FUSED_ALL_PROMOTED=1), compiled no_grad emits 0 halo_moe custom_op nodes."""
    torch.manual_seed(41)
    experts = _make_tiny_experts(is_loop, dtype=torch.bfloat16)
    monkeypatch.setattr(moe_mod, "_is_cuda_tensor", lambda _t: True)

    for all_promoted in (None, "1"):
        monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
        monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU_COMPILED", raising=False)
        if all_promoted is None:
            monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
        else:
            monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", all_promoted)

        torch._dynamo.reset()
        captured_graphs: list[torch.fx.GraphModule] = []

        def _capture(gm: torch.fx.GraphModule, _example_inputs):
            captured_graphs.append(gm)
            return gm.forward

        compiled_experts = torch.compile(experts, fullgraph=True, dynamic=True, backend=_capture)
        with torch.no_grad():
            for m_tokens in (1, 5, 8, 16, 30):
                x = torch.randn(m_tokens, 32, dtype=torch.bfloat16)
                idx = torch.stack([torch.randperm(4)[:2] for _ in range(m_tokens)], dim=0)
                wts = torch.softmax(torch.randn(m_tokens, 2, dtype=torch.float32), dim=-1)
                out = compiled_experts(x, idx, wts)
                ref = eager_inkling2_moe_swiglu(x, idx, wts, experts.gate_up_proj, experts.down_proj)
                torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=3e-2)

        halo_moe_nodes = [node for gm in captured_graphs for node in gm.graph.nodes if "halo_moe" in str(node.target)]
        assert halo_moe_nodes == [], f"Expected 0 halo_moe nodes by default, got {halo_moe_nodes}"


@pytest.mark.parametrize("is_loop", [False, True])
def test_compiled_opt_in_emits_custom_op_zero_breaks_zero_steady_recompiles(
    monkeypatch: pytest.MonkeyPatch, is_loop: bool
):
    """Opt-in HALO_FUSED_MOE_SWIGLU_COMPILED=1 emits 1 halo_moe custom_op node per MoE layer across
    M in (1, 5, 8, 16, 30, 1, 5, 8, 16) with 0 graph breaks, 0 steady recompiles, and strict guards."""
    torch.manual_seed(53)
    layer0 = _make_tiny_experts(is_loop, dtype=torch.bfloat16)
    layer1 = _make_tiny_experts(is_loop, dtype=torch.bfloat16)

    class _TwoLayerMoE(torch.nn.Module):
        def __init__(self, e0: torch.nn.Module, e1: torch.nn.Module):
            super().__init__()
            self.e0 = e0
            self.e1 = e1

        def forward(self, x: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
            h = self.e0(x, idx, wts)
            return self.e1(h, idx, wts)

    two_layer = _TwoLayerMoE(layer0, layer1).eval()

    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU_COMPILED", "1")
    monkeypatch.setattr(moe_mod, "_is_cuda_tensor", lambda _t: True)
    # Run eager reference body inside the custom_op on CPU so this test validates FX capture & guards directly.
    monkeypatch.setattr(
        moe_mod,
        "_decode_forward",
        lambda x, idx, wts, gup, dn, g_cap, u_cap: eager_inkling2_moe_swiglu(
            x, idx, wts, gup, dn, gate_softcap=g_cap, up_softcap=u_cap
        ),
    )

    torch._dynamo.reset()
    captured_graphs: list[torch.fx.GraphModule] = []

    def _capture(gm: torch.fx.GraphModule, _example_inputs):
        captured_graphs.append(gm)
        return gm.forward

    compiled_two_layer = torch.compile(two_layer, fullgraph=True, dynamic=True, backend=_capture)
    seen_compile_counts: list[int] = []
    m_seq = (1, 5, 8, 16, 30, 1, 5, 8, 16)
    with torch.inference_mode():
        for m_tokens in m_seq:
            x = torch.randn(m_tokens, 32, dtype=torch.bfloat16)
            idx = torch.stack([torch.randperm(4)[:2] for _ in range(m_tokens)], dim=0)
            wts = torch.softmax(torch.randn(m_tokens, 2, dtype=torch.float32), dim=-1)
            out = compiled_two_layer(x, idx, wts)
            ref0 = eager_inkling2_moe_swiglu(x, idx, wts, layer0.gate_up_proj, layer0.down_proj)
            ref1 = eager_inkling2_moe_swiglu(ref0, idx, wts, layer1.gate_up_proj, layer1.down_proj)
            torch.testing.assert_close(out, ref1, rtol=0.0, atol=0.0)
            seen_compile_counts.append(len(captured_graphs))

    assert len(captured_graphs) <= 2, f"Expected <= 2 compiled frames (M=1 + dynamic M>=2), got {len(captured_graphs)}"
    # Second pass over (1, 5, 8, 16) must trigger 0 steady recompiles.
    assert seen_compile_counts[-4:] == [seen_compile_counts[-5]] * 4, (
        f"Steady-state recompile detected: {seen_compile_counts}"
    )
    for gm in captured_graphs:
        custom_nodes = [n for n in gm.graph.nodes if "halo_moe.inkling2_moe_swiglu_decode" in str(n.target)]
        assert len(custom_nodes) == 2, (
            f"Expected 1 halo_moe custom_op node per MoE layer (2 total), got {custom_nodes}"
        )

    # Verify M=1 vs M=5[0] exact parity through compiled graph.
    x5 = torch.randn(5, 32, dtype=torch.bfloat16)
    idx5 = torch.stack([torch.randperm(4)[:2] for _ in range(5)], dim=0)
    wts5 = torch.softmax(torch.randn(5, 2, dtype=torch.float32), dim=-1)
    with torch.no_grad():
        y1 = compiled_two_layer(x5[:1], idx5[:1], wts5[:1])
        y5 = compiled_two_layer(x5, idx5, wts5)
    assert float((y1[0] - y5[0]).abs().max().item()) == 0.0
    assert torch.equal(y1[0], y5[0])

    # Verify guards bypass custom_op (0 halo_moe nodes) for M>32, grad_enabled, FP32, EP, FSDP, hooks.
    def _count_custom_nodes(
        mod: torch.nn.Module, x_in: torch.Tensor, idx_in: torch.Tensor, wts_in: torch.Tensor, grad: bool
    ) -> int:
        torch._dynamo.reset()
        gms: list[torch.fx.GraphModule] = []

        def _cap(gm: torch.fx.GraphModule, _ex):
            gms.append(gm)
            return gm.forward

        cmod = torch.compile(mod, fullgraph=True, backend=_cap)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            _ = cmod(x_in, idx_in, wts_in)
        return sum(1 for gm in gms for n in gm.graph.nodes if "halo_moe" in str(n.target))

    x64 = torch.randn(64, 32, dtype=torch.bfloat16)
    idx64 = torch.stack([torch.randperm(4)[:2] for _ in range(64)], dim=0)
    wts64 = torch.softmax(torch.randn(64, 2, dtype=torch.float32), dim=-1)
    assert _count_custom_nodes(layer0, x64, idx64, wts64, grad=False) == 0

    x8 = torch.randn(8, 32, dtype=torch.bfloat16)
    idx8 = torch.stack([torch.randperm(4)[:2] for _ in range(8)], dim=0)
    wts8 = torch.softmax(torch.randn(8, 2, dtype=torch.float32), dim=-1)
    assert _count_custom_nodes(layer0, x8, idx8, wts8, grad=True) == 0

    layer_fp32 = _make_tiny_experts(is_loop, dtype=torch.float32)
    assert _count_custom_nodes(layer_fp32, x8.float(), idx8, wts8, grad=False) == 0

    layer0._is_expert_parallel = True
    assert _count_custom_nodes(layer0, x8, idx8, wts8, grad=False) == 0
    layer0._is_expert_parallel = False

    layer0._fsdp_state = object()
    assert _count_custom_nodes(layer0, x8, idx8, wts8, grad=False) == 0
    delattr(layer0, "_fsdp_state")

    handle = layer0.register_forward_hook(lambda _m, _inp, out: out)
    try:
        assert _count_custom_nodes(layer0, x8, idx8, wts8, grad=False) == 0
    finally:
        handle.remove()

    act_handle = layer0.act_fn.register_forward_hook(lambda _m, _inp, out: out)
    try:
        assert _count_custom_nodes(layer0, x8, idx8, wts8, grad=False) == 0
    finally:
        act_handle.remove()


@pytest.mark.parametrize("is_loop", [False, True])
def test_compiled_blackwell_auto_dispatch_zero_breaks_zero_steady_recompiles(
    monkeypatch: pytest.MonkeyPatch, is_loop: bool
):
    """Unset HALO_FUSED_MOE_SWIGLU_COMPILED on mocked Blackwell (12, 0) auto-emits halo_moe custom_op
    under torch.compile(fullgraph=True, dynamic=True) with 0 graph breaks and 0 steady recompiles,
    while mocked Hopper (9, 0) and explicit =0 on Blackwell emit 0 halo_moe nodes."""
    torch.manual_seed(67)
    layer0 = _make_tiny_experts(is_loop, dtype=torch.bfloat16)
    layer1 = _make_tiny_experts(is_loop, dtype=torch.bfloat16)

    class _TwoLayerMoE(torch.nn.Module):
        def __init__(self, e0: torch.nn.Module, e1: torch.nn.Module):
            super().__init__()
            self.e0 = e0
            self.e1 = e1

        def forward(self, x: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
            h = self.e0(x, idx, wts)
            return self.e1(h, idx, wts)

    two_layer = _TwoLayerMoE(layer0, layer1).eval()

    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU", raising=False)
    monkeypatch.delenv("HALO_FUSED_MOE_SWIGLU_COMPILED", raising=False)
    monkeypatch.setattr(moe_mod, "_is_cuda_tensor", lambda _t: True)
    monkeypatch.setattr(
        moe_mod,
        "_decode_forward",
        lambda x, idx, wts, gup, dn, g_cap, u_cap: eager_inkling2_moe_swiglu(
            x, idx, wts, gup, dn, gate_softcap=g_cap, up_softcap=u_cap
        ),
    )

    # 1. Mocked Blackwell (12, 0) with unset env -> auto-dispatches custom_op with 0 graph breaks & 0 steady recompiles.
    seen_devices: list[object] = []

    def _mock_blackwell_major(device=None) -> int:
        seen_devices.append(device)
        return 12

    monkeypatch.setattr(moe_mod, "_cuda_device_major", _mock_blackwell_major)
    torch._dynamo.reset()
    captured_graphs: list[torch.fx.GraphModule] = []

    def _capture(gm: torch.fx.GraphModule, _example_inputs):
        captured_graphs.append(gm)
        return gm.forward

    compiled_two_layer = torch.compile(two_layer, fullgraph=True, dynamic=True, backend=_capture)
    seen_compile_counts: list[int] = []
    with torch.inference_mode():
        for m_tokens in (1, 5, 8, 16, 30, 1, 5, 8, 16):
            x = torch.randn(m_tokens, 32, dtype=torch.bfloat16)
            idx = torch.stack([torch.randperm(4)[:2] for _ in range(m_tokens)], dim=0)
            wts = torch.softmax(torch.randn(m_tokens, 2, dtype=torch.float32), dim=-1)
            out = compiled_two_layer(x, idx, wts)
            ref0 = eager_inkling2_moe_swiglu(x, idx, wts, layer0.gate_up_proj, layer0.down_proj)
            ref1 = eager_inkling2_moe_swiglu(ref0, idx, wts, layer1.gate_up_proj, layer1.down_proj)
            torch.testing.assert_close(out, ref1, rtol=0.0, atol=0.0)
            seen_compile_counts.append(len(captured_graphs))

    assert seen_devices and all(isinstance(d, torch.device) for d in seen_devices)
    assert len(captured_graphs) <= 2, f"Expected <= 2 compiled frames (M=1 + dynamic M>=2), got {len(captured_graphs)}"
    assert seen_compile_counts[-4:] == [seen_compile_counts[-5]] * 4, (
        f"Steady-state recompile detected: {seen_compile_counts}"
    )
    for gm in captured_graphs:
        custom_nodes = [n for n in gm.graph.nodes if "halo_moe.inkling2_moe_swiglu_decode" in str(n.target)]
        assert len(custom_nodes) == 2, f"Expected 2 halo_moe custom_op nodes on Blackwell, got {custom_nodes}"

    # 2. Mocked Hopper (9, 0) with unset env -> 0 halo_moe nodes and 0 graph breaks.
    monkeypatch.setattr(moe_mod, "_cuda_device_major", lambda _device=None: 9)
    torch._dynamo.reset()
    hopper_graphs: list[torch.fx.GraphModule] = []
    compiled_hopper = torch.compile(
        layer0,
        fullgraph=True,
        dynamic=True,
        backend=lambda gm, _ex: (hopper_graphs.append(gm), gm.forward)[1],
    )
    with torch.inference_mode():
        for m_tokens in (1, 8):
            x = torch.randn(m_tokens, 32, dtype=torch.bfloat16)
            idx = torch.stack([torch.randperm(4)[:2] for _ in range(m_tokens)], dim=0)
            wts = torch.softmax(torch.randn(m_tokens, 2, dtype=torch.float32), dim=-1)
            _ = compiled_hopper(x, idx, wts)
    assert hopper_graphs and not [n for gm in hopper_graphs for n in gm.graph.nodes if "halo_moe" in str(n.target)]

    # 3. Mocked Blackwell (12, 0) with explicit HALO_FUSED_MOE_SWIGLU_COMPILED=0 -> 0 halo_moe nodes.
    monkeypatch.setattr(moe_mod, "_cuda_device_major", lambda _device=None: 12)
    monkeypatch.setenv("HALO_FUSED_MOE_SWIGLU_COMPILED", "0")
    torch._dynamo.reset()
    opt_out_graphs: list[torch.fx.GraphModule] = []
    compiled_opt_out = torch.compile(
        layer0,
        fullgraph=True,
        dynamic=True,
        backend=lambda gm, _ex: (opt_out_graphs.append(gm), gm.forward)[1],
    )
    with torch.inference_mode():
        x = torch.randn(8, 32, dtype=torch.bfloat16)
        idx = torch.stack([torch.randperm(4)[:2] for _ in range(8)], dim=0)
        wts = torch.softmax(torch.randn(8, 2, dtype=torch.float32), dim=-1)
        _ = compiled_opt_out(x, idx, wts)
    assert opt_out_graphs and not [n for gm in opt_out_graphs for n in gm.graph.nodes if "halo_moe" in str(n.target)]


def test_sm90_ptxas_zero_spill_recompute_kernels() -> None:
    """Offline SM90 ptxas-blackwell check: 0 B stack/spill on _swiglu_recompute_k and _weighted_unpermute_bwd_2d_k."""
    target = GPUTarget("cuda", 90, 32)
    ptxas_bin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    assert ptxas_bin.is_file(), f"ptxas-blackwell not found at {ptxas_bin}"

    specs = [
        (
            "_swiglu_recompute_k",
            {
                "gu_ptr": "*bf16",
                "io_ptr": "*bf16",
                "d_gu_ptr": "*bf16",
                "act_out_ptr": "*bf16",
                "S": "i32",
                "gate_sc": "fp32",
                "up_sc": "fp32",
            },
            {"INTER": 1152, "BI": 128, "EVEN_I": True, "IS_BWD": True, "RECOMP_ACT": True},
            4,
        ),
        (
            "_swiglu_recompute_k",
            {
                "gu_ptr": "*bf16",
                "io_ptr": "*bf16",
                "d_gu_ptr": "*bf16",
                "act_out_ptr": "*bf16",
                "S": "i32",
                "gate_sc": "fp32",
                "up_sc": "fp32",
            },
            {"INTER": 1152, "BI": 128, "EVEN_I": True, "IS_BWD": False, "RECOMP_ACT": False},
            4,
        ),
        (
            "_weighted_unpermute_bwd_2d_k",
            {
                "g_out_ptr": "*bf16",
                "down_ptr": "*bf16",
                "w_ptr": "*fp32",
                "inv_ptr": "*i64",
                "d_down_ptr": "*bf16",
                "dw_part_ptr": "*fp32",
                "d_w_ptr": "*fp32",
                "M": "i32",
            },
            {
                "H": 2048,
                "K_TOP": 8,
                "BH": 256,
                "N_TILES_H": 8,
                "NT_PAD": 8,
                "EVEN_H": True,
                "REDUCE_ONLY": False,
            },
            4,
        ),
        (
            "_weighted_unpermute_bwd_2d_k",
            {
                "g_out_ptr": "*bf16",
                "down_ptr": "*bf16",
                "w_ptr": "*fp32",
                "inv_ptr": "*i64",
                "d_down_ptr": "*bf16",
                "dw_part_ptr": "*fp32",
                "d_w_ptr": "*fp32",
                "M": "i32",
            },
            {
                "H": 2048,
                "K_TOP": 8,
                "BH": 256,
                "N_TILES_H": 8,
                "NT_PAD": 8,
                "EVEN_H": True,
                "REDUCE_ONLY": True,
            },
            2,
        ),
    ]
    for name, sig, consts, nw in specs:
        compiled = triton.compile(
            ASTSource(fn=getattr(moe_mod, name), signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": nw, "num_stages": 3},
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
                f"{name} ({consts}) spilled:\n{proc.stderr}"
            )


# ---------------------------------------------------------------------------
# Triton interpreter probe
# ---------------------------------------------------------------------------
_INTERP_PROBE = r"""
import os
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts
from halo.kernels import inkling2_moe_fused_swiglu as moe
from halo.models.families.inkling2 import apply_inkling2_patches

torch.manual_seed(7)
H, I, E, K = 64, 32, 6, 2
gate_cap, up_cap = 4.0, 25.0

# 1. M=1 vs M=5[0] bit-exact parity across BF16, FP16, and FP32 in v2 zero-sort decode GEMV.
for dec_dtype in (torch.bfloat16, torch.float16, torch.float32):
    x5 = torch.randn(5, H, dtype=dec_dtype)
    idx5 = torch.stack([torch.randperm(E)[:K] for _ in range(5)], dim=0)
    wts5 = torch.softmax(torch.randn(5, K, dtype=torch.float32), dim=-1).to(dec_dtype)
    gup = torch.randn(E, 2 * I, H, dtype=dec_dtype) * 0.1
    dn = torch.randn(E, H, I, dtype=dec_dtype) * 0.1
    out5 = moe._decode_forward(x5, idx5, wts5, gup, dn, gate_cap, up_cap)
    out1 = moe._decode_forward(x5[:1], idx5[:1], wts5[:1], gup, dn, gate_cap, up_cap)
    assert torch.equal(out1[0], out5[0]), f"M=1 vs M=5[0] mismatch for {dec_dtype}"

# 2. Decode v2 forward parity across M in (1, 5, 8, 16, 30):
#    - M <= 16: zero-sort coalesced decode GEMV (no tl.dot -> BF16, FP16, and FP32 all work in interpreter)
#    - M = 30: GPU-sorted fixed-grid grouped decode (Triton 3.9 interpreter tl.dot stores bf16 as uint16,
#      so exercise FP16 + FP32 here and full BF16 + FP32 F+B parity in _MoESwiGLUFn below).
for M in (1, 5, 8, 16, 30):
    dtypes = (torch.bfloat16, torch.float16, torch.float32) if M <= 16 else (torch.float16, torch.float32)
    for dec_dtype in dtypes:
        tol = 3e-2 if dec_dtype == torch.bfloat16 else (2e-2 if dec_dtype == torch.float16 else 1e-4)
        x = torch.randn(M, H, dtype=dec_dtype)
        idx = torch.stack([torch.randperm(E)[:K] for _ in range(M)], dim=0)
        wts = torch.softmax(torch.randn(M, K, dtype=torch.float32), dim=-1).to(dec_dtype)
        gup = torch.randn(E, 2 * I, H, dtype=dec_dtype) * 0.1
        dn = torch.randn(E, H, I, dtype=dec_dtype) * 0.1

        out_ref = moe.eager_inkling2_moe_swiglu(x, idx, wts, gup, dn, gate_softcap=gate_cap, up_softcap=up_cap)
        out_dec = moe._decode_forward(x, idx, wts, gup, dn, gate_cap, up_cap)
        torch.testing.assert_close(out_dec.float(), out_ref.float(), rtol=tol, atol=tol)

# 3. Compiled custom_op (HALO_FUSED_MOE_SWIGLU_COMPILED=1) via Inkling2LoopExperts under
#    torch.compile(fullgraph=True, dynamic=True) executing real Triton decode kernels:
#    - FP16 exercises full M in (1, 5, 8, 16, 30, 1, 5, 8, 16) (both zero-sort GEMV & grouped decode)
#    - BF16 exercises M in (1, 5, 8, 16, 1, 5, 8, 16) + bit-exact M=1 vs M=5[0] (max_abs == 0.0)
apply_inkling2_patches()
os.environ["HALO_FUSED_MOE_SWIGLU_COMPILED"] = "1"
orig_is_cuda = moe._is_cuda_tensor
moe._is_cuda_tensor = lambda _t: True
try:
    cfg = Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=H,
        moe_intermediate_size=I,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=16,
        rel_extent=16,
        d_rel=4,
        n_routed_experts=E,
        num_experts_per_tok=K,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=2,
        loop_gate_rank=8,
        n_layers_per_attn_res_block=2,
    )
    for dt, seq in (
        (torch.float16, (1, 5, 8, 16, 30, 1, 5, 8, 16)),
        (torch.bfloat16, (1, 5, 8, 16, 1, 5, 8, 16)),
    ):
        tol = 3e-2 if dt == torch.bfloat16 else 2e-2
        experts = Inkling2LoopExperts(cfg).eval().to(dtype=dt)
        with torch.no_grad():
            experts.gate_up_proj.normal_(std=0.1)
            experts.down_proj.normal_(std=0.1)

        torch._dynamo.reset()
        gms = []

        def _cap(gm, _ex):
            gms.append(gm)
            return gm.forward

        compiled = torch.compile(experts, fullgraph=True, dynamic=True, backend=_cap)
        counts = []
        with torch.no_grad():
            for m_tok in seq:
                x = torch.randn(m_tok, H, dtype=dt)
                idx = torch.stack([torch.randperm(E)[:K] for _ in range(m_tok)], dim=0)
                wts = torch.softmax(torch.randn(m_tok, K, dtype=torch.float32), dim=-1)
                y_c = compiled(x, idx, wts)
                y_r = moe.eager_inkling2_moe_swiglu(x, idx, wts, experts.gate_up_proj, experts.down_proj)
                torch.testing.assert_close(y_c.float(), y_r.float(), rtol=tol, atol=tol)
                counts.append(len(gms))
            # Bit-exact M=1 vs M=5[0] through compiled custom_op
            x5 = torch.randn(5, H, dtype=dt)
            idx5 = torch.stack([torch.randperm(E)[:K] for _ in range(5)], dim=0)
            wts5 = torch.softmax(torch.randn(5, K, dtype=torch.float32), dim=-1)
            y1 = compiled(x5[:1], idx5[:1], wts5[:1])
            y5 = compiled(x5, idx5, wts5)
            assert float((y1[0] - y5[0]).abs().max().item()) == 0.0
            assert torch.equal(y1[0], y5[0])

        assert len(gms) <= 2, f"Expected <= 2 compiled frames for {dt}, got {len(gms)}"
        assert counts[-4:] == [counts[-5]] * 4, f"Steady-state recompile for {dt}: {counts}"
        for gm in gms:
            nodes = [n for n in gm.graph.nodes if "halo_moe.inkling2_moe_swiglu_decode" in str(n.target)]
            assert len(nodes) == 1, f"Expected 1 halo_moe custom_op node for {dt}, got {nodes}"
finally:
    moe._is_cuda_tensor = orig_is_cuda
    os.environ.pop("HALO_FUSED_MOE_SWIGLU_COMPILED", None)

# 4. Full F+B autograd path (_MoESwiGLUFn) across M in (1, 5, 8, 16, 30, 64), BF16 & FP32
#    for BOTH default (RECOMPUTE_ACT=0) and opt-in VRAM saver (RECOMPUTE_ACT=1).
for recompute_flag in ("0", "1"):
    os.environ["HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT"] = recompute_flag
    for M in (1, 5, 8, 16, 30, 64):
        for dtype in (torch.float32, torch.bfloat16):
            tol = 3e-2 if dtype == torch.bfloat16 else 1e-4
            x = torch.randn(M, H, dtype=dtype)
            idx = torch.stack([torch.randperm(E)[:K] for _ in range(M)], dim=0)
            wts = torch.softmax(torch.randn(M, K, dtype=torch.float32), dim=-1).to(dtype)
            gup = torch.randn(E, 2 * I, H, dtype=dtype) * 0.1
            dn = torch.randn(E, H, I, dtype=dtype) * 0.1
            gout = torch.randn(M, H, dtype=dtype)

            x_r, w_r, gu_r, dn_r = (t.clone().requires_grad_(True) for t in (x, wts, gup, dn))
            y_r = moe.eager_inkling2_moe_swiglu(x_r, idx, w_r, gu_r, dn_r, gate_softcap=gate_cap, up_softcap=up_cap)
            gr_r = torch.autograd.grad(y_r, (x_r, w_r, gu_r, dn_r), gout)

            x_t, w_t, gu_t, dn_t = (t.clone().requires_grad_(True) for t in (x, wts, gup, dn))
            y_t = moe._MoESwiGLUFn.apply(x_t, idx, w_t, gu_t, dn_t, gate_cap, up_cap)
            # Verify RECOMPUTE_ACT=1 drops `act` from ctx.saved_tensors (5 saved tensors vs 6)!
            saved_n = len(y_t.grad_fn.saved_tensors)
            assert saved_n == (5 if recompute_flag == "1" else 6), f"Expected saved_tensors={5 if recompute_flag == '1' else 6}, got {saved_n}"
            gr_t = torch.autograd.grad(y_t, (x_t, w_t, gu_t, dn_t), gout)

            torch.testing.assert_close(y_t.float(), y_r.float(), rtol=tol, atol=tol)
            for gt, gr in zip(gr_t, gr_r, strict=True):
                torch.testing.assert_close(gt.float(), gr.float(), rtol=tol, atol=tol)

# 5. Partial needs_input_grad with RECOMPUTE_ACT=1 (only down_proj requires_grad -> elif need_dn branch,
#    and only hidden_states requires_grad -> RECOMP_ACT=False branch, plus multi-tile H=300 for 2D reduce).
os.environ["HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT"] = "1"
H_big, I_big = 300, 48
x_b = torch.randn(6, H_big, dtype=torch.float32)
idx_b = torch.stack([torch.randperm(E)[:K] for _ in range(6)], dim=0)
wts_b = torch.softmax(torch.randn(6, K, dtype=torch.float32), dim=-1)
gup_b = torch.randn(E, 2 * I_big, H_big, dtype=torch.float32) * 0.1
dn_b = torch.randn(E, H_big, I_big, dtype=torch.float32) * 0.1
gout_b = torch.randn(6, H_big, dtype=torch.float32)

# 5a. Only down_proj requires_grad
dn_r = dn_b.clone().requires_grad_(True)
(gd_r,) = torch.autograd.grad(moe.eager_inkling2_moe_swiglu(x_b, idx_b, wts_b, gup_b, dn_r, gate_softcap=gate_cap, up_softcap=up_cap), (dn_r,), gout_b)
dn_t = dn_b.clone().requires_grad_(True)
(gd_t,) = torch.autograd.grad(moe._MoESwiGLUFn.apply(x_b, idx_b, wts_b, gup_b, dn_t, gate_cap, up_cap), (dn_t,), gout_b)
torch.testing.assert_close(gd_t, gd_r, rtol=1e-4, atol=1e-4)

# 5b. Only hidden_states + weights require_grad (multi-tile H=300 exercises 2D dw_part reduction!)
x_r2, w_r2 = x_b.clone().requires_grad_(True), wts_b.clone().requires_grad_(True)
gx_r2, gw_r2 = torch.autograd.grad(moe.eager_inkling2_moe_swiglu(x_r2, idx_b, w_r2, gup_b, dn_b, gate_softcap=gate_cap, up_softcap=up_cap), (x_r2, w_r2), gout_b)
x_t2, w_t2 = x_b.clone().requires_grad_(True), wts_b.clone().requires_grad_(True)
gx_t2, gw_t2 = torch.autograd.grad(moe._MoESwiGLUFn.apply(x_t2, idx_b, w_t2, gup_b, dn_b, gate_cap, up_cap), (x_t2, w_t2), gout_b)
torch.testing.assert_close(gx_t2, gx_r2, rtol=1e-4, atol=1e-4)
torch.testing.assert_close(gw_t2, gw_r2, rtol=1e-4, atol=1e-4)
os.environ.pop("HALO_FUSED_MOE_SWIGLU_RECOMPUTE_ACT", None)

print("INKLING2_MOE_SWIGLU_INTERP_OK")
"""


def test_triton_kernel_parity_under_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "INKLING2_MOE_SWIGLU_INTERP_OK" in proc.stdout, (
        f"Triton interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
