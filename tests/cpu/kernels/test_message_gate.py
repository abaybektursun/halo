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

"""CPU unit tests for Kernel #11 (``halo.kernels.message_gate``): eager fallback, opt-out flags,
and ``TRITON_INTERPRET=1`` FP32 + BF16 forward/backward parity for decode Split-K and training paths."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

import halo.models.families.inkling2 as inkling2_mod
from halo.kernels.message_gate import (
    fused_dual_rmsnorm_cat,
    fused_message_gate,
    fused_message_gate_enabled,
    fused_tanh_gate_mix,
)
from halo.models.families.inkling2 import apply_inkling2_patches


def _ref_message_gate(
    hidden: torch.Tensor,
    message: torch.Tensor,
    w_down: torch.Tensor,
    w_fg: torch.Tensor,
    w_mg: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    hf, mf = hidden.float(), message.float()
    nh = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    nm = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    cat = torch.cat([nh, nm], dim=-1)
    down = F.linear(cat.to(w_down.dtype), w_down).float()
    fg = torch.tanh(F.linear(down.to(w_fg.dtype), w_fg).float())
    mg = torch.tanh(F.linear(down.to(w_mg.dtype), w_mg).float())
    return (1.0 - fg) * hf + mg * mf


@pytest.mark.parametrize("shape", [(1, 64), (2, 4, 64), (3, 12, 96)])
@pytest.mark.parametrize(
    ("wd_dtype", "up_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
)
def test_fused_message_gate_cpu_fallback_fb_parity(
    shape: tuple[int, ...], wd_dtype: torch.dtype, up_dtype: torch.dtype
) -> None:
    torch.manual_seed(101)
    H = shape[-1]
    R = 16
    eps = 1e-6
    in_dtype = up_dtype
    h = torch.randn(shape, dtype=in_dtype, requires_grad=True)
    m = torch.randn(shape, dtype=in_dtype, requires_grad=True)
    wd = (torch.randn(R, 2 * H, dtype=wd_dtype) * 0.05).detach().requires_grad_(True)
    wfg = (torch.randn(H, R, dtype=up_dtype) * 0.05).detach().requires_grad_(True)
    wmg = (torch.randn(H, R, dtype=up_dtype) * 0.05).detach().requires_grad_(True)

    out = fused_message_gate(h, m, wd, wfg, wmg, eps=eps)
    assert out.dtype == torch.float32
    assert out.shape == shape
    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, (h, m, wd, wfg, wmg), grad_out)

    h_r = h.detach().clone().requires_grad_(True)
    m_r = m.detach().clone().requires_grad_(True)
    wd_r = wd.detach().clone().requires_grad_(True)
    wfg_r = wfg.detach().clone().requires_grad_(True)
    wmg_r = wmg.detach().clone().requires_grad_(True)
    out_r = _ref_message_gate(h_r, m_r, wd_r, wfg_r, wmg_r, eps=eps)
    grads_r = torch.autograd.grad(out_r, (h_r, m_r, wd_r, wfg_r, wmg_r), grad_out)

    torch.testing.assert_close(out, out_r, rtol=0.0, atol=0.0)
    for g, gr in zip(grads, grads_r, strict=True):
        torch.testing.assert_close(g, gr, rtol=0.0, atol=0.0)


def test_fused_message_gate_empty_and_validation() -> None:
    h = torch.empty((0, 32), dtype=torch.float32, requires_grad=True)
    m = torch.empty((0, 32), dtype=torch.float32, requires_grad=True)
    wd = torch.randn((8, 64), dtype=torch.float32, requires_grad=True)
    wfg = torch.randn((32, 8), dtype=torch.float32, requires_grad=True)
    wmg = torch.randn((32, 8), dtype=torch.float32, requires_grad=True)

    out = fused_message_gate(h, m, wd, wfg, wmg)
    assert out.shape == (0, 32)
    assert out.dtype == torch.float32
    out.sum().backward()
    assert h.grad is not None and wd.grad is not None

    with pytest.raises(ValueError, match="hidden shape"):
        fused_message_gate(torch.randn(2, 32), torch.randn(3, 32), wd, wfg, wmg)
    with pytest.raises(ValueError, match="w_down shape"):
        fused_message_gate(torch.randn(2, 32), torch.randn(2, 32), torch.randn(8, 32), wfg, wmg)
    with pytest.raises(ValueError, match="w_fg"):
        fused_message_gate(torch.randn(2, 32), torch.randn(2, 32), wd, torch.randn(16, 8), wmg)


def test_legacy_building_blocks_remain_compatible() -> None:
    torch.manual_seed(7)
    h = torch.randn(2, 5, 32)
    m = torch.randn(2, 5, 32)
    cat = fused_dual_rmsnorm_cat(h, m, eps=1e-6, out_dtype=torch.float32)
    assert cat.shape == (2, 5, 64)
    fg = torch.randn(2, 5, 32)
    mg = torch.randn(2, 5, 32)
    y_sep = fused_tanh_gate_mix(h, m, fg_raw=fg, mg_raw=mg)
    y_pack = fused_tanh_gate_mix(h, m, gates_2h=torch.cat([fg, mg], dim=-1))
    torch.testing.assert_close(y_sep, y_pack, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("env_override", "expected"),
    [
        ({}, True),
        ({"HALO_FUSED_MESSAGE_GATE": "0"}, False),
        ({"HALO_FUSED_ALL_PROMOTED": "0"}, False),
        ({"HALO_FUSED_ALL_PROMOTED": "0", "HALO_FUSED_MESSAGE_GATE": "1"}, True),
    ],
)
def test_message_gate_env_flag_opt_out(env_override: dict[str, str], expected: bool) -> None:
    env = os.environ.copy()
    env.pop("HALO_FUSED_MESSAGE_GATE", None)
    env.pop("HALO_FUSED_ALL_PROMOTED", None)
    env.update(env_override)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from halo.kernels.message_gate import fused_message_gate_enabled; print(int(fused_message_gate_enabled()))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert proc.stdout.strip() == str(int(expected))
    assert fused_message_gate_enabled() in (True, False)


def test_inkling2_message_gate_module_parity() -> None:
    apply_inkling2_patches()
    cfg = Inkling2LoopTextConfig(hidden_size=64, loop_gate_rank=16, rms_norm_eps=1e-6)
    torch.manual_seed(3)
    gate = Inkling2LoopMessageGate(cfg)
    h = torch.randn(2, 5, 64, requires_grad=True)
    m = torch.randn(2, 5, 64, requires_grad=True)
    out = gate(h, m)
    ref = _ref_message_gate(
        h.detach(),
        m.detach(),
        gate.down_proj.weight.detach(),
        gate.forget_gate_proj.weight.detach(),
        gate.message_gate_proj.weight.detach(),
        eps=1e-6,
    )
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("wd_dtype", "up_dtype"),
    [
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
def test_message_gate_m1_vs_m5_row0_cpu_exact_parity(wd_dtype: torch.dtype, up_dtype: torch.dtype) -> None:
    """CPU eager fallback is bit-exact row-invariant between M=1 decode and row 0 of M=5 verify."""
    torch.manual_seed(77)
    H, R = 64, 16
    h5 = torch.randn(1, 5, H, dtype=torch.bfloat16)
    m5 = torch.randn(1, 5, H, dtype=torch.bfloat16)
    wd = torch.randn(R, 2 * H, dtype=wd_dtype) * 0.08
    wfg = torch.randn(H, R, dtype=up_dtype) * 0.08
    wmg = torch.randn(H, R, dtype=up_dtype) * 0.08
    with torch.no_grad():
        y1 = fused_message_gate(h5[:, :1, :], m5[:, :1, :], wd, wfg, wmg, eps=1e-6)
        y5 = fused_message_gate(h5, m5, wd, wfg, wmg, eps=1e-6)
    max_abs = float((y1 - y5[:, :1, :]).abs().max().item())
    assert max_abs == 0.0, f"CPU M=1 vs M=5[0] max_abs={max_abs} for ({wd_dtype}, {up_dtype})"


class _FakeCudaTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data.detach(), require_grad=data.requires_grad)

    @property
    def is_cuda(self) -> bool:
        return True


def test_inkling2_message_gate_compiled_threshold_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """In _message_gate_forward, compiled inference with M <= 16 falls through to native PyTorch
    for TorchInductor fusion, while compiled M >= 17, eager decode, and grad-enabled training route
    to fused_message_gate (K11-v3)."""
    apply_inkling2_patches()
    assert inkling2_mod._K11_COMPILED_MAX_NATIVE_ROWS == 16
    cfg = Inkling2LoopTextConfig(hidden_size=64, loop_gate_rank=16, rms_norm_eps=1e-6)
    torch.manual_seed(19)
    gate = Inkling2LoopMessageGate(cfg).eval()

    calls: list[int] = []

    def spy_fused(h, m, wd, wfg, wmg, *, eps=1e-6):
        calls.append(int(h.numel() // h.shape[-1]))
        return _ref_message_gate(h.as_subclass(torch.Tensor), m.as_subclass(torch.Tensor), wd, wfg, wmg, eps=eps)

    monkeypatch.setattr(inkling2_mod, "fused_message_gate_enabled", lambda: True)
    monkeypatch.setattr(inkling2_mod, "fused_message_gate", spy_fused)

    # Compiled inference: M <= 16 stays on native PyTorch path; M = 17 and M = 64 route to fused_message_gate.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        for m_rows in (1, 5, 8, 16):
            h = torch.randn(1, m_rows, 64)
            m = torch.randn(1, m_rows, 64)
            out = gate(_FakeCudaTensor(h), _FakeCudaTensor(m))
            ref = _ref_message_gate(
                h, m, gate.down_proj.weight, gate.forget_gate_proj.weight, gate.message_gate_proj.weight, eps=1e-6
            )
            torch.testing.assert_close(out.as_subclass(torch.Tensor), ref, rtol=1e-5, atol=1e-5)
        assert calls == []

        for m_rows in (17, 64):
            h = torch.randn(1, m_rows, 64)
            m = torch.randn(1, m_rows, 64)
            out = gate(_FakeCudaTensor(h), _FakeCudaTensor(m))
            ref = _ref_message_gate(
                h, m, gate.down_proj.weight, gate.forget_gate_proj.weight, gate.message_gate_proj.weight, eps=1e-6
            )
            torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        assert calls == [17, 64]

    # Eager decode: M = 1, 5, 16 route to fused_message_gate (Split-K).
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    with torch.no_grad():
        for m_rows in (1, 5, 16):
            h = torch.randn(1, m_rows, 64)
            m = torch.randn(1, m_rows, 64)
            _ = gate(_FakeCudaTensor(h), _FakeCudaTensor(m))
    assert calls == [17, 64, 1, 5, 16]

    # Eager training (grad_enabled): all M (including M <= 16) stay on K11-v3 zero-intermediate F+B.
    calls.clear()
    with torch.enable_grad():
        for m_rows in (1, 8, 16, 17, 64):
            h = torch.randn(1, m_rows, 64, requires_grad=True)
            m = torch.randn(1, m_rows, 64, requires_grad=True)
            _ = gate(_FakeCudaTensor(h), _FakeCudaTensor(m))
    assert calls == [1, 8, 16, 17, 64]


_TRITON_INTERPRET_SCRIPT = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
import torch.nn.functional as F
import halo.kernels.message_gate as mg_mod
from halo.kernels.message_gate import _FusedMessageGateV2, _k11_custom_infer

def ref(h, m, wd, wfg, wmg, eps=1e-6):
    hf, mf = h.float(), m.float()
    nh = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    nm = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    cat = torch.cat([nh, nm], dim=-1)
    down = F.linear(cat.to(wd.dtype), wd).float()
    fg = torch.tanh(F.linear(down.to(wfg.dtype), wfg).float())
    mg = torch.tanh(F.linear(down.to(wmg.dtype), wmg).float())
    return (1.0 - fg) * hf + mg * mf

H, R = 64, 16
eps = 1e-6
WEIGHT_COMBOS = (
    (torch.float32, torch.float32),
    (torch.float32, torch.bfloat16),  # Inkling-2-Mini Halo loader (FP32 down_proj + BF16 up_proj)
    (torch.bfloat16, torch.bfloat16),  # Stock BF16
    (torch.bfloat16, torch.float32),
)

# 1. Decode Split-K path (M=1, M=8, M=20): verify Split-K kernel actually executes for ALL 4 weight combos!
splitk_calls = {"down": 0}
orig_splitk_down = mg_mod._k11_decode_splitk_down

class _CountingKernel:
    def __init__(self, wrapped):
        self._wrapped = wrapped
    def __getitem__(self, grid):
        splitk_calls["down"] += 1
        return self._wrapped[grid]

mg_mod._k11_decode_splitk_down = _CountingKernel(orig_splitk_down)

for wd_dt, up_dt in WEIGHT_COMBOS:
    for M in (1, 8, 20):
        torch.manual_seed(10 + M)
        in_dt = torch.bfloat16 if (wd_dt == torch.bfloat16 or up_dt == torch.bfloat16) else torch.float32
        h = torch.randn(M, H, dtype=in_dt)
        m = torch.randn(M, H, dtype=in_dt)
        wd = torch.randn(R, 2 * H, dtype=wd_dt) * 0.08
        wfg = torch.randn(H, R, dtype=up_dt) * 0.08
        wmg = torch.randn(H, R, dtype=up_dt) * 0.08

        before = splitk_calls["down"]
        with torch.no_grad():
            out_op = _k11_custom_infer(h, m, wd, wfg, wmg, eps)
        assert splitk_calls["down"] == before + 1, f"Split-K decode NOT used for M={M}, wd={wd_dt}, up={up_dt}"

        # Split-K accumulates weights in exact FP32 registers (preserving exact FP32 precision for KILL K02)
        ref_fp32_acc = ref(h, m, wd.float(), wfg.float(), wmg.float(), eps)
        torch.testing.assert_close(out_op, ref_fp32_acc, rtol=1e-4, atol=1e-5)

        ref_native = ref(h, m, wd, wfg, wmg, eps)
        if wd_dt == torch.float32 and up_dt == torch.float32:
            torch.testing.assert_close(out_op, ref_native, rtol=1e-4, atol=1e-5)
        else:
            torch.testing.assert_close(out_op, ref_native, rtol=2e-2, atol=2e-2)

mg_mod._k11_decode_splitk_down = orig_splitk_down

# 1b. Bit-exact row-invariant Split-K parity (CAV-K11V3-SPLITK-BLOCKM-PARITY):
# M=1 decode vs row 0 of M=5 (Theseus verify) and M=16 must have max_abs == 0.0 across (FP32, BF16) and (BF16, BF16).
for wd_dt, up_dt in (
    (torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.float32),
    (torch.bfloat16, torch.float32),
):
    torch.manual_seed(515)
    in_dt = torch.bfloat16 if (wd_dt == torch.bfloat16 or up_dt == torch.bfloat16) else torch.float32
    h16 = torch.randn(16, H, dtype=in_dt)
    m16 = torch.randn(16, H, dtype=in_dt)
    wd = torch.randn(R, 2 * H, dtype=wd_dt) * 0.08
    wfg = torch.randn(H, R, dtype=up_dt) * 0.08
    wmg = torch.randn(H, R, dtype=up_dt) * 0.08
    with torch.no_grad():
        y1 = _k11_custom_infer(h16[:1], m16[:1], wd, wfg, wmg, eps)
        y5 = _k11_custom_infer(h16[:5], m16[:5], wd, wfg, wmg, eps)
        y16 = _k11_custom_infer(h16, m16, wd, wfg, wmg, eps)
    diff_1_5 = float((y1 - y5[:1]).abs().max().item())
    diff_1_16 = float((y1 - y16[:1]).abs().max().item())
    assert diff_1_5 == 0.0, f"Split-K M=1 vs M=5[0] max_abs={diff_1_5} for wd={wd_dt}, up={up_dt}"
    assert diff_1_16 == 0.0, f"Split-K M=1 vs M=16[0] max_abs={diff_1_16} for wd={wd_dt}, up={up_dt}"

# 2. Full F+B parity for ALL 4 weight combos across BOTH decode-sized (M=8) and training-sized (M=40) batches
for wd_dt, up_dt in WEIGHT_COMBOS:
    for M, act_dt in ((8, torch.float32), (40, torch.float32), (40, torch.bfloat16)):
        torch.manual_seed(99 + M)
        h = torch.randn(M, H, dtype=act_dt, requires_grad=True)
        m = torch.randn(M, H, dtype=act_dt, requires_grad=True)
        wd = (torch.randn(R, 2 * H, dtype=wd_dt) * 0.08).detach().requires_grad_(True)
        wfg = (torch.randn(H, R, dtype=up_dt) * 0.08).detach().requires_grad_(True)
        wmg = (torch.randn(H, R, dtype=up_dt) * 0.08).detach().requires_grad_(True)

        out = _FusedMessageGateV2.apply(h, m, wd, wfg, wmg, eps)
        gout = torch.randn_like(out)
        grads = torch.autograd.grad(out, (h, m, wd, wfg, wmg), gout)

        h_r = h.detach().clone().requires_grad_(True)
        m_r = m.detach().clone().requires_grad_(True)
        wd_r = wd.detach().clone().requires_grad_(True)
        wfg_r = wfg.detach().clone().requires_grad_(True)
        wmg_r = wmg.detach().clone().requires_grad_(True)
        out_r = ref(h_r, m_r, wd_r, wfg_r, wmg_r, eps)
        grads_r = torch.autograd.grad(out_r, (h_r, m_r, wd_r, wfg_r, wmg_r), gout)

        if wd_dt == torch.float32:
            torch.testing.assert_close(out, out_r, rtol=1e-4, atol=1e-5)
        else:
            rel_f = ((out - out_r).norm() / (out_r.norm() + 1e-12)).item()
            assert rel_f < 5e-3, f"fwd rel_l2={rel_f:.3e} for wd={wd_dt}, up={up_dt}, M={M}"
        all_fp32 = wd_dt == torch.float32 and up_dt == torch.float32 and act_dt == torch.float32
        for name, g, gr in zip(("dh", "dm", "dwd", "dwfg", "dwmg"), grads, grads_r, strict=True):
            assert g.dtype == gr.dtype, f"{name} dtype mismatch: {g.dtype} != {gr.dtype}"
            if all_fp32 or (wd_dt == torch.float32 and up_dt == torch.float32 and g.dtype == torch.float32):
                torch.testing.assert_close(g, gr, rtol=1e-4, atol=1e-4)
            else:
                # Note: TRITON_INTERPRET=1 casts fp32->bf16 via RTZ (1 ULP) vs PyTorch RNE; CUDA uses hardware RNE.
                rel_g = ((g.float() - gr.float()).norm() / (gr.float().norm() + 1e-12)).item()
                assert rel_g < 1.5e-2, f"{name} rel_l2={rel_g:.3e} for wd={wd_dt}, up={up_dt}, M={M}, act={act_dt}"

# 3. Partial requires_grad subsets on Inkling-2-Mini prod layout (BF16 acts, FP32 down_proj, BF16 up_proj)
for mask in (
    (True, False, False, False, False),
    (False, True, False, False, False),
    (False, False, True, False, False),
    (False, False, False, True, False),
    (True, False, True, False, True),
):
    torch.manual_seed(321)
    M = 40
    tensors = [
        torch.randn(M, H, dtype=torch.bfloat16, requires_grad=mask[0]),
        torch.randn(M, H, dtype=torch.bfloat16, requires_grad=mask[1]),
        (torch.randn(R, 2 * H, dtype=torch.float32) * 0.08).detach().requires_grad_(mask[2]),
        (torch.randn(H, R, dtype=torch.bfloat16) * 0.08).detach().requires_grad_(mask[3]),
        (torch.randn(H, R, dtype=torch.bfloat16) * 0.08).detach().requires_grad_(mask[4]),
    ]
    refs = [t.detach().clone().requires_grad_(req) for t, req in zip(tensors, mask, strict=True)]
    out = _FusedMessageGateV2.apply(*tensors, eps)
    out_r = ref(*refs, eps)
    torch.testing.assert_close(out, out_r, rtol=1e-4, atol=1e-5)
    gout = torch.randn_like(out)
    req_t = [t for t, req in zip(tensors, mask, strict=True) if req]
    req_r = [t for t, req in zip(refs, mask, strict=True) if req]
    grads = torch.autograd.grad(out, req_t, gout)
    grads_r = torch.autograd.grad(out_r, req_r, gout)
    for g, gr in zip(grads, grads_r, strict=True):
        assert g.dtype == gr.dtype
        rel_g = ((g.float() - gr.float()).norm() / (gr.float().norm() + 1e-12)).item()
        assert rel_g < 1.5e-2, f"partial grad rel_l2={rel_g:.3e} for mask={mask}"

# 4. Verify torch.compile(fullgraph=True) dispatch on fused_message_gate:
#    - M <= 16 (M=1, 5, 8, 16): native PyTorch path (0 custom_op nodes, 0 graph breaks, exact parity)
#    - M = 17 (Split-K) and M = 64 (Hybrid prefill): _k11_custom_infer custom_op path (1 custom_op node, 0 graph breaks)
orig_can_use = mg_mod._can_use_k11_triton
mg_mod._can_use_k11_triton = lambda *args: True

executed_custom_op_counts = []

def _capture_backend(gm, example_inputs):
    n_custom = sum(1 for node in gm.graph.nodes if "fused_message_gate_infer" in str(node.target))
    fn = gm.forward
    def _run(*args):
        executed_custom_op_counts.append(n_custom)
        return fn(*args)
    return _run

compiled_gate = torch.compile(
    lambda a, b, c, d, e: mg_mod.fused_message_gate(a, b, c, d, e, eps=eps),
    fullgraph=True,
    backend=_capture_backend,
)

with torch.no_grad():
    # M <= 16: native Inductor-fusible path (no opaque custom_op launch)
    for wd_dt, up_dt in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16)):
        h16 = torch.randn(1, 16, H, dtype=up_dt)
        m16 = torch.randn(1, 16, H, dtype=up_dt)
        wd1 = torch.randn(R, 2 * H, dtype=wd_dt) * 0.08
        wfg1 = torch.randn(H, R, dtype=up_dt) * 0.08
        wmg1 = torch.randn(H, R, dtype=up_dt) * 0.08
        outs_by_m = {}
        for seq_len in (1, 5, 8, 16):
            executed_custom_op_counts.clear()
            y_c = compiled_gate(h16[:, :seq_len, :], m16[:, :seq_len, :], wd1, wfg1, wmg1)
            assert executed_custom_op_counts == [0], (
                f"Expected native PyTorch path (0 custom_op) for compiled M={seq_len}, got {executed_custom_op_counts}"
            )
            y_r = ref(h16[:, :seq_len, :], m16[:, :seq_len, :], wd1, wfg1, wmg1, eps)
            torch.testing.assert_close(y_c, y_r, rtol=0.0, atol=0.0)
            outs_by_m[seq_len] = y_c
        assert float((outs_by_m[1] - outs_by_m[5][:, :1, :]).abs().max().item()) == 0.0
        assert float((outs_by_m[1] - outs_by_m[16][:, :1, :]).abs().max().item()) == 0.0

    # M = 17 (Split-K) and M = 64 (Hybrid prefill): _k11_custom_infer custom_op path across all 4 weight combos
    for wd_dt, up_dt in WEIGHT_COMBOS:
        for seq_len in (17, 64):
            executed_custom_op_counts.clear()
            h1 = torch.randn(1, seq_len, H, dtype=up_dt)
            m1 = torch.randn(1, seq_len, H, dtype=up_dt)
            wd1 = torch.randn(R, 2 * H, dtype=wd_dt) * 0.08
            wfg1 = torch.randn(H, R, dtype=up_dt) * 0.08
            wmg1 = torch.randn(H, R, dtype=up_dt) * 0.08
            y_c = compiled_gate(h1, m1, wd1, wfg1, wmg1)
            assert executed_custom_op_counts == [1], (
                f"Expected 1 _k11_custom_infer node for compiled M={seq_len}, got {executed_custom_op_counts}"
            )
            if seq_len <= 32:
                y_r = ref(h1, m1, wd1.float(), wfg1.float(), wmg1.float(), eps)
                torch.testing.assert_close(y_c, y_r, rtol=1e-4, atol=1e-5)
            elif wd_dt == torch.float32:
                y_r = ref(h1, m1, wd1, wfg1, wmg1, eps)
                torch.testing.assert_close(y_c, y_r, rtol=1e-4, atol=1e-5)
            else:
                y_r = ref(h1, m1, wd1, wfg1, wmg1, eps)
                rel_c = ((y_c - y_r).norm() / (y_r.norm() + 1e-12)).item()
                assert rel_c < 5e-3, f"compiled prefill rel_l2={rel_c:.3e} for wd={wd_dt}, up={up_dt}"

mg_mod._can_use_k11_triton = orig_can_use

print("K11_TRITON_INTERPRET_OK")
"""


def test_k11_triton_kernels_interpret_fp32_and_bf16_fb_parity() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _TRITON_INTERPRET_SCRIPT],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"TRITON_INTERPRET=1 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "K11_TRITON_INTERPRET_OK" in proc.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
