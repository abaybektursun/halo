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
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_fused_message_gate_cpu_fallback_fb_parity(shape: tuple[int, ...], weight_dtype: torch.dtype) -> None:
    torch.manual_seed(101)
    H = shape[-1]
    R = 16
    eps = 1e-6
    in_dtype = weight_dtype
    h = torch.randn(shape, dtype=in_dtype, requires_grad=True)
    m = torch.randn(shape, dtype=in_dtype, requires_grad=True)
    wd = (torch.randn(R, 2 * H, dtype=weight_dtype) * 0.05).detach().requires_grad_(True)
    wfg = (torch.randn(H, R, dtype=weight_dtype) * 0.05).detach().requires_grad_(True)
    wmg = (torch.randn(H, R, dtype=weight_dtype) * 0.05).detach().requires_grad_(True)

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


_TRITON_INTERPRET_SCRIPT = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
import torch.nn.functional as F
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

# 1. Decode Split-K path (M=1, M=8, M=20; FP32 weights; F+B parity + custom_op infer)
for M in (1, 8, 20):
    torch.manual_seed(10 + M)
    h = torch.randn(M, H, dtype=torch.float32, requires_grad=True)
    m = torch.randn(M, H, dtype=torch.float32, requires_grad=True)
    wd = (torch.randn(R, 2 * H, dtype=torch.float32) * 0.08).detach().requires_grad_(True)
    wfg = (torch.randn(H, R, dtype=torch.float32) * 0.08).detach().requires_grad_(True)
    wmg = (torch.randn(H, R, dtype=torch.float32) * 0.08).detach().requires_grad_(True)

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

    torch.testing.assert_close(out, out_r, rtol=1e-4, atol=1e-5)
    for g, gr in zip(grads, grads_r, strict=True):
        torch.testing.assert_close(g, gr, rtol=1e-4, atol=1e-4)

    with torch.no_grad():
        out_op = _k11_custom_infer(h.detach(), m.detach(), wd.detach(), wfg.detach(), wmg.detach(), eps)
        torch.testing.assert_close(out_op, out_r.detach(), rtol=1e-4, atol=1e-5)

# 2. Training path (M=40 > 32): FP32 & BF16 activations with exact FP32 weights (KILL K02 policy), full F+B parity
# (Note: Triton's CPU interpreter stores bfloat16 as uint16 inside tl.dot, so BF16 weight tl.dot is verified on CUDA.)
for act_dt, atol_f, atol_g in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 1e-5, 5e-2)):
    torch.manual_seed(99)
    M = 40
    h = torch.randn(M, H, dtype=act_dt, requires_grad=True)
    m = torch.randn(M, H, dtype=act_dt, requires_grad=True)
    wd = (torch.randn(R, 2 * H, dtype=torch.float32) * 0.08).detach().requires_grad_(True)
    wfg = (torch.randn(H, R, dtype=torch.float32) * 0.08).detach().requires_grad_(True)
    wmg = (torch.randn(H, R, dtype=torch.float32) * 0.08).detach().requires_grad_(True)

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

    torch.testing.assert_close(out, out_r, rtol=1e-4, atol=atol_f)
    for g, gr in zip(grads, grads_r, strict=True):
        if g.dtype == torch.bfloat16:
            torch.testing.assert_close(g.float(), gr.float(), rtol=2e-2, atol=atol_g)
        else:
            torch.testing.assert_close(g, gr, rtol=1e-4, atol=1e-4)

# 3. Verify torch.compile(fullgraph=True) traces custom_op cleanly
compiled_fn = torch.compile(
    lambda a, b, c, d, e: _k11_custom_infer(a, b, c, d, e, eps),
    fullgraph=True,
    backend="eager",
)
with torch.no_grad():
    h1 = torch.randn(1, 4, H, dtype=torch.float32)
    m1 = torch.randn(1, 4, H, dtype=torch.float32)
    wd1 = torch.randn(R, 2 * H, dtype=torch.float32) * 0.08
    wfg1 = torch.randn(H, R, dtype=torch.float32) * 0.08
    wmg1 = torch.randn(H, R, dtype=torch.float32) * 0.08
    y_c = compiled_fn(h1, m1, wd1, wfg1, wmg1)
    y_r = ref(h1, m1, wd1, wfg1, wmg1, eps)
    torch.testing.assert_close(y_c, y_r, rtol=1e-4, atol=1e-5)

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
