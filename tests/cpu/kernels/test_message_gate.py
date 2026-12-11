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

# 4. Verify torch.compile(fullgraph=True) traces custom_op cleanly for ALL 4 combos (both Split-K decode & Hybrid prefill)
compiled_fn = torch.compile(
    lambda a, b, c, d, e: _k11_custom_infer(a, b, c, d, e, eps),
    fullgraph=True,
    backend="eager",
)
with torch.no_grad():
    for wd_dt, up_dt in WEIGHT_COMBOS:
        for seq_len in (4, 40):
            h1 = torch.randn(1, seq_len, H, dtype=up_dt)
            m1 = torch.randn(1, seq_len, H, dtype=up_dt)
            wd1 = torch.randn(R, 2 * H, dtype=wd_dt) * 0.08
            wfg1 = torch.randn(H, R, dtype=up_dt) * 0.08
            wmg1 = torch.randn(H, R, dtype=up_dt) * 0.08
            y_c = compiled_fn(h1, m1, wd1, wfg1, wmg1)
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
