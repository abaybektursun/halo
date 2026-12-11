#!/usr/bin/env python
"""CPU parity, autograd, opt-in env toggle, dispatch, and Triton-interpreter tests for
``halo.kernels.muse_spark_residual_gate`` and its wiring in ``halo.models.families.muse_spark``."""

import os
import subprocess
import sys

import pytest
import torch
from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig
from transformers.models.muse_spark.modeling_muse_spark import MuseSparkResidualGate

import halo.models.families.muse_spark as muse_spark_mod
from halo.kernels.muse_spark_residual_gate import (
    _can_use_triton_residual_gate,
    eager_muse_spark_residual_gate,
    fused_muse_spark_residual_gate,
    fused_muse_spark_residual_gate_enabled,
)
from halo.models.families.muse_spark import _residual_gate_forward


@pytest.mark.parametrize("shape", [(4, 64), (2, 7, 130), (1, 3, 256)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temperature", [0.3, 1.0])
def test_cpu_fallback_parity_values_and_grads(shape, dtype, temperature):
    torch.manual_seed(len(shape) * 31 + int(temperature * 10))
    res = torch.randn(*shape, dtype=dtype)
    hid = torch.randn(*shape, dtype=dtype)
    gate = torch.randn(shape[-1], dtype=dtype)
    grad_out = torch.randn(*shape, dtype=dtype)

    r_ref, h_ref, g_ref = (t.clone().requires_grad_(True) for t in (res, hid, gate))
    out_ref = eager_muse_spark_residual_gate(r_ref, h_ref, g_ref, temperature=temperature, eps=1e-3)
    gr_ref, gh_ref, gg_ref = torch.autograd.grad(out_ref, (r_ref, h_ref, g_ref), grad_out)

    r_dut, h_dut, g_dut = (t.clone().requires_grad_(True) for t in (res, hid, gate))
    out_dut = fused_muse_spark_residual_gate(r_dut, h_dut, g_dut, temperature=temperature, eps=1e-3)
    gr_dut, gh_dut, gg_dut = torch.autograd.grad(out_dut, (r_dut, h_dut, g_dut), grad_out)

    assert torch.equal(out_dut, out_ref)
    assert torch.equal(gr_dut, gr_ref)
    assert torch.equal(gh_dut, gh_ref)
    assert torch.equal(gg_dut, gg_ref)


def test_env_flag_defaults_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE", raising=False)
    assert fused_muse_spark_residual_gate_enabled() is True
    monkeypatch.setenv("HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE", "0")
    assert fused_muse_spark_residual_gate_enabled() is False
    monkeypatch.delenv("HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    assert fused_muse_spark_residual_gate_enabled() is False
    monkeypatch.setenv("HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE", "1")
    assert fused_muse_spark_residual_gate_enabled() is True


def test_empty_tensor_and_deterministic_guard(monkeypatch):
    res = torch.empty((0, 64), dtype=torch.bfloat16, requires_grad=True)
    hid = torch.empty((0, 64), dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(64, dtype=torch.bfloat16, requires_grad=True)
    out = fused_muse_spark_residual_gate(res, hid, gate, temperature=0.3, eps=1e-3)
    assert out.shape == (0, 64) and out.dtype == torch.bfloat16
    assert not _can_use_triton_residual_gate(res, hid, gate, 0.3, 1e-3)


class _FakeCudaTensor:
    is_cuda = True

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor


def test_muse_spark_residual_gate_forward_dispatch_and_opt_in(monkeypatch):
    torch.manual_seed(7)
    cfg = MuseSparkTextConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=1)
    mod = MuseSparkResidualGate(cfg)
    res_cpu = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    hid_cpu = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    res_cuda = _FakeCudaTensor(res_cpu)

    calls = []

    def spy_fused(r, h, g, temperature=0.3, eps=1e-3):
        calls.append((temperature, eps))
        return eager_muse_spark_residual_gate(r.tensor, h, g, temperature=temperature, eps=eps)

    monkeypatch.setattr(muse_spark_mod, "fused_muse_spark_residual_gate", spy_fused)

    # Explicit opt-out stays on eager path.
    monkeypatch.setenv("HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE", "0")
    out_off = _residual_gate_forward(mod, res_cpu, hid_cpu)
    torch.testing.assert_close(
        out_off, eager_muse_spark_residual_gate(res_cpu, hid_cpu, mod.gate, mod.temperature, mod.eps)
    )
    assert calls == []

    # Default on routes CUDA tensors to fused_muse_spark_residual_gate.
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_MUSE_SPARK_RESIDUAL_GATE", raising=False)
    out_on = _residual_gate_forward(mod, res_cuda, hid_cpu)
    torch.testing.assert_close(
        out_on, eager_muse_spark_residual_gate(res_cpu, hid_cpu, mod.gate, mod.temperature, mod.eps)
    )
    assert calls == [(mod.temperature, mod.eps)]


_INTERP_PROBE = """
import torch
from halo.kernels import muse_spark_residual_gate as rg

torch.manual_seed(123)
for shape in [(4, 64), (5, 70), (2, 19, 128), (2, 3, 133), (4, 512), (3, 1024), (2, 4096)]:
    for dtype in (torch.float32, torch.bfloat16):
        res = torch.randn(*shape, dtype=dtype)
        hid = torch.randn(*shape, dtype=dtype)
        # Include large positive/negative gate values to trigger the eps clamp branch in both fwd and bwd.
        gate = torch.randn(shape[-1], dtype=dtype) * 4.0
        gate[0] = 20.0
        gate[-1] = -20.0
        go = torch.randn(*shape, dtype=dtype)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4

        for need_g in (True, False):
            r_ref = res.clone().requires_grad_(True)
            h_ref = hid.clone().requires_grad_(True)
            g_ref = gate.clone().requires_grad_(need_g)
            out_ref = rg.eager_muse_spark_residual_gate(r_ref, h_ref, g_ref, temperature=0.3, eps=1e-3)
            ref_inputs = (r_ref, h_ref, g_ref) if need_g else (r_ref, h_ref)
            ref_grads = torch.autograd.grad(out_ref, ref_inputs, go)

            r_tri = res.clone().requires_grad_(True)
            h_tri = hid.clone().requires_grad_(True)
            g_tri = gate.clone().requires_grad_(need_g)
            out_tri = rg._MuseSparkResidualGateFn.apply(r_tri, h_tri, g_tri, 0.3, 1e-3)
            tri_inputs = (r_tri, h_tri, g_tri) if need_g else (r_tri, h_tri)
            tri_grads = torch.autograd.grad(out_tri, tri_inputs, go)

            torch.testing.assert_close(out_tri.float(), out_ref.float(), rtol=tol, atol=tol)
            for gt, gr in zip(tri_grads, ref_grads, strict=True):
                torch.testing.assert_close(gt.float(), gr.float(), rtol=tol, atol=tol)

# Broadcast + scalar gate parity under interpreter.
res_b = torch.randn(2, 1, 40, dtype=torch.float32, requires_grad=True)
hid_b = torch.randn(1, 3, 40, dtype=torch.float32, requires_grad=True)
gate_b = torch.tensor(0.5, dtype=torch.float32, requires_grad=True)
go_b = torch.randn(2, 3, 40, dtype=torch.float32)

out_ref_b = rg.eager_muse_spark_residual_gate(res_b, hid_b, gate_b, temperature=0.3, eps=1e-3)
g_ref_b = torch.autograd.grad(out_ref_b, (res_b, hid_b, gate_b), go_b)

res_t = res_b.detach().clone().requires_grad_(True)
hid_t = hid_b.detach().clone().requires_grad_(True)
gate_t = gate_b.detach().clone().requires_grad_(True)
out_tri_b = rg._MuseSparkResidualGateFn.apply(res_t, hid_t, gate_t, 0.3, 1e-3)
g_tri_b = torch.autograd.grad(out_tri_b, (res_t, hid_t, gate_t), go_b)
torch.testing.assert_close(out_tri_b, out_ref_b, rtol=1e-4, atol=1e-4)
for gt, gr in zip(g_tri_b, g_ref_b, strict=True):
    torch.testing.assert_close(gt, gr, rtol=1e-4, atol=1e-4)

print("MUSE_SPARK_INTERP_OK")
"""


def test_triton_kernel_matches_reference_under_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "MUSE_SPARK_INTERP_OK" in proc.stdout, (
        f"Triton interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
