#!/usr/bin/env python
"""CPU parity, opt-in env toggle, dispatch, and Triton-interpreter bit-exactness tests for
``halo.kernels.lowp.block_fp8_triton`` and its wiring in ``halo.kernels.lowp.block_fp8``."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

import halo.kernels.lowp.block_fp8 as block_fp8_mod
from halo.kernels.lowp.block_fp8 import BLOCK, quantize_block_fp8
from halo.kernels.lowp.block_fp8_triton import can_use_triton_block_fp8, fused_block_fp8_quant_enabled


def test_env_flag_defaults_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_BLOCK_FP8_QUANT", raising=False)
    assert fused_block_fp8_quant_enabled() is True
    monkeypatch.setenv("HALO_FUSED_BLOCK_FP8_QUANT", "0")
    assert fused_block_fp8_quant_enabled() is False
    monkeypatch.delenv("HALO_FUSED_BLOCK_FP8_QUANT", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    assert fused_block_fp8_quant_enabled() is False
    monkeypatch.setenv("HALO_FUSED_BLOCK_FP8_QUANT", "1")
    assert fused_block_fp8_quant_enabled() is True


def test_cpu_guard_returns_false():
    w = torch.randn(32, 48, dtype=torch.float32)
    assert not can_use_triton_block_fp8(w, BLOCK)


def test_quantize_block_fp8_dispatch_and_opt_in(monkeypatch):
    torch.manual_seed(5)
    w = torch.randn(40, 52, dtype=torch.float32)
    ref_q, ref_s = quantize_block_fp8(w)

    calls = []

    def spy_triton(weight, block_size=BLOCK):
        calls.append((tuple(weight.shape), block_size))
        return ref_q, ref_s

    monkeypatch.setattr(block_fp8_mod, "quantize_block_fp8_triton", spy_triton)
    monkeypatch.setattr(block_fp8_mod, "can_use_triton_block_fp8", lambda weight, blk=BLOCK: True)

    # Explicit opt-out keeps eager path.
    monkeypatch.setenv("HALO_FUSED_BLOCK_FP8_QUANT", "0")
    q_off, s_off = quantize_block_fp8(w)
    assert torch.equal(q_off.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(s_off, ref_s)
    assert calls == []

    # Default on routes qualifying weights to quantize_block_fp8_triton.
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_BLOCK_FP8_QUANT", raising=False)
    q_on, s_on = quantize_block_fp8(w)
    assert torch.equal(q_on.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(s_on, ref_s)
    assert calls == [((40, 52), BLOCK)]


_INTERP_PROBE = """
import torch
from halo.kernels.lowp.block_fp8 import BLOCK, quantize_block_fp8
from halo.kernels.lowp.block_fp8_triton import quantize_block_fp8_triton

torch.manual_seed(314)

# 1. Bit-exact parity across 2D, 3D expert banks, non-multiple-of-128 shapes, fp32/fp16, and strided views.
shapes_and_dtypes = [
    ((128, 128), torch.float32),
    ((137, 259), torch.float32),
    ((19, 33), torch.float16),
    ((3, 130, 140), torch.float32),
]

for shape, dtype in shapes_and_dtypes:
    w = torch.randn(*shape, dtype=dtype) * 5.0
    ref_q, ref_s = quantize_block_fp8(w)
    tri_q, tri_s = quantize_block_fp8_triton(w, BLOCK)
    assert tri_q.dtype == torch.float8_e4m3fn, f"Wrong dtype {tri_q.dtype}"
    assert tri_s.dtype == torch.float32
    assert torch.equal(tri_s, ref_s), f"Scale mismatch for {shape} {dtype}: max={(tri_s - ref_s).abs().max()}"
    assert torch.equal(tri_q.view(torch.uint8), ref_q.view(torch.uint8)), f"Bit mismatch for {shape} {dtype}"

# Non-contiguous transposed weight (strided).
w_t = (torch.randn(140, 135, dtype=torch.float32) * 2.0).t()
assert not w_t.is_contiguous()
ref_q, ref_s = quantize_block_fp8(w_t)
tri_q, tri_s = quantize_block_fp8_triton(w_t, BLOCK)
assert torch.equal(tri_s, ref_s)
assert torch.equal(tri_q.view(torch.uint8), ref_q.view(torch.uint8))

# 2. Extreme values: all-zero block, exact 448.0 boundary, subnormals, negative zero, huge magnitude.
w_ext = torch.zeros(256, 256, dtype=torch.float32)
# Block (0, 0): all zeros -> scale floor 1e-12
# Block (0, 1): exact 448.0 + subnormals + -0.0
w_ext[0, 128] = 448.0
w_ext[0, 129] = -448.0
w_ext[0, 130] = -0.0
w_ext[0, 131] = 2.0 ** -9
w_ext[0, 132] = 2.0 ** -6
# Block (1, 0): just above 448.0 -> scale doubles to 2.0
w_ext[128, 0] = 448.001
w_ext[128, 1] = -0.5
# Block (1, 1): large magnitude
w_ext[128, 128] = 1.0e12
w_ext[128, 129] = -3.5e11

ref_q, ref_s = quantize_block_fp8(w_ext)
tri_q, tri_s = quantize_block_fp8_triton(w_ext, BLOCK)
assert torch.equal(tri_s, ref_s), f"Extreme scale mismatch: {tri_s} vs {ref_s}"
assert torch.equal(tri_q.view(torch.uint8), ref_q.view(torch.uint8)), "Extreme bit mismatch"

# 3. NaN inside a block matches eager bit-for-bit (_pow2_ceil(NaN) == 1.0, NaN element encodes as e4m3fn NaN).
w_nan = torch.randn(32, 32, dtype=torch.float32)
w_nan[5, 7] = float("nan")
ref_q, ref_s = quantize_block_fp8(w_nan)
tri_q, tri_s = quantize_block_fp8_triton(w_nan, BLOCK)
assert torch.equal(tri_s, ref_s)
assert torch.equal(tri_q.view(torch.uint8), ref_q.view(torch.uint8))

# 4. Empty tensor path.
w_e = torch.empty((0, 128), dtype=torch.float32)
tri_q, tri_s = quantize_block_fp8_triton(w_e, BLOCK)
assert tri_q.shape == (0, 128) and tri_q.dtype == torch.float8_e4m3fn
assert tri_s.shape == (0, 1) and tri_s.dtype == torch.float32

print("BLOCK_FP8_INTERP_OK")
"""


def test_triton_kernel_matches_reference_under_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "BLOCK_FP8_INTERP_OK" in proc.stdout, (
        f"Triton interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
