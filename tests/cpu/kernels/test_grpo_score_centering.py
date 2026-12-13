#!/usr/bin/env python
"""CPU parity, opt-in env toggle, dispatch, and Triton-interpreter forward/backward tests for
``halo.kernels.grpo_score_centering`` and its wiring in ``halo.trainers.grpo.objective.score_centering``."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

import halo.trainers.grpo.objective.score_centering as sc_mod
from halo.kernels.grpo_score_centering import (
    _can_use_triton_grpo_score_centering,
    eager_grpo_score_centering_tis,
    fused_grpo_score_centering_enabled,
    fused_grpo_score_centering_tis,
)
from halo.trainers.grpo.objective.score_centering import centered_logps


def _sample_inputs(shape: tuple[int, ...], head_k: int, *, seed: int = 7, requires_grad: bool = False):
    g = torch.Generator().manual_seed(seed)
    lp_y = -torch.rand(shape, generator=g) * 3.0 - 0.1
    q_y = lp_y + torch.randn(shape, generator=g) * 0.4
    lp_head = torch.log_softmax(torch.randn(*shape, head_k, generator=g), dim=-1) - 0.2
    q_head = torch.log_softmax(torch.randn(*shape, head_k, generator=g), dim=-1) - 0.2
    head_mask = torch.rand(*shape, head_k, generator=g) > 0.15
    active = torch.rand(shape, generator=g) > 0.2
    if requires_grad:
        lp_y = lp_y.requires_grad_(True)
        lp_head = lp_head.requires_grad_(True)
    return lp_y, lp_head, q_y, q_head, head_mask, active


def test_cpu_fallback_matches_centered_logps():
    lp_y, lp_head, q_y, q_head, head_mask, active = _sample_inputs((3, 7), 12, requires_grad=True)
    ref_x, ref_m = centered_logps(
        lp_y, lp_head, q_y, q_head, head_mask, active, weights="tis", tis_clip=2.0, mis_low=0.5, mis_high=2.0
    )
    got_x, corr, mp, mq, rho, w = fused_grpo_score_centering_tis(
        lp_y, lp_head, q_y, q_head, head_mask, active, tis_clip=2.0
    )
    assert torch.allclose(got_x, ref_x, atol=1e-6, rtol=1e-6)
    assert torch.allclose(corr, ref_m.correction, atol=1e-6, rtol=1e-6)
    assert torch.allclose(mp, ref_m.head_mass, atol=1e-6, rtol=1e-6)
    assert torch.allclose(mq, ref_m.sampler_head_mass, atol=1e-6, rtol=1e-6)
    assert torch.allclose(rho, ref_m.tail_ratio, atol=1e-6, rtol=1e-6)
    assert torch.allclose(w, ref_m.weight, atol=1e-6, rtol=1e-6)


def test_env_flag_defaults_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_GRPO_SCORE_CENTERING", raising=False)
    assert fused_grpo_score_centering_enabled() is True
    monkeypatch.setenv("HALO_FUSED_GRPO_SCORE_CENTERING", "0")
    assert fused_grpo_score_centering_enabled() is False
    monkeypatch.delenv("HALO_FUSED_GRPO_SCORE_CENTERING", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    assert fused_grpo_score_centering_enabled() is False
    monkeypatch.setenv("HALO_FUSED_GRPO_SCORE_CENTERING", "1")
    assert fused_grpo_score_centering_enabled() is True


def test_invalid_tis_clip_raises_and_cpu_guard_false():
    lp_y, lp_head, q_y, q_head, head_mask, active = _sample_inputs((4,), 8)
    assert not _can_use_triton_grpo_score_centering(
        lp_y, lp_head, q_y, q_head, head_mask, active, tis_clip=2.0, eps=1e-6
    )
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive and finite"):
            fused_grpo_score_centering_tis(lp_y, lp_head, q_y, q_head, head_mask, active, tis_clip=bad)


class _FakeCudaProxy:
    is_cuda = True

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor


def test_centered_logps_dispatch_and_opt_in(monkeypatch):
    lp_y, lp_head, q_y, q_head, head_mask, active = _sample_inputs((2, 5), 8)
    ref_x, ref_m = centered_logps(
        lp_y, lp_head, q_y, q_head, head_mask, active, weights="tis", tis_clip=2.0, mis_low=0.5, mis_high=2.0
    )

    calls = []

    def spy_fused(y, h, qy, qh, hm, act, *, tis_clip, eps=1e-6):
        calls.append((tis_clip, eps))
        return eager_grpo_score_centering_tis(y.tensor, h, qy, qh, hm, act, tis_clip=tis_clip, eps=eps)

    monkeypatch.setattr(sc_mod, "fused_grpo_score_centering_tis", spy_fused)

    # Explicit opt-out keeps eager path.
    monkeypatch.setenv("HALO_FUSED_GRPO_SCORE_CENTERING", "0")
    x_off, _ = centered_logps(
        lp_y, lp_head, q_y, q_head, head_mask, active, weights="tis", tis_clip=2.0, mis_low=0.5, mis_high=2.0
    )
    assert torch.allclose(x_off, ref_x) and calls == []

    # Default on dispatches CUDA TIS calls through fused_grpo_score_centering_tis.
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_GRPO_SCORE_CENTERING", raising=False)
    x_on, m_on = centered_logps(
        _FakeCudaProxy(lp_y),
        lp_head,
        q_y,
        q_head,
        head_mask,
        active,
        weights="tis",
        tis_clip=2.0,
        mis_low=0.5,
        mis_high=2.0,
    )
    assert torch.allclose(x_on, ref_x)
    assert torch.allclose(m_on.correction, ref_m.correction)
    assert torch.allclose(m_on.tail_ratio, ref_m.tail_ratio)
    assert calls == [(2.0, 1e-6)]


_INTERP_PROBE = """
import torch
from halo.kernels import grpo_score_centering as sc

torch.manual_seed(2026)

# 1. Fast pow2 path, masked tail rows, non-pow2 K, non-contiguous strided inputs, and forward+backward grads.
cases = [
    ((32,), 16, 2.0, 1e-6, False),     # exact multiple of BLOCK_M, pow2 K (unmasked fast kernel)
    ((19,), 16, 2.5, 1e-6, False),     # masked fast kernel
    ((3, 7), 13, 1.5, 1e-5, False),    # non-pow2 K + 2D leading dims (generic kernel)
    ((5, 6), 8, 3.0, 1e-6, True),      # non-contiguous strided inputs (generic kernel)
]

for shape, K, clip, eps, make_strided in cases:
    lp_y_r = (-torch.rand(*shape) * 3.0 - 0.1).requires_grad_(True)
    lp_h_r = (torch.log_softmax(torch.randn(*shape, K), dim=-1) - 0.15).requires_grad_(True)
    q_y = lp_y_r.detach() + torch.randn(*shape) * 0.6
    q_h = torch.log_softmax(torch.randn(*shape, K), dim=-1) - 0.15
    hm = torch.rand(*shape, K) > 0.2
    act = torch.rand(*shape) > 0.25

    lp_y_t = lp_y_r.detach().clone().requires_grad_(True)
    lp_h_t = lp_h_r.detach().clone().requires_grad_(True)

    if make_strided:
        # Exercise non-contiguous inputs in the generic kernel.
        lp_y_t_in = lp_y_t.transpose(0, 1)
        lp_h_t_in = lp_h_t.transpose(0, 1)
        lp_y_r_in = lp_y_r.transpose(0, 1)
        lp_h_r_in = lp_h_r.transpose(0, 1)
        q_y_in = q_y.transpose(0, 1)
        q_h_in = q_h.transpose(0, 1)
        hm_in = hm.transpose(0, 1)
        act_in = act.transpose(0, 1)
    else:
        lp_y_t_in, lp_h_t_in = lp_y_t, lp_h_t
        lp_y_r_in, lp_h_r_in = lp_y_r, lp_h_r
        q_y_in, q_h_in, hm_in, act_in = q_y, q_h, hm, act

    r_out = sc.eager_grpo_score_centering_tis(lp_y_r_in, lp_h_r_in, q_y_in, q_h_in, hm_in, act_in, tis_clip=clip, eps=eps)
    t_out = sc._run_triton_grpo_score_centering_tis(lp_y_t_in, lp_h_t_in, q_y_in, q_h_in, hm_in, act_in, tis_clip=clip, eps=eps)
    for name, r, t in zip(("cen", "corr", "mp", "mq", "rho", "w"), r_out, t_out, strict=True):
        assert torch.allclose(t, r, atol=1e-5, rtol=1e-5), f"{name} mismatch for {shape},K={K}: max={(t - r).abs().max()}"

    g_out = torch.randn_like(r_out[0])
    (r_out[0] * g_out).sum().backward()
    (t_out[0] * g_out).sum().backward()
    assert torch.allclose(lp_y_t.grad, lp_y_r.grad, atol=1e-5, rtol=1e-5), f"gy mismatch for {shape}"
    assert torch.allclose(lp_h_t.grad, lp_h_r.grad, atol=1e-5, rtol=1e-5), f"gh mismatch for {shape}"

# 2. Extreme values: -inf q_y (unusable), -inf lp_head slots, huge log-ratio clipping, all-inactive rows.
lp_y_r = torch.tensor([-0.5, -2.0, -0.1, -1.5, -0.2], requires_grad=True)
lp_h_r = torch.tensor([
    [-1.0, float("-inf"), -2.0, -3.0],
    [-0.2, -2.5, -3.0, -4.0],
    [-0.01, -5.0, -6.0, -7.0],
    [-1.0, -1.0, -1.0, -1.0],
    [-0.5, -1.5, -2.5, -3.5],
], requires_grad=True)
q_y = torch.tensor([-0.4, float("-inf"), -100.0, -1.5, -0.3])
q_h = torch.tensor([
    [-1.0, -2.0, float("-inf"), -3.0],
    [-0.3, -2.0, -3.0, -4.0],
    [-0.02, -5.0, -6.0, -7.0],
    [-1.0, -1.0, -1.0, -1.0],
    [-0.5, -1.5, -2.5, -3.5],
])
hm = torch.tensor([
    [True, True, True, False],
    [True, True, True, True],
    [True, True, True, True],
    [False, False, False, False],
    [True, True, True, True],
])
act = torch.tensor([True, True, True, True, False])

lp_y_t = lp_y_r.detach().clone().requires_grad_(True)
lp_h_t = lp_h_r.detach().clone().requires_grad_(True)
r_out = sc.eager_grpo_score_centering_tis(lp_y_r, lp_h_r, q_y, q_h, hm, act, tis_clip=2.0, eps=1e-6)
t_out = sc._run_triton_grpo_score_centering_tis(lp_y_t, lp_h_t, q_y, q_h, hm, act, tis_clip=2.0, eps=1e-6)
for name, r, t in zip(("cen", "corr", "mp", "mq", "rho", "w"), r_out, t_out, strict=True):
    assert torch.allclose(t, r, atol=1e-5, rtol=1e-5), f"extreme {name} mismatch: {t} vs {r}"

g = torch.tensor([1.0, -0.5, 0.7, 0.3, 2.0])
(r_out[0] * g).sum().backward()
(t_out[0] * g).sum().backward()
assert torch.allclose(lp_y_t.grad, lp_y_r.grad, atol=1e-5, rtol=1e-5)
assert torch.allclose(lp_h_t.grad, lp_h_r.grad, atol=1e-5, rtol=1e-5)

# 3. Empty input path.
empty_y = torch.empty((0,), dtype=torch.float32)
empty_h = torch.empty((0, 8), dtype=torch.float32)
empty_m = torch.empty((0, 8), dtype=torch.bool)
empty_a = torch.empty((0,), dtype=torch.bool)
t_empty = sc._run_triton_grpo_score_centering_tis(empty_y, empty_h, empty_y, empty_h, empty_m, empty_a, tis_clip=2.0)
assert all(x.shape == (0,) for x in t_empty)

print("GRPO_TIS_INTERP_OK")
"""


def test_triton_kernel_matches_reference_under_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "GRPO_TIS_INTERP_OK" in proc.stdout, (
        f"Triton interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
