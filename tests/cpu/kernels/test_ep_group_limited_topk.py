#!/usr/bin/env python
"""CPU parity, opt-in env toggle, dispatch, and Triton-interpreter forward/backward tests for
``halo.kernels.ep_group_limited_topk`` and its wiring in ``EPGroupLimitedMoELayerBase``."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

import halo.distributed.expert_parallel.moe_layer.shared_experts_layer as sel_mod
from halo.kernels.ep_group_limited_topk import (
    _can_use_triton_ep_group_limited_topk,
    eager_ep_group_limited_topk,
    fused_ep_group_limited_topk,
    fused_ep_group_limited_topk_enabled,
)
from tests.common.routing import BareEPLayer


def _canonical_sorted_pairs(idx: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    order = idx.argsort(dim=-1)
    return idx.gather(-1, order), w.gather(-1, order)


@pytest.mark.parametrize("n_group,topk_group", [(1, 1), (4, 2), (8, 4)])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
def test_cpu_fallback_matches_eager_and_bare_ep_layer(n_group, topk_group, norm_topk_prob):
    torch.manual_seed(17 + n_group * 3 + int(norm_topk_prob))
    num_experts = 32 if n_group == 8 else 24
    top_k = 4
    logits = torch.randn(11, num_experts, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(num_experts, dtype=torch.float32) * 0.1

    ref_idx, ref_w = eager_ep_group_limited_topk(
        logits,
        bias,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=2.5,
        norm_topk_prob=norm_topk_prob,
        eps=1e-20,
    )
    got_idx, got_w = fused_ep_group_limited_topk(
        logits,
        bias,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=2.5,
        norm_topk_prob=norm_topk_prob,
        eps=1e-20,
    )
    assert torch.equal(got_idx, ref_idx)
    assert torch.allclose(got_w, ref_w, atol=1e-6, rtol=1e-6)


def test_env_flag_defaults_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_EP_GROUP_LIMITED_TOPK", raising=False)
    assert fused_ep_group_limited_topk_enabled() is True
    monkeypatch.setenv("HALO_FUSED_EP_GROUP_LIMITED_TOPK", "0")
    assert fused_ep_group_limited_topk_enabled() is False
    monkeypatch.delenv("HALO_FUSED_EP_GROUP_LIMITED_TOPK", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    assert fused_ep_group_limited_topk_enabled() is False
    monkeypatch.setenv("HALO_FUSED_EP_GROUP_LIMITED_TOPK", "1")
    assert fused_ep_group_limited_topk_enabled() is True


def test_empty_and_guard_checks():
    x = torch.empty((0, 16), dtype=torch.float32)
    b = torch.zeros(16, dtype=torch.float32)
    idx, w = fused_ep_group_limited_topk(x, b, top_k=4, n_group=4, topk_group=2)
    assert idx.shape == (0, 4) and w.shape == (0, 4)
    assert not _can_use_triton_ep_group_limited_topk(
        x, b, top_k=4, n_group=4, topk_group=2, routed_scaling_factor=1.0, eps=1e-20
    )


class _FakeCudaTensor:
    is_cuda = True

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor


def test_ep_layer_dispatch_and_opt_in(monkeypatch):
    torch.manual_seed(41)
    layer = BareEPLayer(num_experts=16, top_k=4, n_group=4, topk_group=2, routed_scaling_factor=2.5)
    logits = torch.randn(7, 16, dtype=torch.float32)
    ref_idx, ref_w = layer.route_tokens_to_experts(logits)

    calls = []

    def spy_fused(x, bias, **kwargs):
        calls.append((bias is None, kwargs))
        return eager_ep_group_limited_topk(x.tensor, bias, **kwargs)

    monkeypatch.setattr(sel_mod, "fused_ep_group_limited_topk", spy_fused)

    # Explicit opt-out keeps eager path even on CUDA.
    monkeypatch.setenv("HALO_FUSED_EP_GROUP_LIMITED_TOPK", "0")
    got_off_idx, got_off_w = layer.route_tokens_to_experts(logits)
    assert torch.equal(got_off_idx, ref_idx) and torch.allclose(got_off_w, ref_w)
    assert calls == []

    # Default on routes CUDA logits without routing replay to fused kernel.
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_EP_GROUP_LIMITED_TOPK", raising=False)
    got_on_idx, got_on_w = layer.route_tokens_to_experts(_FakeCudaTensor(logits))
    assert _canonical_sorted_pairs(got_on_idx, got_on_w)[0].equal(_canonical_sorted_pairs(ref_idx, ref_w)[0])
    assert torch.allclose(
        _canonical_sorted_pairs(got_on_idx, got_on_w)[1], _canonical_sorted_pairs(ref_idx, ref_w)[1], atol=1e-6
    )
    assert len(calls) == 1 and calls[0][0] is True


_INTERP_PROBE = """
import torch
from halo.kernels import ep_group_limited_topk as ep

torch.manual_seed(123)

def canonical(idx, w):
    order = idx.argsort(dim=-1)
    return idx.gather(-1, order), w.gather(-1, order)

# 1. Standard pow2 and non-pow2 shapes, with 1D bias, 2D bias, and None bias, plus norm True/False and grads.
cases = [
    # (shape, top_k, n_group, topk_group, scale, norm, eps, bias_mode)
    ((9, 16), 4, 4, 2, 2.5, True, 1e-20, "1d"),
    ((7, 24), 5, 6, 3, 1.8, True, 1e-15, "1d"),
    ((5, 18), 3, 3, 2, 1.0, False, 0.0, "none"),
    ((2, 5, 12), 4, 1, 1, 2.5, True, 1e-20, "2d"),
    ((3, 20), 6, 4, 2, 0.5, True, 0.0, "1d"),
]

for shape, top_k, n_group, topk_group, scale, norm, eps, bias_mode in cases:
    E = shape[-1]
    x_ref = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    if bias_mode == "none":
        bias = None
    elif bias_mode == "1d":
        bias = torch.randn(E, dtype=torch.float32) * 0.2
    else:
        bias = torch.randn(*shape, dtype=torch.float32) * 0.2

    r_idx, r_w = ep.eager_ep_group_limited_topk(
        x_ref, bias, top_k=top_k, n_group=n_group, topk_group=topk_group,
        routed_scaling_factor=scale, norm_topk_prob=norm, eps=eps,
    )
    t_idx, t_w = ep._run_triton_ep_group_limited_topk(
        x_tri, bias, top_k=top_k, n_group=n_group, topk_group=topk_group,
        routed_scaling_factor=scale, norm_topk_prob=norm, eps=eps,
    )
    rc_idx, rc_w = canonical(r_idx, r_w)
    tc_idx, tc_w = canonical(t_idx, t_w)
    assert torch.equal(tc_idx, rc_idx), f"Index mismatch for {shape} ng={n_group}: {tc_idx} vs {rc_idx}"
    assert torch.allclose(tc_w, rc_w, atol=1e-5, rtol=1e-5), f"Weight mismatch for {shape}: max={(tc_w - rc_w).abs().max()}"

    # Compare backward gradients under canonical index-matched grad weights.
    g_base = torch.randn(*shape[:-1], E, dtype=torch.float32)
    g_ref = g_base.gather(-1, r_idx)
    g_tri = g_base.gather(-1, t_idx)
    (r_w * g_ref).sum().backward()
    (t_w * g_tri).sum().backward()
    assert torch.allclose(x_tri.grad, x_ref.grad, atol=1e-5, rtol=1e-5), (
        f"Grad mismatch for {shape}: max={(x_tri.grad - x_ref.grad).abs().max()}"
    )

# 2. Exact ties & extreme values (-inf / huge negative / identical rows) must produce distinct valid indices.
x_tie = torch.zeros(4, 16, dtype=torch.float32)
x_tie[1] = -1e4
x_tie[2] = float("-inf")
x_tie[3] = 50.0
b_zero = torch.zeros(16, dtype=torch.float32)
t_idx, t_w = ep._run_triton_ep_group_limited_topk(
    x_tie, b_zero, top_k=4, n_group=4, topk_group=2,
    routed_scaling_factor=2.5, norm_topk_prob=True, eps=1e-20,
)
for row in range(4):
    uniq = set(t_idx[row].tolist())
    assert len(uniq) == 4, f"Duplicate indices on extreme row {row}: {t_idx[row].tolist()}"
    assert all(0 <= i < 16 for i in uniq)
assert torch.isfinite(t_w).all(), f"Non-finite weights on extreme rows: {t_w}"

# 3. Empty batch path.
x_e = torch.empty((0, 16), dtype=torch.float32)
t_idx, t_w = ep._run_triton_ep_group_limited_topk(
    x_e, b_zero, top_k=4, n_group=4, topk_group=2,
    routed_scaling_factor=2.5, norm_topk_prob=True, eps=1e-20,
)
assert t_idx.shape == (0, 4) and t_w.shape == (0, 4)

print("EP_GL_TOPK_INTERP_OK")
"""


def test_triton_kernel_matches_reference_under_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "EP_GL_TOPK_INTERP_OK" in proc.stdout, (
        f"Triton interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
