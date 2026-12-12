#!/usr/bin/env python
"""CPU parity, opt-in env toggle, dispatch, and Triton-interpreter forward/backward tests for
``halo.kernels.cohere2_topk_sigmoid_router`` and its wiring in ``EPCohere2MoELayer``."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

import halo.distributed.expert_parallel.families.cohere2_moe as cohere2_mod
import halo.kernels.cohere2_topk_sigmoid_router as cohere2_kernel_mod
from halo.distributed.expert_parallel.families.cohere2_moe import EPCohere2MoELayer
from halo.kernels.cohere2_topk_sigmoid_router import (
    _can_use_triton_cohere2_router,
    eager_cohere2_topk_sigmoid_router,
    fused_cohere2_topk_sigmoid_router,
    fused_cohere2_topk_sigmoid_router_enabled,
)


@pytest.mark.parametrize("norm_topk_prob", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_fallback_matches_eager(norm_topk_prob, use_bias):
    torch.manual_seed(29 + int(norm_topk_prob) * 2 + int(use_bias))
    logits = torch.randn(13, 24, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(24, dtype=torch.float32) * 0.2 if use_bias else None

    ref_idx, ref_w = eager_cohere2_topk_sigmoid_router(logits, bias, top_k=5, norm_topk_prob=norm_topk_prob, eps=0.0)
    got_idx, got_w = fused_cohere2_topk_sigmoid_router(logits, bias, top_k=5, norm_topk_prob=norm_topk_prob, eps=0.0)
    assert torch.equal(got_idx, ref_idx)
    assert torch.allclose(got_w, ref_w, atol=1e-6, rtol=1e-6)


def test_env_flag_defaults_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER", raising=False)
    assert fused_cohere2_topk_sigmoid_router_enabled() is True
    monkeypatch.setenv("HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER", "0")
    assert fused_cohere2_topk_sigmoid_router_enabled() is False
    monkeypatch.delenv("HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER", raising=False)
    monkeypatch.setenv("HALO_FUSED_ALL_PROMOTED", "0")
    assert fused_cohere2_topk_sigmoid_router_enabled() is False
    monkeypatch.setenv("HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER", "1")
    assert fused_cohere2_topk_sigmoid_router_enabled() is True


def test_empty_and_guard_checks():
    x = torch.empty((0, 16), dtype=torch.float32)
    idx, w = fused_cohere2_topk_sigmoid_router(x, None, top_k=4)
    assert idx.shape == (0, 4) and w.shape == (0, 4)
    assert not _can_use_triton_cohere2_router(x, None, top_k=4, eps=0.0)


class _FakeCudaTensor:
    is_cuda = True

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor
        self.dtype = tensor.dtype
        self.requires_grad = tensor.requires_grad
        self.shape = tensor.shape
        self.device = tensor.device

    def dim(self) -> int:
        return self.tensor.dim()


class _StubCohere2Layer(EPCohere2MoELayer):
    def __init__(self, *, expert_selection_fn: str = "sigmoid", norm_topk_prob: bool = True, top_k: int = 4):
        torch.nn.Module.__init__(self)
        self.top_k = top_k
        self.expert_selection_fn = expert_selection_fn
        self.norm_topk_prob = norm_topk_prob
        self._forced_topk_indices = None


@pytest.mark.parametrize(
    ("dtype", "requires_grad", "norm_topk_prob", "expected"),
    [
        (torch.float32, True, True, True),
        (torch.float32, False, True, True),
        (torch.bfloat16, False, True, True),
        (torch.bfloat16, True, True, False),
        (torch.float16, True, True, False),
        (torch.float32, False, False, False),
        (torch.bfloat16, False, False, False),
    ],
)
def test_perf_guard_dispatch_predicate(monkeypatch, dtype, requires_grad, norm_topk_prob, expected):
    monkeypatch.setenv("HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER", "1")
    monkeypatch.setattr(cohere2_kernel_mod, "_HAS_TRITON", True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    logits = torch.randn(16, 32, dtype=dtype, requires_grad=requires_grad)
    assert _can_use_triton_cohere2_router(logits, None, top_k=4, norm_topk_prob=norm_topk_prob, eps=0.0) is expected


def test_ep_cohere2_dispatch_and_opt_in(monkeypatch):
    torch.manual_seed(77)
    layer = _StubCohere2Layer(expert_selection_fn="sigmoid", norm_topk_prob=True, top_k=4)
    logits = torch.randn(9, 16, dtype=torch.float32)
    ref_idx, ref_w = layer.route_tokens_to_experts(logits)

    calls = []

    def spy_fused(x, bias, **kwargs):
        calls.append((bias is None, kwargs))
        return eager_cohere2_topk_sigmoid_router(x.tensor, bias, **kwargs)

    monkeypatch.setattr(cohere2_mod, "fused_cohere2_topk_sigmoid_router", spy_fused)

    # Explicit opt-out keeps eager path.
    monkeypatch.setenv("HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER", "0")
    off_idx, off_w = layer.route_tokens_to_experts(logits)
    assert torch.equal(off_idx, ref_idx) and torch.allclose(off_w, ref_w)
    assert calls == []

    # Default on routes CUDA sigmoid logits (norm_topk_prob=True, fp32) to fused kernel.
    monkeypatch.delenv("HALO_FUSED_ALL_PROMOTED", raising=False)
    monkeypatch.delenv("HALO_FUSED_COHERE2_TOPK_SIGMOID_ROUTER", raising=False)
    on_idx, on_w = layer.route_tokens_to_experts(_FakeCudaTensor(logits))
    assert torch.equal(on_idx, ref_idx) and torch.allclose(on_w, ref_w)
    assert calls == [(True, {"top_k": 4, "norm_topk_prob": True, "eps": 0.0})]

    # bf16 without grad also dispatches to fused kernel when norm_topk_prob=True.
    bf16_nograd = logits.to(torch.bfloat16)
    layer.route_tokens_to_experts(_FakeCudaTensor(bf16_nograd))
    assert len(calls) == 2

    # Perf guard: bf16 with requires_grad=True and norm_topk_prob=False fall back to eager.
    bf16_grad = logits.to(torch.bfloat16).requires_grad_(True)
    monkeypatch.setattr(
        layer,
        "_biased_route",
        lambda x: eager_cohere2_topk_sigmoid_router(x.tensor, None, top_k=4, norm_topk_prob=True, eps=0.0),
    )
    layer.route_tokens_to_experts(_FakeCudaTensor(bf16_grad))
    assert len(calls) == 2

    unnorm_layer = _StubCohere2Layer(expert_selection_fn="sigmoid", norm_topk_prob=False, top_k=4)
    monkeypatch.setattr(
        unnorm_layer,
        "_biased_route",
        lambda x: eager_cohere2_topk_sigmoid_router(x.tensor, None, top_k=4, norm_topk_prob=False, eps=0.0),
    )
    unnorm_layer.route_tokens_to_experts(_FakeCudaTensor(logits))
    assert len(calls) == 2

    # Softmax selection stays on eager path even with opt-in enabled.
    softmax_layer = _StubCohere2Layer(expert_selection_fn="softmax", norm_topk_prob=True, top_k=4)
    s_idx, s_w = softmax_layer.route_tokens_to_experts(logits)
    assert s_idx.shape == (9, 4) and torch.allclose(s_w.sum(dim=-1), torch.ones(9), atol=1e-5)
    assert len(calls) == 2


_INTERP_PROBE = """
import torch
from halo.kernels import cohere2_topk_sigmoid_router as c2

torch.manual_seed(909)

# 1. Pow2 and non-pow2 shapes, with and without bias, norm True/False, eps=0.0 and 1e-20, fwd+bwd.
cases = [
    ((11, 16), 4, False, 0.0, "none"),
    ((9, 24), 5, True, 0.0, "1d"),
    ((2, 5, 19), 3, True, 1e-20, "2d"),
    ((7, 32), 8, False, 1e-20, "1d"),
]

for shape, top_k, norm, eps, bias_mode in cases:
    E = shape[-1]
    x_ref = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    if bias_mode == "none":
        bias = None
    elif bias_mode == "1d":
        bias = torch.randn(E, dtype=torch.float32) * 0.25
    else:
        bias = torch.randn(*shape, dtype=torch.float32) * 0.25

    r_idx, r_w = c2.eager_cohere2_topk_sigmoid_router(
        x_ref, bias, top_k=top_k, norm_topk_prob=norm, eps=eps
    )
    t_idx, t_w = c2._run_triton_cohere2_topk_sigmoid_router(
        x_tri, bias, top_k=top_k, norm_topk_prob=norm, eps=eps
    )
    assert torch.equal(t_idx, r_idx), f"Index mismatch for {shape}: {t_idx} vs {r_idx}"
    assert torch.allclose(t_w, r_w, atol=1e-5, rtol=1e-5), f"Weight mismatch for {shape}"

    g = torch.randn_like(r_w)
    (r_w * g).sum().backward()
    (t_w * g).sum().backward()
    assert torch.allclose(x_tri.grad, x_ref.grad, atol=1e-5, rtol=1e-5), (
        f"Grad mismatch for {shape}: max={(x_tri.grad - x_ref.grad).abs().max()}"
    )

# 2. Extreme rows (exact ties, all -inf, NaN) produce distinct valid indices.
x_ext = torch.zeros(4, 16, dtype=torch.float32)
x_ext[1] = float("-inf")
x_ext[2, 3] = float("nan")
x_ext[3] = 40.0
t_idx, t_w = c2._run_triton_cohere2_topk_sigmoid_router(x_ext, None, top_k=4, norm_topk_prob=False, eps=0.0)
for row in range(4):
    uniq = set(t_idx[row].tolist())
    assert len(uniq) == 4, f"Duplicate indices on extreme row {row}: {t_idx[row].tolist()}"
    assert all(0 <= i < 16 for i in uniq)
# NaN ranks highest like torch.topk.
assert 3 in t_idx[2].tolist()

# 3. Empty batch path.
x_e = torch.empty((0, 16), dtype=torch.float32)
t_idx, t_w = c2._run_triton_cohere2_topk_sigmoid_router(x_e, None, top_k=4, norm_topk_prob=True, eps=0.0)
assert t_idx.shape == (0, 4) and t_w.shape == (0, 4)

print("COHERE2_ROUTER_INTERP_OK")
"""


def test_triton_kernel_matches_reference_under_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", _INTERP_PROBE], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0 and "COHERE2_ROUTER_INTERP_OK" in proc.stdout, (
        f"Triton interpreter check failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
