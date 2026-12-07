"""CPU parity, analytical backward / gradcheck, kill-switch, and Triton-interpreter tests for the fused
Inkling 2 Top-K router tail (sigmoid + bias top-k + renormalization)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2TopKRouter

from halo.kernels.inkling2_topk_router import (
    _can_use_triton_router,
    _router_block_config,
    eager_sigmoid_topk_renormalize,
    fused_sigmoid_topk_renormalize,
    fused_topk_router_enabled,
)
from halo.models.families.inkling2 import _is_sigmoid_score_fn, _router_forward


def _analytical_bwd_reference(
    logits: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    wsum: torch.Tensor,
    grad_weights: torch.Tensor,
    routed_scaling_factor: float,
) -> torch.Tensor:
    """Exact mirror of the Triton backward formula, reusable on float32 and float64 tensors."""
    grad_logits = torch.zeros_like(logits)
    if logits.shape[0] == 0:
        return grad_logits
    # dot_gy = sum_m g_m * y_m
    dot_gy = (grad_weights * weights).sum(dim=-1, keepdim=True)
    # Recompute s_j = sigmoid(l_{idx_j}) to avoid dividing by routed_scaling_factor when scale == 0.
    sel_logits = logits.gather(1, indices)
    sel_scores = torch.sigmoid(sel_logits)
    ds = (routed_scaling_factor * grad_weights - dot_gy) / wsum.unsqueeze(-1)
    dl = ds * sel_scores * (1.0 - sel_scores)
    grad_logits.scatter_(1, indices, dl)
    return grad_logits


class _AnalyticalRouterFn(torch.autograd.Function):
    """Autograd wrapper pairing eager forward with ``_analytical_bwd_reference`` for gradcheck."""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        eps: float,
    ) -> torch.Tensor:
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices
        sel_scores = scores.gather(1, indices)
        wsum = sel_scores.sum(dim=-1) + eps
        weights = sel_scores * (routed_scaling_factor / wsum.unsqueeze(-1))
        ctx.save_for_backward(logits, weights, indices, wsum)
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        return weights

    @staticmethod
    def backward(ctx, grad_weights: torch.Tensor):
        logits, weights, indices, wsum = ctx.saved_tensors
        grad_logits = _analytical_bwd_reference(
            logits, weights, indices, wsum, grad_weights, ctx.routed_scaling_factor
        )
        return grad_logits, None, None, None, None


def _make_heavy_tail_logits(num_rows: int, num_experts: int, *, seed: int = 42017, dtype: torch.dtype = torch.float32):
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn((num_rows, num_experts), generator=gen, dtype=dtype)
    denom = torch.randn((num_rows, num_experts), generator=gen, dtype=dtype).abs().clamp_min(0.05)
    # Cauchy-like heavy-tail outliers clamped to realistic fp32 logit extremes.
    return (base / denom).clamp(-20.0, 20.0)


@pytest.mark.parametrize("num_rows", [0, 1, 17])
@pytest.mark.parametrize("num_experts,top_k", [(16, 1), (64, 2), (128, 8)])
@pytest.mark.parametrize("scale", [0.0, 1.0, 2.5, 8.0])
def test_cpu_fallback_parity_values_and_grads(num_rows: int, num_experts: int, top_k: int, scale: float):
    gen = torch.Generator().manual_seed(7)
    raw_logits = torch.randn((num_rows, num_experts), generator=gen, dtype=torch.float32)
    bias = torch.randn((num_experts,), generator=gen, dtype=torch.float32) * 0.25
    coeff = torch.randn((num_rows, top_k), generator=gen, dtype=torch.float32)

    l_ref = raw_logits.clone().requires_grad_(True)
    l_dut = raw_logits.clone().requires_grad_(True)

    ew, ei = eager_sigmoid_topk_renormalize(l_ref, bias, top_k, scale)
    fw, fi = fused_sigmoid_topk_renormalize(l_dut, bias, top_k, scale)

    assert fw.shape == (num_rows, top_k) and fi.shape == (num_rows, top_k)
    assert fw.dtype is torch.float32 and fi.dtype is torch.int64
    assert torch.equal(fw, ew)
    assert torch.equal(fi, ei)

    loss_ref = (ew * coeff).sum() + ew.sum() + 0.1 * l_ref.pow(2).sum()
    loss_dut = (fw * coeff).sum() + fw.sum() + 0.1 * l_dut.pow(2).sum()
    loss_ref.backward()
    loss_dut.backward()
    assert l_dut.grad is not None and l_ref.grad is not None
    assert torch.equal(l_dut.grad, l_ref.grad)


def test_router_forward_combined_loss_grads_hidden_and_weight():
    torch.manual_seed(11)
    cfg = Inkling2TextConfig(hidden_size=32, n_routed_experts=16, num_experts_per_tok=4, routed_scaling_factor=2.5)
    router_ref = Inkling2TopKRouter(cfg)
    router_dut = Inkling2TopKRouter(cfg)
    nn.init.normal_(router_ref.weight, std=0.2)
    nn.init.normal_(router_ref.e_score_correction_bias, std=0.3)
    router_dut.load_state_dict(router_ref.state_dict())

    h_raw = torch.randn((2, 7, 32), generator=torch.Generator().manual_seed(12), dtype=torch.bfloat16)
    h_ref = h_raw.clone().requires_grad_(True)
    h_dut = h_raw.clone().requires_grad_(True)

    logits_ref, weights_ref, idx_ref = _router_forward(router_ref, h_ref)
    flat_dut = h_dut.float().reshape(-1, router_dut.hidden_dim)
    logits_dut = F.linear(flat_dut, router_dut.weight.float())
    weights_dut, idx_dut = fused_sigmoid_topk_renormalize(
        logits_dut, router_dut.e_score_correction_bias, router_dut.top_k, router_dut.routed_scaling_factor
    )

    assert torch.equal(logits_dut, logits_ref)
    assert torch.equal(weights_dut, weights_ref)
    assert torch.equal(idx_dut, idx_ref)

    loss_ref = weights_ref.sum() + 0.1 * logits_ref.pow(2).sum()
    loss_dut = weights_dut.sum() + 0.1 * logits_dut.pow(2).sum()
    loss_ref.backward()
    loss_dut.backward()

    assert torch.equal(h_dut.grad, h_ref.grad)
    assert torch.equal(router_dut.weight.grad, router_ref.weight.grad)


def test_is_sigmoid_score_fn_recognizes_transformers_act2fn():
    assert _is_sigmoid_score_fn(ACT2FN["sigmoid"])
    assert _is_sigmoid_score_fn(nn.Sigmoid())
    assert _is_sigmoid_score_fn(torch.sigmoid)
    assert _is_sigmoid_score_fn(F.sigmoid)
    assert not _is_sigmoid_score_fn(nn.Softmax(dim=-1))
    assert not _is_sigmoid_score_fn(lambda x: torch.sigmoid(x))


@pytest.mark.parametrize("num_rows", [0, 1, 17])
@pytest.mark.parametrize("num_experts,top_k", [(16, 1), (64, 2), (128, 8)])
@pytest.mark.parametrize("scale", [0.0, 1.0, 2.5, 8.0])
def test_analytical_backward_matches_autograd_fp32_and_fp64(num_rows: int, num_experts: int, top_k: int, scale: float):
    for dtype, atol in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
        gen = torch.Generator().manual_seed(42017)
        logits = torch.randn((num_rows, num_experts), generator=gen, dtype=dtype, requires_grad=True)
        bias = torch.randn((num_experts,), generator=gen, dtype=dtype) * 0.4
        grad_w = torch.randn((num_rows, top_k), generator=gen, dtype=dtype)

        weights, indices = eager_sigmoid_topk_renormalize(logits, bias, top_k, scale, eps=1e-20)
        (expected_grad,) = torch.autograd.grad(weights, logits, grad_outputs=grad_w)

        wsum = torch.sigmoid(logits.detach()).gather(1, indices).sum(dim=-1) + 1e-20
        actual_grad = _analytical_bwd_reference(logits.detach(), weights.detach(), indices, wsum, grad_w, scale)
        torch.testing.assert_close(actual_grad, expected_grad, atol=atol, rtol=atol)


@pytest.mark.parametrize("scale", [0.0, 1.0, 2.5, 8.0])
@pytest.mark.parametrize("num_experts,top_k", [(16, 1), (16, 2), (24, 8)])
def test_analytical_backward_passes_gradcheck(scale: float, num_experts: int, top_k: int):
    # Ensure a clear gap around the top-k boundary so finite differences never cross a top-k swap.
    gen = torch.Generator().manual_seed(123)
    logits = (torch.randn((3, num_experts), generator=gen, dtype=torch.float64) * 1.5).requires_grad_(True)
    bias = torch.linspace(-1.0, 1.0, num_experts, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x: _AnalyticalRouterFn.apply(x, bias, top_k, scale, 1e-20),
        (logits,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("scale", [0.0, 2.5, 8.0])
def test_analytical_backward_heavy_tail_outliers_seed_42017(scale: float):
    logits = _make_heavy_tail_logits(17, 128, seed=42017, dtype=torch.float32).requires_grad_(True)
    bias = torch.randn((128,), generator=torch.Generator().manual_seed(42017), dtype=torch.float32) * 0.2
    grad_w = torch.randn((17, 8), generator=torch.Generator().manual_seed(42018), dtype=torch.float32)

    weights, indices = eager_sigmoid_topk_renormalize(logits, bias, 8, scale, eps=1e-20)
    (expected_grad,) = torch.autograd.grad(weights, logits, grad_outputs=grad_w)
    wsum = torch.sigmoid(logits.detach()).gather(1, indices).sum(dim=-1) + 1e-20
    actual_grad = _analytical_bwd_reference(logits.detach(), weights.detach(), indices, wsum, grad_w, scale)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-6)


def test_analytical_backward_nan_inputs_preserve_unselected_zeros():
    logits = torch.tensor([[1.0, float("nan"), -2.0, 0.5, 3.0, -1.0]], dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(6, dtype=torch.float32)
    grad_w = torch.tensor([[1.5, -0.5, 2.0]], dtype=torch.float32)

    weights, indices = eager_sigmoid_topk_renormalize(logits, bias, 3, 2.5, eps=1e-20)
    (expected_grad,) = torch.autograd.grad(weights, logits, grad_outputs=grad_w)
    wsum = torch.sigmoid(logits.detach()).gather(1, indices).sum(dim=-1) + 1e-20
    actual_grad = _analytical_bwd_reference(logits.detach(), weights.detach(), indices, wsum, grad_w, 2.5)

    assert torch.equal(torch.isnan(actual_grad), torch.isnan(expected_grad))
    finite = ~torch.isnan(expected_grad)
    assert torch.equal(actual_grad[finite], expected_grad[finite])
    assert (actual_grad[finite] == 0.0).all()


def test_env_kill_switch_and_guards(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_TOPK_ROUTER", raising=False)
    assert fused_topk_router_enabled() is True

    monkeypatch.setenv("HALO_FUSED_TOPK_ROUTER", "0")
    assert fused_topk_router_enabled() is False

    monkeypatch.setenv("HALO_FUSED_TOPK_ROUTER", "1")
    assert fused_topk_router_enabled() is True

    # Guard checks: CPU, E > 256, top_k > E, M == 0, non-fp32 logits all refuse Triton fast path.
    assert not _can_use_triton_router(torch.randn(4, 16), torch.zeros(16), 2)
    assert not _can_use_triton_router(torch.randn(4, 300), torch.zeros(300), 2)
    assert not _can_use_triton_router(torch.randn(4, 16), torch.zeros(16), 20)
    assert not _can_use_triton_router(torch.empty(0, 16), torch.zeros(16), 2)
    assert not _can_use_triton_router(torch.randn(4, 16, dtype=torch.bfloat16), torch.zeros(16), 2)

    # Fallback on E > 256 executes cleanly; invalid top_k > E raises PyTorch's RuntimeError.
    w_large, i_large = fused_sigmoid_topk_renormalize(torch.randn(3, 300), torch.zeros(300), 4, 2.5)
    assert w_large.shape == (3, 4) and i_large.shape == (3, 4)
    with pytest.raises(RuntimeError):
        fused_sigmoid_topk_renormalize(torch.randn(3, 8), torch.zeros(8), 12, 2.5)

    # Block tiling heuristic matches decode / standard / large-batch policy.
    assert _router_block_config(1, 128)[:2] == (1, 128)
    assert _router_block_config(8, 128)[:2] == (1, 128)
    assert _router_block_config(17, 64)[:2] == (16, 64)
    assert _router_block_config(8193, 128)[:2] == (32, 128)
    assert _router_block_config(4, 8)[:2] == (1, 16)


def test_triton_kernels_in_interpreter_fwd_and_bwd():
    """Run the actual Triton forward and backward kernels under TRITON_INTERPRET=1 on CPU."""
    script = """
import torch
from halo.kernels.inkling2_topk_router import (
    _launch_bwd,
    _launch_fwd,
    eager_sigmoid_topk_renormalize,
)

for num_rows, num_experts, top_k, scale in [
    (1, 16, 1, 2.5),
    (5, 64, 2, 0.0),
    (17, 128, 8, 8.0),
    (4, 32, 20, 1.0),
]:
    gen = torch.Generator().manual_seed(42017)
    base = torch.randn((num_rows, num_experts), generator=gen, dtype=torch.float32)
    denom = torch.randn((num_rows, num_experts), generator=gen, dtype=torch.float32).abs().clamp_min(0.05)
    logits = (base / denom).clamp(-20.0, 20.0)
    bias = torch.randn((num_experts,), generator=gen, dtype=torch.bfloat16) * 0.3
    grad_w = torch.randn((num_rows, top_k), generator=gen, dtype=torch.float32)

    l_req = logits.clone().requires_grad_(True)
    ew, ei = eager_sigmoid_topk_renormalize(l_req, bias, top_k, scale)
    (eg,) = torch.autograd.grad(ew, l_req, grad_outputs=grad_w)

    tw, ti, twsum = _launch_fwd(logits, bias, top_k, scale, 1e-20, save_wsum=True)
    e_ord = torch.argsort(ei, dim=-1)
    t_ord = torch.argsort(ti, dim=-1)
    assert torch.equal(ei.gather(1, e_ord), ti.gather(1, t_ord))
    assert (ew.gather(1, e_ord) - tw.gather(1, t_ord)).abs().max().item() < 1e-6

    grad_w_t = torch.zeros_like(grad_w)
    for r in range(num_rows):
        pos = {int(ei[r, j]): j for j in range(top_k)}
        for j in range(top_k):
            grad_w_t[r, j] = grad_w[r, pos[int(ti[r, j])]]
    tg = _launch_bwd(logits, tw, ti, twsum, grad_w_t, top_k, scale)
    assert (eg - tg).abs().max().item() < 1e-6

# NaN and -inf edge cases
logits_nan = torch.tensor([[1.0, float("nan"), -2.0, 0.5, 3.0, -1.0]], dtype=torch.float32)
tw_n, ti_n, twsum_n = _launch_fwd(logits_nan, torch.zeros(6), 3, 2.5, 1e-20, save_wsum=True)
assert int(ti_n[0, 0]) == 1 and torch.isnan(tw_n[0]).all()
tg_n = _launch_bwd(logits_nan, tw_n, ti_n, twsum_n, torch.ones_like(tw_n), 3, 2.5)
sel = set(ti_n[0].tolist())
for c in range(6):
    assert torch.isnan(tg_n[0, c]) if c in sel else tg_n[0, c].item() == 0.0

bias_ninf = torch.tensor([0.0, float("-inf"), float("-inf"), 1.0, float("-inf"), -1.0])
_, ti_inf, _ = _launch_fwd(torch.zeros((2, 6)), bias_ninf, 6, 1.0, 1e-20, save_wsum=False)
assert ti_inf[0].tolist() == [3, 0, 5, 1, 2, 4]
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"Triton interpreter failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
