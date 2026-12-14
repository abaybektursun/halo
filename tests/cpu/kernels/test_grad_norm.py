#!/usr/bin/env python
"""CPU contract and TRITON_INTERPRET=1 parity tests for ``halo.kernels.grad_norm`` and ``grad_clipping`` wiring."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from halo.kernels.grad_norm import (
    _NORM_BLOCK,
    _build_descriptor,
    _multitensor_clip_kernel,
    _multitensor_ssq_leaf_kernel,
    _ssq_combine_and_coeff_kernel,
    supports_fused_grad_norm,
)
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


def _make_clip_host(*, device_mesh=None, fsdp_wrapped=False, ep_config=None, pp_chain_group=None):
    return SimpleNamespace(
        _device_mesh=device_mesh,
        _fsdp_wrapped=fsdp_wrapped,
        _ep_config=ep_config,
        _pp_chain_group=pp_chain_group,
    )


def test_local_single_rank_clip_predicate():
    assert GradientClippingMixin._is_local_single_rank_clip(_make_clip_host()) is True
    assert GradientClippingMixin._is_local_single_rank_clip(_make_clip_host(device_mesh=object())) is False
    assert GradientClippingMixin._is_local_single_rank_clip(_make_clip_host(fsdp_wrapped=True)) is False
    assert GradientClippingMixin._is_local_single_rank_clip(_make_clip_host(pp_chain_group=object())) is False
    ep_multi = SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=object())
    assert GradientClippingMixin._is_local_single_rank_clip(_make_clip_host(ep_config=ep_multi)) is False
    ep_etp = SimpleNamespace(expert_tp_size=2, expert_tp_group=object(), dispatch_ep_group=None)
    assert GradientClippingMixin._is_local_single_rank_clip(_make_clip_host(ep_config=ep_etp)) is False
    ep_single = SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=None)
    assert GradientClippingMixin._is_local_single_rank_clip(_make_clip_host(ep_config=ep_single)) is True


def test_supports_fused_grad_norm_cpu_and_dtypes():
    assert not supports_fused_grad_norm([])
    assert not supports_fused_grad_norm([torch.ones(4, dtype=torch.bfloat16)])
    assert not supports_fused_grad_norm([torch.ones(4, 4, dtype=torch.float64)])


def _run_grad_clip_interpret(shards: list[torch.Tensor], max_norm: float | None, eps: float = 1e-6) -> torch.Tensor:
    """Run the 3 Triton grad_norm kernels directly on CPU under TRITON_INTERPRET=1."""
    block = 256
    tensor_ptrs, tensor_numels, tensor_dtypes, cum_chunks, num_tensors, num_chunks = _build_descriptor(shards, block)
    leaf_e = torch.empty(num_chunks, dtype=torch.int32)
    leaf_q = torch.empty(num_chunks, dtype=torch.float32)
    state_f32 = torch.zeros(2, dtype=torch.float32)
    state_i32 = torch.zeros(2, dtype=torch.int32)

    _multitensor_ssq_leaf_kernel[(num_chunks,)](
        tensor_ptrs, tensor_numels, tensor_dtypes, cum_chunks, num_tensors, num_chunks, leaf_e, leaf_q, BLOCK=block
    )
    clip_val = float(max_norm) if max_norm is not None else 1.0
    _ssq_combine_and_coeff_kernel[(1,)](
        leaf_e, leaf_q, num_chunks, clip_val, float(eps), state_f32, state_i32, REDUCE_BLK=64
    )
    if max_norm is not None:
        _multitensor_clip_kernel[(num_chunks,)](
            tensor_ptrs, tensor_numels, tensor_dtypes, cum_chunks, num_tensors, num_chunks, state_f32, state_i32, BLOCK=block
        )
    return state_f32[0].clone()


@pytest.mark.parametrize("scale", [1.0, 1e25, 1e-25])
def test_grad_norm_triton_interpret_parity_and_clipping(scale):
    if hasattr(_multitensor_ssq_leaf_kernel, "params"):
        pytest.skip("Requires TRITON_INTERPRET=1")
    torch.manual_seed(42)
    shards = [
        (torch.randn(311, dtype=torch.float32) * scale).contiguous(),
        (torch.randn(273, dtype=torch.bfloat16) * (min(scale, 1e10) if scale > 1 else max(scale, 1e-10))).contiguous(),
        (torch.randn(137, dtype=torch.float16) * (min(scale, 1e2) if scale > 1 else max(scale, 1e-2))).contiguous(),
    ]
    ref_shards = [s.clone() for s in shards]
    ref_norm = math.sqrt(sum(float(s.double().pow(2).sum().item()) for s in ref_shards))

    max_norm = ref_norm * 0.5
    got_norm = _run_grad_clip_interpret(shards, max_norm=max_norm)
    assert math.isfinite(got_norm.item())
    assert abs(got_norm.item() - ref_norm) / max(ref_norm, 1e-38) < 1e-5

    coef = max_norm / (ref_norm + 1e-6)
    for got, ref in zip(shards, ref_shards, strict=True):
        expected = (ref.float() * coef).to(ref.dtype)
        torch.testing.assert_close(got, expected, rtol=1e-2, atol=1e-3 * float(expected.abs().max().clamp_min(1.0)))


def test_grad_norm_triton_interpret_handles_zero_inf_nan():
    if hasattr(_multitensor_ssq_leaf_kernel, "params"):
        pytest.skip("Requires TRITON_INTERPRET=1")
    # All zeros: norm=0, grads untouched
    z = [torch.zeros(64, dtype=torch.float32)]
    assert _run_grad_clip_interpret(z, max_norm=1.0).item() == 0.0
    assert torch.equal(z[0], torch.zeros(64))

    # Inf: norm=inf, grads zeroed
    g_inf = [torch.tensor([1.0, float("inf"), 2.0], dtype=torch.float32)]
    assert math.isinf(_run_grad_clip_interpret(g_inf, max_norm=1.0).item())
    assert torch.equal(g_inf[0], torch.zeros(3))

    # NaN: norm=nan, grads untouched
    g_nan = [torch.tensor([1.0, float("nan"), 2.0], dtype=torch.float32)]
    orig = g_nan[0].clone()
    assert math.isnan(_run_grad_clip_interpret(g_nan, max_norm=1.0).item())
    assert torch.equal(g_nan[0].isnan(), orig.isnan())
    assert g_nan[0][0].item() == 1.0 and g_nan[0][2].item() == 2.0


def test_norm_block_constant():
    assert _NORM_BLOCK == 4096


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
