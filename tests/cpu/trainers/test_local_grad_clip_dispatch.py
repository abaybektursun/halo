#!/usr/bin/env python
"""Single-rank local gradient clipping dispatch guards and SM89 EP grouped compute eligibility."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import halo.kernels.grouped_mm as grouped_mm_mod
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.grad_norm import supports_fused_grad_norm
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def _make_clip_host(*, device_mesh=None, fsdp_wrapped=False, ep_config=None, pp_chain_group=None):
    return SimpleNamespace(
        _device_mesh=device_mesh,
        _fsdp_wrapped=fsdp_wrapped,
        _ep_config=ep_config,
        _pp_chain_group=pp_chain_group,
        _is_local_single_rank_clip=None,
    )


def test_local_single_rank_clip_predicate():
    host = _make_clip_host()
    assert GradientClippingMixin._is_local_single_rank_clip(host) is True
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


def test_sm89_ep_uses_triton_grouped_compute_on_bf16_cuda(monkeypatch):
    monkeypatch.setattr(grouped_mm_mod, "supports_grouped_mm", lambda: False)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    cfg = single_process_ep_config(base.config.n_routed_experts)
    # Emulate EPConfig on SM89: use_grouped_gemm=True while CUTLASS grouped_mm is unsupported.
    cfg.use_grouped_gemm = True
    apply_ep_layers(base, cfg)
    layer = base.model.layers[0].mlp
    layer._use_grouped_mm = False
    assert layer._uses_grouped_compute(True, torch.bfloat16) is True
    assert layer._uses_grouped_compute(True, torch.float32) is False
    assert layer._uses_grouped_compute(False, torch.bfloat16) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
