#!/usr/bin/env python
"""Muon materializes non-contiguous and strided gradients into contiguous 1D storage before launching
``_momentum_nesterov_kernel``, including strided views where bare ``.reshape(-1)`` remains non-contiguous."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.optimizers import muon
from halo.optimizers.muon import build_muon_optimizer


def _make_grad(kind: str, shape: tuple[int, ...]) -> torch.Tensor:
    gen = torch.Generator().manual_seed(42)
    if kind == "transposed":
        return torch.randn((shape[1], shape[0]), generator=gen, dtype=torch.bfloat16).t()
    if kind == "row-sliced":
        return torch.randn((shape[0] * 2, *shape[1:]), generator=gen, dtype=torch.bfloat16)[::2]
    if kind == "strided-1d-viewable":
        # stride[-1] == 2 with stride[i] == size[i+1] * stride[i+1], so bare .reshape(-1) stays non-contiguous.
        return torch.randn((*shape, 2), generator=gen, dtype=torch.bfloat16)[..., 0]
    raise ValueError(f"Unknown grad kind: {kind}")


class _MockLinearModel(nn.Module):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    ("kind", "shape", "reshape_stays_non_contiguous"),
    [
        ("transposed", (8, 16), False),
        ("row-sliced", (8, 16), False),
        ("strided-1d-viewable", (8, 16), True),
        ("strided-1d-viewable", (4, 8, 16), True),
    ],
    ids=["transposed-2d", "row-sliced-2d", "strided-2d", "strided-3d"],
)
@pytest.mark.parametrize("nesterov", [True, False], ids=["nesterov", "sgd-momentum"])
def test_nesterov_updates_forces_contiguous_grad_pointer(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    shape: tuple[int, ...],
    reshape_stays_non_contiguous: bool,
    nesterov: bool,
) -> None:
    model = _MockLinearModel(shape)
    opt = build_muon_optimizer(model, ns_use_kernels=False)
    p = model.weight
    opt.state[p]["momentum"] = torch.zeros_like(p)

    captured_grads: list[torch.Tensor] = []

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(m_flat, g_flat, u_flat, momentum_val, n_elements, _skip, *, HAS_SKIP, NESTEROV, BLOCK_SIZE):
                assert m_flat.is_contiguous() and m_flat.ndim == 1
                assert u_flat.is_contiguous() and u_flat.ndim == 1
                assert g_flat.is_contiguous(), (
                    f"g_ptr must be contiguous before raw-pointer Triton load, got stride={g_flat.stride()}"
                )
                assert g_flat.ndim == 1 and g_flat.stride() == (1,) and g_flat.numel() == n_elements
                captured_grads.append(g_flat.clone())
                m_new = momentum_val * m_flat.float() + g_flat.float()
                m_flat.copy_(m_new.to(torch.bfloat16))
                u_val = (momentum_val * m_new + g_flat.float()) if NESTEROV else m_new
                u_flat.copy_(u_val.to(torch.bfloat16))

            return _launch

    monkeypatch.setattr(muon, "_momentum_nesterov_kernel", _FakeKernel())

    non_contig_grad = _make_grad(kind, shape)
    assert non_contig_grad.shape == p.shape
    assert not non_contig_grad.is_contiguous(), "test premise: input grad must be non-contiguous"
    if reshape_stays_non_contiguous:
        assert not non_contig_grad.reshape(-1).is_contiguous(), (
            "test premise: bare .reshape(-1) must preserve non-unit stride on this view"
        )

    p.grad = non_contig_grad
    updates_non_contig = opt._nesterov_updates([p], momentum=0.95, nesterov=nesterov, skip=None)
    m_non_contig = opt.state[p]["momentum"].clone()

    opt.state[p]["momentum"].zero_()
    p.grad = non_contig_grad.contiguous()
    updates_contig = opt._nesterov_updates([p], momentum=0.95, nesterov=nesterov, skip=None)
    m_contig = opt.state[p]["momentum"].clone()

    assert len(captured_grads) == 2
    assert torch.equal(captured_grads[0], captured_grads[1])
    assert torch.equal(updates_non_contig[0], updates_contig[0])
    assert torch.equal(m_non_contig, m_contig)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
