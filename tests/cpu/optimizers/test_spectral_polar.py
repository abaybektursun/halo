#!/usr/bin/env python
"""CPU tests for spectral polar orthogonalization and Compact-WY THM-B3 subspace nulling."""

import pytest
import torch

from halo.optimizers.spectral_polar import (
    certified_spectral_upper_bound,
    compact_wy_householder,
    gram_polar_orthogonalize,
    nulled_polar_subspace,
    sr_chain_rect,
    thin_polar_eigh,
)


def _reference_polar(mat: torch.Tensor) -> torch.Tensor:
    u, _, vh = torch.linalg.svd(mat.double(), full_matrices=False)
    return (u @ vh).float()


def test_certified_spectral_upper_bound_bounds_sigma_max():
    torch.manual_seed(7)
    g = torch.randn(48, 96)
    u, _, vh = torch.linalg.svd(g, full_matrices=False)
    s = torch.linspace(10.0, 1.0, 48)
    mat = (u * s.unsqueeze(0)) @ vh
    gram = mat @ mat.T
    nu = certified_spectral_upper_bound(gram, mat.shape[1])
    assert float(nu) >= float(s[0]) * (1.0 - 1e-6)
    assert float(nu) <= float(s[0]) * 1.15


def test_thin_polar_eigh_matches_svd_for_2d_and_batched_lora():
    torch.manual_seed(11)
    wide = torch.randn(16, 128)
    tall = torch.randn(96, 16)
    batched = torch.randn(4, 16, 64)

    q_wide = thin_polar_eigh(wide)
    q_tall = thin_polar_eigh(tall)
    q_batch = thin_polar_eigh(batched)

    torch.testing.assert_close(q_wide, _reference_polar(wide), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q_tall, _reference_polar(tall), atol=2e-2, rtol=2e-2)
    for idx in range(batched.shape[0]):
        torch.testing.assert_close(q_batch[idx], _reference_polar(batched[idx]), atol=2e-2, rtol=2e-2)

    zero = torch.zeros(8, 32)
    assert torch.equal(thin_polar_eigh(zero), zero)


def test_gram_polar_2gemm_and_sr_chain_orthogonalize_rectangular_and_batched():
    torch.manual_seed(19)
    # Generate moderate kappa <= 8 matrix within Remez design regime.
    g = torch.randn(128, 256)
    u, _, vh = torch.linalg.svd(g, full_matrices=False)
    s = torch.linspace(8.0, 1.0, 128)
    mat = (u * s.unsqueeze(0)) @ vh

    q_gram = gram_polar_orthogonalize(mat, kappa=10.0, steps=4)
    q_sr = sr_chain_rect(mat, kappa=10.0, steps=4)
    ref = _reference_polar(mat)

    assert (q_gram @ q_gram.T - torch.eye(128)).norm() < 5e-2
    torch.testing.assert_close(q_gram, ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(q_sr, ref, atol=3e-2, rtol=3e-2)

    batched = mat.unsqueeze(0).expand(2, -1, -1).clone()
    q_batch = gram_polar_orthogonalize(batched, kappa=10.0, steps=4)
    assert q_batch.shape == batched.shape
    torch.testing.assert_close(q_batch[0], ref, atol=3e-2, rtol=3e-2)


def test_nulled_polar_subspace_thm_b3_annihilates_protected_dirs_and_keeps_active_unit_svs():
    torch.manual_seed(23)
    m, n, k = 96, 128, 6
    u_q, _ = torch.linalg.qr(torch.randn(m, k))
    v_q, _ = torch.linalg.qr(torch.randn(n, k))

    y_u, t_u = compact_wy_householder(u_q)
    assert y_u.shape == (m, k) and t_u.shape == (k, k)

    raw_grad = torch.randn(m, n)
    q_nulled = nulled_polar_subspace(raw_grad, u_q, v_q, kappa=20.0, steps=5)

    # Protected subspaces must remain exact zeros (< 1e-5 norm).
    assert float((u_q.T @ q_nulled).norm()) < 1e-5
    assert float((q_nulled @ v_q).norm()) < 1e-5

    # Active complement [k:, k:] must remain full-rank orthogonal (m - k unit singular values = 1.0).
    svs = torch.linalg.svdvals(q_nulled)
    active = svs[: m - k]
    assert float((active - 1.0).abs().max()) < 3e-2
    assert float(svs[m - k :].abs().max()) < 1e-5


def test_nulled_polar_subspace_handles_empty_null_directions():
    torch.manual_seed(31)
    g = torch.randn(64, 96)
    empty_u = torch.zeros(64, 0)
    empty_v = torch.zeros(96, 0)
    q = nulled_polar_subspace(g, empty_u, empty_v)
    torch.testing.assert_close(q, _reference_polar(g), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
