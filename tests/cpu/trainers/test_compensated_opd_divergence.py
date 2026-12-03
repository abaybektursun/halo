#!/usr/bin/env python
"""CPU tests for Bregman-compensated forward KL and stop-token-masked OPD divergence helpers."""

import pytest
import torch
from torch.nn.functional import log_softmax

from halo.trainers.distillation.divergences import (
    compensated_forward_kl_loss,
    compensated_opd_divergence,
    forward_kl_loss,
    mask_excluded_token_logits,
    reverse_kl_loss,
)


def test_compensated_forward_kl_is_pointwise_nonnegative_and_matches_exact_kl():
    torch.manual_seed(13)
    student = torch.randn(3, 5, 16, requires_grad=True)
    teacher = torch.randn(3, 5, 16, requires_grad=True)

    bregman = compensated_forward_kl_loss(student, teacher, temperature=2.0)
    assert float(bregman.min()) >= -1e-7

    # Sum across vocabulary must match uncompensated forward_kl_loss (sum(p - q) = 0) and fp64 reference.
    raw = forward_kl_loss(student, teacher, temperature=2.0)
    torch.testing.assert_close(bregman.sum(dim=-1), raw.sum(dim=-1), atol=1e-5, rtol=1e-5)

    lp = log_softmax(student.double() / 2.0, dim=-1)
    lq = log_softmax(teacher.detach().double() / 2.0, dim=-1)
    ref = ((lq.exp() * (lq - lp)).sum(dim=-1) * 4.0).float()
    torch.testing.assert_close(bregman.sum(dim=-1), ref, atol=1e-5, rtol=1e-5)

    bregman.sum().backward()
    assert student.grad is not None and float(student.grad.abs().sum()) > 0
    assert teacher.grad is None


def test_mask_excluded_token_logits_and_compensated_opd_divergence():
    torch.manual_seed(17)
    student = torch.randn(2, 4, 12)
    teacher = torch.randn(2, 4, 12)
    # Give token id 0 an extreme divergence spike; excluding EOS id=0 must isolate remaining vocab smoothly.
    teacher[:, :, 0] = 40.0
    student[:, :, 0] = -40.0

    masked_s = mask_excluded_token_logits(student, [0])
    assert torch.isneginf(masked_s[:, :, 0]).all()

    rkl = compensated_opd_divergence(student, teacher, temperature=1.5, mode="reverse_kl", exclude_token_ids=[0])
    fkl = compensated_opd_divergence(student, teacher, temperature=1.5, mode="forward_kl", exclude_token_ids=[0])
    assert torch.isfinite(rkl).all() and torch.isfinite(fkl).all()
    assert float(rkl.min()) >= 0.0 and float(fkl.min()) >= 0.0

    # Conditional check against truncated vocab (columns 1:).
    sub_rkl = reverse_kl_loss(student[:, :, 1:], teacher[:, :, 1:], 1.5).sum(dim=-1)
    sub_fkl = forward_kl_loss(student[:, :, 1:], teacher[:, :, 1:], 1.5).sum(dim=-1)
    torch.testing.assert_close(rkl, sub_rkl, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fkl, sub_fkl, atol=1e-4, rtol=1e-4)

    # Identity logits yield ~0 divergence cleanly.
    zero_rkl = compensated_opd_divergence(student, student, temperature=1.0, mode="reverse_kl", exclude_token_ids=[0])
    assert float(zero_rkl.abs().max()) < 1e-6


def test_compensated_opd_divergence_rejects_unknown_mode():
    x = torch.randn(2, 4)
    with pytest.raises(ValueError, match="Unsupported compensated_opd_divergence"):
        compensated_opd_divergence(x, x, 1.0, mode="invalid_mode")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
