#!/usr/bin/env python
"""GPU parity, zero-host-sync, and Muse-Glimmer Liger/hybrid-RMSNorm verification tests."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextCenteredRMSNorm,
)

from halo.kernels.softcap_linear_ce import zero_sync_softcap_linear_ce
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import (
    HYBRID_RMS_NORM_TOKEN_THRESHOLD,
    apply_fused_modules_to_model,
    hybrid_rms_norm_forward,
)


def _reference_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_eff = weight if vocab_size is None else weight[:vocab_size]
    if shift_labels is None:
        h = hidden[..., :-1, :].reshape(-1, hidden.shape[-1])
        t = labels[..., 1:].reshape(-1)
    else:
        h = hidden.reshape(-1, hidden.shape[-1])
        t = shift_labels.reshape(-1)
    logits = (h.float() @ w_eff.float().t())
    if logit_scale is not None:
        logits = logits * logit_scale
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss_sum = F.cross_entropy(logits, t, ignore_index=ignore_index, reduction="sum")
    mask = t != ignore_index
    valid = mask.sum(dtype=torch.float32)
    denom = (
        num_items_in_batch.to(device=hidden.device, dtype=torch.float32)
        if isinstance(num_items_in_batch, torch.Tensor)
        else (torch.tensor(float(num_items_in_batch), device=hidden.device) if num_items_in_batch is not None else valid)
    )
    loss = loss_sum / denom.clamp_min(1.0)
    with torch.no_grad():
        acc = ((logits.argmax(dim=-1) == t) & mask).sum(dtype=torch.float32) / valid.clamp_min(1.0)
    return loss, acc


def test_softcap_linear_ce_parity_lora_and_full_sft():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.manual_seed(42)

    # Columns: batch, seq, hidden, full vocab, truncated vocab, dtype, train_w, softcap, logit_scale, num_items.
    cases = [
        (2, 128, 256, 8192, None, torch.bfloat16, False, 20.0, 0.19611613513818404, None),
        (2, 128, 256, 8192, None, torch.bfloat16, True, 20.0, 0.19611613513818404, None),
        (1, 1536, 128, 4096, 3900, torch.bfloat16, True, 30.0, None, 2048),
        (2, 64, 128, 2048, None, torch.float32, True, 20.0, 0.25, torch.tensor(100, device=device)),
        (2, 64, 128, 2048, None, torch.bfloat16, False, None, None, None),
    ]

    for b, s, h, full_v, cut_v, dtype, train_w, softcap, scale, num_items in cases:
        eff_v = cut_v or full_v
        x = (torch.randn(b, s, h, device=device, dtype=dtype) * 0.5).detach()
        w = (torch.randn(full_v, h, device=device, dtype=dtype) * 0.1).detach()
        labels = torch.randint(0, eff_v, (b, s), device=device, dtype=torch.long)
        labels[:, : s // 4] = -100

        x_ref = x.clone().requires_grad_(True)
        w_ref = w.clone().requires_grad_(train_w)
        loss_ref, acc_ref = _reference_softcap_ce(
            x_ref,
            w_ref,
            labels=labels,
            logit_scale=scale,
            softcap=softcap,
            vocab_size=cut_v,
            num_items_in_batch=num_items,
        )
        loss_ref.backward()

        x_opt = x.clone().requires_grad_(True)
        w_opt = w.clone().requires_grad_(train_w)
        h_in = x_opt * scale if scale is not None else x_opt
        loss_opt, acc_opt = zero_sync_softcap_linear_ce(
            h_in,
            w_opt,
            labels=labels,
            softcap=softcap,
            vocab_size=cut_v,
            num_items_in_batch=num_items,
            return_token_accuracy=True,
        )
        loss_opt.backward()

        atol = 1e-4 if dtype == torch.float32 else 2e-2
        rtol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(loss_opt, loss_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(acc_opt, acc_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=atol, rtol=rtol)
        if train_w:
            torch.testing.assert_close(w_opt.grad, w_ref.grad, atol=atol, rtol=rtol)
            if cut_v is not None:
                assert torch.equal(w_opt.grad[cut_v:], torch.zeros_like(w_opt.grad[cut_v:]))
        else:
            assert w_opt.grad is None


def test_softcap_linear_ce_all_ignored_and_zero_host_sync():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.manual_seed(0)

    # All-ignored labels must produce exact zero loss and gradients (never NaN).
    h = torch.randn(2, 32, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(2048, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    ignored = torch.full((2, 32), -100, device=device, dtype=torch.long)
    loss, acc = zero_sync_softcap_linear_ce(h, w, labels=ignored, softcap=20.0, return_token_accuracy=True)
    loss.backward()
    assert loss.item() == 0.0 and acc.item() == 0.0
    assert torch.isfinite(h.grad).all() and (h.grad == 0).all()
    assert torch.isfinite(w.grad).all() and (w.grad == 0).all()

    # Warm up Triton compilation before enabling strict CUDA sync-error mode.
    h2 = torch.randn(1, 64, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(2048, 128, device=device, dtype=torch.bfloat16, requires_grad=False)
    labels = torch.randint(0, 2048, (1, 64), device=device, dtype=torch.long)
    loss_w, _ = zero_sync_softcap_linear_ce(h2, w2, labels=labels, softcap=20.0, return_token_accuracy=True)
    loss_w.backward()
    torch.cuda.synchronize()

    # Strict zero-host-sync check: any implicit .item() or D2H copy raises RuntimeError.
    h3 = torch.randn(1, 64, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    torch.cuda.set_sync_debug_mode("error")
    try:
        loss_z, acc_z = zero_sync_softcap_linear_ce(h3, w2, labels=labels, softcap=20.0, return_token_accuracy=True)
        loss_z.backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.isfinite(loss_z).item() and torch.isfinite(acc_z).item()


def test_muse_glimmer_hybrid_rms_norm_both_regimes():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.manual_seed(7)

    spec = next(s for s in LIGER_FAMILY_SPECS if "muse_glimmer" in s.model_types)
    assert spec.rms_norm_kernel == "hybrid"
    assert spec.flce_default is True

    # Test below threshold (<= 2048 -> F.rms_norm) and above threshold (> 2048 -> LigerRMSNorm).
    for n_tokens in (512, HYBRID_RMS_NORM_TOKEN_THRESHOLD, HYBRID_RMS_NORM_TOKEN_THRESHOLD * 2):
        for with_scale in (True, False):
            eager = MuseGlimmerRMSNorm(256, eps=1e-5, with_scale=with_scale).to(device=device, dtype=torch.bfloat16)
            patched = MuseGlimmerRMSNorm(256, eps=1e-5, with_scale=with_scale).to(device=device, dtype=torch.bfloat16)
            if with_scale:
                with torch.no_grad():
                    eager.weight.normal_(1.0, 0.2)
                    patched.weight.copy_(eager.weight)
            apply_fused_modules_to_model(patched, spec, {"rms_norm": True})
            assert patched.forward.func is hybrid_rms_norm_forward

            x = torch.randn(1, n_tokens, 256, device=device, dtype=torch.bfloat16)
            xe, xp = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
            grad = torch.randn_like(x)
            ye, yp = eager(xe), patched(xp)
            ye.backward(grad)
            yp.backward(grad)
            torch.testing.assert_close(yp, ye, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(xp.grad, xe.grad, atol=2e-2, rtol=2e-2)
            if with_scale:
                torch.testing.assert_close(patched.weight.grad, eager.weight.grad, atol=3e-2, rtol=3e-2)

        # MuseGlimmerTextCenteredRMSNorm (offset=1.0, gemma mode, in_place=False).
        eager_c = MuseGlimmerTextCenteredRMSNorm(256, eps=1e-5).to(device=device, dtype=torch.bfloat16)
        patched_c = MuseGlimmerTextCenteredRMSNorm(256, eps=1e-5).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            eager_c.weight.normal_(0.0, 0.2)
            patched_c.weight.copy_(eager_c.weight)
        apply_fused_modules_to_model(patched_c, spec, {"rms_norm": True})
        assert patched_c.offset == 1.0 and patched_c.in_place is False

        x = torch.randn(1, n_tokens, 256, device=device, dtype=torch.bfloat16)
        xe, xp = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        grad = torch.randn_like(x)
        ye, yp = eager_c(xe), patched_c(xp)
        ye.backward(grad)
        yp.backward(grad)
        torch.testing.assert_close(yp, ye, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(xp.grad, xe.grad, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(patched_c.weight.grad, eager_c.weight.grad, atol=3e-2, rtol=3e-2)


if __name__ == "__main__":
    test_softcap_linear_ce_parity_lora_and_full_sft()
    test_softcap_linear_ce_all_ignored_and_zero_host_sync()
    test_muse_glimmer_hybrid_rms_norm_both_regimes()
    print("ALL MUSE-GLIMMER GPU KERNEL TESTS PASSED")
