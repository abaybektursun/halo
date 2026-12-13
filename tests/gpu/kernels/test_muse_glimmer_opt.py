#!/usr/bin/env python
"""GPU parity, zero-host-sync, and Muse-Glimmer Liger/hybrid-RMSNorm verification tests."""

from __future__ import annotations

import argparse
import gc
import statistics
import sys

import torch
import torch.nn.functional as F

from halo.kernels.muse_glimmer_attn_gate import eager_sigmoid_gate_mul, fused_sigmoid_gate_mul
from halo.kernels.muse_glimmer_qk_norm_rope import (
    eager_muse_glimmer_qk_norm_rope,
    fused_muse_glimmer_qk_norm_rope,
)
from halo.kernels.muse_glimmer_rmsnorm import eager_muse_glimmer_rmsnorm, fused_muse_glimmer_rmsnorm
from halo.kernels.softcap_linear_ce import zero_sync_softcap_linear_ce
from tests.common.harness import gpu_test_main, record_check

try:
    from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
except ImportError:
    LigerForCausalLMLoss = None
    unpack_cross_entropy_result = None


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
    logits = h.float() @ w_eff.float().t()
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
        else (
            torch.tensor(float(num_items_in_batch), device=hidden.device) if num_items_in_batch is not None else valid
        )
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
        (1, 3072, 128, 4096, None, torch.bfloat16, True, 20.0, 0.19611613513818404, None),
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

        atol = 1e-4 if dtype == torch.float32 else 2e-2
        rtol = 1e-4 if dtype == torch.float32 else 2e-2

        for fold_in_kernel in (True,) if scale is None else (False, True):
            x_opt = x.clone().requires_grad_(True)
            w_opt = w.clone().requires_grad_(train_w)
            h_in = x_opt if (fold_in_kernel or scale is None) else x_opt * scale
            loss_opt, acc_opt = zero_sync_softcap_linear_ce(
                h_in,
                w_opt,
                labels=labels,
                logit_scale=scale if fold_in_kernel else None,
                softcap=softcap,
                vocab_size=cut_v,
                num_items_in_batch=num_items,
                return_token_accuracy=True,
            )
            loss_opt.backward()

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
    w2_train = w2.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 2048, (1, 64), device=device, dtype=torch.long)
    for w_cur in (w2, w2_train):
        loss_w, _ = zero_sync_softcap_linear_ce(
            h2, w_cur, labels=labels, logit_scale=0.19611613513818404, softcap=20.0, return_token_accuracy=True
        )
        loss_w.backward()
    torch.cuda.synchronize()

    # Strict zero-host-sync check: any implicit .item() or D2H copy raises RuntimeError.
    torch.cuda.set_sync_debug_mode("error")
    try:
        for w_cur in (w2, w2_train):
            h3 = torch.randn(1, 64, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            loss_z, acc_z = zero_sync_softcap_linear_ce(
                h3, w_cur, labels=labels, logit_scale=0.19611613513818404, softcap=20.0, return_token_accuracy=True
            )
            loss_z.backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.isfinite(loss_z).item() and torch.isfinite(acc_z).item()


def test_softcap_linear_ce_under_bf16_autocast_and_edge_cases():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.manual_seed(123)

    # Verify HF Trainer bf16 autocast compatibility for both LoRA (train_w=False) and full SFT (train_w=True),
    # including fp32 master weights / hidden states and 1-element 1D num_items_in_batch tensors.
    for dtype in (torch.bfloat16, torch.float32):
        for train_w in (False, True):
            x = (torch.randn(2, 64, 256, device=device, dtype=dtype) * 0.5).detach()
            w = (torch.randn(4096, 256, device=device, dtype=dtype) * 0.1).detach()
            labels = torch.randint(0, 4096, (2, 64), device=device, dtype=torch.long)
            labels[:, :8] = -100
            num_items = torch.tensor([112], device=device, dtype=torch.long)

            x_ref = x.clone().requires_grad_(True)
            w_ref = w.clone().requires_grad_(train_w)
            loss_ref, acc_ref = _reference_softcap_ce(
                x_ref,
                w_ref,
                labels=labels,
                logit_scale=0.19611613513818404,
                softcap=20.0,
                num_items_in_batch=num_items.squeeze(),
            )
            loss_ref.backward()

            x_opt = x.clone().requires_grad_(True)
            w_opt = w.clone().requires_grad_(train_w)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_opt, acc_opt = zero_sync_softcap_linear_ce(
                    x_opt,
                    w_opt,
                    labels=labels,
                    logit_scale=0.19611613513818404,
                    softcap=20.0,
                    num_items_in_batch=num_items,
                    return_token_accuracy=True,
                )
            loss_opt.backward()

            atol = 1e-4 if dtype == torch.float32 else 2e-2
            rtol = 1e-4 if dtype == torch.float32 else 2e-2
            assert loss_opt.ndim == 0
            assert x_opt.grad.dtype == x_opt.dtype
            torch.testing.assert_close(loss_opt, loss_ref, atol=atol, rtol=rtol)
            torch.testing.assert_close(acc_opt, acc_ref, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=atol, rtol=rtol)
            if train_w:
                assert w_opt.grad is not None and w_opt.grad.dtype == w_opt.dtype
                torch.testing.assert_close(w_opt.grad, w_ref.grad, atol=atol, rtol=rtol)
            else:
                assert w_opt.grad is None

    # Empty shifted batch (seq_len == 1) must still populate zero weight grad for DDP/FSDP2 safety.
    h_empty = torch.randn(2, 1, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_empty = torch.randn(2048, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    l_empty = torch.randint(0, 2048, (2, 1), device=device, dtype=torch.long)
    loss_e, acc_e = zero_sync_softcap_linear_ce(
        h_empty, w_empty, labels=l_empty, softcap=20.0, return_token_accuracy=True
    )
    loss_e.backward()
    assert loss_e.item() == 0.0 and acc_e.item() == 0.0
    assert w_empty.grad is not None and torch.equal(w_empty.grad, torch.zeros_like(w_empty))

    # HAS_SOFTCAP=False with an all-(-inf) first BLOCK_V must stay finite (no (-inf) - (-inf) NaN).
    h_inf = torch.ones(1, 8, 64, device=device, dtype=torch.float32, requires_grad=True)
    w_inf = torch.randn(8192, 64, device=device, dtype=torch.float32) * 0.05
    w_inf[:4096] = float("-inf")
    t_inf = torch.randint(4096, 8192, (1, 8), device=device, dtype=torch.long)
    loss_inf, _ = zero_sync_softcap_linear_ce(h_inf, w_inf, labels=t_inf, softcap=None)
    assert torch.isfinite(loss_inf).item(), f"Expected finite loss with all-(-inf) first block, got {loss_inf.item()}"


def test_muse_glimmer_wave1_triton_kernels():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.manual_seed(7)

    # 1. Centered (1+w) sandwich RMSNorm + residual add at exact Muse-Glimmer-30B H=6656.
    for n_tokens in (512, 4096):
        x = torch.randn(1, n_tokens, 6656, device=device, dtype=torch.bfloat16)
        w = torch.randn(6656, device=device, dtype=torch.bfloat16) * 0.1
        res = torch.randn_like(x)
        grad = torch.randn_like(x)

        for train_w in (False, True):
            xe, xp = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
            we, wp = w.clone().requires_grad_(train_w), w.clone().requires_grad_(train_w)
            re, rp = res.clone().requires_grad_(True), res.clone().requires_grad_(True)
            ye = eager_muse_glimmer_rmsnorm(xe, we, 1e-8, offset=1.0, residual=re)
            yp = fused_muse_glimmer_rmsnorm(xp, wp, 1e-8, offset=1.0, residual=rp)
            ye.backward(grad)
            yp.backward(grad)
            torch.testing.assert_close(yp, ye, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(xp.grad, xe.grad, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(rp.grad, re.grad, atol=1e-3, rtol=1e-3)
            if train_w:
                torch.testing.assert_close(wp.grad, we.grad, atol=3e-2, rtol=3e-2)

    # 2. Fused weightless QK-Norm + q*3.87 + RoPE/NoPE at exact H_q=32, H_k=2, D=128.
    q = torch.randn(1, 512, 32, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 512, 2, 128, device=device, dtype=torch.bfloat16)
    angles = torch.randn(1, 512, 64, device=device, dtype=torch.bfloat16)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    goq = torch.randn(1, 32, 512, 128, device=device, dtype=torch.bfloat16)
    gok = torch.randn(1, 2, 512, 128, device=device, dtype=torch.bfloat16)
    for use_rope in (True, False):
        qe, ke = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        qp, kp = q.clone().requires_grad_(True), k.clone().requires_grad_(True)
        c_arg, s_arg = (cos, sin) if use_rope else (None, None)
        oqe, oke = eager_muse_glimmer_qk_norm_rope(qe, ke, c_arg, s_arg, eps=1e-5, q_scale=3.87)
        oqp, okp = fused_muse_glimmer_qk_norm_rope(qp, kp, c_arg, s_arg, eps=1e-5, q_scale=3.87)
        (oqe * goq).sum().add((oke * gok).sum()).backward()
        (oqp * goq).sum().add((okp * gok).sum()).backward()
        torch.testing.assert_close(oqp, oqe, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(okp, oke, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(qp.grad, qe.grad, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(kp.grad, ke.grad, atol=2e-2, rtol=2e-2)

    # 3. Fused attention output gate at exact width=4096.
    a = torch.randn(1, 512, 4096, device=device, dtype=torch.bfloat16)
    g = torch.randn(1, 512, 4096, device=device, dtype=torch.bfloat16)
    dout = torch.randn_like(a)
    ae, ge = a.clone().requires_grad_(True), g.clone().requires_grad_(True)
    ap, gp = a.clone().requires_grad_(True), g.clone().requires_grad_(True)
    eager_sigmoid_gate_mul(ae, ge).backward(dout)
    fused_sigmoid_gate_mul(ap, gp).backward(dout)
    torch.testing.assert_close(ap.grad, ae.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gp.grad, ge.grad, atol=2e-2, rtol=2e-2)


def _measure_fwd_bwd(fn, warmup: int, iters: int) -> tuple[float, float]:
    """Return ``(median_ms, peak_allocated_mib)`` for a forward+backward step, or raise OOM cleanly."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return statistics.median(times), peak_mib


def _bench_case(
    n_tokens: int,
    weight: torch.Tensor,
    hidden_size: int,
    vocab_size: int,
    output_multiplier: float,
    softcap: float,
    *,
    warmup: int,
    iters: int,
    train_w: bool,
) -> None:
    device = weight.device
    hidden = (torch.randn(1, n_tokens, hidden_size, device=device, dtype=torch.bfloat16) * 0.5).detach()
    labels = torch.randint(0, vocab_size, (1, n_tokens), device=device, dtype=torch.long)
    labels[:, : max(1, n_tokens // 16)] = -100
    shift_t = labels[..., 1:].reshape(-1)

    def run_eager() -> tuple[torch.Tensor, torch.Tensor]:
        if train_w:
            weight.grad = None
        x = hidden.detach().requires_grad_(True)
        logits = F.linear(x[..., :-1, :], weight) * output_multiplier
        logits = torch.tanh(logits.float() / softcap) * softcap
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), shift_t, ignore_index=-100)
        loss.backward()
        return loss.detach(), x.grad.detach()

    def run_liger() -> tuple[torch.Tensor, torch.Tensor]:
        assert LigerForCausalLMLoss is not None and unpack_cross_entropy_result is not None
        if train_w:
            weight.grad = None
        x = hidden.detach().requires_grad_(True)
        result = LigerForCausalLMLoss(
            hidden_states=x * output_multiplier,
            lm_head_weight=weight,
            labels=labels,
            hidden_size=hidden_size,
            final_logit_softcapping=softcap,
            return_token_accuracy=True,
        )
        loss, _, _, _ = unpack_cross_entropy_result(result)
        loss.backward()
        return loss.detach(), x.grad.detach()

    def run_triton() -> tuple[torch.Tensor, torch.Tensor]:
        if train_w:
            weight.grad = None
        x = hidden.detach().requires_grad_(True)
        loss, _ = zero_sync_softcap_linear_ce(
            x,
            weight,
            labels=labels,
            logit_scale=output_multiplier,
            softcap=softcap,
            return_token_accuracy=True,
        )
        loss.backward()
        return loss.detach(), x.grad.detach()

    eager_ms: float | None = None
    eager_mib: float | None = None
    eager_ref: tuple[torch.Tensor, torch.Tensor] | None = None
    try:
        eager_ms, eager_mib = _measure_fwd_bwd(run_eager, warmup=warmup, iters=iters)
        eager_ref = run_eager()
    except torch.OutOfMemoryError:
        if train_w:
            weight.grad = None
        gc.collect()
        torch.cuda.empty_cache()

    liger_ms: float | None = None
    liger_mib: float | None = None
    liger_ref: tuple[torch.Tensor, torch.Tensor] | None = None
    if LigerForCausalLMLoss is not None:
        try:
            liger_ms, liger_mib = _measure_fwd_bwd(run_liger, warmup=warmup, iters=iters)
            liger_ref = run_liger()
        except torch.OutOfMemoryError:
            if train_w:
                weight.grad = None
            gc.collect()
            torch.cuda.empty_cache()

    triton_ms, triton_mib = _measure_fwd_bwd(run_triton, warmup=warmup, iters=iters)
    triton_out = run_triton()

    ref = eager_ref if eager_ref is not None else liger_ref
    loss_diff_s = "N/A"
    dh_diff_s = "N/A"
    if ref is not None:
        loss_diff = float((triton_out[0] - ref[0]).abs().max().item())
        dh_diff = float((triton_out[1] - ref[1]).abs().max().item())
        assert loss_diff < 2e-2 and dh_diff < 2e-2, f"Parity mismatch at T={n_tokens}: loss={loss_diff}, dh={dh_diff}"
        loss_diff_s = f"{loss_diff:.2e}"
        dh_diff_s = f"{dh_diff:.2e}"
    if eager_ref is not None and liger_ref is not None:
        l_loss_diff = float((triton_out[0] - liger_ref[0]).abs().max().item())
        l_dh_diff = float((triton_out[1] - liger_ref[1]).abs().max().item())
        assert l_loss_diff < 2e-2 and l_dh_diff < 2e-2, (
            f"Liger parity mismatch at T={n_tokens}: loss={l_loss_diff}, dh={l_dh_diff}"
        )

    eager_ms_s = f"{eager_ms:.2f}" if eager_ms is not None else "OOM"
    eager_mib_s = f"{eager_mib:.1f}" if eager_mib is not None else "OOM"
    vs_eager_s = f"{eager_ms / max(triton_ms, 1e-6):.2f}x" if eager_ms is not None else "N/A"
    liger_ms_s = f"{liger_ms:.2f}" if liger_ms is not None else ("N/A" if LigerForCausalLMLoss is None else "OOM")
    liger_mib_s = f"{liger_mib:.1f}" if liger_mib is not None else ("N/A" if LigerForCausalLMLoss is None else "OOM")
    vs_liger_s = f"{liger_ms / max(triton_ms, 1e-6):.2f}x" if liger_ms is not None else "N/A"
    print(
        f"{n_tokens:>7} | {eager_ms_s:>9} | {liger_ms_s:>9} | {triton_ms:>9.2f} | "
        f"{vs_eager_s:>8} | {vs_liger_s:>8} | {eager_mib_s:>9} | {liger_mib_s:>9} | "
        f"{triton_mib:>10.1f} | {loss_diff_s:>9} | {dh_diff_s:>9}"
    )


def bench_muse_glimmer_softcap_ce(
    token_counts: tuple[int, ...] = (1024, 4096, 16384),
    *,
    warmup: int = 5,
    iters: int = 20,
    train_w: bool = False,
) -> None:
    """Measure eager, upstream Liger, and zero-sync Triton SoftcapLinearCE at exact Muse-Glimmer-30B shape."""
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.manual_seed(42)

    vocab_size = 202_048
    hidden_size = 6656
    output_multiplier = 0.19611613513818404
    softcap = 20.0
    weight = (torch.randn(vocab_size, hidden_size, device=device, dtype=torch.bfloat16) * 0.02).requires_grad_(train_w)

    gpu_name = torch.cuda.get_device_name(device)
    mode = "Full-SFT (train_w=True)" if train_w else "LoRA-SFT (train_w=False)"
    print(
        f"\n=== Muse-Glimmer-30B SoftcapLinearCE Benchmark ({gpu_name}, V={vocab_size}, H={hidden_size}, {mode}) ==="
    )
    print(
        f"{'T':>7} | {'Eager ms':>9} | {'Liger ms':>9} | {'Triton ms':>9} | "
        f"{'vs Eager':>8} | {'vs Liger':>8} | {'Eager MiB':>9} | {'Liger MiB':>9} | "
        f"{'Triton MiB':>10} | {'Loss d':>9} | {'dH max':>9}"
    )
    print("-" * 126)

    for n_tokens in token_counts:
        _bench_case(
            n_tokens,
            weight,
            hidden_size,
            vocab_size,
            output_multiplier,
            softcap,
            warmup=warmup,
            iters=iters,
            train_w=train_w,
        )
        gc.collect()
        torch.cuda.empty_cache()


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_opt", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "softcap_linear_ce_parity_lora_and_full_sft",
        test_softcap_linear_ce_parity_lora_and_full_sft,
    )
    record_check(
        checks,
        "softcap_linear_ce_all_ignored_and_zero_host_sync",
        test_softcap_linear_ce_all_ignored_and_zero_host_sync,
    )
    record_check(
        checks,
        "softcap_linear_ce_under_bf16_autocast_and_edge_cases",
        test_softcap_linear_ce_under_bf16_autocast_and_edge_cases,
    )
    record_check(
        checks,
        "muse_glimmer_wave1_triton_kernels",
        test_muse_glimmer_wave1_triton_kernels,
    )
    return {"checks": checks}


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    parser = argparse.ArgumentParser(description="Muse-Glimmer GPU kernel tests and benchmark.")
    parser.add_argument("--bench", action="store_true", help="Run Muse-Glimmer-30B SoftcapLinearCE speed & HBM bench.")
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1024, 4096, 16384], help="Sequence lengths for --bench."
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations for --bench.")
    parser.add_argument("--iters", type=int, default=20, help="Timed iterations for --bench.")
    parser.add_argument("--full-sft", action="store_true", help="Enable lm_head weight grad in --bench.")
    args = parser.parse_args()

    if args.bench:
        test_softcap_linear_ce_parity_lora_and_full_sft()
        test_softcap_linear_ce_all_ignored_and_zero_host_sync()
        test_softcap_linear_ce_under_bf16_autocast_and_edge_cases()
        test_muse_glimmer_wave1_triton_kernels()
        print("ALL MUSE-GLIMMER GPU KERNEL TESTS PASSED")
        bench_muse_glimmer_softcap_ce(tuple(args.tokens), warmup=args.warmup, iters=args.iters, train_w=args.full_sft)
    else:
        run()
