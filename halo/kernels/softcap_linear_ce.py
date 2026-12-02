"""Zero-sync chunked Triton fused linear + softcapped cross-entropy with in-register token accuracy.

Computes ``CE(softcap * tanh((hidden @ W[:V].T + bias[:V]) / softcap), targets)`` without materializing a
``[T, V]`` logits plane or issuing any ``.item()`` host sync. Supports frozen LoRA heads (skipping the ``dW`` GEMM)
and trainable Full-SFT heads (fp32-accumulated ``dW`` via :func:`mm_fp32`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh as _tl_tanh

from halo.kernels.fp32_matmul import mm_fp32


@triton.jit(do_not_specialize=["n_rows"])
def _softcap_ce_row_kernel(
    logits_ptr, targets_ptr, loss_ptr, correct_ptr, dlogits_ptr,
    n_rows, vocab_size, stride_l, stride_dl, softcap, inv_softcap, ignore_index,
    HAS_SOFTCAP: tl.constexpr, COMPUTE_ACC: tl.constexpr, COMPUTE_GRAD: tl.constexpr, BLOCK_V: tl.constexpr,
):  # fmt: skip
    """Per-row online softmax + optional softcap + analytical backward written in place to ``dlogits_ptr``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    y = tl.load(targets_ptr + row).to(tl.int64)
    l_base, dl_base = logits_ptr + row * stride_l, dlogits_ptr + row * stride_dl

    if y == ignore_index:
        tl.store(loss_ptr + row, 0.0)
        if COMPUTE_ACC:
            tl.store(correct_ptr + row, 0.0)
        if COMPUTE_GRAD:
            zeros = tl.zeros([BLOCK_V], dtype=tl.float32).to(dlogits_ptr.dtype.element_ty)
            for v0 in range(0, vocab_size, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                tl.store(dl_base + offs, zeros, mask=offs < vocab_size)
        return

    # Pass 1: online max, sum_exp, target logit, and exact first-index argmax (matching torch.argmax).
    m, s_exp, y_val, best_idx = -float("inf"), 0.0, 0.0, y * 0
    for v0 in range(0, vocab_size, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < vocab_size
        z = tl.load(l_base + offs, mask=mask, other=0.0).to(tl.float32)
        sc = softcap * _tl_tanh(z * inv_softcap) if HAS_SOFTCAP else z
        sc_masked = tl.where(mask, sc, -float("inf"))
        blk_m = tl.max(sc_masked, axis=0)
        if COMPUTE_ACC:
            blk_arg = tl.min(tl.where((sc_masked == blk_m) & mask, offs, vocab_size), axis=0).to(tl.int64)
            best_idx = tl.where(blk_m > m, blk_arg, best_idx)
        new_m = tl.maximum(m, blk_m)
        s_exp = s_exp * tl.exp(m - new_m) + tl.sum(tl.where(mask, tl.exp(sc_masked - new_m), 0.0), axis=0)
        m = new_m
        y_val += tl.sum(tl.where((offs == y) & mask, sc, 0.0), axis=0)

    lse = m + tl.log(s_exp)
    tl.store(loss_ptr + row, lse - y_val)
    if COMPUTE_ACC:
        tl.store(correct_ptr + row, tl.where(best_idx == y, 1.0, 0.0))

    if not COMPUTE_GRAD:
        return

    # Pass 2: dZ = (softmax(S) - e_y) * (1 - tanh(Z / softcap)^2), overwriting l_base in place.
    for v0 in range(0, vocab_size, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < vocab_size
        z = tl.load(l_base + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = _tl_tanh(z * inv_softcap)
            dz = (tl.exp(softcap * t - lse) - tl.where(offs == y, 1.0, 0.0)) * (1.0 - t * t)
        else:
            dz = tl.exp(z - lse) - tl.where(offs == y, 1.0, 0.0)
        tl.store(dl_base + offs, dz.to(dlogits_ptr.dtype.element_ty), mask=mask)


def _resolve_denom(
    n_valid: torch.Tensor, num_items_in_batch: torch.Tensor | int | None, device: torch.device
) -> torch.Tensor:
    """Zero-sync GPU scalar denominator: ``num_items_in_batch`` if given, else ``max(n_valid, 1)``."""
    if num_items_in_batch is None:
        return n_valid.clamp_min(1.0)
    if isinstance(num_items_in_batch, torch.Tensor):
        return num_items_in_batch.to(device=device, dtype=torch.float32).reshape(()).clamp_min(1.0)
    return torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32).clamp_min(1.0)


def _eager_softcap_linear_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None,
    softcap: float | None,
    ignore_index: int,
    num_items_in_batch: torch.Tensor | int | None,
    return_token_accuracy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact fp32 PyTorch fallback for CPU tests."""
    logits = F.linear(hidden, weight.to(hidden.dtype), None if bias is None else bias.to(hidden.dtype)).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    valid = targets != ignore_index
    n_valid = valid.sum().to(torch.float32)
    loss = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum") / _resolve_denom(
        n_valid, num_items_in_batch, hidden.device
    )
    if not return_token_accuracy:
        return loss, None
    with torch.no_grad():
        acc = ((logits.argmax(dim=-1) == targets) & valid).sum().to(torch.float32) / n_valid.clamp_min(1.0)
    return loss, acc


class _ZeroSyncSoftcapLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        targets,
        bias,
        softcap,
        ignore_index,
        num_items_in_batch,
        chunk_size,
        return_token_accuracy,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            hidden, weight = hidden.contiguous(), weight.contiguous()
            targets = targets.contiguous().to(torch.int64)
            bias_c = None if bias is None else bias.contiguous()

            n_tokens, vocab_size = hidden.shape[0], weight.shape[0]
            device, dtype = hidden.device, hidden.dtype
            w_gemm = weight if weight.dtype == dtype else weight.to(dtype)
            b_gemm = None if bias_c is None else (bias_c if bias_c.dtype == dtype else bias_c.to(dtype))

            req_h, req_w, _, req_b = ctx.needs_input_grad[:4]
            req_b = bool(req_b and bias_c is not None)
            compute_grad = bool(req_h or req_w or req_b)

            n_valid = (targets != ignore_index).sum().to(torch.float32)
            denom = _resolve_denom(n_valid, num_items_in_batch, device)

            d_hidden = torch.empty_like(hidden) if req_h else None
            d_weight = torch.zeros_like(weight, dtype=torch.float32) if req_w else None
            d_bias = torch.zeros_like(bias_c, dtype=torch.float32) if req_b else None

            buf_rows = min(chunk_size, n_tokens)
            logits_buf = torch.empty((buf_rows, vocab_size), device=device, dtype=dtype)
            loss_buf = torch.empty((buf_rows,), device=device, dtype=torch.float32)
            correct_buf = (
                torch.empty((buf_rows,), device=device, dtype=torch.float32) if return_token_accuracy else loss_buf
            )
            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            total_correct = torch.zeros((), device=device, dtype=torch.float32)

            has_softcap = softcap is not None
            cap_val = float(softcap) if has_softcap else 1.0
            inv_cap = (1.0 / cap_val) if has_softcap else 1.0
            block_v = min(4096, max(128, triton.next_power_of_2(vocab_size)))

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                n = end - start
                h_c, l_view = hidden[start:end], logits_buf[:n]
                torch.mm(h_c, w_gemm.t(), out=l_view)
                if b_gemm is not None:
                    l_view.add_(b_gemm)
                _softcap_ce_row_kernel[(n,)](
                    l_view, targets[start:end], loss_buf[:n], correct_buf[:n], l_view,
                    n, vocab_size, l_view.stride(0), l_view.stride(0), cap_val, inv_cap, ignore_index,
                    HAS_SOFTCAP=has_softcap, COMPUTE_ACC=return_token_accuracy, COMPUTE_GRAD=compute_grad,
                    BLOCK_V=block_v,
                )  # fmt: skip
                total_loss.add_(loss_buf[:n].sum())
                if return_token_accuracy:
                    total_correct.add_(correct_buf[:n].sum())
                if d_hidden is not None:
                    torch.mm(l_view, w_gemm, out=d_hidden[start:end])
                if d_weight is not None:
                    mm_fp32(l_view.t(), h_c, out=d_weight)
                if d_bias is not None:
                    d_bias.add_(l_view.float().sum(dim=0))

            loss = total_loss / denom
            token_accuracy = (
                total_correct / n_valid.clamp_min(1.0)
                if return_token_accuracy
                else torch.empty(0, device=device, dtype=torch.float32)
            )
            if d_weight is not None:
                d_weight = d_weight.div_(denom).to(weight.dtype)
            if d_bias is not None:
                d_bias = d_bias.div_(denom).to(bias_c.dtype)

        empty = hidden.new_empty(0)
        ctx.save_for_backward(
            d_hidden if d_hidden is not None else empty,
            d_weight if d_weight is not None else empty,
            d_bias if d_bias is not None else empty,
            denom,
        )
        ctx.flags = (req_h, req_w, req_b)
        ctx.mark_non_differentiable(token_accuracy)
        return loss, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor):
        d_hidden, d_weight, d_bias, denom = ctx.saved_tensors
        req_h, req_w, req_b = ctx.flags
        with torch.amp.autocast("cuda", enabled=False):
            g_out = grad_loss.float()
            gh = (d_hidden.float() * (g_out / denom)).to(d_hidden.dtype) if req_h else None
            gw = d_weight.mul_(g_out.to(d_weight.dtype)) if req_w else None
            gb = d_bias.mul_(g_out.to(d_bias.dtype)) if req_b else None
        return gh, gw, None, gb, None, None, None, None, None


def zero_sync_softcap_linear_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    chunk_size: int = 1024,
    return_token_accuracy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Chunked fused linear + optional logit softcap + cross-entropy with zero host syncs."""
    if softcap is not None and softcap <= 0:
        raise ValueError(f"softcap must be positive, got {softcap}")
    if vocab_size is not None and vocab_size < weight.shape[0]:
        weight = weight[:vocab_size]
        if bias is not None:
            bias = bias[:vocab_size]

    hidden_2d, targets_1d = hidden.reshape(-1, hidden.shape[-1]), targets.reshape(-1)
    if hidden_2d.shape[0] != targets_1d.shape[0]:
        raise ValueError(f"hidden rows {hidden_2d.shape[0]} != targets count {targets_1d.shape[0]}")
    if hidden_2d.shape[1] != weight.shape[1]:
        raise ValueError(f"hidden dim {hidden_2d.shape[1]} != weight in_features {weight.shape[1]}")

    if targets_1d.numel() == 0:
        zero = hidden_2d.sum().float() * 0.0
        return (zero, torch.zeros((), device=hidden.device, dtype=torch.float32)) if return_token_accuracy else zero

    if not hidden_2d.is_cuda:
        loss, acc = _eager_softcap_linear_ce(
            hidden_2d, weight, targets_1d, bias, softcap, ignore_index, num_items_in_batch, return_token_accuracy
        )
        return (loss, acc) if return_token_accuracy else loss

    loss, acc = _ZeroSyncSoftcapLinearCE.apply(
        hidden_2d,
        weight,
        targets_1d,
        bias,
        softcap,
        ignore_index,
        num_items_in_batch,
        chunk_size,
        return_token_accuracy,
    )
    return (loss, acc) if return_token_accuracy else loss
