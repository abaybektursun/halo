"""Zero-sync chunked Triton fused linear + softcapped cross-entropy with in-register token accuracy.

Computes ``CE(softcap * tanh((hidden @ W[:V].T + bias[:V]) / softcap), targets)`` without materializing a
``[T, V]`` logits plane or issuing any ``.item()`` host sync. Supports frozen LoRA heads (skipping the ``dW`` GEMM)
and trainable Full-SFT heads (fp32-accumulated ``dW`` via :func:`mm_fp32`)."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import mm_fp32


@functools.lru_cache(maxsize=16)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit(do_not_specialize=["n_rows"])
def _softcap_ce_row_kernel(
    logits_ptr, targets_ptr, loss_ptr, correct_ptr, dlogits_ptr,
    n_rows, vocab_size, stride_l, stride_dl, softcap, inv_softcap, ignore_index,
    HAS_SOFTCAP: tl.constexpr, COMPUTE_ACC: tl.constexpr, COMPUTE_GRAD: tl.constexpr, BLOCK_V: tl.constexpr,
):  # fmt: skip
    """Persistent-CTA per-row online softmax + fast sigmoid-tanh softcap + analytical backward written in place."""
    pid = tl.program_id(0)
    grid_size = tl.num_programs(0)
    for row in range(pid, n_rows, grid_size):
        row_i64 = row.to(tl.int64)
        y = tl.load(targets_ptr + row_i64).to(tl.int64)
        l_base, dl_base = logits_ptr + row_i64 * stride_l, dlogits_ptr + row_i64 * stride_dl

        if y == ignore_index:
            tl.store(loss_ptr + row_i64, 0.0)
            if COMPUTE_ACC:
                tl.store(correct_ptr + row_i64, 0.0)
            if COMPUTE_GRAD:
                zeros = tl.zeros([BLOCK_V], dtype=tl.float32).to(dlogits_ptr.dtype.element_ty)
                for v0 in range(0, vocab_size, BLOCK_V):
                    offs = v0 + tl.arange(0, BLOCK_V)
                    tl.store(dl_base + offs, zeros, mask=offs < vocab_size)
        else:
            # Pass 1: online max, sum_exp, target logit, and exact first-index argmax (matching torch.argmax).
            m, s_exp, y_val, best_idx = -float("inf"), 0.0, 0.0, y * 0
            for v0 in range(0, vocab_size, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                mask = offs < vocab_size
                z = tl.load(l_base + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    sig = tl.sigmoid(2.0 * z * inv_softcap)
                    sc = softcap * (2.0 * sig - 1.0)
                else:
                    sc = z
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
            tl.store(loss_ptr + row_i64, lse - y_val)
            if COMPUTE_ACC:
                tl.store(correct_ptr + row_i64, tl.where(best_idx == y, 1.0, 0.0))

            if COMPUTE_GRAD:
                # Pass 2: dZ = (softmax(S) - e_y) * (1 - tanh(Z / softcap)^2), overwriting l_base in place.
                for v0 in range(0, vocab_size, BLOCK_V):
                    offs = v0 + tl.arange(0, BLOCK_V)
                    mask = offs < vocab_size
                    z = tl.load(l_base + offs, mask=mask, other=0.0).to(tl.float32)
                    if HAS_SOFTCAP:
                        sig = tl.sigmoid(2.0 * z * inv_softcap)
                        t = 2.0 * sig - 1.0
                        dz = (tl.exp(softcap * t - lse) - tl.where(offs == y, 1.0, 0.0)) * (4.0 * sig * (1.0 - sig))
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
        with torch.autocast(hidden.device.type, enabled=False):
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
            denom = _resolve_denom(n_valid, num_items_in_batch, device).reshape(())

            d_hidden = torch.empty_like(hidden) if req_h else None
            d_weight = torch.zeros_like(weight, dtype=torch.float32) if req_w else None
            d_bias = torch.zeros_like(bias_c, dtype=torch.float32) if req_b else None

            buf_rows = min(chunk_size, n_tokens)
            logits_buf = torch.empty((buf_rows, vocab_size), device=device, dtype=dtype)
            loss_rows = torch.empty((n_tokens,), device=device, dtype=torch.float32)
            correct_rows = (
                torch.empty((n_tokens,), device=device, dtype=torch.float32) if return_token_accuracy else loss_rows
            )

            has_softcap = softcap is not None
            cap_val = float(softcap) if has_softcap else 1.0
            inv_cap = (1.0 / cap_val) if has_softcap else 1.0
            block_v = min(4096, max(128, triton.next_power_of_2(vocab_size)))
            num_sms = _num_sms(device.index if device.index is not None else torch.cuda.current_device())

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                n = end - start
                h_c, l_view = hidden[start:end], logits_buf[:n]
                torch.mm(h_c, w_gemm.t(), out=l_view)
                if b_gemm is not None:
                    l_view.add_(b_gemm)
                grid_size = min(n, 4 * num_sms)
                _softcap_ce_row_kernel[(grid_size,)](
                    l_view, targets[start:end], loss_rows[start:end], correct_rows[start:end], l_view,
                    n, vocab_size, l_view.stride(0), l_view.stride(0), cap_val, inv_cap, ignore_index,
                    HAS_SOFTCAP=has_softcap, COMPUTE_ACC=return_token_accuracy, COMPUTE_GRAD=compute_grad,
                    BLOCK_V=block_v, num_warps=8,
                )  # fmt: skip
                if d_hidden is not None:
                    torch.mm(l_view, w_gemm, out=d_hidden[start:end])
                if d_weight is not None:
                    mm_fp32(l_view.t(), h_c, out=d_weight)
                if d_bias is not None:
                    d_bias.add_(l_view.sum(dim=0, dtype=torch.float32))

            loss = loss_rows.sum() / denom
            token_accuracy = (
                correct_rows.sum() / n_valid.clamp_min(1.0)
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
        with torch.autocast(grad_loss.device.type, enabled=False):
            g_out = grad_loss.float().reshape(())
            scale_h = g_out / denom.reshape(())
            gh = d_hidden.mul(scale_h).to(d_hidden.dtype) if req_h else None
            gw = d_weight.mul(g_out).to(d_weight.dtype) if req_w else None
            gb = d_bias.mul(g_out).to(d_bias.dtype) if req_b else None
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
    chunk_size: int | None = None,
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
    if bias is not None and bias.shape[0] != weight.shape[0]:
        raise ValueError(f"bias len {bias.shape[0]} != weight out_features {weight.shape[0]}")

    if targets_1d.numel() == 0:
        zero = hidden_2d.sum().float() * 0.0
        if weight.requires_grad:
            zero = zero + weight[:1, :1].sum().float() * 0.0
        if bias is not None and bias.requires_grad:
            zero = zero + bias[:1].sum().float() * 0.0
        return (zero, torch.zeros((), device=hidden.device, dtype=torch.float32)) if return_token_accuracy else zero

    if not hidden_2d.is_cuda:
        loss, acc = _eager_softcap_linear_ce(
            hidden_2d, weight, targets_1d, bias, softcap, ignore_index, num_items_in_batch, return_token_accuracy
        )
        return (loss, acc) if return_token_accuracy else loss

    if chunk_size is None:
        resolved_chunk_size = 1024 if hidden_2d.shape[0] <= 1024 else 2048
    elif chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    else:
        resolved_chunk_size = chunk_size

    loss, acc = _ZeroSyncSoftcapLinearCE.apply(
        hidden_2d,
        weight,
        targets_1d,
        bias,
        softcap,
        ignore_index,
        num_items_in_batch,
        resolved_chunk_size,
        return_token_accuracy,
    )
    return (loss, acc) if return_token_accuracy else loss
