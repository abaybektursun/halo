"""Zero-sync chunked Triton linear cross-entropy with fp32 logit softcapping and vocabulary truncation.

Computes ``CE(softcap * tanh((h @ W[:V].T) / softcap), targets)`` without materializing a full ``[N, V]`` logits
tensor or issuing any host synchronization (no ``.item()`` calls). Backward gradients w.r.t. the chunk logits are
computed in-place in the forward pass and scaled in backward by the GPU-resident inverse denominator, keeping chunk
gradients O(1) for maximum bf16/fp16 precision at long context lengths.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only hosts without Triton still import this module and use the eager fallback.
    triton = None
    tl = None

# Target transient chunk budget (~1 GiB => 512M bf16 elements); capped at 1024 rows for n_tokens <= 1024
# (zero 1k regression) and 2048 rows for larger sequences (halves W DRAM reads on V >= 200k).
_CHUNK_BYTES = 1024 * 1024 * 1024
_MIN_CHUNK_ROWS = 128
_BASE_MAX_CHUNK_ROWS = 1024
_LARGE_MAX_CHUNK_ROWS = 2048


def _choose_chunk_rows(vocab_size: int, n_tokens: int, elem_size: int = 2) -> int:
    max_rows = _LARGE_MAX_CHUNK_ROWS if n_tokens > _BASE_MAX_CHUNK_ROWS else _BASE_MAX_CHUNK_ROWS
    rows = _CHUNK_BYTES // max(vocab_size * elem_size, 1)
    return max(_MIN_CHUNK_ROWS, min(max_rows, (rows // 64) * 64 or _MIN_CHUNK_ROWS))


@functools.lru_cache(maxsize=16)
def _device_num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _num_sms(device: torch.device) -> int:
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    return _device_num_sms(device_index)


if triton is not None:

    @triton.jit
    def _softcap_ce_row_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        correct_ptr,
        stride_row,
        n_rows,
        V,
        ignore_index,
        softcap,
        inv_softcap,
        HAS_SOFTCAP: tl.constexpr,
        NEEDS_GRAD: tl.constexpr,
        COMPUTE_ACCURACY: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid = tl.program_id(0)
        grid_size = tl.num_programs(0)
        for row in range(pid, n_rows, grid_size):
            row_ptr = logits_ptr + row.to(tl.int64) * stride_row
            target = tl.load(targets_ptr + row).to(tl.int64)

            if target == ignore_index:
                tl.store(loss_ptr + row, 0.0)
                if COMPUTE_ACCURACY:
                    tl.store(correct_ptr + row, 0)
                if NEEDS_GRAD:
                    zeros = tl.zeros([BLOCK_V], dtype=row_ptr.dtype.element_ty)
                    for off in range(0, V, BLOCK_V):
                        cols = off + tl.arange(0, BLOCK_V)
                        tl.store(row_ptr + cols, zeros, mask=cols < V)
            else:
                # Pass 1: online log-sum-exp, target logit y_val, and lowest-index argmax in fp32.
                m = tl.full([], float("-inf"), tl.float32)
                d = tl.full([], 0.0, tl.float32)
                y_val = tl.full([], 0.0, tl.float32)
                best_val = tl.full([], float("-inf"), tl.float32)
                best_idx = tl.full([], 0, tl.int32)
                for off in range(0, V, BLOCK_V):
                    cols = off + tl.arange(0, BLOCK_V)
                    mask = cols < V
                    x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    if HAS_SOFTCAP:
                        sig = tl.sigmoid(2.0 * x * inv_softcap)
                        z = softcap * (2.0 * sig - 1.0)
                    else:
                        z = x
                    z_masked = tl.where(mask, z, float("-inf"))
                    blk_max = tl.max(z_masked, axis=0)
                    if COMPUTE_ACCURACY:
                        blk_idx = tl.min(tl.where(z_masked == blk_max, cols, V), axis=0)
                        better = blk_max > best_val
                        best_idx = tl.where(better, blk_idx, best_idx)
                        best_val = tl.where(better, blk_max, best_val)
                    new_m = tl.maximum(m, blk_max)
                    d_scale = tl.where(m == new_m, 1.0, tl.exp(m - new_m))
                    z_exp = tl.where(mask & (z_masked != float("-inf")), tl.exp(z_masked - new_m), 0.0)
                    d = d * d_scale + tl.sum(z_exp, axis=0)
                    m = new_m
                    y_val += tl.sum(tl.where(mask & (cols.to(tl.int64) == target), z, 0.0), axis=0)

                lse = m + tl.log(d)
                tl.store(loss_ptr + row, lse - y_val)
                if COMPUTE_ACCURACY:
                    tl.store(correct_ptr + row, (best_idx.to(tl.int64) == target).to(tl.int32))

                if NEEDS_GRAD:
                    # Pass 2: overwrite logits_ptr in-place with unscaled dL/dx = (softmax(z) - 1_target) * (1 - tanh^2(x/s)).
                    for off in range(0, V, BLOCK_V):
                        cols = off + tl.arange(0, BLOCK_V)
                        mask = cols < V
                        x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                        if HAS_SOFTCAP:
                            sig = tl.sigmoid(2.0 * x * inv_softcap)
                            z = softcap * (2.0 * sig - 1.0)
                            dsoftcap = 4.0 * sig * (1.0 - sig)
                        else:
                            z = x
                            dsoftcap = 1.0
                        prob = tl.exp(z - lse)
                        dz = prob - tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
                        dx = dz * dsoftcap
                        tl.store(row_ptr + cols, dx.to(row_ptr.dtype.element_ty), mask=mask)


class _SoftcapLinearCEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        inv_denom: torch.Tensor,
        valid_count: torch.Tensor | None,
        logit_scale: float | None,
        softcap: float | None,
        vocab_size: int | None,
        ignore_index: int,
        return_token_accuracy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(hidden.device.type, enabled=False):
            n_tokens, hidden_dim = hidden.shape
            full_vocab = weight.shape[0]
            w_eff = weight if vocab_size is None else weight[:vocab_size]
            eff_vocab = w_eff.shape[0]
            if w_eff.dtype != hidden.dtype:
                w_eff = w_eff.to(hidden.dtype)
            elif w_eff.numel() > 0 and min(w_eff.stride()) != 1:
                w_eff = w_eff.contiguous()

            need_h_grad = ctx.needs_input_grad[0]
            need_w_grad = ctx.needs_input_grad[1]
            needs_grad = need_h_grad or need_w_grad

            grad_h = torch.empty_like(hidden) if need_h_grad else None
            grad_w_fp32 = (
                torch.zeros((eff_vocab, hidden_dim), device=hidden.device, dtype=torch.float32)
                if need_w_grad
                else None
            )
            loss_rows = torch.empty((n_tokens,), device=hidden.device, dtype=torch.float32)
            correct_rows = (
                torch.empty((n_tokens,), device=hidden.device, dtype=torch.int32)
                if return_token_accuracy
                else torch.empty((1,), device=hidden.device, dtype=torch.int32)
            )

            has_logit_scale = logit_scale is not None and logit_scale != 1.0
            scale_val = float(logit_scale) if has_logit_scale else 1.0
            has_softcap = softcap is not None
            cap_val = float(softcap) if has_softcap else 1.0
            inv_cap = 1.0 / cap_val
            block_v = min(4096, max(256, triton.next_power_of_2(eff_vocab)))
            chunk_rows = _choose_chunk_rows(eff_vocab, n_tokens, hidden.element_size())
            buf_rows = min(n_tokens, chunk_rows)
            logits_buf = torch.empty((buf_rows, eff_vocab), device=hidden.device, dtype=hidden.dtype)
            num_sms = _num_sms(hidden.device)

            for start in range(0, n_tokens, chunk_rows):
                end = min(start + chunk_rows, n_tokens)
                m_rows = end - start
                h_chunk = hidden[start:end]
                h_in = h_chunk * scale_val if has_logit_scale else h_chunk
                l_view = logits_buf[:m_rows]
                torch.mm(h_in, w_eff.t(), out=l_view)
                _softcap_ce_row_kernel[(min(m_rows, 4 * num_sms),)](
                    l_view,
                    targets[start:end],
                    loss_rows[start:end],
                    correct_rows[start:end] if return_token_accuracy else correct_rows,
                    l_view.stride(0),
                    m_rows,
                    eff_vocab,
                    ignore_index,
                    cap_val,
                    inv_cap,
                    HAS_SOFTCAP=has_softcap,
                    NEEDS_GRAD=needs_grad,
                    COMPUTE_ACCURACY=return_token_accuracy,
                    BLOCK_V=block_v,
                    num_warps=8,
                )
                if need_h_grad:
                    torch.mm(l_view, w_eff, out=grad_h[start:end])
                if need_w_grad:
                    mm_fp32(l_view.t(), h_in, out=grad_w_fp32)

            loss = loss_rows.sum() * inv_denom
            if return_token_accuracy:
                if valid_count is None:
                    valid_count = (targets != ignore_index).sum(dtype=torch.float32)
                token_accuracy = correct_rows.sum(dtype=torch.float32) / valid_count.clamp_min(1.0)
            else:
                token_accuracy = hidden.new_zeros((), dtype=torch.float32)

            ctx.save_for_backward(grad_h, grad_w_fp32, inv_denom)
            ctx.logit_scale = scale_val if has_logit_scale else None
            ctx.weight_dtype = weight.dtype
            ctx.full_vocab = full_vocab
            ctx.eff_vocab = eff_vocab
            return loss, token_accuracy.detach()

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor):
        grad_h, grad_w_fp32, inv_denom = ctx.saved_tensors
        with torch.autocast(inv_denom.device.type, enabled=False):
            scale = grad_loss.float() * inv_denom
            h_scale = scale * ctx.logit_scale if ctx.logit_scale is not None else scale
            out_h = None if grad_h is None else (grad_h * h_scale).to(grad_h.dtype)
            out_w = None
            if grad_w_fp32 is not None:
                grad_w_eff = (grad_w_fp32 * scale).to(ctx.weight_dtype)
                if ctx.eff_vocab < ctx.full_vocab:
                    out_w = grad_w_eff.new_zeros((ctx.full_vocab, grad_w_eff.shape[1]))
                    out_w[: ctx.eff_vocab] = grad_w_eff
                else:
                    out_w = grad_w_eff
            return out_h, out_w, None, None, None, None, None, None, None, None


def _eager_chunked_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    inv_denom: torch.Tensor,
    valid_count: torch.Tensor | None,
    logit_scale: float | None,
    softcap: float | None,
    vocab_size: int | None,
    ignore_index: int,
    return_token_accuracy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact pure-PyTorch chunked fallback for CPU or environments without Triton."""
    w_eff = weight if vocab_size is None else weight[:vocab_size]
    if w_eff.dtype != hidden.dtype:
        w_eff = w_eff.to(hidden.dtype)
    has_logit_scale = logit_scale is not None and logit_scale != 1.0
    scale_val = float(logit_scale) if has_logit_scale else 1.0
    chunk_rows = _choose_chunk_rows(w_eff.shape[0], hidden.shape[0], elem_size=4)
    loss_sum = hidden.new_zeros((), dtype=torch.float32)
    correct_sum = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], chunk_rows):
        end = min(start + chunk_rows, hidden.shape[0])
        h_chunk = hidden[start:end]
        if has_logit_scale:
            h_chunk = h_chunk * scale_val
        logits = torch.matmul(h_chunk, w_eff.t()).float()
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        tgt = targets[start:end]
        loss_sum = loss_sum + F.cross_entropy(logits, tgt, ignore_index=ignore_index, reduction="sum")
        if return_token_accuracy:
            with torch.no_grad():
                mask = tgt != ignore_index
                correct_sum = correct_sum + ((logits.argmax(dim=-1) == tgt) & mask).sum(dtype=torch.float32)
    loss = loss_sum * inv_denom
    if not return_token_accuracy:
        return loss, None
    if valid_count is None:
        valid_count = (targets != ignore_index).sum(dtype=torch.float32)
    return loss, (correct_sum / valid_count.clamp_min(1.0)).detach()


def zero_sync_softcap_linear_ce(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    return_token_accuracy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused linear cross-entropy with optional logit scaling, fp32 tanh softcap, and vocabulary truncation.

    Accepts either unshifted ``labels`` (predicting ``labels[..., 1:]`` from ``hidden_states[..., :-1, :]``) or
    pre-shifted ``shift_labels`` aligned 1-to-1 with ``hidden_states``.
    """
    if softcap is not None and softcap <= 0:
        raise ValueError(f"softcap must be positive when set, got {softcap}")
    if shift_labels is None:
        if labels is None:
            raise ValueError("zero_sync_softcap_linear_ce requires either labels or shift_labels")
        shift_hidden = hidden_states[..., :-1, :].contiguous()
        shift_targets = labels[..., 1:].contiguous()
    else:
        shift_hidden = hidden_states.contiguous()
        shift_targets = shift_labels.contiguous()

    hidden_dim = shift_hidden.shape[-1]
    if lm_head_weight.ndim != 2 or lm_head_weight.shape[1] != hidden_dim:
        raise ValueError(
            f"zero_sync_softcap_linear_ce hidden_dim mismatch: hidden_states has last dim {hidden_dim}, "
            f"but lm_head_weight has shape {tuple(lm_head_weight.shape)}."
        )
    if vocab_size is not None and (vocab_size <= 0 or vocab_size > lm_head_weight.shape[0]):
        raise ValueError(
            f"zero_sync_softcap_linear_ce invalid vocab_size={vocab_size} for lm_head_weight with "
            f"{lm_head_weight.shape[0]} rows."
        )
    flat_hidden = shift_hidden.reshape(-1, hidden_dim)
    flat_targets = shift_targets.reshape(-1).to(dtype=torch.long, device=flat_hidden.device)
    if flat_hidden.shape[0] != flat_targets.shape[0]:
        raise ValueError(
            f"zero_sync_softcap_linear_ce token count mismatch: hidden_states has {flat_hidden.shape[0]} "
            f"rows after shifting/flattening, but targets has {flat_targets.shape[0]} elements."
        )

    if flat_hidden.shape[0] == 0:
        # Touch lm_head_weight in O(1) so DDP/FSDP2 still sees a zero gradient when a rank gets an empty batch.
        zero = (flat_hidden.sum().float() + lm_head_weight[:1, :1].sum().float()) * 0.0
        return zero, (zero.detach() if return_token_accuracy else None)

    valid_count: torch.Tensor | None = None
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=flat_hidden.device, dtype=torch.float32).reshape(())
            if isinstance(num_items_in_batch, torch.Tensor)
            else torch.tensor(float(num_items_in_batch), device=flat_hidden.device, dtype=torch.float32)
        )
    else:
        valid_count = (flat_targets != ignore_index).sum(dtype=torch.float32)
        denom = valid_count
    inv_denom = 1.0 / denom.clamp_min(1.0)

    if triton is not None and flat_hidden.is_cuda:
        loss, acc = _SoftcapLinearCEFunction.apply(
            flat_hidden,
            lm_head_weight,
            flat_targets,
            inv_denom,
            valid_count,
            logit_scale,
            softcap,
            vocab_size,
            ignore_index,
            return_token_accuracy,
        )
        return loss, (acc if return_token_accuracy else None)

    return _eager_chunked_softcap_ce(
        flat_hidden,
        lm_head_weight,
        flat_targets,
        inv_denom,
        valid_count,
        logit_scale,
        softcap,
        vocab_size,
        ignore_index,
        return_token_accuracy,
    )
