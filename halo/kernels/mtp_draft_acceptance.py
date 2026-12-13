"""Fused zero-spill Triton MTP draft-acceptance metrics kernel,
default-on via ``HALO_FUSED_MTP_DRAFT_ACCEPTANCE`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

import torch

from halo.kernels.fused_profile import fused_kernel_enabled
from halo.kernels.logprobs import at_least_fp32

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

__all__ = [
    "can_use_triton_mtp_draft_acceptance",
    "eager_mtp_draft_acceptance",
    "fused_mtp_draft_acceptance",
    "fused_mtp_draft_acceptance_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_INDEX_DTYPES = (torch.int64, torch.int32)


def fused_mtp_draft_acceptance_enabled() -> bool:
    """Return whether the fused Triton MTP draft-acceptance kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_MTP_DRAFT_ACCEPTANCE", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def eager_mtp_draft_acceptance(
    logits_target: torch.Tensor,
    logits_draft: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact fp32-promoted reference for per-position MTP draft acceptance metrics.

    Returns:
        ``(accepted_prob, top1_target_prob, top1_exact)`` with shapes ``(M,)``, ``(M,)``, ``(M,)``
        and dtypes ``(float32/float64, float32/float64, bool)``.
    """
    p = torch.softmax(at_least_fp32(logits_target), dim=-1)
    q = torch.softmax(at_least_fp32(logits_draft), dim=-1)
    drafted = q.argmax(dim=-1, keepdim=True)
    accepted_prob = torch.minimum(p, q).sum(dim=-1)
    top1_target_prob = p.gather(-1, drafted).squeeze(-1)
    top1_exact = drafted.squeeze(-1) == target_ids
    return accepted_prob, top1_target_prob, top1_exact


def can_use_triton_mtp_draft_acceptance(
    logits_target: torch.Tensor,
    logits_draft: torch.Tensor,
    target_ids: torch.Tensor,
) -> bool:
    """Return True when the fused Triton MTP draft-acceptance kernel can handle the given tensors."""
    if not (
        _HAS_TRITON
        and fused_mtp_draft_acceptance_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(logits_target)
        and _is_plain_cuda_tensor(logits_draft)
        and _is_plain_cuda_tensor(target_ids)
    ):
        return False
    if not (logits_target.device == logits_draft.device == target_ids.device):
        return False
    if not (
        logits_target.dtype in _TRITON_DTYPES
        and logits_draft.dtype in _TRITON_DTYPES
        and target_ids.dtype in _INDEX_DTYPES
    ):
        return False
    if not (
        logits_target.dim() == 2
        and logits_draft.shape == logits_target.shape
        and target_ids.dim() == 1
        and target_ids.shape[0] == logits_target.shape[0]
        and logits_target.numel() > 0
        and logits_target.shape[-1] > 0
    ):
        return False
    return not (torch.is_grad_enabled() and (logits_target.requires_grad or logits_draft.requires_grad))


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "V"])
    def _mtp_acceptance_kernel(
        lt_ptr,
        ld_ptr,
        target_ids_ptr,
        out_accepted_ptr,
        out_top1_prob_ptr,
        out_top1_exact_ptr,
        M,
        V,
        BLOCK_V: tl.constexpr,
        stride_tm,
        stride_tv,
        stride_dm,
        stride_dv,
        stride_tid,
    ):
        m = tl.program_id(0).to(tl.int64)
        row_t = m * stride_tm
        row_d = m * stride_dm

        m_p = -float("inf")
        l_p = 0.0
        m_q = -float("inf")
        l_q = 0.0
        best_q_val = -float("inf")
        best_q_idx = tl.full((), 0, tl.int32)

        for v0 in range(0, V, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            v_i64 = v_offs.to(tl.int64)
            a = tl.load(
                lt_ptr + row_t + v_i64 * stride_tv,
                mask=v_mask,
                other=-float("inf"),
                eviction_policy="evict_last",
            ).to(tl.float32)
            b = tl.load(
                ld_ptr + row_d + v_i64 * stride_dv,
                mask=v_mask,
                other=-float("inf"),
                eviction_policy="evict_last",
            ).to(tl.float32)

            a_max = tl.max(a, axis=0)
            new_mp = tl.maximum(m_p, a_max)
            l_p = l_p * tl.exp(m_p - new_mp) + tl.sum(tl.exp(a - new_mp), axis=0)
            m_p = new_mp

            b_max = tl.max(b, axis=0)
            new_mq = tl.maximum(m_q, b_max)
            l_q = l_q * tl.exp(m_q - new_mq) + tl.sum(tl.exp(b - new_mq), axis=0)
            m_q = new_mq

            if b_max > best_q_val:
                b_argmax_local = tl.argmax(b, axis=0)
                best_q_idx = (v0 + b_argmax_local).to(tl.int32)
                best_q_val = b_max

        lse_p = m_p + tl.log(l_p)
        lse_q = m_q + tl.log(l_q)

        overlap = 0.0
        for v0 in range(0, V, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            v_i64 = v_offs.to(tl.int64)
            a = tl.load(
                lt_ptr + row_t + v_i64 * stride_tv,
                mask=v_mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            b = tl.load(
                ld_ptr + row_d + v_i64 * stride_dv,
                mask=v_mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            p = tl.exp(a - lse_p)
            q = tl.exp(b - lse_q)
            overlap += tl.sum(tl.minimum(p, q), axis=0)

        best_idx_i64 = best_q_idx.to(tl.int64)
        a_at_draft = tl.load(lt_ptr + row_t + best_idx_i64 * stride_tv).to(tl.float32)
        top1_prob = tl.exp(a_at_draft - lse_p)
        gold_id = tl.load(target_ids_ptr + m * stride_tid).to(tl.int64)
        is_exact = best_idx_i64 == gold_id

        tl.store(out_accepted_ptr + m, overlap)
        tl.store(out_top1_prob_ptr + m, top1_prob)
        tl.store(out_top1_exact_ptr + m, is_exact)


def _launch_triton_mtp_draft_acceptance(
    logits_target: torch.Tensor,
    logits_draft: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m_rows, vocab_size = logits_target.shape
    accepted_prob = torch.empty(m_rows, device=logits_target.device, dtype=torch.float32)
    top1_target_prob = torch.empty(m_rows, device=logits_target.device, dtype=torch.float32)
    top1_exact = torch.empty(m_rows, device=logits_target.device, dtype=torch.bool)

    block_v = 4096
    _mtp_acceptance_kernel[(m_rows,)](
        logits_target,
        logits_draft,
        target_ids,
        accepted_prob,
        top1_target_prob,
        top1_exact,
        m_rows,
        vocab_size,
        block_v,
        logits_target.stride(0),
        logits_target.stride(1),
        logits_draft.stride(0),
        logits_draft.stride(1),
        target_ids.stride(0),
        num_warps=8,
        num_stages=3,
    )
    return accepted_prob, top1_target_prob, top1_exact


def fused_mtp_draft_acceptance(
    logits_target: torch.Tensor,
    logits_draft: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-position MTP draft acceptance metrics with Triton fast-path and eager fallback."""
    if not can_use_triton_mtp_draft_acceptance(logits_target, logits_draft, target_ids):
        return eager_mtp_draft_acceptance(logits_target, logits_draft, target_ids)
    with torch.no_grad():
        return _launch_triton_mtp_draft_acceptance(logits_target, logits_draft, target_ids)
