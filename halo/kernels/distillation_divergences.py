"""Fused Triton kernels for vocab-summed distillation divergences: Reverse-KL
(``fused_reverse_kl_vocab_sum``), Forward-KL (``fused_forward_kl_vocab_sum``), and
Generalized JSD (``fused_generalized_jsd_vocab_sum``) with exact fp32 reductions and
analytical autograd backward."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fused_profile import fused_kernel_enabled

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

_MASKED_LOGIT_FLOOR = float(torch.finfo(torch.float32).min)
_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_BWD_BLOCK = 2048
_RKL_BWD_BLOCK = 1024
_MAX_INLINE_EXCLUDE_IDS = 4


def fused_distillation_divergences_enabled() -> bool:
    """Return whether the fused Triton distillation divergence kernels are enabled."""
    return fused_kernel_enabled("HALO_FUSED_DISTILLATION_DIVERGENCES", True)


def _rkl_overflow_scale(vocab: int) -> tuple[float, float]:
    """Exact power-of-two ``(scale, inv_scale)`` with ``scale <= 1 / (2 * vocab)`` to keep fp32 sums finite."""
    inv_scale = float(1 << (max(int(vocab), 1).bit_length() + 1))
    return 1.0 / inv_scale, inv_scale


def _as_2d_unit_last_stride(x: torch.Tensor) -> torch.Tensor:
    """View ``x`` as 2D ``[rows, vocab]`` with ``stride(1) == 1``, copying only when unavoidable."""
    vocab = x.shape[-1]
    if x.dim() == 2:
        return x if x.stride(1) == 1 else x.contiguous()
    if x.dim() == 1:
        return x.unsqueeze(0) if x.stride(0) == 1 else x.contiguous().unsqueeze(0)
    if x.stride(-1) == 1:
        if x.numel() == 0:
            return x.reshape(-1, vocab)
        lead_shape = x.shape[:-1]
        lead_stride = x.stride()[:-1]
        non_unit = [(s, st) for s, st in zip(lead_shape, lead_stride, strict=True) if s != 1]
        if not non_unit:
            return x.as_strided((1, vocab), (vocab, 1))
        if all(non_unit[i][1] == non_unit[i + 1][0] * non_unit[i + 1][1] for i in range(len(non_unit) - 1)):
            return x.as_strided((math.prod(lead_shape), vocab), (non_unit[-1][1], 1))
    return x.contiguous().view(-1, vocab)


def _needs_2d_copy(x: torch.Tensor) -> bool:
    """True when ``_as_2d_unit_last_stride(x)`` would have to copy ``x``."""
    if x.dim() <= 1:
        return x.dim() == 1 and x.stride(0) != 1
    if x.dim() == 2:
        return x.stride(1) != 1
    if x.stride(-1) != 1:
        return True
    if x.numel() == 0:
        return False
    lead_shape = x.shape[:-1]
    lead_stride = x.stride()[:-1]
    non_unit = [(s, st) for s, st in zip(lead_shape, lead_stride, strict=True) if s != 1]
    return not all(non_unit[i][1] == non_unit[i + 1][0] * non_unit[i + 1][1] for i in range(len(non_unit) - 1))


def _normalize_exclude_ids(exclude_token_ids: Sequence[int] | None, vocab: int) -> tuple[int, ...]:
    if not exclude_token_ids:
        return ()
    return tuple(sorted({int(tok_id) for tok_id in exclude_token_ids if 0 <= int(tok_id) < vocab}))


def _pack_inline_exclude_ids(valid_ids: tuple[int, ...]) -> tuple[bool, int, int, int, int]:
    if not valid_ids:
        return False, -1, -1, -1, -1
    padded = valid_ids + (-1,) * (_MAX_INLINE_EXCLUDE_IDS - len(valid_ids))
    return True, padded[0], padded[1], padded[2], padded[3]


def _apply_exclude_mask(logits: torch.Tensor, valid_ids: tuple[int, ...]) -> torch.Tensor:
    if not valid_ids:
        return logits
    masked = logits.clone()
    masked[..., list(valid_ids)] = float("-inf")
    return masked


def _empty_connected_zeros(
    shape: tuple[int, ...], device: torch.device, dtype: torch.dtype, student: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros(shape, device=device, dtype=dtype)
    if torch.is_grad_enabled() and student.requires_grad:
        out = out + student.reshape(-1)[:1].sum().to(dtype) * 0.0
    return out


def _softened_log_probs_eager(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    scaled = logits.float() / temperature
    return F.log_softmax(scaled.masked_fill(torch.isneginf(scaled), _MASKED_LOGIT_FLOOR), dim=-1)


def _eager_reverse_kl_vocab_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
    exclude_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    valid_ids = _normalize_exclude_ids(exclude_token_ids, student_logits.shape[-1])
    s = _apply_exclude_mask(student_logits, valid_ids)
    t = _apply_exclude_mask(teacher_logits.detach(), valid_ids)
    student_logprobs = _softened_log_probs_eager(s, temperature)
    teacher_logprobs = _softened_log_probs_eager(t, temperature)
    return (student_logprobs.exp() * (student_logprobs - teacher_logprobs) * (temperature**2)).sum(-1)


def _eager_forward_kl_vocab_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
    exclude_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    valid_ids = _normalize_exclude_ids(exclude_token_ids, student_logits.shape[-1])
    s = _apply_exclude_mask(student_logits, valid_ids)
    t = _apply_exclude_mask(teacher_logits.detach(), valid_ids)
    student_logprobs = _softened_log_probs_eager(s, temperature)
    teacher_logprobs = _softened_log_probs_eager(t, temperature)
    return (teacher_logprobs.exp() * (teacher_logprobs - student_logprobs) * (temperature**2)).sum(-1)


def _eager_generalized_jsd_vocab_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
    beta: float,
    exclude_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    valid_ids = _normalize_exclude_ids(exclude_token_ids, student_logits.shape[-1])
    s = _apply_exclude_mask(student_logits, valid_ids)
    t = _apply_exclude_mask(teacher_logits.detach(), valid_ids)
    student_logprobs = _softened_log_probs_eager(s, temperature)
    teacher_logprobs = _softened_log_probs_eager(t, temperature)
    mixture_logprobs = torch.logaddexp(teacher_logprobs + math.log(beta), student_logprobs + math.log1p(-beta))
    teacher_term = teacher_logprobs.exp() * (teacher_logprobs - mixture_logprobs)
    student_term = student_logprobs.exp() * (student_logprobs - mixture_logprobs)
    return ((beta * teacher_term + (1.0 - beta) * student_term) * (temperature**2)).sum(-1)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> bool:
    return (
        _HAS_TRITON
        and fused_distillation_divergences_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(student_logits)
        and _is_plain_cuda_tensor(teacher_logits)
        and student_logits.device == teacher_logits.device
        and student_logits.shape == teacher_logits.shape
        and student_logits.dim() >= 1
        and student_logits.dtype in _TRITON_DTYPES
        and teacher_logits.dtype in _TRITON_DTYPES
        and not teacher_logits.requires_grad
        and math.isfinite(temperature)
        and temperature > 0.0
    )


if _HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK": 4096}, num_warps=8, num_stages=2),
        ],
        key=["V"],
    )
    @triton.jit(do_not_specialize=["V"])
    def _rkl_fwd_kernel(
        p_ptr,
        q_ptr,
        out_ptr,
        kl_ptr,
        lse_p_ptr,
        lse_q_ptr,
        V,
        stride_pr,
        stride_qr,
        inv_T,
        T2,
        acc_scale,
        inv_acc_scale,
        excl0,
        excl1,
        excl2,
        excl3,
        HAS_EXCL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-pass per-lane vectorized KL(p || q) = T^2 * sum_v p_v * (log p_v - log q_v).

        Maintains per-lane online max/exp/weighted-diff accumulators across the vocab loop so only
        a single cross-warp reduction runs per row, while scaling ``acc`` by an exact power-of-two
        ``acc_scale <= 1 / (2 * V)`` so asymmetric teacher ``-inf`` masks never overflow fp32.
        """
        row = tl.program_id(0).to(tl.int64)
        p_base = p_ptr + row * stride_pr
        q_base = q_ptr + row * stride_qr

        NEG_INF = -float("inf")
        FLOOR = -3.4028234663852886e38

        m_p = tl.zeros([BLOCK], dtype=tl.float32) - float("inf")
        m_q = tl.zeros([BLOCK], dtype=tl.float32) - float("inf")
        z_p = tl.zeros([BLOCK], dtype=tl.float32)
        z_q = tl.zeros([BLOCK], dtype=tl.float32)
        acc = tl.zeros([BLOCK], dtype=tl.float32)

        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < V
            xs = tl.load(p_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * inv_T
            xt = tl.load(q_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * inv_T
            if HAS_EXCL:
                is_excl = (offs == excl0) | (offs == excl1) | (offs == excl2) | (offs == excl3)
                xs = tl.where(is_excl, FLOOR, xs)
                xt = tl.where(is_excl, FLOOR, xt)
            xs = tl.where(xs == NEG_INF, FLOOR, xs)
            xt = tl.where(xt == NEG_INF, FLOOR, xt)
            xs = tl.where(mask, xs, NEG_INF)
            xt = tl.where(mask, xt, NEG_INF)

            mn_p = tl.maximum(m_p, xs)
            mn_q = tl.maximum(m_q, xt)
            alpha_p = tl.where(m_p == NEG_INF, 0.0, tl.exp(m_p - mn_p))
            alpha_q = tl.where(m_q == NEG_INF, 0.0, tl.exp(m_q - mn_q))

            w_p = tl.where(mask, tl.exp(xs - mn_p), 0.0)
            w_q = tl.where(mask, tl.exp(xt - mn_q), 0.0)
            contrib = tl.where(w_p > 0.0, (w_p * acc_scale) * (xs - xt), 0.0)

            z_p = z_p * alpha_p + w_p
            z_q = z_q * alpha_q + w_q
            acc = acc * alpha_p + contrib
            m_p = mn_p
            m_q = mn_q

        m_p_f = tl.max(m_p, axis=0)
        m_q_f = tl.max(m_q, axis=0)
        scale_p = tl.where(m_p == NEG_INF, 0.0, tl.exp(m_p - m_p_f))
        scale_q = tl.where(m_q == NEG_INF, 0.0, tl.exp(m_q - m_q_f))
        z_p_f = tl.sum(z_p * scale_p, axis=0)
        z_q_f = tl.sum(z_q * scale_q, axis=0)
        acc_f = tl.sum(acc * scale_p, axis=0)
        lse_p = m_p_f + tl.log(z_p_f)
        lse_q = m_q_f + tl.log(z_q_f)
        kl = (acc_f / z_p_f) * inv_acc_scale - lse_p + lse_q

        tl.store(out_ptr + row, kl * T2)
        tl.store(kl_ptr + row, kl)
        tl.store(lse_p_ptr + row, lse_p)
        tl.store(lse_q_ptr + row, lse_q)

    @triton.jit(do_not_specialize=["V"])
    def _rkl_bwd_kernel(
        s_ptr,
        t_ptr,
        go_ptr,
        kl_ptr,
        lse_s_ptr,
        lse_t_ptr,
        grad_ptr,
        V,
        stride_sr,
        stride_tr,
        stride_gr,
        inv_T,
        T,
        excl0,
        excl1,
        excl2,
        excl3,
        HAS_EXCL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s_base = s_ptr + row * stride_sr
        t_base = t_ptr + row * stride_tr
        o_base = grad_ptr + row * stride_gr
        NEG_INF = -float("inf")
        FLOOR = -3.4028234663852886e38

        coef = tl.load(go_ptr + row).to(tl.float32) * T
        kl = tl.load(kl_ptr + row).to(tl.float32)
        lse_s = tl.load(lse_s_ptr + row)
        lse_t = tl.load(lse_t_ptr + row)

        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < V
            xs = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32) * inv_T
            xt = tl.load(t_base + offs, mask=mask, other=0.0).to(tl.float32) * inv_T
            s_masked = xs == NEG_INF
            t_masked = xt == NEG_INF
            if HAS_EXCL:
                is_excl = (offs == excl0) | (offs == excl1) | (offs == excl2) | (offs == excl3)
                s_masked = s_masked | is_excl
                t_masked = t_masked | is_excl
            xs = tl.where(s_masked, FLOOR, xs)
            xt = tl.where(t_masked, FLOOR, xt)

            lp_s = xs - lse_s
            lp_t = xt - lse_t
            p = tl.exp(lp_s)
            g = coef * p * (lp_s - lp_t - kl)
            g = tl.where(s_masked | (p == 0.0), 0.0, g)
            tl.store(o_base + offs, g.to(grad_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["V"])
    def _fkl_bwd_kernel(
        s_ptr,
        t_ptr,
        go_ptr,
        lse_s_ptr,
        lse_t_ptr,
        grad_ptr,
        V,
        stride_sr,
        stride_tr,
        stride_gr,
        T,
        excl0,
        excl1,
        excl2,
        excl3,
        HAS_EXCL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Analytical gradient of Forward-KL ``T^2 * sum_v q_v (log q_v - log p_v)``: ``(go * T) * (p_s - p_t)``."""
        row = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        NEG_INF = -float("inf")
        FLOOR = -3.4028234663852886e38

        offs = cb * BLOCK + tl.arange(0, BLOCK)
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
        mask = offs < V

        go = tl.load(go_ptr + row).to(tl.float32)
        lse_s = tl.load(lse_s_ptr + row)
        lse_t = tl.load(lse_t_ptr + row)

        s_raw = (
            tl.load(s_ptr + row * stride_sr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            / T
        )
        t_raw = (
            tl.load(t_ptr + row * stride_tr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            / T
        )
        s_masked = s_raw == NEG_INF
        t_masked = t_raw == NEG_INF
        if HAS_EXCL:
            is_excl = (offs == excl0) | (offs == excl1) | (offs == excl2) | (offs == excl3)
            s_masked = s_masked | is_excl
            t_masked = t_masked | is_excl
        s = tl.where(s_masked, FLOOR, s_raw)
        t = tl.where(t_masked, FLOOR, t_raw)

        p_s = tl.exp(s - lse_s)
        p_t = tl.exp(t - lse_t)
        g = tl.where(mask & (~s_masked), (go * T) * (p_s - p_t), 0.0)

        tl.store(grad_ptr + row * stride_gr + offs, g.to(grad_ptr.dtype.element_ty), mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK": 2048}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK": 4096}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK": 8192}, num_warps=8, num_stages=2),
        ],
        key=["V"],
    )
    @triton.jit(do_not_specialize=["V"])
    def _jsd_fwd_kernel(
        s_ptr,
        t_ptr,
        out_ptr,
        lse_s_ptr,
        lse_t_ptr,
        k_s_ptr,
        V,
        stride_sr,
        stride_tr,
        T,
        T2,
        beta,
        log_b,
        log_1mb,
        excl0,
        excl1,
        excl2,
        excl3,
        HAS_EXCL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s_base = s_ptr + row * stride_sr
        t_base = t_ptr + row * stride_tr

        NEG_INF = -float("inf")
        FLOOR = -3.4028234663852886e38

        m_s = tl.full([1], NEG_INF, dtype=tl.float32)
        m_t = tl.full([1], NEG_INF, dtype=tl.float32)
        sum_s = tl.zeros([1], dtype=tl.float32)
        sum_t = tl.zeros([1], dtype=tl.float32)

        # Pass 1: online log-sum-exp for both distributions.
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
            mask = offs < V
            xs = tl.load(s_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) / T
            xt = tl.load(t_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) / T
            if HAS_EXCL:
                is_excl = (offs == excl0) | (offs == excl1) | (offs == excl2) | (offs == excl3)
                xs = tl.where(is_excl, FLOOR, xs)
                xt = tl.where(is_excl, FLOOR, xt)
            xs = tl.where(xs == NEG_INF, FLOOR, xs)
            xt = tl.where(xt == NEG_INF, FLOOR, xt)

            ms_new = tl.maximum(m_s, tl.max(tl.where(mask, xs, NEG_INF), axis=0))
            alpha_s = tl.where(m_s == NEG_INF, 0.0, tl.exp(m_s - ms_new))
            sum_s = sum_s * alpha_s + tl.sum(tl.where(mask, tl.exp(xs - ms_new), 0.0), axis=0)
            m_s = ms_new

            mt_new = tl.maximum(m_t, tl.max(tl.where(mask, xt, NEG_INF), axis=0))
            alpha_t = tl.where(m_t == NEG_INF, 0.0, tl.exp(m_t - mt_new))
            sum_t = sum_t * alpha_t + tl.sum(tl.where(mask, tl.exp(xt - mt_new), 0.0), axis=0)
            m_t = mt_new

        lse_s = m_s + tl.log(sum_s)
        lse_t = m_t + tl.log(sum_t)

        # Pass 2: fused JSD + student KL-to-mixture K reduction.
        acc_t = tl.zeros([1], dtype=tl.float32)
        acc_s = tl.zeros([1], dtype=tl.float32)
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
            mask = offs < V
            xs = tl.load(s_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) / T
            xt = tl.load(t_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) / T
            if HAS_EXCL:
                is_excl = (offs == excl0) | (offs == excl1) | (offs == excl2) | (offs == excl3)
                xs = tl.where(is_excl, FLOOR, xs)
                xt = tl.where(is_excl, FLOOR, xt)
            xs = tl.where(xs == NEG_INF, FLOOR, xs)
            xt = tl.where(xt == NEG_INF, FLOOR, xt)

            ls = xs - lse_s
            lt = xt - lse_t
            a = lt + log_b
            b = ls + log_1mb
            mix = tl.maximum(a, b) + tl.log(1.0 + tl.exp(-tl.abs(a - b)))
            pt = tl.exp(lt)
            ps = tl.exp(ls)
            t_term = tl.where(mask & (pt > 0.0), pt * (lt - mix), 0.0)
            s_term = tl.where(mask & (ps > 0.0), ps * (ls - mix), 0.0)
            acc_t += tl.sum(t_term, axis=0)
            acc_s += tl.sum(s_term, axis=0)

        res = (beta * acc_t + (1.0 - beta) * acc_s) * T2
        tl.store(out_ptr + row, tl.sum(res, axis=0))
        tl.store(lse_s_ptr + row, tl.sum(lse_s, axis=0))
        tl.store(lse_t_ptr + row, tl.sum(lse_t, axis=0))
        tl.store(k_s_ptr + row, tl.sum(acc_s, axis=0))

    @triton.jit(do_not_specialize=["V"])
    def _jsd_bwd_kernel(
        s_ptr,
        t_ptr,
        go_ptr,
        lse_s_ptr,
        lse_t_ptr,
        k_s_ptr,
        grad_ptr,
        V,
        stride_sr,
        stride_tr,
        stride_gr,
        T,
        beta,
        log_b,
        log_1mb,
        excl0,
        excl1,
        excl2,
        excl3,
        HAS_EXCL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        NEG_INF = -float("inf")
        FLOOR = -3.4028234663852886e38

        offs = cb * BLOCK + tl.arange(0, BLOCK)
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
        mask = offs < V

        go = tl.load(go_ptr + row).to(tl.float32)
        lse_s = tl.load(lse_s_ptr + row)
        lse_t = tl.load(lse_t_ptr + row)
        k_s = tl.load(k_s_ptr + row)

        s_raw = (
            tl.load(s_ptr + row * stride_sr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            / T
        )
        t_raw = (
            tl.load(t_ptr + row * stride_tr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            / T
        )
        s_masked = s_raw == NEG_INF
        t_masked = t_raw == NEG_INF
        if HAS_EXCL:
            is_excl = (offs == excl0) | (offs == excl1) | (offs == excl2) | (offs == excl3)
            s_masked = s_masked | is_excl
            t_masked = t_masked | is_excl
        xs = tl.where(s_masked, FLOOR, s_raw)
        xt = tl.where(t_masked, FLOOR, t_raw)

        ls = xs - lse_s
        lt = xt - lse_t
        a = lt + log_b
        b = ls + log_1mb
        mix = tl.maximum(a, b) + tl.log(1.0 + tl.exp(-tl.abs(a - b)))
        coef = go * T * (1.0 - beta)
        ps = tl.exp(ls)
        live = mask & (~s_masked) & (ps > 0.0)
        g = tl.where(live, coef * ps * ((ls - mix) - k_s), 0.0)

        tl.store(grad_ptr + row * stride_gr + offs, g.to(grad_ptr.dtype.element_ty), mask=mask)


class _ReverseKLFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        student: torch.Tensor,
        teacher: torch.Tensor,
        temperature: float,
        exclude_ids: tuple[int, ...] = (),
    ) -> torch.Tensor:
        with torch.autocast(device_type=student.device.type, enabled=False):
            lead = student.shape[:-1]
            vocab = student.shape[-1]
            if len(exclude_ids) > _MAX_INLINE_EXCLUDE_IDS:
                s_in = _apply_exclude_mask(student, exclude_ids)
                t_in = _apply_exclude_mask(teacher.detach(), exclude_ids)
                inline_ids: tuple[int, ...] = ()
            else:
                s_in = student
                t_in = teacher.detach()
                inline_ids = exclude_ids
            has_excl, e0, e1, e2, e3 = _pack_inline_exclude_ids(inline_ids)
            s2 = _as_2d_unit_last_stride(s_in)
            t2 = _as_2d_unit_last_stride(t_in)
            rows = s2.shape[0]
            dev = student.device

            out = torch.empty(rows, dtype=torch.float32, device=dev)
            kl = torch.empty(rows, dtype=torch.float32, device=dev)
            lse_s = torch.empty(rows, dtype=torch.float32, device=dev)
            lse_t = torch.empty(rows, dtype=torch.float32, device=dev)

            temp = float(temperature)
            inv_temp = 1.0 / temp
            temp2 = temp * temp
            acc_scale, inv_acc_scale = _rkl_overflow_scale(vocab)
            _rkl_fwd_kernel[(rows,)](
                s2,
                t2,
                out,
                kl,
                lse_s,
                lse_t,
                vocab,
                s2.stride(0),
                t2.stride(0),
                inv_temp,
                temp2,
                acc_scale,
                inv_acc_scale,
                e0,
                e1,
                e2,
                e3,
                HAS_EXCL=has_excl,
            )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(s2, t2, kl, lse_s, lse_t)
            ctx.temperature = temp
            ctx.orig_shape = student.shape
            ctx.inline_excl = (has_excl, e0, e1, e2, e3)
        return out.view(lead)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        s2, t2, kl, lse_s, lse_t = ctx.saved_tensors
        has_excl, e0, e1, e2, e3 = ctx.inline_excl
        with torch.autocast(device_type=s2.device.type, enabled=False):
            temp = ctx.temperature
            rows, vocab = s2.shape
            go = grad_output.reshape(-1).contiguous()
            grad = torch.empty((rows, vocab), dtype=s2.dtype, device=s2.device)
            _rkl_bwd_kernel[(rows,)](
                s2,
                t2,
                go,
                kl,
                lse_s,
                lse_t,
                grad,
                vocab,
                s2.stride(0),
                t2.stride(0),
                grad.stride(0),
                1.0 / temp,
                temp,
                e0,
                e1,
                e2,
                e3,
                HAS_EXCL=has_excl,
                BLOCK=_RKL_BWD_BLOCK,
                num_warps=4,
            )
        return grad.view(ctx.orig_shape), None, None, None


class _ForwardKLFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        student: torch.Tensor,
        teacher: torch.Tensor,
        temperature: float,
        exclude_ids: tuple[int, ...] = (),
    ) -> torch.Tensor:
        with torch.autocast(device_type=student.device.type, enabled=False):
            lead = student.shape[:-1]
            vocab = student.shape[-1]
            if len(exclude_ids) > _MAX_INLINE_EXCLUDE_IDS:
                s_in = _apply_exclude_mask(student, exclude_ids)
                t_in = _apply_exclude_mask(teacher.detach(), exclude_ids)
                inline_ids: tuple[int, ...] = ()
            else:
                s_in = student
                t_in = teacher.detach()
                inline_ids = exclude_ids
            has_excl, e0, e1, e2, e3 = _pack_inline_exclude_ids(inline_ids)
            s2 = _as_2d_unit_last_stride(s_in)
            t2 = _as_2d_unit_last_stride(t_in)
            rows = s2.shape[0]
            dev = student.device

            out = torch.empty(rows, dtype=torch.float32, device=dev)
            kl = torch.empty(rows, dtype=torch.float32, device=dev)
            lse_t = torch.empty(rows, dtype=torch.float32, device=dev)
            lse_s = torch.empty(rows, dtype=torch.float32, device=dev)

            temp = float(temperature)
            inv_temp = 1.0 / temp
            temp2 = temp * temp
            acc_scale, inv_acc_scale = _rkl_overflow_scale(vocab)
            # Forward KL(q || p) is identical to Reverse KL with (teacher, student) swapped.
            _rkl_fwd_kernel[(rows,)](
                t2,
                s2,
                out,
                kl,
                lse_t,
                lse_s,
                vocab,
                t2.stride(0),
                s2.stride(0),
                inv_temp,
                temp2,
                acc_scale,
                inv_acc_scale,
                e0,
                e1,
                e2,
                e3,
                HAS_EXCL=has_excl,
            )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(s2, t2, lse_s, lse_t)
            ctx.temperature = temp
            ctx.orig_shape = student.shape
            ctx.inline_excl = (has_excl, e0, e1, e2, e3)
        return out.view(lead)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        s2, t2, lse_s, lse_t = ctx.saved_tensors
        has_excl, e0, e1, e2, e3 = ctx.inline_excl
        with torch.autocast(device_type=s2.device.type, enabled=False):
            temp = ctx.temperature
            rows, vocab = s2.shape
            go = grad_output.reshape(-1).contiguous()
            grad = torch.empty((rows, vocab), dtype=s2.dtype, device=s2.device)
            grid = (rows, triton.cdiv(vocab, _BWD_BLOCK))
            _fkl_bwd_kernel[grid](
                s2,
                t2,
                go,
                lse_s,
                lse_t,
                grad,
                vocab,
                s2.stride(0),
                t2.stride(0),
                grad.stride(0),
                temp,
                e0,
                e1,
                e2,
                e3,
                HAS_EXCL=has_excl,
                BLOCK=_BWD_BLOCK,
                num_warps=8,
            )
        return grad.view(ctx.orig_shape), None, None, None


class _GeneralizedJSDFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        student: torch.Tensor,
        teacher: torch.Tensor,
        temperature: float,
        beta: float,
        exclude_ids: tuple[int, ...] = (),
    ) -> torch.Tensor:
        with torch.autocast(device_type=student.device.type, enabled=False):
            lead = student.shape[:-1]
            vocab = student.shape[-1]
            if len(exclude_ids) > _MAX_INLINE_EXCLUDE_IDS:
                s_in = _apply_exclude_mask(student, exclude_ids)
                t_in = _apply_exclude_mask(teacher.detach(), exclude_ids)
                inline_ids: tuple[int, ...] = ()
            else:
                s_in = student
                t_in = teacher.detach()
                inline_ids = exclude_ids
            has_excl, e0, e1, e2, e3 = _pack_inline_exclude_ids(inline_ids)
            s2 = _as_2d_unit_last_stride(s_in)
            t2 = _as_2d_unit_last_stride(t_in)
            rows = s2.shape[0]
            dev = student.device

            out = torch.empty(rows, dtype=torch.float32, device=dev)
            lse_s = torch.empty(rows, dtype=torch.float32, device=dev)
            lse_t = torch.empty(rows, dtype=torch.float32, device=dev)
            k_s = torch.empty(rows, dtype=torch.float32, device=dev)

            temp = float(temperature)
            temp2 = temp * temp
            b = float(beta)
            log_b = math.log(b)
            log_1mb = math.log1p(-b)
            _jsd_fwd_kernel[(rows,)](
                s2,
                t2,
                out,
                lse_s,
                lse_t,
                k_s,
                vocab,
                s2.stride(0),
                t2.stride(0),
                temp,
                temp2,
                b,
                log_b,
                log_1mb,
                e0,
                e1,
                e2,
                e3,
                HAS_EXCL=has_excl,
            )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(s2, t2, lse_s, lse_t, k_s)
            ctx.temperature = temp
            ctx.beta = b
            ctx.orig_shape = student.shape
            ctx.inline_excl = (has_excl, e0, e1, e2, e3)
        return out.view(lead)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        s2, t2, lse_s, lse_t, k_s = ctx.saved_tensors
        has_excl, e0, e1, e2, e3 = ctx.inline_excl
        with torch.autocast(device_type=s2.device.type, enabled=False):
            temp = ctx.temperature
            b = ctx.beta
            rows, vocab = s2.shape
            go = grad_output.reshape(-1).contiguous()
            grad = torch.empty((rows, vocab), dtype=s2.dtype, device=s2.device)
            grid = (rows, triton.cdiv(vocab, _BWD_BLOCK))
            _jsd_bwd_kernel[grid](
                s2,
                t2,
                go,
                lse_s,
                lse_t,
                k_s,
                grad,
                vocab,
                s2.stride(0),
                t2.stride(0),
                grad.stride(0),
                temp,
                b,
                math.log(b),
                math.log1p(-b),
                e0,
                e1,
                e2,
                e3,
                HAS_EXCL=has_excl,
                BLOCK=_BWD_BLOCK,
                num_warps=8,
            )
        return grad.view(ctx.orig_shape), None, None, None, None


def fused_reverse_kl_vocab_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    exclude_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Vocab-summed fp32 reverse KL ``T**2 * sum_v p_s(v) * (log p_s(v) - log p_t(v))`` with detached teacher."""
    if student_logits.shape == teacher_logits.shape and student_logits.dim() >= 1 and student_logits.numel() == 0:
        return _empty_connected_zeros(student_logits.shape[:-1], student_logits.device, torch.float32, student_logits)
    if not _can_use_triton(student_logits, teacher_logits, float(temperature)):
        return _eager_reverse_kl_vocab_sum(student_logits, teacher_logits, temperature, exclude_token_ids)
    valid_ids = _normalize_exclude_ids(exclude_token_ids, student_logits.shape[-1])
    return _ReverseKLFn.apply(student_logits, teacher_logits, float(temperature), valid_ids)


def fused_forward_kl_vocab_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    exclude_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Vocab-summed fp32 forward KL ``T**2 * sum_v p_t(v) * (log p_t(v) - log p_s(v))`` with detached teacher."""
    if student_logits.shape == teacher_logits.shape and student_logits.dim() >= 1 and student_logits.numel() == 0:
        return _empty_connected_zeros(student_logits.shape[:-1], student_logits.device, torch.float32, student_logits)
    if not _can_use_triton(student_logits, teacher_logits, float(temperature)):
        return _eager_forward_kl_vocab_sum(student_logits, teacher_logits, temperature, exclude_token_ids)
    valid_ids = _normalize_exclude_ids(exclude_token_ids, student_logits.shape[-1])
    return _ForwardKLFn.apply(student_logits, teacher_logits, float(temperature), valid_ids)


def fused_generalized_jsd_vocab_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    beta: float = 0.5,
    exclude_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Vocab-summed fp32 generalized JSD ``T**2 * (beta * KL(q || M) + (1 - beta) * KL(p || M))`` with detached teacher."""
    beta_f = float(beta)
    if not 0.0 <= beta_f <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if student_logits.shape == teacher_logits.shape and student_logits.dim() >= 1 and student_logits.numel() == 0:
        return _empty_connected_zeros(student_logits.shape[:-1], student_logits.device, torch.float32, student_logits)
    if beta_f == 1.0:
        return fused_reverse_kl_vocab_sum(
            student_logits, teacher_logits, temperature=temperature, exclude_token_ids=exclude_token_ids
        )
    if beta_f == 0.0:
        return fused_forward_kl_vocab_sum(
            student_logits, teacher_logits, temperature=temperature, exclude_token_ids=exclude_token_ids
        )
    if not _can_use_triton(student_logits, teacher_logits, float(temperature)):
        return _eager_generalized_jsd_vocab_sum(student_logits, teacher_logits, temperature, beta_f, exclude_token_ids)
    valid_ids = _normalize_exclude_ids(exclude_token_ids, student_logits.shape[-1])
    return _GeneralizedJSDFn.apply(student_logits, teacher_logits, float(temperature), beta_f, valid_ids)
