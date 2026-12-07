"""Fused Triton kernels for vocab-summed distillation divergences: Reverse-KL
(``fused_reverse_kl_vocab_sum``) and Generalized JSD (``fused_generalized_jsd_vocab_sum``)
with exact fp32 reductions and analytical autograd backward."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag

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


def fused_distillation_divergences_enabled() -> bool:
    """Return whether the fused Triton distillation divergence kernels are enabled."""
    return env_flag("HALO_FUSED_DISTILLATION_DIVERGENCES", True)


def _as_2d_contiguous(x: torch.Tensor) -> torch.Tensor:
    vocab = x.shape[-1]
    if x.dim() == 2:
        return x if x.is_contiguous() else x.contiguous()
    if x.dim() == 1:
        return x.unsqueeze(0).contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    return x.view(-1, vocab)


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
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float
) -> torch.Tensor:
    student_logprobs = _softened_log_probs_eager(student_logits, temperature)
    teacher_logprobs = _softened_log_probs_eager(teacher_logits.detach(), temperature)
    return (student_logprobs.exp() * (student_logprobs - teacher_logprobs) * (temperature**2)).sum(-1)


def _eager_forward_kl_vocab_sum(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float
) -> torch.Tensor:
    student_logprobs = _softened_log_probs_eager(student_logits, temperature)
    teacher_logprobs = _softened_log_probs_eager(teacher_logits.detach(), temperature)
    return (teacher_logprobs.exp() * (teacher_logprobs - student_logprobs) * (temperature**2)).sum(-1)


def _eager_generalized_jsd_vocab_sum(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float, beta: float
) -> torch.Tensor:
    student_logprobs = _softened_log_probs_eager(student_logits, temperature)
    teacher_logprobs = _softened_log_probs_eager(teacher_logits.detach(), temperature)
    mixture_logprobs = torch.logaddexp(teacher_logprobs + math.log(beta), student_logprobs + math.log1p(-beta))
    teacher_term = teacher_logprobs.exp() * (teacher_logprobs - mixture_logprobs)
    student_term = student_logprobs.exp() * (student_logprobs - mixture_logprobs)
    return ((beta * teacher_term + (1.0 - beta) * student_term) * (temperature**2)).sum(-1)


def _can_use_triton(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> bool:
    return (
        _HAS_TRITON
        and fused_distillation_divergences_enabled()
        and not torch.compiler.is_compiling()
        and student_logits.is_cuda
        and teacher_logits.is_cuda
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
            triton.Config({"BLOCK": 2048}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK": 4096}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK": 8192}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK": 16384}, num_warps=8, num_stages=2),
        ],
        key=["V"],
    )
    @triton.jit(do_not_specialize=["V"])
    def _rkl_fwd_kernel(
        s_ptr,
        t_ptr,
        out_ptr,
        lse_s_ptr,
        lse_t_ptr,
        V,
        stride_sr,
        stride_tr,
        T,
        T2,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s_base = s_ptr + row * stride_sr
        t_base = t_ptr + row * stride_tr

        NEG_INF = -float("inf")
        FLOOR = -3.4028234663852886e38

        m_s = tl.full([1], NEG_INF, dtype=tl.float32)
        m_t = tl.full([1], NEG_INF, dtype=tl.float32)
        z_s = tl.zeros([1], dtype=tl.float32)
        z_t = tl.zeros([1], dtype=tl.float32)
        acc = tl.zeros([1], dtype=tl.float32)

        inv_T = 1.0 / T
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
            mask = offs < V
            s = tl.load(s_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * inv_T
            t = tl.load(t_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * inv_T
            s = tl.where(s == NEG_INF, FLOOR, s)
            t = tl.where(t == NEG_INF, FLOOR, t)

            bm_s = tl.max(tl.where(mask, s, NEG_INF), axis=0)
            bm_t = tl.max(tl.where(mask, t, NEG_INF), axis=0)
            mn_s = tl.maximum(m_s, bm_s)
            mn_t = tl.maximum(m_t, bm_t)
            alpha_s = tl.where(m_s == NEG_INF, 0.0, tl.exp(m_s - mn_s))
            alpha_t = tl.where(m_t == NEG_INF, 0.0, tl.exp(m_t - mn_t))

            w_s = tl.where(mask, tl.exp(s - mn_s), 0.0)
            w_t = tl.where(mask, tl.exp(t - mn_t), 0.0)
            d = tl.where(mask, s - t, 0.0)

            z_s = z_s * alpha_s + tl.sum(w_s, axis=0)
            z_t = z_t * alpha_t + tl.sum(w_t, axis=0)
            acc = acc * alpha_s + tl.sum(w_s * d, axis=0)
            m_s = mn_s
            m_t = mn_t

        lse_s = m_s + tl.log(z_s)
        lse_t = m_t + tl.log(z_t)
        res = T2 * (acc / z_s - lse_s + lse_t)

        tl.store(out_ptr + row, tl.sum(res, axis=0))
        tl.store(lse_s_ptr + row, tl.sum(lse_s, axis=0))
        tl.store(lse_t_ptr + row, tl.sum(lse_t, axis=0))

    @triton.jit(do_not_specialize=["V"])
    def _rkl_bwd_kernel(
        s_ptr,
        t_ptr,
        go_ptr,
        out_ptr,
        lse_s_ptr,
        lse_t_ptr,
        grad_ptr,
        V,
        stride_sr,
        stride_tr,
        stride_gr,
        T,
        T2,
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
        kl = tl.load(out_ptr + row).to(tl.float32) / T2
        lse_s = tl.load(lse_s_ptr + row)
        lse_t = tl.load(lse_t_ptr + row)

        inv_T = 1.0 / T
        s_raw = (
            tl.load(s_ptr + row * stride_sr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            * inv_T
        )
        t_raw = (
            tl.load(t_ptr + row * stride_tr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            * inv_T
        )
        s_masked = s_raw == NEG_INF
        s = tl.where(s_masked, FLOOR, s_raw)
        t = tl.where(t_raw == NEG_INF, FLOOR, t_raw)

        ls = s - lse_s
        lt = t - lse_t
        p = tl.exp(ls)
        g = (go * T) * p * (ls - lt - kl)
        g = tl.where(s_masked, 0.0, g)
        g = tl.where(mask, g, 0.0)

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
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s_base = s_ptr + row * stride_sr
        t_base = t_ptr + row * stride_tr

        NEG_INF = -float("inf")
        FLOOR = -3.4028234663852886e38
        inv_T = 1.0 / T

        m_s = tl.full([1], NEG_INF, dtype=tl.float32)
        m_t = tl.full([1], NEG_INF, dtype=tl.float32)
        sum_s = tl.zeros([1], dtype=tl.float32)
        sum_t = tl.zeros([1], dtype=tl.float32)

        # Pass 1: online log-sum-exp for both distributions.
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
            mask = offs < V
            xs = tl.load(s_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * inv_T
            xt = tl.load(t_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * inv_T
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
            xs = tl.load(s_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * inv_T
            xt = tl.load(t_base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) * inv_T
            xs = tl.where(xs == NEG_INF, FLOOR, xs)
            xt = tl.where(xt == NEG_INF, FLOOR, xt)

            ls = xs - lse_s
            lt = xt - lse_t
            a = lt + log_b
            b = ls + log_1mb
            mix = tl.maximum(a, b) + tl.log(1.0 + tl.exp(-tl.abs(a - b)))
            t_term = tl.where(mask, tl.exp(lt) * (lt - mix), 0.0)
            s_term = tl.where(mask, tl.exp(ls) * (ls - mix), 0.0)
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

        inv_T = 1.0 / T
        s_raw = (
            tl.load(s_ptr + row * stride_sr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            * inv_T
        )
        t_raw = (
            tl.load(t_ptr + row * stride_tr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            * inv_T
        )
        s_masked = s_raw == NEG_INF
        xs = tl.where(s_masked, FLOOR, s_raw)
        xt = tl.where(t_raw == NEG_INF, FLOOR, t_raw)

        ls = xs - lse_s
        lt = xt - lse_t
        a = lt + log_b
        b = ls + log_1mb
        mix = tl.maximum(a, b) + tl.log(1.0 + tl.exp(-tl.abs(a - b)))
        coef = go * T * (1.0 - beta)
        g = coef * tl.exp(ls) * ((ls - mix) - k_s)
        g = tl.where(s_masked, 0.0, g)
        g = tl.where(mask, g, 0.0)

        tl.store(grad_ptr + row * stride_gr + offs, g.to(grad_ptr.dtype.element_ty), mask=mask)


class _ReverseKLFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student: torch.Tensor, teacher: torch.Tensor, temperature: float) -> torch.Tensor:
        with torch.autocast(device_type=student.device.type, enabled=False):
            lead = student.shape[:-1]
            vocab = student.shape[-1]
            s2 = _as_2d_contiguous(student)
            t2 = _as_2d_contiguous(teacher.detach())
            rows = s2.shape[0]
            dev = student.device

            out = torch.empty(rows, dtype=torch.float32, device=dev)
            lse_s = torch.empty(rows, dtype=torch.float32, device=dev)
            lse_t = torch.empty(rows, dtype=torch.float32, device=dev)

            temp = float(temperature)
            temp2 = temp * temp
            _rkl_fwd_kernel[(rows,)](
                s2,
                t2,
                out,
                lse_s,
                lse_t,
                vocab,
                s2.stride(0),
                t2.stride(0),
                temp,
                temp2,
            )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(s2, t2, out, lse_s, lse_t)
            ctx.temperature = temp
            ctx.orig_shape = student.shape
        return out.view(lead)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        s2, t2, out, lse_s, lse_t = ctx.saved_tensors
        with torch.autocast(device_type=s2.device.type, enabled=False):
            temp = ctx.temperature
            temp2 = temp * temp
            rows, vocab = s2.shape
            go = grad_output.reshape(-1).contiguous()
            grad = torch.empty((rows, vocab), dtype=s2.dtype, device=s2.device)
            grid = (rows, triton.cdiv(vocab, _BWD_BLOCK))
            _rkl_bwd_kernel[grid](
                s2,
                t2,
                go,
                out,
                lse_s,
                lse_t,
                grad,
                vocab,
                s2.stride(0),
                t2.stride(0),
                grad.stride(0),
                temp,
                temp2,
                BLOCK=_BWD_BLOCK,
                num_warps=8,
            )
        return grad.view(ctx.orig_shape), None, None


class _GeneralizedJSDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student: torch.Tensor, teacher: torch.Tensor, temperature: float, beta: float) -> torch.Tensor:
        with torch.autocast(device_type=student.device.type, enabled=False):
            lead = student.shape[:-1]
            vocab = student.shape[-1]
            s2 = _as_2d_contiguous(student)
            t2 = _as_2d_contiguous(teacher.detach())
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
            )
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(s2, t2, lse_s, lse_t, k_s)
            ctx.temperature = temp
            ctx.beta = b
            ctx.orig_shape = student.shape
        return out.view(lead)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        s2, t2, lse_s, lse_t, k_s = ctx.saved_tensors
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
                BLOCK=_BWD_BLOCK,
                num_warps=8,
            )
        return grad.view(ctx.orig_shape), None, None, None


def fused_reverse_kl_vocab_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Vocab-summed fp32 reverse KL ``T**2 * sum_v p_s(v) * (log p_s(v) - log p_t(v))`` with detached teacher."""
    if student_logits.shape == teacher_logits.shape and student_logits.dim() >= 1 and student_logits.numel() == 0:
        return _empty_connected_zeros(student_logits.shape[:-1], student_logits.device, torch.float32, student_logits)
    if not _can_use_triton(student_logits, teacher_logits, float(temperature)):
        return _eager_reverse_kl_vocab_sum(student_logits, teacher_logits, temperature)
    return _ReverseKLFn.apply(student_logits, teacher_logits, float(temperature))


def fused_generalized_jsd_vocab_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    beta: float = 0.5,
) -> torch.Tensor:
    """Vocab-summed fp32 generalized JSD ``T**2 * (beta * KL(q || M) + (1 - beta) * KL(p || M))`` with detached teacher."""
    beta_f = float(beta)
    if not 0.0 <= beta_f <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if student_logits.shape == teacher_logits.shape and student_logits.dim() >= 1 and student_logits.numel() == 0:
        return _empty_connected_zeros(student_logits.shape[:-1], student_logits.device, torch.float32, student_logits)
    if beta_f == 1.0:
        return fused_reverse_kl_vocab_sum(student_logits, teacher_logits, temperature=temperature)
    if beta_f == 0.0:
        return _eager_forward_kl_vocab_sum(student_logits, teacher_logits, temperature)
    if not _can_use_triton(student_logits, teacher_logits, float(temperature)):
        return _eager_generalized_jsd_vocab_sum(student_logits, teacher_logits, temperature, beta_f)
    return _GeneralizedJSDFn.apply(student_logits, teacher_logits, float(temperature), beta_f)
