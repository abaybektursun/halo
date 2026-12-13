"""Fused zero-spill, atomic-free Triton kernel for Muse Glimmer weightless QK-RMSNorm + query scaling + optional RoPE.

Takes ``q`` (``[B, S, H_q, D]``) and ``k`` (``[B, S, H_k, D]``) directly from ``q_proj``/``k_proj``, computes exact
fp32 weightless RMSNorm, scales queries by ``qk_scale_factor``, applies rotate-half RoPE when ``cos``/``sin`` are
provided (sliding layers) or skips RoPE on NoPE full-attention layers, and writes outputs directly in contiguous
``[B, H, S, D]`` layout ready for FlashAttention/SDPA. Backward runs in one single atomic-free kernel launch.
Default-on via ``HALO_FUSED_MUSE_GLIMMER_QK_ROPE`` (set ``=0`` to opt out).
"""

from __future__ import annotations

import math
import os

import torch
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

__all__ = [
    "eager_muse_glimmer_qk_norm_rope",
    "fused_muse_glimmer_qk_norm_rope",
    "fused_muse_glimmer_qk_norm_rope_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_DEFAULT_BLOCK_H = 4


def fused_muse_glimmer_qk_norm_rope_enabled() -> bool:
    """Return whether the fused Muse Glimmer QK-Norm + q_scale + RoPE kernel is enabled."""
    return env_flag("HALO_FUSED_MUSE_GLIMMER_QK_ROPE", True)


_TRITON_INTERPRET_ACTIVE = bool(_HAS_TRITON and os.environ.get("TRITON_INTERPRET") == "1")


def _triton_interpret_enabled() -> bool:
    return _TRITON_INTERPRET_ACTIVE and os.environ.get("TRITON_INTERPRET") == "1"


def _use_autotuned_launch(device: torch.device) -> bool:
    return device.type == "cuda" and not _triton_interpret_enabled()


def _is_plain_tensor(t: torch.Tensor) -> bool:
    return type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor)


def _ensure_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _normalize_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    batch_size: int,
    seq_len: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
    half = head_dim // 2
    if cos.shape != sin.shape:
        return None
    if cos.ndim == 2:
        if cos.shape[0] != seq_len or cos.shape[1] not in (half, head_dim):
            return None
        c = cos[:, :half] if cos.shape[1] == head_dim else cos
        s = sin[:, :half] if sin.shape[1] == head_dim else sin
        return c, s, False
    if cos.ndim == 3:
        if cos.shape[0] not in (1, batch_size) or cos.shape[1] != seq_len or cos.shape[2] not in (half, head_dim):
            return None
        c = cos[..., :half] if cos.shape[2] == head_dim else cos
        s = sin[..., :half] if sin.shape[2] == head_dim else sin
        if c.shape[0] == 1:
            return c.squeeze(0), s.squeeze(0), False
        return c, s, True
    return None


def eager_muse_glimmer_qk_norm_rope(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    eps: float = 1e-5,
    q_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 reference matching ``MuseGlimmerTextAttention`` QK-norm + q_scale + optional RoPE,
    returning ``[B, H, S, D]`` query and key tensors."""
    q = q_bshd.transpose(1, 2)
    k = k_bshd.transpose(1, 2)
    eps_f = float(eps)
    q_f = q.float()
    k_f = k.float()
    q_n = (q_f * torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + eps_f)).type_as(q) * float(q_scale)
    k_n = (k_f * torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + eps_f)).type_as(k)
    if cos is not None and sin is not None:
        half = q_n.shape[-1] // 2
        c = cos.unsqueeze(1) if cos.ndim == 3 else cos.unsqueeze(0).unsqueeze(0)
        s = sin.unsqueeze(1) if sin.ndim == 3 else sin.unsqueeze(0).unsqueeze(0)
        if c.shape[-1] == half:
            c = torch.cat([c, c], dim=-1)
            s = torch.cat([s, s], dim=-1)
        q_rot = torch.cat((-q_n[..., half:], q_n[..., :half]), dim=-1)
        k_rot = torch.cat((-k_n[..., half:], k_n[..., :half]), dim=-1)
        q_n = (q_n * c) + (q_rot * s)
        k_n = (k_n * c) + (k_rot * s)
    return q_n, k_n


def _can_use_triton_qk_norm_rope(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    q_scale: float,
) -> bool:
    if not (
        _HAS_TRITON
        and fused_muse_glimmer_qk_norm_rope_enabled()
        and (q_bshd.is_cuda or _triton_interpret_enabled())
        and not torch.compiler.is_compiling()
        and _is_plain_tensor(q_bshd)
        and _is_plain_tensor(k_bshd)
        and q_bshd.device == k_bshd.device
        and q_bshd.ndim == 4
        and k_bshd.ndim == 4
        and q_bshd.shape[0] == k_bshd.shape[0]
        and q_bshd.shape[1] == k_bshd.shape[1]
        and q_bshd.shape[3] == k_bshd.shape[3]
        and q_bshd.shape[3] > 0
        and (q_bshd.shape[3] % 2) == 0
        and q_bshd.dtype in _TRITON_DTYPES
        and k_bshd.dtype in _TRITON_DTYPES
        and math.isfinite(eps)
        and eps > 0.0
        and math.isfinite(q_scale)
    ):
        return False
    if (cos is None) != (sin is None):
        return False
    if cos is not None:
        assert sin is not None
        if not (
            _is_plain_tensor(cos)
            and _is_plain_tensor(sin)
            and cos.device == q_bshd.device
            and sin.device == q_bshd.device
            and cos.dtype in _TRITON_DTYPES
            and sin.dtype in _TRITON_DTYPES
            and not (torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad))
        ):
            return False
        return _normalize_cos_sin(cos, sin, q_bshd.shape[0], q_bshd.shape[1], q_bshd.shape[3]) is not None
    return True


if _HAS_TRITON:
    _FWD_CONFIGS = [
        triton.Config({"BLOCK_H": 4}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_H": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 8}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 8}, num_warps=8, num_stages=1),
    ]

    _BWD_CONFIGS = [
        triton.Config({"BLOCK_H": 2}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_H": 4}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_H": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 8}, num_warps=4, num_stages=1),
    ]

    def _prune_head_configs(configs, named_args, **_kwargs):
        d = named_args.get("D", 128)
        if d > 256:
            max_bh = 2 if d > 512 else 4
            pruned = [c for c in configs if c.kwargs["BLOCK_H"] <= max_bh]
            return pruned or configs[:1]
        return configs

    @triton.jit(do_not_specialize=["S"])
    def _qk_norm_rope_fwd_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        oq_ptr,
        ok_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        stride_qb,
        stride_qs,
        stride_qh,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_oqb,
        stride_oqh,
        stride_oqs,
        stride_okb,
        stride_okh,
        stride_oks,
        stride_cos_b,
        stride_cos_s,
        stride_sin_b,
        stride_sin_s,
        S,
        H_q,
        H_k,
        q_scale,
        eps,
        D: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        BATCHED_COS: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid64 = pid.to(tl.int64)
        b64 = (pid // S).to(tl.int64)
        s64 = (pid % S).to(tl.int64)

        offs_d = tl.arange(0, BLOCK_HALF)
        mask_d = offs_d < HALF
        inv_D = 1.0 / D

        if HAS_ROPE:
            if BATCHED_COS:
                cos_off = b64 * stride_cos_b + s64 * stride_cos_s + offs_d
                sin_off = b64 * stride_sin_b + s64 * stride_sin_s + offs_d
            else:
                cos_off = s64 * stride_cos_s + offs_d
                sin_off = s64 * stride_sin_s + offs_d
            c_s = tl.load(cos_ptr + cos_off, mask=mask_d, other=0.0).to(tl.float32)
            sn_s = tl.load(sin_ptr + sin_off, mask=mask_d, other=0.0).to(tl.float32)

        q_base = q_ptr + b64 * stride_qb + s64 * stride_qs
        oq_base = oq_ptr + b64 * stride_oqb + s64 * stride_oqs
        for h_start in range(0, H_q, BLOCK_H):
            offs_h = h_start + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H_q
            mask_hd = mask_h[:, None] & mask_d[None, :]
            h_in_q = offs_h[:, None].to(tl.int64) * stride_qh
            q1 = tl.load(q_base + h_in_q + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
            q2 = tl.load(q_base + h_in_q + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)

            sum_sq = tl.sum(q1 * q1 + q2 * q2, axis=1)
            rstd = tl.rsqrt(sum_sq * inv_D + eps)
            if SAVE_RSTD:
                tl.store(rstd_q_ptr + pid64 * H_q + offs_h.to(tl.int64), rstd, mask=mask_h)
            scale_col = (rstd * q_scale)[:, None]
            x1 = q1 * scale_col
            x2 = q2 * scale_col

            if HAS_ROPE:
                r1 = x1 * c_s[None, :] - x2 * sn_s[None, :]
                r2 = x2 * c_s[None, :] + x1 * sn_s[None, :]
            else:
                r1 = x1
                r2 = x2

            h_out_q = offs_h[:, None].to(tl.int64) * stride_oqh
            tl.store(oq_base + h_out_q + offs_d[None, :], r1.to(oq_ptr.dtype.element_ty), mask=mask_hd)
            tl.store(oq_base + h_out_q + HALF + offs_d[None, :], r2.to(oq_ptr.dtype.element_ty), mask=mask_hd)

        k_base = k_ptr + b64 * stride_kb + s64 * stride_ks
        ok_base = ok_ptr + b64 * stride_okb + s64 * stride_oks
        for h_start in range(0, H_k, BLOCK_H):
            offs_h = h_start + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H_k
            mask_hd = mask_h[:, None] & mask_d[None, :]
            h_in_k = offs_h[:, None].to(tl.int64) * stride_kh
            k1 = tl.load(k_base + h_in_k + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
            k2 = tl.load(k_base + h_in_k + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)

            sum_sq = tl.sum(k1 * k1 + k2 * k2, axis=1)
            rstd = tl.rsqrt(sum_sq * inv_D + eps)
            if SAVE_RSTD:
                tl.store(rstd_k_ptr + pid64 * H_k + offs_h.to(tl.int64), rstd, mask=mask_h)
            rstd_col = rstd[:, None]
            x1 = k1 * rstd_col
            x2 = k2 * rstd_col

            if HAS_ROPE:
                r1 = x1 * c_s[None, :] - x2 * sn_s[None, :]
                r2 = x2 * c_s[None, :] + x1 * sn_s[None, :]
            else:
                r1 = x1
                r2 = x2

            h_out_k = offs_h[:, None].to(tl.int64) * stride_okh
            tl.store(ok_base + h_out_k + offs_d[None, :], r1.to(ok_ptr.dtype.element_ty), mask=mask_hd)
            tl.store(ok_base + h_out_k + HALF + offs_d[None, :], r2.to(ok_ptr.dtype.element_ty), mask=mask_hd)

    @triton.jit(do_not_specialize=["S"])
    def _qk_norm_rope_bwd_kernel(
        q_ptr,
        k_ptr,
        doq_ptr,
        dok_ptr,
        cos_ptr,
        sin_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        dq_ptr,
        dk_ptr,
        stride_qb,
        stride_qs,
        stride_qh,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_doqb,
        stride_doqh,
        stride_doqs,
        stride_dokb,
        stride_dokh,
        stride_doks,
        stride_dqb,
        stride_dqs,
        stride_dqh,
        stride_dkb,
        stride_dks,
        stride_dkh,
        stride_cos_b,
        stride_cos_s,
        stride_sin_b,
        stride_sin_s,
        S,
        H_q,
        H_k,
        q_scale,
        D: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        BATCHED_COS: tl.constexpr,
        NEED_Q: tl.constexpr,
        NEED_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid64 = pid.to(tl.int64)
        b64 = (pid // S).to(tl.int64)
        s64 = (pid % S).to(tl.int64)

        offs_d = tl.arange(0, BLOCK_HALF)
        mask_d = offs_d < HALF
        inv_D = 1.0 / D

        if HAS_ROPE:
            if BATCHED_COS:
                cos_off = b64 * stride_cos_b + s64 * stride_cos_s + offs_d
                sin_off = b64 * stride_sin_b + s64 * stride_sin_s + offs_d
            else:
                cos_off = s64 * stride_cos_s + offs_d
                sin_off = s64 * stride_sin_s + offs_d
            c_s = tl.load(cos_ptr + cos_off, mask=mask_d, other=0.0).to(tl.float32)
            sn_s = tl.load(sin_ptr + sin_off, mask=mask_d, other=0.0).to(tl.float32)

        if NEED_Q:
            q_base = q_ptr + b64 * stride_qb + s64 * stride_qs
            doq_base = doq_ptr + b64 * stride_doqb + s64 * stride_doqs
            dq_base = dq_ptr + b64 * stride_dqb + s64 * stride_dqs
            for h_start in range(0, H_q, BLOCK_H):
                offs_h = h_start + tl.arange(0, BLOCK_H)
                mask_h = offs_h < H_q
                mask_hd = mask_h[:, None] & mask_d[None, :]
                h_q = offs_h[:, None].to(tl.int64) * stride_qh
                h_doq = offs_h[:, None].to(tl.int64) * stride_doqh
                h_dq = offs_h[:, None].to(tl.int64) * stride_dqh

                q1 = tl.load(q_base + h_q + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                q2 = tl.load(q_base + h_q + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                do1 = tl.load(doq_base + h_doq + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                do2 = tl.load(doq_base + h_doq + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)

                rstd = tl.load(rstd_q_ptr + pid64 * H_q + offs_h.to(tl.int64), mask=mask_h, other=0.0)
                rstd_col = rstd[:, None]
                n_hat1 = q1 * rstd_col
                n_hat2 = q2 * rstd_col

                if HAS_ROPE:
                    dx1 = do1 * c_s[None, :] + do2 * sn_s[None, :]
                    dx2 = do2 * c_s[None, :] - do1 * sn_s[None, :]
                else:
                    dx1 = do1
                    dx2 = do2

                dy1 = dx1 * q_scale
                dy2 = dx2 * q_scale
                dot = tl.sum(dy1 * n_hat1 + dy2 * n_hat2, axis=1) * inv_D
                dot_col = dot[:, None]
                dq1 = rstd_col * (dy1 - n_hat1 * dot_col)
                dq2 = rstd_col * (dy2 - n_hat2 * dot_col)

                tl.store(dq_base + h_dq + offs_d[None, :], dq1.to(dq_ptr.dtype.element_ty), mask=mask_hd)
                tl.store(dq_base + h_dq + HALF + offs_d[None, :], dq2.to(dq_ptr.dtype.element_ty), mask=mask_hd)

        if NEED_K:
            k_base = k_ptr + b64 * stride_kb + s64 * stride_ks
            dok_base = dok_ptr + b64 * stride_dokb + s64 * stride_doks
            dk_base = dk_ptr + b64 * stride_dkb + s64 * stride_dks
            for h_start in range(0, H_k, BLOCK_H):
                offs_h = h_start + tl.arange(0, BLOCK_H)
                mask_h = offs_h < H_k
                mask_hd = mask_h[:, None] & mask_d[None, :]
                h_k = offs_h[:, None].to(tl.int64) * stride_kh
                h_dok = offs_h[:, None].to(tl.int64) * stride_dokh
                h_dk = offs_h[:, None].to(tl.int64) * stride_dkh

                k1 = tl.load(k_base + h_k + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                k2 = tl.load(k_base + h_k + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                do1 = tl.load(dok_base + h_dok + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                do2 = tl.load(dok_base + h_dok + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)

                rstd = tl.load(rstd_k_ptr + pid64 * H_k + offs_h.to(tl.int64), mask=mask_h, other=0.0)
                rstd_col = rstd[:, None]
                n_hat1 = k1 * rstd_col
                n_hat2 = k2 * rstd_col

                if HAS_ROPE:
                    dx1 = do1 * c_s[None, :] + do2 * sn_s[None, :]
                    dx2 = do2 * c_s[None, :] - do1 * sn_s[None, :]
                else:
                    dx1 = do1
                    dx2 = do2

                dot = tl.sum(dx1 * n_hat1 + dx2 * n_hat2, axis=1) * inv_D
                dot_col = dot[:, None]
                dk1 = rstd_col * (dx1 - n_hat1 * dot_col)
                dk2 = rstd_col * (dx2 - n_hat2 * dot_col)

                tl.store(dk_base + h_dk + offs_d[None, :], dk1.to(dk_ptr.dtype.element_ty), mask=mask_hd)
                tl.store(dk_base + h_dk + HALF + offs_d[None, :], dk2.to(dk_ptr.dtype.element_ty), mask=mask_hd)

    _qk_norm_rope_fwd_autotuned = triton.autotune(
        configs=_FWD_CONFIGS,
        key=["H_q", "H_k", "D"],
        prune_configs_by={"early_config_prune": _prune_head_configs},
    )(_qk_norm_rope_fwd_kernel)

    _qk_norm_rope_bwd_autotuned = triton.autotune(
        configs=_BWD_CONFIGS,
        key=["H_q", "H_k", "D"],
        prune_configs_by={"early_config_prune": _prune_head_configs},
    )(_qk_norm_rope_bwd_kernel)


def _cos_sin_strides(
    cos_c: torch.Tensor | None, sin_c: torch.Tensor | None, batched_cos: bool
) -> tuple[int, int, int, int]:
    if cos_c is None or sin_c is None:
        return 0, 0, 0, 0
    if batched_cos:
        return cos_c.stride(0), cos_c.stride(1), sin_c.stride(0), sin_c.stride(1)
    return 0, cos_c.stride(0), 0, sin_c.stride(0)


class _MuseGlimmerQKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        q_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H_q, D = q_bshd.shape
        H_k = k_bshd.shape[2]
        total_tokens = B * S
        need_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        has_rope = cos is not None and sin is not None

        with torch.autocast(device_type=q_bshd.device.type, enabled=False):
            q_c = _ensure_last_dim_contiguous(q_bshd)
            k_c = _ensure_last_dim_contiguous(k_bshd)
            batched_cos = False
            cos_c: torch.Tensor | None = None
            sin_c: torch.Tensor | None = None
            if has_rope:
                assert cos is not None and sin is not None
                normed = _normalize_cos_sin(cos, sin, B, S, D)
                assert normed is not None
                c_half, s_half, batched_cos = normed
                cos_c = _ensure_last_dim_contiguous(c_half)
                sin_c = _ensure_last_dim_contiguous(s_half)

            oq = torch.empty((B, H_q, S, D), device=q_c.device, dtype=q_c.dtype)
            ok = torch.empty((B, H_k, S, D), device=k_c.device, dtype=k_c.dtype)
            rstd_q = torch.empty((B, S, H_q), device=q_c.device, dtype=torch.float32) if need_grad else oq
            rstd_k = torch.empty((B, S, H_k), device=k_c.device, dtype=torch.float32) if need_grad else ok

            if total_tokens > 0 and (H_q > 0 or H_k > 0):
                HALF = D // 2
                BLOCK_HALF = triton.next_power_of_2(HALF)
                sc_b, sc_s, ss_b, ss_s = _cos_sin_strides(cos_c, sin_c, batched_cos)
                args = (
                    q_c,
                    k_c,
                    cos_c if cos_c is not None else q_c,
                    sin_c if sin_c is not None else k_c,
                    oq,
                    ok,
                    rstd_q,
                    rstd_k,
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    k_c.stride(0),
                    k_c.stride(1),
                    k_c.stride(2),
                    oq.stride(0),
                    oq.stride(1),
                    oq.stride(2),
                    ok.stride(0),
                    ok.stride(1),
                    ok.stride(2),
                    sc_b,
                    sc_s,
                    ss_b,
                    ss_s,
                    S,
                    H_q,
                    H_k,
                    float(q_scale),
                    float(eps),
                )
                kwargs = {
                    "D": D,
                    "HALF": HALF,
                    "BLOCK_HALF": BLOCK_HALF,
                    "HAS_ROPE": has_rope,
                    "BATCHED_COS": batched_cos,
                    "SAVE_RSTD": need_grad,
                }
                if _use_autotuned_launch(q_c.device):
                    _qk_norm_rope_fwd_autotuned[(total_tokens,)](*args, **kwargs)
                else:
                    _qk_norm_rope_fwd_kernel[(total_tokens,)](*args, BLOCK_H=_DEFAULT_BLOCK_H, **kwargs)

        if need_grad:
            empty = q_c.new_empty(0)
            ctx.save_for_backward(
                q_c,
                k_c,
                cos_c if cos_c is not None else empty,
                sin_c if sin_c is not None else empty,
                rstd_q,
                rstd_k,
            )
            ctx.has_rope = has_rope
            ctx.batched_cos = batched_cos
            ctx.q_scale = float(q_scale)
        return oq, ok

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_oq: torch.Tensor | None, grad_ok: torch.Tensor | None):
        need_q = bool(ctx.needs_input_grad[0])
        need_k = bool(ctx.needs_input_grad[1])
        if not (need_q or need_k):
            return None, None, None, None, None, None

        q_c, k_c, cos_saved, sin_saved, rstd_q, rstd_k = ctx.saved_tensors
        B, S, H_q, D = q_c.shape
        H_k = k_c.shape[2]
        total_tokens = B * S

        with torch.autocast(device_type=q_c.device.type, enabled=False):
            if total_tokens == 0 or (H_q == 0 and H_k == 0):
                dq = torch.zeros_like(q_c) if need_q else None
                dk = torch.zeros_like(k_c) if need_k else None
                return dq, dk, None, None, None, None

            if need_q:
                if grad_oq is None:
                    doq = torch.zeros((B, H_q, S, D), device=q_c.device, dtype=q_c.dtype)
                else:
                    doq = _ensure_last_dim_contiguous(grad_oq)
                    if doq.dtype != q_c.dtype:
                        doq = doq.to(q_c.dtype)
                dq = torch.empty((B, S, H_q, D), device=q_c.device, dtype=q_c.dtype)
            else:
                doq = q_c
                dq = q_c

            if need_k:
                if grad_ok is None:
                    dok = torch.zeros((B, H_k, S, D), device=k_c.device, dtype=k_c.dtype)
                else:
                    dok = _ensure_last_dim_contiguous(grad_ok)
                    if dok.dtype != k_c.dtype:
                        dok = dok.to(k_c.dtype)
                dk = torch.empty((B, S, H_k, D), device=k_c.device, dtype=k_c.dtype)
            else:
                dok = k_c
                dk = k_c

            HALF = D // 2
            BLOCK_HALF = triton.next_power_of_2(HALF)
            cos_arg = cos_saved if ctx.has_rope else None
            sin_arg = sin_saved if ctx.has_rope else None
            sc_b, sc_s, ss_b, ss_s = _cos_sin_strides(cos_arg, sin_arg, ctx.batched_cos)

            bwd_args = (
                q_c,
                k_c,
                doq,
                dok,
                cos_saved if ctx.has_rope else q_c,
                sin_saved if ctx.has_rope else k_c,
                rstd_q,
                rstd_k,
                dq,
                dk,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                doq.stride(0) if need_q else 0,
                doq.stride(1) if need_q else 0,
                doq.stride(2) if need_q else 0,
                dok.stride(0) if need_k else 0,
                dok.stride(1) if need_k else 0,
                dok.stride(2) if need_k else 0,
                dq.stride(0),
                dq.stride(1),
                dq.stride(2),
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                sc_b,
                sc_s,
                ss_b,
                ss_s,
                S,
                H_q,
                H_k,
                ctx.q_scale,
            )
            bwd_kwargs = {
                "D": D,
                "HALF": HALF,
                "BLOCK_HALF": BLOCK_HALF,
                "HAS_ROPE": ctx.has_rope,
                "BATCHED_COS": ctx.batched_cos,
                "NEED_Q": need_q,
                "NEED_K": need_k,
            }
            if _use_autotuned_launch(q_c.device):
                _qk_norm_rope_bwd_autotuned[(total_tokens,)](*bwd_args, **bwd_kwargs)
            else:
                _qk_norm_rope_bwd_kernel[(total_tokens,)](*bwd_args, BLOCK_H=_DEFAULT_BLOCK_H, **bwd_kwargs)

        return (dq if need_q else None), (dk if need_k else None), None, None, None, None


def fused_muse_glimmer_qk_norm_rope(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    *,
    eps: float = 1e-5,
    q_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute weightless Q/K RMSNorm + ``q * q_scale`` + optional RoPE, returning ``[B, H, S, D]``."""
    eps_f = float(eps)
    scale_f = float(q_scale)
    if not _can_use_triton_qk_norm_rope(q_bshd, k_bshd, cos, sin, eps_f, scale_f):
        return eager_muse_glimmer_qk_norm_rope(q_bshd, k_bshd, cos, sin, eps=eps_f, q_scale=scale_f)
    return _MuseGlimmerQKNormRopeFn.apply(q_bshd, k_bshd, cos, sin, eps_f, scale_f)
