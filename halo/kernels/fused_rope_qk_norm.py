# Copyright 2026 Halo Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused zero-spill Triton kernel for QK-RMSNorm + rotate-half RoPE (+ optional scale),
default-on via ``HALO_FUSED_ROPE_QK_NORM`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out).

Promoted Kernel #17 v2 winner (2.574x F+B vs ``torch.compile`` on bare-metal H200 SXM, 0B spill,
up from 1.7572x v1):
- 1-CTA-per-token forward grid ``(B * S,)`` with autotuned ``(BLOCK_H, num_warps, num_stages=2)``
  and hoisted per-token ``cos * scale`` / ``sin * scale`` rotary loads;
- Separate Q/K head loops (zero live-weight doubling) supporting both MHA (``Hq == Hk``) and GQA
  (``Hq != Hk``) as well as arbitrary even head dimensions (including non-power-of-two
  ``D`` such as 48, 96, 192);
- Zero-copy strided last-dim-contiguous input support (eliminating ``.contiguous()`` HBM copies on
  chunked Q/gate projections in Qwen3.5/QSA and sliced HuggingFace ``cos[..., :D//2]`` tables),
  with a fast linear-index ``ALL_CONTIG=True`` specialization for contiguous tensors;
- Persistent SM-scaled backward stage 1 ``min(B * S, num_sms * 8)`` + deterministic 2-stage
  ``part_dw`` reduction (zero ``tl.atomic_add``), plus an inference ``SAVE_IRM=False`` fast path.
"""

from __future__ import annotations

import math
import os

import torch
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

__all__ = [
    "eager_rope_qk_norm_scale",
    "fused_rope_qk_norm_enabled",
    "fused_rope_qk_norm_scale",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SM_COUNT_CACHE: dict[int, int] = {}
_DEFAULT_BLOCK_H = 4
_REDUCE_MAX_BD = 128
_REDUCE_BLOCK_C = 64


def fused_rope_qk_norm_enabled() -> bool:
    """Return whether the fused Triton QK-RMSNorm + RoPE (+ scale) kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_ROPE_QK_NORM", True)


def _get_num_sms(device: torch.device) -> int:
    if device.type != "cuda":
        return 1
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _SM_COUNT_CACHE.get(idx)
    if count is None:
        count = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = count
    return count


def _ensure_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _use_autotuned_launch(device: torch.device) -> bool:
    return device.type == "cuda" and os.environ.get("TRITON_INTERPRET") != "1"


def _normalize_cos_sin(
    cos: torch.Tensor,
    sin: torch.Tensor,
    batch_size: int,
    seq_len: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
    """Validate and normalize ``cos``/``sin`` to ``[S, D//2]`` (``batched=False``) or ``[B, S, D//2]`` (``batched=True``).

    Accepts canonical half-width ``[..., D//2]`` tables as well as standard HuggingFace
    duplicated rotate-half ``[..., D]`` tables (where ``[..., :D//2]`` holds the half frequencies).
    Returns ``None`` if shapes are incompatible.
    """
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


def eager_rope_qk_norm_scale(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float = 1e-6,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32-accumulated reference for QK-RMSNorm + rotate-half RoPE (+ optional scale)."""
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4-D [B, S, H, D] q and k tensors, got {tuple(q.shape)} and {tuple(k.shape)}")
    B, S, _hq, D = q.shape
    if k.shape[0] != B or k.shape[1] != S or k.shape[3] != D:
        raise ValueError(f"Incompatible q {tuple(q.shape)} and k {tuple(k.shape)} shapes")
    if D == 0 or (D % 2) != 0:
        raise ValueError(f"head_dim D must be a positive even integer, got {D}")
    if q_norm_weight.shape != (D,) or k_norm_weight.shape != (D,):
        raise ValueError(
            f"Expected norm weights of shape ({D},), got {tuple(q_norm_weight.shape)} and {tuple(k_norm_weight.shape)}"
        )

    normed_cs = _normalize_cos_sin(cos, sin, B, S, D)
    if normed_cs is None:
        raise ValueError(f"Incompatible cos/sin shapes {tuple(cos.shape)}/{tuple(sin.shape)} for B={B}, S={S}, D={D}")
    c_half, s_half, batched_cos = normed_cs
    eps_f = float(eps)
    scale_f = 1.0 if scale is None else float(scale)
    half = D // 2

    if batched_cos:
        c = c_half.float().unsqueeze(2)
        s = s_half.float().unsqueeze(2)
    else:
        c = c_half.float().unsqueeze(0).unsqueeze(2)
        s = s_half.float().unsqueeze(0).unsqueeze(2)

    def _apply(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        n = tf * torch.rsqrt((tf * tf).mean(dim=-1, keepdim=True) + eps_f) * w.float()
        x1, x2 = n[..., :half], n[..., half:]
        r1 = x1 * c - x2 * s
        r2 = x2 * c + x1 * s
        out = torch.cat([r1, r2], dim=-1)
        if scale_f != 1.0:
            out = out * scale_f
        return out.to(t.dtype)

    return _apply(q, q_norm_weight), _apply(k, k_norm_weight)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton_rope_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float,
    scale: float,
) -> bool:
    if not (
        _HAS_TRITON
        and fused_rope_qk_norm_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(q)
        and _is_plain_cuda_tensor(k)
        and _is_plain_cuda_tensor(cos)
        and _is_plain_cuda_tensor(sin)
        and _is_plain_cuda_tensor(q_norm_weight)
        and _is_plain_cuda_tensor(k_norm_weight)
        and q.device == k.device == cos.device == sin.device == q_norm_weight.device == k_norm_weight.device
        and q.ndim == 4
        and k.ndim == 4
        and q.shape[0] == k.shape[0]
        and q.shape[1] == k.shape[1]
        and q.shape[3] == k.shape[3]
        and q.shape[3] > 0
        and (q.shape[3] % 2) == 0
        and q_norm_weight.shape == (q.shape[3],)
        and k_norm_weight.shape == (q.shape[3],)
        and q.dtype in _TRITON_DTYPES
        and k.dtype in _TRITON_DTYPES
        and cos.dtype in _TRITON_DTYPES
        and sin.dtype in _TRITON_DTYPES
        and q_norm_weight.dtype in _TRITON_DTYPES
        and k_norm_weight.dtype in _TRITON_DTYPES
        and math.isfinite(eps)
        and eps > 0.0
        and math.isfinite(scale)
        and not (torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad))
    ):
        return False
    return _normalize_cos_sin(cos, sin, q.shape[0], q.shape[1], q.shape[3]) is not None


if _HAS_TRITON:
    _FWD_CONFIGS = [
        triton.Config({"BLOCK_H": 4}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_H": 4}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_H": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_H": 8}, num_warps=8, num_stages=2),
    ]

    _BWD_CONFIGS = [
        triton.Config({"BLOCK_H": 2}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_H": 4}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_H": 4}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_H": 8}, num_warps=4, num_stages=2),
    ]

    def _prune_head_configs(configs, named_args, **_kwargs):
        d = named_args.get("D", 128)
        if d > 256:
            max_bh = 2 if d > 512 else 4
            pruned = [c for c in configs if c.kwargs["BLOCK_H"] <= max_bh]
            return pruned or configs[:1]
        return configs

    @triton.jit(do_not_specialize=["S"])
    def _fwd_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        wq_ptr,
        wk_ptr,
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
        stride_cos_b,
        stride_cos_s,
        stride_sin_b,
        stride_sin_s,
        S,
        H_q,
        H_k,
        scale,
        eps,
        D: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_H: tl.constexpr,
        ALL_CONTIG: tl.constexpr,
        BATCHED_COS: tl.constexpr,
        SAVE_IRM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pid64 = pid.to(tl.int64)
        s64 = (pid % S).to(tl.int64)
        if BATCHED_COS or (not ALL_CONTIG):
            b64 = (pid // S).to(tl.int64)

        offs_d = tl.arange(0, BLOCK_HALF)
        mask_d = offs_d < HALF
        inv_D = 1.0 / D

        if BATCHED_COS:
            cos_off = b64 * stride_cos_b + s64 * stride_cos_s + offs_d
            sin_off = b64 * stride_sin_b + s64 * stride_sin_s + offs_d
        else:
            cos_off = s64 * stride_cos_s + offs_d
            sin_off = s64 * stride_sin_s + offs_d
        c_s = tl.load(cos_ptr + cos_off, mask=mask_d, other=0.0).to(tl.float32) * scale
        sn_s = tl.load(sin_ptr + sin_off, mask=mask_d, other=0.0).to(tl.float32) * scale

        # Q branch (contiguous outputs oq_ptr always written linearly)
        wq1 = tl.load(wq_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wq2 = tl.load(wq_ptr + HALF + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if not ALL_CONTIG:
            q_base = q_ptr + b64 * stride_qb + s64 * stride_qs

        for h_start in range(0, H_q, BLOCK_H):
            offs_h = h_start + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H_q
            mask_hd = mask_h[:, None] & mask_d[None, :]
            row_q = pid64 * H_q + offs_h.to(tl.int64)
            off_oq1 = row_q[:, None] * D + offs_d[None, :]
            off_oq2 = off_oq1 + HALF

            if ALL_CONTIG:
                q1 = tl.load(q_ptr + off_oq1, mask=mask_hd, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + off_oq2, mask=mask_hd, other=0.0).to(tl.float32)
            else:
                h_offs_q = offs_h[:, None].to(tl.int64) * stride_qh
                q1 = tl.load(q_base + h_offs_q + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                q2 = tl.load(q_base + h_offs_q + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)

            sum_sq = tl.sum(q1 * q1 + q2 * q2, axis=1)
            rstd = 1.0 / tl.sqrt(sum_sq * inv_D + eps)
            if SAVE_IRM:
                tl.store(rstd_q_ptr + row_q, rstd, mask=mask_h)
            rstd_col = rstd[:, None]

            x1 = q1 * rstd_col * wq1[None, :]
            x2 = q2 * rstd_col * wq2[None, :]
            r1 = x1 * c_s[None, :] - x2 * sn_s[None, :]
            r2 = x2 * c_s[None, :] + x1 * sn_s[None, :]

            tl.store(oq_ptr + off_oq1, r1.to(oq_ptr.dtype.element_ty), mask=mask_hd)
            tl.store(oq_ptr + off_oq2, r2.to(oq_ptr.dtype.element_ty), mask=mask_hd)

        # K branch (contiguous outputs ok_ptr always written linearly)
        wk1 = tl.load(wk_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wk2 = tl.load(wk_ptr + HALF + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if not ALL_CONTIG:
            k_base = k_ptr + b64 * stride_kb + s64 * stride_ks

        for h_start in range(0, H_k, BLOCK_H):
            offs_h = h_start + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H_k
            mask_hd = mask_h[:, None] & mask_d[None, :]
            row_k = pid64 * H_k + offs_h.to(tl.int64)
            off_ok1 = row_k[:, None] * D + offs_d[None, :]
            off_ok2 = off_ok1 + HALF

            if ALL_CONTIG:
                k1 = tl.load(k_ptr + off_ok1, mask=mask_hd, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + off_ok2, mask=mask_hd, other=0.0).to(tl.float32)
            else:
                h_offs_k = offs_h[:, None].to(tl.int64) * stride_kh
                k1 = tl.load(k_base + h_offs_k + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                k2 = tl.load(k_base + h_offs_k + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)

            sum_sq = tl.sum(k1 * k1 + k2 * k2, axis=1)
            rstd = 1.0 / tl.sqrt(sum_sq * inv_D + eps)
            if SAVE_IRM:
                tl.store(rstd_k_ptr + row_k, rstd, mask=mask_h)
            rstd_col = rstd[:, None]

            x1 = k1 * rstd_col * wk1[None, :]
            x2 = k2 * rstd_col * wk2[None, :]
            r1 = x1 * c_s[None, :] - x2 * sn_s[None, :]
            r2 = x2 * c_s[None, :] + x1 * sn_s[None, :]

            tl.store(ok_ptr + off_ok1, r1.to(ok_ptr.dtype.element_ty), mask=mask_hd)
            tl.store(ok_ptr + off_ok2, r2.to(ok_ptr.dtype.element_ty), mask=mask_hd)

    @triton.jit(do_not_specialize=["N", "S"])
    def _bwd_kernel(
        q_ptr,
        k_ptr,
        doq_ptr,
        dok_ptr,
        cos_ptr,
        sin_ptr,
        wq_ptr,
        wk_ptr,
        rstd_q_ptr,
        rstd_k_ptr,
        dq_ptr,
        dk_ptr,
        part_dw_ptr,
        stride_qb,
        stride_qs,
        stride_qh,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_doqb,
        stride_doqs,
        stride_doqh,
        stride_dokb,
        stride_doks,
        stride_dokh,
        stride_cos_b,
        stride_cos_s,
        stride_sin_b,
        stride_sin_s,
        N,
        S,
        H_q,
        H_k,
        scale,
        D: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_H: tl.constexpr,
        ALL_CONTIG: tl.constexpr,
        BATCHED_COS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_programs = tl.num_programs(0)
        offs_d = tl.arange(0, BLOCK_HALF)
        mask_d = offs_d < HALF
        inv_D = 1.0 / D

        wq1 = tl.load(wq_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wq2 = tl.load(wq_ptr + HALF + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wk1 = tl.load(wk_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        wk2 = tl.load(wk_ptr + HALF + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        dwq1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        dwq2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        dwk1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        dwk2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

        for tok in range(pid, N, n_programs):
            tok64 = tl.cast(tok, tl.int64)
            s64 = tl.cast(tok % S, tl.int64)
            if BATCHED_COS or (not ALL_CONTIG):
                b64 = tl.cast(tok // S, tl.int64)

            if BATCHED_COS:
                cos_off = b64 * stride_cos_b + s64 * stride_cos_s + offs_d
                sin_off = b64 * stride_sin_b + s64 * stride_sin_s + offs_d
            else:
                cos_off = s64 * stride_cos_s + offs_d
                sin_off = s64 * stride_sin_s + offs_d
            c_s = tl.load(cos_ptr + cos_off, mask=mask_d, other=0.0).to(tl.float32) * scale
            sn_s = tl.load(sin_ptr + sin_off, mask=mask_d, other=0.0).to(tl.float32) * scale

            # Q backward (contiguous outputs dq_ptr always written linearly)
            if not ALL_CONTIG:
                q_base = q_ptr + b64 * stride_qb + s64 * stride_qs
                doq_base = doq_ptr + b64 * stride_doqb + s64 * stride_doqs

            for h_start in range(0, H_q, BLOCK_H):
                offs_h = h_start + tl.arange(0, BLOCK_H)
                mask_h = offs_h < H_q
                mask_hd = mask_h[:, None] & mask_d[None, :]
                row_q = tok64 * H_q + offs_h.to(tl.int64)
                off_dq1 = row_q[:, None] * D + offs_d[None, :]
                off_dq2 = off_dq1 + HALF

                if ALL_CONTIG:
                    q1 = tl.load(q_ptr + off_dq1, mask=mask_hd, other=0.0).to(tl.float32)
                    q2 = tl.load(q_ptr + off_dq2, mask=mask_hd, other=0.0).to(tl.float32)
                    do1 = tl.load(doq_ptr + off_dq1, mask=mask_hd, other=0.0).to(tl.float32)
                    do2 = tl.load(doq_ptr + off_dq2, mask=mask_hd, other=0.0).to(tl.float32)
                else:
                    h_offs_q = offs_h[:, None].to(tl.int64) * stride_qh
                    h_offs_doq = offs_h[:, None].to(tl.int64) * stride_doqh
                    q1 = tl.load(q_base + h_offs_q + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                    q2 = tl.load(q_base + h_offs_q + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                    do1 = tl.load(doq_base + h_offs_doq + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                    do2 = tl.load(doq_base + h_offs_doq + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(
                        tl.float32
                    )

                rstd_col = tl.load(rstd_q_ptr + row_q, mask=mask_h, other=0.0)[:, None]
                n_hat1 = q1 * rstd_col
                n_hat2 = q2 * rstd_col

                dx1 = do1 * c_s[None, :] + do2 * sn_s[None, :]
                dx2 = do2 * c_s[None, :] - do1 * sn_s[None, :]

                dwq1_acc += tl.sum(dx1 * n_hat1, axis=0)
                dwq2_acc += tl.sum(dx2 * n_hat2, axis=0)

                dy1 = dx1 * wq1[None, :]
                dy2 = dx2 * wq2[None, :]
                dot = tl.sum(dy1 * n_hat1 + dy2 * n_hat2, axis=1) * inv_D
                dot_col = dot[:, None]

                dq1 = rstd_col * (dy1 - n_hat1 * dot_col)
                dq2 = rstd_col * (dy2 - n_hat2 * dot_col)

                tl.store(dq_ptr + off_dq1, dq1.to(dq_ptr.dtype.element_ty), mask=mask_hd)
                tl.store(dq_ptr + off_dq2, dq2.to(dq_ptr.dtype.element_ty), mask=mask_hd)

            # K backward (contiguous outputs dk_ptr always written linearly)
            if not ALL_CONTIG:
                k_base = k_ptr + b64 * stride_kb + s64 * stride_ks
                dok_base = dok_ptr + b64 * stride_dokb + s64 * stride_doks

            for h_start in range(0, H_k, BLOCK_H):
                offs_h = h_start + tl.arange(0, BLOCK_H)
                mask_h = offs_h < H_k
                mask_hd = mask_h[:, None] & mask_d[None, :]
                row_k = tok64 * H_k + offs_h.to(tl.int64)
                off_dk1 = row_k[:, None] * D + offs_d[None, :]
                off_dk2 = off_dk1 + HALF

                if ALL_CONTIG:
                    k1 = tl.load(k_ptr + off_dk1, mask=mask_hd, other=0.0).to(tl.float32)
                    k2 = tl.load(k_ptr + off_dk2, mask=mask_hd, other=0.0).to(tl.float32)
                    do1 = tl.load(dok_ptr + off_dk1, mask=mask_hd, other=0.0).to(tl.float32)
                    do2 = tl.load(dok_ptr + off_dk2, mask=mask_hd, other=0.0).to(tl.float32)
                else:
                    h_offs_k = offs_h[:, None].to(tl.int64) * stride_kh
                    h_offs_dok = offs_h[:, None].to(tl.int64) * stride_dokh
                    k1 = tl.load(k_base + h_offs_k + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                    k2 = tl.load(k_base + h_offs_k + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                    do1 = tl.load(dok_base + h_offs_dok + offs_d[None, :], mask=mask_hd, other=0.0).to(tl.float32)
                    do2 = tl.load(dok_base + h_offs_dok + HALF + offs_d[None, :], mask=mask_hd, other=0.0).to(
                        tl.float32
                    )

                rstd_col = tl.load(rstd_k_ptr + row_k, mask=mask_h, other=0.0)[:, None]
                n_hat1 = k1 * rstd_col
                n_hat2 = k2 * rstd_col

                dx1 = do1 * c_s[None, :] + do2 * sn_s[None, :]
                dx2 = do2 * c_s[None, :] - do1 * sn_s[None, :]

                dwk1_acc += tl.sum(dx1 * n_hat1, axis=0)
                dwk2_acc += tl.sum(dx2 * n_hat2, axis=0)

                dy1 = dx1 * wk1[None, :]
                dy2 = dx2 * wk2[None, :]
                dot = tl.sum(dy1 * n_hat1 + dy2 * n_hat2, axis=1) * inv_D
                dot_col = dot[:, None]

                dk1 = rstd_col * (dy1 - n_hat1 * dot_col)
                dk2 = rstd_col * (dy2 - n_hat2 * dot_col)

                tl.store(dk_ptr + off_dk1, dk1.to(dk_ptr.dtype.element_ty), mask=mask_hd)
                tl.store(dk_ptr + off_dk2, dk2.to(dk_ptr.dtype.element_ty), mask=mask_hd)

        pid64 = pid.to(tl.int64)
        n_programs64 = n_programs.to(tl.int64)
        part_q_base = part_dw_ptr + pid64 * D
        part_k_base = part_dw_ptr + (n_programs64 + pid64) * D

        tl.store(part_q_base + offs_d, dwq1_acc, mask=mask_d)
        tl.store(part_q_base + HALF + offs_d, dwq2_acc, mask=mask_d)
        tl.store(part_k_base + offs_d, dwk1_acc, mask=mask_d)
        tl.store(part_k_base + HALF + offs_d, dwk2_acc, mask=mask_d)

    @triton.jit(do_not_specialize=["NB"])
    def _reduce_kernel(
        part_dw_ptr,
        dq_norm_ptr,
        dk_norm_ptr,
        NB,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        which = tl.program_id(0)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        part_base = part_dw_ptr + which.to(tl.int64) * NB * D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for c_start in range(0, NB, BLOCK_C):
            offs_c = c_start + tl.arange(0, BLOCK_C)
            mask_c = offs_c < NB
            vals = tl.load(
                part_base + offs_c[:, None].to(tl.int64) * D + offs_d[None, :],
                mask=mask_c[:, None] & mask_d[None, :],
                other=0.0,
            )
            acc += tl.sum(vals, axis=0)

        if which == 0:
            tl.store(dq_norm_ptr + offs_d, acc.to(dq_norm_ptr.dtype.element_ty), mask=mask_d)
        else:
            tl.store(dk_norm_ptr + offs_d, acc.to(dk_norm_ptr.dtype.element_ty), mask=mask_d)

    _fwd_kernel_autotuned = triton.autotune(
        configs=_FWD_CONFIGS,
        key=["H_q", "H_k", "D"],
        prune_configs_by={"early_config_prune": _prune_head_configs},
    )(_fwd_kernel)

    _bwd_kernel_autotuned = triton.autotune(
        configs=_BWD_CONFIGS,
        key=["H_q", "H_k", "D"],
        prune_configs_by={"early_config_prune": _prune_head_configs},
    )(_bwd_kernel)


def _cos_sin_strides(cos_c: torch.Tensor, sin_c: torch.Tensor, batched_cos: bool) -> tuple[int, int, int, int]:
    if batched_cos:
        return cos_c.stride(0), cos_c.stride(1), sin_c.stride(0), sin_c.stride(1)
    return 0, cos_c.stride(0), 0, sin_c.stride(0)


def _launch_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    qw_c: torch.Tensor,
    kw_c: torch.Tensor,
    *,
    eps: float,
    scale: float,
    batched_cos: bool,
    save_irm: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, S, H_q, D = q.shape
    H_k = k.shape[2]
    total_tokens = B * S
    oq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    ok = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    rstd_q = torch.empty((B, S, H_q), dtype=torch.float32, device=q.device) if save_irm else None
    rstd_k = torch.empty((B, S, H_k), dtype=torch.float32, device=k.device) if save_irm else None
    if total_tokens == 0 or (H_q == 0 and H_k == 0):
        return oq, ok, rstd_q, rstd_k

    HALF = D // 2
    BLOCK_HALF = triton.next_power_of_2(HALF)
    all_contig = q.is_contiguous() and k.is_contiguous()
    stride_cos_b, stride_cos_s, stride_sin_b, stride_sin_s = _cos_sin_strides(cos_c, sin_c, batched_cos)

    common_args = (
        q,
        k,
        cos_c,
        sin_c,
        qw_c,
        kw_c,
        oq,
        ok,
        rstd_q if save_irm else oq,
        rstd_k if save_irm else ok,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        stride_cos_b,
        stride_cos_s,
        stride_sin_b,
        stride_sin_s,
        S,
        H_q,
        H_k,
        scale,
        eps,
    )
    common_kwargs = {
        "D": D,
        "HALF": HALF,
        "BLOCK_HALF": BLOCK_HALF,
        "ALL_CONTIG": all_contig,
        "BATCHED_COS": batched_cos,
        "SAVE_IRM": save_irm,
    }
    if _use_autotuned_launch(q.device):
        _fwd_kernel_autotuned[(total_tokens,)](*common_args, **common_kwargs)
    else:
        _fwd_kernel[(total_tokens,)](*common_args, BLOCK_H=_DEFAULT_BLOCK_H, **common_kwargs)
    return oq, ok, rstd_q, rstd_k


class _FusedRopeQKNormScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        eps: float,
        scale: float,
        batched_cos: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need_grad = any(ctx.needs_input_grad[i] for i in (0, 1, 4, 5))
        with torch.autocast(device_type=q.device.type, enabled=False):
            q_c = _ensure_last_dim_contiguous(q)
            k_c = _ensure_last_dim_contiguous(k)
            cos_c = _ensure_last_dim_contiguous(cos)
            sin_c = _ensure_last_dim_contiguous(sin)
            qw_c = q_norm_weight.contiguous()
            kw_c = k_norm_weight.contiguous()
            oq, ok, rstd_q, rstd_k = _launch_fwd(
                q_c,
                k_c,
                cos_c,
                sin_c,
                qw_c,
                kw_c,
                eps=eps,
                scale=scale,
                batched_cos=batched_cos,
                save_irm=need_grad,
            )
        if need_grad:
            assert rstd_q is not None and rstd_k is not None
            ctx.save_for_backward(q_c, k_c, cos_c, sin_c, qw_c, kw_c, rstd_q, rstd_k)
            ctx.scale = scale
            ctx.batched_cos = batched_cos
        return oq, ok

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_oq: torch.Tensor | None, grad_ok: torch.Tensor | None):
        need_q = bool(ctx.needs_input_grad[0])
        need_k = bool(ctx.needs_input_grad[1])
        need_qw = bool(ctx.needs_input_grad[4])
        need_kw = bool(ctx.needs_input_grad[5])
        if not (need_q or need_k or need_qw or need_kw):
            return None, None, None, None, None, None, None, None, None

        q, k, cos, sin, q_norm, k_norm, rstd_q, rstd_k = ctx.saved_tensors
        B, S, H_q, D = q.shape
        H_k = k.shape[2]
        total_tokens = B * S

        with torch.autocast(device_type=q.device.type, enabled=False):
            if total_tokens == 0 or (H_q == 0 and H_k == 0):
                dq = torch.zeros(q.shape, device=q.device, dtype=q.dtype) if need_q else None
                dk = torch.zeros(k.shape, device=k.device, dtype=k.dtype) if need_k else None
                dqw = torch.zeros_like(q_norm) if need_qw else None
                dkw = torch.zeros_like(k_norm) if need_kw else None
                return dq, dk, None, None, dqw, dkw, None, None, None

            HALF = D // 2
            BLOCK_HALF = triton.next_power_of_2(HALF)
            if grad_oq is None:
                do_q = torch.zeros(q.shape, device=q.device, dtype=q.dtype)
            else:
                do_q = _ensure_last_dim_contiguous(grad_oq)
                if do_q.dtype != q.dtype:
                    do_q = do_q.to(q.dtype)
            if grad_ok is None:
                do_k = torch.zeros(k.shape, device=k.device, dtype=k.dtype)
            else:
                do_k = _ensure_last_dim_contiguous(grad_ok)
                if do_k.dtype != k.dtype:
                    do_k = do_k.to(k.dtype)

            dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
            dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
            num_sms = _get_num_sms(q.device)
            n_programs = min(total_tokens, num_sms * 8)
            part_dw = torch.empty((2, n_programs, D), dtype=torch.float32, device=q.device)
            all_contig = q.is_contiguous() and k.is_contiguous() and do_q.is_contiguous() and do_k.is_contiguous()
            stride_cos_b, stride_cos_s, stride_sin_b, stride_sin_s = _cos_sin_strides(cos, sin, ctx.batched_cos)

            bwd_args = (
                q,
                k,
                do_q,
                do_k,
                cos,
                sin,
                q_norm,
                k_norm,
                rstd_q,
                rstd_k,
                dq,
                dk,
                part_dw,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                do_q.stride(0),
                do_q.stride(1),
                do_q.stride(2),
                do_k.stride(0),
                do_k.stride(1),
                do_k.stride(2),
                stride_cos_b,
                stride_cos_s,
                stride_sin_b,
                stride_sin_s,
                total_tokens,
                S,
                H_q,
                H_k,
                ctx.scale,
            )
            bwd_kwargs = {
                "D": D,
                "HALF": HALF,
                "BLOCK_HALF": BLOCK_HALF,
                "ALL_CONTIG": all_contig,
                "BATCHED_COS": ctx.batched_cos,
            }
            if _use_autotuned_launch(q.device):
                _bwd_kernel_autotuned[(n_programs,)](*bwd_args, **bwd_kwargs)
            else:
                _bwd_kernel[(n_programs,)](*bwd_args, BLOCK_H=_DEFAULT_BLOCK_H, **bwd_kwargs)

            dqw = None
            dkw = None
            if need_qw or need_kw:
                dq_norm = torch.empty_like(q_norm)
                dk_norm = torch.empty_like(k_norm)
                block_d = min(triton.next_power_of_2(D), _REDUCE_MAX_BD)
                _reduce_kernel[(2, triton.cdiv(D, block_d))](
                    part_dw,
                    dq_norm,
                    dk_norm,
                    n_programs,
                    D=D,
                    BLOCK_D=block_d,
                    BLOCK_C=_REDUCE_BLOCK_C,
                    num_warps=4,
                )
                if need_qw:
                    dqw = dq_norm
                if need_kw:
                    dkw = dk_norm

        return (
            dq if need_q else None,
            dk if need_k else None,
            None,
            None,
            dqw,
            dkw,
            None,
            None,
            None,
        )


def _run_triton_rope_qk_norm_scale(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float = 1e-6,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct Triton execution helper (also used by ``TRITON_INTERPRET=1`` CPU tests)."""
    B, S, _hq, D = q.shape
    normed = _normalize_cos_sin(cos, sin, B, S, D)
    assert normed is not None
    cos_h, sin_h, batched_cos = normed
    eps_f = float(eps)
    scale_f = 1.0 if scale is None else float(scale)
    need_grad = torch.is_grad_enabled() and (
        q.requires_grad or k.requires_grad or q_norm_weight.requires_grad or k_norm_weight.requires_grad
    )
    if need_grad:
        return _FusedRopeQKNormScaleFn.apply(
            q,
            k,
            cos_h,
            sin_h,
            q_norm_weight,
            k_norm_weight,
            eps_f,
            scale_f,
            batched_cos,
        )
    with torch.autocast(device_type=q.device.type, enabled=False):
        oq, ok, _, _ = _launch_fwd(
            _ensure_last_dim_contiguous(q),
            _ensure_last_dim_contiguous(k),
            _ensure_last_dim_contiguous(cos_h),
            _ensure_last_dim_contiguous(sin_h),
            q_norm_weight.contiguous(),
            k_norm_weight.contiguous(),
            eps=eps_f,
            scale=scale_f,
            batched_cos=batched_cos,
            save_irm=False,
        )
        return oq, ok


def fused_rope_qk_norm_scale(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float = 1e-6,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QK-RMSNorm + rotate-half RoPE (+ optional scale) using Triton on CUDA when enabled.

    Args:
        q: Query tensor of shape ``[B, S, Hq, D]`` (``D`` positive even; non-power-of-two supported).
        k: Key tensor of shape ``[B, S, Hk, D]`` (``Hq == Hk`` MHA or ``Hq != Hk`` GQA).
        cos: Cosine rotary table of shape ``[S, D//2]``, ``[1, S, D//2]``, ``[B, S, D//2]``,
            or HuggingFace duplicated ``[S, D]`` / ``[1, S, D]`` / ``[B, S, D]``.
        sin: Sine rotary table with the same shape as ``cos``.
        q_norm_weight: Per-head query RMSNorm weight of shape ``[D]``.
        k_norm_weight: Per-head key RMSNorm weight of shape ``[D]``.
        eps: RMSNorm epsilon (default ``1e-6``).
        scale: Optional multiplicative scalar applied to both rotated ``q`` and ``k`` (``None`` means ``1.0``).

    Returns:
        Tuple ``(q_out, k_out)`` with the same shapes and dtypes as ``q`` and ``k``.
    """
    eps_f = float(eps)
    scale_f = 1.0 if scale is None else float(scale)
    if not _can_use_triton_rope_qk_norm(q, k, cos, sin, q_norm_weight, k_norm_weight, eps_f, scale_f):
        return eager_rope_qk_norm_scale(q, k, cos, sin, q_norm_weight, k_norm_weight, eps=eps_f, scale=scale)
    return _run_triton_rope_qk_norm_scale(q, k, cos, sin, q_norm_weight, k_norm_weight, eps=eps_f, scale=scale)
