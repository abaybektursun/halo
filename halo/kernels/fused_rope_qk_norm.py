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

Promoted Kernel #17 winner (1.7572x F+B vs ``torch.compile``, 32 regs, 0B spill):
supports arbitrary even head dimensions (including non-power-of-two ``D`` such as 48, 96, 192),
both MHA (``Hq == Hk``) and GQA (``Hq != Hk``), shared ``[S, D//2]`` / ``[S, D]`` and batched
``[B, S, D//2]`` / ``[B, S, D]`` rotary tables, and full forward + backward autograd including
``q_norm_weight`` and ``k_norm_weight`` gradients.
"""

from __future__ import annotations

import math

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
_HT_TILE = 4
_REDUCE_CB = 32
_REDUCE_RB = 64


def fused_rope_qk_norm_enabled() -> bool:
    """Return whether the fused Triton QK-RMSNorm + RoPE (+ scale) kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_ROPE_QK_NORM", True)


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
        and q.is_cuda
        and k.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and q_norm_weight.is_cuda
        and k_norm_weight.is_cuda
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


def _tiling(n_rows: int) -> tuple[int, int]:
    rows = max(1, (n_rows + 1023) // 1024)
    nb = (n_rows + rows - 1) // rows
    return rows, nb


if _HAS_TRITON:

    @triton.jit
    def _fwd_one(
        X,
        OUT,
        IRM,
        ptr,
        hidx,
        m2,
        hm,
        c,
        sn,
        w1,
        w2,
        scale,
        eps,
        D: tl.constexpr,
        HALF: tl.constexpr,
        SAVE_IRM: tl.constexpr,
    ):
        x1 = tl.load(X + ptr, mask=m2, other=0.0).to(tl.float32)
        x2 = tl.load(X + ptr + HALF, mask=m2, other=0.0).to(tl.float32)
        irm = 1.0 / tl.sqrt(tl.sum(x1 * x1 + x2 * x2, axis=1) / D + eps)
        n1 = x1 * irm[:, None] * w1[None, :]
        n2 = x2 * irm[:, None] * w2[None, :]
        r1 = (n1 * c[None, :] - n2 * sn[None, :]) * scale
        r2 = (n2 * c[None, :] + n1 * sn[None, :]) * scale
        tl.store(OUT + ptr, r1.to(OUT.dtype.element_ty), mask=m2)
        tl.store(OUT + ptr + HALF, r2.to(OUT.dtype.element_ty), mask=m2)
        if SAVE_IRM:
            tl.store(IRM + hidx, irm, mask=hm)

    @triton.jit(do_not_specialize=["N", "S", "ROWS"])
    def _fwd_kernel(
        Q,
        K,
        COS,
        SIN,
        QW,
        KW,
        OQ,
        OK,
        IRMQ,
        IRMK,
        N,
        S,
        HQ,
        HK,
        ROWS,
        scale,
        eps,
        D: tl.constexpr,
        HALF: tl.constexpr,
        BH: tl.constexpr,
        HT: tl.constexpr,
        SAME_HEADS: tl.constexpr,
        BATCHED_COS: tl.constexpr,
        SAVE_IRM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BH)
        m = offs < HALF
        hoffs = tl.arange(0, HT)
        qw1 = tl.load(QW + offs, mask=m, other=0.0).to(tl.float32)
        qw2 = tl.load(QW + HALF + offs, mask=m, other=0.0).to(tl.float32)
        kw1 = tl.load(KW + offs, mask=m, other=0.0).to(tl.float32)
        kw2 = tl.load(KW + HALF + offs, mask=m, other=0.0).to(tl.float32)
        r0 = pid * ROWS
        r1 = tl.minimum(r0 + ROWS, N)
        for r in range(r0, r1):
            cs_row = r if BATCHED_COS else (r % S)
            cs_off = cs_row * HALF + offs
            c = tl.load(COS + cs_off, mask=m, other=0.0).to(tl.float32)
            sn = tl.load(SIN + cs_off, mask=m, other=0.0).to(tl.float32)
            if SAME_HEADS:
                for h0 in range(0, HQ, HT):
                    hh = h0 + hoffs
                    hm = hh < HQ
                    hidx = r * HQ + hh
                    m2 = hm[:, None] & m[None, :]
                    ptr = hidx.to(tl.int64)[:, None] * D + offs[None, :]
                    _fwd_one(Q, OQ, IRMQ, ptr, hidx, m2, hm, c, sn, qw1, qw2, scale, eps, D, HALF, SAVE_IRM)
                    _fwd_one(K, OK, IRMK, ptr, hidx, m2, hm, c, sn, kw1, kw2, scale, eps, D, HALF, SAVE_IRM)
            else:
                for h0 in range(0, HQ, HT):
                    hh = h0 + hoffs
                    hm = hh < HQ
                    hidx = r * HQ + hh
                    m2 = hm[:, None] & m[None, :]
                    ptr = hidx.to(tl.int64)[:, None] * D + offs[None, :]
                    _fwd_one(Q, OQ, IRMQ, ptr, hidx, m2, hm, c, sn, qw1, qw2, scale, eps, D, HALF, SAVE_IRM)
                for h0 in range(0, HK, HT):
                    hh = h0 + hoffs
                    hm = hh < HK
                    hidx = r * HK + hh
                    m2 = hm[:, None] & m[None, :]
                    ptr = hidx.to(tl.int64)[:, None] * D + offs[None, :]
                    _fwd_one(K, OK, IRMK, ptr, hidx, m2, hm, c, sn, kw1, kw2, scale, eps, D, HALF, SAVE_IRM)

    @triton.jit
    def _bwd_one(
        X,
        DO,
        IRM,
        DX,
        ptr,
        hidx,
        m2,
        hm,
        c,
        sn,
        w1,
        w2,
        scale,
        D: tl.constexpr,
        HALF: tl.constexpr,
    ):
        x1 = tl.load(X + ptr, mask=m2, other=0.0).to(tl.float32)
        x2 = tl.load(X + ptr + HALF, mask=m2, other=0.0).to(tl.float32)
        d1 = tl.load(DO + ptr, mask=m2, other=0.0).to(tl.float32)
        d2 = tl.load(DO + ptr + HALF, mask=m2, other=0.0).to(tl.float32)
        irm = tl.load(IRM + hidx, mask=hm, other=0.0)
        dn1 = (d1 * c[None, :] + d2 * sn[None, :]) * scale
        dn2 = (d2 * c[None, :] - d1 * sn[None, :]) * scale
        p1 = dn1 * x1
        p2 = dn2 * x2
        g1 = tl.sum(p1 * irm[:, None], axis=0)
        g2 = tl.sum(p2 * irm[:, None], axis=0)
        dot = tl.sum(p1 * w1[None, :] + p2 * w2[None, :], axis=1)
        cc = dot * irm * irm / D
        dx1 = irm[:, None] * (dn1 * w1[None, :] - x1 * cc[:, None])
        dx2 = irm[:, None] * (dn2 * w2[None, :] - x2 * cc[:, None])
        tl.store(DX + ptr, dx1.to(DX.dtype.element_ty), mask=m2)
        tl.store(DX + ptr + HALF, dx2.to(DX.dtype.element_ty), mask=m2)
        return g1, g2

    @triton.jit(do_not_specialize=["N", "S", "ROWS", "NB"])
    def _bwd_kernel(
        Q,
        K,
        DOQ,
        DOK,
        COS,
        SIN,
        QW,
        KW,
        IRMQ,
        IRMK,
        DQ,
        DK,
        PD,
        N,
        S,
        HQ,
        HK,
        ROWS,
        NB,
        scale,
        D: tl.constexpr,
        HALF: tl.constexpr,
        BH: tl.constexpr,
        HT: tl.constexpr,
        SAME_HEADS: tl.constexpr,
        BATCHED_COS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BH)
        m = offs < HALF
        hoffs = tl.arange(0, HT)
        qw1 = tl.load(QW + offs, mask=m, other=0.0).to(tl.float32)
        qw2 = tl.load(QW + HALF + offs, mask=m, other=0.0).to(tl.float32)
        kw1 = tl.load(KW + offs, mask=m, other=0.0).to(tl.float32)
        kw2 = tl.load(KW + HALF + offs, mask=m, other=0.0).to(tl.float32)
        aq1 = tl.zeros([BH], tl.float32)
        aq2 = tl.zeros([BH], tl.float32)
        ak1 = tl.zeros([BH], tl.float32)
        ak2 = tl.zeros([BH], tl.float32)
        r0 = pid * ROWS
        r1 = tl.minimum(r0 + ROWS, N)
        for r in range(r0, r1):
            cs_row = r if BATCHED_COS else (r % S)
            cs_off = cs_row * HALF + offs
            c = tl.load(COS + cs_off, mask=m, other=0.0).to(tl.float32)
            sn = tl.load(SIN + cs_off, mask=m, other=0.0).to(tl.float32)
            if SAME_HEADS:
                for h0 in range(0, HQ, HT):
                    hh = h0 + hoffs
                    hm = hh < HQ
                    hidx = r * HQ + hh
                    m2 = hm[:, None] & m[None, :]
                    ptr = hidx.to(tl.int64)[:, None] * D + offs[None, :]
                    g1, g2 = _bwd_one(Q, DOQ, IRMQ, DQ, ptr, hidx, m2, hm, c, sn, qw1, qw2, scale, D, HALF)
                    aq1 += g1
                    aq2 += g2
                    g1, g2 = _bwd_one(K, DOK, IRMK, DK, ptr, hidx, m2, hm, c, sn, kw1, kw2, scale, D, HALF)
                    ak1 += g1
                    ak2 += g2
            else:
                for h0 in range(0, HQ, HT):
                    hh = h0 + hoffs
                    hm = hh < HQ
                    hidx = r * HQ + hh
                    m2 = hm[:, None] & m[None, :]
                    ptr = hidx.to(tl.int64)[:, None] * D + offs[None, :]
                    g1, g2 = _bwd_one(Q, DOQ, IRMQ, DQ, ptr, hidx, m2, hm, c, sn, qw1, qw2, scale, D, HALF)
                    aq1 += g1
                    aq2 += g2
                for h0 in range(0, HK, HT):
                    hh = h0 + hoffs
                    hm = hh < HK
                    hidx = r * HK + hh
                    m2 = hm[:, None] & m[None, :]
                    ptr = hidx.to(tl.int64)[:, None] * D + offs[None, :]
                    g1, g2 = _bwd_one(K, DOK, IRMK, DK, ptr, hidx, m2, hm, c, sn, kw1, kw2, scale, D, HALF)
                    ak1 += g1
                    ak2 += g2
        pid64 = pid.to(tl.int64)
        nb64 = NB.to(tl.int64)
        tl.store(PD + pid64 * D + offs, aq1, mask=m)
        tl.store(PD + pid64 * D + HALF + offs, aq2, mask=m)
        tl.store(PD + (nb64 + pid64) * D + offs, ak1, mask=m)
        tl.store(PD + (nb64 + pid64) * D + HALF + offs, ak2, mask=m)

    @triton.jit(do_not_specialize=["NB"])
    def _reduce_kernel(P, OUT, NB, D: tl.constexpr, CB: tl.constexpr, RB: tl.constexpr):
        which = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * CB + tl.arange(0, CB)
        cm = cols < D
        rows = tl.arange(0, RB)
        acc = tl.zeros([CB], tl.float32)
        for i in range(0, NB, RB):
            rr = i + rows
            mk = (rr < NB)[:, None] & cm[None, :]
            t = tl.load(P + (which * NB + rr.to(tl.int64))[:, None] * D + cols[None, :], mask=mk, other=0.0)
            acc += tl.sum(t, axis=0)
        tl.store(OUT + which * D + cols, acc, mask=cm)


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
    B, S, HQ, D = q.shape
    HK = k.shape[2]
    N = B * S
    oq = torch.empty_like(q)
    ok = torch.empty_like(k)
    irmq = torch.empty(N * HQ, dtype=torch.float32, device=q.device) if save_irm else None
    irmk = torch.empty(N * HK, dtype=torch.float32, device=q.device) if save_irm else None
    if N == 0 or (HQ == 0 and HK == 0):
        return oq, ok, irmq, irmk
    HALF = D // 2
    BH = triton.next_power_of_2(HALF)
    rows, nb = _tiling(N)
    _fwd_kernel[(nb,)](
        q,
        k,
        cos_c,
        sin_c,
        qw_c,
        kw_c,
        oq,
        ok,
        irmq if save_irm else oq,
        irmk if save_irm else ok,
        N,
        S,
        HQ,
        HK,
        rows,
        scale,
        eps,
        D=D,
        HALF=HALF,
        BH=BH,
        HT=_HT_TILE,
        SAME_HEADS=(HQ == HK),
        BATCHED_COS=batched_cos,
        SAVE_IRM=save_irm,
        num_warps=4,
    )
    return oq, ok, irmq, irmk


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
            q_c = q.contiguous()
            k_c = k.contiguous()
            cos_c = cos.contiguous()
            sin_c = sin.contiguous()
            qw_c = q_norm_weight.contiguous()
            kw_c = k_norm_weight.contiguous()
            oq, ok, irmq, irmk = _launch_fwd(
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
            assert irmq is not None and irmk is not None
            ctx.save_for_backward(q_c, k_c, cos_c, sin_c, qw_c, kw_c, irmq, irmk)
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

        q, k, cos, sin, q_norm, k_norm, irmq, irmk = ctx.saved_tensors
        B, S, HQ, D = q.shape
        HK = k.shape[2]
        N = B * S

        with torch.autocast(device_type=q.device.type, enabled=False):
            if N == 0 or (HQ == 0 and HK == 0):
                dq = torch.zeros_like(q) if need_q else None
                dk = torch.zeros_like(k) if need_k else None
                dqw = torch.zeros_like(q_norm) if need_qw else None
                dkw = torch.zeros_like(k_norm) if need_kw else None
                return dq, dk, None, None, dqw, dkw, None, None, None

            HALF = D // 2
            BH = triton.next_power_of_2(HALF)
            goq = torch.zeros_like(q) if grad_oq is None else grad_oq.contiguous()
            gok = torch.zeros_like(k) if grad_ok is None else grad_ok.contiguous()
            if goq.dtype != q.dtype:
                goq = goq.to(q.dtype)
            if gok.dtype != k.dtype:
                gok = gok.to(k.dtype)
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            rows, nb = _tiling(N)
            pd = torch.empty(2 * nb * D, dtype=torch.float32, device=q.device)
            _bwd_kernel[(nb,)](
                q,
                k,
                goq,
                gok,
                cos,
                sin,
                q_norm,
                k_norm,
                irmq,
                irmk,
                dq,
                dk,
                pd,
                N,
                S,
                HQ,
                HK,
                rows,
                nb,
                ctx.scale,
                D=D,
                HALF=HALF,
                BH=BH,
                HT=_HT_TILE,
                SAME_HEADS=(HQ == HK),
                BATCHED_COS=ctx.batched_cos,
                num_warps=4,
            )
            dqw = None
            dkw = None
            if need_qw or need_kw:
                dw = torch.empty(2, D, dtype=torch.float32, device=q.device)
                _reduce_kernel[(2, triton.cdiv(D, _REDUCE_CB))](
                    pd,
                    dw,
                    nb,
                    D=D,
                    CB=_REDUCE_CB,
                    RB=_REDUCE_RB,
                    num_warps=4,
                )
                if need_qw:
                    dqw = dw[0].to(q_norm.dtype)
                if need_kw:
                    dkw = dw[1].to(k_norm.dtype)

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
            q.contiguous(),
            k.contiguous(),
            cos_h.contiguous(),
            sin_h.contiguous(),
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
