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

"""Zero-stack Triton v2 kernels for Inkling 2's BlockAttentionResidual and MessageAttentionResidual.

Operates directly on ``block_states [..., K, H]`` and ``partial_block_states [..., H]`` without
materializing the ``[..., K + 1, H]`` fp32 stack, with ``torch.compile`` custom-op wrappers."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fused_profile import fused_kernel_enabled

__all__ = [
    "fused_block_attention_residual",
    "fused_block_attn_residual_compiled_enabled",
    "fused_block_attn_residual_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SPLIT_H_MAX_TOKENS = 64
_SPLIT_H_MIN_HIDDEN = 256
_MAX_FUSED_KP1 = 64
_MAX_FUSED_Q_PAD = 16


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def fused_block_attn_residual_enabled() -> bool:
    return fused_kernel_enabled("HALO_FUSED_BLOCK_ATTN_RESIDUAL", True)


def fused_block_attn_residual_compiled_enabled() -> bool:
    """Return True iff the ``torch.library.custom_op`` path is enabled under ``torch.compile`` (opt-in; default-off)."""
    if not fused_block_attn_residual_enabled():
        return False
    return env_flag("HALO_FUSED_BLOCK_ATTN_RESIDUAL_COMPILED", False)


def _np2(x: int) -> int:
    return max(2, 1 << (max(int(x), 1) - 1).bit_length())


# =============================================================================
# Promoted v2 Unweighted Kernels (0 B spill, 55 max regs, fullgraph=True)
# =============================================================================


@triton.jit(do_not_specialize=["n_tokens"])
def _decode_stage1_k(
    BS,
    PBS,
    QP,
    PARTIALS,
    n_tokens,
    K,
    KP1,
    Q,
    H,
    HS,
    BLOCK_H: tl.constexpr,
    Q_PAD: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    if t >= n_tokens:
        return
    ho = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = ho < H
    qo = tl.arange(0, Q_PAD)
    qm = qo < Q
    qv = tl.load(QP + qo[:, None] * H + ho[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
    stride_slot = (Q + 1) * KP1
    base = (t * HS + hb) * stride_slot
    for k in range(K):
        s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
        tl.store(PARTIALS + base + k, tl.sum(s * s, axis=0))
        tl.store(PARTIALS + base + (1 + qo) * KP1 + k, tl.sum(qv * s[None, :], axis=1), mask=qm)
    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
    tl.store(PARTIALS + base + K, tl.sum(s * s, axis=0))
    tl.store(PARTIALS + base + (1 + qo) * KP1 + K, tl.sum(qv * s[None, :], axis=1), mask=qm)


@triton.jit(do_not_specialize=["n_tokens"])
def _decode_stage2_combine_k(
    BS,
    PBS,
    PARTIALS,
    OUT,
    n_tokens,
    K,
    KP1,
    Q,
    H,
    HS,
    inv_h,
    eps,
    scale,
    BLOCK_H: tl.constexpr,
    HS_PAD: tl.constexpr,
    K_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    W_SAVE=None,
    RSTD_SAVE=None,
    SAVE_BWD: tl.constexpr = False,
):
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    if t >= n_tokens:
        return
    inv_h_f32 = tl.cast(inv_h, tl.float32)
    eps_f32 = tl.cast(eps, tl.float32)
    scale_f32 = tl.cast(scale, tl.float32)

    hs = tl.arange(0, HS_PAD)
    ko = tl.arange(0, K_PAD)
    qo = tl.arange(0, Q_PAD)
    km = ko < KP1
    qm = qo < Q
    m_hk = (hs[:, None] < HS) & km[None, :]
    stride_slot = (Q + 1) * KP1
    row_base = (t * HS + hs) * stride_slot

    ss = tl.sum(tl.load(PARTIALS + row_base[:, None] + ko[None, :], mask=m_hk, other=0.0), axis=0)
    rstd = tl.where(km, tl.rsqrt((ss * inv_h_f32 + eps_f32).to(tl.float32)), 0.0).to(tl.float32)
    if SAVE_BWD:  # noqa: SIM102
        if hb == 0:
            tl.store(RSTD_SAVE + t * KP1 + ko, rstd, mask=km)

    wr_all = tl.zeros([Q_PAD, K_PAD], dtype=tl.float32)
    for q in range(Q):
        d_q = tl.sum(
            tl.load(PARTIALS + row_base[:, None] + (1 + q) * KP1 + ko[None, :], mask=m_hk, other=0.0),
            axis=0,
        )
        lg = tl.where(km, (d_q * rstd * scale_f32).to(tl.float32), -3.0e38)
        ex = tl.where(km, tl.exp(lg - tl.max(lg, axis=0)), 0.0)
        wq = ex / tl.sum(ex, axis=0)
        if SAVE_BWD:  # noqa: SIM102
            if hb == 0:
                tl.store(W_SAVE + (t * KP1 + ko) * Q + q, wq, mask=km)
        wr_all = tl.where(qo[:, None] == q, (wq * rstd)[None, :], wr_all)

    ho = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = ho < H
    acc = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
    for k in range(K):
        s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(tl.float32)
        wr_k = tl.sum(tl.where((ko == k)[None, :], wr_all, 0.0), axis=1)
        acc += wr_k[:, None] * s[None, :]
    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(tl.float32)
    wr_last = tl.sum(tl.where((ko == K)[None, :], wr_all, 0.0), axis=1)
    acc += wr_last[:, None] * s[None, :]
    tl.store(OUT + (t * Q + qo)[:, None] * H + ho[None, :], acc, mask=qm[:, None] & hm[None, :])


def _select_train_block_h(h: int, q: int, q_pad: int) -> tuple[int, int, int]:
    """Return ``(block_h, num_warps, num_stages)`` maximizing 128-bit vector loads with 0 B SM90/SM120 spill."""
    if q == 1:
        if h >= 1024:
            return 1024, 4, 2
        if h >= 512:
            return 512, 4, 2
        if h >= 256:
            return 256, 4, 2
        return 128, 4, 2
    if q_pad <= 4:
        if h >= 512:
            return 512, 4, 1
        if h >= 256:
            return 256, 4, 1
        return 128, 4, 1
    if q_pad <= 8:
        return (256 if h >= 256 else 128), 4, 1
    return 128, 4, 1


@triton.jit(do_not_specialize=["n_tokens"])
def _train_fwd_k(
    BS,
    PBS,
    QP,
    OUT,
    W_SAVE,
    RSTD_SAVE,
    n_tokens,
    K,
    KP1,
    Q,
    H,
    inv_h,
    eps,
    scale,
    BLOCK_H: tl.constexpr,
    K_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    Q_IS_1: tl.constexpr,
    SAVE_BWD: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    inv_h_f32 = tl.cast(inv_h, tl.float32)
    eps_f32 = tl.cast(eps, tl.float32)
    scale_f32 = tl.cast(scale, tl.float32)

    ko = tl.arange(0, K_PAD)
    km = ko < KP1

    if Q_IS_1:
        sum_sq = tl.zeros([K_PAD], dtype=tl.float32)
        dots = tl.zeros([K_PAD], dtype=tl.float32)
        # k-outer, h0-inner: sequential contiguous streaming of BS[t, k, :] and 1 warp reduction per k.
        for k in range(KP1):
            ss_vec = tl.zeros([BLOCK_H], dtype=tl.float32)
            dot_vec = tl.zeros([BLOCK_H], dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                ho = h0 + tl.arange(0, BLOCK_H)
                hm = ho < H
                qv = tl.load(QP + ho, mask=hm, other=0.0).to(tl.float32)
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
                ss_vec += s * s
                dot_vec += qv * s
            ss_k = tl.sum(ss_vec, axis=0)
            dot_k = tl.sum(dot_vec, axis=0)
            k_is = ko == k
            sum_sq += tl.where(k_is, ss_k, 0.0)
            dots += tl.where(k_is, dot_k, 0.0)

        rstd = tl.where(km, tl.rsqrt((sum_sq * inv_h_f32 + eps_f32).to(tl.float32)), 0.0).to(tl.float32)
        scores = (dots * (rstd * scale_f32)).to(tl.float32)
        scores_m = tl.where(km, scores, -3.0e38)
        mx = tl.max(scores_m, axis=0)
        ex = tl.where(km, tl.exp(scores_m - mx), 0.0)
        se = tl.sum(ex, axis=0)
        w = (ex / se).to(tl.float32)

        if SAVE_BWD:
            tl.store(RSTD_SAVE + t * KP1 + ko, rstd, mask=km)
            tl.store(W_SAVE + t * KP1 + ko, w, mask=km)

        w_rstd = (w * rstd).to(tl.float32)
        for h0 in range(0, H, BLOCK_H):
            ho = h0 + tl.arange(0, BLOCK_H)
            hm = ho < H
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for k in range(KP1):
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(tl.float32)
                wr_k = tl.sum(tl.where(ko == k, w_rstd, 0.0), axis=0)
                acc += wr_k * s
            tl.store(OUT + t * H + ho, acc, mask=hm)
    else:
        qo = tl.arange(0, Q_PAD)
        qm = qo < Q
        valid_2d = km[:, None] & qm[None, :]

        sum_sq = tl.zeros([K_PAD], dtype=tl.float32)
        dots = tl.zeros([K_PAD, Q_PAD], dtype=tl.float32)
        for k in range(KP1):
            ss_vec = tl.zeros([BLOCK_H], dtype=tl.float32)
            dot_vec = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                ho = h0 + tl.arange(0, BLOCK_H)
                hm = ho < H
                qv = tl.load(QP + qo[:, None] * H + ho[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(
                    tl.float32
                )
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
                ss_vec += s * s
                dot_vec += qv * s[None, :]
            ss_k = tl.sum(ss_vec, axis=0)
            dot_k = tl.sum(dot_vec, axis=1)
            k_is = ko == k
            sum_sq += tl.where(k_is, ss_k, 0.0)
            dots += tl.where(k_is[:, None], dot_k[None, :], 0.0)

        rstd = tl.where(km, tl.rsqrt((sum_sq * inv_h_f32 + eps_f32).to(tl.float32)), 0.0).to(tl.float32)
        scores = (dots * (rstd[:, None] * scale_f32)).to(tl.float32)
        scores_m = tl.where(valid_2d, scores, -3.0e38)
        mx = tl.where(qm, tl.max(scores_m, axis=0), 0.0)
        ex = tl.where(valid_2d, tl.exp(scores_m - mx[None, :]), 0.0)
        se = tl.sum(ex, axis=0)
        inv_se = tl.where(qm, 1.0 / tl.where(qm, se, 1.0), 0.0)
        w = (ex * inv_se[None, :]).to(tl.float32)

        if SAVE_BWD:
            tl.store(RSTD_SAVE + t * KP1 + ko, rstd, mask=km)
            tl.store(W_SAVE + (t * KP1 + ko[:, None]) * Q + qo[None, :], w, mask=valid_2d)

        w_rstd = (w * rstd[:, None]).to(tl.float32)
        for h0 in range(0, H, BLOCK_H):
            ho = h0 + tl.arange(0, BLOCK_H)
            hm = ho < H
            acc = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
            for k in range(KP1):
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(tl.float32)
                wr_k = tl.sum(tl.where((ko == k)[:, None], w_rstd, 0.0), axis=0)
                acc += wr_k[:, None] * s[None, :]
            tl.store(OUT + (t * Q + qo)[:, None] * H + ho[None, :], acc, mask=qm[:, None] & hm[None, :])


@triton.jit(do_not_specialize=["n_tokens"])
def _train_bwd_fused_nodq_k(
    BS,
    PBS,
    QP,
    G,
    W_SAVE,
    RSTD_SAVE,
    DBS,
    DPBS,
    n_tokens,
    K,
    KP1,
    Q,
    H,
    inv_h,
    scale,
    BLOCK_H: tl.constexpr,
    K_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    Q_IS_1: tl.constexpr,
    NEEDS_DB: tl.constexpr,
    NEEDS_DP: tl.constexpr,
):
    """Single-kernel L2-resident backward when ``need_dq == False`` (eliminates intermediate buffers & 2nd HBM pass)."""
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    inv_h_f32 = tl.cast(inv_h, tl.float32)
    scale_f32 = tl.cast(scale, tl.float32)

    ko = tl.arange(0, K_PAD)
    km = ko < KP1

    if Q_IS_1:
        s_dout = tl.zeros([K_PAD], dtype=tl.float32)
        s_q = tl.zeros([K_PAD], dtype=tl.float32)
        for k in range(KP1):
            dg_vec = tl.zeros([BLOCK_H], dtype=tl.float32)
            dq_vec = tl.zeros([BLOCK_H], dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                ho = h0 + tl.arange(0, BLOCK_H)
                hm = ho < H
                gv = tl.load(G + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
                qv = tl.load(QP + ho, mask=hm, other=0.0).to(tl.float32)
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
                dg_vec += gv * s
                dq_vec += qv * s
            d_g = tl.sum(dg_vec, axis=0)
            d_q = tl.sum(dq_vec, axis=0)
            k_is = ko == k
            s_dout += tl.where(k_is, d_g, 0.0)
            s_q += tl.where(k_is, d_q, 0.0)

        rstd = tl.load(RSTD_SAVE + t * KP1 + ko, mask=km, other=0.0)
        w = tl.load(W_SAVE + t * KP1 + ko, mask=km, other=0.0)
        dw = (rstd * s_dout).to(tl.float32)
        dot_wdw = tl.sum(w * dw, axis=0).to(tl.float32)
        dscore = (w * (dw - dot_wdw) * scale_f32).to(tl.float32)
        c = (rstd * rstd * inv_h_f32 * (w * s_dout + dscore * s_q)).to(tl.float32)

        a_vec = (w * rstd).to(tl.float32)
        b_vec = (dscore * rstd).to(tl.float32)
        e_vec = (-c * rstd).to(tl.float32)

        for h0 in range(0, H, BLOCK_H):
            ho = h0 + tl.arange(0, BLOCK_H)
            hm = ho < H
            gv = tl.load(G + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(tl.float32)
            qv = tl.load(QP + ho, mask=hm, other=0.0).to(tl.float32)
            for k in range(KP1):
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(tl.float32)
                k_is = ko == k
                a_k = tl.sum(tl.where(k_is, a_vec, 0.0), axis=0)
                b_k = tl.sum(tl.where(k_is, b_vec, 0.0), axis=0)
                e_k = tl.sum(tl.where(k_is, e_vec, 0.0), axis=0)
                ds = a_k * gv + b_k * qv + e_k * s
                if k < K:
                    if NEEDS_DB:
                        tl.store(
                            DBS + (t * K + k) * H + ho,
                            ds.to(DBS.dtype.element_ty),
                            mask=hm,
                            eviction_policy="evict_first",
                        )
                else:
                    if NEEDS_DP:
                        tl.store(
                            DPBS + t * H + ho,
                            ds.to(DPBS.dtype.element_ty),
                            mask=hm,
                            eviction_policy="evict_first",
                        )
    else:
        qo = tl.arange(0, Q_PAD)
        qm = qo < Q
        valid_2d = km[:, None] & qm[None, :]

        s_dout = tl.zeros([K_PAD, Q_PAD], dtype=tl.float32)
        s_q = tl.zeros([K_PAD, Q_PAD], dtype=tl.float32)
        for k in range(KP1):
            dg_vec = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
            dq_vec = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                ho = h0 + tl.arange(0, BLOCK_H)
                hm = ho < H
                m2 = qm[:, None] & hm[None, :]
                gv = tl.load(
                    G + (t * Q + qo)[:, None] * H + ho[None, :], mask=m2, other=0.0, eviction_policy="evict_last"
                ).to(tl.float32)
                qv = tl.load(QP + qo[:, None] * H + ho[None, :], mask=m2, other=0.0).to(tl.float32)
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
                dg_vec += gv * s[None, :]
                dq_vec += qv * s[None, :]
            d_g = tl.sum(dg_vec, axis=1)
            d_q = tl.sum(dq_vec, axis=1)
            k_is = ko == k
            s_dout += tl.where(k_is[:, None], d_g[None, :], 0.0)
            s_q += tl.where(k_is[:, None], d_q[None, :], 0.0)

        rstd = tl.load(RSTD_SAVE + t * KP1 + ko, mask=km, other=0.0)
        w = tl.load(W_SAVE + (t * KP1 + ko[:, None]) * Q + qo[None, :], mask=valid_2d, other=0.0)
        dw = (rstd[:, None] * s_dout).to(tl.float32)
        dot_wdw = tl.sum(w * dw, axis=0).to(tl.float32)
        dscore = (w * (dw - dot_wdw[None, :]) * scale_f32).to(tl.float32)
        c = (rstd * rstd * inv_h_f32 * tl.sum(w * s_dout + dscore * s_q, axis=1)).to(tl.float32)

        a_mat = (w * rstd[:, None]).to(tl.float32)
        b_mat = (dscore * rstd[:, None]).to(tl.float32)
        e_vec = (-c * rstd).to(tl.float32)

        for h0 in range(0, H, BLOCK_H):
            ho = h0 + tl.arange(0, BLOCK_H)
            hm = ho < H
            m2 = qm[:, None] & hm[None, :]
            gv = tl.load(
                G + (t * Q + qo)[:, None] * H + ho[None, :], mask=m2, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            qv = tl.load(QP + qo[:, None] * H + ho[None, :], mask=m2, other=0.0).to(tl.float32)
            for k in range(KP1):
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(tl.float32)
                k_is = ko == k
                a_k = tl.sum(tl.where(k_is[:, None], a_mat, 0.0), axis=0)
                b_k = tl.sum(tl.where(k_is[:, None], b_mat, 0.0), axis=0)
                e_k = tl.sum(tl.where(k_is, e_vec, 0.0), axis=0)
                ds = tl.sum(a_k[:, None] * gv + b_k[:, None] * qv, axis=0) + e_k * s
                if k < K:
                    if NEEDS_DB:
                        tl.store(
                            DBS + (t * K + k) * H + ho,
                            ds.to(DBS.dtype.element_ty),
                            mask=hm,
                            eviction_policy="evict_first",
                        )
                else:
                    if NEEDS_DP:
                        tl.store(
                            DPBS + t * H + ho,
                            ds.to(DPBS.dtype.element_ty),
                            mask=hm,
                            eviction_policy="evict_first",
                        )


@triton.jit(do_not_specialize=["n_tokens"])
def _train_bwd_scalars_k(
    BS,
    PBS,
    QP,
    G,
    W_SAVE,
    RSTD_SAVE,
    A_OUT,
    B_OUT,
    E_OUT,
    n_tokens,
    K,
    KP1,
    Q,
    H,
    inv_h,
    scale,
    BLOCK_H: tl.constexpr,
    K_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    Q_IS_1: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    inv_h_f32 = tl.cast(inv_h, tl.float32)
    scale_f32 = tl.cast(scale, tl.float32)

    ko = tl.arange(0, K_PAD)
    km = ko < KP1

    if Q_IS_1:
        s_dout = tl.zeros([K_PAD], dtype=tl.float32)
        s_q = tl.zeros([K_PAD], dtype=tl.float32)
        for k in range(KP1):
            dg_vec = tl.zeros([BLOCK_H], dtype=tl.float32)
            dq_vec = tl.zeros([BLOCK_H], dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                ho = h0 + tl.arange(0, BLOCK_H)
                hm = ho < H
                gv = tl.load(G + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
                qv = tl.load(QP + ho, mask=hm, other=0.0).to(tl.float32)
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
                dg_vec += gv * s
                dq_vec += qv * s
            d_g = tl.sum(dg_vec, axis=0)
            d_q = tl.sum(dq_vec, axis=0)
            k_is = ko == k
            s_dout += tl.where(k_is, d_g, 0.0)
            s_q += tl.where(k_is, d_q, 0.0)

        rstd = tl.load(RSTD_SAVE + t * KP1 + ko, mask=km, other=0.0)
        w = tl.load(W_SAVE + t * KP1 + ko, mask=km, other=0.0)
        dw = (rstd * s_dout).to(tl.float32)
        dot_wdw = tl.sum(w * dw, axis=0).to(tl.float32)
        dscore = (w * (dw - dot_wdw) * scale_f32).to(tl.float32)
        c = (rstd * rstd * inv_h_f32 * (w * s_dout + dscore * s_q)).to(tl.float32)

        tl.store(A_OUT + t * KP1 + ko, (w * rstd).to(tl.float32), mask=km)
        tl.store(B_OUT + t * KP1 + ko, (dscore * rstd).to(tl.float32), mask=km)
        tl.store(E_OUT + t * KP1 + ko, (-c * rstd).to(tl.float32), mask=km)
    else:
        qo = tl.arange(0, Q_PAD)
        qm = qo < Q
        valid_2d = km[:, None] & qm[None, :]

        s_dout = tl.zeros([K_PAD, Q_PAD], dtype=tl.float32)
        s_q = tl.zeros([K_PAD, Q_PAD], dtype=tl.float32)
        for k in range(KP1):
            dg_vec = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
            dq_vec = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                ho = h0 + tl.arange(0, BLOCK_H)
                hm = ho < H
                m2 = qm[:, None] & hm[None, :]
                gv = tl.load(
                    G + (t * Q + qo)[:, None] * H + ho[None, :], mask=m2, other=0.0, eviction_policy="evict_last"
                ).to(tl.float32)
                qv = tl.load(QP + qo[:, None] * H + ho[None, :], mask=m2, other=0.0).to(tl.float32)
                if k < K:
                    s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(
                        tl.float32
                    )
                else:
                    s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_last").to(tl.float32)
                dg_vec += gv * s[None, :]
                dq_vec += qv * s[None, :]
            d_g = tl.sum(dg_vec, axis=1)
            d_q = tl.sum(dq_vec, axis=1)
            k_is = ko == k
            s_dout += tl.where(k_is[:, None], d_g[None, :], 0.0)
            s_q += tl.where(k_is[:, None], d_q[None, :], 0.0)

        rstd = tl.load(RSTD_SAVE + t * KP1 + ko, mask=km, other=0.0)
        w = tl.load(W_SAVE + (t * KP1 + ko[:, None]) * Q + qo[None, :], mask=valid_2d, other=0.0)
        dw = (rstd[:, None] * s_dout).to(tl.float32)
        dot_wdw = tl.sum(w * dw, axis=0).to(tl.float32)
        dscore = (w * (dw - dot_wdw[None, :]) * scale_f32).to(tl.float32)
        c = (rstd * rstd * inv_h_f32 * tl.sum(w * s_dout + dscore * s_q, axis=1)).to(tl.float32)

        # Store pre-scaled coefficients: A[t, q, k] = w*rstd, B[t, q, k] = dscore*rstd, E[t, k] = -c*rstd
        tl.store(A_OUT + (t * Q + qo[None, :]) * KP1 + ko[:, None], (w * rstd[:, None]).to(tl.float32), mask=valid_2d)
        tl.store(
            B_OUT + (t * Q + qo[None, :]) * KP1 + ko[:, None], (dscore * rstd[:, None]).to(tl.float32), mask=valid_2d
        )
        tl.store(E_OUT + t * KP1 + ko, (-c * rstd).to(tl.float32), mask=km)


@triton.jit(do_not_specialize=["n_tokens", "chunk_size"])
def _train_bwd_apply_k(
    BS,
    PBS,
    QP,
    G,
    A_IN,
    B_IN,
    E_IN,
    DBS,
    DPBS,
    DQP,
    n_tokens,
    chunk_size,
    K,
    KP1,
    Q,
    H,
    BLOCK_H: tl.constexpr,
    Q_PAD: tl.constexpr,
    NEEDS_DB: tl.constexpr,
    NEEDS_DP: tl.constexpr,
    NEEDS_DQ: tl.constexpr,
):
    cta = tl.program_id(0)
    cta64 = cta.to(tl.int64)
    ho = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = ho < H
    qo = tl.arange(0, Q_PAD)
    qm = qo < Q
    m2 = qm[:, None] & hm[None, :]
    qv = tl.load(QP + qo[:, None] * H + ho[None, :], mask=m2, other=0.0).to(tl.float32)
    dq = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)

    t0 = cta * chunk_size
    t1 = tl.minimum(t0 + chunk_size, n_tokens)
    for ti in range(t0, t1):
        t = tl.cast(ti, tl.int64)
        gv = tl.load(
            G + (t * Q + qo)[:, None] * H + ho[None, :], mask=m2, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        arow = (t * Q + qo) * KP1
        for k in range(KP1):
            if k < K:
                s = tl.load(BS + (t * K + k) * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            else:
                s = tl.load(PBS + t * H + ho, mask=hm, other=0.0, eviction_policy="evict_first").to(tl.float32)
            a = tl.load(A_IN + arow + k, mask=qm, other=0.0)
            b = tl.load(B_IN + arow + k, mask=qm, other=0.0)
            e = tl.load(E_IN + t * KP1 + k)
            ds = tl.sum(a[:, None] * gv + b[:, None] * qv, axis=0) + e * s
            if k < K:
                if NEEDS_DB:
                    tl.store(DBS + (t * K + k) * H + ho, ds.to(DBS.dtype.element_ty), mask=hm)
            else:
                if NEEDS_DP:
                    tl.store(DPBS + t * H + ho, ds.to(DPBS.dtype.element_ty), mask=hm)
            if NEEDS_DQ:
                dq += b[:, None] * s[None, :]
    if NEEDS_DQ:
        tl.store(DQP + (cta64 * Q + qo)[:, None] * H + ho[None, :], dq, mask=m2)


@triton.jit(do_not_specialize=["n_cta"])
def _dq_reduce_k(DQP, DQ, n_cta, Q, H, BLOCK_H: tl.constexpr):
    q = tl.program_id(0).to(tl.int64)
    ho = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = ho < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for c in range(n_cta):
        acc += tl.load(DQP + (c * Q + q) * H + ho, mask=hm, other=0.0)
    tl.store(DQ + q * H + ho, acc.to(DQ.dtype.element_ty), mask=hm)


def _bar_v2_prep(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int]:
    pbs = partial_block_states.detach().contiguous()
    bs = block_states.detach().contiguous()
    h = pbs.shape[-1]
    k = bs.shape[-2]
    qf = queries.detach().contiguous().view(-1, h)
    q = qf.shape[0]
    n = pbs.numel() // h
    return bs, pbs, qf, n, k, q, h


def _bar_v2_forward_impl(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
    save_bwd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int]:
    bs, pbs, qf, n, k, q, h = _bar_v2_prep(block_states, partial_block_states, queries)
    kp1 = k + 1
    out = torch.empty((*pbs.shape[:-1], q, h), device=pbs.device, dtype=torch.float32)
    w_save = torch.empty((n, kp1, q), device=pbs.device, dtype=torch.float32) if save_bwd else pbs.new_empty(0)
    rstd_save = torch.empty((n, kp1), device=pbs.device, dtype=torch.float32) if save_bwd else pbs.new_empty(0)
    if n > 0 and q > 0:
        bs_p = bs if k > 0 else pbs
        inv_h = 1.0 / float(h)
        scale = float(h) ** -0.5
        q_pad = _np2(q)
        k_pad = _np2(kp1)
        if n <= _SPLIT_H_MAX_TOKENS and h >= _SPLIT_H_MIN_HIDDEN:
            bh = 128
            hs = triton.cdiv(h, bh)
            partials = torch.empty((n, hs, (q + 1) * kp1), device=pbs.device, dtype=torch.float32)
            _decode_stage1_k[(n, hs)](
                bs_p,
                pbs,
                qf,
                partials,
                n,
                k,
                kp1,
                q,
                h,
                hs,
                BLOCK_H=bh,
                Q_PAD=q_pad,
                num_warps=4,
            )
            _decode_stage2_combine_k[(n, hs)](
                bs_p,
                pbs,
                partials,
                out,
                n,
                k,
                kp1,
                q,
                h,
                hs,
                inv_h,
                float(eps),
                scale,
                BLOCK_H=bh,
                HS_PAD=_np2(hs),
                K_PAD=k_pad,
                Q_PAD=q_pad,
                W_SAVE=w_save if save_bwd else partials,
                RSTD_SAVE=rstd_save if save_bwd else partials,
                SAVE_BWD=save_bwd,
                num_warps=4,
            )
        else:
            bh, nw, ns = _select_train_block_h(h, q, q_pad)
            _train_fwd_k[(n,)](
                bs_p,
                pbs,
                qf,
                out,
                w_save if save_bwd else pbs,
                rstd_save if save_bwd else pbs,
                n,
                k,
                kp1,
                q,
                h,
                inv_h,
                float(eps),
                scale,
                BLOCK_H=bh,
                K_PAD=k_pad,
                Q_PAD=q_pad,
                Q_IS_1=(q == 1),
                SAVE_BWD=save_bwd,
                num_warps=nw,
                num_stages=ns,
            )
    return out, bs, pbs, qf, w_save, rstd_save, n, k, q, h


def _bar_v2_backward_impl(
    bs: torch.Tensor,
    pbs: torch.Tensor,
    qf: torch.Tensor,
    w_save: torch.Tensor,
    rstd_save: torch.Tensor,
    grad: torch.Tensor,
    bs_shape: tuple[int, ...],
    pbs_shape: tuple[int, ...],
    q_shape: tuple[int, ...],
    n: int,
    k: int,
    q: int,
    h: int,
    need_db: bool,
    need_dp: bool,
    need_dq: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    need_db_nz = bool(need_db and k > 0)
    dbs = torch.empty_like(bs) if need_db else None
    dpbs = torch.empty_like(pbs) if need_dp else None
    dq = torch.zeros_like(qf) if need_dq else None
    if n > 0 and q > 0 and (need_db_nz or need_dp or need_dq):
        kp1 = k + 1
        q_pad = _np2(q)
        k_pad = _np2(kp1)
        g_flat = grad.detach().contiguous().view(n, q, h)
        bs_p = bs if k > 0 else pbs
        bh, nw, ns = _select_train_block_h(h, q, q_pad)
        q_is_1 = q == 1
        if not need_dq:
            _train_bwd_fused_nodq_k[(n,)](
                bs_p,
                pbs,
                qf,
                g_flat,
                w_save,
                rstd_save,
                dbs if need_db_nz else pbs,
                dpbs if need_dp else pbs,
                n,
                k,
                kp1,
                q,
                h,
                1.0 / float(h),
                float(h) ** -0.5,
                BLOCK_H=bh,
                K_PAD=k_pad,
                Q_PAD=q_pad,
                Q_IS_1=q_is_1,
                NEEDS_DB=need_db_nz,
                NEEDS_DP=bool(need_dp),
                num_warps=nw,
                num_stages=ns,
            )
        else:
            apply_bh = 256 if h >= 256 else 128
            hs = triton.cdiv(h, apply_bh)
            a_buf = torch.empty((n, q, kp1), device=pbs.device, dtype=torch.float32)
            b_buf = torch.empty((n, q, kp1), device=pbs.device, dtype=torch.float32)
            e_buf = torch.empty((n, kp1), device=pbs.device, dtype=torch.float32)
            _train_bwd_scalars_k[(n,)](
                bs_p,
                pbs,
                qf,
                g_flat,
                w_save,
                rstd_save,
                a_buf,
                b_buf,
                e_buf,
                n,
                k,
                kp1,
                q,
                h,
                1.0 / float(h),
                float(h) ** -0.5,
                BLOCK_H=bh,
                K_PAD=k_pad,
                Q_PAD=q_pad,
                Q_IS_1=q_is_1,
                num_warps=nw,
                num_stages=ns,
            )
            n_cta = min(n, max(1, 2112 // max(1, hs)))
            chunk = triton.cdiv(n, n_cta)
            n_cta = triton.cdiv(n, chunk)
            dqp = torch.empty((n_cta, q, h), device=pbs.device, dtype=torch.float32)
            _train_bwd_apply_k[(n_cta, hs)](
                bs_p,
                pbs,
                qf,
                g_flat,
                a_buf,
                b_buf,
                e_buf,
                dbs if need_db_nz else pbs,
                dpbs if need_dp else pbs,
                dqp,
                n,
                chunk,
                k,
                kp1,
                q,
                h,
                BLOCK_H=apply_bh,
                Q_PAD=q_pad,
                NEEDS_DB=need_db_nz,
                NEEDS_DP=bool(need_dp),
                NEEDS_DQ=True,
                num_warps=4,
                num_stages=2,
            )
            _dq_reduce_k[(q, hs)](dqp, dq, n_cta, q, h, BLOCK_H=apply_bh, num_warps=4)
    return (
        None if dbs is None else dbs.view(bs_shape),
        None if dpbs is None else dpbs.view(pbs_shape),
        None if dq is None else dq.view(q_shape),
    )


@torch.library.custom_op("halo_bar::fused_block_attn_res_infer", mutates_args=())
def _bar_v2_custom_infer(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    with torch.autocast(partial_block_states.device.type, enabled=False):
        out, *_ = _bar_v2_forward_impl(block_states, partial_block_states, queries, float(eps), save_bwd=False)
    return out


@_bar_v2_custom_infer.register_fake
def _bar_v2_custom_infer_fake(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del block_states, eps
    h = partial_block_states.shape[-1]
    q = queries.shape[0] if queries.ndim == 2 else queries.numel() // h
    return partial_block_states.new_empty((*partial_block_states.shape[:-1], q, h), dtype=torch.float32)


@torch.library.custom_op("halo_bar::fused_block_attn_res_train_fwd", mutates_args=())
def _bar_v2_custom_train_fwd(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.autocast(partial_block_states.device.type, enabled=False):
        out, _, _, _, w_save, rstd_save, *_ = _bar_v2_forward_impl(
            block_states, partial_block_states, queries, float(eps), save_bwd=True
        )
    return out, w_save, rstd_save


@_bar_v2_custom_train_fwd.register_fake
def _bar_v2_custom_train_fwd_fake(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del eps
    h = partial_block_states.shape[-1]
    kp1 = block_states.shape[-2] + 1
    q = queries.shape[0] if queries.ndim == 2 else queries.numel() // h
    n = partial_block_states.numel() // h
    out = partial_block_states.new_empty((*partial_block_states.shape[:-1], q, h), dtype=torch.float32)
    w_save = partial_block_states.new_empty((n, kp1, q), dtype=torch.float32)
    rstd_save = partial_block_states.new_empty((n, kp1), dtype=torch.float32)
    return out, w_save, rstd_save


@torch.library.custom_op("halo_bar::fused_block_attn_res_bwd", mutates_args=())
def _bar_v2_custom_bwd(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    w_save: torch.Tensor,
    rstd_save: torch.Tensor,
    grad_out: torch.Tensor,
    need_db: bool,
    need_dp: bool,
    need_dq: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.autocast(partial_block_states.device.type, enabled=False):
        bs, pbs, qf, n, k, q, h = _bar_v2_prep(block_states, partial_block_states, queries)
        dbs, dpbs, dq = _bar_v2_backward_impl(
            bs,
            pbs,
            qf,
            w_save.detach().contiguous(),
            rstd_save.detach().contiguous(),
            grad_out,
            tuple(block_states.shape),
            tuple(partial_block_states.shape),
            tuple(queries.shape),
            n,
            k,
            q,
            h,
            bool(need_db),
            bool(need_dp),
            bool(need_dq),
        )
    return (
        dbs if dbs is not None else block_states.new_empty(0),
        dpbs if dpbs is not None else partial_block_states.new_empty(0),
        dq if dq is not None else queries.new_empty(0),
    )


@_bar_v2_custom_bwd.register_fake
def _bar_v2_custom_bwd_fake(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    w_save: torch.Tensor,
    rstd_save: torch.Tensor,
    grad_out: torch.Tensor,
    need_db: bool,
    need_dp: bool,
    need_dq: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del w_save, rstd_save, grad_out
    return (
        block_states.new_empty(block_states.shape) if need_db else block_states.new_empty(0),
        partial_block_states.new_empty(partial_block_states.shape) if need_dp else partial_block_states.new_empty(0),
        queries.new_empty(queries.shape) if need_dq else queries.new_empty(0),
    )


def _bar_v2_setup_train_context(ctx, inputs, output) -> None:
    block_states, partial_block_states, queries, _eps = inputs
    _out, w_save, rstd_save = output
    ctx.save_for_backward(block_states, partial_block_states, queries, w_save, rstd_save)


def _bar_v2_train_backward(ctx, grad_out, _grad_w, _grad_rstd):
    bs, pbs, queries, w_save, rstd_save = ctx.saved_tensors
    need_db, need_dp, need_dq = ctx.needs_input_grad[:3]
    dbs, dpbs, dq = _bar_v2_custom_bwd(
        bs,
        pbs,
        queries,
        w_save,
        rstd_save,
        grad_out,
        bool(need_db),
        bool(need_dp),
        bool(need_dq),
    )
    return (
        dbs if need_db else None,
        dpbs if need_dp else None,
        dq if need_dq else None,
        None,
    )


_bar_v2_custom_train_fwd.register_autograd(_bar_v2_train_backward, setup_context=_bar_v2_setup_train_context)


class _FusedBlockAttnResV2(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        save_bwd = bool(any(ctx.needs_input_grad[:3]))
        with torch.autocast(partial_block_states.device.type, enabled=False):
            out, bs, pbs, qf, w_save, rstd_save, n, k, q, h = _bar_v2_forward_impl(
                block_states, partial_block_states, queries, float(eps), save_bwd=save_bwd
            )
        if save_bwd:
            ctx.save_for_backward(bs, pbs, qf, w_save, rstd_save)
            ctx.meta = (tuple(block_states.shape), tuple(partial_block_states.shape), tuple(queries.shape), n, k, q, h)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        bs, pbs, qf, w_save, rstd_save = ctx.saved_tensors
        bs_shape, pbs_shape, q_shape, n, k, q, h = ctx.meta
        need_db, need_dp, need_dq = ctx.needs_input_grad[:3]
        with torch.autocast(pbs.device.type, enabled=False):
            dbs, dpbs, dq = _bar_v2_backward_impl(
                bs,
                pbs,
                qf,
                w_save,
                rstd_save,
                grad,
                bs_shape,
                pbs_shape,
                q_shape,
                n,
                k,
                q,
                h,
                need_db,
                need_dp,
                need_dq,
            )
        return dbs, dpbs, dq, None


# =============================================================================
# Legacy Weighted RMSNorm Kernels (``norm_weight is not None``)
# =============================================================================


@triton.jit
def _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask):
    if k < K_blocks:
        x = tl.load(b_ptr + n * stride_bn + k * stride_bk + offs, mask=h_mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(p_ptr + n * stride_pn + offs, mask=h_mask, other=0.0).to(tl.float32)
    return x


@triton.jit(do_not_specialize=["n_tokens"])
def _block_attn_res_fwd_reg_kernel(
    b_ptr, p_ptr, nw_ptr, q_ptr, out_ptr, w_ptr, rstd_ptr,
    n_tokens, K_blocks, H, stride_bn, stride_bk, stride_pn, stride_on, stride_oq, stride_qq, eps, inv_sqrt_h,
    Q_NUM: tl.constexpr, K_PAD: tl.constexpr, Q_PAD: tl.constexpr,
    HAS_WEIGHT: tl.constexpr, SAVE_FOR_BWD: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Register-softmax forward for ``K + 1 <= 16``: hoists ``q_tile``/``nw`` outside ``k`` and skips global ``w`` loops."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    kp1 = K_blocks + 1
    k_offs = tl.arange(0, K_PAD)
    q_offs = tl.arange(0, Q_PAD)
    k_mask = k_offs < kp1
    q_mask = q_offs < Q_NUM

    sum_sq = tl.zeros([K_PAD], dtype=tl.float32)
    dots = tl.zeros([K_PAD, Q_PAD], dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = offs < H
        q_tile = tl.load(
            q_ptr + q_offs[:, None] * stride_qq + offs[None, :],
            mask=q_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_WEIGHT:
            nw = tl.load(nw_ptr + offs, mask=h_mask, other=0.0).to(tl.float32)
        for k in range(kp1):
            x = _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask)
            ss_k = tl.sum(x * x, axis=0)
            xw = x * nw if HAS_WEIGHT else x
            dot_k = tl.sum(q_tile * xw[None, :], axis=1)
            k_is = k_offs == k
            sum_sq += tl.where(k_is, ss_k, 0.0)
            dots += tl.where(k_is[:, None], dot_k[None, :], 0.0)

    eps_f32 = tl.cast(eps, tl.float32)
    inv_sqrt_h_f32 = tl.cast(inv_sqrt_h, tl.float32)
    rstd = tl.where(k_mask, tl.rsqrt((sum_sq / H + eps_f32).to(tl.float32)), 0.0).to(tl.float32)
    scores = (dots * (rstd[:, None] * inv_sqrt_h_f32)).to(tl.float32)
    valid_2d = k_mask[:, None] & q_mask[None, :]
    scores_masked = tl.where(valid_2d, scores, -float("inf"))
    mx = tl.where(q_mask, tl.max(scores_masked, axis=0), 0.0)
    exp_s = tl.where(valid_2d, tl.exp(scores_masked - mx[None, :]), 0.0)
    se = tl.sum(exp_s, axis=0)
    inv_se = tl.where(q_mask, 1.0 / tl.where(q_mask, se, 1.0), 0.0)
    w = (exp_s * inv_se[None, :]).to(tl.float32)

    if SAVE_FOR_BWD:
        tl.store(rstd_ptr + n * kp1 + k_offs, rstd, mask=k_mask)
        tl.store(w_ptr + (n * kp1 + k_offs[:, None]) * Q_NUM + q_offs[None, :], w, mask=valid_2d)

    w_rstd = (w * rstd[:, None]).to(tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = offs < H
        acc = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
        for k in range(kp1):
            x = _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask)
            wr_k = tl.sum(tl.where((k_offs == k)[:, None], w_rstd, 0.0), axis=0).to(tl.float32)
            acc += (wr_k[:, None] * x[None, :]).to(tl.float32)
        if HAS_WEIGHT:
            acc = acc * tl.load(nw_ptr + offs, mask=h_mask, other=0.0).to(tl.float32)[None, :]
        tl.store(
            out_ptr + n * stride_on + q_offs[:, None] * stride_oq + offs[None, :],
            acc,
            mask=q_mask[:, None] & h_mask[None, :],
        )


@triton.jit(do_not_specialize=["n_tokens", "n_splits"])
def _block_attn_res_bwd_fused_kernel(
    b_ptr, p_ptr, nw_ptr, q_ptr, w_ptr, rstd_ptr, dout_ptr, db_ptr, dp_ptr, dnw_part_ptr, dq_part_ptr,
    n_tokens, n_splits, K_blocks, H, stride_bn, stride_bk, stride_pn, stride_on, stride_oq, stride_qq,
    stride_dbn, stride_dbk, stride_dpn, inv_sqrt_h,
    Q_NUM: tl.constexpr, K_PAD: tl.constexpr, Q_PAD: tl.constexpr, HAS_WEIGHT: tl.constexpr,
    NEEDS_DB: tl.constexpr, NEEDS_DP: tl.constexpr, NEEDS_DNW: tl.constexpr, NEEDS_DQ: tl.constexpr,
    BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Atomic-free persistent-grid backward for weighted RMSNorm (``K + 1 <= 16``): accumulates partial ``dnw``/``dq``
    per split CTA without L2 atomic contention."""
    split_id = tl.program_id(0).to(tl.int64)
    if split_id >= n_splits:
        return
    kp1 = K_blocks + 1
    inv_h = tl.cast(1.0 / H, tl.float32)
    inv_sqrt_h_f32 = tl.cast(inv_sqrt_h, tl.float32)
    k_offs = tl.arange(0, K_PAD)
    q_offs = tl.arange(0, Q_PAD)
    k_mask = k_offs < kp1
    q_mask = q_offs < Q_NUM
    valid_2d = k_mask[:, None] & q_mask[None, :]

    for n in range(split_id, n_tokens, n_splits):
        s_dout = tl.zeros([K_PAD, Q_PAD], dtype=tl.float32)
        s_q = tl.zeros([K_PAD, Q_PAD], dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = offs < H
            mask_2d = q_mask[:, None] & h_mask[None, :]
            dout_t = tl.load(
                dout_ptr + n * stride_on + q_offs[:, None] * stride_oq + offs[None, :], mask=mask_2d, other=0.0
            ).to(tl.float32)
            q_tile = tl.load(q_ptr + q_offs[:, None] * stride_qq + offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            if HAS_WEIGHT:
                nw = tl.load(nw_ptr + offs, mask=h_mask, other=0.0).to(tl.float32)
            for k in range(kp1):
                x = _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask)
                xw = x * nw if HAS_WEIGHT else x
                dot_dout = tl.sum(dout_t * xw[None, :], axis=1)
                dot_q = tl.sum(q_tile * xw[None, :], axis=1)
                k_is = k_offs == k
                s_dout += tl.where(k_is[:, None], dot_dout[None, :], 0.0)
                s_q += tl.where(k_is[:, None], dot_q[None, :], 0.0)

        rstd = tl.load(rstd_ptr + n * kp1 + k_offs, mask=k_mask, other=0.0)
        w = tl.load(w_ptr + (n * kp1 + k_offs[:, None]) * Q_NUM + q_offs[None, :], mask=valid_2d, other=0.0)
        dw = (rstd[:, None] * s_dout).to(tl.float32)
        dot_wdw = tl.sum(w * dw, axis=0).to(tl.float32)
        dscore = (w * (dw - dot_wdw[None, :]) * inv_sqrt_h_f32).to(tl.float32)
        c = (rstd * rstd * inv_h * tl.sum(w * s_dout + dscore * s_q, axis=1)).to(tl.float32)

        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            h_mask = offs < H
            mask_2d = q_mask[:, None] & h_mask[None, :]
            dout_t = tl.load(
                dout_ptr + n * stride_on + q_offs[:, None] * stride_oq + offs[None, :], mask=mask_2d, other=0.0
            ).to(tl.float32)
            q_tile = tl.load(q_ptr + q_offs[:, None] * stride_qq + offs[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            if HAS_WEIGHT:
                nw = tl.load(nw_ptr + offs, mask=h_mask, other=0.0).to(tl.float32)
            if NEEDS_DNW:
                dnw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            if NEEDS_DQ:
                dq_acc = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
            for k in range(kp1):
                k_is = k_offs == k
                rstd_k = tl.sum(tl.where(k_is, rstd, 0.0), axis=0)
                c_k = tl.sum(tl.where(k_is, c, 0.0), axis=0)
                wk = tl.sum(tl.where(k_is[:, None], w, 0.0), axis=0)
                ds = tl.sum(tl.where(k_is[:, None], dscore, 0.0), axis=0)
                x = _load_block_x(b_ptr, p_ptr, n, k, K_blocks, stride_bn, stride_bk, stride_pn, offs, h_mask)
                x_hat = x * rstd_k
                dy_k = tl.sum(wk[:, None] * dout_t + ds[:, None] * q_tile, axis=0)
                if HAS_WEIGHT:
                    y_k = x_hat * nw
                    dx_k = rstd_k * (dy_k * nw - x * c_k)
                    if NEEDS_DNW:
                        dnw_acc += (dy_k * x_hat).to(tl.float32)
                else:
                    y_k = x_hat
                    dx_k = rstd_k * (dy_k - x * c_k)
                if NEEDS_DQ:
                    dq_acc += (ds[:, None] * y_k[None, :]).to(tl.float32)
                if k < K_blocks:
                    if NEEDS_DB:
                        tl.store(
                            db_ptr + n * stride_dbn + k * stride_dbk + offs,
                            dx_k.to(db_ptr.dtype.element_ty),
                            mask=h_mask,
                        )
                elif NEEDS_DP:
                    tl.store(dp_ptr + n * stride_dpn + offs, dx_k.to(dp_ptr.dtype.element_ty), mask=h_mask)
            if NEEDS_DNW:
                dnw_ptrs = dnw_part_ptr + split_id * H + offs
                if n == split_id:
                    tl.store(dnw_ptrs, dnw_acc, mask=h_mask)
                else:
                    prev_dnw = tl.load(dnw_ptrs, mask=h_mask, other=0.0)
                    tl.store(dnw_ptrs, prev_dnw + dnw_acc, mask=h_mask)
            if NEEDS_DQ:
                dq_ptrs = dq_part_ptr + (split_id * Q_NUM + q_offs[:, None]) * H + offs[None, :]
                if n == split_id:
                    tl.store(dq_ptrs, dq_acc, mask=mask_2d)
                else:
                    prev_dq = tl.load(dq_ptrs, mask=mask_2d, other=0.0)
                    tl.store(dq_ptrs, prev_dq + dq_acc, mask=mask_2d)


def _select_block_h(hidden_size: int, q_pad: int) -> int:
    return min(max(128, 2048 // q_pad), max(128, triton.next_power_of_2(hidden_size)))


def _as_flat_blocks(block_states: torch.Tensor, partial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n_tokens = math.prod(partial.shape[:-1])
    k_blocks, hidden = block_states.shape[-2], partial.shape[-1]
    if block_states.numel() > 0 and block_states.stride(-1) != 1:
        block_states = block_states.contiguous()
    if partial.stride(-1) != 1:
        partial = partial.contiguous()
    return block_states.reshape(n_tokens, k_blocks, hidden), partial.reshape(n_tokens, hidden)


def _eager_block_attention_residual(block_states, partial, queries, norm_weight, eps: float) -> torch.Tensor:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
    if norm_weight is not None:
        normed = normed * norm_weight.float()
    q2d = queries.float().view(-1, partial.shape[-1])
    weights = (normed @ q2d.T * normed.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


class _FusedBlockAttnResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, queries, norm_weight, eps: float) -> torch.Tensor:
        with torch.autocast(partial.device.type, enabled=False):
            lead = partial.shape[:-1]
            b3d, p2d = _as_flat_blocks(block_states, partial)
            q2d = queries.contiguous()
            nw1d = None if norm_weight is None else norm_weight.contiguous()

            n_tokens, k_blocks, hidden = b3d.shape
            n_queries, kp1 = q2d.shape[0], k_blocks + 1
            q_pad = max(4, triton.next_power_of_2(n_queries))
            k_pad = max(4, triton.next_power_of_2(kp1))
            block_h = _select_block_h(hidden, q_pad)
            save_for_bwd = bool(any(ctx.needs_input_grad[:4]))

            out = torch.empty((n_tokens, n_queries, hidden), device=p2d.device, dtype=torch.float32)
            w = (
                torch.empty((n_tokens, kp1, n_queries), device=p2d.device, dtype=torch.float32)
                if save_for_bwd
                else p2d
            )
            rstd = torch.empty((n_tokens, kp1), device=p2d.device, dtype=torch.float32) if save_for_bwd else p2d
            b_arg, nw_arg = (b3d if k_blocks > 0 else p2d), (nw1d if nw1d is not None else p2d)
            s_bn, s_bk = (b3d.stride(0), b3d.stride(1)) if k_blocks > 0 else (0, 0)

            _block_attn_res_fwd_reg_kernel[(n_tokens,)](
                b_arg, p2d, nw_arg, q2d, out, w, rstd,
                n_tokens, k_blocks, hidden, s_bn, s_bk, p2d.stride(0), out.stride(0), out.stride(1),
                q2d.stride(0), eps, hidden**-0.5,
                Q_NUM=n_queries, K_PAD=k_pad, Q_PAD=q_pad, HAS_WEIGHT=nw1d is not None,
                SAVE_FOR_BWD=save_for_bwd, BLOCK_H=block_h,
            )  # fmt: skip

        if save_for_bwd:
            ctx.save_for_backward(b3d, p2d, q2d, nw1d if nw1d is not None else p2d.new_empty(0), w, rstd)
            ctx.meta = (lead, k_blocks, n_queries, k_pad, q_pad, block_h, nw1d is not None)
        return out.view(*lead, n_queries, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        b3d, p2d, q2d, nw_saved, w, rstd = ctx.saved_tensors
        lead, k_blocks, n_queries, k_pad, q_pad, block_h, has_weight = ctx.meta
        n_tokens, _, hidden = b3d.shape

        with torch.autocast(p2d.device.type, enabled=False):
            needs_db, needs_dp, needs_dq, needs_dnw = ctx.needs_input_grad[:4]
            needs_db_nonzero = bool(needs_db and k_blocks > 0)
            needs_dnw = bool(needs_dnw and has_weight)
            dout_c = dout.contiguous().view(n_tokens, n_queries, hidden)
            b_arg, nw_arg = (b3d if k_blocks > 0 else p2d), (nw_saved if has_weight else p2d)
            s_bn, s_bk = (b3d.stride(0), b3d.stride(1)) if k_blocks > 0 else (0, 0)

            db = torch.empty(b3d.shape, device=b3d.device, dtype=b3d.dtype) if needs_db else None
            dp = torch.empty(p2d.shape, device=p2d.device, dtype=p2d.dtype) if needs_dp else None
            n_splits = min(n_tokens, 64) if (needs_dnw or needs_dq) else n_tokens
            dnw_part = (
                torch.empty((n_splits, hidden), device=p2d.device, dtype=torch.float32) if needs_dnw else None
            )
            dq_part = (
                torch.empty((n_splits, n_queries, hidden), device=p2d.device, dtype=torch.float32) if needs_dq else None
            )
            db_arg = db if needs_db_nonzero else p2d
            s_dbn, s_dbk = (db.stride(0), db.stride(1)) if needs_db_nonzero else (0, 0)

            _block_attn_res_bwd_fused_kernel[(n_splits,)](
                b_arg, p2d, nw_arg, q2d, w, rstd, dout_c,
                db_arg, dp if needs_dp else p2d,
                dnw_part if dnw_part is not None else p2d,
                dq_part if dq_part is not None else p2d,
                n_tokens, n_splits, k_blocks, hidden, s_bn, s_bk, p2d.stride(0), dout_c.stride(0), dout_c.stride(1),
                q2d.stride(0), s_dbn, s_dbk, dp.stride(0) if needs_dp else 0, hidden**-0.5,
                Q_NUM=n_queries, K_PAD=k_pad, Q_PAD=q_pad, HAS_WEIGHT=has_weight, NEEDS_DB=needs_db_nonzero,
                NEEDS_DP=bool(needs_dp), NEEDS_DNW=needs_dnw, NEEDS_DQ=bool(needs_dq), BLOCK_H=block_h,
            )  # fmt: skip
            dnw = dnw_part.sum(dim=0) if dnw_part is not None else None
            dq = dq_part.sum(dim=0) if dq_part is not None else None

        return (
            None if db is None else db.view(*lead, k_blocks, hidden),
            None if dp is None else dp.view(*lead, hidden),
            None if dq is None else dq.to(q2d.dtype),
            None if dnw is None else dnw.to(nw_saved.dtype),
            None,
        )


def fused_block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused zero-stack attention over ``[block_states, partial_block_states]`` returning ``[..., Q, H]`` fp32."""
    hidden_size = partial_block_states.shape[-1]
    n_queries = queries.shape[0] if queries.ndim == 2 else (queries.numel() // hidden_size if hidden_size > 0 else 0)
    if partial_block_states.numel() == 0 or n_queries == 0:
        out = partial_block_states.new_zeros(
            (*partial_block_states.shape[:-1], n_queries, hidden_size),
            dtype=torch.float32,
        )
        if torch.is_grad_enabled():
            terms = [
                t
                for t in (block_states, partial_block_states, queries, norm_weight)
                if t is not None and t.requires_grad
            ]
            if terms:
                out = out + sum(t.reshape(-1)[:1].sum().float() * 0.0 for t in terms)
        return out

    kp1 = block_states.shape[-2] + 1
    q_pad = _np2(n_queries)
    dev = partial_block_states.device
    common_ok = (
        fused_block_attn_residual_enabled()
        and q_pad <= _MAX_FUSED_Q_PAD
        and _is_plain_cuda_tensor(partial_block_states)
        and _is_plain_cuda_tensor(block_states)
        and _is_plain_cuda_tensor(queries)
        and block_states.device == dev
        and queries.device == dev
        and partial_block_states.dtype in _TRITON_DTYPES
        and block_states.dtype in _TRITON_DTYPES
        and queries.dtype in _TRITON_DTYPES
    )
    if not common_ok:
        return _eager_block_attention_residual(block_states, partial_block_states, queries, norm_weight, eps)

    if norm_weight is None and kp1 <= _MAX_FUSED_KP1:
        needs_grad = torch.is_grad_enabled() and (
            block_states.requires_grad or partial_block_states.requires_grad or queries.requires_grad
        )
        if torch.compiler.is_compiling():
            if not fused_block_attn_residual_compiled_enabled():
                return _eager_block_attention_residual(block_states, partial_block_states, queries, norm_weight, eps)
            if needs_grad:
                return _bar_v2_custom_train_fwd(block_states, partial_block_states, queries, float(eps))[0]
            return _bar_v2_custom_infer(block_states, partial_block_states, queries, float(eps))
        if needs_grad:
            return _FusedBlockAttnResV2.apply(block_states, partial_block_states, queries, float(eps))
        with torch.autocast(dev.type, enabled=False):
            out, *_ = _bar_v2_forward_impl(block_states, partial_block_states, queries, float(eps), save_bwd=False)
        return out

    if (
        norm_weight is not None
        and _is_plain_cuda_tensor(norm_weight)
        and not torch.compiler.is_compiling()
        and kp1 <= 16
        and norm_weight.device == dev
        and norm_weight.dtype in _TRITON_DTYPES
    ):
        return _FusedBlockAttnResidual.apply(block_states, partial_block_states, queries, norm_weight, float(eps))
    return _eager_block_attention_residual(block_states, partial_block_states, queries, norm_weight, eps)
