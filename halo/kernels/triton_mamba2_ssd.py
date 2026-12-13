"""Segment-aware Mamba-2 state-space duality kernels with prescaled two-slice Ozaki fp32 GEMMs.

Supports packed document resets via ``seq_idx`` or ``position_ids``, initial states, and full backward gradients."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.hardware import is_consumer_blackwell_gpu

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only hosts without Triton still import this module and fall back to eager PyTorch.
    triton = None
    tl = None

_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_SUPPORTED_CHUNK_SIZES = frozenset({64, 128})
_SUPPORTED_HEAD_DIMS = frozenset({16, 32, 64, 128})
_SUPPORTED_STATE_SIZES = frozenset({16, 32, 64, 128})
_MAX_HEADS_PER_GROUP = 32
_BLOCK_PN = 1024


def mamba2_ssd_enabled() -> bool:
    """Whether the fused Triton Mamba-2 SSD kernel path is enabled (``HALO_MAMBA2_SSD``, default on)."""
    return env_flag("HALO_MAMBA2_SSD", True)


def position_ids_to_seq_idx(position_ids: torch.Tensor) -> torch.Tensor:
    """Convert packed 2-D ``[batch, seq_len]`` ``position_ids`` resets into monotonic ``int32`` ``seq_idx``."""
    return ((position_ids == 0).cumsum(dim=-1) - 1).to(torch.int32)


def _normalize_seq_idx(seq_idx: torch.Tensor) -> torch.Tensor:
    """Map arbitrary integer segment markers into monotonic ``0, 1, ...`` ``int32`` IDs without host syncs."""
    boundaries = F.pad((seq_idx[:, 1:] != seq_idx[:, :-1]).to(torch.int32), (1, 0))
    return boundaries.cumsum(dim=-1, dtype=torch.int32)


def mamba2_ssd_supported(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> bool:
    """True when tensors sit on CUDA with geometry handled by the Triton SSD kernels."""
    if triton is None or not hidden_states.is_cuda or hidden_states.ndim != 4:
        return False
    device = hidden_states.device
    if hidden_states.dtype not in _SUPPORTED_DTYPES:
        return False
    for tensor in (dt, A, B, C, D, dt_bias, initial_states):
        if tensor is not None and (tensor.device != device or tensor.dtype not in _SUPPORTED_DTYPES):
            return False
    if seq_idx is not None and seq_idx.device != device:
        return False
    batch, seq_len, heads, head_dim = hidden_states.shape
    if batch <= 0 or seq_len <= 0 or B.ndim != 4 or C.ndim != 4 or dt.ndim != 3:
        return False
    groups, state_size = B.shape[2], B.shape[3]
    if groups <= 0 or heads % groups != 0:
        return False
    hg = heads // groups
    if hg <= 0 or (hg & (hg - 1)) != 0 or hg > _MAX_HEADS_PER_GROUP:
        return False
    if (
        chunk_size not in _SUPPORTED_CHUNK_SIZES
        or head_dim not in _SUPPORTED_HEAD_DIMS
        or state_size not in _SUPPORTED_STATE_SIZES
    ):
        return False
    if B.shape != (batch, seq_len, groups, state_size) or C.shape != B.shape or dt.shape != (batch, seq_len, heads):
        return False
    if A.shape != (heads,) or (D is not None and D.shape != (heads,)) or (dt_bias is not None and dt_bias.shape != (heads,)):
        return False
    if initial_states is not None and initial_states.shape != (batch, heads, head_dim, state_size):
        return False
    return not (
        seq_idx is not None
        and (seq_idx.shape != (batch, seq_len) or seq_idx.dtype.is_floating_point or seq_idx.dtype == torch.bool)
    )


if triton is not None:

    @triton.jit
    def _ds_add(a_hi, a_lo, b_hi, b_lo):
        s = a_hi + b_hi
        v = s - a_hi
        e = (a_hi - (s - v)) + (b_hi - v)
        c = e + (a_lo + b_lo)
        hi = s + c
        v2 = hi - s
        lo = (s - (hi - v2)) + (c - v2)
        return hi, lo

    @triton.jit
    def _softplus_and_sig(u):
        e_u = tl.exp(u)
        sp_small = e_u * (1.0 + e_u * (-0.5 + e_u * (0.3333333333333333 + e_u * (-0.25 + 0.2 * e_u))))
        sp_mid = tl.where(u > 0.0, u + tl.log(1.0 + tl.exp(-u)), tl.log(1.0 + e_u))
        sp = tl.where(u > 20.0, u, tl.where(u <= -4.0, sp_small, sp_mid))
        sig = tl.sigmoid(u)
        return sp, sig

    @triton.jit
    def _prescale_split_rows(A):
        mx = tl.max(tl.abs(A), axis=1)
        need_shift = (mx > 0.0) & (mx < 8.673617379884035e-19)  # 2^-60 prevents subnormal loss under prescale.
        s1_inv = tl.where(need_shift, 18446744073709551616.0, 1.0)
        s1_fwd = tl.where(need_shift, 5.421010862427522e-20, 1.0)
        mx1 = mx * s1_inv
        bexp = (mx1.to(tl.int32, bitcast=True) >> 23) & 0xFF
        inv2_bits = tl.where(mx1 > 0.0, (293 - bexp) << 23, 0x3F800000)
        fwd2_bits = tl.where(mx1 > 0.0, (bexp - 39) << 23, 0x3F800000)
        s2_inv = inv2_bits.to(tl.float32, bitcast=True)
        s2_fwd = fwd2_bits.to(tl.float32, bitcast=True)
        As = (A * s1_inv[:, None]) * s2_inv[:, None]
        hi_part = As.to(tl.bfloat16)
        lo_part = (As - hi_part.to(tl.float32)).to(tl.bfloat16)
        return hi_part, lo_part, s1_fwd, s2_fwd

    @triton.jit
    def _mm(A, B, SPLIT_A: tl.constexpr, SPLIT_B: tl.constexpr, SLICE_MODE: tl.constexpr):
        if SLICE_MODE == 1 or ((not SPLIT_A) and (not SPLIT_B)):
            return tl.dot(A.to(tl.bfloat16), B.to(tl.bfloat16))
        if SPLIT_A and (not SPLIT_B):
            Ah, Al, s1, s2 = _prescale_split_rows(A.to(tl.float32))
            Bb = B.to(tl.bfloat16)
            dot = tl.dot(Ah, Bb, acc=tl.dot(Al, Bb))
            return (dot * s2[:, None]) * s1[:, None]
        if (not SPLIT_A) and SPLIT_B:
            BhT, BlT, s1, s2 = _prescale_split_rows(tl.trans(B.to(tl.float32)))
            Ab = A.to(tl.bfloat16)
            dot = tl.dot(Ab, tl.trans(BhT), acc=tl.dot(Ab, tl.trans(BlT)))
            return (dot * s2[None, :]) * s1[None, :]
        Ah, Al, sa1, sa2 = _prescale_split_rows(A.to(tl.float32))
        BhT, BlT, sb1, sb2 = _prescale_split_rows(tl.trans(B.to(tl.float32)))
        Bh = tl.trans(BhT)
        Bl = tl.trans(BlT)
        dot = tl.dot(Ah, Bl)
        dot = tl.dot(Al, Bh, acc=dot)
        dot = tl.dot(Ah, Bh, acc=dot)
        s_lo = tl.minimum(sa2[:, None], sb2[None, :])
        s_hi = tl.maximum(sa2[:, None], sb2[None, :])
        return (((dot * s_lo) * s_hi) * sa1[:, None]) * sb1[None, :]

    @triton.jit
    def _mm_acc(A, B, acc, SPLIT_A: tl.constexpr, SPLIT_B: tl.constexpr, SLICE_MODE: tl.constexpr):
        if SLICE_MODE == 1 or ((not SPLIT_A) and (not SPLIT_B)):
            return tl.dot(A.to(tl.bfloat16), B.to(tl.bfloat16), acc=acc)
        return acc + _mm(A, B, SPLIT_A, SPLIT_B, SLICE_MODE)

    @triton.jit
    def _load_decay_prep(
        dt_ptr,
        dt_bias_ptr,
        A_ptr,
        seq_idx_ptr,
        b,
        s,
        h,
        S,
        stride_dtb,
        stride_dtt,
        stride_dth,
        stride_sb,
        stride_st,
        dt_min,
        dt_max,
        HAS_DT_BIAS: tl.constexpr,
        DT_SOFTPLUS: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        H0_IS_NONE: tl.constexpr,
        C: tl.constexpr,
    ):
        offs_c = tl.arange(0, C)
        offs_t = s + offs_c
        valid_t = offs_t < S

        dt_vals = tl.load(
            dt_ptr + b * stride_dtb + offs_t * stride_dtt + h * stride_dth,
            mask=valid_t,
            other=0.0,
        ).to(tl.float32)

        u = dt_vals + tl.load(dt_bias_ptr + h).to(tl.float32) if HAS_DT_BIAS else dt_vals

        if DT_SOFTPLUS:
            sp, _ = _softplus_and_sig(u)
        else:
            sp = u

        Delta = tl.where(valid_t, tl.minimum(tl.maximum(sp, dt_min), dt_max), 0.0)
        A_val = tl.load(A_ptr + h).to(tl.float32)

        if HAS_SEQ_IDX:
            seg_last = tl.load(seq_idx_ptr + b * stride_sb + (S - 1) * stride_st).to(tl.int32)
            seg = tl.load(seq_idx_ptr + b * stride_sb + offs_t * stride_st, mask=valid_t, other=seg_last).to(tl.int32)
            offs_tm1 = tl.maximum(offs_t - 1, 0)
            seg_m1 = tl.load(
                seq_idx_ptr + b * stride_sb + offs_tm1 * stride_st, mask=valid_t, other=seg_last
            ).to(tl.int32)
            if s > 0:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb + (s - 1) * stride_st).to(tl.int32)
            else:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb).to(tl.int32)
            is_reset = tl.where(offs_t == 0, H0_IS_NONE, tl.where(valid_t, seg != seg_m1, False))
            seg_end = tl.sum(tl.where(offs_c == C - 1, seg, 0), axis=0)
        else:
            seg = tl.zeros((C,), dtype=tl.int32)
            seg_prev = 0
            seg_end = 0
            is_reset = tl.where(offs_t == 0, H0_IS_NONE, False)

        a = tl.where(is_reset | (~valid_t), 0.0, A_val * Delta)
        hi, lo = tl.associative_scan((a, tl.zeros_like(a)), axis=0, combine_fn=_ds_add)
        return Delta, hi, lo, seg, seg_prev, seg_end, is_reset, valid_t

    def _prune_fwd_configs(configs, named_args, **kwargs):
        if is_consumer_blackwell_gpu():
            sub = [cfg for cfg in configs if cfg.num_stages == 1]
            if sub:
                return sub
        return configs

    @triton.autotune(
        configs=[
            triton.Config({"BK": 64}, num_warps=4, num_stages=2),
            triton.Config({"BK": 32}, num_warps=4, num_stages=2),
            triton.Config({"BK": 64}, num_warps=4, num_stages=1),
            triton.Config({"BK": 32}, num_warps=4, num_stages=1),
        ],
        key=["C", "P", "N", "SLICE_MODE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_fwd_configs},
    )
    @triton.jit(do_not_specialize=["S", "Q", "stride_dtb", "stride_sb", "stride_db"])
    def _k1_chunk_state(
        x_ptr, dt_ptr, dt_bias_ptr, A_ptr, B_ptr, seq_idx_ptr,
        hb_ptr, ws_ptr, deltas_ptr,
        S, Q, Hg: tl.constexpr,
        stride_xb, stride_xt, stride_xh, stride_xp,
        stride_dtb, stride_dtt, stride_dth,
        stride_bb, stride_bt, stride_bg, stride_bn,
        stride_sb, stride_st,
        stride_hb, stride_hq, stride_hh, stride_hp, stride_hn,
        stride_w0, stride_wb, stride_wq, stride_wh, stride_wc,
        stride_db, stride_dq, stride_dh,
        dt_min, dt_max,
        HAS_DT_BIAS: tl.constexpr,
        DT_SOFTPLUS: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        H0_IS_NONE: tl.constexpr,
        SLICE_MODE: tl.constexpr,
        XBC_2SLICE: tl.constexpr,
        SEG_GUARD: tl.constexpr,
        C: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_bq = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq % Q
        g = h // Hg
        s = q * C

        Delta, hi, lo, seg, seg_prev, seg_end, _, _ = _load_decay_prep(
            dt_ptr, dt_bias_ptr, A_ptr, seq_idx_ptr, b, s, h, S,
            stride_dtb, stride_dtt, stride_dth, stride_sb, stride_st, dt_min, dt_max,
            HAS_DT_BIAS, DT_SOFTPLUS, HAS_SEQ_IDX, H0_IS_NONE, C,
        )

        offs_c = tl.arange(0, C)
        ws_base = b * stride_wb + q * stride_wq + h * stride_wh + offs_c * stride_wc
        tl.store(ws_ptr + 0 * stride_w0 + ws_base, Delta)
        tl.store(ws_ptr + 1 * stride_w0 + ws_base, hi)
        tl.store(ws_ptr + 2 * stride_w0 + ws_base, lo)

        hi_end = tl.sum(tl.where(offs_c == C - 1, hi, 0.0), axis=0)
        lo_end = tl.sum(tl.where(offs_c == C - 1, lo, 0.0), axis=0)

        if HAS_SEQ_IDX:
            ml = seg == seg_end
            le = tl.where(ml, tl.exp(tl.where(ml, (hi_end - hi) + (lo_end - lo), 0.0)), 0.0)
            md_end = seg_end == seg_prev
            delta = tl.where(md_end, tl.exp(tl.where(md_end, hi_end + lo_end, 0.0)), 0.0)
            seg_first = tl.load(seq_idx_ptr + b * stride_sb + s * stride_st, mask=(s < S), other=seg_end).to(tl.int32)
            single_seg = seg_first == seg_end
        else:
            le = tl.exp((hi_end - hi) + (lo_end - lo))
            delta = tl.exp(hi_end + lo_end)
            single_seg = True

        tl.store(deltas_ptr + b * stride_db + q * stride_dq + h * stride_dh, delta)

        scale = le * Delta
        scale_blocks = tl.reshape(scale, (C // BK, BK))
        offs_p = tl.arange(0, P)
        offs_n = tl.arange(0, N)
        acc = tl.zeros((P, N), dtype=tl.float32)

        for j0 in range(0, C, BK):
            live_j = (s + j0) < S
            if HAS_SEQ_IDX and SEG_GUARD and live_j and (not single_seg):
                j_end = tl.minimum(s + j0 + BK - 1, S - 1)
                seg_j_max = tl.load(seq_idx_ptr + b * stride_sb + j_end * stride_st).to(tl.int32)
                live_j = seg_j_max == seg_end

            if live_j:
                offs_j = j0 + tl.arange(0, BK)
                offs_t = s + offs_j
                m_j = offs_t < S
                j_blk = j0 // BK
                sc_j = tl.sum(tl.where(tl.arange(0, C // BK)[:, None] == j_blk, scale_blocks, 0.0), axis=0)

                x_j = tl.load(
                    x_ptr + b * stride_xb + offs_t[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                    mask=m_j[:, None], other=0.0,
                ).to(tl.float32)
                b_j = tl.load(
                    B_ptr + b * stride_bb + offs_t[:, None] * stride_bt + g * stride_bg + offs_n[None, :] * stride_bn,
                    mask=m_j[:, None], other=0.0,
                )
                xt_scaled = tl.trans(tl.where(sc_j[:, None] != 0.0, x_j * sc_j[:, None], 0.0))
                acc = _mm_acc(xt_scaled, b_j, acc, True, XBC_2SLICE, SLICE_MODE)

        tl.store(
            hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n[None, :] * stride_hn,
            acc,
        )

    @triton.jit(do_not_specialize=["Q", "stride_db"])
    def _k2_state_passing(
        hb_ptr, deltas_ptr, h0_ptr, hfin_ptr,
        Q, H, PN,
        stride_hb, stride_hq, stride_hh, stride_hpn,
        stride_db, stride_dq, stride_dh,
        stride_h0b, stride_h0h, stride_h0pn,
        stride_hfb, stride_hfh, stride_hfpn,
        HAS_H0: tl.constexpr,
        WRITE_HFIN: tl.constexpr,
        BLOCK_PN: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_pn = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        offs_pn = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        mask_pn = offs_pn < PN

        if HAS_H0:
            hcur = tl.load(
                h0_ptr + b * stride_h0b + h * stride_h0h + offs_pn * stride_h0pn,
                mask=mask_pn, other=0.0,
            ).to(tl.float32)
        else:
            hcur = tl.zeros((BLOCK_PN,), dtype=tl.float32)

        hb_base = b * stride_hb + h * stride_hh + offs_pn * stride_hpn
        d_base = b * stride_db + h * stride_dh

        for q in range(0, Q):
            hb_q_ptr = hb_ptr + q * stride_hq + hb_base
            local_q = tl.load(hb_q_ptr, mask=mask_pn, other=0.0)
            delta_q = tl.load(deltas_ptr + d_base + q * stride_dq)
            tl.store(hb_q_ptr, hcur, mask=mask_pn)
            hcur = tl.where(delta_q != 0.0, delta_q * hcur + local_q, local_q)

        if WRITE_HFIN:
            tl.store(
                hfin_ptr + b * stride_hfb + h * stride_hfh + offs_pn * stride_hfpn,
                hcur, mask=mask_pn,
            )

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=1),
        ],
        key=["C", "P", "N", "Hg", "SLICE_MODE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_fwd_configs},
    )
    @triton.jit(do_not_specialize=["S", "Q", "stride_sb"])
    def _k3_chunk_scan(
        x_ptr, B_ptr, C_ptr, D_ptr, seq_idx_ptr, hb_ptr, ws_ptr, y_ptr,
        S, Q, Hg: tl.constexpr,
        stride_xb, stride_xt, stride_xh, stride_xp,
        stride_bb, stride_bt, stride_bg, stride_bn,
        stride_cb, stride_ct, stride_cg, stride_cn,
        stride_sb, stride_st,
        stride_hb, stride_hq, stride_hh, stride_hp, stride_hn,
        stride_w0, stride_wb, stride_wq, stride_wh, stride_wc,
        stride_yb, stride_yt, stride_yh, stride_yp,
        HAS_D: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        H0_IS_NONE: tl.constexpr,
        SLICE_MODE: tl.constexpr,
        XBC_2SLICE: tl.constexpr,
        SEG_GUARD: tl.constexpr,
        C: tl.constexpr,
        HALF_C: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
    ):
        pid_0 = tl.program_id(0)
        g = tl.program_id(1).to(tl.int64)
        i_half = pid_0 % 2
        pid_bq = (pid_0 // 2).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq % Q
        s = q * C
        i0 = i_half * HALF_C
        if s + i0 >= S:
            return

        offs_i = i0 + tl.arange(0, HALF_C)
        offs_ti = s + offs_i
        valid_i = offs_ti < S
        offs_n = tl.arange(0, N)
        offs_p = tl.arange(0, P)

        if HAS_SEQ_IDX:
            seg_last = tl.load(seq_idx_ptr + b * stride_sb + (S - 1) * stride_st).to(tl.int32)
            seg_i = tl.load(seq_idx_ptr + b * stride_sb + offs_ti * stride_st, mask=valid_i, other=seg_last).to(tl.int32)
            seg_min_i = tl.load(seq_idx_ptr + b * stride_sb + (s + i0) * stride_st).to(tl.int32)
            if s > 0:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb + (s - 1) * stride_st).to(tl.int32)
            else:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb).to(tl.int32)
            md_i = seg_i == seg_prev
            has_q_carry = (q > 0) if H0_IS_NONE else True
            has_carry = has_q_carry & ((seg_min_i == seg_prev) if SEG_GUARD else True)
        else:
            seg_last = 0
            seg_i = tl.zeros((HALF_C,), dtype=tl.int32)
            seg_min_i = 0
            md_i = offs_i >= 0
            has_carry = (q > 0) if H0_IS_NONE else True

        C_i = tl.load(
            C_ptr + b * stride_cb + offs_ti[:, None] * stride_ct + g * stride_cg + offs_n[None, :] * stride_cn,
            mask=valid_i[:, None], other=0.0,
        )

        offs_0 = tl.arange(0, HALF_C)
        offs_t0 = s + offs_0
        m0 = offs_t0 < S
        offs_1 = HALF_C + tl.arange(0, HALF_C)
        offs_t1 = s + offs_1
        m1 = offs_t1 < S

        if i_half == 0:
            B_0 = tl.load(
                B_ptr + b * stride_bb + offs_t0[:, None] * stride_bt + g * stride_bg + offs_n[None, :] * stride_bn,
                mask=m0[:, None], other=0.0,
            )
            G_0 = _mm(C_i, tl.trans(B_0), XBC_2SLICE, XBC_2SLICE, SLICE_MODE)
            G_1 = G_0
            live_0 = True
            live_1 = False
            seg_0 = tl.load(seq_idx_ptr + b * stride_sb + offs_t0 * stride_st, mask=m0, other=seg_last).to(tl.int32) if HAS_SEQ_IDX else seg_i
            seg_1 = seg_0
        else:
            B_1 = tl.load(
                B_ptr + b * stride_bb + offs_t1[:, None] * stride_bt + g * stride_bg + offs_n[None, :] * stride_bn,
                mask=m1[:, None], other=0.0,
            )
            G_1 = _mm(C_i, tl.trans(B_1), XBC_2SLICE, XBC_2SLICE, SLICE_MODE)
            live_1 = True
            seg_1 = tl.load(seq_idx_ptr + b * stride_sb + offs_t1 * stride_st, mask=m1, other=seg_last).to(tl.int32) if HAS_SEQ_IDX else seg_i

            if HAS_SEQ_IDX and SEG_GUARD:
                seg_max_0 = tl.load(seq_idx_ptr + b * stride_sb + (s + HALF_C - 1) * stride_st).to(tl.int32)
                live_0 = seg_max_0 >= seg_min_i
            else:
                live_0 = True

            if live_0:
                B_0 = tl.load(
                    B_ptr + b * stride_bb + offs_t0[:, None] * stride_bt + g * stride_bg + offs_n[None, :] * stride_bn,
                    mask=m0[:, None], other=0.0,
                )
                G_0 = _mm(C_i, tl.trans(B_0), XBC_2SLICE, XBC_2SLICE, SLICE_MODE)
                seg_0 = tl.load(seq_idx_ptr + b * stride_sb + offs_t0 * stride_st, mask=m0, other=seg_last).to(tl.int32) if HAS_SEQ_IDX else seg_i
            else:
                G_0 = tl.zeros((HALF_C, HALF_C), dtype=tl.float32)
                seg_0 = seg_1

        rows = offs_i[:, None]
        for h_loc in range(0, Hg):
            h = g * Hg + h_loc
            ws_base = b * stride_wb + q * stride_wq + h * stride_wh
            hi_i = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_i * stride_wc)
            lo_i = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_i * stride_wc)

            if has_carry:
                d = tl.where(md_i, tl.exp(tl.where(md_i, hi_i + lo_i, 0.0)), 0.0)
                Hb_h = tl.load(
                    hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n[None, :] * stride_hn
                ).to(tl.float32)
                CH = _mm(C_i, tl.trans(Hb_h), XBC_2SLICE, True, SLICE_MODE)
                Y_acc = tl.where(md_i[:, None], d[:, None] * CH, 0.0)
            else:
                Y_acc = tl.zeros((HALF_C, P), dtype=tl.float32)

            if live_0:
                Delta_0 = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_0 * stride_wc)
                hi_0 = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_0 * stride_wc)
                lo_0 = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_0 * stride_wc)
                if i_half == 0:
                    tri_0 = (rows >= offs_0[None, :]) & (seg_i[:, None] == seg_0[None, :]) if HAS_SEQ_IDX else (rows >= offs_0[None, :])
                else:
                    tri_0 = (seg_i[:, None] == seg_0[None, :]) if HAS_SEQ_IDX else (rows >= offs_0[None, :])
                L_0 = tl.where(tri_0, tl.exp(tl.where(tri_0, (hi_i[:, None] - hi_0[None, :]) + (lo_i[:, None] - lo_0[None, :]), 0.0)), 0.0)
                M_0 = tl.where(tri_0, L_0 * G_0 * Delta_0[None, :], 0.0)
                X_0 = tl.load(
                    x_ptr + b * stride_xb + offs_t0[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                    mask=m0[:, None], other=0.0,
                )
                Y_acc = _mm_acc(M_0, X_0, Y_acc, True, XBC_2SLICE, SLICE_MODE)

            if live_1:
                Delta_1 = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_1 * stride_wc)
                hi_1 = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_1 * stride_wc)
                lo_1 = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_1 * stride_wc)
                tri_1 = (rows >= offs_1[None, :]) & (seg_i[:, None] == seg_1[None, :]) if HAS_SEQ_IDX else (rows >= offs_1[None, :])
                L_1 = tl.where(tri_1, tl.exp(tl.where(tri_1, (hi_i[:, None] - hi_1[None, :]) + (lo_i[:, None] - lo_1[None, :]), 0.0)), 0.0)
                M_1 = tl.where(tri_1, L_1 * G_1 * Delta_1[None, :], 0.0)
                X_1 = tl.load(
                    x_ptr + b * stride_xb + offs_t1[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                    mask=m1[:, None], other=0.0,
                )
                Y_acc = _mm_acc(M_1, X_1, Y_acc, True, XBC_2SLICE, SLICE_MODE)

            if HAS_D:
                D_val = tl.load(D_ptr + h).to(tl.float32)
                X_i = tl.load(
                    x_ptr + b * stride_xb + offs_ti[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                    mask=valid_i[:, None], other=0.0,
                ).to(tl.float32)
                Y_acc += D_val * X_i

            tl.store(
                y_ptr + b * stride_yb + offs_ti[:, None] * stride_yt + h * stride_yh + offs_p[None, :] * stride_yp,
                Y_acc, mask=valid_i[:, None],
            )

    @triton.autotune(
        configs=[
            triton.Config({"BK": 64}, num_warps=4, num_stages=2),
            triton.Config({"BK": 32}, num_warps=4, num_stages=2),
            triton.Config({"BK": 64}, num_warps=4, num_stages=1),
            triton.Config({"BK": 32}, num_warps=4, num_stages=1),
        ],
        key=["C", "P", "N", "SLICE_MODE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_fwd_configs},
    )
    @triton.jit(do_not_specialize=["S", "Q", "stride_dtb", "stride_sb", "stride_db"])
    def _k4_bwd_local(
        ybar_ptr, dt_ptr, dt_bias_ptr, A_ptr, C_ptr, seq_idx_ptr,
        lin_ptr, ws_ptr, deltas_ptr,
        S, Q, Hg: tl.constexpr,
        stride_ybb, stride_ybt, stride_ybh, stride_ybp,
        stride_dtb, stride_dtt, stride_dth,
        stride_cb, stride_ct, stride_cg, stride_cn,
        stride_sb, stride_st,
        stride_lb, stride_lq, stride_lh, stride_lp, stride_ln,
        stride_w0, stride_wb, stride_wq, stride_wh, stride_wc,
        stride_db, stride_dq, stride_dh,
        dt_min, dt_max,
        HAS_DT_BIAS: tl.constexpr,
        DT_SOFTPLUS: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        H0_IS_NONE: tl.constexpr,
        SLICE_MODE: tl.constexpr,
        XBC_2SLICE: tl.constexpr,
        SEG_GUARD: tl.constexpr,
        C: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_bq = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq % Q
        g = h // Hg
        s = q * C

        Delta, hi, lo, seg, seg_prev, _, _, _ = _load_decay_prep(
            dt_ptr, dt_bias_ptr, A_ptr, seq_idx_ptr, b, s, h, S,
            stride_dtb, stride_dtt, stride_dth, stride_sb, stride_st, dt_min, dt_max,
            HAS_DT_BIAS, DT_SOFTPLUS, HAS_SEQ_IDX, H0_IS_NONE, C,
        )

        offs_c = tl.arange(0, C)
        ws_base = b * stride_wb + q * stride_wq + h * stride_wh + offs_c * stride_wc
        tl.store(ws_ptr + 0 * stride_w0 + ws_base, Delta)
        tl.store(ws_ptr + 1 * stride_w0 + ws_base, hi)
        tl.store(ws_ptr + 2 * stride_w0 + ws_base, lo)

        if HAS_SEQ_IDX:
            md_all = seg == seg_prev
            d_all = tl.where(md_all, tl.exp(tl.where(md_all, hi + lo, 0.0)), 0.0)
            d_end = tl.sum(tl.where(offs_c == C - 1, d_all, 0.0), axis=0)
            seg_first = tl.load(seq_idx_ptr + b * stride_sb + s * stride_st, mask=(s < S), other=seg_prev).to(tl.int32)
            has_q_carry = (q > 0) if H0_IS_NONE else True
            has_carry = has_q_carry & ((seg_first == seg_prev) if SEG_GUARD else True)
        else:
            d_all = tl.exp(hi + lo)
            d_end = tl.sum(tl.where(offs_c == C - 1, d_all, 0.0), axis=0)
            has_carry = (q > 0) if H0_IS_NONE else True
        tl.store(deltas_ptr + b * stride_db + q * stride_dq + h * stride_dh, d_end)

        offs_p = tl.arange(0, P)
        offs_n = tl.arange(0, N)
        acc = tl.zeros((P, N), dtype=tl.float32)

        if has_carry:
            d_blocks = tl.reshape(d_all, (C // BK, BK))
            for j0 in range(0, C, BK):
                offs_j = j0 + tl.arange(0, BK)
                offs_t = s + offs_j
                m_j = offs_t < S
                j_blk = j0 // BK
                d_j = tl.sum(tl.where(tl.arange(0, C // BK)[:, None] == j_blk, d_blocks, 0.0), axis=0)

                yb_j = tl.load(
                    ybar_ptr + b * stride_ybb + offs_t[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                    mask=m_j[:, None], other=0.0,
                ).to(tl.float32)
                c_j = tl.load(
                    C_ptr + b * stride_cb + offs_t[:, None] * stride_ct + g * stride_cg + offs_n[None, :] * stride_cn,
                    mask=m_j[:, None], other=0.0,
                )
                yb_scaled_T = tl.trans(tl.where(d_j[:, None] != 0.0, yb_j * d_j[:, None], 0.0))
                acc = _mm_acc(yb_scaled_T, c_j, acc, True, XBC_2SLICE, SLICE_MODE)

        tl.store(
            lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n[None, :] * stride_ln,
            acc,
        )

    @triton.jit(do_not_specialize=["Q", "stride_db"])
    def _k5_costate_passing(
        lin_ptr, deltas_ptr, hfin_bar_ptr, dh0_ptr,
        Q, H, PN,
        stride_lb, stride_lq, stride_lh, stride_lpn,
        stride_db, stride_dq, stride_dh,
        stride_fb, stride_fh, stride_fpn,
        stride_hb, stride_hh, stride_hpn,
        HAS_HFIN_BAR: tl.constexpr,
        WRITE_DH0: tl.constexpr,
        BLOCK_PN: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_pn = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        offs_pn = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        mask_pn = offs_pn < PN

        if HAS_HFIN_BAR:
            lcur = tl.load(
                hfin_bar_ptr + b * stride_fb + h * stride_fh + offs_pn * stride_fpn,
                mask=mask_pn, other=0.0,
            ).to(tl.float32)
        else:
            lcur = tl.zeros((BLOCK_PN,), dtype=tl.float32)

        lin_base = b * stride_lb + h * stride_lh + offs_pn * stride_lpn
        d_base = b * stride_db + h * stride_dh

        for q_rev in range(0, Q):
            q = Q - 1 - q_rev
            lin_q_ptr = lin_ptr + q * stride_lq + lin_base
            u_q = tl.load(lin_q_ptr, mask=mask_pn, other=0.0)
            delta_q = tl.load(deltas_ptr + d_base + q * stride_dq)
            tl.store(lin_q_ptr, lcur, mask=mask_pn)
            lcur = tl.where(delta_q != 0.0, u_q + delta_q * lcur, u_q)

        if WRITE_DH0:
            tl.store(
                dh0_ptr + b * stride_hb + h * stride_hh + offs_pn * stride_hpn,
                lcur, mask=mask_pn,
            )

    def _prune_bwd_configs(configs, named_args, **kwargs):
        p_val = kwargs.get("P", named_args.get("P", 64))
        n_val = kwargs.get("N", named_args.get("N", 128))
        c_val = kwargs.get("C", named_args.get("C", 128))
        ybar_2s = kwargs.get("YBAR_2SLICE", named_args.get("YBAR_2SLICE", False))
        xbc_2s = kwargs.get("XBC_2SLICE", named_args.get("XBC_2SLICE", False))
        narrowed = [cfg for cfg in configs if cfg.kwargs.get("BN_BWD", 32) <= c_val] or list(configs)
        if p_val < 64 or n_val < 128 or c_val < 128:
            sub = [cfg for cfg in narrowed if cfg.num_warps <= 4]
            if sub:
                narrowed = sub
        if ybar_2s or xbc_2s or is_consumer_blackwell_gpu():
            # 2-slice fp32 operands and SM120's 99 KiB SMEM budget require single-stage pipelining.
            sub = [cfg for cfg in narrowed if cfg.num_stages == 1]
            if sub:
                narrowed = sub
        if is_consumer_blackwell_gpu():
            # Keep SM120 backward tiles compact within 99 KiB SMEM.
            sub = [cfg for cfg in narrowed if cfg.kwargs.get("BN_BWD", 32) <= 32]
            if sub:
                narrowed = sub
        elif c_val >= 64 and p_val >= 64:
            # Hopper WGMMA and datacenter Blackwell tcgen05 require M >= 64 across the 9 backward GEMMs.
            sub = [cfg for cfg in narrowed if cfg.kwargs.get("BN_BWD", 64) >= 64]
            if sub:
                narrowed = sub
        return narrowed

    @triton.autotune(
        configs=[
            triton.Config({"BN_BWD": 64}, num_warps=8, num_stages=1),
            triton.Config({"BN_BWD": 64}, num_warps=4, num_stages=1),
            triton.Config({"BN_BWD": 32}, num_warps=8, num_stages=1),
            triton.Config({"BN_BWD": 32}, num_warps=4, num_stages=2),
        ],
        key=["C", "P", "N", "SLICE_MODE", "YBAR_2SLICE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_bwd_configs},
    )
    @triton.jit(do_not_specialize=["S", "Q", "stride_dtb", "stride_sb", "stride_delb", "stride_ddtb", "stride_pb"])
    def _k6a_chunk_bwd_dx_da(
        x_ptr, dt_ptr, dt_bias_ptr, A_ptr, B_ptr, C_ptr, D_ptr, seq_idx_ptr,
        ybar_ptr, hb_ptr, lin_ptr, ws_ptr, deltas_ptr,
        dx_ptr, ddt_ptr, dA_part_ptr, dD_part_ptr, ddt_bias_part_ptr,
        S, Q, Hg: tl.constexpr,
        stride_xb, stride_xt, stride_xh, stride_xp,
        stride_dtb, stride_dtt, stride_dth,
        stride_bb, stride_bt, stride_bg, stride_bn,
        stride_cb, stride_ct, stride_cg, stride_cn,
        stride_sb, stride_st,
        stride_ybb, stride_ybt, stride_ybh, stride_ybp,
        stride_hb, stride_hq, stride_hh, stride_hp, stride_hn,
        stride_lb, stride_lq, stride_lh, stride_lp, stride_ln,
        stride_w0, stride_wb, stride_wq, stride_wh, stride_wc,
        stride_delb, stride_delq, stride_delh,
        stride_dxb, stride_dxt, stride_dxh, stride_dxp,
        stride_ddtb, stride_ddtt, stride_ddth,
        stride_pb, stride_pq, stride_ph,
        dt_min, dt_max,
        HAS_D: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        DT_SOFTPLUS: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        H0_IS_NONE: tl.constexpr,
        SLICE_MODE: tl.constexpr,
        YBAR_2SLICE: tl.constexpr,
        XBC_2SLICE: tl.constexpr,
        C: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        NH: tl.constexpr,
        TWO_HALVES: tl.constexpr,
        BN_BWD: tl.constexpr,
    ):
        """Per-head backward kernel for ``dx``, ``ddt``, ``dA``, ``dD``, and ``ddt_bias`` with 1-D per-head accumulators."""
        pid_bq = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq % Q
        g = h // Hg
        s = q * C

        offs_c = tl.arange(0, C)
        offs_t = s + offs_c
        valid_t = offs_t < S
        offs_p = tl.arange(0, P)
        offs_n0 = tl.arange(0, NH)
        offs_n1 = NH + tl.arange(0, NH)

        if HAS_SEQ_IDX:
            seg_last = tl.load(seq_idx_ptr + b * stride_sb + (S - 1) * stride_st).to(tl.int32)
            seg = tl.load(seq_idx_ptr + b * stride_sb + offs_t * stride_st, mask=valid_t, other=seg_last).to(tl.int32)
            offs_tm1 = tl.maximum(offs_t - 1, 0)
            seg_m1 = tl.load(
                seq_idx_ptr + b * stride_sb + offs_tm1 * stride_st, mask=valid_t, other=seg_last
            ).to(tl.int32)
            if s > 0:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb + (s - 1) * stride_st).to(tl.int32)
            else:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb).to(tl.int32)
            seg_end = tl.sum(tl.where(offs_c == C - 1, seg, 0), axis=0)
            is_reset_all = tl.where(offs_t == 0, H0_IS_NONE, tl.where(valid_t, seg != seg_m1, False))
            md_all = seg == seg_prev
        else:
            seg = tl.zeros((C,), dtype=tl.int32)
            seg_last = 0
            seg_prev = 0
            seg_end = 0
            is_reset_all = tl.where(offs_t == 0, H0_IS_NONE, False)
            md_all = offs_c >= 0

        ws_base = b * stride_wb + q * stride_wq + h * stride_wh
        hi = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_c * stride_wc)
        lo = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_c * stride_wc)
        hi_end = tl.sum(tl.where(offs_c == C - 1, hi, 0.0), axis=0)
        lo_end = tl.sum(tl.where(offs_c == C - 1, lo, 0.0), axis=0)
        d = tl.where(md_all, tl.exp(tl.where(md_all, hi + lo, 0.0)), 0.0)
        delta_h = tl.load(deltas_ptr + b * stride_delb + q * stride_delq + h * stride_delh)

        Yb_h = tl.load(
            ybar_ptr + b * stride_ybb + offs_t[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
            mask=valid_t[:, None], other=0.0,
        )
        Hb_0 = tl.load(
            hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n0[None, :] * stride_hn
        ).to(tl.float32)
        Lin_0_init = tl.load(
            lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n0[None, :] * stride_ln
        ).to(tl.float32)
        dot_lh = tl.sum(Lin_0_init * Hb_0)
        YH_0 = _mm(Yb_h, Hb_0, YBAR_2SLICE, True, SLICE_MODE)
        C_0_init = tl.load(
            C_ptr + b * stride_cb + offs_t[:, None] * stride_ct + g * stride_cg + offs_n0[None, :] * stride_cn,
            mask=valid_t[:, None], other=0.0,
        )
        wH_sum = tl.sum(C_0_init.to(tl.float32) * YH_0, axis=1)

        if TWO_HALVES:
            Hb_1 = tl.load(
                hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n1[None, :] * stride_hn
            ).to(tl.float32)
            Lin_1_init = tl.load(
                lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n1[None, :] * stride_ln
            ).to(tl.float32)
            dot_lh += tl.sum(Lin_1_init * Hb_1)
            YH_1 = _mm(Yb_h, Hb_1, YBAR_2SLICE, True, SLICE_MODE)
            C_1_init = tl.load(
                C_ptr + b * stride_cb + offs_t[:, None] * stride_ct + g * stride_cg + offs_n1[None, :] * stride_cn,
                mask=valid_t[:, None], other=0.0,
            )
            wH_sum += tl.sum(C_1_init.to(tl.float32) * YH_1, axis=1)

        wH = tl.where(md_all, d * wH_sum, 0.0)
        ab = tl.cumsum(wH, axis=0, reverse=True) + tl.where(delta_h != 0.0, delta_h * dot_lh, 0.0)
        gxx = tl.zeros((C,), dtype=tl.float32)
        dD_acc = 0.0

        rows = offs_c[:, None]
        cols_bn = tl.arange(0, BN_BWD)[None, :]
        D_val = tl.load(D_ptr + h).to(tl.float32) if HAS_D else 0.0

        for j0 in range(0, C, BN_BWD):
            offs_j = j0 + tl.arange(0, BN_BWD)
            offs_tj = s + offs_j
            mask_j = offs_tj < S
            cols = j0 + cols_bn
            mask_rect = rows > cols

            B_J0 = tl.load(
                B_ptr + b * stride_bb + offs_tj[:, None] * stride_bt + g * stride_bg + offs_n0[None, :] * stride_bn,
                mask=mask_j[:, None], other=0.0,
            )
            C_0_j = tl.load(
                C_ptr + b * stride_cb + offs_t[:, None] * stride_ct + g * stride_cg + offs_n0[None, :] * stride_cn,
                mask=valid_t[:, None], other=0.0,
            )
            G_J = _mm(C_0_j, tl.trans(B_J0), XBC_2SLICE, XBC_2SLICE, SLICE_MODE)
            if TWO_HALVES:
                B_J1_g = tl.load(
                    B_ptr + b * stride_bb + offs_tj[:, None] * stride_bt + g * stride_bg + offs_n1[None, :] * stride_bn,
                    mask=mask_j[:, None], other=0.0,
                )
                C_1_j = tl.load(
                    C_ptr + b * stride_cb + offs_t[:, None] * stride_ct + g * stride_cg + offs_n1[None, :] * stride_cn,
                    mask=valid_t[:, None], other=0.0,
                )
                G_J = _mm_acc(C_1_j, tl.trans(B_J1_g), G_J, XBC_2SLICE, XBC_2SLICE, SLICE_MODE)

            if HAS_SEQ_IDX:
                seg_J = tl.load(seq_idx_ptr + b * stride_sb + offs_tj * stride_st, mask=mask_j, other=seg_last).to(tl.int32)
                tri_J = (rows >= cols) & (seg[:, None] == seg_J[None, :])
                ml_J = seg_J == seg_end
            else:
                tri_J = rows >= cols
                ml_J = offs_j >= 0

            Delta_J = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_j * stride_wc)
            hi_J = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_j * stride_wc)
            lo_J = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_j * stride_wc)

            D_J = (hi[:, None] - hi_J[None, :]) + (lo[:, None] - lo_J[None, :])
            L_J = tl.where(tri_J, tl.exp(tl.where(tri_J, D_J, 0.0)), 0.0)
            le_J = tl.where(ml_J, tl.exp(tl.where(ml_J, (hi_end - hi_J) + (lo_end - lo_J), 0.0)), 0.0)

            X_J = tl.load(
                x_ptr + b * stride_xb + offs_tj[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                mask=mask_j[:, None], other=0.0,
            )
            Z_J = _mm(Yb_h, tl.trans(X_J), YBAR_2SLICE, XBC_2SLICE, SLICE_MODE) * Delta_J[None, :]

            V_J = tl.cumsum(tl.where(tri_J, L_J * (G_J * Z_J), 0.0), axis=0, reverse=True)
            ab += tl.sum(tl.where(mask_rect, V_J, 0.0), axis=1)

            M_J = tl.where(tri_J, L_J * G_J, 0.0)
            gX_tilde_J = _mm(tl.trans(M_J), Yb_h, True, YBAR_2SLICE, SLICE_MODE)

            Lin_0_j = tl.load(
                lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n0[None, :] * stride_ln
            ).to(tl.float32)
            BL_J = _mm(B_J0, tl.trans(Lin_0_j), XBC_2SLICE, True, SLICE_MODE)
            XL_0 = Delta_J[:, None] * _mm(X_J, Lin_0_j, XBC_2SLICE, True, SLICE_MODE)
            wL_sum = tl.sum(B_J0.to(tl.float32) * XL_0, axis=1)
            if TWO_HALVES:
                B_J1_l = tl.load(
                    B_ptr + b * stride_bb + offs_tj[:, None] * stride_bt + g * stride_bg + offs_n1[None, :] * stride_bn,
                    mask=mask_j[:, None], other=0.0,
                )
                Lin_1_j = tl.load(
                    lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n1[None, :] * stride_ln
                ).to(tl.float32)
                BL_J += _mm(B_J1_l, tl.trans(Lin_1_j), XBC_2SLICE, True, SLICE_MODE)
                XL_1 = Delta_J[:, None] * _mm(X_J, Lin_1_j, XBC_2SLICE, True, SLICE_MODE)
                wL_sum += tl.sum(B_J1_l.to(tl.float32) * XL_1, axis=1)
            gX_tilde_J += tl.where(ml_J[:, None], le_J[:, None] * BL_J, 0.0)
            gxx_J = tl.sum(gX_tilde_J * X_J.to(tl.float32), axis=1)
            xbar_J = Delta_J[:, None] * gX_tilde_J

            if HAS_D:
                Yb_J = tl.load(
                    ybar_ptr + b * stride_ybb + offs_tj[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                    mask=mask_j[:, None], other=0.0,
                ).to(tl.float32)
                xbar_J += D_val * Yb_J
                dD_acc += tl.sum(Yb_J * X_J.to(tl.float32))

            tl.store(
                dx_ptr + b * stride_dxb + offs_tj[:, None] * stride_dxt + h * stride_dxh + offs_p[None, :] * stride_dxp,
                xbar_J.to(dx_ptr.dtype.element_ty), mask=mask_j[:, None],
            )
            gxx += tl.sum(tl.where(offs_c[:, None] == offs_j[None, :], gxx_J[None, :], 0.0), axis=1)

            wL_J = tl.where(ml_J, le_J * wL_sum, 0.0)
            ab += tl.sum(tl.where(mask_rect, wL_J[None, :], 0.0), axis=1)

        ab_h_fin = tl.where(is_reset_all | (~valid_t), 0.0, ab)
        A_val = tl.load(A_ptr + h).to(tl.float32)
        Delta_h = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_c * stride_wc)
        gDelta = gxx + A_val * ab_h_fin
        dt_vals = tl.load(
            dt_ptr + b * stride_dtb + offs_t * stride_dtt + h * stride_dth, mask=valid_t, other=0.0,
        ).to(tl.float32)
        u = (dt_vals + tl.load(dt_bias_ptr + h).to(tl.float32)) if HAS_DT_BIAS else dt_vals
        sp, sig = _softplus_and_sig(u) if DT_SOFTPLUS else (u, tl.full((C,), 1.0, dtype=tl.float32))
        gdt = tl.where((sp >= dt_min) & (sp <= dt_max) & valid_t, gDelta * sig, 0.0)
        tl.store(
            ddt_ptr + b * stride_ddtb + offs_t * stride_ddtt + h * stride_ddth,
            gdt.to(ddt_ptr.dtype.element_ty), mask=valid_t,
        )
        tl.store(
            dA_part_ptr + b * stride_pb + q * stride_pq + h * stride_ph,
            tl.sum(tl.where(valid_t & (~is_reset_all), ab_h_fin * Delta_h, 0.0), axis=0),
        )
        if HAS_DT_BIAS:
            tl.store(ddt_bias_part_ptr + b * stride_pb + q * stride_pq + h * stride_ph, tl.sum(gdt, axis=0))
        if HAS_D:
            tl.store(dD_part_ptr + b * stride_pb + q * stride_pq + h * stride_ph, dD_acc)

    @triton.autotune(
        configs=[
            triton.Config({"BN_BWD": 64}, num_warps=8, num_stages=1),
            triton.Config({"BN_BWD": 64}, num_warps=4, num_stages=1),
            triton.Config({"BN_BWD": 32}, num_warps=8, num_stages=1),
            triton.Config({"BN_BWD": 32}, num_warps=4, num_stages=2),
        ],
        key=["C", "P", "N", "Hg", "SLICE_MODE", "YBAR_2SLICE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_bwd_configs},
    )
    @triton.jit(do_not_specialize=["S", "Q", "stride_sb"])
    def _k6c_chunk_bwd_db(
        x_ptr, C_ptr, seq_idx_ptr, ybar_ptr, lin_ptr, ws_ptr, dB_ptr,
        S, Q, Hg: tl.constexpr,
        stride_xb, stride_xt, stride_xh, stride_xp,
        stride_cb, stride_ct, stride_cg, stride_cn,
        stride_sb, stride_st,
        stride_ybb, stride_ybt, stride_ybh, stride_ybp,
        stride_lb, stride_lq, stride_lh, stride_lp, stride_ln,
        stride_w0, stride_wb, stride_wq, stride_wh, stride_wc,
        stride_dbb, stride_dbt, stride_dbg, stride_dbn,
        HAS_SEQ_IDX: tl.constexpr,
        SLICE_MODE: tl.constexpr,
        YBAR_2SLICE: tl.constexpr,
        XBC_2SLICE: tl.constexpr,
        C: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        NH: tl.constexpr,
        TWO_HALVES: tl.constexpr,
        BN_BWD: tl.constexpr,
    ):
        """Per-(chunk-slice, group) backward kernel for ``dB`` summed across each group's heads."""
        n_slices: tl.constexpr = C // BN_BWD
        pid_0 = tl.program_id(0)
        g = tl.program_id(1).to(tl.int64)
        j_idx = pid_0 % n_slices
        pid_bq = (pid_0 // n_slices).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq % Q
        s = q * C
        j0 = j_idx * BN_BWD
        if s + j0 >= S:
            return

        offs_c = tl.arange(0, C)
        offs_t = s + offs_c
        valid_t = offs_t < S
        offs_j = j0 + tl.arange(0, BN_BWD)
        offs_tj = s + offs_j
        mask_j = offs_tj < S
        rows = offs_c[:, None]
        cols = offs_j[None, :]
        offs_p = tl.arange(0, P)
        offs_n0 = tl.arange(0, NH)
        offs_n1 = NH + tl.arange(0, NH)

        if HAS_SEQ_IDX:
            seg_last = tl.load(seq_idx_ptr + b * stride_sb + (S - 1) * stride_st).to(tl.int32)
            seg = tl.load(seq_idx_ptr + b * stride_sb + offs_t * stride_st, mask=valid_t, other=seg_last).to(tl.int32)
            seg_end = tl.sum(tl.where(offs_c == C - 1, seg, 0), axis=0)
            seg_J = tl.load(seq_idx_ptr + b * stride_sb + offs_tj * stride_st, mask=mask_j, other=seg_last).to(tl.int32)
            tri_J = (rows >= cols) & (seg[:, None] == seg_J[None, :])
            ml_J = seg_J == seg_end
        else:
            tri_J = rows >= cols
            ml_J = offs_j >= 0

        B_bar_J0 = tl.zeros((BN_BWD, NH), dtype=tl.float32)
        B_bar_J1 = tl.zeros((BN_BWD, NH), dtype=tl.float32)

        for h_loc in range(0, Hg):
            h = g * Hg + h_loc
            ws_base = b * stride_wb + q * stride_wq + h * stride_wh
            hi = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_c * stride_wc)
            lo = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_c * stride_wc)
            hi_end = tl.sum(tl.where(offs_c == C - 1, hi, 0.0), axis=0)
            lo_end = tl.sum(tl.where(offs_c == C - 1, lo, 0.0), axis=0)

            Delta_J = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_j * stride_wc)
            hi_J = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_j * stride_wc)
            lo_J = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_j * stride_wc)

            D_J = (hi[:, None] - hi_J[None, :]) + (lo[:, None] - lo_J[None, :])
            L_J = tl.where(tri_J, tl.exp(tl.where(tri_J, D_J, 0.0)), 0.0)
            le_J = tl.where(ml_J, tl.exp(tl.where(ml_J, (hi_end - hi_J) + (lo_end - lo_J), 0.0)), 0.0)

            Yb_h = tl.load(
                ybar_ptr + b * stride_ybb + offs_t[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                mask=valid_t[:, None], other=0.0,
            )
            X_J = tl.load(
                x_ptr + b * stride_xb + offs_tj[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                mask=mask_j[:, None], other=0.0,
            )
            Z_J = _mm(Yb_h, tl.trans(X_J), YBAR_2SLICE, XBC_2SLICE, SLICE_MODE) * Delta_J[None, :]
            N_J = tl.where(tri_J, L_J * Z_J, 0.0)

            Lin_0 = tl.load(
                lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n0[None, :] * stride_ln
            ).to(tl.float32)
            XL_0 = Delta_J[:, None] * _mm(X_J, Lin_0, XBC_2SLICE, True, SLICE_MODE)
            B_bar_J0 += tl.where(ml_J[:, None], le_J[:, None] * XL_0, 0.0)
            C_0_d = tl.load(
                C_ptr + b * stride_cb + offs_t[:, None] * stride_ct + g * stride_cg + offs_n0[None, :] * stride_cn,
                mask=valid_t[:, None], other=0.0,
            )
            B_bar_J0 = _mm_acc(tl.trans(N_J), C_0_d, B_bar_J0, True, XBC_2SLICE, SLICE_MODE)
            if TWO_HALVES:
                Lin_1 = tl.load(
                    lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n1[None, :] * stride_ln
                ).to(tl.float32)
                XL_1 = Delta_J[:, None] * _mm(X_J, Lin_1, XBC_2SLICE, True, SLICE_MODE)
                B_bar_J1 += tl.where(ml_J[:, None], le_J[:, None] * XL_1, 0.0)
                C_1_d = tl.load(
                    C_ptr + b * stride_cb + offs_t[:, None] * stride_ct + g * stride_cg + offs_n1[None, :] * stride_cn,
                    mask=valid_t[:, None], other=0.0,
                )
                B_bar_J1 = _mm_acc(tl.trans(N_J), C_1_d, B_bar_J1, True, XBC_2SLICE, SLICE_MODE)

        tl.store(
            dB_ptr + b * stride_dbb + offs_tj[:, None] * stride_dbt + g * stride_dbg + offs_n0[None, :] * stride_dbn,
            B_bar_J0.to(dB_ptr.dtype.element_ty), mask=mask_j[:, None],
        )
        if TWO_HALVES:
            tl.store(
                dB_ptr + b * stride_dbb + offs_tj[:, None] * stride_dbt + g * stride_dbg + offs_n1[None, :] * stride_dbn,
                B_bar_J1.to(dB_ptr.dtype.element_ty), mask=mask_j[:, None],
            )

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=8, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["C", "P", "N", "Hg", "SLICE_MODE", "HAS_SEQ_IDX", "YBAR_2SLICE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_bwd_configs},
    )
    @triton.jit(do_not_specialize=["S", "Q", "stride_sb"])
    def _k6b_chunk_bwd_dc(
        x_ptr, B_ptr, seq_idx_ptr, ybar_ptr, hb_ptr, ws_ptr, dC_ptr,
        S, Q, Hg: tl.constexpr,
        stride_xb, stride_xt, stride_xh, stride_xp,
        stride_bb, stride_bt, stride_bg, stride_bn,
        stride_sb, stride_st,
        stride_ybb, stride_ybt, stride_ybh, stride_ybp,
        stride_hb, stride_hq, stride_hh, stride_hp, stride_hn,
        stride_w0, stride_wb, stride_wq, stride_wh, stride_wc,
        stride_dcb, stride_dct, stride_dcg, stride_dcn,
        HAS_SEQ_IDX: tl.constexpr,
        H0_IS_NONE: tl.constexpr,
        SLICE_MODE: tl.constexpr,
        YBAR_2SLICE: tl.constexpr,
        XBC_2SLICE: tl.constexpr,
        SEG_GUARD: tl.constexpr,
        C: tl.constexpr,
        HALF_C: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        NH: tl.constexpr,
        TWO_HALVES: tl.constexpr,
    ):
        pid_0 = tl.program_id(0)
        g = tl.program_id(1).to(tl.int64)
        i_half = pid_0 % 2
        pid_bq = (pid_0 // 2).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq % Q
        s = q * C
        i0 = i_half * HALF_C
        if s + i0 >= S:
            return

        offs_i = i0 + tl.arange(0, HALF_C)
        offs_ti = s + offs_i
        valid_i = offs_ti < S
        offs_p = tl.arange(0, P)
        offs_n0 = tl.arange(0, NH)
        offs_n1 = NH + tl.arange(0, NH)

        if HAS_SEQ_IDX:
            seg_last = tl.load(seq_idx_ptr + b * stride_sb + (S - 1) * stride_st).to(tl.int32)
            seg_i = tl.load(seq_idx_ptr + b * stride_sb + offs_ti * stride_st, mask=valid_i, other=seg_last).to(tl.int32)
            seg_min_i = tl.load(seq_idx_ptr + b * stride_sb + (s + i0) * stride_st).to(tl.int32)
            if s > 0:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb + (s - 1) * stride_st).to(tl.int32)
            else:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb).to(tl.int32)
            md_i = seg_i == seg_prev
            has_q_carry = (q > 0) if H0_IS_NONE else True
            has_carry = has_q_carry & ((seg_min_i == seg_prev) if SEG_GUARD else True)
            if (i_half == 1) and SEG_GUARD:
                seg_max_0 = tl.load(seq_idx_ptr + b * stride_sb + tl.minimum(s + HALF_C - 1, S - 1) * stride_st).to(tl.int32)
                live_j0 = seg_max_0 >= seg_min_i
            else:
                live_j0 = True
        else:
            seg_last = 0
            seg_i = tl.zeros((HALF_C,), dtype=tl.int32)
            md_i = offs_i >= 0
            has_carry = (q > 0) if H0_IS_NONE else True
            live_j0 = True

        C_bar_0 = tl.zeros((HALF_C, NH), dtype=tl.float32)
        C_bar_1 = tl.zeros((HALF_C, NH), dtype=tl.float32)

        for h_loc in range(0, Hg):
            h = g * Hg + h_loc
            ws_base = b * stride_wb + q * stride_wq + h * stride_wh
            hi_i = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_i * stride_wc)
            lo_i = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_i * stride_wc)

            Yb_i = tl.load(
                ybar_ptr + b * stride_ybb + offs_ti[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                mask=valid_i[:, None], other=0.0,
            )

            if has_carry:
                d_i = tl.where(md_i, tl.exp(tl.where(md_i, hi_i + lo_i, 0.0)), 0.0)
                Hb_0 = tl.load(
                    hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n0[None, :] * stride_hn
                ).to(tl.float32)
                C_bar_0 += tl.where(md_i[:, None], d_i[:, None] * _mm(Yb_i, Hb_0, YBAR_2SLICE, True, SLICE_MODE), 0.0)
                if TWO_HALVES:
                    Hb_1 = tl.load(
                        hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n1[None, :] * stride_hn
                    ).to(tl.float32)
                    C_bar_1 += tl.where(md_i[:, None], d_i[:, None] * _mm(Yb_i, Hb_1, YBAR_2SLICE, True, SLICE_MODE), 0.0)

            for j_blk in range(0, i_half + 1):
                if (j_blk == 1) or live_j0:
                    offs_j = j_blk * HALF_C + tl.arange(0, HALF_C)
                    offs_tj = s + offs_j
                    mask_j = offs_tj < S

                    Delta_j = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_j * stride_wc)
                    hi_j = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_j * stride_wc)
                    lo_j = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_j * stride_wc)

                    if HAS_SEQ_IDX:
                        seg_j = tl.load(seq_idx_ptr + b * stride_sb + offs_tj * stride_st, mask=mask_j, other=seg_last).to(tl.int32)
                        tri = (offs_i[:, None] >= offs_j[None, :]) & (seg_i[:, None] == seg_j[None, :])
                    else:
                        tri = offs_i[:, None] >= offs_j[None, :]

                    L_ij = tl.where(tri, tl.exp(tl.where(tri, (hi_i[:, None] - hi_j[None, :]) + (lo_i[:, None] - lo_j[None, :]), 0.0)), 0.0)
                    X_j = tl.load(
                        x_ptr + b * stride_xb + offs_tj[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                        mask=mask_j[:, None], other=0.0,
                    )
                    Z_ij = _mm(Yb_i, tl.trans(X_j), YBAR_2SLICE, XBC_2SLICE, SLICE_MODE) * Delta_j[None, :]
                    N_ij = tl.where(tri, L_ij * Z_ij, 0.0)

                    B_j0 = tl.load(
                        B_ptr + b * stride_bb + offs_tj[:, None] * stride_bt + g * stride_bg + offs_n0[None, :] * stride_bn,
                        mask=mask_j[:, None], other=0.0,
                    )
                    C_bar_0 = _mm_acc(N_ij, B_j0, C_bar_0, True, XBC_2SLICE, SLICE_MODE)

                    if TWO_HALVES:
                        B_j1 = tl.load(
                            B_ptr + b * stride_bb + offs_tj[:, None] * stride_bt + g * stride_bg + offs_n1[None, :] * stride_bn,
                            mask=mask_j[:, None], other=0.0,
                        )
                        C_bar_1 = _mm_acc(N_ij, B_j1, C_bar_1, True, XBC_2SLICE, SLICE_MODE)

        tl.store(
            dC_ptr + b * stride_dcb + offs_ti[:, None] * stride_dct + g * stride_dcg + offs_n0[None, :] * stride_dcn,
            C_bar_0.to(dC_ptr.dtype.element_ty), mask=valid_i[:, None],
        )
        if TWO_HALVES:
            tl.store(
                dC_ptr + b * stride_dcb + offs_ti[:, None] * stride_dct + g * stride_dcg + offs_n1[None, :] * stride_dcn,
                C_bar_1.to(dC_ptr.dtype.element_ty), mask=valid_i[:, None],
            )


def _contiguous_1d(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _xbc_needs_2slice(x: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> bool:
    return x.dtype == torch.float32 or B.dtype == torch.float32 or C.dtype == torch.float32


def _run_ssd_forward(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None,
    slice_mode_int: int,
    segment_guard: bool,
    return_final_states: bool,
):
    batch, seq_len, heads, head_dim = x.shape
    groups, state_size = B.shape[2], B.shape[3]
    hg = heads // groups
    chunks = math.ceil(seq_len / chunk_size)
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    xbc_2slice = _xbc_needs_2slice(x, B, C)

    hb = torch.empty((batch, chunks, heads, head_dim, state_size), device=x.device, dtype=torch.float32)
    ws = torch.empty((3, batch, chunks, heads, chunk_size), device=x.device, dtype=torch.float32)
    deltas = torch.empty((batch, chunks, heads), device=x.device, dtype=torch.float32)

    h0_is_none = initial_states is None
    hfin = (
        torch.empty((batch, heads, head_dim, state_size), device=x.device, dtype=torch.float32)
        if return_final_states
        else deltas.new_empty((1, 1, 1, 1))
    )

    dummy_1d = deltas
    dummy_2d = seq_idx if seq_idx is not None else deltas
    dummy_h0 = initial_states if initial_states is not None else deltas.new_empty((1, 1, 1, 1))
    seq_sb = dummy_2d.stride(0) if seq_idx is not None else 0
    seq_st = dummy_2d.stride(1) if seq_idx is not None else 0

    _k1_chunk_state[(batch * chunks, heads)](
        x, dt, dt_bias if dt_bias is not None else dummy_1d, A, B, dummy_2d,
        hb, ws, deltas,
        seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        dt.stride(0), dt.stride(1), dt.stride(2),
        B.stride(0), B.stride(1), B.stride(2), B.stride(3),
        seq_sb, seq_st,
        hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        deltas.stride(0), deltas.stride(1), deltas.stride(2),
        dt_min, dt_max,
        HAS_DT_BIAS=dt_bias is not None,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=seq_idx is not None,
        H0_IS_NONE=h0_is_none,
        SLICE_MODE=slice_mode_int,
        XBC_2SLICE=xbc_2slice,
        SEG_GUARD=segment_guard,
        C=chunk_size,
        P=head_dim,
        N=state_size,
    )

    pn = head_dim * state_size
    grid_pn = triton.cdiv(pn, _BLOCK_PN)
    if initial_states is not None:
        h0_buf = (
            initial_states
            if initial_states.stride(-1) == 1 and initial_states.stride(-2) == state_size
            else initial_states.contiguous()
        )
    else:
        h0_buf = dummy_h0

    _k2_state_passing[(batch * heads, grid_pn)](
        hb, deltas, h0_buf, hfin,
        chunks, heads, pn,
        hb.stride(0), hb.stride(1), hb.stride(2), 1,
        deltas.stride(0), deltas.stride(1), deltas.stride(2),
        h0_buf.stride(0) if initial_states is not None else 0,
        h0_buf.stride(1) if initial_states is not None else 0,
        1,
        hfin.stride(0), hfin.stride(1), 1,
        HAS_H0=initial_states is not None,
        WRITE_HFIN=return_final_states,
        BLOCK_PN=_BLOCK_PN,
        num_warps=4,
    )

    y = torch.empty((batch, seq_len, heads, head_dim), device=x.device, dtype=torch.float32)
    _k3_chunk_scan[(batch * chunks * 2, groups)](
        x, B, C, D if D is not None else dummy_1d, dummy_2d, hb, ws, y,
        seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        B.stride(0), B.stride(1), B.stride(2), B.stride(3),
        C.stride(0), C.stride(1), C.stride(2), C.stride(3),
        seq_sb, seq_st,
        hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        y.stride(0), y.stride(1), y.stride(2), y.stride(3),
        HAS_D=D is not None,
        HAS_SEQ_IDX=seq_idx is not None,
        H0_IS_NONE=h0_is_none,
        SLICE_MODE=slice_mode_int,
        XBC_2SLICE=xbc_2slice,
        SEG_GUARD=segment_guard,
        C=chunk_size,
        HALF_C=chunk_size // 2,
        P=head_dim,
        N=state_size,
    )

    return y, (hfin if return_final_states else None), hb


def _run_ssd_backward(
    ybar: torch.Tensor,
    hfin_bar: torch.Tensor | None,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    hb: torch.Tensor | None,
    chunk_size: int,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    slice_mode_int: int,
    segment_guard: bool,
    needs_dh0: bool,
):
    batch, seq_len, heads, head_dim = x.shape
    groups, state_size = B.shape[2], B.shape[3]
    hg = heads // groups
    chunks = math.ceil(seq_len / chunk_size)
    dt_min, dt_max = float(dt_limit[0]), float(dt_limit[1])
    h0_is_none = initial_states is None
    xbc_2slice = _xbc_needs_2slice(x, B, C)
    ybar_2slice = ybar.dtype == torch.float32

    if hb is None:
        _, _, hb = _run_ssd_forward(
            x, dt, A, B, C, chunk_size, None, dt_bias, initial_states,
            dt_softplus, dt_limit, seq_idx, slice_mode_int, segment_guard,
            return_final_states=False,
        )

    lin = torch.empty((batch, chunks, heads, head_dim, state_size), device=x.device, dtype=torch.float32)
    ws = torch.empty((3, batch, chunks, heads, chunk_size), device=x.device, dtype=torch.float32)
    deltas = torch.empty((batch, chunks, heads), device=x.device, dtype=torch.float32)

    dummy_1d = deltas
    dummy_2d = seq_idx if seq_idx is not None else deltas
    dummy_4d = deltas.new_empty((1, 1, 1, 1))
    seq_sb = dummy_2d.stride(0) if seq_idx is not None else 0
    seq_st = dummy_2d.stride(1) if seq_idx is not None else 0

    _k4_bwd_local[(batch * chunks, heads)](
        ybar, dt, dt_bias if dt_bias is not None else dummy_1d, A, C, dummy_2d,
        lin, ws, deltas,
        seq_len, chunks, hg,
        ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
        dt.stride(0), dt.stride(1), dt.stride(2),
        C.stride(0), C.stride(1), C.stride(2), C.stride(3),
        seq_sb, seq_st,
        lin.stride(0), lin.stride(1), lin.stride(2), lin.stride(3), lin.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        deltas.stride(0), deltas.stride(1), deltas.stride(2),
        dt_min, dt_max,
        HAS_DT_BIAS=dt_bias is not None,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=seq_idx is not None,
        H0_IS_NONE=h0_is_none,
        SLICE_MODE=slice_mode_int,
        XBC_2SLICE=xbc_2slice,
        SEG_GUARD=segment_guard,
        C=chunk_size,
        P=head_dim,
        N=state_size,
    )

    pn = head_dim * state_size
    grid_pn = triton.cdiv(pn, _BLOCK_PN)
    if hfin_bar is not None:
        hfin_bar_c = (
            hfin_bar
            if hfin_bar.stride(-1) == 1 and hfin_bar.stride(-2) == state_size
            else hfin_bar.contiguous()
        )
    else:
        hfin_bar_c = dummy_4d
    dh0 = torch.empty((batch, heads, head_dim, state_size), device=x.device, dtype=torch.float32) if needs_dh0 else dummy_4d

    _k5_costate_passing[(batch * heads, grid_pn)](
        lin, deltas, hfin_bar_c, dh0,
        chunks, heads, pn,
        lin.stride(0), lin.stride(1), lin.stride(2), 1,
        deltas.stride(0), deltas.stride(1), deltas.stride(2),
        hfin_bar_c.stride(0) if hfin_bar is not None else 0,
        hfin_bar_c.stride(1) if hfin_bar is not None else 0,
        1,
        dh0.stride(0), dh0.stride(1), 1,
        HAS_HFIN_BAR=hfin_bar is not None,
        WRITE_DH0=needs_dh0,
        BLOCK_PN=_BLOCK_PN,
        num_warps=4,
    )

    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    ddt = torch.empty(dt.shape, device=dt.device, dtype=dt.dtype)
    dB = torch.empty(B.shape, device=B.device, dtype=B.dtype)
    dC = torch.empty(C.shape, device=C.device, dtype=C.dtype)
    dA_part = torch.empty((batch, chunks, heads), device=x.device, dtype=torch.float32)
    dD_part = torch.empty((batch, chunks, heads), device=x.device, dtype=torch.float32) if D is not None else dummy_1d
    ddt_bias_part = (
        torch.empty((batch, chunks, heads), device=x.device, dtype=torch.float32) if dt_bias is not None else dummy_1d
    )

    two_halves = state_size >= 128
    nh = state_size // 2 if two_halves else state_size

    _k6a_chunk_bwd_dx_da[(batch * chunks, heads)](
        x, dt, dt_bias if dt_bias is not None else dummy_1d, A, B, C,
        D if D is not None else dummy_1d, dummy_2d, ybar, hb, lin, ws, deltas,
        dx, ddt, dA_part, dD_part, ddt_bias_part,
        seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        dt.stride(0), dt.stride(1), dt.stride(2),
        B.stride(0), B.stride(1), B.stride(2), B.stride(3),
        C.stride(0), C.stride(1), C.stride(2), C.stride(3),
        seq_sb, seq_st,
        ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
        hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
        lin.stride(0), lin.stride(1), lin.stride(2), lin.stride(3), lin.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        deltas.stride(0), deltas.stride(1), deltas.stride(2),
        dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
        ddt.stride(0), ddt.stride(1), ddt.stride(2),
        dA_part.stride(0), dA_part.stride(1), dA_part.stride(2),
        dt_min, dt_max,
        HAS_D=D is not None,
        HAS_DT_BIAS=dt_bias is not None,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=seq_idx is not None,
        H0_IS_NONE=h0_is_none,
        SLICE_MODE=slice_mode_int,
        YBAR_2SLICE=ybar_2slice,
        XBC_2SLICE=xbc_2slice,
        C=chunk_size,
        P=head_dim,
        N=state_size,
        NH=nh,
        TWO_HALVES=two_halves,
    )

    _k6c_chunk_bwd_db[lambda meta: (batch * chunks * (chunk_size // meta["BN_BWD"]), groups)](
        x, C, dummy_2d, ybar, lin, ws, dB,
        seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        C.stride(0), C.stride(1), C.stride(2), C.stride(3),
        seq_sb, seq_st,
        ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
        lin.stride(0), lin.stride(1), lin.stride(2), lin.stride(3), lin.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        dB.stride(0), dB.stride(1), dB.stride(2), dB.stride(3),
        HAS_SEQ_IDX=seq_idx is not None,
        SLICE_MODE=slice_mode_int,
        YBAR_2SLICE=ybar_2slice,
        XBC_2SLICE=xbc_2slice,
        C=chunk_size,
        P=head_dim,
        N=state_size,
        NH=nh,
        TWO_HALVES=two_halves,
    )

    _k6b_chunk_bwd_dc[(batch * chunks * 2, groups)](
        x, B, dummy_2d, ybar, hb, ws, dC,
        seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        B.stride(0), B.stride(1), B.stride(2), B.stride(3),
        seq_sb, seq_st,
        ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
        hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        dC.stride(0), dC.stride(1), dC.stride(2), dC.stride(3),
        HAS_SEQ_IDX=seq_idx is not None,
        H0_IS_NONE=h0_is_none,
        SLICE_MODE=slice_mode_int,
        YBAR_2SLICE=ybar_2slice,
        XBC_2SLICE=xbc_2slice,
        SEG_GUARD=segment_guard,
        C=chunk_size,
        HALF_C=chunk_size // 2,
        P=head_dim,
        N=state_size,
        NH=nh,
        TWO_HALVES=two_halves,
    )

    dA = dA_part.sum(dim=(0, 1)).to(A.dtype)
    dD = dD_part.sum(dim=(0, 1)).to(D.dtype) if D is not None else None
    ddt_bias = ddt_bias_part.sum(dim=(0, 1)).to(dt_bias.dtype) if dt_bias is not None else None
    dh0_out = dh0.to(initial_states.dtype) if (needs_dh0 and initial_states is not None) else None
    return dx, ddt, dA, dB, dC, dD, ddt_bias, dh0_out


class _TritonSegSSDFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        slice_mode_int: int,
        segment_guard: bool,
        retain_states: bool,
        return_final_states: bool,
    ):
        A_c = _contiguous_1d(A)
        D_c = _contiguous_1d(D)
        dt_bias_c = _contiguous_1d(dt_bias)
        y, final_state, hb = _run_ssd_forward(
            hidden_states, dt, A_c, B, C, chunk_size, D_c, dt_bias_c, initial_states,
            dt_softplus, dt_limit, seq_idx, slice_mode_int, segment_guard, return_final_states,
        )
        ctx.save_for_backward(
            hidden_states, dt, A_c, B, C, D_c, dt_bias_c, initial_states, seq_idx,
            hb if retain_states else None,
        )
        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_limit = dt_limit
        ctx.slice_mode_int = slice_mode_int
        ctx.segment_guard = segment_guard
        ctx.return_final_states = return_final_states
        return (y, final_state) if return_final_states else y

    @staticmethod
    def backward(ctx, *grad_outputs):
        hidden_states, dt, A_c, B, C, D_c, dt_bias_c, initial_states, seq_idx, hb = ctx.saved_tensors
        ybar = grad_outputs[0]
        if ybar is None:
            ybar = torch.zeros(hidden_states.shape, device=hidden_states.device, dtype=torch.float32)
        hfin_bar = grad_outputs[1] if ctx.return_final_states else None
        dx, ddt, dA, dB, dC, dD, ddt_bias, dh0 = _run_ssd_backward(
            ybar, hfin_bar, hidden_states, dt, A_c, B, C, D_c, dt_bias_c, initial_states, seq_idx, hb,
            ctx.chunk_size, ctx.dt_softplus, ctx.dt_limit, ctx.slice_mode_int, ctx.segment_guard,
            needs_dh0=(initial_states is not None and ctx.needs_input_grad[7]),
        )
        return dx, ddt, dA, dB, dC, dD, ddt_bias, dh0, None, None, None, None, None, None, None, None


def triton_mamba2_ssd(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 128,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    slice_mode: str = "2slice",
    segment_guard: bool = True,
    retain_states: bool = True,
):
    """Segment-skipping Triton Mamba-2 SSD scan with two-slice Ozaki fp32 GEMMs."""
    if triton is None:
        raise RuntimeError("triton_mamba2_ssd requires Triton, which is not installed.")
    if slice_mode not in ("1slice", "2slice"):
        raise ValueError(f"slice_mode must be '1slice' or '2slice', got {slice_mode!r}")
    if seq_idx is None and position_ids is not None:
        seq_idx = position_ids_to_seq_idx(position_ids)
    if seq_idx is not None:
        seq_idx = _normalize_seq_idx(seq_idx)
    slice_mode_int = 1 if slice_mode == "1slice" else 2
    return _TritonSegSSDFn.apply(
        hidden_states, dt, A, B, C, D, dt_bias, initial_states, seq_idx,
        chunk_size, dt_softplus, dt_limit, slice_mode_int, segment_guard,
        retain_states, return_final_states,
    )


def warm_mamba2_ssd_kernels(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    groups: int,
    head_dim: int,
    state_size: int,
    chunk_size: int,
    *,
    has_d: bool = True,
    has_dt_bias: bool = True,
    d_dtype: torch.dtype | None = None,
    dt_bias_dtype: torch.dtype | None = None,
) -> None:
    """Compile forward and backward SSD kernels (dense and segmented) for one Mamba-2 geometry. Rank-local."""
    if triton is None or device.type != "cuda" or not mamba2_ssd_enabled():
        return
    # Two chunks exercise inter-chunk state/costate passing and keep autotuning off a single-chunk degenerate grid;
    # runtime ``S`` / ``Q`` are unspecialized (``do_not_specialize``), so one compiled binary serves every length.
    seq_len = 2 * chunk_size
    options = {"device": device, "dtype": dtype, "requires_grad": True}
    x = torch.zeros(1, seq_len, heads, head_dim, **options)
    dt = torch.zeros(1, seq_len, heads, **options)
    A = -torch.ones(heads, device=device, dtype=torch.float32, requires_grad=True)
    B = torch.zeros(1, seq_len, groups, state_size, **options)
    C = torch.zeros(1, seq_len, groups, state_size, **options)
    D = torch.ones(heads, device=device, dtype=(d_dtype or dtype), requires_grad=True) if has_d else None
    dt_bias = (
        torch.zeros(heads, device=device, dtype=(dt_bias_dtype or dtype), requires_grad=True) if has_dt_bias else None
    )
    if not mamba2_ssd_supported(x, dt, A, B, C, chunk_size, D, dt_bias):
        return
    grads_for = tuple(t for t in (x, dt, A, B, C, D, dt_bias) if t is not None)
    seg_split = torch.cat(
        [
            torch.zeros(1, chunk_size // 2, device=device, dtype=torch.int32),
            torch.ones(1, seq_len - chunk_size // 2, device=device, dtype=torch.int32),
        ],
        dim=1,
    )
    for seq_idx in (None, seg_split):
        out = triton_mamba2_ssd(
            x, dt, A, B, C, chunk_size=chunk_size, D=D, dt_bias=dt_bias, seq_idx=seq_idx
        )
        torch.autograd.grad(out, grads_for, torch.ones_like(out))
    torch.cuda.synchronize(device)
