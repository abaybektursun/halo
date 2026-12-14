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
except ImportError:  # Triton unavailable on CPU-only hosts without CUDA.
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

    def _prune_k1_k4_configs(configs, named_args, **kwargs):
        p_val = kwargs.get("P", named_args.get("P", 64))
        n_val = kwargs.get("N", named_args.get("N", 128))
        narrowed = list(configs)
        if p_val >= 64 and n_val >= 128:
            narrowed = [cfg for cfg in narrowed if cfg.num_warps == 8] or narrowed
        else:
            narrowed = [cfg for cfg in narrowed if cfg.num_warps <= 4] or narrowed
        if is_consumer_blackwell_gpu():
            narrowed = [cfg for cfg in narrowed if cfg.num_stages == 1] or narrowed
        return narrowed

    def _prune_fwd_configs(configs, named_args, **kwargs):
        p_val = kwargs.get("P", named_args.get("P", 64))
        c_val = kwargs.get("C", named_args.get("C", 128))
        xbc_2s = kwargs.get("XBC_2SLICE", named_args.get("XBC_2SLICE", False))
        narrowed = list(configs)
        if p_val >= 64 and c_val >= 128:
            narrowed = [cfg for cfg in narrowed if cfg.num_warps == 8] or narrowed
        else:
            narrowed = [cfg for cfg in narrowed if cfg.num_warps <= 4] or narrowed
        if xbc_2s or is_consumer_blackwell_gpu():
            narrowed = [cfg for cfg in narrowed if cfg.num_stages == 1] or narrowed
        return narrowed

    @triton.autotune(
        configs=[
            triton.Config({"BK": 64}, num_warps=8, num_stages=2),
            triton.Config({"BK": 64}, num_warps=8, num_stages=1),
            triton.Config({"BK": 64}, num_warps=4, num_stages=1),
            triton.Config({"BK": 32}, num_warps=4, num_stages=1),
        ],
        key=["C", "P", "N", "SLICE_MODE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_k1_k4_configs},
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
            triton.Config({}, num_warps=8, num_stages=2),
            triton.Config({}, num_warps=8, num_stages=1),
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
        BN_N: tl.constexpr = 32 if N >= 32 else N
        BJ: tl.constexpr = 32 if HALF_C >= 32 else HALF_C

        pid_0 = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        g = h // Hg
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
        ws_base = b * stride_wb + q * stride_wq + h * stride_wh
        hi_i = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_i * stride_wc)
        lo_i = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_i * stride_wc)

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

        Y_acc = tl.zeros((HALF_C, P), dtype=tl.float32)
        if has_carry:
            d = tl.where(md_i, tl.exp(tl.where(md_i, hi_i + lo_i, 0.0)), 0.0)
            CH = tl.zeros((HALF_C, P), dtype=tl.float32)
            for n0 in range(0, N, BN_N):
                offs_n = n0 + tl.arange(0, BN_N)
                C_hn = tl.load(
                    C_ptr + b * stride_cb + offs_ti[:, None] * stride_ct + g * stride_cg + offs_n[None, :] * stride_cn,
                    mask=valid_i[:, None], other=0.0,
                )
                Hb_n = tl.load(
                    hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n[None, :] * stride_hn
                ).to(tl.float32)
                CH = _mm_acc(C_hn, tl.trans(Hb_n), CH, XBC_2SLICE, True, SLICE_MODE)
            Y_acc = tl.where(md_i[:, None], d[:, None] * CH, 0.0)

        rows = offs_i[:, None]
        j_end = i0 + HALF_C
        for j0 in range(0, j_end, BJ):
            live_j = (s + j0) < S
            if HAS_SEQ_IDX and SEG_GUARD and live_j and (j0 < i0):
                seg_max_j = tl.load(
                    seq_idx_ptr + b * stride_sb + tl.minimum(s + j0 + BJ - 1, S - 1) * stride_st
                ).to(tl.int32)
                live_j = seg_max_j >= seg_min_i
            if live_j:
                offs_j = j0 + tl.arange(0, BJ)
                offs_tj = s + offs_j
                m_j = offs_tj < S
                G_j = tl.zeros((HALF_C, BJ), dtype=tl.float32)
                for n0 in range(0, N, BN_N):
                    offs_n = n0 + tl.arange(0, BN_N)
                    C_jn = tl.load(
                        C_ptr + b * stride_cb + offs_ti[:, None] * stride_ct + g * stride_cg + offs_n[None, :] * stride_cn,
                        mask=valid_i[:, None], other=0.0,
                    )
                    B_jn = tl.load(
                        B_ptr + b * stride_bb + offs_tj[:, None] * stride_bt + g * stride_bg + offs_n[None, :] * stride_bn,
                        mask=m_j[:, None], other=0.0,
                    )
                    G_j = _mm_acc(C_jn, tl.trans(B_jn), G_j, XBC_2SLICE, XBC_2SLICE, SLICE_MODE)
                Delta_j = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_j * stride_wc)
                hi_j = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_j * stride_wc)
                lo_j = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_j * stride_wc)
                if HAS_SEQ_IDX:
                    seg_j = tl.load(seq_idx_ptr + b * stride_sb + offs_tj * stride_st, mask=m_j, other=seg_last).to(tl.int32)
                    tri = (rows >= offs_j[None, :]) & (seg_i[:, None] == seg_j[None, :])
                else:
                    tri = rows >= offs_j[None, :]
                M_j = tl.where(
                    tri,
                    tl.exp(tl.where(tri, (hi_i[:, None] - hi_j[None, :]) + (lo_i[:, None] - lo_j[None, :]), 0.0))
                    * (G_j * Delta_j[None, :]),
                    0.0,
                )
                X_j = tl.load(
                    x_ptr + b * stride_xb + offs_tj[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                    mask=m_j[:, None], other=0.0,
                )
                Y_acc = _mm_acc(M_j, X_j, Y_acc, True, XBC_2SLICE, SLICE_MODE)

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
            triton.Config({"BK": 64}, num_warps=8, num_stages=2),
            triton.Config({"BK": 64}, num_warps=8, num_stages=1),
            triton.Config({"BK": 64}, num_warps=4, num_stages=1),
            triton.Config({"BK": 32}, num_warps=4, num_stages=1),
        ],
        key=["C", "P", "N", "SLICE_MODE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_k1_k4_configs},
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
        want_warps = 8 if (p_val >= 64 and n_val >= 128 and c_val >= 128) else 4
        narrowed = [cfg for cfg in narrowed if cfg.num_warps == want_warps] or narrowed
        if ybar_2s or xbc_2s or is_consumer_blackwell_gpu():
            narrowed = [cfg for cfg in narrowed if cfg.num_stages == 1] or narrowed
        if is_consumer_blackwell_gpu() or c_val < 64 or p_val < 64:
            narrowed = [cfg for cfg in narrowed if cfg.kwargs.get("BN_BWD", 32) <= 32] or narrowed
        else:
            narrowed = [cfg for cfg in narrowed if cfg.kwargs.get("BN_BWD", 32) >= 64] or narrowed
        return narrowed

    def _prune_k6c_configs(configs, named_args, **kwargs):
        p_val = kwargs.get("P", named_args.get("P", 64))
        n_val = kwargs.get("N", named_args.get("N", 128))
        c_val = kwargs.get("C", named_args.get("C", 128))
        narrowed = [cfg for cfg in configs if cfg.kwargs.get("BN_BWD", 32) <= c_val] or list(configs)
        want_warps = 8 if (p_val >= 64 and n_val >= 128 and c_val >= 128) else 4
        narrowed = [cfg for cfg in narrowed if cfg.num_warps == want_warps] or narrowed
        narrowed = [cfg for cfg in narrowed if cfg.num_stages == 1] or narrowed
        if c_val >= 64 and p_val >= 64:
            narrowed = [cfg for cfg in narrowed if cfg.kwargs.get("BN_BWD", 64) >= 64] or narrowed
        return narrowed

    @triton.autotune(
        configs=[
            triton.Config({"BN_BWD": 64}, num_warps=8, num_stages=1),
            triton.Config({"BN_BWD": 32}, num_warps=8, num_stages=1),
            triton.Config({"BN_BWD": 32}, num_warps=4, num_stages=1),
            triton.Config({"BN_BWD": 64}, num_warps=4, num_stages=1),
        ],
        key=["C", "P", "N", "SLICE_MODE", "YBAR_2SLICE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_bwd_configs},
    )
    @triton.jit(
        do_not_specialize=[
            "S", "Q", "stride_sb", "stride_gb", "stride_asj", "stride_asb", "stride_dj", "stride_db",
        ]
    )
    def _k6a_chunk_bwd_dx_da(
        x_ptr, B_ptr, C_ptr, D_ptr, seq_idx_ptr, ybar_ptr, lin_ptr, ws_ptr,
        dx_ptr, gxx_ptr, ab_slice_ptr, dD_slice_ptr,
        S, Q, Hg: tl.constexpr,
        stride_xb, stride_xt, stride_xh, stride_xp,
        stride_bb, stride_bt, stride_bg, stride_bn,
        stride_cb, stride_ct, stride_cg, stride_cn,
        stride_sb, stride_st,
        stride_ybb, stride_ybt, stride_ybh, stride_ybp,
        stride_lb, stride_lq, stride_lh, stride_lp, stride_ln,
        stride_w0, stride_wb, stride_wq, stride_wh, stride_wc,
        stride_dxb, stride_dxt, stride_dxh, stride_dxp,
        stride_gb, stride_gq, stride_gh, stride_gc,
        stride_asj, stride_asb, stride_asq, stride_ash, stride_asc,
        stride_dj, stride_db, stride_dq, stride_dh,
        HAS_D: tl.constexpr,
        HAS_SEQ_IDX: tl.constexpr,
        SLICE_MODE: tl.constexpr,
        YBAR_2SLICE: tl.constexpr,
        XBC_2SLICE: tl.constexpr,
        C: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        BN_BWD: tl.constexpr,
    ):
        """Per-(chunk-slice, head) backward kernel for ``dx``, ``gxx``, and reverse-tiled ``ab_slice``."""
        BN_N: tl.constexpr = 32 if N >= 32 else N
        BI: tl.constexpr = 32 if C >= 32 else C
        n_slices: tl.constexpr = C // BN_BWD

        pid_0 = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        j_idx = pid_0 % n_slices
        pid_bq = (pid_0 // n_slices).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq % Q
        g = h // Hg
        s = q * C
        j0 = j_idx * BN_BWD

        offs_j = j0 + tl.arange(0, BN_BWD)
        offs_tj = s + offs_j
        mask_j = offs_tj < S
        cols = offs_j[None, :]
        offs_p = tl.arange(0, P)

        ws_base = b * stride_wb + q * stride_wq + h * stride_wh
        hi_end = tl.load(ws_ptr + 1 * stride_w0 + ws_base + (C - 1) * stride_wc)
        lo_end = tl.load(ws_ptr + 2 * stride_w0 + ws_base + (C - 1) * stride_wc)
        Delta_J = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_j * stride_wc)
        hi_J = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_j * stride_wc)
        lo_J = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_j * stride_wc)

        if HAS_SEQ_IDX:
            seg_last = tl.load(seq_idx_ptr + b * stride_sb + (S - 1) * stride_st).to(tl.int32)
            seg_end = tl.load(seq_idx_ptr + b * stride_sb + tl.minimum(s + C - 1, S - 1) * stride_st).to(tl.int32)
            seg_J = tl.load(seq_idx_ptr + b * stride_sb + offs_tj * stride_st, mask=mask_j, other=seg_last).to(tl.int32)
            ml_J = (seg_J == seg_end) & mask_j
        else:
            seg_last = 0
            seg_J = tl.zeros((BN_BWD,), dtype=tl.int32)
            ml_J = mask_j

        le_J = tl.where(ml_J, tl.exp(tl.where(ml_J, (hi_end - hi_J) + (lo_end - lo_J), 0.0)), 0.0)
        X_J = tl.load(
            x_ptr + b * stride_xb + offs_tj[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
            mask=mask_j[:, None], other=0.0,
        )

        # Inter-chunk costate contribution via runtime BN_N loop (kills Lin before intra loop).
        BL_J = tl.zeros((BN_BWD, P), dtype=tl.float32)
        wL_sum = tl.zeros((BN_BWD,), dtype=tl.float32)
        for n0 in range(0, N, BN_N):
            offs_n = n0 + tl.arange(0, BN_N)
            B_Jn = tl.load(
                B_ptr + b * stride_bb + offs_tj[:, None] * stride_bt + g * stride_bg + offs_n[None, :] * stride_bn,
                mask=mask_j[:, None], other=0.0,
            )
            Lin_n = tl.load(
                lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n[None, :] * stride_ln
            ).to(tl.float32)
            BL_J = _mm_acc(B_Jn, tl.trans(Lin_n), BL_J, XBC_2SLICE, True, SLICE_MODE)
            XL_n = Delta_J[:, None] * _mm(X_J, Lin_n, XBC_2SLICE, True, SLICE_MODE)
            wL_sum += tl.sum(B_Jn.to(tl.float32) * XL_n, axis=1)

        gX_tilde_J = tl.where(ml_J[:, None], le_J[:, None] * BL_J, 0.0)
        carry_col = tl.where(ml_J, le_J * wL_sum, 0.0)

        # Reverse BI=32 i-tiling skips strict upper triangle (i0 + BI <= j0) with exact 1-D carry_col.
        as_base = j_idx.to(tl.int64) * stride_asj + b * stride_asb + q * stride_asq + h * stride_ash
        n_i_tiles: tl.constexpr = C // BI
        for i_step in range(0, n_i_tiles):
            i0 = C - BI - i_step * BI
            offs_i = i0 + tl.arange(0, BI)
            if i0 + BI > j0:
                offs_ti = s + offs_i
                valid_i = offs_ti < S
                rows_i = offs_i[:, None]
                G_ij = tl.zeros((BI, BN_BWD), dtype=tl.float32)
                for n0 in range(0, N, BN_N):
                    offs_n = n0 + tl.arange(0, BN_N)
                    B_Jn = tl.load(
                        B_ptr + b * stride_bb + offs_tj[:, None] * stride_bt + g * stride_bg + offs_n[None, :] * stride_bn,
                        mask=mask_j[:, None], other=0.0,
                    )
                    C_in = tl.load(
                        C_ptr + b * stride_cb + offs_ti[:, None] * stride_ct + g * stride_cg + offs_n[None, :] * stride_cn,
                        mask=valid_i[:, None], other=0.0,
                    )
                    G_ij = _mm_acc(C_in, tl.trans(B_Jn), G_ij, XBC_2SLICE, XBC_2SLICE, SLICE_MODE)
                if HAS_SEQ_IDX:
                    seg_i = tl.load(seq_idx_ptr + b * stride_sb + offs_ti * stride_st, mask=valid_i, other=seg_last).to(tl.int32)
                    tri_ij = (rows_i >= cols) & (seg_i[:, None] == seg_J[None, :])
                else:
                    tri_ij = rows_i >= cols
                hi_i = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_i * stride_wc)
                lo_i = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_i * stride_wc)
                M_ij = tl.where(
                    tri_ij,
                    tl.exp(tl.where(tri_ij, (hi_i[:, None] - hi_J[None, :]) + (lo_i[:, None] - lo_J[None, :]), 0.0)) * G_ij,
                    0.0,
                )
                Yb_i = tl.load(
                    ybar_ptr + b * stride_ybb + offs_ti[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                    mask=valid_i[:, None], other=0.0,
                )
                Z_ij = _mm(Yb_i, tl.trans(X_J), YBAR_2SLICE, XBC_2SLICE, SLICE_MODE) * Delta_J[None, :]
                W_ij = tl.where(tri_ij, M_ij * Z_ij, 0.0)
                V_ij = tl.cumsum(W_ij, axis=0, reverse=True) + carry_col[None, :]
                carry_col += tl.sum(W_ij, axis=0)
                ab_i = tl.sum(tl.where(rows_i > cols, V_ij, 0.0), axis=1)
                tl.store(ab_slice_ptr + as_base + offs_i * stride_asc, ab_i)
                gX_tilde_J = _mm_acc(tl.trans(M_ij), Yb_i, gX_tilde_J, True, YBAR_2SLICE, SLICE_MODE)
            else:
                tl.store(ab_slice_ptr + as_base + offs_i * stride_asc, tl.zeros((BI,), dtype=tl.float32))

        gxx_J = tl.sum(gX_tilde_J * X_J.to(tl.float32), axis=1)
        xbar_J = Delta_J[:, None] * gX_tilde_J
        if HAS_D:
            D_val = tl.load(D_ptr + h).to(tl.float32)
            Yb_J = tl.load(
                ybar_ptr + b * stride_ybb + offs_tj[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                mask=mask_j[:, None], other=0.0,
            ).to(tl.float32)
            xbar_J += D_val * Yb_J
            tl.store(
                dD_slice_ptr + j_idx.to(tl.int64) * stride_dj + b * stride_db + q * stride_dq + h * stride_dh,
                tl.sum(Yb_J * X_J.to(tl.float32)),
            )

        tl.store(
            dx_ptr + b * stride_dxb + offs_tj[:, None] * stride_dxt + h * stride_dxh + offs_p[None, :] * stride_dxp,
            xbar_J.to(dx_ptr.dtype.element_ty), mask=mask_j[:, None],
        )
        tl.store(gxx_ptr + b * stride_gb + q * stride_gq + h * stride_gh + offs_j * stride_gc, gxx_J)

    @triton.jit(
        do_not_specialize=[
            "S", "Q", "stride_dtb", "stride_sb", "stride_delb",
            "stride_gb", "stride_asj", "stride_asb", "stride_dj", "stride_db",
            "stride_ddtb", "stride_pb",
        ]
    )
    def _k6a_chunk_bwd_da_ddt(
        dt_ptr, dt_bias_ptr, A_ptr, C_ptr, seq_idx_ptr,
        ybar_ptr, hb_ptr, lin_ptr, ws_ptr, deltas_ptr,
        gxx_ptr, ab_slice_ptr, dD_slice_ptr,
        ddt_ptr, dA_part_ptr, dD_part_ptr, ddt_bias_part_ptr,
        S, Q, Hg: tl.constexpr,
        stride_dtb, stride_dtt, stride_dth,
        stride_cb, stride_ct, stride_cg, stride_cn,
        stride_sb, stride_st,
        stride_ybb, stride_ybt, stride_ybh, stride_ybp,
        stride_hb, stride_hq, stride_hh, stride_hp, stride_hn,
        stride_lb, stride_lq, stride_lh, stride_lp, stride_ln,
        stride_w0, stride_wb, stride_wq, stride_wh, stride_wc,
        stride_delb, stride_delq, stride_delh,
        stride_gb, stride_gq, stride_gh, stride_gc,
        stride_asj, stride_asb, stride_asq, stride_ash, stride_asc,
        stride_dj, stride_db, stride_dq, stride_dh,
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
        C: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
        N_SLICES: tl.constexpr,
    ):
        """Per-head backward epilogue combining inter-chunk ``wH`` and ``ab_slice`` into ``ddt``, ``dA``, ``dD``, ``ddt_bias``."""
        BN_N: tl.constexpr = 32 if N >= 32 else N
        BI: tl.constexpr = 32 if C >= 32 else C
        BP: tl.constexpr = 32 if P >= 32 else P

        pid_bq = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq % Q
        g = h // Hg
        s = q * C

        ws_base = b * stride_wb + q * stride_wq + h * stride_wh
        delta_h = tl.load(deltas_ptr + b * stride_delb + q * stride_delq + h * stride_delh)

        if HAS_SEQ_IDX:
            seg_last = tl.load(seq_idx_ptr + b * stride_sb + (S - 1) * stride_st).to(tl.int32)
            if s > 0:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb + (s - 1) * stride_st).to(tl.int32)
            else:
                seg_prev = tl.load(seq_idx_ptr + b * stride_sb).to(tl.int32)
        else:
            seg_last = 0
            seg_prev = 0

        dot_lh = 0.0
        for p0 in range(0, P, BP):
            offs_p = p0 + tl.arange(0, BP)
            for n0 in range(0, N, BN_N):
                offs_n = n0 + tl.arange(0, BN_N)
                Hb_pn = tl.load(
                    hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n[None, :] * stride_hn
                ).to(tl.float32)
                Lin_pn = tl.load(
                    lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n[None, :] * stride_ln
                ).to(tl.float32)
                dot_lh += tl.sum(Lin_pn * Hb_pn)

        wH_carry = tl.where(delta_h != 0.0, delta_h * dot_lh, 0.0)
        A_val = tl.load(A_ptr + h).to(tl.float32)
        dt_bias_val = tl.load(dt_bias_ptr + h).to(tl.float32) if HAS_DT_BIAS else 0.0
        dA_acc = 0.0
        ddt_bias_acc = 0.0

        n_i_tiles: tl.constexpr = C // BI
        for i_step in range(0, n_i_tiles):
            i0 = C - BI - i_step * BI
            offs_i = i0 + tl.arange(0, BI)
            offs_ti = s + offs_i
            valid_i = offs_ti < S
            hi_i = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_i * stride_wc)
            lo_i = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_i * stride_wc)
            if HAS_SEQ_IDX:
                seg_i = tl.load(seq_idx_ptr + b * stride_sb + offs_ti * stride_st, mask=valid_i, other=seg_last).to(tl.int32)
                offs_tim1 = tl.maximum(offs_ti - 1, 0)
                seg_im1 = tl.load(seq_idx_ptr + b * stride_sb + offs_tim1 * stride_st, mask=valid_i, other=seg_last).to(tl.int32)
                md_i = seg_i == seg_prev
                is_reset_i = tl.where(offs_ti == 0, H0_IS_NONE, tl.where(valid_i, seg_i != seg_im1, False))
            else:
                md_i = offs_i >= 0
                is_reset_i = tl.where(offs_ti == 0, H0_IS_NONE, False)
            d_i = tl.where(md_i, tl.exp(tl.where(md_i, hi_i + lo_i, 0.0)), 0.0)

            wH_sum = tl.zeros((BI,), dtype=tl.float32)
            for n0 in range(0, N, BN_N):
                offs_n = n0 + tl.arange(0, BN_N)
                YH_n = tl.zeros((BI, BN_N), dtype=tl.float32)
                for p0 in range(0, P, BP):
                    offs_p = p0 + tl.arange(0, BP)
                    Yb_ip = tl.load(
                        ybar_ptr + b * stride_ybb + offs_ti[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                        mask=valid_i[:, None], other=0.0,
                    )
                    Hb_pn = tl.load(
                        hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n[None, :] * stride_hn
                    ).to(tl.float32)
                    YH_n = _mm_acc(Yb_ip, Hb_pn, YH_n, YBAR_2SLICE, True, SLICE_MODE)
                C_in = tl.load(
                    C_ptr + b * stride_cb + offs_ti[:, None] * stride_ct + g * stride_cg + offs_n[None, :] * stride_cn,
                    mask=valid_i[:, None], other=0.0,
                )
                wH_sum += tl.sum(C_in.to(tl.float32) * YH_n, axis=1)

            wH_i = tl.where(md_i, d_i * wH_sum, 0.0)
            ab_i = tl.cumsum(wH_i, axis=0, reverse=True) + wH_carry
            wH_carry += tl.sum(wH_i, axis=0)

            for j_idx in range(0, N_SLICES):
                ab_i += tl.load(
                    ab_slice_ptr
                    + j_idx * stride_asj.to(tl.int64)
                    + b * stride_asb
                    + q * stride_asq
                    + h * stride_ash
                    + offs_i * stride_asc
                )

            ab_fin_i = tl.where(is_reset_i | (~valid_i), 0.0, ab_i)
            gxx_i = tl.load(gxx_ptr + b * stride_gb + q * stride_gq + h * stride_gh + offs_i * stride_gc)
            Delta_i = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_i * stride_wc)
            gDelta_i = gxx_i + A_val * ab_fin_i
            dt_vals = tl.load(
                dt_ptr + b * stride_dtb + offs_ti * stride_dtt + h * stride_dth, mask=valid_i, other=0.0,
            ).to(tl.float32)
            u_i = (dt_vals + dt_bias_val) if HAS_DT_BIAS else dt_vals
            sp_i, sig_i = _softplus_and_sig(u_i) if DT_SOFTPLUS else (u_i, tl.full((BI,), 1.0, dtype=tl.float32))
            gdt_i = tl.where((sp_i >= dt_min) & (sp_i <= dt_max) & valid_i, gDelta_i * sig_i, 0.0)
            tl.store(
                ddt_ptr + b * stride_ddtb + offs_ti * stride_ddtt + h * stride_ddth,
                gdt_i.to(ddt_ptr.dtype.element_ty), mask=valid_i,
            )
            dA_acc += tl.sum(tl.where(valid_i & (~is_reset_i), ab_fin_i * Delta_i, 0.0), axis=0)
            if HAS_DT_BIAS:
                ddt_bias_acc += tl.sum(gdt_i, axis=0)

        tl.store(dA_part_ptr + b * stride_pb + q * stride_pq + h * stride_ph, dA_acc)
        if HAS_DT_BIAS:
            tl.store(ddt_bias_part_ptr + b * stride_pb + q * stride_pq + h * stride_ph, ddt_bias_acc)
        if HAS_D:
            dD_acc = 0.0
            for j_idx in range(0, N_SLICES):
                dD_acc += tl.load(
                    dD_slice_ptr + j_idx * stride_dj.to(tl.int64) + b * stride_db + q * stride_dq + h * stride_dh
                )
            tl.store(dD_part_ptr + b * stride_pb + q * stride_pq + h * stride_ph, dD_acc)

    @triton.autotune(
        configs=[
            triton.Config({"BN_BWD": 64}, num_warps=8, num_stages=1),
            triton.Config({"BN_BWD": 64}, num_warps=4, num_stages=1),
            triton.Config({"BN_BWD": 32}, num_warps=8, num_stages=1),
            triton.Config({"BN_BWD": 32}, num_warps=4, num_stages=2),
        ],
        key=["C", "P", "N", "Hg", "SLICE_MODE", "YBAR_2SLICE", "XBC_2SLICE"],
        prune_configs_by={"early_config_prune": _prune_k6c_configs},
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
        BN_N: tl.constexpr,
        BN_BWD: tl.constexpr,
    ):
        """Per-(chunk-slice, group, state-tile) backward kernel for ``dB`` with split-N and BI=32 i-tiling."""
        BI: tl.constexpr = 32 if C >= 32 else C
        n_slices: tl.constexpr = C // BN_BWD
        pid_0 = tl.program_id(0)
        g = tl.program_id(1).to(tl.int64)
        n_blk = tl.program_id(2)
        j_idx = pid_0 % n_slices
        pid_bq = (pid_0 // n_slices).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq % Q
        s = q * C
        j0 = j_idx * BN_BWD
        if s + j0 >= S:
            return

        offs_j = j0 + tl.arange(0, BN_BWD)
        offs_tj = s + offs_j
        mask_j = offs_tj < S
        cols = offs_j[None, :]
        offs_p = tl.arange(0, P)
        offs_n = n_blk * BN_N + tl.arange(0, BN_N)

        if HAS_SEQ_IDX:
            seg_last = tl.load(seq_idx_ptr + b * stride_sb + (S - 1) * stride_st).to(tl.int32)
            seg_end = tl.load(seq_idx_ptr + b * stride_sb + tl.minimum(s + C - 1, S - 1) * stride_st).to(tl.int32)
            seg_J = tl.load(seq_idx_ptr + b * stride_sb + offs_tj * stride_st, mask=mask_j, other=seg_last).to(tl.int32)
            ml_J = (seg_J == seg_end) & mask_j
        else:
            seg_last = 0
            seg_J = tl.zeros((BN_BWD,), dtype=tl.int32)
            ml_J = mask_j

        B_bar = tl.zeros((BN_BWD, BN_N), dtype=tl.float32)

        # Loop 1: inter-chunk costate contribution (isolated live range).
        for h_loc in range(0, Hg):
            h = g * Hg + h_loc
            ws_base = b * stride_wb + q * stride_wq + h * stride_wh
            hi_end = tl.load(ws_ptr + 1 * stride_w0 + ws_base + (C - 1) * stride_wc)
            lo_end = tl.load(ws_ptr + 2 * stride_w0 + ws_base + (C - 1) * stride_wc)
            Delta_J = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_j * stride_wc)
            hi_J = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_j * stride_wc)
            lo_J = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_j * stride_wc)
            le_J = tl.where(ml_J, tl.exp(tl.where(ml_J, (hi_end - hi_J) + (lo_end - lo_J), 0.0)), 0.0)
            X_J = tl.load(
                x_ptr + b * stride_xb + offs_tj[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                mask=mask_j[:, None], other=0.0,
            )
            Lin = tl.load(
                lin_ptr + b * stride_lb + q * stride_lq + h * stride_lh + offs_p[:, None] * stride_lp + offs_n[None, :] * stride_ln
            ).to(tl.float32)
            XL = Delta_J[:, None] * _mm(X_J, Lin, XBC_2SLICE, True, SLICE_MODE)
            B_bar += tl.where(ml_J[:, None], le_J[:, None] * XL, 0.0)

        # Loop 2: intra-chunk contribution (i0 outer reuses C_i across all Hg heads, skips strict upper triangle).
        i_start = (j0 // BI) * BI
        for i0 in range(i_start, C, BI):
            offs_i = i0 + tl.arange(0, BI)
            offs_ti = s + offs_i
            valid_i = offs_ti < S
            if HAS_SEQ_IDX:
                seg_i = tl.load(seq_idx_ptr + b * stride_sb + offs_ti * stride_st, mask=valid_i, other=seg_last).to(tl.int32)
                tri_ij = (offs_i[:, None] >= cols) & (seg_i[:, None] == seg_J[None, :])
            else:
                tri_ij = offs_i[:, None] >= cols
            C_i = tl.load(
                C_ptr + b * stride_cb + offs_ti[:, None] * stride_ct + g * stride_cg + offs_n[None, :] * stride_cn,
                mask=valid_i[:, None], other=0.0,
            )
            for h_loc in range(0, Hg):
                h = g * Hg + h_loc
                ws_base = b * stride_wb + q * stride_wq + h * stride_wh
                Delta_J = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_j * stride_wc)
                X_J = tl.load(
                    x_ptr + b * stride_xb + offs_tj[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                    mask=mask_j[:, None], other=0.0,
                )
                Yb_i = tl.load(
                    ybar_ptr + b * stride_ybb + offs_ti[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                    mask=valid_i[:, None], other=0.0,
                )
                Z_ij = _mm(Yb_i, tl.trans(X_J), YBAR_2SLICE, XBC_2SLICE, SLICE_MODE) * Delta_J[None, :]
                hi_i = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_i * stride_wc)
                lo_i = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_i * stride_wc)
                hi_J = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_j * stride_wc)
                lo_J = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_j * stride_wc)
                N_ij = tl.where(
                    tri_ij,
                    tl.exp(tl.where(tri_ij, (hi_i[:, None] - hi_J[None, :]) + (lo_i[:, None] - lo_J[None, :]), 0.0)) * Z_ij,
                    0.0,
                )
                B_bar = _mm_acc(tl.trans(N_ij), C_i, B_bar, True, XBC_2SLICE, SLICE_MODE)

        tl.store(
            dB_ptr + b * stride_dbb + offs_tj[:, None] * stride_dbt + g * stride_dbg + offs_n[None, :] * stride_dbn,
            B_bar.to(dB_ptr.dtype.element_ty), mask=mask_j[:, None],
        )

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=8, num_stages=1),
            triton.Config({}, num_warps=4, num_stages=1),
            triton.Config({}, num_warps=8, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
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
        BN_N: tl.constexpr,
    ):
        """Per-(chunk-half, group, state-tile) backward kernel for ``dC`` with BP=32 / BJ=32 zero-spill loops."""
        BJ: tl.constexpr = 32 if HALF_C >= 32 else HALF_C
        BP: tl.constexpr = 32 if P >= 32 else P

        pid_0 = tl.program_id(0)
        g = tl.program_id(1).to(tl.int64)
        n_blk = tl.program_id(2)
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
        offs_n = n_blk * BN_N + tl.arange(0, BN_N)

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

        C_bar = tl.zeros((HALF_C, BN_N), dtype=tl.float32)

        # Loop 1: inter-chunk contribution (isolated live range, P tiled by BP).
        if has_carry:
            for h_loc in range(0, Hg):
                h = g * Hg + h_loc
                ws_base = b * stride_wb + q * stride_wq + h * stride_wh
                hi_i = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_i * stride_wc)
                lo_i = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_i * stride_wc)
                d_i = tl.where(md_i, tl.exp(tl.where(md_i, hi_i + lo_i, 0.0)), 0.0)
                yh = tl.zeros((HALF_C, BN_N), dtype=tl.float32)
                for p0 in range(0, P, BP):
                    offs_p = p0 + tl.arange(0, BP)
                    Yb_ip = tl.load(
                        ybar_ptr + b * stride_ybb + offs_ti[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                        mask=valid_i[:, None], other=0.0,
                    )
                    Hb_p = tl.load(
                        hb_ptr + b * stride_hb + q * stride_hq + h * stride_hh + offs_p[:, None] * stride_hp + offs_n[None, :] * stride_hn
                    ).to(tl.float32)
                    yh = _mm_acc(Yb_ip, Hb_p, yh, YBAR_2SLICE, True, SLICE_MODE)
                C_bar += tl.where(md_i[:, None], d_i[:, None] * yh, 0.0)

        # Loop 2: intra-chunk contribution (j0 outer reuses B_j across all Hg heads).
        j_end = i0 + HALF_C
        for j0 in range(0, j_end, BJ):
            live_j = (s + j0) < S
            if HAS_SEQ_IDX and SEG_GUARD and live_j and (j0 < i0):
                seg_max_j = tl.load(
                    seq_idx_ptr + b * stride_sb + tl.minimum(s + j0 + BJ - 1, S - 1) * stride_st
                ).to(tl.int32)
                live_j = seg_max_j >= seg_min_i
            if live_j:
                offs_j = j0 + tl.arange(0, BJ)
                offs_tj = s + offs_j
                mask_j = offs_tj < S
                if HAS_SEQ_IDX:
                    seg_j = tl.load(seq_idx_ptr + b * stride_sb + offs_tj * stride_st, mask=mask_j, other=seg_last).to(tl.int32)
                    tri = (offs_i[:, None] >= offs_j[None, :]) & (seg_i[:, None] == seg_j[None, :])
                else:
                    tri = offs_i[:, None] >= offs_j[None, :]
                B_j = tl.load(
                    B_ptr + b * stride_bb + offs_tj[:, None] * stride_bt + g * stride_bg + offs_n[None, :] * stride_bn,
                    mask=mask_j[:, None], other=0.0,
                )
                for h_loc in range(0, Hg):
                    h = g * Hg + h_loc
                    ws_base = b * stride_wb + q * stride_wq + h * stride_wh
                    Delta_j = tl.load(ws_ptr + 0 * stride_w0 + ws_base + offs_j * stride_wc)
                    Z_ij = tl.zeros((HALF_C, BJ), dtype=tl.float32)
                    for p0 in range(0, P, BP):
                        offs_p = p0 + tl.arange(0, BP)
                        Yb_ip = tl.load(
                            ybar_ptr + b * stride_ybb + offs_ti[:, None] * stride_ybt + h * stride_ybh + offs_p[None, :] * stride_ybp,
                            mask=valid_i[:, None], other=0.0,
                        )
                        X_jp = tl.load(
                            x_ptr + b * stride_xb + offs_tj[:, None] * stride_xt + h * stride_xh + offs_p[None, :] * stride_xp,
                            mask=mask_j[:, None], other=0.0,
                        )
                        Z_ij = _mm_acc(Yb_ip, tl.trans(X_jp), Z_ij, YBAR_2SLICE, XBC_2SLICE, SLICE_MODE)
                    Z_ij = Z_ij * Delta_j[None, :]
                    hi_i = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_i * stride_wc)
                    lo_i = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_i * stride_wc)
                    hi_j = tl.load(ws_ptr + 1 * stride_w0 + ws_base + offs_j * stride_wc)
                    lo_j = tl.load(ws_ptr + 2 * stride_w0 + ws_base + offs_j * stride_wc)
                    N_ij = tl.where(
                        tri,
                        tl.exp(tl.where(tri, (hi_i[:, None] - hi_j[None, :]) + (lo_i[:, None] - lo_j[None, :]), 0.0)) * Z_ij,
                        0.0,
                    )
                    C_bar = _mm_acc(N_ij, B_j, C_bar, True, XBC_2SLICE, SLICE_MODE)

        tl.store(
            dC_ptr + b * stride_dcb + offs_ti[:, None] * stride_dct + g * stride_dcg + offs_n[None, :] * stride_dcn,
            C_bar.to(dC_ptr.dtype.element_ty), mask=valid_i[:, None],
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
        x, dt, dt_bias if dt_bias is not None else dummy_1d, A, B, dummy_2d, hb, ws, deltas, seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        dt.stride(0), dt.stride(1), dt.stride(2),
        B.stride(0), B.stride(1), B.stride(2), B.stride(3),
        seq_sb, seq_st,
        hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        deltas.stride(0), deltas.stride(1), deltas.stride(2), dt_min, dt_max,
        HAS_DT_BIAS=dt_bias is not None, DT_SOFTPLUS=dt_softplus, HAS_SEQ_IDX=seq_idx is not None,
        H0_IS_NONE=h0_is_none, SLICE_MODE=slice_mode_int, XBC_2SLICE=xbc_2slice, SEG_GUARD=segment_guard,
        C=chunk_size, P=head_dim, N=state_size,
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
        hb, deltas, h0_buf, hfin, chunks, heads, pn,
        hb.stride(0), hb.stride(1), hb.stride(2), 1,
        deltas.stride(0), deltas.stride(1), deltas.stride(2),
        h0_buf.stride(0) if initial_states is not None else 0,
        h0_buf.stride(1) if initial_states is not None else 0, 1,
        hfin.stride(0), hfin.stride(1), 1,
        HAS_H0=initial_states is not None, WRITE_HFIN=return_final_states, BLOCK_PN=_BLOCK_PN, num_warps=4,
    )

    y = torch.empty((batch, seq_len, heads, head_dim), device=x.device, dtype=torch.float32)
    _k3_chunk_scan[(batch * chunks * 2, heads)](
        x, B, C, D if D is not None else dummy_1d, dummy_2d, hb, ws, y, seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        B.stride(0), B.stride(1), B.stride(2), B.stride(3),
        C.stride(0), C.stride(1), C.stride(2), C.stride(3),
        seq_sb, seq_st,
        hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        y.stride(0), y.stride(1), y.stride(2), y.stride(3),
        HAS_D=D is not None, HAS_SEQ_IDX=seq_idx is not None, H0_IS_NONE=h0_is_none,
        SLICE_MODE=slice_mode_int, XBC_2SLICE=xbc_2slice, SEG_GUARD=segment_guard,
        C=chunk_size, HALF_C=chunk_size // 2, P=head_dim, N=state_size,
    )

    return y, (hfin if return_final_states else None), hb


def _run_ssd_backward(
    ybar: torch.Tensor, hfin_bar: torch.Tensor | None, x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor,
    B: torch.Tensor, C: torch.Tensor, D: torch.Tensor | None, dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None, seq_idx: torch.Tensor | None, hb: torch.Tensor | None,
    chunk_size: int, dt_softplus: bool, dt_limit: tuple[float, float], slice_mode_int: int,
    segment_guard: bool, needs_dh0: bool,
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

    bn_n = min(state_size, 32)
    n_tiles_n = state_size // bn_n
    k6a_cfgs = getattr(_k6a_chunk_bwd_dx_da, "configs", None)
    k6a_prune = getattr(_k6a_chunk_bwd_dx_da, "early_config_prune", None)
    if k6a_cfgs:
        active_k6a = (
            k6a_prune(
                k6a_cfgs, {}, C=chunk_size, P=head_dim, N=state_size,
                YBAR_2SLICE=ybar_2slice, XBC_2SLICE=xbc_2slice,
            )
            if k6a_prune is not None
            else list(k6a_cfgs)
        )
        bn_bwd_k6a = active_k6a[0].kwargs.get("BN_BWD", 32)
    else:
        bn_bwd_k6a = 32 if (is_consumer_blackwell_gpu() or chunk_size < 64 or head_dim < 64) else 64
    n_slices_k6a = chunk_size // bn_bwd_k6a

    gxx = torch.empty((batch, chunks, heads, chunk_size), device=x.device, dtype=torch.float32)
    ab_slice = torch.empty((n_slices_k6a, batch, chunks, heads, chunk_size), device=x.device, dtype=torch.float32)
    dD_slice = (
        torch.empty((n_slices_k6a, batch, chunks, heads), device=x.device, dtype=torch.float32)
        if D is not None
        else dummy_4d
    )

    _k6a_chunk_bwd_dx_da[lambda meta: (batch * chunks * (chunk_size // meta["BN_BWD"]), heads)](
        x, B, C, D if D is not None else dummy_1d, dummy_2d, ybar, lin, ws,
        dx, gxx, ab_slice, dD_slice, seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        B.stride(0), B.stride(1), B.stride(2), B.stride(3),
        C.stride(0), C.stride(1), C.stride(2), C.stride(3),
        seq_sb, seq_st,
        ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
        lin.stride(0), lin.stride(1), lin.stride(2), lin.stride(3), lin.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
        gxx.stride(0), gxx.stride(1), gxx.stride(2), gxx.stride(3),
        ab_slice.stride(0), ab_slice.stride(1), ab_slice.stride(2), ab_slice.stride(3), ab_slice.stride(4),
        dD_slice.stride(0), dD_slice.stride(1), dD_slice.stride(2), dD_slice.stride(3),
        HAS_D=D is not None, HAS_SEQ_IDX=seq_idx is not None, SLICE_MODE=slice_mode_int,
        YBAR_2SLICE=ybar_2slice, XBC_2SLICE=xbc_2slice, C=chunk_size, P=head_dim, N=state_size,
    )

    _k6a_chunk_bwd_da_ddt[(batch * chunks, heads)](
        dt, dt_bias if dt_bias is not None else dummy_1d, A, C, dummy_2d,
        ybar, hb, lin, ws, deltas, gxx, ab_slice, dD_slice, ddt, dA_part, dD_part, ddt_bias_part,
        seq_len, chunks, hg,
        dt.stride(0), dt.stride(1), dt.stride(2),
        C.stride(0), C.stride(1), C.stride(2), C.stride(3),
        seq_sb, seq_st,
        ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
        hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
        lin.stride(0), lin.stride(1), lin.stride(2), lin.stride(3), lin.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        deltas.stride(0), deltas.stride(1), deltas.stride(2),
        gxx.stride(0), gxx.stride(1), gxx.stride(2), gxx.stride(3),
        ab_slice.stride(0), ab_slice.stride(1), ab_slice.stride(2), ab_slice.stride(3), ab_slice.stride(4),
        dD_slice.stride(0), dD_slice.stride(1), dD_slice.stride(2), dD_slice.stride(3),
        ddt.stride(0), ddt.stride(1), ddt.stride(2),
        dA_part.stride(0), dA_part.stride(1), dA_part.stride(2),
        dt_min, dt_max,
        HAS_D=D is not None, HAS_DT_BIAS=dt_bias is not None, DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=seq_idx is not None, H0_IS_NONE=h0_is_none, SLICE_MODE=slice_mode_int,
        YBAR_2SLICE=ybar_2slice, C=chunk_size, P=head_dim, N=state_size, N_SLICES=n_slices_k6a,
        num_warps=4, num_stages=1,
    )

    _k6c_chunk_bwd_db[lambda meta: (batch * chunks * (chunk_size // meta["BN_BWD"]), groups, n_tiles_n)](
        x, C, dummy_2d, ybar, lin, ws, dB, seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        C.stride(0), C.stride(1), C.stride(2), C.stride(3),
        seq_sb, seq_st,
        ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
        lin.stride(0), lin.stride(1), lin.stride(2), lin.stride(3), lin.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        dB.stride(0), dB.stride(1), dB.stride(2), dB.stride(3),
        HAS_SEQ_IDX=seq_idx is not None, SLICE_MODE=slice_mode_int,
        YBAR_2SLICE=ybar_2slice, XBC_2SLICE=xbc_2slice,
        C=chunk_size, P=head_dim, N=state_size, BN_N=bn_n,
    )

    _k6b_chunk_bwd_dc[(batch * chunks * 2, groups, n_tiles_n)](
        x, B, dummy_2d, ybar, hb, ws, dC, seq_len, chunks, hg,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        B.stride(0), B.stride(1), B.stride(2), B.stride(3),
        seq_sb, seq_st,
        ybar.stride(0), ybar.stride(1), ybar.stride(2), ybar.stride(3),
        hb.stride(0), hb.stride(1), hb.stride(2), hb.stride(3), hb.stride(4),
        ws.stride(0), ws.stride(1), ws.stride(2), ws.stride(3), ws.stride(4),
        dC.stride(0), dC.stride(1), dC.stride(2), dC.stride(3),
        HAS_SEQ_IDX=seq_idx is not None, H0_IS_NONE=h0_is_none, SLICE_MODE=slice_mode_int,
        YBAR_2SLICE=ybar_2slice, XBC_2SLICE=xbc_2slice, SEG_GUARD=segment_guard,
        C=chunk_size, HALF_C=chunk_size // 2, P=head_dim, N=state_size, BN_N=bn_n,
    )

    dA = dA_part.sum(dim=(0, 1)).to(A.dtype)
    dD = dD_part.sum(dim=(0, 1)).to(D.dtype) if D is not None else None
    ddt_bias = ddt_bias_part.sum(dim=(0, 1)).to(dt_bias.dtype) if dt_bias is not None else None
    dh0_out = dh0.to(initial_states.dtype) if (needs_dh0 and initial_states is not None) else None
    return dx, ddt, dA, dB, dC, dD, ddt_bias, dh0_out


class _TritonSegSSDFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden_states, dt, A, B, C, D, dt_bias, initial_states, seq_idx,
        chunk_size, dt_softplus, dt_limit, slice_mode_int, segment_guard, retain_states, return_final_states,
    ):
        A_c, D_c, dt_bias_c = _contiguous_1d(A), _contiguous_1d(D), _contiguous_1d(dt_bias)
        y, final_state, hb = _run_ssd_forward(
            hidden_states, dt, A_c, B, C, chunk_size, D_c, dt_bias_c, initial_states,
            dt_softplus, dt_limit, seq_idx, slice_mode_int, segment_guard, return_final_states,
        )
        ctx.save_for_backward(
            hidden_states, dt, A_c, B, C, D_c, dt_bias_c, initial_states, seq_idx, hb if retain_states else None
        )
        ctx.chunk_size, ctx.dt_softplus, ctx.dt_limit = chunk_size, dt_softplus, dt_limit
        ctx.slice_mode_int, ctx.segment_guard, ctx.return_final_states = (
            slice_mode_int, segment_guard, return_final_states,
        )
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
    hidden_states: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor,
    chunk_size: int = 128, D: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None, dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")), return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None, position_ids: torch.Tensor | None = None,
    slice_mode: str = "2slice", segment_guard: bool = True, retain_states: bool = True,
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
    return _TritonSegSSDFn.apply(
        hidden_states, dt, A, B, C, D, dt_bias, initial_states, seq_idx,
        chunk_size, dt_softplus, dt_limit, 1 if slice_mode == "1slice" else 2,
        segment_guard, retain_states, return_final_states,
    )


def warm_mamba2_ssd_kernels(
    device: torch.device, dtype: torch.dtype, heads: int, groups: int, head_dim: int, state_size: int, chunk_size: int,
    *, has_d: bool = True, has_dt_bias: bool = True,
    d_dtype: torch.dtype | None = None, dt_bias_dtype: torch.dtype | None = None,
) -> None:
    """Compile forward and backward SSD kernels (dense and segmented) for one Mamba-2 geometry. Rank-local."""
    if triton is None or device.type != "cuda" or not mamba2_ssd_enabled():
        return
    seq_len = 2 * chunk_size
    opts = {"device": device, "dtype": dtype, "requires_grad": True}
    x = torch.zeros(1, seq_len, heads, head_dim, **opts)
    dt = torch.zeros(1, seq_len, heads, **opts)
    A = -torch.ones(heads, device=device, dtype=torch.float32, requires_grad=True)
    B = torch.zeros(1, seq_len, groups, state_size, **opts)
    C = torch.zeros(1, seq_len, groups, state_size, **opts)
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
        out = triton_mamba2_ssd(x, dt, A, B, C, chunk_size=chunk_size, D=D, dt_bias=dt_bias, seq_idx=seq_idx)
        torch.autograd.grad(out, grads_for, torch.ones_like(out))
    torch.cuda.synchronize(device)
