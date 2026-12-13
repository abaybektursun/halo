"""Fused zero-spill Triton Qwen4-Exp PLE gate + grouped RMSNorm kernel (forward + backward),
default-on via ``HALO_FUSED_QWEN4_PLE_GATE_NORM`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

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
    "can_use_triton_qwen4_ple_gate_norm",
    "eager_qwen4_ple_gate_norm",
    "fused_qwen4_ple_gate_norm",
    "fused_qwen4_ple_gate_norm_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_qwen4_ple_gate_norm_enabled() -> bool:
    """Return whether the fused Triton Qwen4-Exp PLE gate-norm kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_QWEN4_PLE_GATE_NORM", True)


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def _choose_block_h(h: int, max_block: int) -> int:
    b = _next_pow2(h)
    if b < 32:
        b = 32
    if b > max_block:
        b = max_block
    return b


def _eager_grouped_qwen4_rmsnorm(x: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float) -> torch.Tensor:
    xf = x.float().reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
    normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).flatten(-2)
    return (normed * (1.0 + weight.float())).type_as(x)


def eager_qwen4_ple_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    norm_key_weight: torch.Tensor,
    norm_query_weight: torch.Tensor,
    norm_conv_weight: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    eps: float = 1e-6,
    conv_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact eager reference matching ``Qwen4ExpTextPLELayer`` / ``document_ple_forward`` gate + norm block."""
    streams = (hc_count, hidden_size)
    key_normed = _eager_grouped_qwen4_rmsnorm(key, norm_key_weight, hidden_size, eps).unflatten(-1, streams)
    query_normed = _eager_grouped_qwen4_rmsnorm(query, norm_query_weight, hidden_size, eps).unflatten(-1, streams)
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    gated_value_flat = gated_value.flatten(-2)
    gated_value_normed = _eager_grouped_qwen4_rmsnorm(gated_value_flat, norm_conv_weight, hidden_size, eps)
    if conv_mask is not None:
        mask = conv_mask[:, :, None]
        gated_value_flat = (gated_value_flat * mask).to(gated_value_flat.dtype)
        gated_value_normed = (gated_value_normed * mask).to(gated_value_normed.dtype)
    return gated_value_flat, gated_value_normed


def can_use_triton_qwen4_ple_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    norm_key_weight: torch.Tensor,
    norm_query_weight: torch.Tensor,
    norm_conv_weight: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    eps: float = 1e-6,
    conv_mask: torch.Tensor | None = None,
) -> bool:
    """Return True when the fused Triton Qwen4-Exp PLE gate-norm kernel can handle the given tensors."""
    if not (
        _HAS_TRITON
        and fused_qwen4_ple_gate_norm_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(key)
        and _is_plain_cuda_tensor(query)
        and _is_plain_cuda_tensor(value)
        and _is_plain_cuda_tensor(norm_key_weight)
        and _is_plain_cuda_tensor(norm_query_weight)
        and _is_plain_cuda_tensor(norm_conv_weight)
    ):
        return False
    dev = key.device
    if not (
        query.device == dev
        and value.device == dev
        and norm_key_weight.device == dev
        and norm_query_weight.device == dev
        and norm_conv_weight.device == dev
    ):
        return False
    if not (
        key.dtype in _TRITON_DTYPES
        and query.dtype == key.dtype
        and value.dtype == key.dtype
        and norm_key_weight.dtype in _TRITON_DTYPES
        and norm_query_weight.dtype in _TRITON_DTYPES
        and norm_conv_weight.dtype in _TRITON_DTYPES
    ):
        return False
    if hc_count <= 0 or hidden_size <= 0 or not (math.isfinite(eps) and eps > 0.0):
        return False
    width = hc_count * hidden_size
    if not (
        key.ndim == 3
        and query.ndim == 3
        and value.ndim == 3
        and key.shape == query.shape
        and key.shape[2] == width
        and value.shape == (key.shape[0], key.shape[1], hidden_size)
        and norm_key_weight.shape == (width,)
        and norm_query_weight.shape == (width,)
        and norm_conv_weight.shape == (width,)
        and key.numel() > 0
    ):
        return False
    return conv_mask is None or (
        _is_plain_cuda_tensor(conv_mask) and conv_mask.device == dev and conv_mask.shape == key.shape[:2]
    )


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "eps", "inv_h", "inv_sqrt_h"])
    def _ple_fwd_kernel(
        key_ptr,
        query_ptr,
        val_ptr,
        mask_ptr,
        wk_ptr,
        wq_ptr,
        wc_ptr,
        out_flat_ptr,
        out_normed_ptr,
        rstd_k_ptr,
        rstd_q_ptr,
        g0_ptr,
        rstd_c_ptr,
        M,
        C,
        H,
        eps,
        inv_h,
        inv_sqrt_h,
        HAS_MASK: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        mc = m * C + c
        row_ch_base = mc * H
        row_v_base = m * H
        ch_base = c * H

        m_val = tl.load(mask_ptr + m).to(tl.float32) if HAS_MASK else 1.0

        if HAS_MASK and m_val == 0.0:
            zero_s = tl.full((), 0.0, tl.float32)
            tl.store(rstd_k_ptr + mc, zero_s)
            tl.store(rstd_q_ptr + mc, zero_s)
            tl.store(g0_ptr + mc, zero_s)
            tl.store(rstd_c_ptr + mc, zero_s)
            zero_f = tl.zeros([BLOCK_H], dtype=out_flat_ptr.dtype.element_ty)
            zero_n = tl.zeros([BLOCK_H], dtype=out_normed_ptr.dtype.element_ty)
            for h0 in range(0, H, BLOCK_H):
                h_offs = (h0 + tl.arange(0, BLOCK_H)).to(tl.int64)
                h_mask = h_offs < H
                tl.store(out_flat_ptr + row_ch_base + h_offs, zero_f, mask=h_mask)
                tl.store(out_normed_ptr + row_ch_base + h_offs, zero_n, mask=h_mask)
            return

        sum_k2 = tl.full((), 0.0, tl.float32)
        sum_q2 = tl.full((), 0.0, tl.float32)
        sum_v2 = tl.full((), 0.0, tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h_offs = (h0 + tl.arange(0, BLOCK_H)).to(tl.int64)
            h_mask = h_offs < H
            kf = tl.load(key_ptr + row_ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            qf = tl.load(query_ptr + row_ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            vf = tl.load(val_ptr + row_v_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            sum_k2 += tl.sum(kf * kf, axis=0)
            sum_q2 += tl.sum(qf * qf, axis=0)
            sum_v2 += tl.sum(vf * vf, axis=0)

        rstd_k = tl.rsqrt(sum_k2 * inv_h + eps)
        rstd_q = tl.rsqrt(sum_q2 * inv_h + eps)

        sum_kq = tl.full((), 0.0, tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h_offs = (h0 + tl.arange(0, BLOCK_H)).to(tl.int64)
            h_mask = h_offs < H
            kf = tl.load(key_ptr + row_ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            qf = tl.load(query_ptr + row_ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            wk = tl.load(wk_ptr + ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            wq = tl.load(wq_ptr + ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            kn = kf * rstd_k * (1.0 + wk)
            qn = qf * rstd_q * (1.0 + wq)
            sum_kq += tl.sum(kn * qn, axis=0)

        g0 = sum_kq * inv_sqrt_h
        abs_g0 = tl.abs(g0)
        sign_g0 = tl.where(g0 > 0.0, 1.0, tl.where(g0 < 0.0, -1.0, 0.0))
        g1 = tl.sqrt(tl.maximum(abs_g0, 1e-6)) * sign_g0
        sig = tl.sigmoid(g1)
        rstd_c = tl.rsqrt(sig * sig * (sum_v2 * inv_h) + eps)

        tl.store(rstd_k_ptr + mc, rstd_k)
        tl.store(rstd_q_ptr + mc, rstd_q)
        tl.store(g0_ptr + mc, g0)
        tl.store(rstd_c_ptr + mc, rstd_c)

        for h0 in range(0, H, BLOCK_H):
            h_offs = (h0 + tl.arange(0, BLOCK_H)).to(tl.int64)
            h_mask = h_offs < H
            vf = tl.load(val_ptr + row_v_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            wc = tl.load(wc_ptr + ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            gv = sig * vf
            gv_norm = gv * rstd_c * (1.0 + wc)
            out_f = (gv * m_val).to(out_flat_ptr.dtype.element_ty)
            out_n = (gv_norm * m_val).to(out_normed_ptr.dtype.element_ty)
            tl.store(out_flat_ptr + row_ch_base + h_offs, out_f, mask=h_mask)
            tl.store(out_normed_ptr + row_ch_base + h_offs, out_n, mask=h_mask)

    @triton.jit(do_not_specialize=["M", "eps", "inv_h"])
    def _ple_bwd_stats_kernel(
        dout_flat_ptr,
        dout_normed_ptr,
        val_ptr,
        mask_ptr,
        wc_ptr,
        g0_ptr,
        rstd_c_ptr,
        dot_conv_ptr,
        dg0_ptr,
        M,
        C,
        H,
        eps,
        inv_h,
        HAS_MASK: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        mc = m * C + c
        row_ch_base = mc * H
        row_v_base = m * H
        ch_base = c * H

        m_val = tl.load(mask_ptr + m).to(tl.float32) if HAS_MASK else 1.0

        if HAS_MASK and m_val == 0.0:
            zero_s = tl.full((), 0.0, tl.float32)
            tl.store(dot_conv_ptr + mc, zero_s)
            tl.store(dg0_ptr + mc, zero_s)
            return

        g0 = tl.load(g0_ptr + mc).to(tl.float32)
        rstd_c = tl.load(rstd_c_ptr + mc).to(tl.float32)
        abs_g0 = tl.abs(g0)
        sign_g0 = tl.where(g0 > 0.0, 1.0, tl.where(g0 < 0.0, -1.0, 0.0))
        g1 = tl.sqrt(tl.maximum(abs_g0, 1e-6)) * sign_g0
        sig = tl.sigmoid(g1)

        sum_df_v = tl.full((), 0.0, tl.float32)
        sum_dyc_v = tl.full((), 0.0, tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h_offs = (h0 + tl.arange(0, BLOCK_H)).to(tl.int64)
            h_mask = h_offs < H
            df = tl.load(dout_flat_ptr + row_ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32) * m_val
            dn = tl.load(dout_normed_ptr + row_ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32) * m_val
            vf = tl.load(val_ptr + row_v_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            wc = tl.load(wc_ptr + ch_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dy_c = dn * (1.0 + wc)
            sum_df_v += tl.sum(df * vf, axis=0)
            sum_dyc_v += tl.sum(dy_c * vf, axis=0)

        dot_conv = (sig * rstd_c * inv_h) * sum_dyc_v
        dsig = sum_df_v + (eps * rstd_c * rstd_c * rstd_c) * sum_dyc_v
        dg1 = dsig * sig * (1.0 - sig)
        dg1_dg0 = tl.where(abs_g0 > 1e-6, 0.5 * tl.rsqrt(tl.maximum(abs_g0, 1e-6)), 0.0)
        dg0 = dg1 * dg1_dg0

        tl.store(dot_conv_ptr + mc, dot_conv)
        tl.store(dg0_ptr + mc, dg0)

    @triton.jit(do_not_specialize=["M", "inv_h", "inv_sqrt_h", "rows_per_split"])
    def _ple_bwd_dk_dq_dw_kernel(
        key_ptr,
        query_ptr,
        val_ptr,
        mask_ptr,
        dout_normed_ptr,
        wk_ptr,
        wq_ptr,
        rstd_k_ptr,
        rstd_q_ptr,
        g0_ptr,
        rstd_c_ptr,
        dg0_ptr,
        dkey_ptr,
        dquery_ptr,
        dw_k_part_ptr,
        dw_q_part_ptr,
        dw_c_part_ptr,
        M,
        C,
        H,
        inv_h,
        inv_sqrt_h,
        rows_per_split,
        HAS_MASK: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        sp = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        hb = tl.program_id(2).to(tl.int64)

        h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < H
        ch_offs = c * H + h_offs

        one_p_wk = 1.0 + tl.load(wk_ptr + ch_offs, mask=h_mask, other=0.0).to(tl.float32)
        one_p_wq = 1.0 + tl.load(wq_ptr + ch_offs, mask=h_mask, other=0.0).to(tl.float32)

        acc_dw_k = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc_dw_q = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc_dw_c = tl.zeros([BLOCK_H], dtype=tl.float32)

        zero_k = tl.zeros([BLOCK_H], dtype=dkey_ptr.dtype.element_ty)
        zero_q = tl.zeros([BLOCK_H], dtype=dquery_ptr.dtype.element_ty)

        m_start = sp * rows_per_split
        for step in range(0, rows_per_split):
            m = m_start + step
            if m < M:
                mc = m * C + c
                row_ch_offs = mc * H + h_offs
                m_val = tl.load(mask_ptr + m).to(tl.float32) if HAS_MASK else 1.0
                if HAS_MASK and m_val == 0.0:
                    tl.store(dkey_ptr + row_ch_offs, zero_k, mask=h_mask)
                    tl.store(dquery_ptr + row_ch_offs, zero_q, mask=h_mask)
                else:
                    rstd_k = tl.load(rstd_k_ptr + mc).to(tl.float32)
                    rstd_q = tl.load(rstd_q_ptr + mc).to(tl.float32)
                    g0 = tl.load(g0_ptr + mc).to(tl.float32)
                    rstd_c = tl.load(rstd_c_ptr + mc).to(tl.float32)
                    dg0 = tl.load(dg0_ptr + mc).to(tl.float32)

                    abs_g0 = tl.abs(g0)
                    sign_g0 = tl.where(g0 > 0.0, 1.0, tl.where(g0 < 0.0, -1.0, 0.0))
                    sig = tl.sigmoid(tl.sqrt(tl.maximum(abs_g0, 1e-6)) * sign_g0)

                    kf = tl.load(key_ptr + row_ch_offs, mask=h_mask, other=0.0).to(tl.float32)
                    qf = tl.load(query_ptr + row_ch_offs, mask=h_mask, other=0.0).to(tl.float32)
                    vf = tl.load(val_ptr + m * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    dn = tl.load(dout_normed_ptr + row_ch_offs, mask=h_mask, other=0.0).to(tl.float32) * m_val

                    k_hat = kf * rstd_k
                    q_hat = qf * rstd_q
                    kn = k_hat * one_p_wk
                    qn = q_hat * one_p_wq

                    scale_kq = dg0 * inv_sqrt_h
                    dot_kq = dg0 * g0 * inv_h

                    dk = rstd_k * (scale_kq * qn * one_p_wk - k_hat * dot_kq)
                    dq = rstd_q * (scale_kq * kn * one_p_wq - q_hat * dot_kq)

                    tl.store(dkey_ptr + row_ch_offs, dk.to(dkey_ptr.dtype.element_ty), mask=h_mask)
                    tl.store(dquery_ptr + row_ch_offs, dq.to(dquery_ptr.dtype.element_ty), mask=h_mask)

                    acc_dw_k += (scale_kq * qn) * k_hat
                    acc_dw_q += (scale_kq * kn) * q_hat
                    acc_dw_c += dn * (sig * vf * rstd_c)

        part_offs = (sp * C + c) * H + h_offs
        tl.store(dw_k_part_ptr + part_offs, acc_dw_k, mask=h_mask)
        tl.store(dw_q_part_ptr + part_offs, acc_dw_q, mask=h_mask)
        tl.store(dw_c_part_ptr + part_offs, acc_dw_c, mask=h_mask)

    @triton.jit(do_not_specialize=["M"])
    def _ple_bwd_dv_kernel(
        dout_flat_ptr,
        dout_normed_ptr,
        val_ptr,
        mask_ptr,
        wc_ptr,
        g0_ptr,
        rstd_c_ptr,
        dot_conv_ptr,
        dval_ptr,
        M,
        C,
        H,
        HAS_MASK: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)

        h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < H
        row_v_offs = m * H + h_offs

        m_val = tl.load(mask_ptr + m).to(tl.float32) if HAS_MASK else 1.0

        if HAS_MASK and m_val == 0.0:
            tl.store(dval_ptr + row_v_offs, tl.zeros([BLOCK_H], dtype=dval_ptr.dtype.element_ty), mask=h_mask)
            return

        vf = tl.load(val_ptr + row_v_offs, mask=h_mask, other=0.0).to(tl.float32)
        acc_dv = tl.zeros([BLOCK_H], dtype=tl.float32)
        zero_i64 = tl.zeros((), dtype=tl.int64)

        for c in range(0, C):
            c_i64 = zero_i64 + c
            mc = m * C + c_i64
            row_ch_offs = mc * H + h_offs
            ch_offs = c_i64 * H + h_offs

            g0 = tl.load(g0_ptr + mc).to(tl.float32)
            rstd_c = tl.load(rstd_c_ptr + mc).to(tl.float32)
            dot_conv = tl.load(dot_conv_ptr + mc).to(tl.float32)

            abs_g0 = tl.abs(g0)
            sign_g0 = tl.where(g0 > 0.0, 1.0, tl.where(g0 < 0.0, -1.0, 0.0))
            sig = tl.sigmoid(tl.sqrt(tl.maximum(abs_g0, 1e-6)) * sign_g0)

            df = tl.load(dout_flat_ptr + row_ch_offs, mask=h_mask, other=0.0).to(tl.float32) * m_val
            dn = tl.load(dout_normed_ptr + row_ch_offs, mask=h_mask, other=0.0).to(tl.float32) * m_val
            wc = tl.load(wc_ptr + ch_offs, mask=h_mask, other=0.0).to(tl.float32)

            gv_hat = sig * vf * rstd_c
            dgv = df + rstd_c * (dn * (1.0 + wc) - gv_hat * dot_conv)
            acc_dv += dgv * sig

        tl.store(dval_ptr + row_v_offs, acc_dv.to(dval_ptr.dtype.element_ty), mask=h_mask)

    @triton.jit(do_not_specialize=["N_SPLITS"])
    def _ple_reduce_dw_kernel(
        dw_k_part_ptr,
        dw_q_part_ptr,
        dw_c_part_ptr,
        dw_k_ptr,
        dw_q_ptr,
        dw_c_ptr,
        C,
        H,
        N_SPLITS,
        BLOCK_H: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)

        h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < H
        ch_offs = c * H + h_offs

        acc_k = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc_q = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc_c = tl.zeros([BLOCK_H], dtype=tl.float32)
        zero_i64 = tl.zeros((), dtype=tl.int64)

        for sp in range(0, N_SPLITS):
            part_offs = ((zero_i64 + sp) * C + c) * H + h_offs
            acc_k += tl.load(dw_k_part_ptr + part_offs, mask=h_mask, other=0.0)
            acc_q += tl.load(dw_q_part_ptr + part_offs, mask=h_mask, other=0.0)
            acc_c += tl.load(dw_c_part_ptr + part_offs, mask=h_mask, other=0.0)

        tl.store(dw_k_ptr + ch_offs, acc_k.to(dw_k_ptr.dtype.element_ty), mask=h_mask)
        tl.store(dw_q_ptr + ch_offs, acc_q.to(dw_q_ptr.dtype.element_ty), mask=h_mask)
        tl.store(dw_c_ptr + ch_offs, acc_c.to(dw_c_ptr.dtype.element_ty), mask=h_mask)


class _Qwen4PleGateNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        key: torch.Tensor,
        query: torch.Tensor,
        value: torch.Tensor,
        conv_mask: torch.Tensor | None,
        norm_key_weight: torch.Tensor,
        norm_query_weight: torch.Tensor,
        norm_conv_weight: torch.Tensor,
        hc_count: int,
        hidden_size: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_c = key.contiguous()
        query_c = query.contiguous()
        value_c = value.contiguous()
        has_mask = conv_mask is not None
        mask_c = (
            (conv_mask.to(torch.uint8) if conv_mask.dtype == torch.bool else conv_mask).contiguous()
            if has_mask
            else None
        )
        wk_c = norm_key_weight.contiguous()
        wq_c = norm_query_weight.contiguous()
        wc_c = norm_conv_weight.contiguous()

        B, S, _ = key_c.shape
        M = int(B * S)
        C = int(hc_count)
        H = int(hidden_size)

        out_flat = torch.empty((B, S, C * H), device=value_c.device, dtype=value_c.dtype)
        out_normed = torch.empty((B, S, C * H), device=value_c.device, dtype=value_c.dtype)
        rstd_k = torch.empty((M, C), device=value_c.device, dtype=torch.float32)
        rstd_q = torch.empty((M, C), device=value_c.device, dtype=torch.float32)
        g0 = torch.empty((M, C), device=value_c.device, dtype=torch.float32)
        rstd_c = torch.empty((M, C), device=value_c.device, dtype=torch.float32)

        if M > 0:
            block_h = _choose_block_h(H, 256)
            with torch.autocast(device_type=key_c.device.type, enabled=False):
                _ple_fwd_kernel[(M, C)](
                    key_c,
                    query_c,
                    value_c,
                    mask_c if has_mask else key_c,
                    wk_c,
                    wq_c,
                    wc_c,
                    out_flat,
                    out_normed,
                    rstd_k,
                    rstd_q,
                    g0,
                    rstd_c,
                    M,
                    C,
                    H,
                    float(eps),
                    1.0 / float(H),
                    1.0 / math.sqrt(H),
                    HAS_MASK=has_mask,
                    BLOCK_H=block_h,
                    num_warps=4,
                    num_stages=2,
                )

        if has_mask:
            ctx.save_for_backward(key_c, query_c, value_c, wk_c, wq_c, wc_c, rstd_k, rstd_q, g0, rstd_c, mask_c)
        else:
            ctx.save_for_backward(key_c, query_c, value_c, wk_c, wq_c, wc_c, rstd_k, rstd_q, g0, rstd_c)
        ctx.has_mask = has_mask
        ctx.hc_count = C
        ctx.hidden_size = H
        ctx.eps = float(eps)
        return out_flat, out_normed

    @staticmethod
    @once_differentiable
    def backward(ctx, dout_flat: torch.Tensor, dout_normed: torch.Tensor):
        if ctx.has_mask:
            key_c, query_c, value_c, wk_c, wq_c, wc_c, rstd_k, rstd_q, g0, rstd_c, mask_c = ctx.saved_tensors
        else:
            key_c, query_c, value_c, wk_c, wq_c, wc_c, rstd_k, rstd_q, g0, rstd_c = ctx.saved_tensors
            mask_c = None

        C = ctx.hc_count
        H = ctx.hidden_size
        eps = ctx.eps
        has_mask = ctx.has_mask

        B, S, _ = key_c.shape
        M = int(B * S)

        if M == 0:
            return (
                torch.zeros_like(key_c),
                torch.zeros_like(query_c),
                torch.zeros_like(value_c),
                None,
                torch.zeros_like(wk_c),
                torch.zeros_like(wq_c),
                torch.zeros_like(wc_c),
                None,
                None,
                None,
            )

        df_c = dout_flat.contiguous()
        dn_c = dout_normed.contiguous()

        dot_conv = torch.empty((M, C), device=key_c.device, dtype=torch.float32)
        dg0 = torch.empty((M, C), device=key_c.device, dtype=torch.float32)

        dkey = torch.empty_like(key_c)
        dquery = torch.empty_like(query_c)
        dvalue = torch.empty_like(value_c)

        n_splits = min(64, M)
        rows_per_split = (M + n_splits - 1) // n_splits
        dw_k_part = torch.empty((n_splits, C * H), device=key_c.device, dtype=torch.float32)
        dw_q_part = torch.empty((n_splits, C * H), device=key_c.device, dtype=torch.float32)
        dw_c_part = torch.empty((n_splits, C * H), device=key_c.device, dtype=torch.float32)

        dw_k = torch.empty_like(wk_c)
        dw_q = torch.empty_like(wq_c)
        dw_c = torch.empty_like(wc_c)

        with torch.autocast(device_type=key_c.device.type, enabled=False):
            block_h_stats = _choose_block_h(H, 256)
            _ple_bwd_stats_kernel[(M, C)](
                df_c,
                dn_c,
                value_c,
                mask_c if has_mask else key_c,
                wc_c,
                g0,
                rstd_c,
                dot_conv,
                dg0,
                M,
                C,
                H,
                eps,
                1.0 / float(H),
                HAS_MASK=has_mask,
                BLOCK_H=block_h_stats,
                num_warps=4,
                num_stages=2,
            )

            block_h_dx = _choose_block_h(H, 128)
            _ple_bwd_dk_dq_dw_kernel[(n_splits, C, triton.cdiv(H, block_h_dx))](
                key_c,
                query_c,
                value_c,
                mask_c if has_mask else key_c,
                dn_c,
                wk_c,
                wq_c,
                rstd_k,
                rstd_q,
                g0,
                rstd_c,
                dg0,
                dkey,
                dquery,
                dw_k_part,
                dw_q_part,
                dw_c_part,
                M,
                C,
                H,
                1.0 / float(H),
                1.0 / math.sqrt(H),
                rows_per_split,
                HAS_MASK=has_mask,
                BLOCK_H=block_h_dx,
                num_warps=4,
                num_stages=2,
            )

            block_h_dv = _choose_block_h(H, 256)
            _ple_bwd_dv_kernel[(M, triton.cdiv(H, block_h_dv))](
                df_c,
                dn_c,
                value_c,
                mask_c if has_mask else key_c,
                wc_c,
                g0,
                rstd_c,
                dot_conv,
                dvalue,
                M,
                C,
                H,
                HAS_MASK=has_mask,
                BLOCK_H=block_h_dv,
                num_warps=4,
                num_stages=2,
            )

            block_h_red = _choose_block_h(H, 256)
            _ple_reduce_dw_kernel[(C, triton.cdiv(H, block_h_red))](
                dw_k_part,
                dw_q_part,
                dw_c_part,
                dw_k,
                dw_q,
                dw_c,
                C,
                H,
                n_splits,
                BLOCK_H=block_h_red,
                num_warps=4,
                num_stages=2,
            )

        return dkey, dquery, dvalue, None, dw_k, dw_q, dw_c, None, None, None


def _run_triton_qwen4_ple_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    norm_key_weight: torch.Tensor,
    norm_query_weight: torch.Tensor,
    norm_conv_weight: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    eps: float = 1e-6,
    conv_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct Triton entry point (used by CUDA dispatch and CPU ``TRITON_INTERPRET=1`` tests)."""
    return _Qwen4PleGateNormFn.apply(
        key,
        query,
        value,
        conv_mask,
        norm_key_weight,
        norm_query_weight,
        norm_conv_weight,
        int(hc_count),
        int(hidden_size),
        float(eps),
    )


def fused_qwen4_ple_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    norm_key_weight: torch.Tensor,
    norm_query_weight: torch.Tensor,
    norm_conv_weight: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    eps: float = 1e-6,
    conv_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Qwen4-Exp PLE gate + grouped RMSNorm via Triton on CUDA when enabled, else eager."""
    if not can_use_triton_qwen4_ple_gate_norm(
        key,
        query,
        value,
        norm_key_weight,
        norm_query_weight,
        norm_conv_weight,
        hc_count=hc_count,
        hidden_size=hidden_size,
        eps=eps,
        conv_mask=conv_mask,
    ):
        return eager_qwen4_ple_gate_norm(
            key,
            query,
            value,
            norm_key_weight,
            norm_query_weight,
            norm_conv_weight,
            hc_count=hc_count,
            hidden_size=hidden_size,
            eps=eps,
            conv_mask=conv_mask,
        )
    return _run_triton_qwen4_ple_gate_norm(
        key,
        query,
        value,
        norm_key_weight,
        norm_query_weight,
        norm_conv_weight,
        hc_count=hc_count,
        hidden_size=hidden_size,
        eps=eps,
        conv_mask=conv_mask,
    )
