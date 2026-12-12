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

"""Fused zero-spill Triton document-isolated composed causal CCA convolution for Zaya.

Composes Zaya's depthwise (``conv_qk_depthwise``) and grouped (``conv_qk_grouped``) causal 1-D
convolutions plus per-group folded bias in ``_cca_compose``, runs tiled forward (``_cca_fwd``),
input gradient (``_cca_bwd_x``), split-K parameter gradients (``_cca_bwd_w``), and per-group
chain-rule reduction including depthwise bias gradient (``_cca_chain``) with exact ``0.0``
cross-document bleed in both forward and backward passes.

Controlled by ``HALO_FUSED_ZAYA_CCA_CONV`` (default-on, or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out).
In ``halo.models.families.zaya``, dispatch is training-gated (``torch.is_grad_enabled()``) so
training F+B gets the full speedup while ``no_grad`` inference keeps zero regression.
"""

from __future__ import annotations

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

__all__ = [
    "eager_zaya_doc_causal_cca_conv",
    "fused_zaya_cca_conv_enabled",
    "fused_zaya_doc_causal_cca_conv",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_MAX_TRITON_GROUP_WIDTH = 128
_MAX_TRITON_KERNEL_SIZE = 16


def fused_zaya_cca_conv_enabled() -> bool:
    """Return whether the fused Triton Zaya document-isolated CCA conv kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_ZAYA_CCA_CONV", True)


def _build_doc_ids(
    batch: int,
    seq_len: int,
    device: torch.device,
    position_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build contiguous ``[B, T]`` int32 document IDs matching Zaya's boundary semantics."""
    if position_ids is not None and cu_seqlens is not None:
        raise ValueError("Pass at most one of position_ids or cu_seqlens.")
    if position_ids is not None:
        if position_ids.ndim != 2 or position_ids.shape[1] != seq_len or position_ids.shape[0] not in (1, batch):
            raise ValueError(
                f"position_ids must have shape (1, {seq_len}) or ({batch}, {seq_len}), got {tuple(position_ids.shape)}"
            )
        b = (position_ids == 0).clone()
        if seq_len > 0:
            b[:, :1] = True
        return b.cumsum(-1).to(torch.int32).expand(batch, seq_len).contiguous()
    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError(
                f"cu_seqlens must be a 1-D tensor with >= 2 elements, got shape {tuple(cu_seqlens.shape)}"
            )
        b = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
        if seq_len > 0:
            b[:, 0] = True
            starts = cu_seqlens[:-1]
            valid = starts[(starts > 0) & (starts < seq_len)].to(torch.long)
            if valid.numel() > 0:
                b[0, valid] = True
        return b.cumsum(-1).to(torch.int32).expand(batch, seq_len).contiguous()
    return torch.zeros((batch, seq_len), dtype=torch.int32, device=device)


def eager_zaya_doc_causal_cca_conv(
    qk_states: torch.Tensor,
    depthwise_weight: torch.Tensor,
    depthwise_bias: torch.Tensor | None,
    grouped_weight: torch.Tensor,
    grouped_bias: torch.Tensor | None,
    *,
    groups: int,
    position_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference matching ``halo.models.families.zaya._document_causal_cca_conv``."""
    batch, seq_len, channels = qk_states.shape
    g = int(groups)
    if g <= 0 or channels % g != 0:
        raise ValueError(f"channels ({channels}) must be divisible by positive groups ({g})")
    if batch == 0 or seq_len == 0 or channels == 0:
        out = qk_states.new_empty((batch, seq_len, channels))
        if torch.is_grad_enabled():
            terms = [
                t
                for t in (qk_states, depthwise_weight, depthwise_bias, grouped_weight, grouped_bias)
                if t is not None and t.requires_grad
            ]
            if terms:
                out = out + sum(t.reshape(-1)[:1].sum().to(qk_states.dtype) * 0 for t in terms)
        return out

    depth_k = depthwise_weight.shape[-1]
    grouped_k = grouped_weight.shape[-1]
    width = channels // g
    doc = _build_doc_ids(batch, seq_len, qk_states.device, position_ids=position_ids, cu_seqlens=cu_seqlens)

    depth_w = depthwise_weight.view(g, 1, width, depth_k)
    grouped_w = grouped_weight.view(g, width, width, grouped_k)

    out: torch.Tensor | None = None
    for shift in range(depth_k + grouped_k - 1):
        weight = sum(
            grouped_w[..., grouped_k - 1 - lag] * depth_w[..., depth_k - 1 - (shift - lag)]
            for lag in range(max(0, shift - depth_k + 1), min(shift, grouped_k - 1) + 1)
        )
        source = qk_states
        if shift:
            shifted = F.pad(qk_states, (0, 0, shift, 0))[:, :seq_len]
            same = torch.zeros((batch, seq_len), dtype=torch.bool, device=qk_states.device)
            if shift < seq_len:
                same[:, shift:] = doc[:, shift:] == doc[:, :-shift]
            source = shifted * same[..., None].to(qk_states.dtype)
        term = torch.einsum("btgi,goi->btgo", source.view(batch, seq_len, g, width), weight)
        out = term if out is None else out + term
    assert out is not None
    out = out.reshape(batch, seq_len, channels)
    if depthwise_bias is not None:
        out = out + torch.einsum("goi,gi->go", grouped_w.sum(-1), depthwise_bias.view(g, width)).reshape(-1)
    return out if grouped_bias is None else out + grouped_bias


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N", "T"])
    def _cca_fwd(
        x_ptr,
        w_ptr,
        b_ptr,
        doc_ptr,
        out_ptr,
        N,
        T,
        C: tl.constexpr,
        W: tl.constexpr,
        S: tl.constexpr,
        BT: tl.constexpr,
        BW: tl.constexpr,
        TPC: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        g = tl.program_id(1)
        cta = tl.program_id(0)
        ci = tl.arange(0, BW)
        cm = ci < W
        bias = tl.load(b_ptr + g * W + ci, mask=cm, other=0.0)
        for tile in tl.static_range(TPC):
            n0 = (cta * TPC + tile) * BT
            if n0 < N:
                n = n0 + tl.arange(0, BT)
                valid = n < N
                t = n % T
                d0 = tl.load(doc_ptr + n, mask=valid, other=-1)
                acc = tl.zeros((BT, BW), dtype=tl.float32)
                for s in tl.static_range(S):
                    m = valid & (t >= s)
                    ds = tl.load(doc_ptr + n - s, mask=m, other=-2)
                    m = m & (ds == d0)
                    xs = tl.load(
                        x_ptr + (n - s).to(tl.int64)[:, None] * C + g * W + ci[None, :],
                        mask=m[:, None] & cm[None, :],
                        other=0.0,
                    )
                    w = tl.load(
                        w_ptr + ((g * S + s) * W + ci[:, None]) * W + ci[None, :],
                        mask=cm[:, None] & cm[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    if IS_FP32:  # noqa: SIM108
                        acc = tl.dot(xs, w, acc=acc, input_precision="ieee")
                    else:
                        acc = tl.dot(xs, w, acc=acc)
                acc += bias[None, :]
                tl.store(
                    out_ptr + n.to(tl.int64)[:, None] * C + g * W + ci[None, :],
                    acc.to(out_ptr.dtype.element_ty),
                    mask=valid[:, None] & cm[None, :],
                )

    @triton.jit(do_not_specialize=["N", "T"])
    def _cca_bwd_x(
        dy_ptr,
        w_ptr,
        doc_ptr,
        dx_ptr,
        N,
        T,
        C: tl.constexpr,
        W: tl.constexpr,
        S: tl.constexpr,
        BT: tl.constexpr,
        BW: tl.constexpr,
        TPC: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        g = tl.program_id(1)
        cta = tl.program_id(0)
        ci = tl.arange(0, BW)
        cm = ci < W
        for tile in tl.static_range(TPC):
            n0 = (cta * TPC + tile) * BT
            if n0 < N:
                n = n0 + tl.arange(0, BT)
                valid = n < N
                t = n % T
                d0 = tl.load(doc_ptr + n, mask=valid, other=-1)
                acc = tl.zeros((BT, BW), dtype=tl.float32)
                for s in tl.static_range(S):
                    m = valid & (t + s < T)
                    ds = tl.load(doc_ptr + n + s, mask=m, other=-2)
                    m = m & (ds == d0)
                    dys = tl.load(
                        dy_ptr + (n + s).to(tl.int64)[:, None] * C + g * W + ci[None, :],
                        mask=m[:, None] & cm[None, :],
                        other=0.0,
                    )
                    wt = tl.load(
                        w_ptr + ((g * S + s) * W + ci[None, :]) * W + ci[:, None],
                        mask=cm[:, None] & cm[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    if IS_FP32:  # noqa: SIM108
                        acc = tl.dot(dys, wt, acc=acc, input_precision="ieee")
                    else:
                        acc = tl.dot(dys, wt, acc=acc)
                tl.store(
                    dx_ptr + n.to(tl.int64)[:, None] * C + g * W + ci[None, :],
                    acc.to(dx_ptr.dtype.element_ty),
                    mask=valid[:, None] & cm[None, :],
                )

    @triton.jit(do_not_specialize=["N", "T", "TPC"])
    def _cca_bwd_w(
        x_ptr,
        dy_ptr,
        doc_ptr,
        pw_ptr,
        pb_ptr,
        N,
        T,
        C: tl.constexpr,
        W: tl.constexpr,
        G,
        S,
        TPC,
        BT: tl.constexpr,
        BW: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        ch = tl.program_id(0)
        g = tl.program_id(1)
        s = tl.program_id(2)
        ci = tl.arange(0, BW)
        cm = ci < W
        acc = tl.zeros((BW, BW), dtype=tl.float32)
        bacc = tl.zeros((BW,), dtype=tl.float32)
        for k in range(TPC):
            n = (ch * TPC + k) * BT + tl.arange(0, BT)
            valid = n < N
            t = n % T
            d0 = tl.load(doc_ptr + n, mask=valid, other=-1)
            m = valid & (t >= s)
            ds = tl.load(doc_ptr + n - s, mask=m, other=-2)
            m = m & (ds == d0)
            xt = tl.load(
                x_ptr + (n - s).to(tl.int64)[None, :] * C + g * W + ci[:, None],
                mask=m[None, :] & cm[:, None],
                other=0.0,
            )
            dy = tl.load(
                dy_ptr + n.to(tl.int64)[:, None] * C + g * W + ci[None, :],
                mask=valid[:, None] & cm[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            if IS_FP32:  # noqa: SIM108
                acc = tl.dot(xt, dy, acc=acc, input_precision="ieee")
            else:
                acc = tl.dot(xt, dy, acc=acc)
            if s == 0:
                bacc += tl.sum(dy.to(tl.float32), axis=0)
        tl.store(
            pw_ptr + (((ch * G + g) * S + s) * W + ci[:, None]) * W + ci[None, :],
            acc,
            mask=cm[:, None] & cm[None, :],
        )
        if s == 0:
            tl.store(pb_ptr + (ch * G + g) * W + ci, bacc, mask=cm)

    @triton.jit
    def _cca_compose(
        dw_ptr,
        gw_ptr,
        db_ptr,
        gb_ptr,
        wc_ptr,
        bias_ptr,
        W: tl.constexpr,
        KD: tl.constexpr,
        KG: tl.constexpr,
        S: tl.constexpr,
        BW: tl.constexpr,
    ):
        # wc[g, s, i, o] = sum_lag gw[g, o, i, KG-1-lag] * dw[g, i, KD-1-(s-lag)]
        # with per-op rounding in the activation dtype.
        # Also folds bias[g, o] = sum_i (sum_lag gw[g, o, i, lag]) * db[g, i] + gb[g, o].
        g = tl.program_id(0)
        ci = tl.arange(0, BW)
        cm = ci < W
        m2 = cm[:, None] & cm[None, :]
        for s in tl.static_range(S):
            acc = tl.zeros((BW, BW), dtype=tl.float32)
            for lag in tl.static_range(KG):
                if s - lag >= 0:  # noqa: SIM102
                    if s - lag < KD:
                        gwt = (
                            tl.load(
                                gw_ptr + ((g * W + ci[None, :]) * W + ci[:, None]) * KG + (KG - 1 - lag),
                                mask=m2,
                                other=0.0,
                            )
                            .to(wc_ptr.dtype.element_ty)
                            .to(tl.float32)
                        )
                        dwv = (
                            tl.load(
                                dw_ptr + (g * W + ci) * KD + (KD - 1 - (s - lag)),
                                mask=cm,
                                other=0.0,
                            )
                            .to(wc_ptr.dtype.element_ty)
                            .to(tl.float32)
                        )
                        prod = (gwt * dwv[:, None]).to(wc_ptr.dtype.element_ty).to(tl.float32)
                        acc = (acc + prod).to(wc_ptr.dtype.element_ty).to(tl.float32)
            tl.store(
                wc_ptr + ((g * S + s) * W + ci[:, None]) * W + ci[None, :],
                acc.to(wc_ptr.dtype.element_ty),
                mask=m2,
            )
        gw_sum = tl.zeros((BW, BW), dtype=tl.float32)
        for lag in tl.static_range(KG):
            gwt = (
                tl.load(
                    gw_ptr + ((g * W + ci[None, :]) * W + ci[:, None]) * KG + lag,
                    mask=m2,
                    other=0.0,
                )
                .to(wc_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            gw_sum += gwt
        gw_sum = gw_sum.to(wc_ptr.dtype.element_ty).to(tl.float32)
        dbv = tl.load(db_ptr + g * W + ci, mask=cm, other=0.0).to(wc_ptr.dtype.element_ty).to(tl.float32)
        fold = tl.sum(gw_sum * dbv[:, None], axis=0).to(wc_ptr.dtype.element_ty).to(tl.float32)
        gbv = tl.load(gb_ptr + g * W + ci, mask=cm, other=0.0).to(tl.float32)
        tl.store(bias_ptr + g * W + ci, fold + gbv, mask=cm)

    @triton.jit
    def _cca_chain(
        d_ptr,
        dw_ptr,
        gw_ptr,
        dB_ptr,
        db_ptr,
        agw_ptr,
        adw_ptr,
        adb_ptr,
        q_ptr,
        W: tl.constexpr,
        KD: tl.constexpr,
        KG: tl.constexpr,
        S: tl.constexpr,
        BW: tl.constexpr,
    ):
        # d: [G, S, W_in, W_out] fp32, rounded through q_ptr's dtype on load.
        g = tl.program_id(0)
        ci = tl.arange(0, BW)
        cm = ci < W
        m2 = cm[:, None] & cm[None, :]
        dBv = tl.load(dB_ptr + g * W + ci, mask=cm, other=0.0)
        dbv = tl.load(db_ptr + g * W + ci, mask=cm, other=0.0).to(tl.float32)
        for kg in tl.static_range(KG):
            acc = tl.zeros((BW, BW), dtype=tl.float32)
            for j in tl.static_range(KD):
                d = (
                    tl.load(
                        d_ptr + ((g * S + (KG - 1 - kg) + j) * W + ci[:, None]) * W + ci[None, :],
                        mask=m2,
                        other=0.0,
                    )
                    .to(q_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                dwv = tl.load(
                    dw_ptr + (g * W + ci) * KD + (KD - 1 - j),
                    mask=cm,
                    other=0.0,
                ).to(tl.float32)
                acc += d * dwv[:, None]
            acc += dbv[:, None] * dBv[None, :]
            tl.store(
                agw_ptr + ((g * W + ci[None, :]) * W + ci[:, None]) * KG + kg,
                acc,
                mask=m2,
            )
        for kd in tl.static_range(KD):
            vec = tl.zeros((BW,), dtype=tl.float32)
            for lag in tl.static_range(KG):
                d = (
                    tl.load(
                        d_ptr + ((g * S + lag + (KD - 1 - kd)) * W + ci[:, None]) * W + ci[None, :],
                        mask=m2,
                        other=0.0,
                    )
                    .to(q_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                gwt = tl.load(
                    gw_ptr + ((g * W + ci[None, :]) * W + ci[:, None]) * KG + (KG - 1 - lag),
                    mask=m2,
                    other=0.0,
                ).to(tl.float32)
                vec += tl.sum(d * gwt, axis=1)
            tl.store(adw_ptr + (g * W + ci) * KD + kd, vec, mask=cm)
        gws = tl.zeros((BW, BW), dtype=tl.float32)
        for lag in tl.static_range(KG):
            gwt = (
                tl.load(
                    gw_ptr + ((g * W + ci[None, :]) * W + ci[:, None]) * KG + lag,
                    mask=m2,
                    other=0.0,
                )
                .to(q_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            gws += gwt
        gws = gws.to(q_ptr.dtype.element_ty).to(tl.float32)
        gdb = tl.sum(gws * dBv[None, :], axis=1)
        tl.store(adb_ptr + g * W + ci, gdb, mask=cm)

    def _tiles(width: int) -> tuple[int, int, int]:
        bw = max(16, triton.next_power_of_2(width))
        return 128, bw, 8

    class _ZayaCCAConvFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            dw: torch.Tensor,
            db: torch.Tensor | None,
            gw: torch.Tensor,
            gb: torch.Tensor | None,
            doc: torch.Tensor,
            groups: int,
        ) -> torch.Tensor:
            with torch.autocast(x.device.type, enabled=False):
                b, t, c = x.shape
                g = int(groups)
                w, kd, kg = c // g, dw.shape[-1], gw.shape[-1]
                s_total = kd + kg - 1
                x_c = x.contiguous()
                dw_c = dw.contiguous()
                gw_c = gw.contiguous()
                dt = x_c.dtype
                is_fp32 = dt == torch.float32

                has_db = db is not None
                has_gb = gb is not None
                db_c = db.contiguous() if has_db else torch.zeros(c, device=x_c.device, dtype=dt)
                gb_c = gb.contiguous() if has_gb else torch.zeros(c, device=x_c.device, dtype=dt)

                bt, bw, nw = _tiles(w)
                wc = torch.empty((g, s_total, w, w), device=x_c.device, dtype=dt)
                bias = torch.empty((c,), device=x_c.device, dtype=torch.float32)
                _cca_compose[(g,)](
                    dw_c,
                    gw_c,
                    db_c,
                    gb_c,
                    wc,
                    bias,
                    W=w,
                    KD=kd,
                    KG=kg,
                    S=s_total,
                    BW=bw,
                    num_warps=8,
                )

                out = torch.empty_like(x_c)
                n_total = b * t
                ntiles = triton.cdiv(n_total, bt)
                tpc = 4 if ntiles >= 16 else 1
                _cca_fwd[(triton.cdiv(ntiles, tpc), g)](
                    x_c,
                    wc,
                    bias,
                    doc,
                    out,
                    n_total,
                    t,
                    c,
                    w,
                    S=s_total,
                    BT=bt,
                    BW=bw,
                    TPC=tpc,
                    IS_FP32=is_fp32,
                    num_warps=nw,
                    num_stages=3,
                )

            if any(ctx.needs_input_grad[:5]):
                ctx.save_for_backward(x_c, dw_c, db_c, gw_c, gb_c, doc, wc)
                ctx.groups = g
                ctx.is_fp32 = is_fp32
                ctx.has_db = has_db
                ctx.has_gb = has_gb
                ctx.db_shape = tuple(db.shape) if has_db else None
                ctx.gb_shape = tuple(gb.shape) if has_gb else None
            return out

        @staticmethod
        @once_differentiable
        def backward(ctx, dy: torch.Tensor):
            x, dw, db, gw, gb, doc, wc = ctx.saved_tensors
            g = ctx.groups
            is_fp32 = ctx.is_fp32
            has_db = ctx.has_db
            has_gb = ctx.has_gb
            b, t, c = x.shape
            w, kd, kg = c // g, dw.shape[-1], gw.shape[-1]
            s_total = kd + kg - 1
            n_total = b * t
            dt = x.dtype
            need = ctx.needs_input_grad
            dx = g_dw = g_db = g_gw = g_gb = None

            with torch.autocast(x.device.type, enabled=False):
                dy_c = dy.to(dt).contiguous()
                bt, bw, nw = _tiles(w)
                ntiles = triton.cdiv(n_total, bt)
                tpc = 4 if ntiles >= 16 else 1

                if need[0]:
                    dx = torch.empty_like(x)
                    _cca_bwd_x[(triton.cdiv(ntiles, tpc), g)](
                        dy_c,
                        wc,
                        doc,
                        dx,
                        n_total,
                        t,
                        c,
                        w,
                        S=s_total,
                        BT=bt,
                        BW=bw,
                        TPC=tpc,
                        IS_FP32=is_fp32,
                        num_warps=nw,
                        num_stages=3,
                    )

                if any(need[1:5]):
                    nch = max(1, min(ntiles, max(1, 256 // (g * s_total))))
                    tpc_w = triton.cdiv(ntiles, nch)
                    pw = torch.empty((nch, g, s_total, w, w), device=x.device, dtype=torch.float32)
                    pb = torch.empty((nch, g, w), device=x.device, dtype=torch.float32)
                    _cca_bwd_w[(nch, g, s_total)](
                        x,
                        dy_c,
                        doc,
                        pw,
                        pb,
                        n_total,
                        t,
                        c,
                        w,
                        g,
                        s_total,
                        tpc_w,
                        BT=bt,
                        BW=bw,
                        IS_FP32=is_fp32,
                        num_warps=nw,
                        num_stages=3,
                    )
                    # Match reference activation-dtype intermediate rounding on depthwise_bias grad.
                    d_bias = pb.sum(0).to(dt).float().contiguous()
                    dsum = pw.sum(0)
                    a_gw = torch.empty((g, w, w, kg), device=x.device, dtype=torch.float32)
                    a_dw = torch.empty((g, w, kd), device=x.device, dtype=torch.float32)
                    a_db = torch.empty((g, w), device=x.device, dtype=torch.float32)
                    _cca_chain[(g,)](
                        dsum,
                        dw,
                        gw,
                        d_bias,
                        db,
                        a_gw,
                        a_dw,
                        a_db,
                        wc,
                        W=w,
                        KD=kd,
                        KG=kg,
                        S=s_total,
                        BW=bw,
                        num_warps=8,
                    )
                    if need[1]:
                        g_dw = a_dw.reshape(dw.shape).to(dw.dtype)
                    if need[2] and has_db:
                        g_db = a_db.reshape(ctx.db_shape).to(db.dtype)
                    if need[3]:
                        g_gw = a_gw.reshape(gw.shape).to(gw.dtype)
                    if need[4] and has_gb:
                        g_gb = d_bias.reshape(ctx.gb_shape).to(gb.dtype)

            return dx, g_dw, g_db, g_gw, g_gb, None, None


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and (type(t) is torch.Tensor or (type(t) is torch.nn.Parameter and type(t.data) is torch.Tensor))


def _can_use_triton_zaya_cca_conv(
    qk_states: torch.Tensor,
    depthwise_weight: torch.Tensor,
    depthwise_bias: torch.Tensor | None,
    grouped_weight: torch.Tensor,
    grouped_bias: torch.Tensor | None,
    groups: int,
    position_ids: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
) -> bool:
    if not (
        _HAS_TRITON
        and fused_zaya_cca_conv_enabled()
        and not torch.compiler.is_compiling()
        and _is_plain_cuda_tensor(qk_states)
        and qk_states.ndim == 3
        and qk_states.numel() > 0
        and qk_states.dtype in _TRITON_DTYPES
        and _is_plain_cuda_tensor(depthwise_weight)
        and _is_plain_cuda_tensor(grouped_weight)
        and depthwise_weight.device == qk_states.device
        and grouped_weight.device == qk_states.device
        and depthwise_weight.dtype == qk_states.dtype
        and grouped_weight.dtype == qk_states.dtype
    ):
        return False
    b, t, c = qk_states.shape
    g = int(groups)
    if g <= 0 or c % g != 0:
        return False
    w = c // g
    if not (1 <= w <= _MAX_TRITON_GROUP_WIDTH):
        return False
    if depthwise_weight.ndim != 3 or depthwise_weight.shape[0] != c or depthwise_weight.shape[1] != 1:
        return False
    if grouped_weight.ndim != 3 or grouped_weight.shape[0] != c or grouped_weight.shape[1] != w:
        return False
    kd, kg = depthwise_weight.shape[2], grouped_weight.shape[2]
    if not (1 <= kd <= _MAX_TRITON_KERNEL_SIZE and 1 <= kg <= _MAX_TRITON_KERNEL_SIZE):
        return False
    if depthwise_bias is not None and (
        not _is_plain_cuda_tensor(depthwise_bias)
        or depthwise_bias.device != qk_states.device
        or depthwise_bias.dtype != qk_states.dtype
        or depthwise_bias.shape != (c,)
    ):
        return False
    if grouped_bias is not None and (
        not _is_plain_cuda_tensor(grouped_bias)
        or grouped_bias.device != qk_states.device
        or grouped_bias.dtype != qk_states.dtype
        or grouped_bias.shape != (c,)
    ):
        return False
    if position_ids is not None and cu_seqlens is not None:
        return False
    if position_ids is not None and (
        not _is_plain_cuda_tensor(position_ids)
        or position_ids.device != qk_states.device
        or position_ids.ndim != 2
        or position_ids.shape[1] != t
        or position_ids.shape[0] not in (1, b)
    ):
        return False
    return cu_seqlens is None or (
        _is_plain_cuda_tensor(cu_seqlens)
        and cu_seqlens.device == qk_states.device
        and cu_seqlens.ndim == 1
        and cu_seqlens.numel() >= 2
    )


def fused_zaya_doc_causal_cca_conv(
    qk_states: torch.Tensor,
    depthwise_weight: torch.Tensor,
    depthwise_bias: torch.Tensor | None,
    grouped_weight: torch.Tensor,
    grouped_bias: torch.Tensor | None,
    *,
    groups: int,
    position_ids: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Document-isolated composed depthwise+grouped causal CCA convolution with fused Triton F+B on CUDA."""
    if not _can_use_triton_zaya_cca_conv(
        qk_states,
        depthwise_weight,
        depthwise_bias,
        grouped_weight,
        grouped_bias,
        groups,
        position_ids,
        cu_seqlens,
    ):
        return eager_zaya_doc_causal_cca_conv(
            qk_states,
            depthwise_weight,
            depthwise_bias,
            grouped_weight,
            grouped_bias,
            groups=groups,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
        )
    b, t, _ = qk_states.shape
    doc = _build_doc_ids(b, t, qk_states.device, position_ids=position_ids, cu_seqlens=cu_seqlens)
    return _ZayaCCAConvFn.apply(
        qk_states,
        depthwise_weight,
        depthwise_bias,
        grouped_weight,
        grouped_bias,
        doc,
        int(groups),
    )
