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

"""Fused zero-spill Triton Inkling-2 MoE softcapped SwiGLU + grouped/gather GEMM kernel (full F+B),
default-on via ``HALO_FUSED_MOE_SWIGLU`` (set ``=0`` or ``HALO_FUSED_ALL_PROMOTED=0`` to opt out)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.hardware import supports_grouped_mm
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
    "eager_inkling2_moe_swiglu",
    "fused_inkling2_moe_swiglu",
    "fused_moe_swiglu_enabled",
]

_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_GM_BM, _GM_BN, _GM_BK = 32, 64, 64
_DEC_BM, _DEC_BK = 16, 128


def fused_moe_swiglu_enabled() -> bool:
    """Return whether the fused Triton Inkling-2 MoE SwiGLU kernel is enabled."""
    return fused_kernel_enabled("HALO_FUSED_MOE_SWIGLU", True)


def eager_inkling2_moe_swiglu(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> torch.Tensor:
    """Exact fp32-accumulated reference matching ``Inkling2Experts.forward``."""
    num_experts = gate_up_proj.shape[0]
    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index.to(torch.long), num_classes=num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx in expert_hit:
        e = expert_idx[0]
        if e == num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[e])
        current_state = hidden_states[token_idx]
        gu = F.linear(current_state, gate_up_proj[e])
        gate, up = gu.chunk(2, dim=-1)
        gf, uf = gate.float(), up.float()
        act = (
            (torch.tanh(gf / gate_softcap) * gate_softcap)
            * torch.sigmoid(gf)
            * (torch.tanh(uf / up_softcap) * up_softcap)
        ).to(gate.dtype)
        current_hidden_states = F.linear(act, down_proj[e])
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

    return final_hidden_states.to(hidden_states.dtype)


def _can_use_triton_moe_swiglu(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> bool:
    if not (
        _HAS_TRITON
        and fused_moe_swiglu_enabled()
        and not torch.compiler.is_compiling()
        and hidden_states.is_cuda
        and top_k_index.is_cuda
        and top_k_weights.is_cuda
        and gate_up_proj.is_cuda
        and down_proj.is_cuda
        and hidden_states.device
        == top_k_index.device
        == top_k_weights.device
        == gate_up_proj.device
        == down_proj.device
        and hidden_states.ndim == 2
        and top_k_index.ndim == 2
        and top_k_weights.ndim == 2
        and gate_up_proj.ndim == 3
        and down_proj.ndim == 3
    ):
        return False
    M, H = hidden_states.shape
    K = top_k_index.shape[1]
    E = gate_up_proj.shape[0]
    INTER = down_proj.shape[2]
    return (
        M > 0
        and H > 0
        and K > 0
        and E > 0
        and INTER > 0
        and top_k_index.shape == (M, K)
        and top_k_weights.shape == (M, K)
        and gate_up_proj.shape == (E, 2 * INTER, H)
        and down_proj.shape == (E, H, INTER)
        and hidden_states.dtype in _TRITON_DTYPES
        and gate_up_proj.dtype == hidden_states.dtype
        and down_proj.dtype == hidden_states.dtype
        and top_k_weights.dtype in _TRITON_DTYPES
        and math.isfinite(gate_softcap)
        and gate_softcap > 0.0
        and math.isfinite(up_softcap)
        and up_softcap > 0.0
    )


if _HAS_TRITON:

    @triton.jit
    def _tanh(x):
        e = tl.exp(-2.0 * tl.abs(x))
        t = (1.0 - e) / (1.0 + e)
        return tl.where(x < 0, -t, t)

    # -------------------------------------------------------------------------
    # Decode kernels (small M, no grad, bf16): expert-grouped tensor-core tiles
    # -------------------------------------------------------------------------
    @triton.jit
    def _decode_gate_up_swiglu_kernel(
        x_ptr,
        tok_ptr,
        gup_ptr,
        act_ptr,
        ts_ptr,
        te_ptr,
        tx_ptr,
        H,
        INTER,
        gate_cap,
        up_cap,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        s0 = tl.load(ts_ptr + pid_t).to(tl.int64)
        s1 = tl.load(te_ptr + pid_t).to(tl.int64)
        e = tl.load(tx_ptr + pid_t).to(tl.int64)
        offs_m = s0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < s1
        tok = tl.load(tok_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        w_base = gup_ptr + e * (2 * INTER) * H
        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, H, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < H
            a = tl.load(
                x_ptr + tok[:, None] * H + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            wm = mask_k[:, None] & mask_n[None, :]
            wg = tl.load(w_base + offs_n[None, :] * H + offs_k[:, None], mask=wm, other=0.0)
            wu = tl.load(w_base + (offs_n[None, :] + INTER) * H + offs_k[:, None], mask=wm, other=0.0)
            acc_g = tl.dot(a, wg, acc_g)
            acc_u = tl.dot(a, wu, acc_u)
        g = acc_g.to(act_ptr.dtype.element_ty).to(tl.float32)
        u = acc_u.to(act_ptr.dtype.element_ty).to(tl.float32)
        sg = 1.0 / (1.0 + tl.exp(-g))
        act = (_tanh(g / gate_cap) * gate_cap) * sg * (_tanh(u / up_cap) * up_cap)
        tl.store(
            act_ptr + offs_m[:, None] * INTER + offs_n[None, :],
            act.to(act_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _decode_down_kernel(
        act_ptr,
        dn_ptr,
        down_ptr,
        ts_ptr,
        te_ptr,
        tx_ptr,
        H,
        INTER,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        s0 = tl.load(ts_ptr + pid_t).to(tl.int64)
        s1 = tl.load(te_ptr + pid_t).to(tl.int64)
        e = tl.load(tx_ptr + pid_t).to(tl.int64)
        offs_m = s0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < s1
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < H
        w_base = dn_ptr + e * H * INTER
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, INTER, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < INTER
            a = tl.load(
                act_ptr + offs_m[:, None] * INTER + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w = tl.load(
                w_base + offs_n[None, :] * INTER + offs_k[:, None],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc = tl.dot(a, w, acc)
        tl.store(
            down_ptr + offs_m[:, None] * H + offs_n[None, :],
            acc.to(down_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    # -------------------------------------------------------------------------
    # Prefill / training kernels
    # -------------------------------------------------------------------------
    @triton.jit
    def _gather_tokens_kernel(x_ptr, tok_ptr, out_ptr, H, BLOCK_H: tl.constexpr):
        p = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        tok = tl.load(tok_ptr + p).to(tl.int64)
        v = tl.load(x_ptr + tok * H + offs, mask=mask)
        tl.store(out_ptr + p * H + offs, v, mask=mask)

    @triton.jit
    def _softcapped_swiglu_fwd_kernel(gu_ptr, act_ptr, INTER, gate_cap, up_cap, BLOCK: tl.constexpr):
        p = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < INTER
        base = gu_ptr + p * (2 * INTER)
        g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        sg = 1.0 / (1.0 + tl.exp(-g))
        a = (_tanh(g / gate_cap) * gate_cap) * sg * (_tanh(u / up_cap) * up_cap)
        tl.store(act_ptr + p * INTER + offs, a.to(act_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _softcapped_swiglu_bwd_kernel(gu_ptr, dact_ptr, dgu_ptr, INTER, gate_cap, up_cap, BLOCK: tl.constexpr):
        p = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < INTER
        base = gu_ptr + p * (2 * INTER)
        g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        da = tl.load(dact_ptr + p * INTER + offs, mask=mask, other=0.0).to(tl.float32)
        sg = 1.0 / (1.0 + tl.exp(-g))
        tg = _tanh(g / gate_cap)
        tu = _tanh(u / up_cap)
        gcap = tg * gate_cap
        ucap = tu * up_cap
        dg = da * ((1.0 - tg * tg) * sg + gcap * sg * (1.0 - sg)) * ucap
        du = da * (gcap * sg) * (1.0 - tu * tu)
        obase = dgu_ptr + p * (2 * INTER)
        tl.store(obase + offs, dg.to(dgu_ptr.dtype.element_ty), mask=mask)
        tl.store(obase + INTER + offs, du.to(dgu_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _weighted_unpermute_fwd_kernel(down_ptr, inv_ptr, w_ptr, out_ptr, H, K, BLOCK_H: tl.constexpr):
        m = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in range(K):
            slot = tl.load(inv_ptr + m * K + k).to(tl.int64)
            wt = tl.load(w_ptr + m * K + k).to(tl.float32)
            d = tl.load(down_ptr + slot * H + offs, mask=mask, other=0.0).to(tl.float32)
            acc += d * wt
        tl.store(out_ptr + m * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _weighted_unpermute_bwd_kernel(
        gout_ptr, down_ptr, w_ptr, order_ptr, ddown_ptr, dw_ptr, H, K, BLOCK_H: tl.constexpr
    ):
        p = tl.program_id(0).to(tl.int64)
        flat = tl.load(order_ptr + p).to(tl.int64)
        tok = flat // K
        wt = tl.load(w_ptr + flat).to(tl.float32)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            g = tl.load(gout_ptr + tok * H + offs, mask=mask, other=0.0).to(tl.float32)
            d = tl.load(down_ptr + p * H + offs, mask=mask, other=0.0).to(tl.float32)
            acc += g * d
            tl.store(ddown_ptr + p * H + offs, (g * wt).to(ddown_ptr.dtype.element_ty), mask=mask)
        tl.store(dw_ptr + flat, tl.sum(acc, axis=0))

    @triton.jit
    def _scatter_tokens_bwd_kernel(dx_ptr, inv_ptr, out_ptr, H, K, BLOCK_H: tl.constexpr):
        m = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in range(K):
            slot = tl.load(inv_ptr + m * K + k).to(tl.int64)
            acc += tl.load(dx_ptr + slot * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + m * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # Triton grouped GEMM kernels (used when F.grouped_mm does not apply)
    # -------------------------------------------------------------------------
    @triton.jit
    def _grouped_mm_kernel(
        a_ptr,
        w_ptr,
        out_ptr,
        ts_ptr,
        te_ptr,
        tx_ptr,
        KD,
        N,
        w_se,
        w_sk,
        w_sn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        s0 = tl.load(ts_ptr + pid_t).to(tl.int64)
        s1 = tl.load(te_ptr + pid_t).to(tl.int64)
        e = tl.load(tx_ptr + pid_t).to(tl.int64)
        offs_m = s0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < s1
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        w_base = w_ptr + e * w_se
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, KD, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < KD
            a = tl.load(
                a_ptr + offs_m[:, None] * KD + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                w_base + offs_k[:, None] * w_sk + offs_n[None, :] * w_sn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(a, w, input_precision="ieee")
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _grouped_outer_kernel(
        g_ptr,
        x_ptr,
        out_ptr,
        starts_ptr,
        ends_ptr,
        N,
        KD,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.program_id(2) * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < KD
        start = tl.load(starts_ptr + e)
        end = tl.load(ends_ptr + e)
        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        for s0 in range(start, end, BLOCK_S):
            offs_s = (s0 + tl.arange(0, BLOCK_S)).to(tl.int64)
            mask_s = offs_s < end
            g = tl.load(
                g_ptr + offs_s[None, :] * N + offs_n[:, None],
                mask=mask_n[:, None] & mask_s[None, :],
                other=0.0,
            ).to(tl.float32)
            x = tl.load(
                x_ptr + offs_s[:, None] * KD + offs_k[None, :],
                mask=mask_s[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(g, x, input_precision="ieee")
        tl.store(
            out_ptr + (e * N + offs_n[:, None]) * KD + offs_k[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_k[None, :],
        )


def _build_tiles(
    counts: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    block_m: int,
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
    E = counts.numel()
    dev = counts.device
    ntile = (counts + (block_m - 1)) // block_m
    T = int(ntile.sum().item())
    tile_e = torch.repeat_interleave(torch.arange(E, device=dev), ntile)
    first = torch.cumsum(ntile, 0) - ntile
    within = torch.arange(T, device=dev) - first[tile_e]
    t_start = starts[tile_e] + within * block_m
    t_end = torch.minimum(t_start + block_m, ends[tile_e])
    return T, t_start.contiguous(), t_end.contiguous(), tile_e.contiguous()


def _triton_grouped_mm(
    a: torch.Tensor,
    w: torch.Tensor,
    tiles: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor],
    N: int,
    KD: int,
    w_se: int,
    w_sk: int,
    w_sn: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    S = a.shape[0]
    out = torch.empty((S, N), device=a.device, dtype=out_dtype)
    T, ts, te, tx = tiles
    if T > 0:
        grid = (T, triton.cdiv(N, _GM_BN))
        _grouped_mm_kernel[grid](
            a,
            w,
            out,
            ts,
            te,
            tx,
            KD,
            N,
            w_se,
            w_sk,
            w_sn,
            BLOCK_M=_GM_BM,
            BLOCK_N=_GM_BN,
            BLOCK_K=_GM_BK,
            num_warps=4,
        )
    return out


def _triton_grouped_outer(
    g: torch.Tensor,
    x: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    E: int,
    N: int,
    KD: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.empty((E, N, KD), device=g.device, dtype=out_dtype)
    grid = (E, triton.cdiv(N, 64), triton.cdiv(KD, 64))
    _grouped_outer_kernel[grid](
        g,
        x,
        out,
        starts,
        ends,
        N,
        KD,
        BLOCK_N=64,
        BLOCK_K=64,
        BLOCK_S=32,
        num_warps=4,
    )
    return out


def _row_block(n: int) -> int:
    return 512 if n >= 512 else max(16, triton.next_power_of_2(n))


class _MoESwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            M, H = hidden_states.shape
            K = top_k_index.shape[1]
            E = gate_up_proj.shape[0]
            INTER = down_proj.shape[2]
            S = M * K
            dtype = hidden_states.dtype
            dev = hidden_states.device

            x = hidden_states.contiguous()
            gup = gate_up_proj.contiguous()
            dn = down_proj.contiguous()
            flat_e = top_k_index.reshape(-1).to(torch.int64)
            flat_w = top_k_weights.reshape(-1).float().contiguous()

            order = torch.argsort(flat_e, stable=True).contiguous()
            sorted_e = flat_e[order]
            tok_ids = (order // K).contiguous()
            counts = torch.bincount(sorted_e, minlength=E)
            ends64 = torch.cumsum(counts, dim=0)
            offs = ends64.to(torch.int32)
            starts64 = ends64 - counts
            inv = torch.empty_like(order)
            inv[order] = torch.arange(S, device=dev, dtype=order.dtype)

            use_gmm = (
                hasattr(F, "grouped_mm")
                and x.is_cuda
                and dtype in (torch.bfloat16, torch.float16)
                and supports_grouped_mm()
                and (H % 8 == 0)
                and (INTER % 8 == 0)
            )
            mid_dtype = dtype if use_gmm else torch.float32
            tiles = None if use_gmm else _build_tiles(counts, starts64, ends64, _GM_BM)

            BH = _row_block(H)
            BI = _row_block(INTER)

            x_sorted = torch.empty((S, H), device=dev, dtype=dtype)
            _gather_tokens_kernel[(S, triton.cdiv(H, BH))](x, tok_ids, x_sorted, H, BLOCK_H=BH, num_warps=4)

            if use_gmm:
                gu = F.grouped_mm(x_sorted, gup.transpose(1, 2), offs=offs).contiguous()
            else:
                assert tiles is not None
                gu = _triton_grouped_mm(x_sorted, gup, tiles, 2 * INTER, H, 2 * INTER * H, 1, H, mid_dtype)

            act = torch.empty((S, INTER), device=dev, dtype=dtype)
            _softcapped_swiglu_fwd_kernel[(S, triton.cdiv(INTER, BI))](
                gu, act, INTER, gate_cap, up_cap, BLOCK=BI, num_warps=4
            )

            if use_gmm:
                down = F.grouped_mm(act, dn.transpose(1, 2), offs=offs).contiguous()
            else:
                assert tiles is not None
                down = _triton_grouped_mm(act, dn, tiles, H, INTER, H * INTER, 1, INTER, mid_dtype)

            out = torch.empty((M, H), device=dev, dtype=dtype)
            _weighted_unpermute_fwd_kernel[(M, triton.cdiv(H, BH))](
                down, inv, flat_w, out, H, K, BLOCK_H=BH, num_warps=4
            )

        if any(ctx.needs_input_grad[:5]):
            ctx.save_for_backward(x_sorted, gu, act, down, gate_up_proj, down_proj)
            ctx.order = order
            ctx.inv = inv
            ctx.offs = offs
            ctx.starts32 = starts64.to(torch.int32).contiguous()
            ctx.ends32 = offs.contiguous()
            ctx.tiles = tiles
            ctx.flat_w = flat_w
            ctx.top_k_weights_dtype = top_k_weights.dtype
            ctx.use_gmm = use_gmm
            ctx.mid_dtype = mid_dtype
            ctx.dims = (M, H, K, E, INTER)
            ctx.caps = (gate_cap, up_cap)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g_out: torch.Tensor):
        need_x, _, need_w, need_gup, need_dn, _, _ = ctx.needs_input_grad
        if not (need_x or need_w or need_gup or need_dn):
            return None, None, None, None, None, None, None

        x_sorted, gu, act, down, gate_up_proj, down_proj = ctx.saved_tensors
        M, H, K, E, INTER = ctx.dims
        S = M * K
        gate_cap, up_cap = ctx.caps
        offs, tiles, use_gmm, mid_dtype = ctx.offs, ctx.tiles, ctx.use_gmm, ctx.mid_dtype
        dtype = x_sorted.dtype
        dev = x_sorted.device

        with torch.autocast(device_type=dev.type, enabled=False):
            gup = gate_up_proj.contiguous()
            dn = down_proj.contiguous()
            g_out_c = g_out.contiguous()

            BH = _row_block(H)
            BI = _row_block(INTER)

            d_down = torch.empty((S, H), device=dev, dtype=mid_dtype)
            d_w = torch.empty((S,), device=dev, dtype=torch.float32)
            _weighted_unpermute_bwd_kernel[(S,)](
                g_out_c, down, ctx.flat_w, ctx.order, d_down, d_w, H, K, BLOCK_H=BH, num_warps=4
            )

            d_dn = None
            if need_dn:
                if use_gmm:
                    d_dn = F.grouped_mm(d_down.t(), act, offs=offs)
                else:
                    d_dn = _triton_grouped_outer(d_down, act, ctx.starts32, ctx.ends32, E, H, INTER, dn.dtype)

            d_gup = None
            d_hidden = None
            if need_x or need_gup:
                if use_gmm:
                    d_act = F.grouped_mm(d_down, dn, offs=offs).contiguous()
                else:
                    assert tiles is not None
                    d_act = _triton_grouped_mm(d_down, dn, tiles, INTER, H, H * INTER, INTER, 1, dtype)

                d_gu = torch.empty((S, 2 * INTER), device=dev, dtype=mid_dtype)
                _softcapped_swiglu_bwd_kernel[(S, triton.cdiv(INTER, BI))](
                    gu, d_act, d_gu, INTER, gate_cap, up_cap, BLOCK=BI, num_warps=4
                )

                if need_gup:
                    if use_gmm:
                        d_gup = F.grouped_mm(d_gu.t(), x_sorted, offs=offs)
                    else:
                        d_gup = _triton_grouped_outer(
                            d_gu, x_sorted, ctx.starts32, ctx.ends32, E, 2 * INTER, H, gup.dtype
                        )

                if need_x:
                    if use_gmm:
                        d_xs = F.grouped_mm(d_gu, gup, offs=offs).contiguous()
                    else:
                        assert tiles is not None
                        d_xs = _triton_grouped_mm(d_gu, gup, tiles, H, 2 * INTER, 2 * INTER * H, H, 1, dtype)
                    d_hidden = torch.empty((M, H), device=dev, dtype=dtype)
                    _scatter_tokens_bwd_kernel[(M, triton.cdiv(H, BH))](
                        d_xs, ctx.inv, d_hidden, H, K, BLOCK_H=BH, num_warps=4
                    )

            d_wts = d_w.view(M, K).to(ctx.top_k_weights_dtype) if need_w else None
        return d_hidden, None, d_wts, d_gup, d_dn, None, None


def _decode_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        M, H = hidden_states.shape
        K = top_k_index.shape[1]
        E = gate_up_proj.shape[0]
        INTER = down_proj.shape[2]
        S = M * K
        dev = hidden_states.device
        dtype = hidden_states.dtype
        x = hidden_states.contiguous()
        gup = gate_up_proj.contiguous()
        dn = down_proj.contiguous()
        idx = top_k_index.reshape(-1).to(torch.int64).contiguous()
        w = top_k_weights.reshape(-1).float().contiguous()

        if M == 1:
            ar = torch.arange(S, device=dev, dtype=torch.int64)
            tok = torch.zeros(S, device=dev, dtype=torch.int64)
            T, ts, te, tx, inv = S, ar, ar + 1, idx, ar
        else:
            order = torch.argsort(idx, stable=True)
            sorted_e = idx[order]
            tok = (order // K).contiguous()
            counts = torch.bincount(sorted_e, minlength=E)
            ends = torch.cumsum(counts, dim=0)
            starts = ends - counts
            T, ts, te, tx = _build_tiles(counts, starts, ends, _DEC_BM)
            inv = torch.empty_like(order)
            inv[order] = torch.arange(S, device=dev, dtype=order.dtype)

        BN = 16 if T <= 16 else 32

        act = torch.empty((S, INTER), device=dev, dtype=dtype)
        _decode_gate_up_swiglu_kernel[(T, triton.cdiv(INTER, BN))](
            x,
            tok,
            gup,
            act,
            ts,
            te,
            tx,
            H,
            INTER,
            gate_cap,
            up_cap,
            BLOCK_M=_DEC_BM,
            BLOCK_N=BN,
            BLOCK_K=_DEC_BK,
            num_warps=4,
        )

        down = torch.empty((S, H), device=dev, dtype=dtype)
        _decode_down_kernel[(T, triton.cdiv(H, BN))](
            act,
            dn,
            down,
            ts,
            te,
            tx,
            H,
            INTER,
            BLOCK_M=_DEC_BM,
            BLOCK_N=BN,
            BLOCK_K=_DEC_BK,
            num_warps=4,
        )

        BH = _row_block(H)
        out = torch.empty((M, H), device=dev, dtype=dtype)
        _weighted_unpermute_fwd_kernel[(M, triton.cdiv(H, BH))](down, inv, w, out, H, K, BLOCK_H=BH, num_warps=4)
        return out


def fused_inkling2_moe_swiglu(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> torch.Tensor:
    """Compute Inkling-2 MoE softcapped SwiGLU FFN using fused Triton decode/prefill/training kernels on CUDA."""
    g_cap = float(gate_softcap)
    u_cap = float(up_softcap)
    if not _can_use_triton_moe_swiglu(
        hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, g_cap, u_cap
    ):
        return eager_inkling2_moe_swiglu(
            hidden_states,
            top_k_index,
            top_k_weights,
            gate_up_proj,
            down_proj,
            gate_softcap=g_cap,
            up_softcap=u_cap,
        )
    M = hidden_states.shape[0]
    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or top_k_weights.requires_grad
        or gate_up_proj.requires_grad
        or down_proj.requires_grad
    )
    if (
        M <= 32
        and not needs_grad
        and hidden_states.dtype == torch.bfloat16
        and gate_up_proj.dtype == torch.bfloat16
        and down_proj.dtype == torch.bfloat16
    ):
        return _decode_forward(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, g_cap, u_cap)
    return _MoESwiGLUFn.apply(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj, g_cap, u_cap)
