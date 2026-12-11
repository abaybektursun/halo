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

"""Fused Triton kernels for Inkling-2-Mini's :class:`Inkling2LoopMessageGate`: Kernel #11 2-kernel
super-fused forward + exact analytical backward (``fused_message_gate``, ``torch.compile`` inference
custom_op) and legacy norm+mix blocks (``fused_dual_rmsnorm_cat``, ``fused_tanh_gate_mix``)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fused_profile import fused_kernel_enabled

__all__ = [
    "fused_dual_rmsnorm_cat",
    "fused_message_gate",
    "fused_message_gate_enabled",
    "fused_tanh_gate_mix",
]

# ``HALO_FUSED_MESSAGE_GATE=0`` (or ``HALO_FUSED_ALL_PROMOTED=0``) forces the eager message-gate path on CUDA too.
_FUSED_MESSAGE_GATE_ENABLED = fused_kernel_enabled("HALO_FUSED_MESSAGE_GATE", True)
_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SUPERFUSED_WEIGHT_DTYPES = (torch.float32, torch.bfloat16)
_SINGLE_TILE_MAX_H = 4096

_decode_scratch_cache: dict[tuple[str, int], torch.Tensor] = {}


def fused_message_gate_enabled() -> bool:
    return _FUSED_MESSAGE_GATE_ENABLED


def _get_decode_scratch(device: torch.device, min_floats: int) -> torch.Tensor:
    dev_idx = (
        device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else 0)
    )
    key = (device.type, int(dev_idx))
    buf = _decode_scratch_cache.get(key)
    if (
        buf is None
        or buf.numel() < min_floats
        or buf.device != device
        or (not torch.is_inference_mode_enabled() and buf.is_inference())
    ):
        with torch.inference_mode(False), torch.no_grad():
            buf = torch.empty((max(min_floats, 262144),), device=device, dtype=torch.float32)
        _decode_scratch_cache[key] = buf
    return buf


def _as_2d_rows(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Reshape ``[..., D]`` into ``[N, D]`` preserving ``stride(-1) == 1`` without copying strided unbind views."""
    lead = t.shape[:-1]
    if t.dim() == 2 and t.stride(-1) == 1:
        return t, lead
    if t.stride(-1) == 1:
        try:
            return t.view(-1, t.shape[-1]), lead
        except RuntimeError:
            pass
    return t.contiguous().view(-1, t.shape[-1]), lead


def _norm_tile_cfg(hidden_size: int) -> tuple[bool, int, int]:
    single_tile = hidden_size <= _SINGLE_TILE_MAX_H
    block_h = max(128, triton.next_power_of_2(hidden_size)) if single_tile else 1024
    num_warps = 8 if block_h >= 2048 else 4
    return single_tile, block_h, num_warps


# =============================================================================
# Kernel #11: 2-Kernel Super-Fused MessageGate (Decode Split-K + Train F+B)
# =============================================================================


@triton.jit
def _mg_tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit(do_not_specialize=["M"])
def _k11_decode_splitk_down(
    h_ptr,
    m_ptr,
    wd_ptr,
    scratch_ptr,
    M,
    H,
    R,
    stride_hm,
    stride_mm,
    stride_wd_r,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    k_pid = tl.program_id(0)
    r_pid = tl.program_id(1)
    r_offs = r_pid * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < R
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    k_chunk = tl.cdiv(H, SPLIT_K)
    k_start = k_pid * k_chunk
    k_end = tl.minimum(k_start + k_chunk, H)

    acc_h = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    acc_m = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    sq_h = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sq_m = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for k0 in range(k_start, k_end, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < k_end
        h_tile = tl.load(
            h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        m_tile = tl.load(
            m_ptr + m_offs[:, None] * stride_mm + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if r_pid == 0:
            sq_h += tl.sum(h_tile * h_tile, axis=1)
            sq_m += tl.sum(m_tile * m_tile, axis=1)
        wh_tile = tl.load(
            wd_ptr + r_offs[:, None] * stride_wd_r + k_offs[None, :],
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        wm_tile = tl.load(
            wd_ptr + r_offs[:, None] * stride_wd_r + (H + k_offs[None, :]),
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        if BLOCK_M == 1:
            h_vec = tl.reshape(h_tile, (BLOCK_K,))
            m_vec = tl.reshape(m_tile, (BLOCK_K,))
            acc_h += tl.reshape(tl.sum(wh_tile * h_vec[None, :], axis=1), (1, BLOCK_R))
            acc_m += tl.reshape(tl.sum(wm_tile * m_vec[None, :], axis=1), (1, BLOCK_R))
        else:
            acc_h += tl.dot(h_tile, tl.trans(wh_tile), input_precision="ieee")
            acc_m += tl.dot(m_tile, tl.trans(wm_tile), input_precision="ieee")

    block_sz = SPLIT_K * M * R
    out_off = (k_pid * M + m_offs[:, None]) * R + r_offs[None, :]
    tl.store(scratch_ptr + out_off, acc_h, mask=m_mask[:, None] & r_mask[None, :])
    tl.store(scratch_ptr + block_sz + out_off, acc_m, mask=m_mask[:, None] & r_mask[None, :])
    if r_pid == 0:
        sq_off = k_pid * M + m_offs
        tl.store(scratch_ptr + 2 * block_sz + sq_off, sq_h, mask=m_mask)
        tl.store(scratch_ptr + 2 * block_sz + SPLIT_K * M + sq_off, sq_m, mask=m_mask)


@triton.jit(do_not_specialize=["M"])
def _k11_decode_reduce_up_mix(
    h_ptr,
    m_ptr,
    wfg_ptr,
    wmg_ptr,
    scratch_ptr,
    out_ptr,
    down_out_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    M,
    H,
    R,
    eps,
    stride_hm,
    stride_mm,
    stride_wfg_n,
    stride_wmg_n,
    stride_om,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SAVE_FOR_BWD: tl.constexpr,
):
    n_pid = tl.program_id(0)
    n_offs = n_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < H
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R

    block_sz = SPLIT_K * M * R
    sqh_base = scratch_ptr + 2 * block_sz
    sqm_base = sqh_base + SPLIT_K * M

    sq_h = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sq_m = tl.zeros((BLOCK_M,), dtype=tl.float32)
    dh = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    dm = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)

    for ks in range(0, SPLIT_K):
        sq_h += tl.load(sqh_base + ks * M + m_offs, mask=m_mask, other=0.0)
        sq_m += tl.load(sqm_base + ks * M + m_offs, mask=m_mask, other=0.0)
        p_off = (ks * M + m_offs[:, None]) * R + r_offs[None, :]
        dh += tl.load(scratch_ptr + p_off, mask=m_mask[:, None] & r_mask[None, :], other=0.0)
        dm += tl.load(scratch_ptr + block_sz + p_off, mask=m_mask[:, None] & r_mask[None, :], other=0.0)

    rstd_h = tl.rsqrt(sq_h / H + eps)
    rstd_m = tl.rsqrt(sq_m / H + eps)
    down = dh * rstd_h[:, None] + dm * rstd_m[:, None]

    if SAVE_FOR_BWD and n_pid == 0:
        tl.store(rstd_h_ptr + m_offs, rstd_h, mask=m_mask)
        tl.store(rstd_m_ptr + m_offs, rstd_m, mask=m_mask)
        tl.store(down_out_ptr + m_offs[:, None] * R + r_offs[None, :], down, mask=m_mask[:, None] & r_mask[None, :])

    wfg = tl.load(
        wfg_ptr + n_offs[:, None] * stride_wfg_n + r_offs[None, :],
        mask=n_mask[:, None] & r_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    wmg = tl.load(
        wmg_ptr + n_offs[:, None] * stride_wmg_n + r_offs[None, :],
        mask=n_mask[:, None] & r_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    if BLOCK_M == 1:
        d_vec = tl.reshape(down, (BLOCK_R,))
        fg_raw = tl.reshape(tl.sum(wfg * d_vec[None, :], axis=1), (1, BLOCK_N))
        mg_raw = tl.reshape(tl.sum(wmg * d_vec[None, :], axis=1), (1, BLOCK_N))
    else:
        fg_raw = tl.dot(down, tl.trans(wfg), input_precision="ieee")
        mg_raw = tl.dot(down, tl.trans(wmg), input_precision="ieee")

    fg = _mg_tanh(fg_raw)
    mg = _mg_tanh(mg_raw)

    h_val = tl.load(
        h_ptr + m_offs[:, None] * stride_hm + n_offs[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    m_val = tl.load(
        m_ptr + m_offs[:, None] * stride_mm + n_offs[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
        (1.0 - fg) * h_val + mg * m_val,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["M"])
def _k11_train_norm_down_fwd(
    h_ptr,
    m_ptr,
    wd_ptr,
    down_out_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    M,
    H,
    R,
    eps,
    stride_hm,
    stride_mm,
    stride_wd_r,
    USE_BF16_DOT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m_pid = tl.program_id(0)
    m_offs = m_pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R

    acc_h = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    acc_m = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    sq_h = tl.zeros((BLOCK_M,), dtype=tl.float32)
    sq_m = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for k0 in range(0, H, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < H
        h_f = tl.load(
            h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        m_f = tl.load(
            m_ptr + m_offs[:, None] * stride_mm + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sq_h += tl.sum(h_f * h_f, axis=1)
        sq_m += tl.sum(m_f * m_f, axis=1)
        wh_raw = tl.load(
            wd_ptr + r_offs[:, None] * stride_wd_r + k_offs[None, :],
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        wm_raw = tl.load(
            wd_ptr + r_offs[:, None] * stride_wd_r + (H + k_offs[None, :]),
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            acc_h += tl.dot(h_f.to(tl.bfloat16), tl.trans(wh_raw.to(tl.bfloat16)), out_dtype=tl.float32)
            acc_m += tl.dot(m_f.to(tl.bfloat16), tl.trans(wm_raw.to(tl.bfloat16)), out_dtype=tl.float32)
        else:
            acc_h += tl.dot(h_f, tl.trans(wh_raw.to(tl.float32)), input_precision="ieee")
            acc_m += tl.dot(m_f, tl.trans(wm_raw.to(tl.float32)), input_precision="ieee")

    rstd_h = tl.rsqrt(sq_h / H + eps)
    rstd_m = tl.rsqrt(sq_m / H + eps)
    down = acc_h * rstd_h[:, None] + acc_m * rstd_m[:, None]
    tl.store(rstd_h_ptr + m_offs, rstd_h, mask=m_mask)
    tl.store(rstd_m_ptr + m_offs, rstd_m, mask=m_mask)
    tl.store(down_out_ptr + m_offs[:, None] * R + r_offs[None, :], down, mask=m_mask[:, None] & r_mask[None, :])


@triton.jit(do_not_specialize=["M"])
def _k11_train_up_mix_fwd(
    h_ptr,
    m_ptr,
    down_ptr,
    wfg_ptr,
    wmg_ptr,
    out_ptr,
    M,
    H,
    R,
    stride_hm,
    stride_mm,
    stride_wfg_n,
    stride_wmg_n,
    stride_om,
    USE_BF16_DOT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    m_pid = tl.program_id(0)
    n_pid = tl.program_id(1)
    m_offs = m_pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    n_offs = n_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < H
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R

    down = tl.load(down_ptr + m_offs[:, None] * R + r_offs[None, :], mask=m_mask[:, None] & r_mask[None, :], other=0.0)
    wfg = tl.load(
        wfg_ptr + n_offs[:, None] * stride_wfg_n + r_offs[None, :],
        mask=n_mask[:, None] & r_mask[None, :],
        other=0.0,
    )
    wmg = tl.load(
        wmg_ptr + n_offs[:, None] * stride_wmg_n + r_offs[None, :],
        mask=n_mask[:, None] & r_mask[None, :],
        other=0.0,
    )

    if USE_BF16_DOT:
        d_bf = down.to(tl.bfloat16)
        fg_raw = tl.dot(d_bf, tl.trans(wfg.to(tl.bfloat16)), out_dtype=tl.float32)
        mg_raw = tl.dot(d_bf, tl.trans(wmg.to(tl.bfloat16)), out_dtype=tl.float32)
    else:
        d_f = down.to(tl.float32)
        fg_raw = tl.dot(d_f, tl.trans(wfg.to(tl.float32)), input_precision="ieee")
        mg_raw = tl.dot(d_f, tl.trans(wmg.to(tl.float32)), input_precision="ieee")

    fg = _mg_tanh(fg_raw)
    mg = _mg_tanh(mg_raw)

    h_val = tl.load(
        h_ptr + m_offs[:, None] * stride_hm + n_offs[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    m_val = tl.load(
        m_ptr + m_offs[:, None] * stride_mm + n_offs[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        out_ptr + m_offs[:, None] * stride_om + n_offs[None, :],
        (1.0 - fg) * h_val + mg * m_val,
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["M"])
def _k11_bwd_up_mix_direct(
    h_ptr,
    m_ptr,
    down_ptr,
    wfg_ptr,
    wmg_ptr,
    dy_ptr,
    dh_mix_ptr,
    dm_mix_ptr,
    d_down_ptr,
    dwfg_ptr,
    dwmg_ptr,
    M,
    H,
    R,
    stride_hm,
    stride_mm,
    stride_dym,
    stride_wfg_n,
    stride_wmg_n,
    USE_BF16_DOT: tl.constexpr,
    NEEDS_DH: tl.constexpr,
    NEEDS_DM: tl.constexpr,
    NEEDS_DDOWN: tl.constexpr,
    NEEDS_DWFG: tl.constexpr,
    NEEDS_DWMG: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    n_pid = tl.program_id(0)
    n_offs = n_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < H
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R

    wfg_raw = tl.load(
        wfg_ptr + n_offs[:, None] * stride_wfg_n + r_offs[None, :],
        mask=n_mask[:, None] & r_mask[None, :],
        other=0.0,
    )
    wmg_raw = tl.load(
        wmg_ptr + n_offs[:, None] * stride_wmg_n + r_offs[None, :],
        mask=n_mask[:, None] & r_mask[None, :],
        other=0.0,
    )
    wfg_dot = wfg_raw.to(tl.bfloat16) if USE_BF16_DOT else wfg_raw.to(tl.float32)
    wmg_dot = wmg_raw.to(tl.bfloat16) if USE_BF16_DOT else wmg_raw.to(tl.float32)

    acc_dwfg = tl.zeros((BLOCK_N, BLOCK_R), dtype=tl.float32)
    acc_dwmg = tl.zeros((BLOCK_N, BLOCK_R), dtype=tl.float32)

    for m0 in range(0, M, BLOCK_M):
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < M
        down = tl.load(
            down_ptr + m_offs[:, None] * R + r_offs[None, :],
            mask=m_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        if USE_BF16_DOT:
            d_dot = down.to(tl.bfloat16)
            fg_raw = tl.dot(d_dot, tl.trans(wfg_dot), out_dtype=tl.float32)
            mg_raw = tl.dot(d_dot, tl.trans(wmg_dot), out_dtype=tl.float32)
        else:
            d_dot = down.to(tl.float32)
            fg_raw = tl.dot(d_dot, tl.trans(wfg_dot), input_precision="ieee")
            mg_raw = tl.dot(d_dot, tl.trans(wmg_dot), input_precision="ieee")

        sf = tl.sigmoid(2.0 * fg_raw)
        sm = tl.sigmoid(2.0 * mg_raw)
        fg = 2.0 * sf - 1.0
        mg = 2.0 * sm - 1.0

        dy = tl.load(
            dy_ptr + m_offs[:, None] * stride_dym + n_offs[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        h_val = tl.load(
            h_ptr + m_offs[:, None] * stride_hm + n_offs[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        m_val = tl.load(
            m_ptr + m_offs[:, None] * stride_mm + n_offs[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        if NEEDS_DH:
            tl.store(
                dh_mix_ptr + m_offs[:, None] * H + n_offs[None, :],
                (1.0 - fg) * dy,
                mask=m_mask[:, None] & n_mask[None, :],
            )
        if NEEDS_DM:
            tl.store(
                dm_mix_ptr + m_offs[:, None] * H + n_offs[None, :],
                mg * dy,
                mask=m_mask[:, None] & n_mask[None, :],
            )

        dfg = -h_val * (4.0 * sf * (1.0 - sf)) * dy
        dmg = m_val * (4.0 * sm * (1.0 - sm)) * dy

        if USE_BF16_DOT:
            dfg_d = dfg.to(tl.bfloat16)
            dmg_d = dmg.to(tl.bfloat16)
            if NEEDS_DWFG:
                acc_dwfg += tl.dot(tl.trans(dfg_d), d_dot, out_dtype=tl.float32)
            if NEEDS_DWMG:
                acc_dwmg += tl.dot(tl.trans(dmg_d), d_dot, out_dtype=tl.float32)
            if NEEDS_DDOWN:
                dd_part = tl.dot(dfg_d, wfg_dot, out_dtype=tl.float32) + tl.dot(dmg_d, wmg_dot, out_dtype=tl.float32)
                tl.atomic_add(
                    d_down_ptr + m_offs[:, None] * R + r_offs[None, :],
                    dd_part,
                    mask=m_mask[:, None] & r_mask[None, :],
                )
        else:
            if NEEDS_DWFG:
                acc_dwfg += tl.dot(tl.trans(dfg), d_dot, input_precision="ieee")
            if NEEDS_DWMG:
                acc_dwmg += tl.dot(tl.trans(dmg), d_dot, input_precision="ieee")
            if NEEDS_DDOWN:
                dd_part = tl.dot(dfg, wfg_dot, input_precision="ieee") + tl.dot(dmg, wmg_dot, input_precision="ieee")
                tl.atomic_add(
                    d_down_ptr + m_offs[:, None] * R + r_offs[None, :],
                    dd_part,
                    mask=m_mask[:, None] & r_mask[None, :],
                )

    if NEEDS_DWFG:
        tl.store(
            dwfg_ptr + n_offs[:, None] * R + r_offs[None, :],
            acc_dwfg.to(dwfg_ptr.dtype.element_ty),
            mask=n_mask[:, None] & r_mask[None, :],
        )
    if NEEDS_DWMG:
        tl.store(
            dwmg_ptr + n_offs[:, None] * R + r_offs[None, :],
            acc_dwmg.to(dwmg_ptr.dtype.element_ty),
            mask=n_mask[:, None] & r_mask[None, :],
        )


@triton.jit(do_not_specialize=["M"])
def _k11_bwd_down_dx(
    h_ptr,
    m_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    d_down_ptr,
    wd_ptr,
    dh_mix_ptr,
    dm_mix_ptr,
    dh_out_ptr,
    dm_out_ptr,
    M,
    H,
    R,
    inv_h,
    stride_hm,
    stride_mm,
    stride_wd_r,
    stride_dhm,
    stride_dmm,
    USE_BF16_DOT: tl.constexpr,
    NEEDS_DH: tl.constexpr,
    NEEDS_DM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    m_pid = tl.program_id(0)
    m_offs = m_pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R

    dd_raw = tl.load(
        d_down_ptr + m_offs[:, None] * R + r_offs[None, :],
        mask=m_mask[:, None] & r_mask[None, :],
        other=0.0,
    )
    dd_dot = dd_raw.to(tl.bfloat16) if USE_BF16_DOT else dd_raw.to(tl.float32)
    rh = tl.load(rstd_h_ptr + m_offs, mask=m_mask, other=0.0)
    rm = tl.load(rstd_m_ptr + m_offs, mask=m_mask, other=0.0)

    dot_h = tl.zeros((BLOCK_M,), dtype=tl.float32)
    dot_m = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, H, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < H
        if NEEDS_DH:
            h_f = tl.load(
                h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            wh = tl.load(
                wd_ptr + r_offs[:, None] * stride_wd_r + k_offs[None, :],
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            d_nh = (
                tl.dot(dd_dot, wh.to(tl.bfloat16), out_dtype=tl.float32)
                if USE_BF16_DOT
                else tl.dot(dd_dot, wh.to(tl.float32), input_precision="ieee")
            )
            dot_h += tl.sum(d_nh * h_f, axis=1)
        if NEEDS_DM:
            m_f = tl.load(
                m_ptr + m_offs[:, None] * stride_mm + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            wm = tl.load(
                wd_ptr + r_offs[:, None] * stride_wd_r + (H + k_offs[None, :]),
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            d_nm = (
                tl.dot(dd_dot, wm.to(tl.bfloat16), out_dtype=tl.float32)
                if USE_BF16_DOT
                else tl.dot(dd_dot, wm.to(tl.float32), input_precision="ieee")
            )
            dot_m += tl.sum(d_nm * m_f, axis=1)

    c_h = rh * rh * inv_h * dot_h
    c_m = rm * rm * inv_h * dot_m

    for k0 in range(0, H, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_offs < H
        if NEEDS_DH:
            h_f = tl.load(
                h_ptr + m_offs[:, None] * stride_hm + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            wh = tl.load(
                wd_ptr + r_offs[:, None] * stride_wd_r + k_offs[None, :],
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            d_nh = (
                tl.dot(dd_dot, wh.to(tl.bfloat16), out_dtype=tl.float32)
                if USE_BF16_DOT
                else tl.dot(dd_dot, wh.to(tl.float32), input_precision="ieee")
            )
            dhm = tl.load(
                dh_mix_ptr + m_offs[:, None] * H + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            tl.store(
                dh_out_ptr + m_offs[:, None] * stride_dhm + k_offs[None, :],
                (dhm + rh[:, None] * (d_nh - h_f * c_h[:, None])).to(dh_out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & k_mask[None, :],
            )
        if NEEDS_DM:
            m_f = tl.load(
                m_ptr + m_offs[:, None] * stride_mm + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            wm = tl.load(
                wd_ptr + r_offs[:, None] * stride_wd_r + (H + k_offs[None, :]),
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            d_nm = (
                tl.dot(dd_dot, wm.to(tl.bfloat16), out_dtype=tl.float32)
                if USE_BF16_DOT
                else tl.dot(dd_dot, wm.to(tl.float32), input_precision="ieee")
            )
            dmm = tl.load(
                dm_mix_ptr + m_offs[:, None] * H + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            tl.store(
                dm_out_ptr + m_offs[:, None] * stride_dmm + k_offs[None, :],
                (dmm + rm[:, None] * (d_nm - m_f * c_m[:, None])).to(dm_out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & k_mask[None, :],
            )


@triton.jit(do_not_specialize=["M"])
def _k11_bwd_dwd_direct(
    h_ptr,
    m_ptr,
    rstd_h_ptr,
    rstd_m_ptr,
    d_down_ptr,
    dwd_ptr,
    M,
    H,
    R,
    stride_hm,
    stride_mm,
    USE_BF16_DOT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    k_pid = tl.program_id(0)
    half_id = tl.program_id(1)
    k_offs = k_pid * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < H
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R

    x_ptr = h_ptr if half_id == 0 else m_ptr
    stride_xm = stride_hm if half_id == 0 else stride_mm
    rstd_ptr = rstd_h_ptr if half_id == 0 else rstd_m_ptr
    col_off = 0 if half_id == 0 else H

    acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
    for m0 in range(0, M, BLOCK_M):
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < M
        dd = tl.load(
            d_down_ptr + m_offs[:, None] * R + r_offs[None, :],
            mask=m_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        rs = tl.load(rstd_ptr + m_offs, mask=m_mask, other=0.0)
        xn = (
            tl.load(
                x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            * rs[:, None]
        )
        if USE_BF16_DOT:
            acc += tl.dot(tl.trans(dd.to(tl.bfloat16)), xn.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            acc += tl.dot(tl.trans(dd.to(tl.float32)), xn, input_precision="ieee")

    tl.store(
        dwd_ptr + r_offs[:, None] * (2 * H) + (col_off + k_offs[None, :]),
        acc.to(dwd_ptr.dtype.element_ty),
        mask=r_mask[:, None] & k_mask[None, :],
    )


def _k11_forward_impl(
    hidden: torch.Tensor,
    message: torch.Tensor,
    w_down: torch.Tensor,
    w_fg: torch.Tensor,
    w_mg: torch.Tensor,
    eps: float,
    save_bwd: bool,
):
    h2d, lead = _as_2d_rows(hidden)
    m2d, _ = _as_2d_rows(message)
    wd = w_down.contiguous()
    wfg = w_fg.contiguous()
    wmg = w_mg.contiguous()
    M, H = h2d.shape
    R = wd.shape[0]
    block_r = max(16, triton.next_power_of_2(R))
    out = torch.empty((M, H), device=h2d.device, dtype=torch.float32)

    use_bf16_down = wd.dtype == torch.bfloat16
    use_bf16_up = (wfg.dtype == torch.bfloat16) and (wmg.dtype == torch.bfloat16)

    if M <= 32 and not use_bf16_down and not use_bf16_up:
        split_k = 18 if H >= 2048 else max(1, H // 128)
        block_m = 1 if M == 1 else (16 if M <= 16 else 32)
        block_r_sk = 16 if M <= 16 else 32
        block_k = 128
        need_floats = 2 * split_k * M * R + 2 * split_k * M
        scratch = _get_decode_scratch(h2d.device, need_floats)
        _k11_decode_splitk_down[(split_k, triton.cdiv(R, block_r_sk))](
            h2d,
            m2d,
            wd,
            scratch,
            M,
            H,
            R,
            h2d.stride(0),
            m2d.stride(0),
            wd.stride(0),
            SPLIT_K=split_k,
            BLOCK_M=block_m,
            BLOCK_R=block_r_sk,
            BLOCK_K=block_k,
            num_warps=4,
        )
        down_out = torch.empty((M, R), device=h2d.device, dtype=torch.float32) if save_bwd else h2d
        rstd_h = torch.empty((M,), device=h2d.device, dtype=torch.float32) if save_bwd else h2d
        rstd_m = torch.empty((M,), device=h2d.device, dtype=torch.float32) if save_bwd else h2d
        block_n = 32
        _k11_decode_reduce_up_mix[(triton.cdiv(H, block_n),)](
            h2d,
            m2d,
            wfg,
            wmg,
            scratch,
            out,
            down_out,
            rstd_h,
            rstd_m,
            M,
            H,
            R,
            float(eps),
            h2d.stride(0),
            m2d.stride(0),
            wfg.stride(0),
            wmg.stride(0),
            out.stride(0),
            SPLIT_K=split_k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_R=block_r,
            SAVE_FOR_BWD=save_bwd,
            num_warps=4,
        )
    else:
        down_out = torch.empty((M, R), device=h2d.device, dtype=torch.float32)
        rstd_h = torch.empty((M,), device=h2d.device, dtype=torch.float32)
        rstd_m = torch.empty((M,), device=h2d.device, dtype=torch.float32)
        bm1 = 16 if (not use_bf16_down and M <= 2048) else (32 if M >= 256 else 16)
        bk1 = 64 if not use_bf16_down else 128
        _k11_train_norm_down_fwd[(triton.cdiv(M, bm1),)](
            h2d,
            m2d,
            wd,
            down_out,
            rstd_h,
            rstd_m,
            M,
            H,
            R,
            float(eps),
            h2d.stride(0),
            m2d.stride(0),
            wd.stride(0),
            USE_BF16_DOT=use_bf16_down,
            BLOCK_M=bm1,
            BLOCK_R=block_r,
            BLOCK_K=bk1,
            num_warps=4,
            num_stages=3,
        )
        bm2 = 32 if M >= 64 else 16
        bn2 = 64
        _k11_train_up_mix_fwd[(triton.cdiv(M, bm2), triton.cdiv(H, bn2))](
            h2d,
            m2d,
            down_out,
            wfg,
            wmg,
            out,
            M,
            H,
            R,
            h2d.stride(0),
            m2d.stride(0),
            wfg.stride(0),
            wmg.stride(0),
            out.stride(0),
            USE_BF16_DOT=use_bf16_up,
            BLOCK_M=bm2,
            BLOCK_N=bn2,
            BLOCK_R=block_r,
            num_warps=4,
            num_stages=2,
        )
    return out.view(*lead, H), h2d, m2d, wd, wfg, wmg, down_out, rstd_h, rstd_m, lead, use_bf16_down, use_bf16_up


@torch.library.custom_op("halo_k11::fused_message_gate_infer", mutates_args=())
def _k11_custom_infer(
    hidden: torch.Tensor,
    message: torch.Tensor,
    w_down: torch.Tensor,
    w_fg: torch.Tensor,
    w_mg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    with torch.autocast(hidden.device.type, enabled=False):
        out, *_ = _k11_forward_impl(hidden, message, w_down, w_fg, w_mg, eps, False)
    return out


@_k11_custom_infer.register_fake
def _k11_custom_infer_fake(
    hidden: torch.Tensor,
    message: torch.Tensor,
    w_down: torch.Tensor,
    w_fg: torch.Tensor,
    w_mg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del message, w_down, w_fg, w_mg, eps
    return hidden.new_empty(hidden.shape, dtype=torch.float32)


class _FusedMessageGateV2(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        message: torch.Tensor,
        w_down: torch.Tensor,
        w_fg: torch.Tensor,
        w_mg: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        save_bwd = any(ctx.needs_input_grad[:5])
        with torch.autocast(hidden.device.type, enabled=False):
            out, h2d, m2d, wd, wfg, wmg, down_out, rstd_h, rstd_m, lead, ub_d, ub_u = _k11_forward_impl(
                hidden, message, w_down, w_fg, w_mg, eps, save_bwd
            )
        if save_bwd:
            ctx.save_for_backward(h2d, m2d, wd, wfg, wmg, down_out, rstd_h, rstd_m)
            ctx.meta = (lead, h2d.shape[1], wd.shape[0], ub_d, ub_u)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        h2d, m2d, wd, wfg, wmg, down_out, rstd_h, rstd_m = ctx.saved_tensors
        lead, H, R, ub_d, ub_u = ctx.meta
        M = h2d.shape[0]
        needs_dh, needs_dm, needs_dwd, needs_dwfg, needs_dwmg = ctx.needs_input_grad[:5]
        needs_ddown = needs_dh or needs_dm or needs_dwd
        block_r = max(16, triton.next_power_of_2(R))

        with torch.autocast(h2d.device.type, enabled=False):
            dy2d = dout.contiguous().view(M, H)
            dh_mix = torch.empty((M, H), device=h2d.device, dtype=torch.float32) if needs_dh else h2d
            dm_mix = torch.empty((M, H), device=h2d.device, dtype=torch.float32) if needs_dm else m2d
            d_down = torch.zeros((M, R), device=h2d.device, dtype=torch.float32) if needs_ddown else down_out
            dwfg = torch.empty(wfg.shape, device=wfg.device, dtype=wfg.dtype) if needs_dwfg else wfg
            dwmg = torch.empty(wmg.shape, device=wmg.device, dtype=wmg.dtype) if needs_dwmg else wmg

            bn = 32 if ub_u else 16
            bm = 64 if M >= 256 else 16
            _k11_bwd_up_mix_direct[(triton.cdiv(H, bn),)](
                h2d,
                m2d,
                down_out,
                wfg,
                wmg,
                dy2d,
                dh_mix,
                dm_mix,
                d_down,
                dwfg,
                dwmg,
                M,
                H,
                R,
                h2d.stride(0),
                m2d.stride(0),
                dy2d.stride(0),
                wfg.stride(0),
                wmg.stride(0),
                USE_BF16_DOT=ub_u,
                NEEDS_DH=needs_dh,
                NEEDS_DM=needs_dm,
                NEEDS_DDOWN=needs_ddown,
                NEEDS_DWFG=needs_dwfg,
                NEEDS_DWMG=needs_dwmg,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_R=block_r,
                num_warps=4,
                num_stages=2,
            )

            dh = torch.empty(h2d.shape, device=h2d.device, dtype=h2d.dtype) if needs_dh else None
            dm = torch.empty(m2d.shape, device=m2d.device, dtype=m2d.dtype) if needs_dm else None
            if needs_dh or needs_dm:
                bm_dx = 16 if (not ub_d and M <= 2048) else (32 if M >= 256 else 16)
                bk_dx = 64 if not ub_d else 128
                _k11_bwd_down_dx[(triton.cdiv(M, bm_dx),)](
                    h2d,
                    m2d,
                    rstd_h,
                    rstd_m,
                    d_down,
                    wd,
                    dh_mix,
                    dm_mix,
                    dh if dh is not None else h2d,
                    dm if dm is not None else m2d,
                    M,
                    H,
                    R,
                    1.0 / H,
                    h2d.stride(0),
                    m2d.stride(0),
                    wd.stride(0),
                    dh.stride(0) if dh is not None else 0,
                    dm.stride(0) if dm is not None else 0,
                    USE_BF16_DOT=ub_d,
                    NEEDS_DH=needs_dh,
                    NEEDS_DM=needs_dm,
                    BLOCK_M=bm_dx,
                    BLOCK_K=bk_dx,
                    BLOCK_R=block_r,
                    num_warps=4,
                    num_stages=2,
                )

            dwd = None
            if needs_dwd:
                dwd = torch.empty(wd.shape, device=wd.device, dtype=wd.dtype)
                bk_wd = 32
                _k11_bwd_dwd_direct[(triton.cdiv(H, bk_wd), 2)](
                    h2d,
                    m2d,
                    rstd_h,
                    rstd_m,
                    d_down,
                    dwd,
                    M,
                    H,
                    R,
                    h2d.stride(0),
                    m2d.stride(0),
                    USE_BF16_DOT=ub_d,
                    BLOCK_M=64 if M >= 256 else 16,
                    BLOCK_K=bk_wd,
                    BLOCK_R=block_r,
                    num_warps=4,
                    num_stages=2,
                )

        return (
            None if dh is None else dh.view(*lead, H),
            None if dm is None else dm.view(*lead, H),
            dwd,
            dwfg if needs_dwfg else None,
            dwmg if needs_dwmg else None,
            None,
        )


def _eager_message_gate(
    hidden: torch.Tensor,
    message: torch.Tensor,
    w_down: torch.Tensor,
    w_fg: torch.Tensor,
    w_mg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = hidden.float(), message.float()
    nh = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    nm = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    gate_in = torch.cat([nh, nm], dim=-1)
    down_out = F.linear(gate_in if gate_in.dtype == w_down.dtype else gate_in.to(w_down.dtype), w_down).float()
    fg_raw = F.linear(down_out if down_out.dtype == w_fg.dtype else down_out.to(w_fg.dtype), w_fg).float()
    mg_raw = F.linear(down_out if down_out.dtype == w_mg.dtype else down_out.to(w_mg.dtype), w_mg).float()
    return (1.0 - torch.tanh(fg_raw)) * hf + torch.tanh(mg_raw) * mf


def fused_message_gate(
    hidden: torch.Tensor,
    message: torch.Tensor,
    w_down: torch.Tensor,
    w_fg: torch.Tensor,
    w_mg: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Super-fused 2-kernel Inkling-2-Mini MessageGate forward + exact analytical backward.

    Computes ``(1 - tanh(W_fg @ (W_down @ [RMSNorm(h); RMSNorm(m)]))) * h + tanh(W_mg @ ...) * m`` in fp32.
    Uses ``torch.library.custom_op`` for ``torch.compile(fullgraph=True)`` inference safety, and falls back
    cleanly to exact eager PyTorch on CPU, disabled flag, or unsupported weight dtypes.
    """
    if hidden.shape != message.shape:
        raise ValueError(f"hidden shape {tuple(hidden.shape)} != message shape {tuple(message.shape)}")
    H = hidden.shape[-1]
    if w_down.dim() != 2 or w_down.shape[1] != 2 * H:
        raise ValueError(f"w_down shape {tuple(w_down.shape)} must be [R, {2 * H}]")
    R = w_down.shape[0]
    if w_fg.shape != (H, R) or w_mg.shape != (H, R):
        raise ValueError(f"w_fg {tuple(w_fg.shape)} and w_mg {tuple(w_mg.shape)} must be ({H}, {R})")
    if hidden.numel() == 0:
        return _empty_connected_zeros(
            hidden.shape, hidden.device, torch.float32, (hidden, message, w_down, w_fg, w_mg)
        )

    can_fuse_device_dtype = (
        fused_message_gate_enabled()
        and hidden.is_cuda
        and message.is_cuda
        and w_down.is_cuda
        and w_fg.is_cuda
        and w_mg.is_cuda
        and hidden.device == message.device == w_down.device == w_fg.device == w_mg.device
        and hidden.dtype in _TRITON_DTYPES
        and message.dtype in _TRITON_DTYPES
        and w_down.dtype in _SUPERFUSED_WEIGHT_DTYPES
        and w_fg.dtype == w_mg.dtype
        and w_fg.dtype in _SUPERFUSED_WEIGHT_DTYPES
    )
    if not can_fuse_device_dtype:
        return _eager_message_gate(hidden, message, w_down, w_fg, w_mg, float(eps))

    if torch.compiler.is_compiling():
        if not torch.is_grad_enabled():
            return _k11_custom_infer(hidden, message, w_down, w_fg, w_mg, float(eps))
        return _eager_message_gate(hidden, message, w_down, w_fg, w_mg, float(eps))

    if not torch.is_grad_enabled() or not any(t.requires_grad for t in (hidden, message, w_down, w_fg, w_mg)):
        with torch.autocast(hidden.device.type, enabled=False):
            out, *_ = _k11_forward_impl(hidden, message, w_down, w_fg, w_mg, float(eps), False)
        return out
    return _FusedMessageGateV2.apply(hidden, message, w_down, w_fg, w_mg, float(eps))


# =============================================================================
# Legacy Building Blocks (Wrapped / LoRA / FSDP2 Projections)
# =============================================================================


@triton.jit
def _rms_fwd_one(
    x_ptr, out_ptr, rstd_ptr, n, stride_xn, stride_on, out_col_off, H, eps,
    SINGLE_TILE: tl.constexpr, SAVE_FOR_BWD: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    x_row = x_ptr + n * stride_xn
    out_row = out_ptr + n * stride_on + out_col_off
    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        tl.store(out_row + offs, (x * rstd).to(out_ptr.dtype.element_ty), mask=mask)
    else:
        sum_sq = 0.0
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            x = tl.load(x_row + offs, mask=offs < H, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(sum_sq / H + eps)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_row + offs, (x * rstd).to(out_ptr.dtype.element_ty), mask=mask)
    if SAVE_FOR_BWD:
        tl.store(rstd_ptr + n, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rmsnorm_cat_fwd_kernel(
    h_ptr, m_ptr, out_ptr, rh_ptr, rm_ptr,
    n_rows, H, stride_hn, stride_mn, stride_on, eps,
    SINGLE_TILE: tl.constexpr, SAVE_FOR_BWD: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    """One program per row: normalizes ``hidden`` and ``message`` in fp32 and stores concatenated ``out``."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_rows:
        return
    _rms_fwd_one(h_ptr, out_ptr, rh_ptr, n, stride_hn, stride_on, 0, H, eps, SINGLE_TILE, SAVE_FOR_BWD, BLOCK_H)
    _rms_fwd_one(m_ptr, out_ptr, rm_ptr, n, stride_mn, stride_on, H, H, eps, SINGLE_TILE, SAVE_FOR_BWD, BLOCK_H)


@triton.jit
def _rms_bwd_one(
    x_ptr, dy_ptr, rstd_ptr, dx_ptr, n, stride_xn, stride_dyn, dy_col_off, stride_dxn, H, inv_h,
    SINGLE_TILE: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    r = tl.load(rstd_ptr + n)
    x_row, dy_row, dx_row = x_ptr + n * stride_xn, dy_ptr + n * stride_dyn + dy_col_off, dx_ptr + n * stride_dxn
    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
        c = r * r * inv_h * tl.sum(dy * x, axis=0)
        tl.store(dx_row + offs, (r * (dy - x * c)).to(dx_ptr.dtype.element_ty), mask=mask)
    else:
        dot = 0.0
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
            dot += tl.sum(dy * x, axis=0)
        c = r * r * inv_h * dot
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dx_row + offs, (r * (dy - x * c)).to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rmsnorm_cat_bwd_kernel(
    h_ptr, m_ptr, dout_ptr, rh_ptr, rm_ptr, dh_ptr, dm_ptr,
    n_rows, H, stride_hn, stride_mn, stride_don, stride_dhn, stride_dmn, inv_h,
    SINGLE_TILE: tl.constexpr, NEEDS_DH: tl.constexpr, NEEDS_DM: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Exact dual unweighted RMSNorm backward."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_rows:
        return
    if NEEDS_DH:
        _rms_bwd_one(h_ptr, dout_ptr, rh_ptr, dh_ptr, n, stride_hn, stride_don, 0, stride_dhn, H, inv_h, SINGLE_TILE, BLOCK_H)  # fmt: skip
    if NEEDS_DM:
        _rms_bwd_one(m_ptr, dout_ptr, rm_ptr, dm_ptr, n, stride_mn, stride_don, H, stride_dmn, H, inv_h, SINGLE_TILE, BLOCK_H)  # fmt: skip


@triton.jit(do_not_specialize=["n_rows"])
def _tanh_gate_mix_fwd_kernel(
    h_ptr, m_ptr, fg_ptr, mg_ptr, out_ptr,
    n_rows, H, stride_hn, stride_mn, stride_fg, stride_mg, stride_on,
    BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Computes ``(1 - tanh(fg_raw)) * hidden + tanh(mg_raw) * message`` in fp32."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    h = tl.load(h_ptr + row * stride_hn + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * stride_mn + cols, mask=mask, other=0.0).to(tl.float32)
    fg = 2.0 * tl.sigmoid(2.0 * tl.load(fg_ptr + row * stride_fg + cols, mask=mask, other=0.0).to(tl.float32)) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * tl.load(mg_ptr + row * stride_mg + cols, mask=mask, other=0.0).to(tl.float32)) - 1.0
    tl.store(out_ptr + row * stride_on + cols, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _tanh_gate_mix_bwd_kernel(
    h_ptr, m_ptr, fg_ptr, mg_ptr, dy_ptr, dh_ptr, dm_ptr, dfg_ptr, dmg_ptr,
    n_rows, H, stride_hn, stride_mn, stride_fg, stride_mg, stride_dyn,
    stride_dhn, stride_dmn, stride_dfg, stride_dmg,
    NEEDS_DH: tl.constexpr, NEEDS_DM: tl.constexpr, NEEDS_DFG: tl.constexpr, NEEDS_DMG: tl.constexpr,
    BLOCK_H: tl.constexpr,
):  # fmt: skip
    """Analytical backward for ``(1 - tanh(fg_raw)) * hidden + tanh(mg_raw) * message``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    dy = tl.load(dy_ptr + row * stride_dyn + cols, mask=mask, other=0.0).to(tl.float32)
    sf = tl.sigmoid(2.0 * tl.load(fg_ptr + row * stride_fg + cols, mask=mask, other=0.0).to(tl.float32))
    sm = tl.sigmoid(2.0 * tl.load(mg_ptr + row * stride_mg + cols, mask=mask, other=0.0).to(tl.float32))
    fg, mg = 2.0 * sf - 1.0, 2.0 * sm - 1.0
    if NEEDS_DH:
        tl.store(dh_ptr + row * stride_dhn + cols, ((1.0 - fg) * dy).to(dh_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DM:
        tl.store(dm_ptr + row * stride_dmn + cols, (mg * dy).to(dm_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DFG:
        h = tl.load(h_ptr + row * stride_hn + cols, mask=mask, other=0.0).to(tl.float32)
        dfg = -h * (4.0 * sf * (1.0 - sf)) * dy
        tl.store(dfg_ptr + row * stride_dfg + cols, dfg.to(dfg_ptr.dtype.element_ty), mask=mask)
    if NEEDS_DMG:
        m = tl.load(m_ptr + row * stride_mn + cols, mask=mask, other=0.0).to(tl.float32)
        dmg = m * (4.0 * sm * (1.0 - sm)) * dy
        tl.store(dmg_ptr + row * stride_dmg + cols, dmg.to(dmg_ptr.dtype.element_ty), mask=mask)


class _DualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        with torch.autocast(hidden.device.type, enabled=False):
            h2d, lead = _as_2d_rows(hidden)
            m2d, _ = _as_2d_rows(message)
            n_rows, hidden_size = h2d.shape
            single_tile, block_h, num_warps = _norm_tile_cfg(hidden_size)
            save_for_bwd = bool(any(ctx.needs_input_grad[:2]))

            out = torch.empty((n_rows, 2 * hidden_size), device=h2d.device, dtype=out_dtype)
            rstd_h = torch.empty((n_rows,), device=h2d.device, dtype=torch.float32) if save_for_bwd else h2d
            rstd_m = torch.empty((n_rows,), device=h2d.device, dtype=torch.float32) if save_for_bwd else h2d
            _dual_rmsnorm_cat_fwd_kernel[(n_rows,)](
                h2d, m2d, out, rstd_h, rstd_m,
                n_rows, hidden_size, h2d.stride(0), m2d.stride(0), out.stride(0), eps,
                SINGLE_TILE=single_tile, SAVE_FOR_BWD=save_for_bwd, BLOCK_H=block_h, num_warps=num_warps,
            )  # fmt: skip
        if save_for_bwd:
            ctx.save_for_backward(h2d, m2d, rstd_h, rstd_m)
            ctx.meta = (lead, single_tile, block_h, num_warps)
        return out.view(*lead, 2 * hidden_size)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        h2d, m2d, rstd_h, rstd_m = ctx.saved_tensors
        lead, single_tile, block_h, num_warps = ctx.meta
        n_rows, hidden_size = h2d.shape
        needs_dh, needs_dm = ctx.needs_input_grad[:2]
        with torch.autocast(h2d.device.type, enabled=False):
            dout2d = dout.contiguous().view(n_rows, 2 * hidden_size)
            dh = torch.empty(h2d.shape, device=h2d.device, dtype=h2d.dtype) if needs_dh else None
            dm = torch.empty(m2d.shape, device=m2d.device, dtype=m2d.dtype) if needs_dm else None
            _dual_rmsnorm_cat_bwd_kernel[(n_rows,)](
                h2d, m2d, dout2d, rstd_h, rstd_m,
                dh if dh is not None else h2d, dm if dm is not None else m2d,
                n_rows, hidden_size, h2d.stride(0), m2d.stride(0), dout2d.stride(0),
                dh.stride(0) if dh is not None else 0, dm.stride(0) if dm is not None else 0, 1.0 / hidden_size,
                SINGLE_TILE=single_tile, NEEDS_DH=bool(needs_dh), NEEDS_DM=bool(needs_dm),
                BLOCK_H=block_h, num_warps=num_warps,
            )  # fmt: skip
        return (
            (None if dh is None else dh.view(*lead, hidden_size)),
            (None if dm is None else dm.view(*lead, hidden_size)),
            None,
            None,
        )


def _launch_tanh_mix_fwd(h2d: torch.Tensor, m2d: torch.Tensor, fg2d: torch.Tensor, mg2d: torch.Tensor) -> torch.Tensor:
    n_rows, hidden_size = h2d.shape
    block_h = min(1024, max(128, triton.next_power_of_2(hidden_size)))
    out = torch.empty((n_rows, hidden_size), device=h2d.device, dtype=torch.float32)
    _tanh_gate_mix_fwd_kernel[(n_rows, triton.cdiv(hidden_size, block_h))](
        h2d, m2d, fg2d, mg2d, out,
        n_rows, hidden_size, h2d.stride(0), m2d.stride(0), fg2d.stride(0), mg2d.stride(0), out.stride(0),
        BLOCK_H=block_h,
    )  # fmt: skip
    return out


def _launch_tanh_mix_bwd(
    h2d: torch.Tensor,
    m2d: torch.Tensor,
    fg2d: torch.Tensor,
    mg2d: torch.Tensor,
    dout: torch.Tensor,
    dfg2d: torch.Tensor | None,
    dmg2d: torch.Tensor | None,
    needs_dh: bool,
    needs_dm: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, hidden_size = h2d.shape
    block_h = min(1024, max(128, triton.next_power_of_2(hidden_size)))
    dout2d = dout.contiguous().view(n_rows, hidden_size)
    dh = torch.empty(h2d.shape, device=h2d.device, dtype=h2d.dtype) if needs_dh else None
    dm = torch.empty(m2d.shape, device=m2d.device, dtype=m2d.dtype) if needs_dm else None
    _tanh_gate_mix_bwd_kernel[(n_rows, triton.cdiv(hidden_size, block_h))](
        h2d, m2d, fg2d, mg2d, dout2d,
        dh if dh is not None else h2d, dm if dm is not None else m2d,
        dfg2d if dfg2d is not None else fg2d, dmg2d if dmg2d is not None else mg2d,
        n_rows, hidden_size, h2d.stride(0), m2d.stride(0), fg2d.stride(0), mg2d.stride(0), dout2d.stride(0),
        dh.stride(0) if dh is not None else 0, dm.stride(0) if dm is not None else 0,
        dfg2d.stride(0) if dfg2d is not None else 0, dmg2d.stride(0) if dmg2d is not None else 0,
        NEEDS_DH=needs_dh, NEEDS_DM=needs_dm, NEEDS_DFG=dfg2d is not None, NEEDS_DMG=dmg2d is not None,
        BLOCK_H=block_h,
    )  # fmt: skip
    return dh, dm


class _TanhGateMixPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, gates_2h: torch.Tensor) -> torch.Tensor:
        with torch.autocast(hidden.device.type, enabled=False):
            h2d, lead = _as_2d_rows(hidden)
            m2d, _ = _as_2d_rows(message)
            g2d, _ = _as_2d_rows(gates_2h)
            hidden_size = h2d.shape[1]
            out = _launch_tanh_mix_fwd(h2d, m2d, g2d[:, :hidden_size], g2d[:, hidden_size:])
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(h2d, m2d, g2d)
            ctx.lead = lead
        return out.view(*lead, hidden_size)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        h2d, m2d, g2d = ctx.saved_tensors
        lead, hidden_size = ctx.lead, h2d.shape[1]
        needs_dh, needs_dm, needs_dg = ctx.needs_input_grad
        with torch.autocast(h2d.device.type, enabled=False):
            dgates = torch.empty(g2d.shape, device=g2d.device, dtype=g2d.dtype) if needs_dg else None
            dfg2d = dgates[:, :hidden_size] if dgates is not None else None
            dmg2d = dgates[:, hidden_size:] if dgates is not None else None
            dh, dm = _launch_tanh_mix_bwd(
                h2d, m2d, g2d[:, :hidden_size], g2d[:, hidden_size:], dout, dfg2d, dmg2d, needs_dh, needs_dm
            )
        return (
            None if dh is None else dh.view(*lead, hidden_size),
            None if dm is None else dm.view(*lead, hidden_size),
            None if dgates is None else dgates.view(*lead, 2 * hidden_size),
        )


class _TanhGateMixSeparate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, fg_raw: torch.Tensor, mg_raw: torch.Tensor):
        with torch.autocast(hidden.device.type, enabled=False):
            h2d, lead = _as_2d_rows(hidden)
            m2d, _ = _as_2d_rows(message)
            fg2d, _ = _as_2d_rows(fg_raw)
            mg2d, _ = _as_2d_rows(mg_raw)
            hidden_size = h2d.shape[1]
            out = _launch_tanh_mix_fwd(h2d, m2d, fg2d, mg2d)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(h2d, m2d, fg2d, mg2d)
            ctx.lead = lead
        return out.view(*lead, hidden_size)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        h2d, m2d, fg2d, mg2d = ctx.saved_tensors
        lead, hidden_size = ctx.lead, h2d.shape[1]
        needs_dh, needs_dm, needs_dfg, needs_dmg = ctx.needs_input_grad
        with torch.autocast(h2d.device.type, enabled=False):
            dfg = torch.empty(fg2d.shape, device=fg2d.device, dtype=fg2d.dtype) if needs_dfg else None
            dmg = torch.empty(mg2d.shape, device=mg2d.device, dtype=mg2d.dtype) if needs_dmg else None
            dh, dm = _launch_tanh_mix_bwd(h2d, m2d, fg2d, mg2d, dout, dfg, dmg, needs_dh, needs_dm)
        return (
            None if dh is None else dh.view(*lead, hidden_size),
            None if dm is None else dm.view(*lead, hidden_size),
            None if dfg is None else dfg.view(*lead, hidden_size),
            None if dmg is None else dmg.view(*lead, hidden_size),
        )


def _empty_connected_zeros(
    shape: tuple[int, ...], device: torch.device, dtype: torch.dtype, inputs: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    out = torch.zeros(shape, device=device, dtype=dtype)
    if torch.is_grad_enabled():
        terms = [t for t in inputs if t.requires_grad]
        if terms:
            out = out + sum(t.reshape(-1)[:1].sum().to(dtype) * 0.0 for t in terms)
    return out


def fused_dual_rmsnorm_cat(
    hidden: torch.Tensor,
    message: torch.Tensor,
    *,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dual unweighted fp32 RMSNorm of ``hidden`` and ``message`` concatenated into ``[..., 2H]`` at ``out_dtype``."""
    if hidden.shape != message.shape:
        raise ValueError(f"hidden shape {tuple(hidden.shape)} != message shape {tuple(message.shape)}")
    target_dtype = hidden.dtype if out_dtype is None else out_dtype
    if hidden.numel() == 0:
        return _empty_connected_zeros(
            (*hidden.shape[:-1], 2 * hidden.shape[-1]), hidden.device, target_dtype, (hidden, message)
        )
    can_fuse = (
        not torch.compiler.is_compiling()
        and fused_message_gate_enabled()
        and hidden.is_cuda
        and message.is_cuda
        and hidden.device == message.device
        and hidden.dtype in _TRITON_DTYPES
        and message.dtype in _TRITON_DTYPES
        and target_dtype in _TRITON_DTYPES
    )
    if not can_fuse:
        hf, mf = hidden.float(), message.float()
        nh = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
        nm = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
        return torch.cat([nh, nm], dim=-1).to(target_dtype)
    return _DualRMSNormCat.apply(hidden, message, float(eps), target_dtype)


def fused_tanh_gate_mix(
    hidden: torch.Tensor,
    message: torch.Tensor,
    *,
    gates_2h: torch.Tensor | None = None,
    fg_raw: torch.Tensor | None = None,
    mg_raw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused fp32 ``(1 - tanh(fg_raw)) * hidden + tanh(mg_raw) * message`` from packed or separate gate logits."""
    if hidden.shape != message.shape:
        raise ValueError(f"hidden shape {tuple(hidden.shape)} != message shape {tuple(message.shape)}")
    has_packed = gates_2h is not None
    has_separate = fg_raw is not None and mg_raw is not None
    if has_packed == has_separate or (not has_separate and (fg_raw is not None or mg_raw is not None)):
        raise ValueError("Pass exactly one of gates_2h or (fg_raw, mg_raw)")
    if gates_2h is not None:
        expected_gates = (*hidden.shape[:-1], 2 * hidden.shape[-1])
        if gates_2h.shape != expected_gates:
            raise ValueError(f"gates_2h shape {tuple(gates_2h.shape)} != expected {expected_gates}")
        gate_tensors: tuple[torch.Tensor, ...] = (gates_2h,)
    else:
        assert fg_raw is not None and mg_raw is not None
        if fg_raw.shape != hidden.shape or mg_raw.shape != hidden.shape:
            raise ValueError(
                f"fg_raw {tuple(fg_raw.shape)} and mg_raw {tuple(mg_raw.shape)} must match hidden {tuple(hidden.shape)}"
            )
        gate_tensors = (fg_raw, mg_raw)
    if hidden.numel() == 0:
        return _empty_connected_zeros(hidden.shape, hidden.device, torch.float32, (hidden, message, *gate_tensors))
    can_fuse = (
        not torch.compiler.is_compiling()
        and fused_message_gate_enabled()
        and hidden.is_cuda
        and message.is_cuda
        and hidden.device == message.device
        and hidden.dtype in _TRITON_DTYPES
        and message.dtype in _TRITON_DTYPES
        and all(t.is_cuda and t.device == hidden.device and t.dtype in _TRITON_DTYPES for t in gate_tensors)
    )
    if not can_fuse:
        if gates_2h is not None:
            fg_raw, mg_raw = gates_2h.chunk(2, dim=-1)
        assert fg_raw is not None and mg_raw is not None
        return (1.0 - torch.tanh(fg_raw.float())) * hidden.float() + torch.tanh(mg_raw.float()) * message.float()
    if gates_2h is not None:
        return _TanhGateMixPacked.apply(hidden, message, gates_2h)
    return _TanhGateMixSeparate.apply(hidden, message, fg_raw, mg_raw)
