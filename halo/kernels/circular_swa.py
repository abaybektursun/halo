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

"""Kernel #12 (``inkling2_circular_swa``): lossless ``O(1)`` circular ring-buffer SWA KV cache
and fused Triton GQA-shared (``G=3`` + general fallback) circular SWA decode & multi-token
causal verify (``1 <= q_len <= 8``) attention for Inkling-2 / Inkling-2-Mini. Default-on for
eager (``HALO_FUSED_CIRCULAR_SWA``) and compiled decode (``HALO_FUSED_CIRCULAR_SWA_COMPILED``)."""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterator
from typing import Any

import torch
import transformers.cache_utils as cu
import transformers.masking_utils as mu
import transformers.models.inkling2.modeling_inkling2 as m_base
import transformers.models.inkling2_loop.modeling_inkling2_loop as m_loop
import triton
import triton.language as tl

from halo.kernels.fused_profile import fused_kernel_enabled

__all__ = [
    "circular_swa_compiled_enabled",
    "circular_swa_decode_attn",
    "circular_swa_enabled",
    "circular_swa_triton_attn_enabled",
    "disable_circular_swa_on_cache",
    "extract_linear_swa_kv",
    "install_circular_swa_patches",
    "is_circular_cache",
    "linearize_circular_swa_layer",
    "scoped_circular_swa",
    "set_circular_swa_mode",
    "wrap_circular_sliding_attention_forward",
]

_CIRCULAR_SWA_OVERRIDE: bool | None = None
_CIRCULAR_SWA_TRITON_ATTN_OVERRIDE: bool | None = None
_CIRCULAR_SWA_COMPILED_OVERRIDE: bool | None = None
_PATCHED: bool = False

_ORIG_STATIC_UPDATE = None
_ORIG_STATIC_GET_SEQ_LEN = None
_ORIG_STATIC_GET_MASK_SIZES = None
_ORIG_STATIC_CROP = None
_ORIG_STATIC_RESET = None
_ORIG_DYNAMIC_UPDATE = None
_ORIG_DYNAMIC_RESET = None
_ORIG_DYNAMIC_BATCH_SELECT = None
_ORIG_DYNAMIC_CROP = None
_ORIG_GET_REL_DIST_LOOP = None
_ORIG_GET_REL_DIST_BASE = None
_ORIG_CREATE_SWA_MASK_LOOP = None
_ORIG_CREATE_SWA_MASK_BASE = None
_ORIG_CREATE_SWA_MASK_MU = None


def circular_swa_compiled_enabled() -> bool:
    """Return True iff circular SWA is enabled for ``torch.compile`` decode (default-on)."""
    if _CIRCULAR_SWA_OVERRIDE is False:
        return False
    base_on = True if _CIRCULAR_SWA_OVERRIDE is True else fused_kernel_enabled("HALO_FUSED_CIRCULAR_SWA", True)
    if not base_on:
        return False
    if _CIRCULAR_SWA_COMPILED_OVERRIDE is not None:
        return _CIRCULAR_SWA_COMPILED_OVERRIDE
    return fused_kernel_enabled("HALO_FUSED_CIRCULAR_SWA_COMPILED", True)


def circular_swa_enabled() -> bool:
    """Return True iff circular SWA is enabled in the current execution context (eager vs compiled)."""
    if torch.compiler.is_compiling():
        return circular_swa_compiled_enabled()
    if _CIRCULAR_SWA_OVERRIDE is not None:
        return _CIRCULAR_SWA_OVERRIDE
    return fused_kernel_enabled("HALO_FUSED_CIRCULAR_SWA", True)


def circular_swa_triton_attn_enabled() -> bool:
    """Return True iff fused Triton circular SWA decode attention is enabled.

    Under ``torch.compiler.is_compiling()``, fused Triton attention is strictly enforced whenever
    compiled circular SWA is active (ring-only compiled decode regresses 0.56x at bs=16 under Inductor).
    """
    if not circular_swa_enabled():
        return False
    if torch.compiler.is_compiling():
        return True
    if _CIRCULAR_SWA_TRITON_ATTN_OVERRIDE is not None:
        return _CIRCULAR_SWA_TRITON_ATTN_OVERRIDE
    return True


def set_circular_swa_mode(
    enabled: bool | None,
    *,
    triton_attn: bool | None = None,
    compiled: bool | None = None,
) -> None:
    """Programmatically override circular SWA flags (pass ``enabled=None`` to restore env-driven defaults)."""
    global _CIRCULAR_SWA_OVERRIDE, _CIRCULAR_SWA_TRITON_ATTN_OVERRIDE, _CIRCULAR_SWA_COMPILED_OVERRIDE
    _CIRCULAR_SWA_OVERRIDE = None if enabled is None else bool(enabled)
    _CIRCULAR_SWA_TRITON_ATTN_OVERRIDE = None if triton_attn is None else bool(triton_attn)
    _CIRCULAR_SWA_COMPILED_OVERRIDE = None if compiled is None else bool(compiled)


@contextlib.contextmanager
def scoped_circular_swa(
    enabled: bool | None,
    *,
    triton_attn: bool | None = None,
    compiled: bool | None = None,
) -> Iterator[None]:
    """Temporarily override circular SWA mode and restore the prior override state on exit."""
    prev_en = _CIRCULAR_SWA_OVERRIDE
    prev_tri = _CIRCULAR_SWA_TRITON_ATTN_OVERRIDE
    prev_comp = _CIRCULAR_SWA_COMPILED_OVERRIDE
    set_circular_swa_mode(enabled, triton_attn=triton_attn, compiled=compiled)
    try:
        yield
    finally:
        set_circular_swa_mode(prev_en, triton_attn=prev_tri, compiled=prev_comp)


def extract_linear_swa_kv(
    layer: Any,
    *,
    keep_full_window: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return ``(keys, values)`` in chronological ``[oldest..newest]`` linear order for ``layer``.

    When ``layer`` is not in circular ring layout, returns ``(layer.keys, layer.values)`` directly.
    When ``layer`` is in circular ring layout, extracts the active tail tokens from the ring buffer
    (length ``min(cur_len, W - 1)`` by default to match stock ``DynamicSlidingWindowLayer``, or
    ``min(cur_len, W)`` when ``keep_full_window=True``).
    """
    keys = getattr(layer, "keys", None)
    values = getattr(layer, "values", None)
    if (
        not getattr(layer, "_circular_layout_active", False)
        or not torch.is_tensor(keys)
        or not torch.is_tensor(values)
        or keys.numel() == 0
    ):
        return keys, values
    w_attr = getattr(layer, "max_cache_len", None)
    if not isinstance(w_attr, int) or w_attr <= 0:
        w_attr = getattr(layer, "sliding_window", None)
    if not isinstance(w_attr, int) or w_attr <= 0:
        return keys, values
    cum = getattr(layer, "cumulative_length", 0)
    cur_len = int(cum.item()) if torch.is_tensor(cum) else int(cum)
    max_keep = w_attr if keep_full_window else max(0, w_attr - 1)
    n_keep = min(cur_len, max_keep)
    if n_keep <= 0:
        return keys[:, :, :0, :], values[:, :, :0, :]
    slots = torch.remainder(torch.arange(cur_len - n_keep, cur_len, device=keys.device, dtype=torch.long), w_attr)
    return keys.index_select(2, slots), values.index_select(2, slots)


def linearize_circular_swa_layer(layer: Any) -> None:
    """Convert an active circular sliding-window layer (static or dynamic) back to stock linear layout in-place."""
    if not getattr(layer, "_circular_layout_active", False):
        return
    if hasattr(layer, "max_cache_len"):
        _unrotate_static_layer_to_linear(layer)
        return
    lin_k, lin_v = extract_linear_swa_kv(layer, keep_full_window=False)
    if lin_k is not None:
        layer.keys = lin_k
    if lin_v is not None:
        layer.values = lin_v
    layer._circular_ring_k = None
    layer._circular_ring_v = None
    layer._circular_layout_active = False


def disable_circular_swa_on_cache(cache: Any) -> None:
    """Mark all layers of ``cache`` to stay in stock linear sliding-window layout (e.g. rollback-managed caches),
    unrotating any sliding layer already in circular layout."""
    if cache is None or not hasattr(cache, "layers"):
        return
    for layer in cache.layers:
        if getattr(layer, "_circular_layout_active", False):
            linearize_circular_swa_layer(layer)
        layer._disable_circular_swa = True


# =============================================================================
# Fused Triton GQA-Shared Circular SWA Decode & Multi-Token Verify Kernels
# (1 <= q_len <= 8, G=3 shared K/V + general G fallback, direct [B, Q, H_q, D] store)
# =============================================================================

_MAX_FUSED_VERIFY_Q_LEN: int = 8


@triton.jit(do_not_specialize=["B", "valid_len", "ring_pos", "W", "E", "mask_len", "scaling"])
def _circular_swa_gqa3_splitk_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    sink_ptr,
    qpos_ptr,
    pad_mask_ptr,
    out_ptr,
    part_out_ptr,
    part_m_ptr,
    part_l_ptr,
    B,
    H_kv,
    Q,
    D: tl.constexpr,
    W,
    E,
    mask_len,
    ring_pos,
    valid_len,
    scaling,
    stride_qb,
    stride_qh,
    stride_qq,
    stride_qd: tl.constexpr,
    stride_kb,
    stride_kh,
    stride_kw,
    stride_kd: tl.constexpr,
    stride_vb,
    stride_vh,
    stride_vw,
    stride_vd: tl.constexpr,
    stride_rb,
    stride_rh,
    stride_rq,
    stride_rd: tl.constexpr,
    stride_sb,
    stride_sh,
    stride_sq,
    stride_pmb,
    stride_ob,
    stride_oq,
    stride_oh,
    stride_od: tl.constexpr,
    H_q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    HAS_REL_BIAS: tl.constexpr,
    HAS_PAD_MASK: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    PIN_KV_L2: tl.constexpr,
    RING_POS_FROM_PTR: tl.constexpr,
    IS_LINEAR: tl.constexpr,
):
    pid0 = tl.program_id(0)
    sp_pid = tl.program_id(1)
    bhkv = pid0 // Q
    q_idx = pid0 - bhkv * Q
    b = bhkv // H_kv
    hkv = bhkv - b * H_kv
    b64 = b.to(tl.int64)
    hkv64 = hkv.to(tl.int64)
    q_idx64 = q_idx.to(tl.int64)
    hq0_64 = hkv64 * 3

    d_offs = tl.arange(0, D)

    q_base = q_ptr + b64 * stride_qb + q_idx64 * stride_qq + hq0_64 * stride_qh
    q0 = tl.load(q_base + d_offs).to(tl.float32) * scaling
    q1 = tl.load(q_base + stride_qh + d_offs).to(tl.float32) * scaling
    q2 = tl.load(q_base + 2 * stride_qh + d_offs).to(tl.float32) * scaling

    if HAS_SINKS and sp_pid == 0:
        s_base = sink_ptr + b64 * stride_sb + q_idx64 * stride_sq + hq0_64 * stride_sh
        m0 = tl.load(s_base).to(tl.float32)
        m1 = tl.load(s_base + stride_sh).to(tl.float32)
        m2 = tl.load(s_base + 2 * stride_sh).to(tl.float32)
        l0 = 1.0
        l1 = 1.0
        l2 = 1.0
    else:
        m0 = -1e38
        m1 = -1e38
        m2 = -1e38
        l0 = 0.0
        l1 = 0.0
        l2 = 0.0

    acc0 = tl.zeros((D,), dtype=tl.float32)
    acc1 = tl.zeros((D,), dtype=tl.float32)
    acc2 = tl.zeros((D,), dtype=tl.float32)

    if RING_POS_FROM_PTR:  # noqa: SIM108
        r_pos = tl.load(qpos_ptr).to(tl.int32)
    else:
        r_pos = ring_pos

    q_last = r_pos + (Q - 1)
    q_delta = (Q - 1) - q_idx
    q_pos_i = r_pos + q_idx
    if IS_LINEAR:
        eff_W = W
    else:
        eff_W = W
        if q_pos_i + 1 < W:
            eff_W = q_pos_i + 1
    chunk = tl.cdiv(eff_W, SPLIT_KV)
    s_start = sp_pid * chunk
    s_end = s_start + chunk
    if s_end > eff_W:
        s_end = eff_W

    k_base = k_ptr + b64 * stride_kb + hkv64 * stride_kh
    v_base = v_ptr + b64 * stride_vb + hkv64 * stride_vh

    for s0 in range(s_start, s_end, BLOCK_KV):
        s_offs = s0 + tl.arange(0, BLOCK_KV)
        s_in = s_offs < s_end
        if IS_LINEAR:
            dist_last = (W - 1) - s_offs
            kv_pos = q_last - dist_last
            dist_q = dist_last - q_delta
            valid = s_in & (kv_pos >= 0) & (dist_q >= 0) & (dist_q < valid_len)
        else:
            diff = q_last - s_offs
            rem = diff % W
            dist_last = tl.where(rem < 0, rem + W, rem)
            kv_pos = q_last - dist_last
            dist_q = dist_last - q_delta
            valid = s_in & (kv_pos >= 0) & (dist_last < valid_len) & (dist_q >= 0)

        if HAS_PAD_MASK:
            safe_pos = tl.maximum(kv_pos, 0)
            in_bounds = kv_pos < mask_len
            pm = tl.load(pad_mask_ptr + b.to(tl.int64) * stride_pmb + safe_pos, mask=valid & in_bounds, other=0)
            valid = valid & in_bounds & (pm != 0)

        k_ptrs = k_base + s_offs[:, None].to(tl.int64) * stride_kw + d_offs[None, :]
        if PIN_KV_L2:
            k_tile = tl.load(k_ptrs, mask=valid[:, None], other=0.0, eviction_policy="evict_last").to(tl.float32)
        else:
            k_tile = tl.load(k_ptrs, mask=valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)

        qk0 = tl.sum(k_tile * q0[None, :], axis=1)
        qk1 = tl.sum(k_tile * q1[None, :], axis=1)
        qk2 = tl.sum(k_tile * q2[None, :], axis=1)

        if HAS_REL_BIAS:
            in_rel = valid & (dist_q < E)
            safe_dq = tl.where(in_rel, dist_q, 0)
            rel_b = (
                rel_ptr
                + b.to(tl.int64) * stride_rb
                + (hkv.to(tl.int64) * 3) * stride_rh
                + q_idx.to(tl.int64) * stride_rq
            )
            rb0 = tl.load(rel_b + safe_dq, mask=in_rel, other=0.0).to(tl.float32)
            rb1 = tl.load(rel_b + stride_rh + safe_dq, mask=in_rel, other=0.0).to(tl.float32)
            rb2 = tl.load(rel_b + 2 * stride_rh + safe_dq, mask=in_rel, other=0.0).to(tl.float32)
            qk0 = qk0 + rb0
            qk1 = qk1 + rb1
            qk2 = qk2 + rb2

        sc0 = tl.where(valid, qk0, -1e38)
        sc1 = tl.where(valid, qk1, -1e38)
        sc2 = tl.where(valid, qk2, -1e38)

        m0_new = tl.maximum(m0, tl.max(sc0, axis=0))
        a0 = tl.exp(m0 - m0_new)
        p0 = tl.where(valid, tl.exp(sc0 - m0_new), 0.0)
        l0 = l0 * a0 + tl.sum(p0, axis=0)
        m0 = m0_new

        m1_new = tl.maximum(m1, tl.max(sc1, axis=0))
        a1 = tl.exp(m1 - m1_new)
        p1 = tl.where(valid, tl.exp(sc1 - m1_new), 0.0)
        l1 = l1 * a1 + tl.sum(p1, axis=0)
        m1 = m1_new

        m2_new = tl.maximum(m2, tl.max(sc2, axis=0))
        a2 = tl.exp(m2 - m2_new)
        p2 = tl.where(valid, tl.exp(sc2 - m2_new), 0.0)
        l2 = l2 * a2 + tl.sum(p2, axis=0)
        m2 = m2_new

        v_ptrs = v_base + s_offs[:, None].to(tl.int64) * stride_vw + d_offs[None, :]
        if PIN_KV_L2:
            v_tile = tl.load(v_ptrs, mask=valid[:, None], other=0.0, eviction_policy="evict_last").to(tl.float32)
        else:
            v_tile = tl.load(v_ptrs, mask=valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)

        acc0 = acc0 * a0 + tl.sum(p0[:, None] * v_tile, axis=0)
        acc1 = acc1 * a1 + tl.sum(p1[:, None] * v_tile, axis=0)
        acc2 = acc2 * a2 + tl.sum(p2[:, None] * v_tile, axis=0)

    b64_out = b.to(tl.int64)
    q_idx64_out = q_idx.to(tl.int64)
    hq0_out = hkv.to(tl.int64) * 3
    if SPLIT_KV == 1:
        o_base = out_ptr + b64_out * stride_ob + q_idx64_out * stride_oq + hq0_out * stride_oh
        if HAS_SINKS:
            tl.store(o_base + d_offs, (acc0 / l0).to(out_ptr.dtype.element_ty))
            tl.store(o_base + stride_oh + d_offs, (acc1 / l1).to(out_ptr.dtype.element_ty))
            tl.store(o_base + 2 * stride_oh + d_offs, (acc2 / l2).to(out_ptr.dtype.element_ty))
        else:
            o0 = tl.where(l0 > 0.0, acc0 / tl.where(l0 > 0.0, l0, 1.0), 0.0)
            o1 = tl.where(l1 > 0.0, acc1 / tl.where(l1 > 0.0, l1, 1.0), 0.0)
            o2 = tl.where(l2 > 0.0, acc2 / tl.where(l2 > 0.0, l2, 1.0), 0.0)
            tl.store(o_base + d_offs, o0.to(out_ptr.dtype.element_ty))
            tl.store(o_base + stride_oh + d_offs, o1.to(out_ptr.dtype.element_ty))
            tl.store(o_base + 2 * stride_oh + d_offs, o2.to(out_ptr.dtype.element_ty))
    else:
        sp_pid64 = sp_pid.to(tl.int64)
        row_base = (b64_out * Q + q_idx64_out) * H_q
        p0_idx = (row_base + hq0_out) * SPLIT_KV + sp_pid64
        p1_idx = (row_base + hq0_out + 1) * SPLIT_KV + sp_pid64
        p2_idx = (row_base + hq0_out + 2) * SPLIT_KV + sp_pid64
        tl.store(part_out_ptr + p0_idx * D + d_offs, acc0)
        tl.store(part_out_ptr + p1_idx * D + d_offs, acc1)
        tl.store(part_out_ptr + p2_idx * D + d_offs, acc2)
        tl.store(part_m_ptr + p0_idx, m0)
        tl.store(part_m_ptr + p1_idx, m1)
        tl.store(part_m_ptr + p2_idx, m2)
        tl.store(part_l_ptr + p0_idx, l0)
        tl.store(part_l_ptr + p1_idx, l1)
        tl.store(part_l_ptr + p2_idx, l2)


@triton.jit(do_not_specialize=["B", "valid_len", "ring_pos", "W", "E", "mask_len", "scaling"])
def _circular_swa_general_splitk_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    sink_ptr,
    qpos_ptr,
    pad_mask_ptr,
    out_ptr,
    part_out_ptr,
    part_m_ptr,
    part_l_ptr,
    B,
    H_q: tl.constexpr,
    H_kv,
    G: tl.constexpr,
    Q,
    D: tl.constexpr,
    W,
    E,
    mask_len,
    ring_pos,
    valid_len,
    scaling,
    stride_qb,
    stride_qh,
    stride_qq,
    stride_qd: tl.constexpr,
    stride_kb,
    stride_kh,
    stride_kw,
    stride_kd: tl.constexpr,
    stride_vb,
    stride_vh,
    stride_vw,
    stride_vd: tl.constexpr,
    stride_rb,
    stride_rh,
    stride_rq,
    stride_rd: tl.constexpr,
    stride_sb,
    stride_sh,
    stride_sq,
    stride_pmb,
    stride_ob,
    stride_oq,
    stride_oh,
    stride_od: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    HAS_REL_BIAS: tl.constexpr,
    HAS_PAD_MASK: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    PIN_KV_L2: tl.constexpr,
    RING_POS_FROM_PTR: tl.constexpr,
    IS_LINEAR: tl.constexpr,
):
    pid0 = tl.program_id(0)
    sp_pid = tl.program_id(1)
    bhq = pid0 // Q
    q_idx = pid0 - bhq * Q
    b = bhq // H_q
    hq = bhq - b * H_q
    hkv = hq // G
    b64 = b.to(tl.int64)
    hq64 = hq.to(tl.int64)
    hkv64 = hkv.to(tl.int64)
    q_idx64 = q_idx.to(tl.int64)
    sp_pid64 = sp_pid.to(tl.int64)

    d_offs = tl.arange(0, D)
    q_base = q_ptr + b64 * stride_qb + hq64 * stride_qh + q_idx64 * stride_qq
    q_vec = tl.load(q_base + d_offs).to(tl.float32) * scaling

    if HAS_SINKS and sp_pid == 0:
        m_val = tl.load(sink_ptr + b64 * stride_sb + hq64 * stride_sh + q_idx64 * stride_sq).to(tl.float32)
        l_val = 1.0
    else:
        m_val = -1e38
        l_val = 0.0

    acc = tl.zeros((D,), dtype=tl.float32)

    if RING_POS_FROM_PTR:  # noqa: SIM108
        r_pos = tl.load(qpos_ptr).to(tl.int32)
    else:
        r_pos = ring_pos

    q_last = r_pos + (Q - 1)
    q_delta = (Q - 1) - q_idx
    q_pos_i = r_pos + q_idx
    if IS_LINEAR:
        eff_W = W
    else:
        eff_W = W
        if q_pos_i + 1 < W:
            eff_W = q_pos_i + 1
    chunk = tl.cdiv(eff_W, SPLIT_KV)
    s_start = sp_pid * chunk
    s_end = s_start + chunk
    if s_end > eff_W:
        s_end = eff_W

    kv_base = b64 * stride_kb + hkv64 * stride_kh
    vv_base = b64 * stride_vb + hkv64 * stride_vh
    stride_kw64 = tl.cast(stride_kw, tl.int64)
    stride_vw64 = tl.cast(stride_vw, tl.int64)

    for s0 in range(s_start, s_end, BLOCK_KV):
        s_offs = s0 + tl.arange(0, BLOCK_KV)
        s_in = s_offs < s_end
        if IS_LINEAR:
            dist_last = (W - 1) - s_offs
            kv_pos = q_last - dist_last
            dist_q = dist_last - q_delta
            valid = s_in & (kv_pos >= 0) & (dist_q >= 0) & (dist_q < valid_len)
        else:
            diff = q_last - s_offs
            rem = diff % W
            dist_last = tl.where(rem < 0, rem + W, rem)
            kv_pos = q_last - dist_last
            dist_q = dist_last - q_delta
            valid = s_in & (kv_pos >= 0) & (dist_last < valid_len) & (dist_q >= 0)

        if HAS_PAD_MASK:
            safe_pos = tl.maximum(kv_pos, 0).to(tl.int64)
            in_bounds = kv_pos < mask_len
            pm = tl.load(pad_mask_ptr + b64 * stride_pmb + safe_pos, mask=valid & in_bounds, other=0)
            valid = valid & in_bounds & (pm != 0)

        k_ptrs = k_ptr + kv_base + s_offs[:, None] * stride_kw64 + d_offs[None, :]
        if PIN_KV_L2:
            k_tile = tl.load(k_ptrs, mask=valid[:, None], other=0.0, eviction_policy="evict_last").to(tl.float32)
        else:
            k_tile = tl.load(k_ptrs, mask=valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)

        qk = tl.sum(k_tile * q_vec[None, :], axis=1)

        if HAS_REL_BIAS:
            in_rel = valid & (dist_q < E)
            safe_dq = tl.where(in_rel, dist_q, 0).to(tl.int64)
            rb = tl.load(
                rel_ptr + b64 * stride_rb + hq64 * stride_rh + q_idx64 * stride_rq + safe_dq, mask=in_rel, other=0.0
            ).to(tl.float32)
            qk = qk + rb

        sc = tl.where(valid, qk, -1e38)
        m_new = tl.maximum(m_val, tl.max(sc, axis=0))
        alpha = tl.exp(m_val - m_new)
        p = tl.where(valid, tl.exp(sc - m_new), 0.0)
        l_val = l_val * alpha + tl.sum(p, axis=0)
        m_val = m_new

        v_ptrs = v_ptr + vv_base + s_offs[:, None] * stride_vw64 + d_offs[None, :]
        if PIN_KV_L2:
            v_tile = tl.load(v_ptrs, mask=valid[:, None], other=0.0, eviction_policy="evict_last").to(tl.float32)
        else:
            v_tile = tl.load(v_ptrs, mask=valid[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)

        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)

    row_base = (b64 * Q + q_idx64) * H_q + hq64
    if SPLIT_KV == 1:
        o_base = out_ptr + b64 * stride_ob + q_idx64 * stride_oq + hq64 * stride_oh
        if HAS_SINKS:
            tl.store(o_base + d_offs, (acc / l_val).to(out_ptr.dtype.element_ty))
        else:
            out_v = tl.where(l_val > 0.0, acc / tl.where(l_val > 0.0, l_val, 1.0), 0.0)
            tl.store(o_base + d_offs, out_v.to(out_ptr.dtype.element_ty))
    else:
        p_idx = row_base * SPLIT_KV + sp_pid64
        tl.store(part_out_ptr + p_idx * D + d_offs, acc)
        tl.store(part_m_ptr + p_idx, m_val)
        tl.store(part_l_ptr + p_idx, l_val)


@triton.jit(do_not_specialize=["N_ROWS"])
def _circular_swa_splitk_reduce_kernel(
    part_out_ptr,
    part_m_ptr,
    part_l_ptr,
    out_ptr,
    N_ROWS,
    D: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    row_pid = tl.program_id(0).to(tl.int64)
    d_offs = tl.arange(0, D)

    m_global = -1e38
    l_global = 0.0
    acc_global = tl.zeros((D,), dtype=tl.float32)

    for sp in range(0, SPLIT_KV):
        p_idx = row_pid * SPLIT_KV + sp
        m_sp = tl.load(part_m_ptr + p_idx)
        l_sp = tl.load(part_l_ptr + p_idx)
        acc_sp = tl.load(part_out_ptr + p_idx * D + d_offs)

        m_new = tl.maximum(m_global, m_sp)
        a_old = tl.exp(m_global - m_new)
        a_new = tl.exp(m_sp - m_new)
        l_global = l_global * a_old + l_sp * a_new
        acc_global = acc_global * a_old + acc_sp * a_new
        m_global = m_new

    out_v = tl.where(l_global > 0.0, acc_global / tl.where(l_global > 0.0, l_global, 1.0), 0.0)
    tl.store(out_ptr + row_pid * D + d_offs, out_v.to(out_ptr.dtype.element_ty))


@torch.library.custom_op("halo_k12::circular_swa_decode_attn", mutates_args=())
def _circular_swa_decode_attn_op(
    query: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor | None,
    q_pos_t: torch.Tensor | None,
    ring_pos: int,
    valid_len: int,
    pad_mask: torch.Tensor | None,
    scaling: float,
    is_linear: bool,
) -> torch.Tensor:
    B, H_q, Q, D = query.shape
    H_kv = k_ring.shape[1]
    W = k_ring.shape[2]
    G = H_q // H_kv

    q_c = query.contiguous()
    k_c = k_ring if k_ring.stride(-1) == 1 else k_ring.contiguous()
    v_c = v_ring if v_ring.stride(-1) == 1 else v_ring.contiguous()
    out = q_c.new_empty((B, Q, H_q, D))

    has_rel = rel_logits is not None and rel_logits.shape[-1] > 0
    has_pad = pad_mask is not None and pad_mask.ndim == 2
    has_sinks = sinks is not None
    ring_pos_from_ptr = q_pos_t is not None

    E = rel_logits.shape[-1] if has_rel else 0
    mask_len = pad_mask.shape[1] if has_pad else 0

    if ring_pos_from_ptr:
        assert q_pos_t is not None
        qpos_c = q_pos_t.reshape(1).to(dtype=torch.int64, device=q_c.device)
        r_pos_arg = 0
        v_len_arg = W if valid_len <= 0 else valid_len
    else:
        qpos_c = q_c
        r_pos_arg = ring_pos
        v_len_arg = (W if is_linear else min(W, ring_pos + Q)) if valid_len <= 0 else valid_len

    use_g3 = G == 3
    # Choose block_kv and split_kv solely from (B, H_kv/H_q, W) — NEVER Q or ring_pos —
    # so Q=1 decode and Q=gamma+1 verify share the exact same Split-K reduction tree and
    # stay bit-exact (max_abs == 0.0 in BF16) on row 0 across all W (including W=256..1024).
    n_base = (B * H_kv) if use_g3 else (B * H_q)

    block_kv: int = 128 if n_base >= 64 else 64
    if block_kv >= W:
        split_kv = 1
    elif n_base <= 8:
        split_kv = 16
    elif n_base <= 16:
        split_kv = 8
    elif n_base <= 48:
        split_kv = 4
    else:
        split_kv = 1

    pin_kv_l2 = Q > 1

    rel_t = rel_logits.contiguous() if has_rel and rel_logits is not None else q_c
    sinks_t = sinks.reshape(B, H_q, Q).contiguous() if has_sinks and sinks is not None else q_c
    pad_t = pad_mask.contiguous() if has_pad and pad_mask is not None else q_c

    if split_kv > 1:
        n_rows = B * Q * H_q
        part_out = torch.empty((n_rows * split_kv, D), device=q_c.device, dtype=torch.float32)
        part_m = torch.empty((n_rows * split_kv,), device=q_c.device, dtype=torch.float32)
        part_l = torch.empty((n_rows * split_kv,), device=q_c.device, dtype=torch.float32)
    else:
        part_out = out
        part_m = sinks_t
        part_l = sinks_t

    stride_rb = rel_t.stride(0) if has_rel else 0
    stride_rh = rel_t.stride(1) if has_rel else 0
    stride_rq = rel_t.stride(2) if has_rel else 0
    stride_rd = rel_t.stride(3) if has_rel else 1
    stride_sb = sinks_t.stride(0) if has_sinks else 0
    stride_sh = sinks_t.stride(1) if has_sinks else 0
    stride_sq = sinks_t.stride(2) if has_sinks else 0
    stride_pmb = pad_t.stride(0) if has_pad else 0

    if use_g3:
        grid = (B * H_kv * Q, split_kv)
        _circular_swa_gqa3_splitk_kernel[grid](
            q_c,
            k_c,
            v_c,
            rel_t,
            sinks_t,
            qpos_c,
            pad_t,
            out,
            part_out,
            part_m,
            part_l,
            B,
            H_kv,
            Q,
            D,
            W,
            E,
            mask_len,
            r_pos_arg,
            v_len_arg,
            float(scaling),
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            stride_rb,
            stride_rh,
            stride_rq,
            stride_rd,
            stride_sb,
            stride_sh,
            stride_sq,
            stride_pmb,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            H_q,
            BLOCK_KV=block_kv,
            SPLIT_KV=split_kv,
            HAS_REL_BIAS=has_rel,
            HAS_PAD_MASK=has_pad,
            HAS_SINKS=has_sinks,
            PIN_KV_L2=pin_kv_l2,
            RING_POS_FROM_PTR=ring_pos_from_ptr,
            IS_LINEAR=is_linear,
            num_warps=8 if block_kv >= 128 else 4,
            num_stages=2,
        )
    else:
        grid = (B * H_q * Q, split_kv)
        _circular_swa_general_splitk_kernel[grid](
            q_c,
            k_c,
            v_c,
            rel_t,
            sinks_t,
            qpos_c,
            pad_t,
            out,
            part_out,
            part_m,
            part_l,
            B,
            H_q,
            H_kv,
            G,
            Q,
            D,
            W,
            E,
            mask_len,
            r_pos_arg,
            v_len_arg,
            float(scaling),
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            stride_rb,
            stride_rh,
            stride_rq,
            stride_rd,
            stride_sb,
            stride_sh,
            stride_sq,
            stride_pmb,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            BLOCK_KV=block_kv,
            SPLIT_KV=split_kv,
            HAS_REL_BIAS=has_rel,
            HAS_PAD_MASK=has_pad,
            HAS_SINKS=has_sinks,
            PIN_KV_L2=pin_kv_l2,
            RING_POS_FROM_PTR=ring_pos_from_ptr,
            IS_LINEAR=is_linear,
            num_warps=4,
            num_stages=2,
        )

    if split_kv > 1:
        n_rows = B * Q * H_q
        _circular_swa_splitk_reduce_kernel[(n_rows,)](
            part_out,
            part_m,
            part_l,
            out,
            n_rows,
            D,
            split_kv,
            num_warps=4,
            num_stages=2,
        )

    return out


@_circular_swa_decode_attn_op.register_fake
def _circular_swa_decode_attn_fake(
    query: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor | None,
    q_pos_t: torch.Tensor | None,
    ring_pos: int,
    valid_len: int,
    pad_mask: torch.Tensor | None,
    scaling: float,
    is_linear: bool,
) -> torch.Tensor:
    del k_ring, v_ring, rel_logits, sinks, q_pos_t, ring_pos, valid_len, pad_mask, scaling, is_linear
    return query.new_empty((query.shape[0], query.shape[2], query.shape[1], query.shape[3]))


def circular_swa_decode_attn(
    query: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor | None,
    q_pos: torch.Tensor | int,
    pad_mask: torch.Tensor | None,
    scaling: float,
    *,
    valid_len: int | None = None,
    is_linear: bool = False,
) -> torch.Tensor:
    """Fused Triton GQA-shared circular SWA decode & multi-token causal verify attention (``1 <= q_len <= 8``)."""
    if torch.is_tensor(q_pos):
        q_pos_t: torch.Tensor | None = q_pos
        ring_pos_int = 0
    else:
        q_pos_t = None
        ring_pos_int = int(q_pos)
    v_len_int = -1 if valid_len is None else int(valid_len)
    pm = pad_mask if (pad_mask is not None and pad_mask.ndim == 2) else None
    return _circular_swa_decode_attn_op(
        query,
        k_ring,
        v_ring,
        rel_logits,
        sinks,
        q_pos_t,
        ring_pos_int,
        v_len_int,
        pm,
        float(scaling),
        bool(is_linear),
    )


# =============================================================================
# Lossless O(1) Circular Ring Buffer Patches (Static + Dynamic SWA Caches)
# =============================================================================


def _find_first_sliding_layer(cache: Any):
    if cache is None or not hasattr(cache, "layers"):
        return None
    if hasattr(cache, "is_sliding") and True in cache.is_sliding:
        return cache.layers[cache.is_sliding.index(True)]
    for layer in cache.layers:
        if getattr(layer, "is_sliding", False):
            return layer
    return None


def _is_circular_layer(layer: Any) -> bool:
    if layer is None or not circular_swa_enabled():
        return False
    if getattr(layer, "record_past", False) or getattr(layer, "_disable_circular_swa", False):
        return False
    if not bool(getattr(layer, "is_sliding", False)):
        return False
    # StaticSlidingWindowLayer caches can span an eager mask/distance preamble (is_compiling=False)
    # and a compiled decoder body (is_compiling=True). When HALO_FUSED_CIRCULAR_SWA=1 is paired with
    # HALO_FUSED_CIRCULAR_SWA_COMPILED=0, keep StaticSlidingWindowLayer on stock linear layout so
    # mask creation, relative distance, KV update, and attention never split-brain across compile boundaries.
    return not (hasattr(layer, "max_cache_len") and not circular_swa_compiled_enabled())


def is_circular_cache(cache: Any) -> bool:
    """Return True iff ``cache`` has sliding layers currently dispatched through circular SWA."""
    return _is_circular_layer(_find_first_sliding_layer(cache))


def _get_ring_window_and_qpos(layer: Any, device: torch.device) -> tuple[int, torch.Tensor]:
    if hasattr(layer, "max_cache_len") and isinstance(layer.max_cache_len, int):
        W = int(layer.max_cache_len)
        if (
            not torch.compiler.is_compiling()
            and not getattr(layer, "_circular_layout_active", False)
            and hasattr(layer, "cumulative_length_int")
        ):
            return W, torch.tensor(int(layer.cumulative_length_int), dtype=torch.long, device=device)
        qpos = layer.cumulative_length
        if not torch.is_tensor(qpos):
            qpos = torch.tensor(int(qpos), dtype=torch.long, device=device)
        elif qpos.device != device or qpos.dtype != torch.long:
            qpos = qpos.to(device=device, dtype=torch.long)
        return W, qpos

    W = int(layer.sliding_window)
    cur_len = int(layer.cumulative_length)
    qpos_t = getattr(layer, "_circular_pos_t", None)
    if qpos_t is None or qpos_t.device != device:
        qpos_t = torch.tensor(cur_len, dtype=torch.long, device=device)
        layer._circular_pos_t = qpos_t
        layer._circular_pos_t_val = cur_len
    elif getattr(layer, "_circular_pos_t_val", None) != cur_len:
        qpos_t.fill_(cur_len)
        layer._circular_pos_t_val = cur_len
    return W, qpos_t


def _build_circular_additive_mask(
    layer: Any,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    W, qpos = _get_ring_window_and_qpos(layer, device)
    slots = torch.arange(W, device=device, dtype=torch.long)
    dist = torch.remainder(qpos - slots, W)
    kv_pos = qpos - dist  # [W]; < 0 for unwritten pre-wrap slots
    valid = (kv_pos >= 0).unsqueeze(0)  # [1, W]
    if attention_mask is not None and attention_mask.ndim == 2:
        mask_len = attention_mask.shape[1]
        safe_pos = kv_pos.clamp(min=0, max=mask_len - 1)
        valid = valid & (kv_pos < mask_len).unsqueeze(0) & attention_mask[:, safe_pos].bool()
    else:
        valid = valid.expand(batch_size, -1)
    zero = torch.zeros((), dtype=dtype, device=device)
    neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(valid[:, None, None, :], zero, neg_inf)


def _build_circular_verify_additive_mask(
    layer: Any,
    batch_size: int,
    q_len: int,
    device: torch.device,
    dtype: torch.dtype,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Build compile-safe 4D additive mask for ``1 < q_len < W`` circular ``StaticSlidingWindowLayer``
    in Regime 1 (``cur >= W``) and Regime 3 (``cur + q_len <= W``); return ``None`` for Regime 2
    so caller falls back to upstream crossing-window mask."""
    W = int(layer.max_cache_len)
    if not torch.compiler.is_compiling():
        layer.cumulative_length_int = int(layer.cumulative_length.item())
    cur_int = layer.cumulative_length_int
    if cur_int >= W:
        kv_len = W + q_len - 1
        q_rel = torch.arange(q_len, device=device, dtype=torch.long) + (W - 1)
        kv_rel = torch.arange(kv_len, device=device, dtype=torch.long)
        dist = q_rel[:, None] - kv_rel[None, :]
        valid = (dist >= 0) & (dist < W)
        if attention_mask is not None and attention_mask.ndim == 2:
            _, qpos = _get_ring_window_and_qpos(layer, device)
            kv_abs = (qpos - (W - 1)) + kv_rel
            mask_len = attention_mask.shape[1]
            safe_pos = kv_abs.clamp(min=0, max=mask_len - 1)
            pad_ok = (kv_abs >= 0).unsqueeze(0) & (kv_abs < mask_len).unsqueeze(0) & attention_mask[:, safe_pos].bool()
            valid_4d = valid[None, None, :, :] & pad_ok[:, None, None, :]
        else:
            valid_4d = valid[None, None, :, :].expand(batch_size, 1, q_len, kv_len)
    elif cur_int + q_len <= W:
        _, qpos = _get_ring_window_and_qpos(layer, device)
        q_abs = torch.arange(q_len, device=device, dtype=torch.long) + qpos
        kv_abs = torch.arange(W, device=device, dtype=torch.long)
        dist = q_abs[:, None] - kv_abs[None, :]
        valid = (dist >= 0) & (dist < W)
        if attention_mask is not None and attention_mask.ndim == 2:
            mask_len = attention_mask.shape[1]
            safe_pos = kv_abs.clamp(min=0, max=mask_len - 1)
            pad_ok = (kv_abs < mask_len).unsqueeze(0) & attention_mask[:, safe_pos].bool()
            valid_4d = valid[None, None, :, :] & pad_ok[:, None, None, :]
        else:
            valid_4d = valid[None, None, :, :].expand(batch_size, 1, q_len, W)
    else:
        return None
    zero = torch.zeros((), dtype=dtype, device=device)
    neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(valid_4d, zero, neg_inf)


def _unrotate_static_layer_to_linear(layer: Any) -> None:
    """Convert an eager circular ``StaticSlidingWindowLayer`` back to stock linear layout in-place."""
    if not getattr(layer, "_circular_layout_active", False):
        return
    if not getattr(layer, "is_initialized", False):
        layer._circular_layout_active = False
        return
    W = int(layer.max_cache_len)
    cur = int(layer.cumulative_length.item())
    layer.cumulative_length_int = cur
    if cur > W:
        shift = cur % W
        if shift != 0:
            layer.keys.copy_(layer.keys.roll(-shift, dims=-2))
            layer.values.copy_(layer.values.roll(-shift, dims=-2))
        layer.cumulative_length.fill_(W)
    layer._circular_layout_active = False


def _circular_static_swa_update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
    disabled = getattr(self, "_disable_circular_swa", False)
    if disabled or not circular_swa_enabled() or not circular_swa_compiled_enabled():
        if not torch.compiler.is_compiling() and getattr(self, "_circular_layout_active", False):
            _unrotate_static_layer_to_linear(self)
        return _ORIG_STATIC_UPDATE(self, key_states, value_states, *args, **kwargs)

    kv_length = key_states.shape[-2]
    W = self.max_cache_len

    # Fast O(1) single-token circular decode path:
    # ZERO .roll(-1), ZERO .copy_(), ZERO Python int read/write -> 0 graph breaks & 0 recompiles!
    if kv_length == 1:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if not torch.compiler.is_compiling() and not getattr(self, "_circular_layout_active", False):
            start = int(self.cumulative_length_int)
            if start > W:
                # One-time conversion from stock linear prefill buffer to circular slot invariant (p -> p % W).
                shift = start % W
                if shift != 0:
                    self.keys.copy_(self.keys.roll(shift, dims=-2))
                    self.values.copy_(self.values.roll(shift, dims=-2))
                self.cumulative_length.fill_(start)
            self._circular_layout_active = True
        write_idx = torch.remainder(self.cumulative_length, W).reshape(1)
        self.keys.index_copy_(2, write_idx, key_states)
        self.values.index_copy_(2, write_idx, value_states)
        self.cumulative_length.add_(1)
        if not torch.compiler.is_compiling():
            self.cumulative_length_int += 1
        return self.keys, self.values

    # Multi-token prefill / continuation:
    # When compiled circular SWA is NOT opted in and this layer is not yet circular, keep stock linear
    # layout during prefill so downstream compiled decode (HALO_FUSED_CIRCULAR_SWA_COMPILED=0) and
    # rollback managers always see exact stock layout with zero layout mismatch.
    if not circular_swa_compiled_enabled() and not getattr(self, "_circular_layout_active", False):
        return _ORIG_STATIC_UPDATE(self, key_states, value_states, *args, **kwargs)

    if not self.is_initialized:
        self.lazy_initialization(key_states, value_states)

    # Compile-safe O(kv_length) circular path for already-active circular layers with kv_length < W
    # (e.g. compiled Theseus verify_q with q=gamma+1 or draft_q2 with q=2):
    # All ring indexing and length updates use ONLY the static-address tensor self.cumulative_length
    # (zero Python-int arange/fill_ constants -> 0 graph breaks and 0 steady-state recompiles).
    if getattr(self, "_circular_layout_active", False) and kv_length < W:
        if not torch.compiler.is_compiling():
            self.cumulative_length_int = int(self.cumulative_length.item())
        current_length = self.cumulative_length_int
        is_full = current_length >= W
        self.cumulative_length_int = current_length + kv_length

        if is_full:
            prev_slots = torch.remainder(
                self.cumulative_length + torch.arange(-(W - 1), 0, device=self.device, dtype=torch.long), W
            )
            prev_k = self.keys.index_select(2, prev_slots)
            prev_v = self.values.index_select(2, prev_slots)
            full_k = torch.cat((prev_k, key_states), dim=-2)
            full_v = torch.cat((prev_v, value_states), dim=-2)
            write_slots = torch.remainder(
                self.cumulative_length + torch.arange(kv_length, device=self.device, dtype=torch.long), W
            )
            self.keys.index_copy_(2, write_slots, key_states)
            self.values.index_copy_(2, write_slots, value_states)
            self.cumulative_length.add_(kv_length)
            return full_k, full_v

        if current_length + kv_length <= W:
            write_slots = self.cumulative_length + torch.arange(kv_length, device=self.device, dtype=torch.long)
            self.keys.index_copy_(2, write_slots, key_states)
            self.values.index_copy_(2, write_slots, value_states)
            self.cumulative_length.add_(kv_length)
            return self.keys, self.values

        # Regime 2 (single window-crossing update: 0 < current_length < W < current_length + kv_length).
        prev_k = self.keys[:, :, :current_length, :]
        prev_v = self.values[:, :, :current_length, :]
        full_k = torch.cat((prev_k, key_states), dim=-2)
        full_v = torch.cat((prev_v, value_states), dim=-2)
        write_slots = torch.remainder(
            self.cumulative_length + torch.arange(kv_length, device=self.device, dtype=torch.long), W
        )
        self.keys.index_copy_(2, write_slots, key_states)
        self.values.index_copy_(2, write_slots, value_states)
        self.cumulative_length.add_(kv_length)
        return full_k, full_v

    start = int(self.cumulative_length_int) if torch.compiler.is_compiling() else int(self.cumulative_length.item())
    end = start + kv_length
    self.cumulative_length_int = end

    if start == 0 and end <= W:
        pos = torch.arange(kv_length, device=self.device, dtype=torch.long)
        self.keys.index_copy_(2, pos, key_states)
        self.values.index_copy_(2, pos, value_states)
        self.cumulative_length.fill_(end)
        self._circular_layout_active = True
        return self.keys, self.values

    if start == 0:
        full_k, full_v = key_states, value_states
    else:
        n_prev = min(start, W - 1)
        if getattr(self, "_circular_layout_active", False) or start < W:
            prev_slots = torch.remainder(torch.arange(start - n_prev, start, device=self.device, dtype=torch.long), W)
            prev_k = self.keys.index_select(2, prev_slots)
            prev_v = self.values.index_select(2, prev_slots)
        else:
            # Stock linear layout with start >= W (e.g. ZeroCopyPrefixStaticCache seeded prefix_len >= W):
            # active W - 1 prefix tokens sit at linear slots [1 : W].
            prev_k = self.keys[:, :, 1:, :]
            prev_v = self.values[:, :, 1:, :]
        full_k = torch.cat((prev_k, key_states), dim=-2)
        full_v = torch.cat((prev_v, value_states), dim=-2)

    # Maintain exact ring invariant: logical position p sits at physical slot p % W
    n_keep = min(end, W)
    tail_k = full_k[:, :, -n_keep:, :]
    tail_v = full_v[:, :, -n_keep:, :]
    slots = torch.remainder(torch.arange(end - n_keep, end, device=self.device, dtype=torch.long), W)
    self.keys.index_copy_(2, slots, tail_k)
    self.values.index_copy_(2, slots, tail_v)
    self.cumulative_length.fill_(end)
    self._circular_layout_active = True

    if end <= W:
        return self.keys, self.values
    return full_k, full_v


def _circular_static_get_seq_length(self):
    if not self.is_initialized:
        return 0
    if torch.compiler.is_compiling() and circular_swa_enabled() and not getattr(self, "_disable_circular_swa", False):
        return self.cumulative_length
    if getattr(self, "_circular_layout_active", False):
        val = int(self.cumulative_length.item())
        self.cumulative_length_int = val
        return val
    return _ORIG_STATIC_GET_SEQ_LEN(self)


def _circular_static_get_mask_sizes(self, query_length: int) -> tuple[int, int]:
    # Under torch.compile q_len=1 circular decode, sliding attention uses _circular_create_sliding_window_causal_mask
    # and _circular_get_relative_distance directly; returning constant (W, 0) prevents Dynamo from guarding on
    # self.cumulative_length_int when an all-sliding model falls back to layer 0 for unused full-attention metadata.
    if (
        query_length == 1
        and torch.compiler.is_compiling()
        and circular_swa_enabled()
        and not getattr(self, "_disable_circular_swa", False)
    ):
        return self.max_cache_len, 0
    if (
        not torch.compiler.is_compiling()
        and getattr(self, "_circular_layout_active", False)
        and getattr(self, "is_initialized", False)
    ):
        self.cumulative_length_int = int(self.cumulative_length.item())
    return _ORIG_STATIC_GET_MASK_SIZES(self, query_length)


def _circular_static_crop(self, tokens_to_remove: int) -> None:
    _ORIG_STATIC_CROP(self, tokens_to_remove)
    if self.is_initialized and torch.is_tensor(self.cumulative_length):
        self.cumulative_length_int = int(self.cumulative_length.item())


def _circular_static_reset(self) -> None:
    _ORIG_STATIC_RESET(self)
    self._circular_layout_active = False
    if torch.is_tensor(self.cumulative_length):
        self.cumulative_length.zero_()


def _circular_dynamic_swa_update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
    if (
        not circular_swa_enabled()
        or getattr(self, "record_past", False)
        or getattr(self, "_disable_circular_swa", False)
    ):
        if getattr(self, "_circular_layout_active", False):
            linearize_circular_swa_layer(self)
        return _ORIG_DYNAMIC_UPDATE(self, key_states, value_states, *args, **kwargs)

    W = int(self.sliding_window)
    B, H_kv, kv_length, D = key_states.shape
    dev = key_states.device

    ring_k = getattr(self, "_circular_ring_k", None)
    ring_v = getattr(self, "_circular_ring_v", None)
    needs_sync = (
        not self.is_initialized
        or ring_k is None
        or ring_v is None
        or ring_k is not self.keys
        or ring_v is not self.values
        or ring_k.shape[0] != B
        or ring_k.device != dev
    )
    if needs_sync:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        cur_len = int(self.cumulative_length)
        self._circular_pos_t = torch.tensor(cur_len, dtype=torch.long, device=dev)
        self._circular_pos_t_val = cur_len
        if (
            getattr(self, "_circular_layout_active", False)
            and torch.is_tensor(self.keys)
            and torch.is_tensor(self.values)
            and tuple(self.keys.shape) == (B, H_kv, W, D)
            and tuple(self.values.shape) == (B, H_kv, W, D)
        ):
            # Consumer (e.g. select_cache_rows / _compact_dynamic_cache / _concat_dynamic_caches /
            # batch_select_indices) replaced self.keys/self.values while preserving ring layout.
            ring_k = self.keys.to(device=dev, dtype=key_states.dtype)
            ring_v = self.values.to(device=dev, dtype=value_states.dtype)
            if ring_k._is_view() or any(s == 0 for s in ring_k.stride()):
                ring_k = ring_k.clone()
            if ring_v._is_view() or any(s == 0 for s in ring_v.stride()):
                ring_v = ring_v.clone()
            self._circular_ring_k = ring_k
            self._circular_ring_v = ring_v
            self.keys = ring_k
            self.values = ring_v
        else:
            ring_k = torch.zeros((B, H_kv, W, D), dtype=key_states.dtype, device=dev)
            ring_v = torch.zeros((B, H_kv, W, D), dtype=value_states.dtype, device=dev)
            self._circular_ring_k = ring_k
            self._circular_ring_v = ring_v
            # If cache already had linear tokens (e.g. merged prefix cache), seed them into circular slots.
            if cur_len > 0 and torch.is_tensor(self.keys) and self.keys.shape[-2] > 0:
                n_exist = min(cur_len, int(self.keys.shape[-2]), W)
                start_p = cur_len - n_exist
                slots = torch.remainder(torch.arange(start_p, cur_len, device=dev, dtype=torch.long), W)
                ring_k.index_copy_(2, slots, self.keys[:, :, -n_exist:, :].to(device=dev, dtype=key_states.dtype))
                ring_v.index_copy_(2, slots, self.values[:, :, -n_exist:, :].to(device=dev, dtype=value_states.dtype))

    start = int(self.cumulative_length)
    end = start + kv_length

    if kv_length == 1:
        slot = start % W
        ring_k[:, :, slot : slot + 1, :].copy_(key_states)
        ring_v[:, :, slot : slot + 1, :].copy_(value_states)
        self.cumulative_length = end
        self._circular_pos_t.fill_(end)
        self._circular_pos_t_val = end
        self.keys = ring_k
        self.values = ring_v
        self._circular_layout_active = True
        return ring_k, ring_v

    # Multi-token prefill / continuation
    if start == 0:
        full_k, full_v = key_states, value_states
    else:
        n_prev = min(start, W - 1)
        prev_slots = torch.remainder(torch.arange(start - n_prev, start, device=dev, dtype=torch.long), W)
        prev_k = ring_k.index_select(2, prev_slots)
        prev_v = ring_v.index_select(2, prev_slots)
        full_k = torch.cat((prev_k, key_states), dim=-2)
        full_v = torch.cat((prev_v, value_states), dim=-2)

    n_keep = min(end, W)
    tail_k = full_k[:, :, -n_keep:, :]
    tail_v = full_v[:, :, -n_keep:, :]
    slots = torch.remainder(torch.arange(end - n_keep, end, device=dev, dtype=torch.long), W)
    ring_k.index_copy_(2, slots, tail_k)
    ring_v.index_copy_(2, slots, tail_v)
    self.cumulative_length = end
    self._circular_pos_t.fill_(end)
    self._circular_pos_t_val = end
    self.keys = ring_k
    self.values = ring_v
    self._circular_layout_active = True
    return full_k, full_v


def _circular_dynamic_reset(self) -> None:
    _ORIG_DYNAMIC_RESET(self)
    self._circular_ring_k = None
    self._circular_ring_v = None
    self._circular_layout_active = False
    self._circular_pos_t_val = 0
    if hasattr(self, "_circular_pos_t") and torch.is_tensor(self._circular_pos_t):
        self._circular_pos_t.zero_()


def _circular_dynamic_batch_select_indices(self, indices: torch.Tensor) -> None:
    _ORIG_DYNAMIC_BATCH_SELECT(self, indices)
    if getattr(self, "_circular_layout_active", False):
        self._circular_ring_k = self.keys
        self._circular_ring_v = self.values
        pos_t = getattr(self, "_circular_pos_t", None)
        if torch.is_tensor(pos_t):
            self._circular_pos_t = pos_t.clone()


def _circular_dynamic_crop(self, max_length: int) -> None:
    if getattr(self, "_circular_layout_active", False):
        linearize_circular_swa_layer(self)
    _ORIG_DYNAMIC_CROP(self, max_length)


def _circular_get_relative_distance(upstream):
    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds: torch.Tensor, cache, is_sliding: bool) -> torch.Tensor:
        q_len = inputs_embeds.shape[1]
        if is_sliding and cache is not None and 1 <= q_len <= _MAX_FUSED_VERIFY_Q_LEN:
            layer = _find_first_sliding_layer(cache)
            if _is_circular_layer(layer):
                if q_len == 1:
                    W, qpos = _get_ring_window_and_qpos(layer, inputs_embeds.device)
                    slots = torch.arange(W, device=inputs_embeds.device, dtype=torch.long)
                    return torch.remainder(qpos - slots, W).unsqueeze(0)
                if (
                    hasattr(layer, "max_cache_len")
                    and getattr(layer, "is_initialized", False)
                    and getattr(layer, "_circular_layout_active", False)
                    and q_len < int(layer.max_cache_len)
                ):
                    W = int(layer.max_cache_len)
                    if not torch.compiler.is_compiling():
                        layer.cumulative_length_int = int(layer.cumulative_length.item())
                    cur_int = layer.cumulative_length_int
                    dev = inputs_embeds.device
                    if cur_int >= W:
                        kv_len = W + q_len - 1
                        q_rel = torch.arange(q_len, device=dev, dtype=torch.long) + (W - 1)
                        kv_rel = torch.arange(kv_len, device=dev, dtype=torch.long)
                        return q_rel[:, None] - kv_rel[None, :]
                    if cur_int + q_len <= W:
                        _, qpos = _get_ring_window_and_qpos(layer, dev)
                        q_abs = torch.arange(q_len, device=dev, dtype=torch.long) + qpos
                        kv_abs = torch.arange(W, device=dev, dtype=torch.long)
                        return q_abs[:, None] - kv_abs[None, :]
        return upstream(inputs_embeds, cache, is_sliding)

    return get_relative_distance


def _can_skip_4d_mask_for_triton(
    config: Any,
    inputs_embeds: torch.Tensor,
    kwargs: dict[str, Any],
    layer: Any = None,
) -> bool:
    if not (
        circular_swa_triton_attn_enabled()
        and inputs_embeds.is_cuda
        and type(inputs_embeds) is torch.Tensor
        and not torch.is_grad_enabled()
    ):
        return False
    if layer is not None and not _is_circular_layer(layer):
        return False
    if (layer is None or hasattr(layer, "max_cache_len")) and not circular_swa_compiled_enabled():
        return False
    if kwargs.get("output_attentions", False):
        return False
    head_dim = getattr(config, "swa_head_dim", getattr(config, "head_dim", 0))
    return isinstance(head_dim, int) and head_dim > 0 and (head_dim & (head_dim - 1)) == 0


def _circular_create_sliding_window_causal_mask(upstream):
    @functools.wraps(upstream)
    def create_sliding_window_causal_mask(
        config,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cache=None,
        position_ids=None,
        **kwargs,
    ):
        q_len = inputs_embeds.shape[1]
        if cache is not None and 1 <= q_len <= _MAX_FUSED_VERIFY_Q_LEN:
            layer = _find_first_sliding_layer(cache)
            if _is_circular_layer(layer):
                # If fused Triton circular SWA attention will consume this step (q_len == 1 decode or
                # 1 < q_len <= 8 causal verify), pass 2D pad mask directly (skipping [B, 1, Q, W] allocation!).
                if _can_skip_4d_mask_for_triton(config, inputs_embeds, kwargs, layer=layer):
                    return attention_mask
                if q_len == 1:
                    return _build_circular_additive_mask(
                        layer, inputs_embeds.shape[0], inputs_embeds.device, inputs_embeds.dtype, attention_mask
                    )
                if (
                    hasattr(layer, "max_cache_len")
                    and getattr(layer, "is_initialized", False)
                    and getattr(layer, "_circular_layout_active", False)
                    and (attention_mask is None or attention_mask.ndim == 2)
                    and q_len < int(layer.max_cache_len)
                ):
                    verify_mask = _build_circular_verify_additive_mask(
                        layer,
                        inputs_embeds.shape[0],
                        q_len,
                        inputs_embeds.device,
                        inputs_embeds.dtype,
                        attention_mask,
                    )
                    if verify_mask is not None:
                        return verify_mask
        return upstream(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )

    return create_sliding_window_causal_mask


def wrap_circular_sliding_attention_forward(upstream):
    """Wrap an Inkling-2 sliding attention ``forward`` to use fused Triton circular SWA decode/verify on CUDA."""

    @functools.wraps(upstream)
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        relative_distance: torch.Tensor,
        conv_mask: torch.Tensor | None = None,
        cache=None,
        key_hidden_states: torch.Tensor | None = None,
        value_hidden_states: torch.Tensor | None = None,
        cache_offset: int = 0,
        **kwargs,
    ):
        q_len = hidden_states.shape[1]
        if cache is not None and 1 <= q_len <= _MAX_FUSED_VERIFY_Q_LEN:
            cache_layer_idx = self.layer_idx + cache_offset
            layer = cache.layers[cache_layer_idx]
            if _is_circular_layer(layer):
                use_triton = (
                    circular_swa_triton_attn_enabled()
                    and hidden_states.is_cuda
                    and type(hidden_states) is torch.Tensor
                    and (key_hidden_states is None or type(key_hidden_states) is torch.Tensor)
                    and (value_hidden_states is None or type(value_hidden_states) is torch.Tensor)
                    and not self.training
                    and not torch.is_grad_enabled()
                    and not kwargs.get("output_attentions", False)
                    and (attention_mask is None or (type(attention_mask) is torch.Tensor and attention_mask.ndim == 2))
                )
                if use_triton:
                    k_in = hidden_states if key_hidden_states is None else key_hidden_states
                    v_in = hidden_states if value_hidden_states is None else value_hidden_states
                    input_shape = hidden_states.shape[:-1]

                    query_states = self.q_proj(hidden_states, kwargs["position_ids"])
                    D = query_states.shape[-1]
                    H_q = query_states.shape[1]
                    if D > 0 and (D & (D - 1)) == 0:
                        key_states = self.k_proj(
                            k_in, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
                        )
                        value_states = self.v_proj(
                            v_in, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
                        )
                        H_kv = key_states.shape[1]
                        if H_q % H_kv == 0 and key_states.shape[-1] == D and value_states.shape[-1] == D:
                            k_buf, v_buf = cache.update(key_states, value_states, cache_layer_idx, kwargs=kwargs)

                            # Compact relative logits [B, H_q, Q, rel_extent] — ZERO [B, H_q, Q, W] gather!
                            rpb = getattr(self, "relative_position_bias", None)
                            if rpb is not None:
                                rel_states = rpb.linear(hidden_states).view(
                                    *hidden_states.shape[:-1], rpb.num_heads, -1
                                )
                                rel_states = rpb.norm(rel_states, kwargs["position_ids"])
                                rel_logits: torch.Tensor | None = (rel_states @ rpb.proj).transpose(1, 2)
                            else:
                                rel_logits = None
                            sink_proj = getattr(self, "sink_proj", None)
                            sinks = (
                                sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
                                if sink_proj is not None
                                else None
                            )

                            W_win, qpos_after = _get_ring_window_and_qpos(layer, hidden_states.device)
                            ring_pos_t = qpos_after - q_len
                            is_linear = q_len > 1 and (k_buf is not layer.keys)
                            valid_len_arg = W_win if is_linear else None

                            attn_output = circular_swa_decode_attn(
                                query_states,
                                k_buf,
                                v_buf,
                                rel_logits,
                                sinks,
                                ring_pos_t,
                                attention_mask,
                                float(self.scaling),
                                valid_len=valid_len_arg,
                                is_linear=is_linear,
                            )
                            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                            attn_output = self.o_proj(attn_output, hidden_states)
                            return attn_output, None
                # Safety net: if the mask builder deferred 4D materialization for Triton but this layer fell
                # back to upstream (e.g. self.training or output_attentions=True), build the 4D mask now.
                if q_len == 1 and (attention_mask is None or attention_mask.ndim == 2):
                    attention_mask = _build_circular_additive_mask(
                        layer, hidden_states.shape[0], hidden_states.device, hidden_states.dtype, attention_mask
                    )
                elif q_len > 1 and (attention_mask is None or attention_mask.ndim == 2):
                    attention_mask = _ORIG_CREATE_SWA_MASK_MU(
                        config=self.config,
                        inputs_embeds=hidden_states,
                        attention_mask=attention_mask,
                        cache=cache,
                        position_ids=kwargs.get("position_ids"),
                    )

        return upstream(
            self,
            hidden_states,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            key_hidden_states=key_hidden_states,
            value_hidden_states=value_hidden_states,
            cache_offset=cache_offset,
            **kwargs,
        )

    return forward


def install_circular_swa_patches() -> None:
    """Install lossless ``O(1)`` circular SWA patches on transformers cache + Inkling-2 attention (idempotent)."""
    global _PATCHED
    global \
        _ORIG_STATIC_UPDATE, \
        _ORIG_STATIC_GET_SEQ_LEN, \
        _ORIG_STATIC_GET_MASK_SIZES, \
        _ORIG_STATIC_CROP, \
        _ORIG_STATIC_RESET
    global _ORIG_DYNAMIC_UPDATE, _ORIG_DYNAMIC_RESET, _ORIG_DYNAMIC_BATCH_SELECT, _ORIG_DYNAMIC_CROP
    global _ORIG_GET_REL_DIST_LOOP, _ORIG_GET_REL_DIST_BASE
    global _ORIG_CREATE_SWA_MASK_LOOP, _ORIG_CREATE_SWA_MASK_BASE, _ORIG_CREATE_SWA_MASK_MU

    if _PATCHED:
        return

    _ORIG_STATIC_UPDATE = cu.StaticSlidingWindowLayer.update
    _ORIG_STATIC_GET_SEQ_LEN = cu.StaticSlidingWindowLayer.get_seq_length
    _ORIG_STATIC_GET_MASK_SIZES = cu.StaticSlidingWindowLayer.get_mask_sizes
    _ORIG_STATIC_CROP = cu.StaticSlidingWindowLayer.crop
    _ORIG_STATIC_RESET = cu.StaticSlidingWindowLayer.reset
    cu.StaticSlidingWindowLayer.update = _circular_static_swa_update
    cu.StaticSlidingWindowLayer.get_seq_length = _circular_static_get_seq_length
    cu.StaticSlidingWindowLayer.get_mask_sizes = _circular_static_get_mask_sizes
    cu.StaticSlidingWindowLayer.crop = _circular_static_crop
    cu.StaticSlidingWindowLayer.reset = _circular_static_reset

    _ORIG_DYNAMIC_UPDATE = cu.DynamicSlidingWindowLayer.update
    _ORIG_DYNAMIC_RESET = cu.DynamicSlidingWindowLayer.reset
    cu.DynamicSlidingWindowLayer.update = _circular_dynamic_swa_update
    cu.DynamicSlidingWindowLayer.reset = _circular_dynamic_reset
    if hasattr(cu.DynamicSlidingWindowLayer, "batch_select_indices"):
        _ORIG_DYNAMIC_BATCH_SELECT = cu.DynamicSlidingWindowLayer.batch_select_indices
        cu.DynamicSlidingWindowLayer.batch_select_indices = _circular_dynamic_batch_select_indices
    if hasattr(cu.DynamicSlidingWindowLayer, "crop"):
        _ORIG_DYNAMIC_CROP = cu.DynamicSlidingWindowLayer.crop
        cu.DynamicSlidingWindowLayer.crop = _circular_dynamic_crop

    _ORIG_GET_REL_DIST_LOOP = m_loop.get_relative_distance
    _ORIG_GET_REL_DIST_BASE = m_base.get_relative_distance
    m_loop.get_relative_distance = _circular_get_relative_distance(_ORIG_GET_REL_DIST_LOOP)
    m_base.get_relative_distance = _circular_get_relative_distance(_ORIG_GET_REL_DIST_BASE)

    _ORIG_CREATE_SWA_MASK_LOOP = m_loop.create_sliding_window_causal_mask
    _ORIG_CREATE_SWA_MASK_BASE = getattr(m_base, "create_sliding_window_causal_mask", None)
    _ORIG_CREATE_SWA_MASK_MU = mu.create_sliding_window_causal_mask
    patched_mask_fn = _circular_create_sliding_window_causal_mask(_ORIG_CREATE_SWA_MASK_MU)
    m_loop.create_sliding_window_causal_mask = patched_mask_fn
    if _ORIG_CREATE_SWA_MASK_BASE is not None:
        m_base.create_sliding_window_causal_mask = patched_mask_fn
    mu.create_sliding_window_causal_mask = patched_mask_fn
    mask_map = getattr(mu, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", None)
    if isinstance(mask_map, dict):
        hybrid_sliding = mask_map.get("hybrid_sliding")
        if isinstance(hybrid_sliding, dict) and "sliding_attention" in hybrid_sliding:
            hybrid_sliding["sliding_attention"] = patched_mask_fn

    _PATCHED = True
