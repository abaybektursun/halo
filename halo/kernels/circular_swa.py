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
and fused Triton circular SWA decode attention for Inkling-2 / Inkling-2-Mini. Default-on for eager
(``HALO_FUSED_CIRCULAR_SWA``) and compiled decode (``HALO_FUSED_CIRCULAR_SWA_COMPILED``)."""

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
    "install_circular_swa_patches",
    "is_circular_cache",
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


def disable_circular_swa_on_cache(cache: Any) -> None:
    """Mark all layers of ``cache`` to stay in stock linear sliding-window layout (e.g. rollback-managed caches),
    unrotating any ``StaticSlidingWindowLayer`` already in circular layout."""
    if cache is None or not hasattr(cache, "layers"):
        return
    for layer in cache.layers:
        if getattr(layer, "_circular_layout_active", False) and hasattr(layer, "max_cache_len"):
            _unrotate_static_layer_to_linear(layer)
        layer._disable_circular_swa = True


# =============================================================================
# Fused Triton Circular SWA Decode Attention Kernel (q_len == 1, online sink softmax)
# =============================================================================


@triton.jit(do_not_specialize=["W", "E", "mask_len", "scaling"])
def _circular_swa_decode_attn_splitk_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    sink_ptr,
    qpos_ptr,
    pad_mask_ptr,
    part_out_ptr,
    part_m_ptr,
    part_l_ptr,
    B,
    H_q,
    H_kv,
    W,
    E,
    mask_len,
    scaling,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_kw,
    stride_vb,
    stride_vh,
    stride_vw,
    stride_rb,
    stride_rh,
    stride_sb,
    stride_sh,
    stride_pmb,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    HAS_PAD_MASK: tl.constexpr,
):
    bh_pid = tl.program_id(0)
    sp_pid = tl.program_id(1)

    b = bh_pid // H_q
    hq = bh_pid - b * H_q
    hkv = hq // G

    d_offs = tl.arange(0, D)
    q = tl.load(q_ptr + b * stride_qb + hq * stride_qh + d_offs).to(tl.float32) * scaling

    q_pos = tl.load(qpos_ptr).to(tl.int64)

    if sp_pid == 0:
        m_i = tl.load(sink_ptr + b * stride_sb + hq * stride_sh).to(tl.float32)
        l_i = 1.0
    else:
        m_i = -1e38
        l_i = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)

    chunk = tl.cdiv(W, SPLIT_KV)
    s_start = sp_pid * chunk
    s_end = tl.minimum(s_start + chunk, W)

    k_base = k_ptr + b * stride_kb + hkv * stride_kh
    v_base = v_ptr + b * stride_vb + hkv * stride_vh
    rel_base = rel_ptr + b * stride_rb + hq * stride_rh

    for s0 in range(s_start, s_end, BLOCK_KV):
        s_offs = s0 + tl.arange(0, BLOCK_KV)
        s_in = s_offs < s_end

        # Exact mathematical circular distance: d(s) = (q_pos - s) mod W in [0, W - 1]
        diff = q_pos - s_offs.to(tl.int64)
        rem = diff % W
        dist = tl.where(rem < 0, rem + W, rem)
        kv_pos = q_pos - dist

        valid = s_in & (kv_pos >= 0)
        if HAS_PAD_MASK:
            safe_pos = tl.maximum(kv_pos, 0)
            in_bounds = kv_pos < mask_len
            pm = tl.load(pad_mask_ptr + b * stride_pmb + safe_pos, mask=valid & in_bounds, other=0)
            valid = valid & in_bounds & (pm != 0)

        k_tile = tl.load(
            k_base + s_offs[:, None] * stride_kw + d_offs[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        qk = tl.sum(k_tile * q[None, :], axis=1)

        in_rel = valid & (dist < E)
        rb = tl.load(rel_base + dist, mask=in_rel, other=0.0).to(tl.float32)
        scores = tl.where(valid, qk + rb, -1e38)

        block_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)

        v_tile = tl.load(
            v_base + s_offs[:, None] * stride_vw + d_offs[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    if SPLIT_KV == 1:
        out_val = (acc / l_i).to(part_out_ptr.dtype.element_ty)
        tl.store(part_out_ptr + bh_pid * D + d_offs, out_val)
    else:
        p_idx = bh_pid * SPLIT_KV + sp_pid
        tl.store(part_out_ptr + p_idx * D + d_offs, acc)
        tl.store(part_m_ptr + p_idx, m_i)
        tl.store(part_l_ptr + p_idx, l_i)


@triton.jit
def _circular_swa_splitk_reduce_kernel(
    part_out_ptr,
    part_m_ptr,
    part_l_ptr,
    out_ptr,
    D: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    bh_pid = tl.program_id(0)
    d_offs = tl.arange(0, D)

    sp_offs = tl.arange(0, SPLIT_KV)
    ms = tl.load(part_m_ptr + bh_pid * SPLIT_KV + sp_offs)
    ls = tl.load(part_l_ptr + bh_pid * SPLIT_KV + sp_offs)
    m_global = tl.max(ms, axis=0)
    scales = tl.exp(ms - m_global)
    l_global = tl.sum(ls * scales, axis=0)

    acc = tl.zeros((D,), dtype=tl.float32)
    for sp in range(0, SPLIT_KV):
        m_s = tl.load(part_m_ptr + bh_pid * SPLIT_KV + sp)
        sc = tl.exp(m_s - m_global)
        v_s = tl.load(part_out_ptr + (bh_pid * SPLIT_KV + sp) * D + d_offs)
        acc += v_s * sc

    tl.store(out_ptr + bh_pid * D + d_offs, (acc / l_global).to(out_ptr.dtype.element_ty))


@torch.library.custom_op("halo_k12::circular_swa_decode_attn", mutates_args=())
def _circular_swa_decode_attn_op(
    query: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    pad_mask: torch.Tensor,
    has_pad_mask: bool,
    scaling: float,
) -> torch.Tensor:
    B, H_q, _, D = query.shape
    _, H_kv, W, _ = k_ring.shape
    E = rel_logits.shape[-1]
    G = H_q // H_kv
    q_c = query.contiguous()
    rel_c = rel_logits.contiguous()
    sinks_c = sinks.contiguous()
    qpos_c = q_pos.reshape(1).to(dtype=torch.int64, device=query.device)
    mask_len = pad_mask.shape[1] if has_pad_mask else 0
    pm_c = pad_mask.contiguous() if has_pad_mask else qpos_c

    split_kv = 4 if B <= 2 else 1
    block_kv = 64 if split_kv > 1 else 128

    if split_kv == 1:
        out = torch.empty((B, H_q, 1, D), device=query.device, dtype=query.dtype)
        _circular_swa_decode_attn_splitk_kernel[(B * H_q, 1)](
            q_c,
            k_ring,
            v_ring,
            rel_c,
            sinks_c,
            qpos_c,
            pm_c,
            out,
            qpos_c,
            qpos_c,
            B,
            H_q,
            H_kv,
            W,
            E,
            mask_len,
            float(scaling),
            q_c.stride(0),
            q_c.stride(1),
            k_ring.stride(0),
            k_ring.stride(1),
            k_ring.stride(2),
            v_ring.stride(0),
            v_ring.stride(1),
            v_ring.stride(2),
            rel_c.stride(0),
            rel_c.stride(1),
            sinks_c.stride(0),
            sinks_c.stride(1),
            pm_c.stride(0) if has_pad_mask else 0,
            G=G,
            D=D,
            BLOCK_KV=block_kv,
            SPLIT_KV=1,
            HAS_PAD_MASK=has_pad_mask,
            num_warps=4,
        )
        return out.transpose(1, 2).contiguous()

    part_out = torch.empty((B * H_q, split_kv, D), device=query.device, dtype=torch.float32)
    part_m = torch.empty((B * H_q, split_kv), device=query.device, dtype=torch.float32)
    part_l = torch.empty((B * H_q, split_kv), device=query.device, dtype=torch.float32)
    _circular_swa_decode_attn_splitk_kernel[(B * H_q, split_kv)](
        q_c,
        k_ring,
        v_ring,
        rel_c,
        sinks_c,
        qpos_c,
        pm_c,
        part_out,
        part_m,
        part_l,
        B,
        H_q,
        H_kv,
        W,
        E,
        mask_len,
        float(scaling),
        q_c.stride(0),
        q_c.stride(1),
        k_ring.stride(0),
        k_ring.stride(1),
        k_ring.stride(2),
        v_ring.stride(0),
        v_ring.stride(1),
        v_ring.stride(2),
        rel_c.stride(0),
        rel_c.stride(1),
        sinks_c.stride(0),
        sinks_c.stride(1),
        pm_c.stride(0) if has_pad_mask else 0,
        G=G,
        D=D,
        BLOCK_KV=block_kv,
        SPLIT_KV=split_kv,
        HAS_PAD_MASK=has_pad_mask,
        num_warps=4,
    )
    out = torch.empty((B, H_q, 1, D), device=query.device, dtype=query.dtype)
    _circular_swa_splitk_reduce_kernel[(B * H_q,)](
        part_out,
        part_m,
        part_l,
        out,
        D=D,
        SPLIT_KV=split_kv,
        num_warps=4,
    )
    return out.transpose(1, 2).contiguous()


@_circular_swa_decode_attn_op.register_fake
def _circular_swa_decode_attn_fake(
    query: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    pad_mask: torch.Tensor,
    has_pad_mask: bool,
    scaling: float,
) -> torch.Tensor:
    del k_ring, v_ring, rel_logits, sinks, q_pos, pad_mask, has_pad_mask, scaling
    B, H_q, _, D = query.shape
    return query.new_empty((B, 1, H_q, D))


def circular_swa_decode_attn(
    query: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    pad_mask: torch.Tensor | None,
    scaling: float,
) -> torch.Tensor:
    """Fused Triton circular SWA single-token decode attention with exact online sink softmax."""
    has_pad = pad_mask is not None and pad_mask.ndim == 2
    pm = pad_mask if has_pad else q_pos.reshape(1, 1)
    assert pm is not None
    return _circular_swa_decode_attn_op(
        query,
        k_ring,
        v_ring,
        rel_logits,
        sinks,
        q_pos,
        pm,
        has_pad,
        float(scaling),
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

    start = int(self.cumulative_length.item())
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
        return _ORIG_DYNAMIC_UPDATE(self, key_states, value_states, *args, **kwargs)

    W = int(self.sliding_window)
    B, H_kv, kv_length, D = key_states.shape
    dev = key_states.device

    ring_k = getattr(self, "_circular_ring_k", None)
    if not self.is_initialized or ring_k is None or ring_k.shape[0] != B or ring_k.device != dev:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        ring_k = torch.zeros((B, H_kv, W, D), dtype=key_states.dtype, device=dev)
        ring_v = torch.zeros((B, H_kv, W, D), dtype=value_states.dtype, device=dev)
        self._circular_ring_k = ring_k
        self._circular_ring_v = ring_v
        cur_len = int(self.cumulative_length)
        self._circular_pos_t = torch.tensor(cur_len, dtype=torch.long, device=dev)
        self._circular_pos_t_val = cur_len
        # If cache already had tokens (e.g. merged prefix cache), seed them into circular slots.
        if cur_len > 0 and torch.is_tensor(self.keys) and self.keys.shape[-2] > 0:
            n_exist = min(self.keys.shape[-2], W)
            start_p = cur_len - n_exist
            slots = torch.remainder(torch.arange(start_p, cur_len, device=dev, dtype=torch.long), W)
            ring_k.index_copy_(2, slots, self.keys[:, :, -n_exist:, :])
            ring_v.index_copy_(2, slots, self.values[:, :, -n_exist:, :])
    else:
        ring_v = self._circular_ring_v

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


def _circular_get_relative_distance(upstream):
    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds: torch.Tensor, cache, is_sliding: bool) -> torch.Tensor:
        if is_sliding and cache is not None and inputs_embeds.shape[1] == 1:
            layer = _find_first_sliding_layer(cache)
            if _is_circular_layer(layer):
                W, qpos = _get_ring_window_and_qpos(layer, inputs_embeds.device)
                slots = torch.arange(W, device=inputs_embeds.device, dtype=torch.long)
                return torch.remainder(qpos - slots, W).unsqueeze(0)
        return upstream(inputs_embeds, cache, is_sliding)

    return get_relative_distance


def _can_skip_4d_mask_for_triton(
    config: Any,
    inputs_embeds: torch.Tensor,
    kwargs: dict[str, Any],
    layer: Any = None,
) -> bool:
    if not (circular_swa_triton_attn_enabled() and inputs_embeds.is_cuda and not torch.is_grad_enabled()):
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
        if cache is not None and inputs_embeds.shape[1] == 1:
            layer = _find_first_sliding_layer(cache)
            if _is_circular_layer(layer):
                # If fused Triton circular SWA attention will consume this step, pass 2D pad mask directly
                # (avoiding [B, 1, 1, W] mask allocation & HBM write entirely!).
                if _can_skip_4d_mask_for_triton(config, inputs_embeds, kwargs, layer=layer):
                    return attention_mask
                return _build_circular_additive_mask(
                    layer, inputs_embeds.shape[0], inputs_embeds.device, inputs_embeds.dtype, attention_mask
                )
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
    """Wrap an Inkling-2 sliding attention ``forward`` to use fused Triton circular SWA decode on CUDA."""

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
        if cache is not None and hidden_states.shape[1] == 1:
            cache_layer_idx = self.layer_idx + cache_offset
            layer = cache.layers[cache_layer_idx]
            if _is_circular_layer(layer):
                use_triton = (
                    circular_swa_triton_attn_enabled()
                    and hidden_states.is_cuda
                    and not self.training
                    and not torch.is_grad_enabled()
                    and not kwargs.get("output_attentions", False)
                    and (attention_mask is None or attention_mask.ndim == 2)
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
                            k_ring, v_ring = cache.update(key_states, value_states, cache_layer_idx, kwargs=kwargs)

                            # Compact relative logits [B, H_q, 1, rel_extent] — ZERO [B, H_q, 1, W] gather!
                            rpb = self.relative_position_bias
                            rel_states = rpb.linear(hidden_states).view(*hidden_states.shape[:-1], rpb.num_heads, -1)
                            rel_states = rpb.norm(rel_states, kwargs["position_ids"])
                            rel_logits = (rel_states @ rpb.proj).transpose(1, 2)
                            sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)

                            _, qpos_after = _get_ring_window_and_qpos(layer, hidden_states.device)
                            qpos_cur = qpos_after - 1

                            attn_output = circular_swa_decode_attn(
                                query_states,
                                k_ring,
                                v_ring,
                                rel_logits,
                                sinks,
                                qpos_cur,
                                attention_mask,
                                float(self.scaling),
                            )
                            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                            attn_output = self.o_proj(attn_output, hidden_states)
                            return attn_output, None
                # Safety net: if the mask builder deferred 4D materialization for Triton but this layer fell
                # back to upstream (e.g. self.training or output_attentions=True), build the 4D circular mask now.
                if attention_mask is None or attention_mask.ndim == 2:
                    attention_mask = _build_circular_additive_mask(
                        layer, hidden_states.shape[0], hidden_states.device, hidden_states.dtype, attention_mask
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
    global _ORIG_DYNAMIC_UPDATE, _ORIG_DYNAMIC_RESET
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
