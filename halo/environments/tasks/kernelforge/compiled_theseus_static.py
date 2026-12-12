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

"""Compiled StaticCache and DynamicCache Theseus 2.0 lossless self-speculative decoder.

Provides zero-allocation static-address rollback across all three sliding-window regimes,
compile-safe short-conv routing, fused ``draft_q2`` full-accept catch-up, and target parity.
"""

from __future__ import annotations

import contextlib
import os
import time
import types
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch._dynamo
import torch._dynamo.utils
import torch.nn as nn
import torch.nn.functional as F
import transformers.masking_utils as masking_utils
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, StaticCache

from halo.env import env_flag, parse_flag
from halo.environments.tasks.kernelforge.theseus_spec_decode import (
    SpeculativeGenerationResult,
    TheseusDraftAdapter,
    _empty_result,
    _normalize_eos_ids,
    _run_quiet_swa_bypassed_layer,
    _sample_from_logits,
    _sync_cuda,
    crop_inkling_cache,
    verify_draft_tokens_exact,
)
from halo.kernels.circular_swa import circular_swa_compiled_enabled, disable_circular_swa_on_cache
from halo.kernels.inkling2_moe_fused_swiglu import _cuda_device_major

__all__ = [
    "CompiledBenchmarkStats",
    "CompiledStaticBaseline3Pass",
    "CompiledTheseusSpecDecoder",
    "StaticCacheRollbackManager",
    "dynamo_counter_delta",
    "dynamo_counter_snapshot",
    "forward_draft_any_cache",
    "install_compile_safe_causal_conv1d_fn",
    "install_static_verify_conv_recorder",
    "reset_static_cache_preserving_addresses",
    "theseus_circular_swa_enabled",
]


_THESEUS_CIRCULAR_SWA_MIN_CUDA_MAJOR = 10


def _default_theseus_circular_swa_for_device(device: torch.device | int | str | None = None) -> bool:
    """Auto-enable CircularSWA in Theseus ``StaticCache`` on Blackwell (``major >= 10``); stay off on Hopper/older and CPU."""
    major = _cuda_device_major(device)
    return major is not None and major >= _THESEUS_CIRCULAR_SWA_MIN_CUDA_MAJOR


def _infer_cache_device(cache: StaticCache) -> torch.device | None:
    """Infer backing tensor device from an initialized ``StaticCache``, or ``None`` if uninitialized."""
    for layer in getattr(cache, "layers", ()):
        keys = getattr(layer, "keys", None)
        if isinstance(keys, torch.Tensor):
            return keys.device
        conv_states = getattr(layer, "conv_states", None)
        if isinstance(conv_states, dict):
            for cs in conv_states.values():
                if isinstance(cs, torch.Tensor):
                    return cs.device
        elif isinstance(conv_states, (list, tuple)):
            for cs in conv_states:
                if isinstance(cs, torch.Tensor):
                    return cs.device
    return None


def theseus_circular_swa_enabled(device: torch.device | int | str | None = None) -> bool:
    """Return True iff lossless ``O(k_max)`` CircularSWA ring rollback is enabled for Theseus ``StaticCache``.

    Returns ``False`` whenever compiled CircularSWA is disabled (``HALO_FUSED_CIRCULAR_SWA=0``,
    ``HALO_FUSED_CIRCULAR_SWA_COMPILED=0``, or ``HALO_FUSED_ALL_PROMOTED=0``). Honors an explicit
    non-empty ``HALO_THESEUS_CIRCULAR_SWA`` override (``0``/``1``); when unset, auto-enables on
    Blackwell (``major >= 10``) and stays off on Hopper/older (``major < 10``) and CPU.
    """
    if not circular_swa_compiled_enabled():
        return False
    raw = os.environ.get("HALO_THESEUS_CIRCULAR_SWA")
    if raw is not None and raw.strip():
        parsed = parse_flag(raw)
        if parsed is not None:
            return parsed
        return env_flag("HALO_THESEUS_CIRCULAR_SWA", _default_theseus_circular_swa_for_device(device))
    return _default_theseus_circular_swa_for_device(device)


def _configure_dynamo_cache_limits() -> None:
    """Ensure hybrid Full+SWA+Draft+Verify graphs never hit PyTorch's default cache_size_limit=8."""
    torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 64)
    torch._dynamo.config.accumulated_cache_size_limit = max(
        int(torch._dynamo.config.accumulated_cache_size_limit), 256
    )


def dynamo_counter_snapshot() -> dict[str, int]:
    """Capture TorchDynamo frame/graph-break/recompile counters."""
    c = torch._dynamo.utils.counters
    return {
        "frames_total": int(c.get("frames", {}).get("total", 0)),
        "frames_ok": int(c.get("frames", {}).get("ok", 0)),
        "graph_breaks_total": int(sum(c.get("graph_break", {}).values())),
        "recompiles_total": int(sum(c.get("recompiles", {}).values())) if "recompiles" in c else 0,
        "unimplemented_total": int(sum(c.get("unimplemented", {}).values())),
    }


def dynamo_counter_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    """Compute counter delta between two Dynamo snapshots."""
    return {k: int(after.get(k, 0) - before.get(k, 0)) for k in after}


# =============================================================================
# 1. Static-Address Verify Conv Ring Recorder (for q = gamma + 1 Verify)
# =============================================================================


def _recording_update_conv_state(
    self: Any,
    conv_states: torch.Tensor,
    state_idx: int = 0,
    conv_kernel_size: int | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Version-agnostic per-layer ``update_conv_state`` wrapper preserving static addresses and recording verify rings."""
    full_conv_states = self._orig_update_conv_state(
        conv_states, state_idx=state_idx, conv_kernel_size=conv_kernel_size, **kwargs
    )
    ring_map = getattr(self, "_verify_conv_ring", None)
    if ring_map is not None:
        ring = ring_map.get(state_idx)
        if ring is not None and full_conv_states.shape[-1] == ring.shape[-1]:
            ring.copy_(full_conv_states)
    return full_conv_states


def install_compile_safe_causal_conv1d_fn() -> None:
    """Route ``causal_conv1d_fn`` to pure-ATen ``F.conv1d`` ONLY while ``torch.compiler.is_compiling()``.

    Prevents ``causal_conv1d`` CUDA extensions or custom Triton kernels (e.g. when paired with
    ``HALO_FUSED_SHORT_CONV=0``) from triggering Dynamo graph breaks or Inductor ``triton_kernel_wrap``
    errors during multi-token ``q = gamma + 1`` verify while leaving eager execution 100% untouched.
    """
    for mod in (inkling2_loop_modeling, inkling2_modeling):
        orig = getattr(mod, "causal_conv1d_fn", None)
        if orig is None or getattr(orig, "_theseus_compile_safe_wrapped", False):
            continue

        def _make_wrapper(orig_fn: Any) -> Any:
            def _compile_safe_causal_conv1d_fn(
                hidden_states: torch.Tensor,
                weight: nn.Parameter,
                bias: nn.Parameter | None = None,
                activation: str | None = None,
                **kwargs: Any,
            ) -> torch.Tensor:
                if torch.compiler.is_compiling():
                    _, hidden_size, seq_len = hidden_states.shape
                    padding = weight.shape[-1] - 1
                    out = F.conv1d(
                        hidden_states.to(weight.dtype),
                        weight=weight.unsqueeze(1),
                        bias=bias,
                        padding=padding,
                        groups=hidden_size,
                    )[:, :, :seq_len]
                    if activation is not None:
                        out = ACT2FN[activation](out)
                    return out.to(hidden_states.dtype)
                return orig_fn(hidden_states, weight, bias, activation=activation, **kwargs)

            _compile_safe_causal_conv1d_fn._theseus_compile_safe_wrapped = True  # type: ignore[attr-defined]
            _compile_safe_causal_conv1d_fn._orig_causal_conv1d_fn = orig_fn  # type: ignore[attr-defined]
            return _compile_safe_causal_conv1d_fn

        mod.causal_conv1d_fn = _make_wrapper(orig)


def install_static_verify_conv_recorder(cache: StaticCache, q_verify: int) -> None:
    """Attach pre-allocated static-address ``[1, D, k_sz + q_verify]`` conv ring buffers to ``cache``.

    Must be called after the first eager prefill has lazily initialized all layers (including
    expanded loop passes). Safe to call repeatedly with the same ``q_verify`` (no-op if matching).
    """
    q_v = int(q_verify)
    if q_v < 1:
        raise ValueError(f"q_verify must be >= 1, got {q_v}")
    for layer in cache.layers:
        if not hasattr(layer, "conv_states") or not hasattr(layer, "is_conv_states_initialized"):
            continue
        existing_q = getattr(layer, "_verify_conv_q_len", None)
        if existing_q == q_v and hasattr(layer, "_verify_conv_ring"):
            continue
        ring_map: dict[int, torch.Tensor] = {}
        for si in range(getattr(layer, "number_of_states", 0)):
            if not layer.is_conv_states_initialized.get(si, False):
                continue
            cs = layer.conv_states[si]
            if cs is None:
                continue
            k_sz = int(layer.conv_kernel_size[si])
            buf = torch.zeros((*cs.shape[:-1], k_sz + q_v), dtype=cs.dtype, device=cs.device)
            torch._dynamo.mark_static_address(buf)
            ring_map[si] = buf
        layer._verify_conv_ring = ring_map
        layer._verify_conv_q_len = q_v
        if not getattr(layer, "_verify_conv_patched", False):
            layer._orig_update_conv_state = layer.update_conv_state
            layer.update_conv_state = types.MethodType(_recording_update_conv_state, layer)
            layer._verify_conv_patched = True


def reset_static_cache_preserving_addresses(cache: StaticCache) -> None:
    """Reset ``StaticCache`` in-place while preserving all static tensor addresses and conv ring buffers."""
    cache.reset()
    for layer in cache.layers:
        ring_map = getattr(layer, "_verify_conv_ring", None)
        if ring_map is not None:
            for buf in ring_map.values():
                buf.zero_()


# =============================================================================
# 2. Bit-Exact Zero-Alloc StaticCache Rollback Manager
# =============================================================================


class StaticCacheRollbackManager:
    """Bit-exact rollback manager for an Inkling2Loop ``StaticCache`` (Draft or Verify).

    Preserves static addresses (``mark_static_address``) of EVERY backing tensor (``keys``,
    ``values``, ``cumulative_length``, ``conv_states[si]``, ``cumulative_length_linear``)
    so TorchDynamo graphs and CUDA graphs remain valid with ZERO recompiles across rollbacks.

    Supports both active CircularSWA ring caches and stock linear SWA caches:
      - CircularSWA ring mode (``_circular_layout_active == True``): uniform ``O(k_max)``
        lossless ring snapshot/restore of ONLY the ``k_max`` slots ``(pre_int + 0 .. k_max - 1) % sw``
        across pre-wrap, window-crossing, and post-wrap regimes (zero full-buffer copies).
      - Stock linear mode (``HALO_THESEUS_CIRCULAR_SWA=0``, Hopper/older default, or unpatched caches): handles all
        3 sliding-window regimes (steady-state prefix shift, crossing clone, below-window decrement).
      - Full-Attention layers: zero KV copies; decrements ``cumulative_length`` in-place.
      - Quiet-9 bypassed layers (``is_initialized == False``): skips KV, rolls back ONLY
        initialized ``conv_states`` (``post_mlp_convolution``).
    """

    def __init__(
        self,
        cache: StaticCache,
        *,
        max_round_tokens: int,
        mode: str,
        allow_circular_swa: bool | None = None,
    ) -> None:
        if mode not in ("draft_stepwise", "verify_ring"):
            raise ValueError(f"mode must be 'draft_stepwise' or 'verify_ring', got {mode!r}")
        self.cache = cache
        self.allow_circular_swa = (
            theseus_circular_swa_enabled(device=_infer_cache_device(cache))
            if allow_circular_swa is None
            else bool(allow_circular_swa)
        )
        if not self.allow_circular_swa:
            disable_circular_swa_on_cache(cache)
        self.max_round_tokens = int(max_round_tokens)
        self.mode = mode

        # Lazily allocated after the first eager prefill initializes layer shapes/devices.
        self._allocated = False
        self._swa_evict_k: dict[int, torch.Tensor] = {}
        self._swa_evict_v: dict[int, torch.Tensor] = {}
        self._swa_scratch_k: dict[int, torch.Tensor] = {}
        self._swa_scratch_v: dict[int, torch.Tensor] = {}

        # Stepwise conv snapshots for Draft: slot s in [0 .. max_round_tokens] -> {li: {si: Tensor}}
        self._draft_conv_snaps: list[dict[int, dict[int, torch.Tensor]]] = []

        # Per-round transient metadata
        self._pre_swa_int: dict[int, int] = {}
        self._pre_swa_regime: dict[int, int] = {}
        self._pre_swa_circular: dict[int, bool] = {}
        self._crossing_full_k: dict[int, torch.Tensor] = {}
        self._crossing_full_v: dict[int, torch.Tensor] = {}
        self._pre_cum_lin: dict[int, int] = {}
        self._draft_steps_captured: int = 0

    def _ensure_linear_swa_scratch(self) -> None:
        """Lazily allocate full-window linear SWA scratch buffers for any non-circular sliding layer."""
        for li, layer in enumerate(self.cache.layers):
            if (
                getattr(layer, "is_initialized", False)
                and getattr(layer, "is_sliding", False)
                and not getattr(layer, "_circular_layout_active", False)
                and li not in self._swa_scratch_k
            ):
                self._swa_scratch_k[li] = torch.empty_like(layer.keys)
                self._swa_scratch_v[li] = torch.empty_like(layer.values)

    def ensure_allocated(self) -> None:
        """Allocate pre-sized scratch buffers matching initialized layers in ``self.cache``."""
        if self._allocated:
            self._ensure_linear_swa_scratch()
            return
        k_max = self.max_round_tokens
        if self.mode == "draft_stepwise":
            self._draft_conv_snaps = [{} for _ in range(k_max + 1)]
        for li, layer in enumerate(self.cache.layers):
            if getattr(layer, "is_initialized", False) and getattr(layer, "is_sliding", False):
                sw = int(layer.max_cache_len)
                if k_max >= sw:
                    raise ValueError(
                        f"StaticCacheRollbackManager requires max_round_tokens ({k_max}) < sliding_window ({sw})."
                    )
                k_shape = layer.keys.shape  # [B, H_kv, sw, D_k]
                v_shape = layer.values.shape  # [B, H_kv, sw, D_v]
                self._swa_evict_k[li] = torch.empty(
                    (k_shape[0], k_shape[1], k_max, k_shape[3]), dtype=layer.keys.dtype, device=layer.keys.device
                )
                self._swa_evict_v[li] = torch.empty(
                    (v_shape[0], v_shape[1], k_max, v_shape[3]), dtype=layer.values.dtype, device=layer.values.device
                )
                if not getattr(layer, "_circular_layout_active", False):
                    self._swa_scratch_k[li] = torch.empty_like(layer.keys)
                    self._swa_scratch_v[li] = torch.empty_like(layer.values)

            if self.mode == "draft_stepwise" and hasattr(layer, "conv_states"):
                for s in range(k_max + 1):
                    slot_layer: dict[int, torch.Tensor] = {}
                    for si in range(getattr(layer, "number_of_states", 0)):
                        if layer.is_conv_states_initialized.get(si, False) and layer.conv_states[si] is not None:
                            slot_layer[si] = torch.empty_like(layer.conv_states[si])
                    if slot_layer:
                        self._draft_conv_snaps[s][li] = slot_layer
        self._allocated = True

    def begin_round(self) -> None:
        """Snapshot pre-round SWA ring slots (circular) or eviction prefix (linear) and conv state slot 0 (draft)."""
        self.ensure_allocated()
        k_max = self.max_round_tokens
        self._pre_swa_int.clear()
        self._pre_swa_regime.clear()
        self._pre_swa_circular.clear()
        self._crossing_full_k.clear()
        self._crossing_full_v.clear()
        self._pre_cum_lin.clear()
        self._draft_steps_captured = 0

        for li, layer in enumerate(self.cache.layers):
            if getattr(layer, "is_initialized", False) and getattr(layer, "is_sliding", False):
                sw = int(layer.max_cache_len)
                if getattr(layer, "_circular_layout_active", False):
                    pre_int = int(layer.cumulative_length.item())
                    layer.cumulative_length_int = pre_int
                    self._pre_swa_int[li] = pre_int
                    self._pre_swa_circular[li] = True
                    # O(k_max) lossless ring snapshot of the k_max slots (pre_int + 0 .. k_max - 1) % sw
                    # that can be overwritten during this round (uniform across pre-wrap, crossing, post-wrap).
                    s0 = pre_int % sw
                    evict_k = self._swa_evict_k[li]
                    evict_v = self._swa_evict_v[li]
                    if s0 + k_max <= sw:
                        evict_k.copy_(layer.keys[:, :, s0 : s0 + k_max, :])
                        evict_v.copy_(layer.values[:, :, s0 : s0 + k_max, :])
                    else:
                        n1 = sw - s0
                        evict_k[:, :, :n1, :].copy_(layer.keys[:, :, s0:, :])
                        evict_k[:, :, n1:, :].copy_(layer.keys[:, :, : k_max - n1, :])
                        evict_v[:, :, :n1, :].copy_(layer.values[:, :, s0:, :])
                        evict_v[:, :, n1:, :].copy_(layer.values[:, :, : k_max - n1, :])
                else:
                    pre_int = int(layer.cumulative_length_int)
                    self._pre_swa_int[li] = pre_int
                    self._pre_swa_circular[li] = False
                    if pre_int >= sw:
                        self._pre_swa_regime[li] = 1
                        self._swa_evict_k[li].copy_(layer.keys[:, :, :k_max, :])
                        self._swa_evict_v[li].copy_(layer.values[:, :, :k_max, :])
                    elif pre_int + k_max > sw:
                        self._pre_swa_regime[li] = 2
                        self._crossing_full_k[li] = layer.keys.clone()
                        self._crossing_full_v[li] = layer.values.clone()
                    else:
                        self._pre_swa_regime[li] = 3

            if self.mode == "draft_stepwise":
                slot0 = self._draft_conv_snaps[0].get(li)
                if slot0 is not None:
                    for si, buf in slot0.items():
                        buf.copy_(layer.conv_states[si])
                    if layer.is_conv_states_initialized.get(0, False) and hasattr(layer, "cumulative_length_linear"):
                        self._pre_cum_lin[li] = int(layer.cumulative_length_linear.item())

    def record_draft_step(self, step_idx_1based: int) -> None:
        """Snapshot ``conv_states`` after 1-based draft step ``step_idx_1based`` (``1 .. max_round_tokens``)."""
        if self.mode != "draft_stepwise":
            raise RuntimeError("record_draft_step is only valid in mode='draft_stepwise'.")
        if not (1 <= step_idx_1based <= self.max_round_tokens):
            raise ValueError(f"step_idx_1based={step_idx_1based} out of [1, {self.max_round_tokens}].")
        slot = self._draft_conv_snaps[step_idx_1based]
        for li, state_bufs in slot.items():
            layer = self.cache.layers[li]
            for si, buf in state_bufs.items():
                buf.copy_(layer.conv_states[si])
        self._draft_steps_captured = step_idx_1based

    def rollback(self, *, k_written: int, k_keep: int) -> None:
        """Roll back ``n_rem = k_written - k_keep`` tokens in-place, preserving all static addresses."""
        k_w = int(k_written)
        k_k = int(k_keep)
        if not (0 <= k_k <= k_w <= self.max_round_tokens):
            raise ValueError(f"Invalid rollback bounds: k_keep={k_k}, k_written={k_w}, max={self.max_round_tokens}")
        n_rem = k_w - k_k
        if n_rem == 0:
            for li, is_circ in self._pre_swa_circular.items():
                if is_circ:
                    layer = self.cache.layers[li]
                    layer.cumulative_length_int = int(layer.cumulative_length.item())
            return

        for li, layer in enumerate(self.cache.layers):
            # 1. Conv states rollback
            if hasattr(layer, "conv_states") and hasattr(layer, "is_conv_states_initialized"):
                if self.mode == "draft_stepwise":
                    slot = self._draft_conv_snaps[k_k].get(li)
                    if slot is not None:
                        for si, buf in slot.items():
                            layer.conv_states[si].copy_(buf)
                        if li in self._pre_cum_lin:
                            layer.cumulative_length_linear.fill_(self._pre_cum_lin[li] + k_k)
                else:
                    ring_map = getattr(layer, "_verify_conv_ring", None)
                    if ring_map is not None:
                        for si, ring in ring_map.items():
                            k_sz = int(layer.conv_kernel_size[si])
                            layer.conv_states[si].copy_(ring[..., k_k : k_k + k_sz])
                        if layer.is_conv_states_initialized.get(0, False) and hasattr(
                            layer, "cumulative_length_linear"
                        ):
                            layer.cumulative_length_linear.sub_(n_rem)
                            layer.cumulative_length_linear.clamp_(min=0)

            # 2. Attention KV rollback
            if not getattr(layer, "is_initialized", False):
                continue

            if not getattr(layer, "is_sliding", False):
                # Full Attention StaticLayer: decrement static cumulative_length tensor in-place.
                layer.cumulative_length.sub_(n_rem)
                continue

            sw = int(layer.max_cache_len)
            pre_int = self._pre_swa_int[li]
            new_int = pre_int + k_k

            if self._pre_swa_circular.get(li, False):
                # CircularSWA O(n_rem) lossless ring restore: keep accepted slots [0 .. k_k - 1]
                # untouched and restore ONLY rejected slots (pre_int + k_k .. pre_int + k_w - 1) % sw.
                evict_k = self._swa_evict_k[li]
                evict_v = self._swa_evict_v[li]
                r0 = (pre_int + k_k) % sw
                if r0 + n_rem <= sw:
                    layer.keys[:, :, r0 : r0 + n_rem, :].copy_(evict_k[:, :, k_k:k_w, :])
                    layer.values[:, :, r0 : r0 + n_rem, :].copy_(evict_v[:, :, k_k:k_w, :])
                else:
                    n1 = sw - r0
                    layer.keys[:, :, r0:, :].copy_(evict_k[:, :, k_k : k_k + n1, :])
                    layer.keys[:, :, : n_rem - n1, :].copy_(evict_k[:, :, k_k + n1 : k_w, :])
                    layer.values[:, :, r0:, :].copy_(evict_v[:, :, k_k : k_k + n1, :])
                    layer.values[:, :, : n_rem - n1, :].copy_(evict_v[:, :, k_k + n1 : k_w, :])
                layer.cumulative_length.fill_(new_int)
                layer.cumulative_length_int = new_int
                continue

            # Stock linear Sliding Window Attention StaticSlidingWindowLayer: 3 exact regimes.
            regime = self._pre_swa_regime[li]

            if regime == 1:
                evict_k = self._swa_evict_k[li]
                evict_v = self._swa_evict_v[li]
                scratch_k = self._swa_scratch_k.get(li)
                if scratch_k is None:
                    scratch_k = torch.empty_like(layer.keys)
                    self._swa_scratch_k[li] = scratch_k
                scratch_v = self._swa_scratch_v.get(li)
                if scratch_v is None:
                    scratch_v = torch.empty_like(layer.values)
                    self._swa_scratch_v[li] = scratch_v
                scratch_k[:, :, :n_rem, :].copy_(evict_k[:, :, k_k:k_w, :])
                scratch_k[:, :, n_rem:, :].copy_(layer.keys[:, :, : sw - n_rem, :])
                layer.keys.copy_(scratch_k)

                scratch_v[:, :, :n_rem, :].copy_(evict_v[:, :, k_k:k_w, :])
                scratch_v[:, :, n_rem:, :].copy_(layer.values[:, :, : sw - n_rem, :])
                layer.values.copy_(scratch_v)

                layer.cumulative_length_int = new_int
            elif regime == 2:
                post_int = pre_int + k_w
                if post_int <= sw:
                    layer.cumulative_length.fill_(new_int)
                    layer.cumulative_length_int = new_int
                    layer.keys[:, :, new_int:, :].zero_()
                    layer.values[:, :, new_int:, :].zero_()
                else:
                    full_k = self._crossing_full_k[li]
                    full_v = self._crossing_full_v[li]
                    kept_new_k = layer.keys[:, :, sw - k_w : sw - n_rem, :]
                    kept_new_v = layer.values[:, :, sw - k_w : sw - n_rem, :]
                    all_k = torch.cat([full_k[:, :, :pre_int, :], kept_new_k], dim=-2)
                    all_v = torch.cat([full_v[:, :, :pre_int, :], kept_new_v], dim=-2)
                    if new_int >= sw:
                        layer.keys.copy_(all_k[:, :, -sw:, :])
                        layer.values.copy_(all_v[:, :, -sw:, :])
                        layer.cumulative_length.fill_(sw)
                    else:
                        layer.keys.zero_()
                        layer.values.zero_()
                        layer.keys[:, :, :new_int, :].copy_(all_k)
                        layer.values[:, :, :new_int, :].copy_(all_v)
                        layer.cumulative_length.fill_(new_int)
                    layer.cumulative_length_int = new_int
            else:
                # Regime 3: strictly below sliding window throughout round.
                layer.cumulative_length.sub_(n_rem)
                layer.cumulative_length_int = new_int


# =============================================================================
# 3. StaticCache-Compatible Draft Forward
# =============================================================================


def _build_draft_masks_and_rel_dist(
    backbone: nn.Module,
    adapter: TheseusDraftAdapter,
    inputs_embeds: torch.Tensor,
    cache: Cache,
) -> tuple[torch.LongTensor, dict[str, torch.Tensor | None], dict[str, torch.Tensor]]:
    """Build exact masks & relative distances for BOTH ``StaticCache`` and ``DynamicCache``."""
    q_len = int(inputs_embeds.shape[1])
    device = inputs_embeds.device
    if isinstance(cache, DynamicCache) and q_len == 1:
        return adapter._fast_masks_and_rel_dist_q1(cache, device)

    past_seen = cache.get_seq_length()
    position_ids = (torch.arange(q_len, device=device, dtype=torch.long) + past_seen).unsqueeze(0)
    mask_kwargs = {
        "config": backbone.config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": None,
        "cache": cache,
        "position_ids": position_ids,
    }
    causal_mask_mapping = {
        "full_attention": masking_utils.create_causal_mask(**mask_kwargs),
        "sliding_attention": masking_utils.create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": masking_utils.create_recurrent_attention_mask(**mask_kwargs),
    }
    relative_distance_mapping = {
        "full_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, cache, is_sliding=False),
        "sliding_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, cache, is_sliding=True),
    }
    return position_ids, causal_mask_mapping, relative_distance_mapping


def forward_draft_any_cache(
    adapter: TheseusDraftAdapter,
    input_ids: torch.LongTensor,
    *,
    cache: Cache,
    use_bridge: bool,
    quiet_swa: bool,
    logits_to_keep: int = 1,
    backbone: nn.Module | None = None,
    lm_head: nn.Module | None = None,
    logit_softcap: nn.Module | None = None,
    quiet_mixers_by_layer: dict[int, nn.Module] | None = None,
) -> torch.Tensor:
    """1-pass Theseus 2.0 draft forward compatible with ``StaticCache`` and ``DynamicCache``.

    Accepts pre-resolved ``backbone``/``lm_head``/``logit_softcap`` references so ``torch.compile``
    traces the entire 1-pass draft into ONE fused graph with ZERO ``object.__getattribute__`` graph breaks.
    """
    bb = adapter.backbone if backbone is None else backbone
    head = adapter.lm_head if lm_head is None else lm_head
    softcap = adapter.logit_softcap if logit_softcap is None else logit_softcap

    inputs_embeds = bb.embed_tokens(input_ids)
    position_ids, causal_mask_mapping, relative_distance_mapping = _build_draft_masks_and_rel_dist(
        bb, adapter, inputs_embeds, cache
    )

    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    quiet_pre = adapter.quiet_pre_coda_set if quiet_swa else frozenset()
    quiet_coda = adapter.quiet_coda_set if quiet_swa else frozenset()
    loop_end = adapter.loop_end
    num_layers = adapter.num_hidden_layers

    for li in range(loop_end):
        decoder_layer = bb.layers[li]
        if li in quiet_pre:
            new_hidden_states = _run_quiet_swa_bypassed_layer(
                decoder_layer,
                hidden_states,
                block_states,
                mixer=None,
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
            )
        else:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
                position_ids=position_ids,
            )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_hidden_states

    if use_bridge:
        hidden_states, block_states = adapter.apply_bridges(hidden_states, block_states)

    for li in range(loop_end, num_layers):
        decoder_layer = bb.layers[li]
        if li in quiet_coda:
            mixer = (
                quiet_mixers_by_layer.get(li) if quiet_mixers_by_layer is not None else adapter._get_quiet_mixer(li)
            )
            new_hidden_states = _run_quiet_swa_bypassed_layer(
                decoder_layer,
                hidden_states,
                block_states,
                mixer=mixer,
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
            )
        else:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
                position_ids=position_ids,
            )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_hidden_states

    h_final = bb.norm(bb.final_input(block_states, hidden_states)[0]).to(inputs_embeds.dtype)
    if use_bridge:
        h_final = adapter.final_exit_adapter(h_final)
    if logits_to_keep > 0:
        h_final = h_final[:, -logits_to_keep:, :]
    return softcap(head(h_final).float())


# =============================================================================
# 4. Compiled Baseline & Compiled Theseus 2.0 Speculative Decoders
# =============================================================================


@contextlib.contextmanager
def _eager_attn_context(model: nn.Module, backbone: nn.Module):
    """Temporarily set ``_attn_implementation = 'eager'`` across model, text, and attention configs.

    Eager prefill (``prompt_len`` up to 3k+) keeps ``inkling2_relative_flex`` (fast block-sparse
    FlexAttention), whereas compiled decode (``draft_q1`` and especially ``verify_q`` with
    ``q_len = gamma + 1 > 1``) switches to ``'eager'`` so ``inkling2_relative_flex_attention``
    never invokes ``torch._dynamo.mark_dynamic`` inside a compiled frame. TorchInductor then
    fuses ``[1, H, q, kv_len]`` eager attention cleanly with 0 graph breaks and 0 recompiles.

    IMPORTANT: ``PretrainedConfig._attn_implementation`` is a cascading ``@property`` on composite
    multimodal configs (like ``Inkling2LoopConfig``) whose setter mutates ``text_config`` too.
    Therefore we snapshot ALL original values in Pass 1 BEFORE mutating ANY config in Pass 2,
    and restore in reverse order on exit so ``text_config._attn_implementation`` is never left stuck
    at ``'eager'``.
    """
    configs: list[Any] = []
    seen_ids: set[int] = set()

    def _collect(cfg: Any) -> None:
        if cfg is None or id(cfg) in seen_ids:
            return
        seen_ids.add(id(cfg))
        if hasattr(cfg, "_attn_implementation"):
            configs.append(cfg)

    m_cfg = getattr(model, "config", None)
    _collect(m_cfg)
    _collect(getattr(m_cfg, "text_config", None))
    _collect(getattr(backbone, "config", None))
    for layer in getattr(backbone, "layers", ()):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            _collect(getattr(attn, "config", None))

    # Pass 1: snapshot every original _attn_implementation before mutating any cascading setter
    saved: list[tuple[Any, Any]] = [(cfg, cfg._attn_implementation) for cfg in configs]
    # Pass 2: switch all to "eager"
    for cfg, _ in saved:
        cfg._attn_implementation = "eager"
    try:
        yield
    finally:
        for cfg, prev in reversed(saved):
            cfg._attn_implementation = prev


@dataclass
class CompiledBenchmarkStats:
    """Extended telemetry including Dynamo compile/recompile counts and rollback time."""

    result: SpeculativeGenerationResult
    rollback_ms: float
    dynamo_delta: dict[str, int]
    cache_type: str
    compile_mode: str | None


class CompiledStaticBaseline3Pass:
    """Reusable compiled ``StaticCache`` 3-pass target baseline (no ``generate()`` overhead)."""

    def __init__(
        self,
        adapter: TheseusDraftAdapter,
        *,
        max_cache_len: int = 4096,
        compile_mode: str | None = "default",
        compile_backend: str = "inductor",
        fullgraph: bool = False,
    ) -> None:
        self.adapter = adapter
        self.max_cache_len = int(max_cache_len)
        self.compile_mode = compile_mode
        self.compile_backend = compile_backend
        self.fullgraph = bool(fullgraph)
        self._cache: StaticCache | None = None

        model = adapter.model

        def _step_raw(inp: torch.Tensor, cache: StaticCache) -> torch.Tensor:
            return model(input_ids=inp, cache=cache, use_cache=True, logits_to_keep=1).logits

        if compile_mode is not None:
            _configure_dynamo_cache_limits()
            kw: dict[str, Any] = {"fullgraph": self.fullgraph, "backend": compile_backend}
            if compile_backend == "inductor":
                kw["mode"] = compile_mode
            self._step_fn = torch.compile(_step_raw, **kw)
        else:
            self._step_fn = _step_raw

    def _get_or_reset_cache(self) -> StaticCache:
        if self._cache is None:
            self._cache = StaticCache(config=self.adapter.backbone.config, max_cache_len=self.max_cache_len)
        else:
            self._cache.reset()
        return self._cache

    @torch.inference_mode()
    def warmup(self, prompt_ids_list: Sequence[torch.LongTensor], steps_per_prompt: int = 4) -> dict[str, Any]:
        """Warm up compiled 3-pass graph across prompt regimes (e.g. ``< sw`` and ``>= sw``)."""
        c0 = dynamo_counter_snapshot()
        t0 = time.perf_counter()
        for pids in prompt_ids_list:
            self.generate(pids, max_new_tokens=max(2, int(steps_per_prompt) + 1), temperature=0.0, seed=999)
        _sync_cuda(prompt_ids_list[0].device)
        return {
            "wall_s": round(time.perf_counter() - t0, 2),
            "dynamo_delta": dynamo_counter_delta(c0, dynamo_counter_snapshot()),
        }

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | Sequence[int] | None = None,
        seed: int = 42,
    ) -> CompiledBenchmarkStats:
        if max_new_tokens <= 0:
            return CompiledBenchmarkStats(_empty_result(), 0.0, {}, "static", self.compile_mode)
        device = prompt_ids.device
        eos_set = _normalize_eos_ids(eos_token_id)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        model = self.adapter.model

        c_before = dynamo_counter_snapshot()
        with self.adapter.mode_context("target"):
            cache = self._get_or_reset_cache()
            _sync_cuda(device)
            t_pf0 = time.perf_counter()
            out = model(input_ids=prompt_ids, cache=cache, use_cache=True, logits_to_keep=1)
            _sync_cuda(device)
            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

            first_tok = _sample_from_logits(out.logits[0, -1], temperature, gen, top_p=top_p)
            generated = [first_tok]
            if first_tok in eos_set or max_new_tokens == 1:
                c_after = dynamo_counter_snapshot()
                return CompiledBenchmarkStats(
                    _empty_result(prefill_ms=prefill_ms, tokens=generated, n_rounds=0),
                    0.0,
                    dynamo_counter_delta(c_before, c_after),
                    "static",
                    self.compile_mode,
                )

            _sync_cuda(device)
            t_dec0 = time.perf_counter()
            cur_tok = first_tok
            step_buf = torch.empty((1, 1), dtype=torch.long, device=device)
            for _ in range(max_new_tokens - 1):
                step_buf[0, 0] = cur_tok
                if self.compile_mode == "reduce-overhead":
                    torch.compiler.cudagraph_mark_step_begin()
                logits = self._step_fn(step_buf, cache)
                cur_tok = _sample_from_logits(logits[0, -1], temperature, gen, top_p=top_p)
                generated.append(cur_tok)
                if cur_tok in eos_set:
                    break
            _sync_cuda(device)
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        c_after = dynamo_counter_snapshot()
        n_gen = len(generated)
        n_dec = max(0, n_gen - 1)
        dec_tok_s = (n_dec / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
        tot_tok_s = n_gen / ((prefill_ms + decode_ms) / 1000.0)
        res = SpeculativeGenerationResult(
            tokens=generated,
            n_generated=n_gen,
            n_rounds=n_dec,
            total_draft_proposed=0,
            total_draft_accepted=0,
            total_draft_tested=0,
            mean_accepted_per_round=0.0,
            mean_tokens_per_round=1.0,
            realized_alpha=1.0,
            accept_over_gamma=0.0,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            draft_ms=0.0,
            verify_ms=round(decode_ms, 2),
            decode_tok_s=round(dec_tok_s, 3),
            total_tok_s=round(tot_tok_s, 3),
        )
        return CompiledBenchmarkStats(
            result=res,
            rollback_ms=0.0,
            dynamo_delta=dynamo_counter_delta(c_before, c_after),
            cache_type="static",
            compile_mode=self.compile_mode,
        )


class CompiledTheseusSpecDecoder:
    """Compiled ``StaticCache`` (or ``DynamicCache``) lossless Theseus 2.0 self-speculative decoder.

    Compiles fixed-shape graphs:
      - ``draft_q1``: ``[1, 1]`` 1-pass draft step (``Quiet-9`` or ``FullSWA``).
      - ``draft_q2``: ``[1, 2]`` fused full-accept catch-up + first draft step (when enabled).
      - ``verify_q``: ``[1, gamma + 1]`` 3-pass target verification step.

    Key design properties:
      - Always drafts ``gamma`` tokens per round (even on the last round when ``remaining < gamma``)
        and truncates committed tokens to ``max_new_tokens``, keeping a SINGLE fixed ``verify_q``
        shape with ZERO tail recompiles.
      - On full-accept rounds (``n_acc == gamma``), runs a single fused compiled ``draft_q2`` call
        on ``[prev_last_draft, cur_tok]``, followed by ``gamma - 1`` compiled ``draft_q1`` calls
        with ZERO eager fallback.
      - In ``cache_type="static"`` mode, reuses persistent ``StaticCache`` instances across prompts
        with ``StaticCacheRollbackManager`` preserving all static tensor addresses.
    """

    def __init__(
        self,
        adapter: TheseusDraftAdapter,
        *,
        gamma: int = 5,
        draft_mode: str | None = None,
        cache_type: str = "static",
        max_cache_len: int = 4096,
        compile_mode: str | None = "default",
        compile_backend: str = "inductor",
        fullgraph: bool = False,
        use_fused_catchup_q2: bool = True,
    ) -> None:
        if cache_type not in ("static", "dynamic"):
            raise ValueError(f"cache_type must be 'static' or 'dynamic', got {cache_type!r}")
        if int(gamma) < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}")

        self.adapter = adapter
        self.gamma = int(gamma)
        self.q_verify = self.gamma + 1
        self.draft_mode = draft_mode or adapter.default_draft_mode
        if self.draft_mode not in ("draft_zero_shot", "draft_varA", "draft_varB"):
            raise ValueError(f"Unsupported draft_mode={self.draft_mode!r}")
        self.use_bridge = self.draft_mode in ("draft_varA", "draft_varB")
        self.quiet_swa = self.draft_mode == "draft_varB"
        self.cache_type = cache_type
        self.max_cache_len = int(max_cache_len)
        self.compile_mode = compile_mode
        self.compile_backend = compile_backend
        self.fullgraph = bool(fullgraph)
        self.use_fused_catchup_q2 = bool(use_fused_catchup_q2)

        # Persistent StaticCache pair + rollback managers (allocated lazily on first generate/warmup)
        self._t_cache: StaticCache | None = None
        self._d_cache: StaticCache | None = None
        self._t_rb: StaticCacheRollbackManager | None = None
        self._d_rb: StaticCacheRollbackManager | None = None

        # Pre-resolve non-module references OUTSIDE compiled functions so Dynamo NEVER sees
        # `object.__getattribute__(self, "_backbone_ref")` (which causes a fatal graph break).
        model = adapter.model
        backbone = adapter.backbone
        lm_head = adapter.lm_head
        logit_softcap = adapter.logit_softcap
        quiet_mixers_by_layer = {int(k): v for k, v in adapter.quiet_coda_mixers.items()}
        use_bridge_flag = self.use_bridge
        quiet_swa_flag = self.quiet_swa

        def _draft_q1_raw(inp: torch.Tensor, cache: Cache) -> torch.Tensor:
            return forward_draft_any_cache(
                adapter,
                inp,
                cache=cache,
                use_bridge=use_bridge_flag,
                quiet_swa=quiet_swa_flag,
                logits_to_keep=1,
                backbone=backbone,
                lm_head=lm_head,
                logit_softcap=logit_softcap,
                quiet_mixers_by_layer=quiet_mixers_by_layer,
            )

        def _draft_q2_raw(inp: torch.Tensor, cache: Cache) -> torch.Tensor:
            return forward_draft_any_cache(
                adapter,
                inp,
                cache=cache,
                use_bridge=use_bridge_flag,
                quiet_swa=quiet_swa_flag,
                logits_to_keep=1,
                backbone=backbone,
                lm_head=lm_head,
                logit_softcap=logit_softcap,
                quiet_mixers_by_layer=quiet_mixers_by_layer,
            )

        def _verify_q_raw(inp: torch.Tensor, cache: Cache) -> torch.Tensor:
            return model(input_ids=inp, cache=cache, use_cache=True).logits

        self._draft_q1_raw = _draft_q1_raw
        self._draft_q2_raw = _draft_q2_raw
        self._verify_q_raw = _verify_q_raw

        if compile_mode is not None:
            _configure_dynamo_cache_limits()
            install_compile_safe_causal_conv1d_fn()
            kw: dict[str, Any] = {"fullgraph": self.fullgraph, "backend": compile_backend}
            if compile_backend == "inductor":
                kw["mode"] = compile_mode
            self._draft_q1_fn = torch.compile(_draft_q1_raw, **kw)
            self._draft_q2_fn = torch.compile(_draft_q2_raw, **kw) if self.use_fused_catchup_q2 else _draft_q2_raw
            self._verify_q_fn = torch.compile(_verify_q_raw, **kw)
        else:
            self._draft_q1_fn = _draft_q1_raw
            self._draft_q2_fn = _draft_q2_raw
            self._verify_q_fn = _verify_q_raw

    def _is_cache_crossing_swa(self, cache: Cache, q_len: int) -> bool:
        """Return True iff the next ``q_len`` write to ``cache`` would straddle ``sliding_window`` (Regime 2)."""
        if self.cache_type != "static":
            return False
        crossing = False
        q_i = int(q_len)
        for layer in cache.layers:
            if getattr(layer, "is_initialized", False) and getattr(layer, "is_sliding", False):
                sw = int(layer.max_cache_len)
                if getattr(layer, "_circular_layout_active", False):
                    pre_int = int(layer.cumulative_length.item())
                    layer.cumulative_length_int = pre_int
                else:
                    pre_int = int(layer.cumulative_length_int)
                if pre_int < sw and (pre_int + q_i) > sw:
                    crossing = True
        return crossing

    def _is_verify_crossing_swa(self, t_cache: Cache) -> bool:
        """Return True iff the next ``q_verify`` write would straddle ``sliding_window`` (Regime 2)."""
        return self._is_cache_crossing_swa(t_cache, self.q_verify)

    def _prepare_caches_and_prefill(self, prompt_ids: torch.LongTensor) -> tuple[Cache, Cache, torch.Tensor]:
        """Run eager prefill on target & draft caches and ensure rollback managers are ready."""
        adapter = self.adapter
        model = adapter.model
        backbone = adapter.backbone

        if self.cache_type == "static":
            use_circular_swa = theseus_circular_swa_enabled(device=prompt_ids.device)
            if self._t_cache is None:
                self._t_cache = StaticCache(config=backbone.config, max_cache_len=self.max_cache_len)
            else:
                reset_static_cache_preserving_addresses(self._t_cache)
            if use_circular_swa:
                for layer in self._t_cache.layers:
                    layer._disable_circular_swa = False
            else:
                disable_circular_swa_on_cache(self._t_cache)

            adapter.set_mode("target")
            out_t = model(input_ids=prompt_ids, cache=self._t_cache, use_cache=True, logits_to_keep=1)
            install_static_verify_conv_recorder(self._t_cache, self.q_verify)
            if self._t_rb is None:
                self._t_rb = StaticCacheRollbackManager(
                    self._t_cache,
                    max_round_tokens=self.q_verify,
                    mode="verify_ring",
                    allow_circular_swa=use_circular_swa,
                )
            else:
                self._t_rb.allow_circular_swa = use_circular_swa
            self._t_rb.ensure_allocated()

            if self._d_cache is None:
                self._d_cache = StaticCache(config=backbone.config, max_cache_len=self.max_cache_len)
            else:
                reset_static_cache_preserving_addresses(self._d_cache)
            if use_circular_swa:
                for layer in self._d_cache.layers:
                    layer._disable_circular_swa = False
            else:
                disable_circular_swa_on_cache(self._d_cache)

            adapter.set_mode(self.draft_mode)
            _ = forward_draft_any_cache(
                adapter,
                prompt_ids,
                cache=self._d_cache,
                use_bridge=self.use_bridge,
                quiet_swa=self.quiet_swa,
                logits_to_keep=1,
            )
            if self._d_rb is None:
                self._d_rb = StaticCacheRollbackManager(
                    self._d_cache,
                    max_round_tokens=self.gamma + 1,
                    mode="draft_stepwise",
                    allow_circular_swa=use_circular_swa,
                )
            else:
                self._d_rb.allow_circular_swa = use_circular_swa
            self._d_rb.ensure_allocated()
            return self._t_cache, self._d_cache, out_t.logits[0, -1]

        # DynamicCache path
        adapter.set_mode("target")
        t_cache = DynamicCache(config=backbone.config)
        t_cache.activate_past_recording()
        out_t = model(input_ids=prompt_ids, cache=t_cache, use_cache=True, logits_to_keep=1)
        crop_inkling_cache(t_cache, 0)

        adapter.set_mode(self.draft_mode)
        d_cache = DynamicCache(config=backbone.config)
        d_cache.activate_past_recording()
        _ = forward_draft_any_cache(
            adapter,
            prompt_ids,
            cache=d_cache,
            use_bridge=self.use_bridge,
            quiet_swa=self.quiet_swa,
            logits_to_keep=1,
        )
        crop_inkling_cache(d_cache, 0)
        return t_cache, d_cache, out_t.logits[0, -1]

    @torch.inference_mode()
    def warmup(self, prompt_ids_list: Sequence[torch.LongTensor], rounds_per_prompt: int = 3) -> dict[str, Any]:
        """Warm up compiled ``draft_q1``, ``draft_q2`` (if enabled), and ``verify_q`` across prompt regimes."""
        c0 = dynamo_counter_snapshot()
        t0 = time.perf_counter()
        # Use enough tokens to execute at least `rounds_per_prompt` full rounds (so symbolic SymInt promotion completes)
        warm_toks = max(self.gamma * int(rounds_per_prompt) + 2, 16)
        for pids in prompt_ids_list:
            self.generate(pids, max_new_tokens=warm_toks, temperature=0.7, seed=999)
            if self.use_fused_catchup_q2:
                # Explicitly warm compiled draft_q2 across 3 distinct cache positions so SymInt promotion
                # finishes during warmup even if no full-accept round occurred during the short generate above.
                dev = pids.device
                tok2 = torch.tensor([[42, 43]], dtype=torch.long, device=dev)
                try:
                    _, d_cache, _ = self._prepare_caches_and_prefill(pids)
                    with _eager_attn_context(self.adapter.model, self.adapter.backbone):
                        self.adapter.set_mode(self.draft_mode)
                        for _ in range(3):
                            if self._is_cache_crossing_swa(d_cache, 2):
                                break
                            if self.compile_mode == "reduce-overhead":
                                torch.compiler.cudagraph_mark_step_begin()
                            _ = self._draft_q2_fn(tok2, d_cache)
                finally:
                    self.adapter.set_mode("target")
        _sync_cuda(prompt_ids_list[0].device)
        return {
            "wall_s": round(time.perf_counter() - t0, 2),
            "dynamo_delta": dynamo_counter_delta(c0, dynamo_counter_snapshot()),
        }

    @torch.inference_mode()
    def micro_benchmark(
        self,
        prompt_ids: torch.LongTensor,
        *,
        n_draft_steps: int = 20,
        n_verify_steps: int = 10,
    ) -> dict[str, Any]:
        """Measure steady-state compiled ``draft_q1``, ``draft_q2``, and ``verify_q`` latency with rollbacks."""
        device = prompt_ids.device
        is_cuda = device.type == "cuda"
        adapter = self.adapter

        try:
            t_cache, d_cache, _ = self._prepare_caches_and_prefill(prompt_ids)
            tok1 = torch.tensor([[42]], dtype=torch.long, device=device)
            tok2 = torch.tensor([[42, 43]], dtype=torch.long, device=device)
            tokq = torch.arange(42, 42 + self.q_verify, dtype=torch.long, device=device).unsqueeze(0)

            with _eager_attn_context(adapter.model, adapter.backbone):
                # Warm 3 draft steps + 1 rollback & 2 verify steps + 2 rollbacks (uncounted)
                adapter.set_mode(self.draft_mode)
                if self.cache_type == "static":
                    assert self._d_rb is not None
                    self._d_rb.begin_round()
                    for s in range(1, min(self.gamma, 4) + 1):
                        _ = self._draft_q1_fn(tok1, d_cache)
                        self._d_rb.record_draft_step(s)
                    self._d_rb.rollback(k_written=min(self.gamma, 4), k_keep=2)
                    if self.use_fused_catchup_q2 and not self._is_cache_crossing_swa(d_cache, 2):
                        self._d_rb.begin_round()
                        _ = self._draft_q2_fn(tok2, d_cache)
                        self._d_rb.record_draft_step(2)
                        self._d_rb.rollback(k_written=2, k_keep=0)
                else:
                    for _ in range(3):
                        _ = self._draft_q1_fn(tok1, d_cache)
                    crop_inkling_cache(d_cache, -1)

                adapter.set_mode("target")
                for rb in (2, 1):
                    if self.cache_type == "static":
                        assert self._t_rb is not None
                        self._t_rb.begin_round()
                        if self._is_verify_crossing_swa(t_cache):
                            _ = self._verify_q_raw(tokq, t_cache)
                        else:
                            _ = self._verify_q_fn(tokq, t_cache)
                        self._t_rb.rollback(k_written=self.q_verify, k_keep=self.q_verify - rb)
                    else:
                        _ = self._verify_q_fn(tokq, t_cache)
                        crop_inkling_cache(t_cache, -rb)
                _sync_cuda(device)

                # Timed steady-state Draft q=1 (wall + pure GPU event time)
                c_d0 = dynamo_counter_snapshot()
                adapter.set_mode(self.draft_mode)
                draft_rb_ms = 0.0
                draft_gpu_events: list[tuple[Any, Any]] = []
                draft_cpu_ms = 0.0
                _sync_cuda(device)
                td0 = time.perf_counter()
                done_d = 0
                while done_d < n_draft_steps:
                    chunk = min(self.gamma, n_draft_steps - done_d)
                    if self.cache_type == "static":
                        assert self._d_rb is not None
                        tr0 = time.perf_counter()
                        self._d_rb.begin_round()
                        draft_rb_ms += (time.perf_counter() - tr0) * 1000.0
                        if is_cuda:
                            e0 = torch.cuda.Event(enable_timing=True)
                            e1 = torch.cuda.Event(enable_timing=True)
                            e0.record()
                        else:
                            tg0 = time.perf_counter()
                        for s in range(1, chunk + 1):
                            _ = self._draft_q1_fn(tok1, d_cache)
                            self._d_rb.record_draft_step(s)
                        if is_cuda:
                            e1.record()
                            draft_gpu_events.append((e0, e1))
                        else:
                            draft_cpu_ms += (time.perf_counter() - tg0) * 1000.0
                        tr1 = time.perf_counter()
                        self._d_rb.rollback(k_written=chunk, k_keep=max(1, chunk - 2))
                        draft_rb_ms += (time.perf_counter() - tr1) * 1000.0
                    else:
                        for _ in range(chunk):
                            _ = self._draft_q1_fn(tok1, d_cache)
                        crop_inkling_cache(d_cache, -min(2, chunk - 1))
                    done_d += chunk
                _sync_cuda(device)
                draft_total_ms = (time.perf_counter() - td0) * 1000.0
                c_d1 = dynamo_counter_snapshot()

                # Timed steady-state Draft q=2 (fused full-accept catch-up)
                draft_q2_gpu_ms = 0.0
                n_q2 = 6 if (self.use_fused_catchup_q2 and self.cache_type == "static") else 0
                q2_events: list[tuple[Any, Any]] = []
                if n_q2 > 0:
                    assert self._d_rb is not None
                    for _ in range(n_q2):
                        if self._is_cache_crossing_swa(d_cache, 2):
                            break
                        self._d_rb.begin_round()
                        if is_cuda:
                            e0 = torch.cuda.Event(enable_timing=True)
                            e1 = torch.cuda.Event(enable_timing=True)
                            e0.record()
                            _ = self._draft_q2_fn(tok2, d_cache)
                            e1.record()
                            q2_events.append((e0, e1))
                        else:
                            tg0 = time.perf_counter()
                            _ = self._draft_q2_fn(tok2, d_cache)
                            draft_q2_gpu_ms += (time.perf_counter() - tg0) * 1000.0
                        self._d_rb.record_draft_step(2)
                        self._d_rb.rollback(k_written=2, k_keep=0)
                    _sync_cuda(device)
                    if is_cuda and q2_events:
                        draft_q2_gpu_ms = sum(a.elapsed_time(b) for a, b in q2_events)

                # Timed steady-state Verify q = gamma + 1 (wall + pure GPU event time)
                c_v0 = dynamo_counter_snapshot()
                adapter.set_mode("target")
                verify_rb_ms = 0.0
                verify_gpu_events: list[tuple[Any, Any]] = []
                verify_cpu_ms = 0.0
                _sync_cuda(device)
                tv0 = time.perf_counter()
                for vi in range(n_verify_steps):
                    n_rem = (vi % min(3, self.q_verify - 1)) + 1
                    if self.cache_type == "static":
                        assert self._t_rb is not None
                        tr0 = time.perf_counter()
                        self._t_rb.begin_round()
                        verify_rb_ms += (time.perf_counter() - tr0) * 1000.0
                        if is_cuda:
                            e0 = torch.cuda.Event(enable_timing=True)
                            e1 = torch.cuda.Event(enable_timing=True)
                            e0.record()
                        else:
                            tg0 = time.perf_counter()
                        if self._is_verify_crossing_swa(t_cache):
                            _ = self._verify_q_raw(tokq, t_cache)
                        else:
                            _ = self._verify_q_fn(tokq, t_cache)
                        if is_cuda:
                            e1.record()
                            verify_gpu_events.append((e0, e1))
                        else:
                            verify_cpu_ms += (time.perf_counter() - tg0) * 1000.0
                        tr1 = time.perf_counter()
                        self._t_rb.rollback(k_written=self.q_verify, k_keep=self.q_verify - n_rem)
                        verify_rb_ms += (time.perf_counter() - tr1) * 1000.0
                    else:
                        _ = self._verify_q_fn(tokq, t_cache)
                        crop_inkling_cache(t_cache, -n_rem)
                _sync_cuda(device)
                verify_total_ms = (time.perf_counter() - tv0) * 1000.0
                c_v1 = dynamo_counter_snapshot()
        finally:
            adapter.set_mode("target")

        draft_gpu_total = (
            sum(a.elapsed_time(b) for a, b in draft_gpu_events) if (is_cuda and draft_gpu_events) else draft_cpu_ms
        )
        verify_gpu_total = (
            sum(a.elapsed_time(b) for a, b in verify_gpu_events) if (is_cuda and verify_gpu_events) else verify_cpu_ms
        )
        n_q2_done = len(q2_events) if is_cuda else n_q2

        return {
            "cache_type": self.cache_type,
            "compile_mode": self.compile_mode,
            "draft_mode": self.draft_mode,
            "gamma": self.gamma,
            "q_verify": self.q_verify,
            "use_fused_catchup_q2": self.use_fused_catchup_q2,
            "prompt_tokens": int(prompt_ids.shape[1]),
            "draft_ms_per_tok": round(draft_total_ms / max(n_draft_steps, 1), 3),
            "draft_gpu_ms_per_tok": round(draft_gpu_total / max(n_draft_steps, 1), 3) if draft_gpu_total > 0 else None,
            "draft_q2_gpu_ms_per_call": round(draft_q2_gpu_ms / max(n_q2_done, 1), 3) if n_q2_done > 0 else None,
            "draft_tok_s": round(n_draft_steps / max(draft_total_ms / 1000.0, 1e-6), 2),
            "draft_rb_ms_total": round(draft_rb_ms, 3),
            "verify_ms_per_round": round(verify_total_ms / max(n_verify_steps, 1), 3),
            "verify_gpu_ms_per_round": round(verify_gpu_total / max(n_verify_steps, 1), 3)
            if verify_gpu_total > 0
            else None,
            "verify_rb_ms_total": round(verify_rb_ms, 3),
            "dynamo_delta_draft": dynamo_counter_delta(c_d0, c_d1),
            "dynamo_delta_verify": dynamo_counter_delta(c_v0, c_v1),
            "is_cuda": is_cuda,
        }

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | Sequence[int] | None = None,
        seed: int = 42,
    ) -> CompiledBenchmarkStats:
        """Run lossless compiled Theseus 2.0 speculative decoding."""
        if max_new_tokens <= 0:
            return CompiledBenchmarkStats(_empty_result(), 0.0, {}, self.cache_type, self.compile_mode)
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
            raise ValueError(f"Expected prompt_ids shape [1, T], got {tuple(prompt_ids.shape)}.")

        device = prompt_ids.device
        is_cuda = device.type == "cuda"
        eos_set = _normalize_eos_ids(eos_token_id)
        gen_draft = torch.Generator(device=device)
        gen_draft.manual_seed(int(seed) + 10007)
        gen_verify = torch.Generator(device=device)
        gen_verify.manual_seed(int(seed))
        adapter = self.adapter

        c_before = dynamo_counter_snapshot()
        _sync_cuda(device)
        t_pf0 = time.perf_counter()

        try:
            t_cache, d_cache, first_logits = self._prepare_caches_and_prefill(prompt_ids)
            first_tok = _sample_from_logits(first_logits, temperature, gen_verify, top_p=top_p)
            _sync_cuda(device)
            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

            generated = [first_tok]
            if first_tok in eos_set or max_new_tokens == 1:
                c_after = dynamo_counter_snapshot()
                return CompiledBenchmarkStats(
                    _empty_result(prefill_ms=prefill_ms, tokens=generated, n_rounds=0),
                    0.0,
                    dynamo_counter_delta(c_before, c_after),
                    self.cache_type,
                    self.compile_mode,
                )

            cur_tok = first_tok
            # Pending tokens to feed to draft before predicting the first speculative token:
            # length 1 ([cur_tok]) normally, or length 2 ([prev_last_draft, cur_tok]) after full accept.
            draft_pending: list[int] = [cur_tok]
            n_rounds = 0
            tot_proposed = 0
            tot_accepted = 0
            tot_tested = 0

            draft_events: list[tuple[Any, Any]] = []
            verify_events: list[tuple[Any, Any]] = []
            cpu_draft_ms = 0.0
            cpu_verify_ms = 0.0
            rollback_ms = 0.0

            tok1_buf = torch.empty((1, 1), dtype=torch.long, device=device)
            tok2_buf = torch.empty((1, 2), dtype=torch.long, device=device)
            verify_buf = torch.empty((1, self.q_verify), dtype=torch.long, device=device)

            _sync_cuda(device)
            t_dec0 = time.perf_counter()

            with _eager_attn_context(adapter.model, adapter.backbone):
                while len(generated) < max_new_tokens:
                    g_eff = self.gamma  # Fixed gamma => single compiled verify_q shape, zero tail recompiles
                    n_catchup = len(draft_pending) - 1  # 0 or 1
                    k_written_d = n_catchup + g_eff

                    # ---- Draft phase (fixed q=1, plus fused q=2 on full-accept catch-up rounds) ----
                    adapter.set_mode(self.draft_mode)
                    if self.cache_type == "static":
                        assert self._d_rb is not None
                        tr0 = time.perf_counter()
                        self._d_rb.begin_round()
                        rollback_ms += (time.perf_counter() - tr0) * 1000.0

                    if is_cuda:
                        ed0 = torch.cuda.Event(enable_timing=True)
                        ed1 = torch.cuda.Event(enable_timing=True)
                        ed0.record()
                    else:
                        td0 = time.perf_counter()

                    draft_tokens: list[int] = []
                    draft_logits_list: list[torch.Tensor] = []
                    step_s = 0

                    if n_catchup == 1 and self.use_fused_catchup_q2 and not self._is_cache_crossing_swa(d_cache, 2):
                        # Fused 2-token catch-up + first draft prediction in ONE compiled call.
                        # Safe for rollback because k_keep_d = 2 + n_acc >= 2 (never rolls back inside the pair).
                        tok2_buf[0, 0] = draft_pending[0]
                        tok2_buf[0, 1] = draft_pending[1]
                        if self.compile_mode == "reduce-overhead":
                            torch.compiler.cudagraph_mark_step_begin()
                        d_logits = self._draft_q2_fn(tok2_buf, d_cache)
                        step_s = 2
                        if self.cache_type == "static":
                            assert self._d_rb is not None
                            self._d_rb.record_draft_step(step_s)
                        d_logit_1d = d_logits[0, -1].clone()
                        step_tok = _sample_from_logits(d_logit_1d, temperature, gen_draft, top_p=top_p)
                        draft_tokens.append(step_tok)
                        draft_logits_list.append(d_logit_1d)
                        n_rem_q1 = g_eff - 1
                    else:
                        # Feed any catch-up token via compiled q=1 (normal rounds have n_catchup=0)
                        for catch_tok in draft_pending[:-1]:
                            tok1_buf[0, 0] = catch_tok
                            if self.compile_mode == "reduce-overhead":
                                torch.compiler.cudagraph_mark_step_begin()
                            _ = self._draft_q1_fn(tok1_buf, d_cache)
                            step_s += 1
                            if self.cache_type == "static":
                                assert self._d_rb is not None
                                self._d_rb.record_draft_step(step_s)
                        step_tok = draft_pending[-1]
                        n_rem_q1 = g_eff

                    # Generate remaining speculative tokens via compiled q=1
                    for _ in range(n_rem_q1):
                        tok1_buf[0, 0] = step_tok
                        if self.compile_mode == "reduce-overhead":
                            torch.compiler.cudagraph_mark_step_begin()
                        d_logits = self._draft_q1_fn(tok1_buf, d_cache)
                        step_s += 1
                        if self.cache_type == "static":
                            assert self._d_rb is not None
                            self._d_rb.record_draft_step(step_s)
                        d_logit_1d = d_logits[0, -1].clone()
                        step_tok = _sample_from_logits(d_logit_1d, temperature, gen_draft, top_p=top_p)
                        draft_tokens.append(step_tok)
                        draft_logits_list.append(d_logit_1d)

                    if is_cuda:
                        ed1.record()
                        draft_events.append((ed0, ed1))
                    else:
                        cpu_draft_ms += (time.perf_counter() - td0) * 1000.0

                    # ---- Verify phase (single fixed q = gamma + 1 compiled) ----
                    adapter.set_mode("target")
                    if self.cache_type == "static":
                        assert self._t_rb is not None
                        tr0 = time.perf_counter()
                        self._t_rb.begin_round()
                        rollback_ms += (time.perf_counter() - tr0) * 1000.0

                    if is_cuda:
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                    else:
                        tv0 = time.perf_counter()

                    verify_buf[0, 0] = cur_tok
                    for idx_d, dt in enumerate(draft_tokens):
                        verify_buf[0, idx_d + 1] = dt
                    if self._is_verify_crossing_swa(t_cache):
                        # Single window-crossing round: run eager to avoid one-shot Regime-2 graph compile.
                        target_logits_seq = self._verify_q_raw(verify_buf, t_cache)[0]
                    else:
                        if self.compile_mode == "reduce-overhead":
                            torch.compiler.cudagraph_mark_step_begin()
                        target_logits_seq = self._verify_q_fn(verify_buf, t_cache)[0]

                    if is_cuda:
                        ev1.record()
                        verify_events.append((ev0, ev1))
                    else:
                        cpu_verify_ms += (time.perf_counter() - tv0) * 1000.0

                    committed, n_acc = verify_draft_tokens_exact(
                        draft_tokens,
                        draft_logits_list,
                        target_logits_seq,
                        temperature=temperature,
                        top_p=top_p,
                        generator=gen_verify,
                    )
                    n_rounds += 1
                    tot_proposed += g_eff
                    tot_accepted += n_acc
                    tot_tested += min(n_acc + 1, g_eff)

                    hit_stop = False
                    for tok in committed:
                        generated.append(tok)
                        if tok in eos_set or len(generated) >= max_new_tokens:
                            hit_stop = True
                            break
                    if hit_stop:
                        break

                    # ---- Exact bit-identical cache rollback ----
                    tr0 = time.perf_counter()
                    if self.cache_type == "static":
                        assert self._t_rb is not None and self._d_rb is not None
                        self._t_rb.rollback(k_written=self.q_verify, k_keep=n_acc + 1)
                        if n_acc < g_eff:
                            k_keep_d = n_catchup + 1 + n_acc
                            self._d_rb.rollback(k_written=k_written_d, k_keep=k_keep_d)
                            cur_tok = committed[-1]
                            draft_pending = [cur_tok]
                        else:
                            cur_tok = committed[-1]
                            draft_pending = [draft_tokens[-1], cur_tok]
                    else:
                        crop_inkling_cache(t_cache, -(g_eff - n_acc))
                        if n_acc < g_eff:
                            crop_inkling_cache(d_cache, -(g_eff - 1 - n_acc))
                            cur_tok = committed[-1]
                            draft_pending = [cur_tok]
                        else:
                            crop_inkling_cache(d_cache, 0)
                            cur_tok = committed[-1]
                            draft_pending = [draft_tokens[-1], cur_tok]
                    rollback_ms += (time.perf_counter() - tr0) * 1000.0
        finally:
            adapter.set_mode("target")

        _sync_cuda(device)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        c_after = dynamo_counter_snapshot()

        if is_cuda:
            draft_ms = sum(e0.elapsed_time(e1) for e0, e1 in draft_events)
            verify_ms = sum(e0.elapsed_time(e1) for e0, e1 in verify_events)
        else:
            draft_ms = cpu_draft_ms
            verify_ms = cpu_verify_ms

        n_gen = len(generated)
        n_dec = max(0, n_gen - 1)
        dec_tok_s = (n_dec / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
        tot_tok_s = n_gen / ((prefill_ms + decode_ms) / 1000.0)
        res = SpeculativeGenerationResult(
            tokens=generated,
            n_generated=n_gen,
            n_rounds=n_rounds,
            total_draft_proposed=tot_proposed,
            total_draft_accepted=tot_accepted,
            total_draft_tested=tot_tested,
            mean_accepted_per_round=round(tot_accepted / max(n_rounds, 1), 4),
            mean_tokens_per_round=round((tot_accepted + n_rounds) / max(n_rounds, 1), 4),
            realized_alpha=round(tot_accepted / max(tot_tested, 1), 5),
            accept_over_gamma=round(tot_accepted / max(tot_proposed, 1), 5),
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            draft_ms=round(draft_ms, 2),
            verify_ms=round(verify_ms, 2),
            decode_tok_s=round(dec_tok_s, 3),
            total_tok_s=round(tot_tok_s, 3),
        )
        return CompiledBenchmarkStats(
            result=res,
            rollback_ms=round(rollback_ms, 2),
            dynamo_delta=dynamo_counter_delta(c_before, c_after),
            cache_type=self.cache_type,
            compile_mode=self.compile_mode,
        )
