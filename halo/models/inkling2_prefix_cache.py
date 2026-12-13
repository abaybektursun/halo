"""Zero-copy reusable StaticCache prefix seeding and serialization for Inkling-2-Mini."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import DynamicCache, StaticCache

from halo.kernels.circular_swa import extract_linear_swa_kv

logger = logging.getLogger(__name__)


def expand_looped_cache(cache: Any, model_config: Any) -> Any:
    """Expand a 24-layer StaticCache or DynamicCache to all looped Inkling-2-Mini layers."""
    tcfg = model_config.get_text_config(decoder=True) if hasattr(model_config, "get_text_config") else model_config
    loop_passes = int(getattr(tcfg, "loop_num_passes", 1) or 1)
    loop_start = getattr(tcfg, "loop_layer_index_start", None)
    loop_end = getattr(tcfg, "loop_layer_index_end", None)
    n_hidden = int(getattr(tcfg, "num_hidden_layers", len(cache.layers)))
    if loop_passes > 1 and loop_start is not None and loop_end is not None and len(cache.layers) == n_hidden:
        loop_cache_layers = cache.layers[int(loop_start) : int(loop_end)]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (loop_passes - 1)]
    return cache


@torch.no_grad()
def merge_single_row_hybrid_caches_left_padded(
    caches: Sequence[Any],
    seq_lens: Sequence[int],
    model_config: Any,
    device: torch.device | str | None = None,
) -> tuple[Any, int]:
    """Merge single-row hybrid KV + ShortConv ``DynamicCache`` instances into one left-padded batched cache.

    Preserves all ``LinearAttentionCacheLayerMixin`` metadata (``is_conv_states_initialized``,
    ``is_recurrent_states_initialized``, ``has_previous_state``, ``conv_kernel_size``,
    ``cumulative_length_linear``, ``dtype``) so decode step 0 never re-runs ``lazy_initialization()``
    and zeroes prefilled ShortConv ring buffers.
    """
    if not caches:
        raise ValueError("merge_single_row_hybrid_caches_left_padded requires at least one cache.")
    if len(caches) != len(seq_lens):
        raise ValueError(f"caches ({len(caches)}) and seq_lens ({len(seq_lens)}) must have equal length.")

    l_max = max(int(s) for s in seq_lens)
    if len(caches) == 1:
        return caches[0], l_max

    if device is not None:
        target_dev = torch.device(device)
    else:
        inferred_dev: torch.device | None = None
        for layer in getattr(caches[0], "layers", None) or []:
            keys = getattr(layer, "keys", None)
            if torch.is_tensor(keys):
                inferred_dev = keys.device
                break
        target_dev = inferred_dev if inferred_dev is not None else torch.device("cpu")

    merged = expand_looped_cache(DynamicCache(config=model_config), model_config)
    for l_idx, m_layer in enumerate(merged.layers):
        peers = [c.layers[l_idx] for c in caches]
        ref = peers[0]
        m_layer.device = target_dev
        for attr in ("is_initialized", "sliding_window", "record_past", "dtype"):
            if hasattr(ref, attr):
                setattr(m_layer, attr, getattr(ref, attr))
        for dict_attr in (
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "has_previous_state",
            "conv_kernel_size",
        ):
            val = getattr(ref, dict_attr, None)
            if isinstance(val, dict):
                setattr(m_layer, dict_attr, dict(val))
            elif val is not None:
                setattr(m_layer, dict_attr, copy.deepcopy(val))
        cum_lin = getattr(ref, "cumulative_length_linear", None)
        if torch.is_tensor(cum_lin):
            m_layer.cumulative_length_linear = torch.tensor(l_max, dtype=cum_lin.dtype, device=target_dev)
        elif isinstance(cum_lin, int):
            m_layer.cumulative_length_linear = l_max
        sw_tensor = getattr(ref, "_sliding_window_tensor", None)
        if torch.is_tensor(sw_tensor):
            m_layer._sliding_window_tensor = sw_tensor.to(device=target_dev, copy=True)

        is_sliding = bool(getattr(ref, "is_sliding", False))
        if is_sliding:
            w = int(getattr(ref, "sliding_window", 1024))
            m_layer.cumulative_length = l_max
            target_kv_len = min(l_max, w - 1)
        else:
            target_kv_len = l_max

        for kv_attr in ("keys", "values"):
            t0 = getattr(ref, kv_attr, None)
            if torch.is_tensor(t0) and t0.numel() > 0:
                padded_list = []
                for peer in peers:
                    if is_sliding and getattr(peer, "_circular_layout_active", False):
                        lin_k, lin_v = extract_linear_swa_kv(peer, keep_full_window=False)
                        raw_tp = lin_k if kv_attr == "keys" else lin_v
                        assert raw_tp is not None
                        tp = raw_tp.to(device=target_dev)
                    else:
                        tp = getattr(peer, kv_attr).to(device=target_dev)
                    cur_len = int(tp.shape[-2])
                    if cur_len < target_kv_len:
                        zeros = torch.zeros(
                            (tp.shape[0], tp.shape[1], target_kv_len - cur_len, tp.shape[3]),
                            dtype=tp.dtype,
                            device=target_dev,
                        )
                        tp = torch.cat([zeros, tp], dim=-2)
                    elif cur_len > target_kv_len:
                        tp = tp[:, :, -target_kv_len:, :]
                    padded_list.append(tp)
                setattr(m_layer, kv_attr, torch.cat(padded_list, dim=0).contiguous())

        for st_attr in ("conv_states", "recurrent_states"):
            s0 = getattr(ref, st_attr, None)
            if s0 is None:
                continue
            if isinstance(s0, dict):
                out_d: dict[Any, Any] = {}
                for k, v0 in s0.items():
                    if torch.is_tensor(v0) and v0.numel() > 0:
                        out_d[k] = torch.cat(
                            [getattr(peer, st_attr)[k].to(device=target_dev) for peer in peers],
                            dim=0,
                        ).contiguous()
                    else:
                        out_d[k] = v0
                setattr(m_layer, st_attr, out_d)
            elif torch.is_tensor(s0) and s0.numel() > 0:
                setattr(
                    m_layer,
                    st_attr,
                    torch.cat([getattr(peer, st_attr).to(device=target_dev) for peer in peers], dim=0).contiguous(),
                )
    return merged, l_max


def get_static_cache_full_capacity(cache: Any) -> int | None:
    """Return full-attention capacity for a ``StaticCache``, ignoring sliding-window layer caps."""
    if cache is None:
        return None
    is_compileable = bool(getattr(cache, "is_compileable", False))
    layers = getattr(cache, "layers", None)
    if is_compileable and isinstance(layers, Sequence) and layers:
        full_caps = [
            int(getattr(layer, "max_cache_len", -1))
            for layer in layers
            if not bool(getattr(layer, "is_sliding", False))
            and isinstance(getattr(layer, "max_cache_len", None), int)
            and int(getattr(layer, "max_cache_len", -1)) > 0
        ]
        if full_caps:
            return min(full_caps)
        all_caps = [
            int(getattr(layer, "max_cache_len", -1))
            for layer in layers
            if isinstance(getattr(layer, "max_cache_len", None), int) and int(getattr(layer, "max_cache_len", -1)) > 0
        ]
        if all_caps:
            return min(all_caps)
    max_len = getattr(cache, "max_cache_len", None)
    if isinstance(max_len, int) and max_len > 0:
        return max_len
    return None


def _resolve_layer_prefix_length(cache: Any, explicit_prefix_len: int | None) -> int:
    if explicit_prefix_len is not None:
        return int(explicit_prefix_len)
    get_seq_len = getattr(cache, "get_seq_length", None)
    if callable(get_seq_len):
        val = get_seq_len()
        if torch.is_tensor(val):
            return int(val.item())
        return int(val)
    layers = getattr(cache, "layers", None) or []
    for layer in layers:
        cum = getattr(layer, "cumulative_length", None)
        if torch.is_tensor(cum):
            return int(cum.item())
        if isinstance(cum, int):
            return cum
        keys = getattr(layer, "keys", None)
        if torch.is_tensor(keys) and keys.ndim >= 3:
            return int(keys.shape[-2])
    raise ValueError("Unable to infer prefix_len from cache; pass prefix_len explicitly.")


def extract_prefix_snapshot_from_cache(
    cache: Any,
    *,
    prefix_len: int | None = None,
    prefix_ids: Sequence[int] | None = None,
    row_idx: int = 0,
    device: torch.device | str | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Extract an in-memory ``(meta, tensors)`` batch-1 prefix snapshot from a ``DynamicCache`` or ``StaticCache``."""
    p_len = _resolve_layer_prefix_length(cache, prefix_len)
    if p_len <= 0:
        raise ValueError(f"prefix_len must be > 0, got {p_len}")

    layers = getattr(cache, "layers", None)
    if not isinstance(layers, Sequence) or not layers:
        raise ValueError("extract_prefix_snapshot_from_cache requires a cache with a non-empty .layers list")

    target_dev = torch.device(device) if device is not None else None
    tensors: dict[str, torch.Tensor] = {}
    layer_metas: list[dict[str, Any]] = []

    def _pack_tensor(t: torch.Tensor, *, slice_batch: bool = True) -> torch.Tensor:
        out = t.detach()
        if slice_batch and out.ndim >= 1 and out.shape[0] > 1:
            out = out[row_idx : row_idx + 1]
        if target_dev is not None and out.device != target_dev:
            out = out.to(device=target_dev)
        return out.clone().contiguous()

    for l_idx, layer in enumerate(layers):
        is_sliding = bool(getattr(layer, "is_sliding", False))
        l_meta: dict[str, Any] = {
            "layer_idx": l_idx,
            "class_name": type(layer).__name__,
            "is_sliding": is_sliding,
            "scalars": {},
            "tensor_attrs": [],
            "dict_tensor_attrs": {},
        }

        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if torch.is_tensor(keys) and torch.is_tensor(values):
            if is_sliding:
                layer_w = getattr(layer, "max_cache_len", None)
                if not isinstance(layer_w, int) or layer_w <= 0:
                    layer_w = getattr(layer, "sliding_window", None)
                if getattr(layer, "_circular_layout_active", False) and isinstance(layer_w, int) and layer_w > 0:
                    # Circular ring layout: logical position p sits at physical slot p % W.
                    n_keep = min(p_len, layer_w - 1) if p_len >= layer_w else p_len
                    slots = torch.remainder(
                        torch.arange(p_len - n_keep, p_len, device=keys.device, dtype=torch.long), layer_w
                    )
                    k_slice = keys.index_select(2, slots)
                    v_slice = values.index_select(2, slots)
                elif isinstance(layer_w, int) and layer_w > 0 and keys.shape[-2] == layer_w:
                    # StaticSlidingWindowLayer layout: when full (p_len >= W), active tail for continuation is [:, :, 1:, :].
                    if p_len >= layer_w:
                        k_slice = keys[:, :, 1:, :]
                        v_slice = values[:, :, 1:, :]
                    else:
                        k_slice = keys[:, :, :p_len, :]
                        v_slice = values[:, :, :p_len, :]
                else:
                    # DynamicSlidingWindowLayer already holds min(p_len, W - 1) tokens.
                    k_slice = keys
                    v_slice = values
            else:
                k_slice = keys[:, :, :p_len, :]
                v_slice = values[:, :, :p_len, :]

            tensors[f"l{l_idx}.keys"] = _pack_tensor(k_slice, slice_batch=True)
            tensors[f"l{l_idx}.values"] = _pack_tensor(v_slice, slice_batch=True)
            l_meta["tensor_attrs"].extend(["keys", "values"])

        conv_states = getattr(layer, "conv_states", None)
        if isinstance(conv_states, dict) and conv_states:
            sub_entries: list[dict[str, Any]] = []
            for dk, dv in conv_states.items():
                if torch.is_tensor(dv):
                    t_key = f"l{l_idx}.conv_states.{dk}"
                    tensors[t_key] = _pack_tensor(dv, slice_batch=True)
                    sub_entries.append(
                        {
                            "key": dk,
                            "key_type": "int" if isinstance(dk, int) else "str",
                            "tensor_key": t_key,
                        }
                    )
                elif isinstance(dv, (int, float, bool, str)) or dv is None:
                    sub_entries.append(
                        {
                            "key": dk,
                            "key_type": "int" if isinstance(dk, int) else "str",
                            "scalar": dv,
                        }
                    )
            l_meta["dict_tensor_attrs"]["conv_states"] = sub_entries

        layer_metas.append(l_meta)

    meta: dict[str, Any] = {
        "prefix_len": p_len,
        "prefix_ids": [int(t) for t in prefix_ids] if prefix_ids is not None else [],
        "num_cache_layers": len(layer_metas),
        "num_tensors": len(tensors),
        "layers": layer_metas,
    }
    return meta, tensors


def serialize_prefix_cache(
    cache: Any,
    *,
    prefix_ids: Sequence[int],
    out_dir: Path,
    artifact_name: str,
) -> dict[str, Any]:
    """Serialize all KV + ShortConv tensors & metadata of a batch=1 prefix cache to disk."""
    from safetensors.torch import save_file  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    meta, tensors = extract_prefix_snapshot_from_cache(
        cache,
        prefix_len=len(prefix_ids),
        prefix_ids=prefix_ids,
        device="cpu",
    )

    st_path = out_dir / f"{artifact_name}.safetensors"
    meta_path = out_dir / f"{artifact_name}.meta.json"
    save_file(tensors, str(st_path))
    st_bytes = st_path.stat().st_size
    st_sha256 = hashlib.sha256(st_path.read_bytes()).hexdigest()

    meta.update(
        {
            "artifact_name": artifact_name,
            "safetensors_file": st_path.name,
            "safetensors_bytes": st_bytes,
            "safetensors_mb": round(st_bytes / (1024.0 * 1024.0), 3),
            "safetensors_sha256": st_sha256,
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_prefix_cache_artifact(
    artifact_dir: Path,
    artifact_name: str,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Load and SHA-256-verify a serialized prefix cache artifact from disk onto CPU."""
    from safetensors.torch import load_file  # noqa: PLC0415

    meta = json.loads((artifact_dir / f"{artifact_name}.meta.json").read_text(encoding="utf-8"))
    st_path = artifact_dir / meta["safetensors_file"]
    actual_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
    if actual_sha != meta["safetensors_sha256"]:
        raise RuntimeError(f"KV artifact SHA-256 mismatch: {actual_sha} != {meta['safetensors_sha256']}")
    return meta, load_file(str(st_path), device="cpu")


class ZeroCopyPrefixStaticCache:
    """Reusable pre-allocated ``StaticCache`` with zero-allocation in-place prefix seeding.

    Supports both:
    - ``decode_compatible=True`` (default): preserves standard ``StaticLayer`` / ``StaticSlidingWindowLayer``
      fixed-shape ``[B, H, max_cache_len, D]`` / ``[B, H, W, D]`` buffers and ``data_ptr()`` addresses so
      ``model.generate(..., cache=cache, compile_config=...)`` runs compiled decode with prefix reuse and
      zero full-attention prefix bytes copied on re-seed (just ``cumulative_length.fill_(P)``).
    - ``decode_compatible=False``: flat contiguous work-pool mode for rectangular FlexAttention
      ``prefill_suffix_batch`` without subsequent static decode.
    """

    def __init__(
        self,
        model_config: Any,
        artifact_meta: dict[str, Any],
        artifact_tensors: dict[str, torch.Tensor],
        *,
        batch_size: int = 1,
        max_cache_len: int,
        device: torch.device | str,
        decode_compatible: bool = True,
    ) -> None:
        self.batch_size = int(batch_size)
        self.max_cache_len = int(max_cache_len)
        self.device = torch.device(device)
        self.prefix_len = int(artifact_meta["prefix_len"])
        self.meta = artifact_meta
        self.decode_compatible = bool(decode_compatible)

        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.prefix_len > self.max_cache_len:
            raise ValueError(f"prefix_len={self.prefix_len} exceeds max_cache_len={self.max_cache_len}")

        self._dev_tensors: dict[str, torch.Tensor] = {
            k: v.detach().to(device=self.device, non_blocking=False).contiguous() for k, v in artifact_tensors.items()
        }

        self.cache = expand_looped_cache(
            StaticCache(config=model_config, max_cache_len=self.max_cache_len),
            model_config,
        )
        if len(self.cache.layers) != len(artifact_meta["layers"]):
            raise ValueError(
                f"StaticCache layer count mismatch: {len(self.cache.layers)} vs {len(artifact_meta['layers'])}"
            )

        self._sliding_seed_plan: list[
            tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, int]
        ] = []
        self._full_layers: list[tuple[Any, torch.Tensor, torch.Tensor]] = []
        self._conv_seed_plan: list[tuple[Any, int | str, torch.Tensor, torch.Tensor, int]] = []

        for l_meta, layer in zip(artifact_meta["layers"], self.cache.layers, strict=True):
            l_idx = int(l_meta["layer_idx"])
            layer.device = self.device
            layer.batch_size = self.batch_size

            k_src = self._dev_tensors.get(f"l{l_idx}.keys")
            v_src = self._dev_tensors.get(f"l{l_idx}.values")
            if k_src is not None and v_src is not None:
                _, n_kv_heads, src_len, k_dim = k_src.shape
                v_dim = v_src.shape[-1]
                layer.num_heads = int(n_kv_heads)
                layer.k_head_dim = int(k_dim)
                layer.v_head_dim = int(v_dim)
                layer.cumulative_length = torch.tensor(self.prefix_len, dtype=torch.long, device=self.device)
                layer.is_initialized = True

                if bool(getattr(layer, "is_sliding", False)):
                    w = int(layer.max_cache_len)
                    is_full = self.prefix_len >= w
                    layer.cumulative_length_int = self.prefix_len
                    k_buf = torch.zeros((self.batch_size, n_kv_heads, w, k_dim), dtype=k_src.dtype, device=self.device)
                    v_buf = torch.zeros((self.batch_size, n_kv_heads, w, v_dim), dtype=v_src.dtype, device=self.device)
                    layer.keys = k_buf
                    layer.values = v_buf

                    if is_full:
                        expected_src = w - 1
                        if src_len == w:
                            k_src = k_src[:, :, 1:, :].contiguous()
                            v_src = v_src[:, :, 1:, :].contiguous()
                            src_len = w - 1
                        if src_len != expected_src:
                            raise ValueError(f"Expected sliding prefix len {expected_src}, got {src_len}")
                        k_buf[:, :, 1:, :].copy_(k_src)
                        v_buf[:, :, 1:, :].copy_(v_src)
                    else:
                        if src_len != self.prefix_len:
                            raise ValueError(f"Expected sliding prefix len {self.prefix_len}, got {src_len}")
                        k_buf[:, :, : self.prefix_len, :].copy_(k_src)
                        v_buf[:, :, : self.prefix_len, :].copy_(v_src)

                    if not self.decode_compatible:
                        max_s_cap = max(self.max_cache_len - self.prefix_len, 1)
                        max_sw_kv = (w - 1 if is_full else self.prefix_len) + max_s_cap
                        k_work_flat = torch.empty(
                            self.batch_size * n_kv_heads * max_sw_kv * k_dim, dtype=k_src.dtype, device=self.device
                        )
                        v_work_flat = torch.empty(
                            self.batch_size * n_kv_heads * max_sw_kv * v_dim, dtype=v_src.dtype, device=self.device
                        )
                        layer._zcp_sw_p_int = self.prefix_len
                        layer._zcp_sw_is_full = is_full
                        layer._zcp_sw_k_src = k_src
                        layer._zcp_sw_v_src = v_src
                        layer._zcp_sw_k_flat = k_work_flat
                        layer._zcp_sw_v_flat = v_work_flat
                        layer._zcp_sw_w = w

                        def _fast_sliding_update(key_states, value_states, *args, _layer=layer, **kwargs):
                            b_n, h_n, q_n, dk = key_states.shape
                            dv = value_states.shape[-1]
                            p_n = _layer._zcp_sw_p_int
                            w_n = _layer._zcp_sw_w
                            _layer.cumulative_length_int = p_n + q_n
                            _layer._zcp_sw_p_int = p_n + q_n
                            _layer.cumulative_length.fill_(p_n + q_n)
                            if q_n > 1:
                                pref_n = (w_n - 1) if _layer._zcp_sw_is_full else p_n
                                kv_n = pref_n + q_n
                                k_view = _layer._zcp_sw_k_flat[: b_n * h_n * kv_n * dk].view(b_n, h_n, kv_n, dk)
                                v_view = _layer._zcp_sw_v_flat[: b_n * h_n * kv_n * dv].view(b_n, h_n, kv_n, dv)
                                k_view[:, :, :pref_n, :].copy_(_layer._zcp_sw_k_src)
                                v_view[:, :, :pref_n, :].copy_(_layer._zcp_sw_v_src)
                                k_view[:, :, pref_n:, :].copy_(key_states)
                                v_view[:, :, pref_n:, :].copy_(value_states)
                                if kv_n >= w_n:
                                    _layer.keys[:, :, :w_n, :].copy_(k_view[:, :, -w_n:, :])
                                    _layer.values[:, :, :w_n, :].copy_(v_view[:, :, -w_n:, :])
                                else:
                                    _layer.keys[:, :, :kv_n, :].copy_(k_view)
                                    _layer.values[:, :, :kv_n, :].copy_(v_view)
                                return k_view, v_view
                            return type(_layer).update(_layer, key_states, value_states, *args, **kwargs)

                        layer._disable_circular_swa = True
                        layer.update = _fast_sliding_update

                    self._sliding_seed_plan.append((layer, k_buf, v_buf, k_src, v_src, is_full, w))
                else:
                    if src_len != self.prefix_len:
                        raise ValueError(f"Expected full prefix len {self.prefix_len}, got {src_len}")
                    k_buf = torch.zeros(
                        (self.batch_size, n_kv_heads, self.max_cache_len, k_dim), dtype=k_src.dtype, device=self.device
                    )
                    v_buf = torch.zeros(
                        (self.batch_size, n_kv_heads, self.max_cache_len, v_dim), dtype=v_src.dtype, device=self.device
                    )
                    # Copy full-attention prefix ONCE at init; suffixes only write [prefix_len : prefix_len + S].
                    k_buf[:, :, : self.prefix_len, :].copy_(k_src)
                    v_buf[:, :, : self.prefix_len, :].copy_(v_src)
                    layer.keys = k_buf
                    layer.values = v_buf

                    if not self.decode_compatible:
                        k_flat = torch.empty(
                            self.batch_size * n_kv_heads * self.max_cache_len * k_dim,
                            dtype=k_src.dtype,
                            device=self.device,
                        )
                        v_flat = torch.empty(
                            self.batch_size * n_kv_heads * self.max_cache_len * v_dim,
                            dtype=v_src.dtype,
                            device=self.device,
                        )
                        layer._zcp_p_int = self.prefix_len
                        layer._zcp_k_flat = k_flat
                        layer._zcp_v_flat = v_flat
                        layer._zcp_k_src = k_src
                        layer._zcp_v_src = v_src

                        def _fast_full_update(key_states, value_states, *args, _layer=layer, **kwargs):
                            b_n, h_n, q_n, dk = key_states.shape
                            dv = value_states.shape[-1]
                            p_n = _layer._zcp_p_int
                            kv_n = p_n + q_n
                            k_view = _layer._zcp_k_flat[: b_n * h_n * kv_n * dk].view(b_n, h_n, kv_n, dk)
                            v_view = _layer._zcp_v_flat[: b_n * h_n * kv_n * dv].view(b_n, h_n, kv_n, dv)
                            k_view[:, :, :p_n, :].copy_(_layer._zcp_k_src)
                            v_view[:, :, :p_n, :].copy_(_layer._zcp_v_src)
                            k_view[:, :, p_n:, :].copy_(key_states)
                            v_view[:, :, p_n:, :].copy_(value_states)
                            _layer.keys = k_view
                            _layer.values = v_view
                            _layer._zcp_p_int = kv_n
                            _layer.cumulative_length.fill_(kv_n)
                            return k_view, v_view

                        def _fast_full_mask_sizes(query_length, _layer=layer):
                            return _layer._zcp_p_int + query_length, 0

                        layer.update = _fast_full_update
                        layer.get_mask_sizes = _fast_full_mask_sizes

                    self._full_layers.append((layer, k_buf, v_buf))

            conv_entries = l_meta.get("dict_tensor_attrs", {}).get("conv_states", [])
            if conv_entries:
                if not isinstance(getattr(layer, "conv_states", None), dict):
                    layer.conv_states = {}
                if not isinstance(getattr(layer, "conv_kernel_size", None), dict):
                    layer.conv_kernel_size = {}
                if not isinstance(getattr(layer, "is_conv_states_initialized", None), dict):
                    layer.is_conv_states_initialized = {}
                if not isinstance(getattr(layer, "has_previous_state", None), dict):
                    layer.has_previous_state = {}
                for entry in conv_entries:
                    dk: int | str = int(entry["key"]) if entry["key_type"] == "int" else str(entry["key"])
                    if "tensor_key" not in entry:
                        continue
                    c_src = self._dev_tensors[entry["tensor_key"]]
                    k_size = int(c_src.shape[-1])
                    buf = torch.empty((self.batch_size, *c_src.shape[1:]), dtype=c_src.dtype, device=self.device)
                    buf.copy_(c_src)
                    layer.conv_states[dk] = buf
                    layer.conv_kernel_size[dk] = k_size
                    layer.is_conv_states_initialized[dk] = True
                    layer.has_previous_state[dk] = True
                    self._conv_seed_plan.append((layer, dk, buf, c_src, k_size))

        self._dirty = False
        self._full_key_ptrs = [int(k_buf.data_ptr()) for _, k_buf, _ in self._full_layers]
        self._sliding_key_ptrs = [int(k_buf.data_ptr()) for _, k_buf, _, _, _, _, _ in self._sliding_seed_plan]

    @classmethod
    @torch.no_grad()
    def from_cache(
        cls,
        model_config: Any,
        source_cache: Any,
        *,
        prefix_len: int | None = None,
        prefix_ids: Sequence[int] | None = None,
        batch_size: int = 1,
        max_cache_len: int,
        device: torch.device | str | None = None,
        row_idx: int = 0,
        decode_compatible: bool = True,
    ) -> ZeroCopyPrefixStaticCache:
        """Build a reusable ``ZeroCopyPrefixStaticCache`` directly from an in-memory ``DynamicCache`` or ``StaticCache``."""
        inferred_dev = device
        if inferred_dev is None:
            layers = getattr(source_cache, "layers", None) or []
            for layer in layers:
                keys = getattr(layer, "keys", None)
                if torch.is_tensor(keys):
                    inferred_dev = keys.device
                    break
        if inferred_dev is None:
            inferred_dev = torch.device("cpu")

        meta, tensors = extract_prefix_snapshot_from_cache(
            source_cache,
            prefix_len=prefix_len,
            prefix_ids=prefix_ids,
            row_idx=row_idx,
            device=inferred_dev,
        )
        return cls(
            model_config,
            meta,
            tensors,
            batch_size=batch_size,
            max_cache_len=max_cache_len,
            device=inferred_dev,
            decode_compatible=decode_compatible,
        )

    def verify_static_addresses_invariant(self) -> bool:
        """True when all pre-allocated full-attention and sliding KV buffers kept their exact ``data_ptr()``."""
        full_ok = all(
            int(k_buf.data_ptr()) == exp
            for (_, k_buf, _), exp in zip(self._full_layers, self._full_key_ptrs, strict=True)
        )
        sliding_ok = all(
            int(k_buf.data_ptr()) == exp
            for (_, k_buf, _, _, _, _, _), exp in zip(self._sliding_seed_plan, self._sliding_key_ptrs, strict=True)
        )
        return full_ok and sliding_ok

    @torch.no_grad()
    def seed_in_place(self, active_batch_size: int | None = None) -> StaticCache:
        """Reset reusable ``StaticCache`` to exact prefix state for ``active_batch_size`` with zero allocations.

        Full-attention layers copy 0 bytes on re-seed (only ``cumulative_length.fill_(P)``).
        Sliding-window layers restore only the ``min(P, W - 1)`` prefix tail in place.
        ShortConv layers restore only the tiny ``[B, D, K]`` states in place.
        """
        b = self.batch_size if active_batch_size is None else int(active_batch_size)
        if not (1 <= b <= self.batch_size):
            raise ValueError(f"active_batch_size={b} outside [1, {self.batch_size}]")
        p = self.prefix_len
        for layer, k_buf, v_buf in self._full_layers:
            layer.batch_size = b
            layer.cumulative_length.fill_(p)
            if self.decode_compatible:
                layer.keys = k_buf if b == self.batch_size else k_buf[:b]
                layer.values = v_buf if b == self.batch_size else v_buf[:b]
            else:
                layer._zcp_p_int = p
        for layer, k_buf, v_buf, k_src, v_src, is_full, _w in self._sliding_seed_plan:
            k_view = k_buf if b == self.batch_size else k_buf[:b]
            v_view = v_buf if b == self.batch_size else v_buf[:b]
            if self._dirty:
                if is_full:
                    k_view[:, :, 0:1, :].zero_()
                    v_view[:, :, 0:1, :].zero_()
                    k_view[:, :, 1:, :].copy_(k_src)
                    v_view[:, :, 1:, :].copy_(v_src)
                else:
                    k_view[:, :, :p, :].copy_(k_src)
                    v_view[:, :, :p, :].copy_(v_src)
            layer.keys = k_view
            layer.values = v_view
            layer.batch_size = b
            layer.cumulative_length.fill_(p)
            layer.cumulative_length_int = p
            layer._circular_layout_active = False
            if not self.decode_compatible:
                layer._zcp_sw_p_int = p
        for layer, dk, c_buf, c_src, k_size in self._conv_seed_plan:
            c_view = c_buf if b == self.batch_size else c_buf[:b]
            layer.conv_states[dk] = c_view
            layer.conv_kernel_size[dk] = k_size
            layer.is_conv_states_initialized[dk] = True
            layer.has_previous_state[dk] = True
            if self._dirty:
                c_view.copy_(c_src)
        self._dirty = True
        return self.cache

    @torch.no_grad()
    def prefill_suffix_batch(
        self,
        model: torch.nn.Module,
        suffix_ids_batch: Sequence[Sequence[int]],
        *,
        pad_id: int = 0,
        cache_kw: str = "cache",
        use_ltk: bool = True,
    ) -> torch.Tensor:
        """Run one batched forward over ``suffix_ids_batch`` reusing the seeded prefix state."""
        b_cur = len(suffix_ids_batch)
        if not (1 <= b_cur <= self.batch_size):
            raise ValueError(f"suffix_ids_batch size {b_cur} outside [1, {self.batch_size}]")
        lens = [len(s) for s in suffix_ids_batch]
        s_max = max(lens)
        if self.prefix_len + s_max > self.max_cache_len:
            raise ValueError(f"prefix({self.prefix_len}) + s_max({s_max}) > max_cache_len({self.max_cache_len})")

        cache = self.seed_in_place(active_batch_size=b_cur)
        inp = torch.full((b_cur, s_max), int(pad_id), dtype=torch.long, device=self.device)
        for i, seq in enumerate(suffix_ids_batch):
            inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
        pos = torch.arange(self.prefix_len, self.prefix_len + s_max, dtype=torch.long, device=self.device).unsqueeze(0)

        pf_kw: dict[str, Any] = {
            "input_ids": inp,
            "attention_mask": None,
            "position_ids": pos,
            cache_kw: cache,
            "use_cache": True,
        }
        if use_ltk:
            last_idx = [max(0, length - 1) for length in lens]
            pf_kw["logits_to_keep"] = torch.tensor(last_idx, dtype=torch.long, device=self.device).unsqueeze(1)
            try:
                out = model(**pf_kw)
                return out.logits[:, 0, :].float()
            except TypeError:
                pf_kw.pop("logits_to_keep", None)

        out = model(**pf_kw)
        row_idx = torch.arange(b_cur, device=self.device)
        col_idx = torch.tensor([max(0, length - 1) for length in lens], dtype=torch.long, device=self.device)
        return out.logits[row_idx, col_idx, :].float()
