"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per row and forward. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import functools
import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_UNIFORM_POS_ATTR = "_inkling2_uniform_positions"
_UNIFORM_MASK_ATTR = "_inkling2_uniform_padding_mask"
_DEFAULT_Q_OFFSETS_ATTR = "_inkling2_default_q_offsets"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
# Compact fallback for GPUs with <= 100 KiB opt-in SMEM per block (e.g. Ada SM89 L40S, where defaults need 128 KiB).
_KERNEL_OPTIONS_COMPACT = {
    "BLOCK_M": 64,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 32,
}
_COMPACT_SMEM_THRESHOLD = 131584


@functools.lru_cache(maxsize=16)
def _cuda_kernel_options(device_index: int) -> dict[str, int]:
    smem_optin = getattr(torch.cuda.get_device_properties(device_index), "shared_memory_per_block_optin", 0)
    return _KERNEL_OPTIONS_COMPACT if 0 < smem_optin < _COMPACT_SMEM_THRESHOLD else _KERNEL_OPTIONS


def _select_kernel_options(query: torch.Tensor) -> dict[str, int] | None:
    if query.dtype == torch.float32:
        return None
    if query.device.type == "cuda":
        device_index = query.device.index if query.device.index is not None else torch.cuda.current_device()
        return _cuda_kernel_options(device_index)
    return _KERNEL_OPTIONS


# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so a shorter row is padded past one tile; canonical unpadded multi-row batches
# run as one batched call (dynamic dim 0), while padded or heterogeneous batches fall back row by row.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has two shape families per attention signature (single-row B=1 and dynamic-batch B>1; heads, widths,
# relative extent and scaling of the layer; all inputs requiring grad or none), each compiled for training and
# forward-only at warm-up. Dynamic, so each micro-batch's batch size and length reuse the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(
    position_ids: torch.Tensor,
    window: int | None,
    batch: int,
    q_len: int,
    q_offset_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[batch, q_len]`` int32, the first key index in ``[0, kv_len)`` each query reaches: the start of its
    document or the edge of the sliding window where that is later."""
    q_key_index = torch.arange(q_len, device=position_ids.device, dtype=torch.int32)
    if q_offset_t is not None:
        q_key_index = q_key_index + q_offset_t
    first = torch.where(position_ids.expand(batch, -1) == 0, q_key_index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, q_key_index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor, q_offset_t: torch.Tensor | None = None) -> BlockMask:
    """``first`` is int32 ``[q_len]``, ``valid`` is int32 ``[kv_len]``, ``q_offset_t`` is a 1-element int32 tensor
    holding ``q_offset`` so different prefix lengths and full/sliding layers share one compiled graph."""
    q_len = first.shape[0]
    kv_len = valid.shape[0]
    if q_offset_t is None:
        q_offset_t = torch.tensor([kv_len - q_len], dtype=torch.int32, device=first.device)

    def mask_mod(b, h, q_idx, kv_idx):
        q_pos = q_idx + q_offset_t[0]
        return (kv_idx <= q_pos) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        if q_len > _MIN_ROW_LENGTH:
            torch._dynamo.mark_dynamic(first, 0)
        if kv_len > _MIN_ROW_LENGTH:
            torch._dynamo.mark_dynamic(valid, 0)
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=first.device)


def _rows_share_mask(position_ids: torch.Tensor, padding_mask: torch.Tensor | None) -> bool:
    """True when every batch row has the identical layout (absent or uniform padding mask and shared/equal positions)."""
    if padding_mask is not None and padding_mask.shape[0] > 1 and padding_mask.stride(0) != 0:
        uniform_m = getattr(padding_mask, _UNIFORM_MASK_ATTR, None)
        if uniform_m is None:
            uniform_m = bool((padding_mask == padding_mask[:1]).all())
            setattr(padding_mask, _UNIFORM_MASK_ATTR, uniform_m)
        if not uniform_m:
            return False
    if position_ids.shape[0] == 1 or position_ids.stride(0) == 0:
        return True
    uniform = getattr(position_ids, _UNIFORM_POS_ATTR, None)
    if uniform is None:
        uniform = bool((position_ids == position_ids[:1]).all())
        setattr(position_ids, _UNIFORM_POS_ATTR, uniform)
    return uniform


def _normalize_valid_mask(
    padding_mask: torch.Tensor | None, rows: int, kv_len: int, device: torch.device
) -> torch.Tensor:
    if padding_mask is None:
        return torch.ones(rows, kv_len, dtype=torch.int32, device=device)
    pm = padding_mask[:1] if (rows == 1 and padding_mask.shape[0] > 1) else padding_mask
    if pm.shape[1] > kv_len:
        pm = pm[:, -kv_len:]
    valid = pm.bool().to(torch.int32)
    if valid.shape[1] < kv_len:
        valid = torch.nn.functional.pad(valid, (0, kv_len - valid.shape[1]), value=0)
    return valid


def _row_block_masks(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    q_len: int,
    kv_len: int | None = None,
    q_offset_t: torch.Tensor | None = None,
) -> list[BlockMask]:
    """One rectangular mask per batch row, each over ``max(q_len, _MIN_ROW_LENGTH) x max(kv_len, _MIN_ROW_LENGTH)``."""
    if kv_len is None:
        kv_len = q_len
    q_offset_key = q_offset_t
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, q_len, kv_len)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask and entry[1] is q_offset_key:
        return entry[2]
    if q_offset_t is None:
        q_offset_t = torch.tensor([kv_len - q_len], dtype=torch.int32, device=position_ids.device)

    shared = batch > 1 and _rows_share_mask(position_ids, padding_mask)
    rows = 1 if shared else batch
    first = _first_keys(position_ids[:1] if shared else position_ids, window, rows, q_len, q_offset_t)
    valid = _normalize_valid_mask(padding_mask, rows, kv_len, first.device)
    q_eff = max(q_len, _MIN_ROW_LENGTH)
    kv_eff = max(kv_len, _MIN_ROW_LENGTH)
    if q_len < q_eff:
        tail_q = torch.arange(q_len, q_eff, device=first.device, dtype=first.dtype) + q_offset_t
        tail_q = torch.clamp(tail_q, max=kv_eff - 1)
        first = torch.cat([first, tail_q.expand(rows, -1)], dim=-1)
    if kv_len < kv_eff:
        valid = torch.nn.functional.pad(valid, (0, kv_eff - kv_len), value=1)
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone(), q_offset_t)
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    if shared:
        block_masks = block_masks * batch
    cache[key] = (padding_mask, q_offset_key, block_masks)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor, q_offset_t: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at ``distance = (q_idx + q_offset) - kv_idx``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = (q_idx + q_offset_t[0]) - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on full-sequence prefill and rectangular KV-cache continuation
    (``q_length > 1 and kv_length >= q_length``); the eager mask on single-token decode (``q_length == 1``)."""
    mask = flash_attention_mask if (q_length > 1 and kv_length >= q_length) else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Square (``Q == KV``) and rectangular (``1 < Q <= KV``) Inkling 2 FlexAttention with compact relative logits,
    softmax sinks, sliding window, and DynamicCache / StaticCache continuation."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, q_len, _ = query.shape
    kv_len = key.shape[2]
    if q_len <= 1 or kv_len < q_len:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], q_len, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(q_len, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    q_offset_t = kwargs.get("q_offset")
    if q_offset_t is None and module is not None and hasattr(module, "relative_position_bias"):
        q_offset_t = getattr(module.relative_position_bias, "_compact_q_offset", None)
    if q_offset_t is None:
        default_cache = getattr(position_ids, _DEFAULT_Q_OFFSETS_ATTR, None)
        if default_cache is None:
            default_cache = {}
            setattr(position_ids, _DEFAULT_Q_OFFSETS_ATTR, default_cache)
        d_key = (kv_len - q_len, query.device)
        q_offset_t = default_cache.get(d_key)
        if q_offset_t is None:
            q_offset_t = torch.tensor([kv_len - q_len], dtype=torch.int32, device=query.device)
            default_cache[d_key] = q_offset_t
    elif not torch.is_tensor(q_offset_t):
        q_offset_t = torch.tensor([int(q_offset_t)], dtype=torch.int32, device=query.device)
    else:
        q_offset_t = q_offset_t.reshape(1).to(dtype=torch.int32, device=query.device)

    block_masks = _row_block_masks(
        position_ids, attention_mask, sliding_window, batch, q_len, kv_len=kv_len, q_offset_t=q_offset_t
    )
    q_pad = max(_MIN_ROW_LENGTH - q_len, 0)
    kv_pad = max(_MIN_ROW_LENGTH - kv_len, 0)
    if q_pad:
        query = torch.nn.functional.pad(query, (0, 0, 0, q_pad))
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, q_pad)).transpose(1, 2)
    else:
        query = query.contiguous()
    if kv_pad:
        key, value = (torch.nn.functional.pad(t, (0, 0, 0, kv_pad)) for t in (key, value))
    else:
        key, value = key.contiguous(), value.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    batched = batch > 1 and _rows_share_mask(position_ids, attention_mask)
    flex_kwargs = {
        "scale": scaling,
        "enable_gqa": key.shape[1] != query.shape[1],
        "return_aux": AuxRequest(lse=True),
        "kernel_options": _select_kernel_options(query),
    }
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        if batched:
            q_d = query.view(query.shape)
            k_d = key.view(key.shape)
            v_d = value.view(value.shape)
            pb_d = position_bias.view(position_bias.shape)
            for tensor in (q_d, k_d, v_d, pb_d):
                torch._dynamo.maybe_mark_dynamic(tensor, 0)
            if not q_pad:
                torch._dynamo.maybe_mark_dynamic(q_d, 2)
                torch._dynamo.maybe_mark_dynamic(pb_d, 2)
            if not kv_pad:
                torch._dynamo.maybe_mark_dynamic(k_d, 2)
                torch._dynamo.maybe_mark_dynamic(v_d, 2)
            out, aux = _compiled_flex(
                q_d,
                k_d,
                v_d,
                score_mod=_relative_score_mod(pb_d, q_offset_t),
                block_mask=block_masks[0],
                **flex_kwargs,
            )
            out, lse = out[:, :, :q_len], aux.lse[:, :, :q_len]
        else:
            outputs, normalizers = [], []
            for row, block_mask in enumerate(block_masks):
                q_r = query[row : row + 1]
                k_r = key[row : row + 1]
                v_r = value[row : row + 1]
                pb_r = position_bias[row : row + 1]
                if not q_pad:
                    torch._dynamo.maybe_mark_dynamic(q_r, 2)
                    torch._dynamo.maybe_mark_dynamic(pb_r, 2)
                if not kv_pad:
                    torch._dynamo.maybe_mark_dynamic(k_r, 2)
                    torch._dynamo.maybe_mark_dynamic(v_r, 2)
                out_r, aux_r = _compiled_flex(
                    q_r,
                    k_r,
                    v_r,
                    score_mod=_relative_score_mod(pb_r, q_offset_t),
                    block_mask=block_mask,
                    **flex_kwargs,
                )
                outputs.append(out_r)
                normalizers.append(aux_r.lse)
            out = torch.cat(outputs)[:, :, :q_len]
            lse = torch.cat(normalizers)[:, :, :q_len]
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graph and, per attention signature of the model, the single-row and batched training and
    forward-only graphs, so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        packed_pos = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        canonical_pos = torch.arange(seq, device=device).unsqueeze(0)
        for batch, pos in ((1, packed_pos), (2, canonical_pos)):
            for records_grad in (True, False):

                def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                out, _ = inkling2_relative_flex_attention(
                    None,
                    zeros(batch, call.heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    None,
                    call.scaling,
                    # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                    position_bias=zeros(batch, seq, call.heads, call.extent).transpose(1, 2),
                    sinks=zeros(batch, call.heads, seq, 1),
                    position_ids=pos,
                )
                if records_grad:
                    out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (single-row and "
        "batched, training and forward-only)"
    )
