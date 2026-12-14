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

from halo.kernels.inkling2_sink_transpose import fused_sink_scale_transpose

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_UNIFORM_POS_ATTR = "_inkling2_uniform_positions"
_CANONICAL_POS_ATTR = "_inkling2_canonical_positions"
# Cross-step cache for fixed-length single-document SFT batches (no padding, canonical 0..S-1 positions):
# keyed on ``(window, length, device)`` so ``create_block_mask`` never rebuilds every step.
_CANONICAL_BLOCK_MASK_CACHE: dict[tuple[int | None, int, torch.device], BlockMask] = {}
_CANONICAL_BLOCK_MASK_CACHE_MAX = 64

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels:
# - On Hopper SM90 (>= 200 KiB opt-in SMEM), the native 64x128 / 128x64 WGMMA tiles fit cleanly under 227 KiB once
#   pipelined at ``num_stages=2`` (instead of default 3), restoring 4x larger score tiles and full 64xN WGMMA.
# - On Blackwell DC SM100+ (>= 200 KiB opt-in SMEM), 64x64 tiles at ``num_stages=2`` stay well below 227 KiB even
#   with a captured 4D ``position_bias`` tensor in ``score_mod``.
# - Mid-SMEM GPUs (e.g. A100 163 KiB) keep 32/64/64/32; compact GPUs (< 128 KiB, e.g. SM89 L40S / SM120) use 32x32.
# fp32 inputs keep PyTorch defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS_SM90 = {"BLOCK_M1": 64, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 64, "num_stages": 2}
_KERNEL_OPTIONS_SM100 = {"BLOCK_M1": 64, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 64, "num_stages": 2}
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
# Compact fallback for GPUs with <= 100 KiB opt-in SMEM per block (e.g. Ada SM89 L40S, SM120 workstation).
_KERNEL_OPTIONS_COMPACT = {
    "BLOCK_M": 64,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 32,
}
_COMPACT_SMEM_THRESHOLD = 131584
_LARGE_SMEM_THRESHOLD = 200000


@functools.lru_cache(maxsize=16)
def _cuda_kernel_options(device_index: int) -> dict[str, int]:
    props = torch.cuda.get_device_properties(device_index)
    smem_optin = getattr(props, "shared_memory_per_block_optin", 0)
    if 0 < smem_optin < _COMPACT_SMEM_THRESHOLD:
        return _KERNEL_OPTIONS_COMPACT
    if smem_optin >= _LARGE_SMEM_THRESHOLD:
        major = getattr(props, "major", 0)
        if major == 9:
            return _KERNEL_OPTIONS_SM90
        if major >= 10:
            return _KERNEL_OPTIONS_SM100
    return _KERNEL_OPTIONS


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


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _rows_share_mask(position_ids: torch.Tensor, padding_mask: torch.Tensor | None) -> bool:
    """True when every batch row has the identical layout (no padding mask, and shared or equal ``position_ids``)."""
    if padding_mask is not None:
        return False
    if position_ids.shape[0] == 1 or position_ids.stride(0) == 0:
        return True
    uniform = getattr(position_ids, _UNIFORM_POS_ATTR, None)
    if uniform is None:
        uniform = bool((position_ids == position_ids[:1]).all())
        setattr(position_ids, _UNIFORM_POS_ATTR, uniform)
    return uniform


def _is_canonical_positions(position_ids: torch.Tensor, length: int) -> bool:
    """True when every row of ``position_ids`` is ``[0, 1, ..., length - 1]`` (single unpadded document)."""
    cached = getattr(position_ids, _CANONICAL_POS_ATTR, None)
    if cached is not None:
        return cached
    if position_ids.dim() != 2 or position_ids.shape[1] != length:
        setattr(position_ids, _CANONICAL_POS_ATTR, False)
        return False
    expected = torch.arange(length, device=position_ids.device, dtype=position_ids.dtype)
    canonical = bool((position_ids == expected).all())
    setattr(position_ids, _CANONICAL_POS_ATTR, canonical)
    if canonical:
        setattr(position_ids, _UNIFORM_POS_ATTR, True)
    return canonical


def _canonical_block_mask(window: int | None, length: int, device: torch.device) -> BlockMask:
    """Return a cached cross-step ``BlockMask`` for canonical ``[0..length-1]`` positions."""
    key = (window, length, device)
    cached = _CANONICAL_BLOCK_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        eff_len = max(length, _MIN_ROW_LENGTH)
        index = torch.arange(eff_len, device=device, dtype=torch.int32)
        if window is None:
            first = torch.zeros(eff_len, device=device, dtype=torch.int32)
        else:
            first = torch.clamp(index - (window - 1), min=0)
        if length < _MIN_ROW_LENGTH:
            first[length:] = index[length:]
        valid = torch.ones(eff_len, device=device, dtype=torch.int32)
        mask = _row_block_mask(first, valid)
    if len(_CANONICAL_BLOCK_MASK_CACHE) >= _CANONICAL_BLOCK_MASK_CACHE_MAX:
        _CANONICAL_BLOCK_MASK_CACHE.pop(next(iter(_CANONICAL_BLOCK_MASK_CACHE)))
    _CANONICAL_BLOCK_MASK_CACHE[key] = mask
    return mask


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    if padding_mask is None and _is_canonical_positions(position_ids, length):
        block_masks = [_canonical_block_mask(window, length, position_ids.device)] * batch
        cache[key] = (padding_mask, block_masks)
        return block_masks

    shared = batch > 1 and _rows_share_mask(position_ids, padding_mask)
    rows = 1 if shared else batch
    first = _first_keys(position_ids[:1] if shared else position_ids, window, rows, length)
    if padding_mask is None:
        valid = torch.ones(rows, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(rows, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone())
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    if shared:
        block_masks = block_masks * batch
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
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
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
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
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
        setattr(position_ids, _CANONICAL_POS_ATTR, True)
        setattr(position_ids, _UNIFORM_POS_ATTR, True)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    block_masks = _row_block_masks(position_ids, attention_mask, sliding_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        position_bias = torch.nn.functional.pad(position_bias.contiguous(), (0, 0, 0, padding))
    else:
        # The compiled graph guards on strides; contiguous [B, H, S, *] avoids 48 KiB TLB/L2 jumps on position_bias.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        position_bias = position_bias.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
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
            for tensor in (query, key, value, position_bias):
                torch._dynamo.mark_dynamic(tensor, 0)
                if not padding:
                    torch._dynamo.mark_dynamic(tensor, 2)
            out, aux = _compiled_flex(
                query,
                key,
                value,
                score_mod=_relative_score_mod(position_bias),
                block_mask=block_masks[0],
                **flex_kwargs,
            )
            out, lse = out[:, :, :length], aux.lse[:, :, :length]
        else:
            outputs, normalizers = [], []
            for row, block_mask in enumerate(block_masks):
                out_r, aux_r = _compiled_flex(
                    query[row : row + 1],
                    key[row : row + 1],
                    value[row : row + 1],
                    score_mod=_relative_score_mod(position_bias[row : row + 1]),
                    block_mask=block_mask,
                    **flex_kwargs,
                )
                outputs.append(out_r)
                normalizers.append(aux_r.lse)
            out = torch.cat(outputs)[:, :, :length]
            lse = torch.cat(normalizers)[:, :, :length]
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    return fused_sink_scale_transpose(out, lse, sinks), None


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
                    # Contiguous [batch, heads, seq, rel_extent] matching _relative_position_bias_forward.
                    position_bias=zeros(batch, call.heads, seq, call.extent),
                    sinks=zeros(batch, call.heads, seq, 1),
                    position_ids=pos,
                )
                if records_grad:
                    out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (single-row and "
        "batched, training and forward-only)"
    )
