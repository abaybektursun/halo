"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def can_batch_text_tokenize(tokenizer: Any) -> bool:
    """Whether ``tokenizer`` supports batched HF fast text tokenization cleanly without altering IDs."""
    return (
        type(tokenizer).__name__ != "GigatokenTokenizerProxy"
        and getattr(tokenizer, "is_fast", False) is True
        and isinstance(tokenizer, PreTrainedTokenizerFast)
        and type(tokenizer)._encode_plus is PreTrainedTokenizerFast._encode_plus
        and type(tokenizer).__call__ is PreTrainedTokenizerFast.__call__
        and getattr(tokenizer, "backend_tokenizer", None) is not None
        and callable(getattr(tokenizer.backend_tokenizer, "encode_batch", None))
    )


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def _rejected_arrow_table(row_count: int) -> pa.Table:
    if row_count == 0:
        return pa.table(
            {
                "input_ids": pa.array([], type=pa.list_(pa.int32())),
                "attention_mask": pa.array([], type=pa.list_(pa.int8())),
            }
        )
    rejection = build_rejection_row()
    return pa.table(
        {
            "input_ids": pa.array([rejection["input_ids"]] * row_count, type=pa.list_(pa.int32())),
            "attention_mask": pa.array([rejection["attention_mask"]] * row_count, type=pa.list_(pa.int8())),
        }
    )


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, list[Any]]], pa.Table]:
    """Batched raw-text processor encoding valid rows via Rust ``encode_batch`` and emitting typed Arrow tables."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = max_length - 1 if add_eos else max_length
    split_special = bool(getattr(tokenizer, "split_special_tokens", False))

    def process_batch(batch: dict[str, list[Any]]) -> pa.Table:
        if text_field not in batch:
            row_count = len(next(iter(batch.values()))) if batch else 0
            return _rejected_arrow_table(row_count)
        texts = batch[text_field]
        row_count = len(texts)
        if not row_count:
            return _rejected_arrow_table(0)
        valid_pos = [i for i, text in enumerate(texts) if isinstance(text, str) and text]
        if not valid_pos:
            return _rejected_arrow_table(row_count)

        selected = texts if len(valid_pos) == row_count else [texts[i] for i in valid_pos]
        if split_special:
            encoded_lists = tokenizer(selected, add_special_tokens=False, truncation=False)["input_ids"]
        else:
            backend = tokenizer.backend_tokenizer
            saved_truncation = backend.truncation
            saved_padding = backend.padding
            saved_encode_special = getattr(backend, "encode_special_tokens", False)
            try:
                if saved_truncation is not None:
                    backend.no_truncation()
                if saved_padding is not None:
                    backend.no_padding()
                if saved_encode_special:
                    backend.encode_special_tokens = False
                encoded_lists = [enc.ids for enc in backend.encode_batch(selected, add_special_tokens=False)]
            finally:
                if saved_padding is not None:
                    backend.enable_padding(**saved_padding)
                if saved_truncation is not None:
                    backend.enable_truncation(**saved_truncation)
                if getattr(backend, "encode_special_tokens", False) != saved_encode_special:
                    backend.encode_special_tokens = saved_encode_special

        eos_tail = [eos_id] if add_eos else []
        if len(valid_pos) == row_count:
            out_ids = [(ids[:cap] if truncate and len(ids) > cap else ids) + eos_tail for ids in encoded_lists]
            ids_arr = pa.array(out_ids, type=pa.list_(pa.int32()))
            mask_vals = np.ones(len(ids_arr.values), dtype=np.int8)
            msk_arr = pa.ListArray.from_arrays(ids_arr.offsets, pa.array(mask_vals, type=pa.int8()))
            return pa.table({"input_ids": ids_arr, "attention_mask": msk_arr})

        rejection = build_rejection_row()
        rej_ids, rej_mask = rejection["input_ids"], rejection["attention_mask"]
        out_ids = [rej_ids] * row_count
        invalid = np.ones(row_count, dtype=bool)
        for idx, raw_ids in zip(valid_pos, encoded_lists, strict=True):
            ids = raw_ids[:cap] if truncate and len(raw_ids) > cap else raw_ids
            out_ids[idx] = ids + eos_tail
            invalid[idx] = False
        ids_arr = pa.array(out_ids, type=pa.list_(pa.int32()))
        mask_vals = np.ones(len(ids_arr.values), dtype=np.int8)
        offs = ids_arr.offsets.to_numpy(zero_copy_only=False)
        for idx in np.flatnonzero(invalid):
            start, end = int(offs[idx]), int(offs[idx + 1])
            mask_vals[start:end] = rej_mask[: end - start]
        msk_arr = pa.ListArray.from_arrays(ids_arr.offsets, pa.array(mask_vals, type=pa.int8()))
        return pa.table({"input_ids": ids_arr, "attention_mask": msk_arr})

    return process_batch
