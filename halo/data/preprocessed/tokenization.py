"""Offline tokenization of a corpus: text and VLM rows to input_ids, attention_mask and baked labels."""

import contextlib
import functools
import hashlib
import logging
import os
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset, Features
from datasets.arrow_writer import ArrowWriter
from jinja2 import TemplateError
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from transformers import AutoConfig, PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS, reject_unsupported_media_parts, resolve_json_value
from halo.data.pipeline.bfd_packer import is_native_packer_available
from halo.data.pipeline.bpe_encoder import encode_arrow_column_native, get_native_bpe_model
from halo.data.pipeline.coordinated_map import (
    coordinated_filter,
    coordinated_map,
    ensure_cache_dir,
    resolve_map_num_proc,
)
from halo.data.pipeline.map_cache_key import kwargs_fingerprint, rank_stable_dataset_id, stamp_cache_key
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.pipeline.text_rows import (
    build_chat_row_processor,
    build_text_batch_processor,
    build_text_row_processor,
    can_batch_text_tokenize,
    text_render_kwargs,
)
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import (
    VLM_GRID_COLUMNS,
    VLM_OUTPUT_FEATURES,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_backend import (
    GigatokenTokenizerProxy,
    install_processor_backend,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_setup import (
    record_special_token_id,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
)
from halo.runtime.ranks import get_global_rank, get_global_world_size, launcher_global_world_size

logger = logging.getLogger(__name__)

_FAST_TEXT_CHUNK_ROWS = 8_192
_MAX_ARROW_LIST_TOKENS = 1 << 30

# Per-row data failures, dropped with a warning. Image errors are named rather than ``OSError``, so a full disk aborts.
_VLM_ROW_DATA_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FileNotFoundError,
    UnidentifiedImageError,
    DecompressionBombError,
    TemplateError,
)

# Rows the fully-masked-labels refusal probes at each end of a baked split.
_LABEL_PROBE_ROWS = 64


def _completion_only_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    extra_ignore_token_ids: tuple[int, ...] = (),
    span_policy: dict[str, bool] = PADDED_SPAN_POLICY,
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """By the span rule every runtime collator labels through, so a baked row masks exactly like an untouched one;
    ``span_policy`` is that collator's, ``extra_ignore_token_ids`` (image tokens) are masked on top."""
    ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    batch = {"input_ids": ids, "labels": ids.clone()}
    batch = mask_batch_to_completion_spans(
        batch,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=assistant_template,
        tokenizer=tokenizer,
        span_policy=span_policy,
        extra_ignore_token_ids=extra_ignore_token_ids,
        span_bounds=span_bounds,
    )
    return batch["labels"][0].tolist()


def resolve_label_eos_token_ids(config: PreprocessingConfig, tokenizer: PreTrainedTokenizer) -> frozenset[int]:
    """The bake's turn terminators, which close a row's last assistant turn and end a completion span: what
    :func:`~halo.data.turn_markers.resolve_eos_token_ids` reads off the checkpoint's model and generation configs, as
    a run reads them off its model once it has recorded an ``eos_token`` override on both. An unreadable model config
    raises: GLM-4's turn terminators are listed only there."""
    hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    generation_config = find_generation_config(config.model_name_or_path)
    if config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)
    return resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _drop_rejected_rows(
    tokenized: Dataset,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> Dataset:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    original_len = len(tokenized)
    tokenized = coordinated_filter(
        tokenized,
        is_valid_example,
        desc=f"filtering {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    filtered_len = len(tokenized)

    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during {stage} "
            f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
            f"Inspect one raw example against the config."
        )

    report_rejected_rows(original_len, filtered_len, context)
    return tokenized


def _reject_fully_masked_labels(tokenized: Dataset, split_name: str) -> None:
    """A mistyped assistant template masks everything without tripping the ``input_ids`` filters. Head and tail are
    probed, since an ordered dataset may open with legitimately masked rows."""
    total = len(tokenized)
    if total == 0 or "labels" not in tokenized.column_names:
        return
    indices = list(range(min(total, _LABEL_PROBE_ROWS)))
    if total > _LABEL_PROBE_ROWS:
        indices += list(range(max(total - _LABEL_PROBE_ROWS, _LABEL_PROBE_ROWS), total))
    probe = tokenized.select(indices)
    if all(all(v == LABEL_IGNORE_INDEX for v in row) for row in probe["labels"]):
        raise ValueError(
            f"Every probed label in '{split_name}' ({len(probe)} rows from head and tail) is "
            f"the ignore index ({LABEL_IGNORE_INDEX}): the assistant_message_template never "
            f"matched a rendered assistant turn, so this dataset would train ZERO tokens. "
            f"Check the template against the tokenizer's chat template before re-preprocessing."
        )


def _row_processor(
    config: PreprocessingConfig, tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int] | None
) -> Callable:
    """A packed raw-text artifact leaves the overflow to the strategy."""
    if config.mode == "text":
        return build_text_row_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
    return build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        add_generation_prompt=False,
        eos_token_ids=eos_token_ids,
        **text_render_kwargs(config),
    )


def _bake_labels(
    tokenized: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    eos_token_ids: frozenset[int] | None,
) -> Dataset:
    """Baked for good (the artifact's collators only pad): completion-only under the span policy of the collator that
    would have masked them, else none. Stored at ``input_ids``' integer width, which inference would widen."""
    if not config.train_on_completions_only:
        return tokenized
    marker = config.assistant_message_template
    response_token_ids = tokenize_response_template(marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker, eos_token_ids)
    span_policy = PACKED_SPAN_POLICY if config.pack_sequences else PADDED_SPAN_POLICY
    return coordinated_map(
        tokenized,
        lambda x: {
            "labels": _completion_only_labels(
                x["input_ids"],
                tokenizer,
                marker,
                response_token_ids,
                eos_token_ids=eos_token_ids,
                span_bounds=span_bounds,
                span_policy=span_policy,
            )
        },
        desc=f"masking completions in {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        features=Features({**tokenized.features, "labels": tokenized.features["input_ids"]}),
        # Two artifacts of one corpus can differ by the span policy alone.
        cache_key_extras={
            "completion_only": True,
            "assistant_template": marker,
            "eos_token_ids": sorted(eos_token_ids),
            "span_policy": span_policy,
        },
    )


def _can_fast_tokenize_text(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> bool:
    """True when plain raw-text tokenization can run in a single in-process pass over PyArrow UTF-8 chunks."""
    if (
        config.mode != "text"
        or config.tokenizer_backend != "hf"
        or config.train_on_completions_only
        or len(dataset) == 0
        or config.text_field not in dataset.column_names
        or get_global_world_size() > 1
        or launcher_global_world_size() > 1
        or type(tokenizer) is GigatokenTokenizerProxy
        or not can_batch_text_tokenize(tokenizer)
        or not isinstance(tokenizer, PreTrainedTokenizerFast)
        or type(tokenizer)._encode_plus is not PreTrainedTokenizerFast._encode_plus
        or type(tokenizer).__call__ is not PreTrainedTokenizerFast.__call__
    ):
        return False
    backend = getattr(tokenizer, "_tokenizer", None)
    return backend is not None and hasattr(backend, "encode_batch_fast")


def _fast_tokenize_fingerprint(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    config: PreprocessingConfig,
    split_name: str,
    id_type: pa.DataType,
) -> str:
    extras = kwargs_fingerprint(
        {
            "tokenizer": tokenizer,
            "text_field": config.text_field,
            "max_length": config.max_length,
            "append_eos": config.append_eos,
            "pack_sequences": config.pack_sequences,
            "id_type": str(id_type),
        }
    )
    key = f"fast_text|{split_name}|{rank_stable_dataset_id(dataset)}|{len(dataset)}|{extras}"
    return hashlib.md5(key.encode()).hexdigest()[:16]


def _append_arrow_token_chunks(
    id_chunks: list[pa.Array],
    mask_chunks: list[pa.Array],
    ids_batch: list[list[int]],
    id_type: pa.DataType,
    ones_buf: np.ndarray | None = None,
) -> np.ndarray | None:
    total_tokens = sum(map(len, ids_batch))
    if total_tokens > _MAX_ARROW_LIST_TOKENS and len(ids_batch) > 1:
        mid = len(ids_batch) // 2
        ones_buf = _append_arrow_token_chunks(id_chunks, mask_chunks, ids_batch[:mid], id_type, ones_buf)
        return _append_arrow_token_chunks(id_chunks, mask_chunks, ids_batch[mid:], id_type, ones_buf)
    if ones_buf is None or total_tokens > len(ones_buf):
        ones_buf = np.ones(max(total_tokens, total_tokens + total_tokens // 4), dtype=np.int8)
    ids_arr = pa.array(ids_batch, type=pa.list_(id_type))
    mask_values = pa.array(ones_buf[:total_tokens])
    mask_chunks.append(pa.ListArray.from_arrays(ids_arr.offsets, mask_values))
    id_chunks.append(ids_arr)
    return ones_buf


def _extract_valid_text_chunk(
    text_col: pa.ChunkedArray,
    indices_col: pa.ChunkedArray | None,
    start: int,
    length: int,
) -> list[str]:
    if indices_col is None:
        chunk = text_col.slice(start, length)
        if hasattr(pa.types, "is_string_view") and pa.types.is_string_view(chunk.type):
            chunk = chunk.cast(pa.large_string())
    else:
        chunk = text_col.take(indices_col.slice(start, length))
    if chunk.null_count == length:
        return []
    non_empty = pc.greater(pc.binary_length(chunk), 0)
    if chunk.null_count == 0 and pc.all(non_empty).as_py():
        return chunk.to_pylist()
    return pc.filter(chunk, non_empty).to_pylist()


def _extract_ids_batch(
    encodings: list[Any],
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
) -> list[list[int]]:
    if not truncate and add_eos:
        ids_batch = [enc.ids for enc in encodings]
        for ids in ids_batch:
            ids.append(eos_id)
        return ids_batch
    if not truncate:
        return [ids for enc in encodings if (ids := enc.ids)]
    ids_batch: list[list[int]] = []
    for enc in encodings:
        ids = enc.ids
        if len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids.append(eos_id)
            ids_batch.append(ids)
        elif ids:
            ids_batch.append(ids)
    return ids_batch


def _emit_encoded_chunk(
    encodings: list[Any],
    id_chunks: list[pa.Array],
    mask_chunks: list[pa.Array],
    ones_buf: np.ndarray | None,
    id_type: pa.DataType,
    *,
    eos_id: int | None,
    add_eos: bool,
    truncate: bool,
    cap: int,
) -> np.ndarray | None:
    ids_batch = _extract_ids_batch(encodings, eos_id=eos_id, add_eos=add_eos, truncate=truncate, cap=cap)
    if not ids_batch:
        return ones_buf
    return _append_arrow_token_chunks(id_chunks, mask_chunks, ids_batch, id_type, ones_buf)


def _fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerFast,
    config: PreprocessingConfig,
    split_name: str,
) -> Dataset:
    """Bit-exact single-pass text tokenization using native C99 ByteLevel BPE when eligible, else pipelined Rust
    Rayon ``encode_batch_fast`` over Arrow chunks."""
    original_len = len(dataset)
    num_proc = resolve_map_num_proc(config.num_proc)
    backend = tokenizer._tokenizer
    eos_id = tokenizer.eos_token_id
    add_eos = bool(config.append_eos and eos_id is not None)
    truncate = not config.pack_sequences
    cap = config.max_length - 1 if add_eos else config.max_length
    id_type = pa.int32() if len(tokenizer) < (1 << 31) and (eos_id or 0) < (1 << 31) else pa.int64()

    prev_parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
    prev_rayon = os.environ.get("RAYON_NUM_THREADS")
    saved_padding = backend.padding
    saved_truncation = backend.truncation
    saved_encode_special = backend.encode_special_tokens
    split_special = bool(getattr(tokenizer, "split_special_tokens", False))

    op_label = f"[map operation (tokenizing {split_name})] Main (rank {get_global_rank()})"
    logger.info(f"{op_label}...")
    fingerprint = _fast_tokenize_fingerprint(dataset, tokenizer, config, split_name, id_type)
    schema = pa.schema([("input_ids", pa.list_(id_type)), ("attention_mask", pa.list_(pa.int8()))])

    # Only stream to an Arrow cache file when downstream packing must fork worker processes; in-process native BFD
    # packing consumes the in-memory Arrow table directly with zero intermediate disk I/O.
    use_disk_cache = bool(config.pack_sequences and not is_native_packer_available())
    cache_path: str | None = None
    writer: ArrowWriter | None = None
    if use_disk_cache:
        cache_path = os.path.join(ensure_cache_dir(), f"fast-tokenize-{fingerprint}-{uuid.uuid4().hex[:8]}.arrow")
        writer = ArrowWriter(
            schema=schema,
            path=cache_path,
            fingerprint=fingerprint,
            writer_batch_size=_FAST_TEXT_CHUNK_ROWS,
        )

    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    ones_buf: np.ndarray | None = None
    total_rows = 0

    text_col = dataset.data.column(config.text_field)
    text_type = text_col.type
    if pa.types.is_dictionary(text_type):
        text_col = text_col.cast(text_type.value_type)
        text_type = text_col.type
    is_utf8 = (
        pa.types.is_string(text_type)
        or pa.types.is_large_string(text_type)
        or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(text_type))
    )
    indices_col = dataset._indices.column(0) if getattr(dataset, "_indices", None) is not None else None

    def _iter_valid_text_chunks() -> Iterator[list[str]]:
        if not is_utf8:
            return
        local_col = text_col
        if indices_col is not None and hasattr(pa.types, "is_string_view") and pa.types.is_string_view(text_type):
            local_col = text_col.cast(pa.large_string())
        for start in range(0, original_len, _FAST_TEXT_CHUNK_ROWS):
            valid = _extract_valid_text_chunk(
                local_col, indices_col, start, min(_FAST_TEXT_CHUNK_ROWS, original_len - start)
            )
            if valid:
                yield valid

    def _emit(encodings: list[Any]) -> None:
        nonlocal ones_buf, total_rows
        if writer is not None:
            batch_ids: list[pa.Array] = []
            batch_masks: list[pa.Array] = []
            ones_buf = _emit_encoded_chunk(
                encodings,
                batch_ids,
                batch_masks,
                ones_buf,
                id_type,
                eos_id=eos_id,
                add_eos=add_eos,
                truncate=truncate,
                cap=cap,
            )
            for ids_arr, mask_arr in zip(batch_ids, batch_masks, strict=True):
                writer.write_table(pa.Table.from_arrays([ids_arr, mask_arr], names=["input_ids", "attention_mask"]))
                total_rows += len(ids_arr)
        else:
            before = len(id_chunks)
            ones_buf = _emit_encoded_chunk(
                encodings,
                id_chunks,
                mask_chunks,
                ones_buf,
                id_type,
                eos_id=eos_id,
                add_eos=add_eos,
                truncate=truncate,
                cap=cap,
            )
            for arr in id_chunks[before:]:
                total_rows += len(arr)

    succeeded = False
    try:
        os.environ["TOKENIZERS_PARALLELISM"] = "true" if num_proc > 1 else "false"
        if num_proc > 1 and prev_rayon is None:
            os.environ["RAYON_NUM_THREADS"] = str(num_proc)
        if saved_padding is not None:
            backend.no_padding()
        if saved_truncation is not None:
            backend.no_truncation()
        if saved_encode_special != split_special:
            backend.encode_special_tokens = split_special

        native_done = False
        if is_utf8 and id_type == pa.int32():
            native_model = get_native_bpe_model(backend, split_special=split_special)
            if native_model is not None:
                native_out = encode_arrow_column_native(
                    native_model,
                    backend,
                    text_col,
                    indices_col,
                    eos_id=eos_id,
                    add_eos=add_eos,
                    truncate=truncate,
                    cap=cap,
                    num_threads=num_proc,
                )
                if native_out is not None:
                    n_ids, n_masks, n_rows = native_out
                    if writer is not None:
                        for ids_arr, mask_arr in zip(n_ids, n_masks, strict=True):
                            writer.write_table(
                                pa.Table.from_arrays([ids_arr, mask_arr], names=["input_ids", "attention_mask"])
                            )
                    else:
                        id_chunks = n_ids
                        mask_chunks = n_masks
                    total_rows = n_rows
                    native_done = True

        if not native_done:
            chunk_iter = _iter_valid_text_chunks()
            first_texts = next(chunk_iter, None)
            if first_texts is not None:
                if num_proc <= 1 or original_len <= _FAST_TEXT_CHUNK_ROWS:
                    _emit(backend.encode_batch_fast(first_texts, add_special_tokens=False))
                    for valid_texts in chunk_iter:
                        _emit(backend.encode_batch_fast(valid_texts, add_special_tokens=False))
                else:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future = pool.submit(backend.encode_batch_fast, first_texts, add_special_tokens=False)
                        for next_texts in chunk_iter:
                            encodings = future.result()
                            future = pool.submit(backend.encode_batch_fast, next_texts, add_special_tokens=False)
                            _emit(encodings)
                        _emit(future.result())
        succeeded = True
    finally:
        if prev_parallelism is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = prev_parallelism
        if prev_rayon is None:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = prev_rayon
        if saved_padding is not None:
            backend.enable_padding(**saved_padding)
        if saved_truncation is not None:
            backend.enable_truncation(**saved_truncation)
        if backend.encode_special_tokens != saved_encode_special:
            backend.encode_special_tokens = saved_encode_special
        if not succeeded and writer is not None:
            with contextlib.suppress(Exception):
                writer.close()
            if cache_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(cache_path)
    logger.info(f"{op_label} completed")

    if total_rows == 0:
        if writer is not None:
            with contextlib.suppress(Exception):
                writer.close()
            if cache_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(cache_path)
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / "
            f"text_field) or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )

    if writer is not None:
        assert cache_path is not None
        try:
            writer.finalize()
            tokenized = Dataset.from_file(cache_path)
        except BaseException:
            with contextlib.suppress(Exception):
                writer.close()
            with contextlib.suppress(OSError):
                os.unlink(cache_path)
            raise
    else:
        table = pa.Table.from_arrays(
            [pa.chunked_array(id_chunks), pa.chunked_array(mask_chunks)],
            names=["input_ids", "attention_mask"],
        )
        tokenized = Dataset(table, fingerprint=fingerprint)
    stamp_cache_key(tokenized, f"fast_tokenize_{fingerprint}")
    report_rejected_rows(
        original_len, len(tokenized), f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
    )
    return tokenized


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids and attention_mask, plus labels under ``train_on_completions_only``; resolves unset terminators.
    Refuses ``reasoning_effort_field`` under a template that renders no level, as run setup does, since a run training
    the baked rows renders none of them."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.mode != "text" and eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)

    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")
    if _can_fast_tokenize_text(dataset, tokenizer, config):
        return _fast_tokenize_text_dataset(dataset, tokenizer, config, split_name)
    if config.mode == "text" and can_batch_text_tokenize(tokenizer):
        processor = build_text_batch_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
        map_kwargs = {"batched": True, "batch_size": 1000}
    else:
        processor = _row_processor(config, tokenizer, eos_token_ids)
        map_kwargs = {}
    tokenized = coordinated_map(
        dataset,
        processor,
        desc=f"tokenizing {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
        remove_columns=list(dataset.column_names),
        **map_kwargs,
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="tokenization",
        cause=(
            "a wrong field name (check conversation_field / text_field) or an "
            "assistant_message_template that does not match the rendered assistant turn"
        ),
        context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized


def _vision_columns(result: Any) -> dict[str, Any]:
    """Stored form: float16 ``pixel_values`` bytes with their shape, the patch grid as a list."""
    columns = {}
    if "pixel_values" in result:
        pixel_values = result["pixel_values"]
        if hasattr(pixel_values, "numpy"):
            pixel_values = pixel_values.numpy()
        columns["pixel_values"] = pixel_values.astype("float16").tobytes()
        columns["pixel_values_shape"] = list(pixel_values.shape)
    for column in VLM_GRID_COLUMNS:
        if column in result:
            grid = result[column]
            if hasattr(grid, "numpy"):
                grid = grid.numpy()
            columns[column] = grid.tolist() if hasattr(grid, "tolist") else grid
    return columns


def _vlm_labels(
    input_ids: list[int],
    attention_mask: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> list[int]:
    if config.train_on_completions_only:
        return _completion_only_labels(
            input_ids,
            tokenizer,
            config.assistant_message_template,
            response_token_ids,
            extra_ignore_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
    # The runtime builder, given the row's all-ones mask so its pad-value fallback cannot erase a real EOS at pad==eos.
    return build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tokenizer,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()


def tokenize_vlm_row(
    example: dict[str, Any],
    *,
    config: PreprocessingConfig,
    processor: Any,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> dict[str, Any]:
    """Through the runtime VLM path's own builder and renderer, so it tokenizes as an untouched run renders it, its
    last assistant turn closed against ``eos_token_ids`` alike. An empty, over-length or bad-data row becomes the
    all-None row, Arrow-safe because the map pins ``VLM_OUTPUT_FEATURES``. A media part no collator feeds raises
    instead: dropping it would leave an artifact looking whole with those rows gone."""
    reject_unsupported_media_parts(example.get(config.conversation_field), "A row of this VLM bake")
    try:
        raw_conversation = resolve_json_value(example.get(config.conversation_field))
        if not raw_conversation:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        history, images = build_vlm_history(
            raw_conversation,
            example.get(config.images_field) if config.images_field else None,
            system_prompt=config.system_prompt,
            model_supports_system_role=config.model_supports_system_role,
        )
        # No truncation: cutting expanded image placeholders desyncs text from vision.
        text = render_vlm_training_text(processor, tokenizer, history, eos_token_ids)
        result = run_vlm_processor(processor, [text], [images], padding=False, truncation=False)
        # Text-only rows may drop such extras, being derivable from input_ids alone.
        unsupported = set(result) - set(VLM_OUTPUT_FEATURES)
        if unsupported and images:
            raise NotImplementedError(
                f"Processor emitted vision keys {sorted(unsupported)} the preprocessed VLM schema "
                "cannot store — train this model family through the runtime VLM path instead."
            )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        input_ids = input_ids[0] if input_ids.dim() == 2 else input_ids
        attention_mask = attention_mask[0] if attention_mask.dim() == 2 else attention_mask
        if input_ids.shape[0] > config.max_length:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        output = {
            **dict.fromkeys(VLM_OUTPUT_FEATURES),
            **_vision_columns(result),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        }
        output["labels"] = _vlm_labels(
            output["input_ids"],
            output["attention_mask"],
            tokenizer=tokenizer,
            config=config,
            response_token_ids=response_token_ids,
            image_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
        return output
    except _VLM_ROW_DATA_ERRORS as e:
        logger.warning(f"Dropping VLM example ({type(e).__name__}: {e})")
        return dict.fromkeys(VLM_OUTPUT_FEATURES)


def tokenize_vlm_dataset(
    dataset: Dataset,
    processor: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids with expanded placeholders, attention_mask, labels, fp16 ``pixel_values`` and their patch grid;
    resolves unset terminators."""
    unrendered = [knob for knob in (*TEMPLATE_COLUMN_KNOBS, "interleaved_thinking") if getattr(config, knob)]
    if unrendered:
        raise NotImplementedError(
            f"VLM offline preprocessing does not render {unrendered} — the preprocessed tokenization would silently "
            f"diverge from the runtime render. Train these datasets through the runtime VLM path instead."
        )
    logger.info(f"Tokenizing VLM {split_name} split ({len(dataset)} examples)...")

    processor = install_processor_backend(processor, config.tokenizer_backend)
    tokenizer = resolve_tokenizer(processor)
    if eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)
    tokenize_row = functools.partial(
        tokenize_vlm_row,
        config=config,
        processor=processor,
        tokenizer=tokenizer,
        response_token_ids=(
            tokenize_response_template(config.assistant_message_template, tokenizer)
            if config.train_on_completions_only
            else None
        ),
        # Read once from the full vocab; sorted so the key does not depend on set order.
        image_token_ids=tuple(sorted(resolve_image_token_ids(tokenizer, processor))),
        eos_token_ids=eos_token_ids,
        span_bounds=(
            resolve_span_bounds(tokenizer, config.assistant_message_template, eos_token_ids, template_owner=processor)
            if config.train_on_completions_only
            else None
        ),
    )
    tokenized = coordinated_map(
        dataset,
        tokenize_row,
        desc=f"tokenizing VLM {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=[col for col in dataset.column_names if col not in VLM_OUTPUT_FEATURES],
        features=VLM_OUTPUT_FEATURES,
        # The key reads ``config`` by type alone, so every field the row reads rides here; the pixel budget lives on
        # the image processor.
        cache_key_extras={
            "max_length": config.max_length,
            "conversation_field": config.conversation_field,
            "system_prompt": config.system_prompt,
            "model_supports_system_role": config.model_supports_system_role,
            "images_field": config.images_field,
            "train_on_completions_only": config.train_on_completions_only,
            "assistant_template": config.assistant_message_template,
            "eos_token_ids": sorted(eos_token_ids),
            "min_pixels": config.min_pixels,
            "max_pixels": config.max_pixels,
        },
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="VLM tokenization",
        cause=(
            "a wrong field name (check conversation_field), a processor that cannot render the "
            "conversations, or an assistant_message_template that does not match the rendered "
            "assistant turn"
        ),
        context=f"VLM tokenization of '{split_name}'",
    )
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized
