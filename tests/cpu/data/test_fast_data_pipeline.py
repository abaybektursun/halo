#!/usr/bin/env python
"""Unit and bit-exactness tests for batched text tokenization and Arrow rejection filtering."""

from __future__ import annotations

import functools
import logging

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import map_cache_key
from halo.data.pipeline.coordinated_map import coordinated_filter
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import (
    build_text_batch_processor,
    build_text_row_processor,
    can_batch_text_tokenize,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.tokenizers import try_cached_tokenizer


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _make_fast_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "<unk>": 0,
        "<|endoftext|>": 1,
        "<|im_end|>": 2,
        "Hello": 3,
        "world": 4,
        "alpha": 5,
        "beta": 6,
        "gamma": 7,
        "delta": 8,
        "epsilon": 9,
        "token": 10,
        "short": 11,
        "tail": 12,
        "word": 13,
        "hi": 14,
        "bye": 15,
    }
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_end|>", "<|endoftext|>"],
    )
    tok.name_or_path = "local/test-wordlevel-fast"
    return tok


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("truncate", [True, False])
def test_text_batch_processor_matches_row_processor_exactly(append_eos: bool, truncate: bool) -> None:
    tokenizers = [_make_fast_tokenizer()]
    qwen_cached = try_cached_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
    if qwen_cached is not None:
        tokenizers.append(qwen_cached)

    max_length = 12
    texts = [
        "",
        None,
        "Hello world",
        "   whitespace   only?   no, words!  ",
        "Ünïcodé 🚀🔥 and symbols <>!?",
        "alpha beta gamma delta epsilon alpha beta gamma delta epsilon token token",
        " ".join(["token"] * 25),
        "<|im_end|> special boundary text <|endoftext|>",
        "a b c d e f g h i j k l",
        "short tail",
    ]
    for tokenizer in tokenizers:
        row_fn = build_text_row_processor(
            tokenizer, max_length=max_length, text_field="text", append_eos=append_eos, truncate=truncate
        )
        batch_fn = build_text_batch_processor(
            tokenizer, max_length=max_length, text_field="text", append_eos=append_eos, truncate=truncate
        )

        expected = [row_fn({"text": text}) for text in texts]
        table = batch_fn({"text": texts})
        assert table.schema.field("input_ids").type == pa.list_(pa.int32())
        assert table.schema.field("attention_mask").type == pa.list_(pa.int8())
        assert table.to_pylist() == expected

        valid_only = [text for text in texts if isinstance(text, str) and text]
        expected_valid = [row_fn({"text": text}) for text in valid_only]
        assert batch_fn({"text": valid_only}).to_pylist() == expected_valid


def test_text_batch_processor_edge_batches_and_state_reset() -> None:
    tokenizer = _make_fast_tokenizer()
    row_fn = build_text_row_processor(tokenizer, max_length=16, text_field="text", append_eos=True, truncate=True)
    batch_fn = build_text_batch_processor(tokenizer, max_length=16, text_field="text", append_eos=True, truncate=True)

    empty_tbl = batch_fn({"text": []})
    assert empty_tbl.num_rows == 0
    assert empty_tbl.schema.field("input_ids").type == pa.list_(pa.int32())
    assert empty_tbl.schema.field("attention_mask").type == pa.list_(pa.int8())

    all_rejected = batch_fn({"text": ["", None, 42]})
    assert all_rejected.to_pylist() == [row_fn({"text": v}) for v in ("", None, 42)]

    wrong_field = batch_fn({"other_col": ["one", "two"]})
    assert wrong_field.to_pylist() == [row_fn({"other_col": "one"}), row_fn({"other_col": "two"})]

    # Leftover per-call truncation/padding state on backend_tokenizer must not leak into batch encoding.
    long_text = " ".join(["word"] * 20)
    tokenizer(long_text, truncation=True, max_length=3, padding="max_length")
    untruncated_row = build_text_row_processor(tokenizer, max_length=64, truncate=False)({"text": long_text})
    untruncated_batch = build_text_batch_processor(tokenizer, max_length=64, truncate=False)(
        {"text": [long_text]}
    ).to_pylist()[0]
    assert untruncated_batch == untruncated_row

    # split_special_tokens=True must preserve exact HF tokenization IDs.
    tokenizer_split = _make_fast_tokenizer()
    tokenizer_split.split_special_tokens = True
    special_texts = [f"hi {tokenizer_split.eos_token} bye", None, "Hello world"]
    assert build_text_batch_processor(tokenizer_split, max_length=32)({"text": special_texts}).to_pylist() == [
        build_text_row_processor(tokenizer_split, max_length=32)({"text": t}) for t in special_texts
    ]


def test_can_batch_text_tokenize_guards_proxies_and_slow_tokenizers() -> None:
    fast_tok = _make_fast_tokenizer()
    assert can_batch_text_tokenize(fast_tok)

    class _SlowTokenizer:
        is_fast = False
        backend_tokenizer = None

    assert not can_batch_text_tokenize(_SlowTokenizer())

    class GigatokenTokenizerProxy:
        """Minimal stand-in mimicking GigatokenTokenizerProxy's __class__ spoofing and attribute forwarding."""

        def __init__(self, wrapped):
            self._wrapped = wrapped

        @property  # type: ignore[misc]
        def __class__(self):
            return type(self._wrapped)

        def __getattr__(self, name):
            return getattr(self._wrapped, name)

    assert not can_batch_text_tokenize(GigatokenTokenizerProxy(fast_tok))


def test_text_batch_processor_cache_key_and_tokenize_dataset_parity(caplog, monkeypatch) -> None:
    tokenizer = _make_fast_tokenizer()
    ds = Dataset.from_dict(
        {
            "id": ["a", "b", "c", "d", "e"],
            "text": ["Hello world.", "", "alpha beta gamma delta epsilon word.", None, "short tail."],
        }
    )

    map_cache_key._unfingerprintable_warned.clear()
    with caplog.at_level(logging.WARNING, logger=map_cache_key.logger.name):
        base_fn = build_text_batch_processor(
            tokenizer, max_length=16, text_field="text", append_eos=True, truncate=True
        )
        base_name = map_cache_file_name("map", base_fn, ds, "tokenize", {"batched": True, "batch_size": 1000})
    assert "skips a value" not in caplog.text

    for kwargs in (
        {"max_length": 32, "text_field": "text", "append_eos": True, "truncate": True},
        {"max_length": 16, "text_field": "body", "append_eos": True, "truncate": True},
        {"max_length": 16, "text_field": "text", "append_eos": False, "truncate": True},
        {"max_length": 16, "text_field": "text", "append_eos": True, "truncate": False},
    ):
        alt_fn = build_text_batch_processor(tokenizer, **kwargs)
        assert map_cache_file_name("map", alt_fn, ds, "tokenize", {"batched": True, "batch_size": 1000}) != base_name

    cfg = PreprocessingConfig(
        model_name_or_path=tokenizer.name_or_path,
        mode="text",
        max_length=16,
        text_field="text",
        pack_sequences=True,
        append_eos=True,
        num_proc=1,
    )
    fast_out = tokenize_dataset(ds, tokenizer, cfg, split_name="train")
    monkeypatch.setattr("halo.data.preprocessed.tokenization.can_batch_text_tokenize", lambda _tok: False)
    row_out = tokenize_dataset(ds, tokenizer, cfg, split_name="train")
    assert fast_out.column_names == row_out.column_names == ["input_ids", "attention_mask"]
    assert fast_out.to_dict() == row_out.to_dict()


@pytest.mark.parametrize("list_type", [pa.list_(pa.int32()), pa.large_list(pa.int64())])
def test_coordinated_filter_arrow_matches_python_is_valid_example(list_type: pa.DataType) -> None:
    ids = [[1, 2], [1, 2, 0], [0], [7], [8, 9], [], None, [10], [11, 12], [13], [None]]
    masks = [[1, 1], [1, 1, 0], [0], [0, 0, 0], [-1, 0], [1], [1, 1], None, [], [0, None], [1, None]]

    table = pa.table(
        {
            "input_ids": pa.array(ids, type=list_type),
            "attention_mask": pa.array(masks, type=pa.list_(pa.int8())),
        }
    )
    ds = Dataset(table)
    expected = [row for row in ds.with_format(None) if is_valid_example(row, filter_field="input_ids")]
    actual = coordinated_filter(ds, functools.partial(is_valid_example, filter_field="input_ids"), num_proc=2)
    assert list(actual) == expected

    # Dirty null buffer entry + slice offset > 0: mask=[False, True, False], second row has unused values [9, 9].
    offsets_type = pa.int64() if pa.types.is_large_list(list_type) else pa.int32()
    sliced_mask = pa.ListArray.from_arrays(
        pa.array([0, 2, 4, 5], type=offsets_type),
        pa.array([0, None, 9, 9, 1], type=pa.int8()),
        mask=pa.array([False, True, False]),
    ).slice(1, 2)
    sliced_ids = pa.array([[10, 20], [30], [40]], type=list_type).slice(1, 2)
    ds_sliced = Dataset(pa.table({"input_ids": sliced_ids, "attention_mask": sliced_mask}))
    expected_sliced = [row for row in ds_sliced.with_format(None) if is_valid_example(row)]
    actual_sliced = coordinated_filter(ds_sliced, is_valid_example, num_proc=1)
    assert list(actual_sliced) == expected_sliced


def test_coordinated_filter_arrow_preserves_dict_format_and_fallbacks() -> None:
    ds_train = Dataset.from_dict({"input_ids": [[1, 2], [0], None], "attention_mask": [[1, 1], [0], [1]]})
    ds_test = Dataset.from_dict({"input_ids": [[], [5]], "attention_mask": [[1], None]})
    ds_dict = DatasetDict({"train": ds_train, "test": ds_test})

    filtered_dict = coordinated_filter(
        ds_dict, functools.partial(is_valid_example, filter_field="input_ids"), num_proc=2
    )
    assert isinstance(filtered_dict, DatasetDict)
    assert list(filtered_dict["train"]) == [{"input_ids": [1, 2], "attention_mask": [1, 1]}]
    assert list(filtered_dict["test"]) == [{"input_ids": [5], "attention_mask": None}]

    # Format and projected column subsets must be preserved accurately (projected falls back cleanly to Python).
    formatted = ds_train.with_format("numpy")
    kept_np = coordinated_filter(formatted, is_valid_example, num_proc=1)
    assert kept_np.format["type"] == "numpy"
    assert isinstance(kept_np[0]["input_ids"], np.ndarray)

    projected = ds_train.with_format("python", columns=["input_ids"])
    kept_proj = coordinated_filter(projected, is_valid_example, num_proc=1)
    assert kept_proj.format["columns"] == ["input_ids"]
    assert list(kept_proj) == list(projected.filter(is_valid_example))

    # Non-integer list column (string prompts) cleanly takes the Python is_valid_example fallback.
    prompts = Dataset.from_dict({"prompt": ["hello", "", "   ", None, "world"]})
    kept_prompts = coordinated_filter(prompts, functools.partial(is_valid_example, filter_field="prompt"), num_proc=1)
    assert kept_prompts.to_dict() == {"prompt": ["hello", "world"]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
