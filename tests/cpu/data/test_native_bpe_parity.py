#!/usr/bin/env python
"""Bit-exact parity tests for native C99 ByteLevel BPE encoding, fast parquet loading, and in-memory BFD packing."""

from __future__ import annotations

import os
import tempfile

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import bpe_encoder
from halo.data.pipeline.coordinated_map import (
    coordinated_map,
    coordinated_pack,
    resolve_map_num_proc,
    scratch_dataset_maps,
)
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import _can_fast_tokenize_text, _drop_rejected_rows, tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from scripts.benchmarks.reference.preparation import PACKED_COLUMNS, TOKEN_COLUMNS, digest_rows
from tests.common.tokenizers import try_cached_tokenizer

_EDGE_CASES: list[str | None] = [
    "",
    None,
    "   ",
    "\t\n\r\n  \n  ",
    "Hello world! It's IT'S we're WE'RE I've I'VE I'm I'M you'll YOU'LL he'd HE'D 'smart 'a",
    "Numbers: 0 12 345 6789 1234567890 and  5 and   hello   world   ",
    "Punctuation!!!\r\n   ???\n\n... --- *** <<< >>> <tag> a<b",
    "Ünïcodé — em—dashes… “smart quotes”, 日本語テスト, Ελληνικά, Кириллица, العربية, ٠١٢٣",
    "Combining NFD e\u0301 and Indic \u09c7\u09be and long-s 'ſ and Hangul \u1100\u1161",
    "Non-BMP emoji 🚀🔥👩‍💻 and math 𝕏 + 𝟙 = 𝟚",
    "Special tokens <|im_end|> and glued!<|endoftext|> and <|im_start|>user\nhi<|im_end|>",
    "-" * 400 + " " + "a" * 350 + " " + "x" * 600,  # exercises >256-byte O(L log L) min-heap path
    "Repeated words " + "the quick brown fox jumps over the lazy dog. " * 25,
    "   leading and trailing spaces   ",
    None,
    "",
]


def _build_wordlevel_fast_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<|eos|>": 1, "hello": 2, "world": 3, "foo": 4, "bar": 5}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<|eos|>")
    tok.name_or_path = "local/test-wordlevel"
    return tok


def _build_bytelevel_bpe_with_qwen_regex() -> PreTrainedTokenizerFast:
    pattern = next(iter(bpe_encoder._SUPPORTED_REGEX_MAX_DIGITS))
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=pre_tokenizers.Split.Regex(pattern) if hasattr(pre_tokenizers.Split, "Regex") else pattern,
                behavior="isolated",
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    corpus = [t for t in _EDGE_CASES if isinstance(t, str) and t] * 4
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>", "<|im_end|>"],
    )
    backend.train_from_iterator(corpus, trainer=trainer)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_end|>", "<|endoftext|>"],
    )
    tok.name_or_path = "local/test-bpe-qwen-regex"
    return tok


def _legacy_tokenize_text(
    dataset: Dataset, tokenizer: PreTrainedTokenizerFast, config: PreprocessingConfig
) -> Dataset:
    proc = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        text_field=config.text_field,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
    )
    tokenized = coordinated_map(
        dataset,
        proc,
        desc="legacy tokenizing train",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=list(dataset.column_names),
    )
    return _drop_rejected_rows(
        tokenized,
        config,
        "train",
        stage="tokenization",
        cause="a wrong field name",
        context=f"tokenization of 'train' (rows over max_length={config.max_length})",
    )


@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("split_special", [False, True])
def test_native_bpe_matches_legacy_bit_for_bit_on_qwen3(
    tmp_path, monkeypatch, pack_sequences: bool, append_eos: bool, split_special: bool
) -> None:
    qwen = try_cached_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
    if qwen is None:
        pytest.skip("Qwen/Qwen3-4B-Instruct-2507 tokenizer not cached locally")

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    qwen.split_special_tokens = split_special
    try:
        assert bpe_encoder.get_native_bpe_model(qwen._tokenizer, split_special=split_special) is not None
        ds = Dataset.from_dict({"text": _EDGE_CASES * 3, "id": list(range(len(_EDGE_CASES) * 3))})
        cfg = PreprocessingConfig(
            model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
            mode="text",
            text_field="text",
            max_length=48,
            append_eos=append_eos,
            pack_sequences=pack_sequences,
            num_proc=4,
            tokenizer_backend="hf",
        )
        legacy = _legacy_tokenize_text(ds, qwen, cfg)
        fast = tokenize_dataset(ds, qwen, cfg, split_name="train")
        assert fast.column_names == ["input_ids", "attention_mask"]
        assert fast["input_ids"] == legacy["input_ids"]
        assert fast["attention_mask"] == legacy["attention_mask"]
        assert digest_rows(fast, TOKEN_COLUMNS) == digest_rows(legacy, TOKEN_COLUMNS)
    finally:
        qwen.split_special_tokens = False


@pytest.mark.parametrize("with_indices", [False, True])
def test_native_bpe_string_view_and_indices_and_state_restore(tmp_path, monkeypatch, with_indices: bool) -> None:
    qwen = try_cached_tokenizer("Qwen/Qwen3-4B-Instruct-2507")
    if qwen is None:
        pytest.skip("Qwen/Qwen3-4B-Instruct-2507 tokenizer not cached locally")

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    qwen._tokenizer.enable_truncation(max_length=5)
    qwen._tokenizer.enable_padding(length=8, pad_id=qwen.pad_token_id, pad_token=qwen.pad_token)
    saved_trunc = dict(qwen._tokenizer.truncation)
    saved_pad = dict(qwen._tokenizer.padding)
    try:
        table = pa.table({"text": pa.array(_EDGE_CASES * 2, type=pa.string_view())})
        ds = Dataset(table)
        if with_indices:
            ds = ds.select(list(reversed(range(len(ds)))))
        cfg = PreprocessingConfig(
            model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
            mode="text",
            max_length=64,
            append_eos=True,
            pack_sequences=True,
            num_proc=2,
        )
        fast = tokenize_dataset(ds, qwen, cfg, split_name="train")
        assert qwen._tokenizer.truncation == saved_trunc
        assert qwen._tokenizer.padding == saved_pad
        assert os.environ["TOKENIZERS_PARALLELISM"] == "false"

        # Restore clean backend state before legacy comparison.
        qwen._tokenizer.no_truncation()
        qwen._tokenizer.no_padding()
        legacy = _legacy_tokenize_text(ds, qwen, cfg)
        assert digest_rows(fast, TOKEN_COLUMNS) == digest_rows(legacy, TOKEN_COLUMNS)
    finally:
        qwen._tokenizer.no_truncation()
        qwen._tokenizer.no_padding()


def test_wordlevel_rayon_fallback_and_all_rejected_error(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok = _build_wordlevel_fast_tokenizer()
    assert bpe_encoder.get_native_bpe_model(tok._tokenizer) is None

    ds = Dataset.from_dict({"text": ["hello world", "", None, "foo bar hello"]})
    cfg = PreprocessingConfig(
        model_name_or_path=tok.name_or_path, mode="text", max_length=16, pack_sequences=True, num_proc=2
    )
    fast = tokenize_dataset(ds, tok, cfg, split_name="train")
    legacy = _legacy_tokenize_text(ds, tok, cfg)
    assert fast.to_dict() == legacy.to_dict()

    empty_ds = Dataset.from_dict({"text": ["", None, ""]})
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(empty_ds, tok, cfg, split_name="train")


def test_native_bpe_guards_and_tmpdir_compile_only(tmp_path, monkeypatch) -> None:
    tok = _build_wordlevel_fast_tokenizer()
    ds = Dataset.from_dict({"text": ["hello world"]})
    cfg = PreprocessingConfig(model_name_or_path=tok.name_or_path, mode="text", max_length=32, num_proc=1)

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("SLURM_STEP_NUM_TASKS", raising=False)
    assert _can_fast_tokenize_text(ds, tok, cfg) is True

    monkeypatch.setenv("WORLD_SIZE", "2")
    assert _can_fast_tokenize_text(ds, tok, cfg) is False
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tok)
    object.__setattr__(proxy, "_compat", None)
    assert _can_fast_tokenize_text(ds, proxy, cfg) is False

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert bpe_encoder._compile_and_load(cc="nonexistent-halo-cc") is None
    lib = bpe_encoder._compile_and_load()
    if lib is not None:
        cached = list(tmp_path.glob("halo_bpe_*/libhalo_bpe.so"))
        assert len(cached) == 1 and cached[0].is_file()


def test_direct_local_parquet_and_in_memory_scratch_pack(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    pq_path = tmp_path / "plain.parquet"
    raw_table = pa.table({"id": ["r0", "r1", "r2"], "text": ["hello world", "foo bar", "hello foo bar"]})
    pq.write_table(raw_table, pq_path)

    loaded = load_dataset_from_source(str(pq_path))
    assert list(loaded) == ["train"]
    assert loaded["train"].to_dict() == raw_table.to_pydict()

    tok = _build_wordlevel_fast_tokenizer()
    cfg = PreprocessingConfig(
        model_name_or_path=tok.name_or_path, mode="text", max_length=8, pack_sequences=True, num_proc=2
    )
    tokenized = tokenize_dataset(loaded["train"], tok, cfg, split_name="train")

    cached_packed = coordinated_pack(tokenized, seq_length=8, strategy="bfd", num_proc=2)
    assert bool(cached_packed.cache_files)
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        assert not datasets.is_caching_enabled()
        inmem_packed = coordinated_pack(tokenized, seq_length=8, strategy="bfd", num_proc=2)
        assert not inmem_packed.cache_files
    assert digest_rows(inmem_packed, PACKED_COLUMNS) == digest_rows(cached_packed, PACKED_COLUMNS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
