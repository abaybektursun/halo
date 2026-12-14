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
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd as trl_pack_bfd

from halo.data.pipeline import bfd_packer, bpe_encoder
from halo.data.pipeline.coordinated_map import (
    coordinated_map,
    coordinated_pack,
    resolve_map_num_proc,
    scratch_dataset_maps,
)
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor, can_batch_text_tokenize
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


def _bytelevel_base_vocab() -> dict[str, int]:
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    return {ch: idx for idx, ch in enumerate(alphabet)}


def _build_custom_bytelevel_bpe(
    extra_vocab: dict[str, int],
    merges: list[tuple[str, str]],
    *,
    with_nfc: bool = False,
    added_tokens: list[AddedToken] | None = None,
) -> PreTrainedTokenizerFast:
    vocab = _bytelevel_base_vocab()
    vocab.update(extra_vocab)
    pattern = next(iter(bpe_encoder._SUPPORTED_REGEX_MAX_DIGITS))
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    if with_nfc:
        backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    if added_tokens:
        backend.add_tokens(added_tokens)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=None)
    tok.name_or_path = "local/test-custom-bpe"
    return tok


def test_non_monotonic_bpe_merge_table_matches_hf_bit_for_bit(tmp_path, monkeypatch) -> None:
    """Adversarial non-monotonic merge ranks must match HF's (rank, pos) min-heap exactly, including cached words."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    # Rank 0 ("ab", "a") -> "aba" precedes rank 1 ("a", "b") -> "ab", so "abab" must merge to ["aba", "b"], not ["abab"].
    extra = {"ab": 256, "aba": 257, "abab": 258}
    merges = [("ab", "a"), ("a", "b"), ("ab", "ab")]
    tok = _build_custom_bytelevel_bpe(extra, merges)

    model = bpe_encoder.get_native_bpe_model(tok._tokenizer)
    assert model is not None
    texts = ["abab", "ababab", "abababab", "abab", "ababa abab", "ab" * 160]
    ds = Dataset.from_dict({"text": texts})
    cfg = PreprocessingConfig(
        model_name_or_path=tok.name_or_path,
        mode="text",
        max_length=512,
        append_eos=False,
        pack_sequences=True,
        num_proc=2,
    )
    fast = tokenize_dataset(ds, tok, cfg, split_name="train")
    legacy = _legacy_tokenize_text(ds, tok, cfg)
    assert fast["input_ids"] == legacy["input_ids"]
    # Confirm HF itself took the non-monotonic ["aba", "b"] path on "abab".
    assert fast["input_ids"][0] == [257, tok.convert_tokens_to_ids("b")]


def test_nfc_normalized_added_token_and_nul_added_token_fallback(tmp_path, monkeypatch) -> None:
    """NFD normalized=True added tokens under NFC must match NFC text; NUL added tokens must fall back cleanly."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tok_nfc = _build_custom_bytelevel_bpe(
        {},
        [],
        with_nfc=True,
        added_tokens=[AddedToken("e\u0301", normalized=True, special=False)],
    )
    assert bpe_encoder.get_native_bpe_model(tok_nfc._tokenizer) is not None
    ds = Dataset.from_dict({"text": ["caf\u00e9", "cafe\u0301", "plain ascii"]})
    cfg = PreprocessingConfig(
        model_name_or_path=tok_nfc.name_or_path,
        mode="text",
        max_length=64,
        append_eos=False,
        pack_sequences=True,
        num_proc=2,
    )
    fast = tokenize_dataset(ds, tok_nfc, cfg, split_name="train")
    legacy = _legacy_tokenize_text(ds, tok_nfc, cfg)
    assert fast["input_ids"] == legacy["input_ids"]

    # An added token containing NUL (\x00) must disable native BPE cleanly rather than raising ValueError.
    tok_nul = _build_custom_bytelevel_bpe(
        {},
        [],
        with_nfc=False,
        added_tokens=[AddedToken("a\x00b", normalized=False, special=False)],
    )
    assert bpe_encoder.get_native_bpe_model(tok_nul._tokenizer) is None
    ds_nul = Dataset.from_dict({"text": ["hello a\x00b world", "plain"]})
    fast_nul = tokenize_dataset(ds_nul, tok_nul, cfg, split_name="train")
    legacy_nul = _legacy_tokenize_text(ds_nul, tok_nul, cfg)
    assert fast_nul["input_ids"] == legacy_nul["input_ids"]


def test_text_batch_processor_restores_backend_on_error_and_rejects_overrides() -> None:
    tok = _build_wordlevel_fast_tokenizer()
    assert can_batch_text_tokenize(tok) is True

    class _CustomCallTok(PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    class _CustomEncodePlusTok(PreTrainedTokenizerFast):
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    assert can_batch_text_tokenize(_CustomCallTok(tokenizer_object=tok._tokenizer)) is False
    assert can_batch_text_tokenize(_CustomEncodePlusTok(tokenizer_object=tok._tokenizer)) is False

    # Backend padding/truncation/encode_special_tokens must be restored even when encode_batch raises.
    tok.backend_tokenizer.enable_truncation(max_length=4)
    tok.backend_tokenizer.enable_padding(length=8, pad_id=0, pad_token="<unk>")
    tok.backend_tokenizer.encode_special_tokens = True
    saved_trunc = dict(tok.backend_tokenizer.truncation)
    saved_pad = dict(tok.backend_tokenizer.padding)

    class _BoomBackend:
        def __init__(self, inner):
            self._inner = inner

        @property
        def truncation(self):
            return self._inner.truncation

        @property
        def padding(self):
            return self._inner.padding

        @property
        def encode_special_tokens(self):
            return self._inner.encode_special_tokens

        @encode_special_tokens.setter
        def encode_special_tokens(self, val):
            self._inner.encode_special_tokens = val

        def no_truncation(self):
            self._inner.no_truncation()

        def no_padding(self):
            self._inner.no_padding()

        def enable_truncation(self, **kw):
            self._inner.enable_truncation(**kw)

        def enable_padding(self, **kw):
            self._inner.enable_padding(**kw)

        def encode_batch(self, *_a, **_kw):
            raise RuntimeError("injected encode_batch failure")

    class _TokShell:
        eos_token_id = 1
        split_special_tokens = False
        backend_tokenizer = _BoomBackend(tok.backend_tokenizer)

    try:
        proc = build_text_batch_processor(_TokShell(), max_length=16)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="injected encode_batch failure"):
            proc({"text": ["hello world"]})
        assert tok.backend_tokenizer.truncation == saved_trunc
        assert tok.backend_tokenizer.padding == saved_pad
        assert tok.backend_tokenizer.encode_special_tokens is True
    finally:
        tok.backend_tokenizer.no_truncation()
        tok.backend_tokenizer.no_padding()
        tok.backend_tokenizer.encode_special_tokens = False


def test_bfd_packer_overflow_fallback_and_no_leak_on_wrap_error(monkeypatch) -> None:
    table = pa.table({"input_ids": pa.array([[1, 2, 3], [4, 5]], type=pa.list_(pa.int32()))})
    expected = trl_pack_bfd(table, 4, on_seq_length_overflow="truncate")

    # Simulate combine_chunks() ArrowCapacityError (>2 GiB) -> clean fallback to TRL.
    class _HugeChunkedTable:
        num_columns = 1
        column_names = ["input_ids"]

        class _Col:
            num_chunks = 2

            def combine_chunks(self):
                raise pa.ArrowCapacityError("simulated >2GiB string/list")

        columns = [_Col()]

    cols, names = bfd_packer._validate_and_extract_columns(_HugeChunkedTable())  # type: ignore[arg-type]
    assert cols is None and names == ["input_ids"]

    # Simulate native rc == -3 (E_OVERFLOW_I32) -> frees res and falls back cleanly to TRL.
    lib = bfd_packer._native_lib()
    assert lib is not None
    freed_structs: list[int] = []

    class _OverflowLib:
        def __getattr__(self, name):
            return getattr(lib, name)

        def halo_pack_bfd_arrow(self, *_a):
            return -3

        def halo_pack_bfd_batches_arrow(self, *_a):
            return -3

        def halo_result_free_struct(self, res_ptr):
            freed_structs.append(1)
            lib.halo_result_free_struct(res_ptr)

    monkeypatch.setattr(bfd_packer, "_native_lib", lambda: _OverflowLib())
    assert bfd_packer.pack_bfd(table, 4).to_pydict() == expected.to_pydict()
    assert bfd_packer.pack_bfd_batches(table, 4, strategy="bfd", batch_size=10).to_pydict() == expected.to_pydict()
    assert len(freed_structs) == 2

    # Simulate exception during _build_arrow_outputs -> all unwrapped C buffers must be freed.
    monkeypatch.undo()
    freed_ptrs: list[int] = []
    orig_wrap = bfd_packer._wrap_buffer
    wrap_calls = [0]

    def _failing_wrap(wlib, ptr, nbytes):
        wrap_calls[0] += 1
        if wrap_calls[0] == 3:
            if ptr:
                wlib.halo_free_buffer(ptr)
            raise RuntimeError("injected wrap error")
        return orig_wrap(wlib, ptr, nbytes)

    class _TrackingLib:
        def __getattr__(self, name):
            return getattr(lib, name)

        def halo_free_buffer(self, ptr):
            freed_ptrs.append(int(ptr))
            lib.halo_free_buffer(ptr)

        def halo_result_free_struct(self, res_ptr):
            lib.halo_result_free_struct(res_ptr)

    monkeypatch.setattr(bfd_packer, "_wrap_buffer", _failing_wrap)
    monkeypatch.setattr(bfd_packer, "_native_lib", lambda: _TrackingLib())
    with pytest.raises(RuntimeError, match="injected wrap error"):
        bfd_packer.pack_bfd(table, 4)
    # col_values array + unwrapped column data buffer + wrapped buffers were all freed cleanly.
    assert len(freed_ptrs) >= 2


def test_tekken_regex_ignore_merges_added_trie_and_fused_parquet(tmp_path, monkeypatch) -> None:
    """Bit-exact Tekken regex, ignore_merges, LeftmostLongest added tokens, non-BMP, and fused Snappy Parquet."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tekken_pat = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    byte_map = {}
    extra = 256
    for b in range(256):
        if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
            byte_map[b] = chr(b)
        else:
            byte_map[b] = chr(extra)
            extra += 1
    vocab = {byte_map[b]: b for b in range(256)}
    # Add an ignore_merges-only token ("foo" directly in vocab without merges) plus normal merges.
    vocab["ab"] = 256
    vocab["abc"] = 257
    vocab["foo"] = 258
    vocab["ĠHello"] = 259
    vocab["</s>"] = 260
    vocab["[INST]"] = 261
    vocab["[INST]X"] = 262  # tests LeftmostLongest over [INST]
    merges = [("a", "b"), ("ab", "c")]
    bt = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=True))
    bt.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(tekken_pat), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    bt.post_processor = processors.ByteLevel(add_prefix_space=True, trim_offsets=False, use_regex=True)
    bt.decoder = decoders.ByteLevel()
    bt.add_special_tokens(
        [
            AddedToken("</s>", special=True, normalized=False),
            AddedToken("[INST]", special=True, normalized=False),
            AddedToken("[INST]X", special=True, normalized=False),
        ]
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=bt, eos_token="</s>", pad_token="</s>")
    tok_dir = tmp_path / "tekken_tok"
    tok.save_pretrained(str(tok_dir))

    docs = [
        "HelloWorld HTTPServer fooBar aB ABcD USA foo abc",
        "日A A日B 日a a日 A日aB \u0301A \u0301Ab !\u0301A !!\u0301",
        "https://example.com/foo/bar//baz\n\r\n.\n//\n  test  ",
        "before  [INST] middle [INST]X after </s> tail",
        "Emoji rocket 🚀 math 𝐀𝐁𝐜 12345 2026/12/13!",
        "",
        None,
        "Hello foo  ",
    ] * 25
    pq_path = tmp_path / "tekken_sample.parquet"
    pq.write_table(
        pa.table({"id": [str(i) for i in range(len(docs))], "text": pa.array(docs, type=pa.string())}),
        str(pq_path),
        compression="snappy",
        use_dictionary=True,
        data_page_size=256,
    )

    fast_tok = bpe_encoder.try_load_fast_local_bpe_tokenizer(str(tok_dir))
    assert fast_tok is not None
    assert fast_tok.eos_token_id == 260
    assert fast_tok.vocab_size == len(tok)

    encoded = bpe_encoder.encode_parquet_column_native(
        fast_tok.model,
        str(pq_path),
        "text",
        eos_id=fast_tok.eos_token_id,
        add_eos=True,
        truncate=False,
        cap=63,
        num_threads=4,
        include_attention_mask=True,
    )
    assert encoded is not None
    id_chunks, mask_chunks, kept_rows, input_rows = encoded
    assert input_rows == len(docs)
    got_ids = pa.chunked_array(id_chunks).to_pylist()
    got_masks = pa.chunked_array(mask_chunks).to_pylist()
    ref_ids = [tok(d, add_special_tokens=False)["input_ids"] + [260] for d in docs if isinstance(d, str) and d]
    assert kept_rows == len(ref_ids)
    assert got_ids == ref_ids
    assert got_masks == [[1] * len(row) for row in ref_ids]


def test_gemma_metaspace_bpe_byte_fallback_and_fused_parquet(tmp_path, monkeypatch) -> None:
    """Bit-exact Gemma-4-style Metaspace BPE (Replace ' '->'▁', byte_fallback <0xXX>, cross-MS '>▁</', runs, Parquet)."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    ms = "\u2581"
    vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
    nid = 4
    # Byte-fallback tokens <0x00>..<0xFF>
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = nid
        nid += 1
    # Single-char ASCII (omitting space, \x00, \r like Gemma 4) + metaspace + BMP/non-BMP chars
    for ch in [chr(c) for c in range(1, 127) if c not in (13, 32)] + [ms, "é", "🚀"]:
        vocab[ch] = nid
        nid += 1
    # Run tokens of length 2..4 for ▁, \n, \t (strict decreasing rank order for divmod(k, 4))
    for ch in (ms, "\n", "\t"):
        for k in range(2, 5):
            vocab[ch * k] = nid
            nid += 1
    # Regular multi-char tokens + non-canonical unused token + cross-MS ">▁</"
    extra_toks = [
        "th",
        "the",
        f"{ms}t",
        f"{ms}th",
        f"{ms}the",
        "</",
        f"{ms}</",
        f">{ms}</",
        "ca",
        "caf",
        "café",
        "ab",
        "bc",
        "abc",
        "<unused0>",
    ]
    for tok_s in extra_toks:
        vocab[tok_s] = nid
        nid += 1

    # Strict decreasing run-merge ranks < min(ms, non-ms) rank, plus non-monotonic ("a","bc") before ("b","c")
    merges: list[tuple[str, str]] = [
        (ms * 3, ms),
        (ms * 2, ms),
        (ms, ms),
        ("\n\n\n", "\n"),
        ("\n\n", "\n"),
        ("\n", "\n"),
        ("\t\t\t", "\t"),
        ("\t\t", "\t"),
        ("\t", "\t"),
        (ms, "t"),
        ("t", "h"),
        ("th", "e"),
        (f"{ms}t", "h"),
        (f"{ms}th", "e"),
        ("<", "/"),
        (ms, "</"),
        (">", f"{ms}</"),
        ("c", "a"),
        ("ca", "f"),
        ("caf", "é"),
        ("a", "bc"),  # non-monotonic: uses "bc" before ("b", "c")
        ("b", "c"),
        ("a", "b"),
        ("ab", "c"),
    ]
    bt = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    bt.normalizer = normalizers.Replace(" ", ms)
    bt.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    bt.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    bt.decoder = decoders.Sequence([decoders.Replace(ms, " "), decoders.ByteFallback(), decoders.Fuse()])
    bt.add_special_tokens(
        [
            AddedToken("<pad>", special=True, normalized=False),
            AddedToken("<eos>", special=True, normalized=False),
            AddedToken("<bos>", special=True, normalized=False),
            AddedToken("<unk>", special=True, normalized=False),
        ]
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=bt, eos_token="<eos>", bos_token="<bos>", pad_token="<pad>")
    tok_dir = tmp_path / "gemma_sp_tok"
    tok.save_pretrained(str(tok_dir))

    docs: list[str | None] = [
        "the quick brown fox",
        " the  the   the    the     the      the",
        f"a{ms}the a {ms}the a{ms} the a{ms * 5}the",
        "</div> </div>  </div>   </div>",
        f"</div>{ms}</div> >{ms}</tag> > </tag>",
        "café 🚀 🩷 \U00010000 \x00 \r\n\n\n\n\n\t\t\t\t\t12345",
        "<0x00> <unused0> <bos>the<eos> <pad>abc",
        "x" * 90 + " " + "café" * 20,
        "",
        None,
        " ",
        "    ",
        "     the",
    ] * 15
    pq_path = tmp_path / "gemma_sp_sample.parquet"
    pq.write_table(
        pa.table({"id": [str(i) for i in range(len(docs))], "text": pa.array(docs, type=pa.string())}),
        str(pq_path),
        compression="snappy",
        use_dictionary=True,
        data_page_size=256,
    )

    fast_tok = bpe_encoder.try_load_fast_local_bpe_tokenizer(str(tok_dir))
    assert fast_tok is not None
    assert fast_tok.eos_token_id == 1
    assert fast_tok.vocab_size == len(tok)

    encoded = bpe_encoder.encode_parquet_column_native(
        fast_tok.model,
        str(pq_path),
        "text",
        eos_id=fast_tok.eos_token_id,
        add_eos=True,
        truncate=False,
        cap=63,
        num_threads=4,
        include_attention_mask=True,
    )
    assert encoded is not None
    id_chunks, mask_chunks, kept_rows, input_rows = encoded
    assert input_rows == len(docs)
    got_ids = pa.chunked_array(id_chunks).to_pylist()
    got_masks = pa.chunked_array(mask_chunks).to_pylist()
    ref_ids = [tok(d, add_special_tokens=False)["input_ids"] + [1] for d in docs if isinstance(d, str) and d]
    assert kept_rows == len(ref_ids)
    assert got_ids == ref_ids
    assert got_masks == [[1] * len(row) for row in ref_ids]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
