#!/usr/bin/env python
"""Bit-exact parity and speedup tests for single-pass Rust Rayon text tokenization, plus CPU end-to-end
verification of MuseGlimmer's head transform, hybrid RMSNorm, and SoftcapLinearCE fallback."""

from __future__ import annotations

import os
import time

import datasets
import pyarrow as pa
import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig, MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerRMSNorm,
    MuseGlimmerTextCenteredRMSNorm,
)

from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import _can_fast_tokenize_text, _drop_rejected_rows, tokenize_dataset
from halo.kernels.softcap_linear_ce import zero_sync_softcap_linear_ce
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from halo.models.head_transform import resolve_head_transform_spec
from scripts.benchmarks.reference.preparation import TOKEN_COLUMNS, digest_rows

_CORPUS_SNIPPETS = (
    "In large language models, hybrid sliding-window and global attention layers balance long-context memory.",
    "def chunked_softcap_ce(hidden, weight, targets, softcap=20.0):\n    return softcap * tanh(x / softcap)\n",
    "SELECT id, count(*) FROM events WHERE created_at >= '2026-01-01' GROUP BY id ORDER BY 2 DESC;",
    "Ünïcodé — em—dashes… “smart quotes”, emoji 🚀🔥, and CJK 日本語テスト text!",
    "Short line with embedded <|endoftext|> marker and trailing space   ",
)


def _build_fast_bpe_tokenizer(*, with_eos: bool = True) -> PreTrainedTokenizerFast:
    """Train a tiny self-contained ByteLevel BPE fast tokenizer in memory (zero network downloads)."""
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    special_tokens = ["<unk>", "<|endoftext|>", "<|pad|>"]
    trainer = trainers.BpeTrainer(vocab_size=512, min_frequency=1, special_tokens=special_tokens)
    backend.train_from_iterator(list(_CORPUS_SNIPPETS) * 8, trainer=trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<|endoftext|>" if with_eos else None,
        pad_token="<|pad|>",
    )


def _legacy_tokenize_text(
    dataset: Dataset, tokenizer: PreTrainedTokenizerFast, config: PreprocessingConfig
) -> Dataset:
    """Exact pre-optimization Halo text path: per-row coordinated_map + second coordinated_filter pass."""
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


def _edge_case_texts() -> list[str | None]:
    return [
        "",  # empty leading row
        None,  # null row
        "   ",  # whitespace-only
        "\n\t\n",  # control whitespace-only
        "hello world",
        "already ends with eos<|endoftext|>",
        "<|endoftext|>",  # special token only
        "mid <|endoftext|> special <|pad|> tokens",
        "Ünïcodé — em—dashes… “quotes” 🚀🔥 日本語",
        "long document " * 40,  # exceeds max_length
        "",  # empty interior row
        "exact boundary text for truncation checks " * 10,
        "   leading and trailing spaces   ",
        None,  # trailing null
        "",  # trailing empty
    ] * 40


@pytest.mark.parametrize("pack_sequences", [True, False], ids=["packed_no_trunc", "unpacked_trunc"])
@pytest.mark.parametrize("append_eos", [True, False], ids=["eos_on", "eos_off"])
@pytest.mark.parametrize("with_eos", [True, False], ids=["has_eos_id", "no_eos_id"])
def test_fast_rayon_tokenization_matches_legacy_bit_for_bit(
    tmp_path, monkeypatch, pack_sequences, append_eos, with_eos
):
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path)
    tokenizer = _build_fast_bpe_tokenizer(with_eos=with_eos)
    dataset = Dataset.from_dict({"text": _edge_case_texts(), "extra_id": list(range(len(_edge_case_texts())))})
    config = PreprocessingConfig(
        model_name_or_path="local/synthetic-bpe",
        mode="text",
        text_field="text",
        max_length=32,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=1,
        tokenizer_backend="hf",
    )

    legacy = _legacy_tokenize_text(dataset, tokenizer, config)
    fast = tokenize_dataset(dataset, tokenizer, config, split_name="train")

    assert fast.column_names == ["input_ids", "attention_mask"]
    assert len(fast) == len(legacy)
    assert fast["input_ids"] == legacy["input_ids"]
    assert fast["attention_mask"] == legacy["attention_mask"]

    legacy_digest = digest_rows(legacy, TOKEN_COLUMNS)
    fast_digest = digest_rows(fast, TOKEN_COLUMNS)
    assert fast_digest["content_sha256"] == legacy_digest["content_sha256"]
    assert fast_digest["batch_digests"] == legacy_digest["batch_digests"]
    assert fast_digest["rows"] == legacy_digest["rows"]
    assert fast_digest["tokens"] == legacy_digest["tokens"]


def test_fast_tokenization_restores_backend_state_and_env(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path)
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    tokenizer = _build_fast_bpe_tokenizer(with_eos=True)
    # Pre-arm backend truncation & padding: fast path must ignore them during encoding and restore them after.
    tokenizer._tokenizer.enable_truncation(max_length=4)
    tokenizer._tokenizer.enable_padding(length=8, pad_id=tokenizer.pad_token_id, pad_token=tokenizer.pad_token)
    saved_trunc = dict(tokenizer._tokenizer.truncation)
    saved_pad = dict(tokenizer._tokenizer.padding)

    dataset = Dataset.from_dict({"text": ["hello world this is definitely longer than four tokens"] * 12})
    config = PreprocessingConfig(
        model_name_or_path="local/synthetic-bpe",
        mode="text",
        max_length=64,
        pack_sequences=True,
        num_proc=1,
    )

    fast = tokenize_dataset(dataset, tokenizer, config)
    assert len(fast[0]["input_ids"]) > 8
    assert tokenizer._tokenizer.truncation == saved_trunc
    assert tokenizer._tokenizer.padding == saved_pad
    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"


@pytest.mark.parametrize("pack_sequences", [False, True], ids=["in_memory", "disk_backed_packed"])
def test_fast_tokenization_all_rejected_raises_loud(tmp_path, monkeypatch, pack_sequences):
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path)
    tokenizer = _build_fast_bpe_tokenizer(with_eos=True)
    dataset = Dataset.from_dict({"text": ["", None, ""]})
    config = PreprocessingConfig(
        model_name_or_path="local/synthetic-bpe",
        mode="text",
        max_length=16,
        pack_sequences=pack_sequences,
        num_proc=1,
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(dataset, tokenizer, config)
    assert not list(tmp_path.glob("fast-tokenize-*.arrow"))


@pytest.mark.parametrize(
    ("pack_sequences", "with_indices"),
    [(False, False), (True, False), (False, True)],
    ids=["unpacked", "packed_disk_backed", "indexed_select"],
)
def test_fast_tokenization_string_view_parity(tmp_path, monkeypatch, pack_sequences, with_indices):
    """PyArrow 24+ string_view columns (with or without _indices) must tokenize bit-identically."""
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path)
    tokenizer = _build_fast_bpe_tokenizer(with_eos=True)
    texts = _edge_case_texts()
    table = pa.table({"text": pa.array(texts, type=pa.string_view())})
    dataset = Dataset(table)
    if with_indices:
        dataset = dataset.select(list(reversed(range(len(dataset)))))
    assert pa.types.is_string_view(dataset.data.column("text").type)

    config = PreprocessingConfig(
        model_name_or_path="local/synthetic-bpe",
        mode="text",
        text_field="text",
        max_length=32,
        append_eos=True,
        pack_sequences=pack_sequences,
        num_proc=1,
        tokenizer_backend="hf",
    )

    legacy = _legacy_tokenize_text(dataset, tokenizer, config)
    fast = tokenize_dataset(dataset, tokenizer, config, split_name="train")

    assert len(fast) == len(legacy)
    assert fast["input_ids"] == legacy["input_ids"]
    assert fast["attention_mask"] == legacy["attention_mask"]
    assert digest_rows(fast, TOKEN_COLUMNS) == digest_rows(legacy, TOKEN_COLUMNS)
    # Packed mode writes a memory-mapped Arrow file so downstream coordinated_pack pickles a path, not RAM.
    assert bool(fast.cache_files) is pack_sequences


def test_can_fast_tokenize_text_guards(monkeypatch):
    """Distributed runs, custom _encode_plus overrides, and GigatokenTokenizerProxy must fall back to coordinated_map."""
    tokenizer = _build_fast_bpe_tokenizer(with_eos=True)
    dataset = Dataset.from_dict({"text": ["hello world"]})
    config = PreprocessingConfig(model_name_or_path="local/synthetic-bpe", mode="text", max_length=32, num_proc=1)

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("SLURM_STEP_NUM_TASKS", raising=False)
    assert _can_fast_tokenize_text(dataset, tokenizer, config) is True

    monkeypatch.setenv("WORLD_SIZE", "2")
    assert _can_fast_tokenize_text(dataset, tokenizer, config) is False
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    class _CustomEncodeTokenizer(PreTrainedTokenizerFast):
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    custom_tok = _CustomEncodeTokenizer(tokenizer_object=tokenizer._tokenizer)
    assert _can_fast_tokenize_text(dataset, custom_tok, config) is False

    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    assert isinstance(proxy, PreTrainedTokenizerFast)
    assert _can_fast_tokenize_text(dataset, proxy, config) is False


def test_fast_tokenization_speedup_and_digest_on_medium_corpus(tmp_path, monkeypatch):
    """Verify bit-exact digest_rows parity and measurable multi-core speedup against legacy Halo map+filter."""
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path)
    tokenizer = _build_fast_bpe_tokenizer(with_eos=True)
    n_docs = 10000
    docs = [
        ""
        if i % 100 == 0
        else f"Doc #{i}: " + " ".join(_CORPUS_SNIPPETS[(i + j) % len(_CORPUS_SNIPPETS)] for j in range(6))
        for i in range(n_docs)
    ]
    dataset = Dataset.from_dict({"text": docs})
    workers = min(os.cpu_count() or 4, 8)
    config = PreprocessingConfig(
        model_name_or_path="local/synthetic-bpe",
        mode="text",
        max_length=4096,
        pack_sequences=True,
        append_eos=True,
        num_proc=workers,
    )

    t0 = time.perf_counter()
    legacy = _legacy_tokenize_text(dataset, tokenizer, config)
    t_legacy = time.perf_counter() - t0

    t1 = time.perf_counter()
    fast = tokenize_dataset(dataset, tokenizer, config)
    t_fast = time.perf_counter() - t1

    d_legacy = digest_rows(legacy, TOKEN_COLUMNS)
    d_fast = digest_rows(fast, TOKEN_COLUMNS)
    assert d_fast == d_legacy
    speedup = t_legacy / max(t_fast, 1e-6)
    print(
        f"\n[CPU parity benchmark] rows={d_fast['rows']} tokens={d_fast['tokens']} workers={workers} "
        f"legacy={t_legacy:.3f}s fast={t_fast:.3f}s speedup={speedup:.2f}x sha256={d_fast['content_sha256'][:16]}"
    )
    assert speedup > 1.5, f"Expected substantial speedup over legacy map+filter, got {speedup:.2f}x"


def test_muse_glimmer_head_transform_softcap_ce_and_hybrid_norm_cpu():
    """Verify MuseHeadTransform, zero_sync_softcap_linear_ce CPU path, and RMSNorm math match stock HF."""
    torch.manual_seed(0)
    text_cfg = MuseGlimmerTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        sliding_window=16,
        bos_token_id=0,
        eos_token_id=1,
        final_logit_softcapping=20.0,
        output_multiplier=0.19611613513818404,
    )
    cfg = MuseGlimmerConfig(text_config=text_cfg)
    transform = resolve_head_transform_spec(MuseGlimmerForConditionalGeneration).transform(cfg)
    assert transform.logit_scale == pytest.approx(text_cfg.output_multiplier)
    assert transform.softcap == pytest.approx(20.0)

    # Compare softcap CE loss, token_accuracy, and gradients against stock MuseGlimmer head math.
    hidden_ref = torch.randn(2, 16, 32, requires_grad=True)
    hidden_opt = hidden_ref.detach().clone().requires_grad_(True)
    weight_ref = torch.randn(128, 32, requires_grad=True)
    weight_opt = weight_ref.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 128, (2, 16))
    labels[:, :4] = -100

    logits_ref = torch.matmul(hidden_ref, weight_ref.t()) * transform.logit_scale
    logits_ref = torch.tanh(logits_ref / transform.softcap) * transform.softcap
    shift_logits = logits_ref[:, :-1, :].reshape(-1, 128)
    shift_labels = labels[:, 1:].reshape(-1)
    loss_ref = torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
    mask = shift_labels != -100
    acc_ref = ((shift_logits.argmax(dim=-1) == shift_labels) & mask).float().sum() / mask.float().sum()
    loss_ref.backward()

    loss_opt, acc_opt = zero_sync_softcap_linear_ce(
        hidden_opt * transform.logit_scale,
        weight_opt,
        labels=labels,
        softcap=transform.softcap,
        return_token_accuracy=True,
    )
    loss_opt.backward()

    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc_opt, acc_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(hidden_opt.grad, hidden_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(weight_opt.grad, weight_ref.grad, rtol=1e-5, atol=1e-5)

    # Verify MuseGlimmerRMSNorm (weighted & weightless) and MuseGlimmerTextCenteredRMSNorm match F.rms_norm.
    x = torch.randn(2, 12, 32, dtype=torch.bfloat16)
    for ws in (True, False):
        norm = MuseGlimmerRMSNorm(32, eps=1e-5, with_scale=ws).to(torch.bfloat16)
        if ws:
            norm.weight.data.normal_(1.0, 0.2)
        expected = norm(x)
        norm_eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        actual = torch.nn.functional.rms_norm(x, (32,), norm.weight if ws else None, norm_eps)
        assert torch.equal(actual, expected)

    centered = MuseGlimmerTextCenteredRMSNorm(32, eps=1e-5).to(torch.bfloat16)
    centered.weight.data.normal_(0.0, 0.2)
    expected_c = centered(x)
    actual_c = torch.nn.functional.rms_norm(x.float(), (32,), 1.0 + centered.weight.float(), centered.eps).type_as(x)
    assert torch.equal(actual_c, expected_c)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
