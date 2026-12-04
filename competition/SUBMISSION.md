# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-hf-bfd

## What changed and why

1. **Direct PyArrow parquet loading & overlapped setup (`halo/data/sources/loading.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Reads plain local `.parquet` inputs directly via `pyarrow.parquet.read_table(..., use_threads=True, memory_map=True)` into an in-memory Arrow `DatasetDict` without writing a redundant disk cache copy, overlapped inside `run_dataset_preparation` with tokenizer loading and lazy native C99 library compilation.
2. **Pure-C99 multi-threaded ByteLevel BPE & pipelined Rayon fallback (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Encodes Arrow UTF-8 buffers directly into `list<int32>` `input_ids` and zero-copy shared-ones `list<int8>` `attention_mask` arrays across pthreads (respecting CPU affinity) with exact O(N) pre-tokenization, thread-local word caching, exact `(rank, pos)` min-heap handling for long pre-tokens and non-monotonic merge tables, and automatic per-document HF fallback for non-BMP, NFC-unsafe, or added-token documents; non-BPE fast tokenizers take a single-pass pipelined Rayon `encode_batch_fast` path.
3. **Vectorized Arrow rejection filtering (`halo/data/pipeline/coordinated_map.py`)**: Zero-boxing PyArrow/NumPy predicate (`_filter_valid_arrow_batch`) for `coordinated_filter(..., is_valid_example)` on integer-list columns.
4. **Lazy-compiled pure-C99 BFD-FIFO sequence packer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/pipeline/coordinated_map.py`)**: Eliminates import-time C++ compilation (lazy pure-C99 `gcc` into `TMPDIR` via atomic rename), uses a hierarchical successor bitmap with FIFO residual buckets across pthreads, avoids redundant scratch Arrow writes inside `scratch_dataset_maps`, and falls back automatically to TRL `_pack_bfd`.

## Result

Measured via official `scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats per side + 1 discarded warm-up per side, CPU-only 16-vCPU host on 16 pinned CPUs `0-15` over `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `2636.3` rows/s (median clock `37.932s`, launch `46.2s`, `473.209` CPU-s)
- **Head (`59767c5b8eb7`)**: `34083.2` rows/s (median clock `2.934s`, launch `10.8s`, warm-up `3.173s` clock / `11.0s` launch, `18.717` CPU-s)
- **Speedup**: **12.9284x (+1192.84%)**, saving **35.0s** in the clock and **35.4s** from launch to exit, all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211`) across all `22199` packed rows and `90590358` tokens (`batch_digests` match on every repeat with zero differences).
- **Median stage breakdown (`base-1` -> `head-1`)**: `load` `2.310s -> 1.142s`, `tokenize` `26.769s` and `filter` `7.018s` -> `1.558s`, `pack` `1.545s -> 0.021s`, `write` `0.276s -> 0.210s`.

Artifacts in [`competition/artifacts/qwen3-4b-data-processing-cpu16/result.json`](artifacts/qwen3-4b-data-processing-cpu16/result.json), [`base-1-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/base-1-launch.log), and [`head-1-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/head-1-launch.log).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Runs CPU-only on 16 pinned CPUs (`hardware: ""`) using `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` minutes budget for cold scratch root + HF cache download; `~0.2` minutes once cached; `gpus: 1` nominal manifest field).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

- Native C99 ByteLevel BPE supports BPE tokenizers with NFC or no normalizer and standard GPT-4/Qwen/Llama-3 ByteLevel pre-tokenizer regexes, falling back per-document to HF tokenizers for non-BMP, NFC-unsafe, or added-token documents, and per-tokenizer to pipelined Rayon `encode_batch_fast` for other fast tokenizers (excluding `GigatokenTokenizerProxy`).
- Native C99 BFD packing handles `ListArray` and `LargeListArray` columns with fixed-width non-boolean primitive elements and no child nulls; unsupported schemas, >2 GiB/int32-overflow inputs, or absent `gcc`/`cc` fall back automatically to TRL `_pack_bfd`. Compilation is lazy and uses `TMPDIR` only, with zero import-time compilation.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
