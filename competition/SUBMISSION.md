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
2. **Pure-C99 multi-threaded ByteLevel BPE & pipelined Rayon fallback (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Encodes Arrow UTF-8 buffers directly into `list<int32>` `input_ids` and zero-copy shared-ones `list<int8>` `attention_mask` arrays across pthreads (respecting CPU affinity) with exact O(N) pre-tokenization, thread-local word caching, O(L log L) min-heap long-token BPE, and automatic per-document HF fallback for non-BMP, NFC-unsafe, or added-token documents; non-BPE fast tokenizers take a single-pass pipelined Rayon `encode_batch_fast` path.
3. **Vectorized Arrow rejection filtering (`halo/data/pipeline/coordinated_map.py`)**: Zero-boxing PyArrow/NumPy predicate (`_filter_valid_arrow_batch`) for `coordinated_filter(..., is_valid_example)` on integer-list columns.
4. **Lazy-compiled pure-C99 BFD-FIFO sequence packer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/pipeline/coordinated_map.py`)**: Eliminates import-time C++ compilation (lazy pure-C99 `gcc -O2` into `TMPDIR` via atomic rename), uses a 64-ary hierarchical successor bitmap with FIFO residual buckets across pthreads, avoids redundant scratch Arrow writes inside `scratch_dataset_maps`, and falls back automatically to TRL `_pack_bfd`.

## Result

Measured via official `scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats per side + 1 discarded warm-up per side, CPU only on 16 pinned CPUs `0-15` over `HuggingFaceFW/fineweb-edu` `sample-10BT` 100k sample):

- **Baseline (`2e91de0e3aab`)**: `2380.4` rows/s (median clock `42.010s`, launch `50.9s`, `481.591` CPU-s)
- **Head (`ff675c649d0d`)**: `28216.7` rows/s (median clock `3.544s`, launch `12.5s`, warm-up `3.300s` / `11.5s`, `19.286` CPU-s)
- **Speedup**: **11.8538x (+1085.38%)**, saving **38.5s** in the clock and **38.4s** from launch to exit, all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211`) across all `22199` packed rows and `90590358` tokens (`batch_digests` match on every repeat with zero differences).
- **Median stage breakdown (`base-2` -> `head-2`)**: `load` `2.326s -> 1.249s`, `tokenize + filter` `31.243s + 7.217s -> 2.018s`, `pack` `0.925s -> 0.024s`, `write` `0.290s -> 0.250s`.

Artifacts in [`competition/artifacts/qwen3-4b-data-processing-cpu16/result.json`](artifacts/qwen3-4b-data-processing-cpu16/result.json), [`base-2-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/base-2-launch.log), and [`head-2-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/head-2-launch.log).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Runs CPU-only on 16 pinned CPUs using `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`0.2` minutes per head launch; `gpus: 1` nominal manifest field).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

- Native C99 ByteLevel BPE supports BPE tokenizers with NFC or no normalizer and standard GPT-4/Qwen/Llama-3 ByteLevel pre-tokenizer regexes, falling back per-document to HF tokenizers for non-BMP, NFC-unsafe, or added-token documents, and per-tokenizer to pipelined Rayon `encode_batch_fast` for other fast tokenizers (excluding `GigatokenTokenizerProxy`).
- Native C99 BFD packing handles `ListArray` and `LargeListArray` columns with fixed-width non-boolean primitive elements and no child nulls; unsupported schemas or absent `gcc`/`cc` fall back automatically to TRL `_pack_bfd`. Compilation is lazy and uses `TMPDIR` only, with zero import-time compilation.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
