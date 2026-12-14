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

1. **Overlapped 12-TU parallel cold compilation & direct `tokenizer.json` mmap (`halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Replaces `<immintrin.h>` parsing with zero-header GCC AVX-512/AES-NI vector builtins and compiles the native encoder across 12 balanced parallel translation units (overlapped with `tokenizer.json` header loading and 12-thread parallel merges parsing) after `ST_NOEXEC`/`ST_RDONLY` cache-root pre-checks.
2. **Fused C99 Snappy Parquet + ByteLevel BPE (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Decompresses Snappy Parquet pages via branchless 16B over-copy / `pshufb` overlap-copy directly into thread-local L3-hot buffers across 16 pthreads with parallel tail sub-page splitting (eliminating full-table Arrow string materialization and tail stragglers), and executes exact GPT-4/Qwen, Llama-3, and Tekken pre-tokenization (full BMP + non-BMP Unicode tables plus pure-ASCII AVX-512VL branchless fast paths), `LeftmostLongest` added-token prefix trie matching, inline 16B `VocabSlot` direct vocab lookup, 64 KB ASCII byte-pair LUTs, 256 KB L2 merge Bloom filter, unified 1 MB L2 2-way 64B-aligned word caching, incremental stack/min-heap BPE merging, zero-PyArrow-boxing NFC fallback, zero-copy per-task Arrow chunk handoff, and inline rejection filtering.
3. **Direct PyArrow loading & vectorized Arrow filtering fallback (`halo/data/sources/loading.py`, `halo/data/pipeline/coordinated_map.py`)**: Preserves zero-copy Arrow loading and vectorized filtering for non-fused dataset paths and non-BPE fast tokenizers.
4. **2-TU parallel pure-C99 zero-copy multi-chunk BFD-FIFO packer & parallel Arrow IPC writer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Uses a hierarchical successor bitmap with FIFO residual buckets across pthreads directly over multi-chunk tokenized Arrow arrays (no `combine_chunks()`), writes up to 8 parallel Arrow IPC stream shards, and falls back automatically to TRL `_pack_bfd`.

## Result

Measured via official `scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats per side + 1 discarded warm-up per side, CPU-only 16-vCPU host on 16 pinned CPUs `0-15` over `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `2640.2` rows/s (median clock `37.876s`, launch `45.9s`, `471.667` CPU-s)
- **Head (`08900a761f8e`)**: `117508.8` rows/s (median clock `0.851s`, launch `8.9s`, warm-up `0.855s` clock / `8.8s` launch, `8.587` CPU-s)
- **Speedup**: **44.5076x (+4350.76%)**, saving **37.0s** in the clock and **37.0s** from launch to exit, all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211`) across all `22199` packed rows and `90590358` tokens (`batch_digests` match on every repeat with zero differences).
- **Median stage breakdown (`base-3` -> `head-1`)**: `load` `2.301s -> 0.301s`, `tokenize` `27.229s` and `filter` `7.088s` -> `0.454s`, `pack` `0.957s -> 0.019s`, `write` `0.292s -> 0.073s`.

Artifacts in [`competition/artifacts/qwen3-4b-data-processing-cpu16/result.json`](artifacts/qwen3-4b-data-processing-cpu16/result.json), [`base-3-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/base-3-launch.log), and [`head-1-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/head-1-launch.log).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Runs CPU-only on 16 pinned CPUs (`hardware: ""`) using `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` minutes budget for cold scratch root + HF cache download; `~0.2` minutes once cached; `gpus: 1` nominal manifest field).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

- Fused C99 Parquet+BPE handles plain/dictionary-encoded Snappy/uncompressed `BYTE_ARRAY` Parquet columns with BPE tokenizers (NFC or no normalizer; GPT-4/Qwen, Llama-3, and Tekken ByteLevel pre-tokenizer regexes), falling back automatically per-document for NFC-unsafe/normalized-added-token documents and per-file/tokenizer to PyArrow + C99 Arrow BPE or pipelined Rayon `encode_batch_fast` for other Parquet codecs or fast tokenizers.
- Native C99 BFD packing handles `ListArray` and `LargeListArray` columns with fixed-width non-boolean primitive elements and no child nulls; unsupported schemas, >2 GiB/int32-overflow inputs, or absent `gcc`/`cc` fall back automatically to TRL `_pack_bfd`. Compilation is lazy and targets executable cache roots after `ST_NOEXEC`/`ST_RDONLY` pre-checks, with zero import-time compilation.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-13
