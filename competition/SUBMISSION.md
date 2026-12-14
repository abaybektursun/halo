# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-mistral-cpu

## What changed and why

1. **Overlapped 12-TU parallel cold compilation & direct `tokenizer.json` mmap (`halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Replaces `<immintrin.h>` parsing with zero-header GCC AVX-512/AES-NI vector builtins and compiles the native encoder across 12 balanced parallel translation units (overlapped with `tokenizer.json` header loading and 12-thread parallel merges parsing) after `ST_NOEXEC`/`ST_RDONLY` cache-root pre-checks.
2. **Fused C99 Snappy Parquet + Tekken/Qwen/Llama-3 ByteLevel BPE (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Decompresses Snappy Parquet pages via branchless 16B over-copy / `pshufb` overlap-copy directly into thread-local L3-hot buffers across 16 pthreads with parallel tail sub-page splitting (eliminating full-table Arrow string materialization and tail stragglers), and executes exact Tekken/Qwen/Llama-3 pre-tokenization (full BMP + non-BMP Unicode tables plus pure-ASCII AVX-512VL branchless fast paths), `LeftmostLongest` added-token prefix trie matching, inline 16B `VocabSlot` direct vocab lookup (`ignore_merges` and proven-canonical entries), 64 KB ASCII byte-pair LUTs, 256 KB L2 merge Bloom filter, unified 1 MB L2 2-way 64B-aligned word caching, incremental stack/min-heap non-monotonic BPE merging, zero-copy per-task Arrow chunk handoff, and inline rejection filtering.
3. **Direct PyArrow loading & vectorized Arrow filtering fallback (`halo/data/sources/loading.py`, `halo/data/pipeline/coordinated_map.py`)**: Preserves zero-copy Arrow loading and vectorized filtering for non-fused dataset paths and non-BPE fast tokenizers.
4. **2-TU parallel pure-C99 zero-copy multi-chunk BFD-FIFO packer & parallel Arrow IPC writer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Uses a hierarchical successor bitmap with FIFO residual buckets across pthreads directly over multi-chunk tokenized Arrow arrays (no `combine_chunks()`), writes up to 8 parallel Arrow IPC stream shards, and falls back automatically to TRL `_pack_bfd`.

## Result

Measured via official `scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats per side + 1 discarded warm-up per side, CPU-only 16-vCPU host on 16 pinned CPUs `0-15` over `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `3121.2` rows/s (median clock `32.039s`, launch `40.3s`, `406.895` CPU-s)
- **Head (`d326eaf5734d`)**: `130378.1` rows/s (median clock `0.767s`, launch `9.0s`, warm-up `0.754s` clock / `8.9s` launch, `8.230` CPU-s)
- **Speedup**: **41.7718x (+4077.18%)**, saving **31.3s** in the clock and **31.3s** from launch to exit, all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6`) across all `22345` packed rows and `91192682` tokens (`batch_digests` match on every repeat with zero differences).
- **Median stage breakdown (`base-2` -> `head-2`)**: `load` `2.763s -> 0.310s`, `tokenize` `21.014s` and `filter` `6.944s` -> `0.356s`, `pack` `1.004s -> 0.019s`, `write` `0.304s -> 0.078s`.

Artifacts in [`competition/artifacts/mistral-small-4-data-processing-cpu16/result.json`](artifacts/mistral-small-4-data-processing-cpu16/result.json), [`base-2-launch.log`](artifacts/mistral-small-4-data-processing-cpu16/base-2-launch.log), and [`head-2-launch.log`](artifacts/mistral-small-4-data-processing-cpu16/head-2-launch.log).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Runs CPU-only on 16 pinned CPUs (`hardware: ""`) using `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` minutes budget for cold scratch root + HF cache download; `~0.2` minutes once cached; `gpus: 1` nominal manifest field).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

- Fused C99 Parquet+BPE handles plain/dictionary-encoded Snappy/uncompressed `BYTE_ARRAY` Parquet columns with BPE tokenizers (NFC or no normalizer; Tekken, GPT-4/Qwen, and Llama-3 ByteLevel pre-tokenizer regexes), falling back automatically per-document for NFC-unsafe/normalized-added-token documents and per-file/tokenizer to PyArrow + C99 Arrow BPE or pipelined Rayon `encode_batch_fast` for other Parquet codecs or fast tokenizers.
- Native C99 BFD packing handles `ListArray` and `LargeListArray` columns with fixed-width non-boolean primitive elements and no child nulls; unsupported schemas, >2 GiB/int32-overflow inputs, or absent `gcc`/`cc` fall back automatically to TRL `_pack_bfd`. Compilation is lazy and targets executable cache roots after `ST_NOEXEC`/`ST_RDONLY` pre-checks, with zero import-time compilation.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-13
