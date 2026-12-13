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

1. **Direct local `tokenizer.json` mmap & 4-part parallel cold compilation (`halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Bypasses slow `AutoTokenizer` initialization for verified local ByteLevel BPE snapshots by directly mmapping `tokenizer.json` in C99 while building the native encoder across 4 parallel compilation units after `ST_NOEXEC`/`ST_RDONLY` cache-root pre-checks.
2. **Fused C99 Snappy Parquet + ByteLevel BPE (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Decompresses Snappy Parquet pages directly into thread-local L3-hot buffers across 16 pthreads (eliminating full-table Arrow string materialization) and executes exact GPT-4/Qwen, Llama-3, and Tekken pre-tokenization (full BMP + non-BMP Unicode tables), `LeftmostLongest` added-token prefix trie matching, proven-canonical direct vocab lookup, AVX-512/AES-NI 2-way set-associative word caching, exact stack/min-heap BPE merging, zero-PyArrow-boxing NFC fallback, and inline rejection filtering.
3. **Direct PyArrow loading & vectorized Arrow filtering fallback (`halo/data/sources/loading.py`, `halo/data/pipeline/coordinated_map.py`)**: Preserves zero-copy Arrow loading and vectorized filtering for non-fused dataset paths and non-BPE fast tokenizers.
4. **Lazy-compiled pure-C99 BFD-FIFO sequence packer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/pipeline/coordinated_map.py`)**: Uses a hierarchical successor bitmap with FIFO residual buckets across pthreads and zero-disk in-memory scratch packing, falling back automatically to TRL `_pack_bfd`.

## Result

Measured via official `scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats per side + 1 discarded warm-up per side, CPU-only 16-vCPU host on 16 pinned CPUs `0-15` over `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `2431.9` rows/s (median clock `41.120s`, launch `50.1s`, `473.076` CPU-s)
- **Head (`02ba724a2581`)**: `64020.5` rows/s (median clock `1.562s`, launch `9.8s`, warm-up `1.534s` clock / `9.7s` launch, `10.656` CPU-s)
- **Speedup**: **26.3252x (+2532.52%)**, saving **39.6s** in the clock and **40.3s** from launch to exit, all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211`) across all `22199` packed rows and `90590358` tokens (`batch_digests` match on every repeat with zero differences).
- **Median stage breakdown (`base-1` -> `head-3`)**: `load` `2.329s -> 0.667s`, `tokenize` `29.887s` and `filter` `7.688s` -> `0.701s`, `pack` `0.916s -> 0.019s`, `write` `0.287s -> 0.172s`.

Artifacts in [`competition/artifacts/qwen3-4b-data-processing-cpu16/result.json`](artifacts/qwen3-4b-data-processing-cpu16/result.json), [`base-1-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/base-1-launch.log), and [`head-3-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/head-3-launch.log).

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
