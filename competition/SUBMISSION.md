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

1. **Direct local `tokenizer.json` mmap & 4-part parallel cold compilation (`halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Bypasses slow `AutoTokenizer` initialization for verified local ByteLevel BPE snapshots by directly mmapping `tokenizer.json` in C99 while building the native encoder across 4 parallel compilation units after `ST_NOEXEC`/`ST_RDONLY` cache-root pre-checks.
2. **Fused C99 Snappy Parquet + Tekken/Qwen/Llama-3 ByteLevel BPE (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Decompresses Snappy Parquet pages directly into thread-local L3-hot buffers across 16 pthreads (eliminating full-table Arrow string materialization) and executes exact Tekken/Qwen/Llama-3 pre-tokenization (full BMP + non-BMP Unicode tables), `LeftmostLongest` added-token prefix trie matching, direct vocab lookup (`ignore_merges` and proven-canonical entries), AVX-512/AES-NI 2-way set-associative word caching, exact stack/min-heap non-monotonic BPE merging, and inline rejection filtering.
3. **Direct PyArrow loading & vectorized Arrow filtering fallback (`halo/data/sources/loading.py`, `halo/data/pipeline/coordinated_map.py`)**: Preserves zero-copy Arrow loading and vectorized filtering for non-fused dataset paths and non-BPE fast tokenizers.
4. **Lazy-compiled pure-C99 BFD-FIFO sequence packer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/pipeline/coordinated_map.py`)**: Uses a hierarchical successor bitmap with FIFO residual buckets across pthreads and zero-disk in-memory scratch packing, falling back automatically to TRL `_pack_bfd`.

## Result

Measured via official `scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats per side + 1 discarded warm-up per side, CPU-only 16-vCPU host on 16 pinned CPUs `0-15` over `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `2685.1` rows/s (median clock `37.242s`, launch `45.9s`, `420.122` CPU-s)
- **Head (`2e973a60d419`)**: `64226.1` rows/s (median clock `1.557s`, launch `10.5s`, warm-up `1.662s` clock / `10.3s` launch, `10.620` CPU-s)
- **Speedup**: **23.9191x (+2291.91%)**, saving **35.7s** in the clock and **35.6s** from launch to exit, all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6`) across all `22345` packed rows and `91192682` tokens (`batch_digests` match on every repeat with zero differences).
- **Median stage breakdown (`base-2` -> `head-3`)**: `load` `2.757s -> 0.714s`, `tokenize` `23.850s` and `filter` `8.299s` -> `0.643s`, `pack` `1.976s -> 0.019s`, `write` `0.346s -> 0.178s`.

Artifacts in [`competition/artifacts/mistral-small-4-data-processing-cpu16/result.json`](artifacts/mistral-small-4-data-processing-cpu16/result.json), [`base-2-launch.log`](artifacts/mistral-small-4-data-processing-cpu16/base-2-launch.log), and [`head-3-launch.log`](artifacts/mistral-small-4-data-processing-cpu16/head-3-launch.log).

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
