# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-gemma-cpu

## What changed and why

1. **Overlapped 13-TU parallel cold compilation & direct `tokenizer.json` mmap (`halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Replaces `<immintrin.h>` parsing with zero-header GCC AVX-512/AES-NI vector builtins and compiles the native encoder across 13 balanced parallel translation units (overlapped with `tokenizer.json` header loading, 16-thread parallel merges parsing over Gemma 4's 514,906 merges / 262,144 vocab, runtime segmentation invariant proofs, and parallel canonical vocab verification) after `ST_NOEXEC`/`ST_RDONLY` cache-root pre-checks.
2. **Fused C99 Snappy Parquet + Metaspace BPE for Gemma 4 (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Decompresses Snappy Parquet pages via branchless 16B over-copy / `pshufb` overlap-copy directly into thread-local L3-hot buffers across 16 pthreads with parallel tail sub-page splitting (eliminating full-table Arrow string materialization), and executes bit-exact Gemma 4 SentencePiece/Metaspace BPE (`Replace(" " -> "▁")` lossless bijection into raw ASCII `' '` keys, `<0x00>..<0xFF>` byte fallback, O(1) BMP and non-BMP single-codepoint LUTs, runtime-proved `divmod(k, 31)` metaspace/newline/tab run compression, exact `>▁</` cross-metaspace handling, `LeftmostLongest` added-token prefix trie matching, inline 16B `VocabSlot` direct vocab lookup, 64 KB ASCII byte-pair LUTs, 512 KB L2 merge Bloom filter, unified 1 MB L2 2-way 64B-aligned word cache, ASCII-first AVX-512VL word scanning for both pure-ASCII and mixed-UTF-8 spans, exact non-monotonic incremental stack/min-heap BPE merging, zero-copy per-task Arrow chunk handoff, and inline rejection filtering). Also preserves full ByteLevel BPE support (GPT-4/Qwen, Llama-3, Tekken).
3. **Direct PyArrow loading & vectorized Arrow filtering fallback (`halo/data/sources/loading.py`, `halo/data/pipeline/coordinated_map.py`)**: Preserves zero-copy Arrow loading and vectorized filtering for non-fused dataset paths and non-BPE fast tokenizers.
4. **2-TU parallel pure-C99 zero-copy multi-chunk `THM-G4-FIFO` BFD-FIFO packer & parallel Arrow IPC writer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Uses a hierarchical successor bitmap with FIFO residual buckets across pthreads directly over multi-chunk tokenized Arrow arrays (no `combine_chunks()`), preserving exact TRL `_pack_bfd` FIFO tie-breaking (`THM-G4-FIFO`), writes up to 8 parallel Arrow IPC stream shards, and falls back automatically to TRL `_pack_bfd`.

## Result

Measured via official `scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats per side + 1 discarded warm-up per side, CPU-only 16-vCPU host on 16 pinned CPUs `0-15` over `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `2725.4` rows/s (median clock `36.692s`, launch `46.0s`, `404.496` CPU-s)
- **Head (`d357d15bd49c`)**: `97087.4` rows/s (median clock `1.030s`, launch `10.2s`, warm-up `1.015s` clock / `10.1s` launch, `11.154` CPU-s)
- **Speedup**: **35.6233x (+3462.33%)**, saving **35.7s** in the clock and **35.8s** from launch to exit, all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1`) across all `22159` packed rows and `90458604` tokens (`batch_digests` match on every repeat with zero differences).
- **Median stage breakdown (`base-2` -> `head-3`)**: `load` `4.035s -> 0.412s`, `tokenize` `24.339s` and `filter` `6.941s` -> `0.501s`, `pack` `0.993s -> 0.019s`, `write` `0.370s -> 0.094s`.

Artifacts in [`competition/artifacts/gemma4-26b-a4b-data-processing-cpu16/result.json`](artifacts/gemma4-26b-a4b-data-processing-cpu16/result.json), [`base-2-launch.log`](artifacts/gemma4-26b-a4b-data-processing-cpu16/base-2-launch.log), and [`head-3-launch.log`](artifacts/gemma4-26b-a4b-data-processing-cpu16/head-3-launch.log).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Runs CPU-only on 16 pinned CPUs (`hardware: ""`) using `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` minutes budget for cold scratch root + HF cache download; `~0.2` minutes once cached; `gpus: 1` nominal manifest field).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

- Fused C99 Parquet+BPE supports plain/dictionary-encoded Snappy/uncompressed `BYTE_ARRAY` Parquet columns with ByteLevel BPE (GPT-4/Qwen, Llama-3, Tekken) and SentencePiece/Metaspace BPE (Gemma 4 `Replace(" " -> "▁")` with `<0xXX>` byte fallback and runtime-verified run/cross-metaspace invariants), falling back automatically per-document for invalid UTF-8 / NFC-unsafe / normalized-added-token documents and per-file/tokenizer to PyArrow + C99 Arrow BPE or pipelined Rayon `encode_batch_fast` for other Parquet codecs or fast tokenizers.
- Native C99 `THM-G4-FIFO` BFD packing handles `ListArray` and `LargeListArray` columns with fixed-width non-boolean primitive elements and no child nulls; unsupported schemas, >2 GiB/int32-overflow inputs, or absent `gcc`/`cc` fall back automatically to TRL `_pack_bfd`. Compilation is lazy and targets executable cache roots after `ST_NOEXEC`/`ST_RDONLY` pre-checks, with zero import-time compilation.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-14
