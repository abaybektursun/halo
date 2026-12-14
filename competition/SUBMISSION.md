# Submission

<!-- One page at most. Keep in step with submission.yaml; state no number not in the manifest. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-mistral-cpu

## What changed and why

1. **Early overlapped 16-TU parallel cold compilation & parallel THP vocab/merges build (`halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Starts 13-TU BPE + 3-TU BFD parallel zero-header GCC AVX-512/AES-NI cold compilation concurrently with `PartialState`/`AutoConfig` and local `tokenizer.json` mmap loading, then builds THP-backed `VocabMap` and `MergeSlot` tables across 16 threads after `ST_NOEXEC`/`ST_RDONLY` cache-root pre-checks.
2. **Fused C99 Snappy Parquet + Tekken/Qwen/Llama-3 ByteLevel BPE (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Decompresses Snappy Parquet pages via branchless 16B over-copy / `pshufb` overlap-copy into L3-hot buffers across 16 pthreads with parallel tail sub-page splitting, and runs exact Tekken/Qwen/Llama-3 pre-tokenization (pure-ASCII AVX-512VL fast paths + BMP/non-BMP Unicode tables), `LeftmostLongest` added-token trie, inline 16B `VocabSlot` table, 64 KB ASCII pair LUTs, 256 KB L2 merge Bloom filter, THP 2-way 64B-aligned word cache + 8 MB shared lock-free L3 multi-token cache, incremental non-monotonic stack/min-heap BPE merging, THP output arenas, zero-copy per-task Arrow chunk handoff, and inline rejection filtering.
3. **Direct PyArrow load & vectorized Arrow filter fallback (`halo/data/sources/loading.py`, `halo/data/pipeline/coordinated_map.py`)**: Zero-copy Arrow loading and vectorized filtering for non-fused paths and non-BPE fast tokenizers.
4. **3-TU C99 multi-chunk `THM-G4-FIFO` BFD packer fused with direct Arrow IPC V5 streaming (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Hierarchical successor bitmap with FIFO residual buckets across pthreads directly over multi-chunk tokenized Arrow arrays preserving exact TRL `_pack_bfd` FIFO tie-breaking (`THM-G4-FIFO`), fused with 16-thread direct Arrow IPC V5 shard streaming (zero intermediate packed RAM buffer) and automatic TRL fallback.

## Result

Official `scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats + 1 discarded warm-up per side, CPU-only 16-vCPU Intel Xeon Platinum 8488C host on 16 pinned CPUs `0-15`, `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `3077.0` rows/s (median clock `32.499s`, launch `40.8s`, `407.244` CPU-s)
- **Head (`2ccd149ebaf8`)**: `184501.8` rows/s (median clock `0.542s`, launch `8.8s`, warm-up `0.570s` clock / `8.8s` launch, `6.750` CPU-s)
- **Speedup**: **59.9613x (+5896.13%)**, saving **32.0s** in the clock and **32.0s** from launch to exit; all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6`) across all `22345` packed rows and `91192682` tokens (`batch_digests` match on every repeat).
- **Median stages (`base-2` -> `head-3`)**: `load` `2.776s -> 0.213s`, `tokenize` `21.477s` + `filter` `6.980s` -> `0.291s`, `pack` `0.992s -> 0.021s`, `write` `0.264s -> 0.017s`.

Artifacts: [`result.json`](artifacts/mistral-small-4-data-processing-cpu16/result.json), [`base-2-launch.log`](artifacts/mistral-small-4-data-processing-cpu16/base-2-launch.log), [`head-3-launch.log`](artifacts/mistral-small-4-data-processing-cpu16/head-3-launch.log).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU-only on 16 pinned CPUs (0 GPUs used; `gpus: 1` and `hardware: "H200"` set per manifest schema for x86_64 rerun) with `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` min cold budget; `~0.2` min cached).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

- Fused C99 Parquet+BPE supports plain/dictionary Snappy/uncompressed `BYTE_ARRAY` columns for supported ByteLevel BPE tokenizers (Tekken, GPT-4/Qwen, Llama-3), falling back automatically per-document or per-file/tokenizer to PyArrow/HF.
- Native C99 `THM-G4-FIFO` BFD packing handles fixed-width non-bool primitive list columns without child nulls, falling back automatically to TRL `_pack_bfd` on unsupported schemas, >2 GiB/int32-overflow inputs, or absent `gcc`/`cc` (lazy compilation only into executable cache roots).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-13
