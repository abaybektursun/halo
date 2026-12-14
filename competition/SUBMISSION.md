# Submission

<!-- One page at most. Keep in step with submission.yaml; state no number not in the manifest. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-hf-bfd

## What changed and why

1. **Overlapped 12-TU parallel cold compilation & direct `tokenizer.json` mmap (`halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Replaces `<immintrin.h>` parsing with zero-header GCC AVX-512/AES-NI builtins and compiles across 12 balanced parallel TUs (overlapped with `tokenizer.json` header loading and 12-thread parallel merges parsing) after `ST_NOEXEC`/`ST_RDONLY` cache-root pre-checks.
2. **Fused C99 Snappy Parquet + ByteLevel BPE (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Decompresses Snappy Parquet pages via branchless 16B over-copy / `pshufb` overlap-copy into thread-local L3-hot buffers across 16 pthreads with parallel tail sub-page splitting (eliminating full-table Arrow string materialization), and runs exact GPT-4/Qwen, Llama-3, and Tekken pre-tokenization (BMP + non-BMP Unicode tables and pure-ASCII AVX-512VL fast paths), `LeftmostLongest` added-token prefix trie, inline 16B `VocabSlot` table, 64 KB ASCII byte-pair LUTs, 256 KB L2 merge Bloom filter, 1 MB L2 2-way word cache, incremental stack/min-heap BPE merging, zero-PyArrow-boxing NFC fallback, zero-copy per-task Arrow chunk handoff, and inline rejection filtering.
3. **Direct PyArrow load & vectorized Arrow filter fallback (`halo/data/sources/loading.py`, `halo/data/pipeline/coordinated_map.py`)**: Zero-copy Arrow loading and vectorized filtering for non-fused paths and non-BPE fast tokenizers.
4. **2-TU C99 zero-copy multi-chunk `THM-G4-FIFO` BFD packer & parallel Arrow IPC writer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Hierarchical successor bitmap with FIFO residual buckets across pthreads directly over multi-chunk tokenized Arrow arrays (no `combine_chunks()`), preserving exact TRL `_pack_bfd` FIFO tie-breaking (`THM-G4-FIFO`) for bit-exact `batch_digests`, plus 8-shard parallel Arrow IPC stream writing and automatic TRL fallback.

## Result

Official `scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats + 1 discarded warm-up per side, CPU-only 16-vCPU Intel Xeon Platinum 8488C host on 16 pinned CPUs `0-15`, `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `2640.2` rows/s (median clock `37.876s`, launch `45.9s`, `471.667` CPU-s)
- **Head (`08900a761f8e`)**: `117508.8` rows/s (median clock `0.851s`, launch `8.9s`, warm-up `0.855s` clock / `8.8s` launch, `8.587` CPU-s)
- **Speedup**: **44.5076x (+4350.76%)**, saving **37.0s** in the clock and **37.0s** from launch to exit; all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211`) across all `22199` packed rows and `90590358` tokens (`batch_digests` match on every repeat).
- **Median stages (`base-3` -> `head-1`)**: `load` `2.301s -> 0.301s`, `tokenize` `27.229s` + `filter` `7.088s` -> `0.454s`, `pack` `0.957s -> 0.019s`, `write` `0.292s -> 0.073s`.

Artifacts: [`result.json`](artifacts/qwen3-4b-data-processing-cpu16/result.json), [`base-3-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/base-3-launch.log), [`head-1-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/head-1-launch.log).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

CPU-only on 16 pinned CPUs (0 GPUs used; `gpus: 1` and `hardware: "H200"` set per manifest schema for x86_64 rerun) with `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` min cold budget; `~0.2` min cached).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

- Fused C99 Parquet+BPE supports plain/dictionary Snappy/uncompressed `BYTE_ARRAY` columns for supported ByteLevel BPE tokenizers (GPT-4/Qwen, Llama-3, Tekken), falling back automatically per-document or per-file/tokenizer to PyArrow/HF.
- Native C99 `THM-G4-FIFO` BFD packing handles fixed-width non-bool primitive list columns without child nulls, falling back automatically to TRL `_pack_bfd` on unsupported schemas, >2 GiB/int32-overflow inputs, or absent `gcc`/`cc` (lazy compilation only into executable cache roots).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-13
