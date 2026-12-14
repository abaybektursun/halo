# Submission

<!-- One page at most. Keep in step with submission.yaml; state no number not in the manifest. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-gemma-cpu

## What changed and why

1. **Early overlapped 16-TU cold compilation & parallel THP tables (`halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Starts 13-TU BPE + 3-TU BFD zero-header GCC AVX-512/AES-NI cold compilation concurrently with `PartialState`/`AutoConfig` and `tokenizer.json` mmap loading, builds THP `VocabMap`/`MergeSlot` tables across 16 threads (262,144 vocab / 514,906 merges), proves SP + ASCII alpha-isolation invariants, and filters canonical vocab entries in parallel after `ST_NOEXEC`/`ST_RDONLY` pre-checks.
2. **Fused C99 Snappy Parquet + Gemma 4 Metaspace BPE (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Decompresses Snappy Parquet pages into L3-hot buffers across 16 pthreads with parallel tail sub-page splitting, running bit-exact Gemma 4 Metaspace BPE (`" "->"▁"` bijection, `<0x00>..<0xFF>` byte fallback, O(1) BMP/non-BMP LUTs, `divmod(k, 31)` space/newline/tab runs, `>▁</` cross-MS handling, proved ASCII alpha-isolation AVX-512VL word splitting, `LeftmostLongest` trie, inline 16B `VocabSlot`, 64 KB ASCII pair LUTs, 512 KB Bloom filter, THP 2-way word cache + 8 MB lock-free L3 cache, THP output arenas, non-monotonic stack/min-heap BPE, and inline filtering). Preserves Qwen/Llama-3/Tekken ByteLevel support.
3. **Direct PyArrow load & vectorized Arrow filter fallback (`halo/data/sources/loading.py`, `halo/data/pipeline/coordinated_map.py`)**: Zero-copy Arrow loading and vectorized filtering for non-fused paths.
4. **3-TU C99 multi-chunk `THM-G4-FIFO` BFD packer fused with direct Arrow IPC V5 streaming (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Hierarchical successor bitmap with FIFO residual buckets across pthreads directly over multi-chunk Arrow arrays preserving exact TRL `_pack_bfd` FIFO tie-breaking (`THM-G4-FIFO`), fused with 16-thread direct Arrow IPC V5 shard streaming (zero intermediate packed RAM buffer) and automatic TRL fallback.

## Result

Official `scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats + 1 discarded warm-up per side, 16 pinned CPUs `0-15`, `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `2644.2` rows/s (median clock `37.818s`, launch `47.4s`, `410.917` CPU-s)
- **Head (`797513e54cee`)**: `175131.3` rows/s (median clock `0.571s`, launch `10.0s`, warm-up `0.557s` clock / `9.8s` launch, `6.834` CPU-s)
- **Speedup**: **66.2312x (+6523.12%)**, saving **37.2s** in the clock and **37.4s** from launch to exit; all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1`) across all `22159` packed rows and `90458604` tokens (`batch_digests` match on every repeat).
- **Median stages (`base-3` -> `head-2`)**: `load` `4.111s -> 0.255s`, `tokenize` `25.135s` + `filter` `7.084s` -> `0.279s`, `pack` `1.084s -> 0.021s`, `write` `0.391s -> 0.016s`.

Artifacts: [`result.json`](artifacts/gemma4-26b-a4b-data-processing-cpu16/result.json), [`base-3-launch.log`](artifacts/gemma4-26b-a4b-data-processing-cpu16/base-3-launch.log), [`head-2-launch.log`](artifacts/gemma4-26b-a4b-data-processing-cpu16/head-2-launch.log).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

CPU-only on 16 pinned CPUs (0 GPUs used; `gpus: 1` and `hardware: "H200"` set per manifest schema for x86_64 rerun) with `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` min cold budget; `~0.2` min cached).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

- Fused C99 Parquet+BPE supports plain/dictionary Snappy/uncompressed `BYTE_ARRAY` columns for supported ByteLevel and Metaspace BPE tokenizers, falling back automatically per-document or per-file/tokenizer to PyArrow/HF.
- Native C99 `THM-G4-FIFO` BFD packing handles fixed-width non-bool primitive list columns without child nulls, falling back automatically to TRL `_pack_bfd` on unsupported schemas, >2 GiB/int32-overflow inputs, or absent `gcc`/`cc` (lazy compilation only into exec-capable cache roots).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-14
