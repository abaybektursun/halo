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

1. **Overlapped 13-TU parallel cold compilation & direct `tokenizer.json` mmap (`halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Replaces `<immintrin.h>` with zero-header GCC AVX-512/AES-NI builtins and compiles across 13 parallel TUs (overlapped with `tokenizer.json` header loading, 16-thread parallel merges parsing over 514,906 merges / 262,144 vocab, runtime invariant verification, and parallel canonical vocab filtering) after `ST_NOEXEC`/`ST_RDONLY` cache-root pre-checks.
2. **Fused C99 Snappy Parquet + Gemma 4 Metaspace BPE (`halo/data/pipeline/bpe_encoder.c`, `halo/data/pipeline/bpe_encoder.py`, `halo/data/preprocessed/tokenization.py`)**: Decompresses Snappy Parquet pages directly into L3-hot thread-local buffers across 16 pthreads with parallel tail sub-page splitting, and runs bit-exact Gemma 4 SentencePiece/Metaspace BPE (`Replace(" " -> "▁")` lossless bijection to raw `' '` keys, `<0x00>..<0xFF>` byte fallback, O(1) BMP/non-BMP single-codepoint LUTs, runtime-proved `divmod(k, 31)` space/newline/tab run compression, exact `>▁</` cross-metaspace handling, `LeftmostLongest` added-token trie, inline 16B `VocabSlot` table, 64 KB ASCII pair LUTs, 512 KB L2 merge Bloom filter, 1 MB L2 2-way word cache, ASCII-first AVX-512VL scanning for pure-ASCII and mixed-UTF-8 spans, exact non-monotonic stack/min-heap BPE merging, zero-copy Arrow chunk handoff, and inline rejection filtering). Preserves ByteLevel BPE support (Qwen, Llama-3, Tekken).
3. **Direct PyArrow load & vectorized Arrow filter fallback (`halo/data/sources/loading.py`, `halo/data/pipeline/coordinated_map.py`)**: Zero-copy Arrow loading and vectorized filtering for non-fused paths.
4. **2-TU C99 zero-copy multi-chunk `THM-G4-FIFO` BFD packer & parallel Arrow IPC writer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.c`, `halo/data/preprocessed/prepare_dataset_tool.py`)**: Hierarchical successor bitmap with FIFO residual buckets across pthreads directly over multi-chunk Arrow arrays, preserving exact TRL `_pack_bfd` FIFO tie-breaking (`THM-G4-FIFO`), plus 8-shard parallel Arrow IPC stream writing and automatic TRL fallback.

## Result

Official `scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats + 1 discarded warm-up per side, 16 pinned CPUs `0-15`, `HuggingFaceFW/fineweb-edu` `sample-10BT`, `100000` input rows):

- **Baseline (`2e91de0e3aab`)**: `2725.4` rows/s (median clock `36.692s`, launch `46.0s`, `404.496` CPU-s)
- **Head (`d357d15bd49c`)**: `97087.4` rows/s (median clock `1.030s`, launch `10.2s`, warm-up `1.015s` clock / `10.1s` launch, `11.154` CPU-s)
- **Speedup**: **35.6233x (+3462.33%)**, saving **35.7s** in the clock and **35.8s** from launch to exit; all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1`) across all `22159` packed rows and `90458604` tokens (`batch_digests` match on every repeat).
- **Median stages (`base-2` -> `head-3`)**: `load` `4.035s -> 0.412s`, `tokenize` `24.339s` + `filter` `6.941s` -> `0.501s`, `pack` `0.993s -> 0.019s`, `write` `0.370s -> 0.094s`.

Artifacts: [`result.json`](artifacts/gemma4-26b-a4b-data-processing-cpu16/result.json), [`base-2-launch.log`](artifacts/gemma4-26b-a4b-data-processing-cpu16/base-2-launch.log), [`head-3-launch.log`](artifacts/gemma4-26b-a4b-data-processing-cpu16/head-3-launch.log).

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
