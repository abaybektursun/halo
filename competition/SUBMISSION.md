# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-gemma-cpu
- Writeup: https://huggingface.co/spaces/abayb/halo-opt-gemma

## What changed and why

Our main competition submission is [Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini) (`ft-inkling`, `ft-inkling-kernelforge`); this `opt-gemma` entry is a companion optimization submission produced alongside that primary work using the same Halo stack and verification discipline.

1. **Overlapped 16-TU cold compile & 262k THP tables (`bpe_encoder.py`, `prepare_dataset_tool.py`):** Compiles 13 BPE + 3 BFD GCC AVX-512/AES-NI TUs concurrently with startup, builds 16-thread THP tables (`262,144` vocab / `514,906` merges), and runtime-proves SentencePiece + ASCII alpha-isolation invariants after `ST_NOEXEC`/`ST_RDONLY` checks.
2. **Fused C99 Snappy Parquet + Gemma 4 Metaspace BPE (`bpe_encoder.c`, `tokenization.py`):** 16-pthread Snappy decompression into exact Metaspace BPE (`' ' <-> '▁'`, `<0x00>..<0xFF>` fallback, `divmod(k, 31)` runs, `>▁</` handling, proved ASCII alpha-isolation AVX-512VL splitting, 512 KB Bloom filter, THP + 8 MB L3 caches, inline filtering; PyArrow fallback in `loading.py`, `coordinated_map.py`).
3. **C99 `THM-G4-FIFO` BFD packer + Arrow IPC V5 writer (`bfd_packer.py`, `is_bfd_fifo.c`):** Preserves exact TRL `_pack_bfd` FIFO tie-breaking (`THM-G4-FIFO`, `pack` `1.084s -> 0.021s`) and streams to 16 Arrow shards (`write` `0.391s -> 0.016s`). Overall `66.23x` speedup comes from C99/AVX-512 systems engineering.

## Result

Official `compare.py run gemma4-26b-a4b-data-processing-cpu16` (16 pinned CPUs, 3 repeats + 1 warm-up/side, `FineWeb-Edu` `sample-10BT`, `100000` rows, base `2e91de0e3aab` vs head `797513e54cee`):

- **Whole sample:** `2644.2 -> 175131.3 rows/s` (**`66.2312x`**, **`+6523.12%`**; clock `37.818s -> 0.571s`, launch `47.4s -> 10.0s`, warm-up `9.8s` / ratio `0.97`, `410.917 -> 6.834` CPU-s).
- **Stages:** `load` `4.111 -> 0.255s`, `tok+filter` `25.135+7.084 -> 0.279s`, `pack` `1.084 -> 0.021s`, `write` `0.391 -> 0.016s`.
- **Parity:** PASS (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`); bit-exact `content_sha256` `b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1` (`22159` rows, `90458604` tokens). Artifacts: `competition/artifacts/gemma4-26b-a4b-data-processing-cpu16/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

CPU-only on 16 pinned CPUs (`0` GPUs; `gpus: 1`, `hardware: "H200"` per schema), `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` min cold budget).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)
- Companion optimization submission built on our main `ft-inkling` submission ([Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini), branch `ft-inkling-kernelforge`).

## Limits

Fused C99 Parquet+BPE supports Snappy/uncompressed `BYTE_ARRAY` columns for supported ByteLevel/Metaspace BPE tokenizers, falling back automatically to PyArrow/HF. C99 `THM-G4-FIFO` BFD handles non-null fixed-width list columns, falling back to TRL `_pack_bfd` otherwise.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-14
