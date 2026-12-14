# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-hf-bfd
- Writeup: https://huggingface.co/spaces/abayb/halo-opt-hf

## What changed and why

Our main competition submission is [Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini) (`ft-inkling`, `ft-inkling-kernelforge`); this `opt-hf` entry is a companion optimization submission produced alongside that primary work using the same Halo stack and verification discipline.

1. **Overlapped 16-TU cold compile (`bpe_encoder.py`, `prepare_dataset_tool.py`):** Compiles 13 BPE + 3 BFD GCC AVX-512/AES-NI TUs concurrently with startup and builds 16-thread THP vocab/merge tables after `ST_NOEXEC`/`ST_RDONLY` checks.
2. **Fused C99 Snappy Parquet + ByteLevel BPE (`bpe_encoder.c`, `tokenization.py`):** 16-pthread Snappy decompression into exact Qwen/GPT-4/Llama-3/Tekken pre-tokenization (AVX-512VL ASCII fast paths, UAX #15 NFC tables), 2-way THP + 8 MB L3 word caches, Bloom filter, zero-copy Arrow chunk handoff, and inline filtering (with PyArrow fallback in `loading.py`, `coordinated_map.py`).
3. **C99 `THM-G4-FIFO` BFD packer + Arrow IPC V5 writer (`bfd_packer.py`, `is_bfd_fifo.c`):** Preserves exact TRL `_pack_bfd` FIFO tie-breaking (`THM-G4-FIFO`, `pack` `0.915s -> 0.024s`) and streams directly to 16 Arrow shards (`write` `0.280s -> 0.017s`). Overall `70.75x` speedup comes from C99/AVX-512 systems engineering.

## Result

Official `compare.py run qwen3-4b-data-processing-cpu16` (16 pinned CPUs, 3 repeats + 1 warm-up/side, `FineWeb-Edu` `sample-10BT`, `100000` rows, base `2e91de0e3aab` vs head `69345290163a`):

- **Whole sample:** `2697.5 -> 190839.7 rows/s` (**`70.7481x`**, **`+6974.81%`**; clock `37.072s -> 0.524s`, launch `45.3s -> 8.4s`, warm-up `8.4s` / ratio `1.01`, `469.793 -> 6.616` CPU-s).
- **Stages:** `load` `2.282 -> 0.197s`, `tok+filter` `26.578+7.008 -> 0.287s`, `pack` `0.915 -> 0.024s`, `write` `0.280 -> 0.017s`.
- **Parity:** PASS (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`); bit-exact `content_sha256` `f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211` (`22199` rows, `90590358` tokens). Artifacts: `competition/artifacts/qwen3-4b-data-processing-cpu16/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

CPU-only on 16 pinned CPUs (`0` GPUs; `gpus: 1`, `hardware: "H200"` per schema), `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` min cold budget).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)
- Companion optimization submission built on our main `ft-inkling` submission ([Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini), branch `ft-inkling-kernelforge`).

## Limits

Fused C99 Parquet+BPE supports Snappy/uncompressed `BYTE_ARRAY` columns for supported ByteLevel BPE tokenizers, falling back automatically to PyArrow/HF. C99 `THM-G4-FIFO` BFD handles non-null fixed-width list columns, falling back to TRL `_pack_bfd` otherwise.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-14
