# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-mistral-cpu
- Writeup: https://huggingface.co/spaces/abayb/halo-opt-mistral

## What changed and why

Our main competition submission is [Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini) (`ft-inkling`, `ft-inkling-kernelforge`); this `opt-mistral` entry is a companion optimization submission produced alongside that primary work using the same Halo stack and verification discipline.

1. **Overlapped 16-TU cold compile (`bpe_encoder.py`, `prepare_dataset_tool.py`):** Compiles 13 BPE + 3 BFD GCC AVX-512/AES-NI TUs concurrently with startup and builds 16-thread THP `VocabMap`/`MergeSlot` tables after `ST_NOEXEC`/`ST_RDONLY` checks.
2. **Fused C99 Snappy Parquet + Tekken ByteLevel BPE (`bpe_encoder.c`, `tokenization.py`):** 16-pthread Snappy decompression into exact Tekken/Qwen/Llama-3 pre-tokenization (AVX-512VL ASCII fast paths + Unicode tables), 256 KB Bloom filter, THP 2-way + 8 MB L3 word caches, non-monotonic BPE merging, zero-copy Arrow handoff, and inline filtering (PyArrow fallback in `loading.py`, `coordinated_map.py`).
3. **C99 `THM-G4-FIFO` BFD packer + Arrow IPC V5 writer (`bfd_packer.py`, `is_bfd_fifo.c`):** Preserves exact TRL `_pack_bfd` FIFO tie-breaking (`THM-G4-FIFO`, `pack` `0.992s -> 0.021s`) and streams directly to 16 Arrow shards (`write` `0.264s -> 0.017s`). Overall `59.96x` speedup comes from C99/AVX-512 systems engineering.

## Result

Official `compare.py run mistral-small-4-data-processing-cpu16` (16 pinned CPUs, 3 repeats + 1 warm-up/side, `FineWeb-Edu` `sample-10BT`, `100000` rows, base `2e91de0e3aab` vs head `2ccd149ebaf8`):

- **Whole sample:** `3077.0 -> 184501.8 rows/s` (**`59.9613x`**, **`+5896.13%`**; clock `32.499s -> 0.542s`, launch `40.8s -> 8.8s`, warm-up `8.8s` / ratio `1.05`, `407.244 -> 6.750` CPU-s).
- **Stages:** `load` `2.776 -> 0.213s`, `tok+filter` `21.477+6.980 -> 0.291s`, `pack` `0.992 -> 0.021s`, `write` `0.264 -> 0.017s`.
- **Parity:** PASS (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`); bit-exact `content_sha256` `89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6` (`22345` rows, `91192682` tokens). Artifacts: `competition/artifacts/mistral-small-4-data-processing-cpu16/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

CPU-only on 16 pinned CPUs (`0` GPUs; `gpus: 1`, `hardware: "H200"` per schema), `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`1.5` min cold budget).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)
- Companion optimization submission built on our main `ft-inkling` submission ([Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini), branch `ft-inkling-kernelforge`).

## Limits

Fused C99 Parquet+BPE supports Snappy/uncompressed `BYTE_ARRAY` columns for supported ByteLevel BPE tokenizers (Tekken, GPT-4/Qwen, Llama-3), falling back automatically to PyArrow/HF. C99 `THM-G4-FIFO` BFD handles non-null fixed-width list columns, falling back to TRL `_pack_bfd` otherwise.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-14
