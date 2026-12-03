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

1. **Batched Rust fast text tokenization (`halo/data/pipeline/text_rows.py`, `halo/data/preprocessed/tokenization.py`)**: Replaced per-row `tokenizer(...)` Python calls and per-token `[1]` attention-mask Python lists with `build_text_batch_processor` (`batch_size=1000`), invoking `backend_tokenizer.encode_batch(..., add_special_tokens=False)` and building typed `list<int32>` / `list<int8>` PyArrow tables directly (with guards excluding `GigatokenTokenizerProxy` and slow/non-backend tokenizers, plus `split_special_tokens` handling).
2. **Vectorized Arrow rejection filtering (`halo/data/pipeline/coordinated_map.py`)**: Added a zero-boxing PyArrow/NumPy predicate (`_filter_valid_arrow_batch`, `batched=True`, `batch_size=10_000`) for `coordinated_filter(..., is_valid_example)` on integer-list `input_ids` and `attention_mask` columns while preserving dataset format, column projections, and cache keys.
3. **Zero-copy C++17 `IS-BFD-FIFO` sequence packer (`halo/data/pipeline/bfd_packer.py`, `halo/data/pipeline/is_bfd_fifo.cpp`)**: Replaced per-batch Python TRL BFD loops in `coordinated_pack` with a zero-copy PyArrow C++17 `IS-BFD-FIFO` packer using `std::thread` parallelism (respecting `os.sched_getaffinity`), intrusive FIFO queues over a 64-ary hierarchical successor bitmap (`O(D log_64 C)`), `TMPDIR`-only `.so` compilation via atomic rename, and automatic TRL `_pack_bfd` fallback.

## Result

Measured via official `scripts/benchmarks/reference/compare.py run qwen3-4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` (3 interleaved repeats per side + 1 discarded warm-up per side, CPU only on 16 pinned CPUs `0-15` over `HuggingFaceFW/fineweb-edu` `sample-10BT` 100k sample):

- **Baseline (`2e91de0e3aab`)**: `2650.2` rows/s (median clock `37.733s`, launch `45.7s`, `474.943` CPU-s)
- **Head (`9ef0eb7ffa1c`)**: `3855.6` rows/s (median clock `25.936s`, launch `36.1s`, warm-up `36.2s`, `304.349` CPU-s)
- **Speedup**: **1.4549x (+45.49%)**, saving **11.8s** in the clock and **9.6s** from launch to exit (`noise_margin = 0.0316`), all `judging.py` checks passed (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).
- **Bit-exactness**: Identical `content_sha256` (`f96a80787a9fa0b95ae2d88fb1ee81558235df3e703c5043fb928f9cd61f4211`) across all `22199` packed rows and `90590358` tokens (`batch_digests` match with zero differences).
- **Median stage breakdown (`base-3` -> `head-3`)**: `load` `2.287s -> 2.334s`, `tokenize` `27.336s -> 22.523s`, `filter` `6.890s -> 0.139s`, `pack` `0.927s -> 0.672s`, `write` `0.284s -> 0.250s`.

Artifacts in [`competition/artifacts/qwen3-4b-data-processing-cpu16/result.json`](artifacts/qwen3-4b-data-processing-cpu16/result.json), [`base-3-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/base-3-launch.log), and [`head-3-launch.log`](artifacts/qwen3-4b-data-processing-cpu16/head-3-launch.log).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Runs CPU-only on 16 pinned CPUs using `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` (`0.6` minutes per head launch; `gpus: 1` nominal manifest field).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

- Native C++ BFD packing handles `ListArray` and `LargeListArray` columns with fixed-width non-boolean primitive elements and no child nulls; unsupported schemas or absent `g++` fall back automatically to TRL `_pack_bfd`. Compilation uses `TMPDIR` only, never writing into the interpreter or checkout directory.
- Batched text tokenization requires a fast tokenizer (`is_fast=True` with `backend_tokenizer.encode_batch`) and excludes `GigatokenTokenizerProxy`.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
