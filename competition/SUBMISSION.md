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

Replaced TRL's per-batch Python segment-tree BFD packing loop in `halo/data/pipeline/coordinated_map.py` with a zero-copy PyArrow C++17 `IS-BFD-FIFO` sequence packer (`halo/data/pipeline/bfd_packer.py` and `halo/data/pipeline/is_bfd_fifo.cpp`). Reading PyArrow list offset and value buffers directly in C++ eliminates Python list boxing and multi-worker dataset pickling, while intrusive FIFO queues over a 64-ary hierarchical successor bitmap preserve TRL's exact tie-breaking and bin assignment bit-for-bit across single-threaded, multi-threaded, and overflow modes (`bfd`, `bfd_split`), with an automatic TRL fallback when `g++` or compatible buffer types are unavailable.

## Result

Pending official `compare.py run qwen3-4b-data-processing-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775` measurement (Milestone 1 correctness and convention push).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

1 GPU nominal field in manifest for CPU preparation row (runs CPU-only on 16 pinned CPUs using `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`).

## What it builds on

- TRL `_pack_bfd` specification (HuggingFace TRL 1.14.2)

## Limits

Native C++ acceleration handles `ListArray` and `LargeListArray` columns with fixed-width non-boolean primitive elements and no child nulls; unsupported columns or environments without `g++` fall back automatically to TRL `_pack_bfd`. Compilation uses `TMPDIR` only, never modifying interpreter or checkout directories.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
