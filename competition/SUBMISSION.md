# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-nemotron-ssd

## What changed and why

Replaces Halo's eager FP32 Mamba-2 SSD fallback (`_grouped_chunk_scan` and per-document `_scan_documents`) on CUDA with a segment-aware Triton Mamba-2 SSD implementation (`halo/kernels/triton_mamba2_ssd.py`, wired into `halo/models/families/nemotron_h.py` under `HALO_MAMBA2_SSD=1` with `warm_nemotron_ssd` registration). Preserves accuracy via TwoSum `(hi, lo)` decay accumulation and 2-slice prescaled Ozaki `fp32` tensor-core GEMMs, splits backward across `_k6a_chunk_bwd_dx_da`, `_k6c_chunk_bwd_db`, and `_k6b_chunk_bwd_dc` to avoid register spills and Hopper shared-memory limits, and isolates packed documents natively via `seq_idx` or `position_ids` without host synchronization.

## Result

End-to-end 8-GPU `compare.py` `tokens/s` is pending full multi-GPU run (`baseline: null`, `value: null`, `points: []` in `competition/submission.yaml`). Measured on Modal H100 (`torch=2.11.0+cu130`, `transformers=5.24.1`):

- Lightning Mamba-2 SSD (`H=64, G=8, P=64, N=128, C=128`, bf16 fwd+bwd) vs Halo eager `_grouped_chunk_scan`: `S=1024` `2.949 -> 1.381 ms` (`2.14x` single) / `4.044 -> 1.613 ms` (`2.51x` packed); `S=2048` `4.592 -> 1.980 ms` (`2.32x`) / `6.694 -> 2.233 ms` (`3.00x` packed); `S=4096` `8.255 -> 3.608 ms` (`2.29x`) / `12.630 -> 3.790 ms` (`3.33x` packed); `S=8192` `15.828 -> 6.902 ms` (`2.29x`) / `24.013 -> 7.234 ms` (`3.32x` packed); `S=16384` `31.805 -> 13.482 ms` (`2.36x`) / `13.930 ms` packed; `S=32768` `64.467 -> 26.387 ms` (`2.44x`) / `26.976 ms` packed.
- Full `NemotronHBlock` fwd+bwd (reentrant GC): single-doc `1.55x..1.70x` across `S=1024..32768` (`142.115 -> 83.634 ms` at `32k`); packed `1.52x..1.80x` across `S=1024..8192` (`62.547 ms` at `16k`, `123.537 ms` at `32k`).
- Accuracy & suite checks: `914` CPU tests (`4140` subtests, `25` skipped) passed; all `18` parity cases and both Super-VL and Lightning block checks passed (`<=5.27e-6` fwd and `<=3.41e-6` grads vs pure fp64 oracle, `0.000` GC diff, packed isolation `<=5.15e-3`, finite LoRA grads).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

Requires 8 `H100` GPUs on one node (`nemotron-3.5-lightning-sft-ep8`, `seed: 42`, `repeats: 5`).

## What it builds on

Nothing beyond Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, and HuggingFace Transformers.

## Limits

End-to-end 8-GPU `nemotron-3.5-lightning-sft-ep8` benchmark has not yet been executed (`baseline: null`, `value: null`). Triton SSD supports CUDA `bf16`/`fp16`/`fp32` with `chunk_size` in `{64, 128}`, `head_dim`/`state_size` in `{16, 32, 64, 128}`, and `heads_per_group <= 32`, falling back eagerly otherwise. Under synthetic `in_proj.weight.mul_(50.0)` in `fp32` (`tests/gpu/kernels/test_nemotron_mamba_mixer.py`), upstream's single-precision `torch.cumsum` drifts `4.14e-3` vs pure `fp64` while Triton TwoSum stays within `3.88e-6`.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
