# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-nemotron-ssd
- Writeup: https://huggingface.co/spaces/abayb/halo-opt-nemotron

## What changed and why

Our main competition submission is [Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini) (`ft-inkling`, `ft-inkling-kernelforge`); this `opt-nemotron` entry is a companion optimization submission produced alongside that primary work using the same Halo stack and formal verification discipline.

1. **`THM-G1` rank-consensus selective GC (`nemotron_h_selective_gc.py`, `nemotron_h.py`, `HALO_NEMOTRON_H_SELECTIVE_GC=1`):** Suffix-lifetime activation-budget DP synchronized via `WORLD MIN` `all_reduce` + 95% `WORLD MAX` ratchet trades unused B200 VRAM (`40.1 -> 61.8 GiB`) for recompute savings with zero collective divergence.
2. **Fused zero-spill `chunked_head_logprobs` (`halo/kernels/head_logprobs.py`, `HALO_FUSED_CHUNKED_HEAD_LOGPROBS=1`):** `THM-D3/D7` overflow-free odd FP32 `tanh`/`sech^2`/`expm1`, online softmax, and atomic-free backward without materializing full-vocab softmax tensors.
3. **Zero-spill Triton Mamba-2 SSD (`halo/kernels/triton_mamba2_ssd.py`, `HALO_MAMBA2_SSD=1`):** TwoSum decay, 2-slice Ozaki FP32 tensor-core GEMMs, packed `seq_idx` isolation, formal-audit `BUG-5` `0.0 * (-inf)` NaN select guards, WGMMA/`tcgen05` `BN_BWD=64` tile unlock, and spill-eradicated split backward.
4. **Fused Nemotron-H & GRPO kernels:** `THM-A9` zero-transpose `causal_conv1d + SiLU`, gated RMSNorm, `ReLU^2`, router GEMM + EP top-k, `selective_logprobs`, `grpo_score_centering`, and multi-tensor `grad_norm`.

## Result

Official 8x NVIDIA B200 `compare.py run nemotron-3.5-lightning-offline-grpo-ep8` (`blackwell-1.3.0`, 100 steps, 3 repeats + 1 warm-up/side, `seed: 42`, base `2e91de0e3aab` vs head `caf6eae4e075`):

- **Throughput (`seq 6k, batch 8`):** `3.31 -> 6.06 samples/s/GPU` (**`1.8285x`**, **`+82.85%`** outside noise).
- **Memory & startup:** Peak alloc `40.1 -> 61.8 GiB`; time to step 1 `77.0 / 77.3 s`; time to window `87.3 / 84.7 s`.
- **Checks:** ALL PASS (`finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`); step-1 grad norm `0.5 / 0.5`; update record `378 / 378` exact match. Artifacts: `competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

8x B200 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), `scripts/benchmarks/reference/configs/nemotron-3.5-lightning-offline-grpo-ep8.yaml` (`5` min budget).

## What it builds on

- Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, and HuggingFace Transformers; no external third-party code.
- Companion optimization submission built on our main `ft-inkling` submission ([Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini), branch `ft-inkling-kernelforge`).

## Limits

Triton Mamba-2 SSD supports CUDA `bf16`/`fp16`/`fp32` with `chunk_size` in `{64, 128}`, `head_dim`/`state_size` in `{16, 32, 64, 128}`, and `heads_per_group <= 32`, falling back cleanly to Halo's eager path otherwise. Selective GC adapts dynamically to available GPU VRAM headroom.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-14
