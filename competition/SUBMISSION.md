# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-inkling-triton
- Writeup: https://huggingface.co/spaces/abayb/halo-opt-inkling

## What changed and why

Our main competition submission is [Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini) (`ft-inkling`, `ft-inkling-kernelforge`); this `opt-inkling` entry is the companion optimization track packaging the SFT Triton stack and selective checkpointing DP verified under Halo's 12-point H200 sweep.

1. **Zero-sync `SoftcapLinearCE` (`halo/kernels/softcap_linear_ce.py`):** Chunked active-row predicated GEMMs with `THM-B9` FP32 outer-tile promotion, `THM-D3/D7` `sech^2 = 4e/(1+e)^2` + SFU `exp2`, and `M_chunk` clamping (`0 B` spill), removing full-vocab logit HBM.
2. **Fused Inkling-2 Triton stack (`block_attn_residual.py`, `message_gate.py`, `inkling2_relative_flex.py`, `inkling2_sink_transpose.py`, `inkling2_l2clip_norms.py`, `inkling2_moe_fused_swiglu.py`, `inkling2_topk_router.py`, `inkling2_gated_out_proj.py`, `short_conv.py`, `grouped_mm.py`, `grad_norm.py`, `peft_lora_addmm.py`):** Register-resident BAR v2, fused MessageGate, SM90 FlexAttention, fused MoE SwiGLU/router/out-proj, PEFT LoRA `addmm`, 1-pass ShortConv bwd, and single-pass L2 grad clip.
3. **Calibrated `THM-G1` selective GC (`halo/models/families/inkling2_selective_gc.py`):** Step-1-probed suffix-freeing HBM DP with `expandable_segments` calibration and 96% backoff uncheckpoints up to 48/48 calls while holding peak HBM `<= 121.6 GiB`.

## Result

Official `compare.py run inkling2-mini-sft-lora-1gpu` on 1x H200 (`hopper-1.3.0`, 25 steps, 3 repeats, `seed: 42`, base `2e91de0e3aab` vs head `b53e4cf691ad`, 87 launches):

- **Geomean (9/9 matched points outside noise):** `2,451.4 -> 5,363.5 tokens/s/GPU` (**`2.1879x`**, **`+118.79%`**)
- `seq 1k` b1 / b16: `1,179.3 -> 1,969.1` (`1.670x`) | `2,706.3 -> 8,039.9` (`2.971x`)
- `seq 2k` b1 / b8: `2,211.9 -> 3,977.4` (`1.798x`) | `2,872.5 -> 7,274.3` (`2.532x`)
- `seq 4k` b1 / b5: `2,681.6 -> 6,296.7` (`2.348x`) | `2,901.4 -> 6,625.8` (`2.284x`, `136.6 -> 119.4 GiB`)
- `seq 8k` b1 / b2: `2,748.9 -> 6,288.1` (`2.287x`) | `2,816.6 -> 6,049.5` (`2.148x`)
- `seq 16k` b1 (max): `2,617.2 -> 5,052.6` (`1.931x`) | `seq 32k` b1 (max): Base OOM -> **`3,731.9`** (`111.4 GiB`)
- **Checks:** PASS on all 7 `judging.py` checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`); `240/240` params match. Artifacts: `competition/artifacts/inkling2-mini-sft-lora-1gpu/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

1x H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml` (`2` min budget).

## What it builds on

- Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`); no external third-party code.
- Companion optimization submission built on our main `ft-inkling` submission ([Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini), branch `ft-inkling-kernelforge`).

## Limits

`seq 32k, batch 1` fits on head (`111.4 GiB`, `3,731.9` tokens/s/GPU) while OOMing on base, so it sits outside the 9-point geomean. Multi-GPU `inkling2-small-sft-lora-ep4` was not swept with `compare.py`.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-14
