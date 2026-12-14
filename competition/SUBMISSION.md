# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-meta-glimmer
- Writeup: https://huggingface.co/spaces/abayb/halo-opt-meta

## What changed and why

Our main competition submission is [Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini) (`ft-inkling`, `ft-inkling-kernelforge`); this `opt-meta` entry is a companion optimization submission produced alongside that primary work using the same Halo stack and formal verification discipline.

1. **Zero-sync `SoftcapLinearCE` (`halo/kernels/softcap_linear_ce.py`):** Pairs Hopper cuBLAS WGMMA `fwd_u`/`dh` GEMMs with a persistent-CTA FP32 `tanh` softcap + online softmax + `sech^2 = 4e/(1+e)^2` backward kernel (`THM-D3/D7`, `THM-B9` fallback, SFU `exp2`, L2 hints), eliminating `[B*S, 202048]` FP32 logit materialization.
2. **Zero-saved-activation `4x-Philox` + cuBLAS LoRA (`fused_lora.py`, `muse_glimmer_lora.py`):** Fuses shared-input QKV/GateUp and O/Down frozen-base LoRA via cuBLAS `mm`/`addmm_` and vectorized `tl.rand4x` Philox dropout recomputation.
3. **Calibrated `THM-G1` selective GC (`muse_glimmer_selective_gc.py`):** Suffix-freeing HBM DP with `expandable_segments` calibration and 96% backoff guard skips recompute on the safe suffix of decoder layers.
4. **Fused Triton ops & `AdamWBF16` (`muse_glimmer_rmsnorm.py`, `muse_glimmer_ops.py`, `grad_norm.py`, `adamw_bf16.py`, `tokenization.py`):** Fused RMSNorm (`BLOCK_D=2048`), QK-Norm+RoPE, SigmoidGate, GLU, `sm_90` multi-tensor `AdamWBF16` (`728 -> 3` launches/step), single-rank `grad_norm`, and Rayon tokenization.

## Result

Official `compare.py run muse-glimmer-30b-sft-lora-1gpu` on 1x H200 (`hopper-1.3.0`, 25 steps, 3 repeats, `seed: 42`, base `2e91de0e3aab` vs head `894476c87a78`):

- **Geomean (9/9 matched points outside noise):** `2,401.3 -> 3,919.0 tokens/s/GPU` (**`1.6321x`**, **`+63.21%`**)
- `seq 1k` b1 / b16: `1,822.4 -> 3,473.6` (`1.906x`) | `2,604.5 -> 3,821.6` (`1.467x`)
- `seq 2k` b1 / b8: `2,215.6 -> 4,554.9` (`2.056x`) | `2,585.0 -> 3,778.9` (`1.462x`)
- `seq 4k` b1 / b5: `2,429.2 -> 4,731.3` (`1.948x`) | `2,561.5 -> 3,626.6` (`1.416x`, `125.3 -> 121.4 GiB`)
- `seq 8k` b1 / b2: `2,498.6 -> 4,193.4` (`1.678x`) | `2,527.6 -> 3,689.0` (`1.459x`)
- `seq 16k` b1 (max): `2,484.6 -> 3,595.5` (`1.447x`) | `seq 32k` b1 (max): Base OOM -> **`3,237.3`** (`116.8 GiB`)
- **Checks:** PASS on all 7 `judging.py` checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`); `728/728` LoRA params match. Artifacts: `competition/artifacts/muse-glimmer-30b-sft-lora-1gpu/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

1x H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), `scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml` (`5` min budget).

## What it builds on

- Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`); no external third-party code.
- Companion optimization submission built on our main `ft-inkling` submission ([Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini), branch `ft-inkling-kernelforge`).

## Limits

Selective GC trades unused HBM headroom for speed under a 96% reserved-HBM backoff guard. The 8-GPU FSDP2 full-SFT row was not swept on this 1x H200 run; all kernels fall back cleanly for trainable base weights, hooks, or FSDP wrapping.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-14
