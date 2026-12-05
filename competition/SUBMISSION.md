# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-inkling-triton

## What changed and why

Adds a modular Triton and MoE optimization stack for `thinkingmachines/Inkling-2-Mini` SFT:
(1) `halo/kernels/softcap_linear_ce.py` — zero-sync chunked Triton `SoftcapLinearCE` with compacted active-row predicated forward/backward GEMMs skipping masked `ignore_index` rows;
(2) `halo/kernels/block_attn_residual.py` — register-resident softmax + fused backward for `BlockAttnRes` / `MessageAttnRes`;
(3) `halo/kernels/message_gate.py` — fused dual unweighted RMSNorm + concat, cached gate weight GEMM, and fp32 tanh gate mix;
(4) `halo/kernels/fused_glu.py`, `halo/models/attention/inkling2_relative_flex.py`, and `halo/kernels/short_conv.py` / `halo/models/families/inkling2.py` — packed `SoftcappedSwiGLUCombine`, batched + SM89-compact `FlexAttention`, and zero-sync Triton `ShortConvolution` / `DynamicShortConvolution` forward+backward with cached frozen `w_lag` and 1-pass frozen-weight backward;
(5) `halo/kernels/grouped_mm.py`, `halo/distributed/expert_parallel/moe_layer/compute.py`, and `halo/kernels/grad_norm.py` / `halo/trainers/parallelism/grad_clipping.py` — conditional backward tensor saving (`mat_a if ctx.needs_input_grad[1] else None`) avoiding expert activation saves under frozen LoRA, SM89 Triton grouped GEMM, and single-pass multi-tensor Triton L2 grad clip;
(6) `halo/models/families/inkling2_selective_gc.py` — Step-1-probed per-call selective activation checkpointing (`THM-G1`) skipping suffix recompute within a safe HBM headroom budget on single-rank `Inkling2Loop` runs.

## Result

Measured on 1x NVIDIA `H200` (`141 GiB`, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`) using the official reference benchmark `compare.py run inkling2-mini-sft-lora-1gpu` (`scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`, `HuggingFaceH4/ultrachat_200k` `train_sft`, 25 steps, 3 interleaved repeats per side, seed 42, base `2e91de0e3aab1387d608845ecc3ec119c7924775` vs head `caaac702769a90a36fa258f8cd55419eddef3995`, 87 launches):

- **Headline geometric mean (9 matched points, all outside noise):** **2,432.5 -> 4,344.1 tokens/s/GPU (`1.7858x`, `+78.58%`)**
- **Per-point throughput & peak allocated HBM (`base -> head`):**
  - `seq 1k, batch 1`: `1,152.8 -> 1,871.0` tokens/s/GPU, `53.6 -> 64.0 GiB`
  - `seq 1k, largest batch that fits (16)`: `2,697.6 -> 6,019.5` tokens/s/GPU, `119.2 -> 106.4 GiB`
  - `seq 2k, batch 1`: `2,155.0 -> 3,565.2` tokens/s/GPU, `58.0 -> 78.7 GiB`
  - `seq 2k, largest batch that fits (8)`: `2,865.2 -> 5,536.8` tokens/s/GPU, `119.2 -> 106.4 GiB`
  - `seq 4k, batch 1`: `2,668.3 -> 5,204.7` tokens/s/GPU, `66.7 -> 107.2 GiB`
  - `seq 4k, largest batch that fits (5)`: `2,897.0 -> 5,162.5` tokens/s/GPU, `136.6 -> 108.3 GiB`
  - `seq 8k, batch 1`: `2,739.1 -> 4,801.2` tokens/s/GPU, `84.2 -> 112.9 GiB`
  - `seq 8k, largest batch that fits (2)`: `2,811.3 -> 4,718.8` tokens/s/GPU, `119.2 -> 106.4 GiB`
  - `seq 16k, batch 1` (and `largest batch that fits (1)`): `2,609.3 -> 4,070.9` tokens/s/GPU, `119.2 -> 106.3 GiB`
  - `seq 32k, batch 1` (and `largest batch that fits (1)`): Base OOM vs head **`3,213.5` tokens/s/GPU (`103.4 GiB`)**
- **Judging checks (`judging.py` PASS):** `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` passed on every repeat; `stepped_parameters` `240/240` matched base repeat 1 on every matched point (`competition/artifacts/inkling2-mini-sft-lora-1gpu/result.json`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Single H200 GPU run on `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml` (~2 minutes per launch; `compare.py run` artifacts stored in `competition/artifacts/inkling2-mini-sft-lora-1gpu/`).

## What it builds on

Nothing.

## Limits

`seq 32k, batch 1` fits on head (`103.4 GiB`, `3,213.5` tokens/s/GPU) while OOMing on base, so `32k` sits outside the 9-point geometric mean (`points_fit_on_head_only`). Multi-GPU `inkling2-small-sft-lora-ep4` was not measured with `compare.py`. `run.minutes` (`2`) is derived from the measured `4096x1` launch wall time inside `compare.py run` (`78.6 s` head / `97.9 s` base).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
