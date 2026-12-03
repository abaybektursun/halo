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

Adds a modular Triton and MoE optimization stack for `thinkingmachines/Inkling-2-Mini` and Halo's MoE runtime:
(1) `halo/kernels/softcap_linear_ce.py` — zero-sync chunked Triton `SoftcapLinearCE` with compacted active-row predicated forward/backward GEMMs skipping masked `ignore_index` rows;
(2) `halo/kernels/block_attn_residual.py` — register-resident softmax + fused backward for `BlockAttnRes` / `MessageAttnRes`;
(3) `halo/kernels/message_gate.py` — fused dual unweighted RMSNorm + concat, cached gate weight GEMM, and fp32 tanh gate mix;
(4) `halo/kernels/fused_glu.py`, `halo/models/attention/inkling2_relative_flex.py`, and `halo/kernels/short_conv.py` / `halo/models/families/inkling2.py` — packed `SoftcappedSwiGLUCombine`, batched + SM89-compact `FlexAttention`, and zero-sync Triton `ShortConvolution` / `DynamicShortConvolution` forward+backward with cached `seq_idx` document isolation;
(5) `halo/kernels/grouped_mm.py` and `halo/distributed/expert_parallel/moe_layer/compute.py` — conditional backward tensor saving (`mat_a if ctx.needs_input_grad[1] else None`) avoiding expert activation saves under frozen LoRA, plus zero-sync SM89 Triton grouped GEMM (`_triton_grouped_mm_nt` / `_triton_grouped_mm_wgrad`);
(6) `halo/kernels/lowp/dequant_triton.py`, `halo/kernels/grad_norm.py` / `halo/trainers/parallelism/grad_clipping.py`, and `halo/kernels/adapter_pack.py` / `halo/distributed/expert_parallel/moe_layer/expert_lora.py` / `halo/trainers/grpo/rollout/adapter_sync.py` — `BLOCK_K=128` bit-identical NVFP4/MXFP8 bank dequant (`K=1152`), single-pass multi-tensor Triton L2 grad clip, coalesced GPU adapter export, and opt-in (`HALO_ALLOW_INKLING2_LOOP_ADAPTER_SYNC=1`) vLLM adapter sync.

## Result

Measured on 1x NVIDIA `H200` (`141 GiB`, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`) using the official reference benchmark `compare.py run inkling2-mini-sft-lora-1gpu` (`scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`, `HuggingFaceH4/ultrachat_200k` `train_sft`, 25 steps, 3 interleaved repeats per side, seed 42, base `2e91de0e3aab1387d608845ecc3ec119c7924775` vs head `feaa30a25016c597084108cd699f20e979c3a014`, 87 launches):

- **Headline geometric mean (9 matched points, all outside noise):** **2,394.3 -> 3,701.5 tokens/s/GPU (`1.5460x`, `+54.60%`)**
- **Per-point throughput & peak allocated HBM (`base -> head`):**
  - `seq 1k, batch 1`: `1,013.9 -> 1,278.8` tokens/s/GPU, `53.6 -> 50.8 GiB`
  - `seq 1k, largest batch that fits (16)`: `2,697.6 -> 5,680.2` tokens/s/GPU, `119.2 -> 73.4 GiB`
  - `seq 2k, batch 1`: `2,133.5 -> 2,391.5` tokens/s/GPU, `58.0 -> 52.4 GiB`
  - `seq 2k, largest batch that fits (8)`: `2,863.3 -> 5,231.3` tokens/s/GPU, `119.2 -> 73.4 GiB`
  - `seq 4k, batch 1`: `2,667.6 -> 4,025.7` tokens/s/GPU, `66.7 -> 55.3 GiB`
  - `seq 4k, largest batch that fits (5)`: `2,891.1 -> 4,919.2` tokens/s/GPU, `136.6 -> 79.4 GiB`
  - `seq 8k, batch 1`: `2,738.8 -> 4,209.1` tokens/s/GPU, `84.2 -> 61.3 GiB`
  - `seq 8k, largest batch that fits (2)`: `2,809.1 -> 4,460.1` tokens/s/GPU, `119.2 -> 73.4 GiB`
  - `seq 16k, batch 1` (and `largest batch that fits (1)`): `2,608.5 -> 3,860.8` tokens/s/GPU, `119.2 -> 73.4 GiB`
  - `seq 32k, batch 1` (and `largest batch that fits (1)`): Base OOM vs head **`3,139.9` tokens/s/GPU (`97.5 GiB`)**
- **Judging checks (`judging.py` PASS):** `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` passed on every repeat; `stepped_parameters` `240/240` matched base repeat 1 on every matched point (`competition/artifacts/inkling2-mini-sft-lora-1gpu/result.json`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Single H200 GPU run on `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml` (`compare.py run` artifacts stored in `competition/artifacts/inkling2-mini-sft-lora-1gpu/`).

## What it builds on

Nothing.

## Limits

`seq 32k, batch 1` fits on head (`97.5 GiB`, `3,139.9` tokens/s/GPU) while OOMing on base, so `32k` sits outside the 9-point geometric mean (`points_fit_on_head_only`). Multi-GPU `inkling2-small-sft-lora-ep4` was not measured with `compare.py`. Standalone `compare.py measure --point 4096x1` was not timed outside `compare.py run`. `INKLING2_LOOP` vLLM adapter sync stays gated off by default unless `HALO_ALLOW_INKLING2_LOOP_ADAPTER_SYNC=1`.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
