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

Adds a modular zero-sync Triton and MoE stack for `thinkingmachines/Inkling-2-Mini` SFT:
(1) `halo/kernels/softcap_linear_ce.py` — `192E` Champion `op_softcap_ce` zero-sync chunked Triton `SoftcapLinearCE` with compacted active-row predicated GEMMs, `exp2` softmax, and `THM-B9` FP32 CUDA-core promotion;
(2) `halo/kernels/block_attn_residual.py` — BAR v2 register-resident softmax, 128-bit vectorized loads, and fused single-pass backward (`THM-D3/D7` spill-free tiling);
(3) `halo/kernels/message_gate.py` — K11-v3 fused dual RMSNorm + concat, cached frozen gate GEMM, and fp32 tanh gate mix;
(4) `halo/models/attention/inkling2_relative_flex.py`, `halo/kernels/inkling2_sink_transpose.py`, and `halo/kernels/inkling2_l2clip_norms.py` — SM90 batched `FlexAttention` with contiguous relbias, fused sink-transpose, and K20 BHSD L2-clip norms;
(5) `halo/kernels/inkling2_moe_fused_swiglu.py`, `inkling2_topk_router.py`, `ep_group_limited_topk.py`, `inkling2_gated_out_proj.py`, `short_conv.py`, `grouped_mm.py`, `grad_norm.py`, and `halo/models/families/peft_lora_addmm.py` — fused MoE SwiGLU/router/out-proj, PEFT LoRA `addmm` fusion, cached `w_lag` + 1-pass ShortConv bwd, conditional grouped GEMM saves, and single-pass L2 grad clip;
(6) `halo/models/families/inkling2_selective_gc.py` — calibrated Step-1-probed selective checkpointing (`THM-G1`) skipping suffix recompute within a safe HBM headroom budget.

## Result

Measured on 1x NVIDIA `H200` (`141 GiB`, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`) using the official reference benchmark `compare.py run inkling2-mini-sft-lora-1gpu` (`scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`, `HuggingFaceH4/ultrachat_200k` `train_sft`, 25 steps, 3 interleaved repeats per side, seed 42, base `2e91de0e3aab1387d608845ecc3ec119c7924775` vs head `b53e4cf691ad30a6c1834cd2c50bc90967deac00`, 87 launches):

- **Headline geometric mean (9 matched points, all outside noise):** **2,451.4 -> 5,363.5 tokens/s/GPU (`2.1879x`, `+118.79%`)**
- **Per-point throughput & peak allocated HBM (`base -> head`):**
  - `seq 1k, batch 1`: `1,179.3 -> 1,969.1` tokens/s/GPU (`1.670x`), `53.6 -> 62.0 GiB`
  - `seq 1k, largest batch that fits (16)`: `2,706.3 -> 8,039.9` tokens/s/GPU (`2.971x`), `119.2 -> 117.5 GiB`
  - `seq 2k, batch 1`: `2,211.9 -> 3,977.4` tokens/s/GPU (`1.798x`), `58.0 -> 74.7 GiB`
  - `seq 2k, largest batch that fits (8)`: `2,872.5 -> 7,274.3` tokens/s/GPU (`2.532x`), `119.2 -> 117.5 GiB`
  - `seq 4k, batch 1`: `2,681.6 -> 6,296.7` tokens/s/GPU (`2.348x`), `66.7 -> 99.2 GiB`
  - `seq 4k, largest batch that fits (5)`: `2,901.4 -> 6,625.8` tokens/s/GPU (`2.284x`), `136.6 -> 119.4 GiB`
  - `seq 8k, batch 1`: `2,748.9 -> 6,288.1` tokens/s/GPU (`2.287x`), `84.2 -> 121.6 GiB`
  - `seq 8k, largest batch that fits (2)`: `2,816.6 -> 6,049.5` tokens/s/GPU (`2.148x`), `119.2 -> 117.5 GiB`
  - `seq 16k, batch 1` (and `largest batch that fits (1)`): `2,617.2 -> 5,052.6` tokens/s/GPU (`1.931x`), `119.2 -> 118.7 GiB`
  - `seq 32k, batch 1` (and `largest batch that fits (1)`): Base OOM vs head **`3,731.9` tokens/s/GPU (`111.4 GiB`)**
- **Judging checks (`judging.py` PASS):** `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean` passed on every repeat; `stepped_parameters` `240/240` matched base repeat 1 on every matched point (`competition/artifacts/inkling2-mini-sft-lora-1gpu/result.json`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Single H200 GPU run on `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml` (~1-2 minutes per launch; `compare.py run` artifacts stored in `competition/artifacts/inkling2-mini-sft-lora-1gpu/`).

## What it builds on

Nothing.

## Limits

`seq 32k, batch 1` fits on head (`111.4 GiB`, `3,731.9` tokens/s/GPU) while OOMing on base, so `32k` sits outside the 9-point geometric mean (`points_fit_on_head_only`). Multi-GPU `inkling2-small-sft-lora-ep4` was not measured with `compare.py`. `run.minutes` (`2`) is derived from the measured `4096x1` launch wall time inside `compare.py run` (`59.3 s` head / `81.0 s` base).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
