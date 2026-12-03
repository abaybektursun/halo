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

Measured against `base_commit` (`2e91de0e3aab1387d608845ecc3ec119c7924775`) in the same interleaved Modal job (`artifacts/inkling2_w1_modal_h100_l40s_results.json`, 8-layer `H=2304, M=1152, E=128, top_k=8, V=200058` `Inkling2LoopForCausalLM` + attention LoRA r16, synthetic seed-42 tokens, 2 warmup + 3 timed steps):
- **Primary H100 (`80GB HBM3`) NVFP4 + `inkling2_relative_flex`:** geometric mean **1638.3 -> 7119.9 tok/s/GPU (4.346x)** over 7 matched points (`1024x1_active100`: `670.0 -> 4001.3`, `1024x1_mask50`: `669.7 -> 3948.1`, `1024x4_mask50`: `2096.9 -> 10064.2`, `2048x1_mask50`: `1223.5 -> 7026.6`, `4096x1_mask50`: `2095.3 -> 9067.3`, `8192x1_mask50`: `3180.6 -> 9805.2`, `16384x1_mask50`: `4129.4 -> 9338.1 tok/s/GPU`, peak allocated GiB reduced up to `68.29 -> 20.71`), plus `32768x1_mask50` Base OOM (`>79.19 GiB`) vs Opt `7836.0 tok/s/GPU` (`34.26 GiB`).
- **H100 BF16 (`1k..8k`, 6 points):** geometric mean **5207.5 -> 7020.3 tok/s/GPU (1.348x)** (`1024x1_active100` `3639.0->3579.6` [`0.98x`, `-3.00 GiB`], `1024x1_mask50` `3628.3->3590.5` [`0.99x`, `-3.00 GiB`], `1024x4_mask50` `6385.6->11743.0` [`1.84x`], `2048x1_mask50` `5731.5->7166.5` [`1.25x`], `4096x1_mask50` `6381.1->10495.3` [`1.64x`], `8192x1_mask50` `6467.5->10545.4` [`1.63x`, `48.32->24.21 GiB`]).
- **L40S (`44.44 GiB`, eager attention `1k..4k`):** NVFP4 geomean **335.8 -> 1528.8 tok/s/GPU (4.553x)**, BF16 geomean **536.4 -> 2162.4 tok/s/GPU (4.031x)**; SM89 `inkling2_relative_flex` fails on base (`131584 > 101376`) and fits `32768x1_mask50` on head at `2833.9 tok/s/GPU` (`34.22 GiB`).
- **Components (H100 / L40S):** `nvfp4_dequant` `K=1152` `43.03x` / `25.85x` (`K=2304` `2.06x` / `0.86x`), `softcap_ce T8192_mask50` `2.44x` / `4.74x`, `short_conv S8192` `2.77x` / `7.55x`, `ep_moe_layer T1024` `1.14x` / `6.77x`, `grad_clip_240tensors` `9.05x` / `6.36x`, `expert_lora_pack` `38.89x` / `14.68x`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Single GPU run on `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml` (full 24-layer config requires a 96GB+ GPU).

## What it builds on

Nothing.

## Limits

Full 24-layer `compare.py run inkling2-mini-sft-lora-1gpu` over HF `ultrachat_200k` requires a 96GB+ GPU and was not run; Modal measurements used an 8-layer proxy on 80GB H100 and 44.44GB L40S with synthetic seed-42 data. H100 BF16 `1024x1` shows `0.98x`/`0.99x` throughput (`-3.00 GiB` HBM), and L40S `K=2304` isolated dequant measures `0.86x` (`3.671 -> 4.251 ms`). `INKLING2_LOOP` vLLM adapter sync stays gated off by default unless `HALO_ALLOW_INKLING2_LOOP_ADAPTER_SYNC=1`.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
