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
(4) `halo/kernels/fused_glu.py`, `halo/models/attention/inkling2_relative_flex.py`, and `halo/kernels/short_conv.py` / `halo/models/families/inkling2.py` — packed `SoftcappedSwiGLUCombine`, batched `FlexAttention`, and zero-sync Triton `ShortConvolution` / `DynamicShortConvolution` forward+backward with cached `seq_idx` document isolation;
(5) `halo/kernels/grouped_mm.py` and `halo/distributed/expert_parallel/moe_layer/compute.py` — conditional backward tensor saving (`mat_a if ctx.needs_input_grad[1] else None`) avoiding expert activation saves under frozen LoRA, plus zero-sync SM89 Triton grouped GEMM (`_triton_grouped_mm_nt` / `_triton_grouped_mm_wgrad`);
(6) `halo/kernels/lowp/dequant_triton.py`, `halo/kernels/grad_norm.py` / `halo/trainers/parallelism/grad_clipping.py`, and `halo/kernels/adapter_pack.py` / `halo/distributed/expert_parallel/moe_layer/expert_lora.py` / `halo/trainers/grpo/rollout/adapter_sync.py` — `BLOCK_K=128` bit-identical NVFP4/MXFP8 bank dequant (`K=1152`), single-pass multi-tensor Triton L2 grad clip, coalesced GPU adapter export, and opt-in (`HALO_ALLOW_INKLING2_LOOP_ADAPTER_SYNC=1`) vLLM adapter sync.

## Result

Full H100 and L40S measurement sweeps against `base_commit` (`2e91de0e3aab1387d608845ecc3ec119c7924775`) are currently running; provisional metrics remain unset (`null`) in `competition/submission.yaml`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Single GPU run on `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`.

## What it builds on

Nothing.

## Limits

Full H100 and L40S multi-point end-to-end benchmarks are pending completion of the measurement run; SM89 Triton grouped GEMM supports bf16/fp16 when `supports_grouped_mm()` is False and falls back when `lowp` fake-quant or a custom subclass override applies.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
