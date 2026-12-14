# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-nemotron-ssd

## What changed and why

Combines rank-consensus selective activation checkpointing with a loss-preserving, spill-free Triton kernel stack for Nemotron-H Mamba-2/MoE offline GRPO:

1. **THM-G1 Rank-Consensus Selective Gradient Checkpointing (`halo/models/families/nemotron_h_selective_gc.py`, `halo/models/families/nemotron_h.py`, default-on `HALO_NEMOTRON_H_SELECTIVE_GC=1`):** Replaces uniform full-layer gradient checkpointing with a rank-uniform activation-budget dynamic program that selects the highest recompute-to-memory-ratio Nemotron-H blocks to keep uncheckpointed while enforcing collective consensus across EP/DP ranks, eliminating redundant backward recomputation while holding peak VRAM at `61.8 GiB`.
2. **Fused Zero-Spill Triton `chunked_head_logprobs` (`halo/kernels/head_logprobs.py`, default-on `HALO_FUSED_CHUNKED_HEAD_LOGPROBS=1`):** Fuses the chunked LM-head log-probability / online-softmax forward and atomic-free backward passes in Triton with `THM-D3/D7` overflow-free odd FP32 `tanh`/`sech^2`/`expm1`, without materializing full vocabulary softmax tensors in HBM.
3. **Zero-Spill Segment-Aware Triton Mamba-2 SSD (`halo/kernels/triton_mamba2_ssd.py`, default-on `HALO_MAMBA2_SSD=1`):** Replaces `_grouped_chunk_scan` and `_scan_documents` using TwoSum `(hi, lo)` decay accumulation, 2-slice prescaled Ozaki `fp32` tensor-core GEMMs, packed `seq_idx` isolation without host syncs, formal-audit `BUG-5` segment-boundary `0.0 * (-inf)` NaN select guards, WGMMA / `tcgen05` `BN_BWD=64` tile unlock, and spill-eradicated split backward kernels.
4. **Fused Nemotron-H & GRPO kernels:** `THM-A9` zero-transpose strided channel-last `causal_conv1d + SiLU` (`nemotron_h_causal_conv1d.py`), fused gated RMSNorm (`nemotron_h_gated_rmsnorm.py`), fused `ReLU^2` (`nemotron_h_relu2.py`), router GEMM + EP group-limited top-k (`nemotron_h_router_gemm.py`, `ep_group_limited_topk.py`), selective log-probs (`selective_logprobs.py`), GRPO score centering (`grpo_score_centering.py`), and multi-tensor `grad_norm` (`grad_norm.py`).

## Result

Official 8× NVIDIA B200 `compare.py run nemotron-3.5-lightning-offline-grpo-ep8` (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, 100 steps, 1 discarded warm-up per side, 3 interleaved repeats per side, `seed: 42`, base `2e91de0e3aab1387d608845ecc3ec119c7924775`):

- **Throughput:** `3.31 → 6.06 samples/s/GPU` (**`1.8285×`**, **`+82.85%`** outside noise).
- **Peak allocated memory:** `40.1 → 61.8 GiB`.
- **Checks:** **ALL PASS** on every repeat (`finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`); step-1 grad norm `0.5 / 0.5`; update record `378 / 378` exact match.
- Artifacts: `competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8/` (`result.json`, `compare_report.txt`, and median base/head launch logs).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Requires 8 `B200` GPUs on one node (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, config `scripts/benchmarks/reference/configs/nemotron-3.5-lightning-offline-grpo-ep8.yaml`, `5` minutes per launch, `seed: 42`, `repeats: 3`).

## What it builds on

Nothing beyond Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, and HuggingFace Transformers.

## Limits

Triton Mamba-2 SSD supports CUDA `bf16`/`fp16`/`fp32` with `chunk_size` in `{64, 128}`, `head_dim`/`state_size` in `{16, 32, 64, 128}`, and `heads_per_group <= 32`, falling back cleanly to Halo's eager path otherwise. Selective GC adapts dynamically to available GPU VRAM headroom.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
