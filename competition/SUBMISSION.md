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

Replaces Halo's eager FP32 Mamba-2 SSD fallback and memory-bound Nemotron-H / GRPO kernels on CUDA with a loss-preserving, spill-free Triton kernel stack:

1. **Segment-aware Triton Mamba-2 SSD (`halo/kernels/triton_mamba2_ssd.py`, `halo/models/families/nemotron_h.py`, gated by `HALO_MAMBA2_SSD=1`):** Replaces `_grouped_chunk_scan` and `_scan_documents` using TwoSum `(hi, lo)` decay accumulation, 2-slice prescaled Ozaki `fp32` tensor-core GEMMs, packed `seq_idx` / `position_ids` isolation without host syncs, and spill-eradicated split backward kernels (`_k6a_chunk_bwd_dx_da`, `_k6c_chunk_bwd_db`, `_k6b_chunk_bwd_dc`). Formal audit isolated 7 segment-boundary `0.0 * (-inf) = NaN` hazards (`BUG-5`, fixed via masked select guards) and proved `BN_BWD=32` was silently disabling Hopper WGMMA / Blackwell `tcgen05` across all 9 backward SSD GEMMs, unlocking `BN_BWD=64` with SMEM pruning.
2. **Zero-transpose Causal Depthwise Conv1d + SiLU (`halo/kernels/nemotron_h_causal_conv1d.py`):** Guided by `THM-A9`, fuses causal depthwise conv1d + SiLU directly on strided channel-last views with per-document `seq_idx` isolation, zero saved `v` HBM, and deterministic atomic-free split-T backward.
3. **Fused Nemotron-H & GRPO kernels:** Adds fused gated RMSNorm (`nemotron_h_gated_rmsnorm.py`), fused ReLU^2 (`nemotron_h_relu2.py`), router GEMM + EP group-limited top-k (`nemotron_h_router_gemm.py`, `ep_group_limited_topk.py`), selective log-probs (`selective_logprobs.py`), GRPO score centering (`grpo_score_centering.py`), and multi-tensor `grad_norm` (`grad_norm.py`).

## Result

Official 8× NVIDIA H200 `compare.py run nemotron-3.5-lightning-offline-grpo-ep8` (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, 100 steps, 1 discarded warm-up per side, 3 interleaved repeats per side, `seed: 42`, base `2e91de0e3aab1387d608845ecc3ec119c7924775`):

- **Throughput:** `4.99 → 6.21 samples/s/GPU` (**`1.2449×`**, **`+24.49%`** outside noise).
- **Peak allocated memory:** `44.1 → 44.0 GiB`.
- **Checks:** **ALL PASS** on every repeat (`finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`); step-1 grad norm `0.5 / 0.5`; update record `378 / 378` exact match.
- Artifacts: `competition/artifacts/nemotron-3.5-lightning-offline-grpo-ep8/` (`result.json`, `compare_report.txt`, and median base/head launch logs).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Requires 8 `H200` GPUs on one node (`nemotron-3.5-lightning-offline-grpo-ep8`, `seed: 42`, `repeats: 3`).

## What it builds on

Nothing beyond Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, and HuggingFace Transformers.

## Limits

Triton Mamba-2 SSD supports CUDA `bf16`/`fp16`/`fp32` with `chunk_size` in `{64, 128}`, `head_dim`/`state_size` in `{16, 32, 64, 128}`, and `heads_per_group <= 32`, falling back cleanly to Halo's eager path otherwise.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
