# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-meta-glimmer

## What changed and why

Delivers an end-to-end **1.6321x (+63.21%)** H200 geomean speedup on `muse-glimmer-30b-sft-lora-1gpu` while unlocking `seq 32k, batch 1` (which OOMs on base) with all `judging.py` loss, digest, and update checks passing:

- **Zero-Sync Chunked `SoftcapLinearCE` (`halo/kernels/softcap_linear_ce.py`):** Compacts active tokens without host syncs and pairs Hopper cuBLAS WGMMA `fwd_u`/`dh` GEMMs with a persistent-CTA FP32 `tanh` softcap + online softmax + analytical `sech^2 = 4e/(1+e)^2` backward kernel (retaining `THM-B9` outer-V FP32-promoting Triton fallback for `fp32`/bias/interpret paths). Integrates `THM-D3/D7` overflow-free odd FP32 `tanh` and `192E` Champion `op_softcap_ce` SFU `exp2` + L2 cache eviction hints (`34.2 ms` at `M=4096` vs `138.9 ms` unoptimized Triton; eliminates `[B*S, 202048]` FP32 logit materialization).
- **Zero-Saved-Activation `4x-Philox` + cuBLAS Shared-Input LoRA (`halo/kernels/fused_lora.py`, `halo/models/families/muse_glimmer_lora.py`):** Fuses shared-input QKV/GateUp and O/Down frozen-base LoRA projections via cuBLAS `mm`/`addmm_` epilogues and vectorized 1D `tl.rand4x` Philox dropout/masked-add recomputation, cutting LoRA activation HBM by ~53% per layer and eliminating `AUnaryFunctor`/`CUDAFunctor_add` churn.
- **Calibrated `THM-G1` Selective Activation Checkpointing (`halo/models/families/muse_glimmer_selective_gc.py`):** Suffix-freeing HBM peak recurrence (`eff_head_peak + sum(saved[N-K:N]) + bwd_workspace`) with `expandable_segments` fragmentation calibration and a 96% reserved-HBM self-healing backoff guard skips recompute on the maximal safe suffix of the 52 decoder layers.
- **Fused Muse Glimmer Triton Ops & Optimizer (`halo/kernels/muse_glimmer_rmsnorm.py`, `halo/kernels/muse_glimmer_ops.py`, `halo/kernels/grad_norm.py`, `halo/optimizers/adamw_bf16.py`):** Applies `192E` Champion `op_meta_rmsnorm` (`BLOCK_D=2048, num_warps=8`, 16-element alignment & L2 eviction hints), fused QK-Norm+RoPE, SigmoidGate, and GLU kernels; enables `sm_90` multi-tensor `AdamWBF16` (`728 -> 3` launches/step); and fuses single-rank `grad_norm` clipping.
- **Offline Tokenization (`halo/data/preprocessed/tokenization.py`):** Single-pass Rust Rayon `encode_batch_fast` with PyArrow `string_view` casting and streaming disk-backed Arrow output.

## Result

Official `compare.py run` on 1x NVIDIA H200 (`hopper-1.3.0`, base `2e91de0e3aab`, head `894476c87a78`, 3 interleaved repeats, 25 steps, `verdict.pass=true`, `failed=[]`, `kit_modified=false`):

- **Geomean (9/9 measured points outside noise):** `2,401.3 -> 3,919.0 tok/s/GPU` (**`1.6321x`, `+63.21%`**)
- **`seq 1k, b1 / b16`:** `1,822.4 -> 3,473.6` (`1.906x`) | `2,604.5 -> 3,821.6` (`1.467x`)
- **`seq 2k, b1 / b8`:** `2,215.6 -> 4,554.9` (`2.056x`) | `2,585.0 -> 3,778.9` (`1.462x`)
- **`seq 4k, b1 / b5`:** `2,429.2 -> 4,731.3` (`1.948x`) | `2,561.5 -> 3,626.6` (`1.416x`, peak alloc `125.3 -> 121.4 GiB`)
- **`seq 8k, b1 / b2`:** `2,498.6 -> 4,193.4` (`1.678x`) | `2,527.6 -> 3,689.0` (`1.459x`)
- **`seq 16k, b1 (max)`:** `2,484.6 -> 3,595.5` (`1.447x`)
- **`seq 32k, b1 (max)`:** OOM on base -> **`3,237.3 tok/s/GPU`** (`116.8 GiB` peak alloc)
- **Parity:** `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean` passed on every repeat; `728/728` updated LoRA parameter tensors matched base.

Artifacts: `competition/artifacts/muse-glimmer-30b-sft-lora-1gpu/` (`result.json`, `compare_report.txt`, `compare_run.log`, `median_logs/`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base 2e91de0e3aab1387d608845ecc3ec119c7924775
python scripts/benchmarks/reference/compare.py report <root>/results/muse-glimmer-30b-sft-lora-1gpu
```

Single-point check: `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1` (1x H200, `hopper-1.3.0`).

## What it builds on

Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, FlashAttention-3, HuggingFace Transformers/PEFT/Tokenizers, PyArrow, and `liger-kernel`.

## Limits

Selective activation checkpointing trades unused HBM headroom for speed while enforcing a 96% reserved-HBM backoff guard. The 8-GPU FSDP2 full-SFT row was not swept in this 1x H200 run; all kernels include safe fallbacks for trainable base weights, hooks, and FSDP wrapping.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
