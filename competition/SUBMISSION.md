# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-gpt-oss-sync

## What changed and why

Coalesces FSDP2 dense-weight unsharding with 1-group async prefetch, pre-lazy-init `mp_policy` dtype checks, and held-tensor cloning across `reshard()` in `halo/trainers/grpo/rollout/weight_push.py` so full FSDP2 parameter groups unshard concurrently while the previous group streams. Adds a 2-slot CUDA byte-staging ring in `PackedChunkStager` (`halo/weight_sync/staging.py`) synchronized with NCCL reader completion events recorded in `VLLMWeightSyncClient.send_staged` (`halo/weight_sync/clients/vllm.py`), gated by `HALO_FAST_WEIGHT_SYNC=1` (`halo/env.py`). Skips saving frozen operands in `_GroupedMMFunction.forward` (`halo/kernels/grouped_mm.py`), and replaces `MoEExpertBiasGather` + add in `halo/distributed/expert_parallel/families/gpt_oss.py` with fused deterministic CSR kernels (`add_expert_bias`, `_MoEExpertBiasAdd`, `segmented_csr_sum` in `halo/kernels/moe_permute.py`).

## Result

End-to-end 3-GPU online GRPO rollout server `gpt-oss-20b-weight-sync-ep2` timing is pending (`baseline: null`, `value: null`, `points: []` in `competition/submission.yaml`). Verified on Modal H100 (`torch=2.11.0+cu130`, `transformers=5.24.1`): `776` targeted weight-sync/kernel/gpt-oss CPU tests passed, `667` convention tests (`4138` subtests, `4` skipped) passed, `6` single-GPU `torchrun` tests passed, the `PackedChunkStager` 2-slot ring reused buffers without corruption across lagging broadcasts, and CSR `MoEExpertBiasGather`/`add_expert_bias` matched fp32 one-hot GEMM bit-identically in bf16 (`csr_vs_leg_max=0.0`, `fp32 csr_vs_fp64_max=6.29e-6`). Standalone 2x H100 prototype measurements of the 41.83 GB (411-tensor) weight-sync pipeline ran `677.96 -> 327.72 ms` (`2.07x`), reducing peak delta HBM from `5570.33` to `2209.25 MiB`.

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --attn_implementation=flex_attention --report_to=none --output_dir=/tmp/halo-gpt-oss-weight-sync
```

Requires 3 `H100` GPUs (2 trainer ranks + 1 vLLM rollout server, scored with `scripts/benchmarks/reference/rl_metrics.py --sync`).

## What it builds on

Nothing beyond Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, HuggingFace Transformers, and vLLM.

## Limits

End-to-end 3-GPU `gpt-oss-20b-weight-sync-ep2` rollout server `rl_metrics.py --sync` numbers are not yet measured (`baseline: null`, `value: null`). On Modal H100 at `T=3968, E=32, H=2880`, single-layer CSR `add_expert_bias` forward+backward measures `0.2043 ms` vs `0.1763 ms` for one-hot while eliminating dense `[N_sorted, hidden]` and `[E, N_sorted]` intermediate tensors.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
