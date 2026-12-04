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

Accelerates the full `gpt-oss-20b` online GRPO weight-sync critical path, gated by `HALO_FAST_WEIGHT_SYNC=1` (`halo/env.py`):

1. **Peer-only EP ring reduce (`halo/runtime/collectives.py`):** In `gather_cat_to_rank`, `dst` copies its own expert span locally instead of ring-reducing zeros across it, and skips `zero_()` on full-span windows — halving EP=2 expert ring-reduce bytes (`36.4 -> 18.2 GiB`) and collective calls while remaining bit-exact.
2. **Fused expert gate/up interleave (`halo/models/moe/expert_layout.py`):** Replaces two strided scatter assignments in `interleave_gate_up` with a single contiguous `torch.stack((gate, up), dim=-1).flatten(-2)`.
3. **Zero-copy snapshot ownership (`halo/trainers/grpo/rollout/weight_push.py`):** Forwards `owned=True` through `_HubForwarder` for freshly gathered EP experts (`ep_size > 1` or `expert_tp_size > 1`) and newly materialized/LoRA-folded dense tensors (verified by untyped storage `data_ptr()`), eliminating ~36.4 GiB of redundant D2D snapshot copies and lowering peak rank-0 HBM.
4. **Coalesced FSDP2 unsharding with async prefetch (`halo/trainers/grpo/rollout/weight_push.py`):** Unshards cast-free FSDP2 units with 1-group async prefetch, pre-lazy-init `mp_policy` dtype guards, split-backbone partial-run fallback (preventing a redundant 1.16 GB `embed_tokens` re-gather for trailing `norm`), and held-tensor cloning across `reshard()`.
5. **Zero-copy single-tensor staging & 2-slot CUDA ring (`halo/weight_sync/staging.py`, `halo/weight_sync/clients/vllm.py`):** Views lone contiguous CUDA snapshots (`gate_up_proj`, `embed_tokens`, `lm_head` — ~66.5% of model bytes) directly without copying or growing staging slots, and reuses a 2-slot CUDA ring for multi-tensor chunks synchronized via per-stream reader completion events recorded in `VLLMWeightSyncClient.send_staged`.

## Result

End-to-end 3-GPU online GRPO rollout server `gpt-oss-20b-weight-sync-ep2` timing is pending (`baseline: null`, `value: null`, `points: []` in `competition/submission.yaml`). Earlier 2x H100 standalone weight-sync prototype measurements of coalesced FSDP2 + 2-slot staging (41.83 GB / 411 tensors) ran `677.96 -> 327.72 ms` (`2.07x`), reducing peak delta HBM from `5570.33` to `2209.25 MiB`.

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --attn_implementation=flex_attention --report_to=none --output_dir=/tmp/halo-gpt-oss-weight-sync
```

Requires 3 `H100` GPUs (2 trainer ranks + 1 vLLM rollout server, scored with `scripts/benchmarks/reference/rl_metrics.py --sync`).

## What it builds on

Nothing beyond Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, HuggingFace Transformers, and vLLM.

## Limits

End-to-end 3-GPU `gpt-oss-20b-weight-sync-ep2` rollout server `rl_metrics.py --sync` numbers are not yet measured (`baseline: null`, `value: null`).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
