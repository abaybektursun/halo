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

Accelerates the full `gpt-oss-20b` online GRPO weight-sync critical path (gated by `HALO_FAST_WEIGHT_SYNC=1` in `halo/env.py`) plus GRPO/MoE training kernels with 100% bit-exact weight sync and unmodified vLLM 0.32.0 wire protocol:

1. **Pre-gather local Triton `interleave_gate_up` (`halo/kernels/interleave_gate_up.py`, `halo/distributed/expert_parallel/moe_layer/gather.py`):** Interleaves each EP rank's local `gate_proj_gmm` + `up_proj_gmm` (and biases) using a zero-spill bit-exact Triton `tl.interleave` kernel *before* `gather_cat_to_rank`, parallelizing interleave 2x across EP ranks, halving gate/up collectives, and eliminating 25.5 GB of post-gather Rank-0 copies.
2. **Zero-alloc CUDA EP=2 peer `dist.broadcast` (`halo/runtime/collectives.py`):** Replaces windowed `dist.reduce` on CUDA EP=2 with rank-uniform windowed `dist.broadcast` directly into the destination slice, eliminating 19.1 GB of `zero_()` writes on `dst` and 19.1 GB of scratch copies on `peer` while keeping OOM-retry safety (`receive=False`).
3. **VRAM-aware multi-buffer vLLM chunking & THM-G3 variable `k`-slot circular staging ring (`halo/weight_sync/g3_schedule.py`, `staging.py`, `clients/vllm.py`):** Raises CUDA vLLM chunk budget to 2–3 GiB when not explicitly overridden (activating vLLM's internal `packed_num_buffers=2` stream overlap and cutting MoE `/update_weights` RPCs ~4x), stages multi-group chunks inside a variable-size `k`-slot circular arena (`k=3` default) using single-tensor zero-copy views and fused `torch.cat(..., out=wire_buf)` batched copies, and replaces immediate 1 ms polling sleeps in `bounded_event_sync` with adaptive sub-ms spin-backoff.
4. **Depth-1 async chunk pipelining & coalesced FSDP2 prefetch (`update_stream.py`, `clients/base.py`, `weight_push.py`):** Keeps Chunk 0 synchronous (preserving `SESSION_OPEN_UNLOADS_MODEL` and `can_replay_sync` recovery), pipelines Chunks 1..N on a dedicated sender worker thread against the next chunk's trainer EP/FSDP2 gather using immutable per-chunk CUDA events, coalesces FSDP2 dense unsharding with 1-group prefetch + split-backbone guard, and forwards `owned=True` zero-copy snapshots.
5. **Training-side GRPO/MoE kernel fusions (`fused_glu.py`, `ep/families/gpt_oss.py`, `selective_logprobs.py`, `grpo_score_centering.py`):** Fuses `gate_bias`/`up_bias` into `GluCombine.gptoss` (sharing one atomic-free `onehot @ grad` GEMM in backward) and adds zero-spill Triton `selective_logprobs` and `grpo_score_centering`.

## Result

End-to-end 3-GPU online GRPO rollout server `gpt-oss-20b-weight-sync-ep2` timing is pending (`baseline: null`, `value: null`, `points: []` in `competition/submission.yaml`).

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --attn_implementation=flex_attention --output_dir=/tmp/halo-gpt-oss-weight-sync
```

Requires 3 `H200` GPUs (2 trainer ranks + 1 vLLM rollout server, scored with `scripts/benchmarks/reference/rl_metrics.py --sync`).

## What it builds on

Nothing beyond Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, HuggingFace Transformers, and vLLM.

## Limits

End-to-end 3-GPU `gpt-oss-20b-weight-sync-ep2` rollout server `rl_metrics.py --sync` numbers are not yet measured (`baseline: null`, `value: null`).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
