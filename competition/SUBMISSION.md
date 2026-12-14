# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-gpt-oss-sync

## What changed and why

Accelerates the `gpt-oss-20b` online GRPO weight-sync critical path (default-on `HALO_FAST_WEIGHT_SYNC=1` in `halo/env.py`) plus GRPO/MoE training kernels with 100% bit-exact weight sync and unmodified vLLM 0.32.0 wire protocol:

1. **Pre-gather local Triton `interleave_gate_up` (`halo/kernels/interleave_gate_up.py`, `halo/distributed/expert_parallel/moe_layer/gather.py`):** Interleaves each EP rank's local `gate_proj_gmm` + `up_proj_gmm` (and biases) via a zero-spill bit-exact Triton `tl.interleave` kernel *before* `gather_cat_to_rank`, parallelizing interleave 2× across EP ranks, halving gate/up collectives, and eliminating post-gather Rank-0 copies.
2. **Zero-alloc CUDA EP=2 peer `dist.broadcast` (`halo/runtime/collectives.py`):** Replaces windowed `dist.reduce` on CUDA EP=2 with rank-uniform windowed `dist.broadcast` directly into the destination slice, eliminating `zero_()` writes on `dst` and scratch copies on `peer` while keeping OOM-retry safety.
3. **THM-G3 variable `k`-slot circular staging ring & VRAM-aware multi-buffer vLLM chunking (`halo/weight_sync/g3_schedule.py`, `staging.py`, `clients/vllm.py`):** Guided by `THM-G3` (Claims 3/5/7), formalizes the `k=3` variable-size byte arena ring and FIFO pipeline barrier schedule (`barrier_makespan`, `optimal_quiescence_delay`). Raises CUDA vLLM chunk budget to `3 GiB` on `>=100 GiB` GPUs (`2 GiB` otherwise) when not overridden—activating vLLM's `packed_num_buffers=2` stream overlap and reducing MoE `/update_weights` RPCs—pairs single-tensor zero-copy views with fused `torch.cat(..., out=wire_buf)` packing, and adds adaptive sub-ms spin-backoff (`bounded_waits.py`).
4. **Depth-1 async chunk pipelining & coalesced FSDP2 prefetch (`update_stream.py`, `clients/base.py`, `weight_push.py`):** Keeps Chunk 0 synchronous (preserving session-open and replay recovery), pipelines Chunks 1..N on a sender worker thread against the next chunk's trainer gather, coalesces FSDP2 dense unsharding with prefetch + split-backbone guard, and forwards `owned=True` zero-copy snapshots.
5. **Training-side GRPO/MoE fusions (`fused_glu.py`, `ep/families/gpt_oss.py`, `selective_logprobs.py`, `grpo_score_centering.py`):** Fuses `gate_bias`/`up_bias` into `GluCombine.gptoss` and adds fused Triton `selective_logprobs` and `grpo_score_centering`.

## Result

Official 3× NVIDIA B200 `compare.py rl gpt-oss-20b-weight-sync-ep2` (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` + `public.ecr.aws/whitecircle/halo:vllm-0.32.0`, fresh vLLM server on GPU 0 per launch, EP=2 trainer on GPUs 1–2, 20 steps, 3 interleaved repeats per side scored by base `rl_metrics.py --sync`, `seed: 42`, base `2e91de0e3aab1387d608845ecc3ec119c7924775`):

- **Weight-sync rate (steps 3 to 20):** `1.70 → 2.93 syncs/s` (**`1.7245×`**, **`+72.45%`** outside noise).
- **Checks:** **ALL PASS** on every repeat (`workload`, `reward`, `logprob_gap`, `generation_length`).
- **Bit-identical serving pre-check (`HALO_TEST_PUSH_EXACT_FRESH=1 test_weight_push_exact.py --family gpt_oss --backend vllm --ep-size 2`):** **PASS** (`unchanged/max = 0.0`, `restored_after_scaling/max = 0.0`, `restored_after_the_real_step/max = 0.0`, `differ = 0` across all `411` forwarded tensors).
- Artifacts: `competition/artifacts/gpt-oss-20b-weight-sync-ep2/` (`result.json`, `compare_report.txt`, `test_weight_push_exact.log`, per-run `rl_metrics.py` JSONs, and median base/head launch logs).

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=./out/gpt-oss-weight-sync
```

Requires 3 `B200` GPUs (`public.ecr.aws/whitecircle/halo:vllm-0.32.0` fresh server on GPU 0 + `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` EP=2 trainer on GPUs 1–2, config `scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`, `4` minutes per launch, scored with base `scripts/benchmarks/reference/rl_metrics.py --sync`; on H100/H200 pass `--attn_implementation=flex_attention` on both sides).

## What it builds on

Nothing beyond Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, HuggingFace Transformers, and vLLM.

## Limits

Measured on 3× `B200` with native FA4 per the row's config; on H100/H200 `--attn_implementation=flex_attention` is required on both sides per `rows.yaml`. Requires unmodified vLLM `0.32.0` NCCL weight-transfer server (`--moe-backend triton`).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
