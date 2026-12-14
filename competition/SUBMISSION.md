# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: none
- Team lead: @abaybektursun
- Branch of the public fork that holds the final code: opt-gpt-oss-sync
- Writeup: https://huggingface.co/spaces/abayb/halo-opt-gpt-oss

## What changed and why

Our main competition submission is [Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini) (`ft-inkling`, `ft-inkling-kernelforge`); this `opt-gpt-oss` entry is a companion optimization submission produced alongside that primary work using the same Halo stack and formal verification discipline.

Accelerates `gpt-oss-20b` online GRPO weight sync (default-on `HALO_FAST_WEIGHT_SYNC=1`) with bit-exact weights and unmodified `vllm-0.32.0`:

1. **Pre-gather Triton `tl.interleave` (`interleave_gate_up.py`, `moe_layer/gather.py`):** Interleaves each EP rank's local `gate`/`up` tensors (`0 B` spill) before `gather_cat_to_rank`, parallelizing interleave 2x and halving gate/up collectives.
2. **Zero-alloc CUDA EP=2 peer `dist.broadcast` (`halo/runtime/collectives.py`):** Replaces windowed `dist.reduce` with rank-uniform windowed `dist.broadcast`, eliminating `zero_()` writes and peer scratch copies.
3. **`THM-G3` `k=3` circular staging ring & 3 GiB vLLM chunking (`g3_schedule.py`, `staging.py`, `clients/vllm.py`, `bounded_waits.py`):** Formalizes variable-size `k=3` byte arena ring and FIFO quiescence schedule; raises CUDA chunk budget to `3 GiB` (`>=100 GiB` GPUs) for vLLM `packed_num_buffers=2` overlap, paired with zero-copy views, fused `torch.cat(..., out=wire_buf)`, and spin-backoff.
4. **Depth-1 async pipelining, FSDP2 prefetch & GRPO fusions (`update_stream.py`, `weight_push.py`, `fused_glu.py`, `selective_logprobs.py`, `grpo_score_centering.py`):** Keeps Chunk 0 sync, pipelines Chunks 1..N against gather, forwards `owned=True` snapshots, and fuses GPT-OSS GLU biases and GRPO ops.

## Result

Official 3x B200 `compare.py rl gpt-oss-20b-weight-sync-ep2` (`blackwell-1.3.0` + `vllm-0.32.0`, 20 steps, 3 repeats scored by base `rl_metrics.py --sync`, `seed: 42`, base `2e91de0e3aab` vs head `8af11474f87b`):

- **Weight-sync rate (`steps 3 to 20`):** `1.70 -> 2.93 syncs/s` (**`1.7245x`**, **`+72.45%`** outside noise; `1.7 -> 2.93`).
- **Checks:** ALL PASS (`workload`, `reward`, `logprob_gap`, `generation_length`).
- **Bit-identical pre-check (`test_weight_push_exact.py --family gpt_oss --backend vllm --ep-size 2`):** PASS (`max = 0.0`, `differ = 0` across `411/411` tensors). Artifacts: `competition/artifacts/gpt-oss-20b-weight-sync-ep2/`.

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=./out/gpt-oss-weight-sync
```

3x B200 (`vllm-0.32.0` on GPU 0 + `blackwell-1.3.0` EP=2 trainer on GPUs 1-2, `4` min budget, scored via base `rl_metrics.py --sync`).

## What it builds on

- Halo (`base_commit: 2e91de0e3aab1387d608845ecc3ec119c7924775`), PyTorch, Triton, HuggingFace Transformers, and vLLM; no external third-party code.
- Companion optimization submission built on our main `ft-inkling` submission ([Post-Training Inkling 2 Mini to Accelerate Its Own Training Stack](https://huggingface.co/spaces/abayb/post-training-inkling-2-mini), branch `ft-inkling-kernelforge`).

## Limits

Measured on 3x B200 with native FA4; on H100/H200 pass `--attn_implementation=flex_attention` on both sides per `rows.yaml`. Requires unmodified vLLM `0.32.0` NCCL weight-transfer server (`--moe-backend triton`).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-14
