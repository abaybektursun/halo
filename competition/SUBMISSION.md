# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): n/a (`ft-inkling` post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`
- Team lead: `@abaybektursun`
- Branch of the public fork that holds the final code: `ft-inkling-kernelforge` (early uniqueness timestamp on private `origin`)

## What changed and why

We implemented **Prescriber–Coder SDPG (`MPC-SDPG`)** and integrated three supporting **Halo-core framework optimizations** directly inside `halo/` for post-training `thinkingmachines/Inkling-2-Mini` to synthesize `@triton.jit` GPU kernels targeting TorchInductor fusion blind spots on Ada (`SM89`) and Hopper (`SM90`):

1. **Hierarchical Markovian Prescriber–Coder SDPG ([kernelforge/](../halo/environments/tasks/kernelforge/), [eval_kernelforge.py](../scripts/environments/inference/eval_kernelforge.py)):**
   - **Addressing `5:1` `W=1024` Sliding-Window Blindness:** Separate Markovian single-weight role prompts `[ROLE: PRESCRIBER]` (`reasoning_effort="high"`, `max_new_tokens=1024`, `loss_weight=0.25`) and `[ROLE: CODER]` (`reasoning_effort="medium"`, `max_new_tokens=2048`, `loss_weight=1.0`) share a byte-identical prefix `P(x)` (`>= 512` tokens) anchored at position 0, preventing multi-turn failure traces from pushing Turn-2 synthesis past the 40/48 sliding-window layers (`W=1024`) while isolating natural-language planning from Triton syntax (Gate #4).
   - **Counterfactual `NULL_PLAN` & Non-Canceling TRLOO / SDPG Gates:** Turn-0 fans out `k = 3` (`num_plans in {0, 3}`) orthogonal `LayoutFamily` `Prescriber` plans plus `1` `NULL_PLAN` counterfactual slot, each spawning `n = 3` (or `4`) `Coders` (`12–16` Zygote evaluations). `Coder` advantages use pooled TRLOO/LOO across `(k + 1) * n` rollouts in `(problem_id, "coder", turn)` with non-canceling gate `m_coder = 1[A_coder > 0 and R > R_compile]`. Turn-0 `Prescriber` uses TRLOO/LOO over mean child returns $\bar{R}_i$ across the `k` plans with non-canceling gate `m_presc = 1[A_presc > 0 and R_bar_i > R_bar_null]` conditioned on `<privileged_swarm_table>`. Turn-1 runs closed-loop Markovian refinement over the top-2 distinct Turn-0 parents ($\text{Code}_0^{(0)} \neq \text{Code}_0^{(1)}$) so $\Delta R^{(b)} = R(\text{Code}_1^{(b)}) - R(\text{Code}_0^{(b)})$ does not cancel under LOO, gated by `m_presc_t1 = 1[A_presc > 0 and Delta R > 0]`. Toggling `num_plans=0` isolates pure Single-Agent Markovian Reset.
   - **Zero-`ncu` Teacher Feedback & Hardware Gatekeepers:** Zero `ncu` kernel replays and zero auxiliary rollout LLM-Critic (`CUDAZygotePool` sub-ms/low-ms `CompiledKernel` PTX/register/spill/occupancy extraction + detached `SDPG` Self-Teacher serves as the dense full-vocab reverse-KL token critic), paired with `<1 ms` AST safety/silicon-hygiene gating, pre-JIT `@triton.autotune` capper (`<= 4`), `160 MiB` L2 cache flush, and 5-case parity testing.
2. **Halo-Core Memory & Compute Optimizations inside `halo/`:**
   - **Streaming Muon + THM-B3 Spectral Polar ([muon.py](../halo/optimizers/muon.py), [spectral_polar.py](../halo/optimizers/spectral_polar.py)):** Bounded `_STREAM_CHUNK_MAX_ELEMENTS` streaming orthogonalization + `thin_polar_eigh` for thin/LoRA matrices + `nulled_subspaces` Compact-WY projector.
   - **Looped-MoE Selective Checkpointing DP ([selective_checkpointing.py](../halo/models/selective_checkpointing.py)):** Unrolls `Inkling2Loop` topological stages, solves the 2D Pareto rematerialization DP, and installs pass-index-aware scoped checkpointing hooks while keeping `auto` refusal tests intact.
   - **Shared-Prefix KV Deduplication & `fp32` MergeLSE ([prefix_cache.py](../halo/trainers/distillation/prefix_cache.py), [sdpg.py](../halo/trainers/distillation/sdpg.py), [self_distillation.py](../halo/trainers/distillation/self_distillation.py)):** On-device uniform-prefix detection, `DynamicCache` + `Inkling2` `conv_states` shallow-copy gathering (`SHARED_PREFIX_MIN_TOKENS = 512`), `consensus_can_share_prefix` FSDP2 barrier guard, and `fp32` `MergeLSE` splitting.

## Result

End-to-end `Inkling-2-Mini` post-trained model evaluation fields (`result.baseline`, `result.value`, `result.points`) remain `null` / empty pending the planned **100–120 step Go/No-Go bakeoff** comparing `oneshot` (0 retries) vs `swarm` (`k = 3 + NULL_PLAN`) vs `num_plans = 0` Single-Agent Markovian Reset. All component numbers below were measured directly on Modal `L40S` (`SM89`) and `H100!` (`SM90`):

- **Halo-Core Framework Optimizations (Modal `L40S`):**
  - `Muon` streaming (`32 x 1024x1024 bf16`): temporary HBM reduced from `448.0 MiB` to `58.0 MiB` (**`7.72x` reduction**); live CUDA `THM-B3` subspace orthogonality error `2.8e-5`.
  - `Inkling2Loop` unrolled selective checkpointing (`3x` loop, `bs=4, seq=128`): `383.67 ms` full GC -> `299.87 ms` selective GC (**`1.279x` speedup**) with `0.0` loss diff and `0.0` grad-norm diff.
  - Shared-prefix KV cache (`24L hidden=2048, L_P=2048, L_C=128, G=8, bf16`): `391.96 ms` flat -> `72.28 ms` cached (**`5.423x` speedup**); tiny `6L hidden=512, L_P=1024, G=4` is Python-dispatch-bound (`7.47 ms` vs `23.36 ms`), confirming the crossover gate.
- **Zygote Harness & 6 Reference Kernels (Modal `L40S` & `H100!`):**
  - **L40S (`SM89`, 96 MiB L2):** `CUDAZygotePool` `35.05 ms/cand` (`84.30x` vs 15-replay subprocess), `0.667 ms` standby crash failover, `7.49x` `32 -> 4` autotune capper; 6 Strategist kernels achieved `6/6` 5-case parity, `3/6 Fast@1.0`, `2/6 Fast@1.2`, geomean `1.038x` vs `torch.compile` (`8.339x` vs eager). Post-final-edit Zygote smoke: `0.0809 ms` vs `0.1096 ms` compile (`0.2273 ms` eager).
  - **H100! (`SM90`, 50 MiB L2):** `CUDAZygotePool` `30.70 ms/cand` (`108.87x` vs 15-replay subprocess), `1.048 ms` crash failover, `7.41x` autotune capper; 6 Strategist kernels achieved `6/6` 5-case parity, `5/6 Fast@1.0`, `3/6 Fast@1.2` (`wgmma=4, mma=0`), geomean `1.148x` vs `torch.compile` (`6.852x` vs eager).

## How to reproduce

```bash
python scripts/environments/preparation/generate_kernelforge_dataset.py --train_seed_start 1000 --train_count 240 --eval_seed_start 50000 --eval_count 60 --target_arch SM90 --format self_distill --output_dir /tmp/kernelforge_ds && CUDA_VISIBLE_DEVICES=0 python scripts/training/distillation/self_distill.py examples/distillation/inkling2/self-distill-inkling2-mini-kernelforge.yaml --dataset /tmp/kernelforge_ds/train.jsonl --output_dir /tmp/kernelforge_ckpt --report_to=none
```

Dual evaluation harness (`oneshot`, `swarm` with `--num_plans 3`, or `--num_plans 0` Single-Agent baseline):

```bash
python scripts/environments/inference/eval_kernelforge.py --dataset /tmp/kernelforge_ds/test.jsonl --target_arch SM90 --mode swarm --num_plans 3 --model thinkingmachines/Inkling-2-Mini --base_url http://localhost:8000/v1 --output_path /tmp/kernelforge_eval.json
```

1 GPU (`H100`), full `Inkling-2-Mini` fine-tuning duration unmeasured yet (`run.minutes: null`).

## What it builds on

- `whitecircle/halo`
- `thinkingmachines/Inkling-2-Mini`
- `GAIR-NLP/daVinci-kernel` (built on hierarchical single-weight role decomposition and pooled TRLOO/LOO baseline concepts, extended with zero-`ncu` `<privileged_compiler_feedback>` `SDPG` dense token self-distillation, counterfactual `NULL_PLAN` non-canceling distillation gates, top-2 distinct-parent Turn-1 $\Delta R$, `Inkling-2-Mini` loop selective checkpointing, shared-prefix `W=1024` KV caching, and streaming `Muon`)

## Limits

Full `Inkling-2-Mini` 100–120 step fine-tuning checkpoints and end-to-end baseline/post-trained policy evaluations are not yet populated in this pre-training commit.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
