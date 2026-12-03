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

We built and integrated **KernelForge-SDPG** for post-training `thinkingmachines/Inkling-2-Mini` to synthesize high-efficiency Triton GPU kernels targeting TorchInductor fusion blind spots on Ada (`SM89`) and Hopper (`SM90`). Under [kernelforge/](../halo/environments/tasks/kernelforge/), we added a persistent pre-warmed `CUDAZygotePool` with forkserver warm standby failover, a 5-case shape/distribution/stride parity gate with `>=128 MiB` L2 cache scrubbing (`160 MiB` covering L40S's 96 MiB L2), a pre-JIT `@triton.autotune` bomb capper (`<= 4` configs), a zero-`ncu` `CompiledKernel` PTX/register/spill/occupancy `<privileged_compiler_feedback>` teacher extractor, a `<2 ms` AST safety/silicon-hygiene gate (`validate_kernel_ast`), the `StrategistPlan` schema, a seeded PyTorch Op-DAG generator (`build_op_dag`), and a roofline reward shaper (`compute_roofline_reward`), registered in Halo as `"kernelforge"`. We also integrated 2-GEMM Gram-Polar and Compact-WY THM-B3 subspace-nulling primitives ([spectral_polar.py](../halo/optimizers/spectral_polar.py)), Bregman-compensated non-negative OPD divergence helpers ([divergences.py](../halo/trainers/distillation/divergences.py)), disjoint dataset/eval CLIs, and `Inkling-2-Mini` SDPG self-distillation and offline GRPO recipes.

## Result

End-to-end `Inkling-2-Mini` post-trained model evaluation fields (`result.baseline`, `result.value`, `result.points`) remain `null` / empty pending full model fine-tuning (no fabricated model eval numbers). Verified silicon harness and 6 Strategist-guided reference kernel measurements from Modal `L40S` (`SM89`) and `H100!` (`SM90`):

- **L40S (`SM89`, 96 MiB L2):** `CUDAZygotePool` `35.05 ms/candidate` (`7.628 cand/s`) vs subprocess single `2921.49 ms` (`83.35x`) and 15-replay `2954.48 ms` (`84.30x`); warm standby illegal-memory failover `0.667 ms`, watchdog recovery `0.408 ms`; `32 -> 4` autotune capper `1371.27 ms` vs `10272.26 ms` (`7.49x`); 6 reference kernels achieved `6/6` 5-case parity, `3/6` `Fast@1.0`, `2/6` `Fast@1.2` (`1.254x` `l2_tile_reuse_dual_norm`, `1.476x` `grouped_segmented_reduction`), geomean `1.038x` vs `torch.compile` (`8.339x` vs eager).
- **H100! (`SM90`, 50 MiB L2):** `CUDAZygotePool` `30.70 ms/candidate` (`7.78 cand/s`) vs subprocess single `3328.88 ms` (`108.44x`) and 15-replay `3342.11 ms` (`108.87x`); standby failover `1.048 ms`, watchdog recovery `0.739 ms`; `32 -> 4` autotune capper `1489.60 ms` vs `11035.46 ms` (`7.41x`); 6 reference kernels achieved `6/6` 5-case parity, `5/6` `Fast@1.0`, `3/6` `Fast@1.2` (`1.251x` `online_softcap_kl_reduction`, `1.243x` `grouped_segmented_reduction`, `1.281x` `dual_proj_swiglu_epilogue` with `wgmma=4, mma=0`), geomean `1.148x` vs `torch.compile` (`6.852x` vs eager).

## How to reproduce

```bash
python scripts/environments/preparation/generate_kernelforge_dataset.py --train_seed_start 1000 --train_count 240 --eval_seed_start 50000 --eval_count 60 --target_arch SM90 --format self_distill --output_dir /tmp/kernelforge_ds && CUDA_VISIBLE_DEVICES=0 python scripts/training/distillation/self_distill.py examples/distillation/inkling2/self-distill-inkling2-mini-kernelforge.yaml --dataset /tmp/kernelforge_ds/train.jsonl --output_dir /tmp/kernelforge_ckpt --report_to=none
```

1 GPU (`H100`), full `Inkling-2-Mini` fine-tuning duration unmeasured yet (`run.minutes: null`).

## What it builds on

- `whitecircle/halo`
- `thinkingmachines/Inkling-2-Mini`

## Limits

Full `Inkling-2-Mini` post-training checkpoints and end-to-end baseline/post-trained policy evaluations are not yet included in this early timestamp commit.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
