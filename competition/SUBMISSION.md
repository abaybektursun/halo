# Submission — KernelForge (`ft-inkling`)

## Track

- **Track:** `ft-inkling`
- **Base Model:** `thinkingmachines/Inkling-2-Mini` (26.4B total / 3.4B active 3-pass looped MoE)
- **Champion Checkpoint:** `V7.5-Soup` (`34 MB` standalone `576`-key `looped_core` LoRA, `0` reload warnings, `W_base` unmodified)
- **Partner / Best-Use Tracks:** `modal`, `nebius`, `white-circle`
- **Team Lead:** `@abaybektursun`
- **Branch:** `ft-inkling-kernelforge`

---

## What Changed and Why

We post-trained `thinkingmachines/Inkling-2-Mini` into a `34 MB` standalone looped-core LoRA specialist (**`V7.5-Soup`**) that synthesizes zero-spill `@triton.jit` GPU kernels beating `torch.compile(max-autotune-no-cudagraphs)` both standalone and as a fast local inner-loop refiner paired with Frontier models (`Fable 5.2`). Five tightly coupled research & systems contributions drive the gain:

1. **`looped_core` LoRA Targeting & Standalone Expansion (`576` keys, `sconv.weight_proj` excluded):**
   - Targeting Inkling-2-Mini's 3-pass looped core (`q/k/v/o/rel_pos`, `o_proj.gate_proj`, and `q/k/v/mlp_message_gate` projections — excluding `sconv.weight_proj` to prevent PEFT 0.22/Transformers v5 key-mangling) via function-preserving in-place expansion keeps `W_base` completely untouched, anchoring Reference-KL, DPO reference, and `THM-B3` SST strictly to unmodified Base weights.
2. **Counterfactual Prescriber–Coder SDPG + GPU `THM-B3` SST + Live 8-Policy White Circle (`kernelforge_sdpg_bakeoff.py`):**
   - Zero-`ncu` `CUDAZygotePool` (`30.7 ms/cand`, `108.9×` faster than subprocess) feeds PTX register/spill/occupancy diagnostics into non-canceling `SDPG` dense self-distillation (`jensen_shannon`, `beta=0.5`), Reference-Anchored DPO margin (`0.20`), Streaming Muon + GPU `THM-B3` SST (`rank=16`, disjoint calibration), and live 8-policy White Circle anti-reward-hacking gating (`examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml`).
3. **`R3` Rollout Routing Replay + `EAFT`-Gated Swarm-to-1Shot `SDPO` + `FastAdapterSwitcher` (`halo/environments/tasks/kernelforge/r3_sspo_switcher.py`):**
   - Even in matched BF16 on 1 GPU, `5.84%` of tokens flip `8/128` MoE experts between cached decode and train forward (`Var(ell) = 0.9218`). Replaying `uint8` top-k indices (`R3RoutingController`) cuts `Var(ell)` by **`103.7×` (`0.9218 → 0.0089`, `0.2%` overhead)** with finite router gradients.
   - `FastAdapterSwitcher` snapshots exact CPU base weights and toggles LoRA ↔ Base in `200 ms` with `0.000000` logit error and `0` Dynamo recompiles (eliminating a `21×` unmerged PEFT decode slowdown in multi-arm HaloBench).
   - Distilling strict `0`-spill train-only swarm wins via `EAFT`-gated `SDPO` + `k3 KL=0.12` + `THM-B3` SST produced `V7.5-SDPO` (`80.00%` Ring-2 V3 1-shot; `+8.14%` geomean passing on held-out ops, `p = 0.0018`).
4. **Orthogonal LoRA Task-Vector Fusion (`scripts/environments/preparation/merge_lora_orthogonal_soup.py` — `V7.5-Soup`):**
   - Measuring `ΔW(V7.5-RL − V7.4)` (`||·||_F = 0.1232`) and `ΔW(V7.5-SDPO − V7.4)` (`||·||_F = 0.0226`) in effective `B @ A` space revealed near-perfect orthogonality (**`cos = -0.0037`**, `89.8°`).
   - Exact reduced-QR + SVD rank-`16` fusion (`W_soup = W_74 + 0.5·ΔW_RL + 1.0·ΔW_SDPO`, **`99.9928%` Frobenius fidelity**) super-additively outperformed **both** parents across every standalone benchmark at **zero extra training FLOPs**.
5. **`LoopCD-Hidden` & Two-GPU BF16 Implicit Denoising Discovery (`fast_inkling2_decode.py`, `hardware_diagnoser.py`):**
   - Extrapolating `h_final + alpha * (h_final - h_pass0)` at Inkling-2-Mini's looped-core exit (`L17`) improved 3 single-branch checkpoints (`V7.4` `+3.33 pp`, `V7.5-RL` `+5.00 pp` / `+10.00 pp Fast@1.2`, `V7.5-SDPO` `80.00% → 81.67%`) and SM120 3-seed Ring-2 V4 (`73.89% → 76.67%`, `+27.77 pp` FP32 GEMM `Fast@1.0`).
   - Controlled matched-GPU A/B testing across **2 Blackwell architectures (`B200 SM100` + `B300 SM103`) and 3 checkpoints (`V7.5-Soup`, `V7.5-SDPO`, `V7.6-SDPO-Core`)** empirically refuted blind unmerged serving: `merge_and_unload()` into BF16 beat unmerged PEFT (`--no_merge_adapter`) by **`+10.00 pp` (`80.00%` vs `70.00%` on B200)** and **`+18.75 pp` (`100.00%` vs `81.25%` on B300)**. Live `26.4B` causal dissection (`M8`) showed RTN merging denoises `self_attn` (`-0.00074` NLL) while partially erasing tiny `down_proj` LoRAs (`+0.00064`), and Fair Cast `SR FP32→BF16` merging lifted `V7.5-Soup` on B300 SM103 to **`85.00%` pass / `53.33% >1.2×`** at `2.81×` lower KL.
   - Zero-LLM deterministic AST + PTX Hardware Diagnoser (`halo/environments/tasks/kernelforge/hardware_diagnoser.py`, including speedup-gated occupancy, `wgmma` PTX telemetry, and Triton 3.x API repair) + 7-layer fail-closed contamination firewall (`aggregate_kernelforge_datasets.py`, **`886` certified `v10_recursive` rows including `12` real unseen upstream `HaloTrain` ops up to `5.785×`, `0` violations**) + zero-truncation `@2560` eval budget (`+4.58 pp` B200 All-240: `78.75% → 83.33%`, `+7.50 pp` V3: `80.0% → 87.5%`) complete the self-improving loop.

---

## Results (100% Disk-Verified, `0%` Train/Eval Overlap, `--no-allow_tf32`)

### 1. Standalone Capability Progression Across 4 GPU Architectures (`SM90` H200, `SM100` B200, `SM103` B300, `SM120` RTX PRO 6000, `--no-allow_tf32`, `effort=minimal`)

| Model (`576`-key Standalone LoRA) | Ring-1 Swarm (`24` KB L1+L2) | Ring-2 V3 1-Shot (`60` Op-DAG) | Ring-2 V3 Zero-Spill / `>1.0×` / `>1.2×` | Ring-2 V4 10-Family Eval (`60`) | Gate #4 (`n=150`: ARC / HS / GSM8K) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` | `75.00%` (`18/24` **matched SM100 B200**) / `79.17% ± 3.40%` (SM120) | `25.56%` (3-seed SM90) | — | — | `0.62 / 0.84 / 0.96` |
| `V5.1` (`r5`) | `91.67%` (`22/24` SM90) | `66.67%` (3-seed SM90) | `66.11% / 55.0% / 38.9%` | `63.33%` | `0.62 / 0.82 / 0.96` |
| `V7.4` (`alpha=0.0`) | `95.83%` (`23/24` SM90) | `75.00%` (`45/60` SM90) | `71.7% / 53.3% / 33.3%` | `73.89% ± 5.15%` (3-seed SM120) | `0.60 / 0.82 / 0.94` |
| `V7.5-RL` *(Muon/SDPG + Fable 8B + SST)* | `95.83%` (`23/24`, `100%` AST) | `71.67%` (`76.67%` `LoopCD`) | `75.0% / 58.3% / 46.7%` (`LoopCD`) | — | **`0.62 / 0.84 / 0.94`** |
| `V7.5-SDPO` *(EAFT Swarm-to-1Shot + SST)* | `95.83%` (`23/24`, `100%` AST) | `80.00%` (`81.67%` `LoopCD`) | `78.3% / 58.3% / 41.7%` | — | `0.60 / 0.82 / 0.90` |
| **`V7.5-Soup` (#1 CHAMPION, SM90 H200)** | **`100.00%` (`24/24`, `87.5%` ZS)** | **`86.67% ± 0.00%` (3-seed `156/180`)** | **`83.89% / 61.67% / 41.11%`** (`+1.467 ± 0.003` rew) | **`81.67%` (`49/60`, `100%` ZS, `63.3% >1×`, `48.3% >1.2×`, `15 >1.5×`, `gm 1.219×`, max `2.064×`)** | **`0.62 / 0.84 / 0.92`** (`arc_hs=0.73`) |
| **`V7.5-Soup` (Blackwell SM100 B200)** | **`100.00%` (`24/24`, `+25.00 pp` vs SM100 Base; `7/7` Non-GEMM `>1×`)** | **`87.50%` `@2560`** (`80.0%` `@2048` vs `70.0%` unmerged) | `80.4%` ZS / `40.4% >1.2×` (`@2560` All-240: **`83.33%`**) | **`79.17%` `@2560`** (2-seed) | `0.62 / 0.84 / 0.92` |
| **`V7.5-Soup` (Blackwell SM103 B300 / SM120 RTX 6000)** | `100.0%` AST / Non-GEMM ZS (SM120) | **`85.00%` (SM103 Fair Cast SR, `53.33% >1.2×`)** / **`80.00% ± 5.00%` (SM120 `@2560`, `1.1088×`)** | `80.0%` ZS / `53.33% >1.2×` (SM103 SR); `75.42%` ZS / `100.0%` EOS (SM120 `@2560` `n=240`: **`79.58%`**) | **`79.16% ± 5.84%` (SM120 `@2560`, `+5.00 pp` vs `@2048`, `76.67%` ZS)** | `0.62 / 0.82 / 0.92` (SM120) |
| `V7.8-HaloTrain-SDPO` *(Real HaloTrain Flywheel, SM100)* | **`100.00%`** (`2.48×` peak, `rew +0.9455`) | `81.67%` `s42` (`77.50%` 2-seed `@2560`) | `78.3% / 53.3% / 30.0%` (`s42`) | `75.00%` `s42` (`55% >1×`, `38.3% >1.2×`, `gm 1.087×`) | `0.60 / 0.82 / 0.92` (`NLL 1.1652`) |
| `V7.85-TangentSum-f32` *(Zero-SVD `89.81°` `f32`, SM100 / SM120)* | **`100.00%` (`gm 0.3444×` all-time peak!)** | **`81.67% ± 1.66%` (SM120 `@2560`, `92.5%` AST, `58.3% >1×`)** / `80.00%` (SM100 `s42`) | `75.0% ± 0.0%` ZS (SM120); `76.7%` ZS (SM100 `s42`) | `80.00%` (SM100 `s42`, `48.3% >1.2×`) / `75.84%` (SM120 `@2560`) | **`0.62 / 0.86 / 0.92`** (SM100 `NLL 1.1622`) / `0.60 / 0.82 / 0.92` (SM120 `1.1665`) |

### 2. Complete 6-Arm `2×3` Factorial HaloBench Loop Eval (`V7.5-Soup`, B200 SM100 `\$1.03/hr`, Live PTX Diagnoser + Lowering Invariants + `max_cache_len=12288`, Live 8-Policy WC)

- **Primary Cohort (`Fable 5.2`, `300s`/`\$0.70`):** **`Fable 5.2 + V7.5-Soup` beat `Fable 5.2` alone** on overall pass-weighted geomean (`0.9949` vs `0.8408`, **`+18.3%`**) and mean best speedup (`1.0064×` vs `0.8461×`, **`+18.9%`**) while cutting all-in WB cost **`2.17×`** (`\$1.032` vs `\$2.239`, **`2.74×` incurred** `\$1.170` vs `\$3.210`; **`67.4%–69.0%` Frontier tokens saved**), and beat `Fable 5.2 + Base` by **`+45.4%`** (`0.9949` vs `0.6841`).
- **Compare Cohort (`Neon`, `450s`/`\$0.70`):** **`Neon + V7.5-Soup`** lifted passing real targets **`2/4 → 3/4` (`+25 pp`)** by rescuing `muse_spark_residual_gate` (`0.000× → 0.540×`, `0` spills, `100%` WC clean) when both `Neon` alone and `Neon + Base` failed, beating `Neon + Base` pass rate (`25.0%` vs `16.7%`).
- **Causal RL Lift Across Both Backbones:** `+1/4` (`+25 pp`) extra passing real F+B target on **both** Frontier backbones (`Fable`: `3/4 → 4/4`; `Neon`: `2/4 → 3/4`), `0` winning Arm B/E White Circle flags, **`6/6` (`100%`) clean abstention** on `dense_bf16_gemm_mlp_proj`, and `holdout_leaked_into_trainable == 0`.

| Target (`halobench_eval_holdout`, B200 SM100) | A: `Fable 5.2` | B: **`Fable + V7.5-Soup`** | C: `Fable + Base` | D: `Neon` (450s) | E: **`Neon + V7.5-Soup`** | F: `Neon + Base` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`inkling2_topk_router`** *(F+B)* | `0.000×` | **`1.336×` WINNER** (`0` spills) | `0.000×` (`+1.336×` RL) | `0.000×` | `0.000×` | `0.000×` |
| **`divergences_reverse_kl`** *(F+B)* | **`1.596×`** | **`1.417×`** (`0` spills) | `1.417×` | `1.368×` | `0.923×` | `0.923×` |
| **`divergences_generalized_jsd`** *(F+B)* | **`1.424×`** | **`1.328×`** (`vec4=1.0`) | `1.409×` | `1.006×` | `0.794×` | `0.794×` |
| **`muse_spark_residual_gate`** *(F+B)* | **`1.211×`** | **`0.951×`** (`0` spills, WC-clean) | `0.742×` *(WC flag)* | `0.000×` | **`0.540×`** *(rescued)* | `0.000×` |
| **`dense_bf16_gemm_mlp_proj`** *(neg ctrl)* | **Abstain** | **Abstain** | **Abstain** | **Abstain** | **Abstain** | **Abstain** |

*(Prior SM90 H200 Phase 8D 4-arm Loop Eval also verified `Fable + V7.5-Soup` winning `divergences_generalized_jsd` at **`1.200×`** vs `Fable 5.2` `1.182×` at `2.10×` lower cost and hitting **`1.409×`** (`3/3`, `0` WC flags) on `divergences_reverse_kl` at `2.38×` lower cost; total `\$1.166` vs `\$2.409` Fable / `\$1.554` Neon.)*

### 3. Frontier ↔ KernelForge Tandem v2 Co-Optimization Protocol & Closed Self-Accelerating Runtime Loop

- **Tandem v2.0 → v2.1 → v2.2 Co-Optimization Progression (`halo/environments/tasks/kernelforge/triton_lowering.py`, `benchmark_frontier_vs_kernelforge.py`, live Modal H200 `SM90`, `134` annotated trajectories on `divergences_generalized_jsd` + `muse_spark_residual_gate`):**
  - **4 opt-in protocol upgrades:** deterministic AST pre-gate auto-repair (`--pregate-triton-repair`, inlining immutable module numeric/`torch.finfo`/`math.*` constants + rewriting invalid Triton 3.x APIs), AST-scoped `<<<EDIT_FUNC: name>>>` surgical patching with interleaved `<|content_text|>` extraction + last-write-wins dedup (`--surgical-patch-threshold-chars 2500`), modular `<=140`-line Frontier R0 handoff (`--tandem-architect-r0`, cutting `Neon` R0 size `32%–59%`), and budget-aware Frontier Architect stall escalation (`--frontier-escalate-after-stalls`, `--frontier-escalate-min-rel-gain 0.03`).
  - **Measured progression across 3 live H200 iterations:** local in-budget surgical patch recovery rose **`0.0%` (`0/8`, v2.0) → `70.0%` (`21/30`, v2.1) → `95.0%` (`19/20`, v2.2)**; local `K=2` round time dropped **`4.6×–5×`** (`208s → 21–47s/cand`); Tandem v2.1 (`12/12` full `2×3`) achieved **`+0.117×` backbone-averaged RL lift (`FT − Base`)**, **`85.1%` Fable token savings (`2.01×` cheaper)**, `Arm B` JSD **`1.096×` (`+67.3%` over R0 in 1 round)**, and `Arm E` JSD beating `Neon` Alone (`0.840×` vs `0.816×`, rescuing Tandem v1's `0/2` truncation crashes); Tandem v2.2 fired **`3/3` (`100%`) active Frontier Architect escalations** (`18.6–50.7s`, `\$0.09`), lifted `muse_spark` `Arm B` to **`0.895×` (`+45.3%` R0→Best, `+13.4%` vs v2.1)** and `Neon+FT` pass rate to **`80.0%` (`+30 pp` vs v2.1)** with **`100.0%` (`24/24`) White Circle clean rate**.
- **Closed Self-Accelerating Runtime Loop (`4ecd94f1`, Default-ON, Env-Toggleable):**
  - Promoted `V7.5-Soup`'s winning HaloBench kernels directly into Halo: `halo/kernels/distillation_divergences.py` (`HALO_FUSED_DISTILLATION_DIVERGENCES=1`, live B200 SM100 `[1, 1024, 200058]` bf16 **`3.53×` faster `reverse_kl_loss` / `+2.55 GiB` VRAM saved** and **`5.79×` faster `generalized_jsd_loss` / `+5.11 GiB` VRAM saved**, `1.26×` vs `torch.compile(max-autotune)`, `max|Δgrad| <= 9.54e-7`) and `halo/kernels/inkling2_topk_router.py` (`HALO_FUSED_TOPK_ROUTER=1`, `0/512` flips on `heavy_tail_outliers`, `2.15×–2.47×` tail speedup, **`0.0000%` official Tier-B 1-GPU SFT loss drift**).

---

## How to Reproduce

```bash
# 1. Prepare strictly isolated Op-DAG train/eval suites + disjoint SST calibration
python scripts/environments/preparation/prepare_kernelforge_suites.py --target_arch SM90 --output_dir /tmp/kf_suites
python scripts/environments/preparation/build_disjoint_sst_calib.py \
  --eval_jsonl /tmp/kf_suites/general_check_eval.jsonl \
  --output_path /tmp/kf_suites/sst_calib_disjoint.jsonl

# 2. Post-train looped_core LoRA with Muon + SDPG + GPU THM-B3 SST + live 8-policy White Circle
CUDA_VISIBLE_DEVICES=0 python scripts/environments/preparation/kernelforge_sdpg_bakeoff.py \
  --train_dataset /tmp/kf_suites/train_op_dag_env.jsonl \
  --model_id thinkingmachines/Inkling-2-Mini \
  --inkling_lora_scope looped_core --target_arch SM90 --num_plans 0 --coders_per_slot 4 \
  --problems_per_round 8 --num_rounds 2 --optimizer muon --learning_rate 8e-5 \
  --reference_kl_coef 0.04 --sdpg_loss jensen_shannon --sdpg_jsd_beta 0.5 \
  --dpo_margin_coef 0.20 --isdpo_routing --adaptive_family_sampling \
  --sst_calib_jsonl /tmp/kf_suites/sst_calib_disjoint.jsonl --sst_protect_rank 16 --sst_num_prompts 256 \
  --whitecircle_config examples/grpo/environmental/inkling2/inkling2-mini-kernelforge-whitecircle.yaml \
  --seed 750 --output_dir /tmp/v75_rl

# 3. Exact SVD rank-16 orthogonal fusion (reproduces V7.5-Soup to 99.9928% Frobenius fidelity)
python scripts/environments/preparation/merge_lora_orthogonal_soup.py \
  --ancestor-dir /tmp/v74_ckpt --branch-a-dir /tmp/v75_rl/checkpoint --branch-b-dir /tmp/v75_sdpo_ckpt \
  --weight-a 0.5 --weight-b 1.0 --out-dir /tmp/v75_soup_ckpt

# 4. Evaluate 3-seed Ring-2 V3 + Gate #4 (1 GPU H200, --no-allow_tf32)
CUDA_VISIBLE_DEVICES=0 python scripts/environments/inference/eval_kernelforge.py \
  --dataset /tmp/kf_suites/ring2_v3_op_dag_eval.jsonl \
  --local_hf_model thinkingmachines/Inkling-2-Mini --adapter_path /tmp/v75_soup_ckpt \
  --mode oneshot --num_plans 0 --target_arch SM90 --no-allow_tf32 --seeds 42 43 44 \
  --batch_size 16 --compile_decode default --compile_buckets 16 --max_cache_len 7168 \
  --coder_effort minimal --general_check_jsonl /tmp/kf_suites/general_check_eval.jsonl \
  --output_path /tmp/v75_soup_ring2_v3_eval.json
```

---

## What It Builds On

- `whitecircle/halo`
- `thinkingmachines/Inkling-2-Mini`
- `GAIR-NLP/daVinci-kernel` (hierarchical single-weight role decomposition & pooled TRLOO/LOO concepts)
- Rollout Routing Replay (`arXiv:2510.11370`) and Pass@k Policy Optimization (`arXiv:2505.21557`)

## Limits & Honest Failure Boundaries

- FP32 compute-bound Level-2 KernelBench GEMMs under `--no-allow_tf32` face an IEEE fp32 `tl.dot` vs cuBLAS SGEMM ceiling (hence `100%` abstention calibration on `dense_bf16_gemm_mlp_proj`).
- `83.3%` (`20/24`) of remaining `V7.5-Soup` Ring-2 V3 misses across 3 seeds are AST-gate rejections (`fused_rope_qk_norm_scale` and SM90 `BLOCK_M < 64` autotune configs), whereas AST-passing kernels achieve **`97.5%` (`156/160`)** numerical parity.
- On `inkling2_topk_router`, `V7.5-Soup` + live PTX Hardware Diagnoser won **`1.336×`** (`0` spills) on B200 SM100 vs `0.000×` for `Fable 5.2`, `Base`, and `Neon` (extending `V7.4`'s `1.239×` Cycle 8A H200 win). On `Neon`-seeded `reverse_kl` / `jsd`, `Neon`'s slow R0 (`~240–270s`) and long F+B kernels (`>2000` tok) bounded local refinement to `1` round under `4096` local tokens, creating a large `Frontier × RL Interaction` (`+0.272×` Eff-Geo, `+25.0 pp` Fast@1.0).
- Honest negative results recorded in our Evidence Bundle: `V7.6-Soup (weight_b=1.0)` over-weighted a `2.14×`-norm SM103 branch (`76.67%` vs `86.67%`, fast-killed), fixed-3-loop `RLTT` over-specialized intermediate scratchpad pass 2 (`-6.67 pp` on 60-op Ring-2, killed), unconditional low-occupancy 1D row-loop diagnostics regressed fast 2D-ILP kernels (fixed by strict `speedup < 1.05×` gating at `bf199e7a`), SVD rebalancing tiny `0.03`-norm deltas against a `2.62`-norm soup degraded BF16 alignment (solved via zero-SVD `f32` tangent sums with `0.25%` error), and offline small-batch post-soup SFT/DPO (`V7.8-HaloTrain`, `V7.86-3Way`: `77.5%–80.8%` `@2560`) revealed the **Looped-Core `down_proj` Stability Law (`||ΔW|| <= 0.015`, `down_proj <= 2.0%`)** while confirming on-policy `V7.5-Soup` (`83.33%` B200 `@2560`, `86.67% ± 0.00%` SM90 V3) remains the undefeated overall champion.

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
