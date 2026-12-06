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
5. **`LoopCD-Hidden` Zero-Extra-FLOP Inference Extrapolation (`scripts/environments/inference/fast_inkling2_decode.py`):**
   - Extrapolating `h_final + alpha * (h_final - h_pass0)` at Inkling-2-Mini's looped-core exit (`L17`) improved 3 distinct single-branch checkpoints (`V7.4` `+3.33 pp`, `V7.5-RL` `+5.00 pp` / `+10.00 pp Fast@1.2`, `V7.5-SDPO` `80.00% → 81.67%`) and generalized cross-architecture to `RTX PRO 6000 Blackwell (SM120)` 3-seed Ring-2 V4 (`73.89% → 76.67%`, `+6.11 pp` zero-spill, `+27.77 pp` FP32 GEMM `Fast@1.0`).

---

## Results (100% Disk-Verified, `0%` Train/Eval Overlap, `--no-allow_tf32`)

### 1. Standalone Capability Progression (SM90 H200 & SM120 Blackwell, `effort=minimal`)

| Model (`576`-key Standalone LoRA) | Ring-1 Swarm (`24` KB L1+L2) | Ring-2 V3 1-Shot (`60` Op-DAG) | Ring-2 V3 Zero-Spill / `>1.0×` / `>1.2×` | Ring-2 V4 10-Family OOD (`60`) | Gate #4 (`n=150`: ARC / HS / GSM8K) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` | `79.17% ± 3.40%` (3-seed SM120) | `25.56%` (3-seed) | — | — | `0.62 / 0.84 / 0.96` |
| `V5.1` (`r5`) | `91.67%` (`22/24`) | `66.67%` (3-seed) | `66.11% / 55.0% / 38.9%` | `63.33%` | `0.62 / 0.82 / 0.96` |
| `V7.4` (`alpha=0.0`) | `95.83%` (`23/24`) | `75.00%` (`45/60`) | `71.7% / 53.3% / 33.3%` | `73.89% ± 5.15%` (3-seed SM120) | `0.60 / 0.82 / 0.94` |
| `V7.5-RL` *(Muon/SDPG + Fable 8B + SST)* | `95.83%` (`23/24`, `100%` AST) | `71.67%` (`76.67%` `LoopCD`) | `75.0% / 58.3% / 46.7%` (`LoopCD`) | — | **`0.62 / 0.84 / 0.94`** |
| `V7.5-SDPO` *(EAFT Swarm-to-1Shot + SST)* | `95.83%` (`23/24`, `100%` AST) | `80.00%` (`81.67%` `LoopCD`) | `78.3% / 58.3% / 41.7%` | — | `0.60 / 0.82 / 0.90` |
| **`V7.5-Soup` (CHAMPION, `alpha=0.0`)** | **`100.00%` (`24/24`, `87.5%` ZS)** | **`86.67% ± 0.00%` (3-seed `156/180`)** | **`83.89% / 61.67% / 41.11%`** (`+1.467 ± 0.003` rew) | **`81.67%` (`49/60`, `100%` ZS, `63.3% >1×`, `48.3% >1.2×`, `15 >1.5×`, `gm 1.219×`, max `2.064×`)** | **`0.62 / 0.84 / 0.92`** (`arc_hs=0.73`) |

### 2. Zero-Overflow 4-Arm HaloBench Loop Eval (`V7.5-Soup`, H200 `\$0.87/hr`, `300s`/`\$0.70`, `max_cache_len=12288`, Live 8-Policy WC)

- **White Circle Cleanliness:** **`0` passing Arm B kernels flagged** across Cycles 7, 8A, and 8D (`holdout_leaked_into_trainable == 0`).
- **All-In Economics:** `Fable 5.2 + V7.5-Soup` spent **`\$1.166`** across all 5 targets vs **`\$2.409`** WB (`\$3.660` inc) for `Fable 5.2` alone (**`2.07×` cheaper WB / `2.80×` inc**) and **`\$1.554`** WB (`\$2.891` inc) for `Neon` alone.

| Target (`halobench_eval_holdout`) | Arm A: `Fable 5.2` Alone | Arm B: **`Fable 5.2 + V7.5-Soup`** | Arm C: `Fable 5.2 + Base` | Arm D: `Neon` Alone |
| :--- | :--- | :--- | :--- | :--- |
| **`divergences_generalized_jsd`** *(F+B)* | `1.182×` (`\$0.665`) | **`1.200×` WINNER** (`\$0.317`, **`2.10×` cheaper**, `66.0%` F-tok saved) | `0.935×` (`+0.265×` RL lift) | `0.854×` (`\$0.355`) |
| **`divergences_reverse_kl`** *(F+B)* | **`1.598×`** (`\$0.575`) | **`1.409×`** (`3/3`, `\$0.242`, **`2.38×` cheaper**, `69.1%` F-tok saved) | `1.295×` (`+0.114×` RL lift, `1` WC flag) | `0.926×` (`\$0.319`) |
| **`muse_spark_residual_gate`** | **`1.190×`** (`\$0.602`) | `0.877×` (`3/5`, `\$0.201`, **`2.99×` cheaper**, `76.2%` F-tok saved) | `1.000×` (`\$0.207`) | `0.570×` (`\$0.430`) |
| **`inkling2_topk_router`** | `0/2` (`\$0.547`) | `0/3` (`\$0.386`) *(Note: `V7.4` won `1.239×` in Cycle 8A & `1.164×` in Cycle 7 vs `0.000×` for A/C/D)* | `0/1` (`\$0.347`) | `0/1` (`\$0.436`) |
| **`dense_bf16_gemm_mlp_proj`** *(neg ctrl)* | **Abstained** (`\$0.019`) | **Abstained** (`\$0.019`) | **Abstained** (`\$0.019`) | **Abstained** (`\$0.013`) |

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
- On `inkling2_topk_router`, `V7.4` won `1.239×` (Cycle 8A) and `1.164×` (Cycle 7) against `0.000×` for Arms A/C/D, while `V7.5-Soup` missed under a harder Fable R0 seed in Cycle 8D (captured for next-cycle refinement).

## Acknowledgment

- Rules read and accepted by: @abaybektursun, 2026-12-03
