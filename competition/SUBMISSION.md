# Submission

## Track

- Track: `ft-inkling` | `thinkingmachines/Inkling-2-Mini` (26.4B/3.4B 3-pass MoE) | Partner: `modal`, `white-circle` | Lead: `@abaybektursun`
- Branch: `ft-inkling-kernelforge` (cold-clone 5/5 `dbc5ed00`, K21-24 `ad4b5f31`, C30 `e9cc315e`, base `2e91de0e`), 26/27 kernels

## Thesis & Changes

1. **Loop geometry:** FP32 48/48 `down_proj` (+27 MiB): +2.00pp G4; L=1..3 amplifies GL(r) KL 13.7-15.7x. `splitmix1` flips 28% `self_attn` BF16 (-10pp S20) -> `--sr-rng cuda_philox` + `restore_option_a_fp32_down_proj` (0.0 diff; C34A 49.2 GiB reload parity).
2. **3-tier subspaces:** `W5.2-MiMiMo` (SM90 #1: 96/3,072 exp + 9.27MB ctrl over `M8-Fast`, `PASS_ZERO_DRIFT`); `Track 5` (SM120 #1: +18 SM120 RLVR); flagship **`192E x r=32 + MiMiMo` `soup_s28_s40_50_50`** (B300 s28+s40 soup; Opt-A SM103/90/120).
3. **Governance & proofs:** Live 8-pol WC scored 6,968+ rows (0 err C10-35/S5), 8/8 canary (0/1 FP), 156+ hacks; `v14_recursive` (2,631 core, 0 leaks/26 reg), S5 firewall (3,761 rows, 0 leaks), 49/49 Lean 4.36 (`competition/formal_spine/`).
4. **Runtime:** **26** default-on (+1 opt-in = **27**, **25** prod files, **all 18 Halo families**; 23/23+C35 11/11 WC clean, 0 hacks), SM90/120 auto-dispatch, `scripts/verify_submission.py` (C35 5/5 cold-clone `all_passed: true` on `dbc5ed00`, no Ray/MCP/ddgs).

## Verified Results (`--no-allow_tf32`)

| Benchmark | Comparator | Verified Result | Check |
|---|---|---|---|
| **SM90 R2** (bs30,n360) | Base G2.1 0.7333; U 0.5333 | **`W5.2-MiMiMo`: 0.9750** (351/360; 0.975/0.983/0.967; V3 97.2%, V4 97.8%, ZS 95.8%, F1.5 21.7%) | +24.17pp RL p=2.98e-8; F1.5 p=0.00338 |
| **SM120 R2** (bs16,n360) | C31 Base G2.1 (75.3% Corr, 70.8% ZS, 18.3% F1.2, 2.8% F1.5) | **`Track 5` (Unconf.):** **96.11% Corr** (+20.83pp, p=1.43e-15), **91.67% ZS** (p=3.24e-12), **39.44% F1.2** (2.15x, p=3.77e-18), **13.33% F1.5** (4.80x, p=7.46e-11), MutPass +10.37% | vs W5.2 +8.61pp p=3.31e-5; -5.26% sens holds |
| **192E Flagship** (`soup_s28_s40`) | Base/W5.2/Track 5 | **Opt-A 0.0 diff** (48/48 FP32, `PASS_ZERO_DRIFT` SM103/90/120; **C34A 49.2GB reload 4/4 top-1**); **IFEval 100 ATH: 87.0%/91.56% SM120** (85.0%/89.61% SM103, 87.0%/90.9% SM90; 0 Triton); **G4 n200 ATH: 75.25% ARC/HS & 96.50% GSM8K SM120** (74.75%/96.5% SM90); **SM103 ATHs:** S20 55% F1.2, EM16 68.8% **1.952x**, R1 **0.726x**; Dev-6 **1.761x**; MemFuse p@4 **71.88%** SM103/90 & **68.75% SM120** (98.3% WC); **C34B SM120 n360:** AST **98.06%** (p=7.33e-20), Corr **94.44%** (V4 **95.56% > Track 5**), ZS **90.56%** | **SM90 WC 368/368**; C34A **58/59**; C34B **337/340** (0 hacks); **S5 2x3 93.75% Neon apply** (-36% calls, -35% USD) |
| **C21 2x3** (`449264`) | Alone/+Base | **RL lift:** Fable +0.0319x (1.1877x, 95% apply, -33%/-28.5% USD); Neon +0.0115x LB (1.6590x, 85%, -54.5%/-46.9%) | 100% WC-clean 4 tandem cells (55/57) |
| **C30/30B SM90 & SM120** | Stock OFF | **SM90:** L1024 **-40.18 GiB** (1.31/1.46x bwd), SDPO 1.16/1.18x, Comp bs1/8/16 **1.05-1.08x** (389 tok/s), 20/20 **2.34x GM**, Theseus -13.25%. **SM120:** L1024 **96GB OOM rescue**, SDPO L256-2K **1.18-1.87x**, Comp bs1-32 **1.60-1.92x (475 tok/s)**, W5.2 Theseus **56.31 (2.03x)** | 0 graph breaks/recomp; 49/49 Lean |
| **C33+C35 26-Kernel** (All 18 Fams) | Stock/Comp/Frontier | **C33A 9-fam E2E: 2.40x GM** (29.5x Distill -4.39GB, 13.6x FP8); **C33B H200 ($0.97) 4/4 PROMOTE:** K21 **4.67x** (-1.28GB), K22 **6.17x**, K23 **5.01x**, K24 **1.40x** comp; **C33C/C35 SM120:** **5/5 cold-clone `all_passed: true`** (`dbc5ed00`, 24/24 **4.945x GM**), K21-24 E2E **3.29x**. **C35 `192E` Swarm (SM120, 1.78 CU): 3/3 H2H vs Fable 5.2 & Neon**, 12/12 diffs, **11/11 WC CLEAN**, 2/3 PROMOTE: **K25** `glm5_dsa_indexer_scores` **11.83x E/8.57x comp/1.534x Neon (-760MiB, 0B)**, **K26** `mtp_draft_acceptance` **8.07x E/1.191x comp/1.179x Fable (-1.50GiB, 0B)** | SM90 `ptxas` 0B spill K21-26; 0 atomics; Op7 HOLD (1.226x Neon, 0.875x comp) |

## Reproduce

Run `python scripts/verify_submission.py --mode cpu`, then `run.command` (1x H200, 36m). Train: `finetune.command`. Appendix: `HF_SPACE_URL`.

## Limits

- Base G4 NLL 1.1189 SM90/1.1377 SM120 (W5.2 +0.052); bs30 `eval_math` 8/16 (bs20 12/16); ctrl +7.5pp ZS vs -7.5pp F1.5.
- **S5/C34 192E:** 0 SM90 polish (`73.1%` SM90 R2 zero-shot vs `97.50%` W5.2); S5 2x3 cross-host (`765630` vs `449264`); IFEval unclosed think: 6/100 SM103, 5/100 SM120 (0 Triton); C34B cached (-5.26%) + spec trails Track 5 F1.2 (adj ties F1.0 66.7%).
- R2 V3/V4 are 100%-template in-family. OOD SM120 R1: W5.2/Track 5 50% vs Base 58.3% (4 OOMs); `arm2` MemFuse 62.5%; 0/3 HaloBench/`gpu_repo`; C28 1.1246x vs 1.1278x; SWE n=6; C35 Op7 held (0.875x comp).
- C31 75ms: -5.26% bias; `self_attn` lam=0.67 matches soft-SVHT; zero-SIGReg soup 96.67% V4; legacy V7.5 LoRA 87.22% G1; WC incl 504 5-pol/31 dup/161 unscored; 3/23 prod kernels hybrid (0 hacks). C33: Qwen4 QSA eager-only; K23 tie vs Neon. K01-K11: Theseus `reduce-overhead` 0.805x K09, Hopper `MOE_COMPILED=False` K11, ElasticGGLR opt-in, Neon+FT Op4 LB.

## Acknowledgment

- Rules read and accepted by: `@abaybektursun`, 2026-12-03
