# Submission

## Track

- Track: `ft-inkling` | `thinkingmachines/Inkling-2-Mini` (26.4B/3.4B MoE) | `modal`, `white-circle` | `@abaybektursun`
- Branch: `ft-inkling-kernelforge` (`56195904`, 5/5 `dbc5ed00`, base `2e91de0e`), 26/27 kernels | HF: `abayb/inkling-2-mini-kernelforge`

## Thesis & Changes

1. **Loop geometry:** FP32 48/48 `down_proj` (+27MiB): +2.00pp G4; L=1..3 GL(r) KL 13.7-15.7x. `splitmix1` flips 28% `self_attn` BF16 (-10pp S20) -> `--sr-rng cuda_philox` + `restore_option_a_fp32_down_proj` (0.0 diff 1,091; SM103/90/120).
2. **Subspaces & P4 192E:** `W5.2-MiMiMo` (SM90 #1: 96/3,072 exp+9.27MB ctrl, `PASS_ZERO_DRIFT`); `Track 5` (SM120 #1); 192E `soup_s28_s40` -> P4 **`soup_anchor_p4_s24`** (50/50 FP32 soup+S4a SFT+S4b RLVR, 192E x r=32+MiMiMo).
3. **Governance & proofs:** 8-pol WC 7,608+ rows (0 err), 8/8 canary (0/1 FP), 156+ hacks; `v14`(2,631)+S5(3,761)+P4(344) 0 leaks; 49/49 Lean (`competition/formal_spine/`) + `opt-*` proofs (`THM-G1/B9/D3/G4-FIFO/BUG-5/G3`).
4. **Runtime:** **26** default-on (+1 opt-in=**27**, 25 files, **18 families**; 25/25 prod WC: 22 CLEAN, 3 hybrid, 0 hacks), SM90/120 auto-dispatch, `verify_submission.py` 5/5 PASS.

## Verified Results (`--no-allow_tf32`)

| Benchmark | Comparator | Verified Result | Check |
|---|---|---|---|
| **SM90 R2** (bs30,n360) | Base G2.1 0.7333; U 0.5333 | **`W5.2-MiMiMo`: 0.9750** (351/360; .975/.983/.967; V3 97.2%, V4 97.8%, ZS 95.8%, F1.5 21.7%) | +24.17pp RL p=2.98e-8; F1.5 p=0.00338 |
| **SM120 R2** (bs16,n360) | C31 Base G2.1 (75.3/70.8/18.3/2.8%) | **`Track 5` (Unconf.):** **96.11% Corr** (+20.83pp, p=1.43e-15), **91.67% ZS** (p=3.24e-12), **39.44% F1.2** (2.15x, p=3.77e-18), **13.33% F1.5** (4.80x, p=7.46e-11), MutPass +10.37% | vs W5.2 +8.61pp p=3.31e-5; -5.26% holds |
| **P4 `soup_anchor_p4_s24`** *(192E #1)* | Anchor `soup_s28_s40`/Frontier | **S4D SM103:** Opt-A 0.0 diff (1,091), `PASS_ZERO_DRIFT`, 0/344 leaks; **G4 n200: 75.0%/96.0%**; **IFEval: 82.0/87.7%**; **Tier-A 3/4 (+1.589):** S20 95%, R1 66.7%, Dev-6 1.305x, MemFuse 60.2%/68.8%, EM16 2.194x; **H200 W2 Swarm (0B, 4/4 WC):** `ssd` **+11.0%**, `fused_lora` **+14.8-18.3%**, `head_logprobs` **+2.5-12.2%**, `block_attn_res` **+4.0%**. B300 3-op Pareto vs Neon Alone: **1.1044x** vs 1.0866x (1W/2T/0L, 16/16 WC, -33% calls/-20.5% USD; FT T2a 1.175x vs 1.119x `block_attn_res`) SM90 H200: `legacy_b4` 3/3 0B (vs 2/3 Alone/Base), 1.016x, -33% calls, 34/34 WC (`v2_b8` 1/4 pre-cutoff). SM90 C36-P4: IFEval 87/89.6%, G4 75/96%, 3-seed R2 n360 **93.61%** (+20.6pp vs anchor)/91.7% ZS/39.7% F1.2/1.103x, **99.7% WC**. | WC 97/99 (0 sev); Anchor: IFEval 87/91.6%, G4 75.25/96.5%, C34B 94.4%, S5 2x3 93.8% Neon |
| **C21 2x3** (`449264`) | Alone/+Base | **RL lift:** Fable +0.0319x (1.1877x, 95% apply, -33%/-28.5% USD); Neon +0.0115x LB (1.6590x, 85%, -54.5%/-46.9%) | 100% WC 4 tandem (55/57) |
| **C30/30B SM90/120** | Stock OFF | **SM90:** L1024 **-40.18GiB** (1.31/1.46x bwd), SDPO 1.16/1.18x, Comp bs1-16 **1.05-1.08x** (389 t/s), 20/20 **2.34x GM**, Theseus -13.25%. **SM120:** L1024 **96GB OOM rescue**, SDPO L256-2K **1.18-1.87x**, Comp bs1-32 **1.60-1.92x (475 t/s)**, Theseus **56.31 (2.03x)** | 0 breaks/recomp; 49/49 Lean |
| **C33+C35 26-Kernel** | Stock/Comp/Frontier | **C33A 9-fam E2E: 2.40x GM** (29.5x Distill -4.39GB, 13.6x FP8); **C33B H200 4/4:** K21 **4.67x** (-1.28GB), K22 **6.17x**, K23 **5.01x**, K24 **1.40x** comp; **C33C/C35:** 5/5 (`dbc5ed00`, 24/24 **4.945x GM**), K21-24 E2E **3.29x**; **C35 Swarm:** 3/3 H2H vs Fable/Neon, 11/11 WC, **K25** `glm5_dsa` **11.83x E/8.57x C/1.534x Neon (-760MiB)**, **K26** `mtp_accept` **8.07x E/1.191x C/1.179x Fable (-1.50GiB)** | SM90 0B K21-26; 25/25 prod WC; Op7 HOLD |

## Reproduce & Builds On

Run `python scripts/verify_submission.py --mode cpu`, then `run.command` (1x H200, 36m). Train: `finetune.command`. Writeup: https://abayb-post-training-inkling-2-mini.static.hf.space/. Builds on: Halo 1.3.0, Inkling-2-Mini, KernelBench, daVinci-kernel, Theseus, IFEval, SVHT, Spec-Decode, R3, Lean 4.36/Z3.

## Limits

- Base G4 NLL 1.1189/1.1377 (W5.2 +0.052); bs30 `eval_math` 8/16 (bs20 12/16); ctrl +7.5pp ZS vs -7.5pp F1.5.
- **S5/P4 192E:** Anchor 0 SM90 polish (73.1% SM90 R2 vs 97.50% W5.2); S5 2x3 cross-host (`765630`/`449264`); P4 DPO rollback (`K3_KL=0.0299`); P4 n50 G4 0.71 (`promoted:false`)->n200 75/96%; IFEval think leaks: 6 anchor SM103, 5 SM120, 7 P4 SM103 (0 Triton); C34B cached (-5.26%) trails Track 5 F1.2 (adj ties F1.0 66.7%).
- R2 V3/V4 100%-template in-family. OOD SM120 R1: W5.2/Track 5 50% vs Base 58.3%; `arm2` MemFuse 62.5%; 0/3 HaloBench/`gpu_repo`; C28 1.1246x vs 1.1278x; SWE n=6; Op7 held.
- C31 75ms -5.26%; `self_attn` lam=0.67=SVHT; zero-SIGReg 96.67% V4; legacy V7.5 87.22% G1; WC incl 504 5-pol/31 dup/161 unscored; 3/25 prod hybrid (0 hacks); W2 Swarm 3/4 parents fallback (4/4 diffs CLEAN). K01-K11: Theseus CUDA-Graph 0.805x K09, Hopper `MOE_COMPILED=False` K11, ElasticGGLR opt-in, Neon+FT Op4 LB.

## Acknowledgment

- Rules read and accepted by: `@abaybektursun`, 2026-12-03
