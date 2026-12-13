# Submission

## Track

- Track: `ft-inkling` | `thinkingmachines/Inkling-2-Mini` (26.4B/3.4B 3-pass MoE) | Partner: `modal`, `white-circle` | Lead: `@abaybektursun`
- Branch: `ft-inkling-kernelforge` @ `f86235f2` (K21-24 `ad4b5f31`, C30 `e9cc315e`, base `2e91de0e`), 766/766 CI + 14/14 CPU

## Thesis & Changes

1. **Loop geometry:** FP32 48/48 `down_proj` (+27 MiB): +2.00pp G4; L=1..3 amplifies GL(r) KL 13.7-15.7x. `splitmix1` flips 28% `self_attn` BF16 (-10pp S20) -> `--sr-rng cuda_philox` + `restore_option_a_fp32_down_proj` (0.0 diff).
2. **3-tier subspaces:** `W5.2-MiMiMo` (SM90 #1: 96/3,072 exp + 9.27MB ctrl over `M8-Fast`, `PASS_ZERO_DRIFT`); `Track 5` (SM120 #1: +18 SM120 RLVR); flagship **`192E x r=32 + MiMiMo` `soup_s28_s40_50_50`** (B300 s28+s40 soup; Opt-A 0.0 diff / 48/48 FP32 SM103/90/120).
3. **Governance & proofs:** Live 8-pol WC scored 6,105 rows (6,077 calls, 0 err) + S5/C34B (`368/368` SM90, `337/340` SM120), 8/8 canary (0/1 FP), 156+ hacks; `v14_recursive` (2,631 core, 0 leaks/26 reg), S5 firewall (3,761 rows, 0 leaks), 49/49 Lean 4.36 (`competition/formal_spine/`).
4. **Runtime (`f86235f2`):** **24** default-on (+1 opt-in = **25**, **23** prod files, **all 18 Halo families**; 23/23 WC: 20 clean, 3 hybrid, 0 hacks), SM90/120 auto-dispatch, `scripts/verify_submission.py`.

## Verified Results (`--no-allow_tf32`)

| Benchmark | Comparator | Verified Result | Check |
|---|---|---|---|
| **SM90 R2** (bs30,n360) | Base G2.1 0.7333; U 0.5333 | **`W5.2-MiMiMo`: 0.9750** (351/360; 0.975/0.983/0.967; V3 97.2%, V4 97.8%, ZS 95.8%, F1.5 21.7%) | +24.17pp RL p=2.98e-8; F1.5 p=0.00338 |
| **SM120 R2** (bs16,n360) | C31 Base G2.1 (75.3% Corr, 70.8% ZS, 18.3% F1.2, 2.8% F1.5) | **`Track 5` (Unconf.):** **96.11% Corr** (+20.83pp, p=1.43e-15), **91.67% ZS** (p=3.24e-12), **39.44% F1.2** (2.15x, p=3.77e-18), **13.33% F1.5** (4.80x, p=7.46e-11), MutPass +10.37% | vs W5.2 +8.61pp p=3.31e-5; -5.26% sens holds |
| **192E Flagship** (`soup_s28_s40`) | Base/W5.2/Track 5 | **Opt-A 0.0 diff** (48/48 FP32, `PASS_ZERO_DRIFT` SM103/90/120); **IFEval 100 85.0%/89.61% SM103 & 87.0%/90.9% SM90** (0 Triton leaks); **G4 n200 74.75% ARC/HS & 96.5% GSM8K SM90 / 95.0% SM103**; **SM103 ATHs:** S20 55% F1.2, EM16 68.8% **1.952x**, R1 **0.726x**; Dev-6 **1.761x**; MemFuse p@4 **71.88%**; **C34B SM120 n360:** AST **98.06%** (p=7.33e-20), Corr **94.44%** (p=7.47e-15; **V4 OOD 95.56% > Track 5**), ZS **90.56%** (V3 91.67%) | **SM90 WC 368/368=100%**; C34B WC 337/340=99.12% (0/340 hacks, s44 100%); **S5 2x3 record 93.75% Neon apply** (-36%/-33% calls, -35%/-26% USD) |
| **C21 2x3** (`449264`) | Alone/+Base | **RL lift:** Fable +0.0319x (1.1877x, 95% apply, -33%/-28.5% USD); Neon +0.0115x LB (1.6590x, 85%, -54.5%/-46.9%) | 100% WC-clean 4 tandem cells (55/57) |
| **OOD/Gen** | Base G4 72/78/96.5% | W5.2 IFEval 32/46.1% (0 leaks); Track 5 G4 72/77.5/96.5%, MemFuse 56.25% ZS/1.1504x, R1 GEMM 9/17 | SM90 G4 0.73/0.94; 49/49 Lean |
| **C30/30B SM90** | Stock OFF | **L=1024 -40.18 GiB (128.3->88.2, 1.31/1.46x bwd)**; SDPO 1.16/1.18x; Eager 1.27-1.35x; **Compiled bs1/8/16 1.056/1.049/1.083x** (389 tok/s, 0 brk) | C30B 20/20 PASS (2.34x GM, 38x K16); Theseus -13.25% |
| **C30 SM120** | Stock OFF | **L=1024 96GB OOM rescue (88.15 GiB)**; SDPO L256/1K/2K **1.18/1.56/1.87x**; Compiled bs1-32 **1.60-1.92x (474.8 tok/s, 0 brk)** | W5.2 Theseus: C1 **56.31** (2.03x OFF) vs C2 51.08 (98.1%) |
| **C33 24-Kernel** (`ad4b5f31`) | Stock/Ind/Prod | **C33A 9 non-Inkling E2E: 2.40x GM** (29.5x Distill -4.39GB, 13.6x FP8 -704MB, 1.81x Qwen3, 1.34x Zaya); **C33B H200 ($0.97) 4/4 PROMOTE:** K21 **4.67x** (-1.28GB), K22 **6.17x**, K23 **5.01x**, K24 **1.40x** comp (0B/12/12 WC); **C33C SM120:** **24/24 PASS (4.798x GM)** & K21-24 E2E **3.29x GM** (-37 to -84% VRAM) | 23/23 WC (20 clean, 3 hybrid, 0 hacks); 14/14 CPU |

## Reproduce

Run `python scripts/verify_submission.py --mode cpu`, then `run.command` (1x H200, 36m). Train: `finetune.command`. Appendix: `HF_SPACE_URL`.

## Limits

- Base G4 NLL 1.1189 SM90/1.1377 SM120 (W5.2 +0.052); bs30 `eval_math` 8/16 (bs20 12/16); ctrl +7.5pp ZS vs -7.5pp F1.5.
- **S5 192E:** `soup_s28_s40` had **0 SM90 polish steps** (`73.1%` SM90 R2 n=360 zero-shot vs `97.50%` W5.2; `1.031x/1.416x` 2x3); S5 2x3 `vs_compile` is **cross-host** (`765630` vs C21 `449264`); SM103 IFEval 6/100 thought leaks (0 Triton); C34B cached (-5.26%) + spec trails Track 5 F1.2 (adj ties F1.0 66.7%).
- R2 V3/V4 are 100%-template in-family. OOD SM120 R1: W5.2/Track 5 50% vs Base 58.3% (GEMM 9/17, 4 OOMs); `arm2` MemFuse 62.5%; 0/3 HaloBench/`gpu_repo`; C28 1.1246x vs 1.1278x; SWE n=6.
- C31 75ms: -5.26% bias; `self_attn` lam=0.67 matches soft-SVHT; zero-SIGReg soup 96.67% V4; legacy V7.5 LoRA 87.22% used G1; 6,105 WC rows incl 504 5-pol/31 dup/161 unscored; 3/23 prod kernels hybrid (0 hacks). C33: Qwen4 QSA eager-only; K23 tie vs Neon; K22/23 abs-tol (24/24 PASS). K01-K11: Theseus `reduce-overhead` 0.805x K09, Hopper `MOE_COMPILED=False` K11, ElasticGGLR opt-in, Neon+FT Op4 LB.

## Acknowledgment

- Rules read and accepted by: `@abaybektursun`, 2026-12-03
