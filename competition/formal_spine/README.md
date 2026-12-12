# `halo_lean_unified` — Unified 49-Theorem Lean 4.36 Certification Suite

A single, publication-ready Lean `v4.36.0` / Mathlib `v4.36.0` formal verification repository unifying **Wave 1 (15 theorems)**, **Wave 2 (19 theorems)**, and **Wave 3 / Tier-2 (15 theorems)** across **14 Halo math-vault theorem families** (`THM-A1`, `THM-B1`, `THM-B2`, `THM-B9`, `THM-C2`, `THM-D1`, `THM-D3`, `THM-E3`, `THM-E9`, `THM-E11`, `THM-G2`, `THM-G3`, `THM-G4`, `THM-H2`) and **6 paper targets (`P1–P6`)**.

## Verification Guarantees

- **49 / 49 `SPEC PASS`**: Every proof declaration is verified definitionally (`Meta.isDefEq`) AND kernel-checked (`example : Spec := Proof`) against its frozen specification in `HaloUnified/Audit/CheckSpecs.lean`.
- **49 / 49 `AUDIT PASS`**: Every proof depends **strictly** on the standard Lean 4 axiom whitelist `{propext, Classical.choice, Quot.sound}` (with `G3_Claim5_DoubleBufferingRefutation` and `G3_Claim7_UnimodalityRefutation` constructive over `{propext, Quot.sound}` only).
- **Zero Forbidden Tokens**: Automated static hygiene gate rejects `sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, `native_decide`, `ofReduceBool`, `trustCompiler`, and `sorryAx` across `HaloUnified.lean`, `HaloUnified/Wave1/`, `HaloUnified/Wave2/`, and `HaloUnified/Wave3/`.
- **Zero Mathlib Rebuild (Fast-Path + Cold-Clone Fallback)**: If a prebuilt Mathlib `v4.36.0` cache is already linked at `.lake/packages` (or provided via `HALO_LEAN_PACKAGES_CACHE=/path/to/packages`), verification takes the instant local fast-path (~45.6 s full rebuild with zero downloads). On a fresh cold clone where `.lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean` is absent, `./scripts/verify_all.sh` automatically runs `lake exe cache get` to fetch prebuilt Mathlib `v4.36.0` `.olean` artifacts without compiling Mathlib from source.
- **Epistemic Status**: All 49 declarations carry `halo_contracts` tag `PROVEN_LEAN` in `certificates.json`.

## Quick Verification

### Local Fast-Path (Pre-Populated `.lake/packages`) or Cold-Clone Judge Run

Requires Lean 4 via [`elan`](https://github.com/leanprover/elan) (which automatically selects `leanprover/lean4:v4.36.0` from `lean-toolchain`):

```bash
cd competition/formal_spine
./scripts/verify_all.sh
```

On a fresh git clone, `./scripts/verify_all.sh` automatically executes `lake exe cache get` before `lake build HaloUnified`. If you maintain a shared local Mathlib `v4.36.0` packages cache directory, export `HALO_LEAN_PACKAGES_CACHE=/path/to/packages` to symlink it directly without re-downloading.

Expected final summary line:

```text
Summary: SPEC PASS = 49/49 | AUDIT PASS = 49/49 | FAIL = 0
=== ALL 49/49 UNIFIED LEAN 4.36 VERIFICATION GATES PASSED ===
```

## Exact Rational Errata: `THM-A1 §8.6 Proposition B`

Our machine-checked formalization (`HaloUnified.Wave1.Proofs.A1.A1_PropB_Sterbenz` and `HaloUnified.Wave2.Proofs.P5.P5_PropB_TightBound`) identified and resolved a minor algebraic omission in the simplified display bound of `THM-A1 §8.6 Proposition B` (`THM-A1-semisep-sub3gemm.md`):

- **Exact rational bound correction** at `k = 21`, `u = 2⁻⁸`: the manuscript display coefficient `1037 / 1,441,792` (`7.192438e-4`) omits higher-order `(1 + k u)(1 + u)` / `+k u` factors present in the exact 3-term splitting; the sharp Lean-certified tight bound is `69,639,609 / 94,489,280,512` (`7.370107e-4`) at `u32 = 0` (**`+2.4702%`** relative excess) and `4,563,921,134,777 / 6,192,449,487,634,432` (`7.370139e-4`, `+2.4707%`) at `u32 = 2⁻²⁴`, with exact attainment at `δ = (-u, +u, -u, +(u + u32))`.
- **Optimal integer shift**: minimizing the exact tight bound shifts the optimal integer parameter from **`k* = 22 -> 21`**, validating the manuscript's chosen operating point `k = 21` while preserving every asymptotic `Θ(u^{3/2})` and empirical conclusion.
- **Full errata provenance**: documented in `certificates.json` under `errata_notes` (`THM_A1_8_6_ERRATA.md`).

## Module Layout

| Wave | Module Path | Vault IDs | Paper | Theorems |
| :--- | :--- | :--- | :---: | :---: |
| Wave 1 | `HaloUnified/Wave1/{Core,Statements,Proofs}/E9.lean` | `THM-E9` | `P6` | 4 |
| Wave 1 | `HaloUnified/Wave1/{Core,Statements,Proofs}/H2.lean` | `THM-H2` | `P3` | 5 |
| Wave 1 | `HaloUnified/Wave1/{Core,Statements,Proofs}/G3.lean` | `THM-G3` | `P1` | 4 |
| Wave 1 | `HaloUnified/Wave1/{Core,Statements,Proofs}/B9.lean` | `THM-B9` | `P3` | 1 |
| Wave 1 | `HaloUnified/Wave1/{Core,Statements,Proofs}/A1.lean` | `THM-A1` | `P5` | 1 |
| Wave 2 | `HaloUnified/Wave2/{Statements,Proofs}/P1_BinPacking.lean` | `THM-G2`, `THM-G4` | `P1` | 4 |
| Wave 2 | `HaloUnified/Wave2/{Statements,Proofs}/P2_DivergenceMonoids.lean` | `THM-D1` | `P2` | 5 |
| Wave 2 | `HaloUnified/Wave2/{Statements,Proofs}/P3_TruncatingAccum.lean` | `THM-B9` | `P3` | 4 |
| Wave 2 | `HaloUnified/Wave2/{Statements,Proofs}/P4_MinimaxPolar.lean` | `THM-B1` | `P4` | 3 |
| Wave 2 | `HaloUnified/Wave2/{Statements,Proofs}/P5_TwoProductRounding.lean` | `THM-A1` | `P5` | 3 |
| Wave 3 | `HaloUnified/Wave3/{Statements,Proofs}/Q1_QuantizedTieFlip.lean` | `THM-C2` | `P3` | 3 |
| Wave 3 | `HaloUnified/Wave3/{Statements,Proofs}/Q2_ReweightedScoreFields.lean` | `THM-E3` | `P6` | 3 |
| Wave 3 | `HaloUnified/Wave3/{Statements,Proofs}/Q3_ShrinkageImpossibility.lean` | `THM-E11` | `P6` | 3 |
| Wave 3 | `HaloUnified/Wave3/{Statements,Proofs}/Q4_ShardedDivergenceProtocols.lean` | `THM-D3` | `P2` | 3 |
| Wave 3 | `HaloUnified/Wave3/{Statements,Proofs}/Q5_ShiftedGramPolar.lean` | `THM-B2` | `P4` | 3 |
| Audit | `HaloUnified/Audit/{AxiomCheck,CheckSpecs}.lean` | All 14 | `P1–P6` | **49 / 49** |

## Coverage by Paper Target (`P1–P6`)

| Paper | Title | Vault Theorem IDs | Certified Theorems |
| :---: | :--- | :--- | :---: |
| `P1` | Combinatorial Sequence Packing & Weight-Sync Pipeline Scheduling | `THM-G2`, `THM-G3`, `THM-G4` | 8 |
| `P2` | Streaming Exponential-Family Divergence Monoids & Two-Pass Optimal Shift | `THM-D1`, `THM-D3` | 8 |
| `P3` | Low-Precision Tensor-Core Accumulation & Block-FP4 Quantization Error Bounds | `THM-H2`, `THM-B9`, `THM-C2` | 13 |
| `P4` | Noise-Penalized Minimax Odd-Polynomial Polar Orthogonalization | `THM-B1`, `THM-B2` | 6 |
| `P5` | Sub-3-GEMM Semiseparable Contractions & Oblivious Two-Product Rounding | `THM-A1` | 4 |
| `P6` | Exact Leave-One-Out Policy Gradients & Non-Exact 1-Form Obstructions in RL | `THM-E9`, `THM-E3`, `THM-E11` | 10 |
| **Total** | **All 6 Papers** | **14 Vault Theorem Families** | **49** |

See [`certificates.json`](./certificates.json) for the complete machine-generated registry mapping each declaration to its vault ID, paper target, SHA-256 digests, verified axiom set, and `halo_contracts` epistemic tag (`PROVEN_LEAN`).
