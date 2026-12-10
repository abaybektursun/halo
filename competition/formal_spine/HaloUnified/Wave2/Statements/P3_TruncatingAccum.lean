import Mathlib.Data.Int.Log
import Mathlib.Data.Rat.Floor
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Finset.Range
import Mathlib.Tactic.Ring

/-!
# Problem P3: Sharp Per-Block & Multi-Block Error Bounds for Truncating Block-FMA Accumulation

Pure floating-point numerical analysis over `ℚ`:
A truncating block fused-multiply-add unit takes an accumulator `c` and `k ≤ N` exact
products `x₁, ..., x_k`, aligns every addend to the block maximum exponent `E` with
`F = 23 + neab` fractional bits (`q = 2^(E - F)`), truncates each addend toward zero
in sign-magnitude (`t_i = sgn(x_i) * q * ⌊|x_i| / q⌋`), sums exactly, and rounds the
block sum toward zero to 24 significand bits (`RZ_24`).
-/

namespace HaloUnified.Wave2.Statements.P3

/-- Sign-magnitude truncation of `x ∈ ℚ` to a multiple of step `q > 0`. -/
def truncStep (q x : ℚ) : ℚ :=
  if 0 ≤ x then q * (Int.floor (x / q) : ℚ)
  else -(q * (Int.floor ((-x) / q) : ℚ))

/-- Exact binary exponent `⌊log₂ |x|⌋` for nonzero `x ∈ ℚ`. -/
def binExp (x : ℚ) : ℤ :=
  if x = 0 then 0 else Int.log 2 |x|

/-- Round-toward-zero to 24 significand bits (step `2^(e - 23)` where `e = ⌊log₂ |s|⌋`). -/
def rz24 (s : ℚ) : ℚ :=
  if s = 0 then 0
  else truncStep ((2 : ℚ) ^ (binExp s - 23)) s

/-- Truncating block-FMA evaluation in the normal-operand regime (at least one nonzero addend,
`E` equal to the maximum binary exponent among nonzero addends). -/
def bfmaBlock (neab : Nat) (E : ℤ) (addends : List ℚ) : ℚ :=
  let q : ℚ := (2 : ℚ) ^ (E - (23 + (neab : ℤ)))
  let s : ℚ := (addends.map (truncStep q)).sum
  rz24 s

/-- Sharp per-block error constant `Δ(N, neab)` (Lemma 1). -/
def deltaConst (N neab : Nat) : ℚ :=
  let F : ℤ := 23 + (neab : ℤ)
  max (((N : ℚ) + (2 : ℚ) ^ neab - 1) * (2 : ℚ) ^ (-F))
      (((N : ℚ) - 1) * (2 : ℚ) ^ (-(F + 1)) + (2 : ℚ) ^ (-23 : ℤ))

/-- Unit roundoff `u = 2⁻²⁴` of binary32. -/
def u32 : ℚ := (2 : ℚ) ^ (-24 : ℤ)

/-- Hypothesis that `E` is the exact maximum binary exponent of the nonempty normal addends
`addends` (`addends.length ≤ N + 1`, attaining `x* ∈ addends` with `x* ≠ 0`, `binExp x* = E`,
and every nonzero `x ∈ addends` has `binExp x ≤ E`, and every `x ∈ addends` is an exact
multiple of `2^(binExp x - 23)` — true for every binary32 accumulator and exact 16-bit product). -/
def ValidBlockAddends (N : Nat) (E : ℤ) (addends : List ℚ) : Prop :=
  addends.length ≤ N + 1 ∧
  (∃ x ∈ addends, x ≠ 0 ∧ binExp x = E) ∧
  (∀ x ∈ addends, x ≠ 0 → binExp x ≤ E) ∧
  (∀ x ∈ addends, x ≠ 0 → ∃ m : ℤ, x = (m : ℚ) * (2 : ℚ) ^ (binExp x - 23))

/-- **Spec P3.1 (Profile Constants):**
Exact rational values of `Δ(N, neab)` for the three standard hardware profiles:
`(N=4, neab=0) → 8u`, `(N=8, neab=1) → 9u`, `(N=16, neab=2) → (19/2)u`. -/
def P3_ProfileConstants_Spec : Prop :=
  deltaConst 4 0 = 8 * u32 ∧
  deltaConst 8 1 = 9 * u32 ∧
  deltaConst 16 2 = (19 / 2 : ℚ) * u32

/-- **Spec P3.2 (Lemma 1 — Sharp One-Block Bound, Normal Regime):**
For `1 ≤ N`, any `neab`, and any valid block of `≤ N + 1` addends (accumulator `c` plus
`≤ N` exact products) with true sum `X = addends.sum`, absolute sum `A = (addends.map abs).sum`,
and output `d = bfmaBlock neab E addends`:
  (i) `|X - d| ≤ deltaConst N neab * A`;
  (ii) if every `x ∈ addends` satisfies `0 ≤ x`, then
       `(1 - deltaConst N neab) * X ≤ d ∧ d ≤ X`. -/
def P3_Lemma1_OneBlock_Spec : Prop :=
  ∀ (N neab : Nat) (E : ℤ) (addends : List ℚ),
    1 ≤ N → ValidBlockAddends N E addends →
    let X := addends.sum
    let A := (addends.map (fun x => |x|)).sum
    let d := bfmaBlock neab E addends
    let Δ := deltaConst N neab
    |X - d| ≤ Δ * A ∧
    ((∀ x ∈ addends, 0 ≤ x) → (1 - Δ) * X ≤ d ∧ d ≤ X)

/-- **Spec P3.3 (Theorem 2 — Multi-Block Chain Error Propagation):**
If a sequence of `B` blocks with exact block sums `P_b`, absolute sums `R_b ≥ |P_b|`,
and computed running states `ĉ_b` satisfies `ĉ_0 = 0` and
`|ĉ_{b+1} - (ĉ_b + P_b)| ≤ Δ * (|ĉ_b| + R_b)` for `0 ≤ Δ < 1`, then:
  (i) `|ĉ_B - ∑ P_b| ≤ ((1 + Δ)^B - 1) * ∑ R_b`;
  (ii) if `B * Δ < 1`, then `(1 + Δ)^B - 1 ≤ (B * Δ) / (1 - B * Δ)`;
  (iii) for nonnegative `P_b ≥ 0` and one-sided `(1 - Δ) * (ĉ_b + P_b) ≤ ĉ_{b+1} ≤ ĉ_b + P_b`,
        `(1 - Δ)^B * ∑ P_b ≤ ĉ_B ≤ ∑ P_b`. -/
def P3_Thm2_ChainBound_Spec : Prop :=
  ∀ (B : Nat) (Δ : ℚ) (P R cHat : Nat → ℚ),
    0 ≤ Δ → Δ < 1 → cHat 0 = 0 →
    (∀ b < B, |P b| ≤ R b) →
    (∀ b < B, |cHat (b + 1) - (cHat b + P b)| ≤ Δ * (|cHat b| + R b)) →
    |cHat B - ∑ b ∈ Finset.range B, P b| ≤
      ((1 + Δ) ^ B - 1) * (∑ b ∈ Finset.range B, R b) ∧
    ((B : ℚ) * Δ < 1 → (1 + Δ) ^ B - 1 ≤ ((B : ℚ) * Δ) / (1 - (B : ℚ) * Δ)) ∧
    (((∀ b < B, 0 ≤ P b) ∧
      (∀ b < B, (1 - Δ) * (cHat b + P b) ≤ cHat (b + 1) ∧ cHat (b + 1) ≤ cHat b + P b)) →
      (1 - Δ) ^ B * (∑ b ∈ Finset.range B, P b) ≤ cHat B ∧
      cHat B ≤ ∑ b ∈ Finset.range B, P b)

/-- **Spec P3.4 (Lemma T — Promoted Tile Index Bound):**
Combining `B_t` truncating blocks of per-block factor `Δ ≥ 0` per tile with `T - 1`
round-to-nearest binary32 tile additions of factor `u ≥ 0`: whenever
`θ = B_t * Δ + (T - 1) * u < 1`, we have `(1 + Δ)^B_t * (1 + u)^(T - 1) - 1 ≤ θ / (1 - θ)`. -/
def P3_LemmaT_PromotedIndex_Spec : Prop :=
  ∀ (Bt T : Nat) (Δ u : ℚ),
    0 ≤ Δ → 0 ≤ u → 1 ≤ T →
    let θ := (Bt : ℚ) * Δ + ((T - 1 : Nat) : ℚ) * u
    θ < 1 →
    (1 + Δ) ^ Bt * (1 + u) ^ (T - 1) - 1 ≤ θ / (1 - θ)

end HaloUnified.Wave2.Statements.P3
