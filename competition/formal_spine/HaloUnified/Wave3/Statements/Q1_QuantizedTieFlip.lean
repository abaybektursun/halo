import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-!
# Problem Q1: Dyadic `(1, 8, 7)` Block-Scale Quantization, Voronoi Midpoint Tie-Flips, and Thin Bilinear Contractions

Pure numerical analysis & discrete floating-point arithmetic:
Let `𝔽_p = { m * 2^e | m, e ∈ ℤ, |m| < 2^p }` be the unbounded dyadic `p`-bit significand
floating-point lattice (`p = 8` for `(1, 8, 7)` arithmetic, unit roundoff `u = 2⁻⁸`),
with round-to-nearest-even relation `IsRNE8Pos` on positive real numbers.
Consider block-scaled 4-bit E2M1 grid codes `c ∈ {1/2, 1, 3/2, 2, 3, 4, 6}` multiplied by
an 8-bit positive normal scale `s = k * 2^(e - 7)` (`128 ≤ k ≤ 255`).

1. `Q1_BlockScaleRoundingClassification`: Exact classification of `rn8(s * c)` across all
   128 significands and all 7 positive E2M1 codes: power-of-two codes are exact; 3-type codes
   have exact residual `threeTypeResidual k`, sharp relative error bound `≤ 1 / 261` attained
   at `k = 174`, exact counts `85 / 128` inexact and `42 / 128` midpoint ties, and exact
   immunity for every 6-bit (including 4-bit `(1, 4, 3)`) scale (`4 ∣ k`).
2. `Q1_VoronoiMidpointTieFlip`: Exact closed/open Voronoi cell characterization of `IsRNE8Pos`,
   arbitrary-small-perturbation tie-flip refuting the absorption bound `|δ| < 2⁻⁹ |w|` across
   every one of the 42 midpoint tie significands (triggering a full ULP jump `> 2⁻⁸ |w|`),
   and an explicit witness at `w = 387 / 256`, `δ = -2⁻²⁴`.
3. `Q1_ThinBilinearContractionOptimality`: Exact 4-cycle harmonic criterion for thin bilinear
   contractions (`s ≤ d * M / (d + M)` optimal for every batch count `N`), exact crossover
   dominance against dense-cotangent materialization (`6 s (d + M) ≤ (15/8) M d`), and
   per-bucket hybrid zero-regression optimality.
-/

namespace HaloUnified.Wave3.Statements.Q1

/-- Unbounded dyadic floating-point lattice `𝔽_p` with `p`-bit signed integer significand. -/
def InDyadic (p : Nat) (x : ℝ) : Prop :=
  ∃ (m : ℤ) (e : ℤ), |m| < (2 : ℤ) ^ p ∧ x = (m : ℝ) * (2 : ℝ) ^ e

/-- Round-to-nearest-even onto the positive `(1, 8, 7)` dyadic lattice `𝔽_8`.
On binade `[2^e, 2^(e+1))`, the grid spacing is `U = 2^(e - 7)` and grid points are
`k * U` for `128 ≤ k ≤ 256`; ties at distance `U / 2 = 2^(e - 8)` break to even `k`. -/
def IsRNE8Pos (x f : ℝ) : Prop :=
  ∃ (e : ℤ) (k : ℤ),
    (2 : ℝ) ^ e ≤ x ∧ x < (2 : ℝ) ^ (e + 1) ∧
    128 ≤ k ∧ k ≤ 256 ∧
    f = (k : ℝ) * (2 : ℝ) ^ (e - 7) ∧
    (|x - f| < (2 : ℝ) ^ (e - 8) ∨ (|x - f| = (2 : ℝ) ^ (e - 8) ∧ Even k))

/-- Unit-in-the-last-place predicate for a positive real `w` in `(1, 8, 7)` arithmetic. -/
def Ulp8Pos (w U : ℝ) : Prop :=
  ∃ e : ℤ, (2 : ℝ) ^ e ≤ w ∧ w < (2 : ℝ) ^ (e + 1) ∧ U = (2 : ℝ) ^ (e - 7)

/-- Exact integer rounding residual `r(k)` for `3 * k` in `(1, 8, 7)` round-to-nearest-even
over `k ∈ {128, ..., 255}`. -/
def threeTypeResidual (k : Nat) : ℤ :=
  if k ≤ 170 then
    if k % 4 = 1 then 1
    else if k % 4 = 3 then -1
    else 0
  else
    if k % 4 = 1 then 1
    else if k % 4 = 3 then -1
    else if k % 8 = 2 then 2
    else if k % 8 = 6 then -2
    else 0

/-- Exact midpoint-tie predicate for 3-type codes on `k ∈ {128, ..., 255}`. -/
def isThreeTypeTie (k : Nat) : Bool :=
  (k ≤ 170 && k % 2 == 1) || (174 ≤ k && k % 4 == 2)

/-- **Spec Q1.1 (Exact `(1, 8, 7)` Block-Scale Rounding Classification & 6-Bit / `(1, 4, 3)` Immunity):**
For every `k ∈ {128, ..., 255}`, `e : ℤ`, and scale `s = k * 2^(e - 7)`:
1. Every power-of-two E2M1 code `c = 2^t` (`t ∈ {-1, 0, 1, 2}`) rounds exactly:
   `IsRNE8Pos (s * (2 : ℝ)^t) (s * (2 : ℝ)^t)`.
2. Every 3-type E2M1 code `c = 3 * 2^t` (`t ∈ {-1, 0, 1}`) rounds to
   `f = (3*k + threeTypeResidual k) * 2^(e - 7 + t)`, with sharp relative error bound
   `|f - s * c| ≤ (1 / 261) * (s * c)`, attained with equality at `k = 174`.
3. Over `Finset.Icc 128 255`: exactly `85` significands have `threeTypeResidual k ≠ 0`,
   and exactly `42` significands satisfy `isThreeTypeTie k = true`.
4. Scale immunity: whenever `4 ∣ k` (every `≤ 6`-bit scale, including every 4-bit `(1, 4, 3)`
   scale where `16 ∣ k`), `threeTypeResidual k = 0` and `IsRNE8Pos (s * (3 * (2 : ℝ)^t)) (s * (3 * (2 : ℝ)^t))`. -/
def Q1_BlockScaleRoundingClassification_Spec : Prop :=
  (∀ (k : Nat) (e t : ℤ), 128 ≤ k → k ≤ 255 →
    let s : ℝ := (k : ℝ) * (2 : ℝ) ^ (e - 7)
    IsRNE8Pos (s * (2 : ℝ) ^ t) (s * (2 : ℝ) ^ t)) ∧
  (∀ (k : Nat) (e t : ℤ), 128 ≤ k → k ≤ 255 →
    let s : ℝ := (k : ℝ) * (2 : ℝ) ^ (e - 7)
    let w : ℝ := s * (3 * (2 : ℝ) ^ t)
    let f : ℝ := (((3 * (k : ℤ) + threeTypeResidual k) : ℤ) : ℝ) * (2 : ℝ) ^ (e - 7 + t)
    IsRNE8Pos w f ∧ |f - w| ≤ ((1 : ℝ) / 261) * w) ∧
  (∀ (e t : ℤ),
    let s : ℝ := (174 : ℝ) * (2 : ℝ) ^ (e - 7)
    let w : ℝ := s * (3 * (2 : ℝ) ^ t)
    let f : ℝ := (((3 * (174 : ℤ) + threeTypeResidual 174) : ℤ) : ℝ) * (2 : ℝ) ^ (e - 7 + t)
    |f - w| = ((1 : ℝ) / 261) * w) ∧
  ((Finset.Icc 128 255).filter (fun k => decide (threeTypeResidual k ≠ 0))).card = 85 ∧
  ((Finset.Icc 128 255).filter (fun k => isThreeTypeTie k)).card = 42 ∧
  (∀ (k : Nat) (e t : ℤ), 128 ≤ k → k ≤ 255 → 4 ∣ k →
    let s : ℝ := (k : ℝ) * (2 : ℝ) ^ (e - 7)
    let w : ℝ := s * (3 * (2 : ℝ) ^ t)
    threeTypeResidual k = 0 ∧ IsRNE8Pos w w)

/-- **Spec Q1.2 (Exact Voronoi Cell & Arbitrary-Small-Perturbation Midpoint Tie-Flip):**
1. *(Uniqueness & Voronoi cell)* For any `k ∈ {128, ..., 255}`, `e : ℤ`, `U = 2^(e - 7)`,
   `f = k * U`, `hMinus = if k = 128 then U / 4 else U / 2`, `hPlus = U / 2`, and any `y > 0`:
   `IsRNE8Pos y f ↔ (if Even k then f - hMinus ≤ y ∧ y ≤ f + hPlus else f - hMinus < y ∧ y < f + hPlus)`.
2. *(Universal midpoint tie-flip refuting `|δ| < 2⁻⁹ |w|`)* For every tie significand `k ∈ [128, 255]`
   with `isThreeTypeTie k = true`, every `e t : ℤ`, every `ε > 0`, and `w = (k * 2^(e - 7)) * (3 * 2^t)`
   with ULP `U` (`Ulp8Pos w U`): there exist `f, f', δ : ℝ` such that `IsRNE8Pos w f`, `0 < |δ| ≤ ε * w`,
   `0 < w + δ`, `IsRNE8Pos (w + δ) f'`, `|f' - f| = U`, and `(2 : ℝ) ^ (-8 : ℤ) * w < |f' - f|`.
3. *(Explicit binary32-scale counterexample)* At `w = 387 / 256` and `δ = -(2 : ℝ) ^ (-24 : ℤ)`:
   `|δ| < (2 : ℝ) ^ (-24 : ℤ) * w`, `IsRNE8Pos w (388 / 256)`, `IsRNE8Pos (w + δ) (386 / 256)`,
   and `|(386 / 256 : ℝ) - 388 / 256| = (2 : ℝ) ^ (-7 : ℤ)`. -/
def Q1_VoronoiMidpointTieFlip_Spec : Prop :=
  (∀ (k : Nat) (e : ℤ) (y : ℝ), 128 ≤ k → k ≤ 255 → 0 < y →
    let U : ℝ := (2 : ℝ) ^ (e - 7)
    let f : ℝ := (k : ℝ) * U
    let hMinus : ℝ := if k = 128 then U / 4 else U / 2
    let hPlus : ℝ := U / 2
    IsRNE8Pos y f ↔
      if Even k then f - hMinus ≤ y ∧ y ≤ f + hPlus
      else f - hMinus < y ∧ y < f + hPlus) ∧
  (∀ (k : Nat) (e t : ℤ) (ε U : ℝ),
    128 ≤ k → k ≤ 255 → isThreeTypeTie k = true → 0 < ε →
    let w : ℝ := ((k : ℝ) * (2 : ℝ) ^ (e - 7)) * (3 * (2 : ℝ) ^ t)
    Ulp8Pos w U →
    ∃ (f f' δ : ℝ),
      IsRNE8Pos w f ∧ 0 < |δ| ∧ |δ| ≤ ε * w ∧ 0 < w + δ ∧
      IsRNE8Pos (w + δ) f' ∧ |f' - f| = U ∧ (2 : ℝ) ^ (-8 : ℤ) * w < |f' - f|) ∧
  (let w : ℝ := 387 / 256
   let δ : ℝ := -((2 : ℝ) ^ (-24 : ℤ))
   |δ| < (2 : ℝ) ^ (-24 : ℤ) * w ∧
   IsRNE8Pos w (388 / 256) ∧
   IsRNE8Pos (w + δ) (386 / 256) ∧
   |((386 / 256 : ℝ) - 388 / 256)| = (2 : ℝ) ^ (-7 : ℤ))

/-- **Spec Q1.3 (Thin Bilinear Contraction Harmonic Criterion, Regime Dominance & Hybrid Optimality):**
1. *(4-cycle harmonic criterion)* For all `N, d, s, M > 0`:
   `2 * d * M * (N + s) - 2 * N * s * (d + M) = 2 * N * s * d * M * (1 / N + 1 / s - 1 / d - 1 / M)`,
   so `2 * N * s * (d + M) ≤ 2 * d * M * (N + s) ↔ 1 / d + 1 / M ≤ 1 / N + 1 / s`.
   In particular, if `s ≤ d * M / (d + M)`, then `2 * N * s * (d + M) < 2 * d * M * (N + s)` for all `N > 0`.
2. *(Regime dominance against dense-cotangent materialization)* For `d, M > 0`, `s ≥ 0`, `N ≥ 0`,
   with `costF N = (33 / 8) * N * M * d + 6 * N * s * (d + M)` and `costM N = 6 * N * M * d + 6 * M * d * s + M * d`:
   - If `6 * s * (d + M) ≤ (15 / 8) * M * d`, then `costF N < costM N` for EVERY `N ≥ 0`.
   - If `(15 / 8) * M * d < 6 * s * (d + M)`, then
     `costF N < costM N ↔ N < M * d * (6 * s + 1) / (6 * s * (d + M) - (15 / 8) * M * d)`.
3. *(Per-bucket hybrid zero-regression)* For any `E : Nat`, bucket sizes `n : Fin E → ℝ` (`n r ≥ 0`),
   and affine costs `cF x = bF * x`, `cM x = if x = 0 then 0 else aM + bM * x` with `aM > 0`, `bF > bM`:
   - For `x > 0`, `min (cF x) (cM x) = if x ≤ aM / (bF - bM) then cF x else cM x`;
   - `(∑ r : Fin E, min (cF (n r)) (cM (n r))) ≤ min (∑ r : Fin E, cF (n r)) (∑ r : Fin E, cM (n r))`. -/
def Q1_ThinBilinearContractionOptimality_Spec : Prop :=
  (∀ (N d s M : ℝ), 0 < N → 0 < d → 0 < s → 0 < M →
    2 * d * M * (N + s) - 2 * N * s * (d + M) =
      2 * N * s * d * M * (1 / N + 1 / s - 1 / d - 1 / M) ∧
    (2 * N * s * (d + M) ≤ 2 * d * M * (N + s) ↔ 1 / d + 1 / M ≤ 1 / N + 1 / s) ∧
    (s ≤ d * M / (d + M) → 2 * N * s * (d + M) < 2 * d * M * (N + s))) ∧
  (∀ (N d s M : ℝ), 0 ≤ N → 0 < d → 0 ≤ s → 0 < M →
    let costF : ℝ := (33 / 8 : ℝ) * N * M * d + 6 * N * s * (d + M)
    let costM : ℝ := 6 * N * M * d + 6 * M * d * s + M * d
    (6 * s * (d + M) ≤ (15 / 8 : ℝ) * M * d → costF < costM) ∧
    ((15 / 8 : ℝ) * M * d < 6 * s * (d + M) →
      (costF < costM ↔ N < M * d * (6 * s + 1) / (6 * s * (d + M) - (15 / 8 : ℝ) * M * d)))) ∧
  (∀ {E : Nat} (n : Fin E → ℝ) (aM bF bM : ℝ),
    0 < aM → bM < bF → (∀ r, 0 ≤ n r) →
    let cF : ℝ → ℝ := fun x => bF * x
    let cM : ℝ → ℝ := fun x => if x = 0 then 0 else aM + bM * x
    (∀ x : ℝ, 0 < x → min (cF x) (cM x) = if x ≤ aM / (bF - bM) then cF x else cM x) ∧
    (∑ r : Fin E, min (cF (n r)) (cM (n r))) ≤ min (∑ r : Fin E, cF (n r)) (∑ r : Fin E, cM (n r)))

end HaloUnified.Wave3.Statements.Q1
