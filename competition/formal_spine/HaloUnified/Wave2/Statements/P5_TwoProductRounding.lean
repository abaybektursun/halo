import Mathlib.Data.Int.Log
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Ring

/-!
# Problem P5: Two-Product Oblivious Rounding Bounds in (1, 8, 7) Arithmetic

Pure floating-point arithmetic:
Let `𝔽_p = { m * 2^e | m, e ∈ ℤ, |m| < 2^p }` be the unbounded dyadic `p`-bit significand
floating-point lattice (`p = 8` for `(1, 8, 7)` arithmetic, unit roundoff `u = 2⁻⁸`;
`p = 24` for binary32).
1. Proposition A (No Hi/Lo Two-Product Scheme): If an oblivious 2-product scheme has
   `q₂(b₀) = 0` at some `b₀ > 0` (covering every hi/lo split where representable numbers
   have zero low slice), then for `g = q₁(b₀) ∈ 𝔽_8` there exists `a ∈ 𝔽_24 ∩ [1, 2)`
   whose relative error `|p₁ * g - a * b₀| / (a * b₀)` strictly exceeds `2⁻⁹ = u / 2`
   for EVERY `p₁ ∈ 𝔽_8`!
2. Sterbenz Exactness Lemma in `𝔽_p`: If `x, y ∈ 𝔽_p` satisfy `0 < y` and `y / 2 ≤ x ≤ 2 * y`,
   then `x - y ∈ 𝔽_p` exactly.
3. Proposition B Tight Bound & Attainment: Exact 3-term algebraic decomposition, tight
   entrywise bound `(u/(k+1))(1+ku) + k u² (k+2+ku)/(k+1) + (u/(k+1))(1+ku)²(1+u)` (with
   exact binary32 term), and exact attainment witness.
-/

namespace HaloUnified.Wave2.Statements.P5

/-- Unbounded dyadic floating-point lattice `𝔽_p` with `p`-bit signed integer significand. -/
def InDyadic (p : Nat) (x : ℝ) : Prop :=
  ∃ (m : ℤ) (e : ℤ), |m| < (2 : ℤ) ^ p ∧ x = (m : ℝ) * (2 : ℝ) ^ e

/-- **Spec P5.1 (Proposition A — Hi/Lo Two-Product Impossibility > u/2):**
For any `b₀ > 0` and any `g ∈ 𝔽_8`, there exists `a ∈ 𝔽_24` with `1 ≤ a < 2` such that
for EVERY `p₁ ∈ 𝔽_8`, `|p₁ * g - a * b₀| > (2 : ℝ) ^ (-9 : ℤ) * (a * b₀)`.
(Note: if `g = 0`, any `a = 1` gives relative error `1 > 2⁻⁹`; if `g ≠ 0`, picking `a ∈ 𝔽_24 ∩ [1, 2)`
so `a * b₀ / |g|` lands near the midpoint `(2^7 + 1/2) * 2^e` of the first binade forces
distance `> 2⁻⁹ |x|` from every point of `𝔽_8`!) -/
def P5_HiLoImpossibility_Spec : Prop :=
  ∀ (b0 g : ℝ), 0 < b0 → InDyadic 8 g →
    ∃ a : ℝ, InDyadic 24 a ∧ 1 ≤ a ∧ a < 2 ∧
      ∀ p1 : ℝ, InDyadic 8 p1 →
        (2 : ℝ) ^ (-9 : ℤ) * (a * b0) < |p1 * g - a * b0|

/-- **Spec P5.2 (Sterbenz Exactness Lemma in `𝔽_p`):**
For any `p ≥ 1` and `x, y ∈ 𝔽_p` with `0 < y` and `y / 2 ≤ x` and `x ≤ 2 * y`,
the exact difference `x - y` belongs to `𝔽_p`. -/
def P5_SterbenzExact_Spec : Prop :=
  ∀ (p : Nat) (x y : ℝ), 1 ≤ p → InDyadic p x → InDyadic p y →
    0 < y → y / 2 ≤ x → x ≤ 2 * y → InDyadic p (x - y)

/-- **Spec P5.3 (Proposition B — Tight Two-Product Bound & Attainment):**
For `u > 0`, `u₃₂ ≥ 0`, `k ≥ 2`, `a, b ∈ ℝ`, and perturbations `|δ₁|, |δ₂|, |δ₃| ≤ u`, `|δ₄| ≤ u + u₃₂`:
defining `p₁ = a * (k/(k+1)) * (1 + δ₁)`, `p₂ = (a - p₁) * (1 + δ₂)`, `q₁ = b * (1 + δ₃)`,
`q₂ = (b - k * (q₁ - b)) * (1 + δ₄)`:
1. Exact 3-term identity:
   `p₁ q₁ + p₂ q₂ - a b = (p₁ + p₂ - a) b + (q₁ - b)(p₁ - k p₂) + p₂ (q₂ - (b - k(q₁ - b)))`.
2. Tight entrywise bound:
   `|p₁ q₁ + p₂ q₂ - a b| ≤ C_tight(k, u, u₃₂) * |a| * |b|` where
   `C_tight(k, u, u₃₂) = (u/(k+1))*(1+k*u) + k*u^2*((k+2+k*u)/(k+1)) + ((u+u₃₂)/(k+1))*(1+k*u)^2*(1+u)`.
3. Exact attainment: for any `a > 0, b > 0`, choosing `(δ₁, δ₂, δ₃, δ₄) = (-u, u, -u, u + u₃₂)`
   achieves `|p₁ q₁ + p₂ q₂ - a b| = C_tight(k, u, u₃₂) * |a| * |b|` with equality! -/
def P5_PropB_TightBound_Spec : Prop :=
  (∀ (k u u32 a b d1 d2 d3 d4 : ℝ),
    2 ≤ k → 0 < u → 0 ≤ u32 →
    |d1| ≤ u → |d2| ≤ u → |d3| ≤ u → |d4| ≤ u + u32 →
    let p1 := a * (k / (k + 1)) * (1 + d1)
    let p2 := (a - p1) * (1 + d2)
    let q1 := b * (1 + d3)
    let q2 := (b - k * (q1 - b)) * (1 + d4)
    let Ctight :=
      (u / (k + 1)) * (1 + k * u) +
      k * u ^ 2 * ((k + 2 + k * u) / (k + 1)) +
      ((u + u32) / (k + 1)) * (1 + k * u) ^ 2 * (1 + u)
    p1 * q1 + p2 * q2 - a * b =
      (p1 + p2 - a) * b + (q1 - b) * (p1 - k * p2) + p2 * (q2 - (b - k * (q1 - b))) ∧
    |p1 * q1 + p2 * q2 - a * b| ≤ Ctight * |a| * |b|) ∧
  (∀ (k u u32 a b : ℝ),
    2 ≤ k → 0 < u → 0 ≤ u32 → 0 < a → 0 < b →
    let p1 := a * (k / (k + 1)) * (1 + (-u))
    let p2 := (a - p1) * (1 + u)
    let q1 := b * (1 + (-u))
    let q2 := (b - k * (q1 - b)) * (1 + (u + u32))
    let Ctight :=
      (u / (k + 1)) * (1 + k * u) +
      k * u ^ 2 * ((k + 2 + k * u) / (k + 1)) +
      ((u + u32) / (k + 1)) * (1 + k * u) ^ 2 * (1 + u)
    |p1 * q1 + p2 * q2 - a * b| = Ctight * |a| * |b|)

end HaloUnified.Wave2.Statements.P5
