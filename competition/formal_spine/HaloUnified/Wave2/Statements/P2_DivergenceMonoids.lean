import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.LinearAlgebra.LinearIndependent.Defs

/-!
# Problem P2: Streaming Additive Monoids for Exponential-Family Divergences

Pure information theory & real analysis: exact 1-pass additive statistics for paired
softmax probability vectors `p = softmax(x)`, `q = softmax(y)` on `Fin M`, non-negative
2-pass skew Jensen–Shannon decomposition, exact shift stationarity `0 ≤ JSD - J(s') ≤ (s'-s)²/8`,
linear independence of shifted log-mixture curves (the core engine of the `≥ n-1` 1-pass JSD
impossibility theorem), and the exact pilot-shift KL identity.
-/

namespace HaloUnified.Wave2.Statements.P2

noncomputable def Z {M : Nat} (x : Fin M → ℝ) : ℝ := ∑ i : Fin M, Real.exp (x i)

noncomputable def prob {M : Nat} (x : Fin M → ℝ) (i : Fin M) : ℝ := Real.exp (x i) / Z x

noncomputable def kl {M : Nat} (p q : Fin M → ℝ) : ℝ := ∑ i : Fin M, p i * Real.log (p i / q i)

noncomputable def entropy {M : Nat} (p : Fin M → ℝ) : ℝ := - ∑ i : Fin M, p i * Real.log (p i)

noncomputable def phi (t : ℝ) : ℝ := Real.exp t - 1 - t

noncomputable def logMix (lam v : ℝ) : ℝ := Real.log (lam + (1 - lam) * Real.exp v)

noncomputable def skewJSD {M : Nat} (lam : ℝ) (p q : Fin M → ℝ) : ℝ :=
  let m : Fin M → ℝ := fun i => lam * p i + (1 - lam) * q i
  lam * kl p m + (1 - lam) * kl q m

/-- Free-shift functional `J(s')` from Proposition 6. -/
noncomputable def shiftedJ {M : Nat} (lam : ℝ) (x y : Fin M → ℝ) (s' : ℝ) : ℝ :=
  let p := prob x
  let q := prob y
  (-(lam * (∑ i : Fin M, p i * logMix lam (y i - x i + s')))) -
    ((1 - lam) * (∑ i : Fin M, q i * (logMix lam (y i - x i + s') - (y i - x i + s'))))

/-- **Spec P2.1 (One-Pass Additive Monoid Identities):**
For any `M ≥ 1` and real vectors `x, y : Fin M → ℝ`, the 1-pass additive sums
`S₁ = ∑ e^{x_i}`, `S₂ = ∑ e^{y_i}`, `S₃ = ∑ (x_i - y_i) e^{x_i}`, `S₄ = ∑ (x_i - y_i) e^{y_i}`,
`S_α = ∑ e^{α x_i + (1-α) y_i}`, `S_x = ∑ x_i e^{x_i}`, `S_y = ∑ y_i e^{x_i}`
reproduce KL, Jeffreys, the α-affinity `ρ_α`, and entropy-weighted KL `e^{-κ H(p)} KL(p ‖ q)` exactly. -/
def P2_ForwardMonoidIdentities_Spec : Prop :=
  ∀ {M : Nat} [NeZero M] (x y : Fin M → ℝ) (α κ : ℝ),
    let p := prob x
    let q := prob y
    let S1 := ∑ i : Fin M, Real.exp (x i)
    let S2 := ∑ i : Fin M, Real.exp (y i)
    let S3 := ∑ i : Fin M, (x i - y i) * Real.exp (x i)
    let S4 := ∑ i : Fin M, (x i - y i) * Real.exp (y i)
    let Sα := ∑ i : Fin M, Real.exp (α * x i + (1 - α) * y i)
    let Sx := ∑ i : Fin M, x i * Real.exp (x i)
    let Sy := ∑ i : Fin M, y i * Real.exp (x i)
    kl p q = S3 / S1 - Real.log S1 + Real.log S2 ∧
    kl p q + kl q p = S3 / S1 - S4 / S2 ∧
    (∑ i : Fin M, (p i) ^ α * (q i) ^ (1 - α)) = Sα * S1 ^ (-α) * S2 ^ (α - 1) ∧
    Real.exp (-κ * entropy p) * kl p q =
      Real.exp (-κ * (Real.log S1 - Sx / S1)) * ((Sx - Sy) / S1 - Real.log S1 + Real.log S2)

/-- **Spec P2.2 (Non-Negative Two-Pass Skew-JSD Decomposition):**
With `s = log(Z_p / Z_q)` and `v_i = y_i - x_i + s`, `KL(p ‖ m)` and `KL(q ‖ m)` satisfy
exact termwise non-negative decompositions via `φ(t) = e^t - 1 - t ≥ 0`. -/
def P2_JSDNonNegativeTwoPass_Spec : Prop :=
  ∀ {M : Nat} [NeZero M] (x y : Fin M → ℝ) (lam : ℝ),
    0 < lam → lam < 1 →
    let p := prob x
    let q := prob y
    let m : Fin M → ℝ := fun i => lam * p i + (1 - lam) * q i
    let s := Real.log (Z x / Z y)
    let v : Fin M → ℝ := fun i => y i - x i + s
    (∀ t : ℝ, 0 ≤ phi t) ∧
    kl p m = ∑ i : Fin M, p i * phi (logMix lam (v i)) ∧
    kl q m = ∑ i : Fin M, q i * phi (logMix lam (v i) - v i) ∧
    (∀ i : Fin M, 0 ≤ p i * phi (logMix lam (v i))) ∧
    (∀ i : Fin M, 0 ≤ q i * phi (logMix lam (v i) - v i))

/-- **Spec P2.3 (Exact Shift Stationarity & Quadratic Bound):**
For `0 < λ < 1` and true partition log-ratio `s = log(Z_p / Z_q)`:
`J(s) = JSD_λ`, `J'(s) = 0`, `-1/4 ≤ J''(s') < 0` everywhere, and
`0 ≤ JSD_λ(p, q) - J(s') ≤ (s' - s)² / 8` for all `s' ∈ ℝ`. -/
def P2_JSDShiftStationarity_Spec : Prop :=
  ∀ {M : Nat} [NeZero M] (x y : Fin M → ℝ) (lam : ℝ),
    0 < lam → lam < 1 →
    let s := Real.log (Z x / Z y)
    shiftedJ lam x y s = skewJSD lam (prob x) (prob y) ∧
    deriv (shiftedJ lam x y) s = 0 ∧
    (∀ s' : ℝ, -((1 : ℝ) / 4) ≤ deriv (deriv (shiftedJ lam x y)) s' ∧
               deriv (deriv (shiftedJ lam x y)) s' < 0) ∧
    (∀ s' : ℝ, 0 ≤ skewJSD lam (prob x) (prob y) - shiftedJ lam x y s' ∧
               skewJSD lam (prob x) (prob y) - shiftedJ lam x y s' ≤ (s' - s) ^ 2 / 8)

/-- **Spec P2.4 (Linear Independence of Shifted Log-Mixture Curves):**
Core engine of the `≥ n - 1` 1-pass JSD impossibility theorem: for `0 < λ < 1`,
any `d₁ ∈ ℝ`, any nonempty open interval `(a, b)` (`a < b`), and pairwise distinct shifts
`s : Fin K → ℝ`, if `∑_t c_t (ℓ(d + s_t) - ℓ(d₁ + s_t)) = 0` for all `d ∈ (a, b)`,
then `c = 0`. -/
def P2_JSDRationalLinearIndependence_Spec : Prop :=
  ∀ {K : Nat} (lam d1 a b : ℝ) (s c : Fin K → ℝ),
    0 < lam → lam < 1 → a < b → Function.Injective s →
    (∀ d : ℝ, a < d → d < b →
      (∑ t : Fin K, c t * (logMix lam (d + s t) - logMix lam (d1 + s t))) = 0) →
    ∀ t : Fin K, c t = 0

/-- **Spec P2.5 (Exact Pilot-Shift KL Identity):**
For any `c ∈ ℝ`, `∑ p_i φ(y_i - x_i + c) = KL(p ‖ q) + φ(c - s)`,
hence `KL(p ‖ q) ≤ ∑ p_i φ(y_i - x_i + c)` with equality iff `c = s`. -/
def P2_PilotIdentity_Spec : Prop :=
  ∀ {M : Nat} [NeZero M] (x y : Fin M → ℝ) (c : ℝ),
    let p := prob x
    let q := prob y
    let s := Real.log (Z x / Z y)
    (∑ i : Fin M, p i * phi (y i - x i + c)) = kl p q + phi (c - s) ∧
    kl p q ≤ ∑ i : Fin M, p i * phi (y i - x i + c)

end HaloUnified.Wave2.Statements.P2
