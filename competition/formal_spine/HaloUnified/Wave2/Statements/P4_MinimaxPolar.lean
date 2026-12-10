import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Finset.Basic
import Mathlib.Tactic.Ring

/-!
# Problem P4: Noise-Penalized Minimax Odd Polynomial Chains for the Matrix Polar Factor

Pure numerical linear algebra & approximation theory:
Odd polynomials `p(x) = ∑_{j=0}^q c_j x^(2j+1)` under spectral rounding noise `υ > 0`
with weighted `ℓ₁` perturbation budget `δ_H(c) = υ ∑_{j=1}^q w_j |c_j|` (`w_0 = 0`).
Formalizes:
1. Proposition 1(2): KKT weak-duality global optimality certificate for the linear semi-infinite program.
2. Theorem 2: Exact stall criterion `g_j(ρ) ≤ υ w_j`, cubic progress window `(ρ₋, ρ₊)`,
   closed-form certified horizon `κ_cert = 2 / (1 - √(1 - 4 υ w₁))`, and total collapse
   when `4 υ w₁ ≥ 1`.
3. Theorem 3(1): Centered round-once cubic scheme `S_R` achieving quadratic `O(υ²)` floor
   instead of `O(υ)`.
-/

namespace HaloUnified.Wave2.Statements.P4

/-- Odd polynomial `p_c(x) = ∑_{j=0}^q c_j x^(2j+1)` represented by `c : Fin (q + 1) → ℝ`. -/
def evalOdd {q : Nat} (c : Fin (q + 1) → ℝ) (x : ℝ) : ℝ :=
  ∑ j : Fin (q + 1), c j * x ^ (2 * j.val + 1)

/-- Monomial basis vector `v(x) = (x, x³, ..., x^(2q+1))`. -/
def oddBasis {q : Nat} (x : ℝ) (j : Fin (q + 1)) : ℝ :=
  x ^ (2 * j.val + 1)

/-- Perturbation budget `δ_H(c) = υ ∑_j w_j |c_j|` (with `w 0 = 0` for the linear term). -/
def deltaH {q : Nat} (υ : ℝ) (w c : Fin (q + 1) → ℝ) : ℝ :=
  υ * ∑ j : Fin (q + 1), w j * |c j|

/-- Feasibility for the normalized linear semi-infinite program of Proposition 1. -/
def IsFeasibleLSIP {q : Nat} (ρ υ : ℝ) (w : Fin (q + 1) → ℝ)
    (c : Fin (q + 1) → ℝ) (δ t : ℝ) : Prop :=
  (∀ x : ℝ, ρ ≤ x → x ≤ 1 → evalOdd c x - δ ≥ t) ∧
  (∀ x : ℝ, 0 ≤ x → x ≤ 1 → evalOdd c x + δ ≤ 1) ∧
  deltaH υ w c ≤ δ

/-- Characteristic concave function `g_j(ρ) = ρ (1 - ρ^(2j)) / (1 + ρ)` for `j ≥ 1`. -/
noncomputable def gFunc (j : Nat) (ρ : ℝ) : ℝ :=
  ρ * (1 - ρ ^ (2 * j)) / (1 + ρ)

/-- **Spec P4.1 (Proposition 1(2) — KKT Global Optimality Sufficiency Certificate):**
If `(c, δ, t)` is feasible with active points `xL : Fin mL → ℝ` in `[ρ, 1]` (`p_c(xL i) - δ = t`),
`xU : Fin mU → ℝ` in `[0, 1]` (`p_c(xU i) + δ = 1`), `δ = δ_H(c)`, sign vector `s : Fin (q+1) → ℝ`
with `|s j| ≤ 1` and `s j * c j = |c j|` (subgradient of `|·|`), and multipliers
`lam ≥ 0`, `mu ≥ 0` with `∑ lam = 1` and stationarity
`∀ j, (∑ i, lam i * (-oddBasis (xL i) j + υ * w j * s j)) + (∑ i, mu i * (oddBasis (xU i) j + υ * w j * s j)) = 0`,
then for EVERY feasible `(c', δ', t')`, we have `t' ≤ t`! -/
def P4_KKTGlobalOptimality_Spec : Prop :=
  ∀ {q mL mU : Nat} (ρ υ : ℝ) (w : Fin (q + 1) → ℝ)
    (c : Fin (q + 1) → ℝ) (δ t : ℝ)
    (xL : Fin mL → ℝ) (xU : Fin mU → ℝ)
    (lam : Fin mL → ℝ) (mu : Fin mU → ℝ) (s : Fin (q + 1) → ℝ),
    0 ≤ υ → (∀ j, 0 ≤ w j) →
    IsFeasibleLSIP ρ υ w c δ t →
    (∀ i, ρ ≤ xL i ∧ xL i ≤ 1 ∧ evalOdd c (xL i) - δ = t) →
    (∀ i, 0 ≤ xU i ∧ xU i ≤ 1 ∧ evalOdd c (xU i) + δ = 1) →
    δ = deltaH υ w c →
    (∀ i, 0 ≤ lam i) → (∀ i, 0 ≤ mu i) → (∑ i, lam i = 1) →
    (∀ j, |s j| ≤ 1 ∧ s j * c j = |c j|) →
    (∀ j, (∑ i, lam i * (-oddBasis (xL i) j + υ * w j * s j)) +
          (∑ i, mu i * (oddBasis (xU i) j + υ * w j * s j)) = 0) →
    ∀ (c' : Fin (q + 1) → ℝ) (δ' t' : ℝ),
      IsFeasibleLSIP ρ υ w c' δ' t' → t' ≤ t

/-- **Spec P4.2 (Theorem 2 — Exact Stall Criterion, Progress Window, Horizon & Collapse for `S_H`):**
With `w 0 = 0`, `w j ≥ 0`, `0 < ρ ≤ 1`, `υ > 0`:
1. *(Stall sufficiency)* If `∀ j ≥ 1, g_j(ρ) ≤ υ * w j`, then EVERY feasible `(c, δ, t)` satisfies `t ≤ ρ`
   (and the identity `c = (1, 0, ..., 0)` attains `t = ρ`).
2. *(Stall necessity)* If `∃ j ≥ 1` with `g_j(ρ) > υ * w j` (and `ρ < 1`), then there exists a feasible
   `(c, δ, t)` with `t > ρ`!
3. *(Cubic progress window, horizon & total collapse)* For `j = 1`, `g_1(ρ) = ρ * (1 - ρ)`:
   - When `0 < 4 * υ * w₁ < 1`, setting `ρ₋ = (1 - √(1 - 4 υ w₁)) / 2` and `ρ₊ = (1 + √(1 - 4 υ w₁)) / 2`,
     we have `g_1(ρ) > υ * w₁ ↔ ρ₋ < ρ ∧ ρ < ρ₊`, and `1 / ρ₋ = 2 / (1 - √(1 - 4 υ w₁))`.
   - When `4 * υ * w₁ ≥ 1` and `∀ j : Fin (q + 1), w j ≥ (j.val : ℝ) * w₁` (for `q ≥ 1`),
     for EVERY `ρ ∈ (0, 1]` and EVERY feasible `(c, δ, t)`, `t ≤ ρ` (complete collapse: zero certified progress!). -/
def P4_StandardStallAndHorizon_Spec : Prop :=
  (∀ {q : Nat} (ρ υ : ℝ) (w : Fin (q + 1) → ℝ),
    0 < ρ → ρ ≤ 1 → 0 ≤ υ → w 0 = 0 → (∀ j, 0 ≤ w j) →
    (∀ j : Fin (q + 1), 1 ≤ j.val → gFunc j.val ρ ≤ υ * w j) →
    ∀ (c : Fin (q + 1) → ℝ) (δ t : ℝ), IsFeasibleLSIP ρ υ w c δ t → t ≤ ρ) ∧
  (∀ {q : Nat} (ρ υ : ℝ) (w : Fin (q + 1) → ℝ),
    0 < ρ → ρ < 1 → 0 ≤ υ → w 0 = 0 → (∀ j, 0 ≤ w j) →
    (∃ j : Fin (q + 1), 1 ≤ j.val ∧ gFunc j.val ρ > υ * w j) →
    ∃ (c : Fin (q + 1) → ℝ) (δ t : ℝ), IsFeasibleLSIP ρ υ w c δ t ∧ ρ < t) ∧
  (∀ (ρ υ w1 : ℝ),
    0 < ρ → ρ < 1 → 0 < υ → 0 < w1 → 4 * υ * w1 < 1 →
    let disc := Real.sqrt (1 - 4 * υ * w1)
    let rhoM := (1 - disc) / 2
    let rhoP := (1 + disc) / 2
    (gFunc 1 ρ > υ * w1 ↔ rhoM < ρ ∧ ρ < rhoP) ∧
    (1 / rhoM = 2 / (1 - disc))) ∧
  (∀ {q : Nat} (hq : 1 ≤ q) (ρ υ : ℝ) (w : Fin (q + 1) → ℝ),
    0 < ρ → ρ ≤ 1 → 0 < υ → w 0 = 0 →
    (∀ j : Fin (q + 1), 1 ≤ j.val → w j ≥ (j.val : ℝ) * w ⟨1, by omega⟩) →
    4 * υ * w ⟨1, by omega⟩ ≥ 1 →
    ∀ (c : Fin (q + 1) → ℝ) (δ t : ℝ), IsFeasibleLSIP ρ υ w c δ t → t ≤ ρ)

/-- **Spec P4.3 (Theorem 3(1) — Centered Cubic `S_R` Quadratic `O(υ²)` Floor):**
For the centered Newton–Schulz cubic `p(x) = (3/2) x - (1/2) x³` (`h(y) = (3 - y)/2`,
`g₁ = -1/2`, `g₂ = 0`) on `[l', u'] = [1 - e - υ, 1 + υ]` with `ζ = e + υ`:
1. For all `x ∈ [1 - ζ, 1 + υ]` (with `0 ≤ ζ ≤ 1`, `0 ≤ υ ≤ 1/2`),
   `1 - (3/2) ζ² - (1/2) ζ³ ≤ p(x)` and `p(x) ≤ 1` (for all `x ∈ [0, 1 + υ]` when `υ ≤ 1/2`).
2. With `c₀ = (l'² + u'²)/2`, `r = (u'² - l'²)/2`, `supM = r / 2`, and `δ_R = υ * (1 + υ) * supM`,
   we have `δ_R ≤ υ * (1 + υ) * ζ * (1 + υ/2)` and the certified output ratio
   `r_R = (a - δ_R) / (1 + δ_R)` satisfies:
   `r_R ≥ 1 - ((3/2) ζ² + (1/2) ζ³ + 2 * υ * (1 + υ) * ζ)`.
3. Consequently, for `0 < υ ≤ 1 / 64` and `e₀ = 4 * υ²`, we have `1 - r_R(e₀) ≤ e₀`
   (proving that `S_R`'s certified error floor is `O(υ²)` — at most `4 υ²`, strictly beating
   `S_H`'s `Θ(υ)` floor!). -/
def P4_CentredQuadraticFloor_Spec : Prop :=
  let p : ℝ → ℝ := fun x => (3 / 2 : ℝ) * x - (1 / 2 : ℝ) * x ^ 3
  (∀ (e υ x : ℝ), 0 ≤ e → 0 ≤ υ → e + υ ≤ 1 → υ ≤ 1 / 2 →
    1 - (e + υ) ≤ x → x ≤ 1 + υ →
    1 - (3 / 2 : ℝ) * (e + υ) ^ 2 - (1 / 2 : ℝ) * (e + υ) ^ 3 ≤ p x ∧ p x ≤ 1) ∧
  (∀ (e υ : ℝ), 0 ≤ e → 0 ≤ υ → e + υ ≤ 1 → υ ≤ 1 / 2 →
    let ζ := e + υ
    let l' := 1 - ζ
    let u' := 1 + υ
    let r := (u' ^ 2 - l' ^ 2) / 2
    let δR := υ * u' * (r / 2)
    let a := 1 - (3 / 2 : ℝ) * ζ ^ 2 - (1 / 2 : ℝ) * ζ ^ 3
    let rR := (a - δR) / (1 + δR)
    0 ≤ δR ∧
    rR ≥ 1 - ((3 / 2 : ℝ) * ζ ^ 2 + (1 / 2 : ℝ) * ζ ^ 3 + 2 * υ * (1 + υ) * ζ)) ∧
  (∀ (υ : ℝ), 0 < υ → υ ≤ 1 / 64 →
    let e0 := 4 * υ ^ 2
    let ζ := e0 + υ
    let l' := 1 - ζ
    let u' := 1 + υ
    let r := (u' ^ 2 - l' ^ 2) / 2
    let δR := υ * u' * (r / 2)
    let a := 1 - (3 / 2 : ℝ) * ζ ^ 2 - (1 / 2 : ℝ) * ζ ^ 3
    let rR := (a - δR) / (1 + δR)
    1 - rR ≤ e0)

end HaloUnified.Wave2.Statements.P4
