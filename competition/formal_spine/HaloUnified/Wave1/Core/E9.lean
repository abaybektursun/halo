import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Pi

open scoped BigOperators Topology

namespace HaloUnified.Wave1.Core.E9

/-- Finite-space expectation `E_p[f] = ∑ ω, p ω * f ω`. -/
noncomputable def expectedVal {Ω : Type*} [Fintype Ω] (p : Ω → ℝ) (f : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, p ω * f ω

/-- Theorem LP scalar objective `U(θ) = J(θ) - β (ℓ₀ + ℓ₁ J(θ)) E[L](θ)`. -/
noncomputable def objectiveU {Ω E : Type*} [Fintype Ω]
    (p : E → Ω → ℝ) (R L : Ω → ℝ) (β ℓ₀ ℓ₁ : ℝ) (θ : E) : ℝ :=
  expectedVal (p θ) R - β * (ℓ₀ + ℓ₁ * expectedVal (p θ) R) * expectedVal (p θ) L

/-- Score function `S(θ, ω) = ∇_θ log p(θ, ω)` as a continuous linear functional. -/
noncomputable def scoreFn {Ω E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (θ : E) (ω : Ω) : E →L[ℝ] ℝ :=
  fderiv ℝ (fun θ' => Real.log (p θ' ω)) θ

/-- Leave-one-out mean `(1 / (G - 1)) ∑_{j ≠ g} f(τ_j)`. -/
noncomputable def looMean {Ω : Type*} {G : ℕ} (f : Ω → ℝ) (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  (1 / ((G : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g, f (τ j)

/-- Theorem LP per-rollout advantage with exact chain-rule factor `1 - β ℓ₁ Lb_g`. -/
noncomputable def theoremLPAdvantage {Ω : Type*} {G : ℕ}
    (R L : Ω → ℝ) (b : Fin G → (Fin G → Ω) → ℝ) (β ℓ₀ ℓ₁ : ℝ)
    (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  (1 - β * ℓ₁ * looMean L g τ) * (R (τ g) - b g τ) -
    β * (ℓ₀ + ℓ₁ * looMean R g τ) * (L (τ g) - looMean L g τ)

/-- Naive solve-rate-adaptive length advantage without the chain-rule factor (Corollary 2). -/
noncomputable def naiveLengthAdvantage {Ω : Type*} {G : ℕ}
    (R L : Ω → ℝ) (b : Fin G → (Fin G → Ω) → ℝ) (β ℓ₀ ℓ₁ : ℝ)
    (g : Fin G) (τ : Fin G → Ω) : ℝ :=
  (R (τ g) - b g τ) - β * (ℓ₀ + ℓ₁ * looMean R g τ) * (L (τ g) - looMean L g τ)

/-- Product probability of `G` i.i.d. rollouts `∏_j p(τ_j)`. -/
noncomputable def rolloutProb {Ω : Type*} {G : ℕ} (p : Ω → ℝ) (τ : Fin G → Ω) : ℝ :=
  ∏ j : Fin G, p (τ j)

/-- Expected group policy-gradient estimator `E[(1/G) ∑_g A_g S_g]`. -/
noncomputable def expectedGroupGrad {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ}
    (p : E → Ω → ℝ) (A : Fin G → (Fin G → Ω) → ℝ) (θ : E) : E →L[ℝ] ℝ :=
  ∑ τ : Fin G → Ω,
    rolloutProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G, A g τ • scoreFn p θ (τ g))

/-- Baseline `b_g` depends only on `τ_{-g}` (independent of `τ_g`). -/
def IsExclMeasurable {Ω : Type*} {G : ℕ} (b : Fin G → (Fin G → Ω) → ℝ) : Prop :=
  ∀ g τ τ', (∀ j ≠ g, τ j = τ' j) → b g τ = b g τ'

/-- The frozen-weight differential 1-form `ω = dJ - β (ℓ₀ + ℓ₁ J) dE[L]` (Corollary 2). -/
noncomputable def naiveOneForm {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (J EL : E → ℝ) (β ℓ₀ ℓ₁ : ℝ) (θ : E) : E →L[ℝ] ℝ :=
  fderiv ℝ J θ - (β * (ℓ₀ + ℓ₁ * J θ)) • fderiv ℝ EL θ

/-- Concrete 2-parameter softmax policy on 3 trajectories `Fin 3`. -/
noncomputable def softmax3 (θ : ℝ × ℝ) (ω : Fin 3) : ℝ :=
  let Z := Real.exp θ.1 + Real.exp θ.2 + 1
  match ω.val with
  | 0 => Real.exp θ.1 / Z
  | 1 => Real.exp θ.2 / Z
  | _ => 1 / Z

/-- Concrete rewards `R = (1, 0, 0)` on `Fin 3`. -/
def witnessR (ω : Fin 3) : ℝ :=
  if ω.val = 0 then 1 else 0

/-- Concrete lengths `L = (1, 2, 3)` on `Fin 3`. -/
def witnessL (ω : Fin 3) : ℝ :=
  (ω.val : ℝ) + 1

/-- Expected reward `J(θ)` of the 2-parameter softmax witness. -/
noncomputable def witnessJ (θ : ℝ × ℝ) : ℝ :=
  expectedVal (softmax3 θ) witnessR

/-- Expected length `E[L](θ)` of the 2-parameter softmax witness. -/
noncomputable def witnessEL (θ : ℝ × ℝ) : ℝ :=
  expectedVal (softmax3 θ) witnessL

end HaloUnified.Wave1.Core.E9
