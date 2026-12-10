import HaloUnified.Wave1.Core.E9

open scoped BigOperators Topology
open HaloUnified.Wave1.Core.E9

namespace HaloUnified.Wave1.Statements.E9

/-- Frozen specification for THM-E9 Theorem LP:
For any finite trajectory space `Ω`, `G ≥ 2` i.i.d. rollouts from a differentiable positive
policy `p_θ`, and any `τ_{-g}`-measurable baseline `b_g`, the expected LOO U-statistic gradient
equals `∇_θ U` where `U = J - β (ℓ₀ + ℓ₁ J) E[L]`. -/
def E9_TheoremLP_Spec : Prop :=
  ∀ {Ω E : Type} [Fintype Ω] [NormedAddCommGroup E] [NormedSpace ℝ E]
    {G : ℕ} (_hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R L : Ω → ℝ)
    (b : Fin G → (Fin G → Ω) → ℝ)
    (β ℓ₀ ℓ₁ : ℝ) (θ : E),
    (∀ ω, 0 < p θ ω) →
    (∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) →
    (∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) →
    IsExclMeasurable b →
    expectedGroupGrad p (theoremLPAdvantage R L b β ℓ₀ ℓ₁) θ =
      fderiv ℝ (objectiveU p R L β ℓ₀ ℓ₁) θ

/-- Frozen specification for THM-E9 Corollary 2 (exact expectation of naive length price):
Dropping the chain-rule factor `(1 - β ℓ₁ Lb_g)` yields the frozen-weight 1-form
`∇ J - β (ℓ₀ + ℓ₁ J) ∇ E[L]`. -/
def E9_NaiveFieldExpectation_Spec : Prop :=
  ∀ {Ω E : Type} [Fintype Ω] [NormedAddCommGroup E] [NormedSpace ℝ E]
    {G : ℕ} (_hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R L : Ω → ℝ)
    (b : Fin G → (Fin G → Ω) → ℝ)
    (β ℓ₀ ℓ₁ : ℝ) (θ : E),
    (∀ ω, 0 < p θ ω) →
    (∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) →
    (∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) →
    IsExclMeasurable b →
    expectedGroupGrad p (naiveLengthAdvantage R L b β ℓ₀ ℓ₁) θ =
      naiveOneForm (fun θ' => expectedVal (p θ') R) (fun θ' => expectedVal (p θ') L) β ℓ₀ ℓ₁ θ

/-- Frozen specification for THM-E9 Corollary 2 (Non-exact 1-form obstruction):
If `J` and `EL` are `C^2` at `θ`, `β * ℓ₁ ≠ 0`, and `dJ(u) * dEL(v) ≠ dJ(v) * dEL(u)`
for some tangent vectors `u, v`, then no `C^2` scalar potential `U` satisfies `∇ U = ω`
on any neighborhood of `θ`. -/
def E9_NonExactOneForm_Spec : Prop :=
  ∀ {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (J EL : E → ℝ) (β ℓ₀ ℓ₁ : ℝ) (θ u v : E),
    ContDiffAt ℝ 2 J θ →
    ContDiffAt ℝ 2 EL θ →
    β * ℓ₁ ≠ 0 →
    fderiv ℝ J θ u * fderiv ℝ EL θ v ≠ fderiv ℝ J θ v * fderiv ℝ EL θ u →
    ¬ ∃ U : E → ℝ, ContDiffAt ℝ 2 U θ ∧
        ∀ᶠ θ' in 𝓝 θ, fderiv ℝ U θ' = naiveOneForm J EL β ℓ₀ ℓ₁ θ'

/-- Frozen specification for THM-E9 concrete 2-parameter softmax witness:
The 3-trajectory softmax policy `softmax3` at `θ = (0, 0)` is a genuine probability distribution
with `dJ ∧ dEL ≠ 0`, so for every `β * ℓ₁ ≠ 0`, the naive LOO field has no local `C^2` potential. -/
def E9_ConcreteWitness_Spec : Prop :=
  (∀ θ ω, 0 < softmax3 θ ω) ∧
  (∀ θ, ∑ ω : Fin 3, softmax3 θ ω = 1) ∧
  (fderiv ℝ witnessJ (0, 0) (1, 0) * fderiv ℝ witnessEL (0, 0) (0, 1) ≠
    fderiv ℝ witnessJ (0, 0) (0, 1) * fderiv ℝ witnessEL (0, 0) (1, 0)) ∧
  ∀ β ℓ₀ ℓ₁ : ℝ, β * ℓ₁ ≠ 0 →
    ¬ ∃ U : ℝ × ℝ → ℝ, ContDiffAt ℝ 2 U (0, 0) ∧
        ∀ᶠ θ' in 𝓝 (0, 0), fderiv ℝ U θ' = naiveOneForm witnessJ witnessEL β ℓ₀ ℓ₁ θ'

end HaloUnified.Wave1.Statements.E9
