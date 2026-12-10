import HaloUnified.Wave1.Core.A1

open HaloUnified.Wave1.Core.A1

namespace HaloUnified.Wave1.Statements.A1

/-- Frozen specification for THM-A1 §8.6 Prop B (3-term Sterbenz algebraic identity & tight bound):
1. Exact 3-term algebraic splitting identity for all reals `a, b, p₁, p₂, q₁, q₂, k`;
2. Exact Sterbenz cancellation identity `p₁ - k p₂ = k a δ₁ - k (a - p₁) δ₂`;
3. Exact entrywise error bound under the Prop B rounding model (`|δ₁|, |δ₂|, |δ₃| ≤ u`, `|δ₄| ≤ u + u₃₂`);
4. Exact attainment of the tight bound at `δ = (-u, +u, -u, +(u + u₃₂))`;
5. Formal audit finding: at `k = 21, u = 2⁻⁸, u₃₂ = 0`, the exact worst-case coefficient strictly
   exceeds the manuscript's simplified display coefficient (capturing omitted `O(k² u³)` / `(1+ku)(1+u)` terms). -/
def A1_PropB_Sterbenz_Spec : Prop :=
  (∀ a b p₁ p₂ q₁ q₂ k : ℝ,
    p₁ * q₁ + p₂ * q₂ - a * b =
      (p₁ + p₂ - a) * b + (q₁ - b) * (p₁ - k * p₂) + p₂ * (q₂ - (b - k * (q₁ - b)))) ∧
  (∀ a p₁ p₂ k δ₁ δ₂ : ℝ, k + 1 ≠ 0 →
    p₁ = a * (k / (k + 1)) * (1 + δ₁) →
    p₂ = (a - p₁) * (1 + δ₂) →
    p₁ - k * p₂ = k * a * δ₁ - k * (a - p₁) * δ₂) ∧
  (∀ a b p₁ p₂ q₁ q₂ k u u₃₂ δ₁ δ₂ δ₃ δ₄ : ℝ,
    0 < k → 0 ≤ u → 0 ≤ u₃₂ →
    |δ₁| ≤ u → |δ₂| ≤ u → |δ₃| ≤ u → |δ₄| ≤ u + u₃₂ →
    p₁ = a * (k / (k + 1)) * (1 + δ₁) →
    p₂ = (a - p₁) * (1 + δ₂) →
    q₁ = b * (1 + δ₃) →
    q₂ = (b - k * (q₁ - b)) * (1 + δ₄) →
    |p₁ * q₁ + p₂ * q₂ - a * b| ≤ propBTightCoeff k u u₃₂ * |a| * |b|) ∧
  (∀ a b k u u₃₂ : ℝ, 0 < k → 0 ≤ u → 0 ≤ u₃₂ → 0 ≤ a → 0 ≤ b →
    let p₁ := a * (k / (k + 1)) * (1 - u)
    let p₂ := (a - p₁) * (1 + u)
    let q₁ := b * (1 - u)
    let q₂ := (b - k * (q₁ - b)) * (1 + (u + u₃₂))
    |p₁ * q₁ + p₂ * q₂ - a * b| = propBTightCoeff k u u₃₂ * |a| * |b|) ∧
  (propBManuscriptCoeff 21 (1 / 256) < propBTightCoeff 21 (1 / 256) 0)

end HaloUnified.Wave1.Statements.A1
