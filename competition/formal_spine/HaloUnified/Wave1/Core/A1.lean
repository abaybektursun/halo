import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

namespace HaloUnified.Wave1.Core.A1

/-- Tight worst-case entrywise error coefficient for the THM-A1 §8.6 Prop B two-product scheme
under relative rounding bounds `|δ₁|, |δ₂|, |δ₃| ≤ u` and `|δ₄| ≤ u + u₃₂`. -/
noncomputable def propBTightCoeff (k u u₃₂ : ℝ) : ℝ :=
  (u / (k + 1)) * (1 + k * u) +
  k * u ^ 2 * ((k + 2 + k * u) / (k + 1)) +
  ((u + u₃₂) / (k + 1)) * (1 + k * u) ^ 2 * (1 + u)

/-- Simplified display coefficient written in THM-A1 §8.6 Prop B (before `O(k u₃₂)` terms):
`(2u/(k+1))(1+ku) + k u² (k+2)/(k+1)`. -/
noncomputable def propBManuscriptCoeff (k u : ℝ) : ℝ :=
  (2 * u / (k + 1)) * (1 + k * u) + k * u ^ 2 * ((k + 2) / (k + 1))

end HaloUnified.Wave1.Core.A1
