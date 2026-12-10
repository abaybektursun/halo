import HaloUnified.Wave1.Statements.A1

open HaloUnified.Wave1.Core.A1 HaloUnified.Wave1.Statements.A1

namespace HaloUnified.Wave1.Proofs.A1

/-- Proof of THM-A1 §8.6 Prop B: 3-term identity, Sterbenz cancellation, tight bound,
exact attainment witness, and audit comparison with the manuscript's simplified display. -/
theorem A1_PropB_Sterbenz : A1_PropB_Sterbenz_Spec := by
  have hid : ∀ a b p₁ p₂ q₁ q₂ k : ℝ,
      p₁ * q₁ + p₂ * q₂ - a * b =
        (p₁ + p₂ - a) * b + (q₁ - b) * (p₁ - k * p₂) + p₂ * (q₂ - (b - k * (q₁ - b))) := by
    intros; ring
  have hcancel : ∀ a p₁ p₂ k δ₁ δ₂ : ℝ, k + 1 ≠ 0 →
      p₁ = a * (k / (k + 1)) * (1 + δ₁) →
      p₂ = (a - p₁) * (1 + δ₂) →
      p₁ - k * p₂ = k * a * δ₁ - k * (a - p₁) * δ₂ := by
    intro a p₁ p₂ k δ₁ δ₂ hk1 hp₁ hp₂
    rw [hp₂]
    have h1 : p₁ - k * ((a - p₁) * (1 + δ₂)) = (k + 1) * p₁ - k * a - k * (a - p₁) * δ₂ := by ring
    rw [h1, hp₁]
    field_simp [hk1]
    ring
  refine ⟨hid, hcancel, ?_, ?_, ?_⟩
  · -- Tight entrywise bound
    intro a b p₁ p₂ q₁ q₂ k u u₃₂ δ₁ δ₂ δ₃ δ₄ hk hu hu32 hδ₁ hδ₂ hδ₃ hδ₄ hp₁ hp₂ hq₁ hq₂
    have hk1_pos : 0 < k + 1 := by linarith
    have hk1_ne : k + 1 ≠ 0 := ne_of_gt hk1_pos
    -- Residual a - p₁ = (a / (k + 1)) * (1 - k * δ₁)
    have hres_eq : a - p₁ = (a / (k + 1)) * (1 - k * δ₁) := by
      rw [hp₁]; field_simp [hk1_ne]; ring
    have h1mkδ : |1 - k * δ₁| ≤ 1 + k * u := by
      have h1 : |1 - k * δ₁| ≤ |(1 : ℝ)| + |k * δ₁| := abs_sub 1 (k * δ₁)
      rw [abs_one, abs_mul, abs_of_pos hk] at h1
      nlinarith
    have hres_abs : |a - p₁| ≤ (|a| / (k + 1)) * (1 + k * u) := by
      rw [hres_eq, abs_mul, abs_div, abs_of_pos hk1_pos]
      exact mul_le_mul_of_nonneg_left h1mkδ (by positivity)
    -- Term 1: |(p₁ + p₂ - a) * b|
    have hT1_eq : p₁ + p₂ - a = (a - p₁) * δ₂ := by rw [hp₂]; ring
    have hT1 : |(p₁ + p₂ - a) * b| ≤ ((u / (k + 1)) * (1 + k * u)) * |a| * |b| := by
      rw [hT1_eq, abs_mul, abs_mul]
      have h1 : |a - p₁| * |δ₂| ≤ ((|a| / (k + 1)) * (1 + k * u)) * u :=
        mul_le_mul hres_abs hδ₂ (abs_nonneg _) (by positivity)
      have h2 : |a - p₁| * |δ₂| * |b| ≤ (((|a| / (k + 1)) * (1 + k * u)) * u) * |b| :=
        mul_le_mul_of_nonneg_right h1 (abs_nonneg _)
      calc |a - p₁| * |δ₂| * |b| ≤ (((|a| / (k + 1)) * (1 + k * u)) * u) * |b| := h2
        _ = ((u / (k + 1)) * (1 + k * u)) * |a| * |b| := by ring
    -- Term 2: |(q₁ - b) * (p₁ - k * p₂)|
    have hq1_sub : |q₁ - b| ≤ u * |b| := by
      have : q₁ - b = b * δ₃ := by rw [hq₁]; ring
      rw [this, abs_mul, mul_comm]
      exact mul_le_mul_of_nonneg_right hδ₃ (abs_nonneg _)
    have hp1kp2_abs : |p₁ - k * p₂| ≤ k * u * ((k + 2 + k * u) / (k + 1)) * |a| := by
      rw [hcancel a p₁ p₂ k δ₁ δ₂ hk1_ne hp₁ hp₂]
      have htri : |k * a * δ₁ - k * (a - p₁) * δ₂| ≤ |k * a * δ₁| + |k * (a - p₁) * δ₂| :=
        abs_sub _ _
      have ha1 : |k * a * δ₁| ≤ k * |a| * u := by
        rw [abs_mul, abs_mul, abs_of_pos hk]
        exact mul_le_mul_of_nonneg_left hδ₁ (by positivity)
      have ha2 : |k * (a - p₁) * δ₂| ≤ k * ((|a| / (k + 1)) * (1 + k * u)) * u := by
        rw [abs_mul, abs_mul, abs_of_pos hk]
        have h1 : k * |a - p₁| ≤ k * ((|a| / (k + 1)) * (1 + k * u)) :=
          mul_le_mul_of_nonneg_left hres_abs (le_of_lt hk)
        exact mul_le_mul h1 hδ₂ (abs_nonneg _) (by positivity)
      calc |k * a * δ₁ - k * (a - p₁) * δ₂|
          ≤ k * |a| * u + k * ((|a| / (k + 1)) * (1 + k * u)) * u := by linarith
        _ = k * u * ((k + 2 + k * u) / (k + 1)) * |a| := by field_simp [hk1_ne]; ring
    have hT2 : |(q₁ - b) * (p₁ - k * p₂)| ≤ (k * u ^ 2 * ((k + 2 + k * u) / (k + 1))) * |a| * |b| := by
      rw [abs_mul]
      have hmul := mul_le_mul hq1_sub hp1kp2_abs (abs_nonneg _) (by positivity)
      calc |q₁ - b| * |p₁ - k * p₂|
          ≤ (u * |b|) * (k * u * ((k + 2 + k * u) / (k + 1)) * |a|) := hmul
        _ = (k * u ^ 2 * ((k + 2 + k * u) / (k + 1))) * |a| * |b| := by ring
    -- Term 3: |p₂ * (q₂ - (b - k * (q₁ - b)))|
    have h1pδ2 : |1 + δ₂| ≤ 1 + u := by
      have := abs_add_le (1 : ℝ) δ₂
      rw [abs_one] at this; linarith
    have hp2_abs : |p₂| ≤ (|a| / (k + 1)) * (1 + k * u) * (1 + u) := by
      rw [hp₂, abs_mul]
      exact mul_le_mul hres_abs h1pδ2 (abs_nonneg _) (by positivity)
    have hq2_sub : |q₂ - (b - k * (q₁ - b))| ≤ (u + u₃₂) * (1 + k * u) * |b| := by
      have h1 : q₂ - (b - k * (q₁ - b)) = b * (1 - k * δ₃) * δ₄ := by rw [hq₂, hq₁]; ring
      rw [h1, abs_mul, abs_mul]
      have h1mk3 : |1 - k * δ₃| ≤ 1 + k * u := by
        have htri := abs_sub (1 : ℝ) (k * δ₃)
        rw [abs_one, abs_mul, abs_of_pos hk] at htri
        nlinarith
      have hmul1 : |b| * |1 - k * δ₃| ≤ |b| * (1 + k * u) :=
        mul_le_mul_of_nonneg_left h1mk3 (abs_nonneg _)
      have hmul2 := mul_le_mul hmul1 hδ₄ (abs_nonneg _) (by positivity)
      calc |b| * |1 - k * δ₃| * |δ₄| ≤ |b| * (1 + k * u) * (u + u₃₂) := hmul2
        _ = (u + u₃₂) * (1 + k * u) * |b| := by ring
    have hT3 : |p₂ * (q₂ - (b - k * (q₁ - b)))| ≤
        (((u + u₃₂) / (k + 1)) * (1 + k * u) ^ 2 * (1 + u)) * |a| * |b| := by
      rw [abs_mul]
      have hmul := mul_le_mul hp2_abs hq2_sub (abs_nonneg _) (by positivity)
      calc |p₂| * |q₂ - (b - k * (q₁ - b))|
          ≤ ((|a| / (k + 1)) * (1 + k * u) * (1 + u)) * ((u + u₃₂) * (1 + k * u) * |b|) := hmul
        _ = (((u + u₃₂) / (k + 1)) * (1 + k * u) ^ 2 * (1 + u)) * |a| * |b| := by ring
    -- Combine all 3 terms via triangle inequality
    rw [hid a b p₁ p₂ q₁ q₂ k]
    have htri1 := abs_add_le ((p₁ + p₂ - a) * b + (q₁ - b) * (p₁ - k * p₂))
      (p₂ * (q₂ - (b - k * (q₁ - b))))
    have htri2 := abs_add_le ((p₁ + p₂ - a) * b) ((q₁ - b) * (p₁ - k * p₂))
    unfold propBTightCoeff
    linarith
  · -- Exact attainment witness at δ = (-u, +u, -u, +(u + u₃₂))
    intro a b k u u₃₂ hk hu hu32 ha hb
    have hk1_ne : k + 1 ≠ 0 := by linarith
    dsimp only
    have heq : a * (k / (k + 1)) * (1 - u) * (b * (1 - u)) +
        (a - a * (k / (k + 1)) * (1 - u)) * (1 + u) *
          ((b - k * (b * (1 - u) - b)) * (1 + (u + u₃₂))) - a * b =
        propBTightCoeff k u u₃₂ * a * b := by
      unfold propBTightCoeff
      field_simp [hk1_ne]
      ring
    rw [heq, abs_of_nonneg ha, abs_of_nonneg hb, abs_of_nonneg]
    have hc_nn : 0 ≤ propBTightCoeff k u u₃₂ := by
      unfold propBTightCoeff
      positivity
    positivity
  · -- Concrete numerical audit: exact tight coeff strictly exceeds simplified manuscript display at k = 21, u = 2⁻⁸
    unfold propBManuscriptCoeff propBTightCoeff
    norm_num

end HaloUnified.Wave1.Proofs.A1
