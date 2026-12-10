import HaloUnified.Wave3.Statements.Q1_QuantizedTieFlip
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.LinearCombination
import Mathlib.Algebra.Order.Field.Power
import Mathlib.Algebra.Order.BigOperators.Group.Finset

open HaloUnified.Wave3.Statements.Q1

namespace HaloUnified.Wave3.Proofs.Q1

lemma zpow_shift (a b : ℤ) (n : ℕ) (h : b = a + n) : (2 : ℝ) ^ b = 2 ^ a * 2 ^ n := by
  subst h
  rw [zpow_add₀ (by norm_num), zpow_natCast]

lemma binade (E : ℤ) :
    (2 : ℝ) ^ E = 128 * 2 ^ (E - 7) ∧ (2 : ℝ) ^ (E + 1) = 256 * 2 ^ (E - 7) ∧
      (2 : ℝ) ^ (E - 8) = 2 ^ (E - 7) / 2 := by
  refine ⟨?_, ?_, ?_⟩
  · rw [zpow_shift (E - 7) E 7 (by omega)]; ring
  · rw [zpow_shift (E - 7) (E + 1) 8 (by omega)]; ring
  · rw [zpow_shift (E - 8) (E - 7) 1 (by omega)]; ring

lemma rne_intro {x f u : ℝ} (E k' : ℤ) (hE : (2 : ℝ) ^ (E - 7) = u)
    (h1 : 128 * u ≤ x) (h2 : x < 256 * u) (hk1 : 128 ≤ k') (hk2 : k' ≤ 256)
    (hf : f = (k' : ℝ) * u) (h : |x - f| < u / 2 ∨ (|x - f| = u / 2 ∧ Even k')) :
    IsRNE8Pos x f := by
  obtain ⟨b1, b2, b3⟩ := binade E
  rw [hE] at b1 b2 b3
  refine ⟨E, k', ?_, ?_, hk1, hk2, ?_, ?_⟩
  · rw [b1]; exact h1
  · rw [b2]; exact h2
  · rw [hE]; exact hf
  · rw [b3]; exact h

lemma binade_unique {x : ℝ} {a b : ℤ} (ha1 : (2 : ℝ) ^ a ≤ x) (ha2 : x < (2 : ℝ) ^ (a + 1))
    (hb1 : (2 : ℝ) ^ b ≤ x) (hb2 : x < (2 : ℝ) ^ (b + 1)) : a = b := by
  by_contra hne
  rcases lt_or_gt_of_ne hne with h | h
  · have : (2 : ℝ) ^ (a + 1) ≤ 2 ^ b := zpow_le_zpow_right₀ (by norm_num) (by omega)
    linarith
  · have : (2 : ℝ) ^ (b + 1) ≤ 2 ^ a := zpow_le_zpow_right₀ (by norm_num) (by omega)
    linarith

/-! ### Integer residual facts -/

lemma res_lo (k : ℕ) (h1 : 128 ≤ k) (hk : k ≤ 170) :
    ∃ k' : ℤ, 128 ≤ k' ∧ k' ≤ 256 ∧ 3 * (k : ℤ) + threeTypeResidual k = 2 * k' ∧
      (threeTypeResidual k = 0 ∨ (|threeTypeResidual k| = 1 ∧ Even k')) := by
  unfold threeTypeResidual
  rw [ite_eq_left hk]
  split_ifs with a b
  · exact ⟨(3 * k + 1) / 2, by omega, by omega, by omega,
      Or.inr ⟨by norm_num, by rw [Int.even_iff]; omega⟩⟩
  · exact ⟨(3 * k - 1) / 2, by omega, by omega, by omega,
      Or.inr ⟨by norm_num, by rw [Int.even_iff]; omega⟩⟩
  · exact ⟨3 * k / 2, by omega, by omega, by omega, Or.inl rfl⟩

lemma res_hi (k : ℕ) (hk : ¬ k ≤ 170) (h2 : k ≤ 255) :
    ∃ k' : ℤ, 128 ≤ k' ∧ k' ≤ 256 ∧ 3 * (k : ℤ) + threeTypeResidual k = 4 * k' ∧
      (|threeTypeResidual k| < 2 ∨ (|threeTypeResidual k| = 2 ∧ Even k')) := by
  unfold threeTypeResidual
  rw [ite_eq_right hk]
  split_ifs with a b c d
  · exact ⟨(3 * k + 1) / 4, by omega, by omega, by omega, Or.inl (by norm_num)⟩
  · exact ⟨(3 * k - 1) / 4, by omega, by omega, by omega, Or.inl (by norm_num)⟩
  · exact ⟨(3 * k + 2) / 4, by omega, by omega, by omega,
      Or.inr ⟨by norm_num, by rw [Int.even_iff]; omega⟩⟩
  · exact ⟨(3 * k - 2) / 4, by omega, by omega, by omega,
      Or.inr ⟨by norm_num, by rw [Int.even_iff]; omega⟩⟩
  · exact ⟨3 * k / 4, by omega, by omega, by omega, Or.inl (by norm_num)⟩

lemma res_bound (k : ℕ) (h1 : 128 ≤ k) : 261 * |threeTypeResidual k| ≤ 3 * (k : ℤ) := by
  unfold threeTypeResidual
  split_ifs <;> norm_num <;> omega

lemma res_zero (k : ℕ) (h : 4 ∣ k) : threeTypeResidual k = 0 := by
  unfold threeTypeResidual
  split_ifs <;> first | rfl | omega

lemma tie_cases (k : ℕ) (h1 : 128 ≤ k) (h2 : k ≤ 255) (ht : isThreeTypeTie k = true) :
    ∃ c k' σ : ℤ, (c = 1 ∨ c = 2) ∧ (σ = 1 ∨ σ = -1) ∧ 3 * (k : ℤ) + c * σ = 2 * c * k' ∧
      Even k' ∧ 128 ≤ k' ∧ k' ≤ 256 ∧ 128 ≤ k' - σ ∧ k' - σ ≤ 256 ∧
      256 * c + 1 ≤ 3 * (k : ℤ) ∧ 3 * (k : ℤ) + 1 ≤ 512 * c := by
  have ht' : (k ≤ 170 ∧ k % 2 = 1) ∨ (174 ≤ k ∧ k % 4 = 2) := by
    simpa [isThreeTypeTie] using ht
  rcases ht' with ⟨ha, hb⟩ | ⟨ha, hb⟩
  · by_cases h4 : k % 4 = 1
    · exact ⟨1, (3 * k + 1) / 2, 1, Or.inl rfl, Or.inl rfl, by omega,
        by rw [Int.even_iff]; omega, by omega, by omega, by omega, by omega, by omega, by omega⟩
    · exact ⟨1, (3 * k - 1) / 2, -1, Or.inl rfl, Or.inr rfl, by omega,
        by rw [Int.even_iff]; omega, by omega, by omega, by omega, by omega, by omega, by omega⟩
  · by_cases h8 : k % 8 = 2
    · exact ⟨2, (3 * k + 2) / 4, 1, Or.inr rfl, Or.inl rfl, by omega,
        by rw [Int.even_iff]; omega, by omega, by omega, by omega, by omega, by omega, by omega⟩
    · exact ⟨2, (3 * k - 2) / 4, -1, Or.inr rfl, Or.inr rfl, by omega,
        by rw [Int.even_iff]; omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

/-! ### Q1.1 -/

lemma three_w (k : ℕ) (e t : ℤ) :
    (k : ℝ) * (2 : ℝ) ^ (e - 7) * (3 * (2 : ℝ) ^ t) = 3 * k * (2 : ℝ) ^ (e - 7 + t) := by
  rw [zpow_add₀ (by norm_num)]; ring

lemma three_rne (k : ℕ) (e t : ℤ) (h1 : 128 ≤ k) (h2 : k ≤ 255) :
    IsRNE8Pos (3 * k * (2 : ℝ) ^ (e - 7 + t))
      (((3 * (k : ℤ) + threeTypeResidual k : ℤ) : ℝ) * (2 : ℝ) ^ (e - 7 + t)) := by
  have hupos : (0 : ℝ) < 2 ^ (e - 7 + t) := by positivity
  generalize hu : (2 : ℝ) ^ (e - 7 + t) = u at *
  have hk1 : (128 : ℝ) ≤ k := by exact_mod_cast h1
  have hk2 : (k : ℝ) ≤ 255 := by exact_mod_cast h2
  have hx : ∀ m : ℝ, 3 * (k : ℝ) + (threeTypeResidual k : ℝ) = m →
      |3 * k * u - m * u| = |(threeTypeResidual k : ℝ)| * u := by
    intro m hm
    rw [← hm, show 3 * k * u - (3 * (k : ℝ) + (threeTypeResidual k : ℝ)) * u
      = -((threeTypeResidual k : ℝ) * u) by ring, abs_neg, abs_mul, abs_of_pos hupos]
  by_cases hk : k ≤ 170
  · obtain ⟨k', hk1', hk2', heq, hr⟩ := res_lo k h1 hk
    have hkr : (k : ℝ) ≤ 170 := by exact_mod_cast hk
    have heqR : 3 * (k : ℝ) + (threeTypeResidual k : ℝ) = 2 * k' := by exact_mod_cast heq
    refine rne_intro (u := 2 * u) (e + t + 1) k' ?_ ?_ ?_ hk1' hk2' ?_ ?_
    · rw [zpow_shift (e - 7 + t) _ 1 (by omega), hu]; ring
    · nlinarith
    · nlinarith
    · rw [heq]; push_cast; ring
    · rw [heq, show ((2 * k' : ℤ) : ℝ) * u = (2 * (k' : ℝ)) * u by push_cast; ring, hx _ heqR]
      rcases hr with h0 | ⟨h1', hev⟩
      · left; rw [h0]; simp; positivity
      · right
        refine ⟨?_, hev⟩
        rw [← Int.cast_abs, h1']; push_cast; ring
  · obtain ⟨k', hk1', hk2', heq, hr⟩ := res_hi k hk h2
    have hkr : (171 : ℝ) ≤ k := by exact_mod_cast (by omega : 171 ≤ k)
    have heqR : 3 * (k : ℝ) + (threeTypeResidual k : ℝ) = 4 * k' := by exact_mod_cast heq
    refine rne_intro (u := 4 * u) (e + t + 2) k' ?_ ?_ ?_ hk1' hk2' ?_ ?_
    · rw [zpow_shift (e - 7 + t) _ 2 (by omega), hu]; ring
    · nlinarith
    · nlinarith
    · rw [heq]; push_cast; ring
    · rw [heq, show ((4 * k' : ℤ) : ℝ) * u = (4 * (k' : ℝ)) * u by push_cast; ring, hx _ heqR]
      rcases hr with h0 | ⟨h1', hev⟩
      · left
        have : |(threeTypeResidual k : ℝ)| < 2 := by exact_mod_cast h0
        nlinarith
      · right
        refine ⟨?_, hev⟩
        rw [← Int.cast_abs, h1']; push_cast; ring

lemma three_err (k : ℕ) (e t : ℤ) (h1 : 128 ≤ k) :
    |((3 * (k : ℤ) + threeTypeResidual k : ℤ) : ℝ) * (2 : ℝ) ^ (e - 7 + t)
        - 3 * k * (2 : ℝ) ^ (e - 7 + t)|
      ≤ ((1 : ℝ) / 261) * (3 * k * (2 : ℝ) ^ (e - 7 + t)) := by
  have hupos : (0 : ℝ) < 2 ^ (e - 7 + t) := by positivity
  generalize (2 : ℝ) ^ (e - 7 + t) = u at *
  have hb : 261 * |(threeTypeResidual k : ℝ)| ≤ 3 * (k : ℝ) := by
    exact_mod_cast res_bound k h1
  rw [show ((3 * (k : ℤ) + threeTypeResidual k : ℤ) : ℝ) * u - 3 * k * u
      = (threeTypeResidual k : ℝ) * u by push_cast; ring, abs_mul, abs_of_pos hupos]
  nlinarith

theorem Q1_BlockScaleRoundingClassification : Q1_BlockScaleRoundingClassification_Spec := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k e t h1 h2
    dsimp only
    have hk1 : (128 : ℝ) ≤ k := by exact_mod_cast h1
    have hk2 : (k : ℝ) ≤ 255 := by exact_mod_cast h2
    have hupos : (0 : ℝ) < 2 ^ (e - 7) * 2 ^ t := by positivity
    refine rne_intro (u := 2 ^ (e - 7) * 2 ^ t) (e + t) k ?_ ?_ ?_
      (by exact_mod_cast h1) (by omega) (by push_cast; ring) ?_
    · rw [← zpow_add₀ (by norm_num)]; congr 1; ring
    · nlinarith
    · nlinarith
    · left; simp; positivity
  · intro k e t h1 h2
    dsimp only
    rw [three_w]
    exact ⟨three_rne k e t h1 h2, three_err k e t h1⟩
  · intro e t
    dsimp only
    have hupos : (0 : ℝ) < 2 ^ (e - 7 + t) := by positivity
    rw [show (174 : ℝ) * (2 : ℝ) ^ (e - 7) * (3 * (2 : ℝ) ^ t) = 522 * (2 : ℝ) ^ (e - 7 + t) by
      rw [zpow_add₀ (by norm_num)]; ring]
    rw [show threeTypeResidual 174 = -2 by decide]
    generalize (2 : ℝ) ^ (e - 7 + t) = u at *
    rw [show (((3 * (174 : ℤ) + -2 : ℤ) : ℝ)) * u - 522 * u = -(2 * u) by push_cast; ring,
      abs_neg, abs_of_pos (by positivity)]
    ring
  · decide +kernel
  · decide +kernel
  · intro k e t h1 h2 h4
    dsimp only
    have hz := res_zero k h4
    refine ⟨hz, ?_⟩
    have := three_rne k e t h1 h2
    rw [hz] at this
    rw [three_w]
    convert this using 1
    push_cast; ring

/-! ### Q1.2 -/

lemma grid_unique (e E : ℤ) (k : ℕ) (k' : ℤ) (h1 : 128 ≤ k) (h2 : k ≤ 255)
    (hk1 : 128 ≤ k') (hk2 : k' ≤ 256)
    (h : (k : ℝ) * (2 : ℝ) ^ (e - 7) = (k' : ℝ) * (2 : ℝ) ^ (E - 7)) :
    (E = e ∧ k' = k) ∨ (E = e - 1 ∧ k' = 256 ∧ k = 128) := by
  have hU : (0 : ℝ) < 2 ^ (e - 7) := by positivity
  have hu : (0 : ℝ) < 2 ^ (E - 7) := by positivity
  have a1 : (128 : ℝ) ≤ k := by exact_mod_cast h1
  have a2 : (k : ℝ) ≤ 255 := by exact_mod_cast h2
  have a3 : (128 : ℝ) ≤ k' := by exact_mod_cast hk1
  have a4 : (k' : ℝ) ≤ 256 := by exact_mod_cast hk2
  have hc : E ≤ e - 2 ∨ E = e - 1 ∨ E = e ∨ e + 1 ≤ E := by omega
  rcases hc with hc | hc | hc | hc
  · exfalso
    have m : (2 : ℝ) ^ (E - 7) ≤ 2 ^ (e - 9) := zpow_le_zpow_right₀ (by norm_num) (by omega)
    have s : (2 : ℝ) ^ (e - 7) = 2 ^ (e - 9) * 2 ^ 2 := zpow_shift (e - 9) (e - 7) 2 (by omega)
    nlinarith [mul_nonneg (sub_nonneg.mpr a4) hu.le, mul_nonneg (sub_nonneg.mpr a1) hU.le]
  · subst hc
    right
    have s : (2 : ℝ) ^ (e - 7) = 2 ^ (e - 1 - 7) * 2 ^ 1 :=
      zpow_shift (e - 1 - 7) (e - 7) 1 (by omega)
    rw [s] at h
    have h' : (2 * k : ℝ) = k' := by
      apply mul_right_cancel₀ hu.ne'
      linarith
    have h'' : 2 * (k : ℤ) = k' := by exact_mod_cast h'
    omega
  · subst hc
    left
    have h' : (k : ℝ) = k' := mul_right_cancel₀ hU.ne' h
    have h'' : (k : ℤ) = k' := by exact_mod_cast h'
    exact ⟨rfl, h''.symm⟩
  · exfalso
    have m : (2 : ℝ) ^ (e - 6) ≤ 2 ^ (E - 7) := zpow_le_zpow_right₀ (by norm_num) (by omega)
    have s : (2 : ℝ) ^ (e - 6) = 2 ^ (e - 7) * 2 ^ 1 := zpow_shift (e - 7) (e - 6) 1 (by omega)
    nlinarith [mul_nonneg (sub_nonneg.mpr a3) hu.le, mul_nonneg (sub_nonneg.mpr a2) hU.le]

lemma voronoi (k : ℕ) (e : ℤ) (y : ℝ) (h1 : 128 ≤ k) (h2 : k ≤ 255) :
    IsRNE8Pos y ((k : ℝ) * (2 : ℝ) ^ (e - 7)) ↔
      if Even k then
        (k : ℝ) * (2 : ℝ) ^ (e - 7) - (if k = 128 then (2 : ℝ) ^ (e - 7) / 4 else (2 : ℝ) ^ (e - 7) / 2) ≤ y
          ∧ y ≤ (k : ℝ) * (2 : ℝ) ^ (e - 7) + (2 : ℝ) ^ (e - 7) / 2
      else
        (k : ℝ) * (2 : ℝ) ^ (e - 7) - (if k = 128 then (2 : ℝ) ^ (e - 7) / 4 else (2 : ℝ) ^ (e - 7) / 2) < y
          ∧ y < (k : ℝ) * (2 : ℝ) ^ (e - 7) + (2 : ℝ) ^ (e - 7) / 2 := by
  have a1 : (128 : ℝ) ≤ k := by exact_mod_cast h1
  have a2 : (k : ℝ) ≤ 255 := by exact_mod_cast h2
  have hUpos : (0 : ℝ) < 2 ^ (e - 7) := by positivity
  constructor
  · rintro ⟨E, k', hy1, hy2, hk1, hk2, hf, hd⟩
    obtain ⟨c1, c2, c3⟩ := binade E
    rw [c1] at hy1; rw [c2] at hy2; rw [c3] at hd
    rcases grid_unique e E k k' h1 h2 hk1 hk2 hf with ⟨rfl, rfl⟩ | ⟨rfl, rfl, hk⟩
    · generalize (2 : ℝ) ^ (E - 7) = U at *
      have b1 := mul_nonneg (sub_nonneg.mpr a1) hUpos.le
      have b2 := mul_nonneg (sub_nonneg.mpr a2) hUpos.le
      by_cases h128 : k = 128
      · have hkR : (k : ℝ) * U = 128 * U := by rw [h128]; norm_num
        rw [ite_eq_left (by rw [h128]; decide), ite_eq_left h128]
        rcases hd with hd | ⟨hd, -⟩
        · have := abs_lt.mp hd
          constructor <;> linarith
        · have := (abs_le.mp hd.le)
          constructor <;> linarith
      · have a3 : (129 : ℝ) ≤ k := by exact_mod_cast (by omega : 129 ≤ k)
        rw [ite_eq_right h128]
        rcases hd with hd | ⟨hd, hev⟩
        · have := abs_lt.mp hd
          split_ifs <;> constructor <;> linarith
        · have := (abs_le.mp hd.le)
          rw [ite_eq_left (Int.even_natCast k |>.mp hev)]
          constructor <;> linarith
    · have s : (2 : ℝ) ^ (e - 7) = 2 ^ (e - 1 - 7) * 2 ^ 1 :=
        zpow_shift (e - 1 - 7) (e - 7) 1 (by omega)
      rw [s] at hd ⊢
      generalize (2 : ℝ) ^ (e - 1 - 7) = v at *
      subst hk
      rw [ite_eq_left (by decide), ite_eq_left rfl]
      push_cast at hd ⊢
      rcases hd with hd | ⟨hd, -⟩
      · have := abs_lt.mp hd
        constructor <;> linarith
      · have := (abs_le.mp hd.le)
        constructor <;> linarith
  · intro h
    by_cases h128 : k = 128
    · subst h128
      rw [ite_eq_left (by decide), ite_eq_left rfl] at h
      push_cast at h ⊢
      obtain ⟨hl, hr⟩ := h
      by_cases hy : 128 * (2 : ℝ) ^ (e - 7) ≤ y
      · refine rne_intro e 128 rfl hy (by linarith) (by norm_num) (by norm_num)
          (by push_cast; ring) ?_
        have hle : |y - 128 * (2 : ℝ) ^ (e - 7)| ≤ (2 : ℝ) ^ (e - 7) / 2 :=
          abs_le.mpr ⟨by linarith, by linarith⟩
        rcases lt_or_eq_of_le hle with h | h
        · exact Or.inl h
        · exact Or.inr ⟨h, by decide⟩
      · have s : (2 : ℝ) ^ (e - 7) = 2 ^ (e - 1 - 7) * 2 ^ 1 :=
          zpow_shift (e - 1 - 7) (e - 7) 1 (by omega)
        rw [s] at hl hr hy ⊢
        have hv : (0 : ℝ) < 2 ^ (e - 1 - 7) := by positivity
        refine rne_intro (e - 1) 256 rfl (by linarith) (by linarith) (by norm_num) (by norm_num)
          (by push_cast; ring) ?_
        have hle : |y - 128 * ((2 : ℝ) ^ (e - 1 - 7) * 2 ^ 1)| ≤ (2 : ℝ) ^ (e - 1 - 7) / 2 :=
          abs_le.mpr ⟨by linarith, by linarith⟩
        rcases lt_or_eq_of_le hle with h | h
        · exact Or.inl h
        · exact Or.inr ⟨h, by decide⟩
    · have a3 : (129 : ℝ) ≤ k := by exact_mod_cast (by omega : 129 ≤ k)
      rw [ite_eq_right h128] at h
      generalize hU : (2 : ℝ) ^ (e - 7) = U at *
      have b1 := mul_nonneg (sub_nonneg.mpr a3) hUpos.le
      have b2 := mul_nonneg (sub_nonneg.mpr a2) hUpos.le
      by_cases hev : Even k
      · rw [ite_eq_left hev] at h
        refine rne_intro e k hU (by linarith) (by linarith) (by exact_mod_cast h1) (by omega)
          (by push_cast; ring) ?_
        have hle : |y - (k : ℝ) * U| ≤ U / 2 := abs_le.mpr ⟨by linarith, by linarith⟩
        rcases lt_or_eq_of_le hle with h | h
        · exact Or.inl h
        · exact Or.inr ⟨h, (Int.even_natCast k).mpr hev⟩
      · rw [ite_eq_right hev] at h
        refine rne_intro e k hU (by linarith) (by linarith) (by exact_mod_cast h1) (by omega)
          (by push_cast; ring) ?_
        exact Or.inl (abs_lt.mpr ⟨by linarith, by linarith⟩)

lemma flip (k : ℕ) (e t : ℤ) (ε U : ℝ) (h1 : 128 ≤ k) (h2 : k ≤ 255)
    (ht : isThreeTypeTie k = true) (hε : 0 < ε)
    (hU : Ulp8Pos (3 * k * (2 : ℝ) ^ (e - 7 + t)) U) :
    ∃ (f f' δ : ℝ),
      IsRNE8Pos (3 * k * (2 : ℝ) ^ (e - 7 + t)) f ∧ 0 < |δ| ∧
      |δ| ≤ ε * (3 * k * (2 : ℝ) ^ (e - 7 + t)) ∧ 0 < 3 * k * (2 : ℝ) ^ (e - 7 + t) + δ ∧
      IsRNE8Pos (3 * k * (2 : ℝ) ^ (e - 7 + t) + δ) f' ∧ |f' - f| = U ∧
      (2 : ℝ) ^ (-8 : ℤ) * (3 * k * (2 : ℝ) ^ (e - 7 + t)) < |f' - f| := by
  obtain ⟨c, k', σ, hc, hσ, heq, hev, ha1, ha2, hb1, hb2, hlo, hhi⟩ := tie_cases k h1 h2 ht
  have hupos : (0 : ℝ) < 2 ^ (e - 7 + t) := by positivity
  have hE : (2 : ℝ) ^ (e + t + c - 7) = 2 * (c : ℝ) * 2 ^ (e - 7 + t) := by
    rcases hc with rfl | rfl
    · rw [zpow_shift (e - 7 + t) _ 1 (by omega)]; push_cast; ring
    · rw [zpow_shift (e - 7 + t) _ 2 (by omega)]; push_cast; ring
  obtain ⟨B1, B2, -⟩ := binade (e + t + c)
  rw [hE] at B1 B2
  generalize (2 : ℝ) ^ (e - 7 + t) = u at *
  have hcR : (1 : ℝ) ≤ c := by
    rcases hc with rfl | rfl <;> norm_num
  have hσR : |(σ : ℝ)| = 1 := by
    rcases hσ with rfl | rfl <;> norm_num
  have heqR : 3 * (k : ℝ) + c * σ = 2 * c * k' := by exact_mod_cast heq
  have hloR : 256 * (c : ℝ) + 1 ≤ 3 * k := by exact_mod_cast hlo
  have hhiR : 3 * (k : ℝ) + 1 ≤ 512 * c := by exact_mod_cast hhi
  have hloU : (256 * (c : ℝ) + 1) * u ≤ 3 * k * u := mul_le_mul_of_nonneg_right hloR hupos.le
  have hhiU : (3 * (k : ℝ) + 1) * u ≤ 512 * c * u := mul_le_mul_of_nonneg_right hhiR hupos.le
  have hcu : u ≤ c * u := by nlinarith
  have hwpos : 0 < 3 * (k : ℝ) * u := by nlinarith
  obtain ⟨η, hη⟩ : ∃ η : ℝ, η = min (ε * (3 * k * u)) (u / 2) := ⟨_, rfl⟩
  have hη0 : 0 < η := by rw [hη]; exact lt_min (by positivity) (by positivity)
  have hη1 : η ≤ ε * (3 * k * u) := by rw [hη]; exact min_le_left _ _
  have hη2 : η ≤ u / 2 := by rw [hη]; exact min_le_right _ _
  have hδ : |-(σ : ℝ) * η| = η := by rw [abs_mul, abs_neg, hσR, abs_of_pos hη0]; ring
  have hδl := neg_abs_le (-(σ : ℝ) * η)
  have hδu := le_abs_self (-(σ : ℝ) * η)
  rw [hδ] at hδl hδu
  -- identify the ulp
  obtain ⟨e0, hu1, hu2, rfl⟩ := hU
  have he0 : e0 = e + t + c :=
    binade_unique hu1 hu2 (by rw [B1]; linarith) (by rw [B2]; linarith)
  subst he0
  rw [hE]
  have hdiff : |((k' - σ : ℤ) : ℝ) * (2 * c * u) - (k' : ℝ) * (2 * c * u)| = 2 * c * u := by
    rw [show ((k' - σ : ℤ) : ℝ) * (2 * c * u) - (k' : ℝ) * (2 * c * u)
      = -(σ : ℝ) * (2 * c * u) by push_cast; ring, abs_mul, abs_neg, hσR,
      abs_of_pos (by positivity)]
    ring
  refine ⟨(k' : ℝ) * (2 * c * u), ((k' - σ : ℤ) : ℝ) * (2 * c * u), -(σ : ℝ) * η,
    ?_, ?_, ?_, ?_, ?_, hdiff, ?_⟩
  · refine rne_intro (e + t + c) k' hE (by linarith) (by linarith) ha1 ha2 rfl (Or.inr ⟨?_, hev⟩)
    rw [show 3 * (k : ℝ) * u - k' * (2 * c * u) = -((σ : ℝ) * (c * u)) by
      linear_combination u * heqR, abs_neg, abs_mul, hσR, abs_of_pos (by positivity)]
    ring
  · rw [hδ]; exact hη0
  · rw [hδ]; exact hη1
  · linarith
  · refine rne_intro (e + t + c) (k' - σ) hE (by linarith) (by linarith) hb1 hb2 rfl (Or.inl ?_)
    rw [show 3 * (k : ℝ) * u + -(σ : ℝ) * η - ((k' - σ : ℤ) : ℝ) * (2 * c * u)
      = (σ : ℝ) * (c * u - η) by push_cast; linear_combination u * heqR,
      abs_mul, hσR, abs_of_pos (by linarith)]
    linarith
  · rw [hdiff]
    norm_num
    linarith

theorem Q1_VoronoiMidpointTieFlip : Q1_VoronoiMidpointTieFlip_Spec := by
  refine ⟨?_, ?_, ?_⟩
  · intro k e y h1 h2 _
    dsimp only
    exact voronoi k e y h1 h2
  · intro k e t ε U h1 h2 ht hε
    dsimp only
    rw [three_w]
    exact flip k e t ε U h1 h2 ht hε
  · dsimp only
    refine ⟨?_, ?_, ?_, ?_⟩
    · norm_num
    · refine rne_intro (u := 1 / 128) 0 194 (by norm_num) (by norm_num) (by norm_num)
        (by norm_num) (by norm_num) (by norm_num) (Or.inr ⟨?_, by decide⟩)
      rw [abs_of_neg (by norm_num)]; norm_num
    · refine rne_intro (u := 1 / 128) 0 193 (by norm_num) (by norm_num) (by norm_num)
        (by norm_num) (by norm_num) (by norm_num) (Or.inl ?_)
      rw [abs_of_pos (by norm_num)]; norm_num
    · rw [abs_of_neg (by norm_num)]; norm_num

/-! ### Q1.3 -/

theorem Q1_ThinBilinearContractionOptimality : Q1_ThinBilinearContractionOptimality_Spec := by
  refine ⟨?_, ?_, ?_⟩
  · intro N d s M hN hd hs hM
    have key : 2 * d * M * (N + s) - 2 * N * s * (d + M) =
        2 * N * s * d * M * (1 / N + 1 / s - 1 / d - 1 / M) := by
      field_simp; ring
    refine ⟨key, ?_, ?_⟩
    · have hpos : 0 < 2 * N * s * d * M := by positivity
      rw [← sub_nonneg, key, mul_nonneg_iff_of_pos_left hpos]
      constructor <;> intro h <;> linarith
    · intro h
      have h' : s * (d + M) ≤ d * M := (le_div_iff₀ (by positivity)).mp h
      nlinarith [mul_pos hd hM, mul_pos (mul_pos hd hM) hs, mul_le_mul_of_nonneg_left h' hN.le]
  · intro N d s M hN hd hs hM
    dsimp only
    refine ⟨fun h => ?_, fun h => ?_⟩
    · nlinarith [mul_nonneg hN (sub_nonneg.mpr h), mul_pos hM hd,
        mul_nonneg (mul_nonneg hM.le hd.le) hs]
    · rw [lt_div_iff₀ (sub_pos.mpr h)]
      constructor <;> intro h' <;> nlinarith [mul_pos hM hd]
  · intro E n aM bF bM haM hb hn
    dsimp only
    refine ⟨?_, ?_⟩
    · intro x hx
      have hbpos : 0 < bF - bM := sub_pos.mpr hb
      simp only [ite_eq_right hx.ne']
      by_cases h : x ≤ aM / (bF - bM)
      · rw [ite_eq_left h, min_eq_left]
        have := (le_div_iff₀ hbpos).mp h
        nlinarith
      · rw [ite_eq_right h, min_eq_right]
        have := (div_lt_iff₀ hbpos).mp (not_le.mp h)
        nlinarith
    · exact le_min (Finset.sum_le_sum fun r _ => min_le_left _ _)
        (Finset.sum_le_sum fun r _ => min_le_right _ _)

end HaloUnified.Wave3.Proofs.Q1
