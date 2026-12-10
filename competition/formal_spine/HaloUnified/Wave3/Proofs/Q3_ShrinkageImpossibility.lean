import HaloUnified.Wave3.Statements.Q3_ShrinkageImpossibility
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.LinearCombination
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset

open HaloUnified.Wave3.Statements.Q3

namespace HaloUnified.Wave3.Proofs.Q3

/-! ### Q3.1 : weight invariants -/

theorem cast_m (G n : Nat) (hn : n ≤ G - 1) :
    ((G - 1 - n : Nat) : ℝ) = ((G - 1 : Nat) : ℝ) - (n : ℝ) := by
  rw [Nat.cast_sub hn]

theorem blup_norm (G n : Nat) (k : ℝ) (hG : 2 ≤ G) (hn : n ≤ G - 1) (hk : 0 ≤ k) :
    (n : ℝ) * blupWin G n k + ((G - 1 - n : Nat) : ℝ) * blupWout G n k = 1 := by
  have hG1 : (0 : ℝ) < ((G - 1 : Nat) : ℝ) := by
    have : 0 < G - 1 := by omega
    exact_mod_cast this
  have hm : (0 : ℝ) ≤ ((G - 1 - n : Nat) : ℝ) := Nat.cast_nonneg _
  unfold blupWin blupWout
  by_cases h0 : n = 0
  · subst h0
    simp only [ite_true, Nat.sub_zero]
    field_simp
    simp
  · have hnpos : (0 : ℝ) < (n : ℝ) := by
      have : 0 < n := Nat.pos_of_ne_zero h0
      exact_mod_cast this
    by_cases hk0 : k = 0
    · simp only [h0, hk0, ite_false, ite_true]
      field_simp
      ring
    · have hkpos : 0 < k := lt_of_le_of_ne hk (Ne.symm hk0)
      simp only [h0, hk0, ite_false]
      generalize ((G - 1 - n : Nat) : ℝ) = m at hm
      have hD : 0 < (n : ℝ) * (k / ((n : ℝ) + k)) + m := by positivity
      have hnk : 0 < (n : ℝ) + k := by positivity
      field_simp
      ring

theorem blup_sep (G n : Nat) (k : ℝ) (hG : 2 ≤ G) (hn1 : 1 ≤ n) (hn : n < G - 1) (hk : 0 ≤ k) :
    blupWout G n k < 1 / ((G - 1 : Nat) : ℝ) ∧ 1 / ((G - 1 : Nat) : ℝ) < blupWin G n k := by
  have hnorm := blup_norm G n k hG hn.le hk
  have hc := cast_m G n hn.le
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn1
  have hmpos : (0 : ℝ) < ((G - 1 - n : Nat) : ℝ) := by
    have : 0 < G - 1 - n := by omega
    exact_mod_cast this
  have hG1 : (0 : ℝ) < ((G - 1 : Nat) : ℝ) := by linarith
  have hout : blupWout G n k < 1 / ((G - 1 : Nat) : ℝ) := by
    unfold blupWout
    have h0 : n ≠ 0 := by omega
    by_cases hk0 : k = 0
    · simp only [h0, hk0, ite_false, ite_true]
      positivity
    · have hkpos : 0 < k := lt_of_le_of_ne hk (Ne.symm hk0)
      simp only [h0, hk0, ite_false]
      have hG' : ((G - 1 : Nat) : ℝ) = (n : ℝ) + ((G - 1 - n : Nat) : ℝ) := by linarith
      rw [hG']
      generalize ((G - 1 - n : Nat) : ℝ) = m at hmpos
      have hnk : 0 < (n : ℝ) + k := by positivity
      have hD : 0 < (n : ℝ) * (k / ((n : ℝ) + k)) + m := by positivity
      rw [div_lt_div_iff₀ hD (by positivity)]
      have hz : k / ((n : ℝ) + k) < 1 := by
        rw [div_lt_one hnk]; linarith
      nlinarith [mul_pos hmpos (sub_pos.mpr hz)]
  refine ⟨hout, ?_⟩
  have h1 : ((G - 1 - n : Nat) : ℝ) * blupWout G n k
      < ((G - 1 - n : Nat) : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) :=
    mul_lt_mul_of_pos_left hout hmpos
  have h2 : (n : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) + ((G - 1 - n : Nat) : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) = 1 := by
    rw [hc]; field_simp; ring
  have h3 : (n : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) < (n : ℝ) * blupWin G n k := by linarith
  exact lt_of_mul_lt_mul_left h3 hnpos.le

theorem blup_win_top (G : Nat) (k : ℝ) (hG : 2 ≤ G) (hk : 0 ≤ k) :
    blupWin G (G - 1) k = 1 / ((G - 1 : Nat) : ℝ) := by
  have hnorm := blup_norm G (G - 1) k hG le_rfl hk
  have hG1 : (0 : ℝ) < ((G - 1 : Nat) : ℝ) := by
    have : 0 < G - 1 := by omega
    exact_mod_cast this
  simp only [Nat.sub_self, Nat.cast_zero, zero_mul, add_zero] at hnorm
  field_simp
  linarith

theorem blup_win_ge (G n : Nat) (k : ℝ) (hG : 2 ≤ G) (hn1 : 1 ≤ n) (hn : n ≤ G - 1) (hk : 0 ≤ k) :
    1 / ((G - 1 : Nat) : ℝ) ≤ blupWin G n k := by
  rcases Nat.lt_or_ge n (G - 1) with h | h
  · exact (blup_sep G n k hG hn1 h hk).2.le
  · have : n = G - 1 := le_antisymm hn h
    subst this
    exact (blup_win_top G k hG hk).ge

theorem blup_diff (G n : Nat) (k : ℝ) (hn1 : 1 ≤ n) (hk : 0 < k) :
    blupWin G n k - blupWout G n k =
      ((G - 1 - n : Nat) : ℝ) / (((n : ℝ) + k) * ((n : ℝ) * (k / ((n : ℝ) + k)) + ((G - 1 - n : Nat) : ℝ))) := by
  have hm : (0 : ℝ) ≤ ((G - 1 - n : Nat) : ℝ) := Nat.cast_nonneg _
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn1
  have h0 : n ≠ 0 := by omega
  unfold blupWin blupWout
  simp only [h0, hk.ne', ite_false]
  generalize ((G - 1 - n : Nat) : ℝ) = m at hm
  have hnk : 0 < (n : ℝ) + k := by positivity
  have hD : 0 < (n : ℝ) * (k / ((n : ℝ) + k)) + m := by positivity
  field_simp
  ring

/-- Variance comparison: with affine normalization the weighted square sum dominates LOO. -/
theorem var_ge (n m a b : ℝ) (hnm : 0 < n + m)
    (hab : n * a + m * b = 1) :
    n * (1 / (n + m)) ^ 2 + m * (1 / (n + m)) ^ 2 + n * m * (a - b) ^ 2 / (n + m)
      = n * a ^ 2 + m * b ^ 2 := by
  have h : (n + m) * (n * a ^ 2 + m * b ^ 2) = 1 + n * m * (a - b) ^ 2 := by
    have : (n * a + m * b) ^ 2 = 1 := by rw [hab]; ring
    nlinarith [this]
  field_simp
  nlinarith [h]

theorem binom_pos (N n : Nat) (π : ℝ) (hn : n ≤ N) (h0 : 0 < π) (h1 : π < 1) :
    0 < binomPmf N n π := by
  have h : 0 < 1 - π := by linarith
  unfold binomPmf
  exact mul_pos (mul_pos (Nat.cast_pos.mpr (Nat.choose_pos hn)) (pow_pos h0 _)) (pow_pos h _)

theorem inner_eq (G n : Nat) (k V σ2 κ bstar ι : ℝ) (hG : 2 ≤ G) (hn : n ≤ G - 1) (hk : 0 ≤ k) :
    ι + κ * (((n : ℝ) * blupWin G n k * V + ((G - 1 - n : Nat) : ℝ) * blupWout G n k * V - bstar) ^ 2 +
        ((n : ℝ) * (blupWin G n k) ^ 2 * σ2 + ((G - 1 - n : Nat) : ℝ) * (blupWout G n k) ^ 2 * σ2)) =
    ι + κ * (((n : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) * V +
          ((G - 1 - n : Nat) : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) * V - bstar) ^ 2 +
        ((n : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) ^ 2 * σ2 +
          ((G - 1 - n : Nat) : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) ^ 2 * σ2)) +
      κ * σ2 * ((n : ℝ) * ((G - 1 - n : Nat) : ℝ) * (blupWin G n k - blupWout G n k) ^ 2 /
        ((G - 1 : Nat) : ℝ)) := by
  have hnorm := blup_norm G n k hG hn hk
  have hc := cast_m G n hn
  have hG1 : (0 : ℝ) < ((G - 1 : Nat) : ℝ) := by
    have : 0 < G - 1 := by omega
    exact_mod_cast this
  have hG' : ((G - 1 : Nat) : ℝ) = (n : ℝ) + ((G - 1 - n : Nat) : ℝ) := by linarith
  rw [hG'] at hG1 ⊢
  generalize ((G - 1 - n : Nat) : ℝ) = m at *
  generalize blupWin G n k = a at *
  generalize blupWout G n k = b at *
  have hv := var_ge (n : ℝ) m a b hG1 hnorm
  have e1 : (n : ℝ) * (1 / ((n : ℝ) + m)) * V + m * (1 / ((n : ℝ) + m)) * V = V := by
    field_simp
  have e2 : (n : ℝ) * a * V + m * b * V = V := by linear_combination V * hnorm
  rw [e1, e2]
  linear_combination (-(κ * σ2)) * hv

theorem risk_strict (G : Nat) (π V σ2 κ bstar ι g2 k : ℝ)
    (hG : 3 ≤ G) (hπ0 : 0 < π) (hπ1 : π < 1) (hσ : 0 < σ2) (hκ : 0 < κ) (hg : 0 ≤ g2) (hk : 0 ≤ k) :
    stratumRiskLOO G π V σ2 V σ2 κ bstar ι g2 <
      stratumRisk G π V σ2 V σ2 κ bstar ι g2 (blupWin G · k) (blupWout G · k) := by
  have hG2 : 2 ≤ G := by omega
  have hGpos : (0 : ℝ) < (G : ℝ) := by
    have : 0 < G := by omega
    exact_mod_cast this
  have hG1 : (0 : ℝ) < ((G - 1 : Nat) : ℝ) := by
    have : 0 < G - 1 := by omega
    exact_mod_cast this
  unfold stratumRiskLOO stratumRisk
  dsimp only
  apply sub_lt_sub_right
  apply add_lt_add_of_lt_of_le
  · apply mul_lt_mul_of_pos_left _ (div_pos hπ0 hGpos)
    apply Finset.sum_lt_sum
    · intro n _
      have hn : n.val ≤ G - 1 := by have := n.isLt; omega
      rw [inner_eq G n.val k V σ2 κ bstar ι hG2 hn hk]
      have hb := (binom_pos (G - 1) n.val π hn hπ0 hπ1).le
      have hex : 0 ≤ κ * σ2 * ((n.val : ℝ) * ((G - 1 - n.val : Nat) : ℝ) *
          (blupWin G n.val k - blupWout G n.val k) ^ 2 / ((G - 1 : Nat) : ℝ)) := by positivity
      apply mul_le_mul_of_nonneg_left _ hb
      linarith
    · refine ⟨⟨1, by omega⟩, Finset.mem_univ _, ?_⟩
      have hn : 1 ≤ G - 1 := by omega
      dsimp only
      rw [inner_eq G 1 k V σ2 κ bstar ι hG2 hn hk]
      have hb := binom_pos (G - 1) 1 π hn hπ0 hπ1
      have hsep := blup_sep G 1 k hG2 le_rfl (by omega) hk
      have hm : (0 : ℝ) < ((G - 1 - 1 : Nat) : ℝ) := by
        have : 0 < G - 1 - 1 := by omega
        exact_mod_cast this
      have hd : 0 < blupWin G 1 k - blupWout G 1 k := by linarith
      have hex : 0 < κ * σ2 * (((1 : Nat) : ℝ) * ((G - 1 - 1 : Nat) : ℝ) *
          (blupWin G 1 k - blupWout G 1 k) ^ 2 / ((G - 1 : Nat) : ℝ)) := by positivity
      apply mul_lt_mul_of_pos_left _ hb
      linarith
  · apply mul_le_mul_of_nonneg_left _ (by positivity)
    apply Finset.sum_le_sum
    intro j _
    have hj : j.val ≤ G - 2 := by have := j.isLt; omega
    have hb := (binom_pos (G - 2) j.val π hj hπ0 hπ1).le
    have hw := blup_win_ge G (j.val + 1) k hG2 (by omega) (by omega) hk
    apply mul_le_mul_of_nonneg_left _ hb
    have : (1 / ((G - 1 : Nat) : ℝ)) ^ 2 ≤ (blupWin G (j.val + 1) k) ^ 2 :=
      pow_le_pow_left₀ (by positivity) hw 2
    linarith

theorem sum_split {α : Type} (s : Finset α) (w T T' U U' : α → ℝ) (ι κ : ℝ) :
    ∑ n ∈ s, w n * (ι + κ * (T n + U n)) - ∑ n ∈ s, w n * (ι + κ * (T' n + U' n)) =
      κ * ∑ n ∈ s, w n * (T n - T' n) + κ * ∑ n ∈ s, w n * (U n - U' n) := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun _ _ => by ring)

theorem sum_split2 {α : Type} (s : Finset α) (w a b : α → ℝ) :
    ∑ n ∈ s, w n * (1 + a n) - ∑ n ∈ s, w n * (1 + b n) = ∑ n ∈ s, w n * (a n - b n) := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun _ _ => by ring)

theorem Q3_BLUPExactUnbiasednessAndRiskDecomposition :
    Q3_BLUPExactUnbiasednessAndRiskDecomposition_Spec := by
  refine ⟨fun G n k hG hn hk => ⟨blup_norm G n k hG hn hk, ?_, blup_win_top G k hG hk,
    fun hn1 hlt => ⟨(blup_sep G n k hG hn1 hlt hk).1, (blup_sep G n k hG hn1 hlt hk).2,
      fun hk0 => blup_diff G n k hn1 hk0⟩⟩, ?_,
    fun G π V σ2 κ bstar ι g2 k hG h0 h1 hσ hκ hg hk =>
      risk_strict G π V σ2 κ bstar ι g2 k hG h0 h1 hσ hκ hg hk⟩
  · simp [blupWout]
  · intro G π V σ2 Vbar σbar2 κ bstar ι g2 wi wo _
    simp only [stratumRisk, stratumRiskLOO]
    have h1 := sum_split (Finset.univ : Finset (Fin G)) (fun n => binomPmf (G - 1) n.val π)
      (fun n => ((n.val : ℝ) * wi n.val * V + ((G - 1 - n.val : Nat) : ℝ) * wo n.val * Vbar - bstar) ^ 2)
      (fun n => ((n.val : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) * V +
        ((G - 1 - n.val : Nat) : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) * Vbar - bstar) ^ 2)
      (fun n => (n.val : ℝ) * (wi n.val) ^ 2 * σ2 + ((G - 1 - n.val : Nat) : ℝ) * (wo n.val) ^ 2 * σbar2)
      (fun n => (n.val : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) ^ 2 * σ2 +
        ((G - 1 - n.val : Nat) : ℝ) * (1 / ((G - 1 : Nat) : ℝ)) ^ 2 * σbar2) ι κ
    have h2 := sum_split2 (Finset.univ : Finset (Fin (G - 1))) (fun j => binomPmf (G - 2) j.val π)
      (fun j => (wi (j.val + 1)) ^ 2) (fun _ => (1 / ((G - 1 : Nat) : ℝ)) ^ 2)
    beta_reduce at h1 h2
    linear_combination (π / (G : ℝ)) * h1 + (((G - 1 : Nat) : ℝ) / (G : ℝ)) * π ^ 2 * g2 * h2

/-! ### Q3.2 -/

theorem cs_lemma {A : Nat} (p Q e : Fin A → ℝ) (κ V : ℝ)
    (hp : ∀ a, 0 ≤ p a) (hp1 : ∑ a : Fin A, p a = 1) (hκ : 0 < κ)
    (hκd : ∑ a : Fin A, p a * e a = κ) (hVd : ∑ a : Fin A, p a * Q a = V) :
    |(∑ a : Fin A, p a * Q a * e a) / κ - V| ≤
      Real.sqrt (∑ a : Fin A, p a * (Q a - V) ^ 2) *
      Real.sqrt (∑ a : Fin A, p a * (e a - κ) ^ 2) / κ := by
  have hexp : ∀ a, p a * (Q a - V) * (e a - κ) =
      p a * Q a * e a - κ * (p a * Q a) - V * (p a * e a) + V * κ * p a := by
    intro a; ring
  have hcov : ∑ a : Fin A, p a * (Q a - V) * (e a - κ) = (∑ a : Fin A, p a * Q a * e a) - κ * V := by
    simp only [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hp1, hκd, hVd]
    ring
  have hcs : (∑ a : Fin A, p a * (Q a - V) * (e a - κ)) ^ 2 ≤
      (∑ a : Fin A, p a * (Q a - V) ^ 2) * (∑ a : Fin A, p a * (e a - κ) ^ 2) :=
    Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _
      (fun a _ => mul_nonneg (hp a) (sq_nonneg _)) (fun a _ => mul_nonneg (hp a) (sq_nonneg _))
      (fun a _ => le_of_eq (by ring))
  have habs : |∑ a : Fin A, p a * (Q a - V) * (e a - κ)| ≤
      Real.sqrt (∑ a : Fin A, p a * (Q a - V) ^ 2) * Real.sqrt (∑ a : Fin A, p a * (e a - κ) ^ 2) := by
    rw [← Real.sqrt_mul (Finset.sum_nonneg (fun a _ => mul_nonneg (hp a) (sq_nonneg _)))]
    exact Real.abs_le_sqrt hcs
  have hrw : (∑ a : Fin A, p a * Q a * e a) / κ - V =
      (∑ a : Fin A, p a * (Q a - V) * (e a - κ)) / κ := by
    rw [hcov]; field_simp
  rw [hrw, abs_div, abs_of_pos hκ]
  exact div_le_div_of_nonneg_right habs hκ.le

/-! ### Q3.3 -/

theorem tree_inner (p0 : Fin 2 → ℝ) (p1 : Fin 2 → Fin 2 → ℝ) (R : Fin 2 × Fin 2 → ℝ)
    (h a : Fin 2) (hp1 : ∀ z0, ∑ z1 : Fin 2, p1 z0 z1 = 1)
    (β : Fin 2 × Fin 2 → ℝ) (hβ : β (h, 1) = β (h, 0)) :
    ∑ x : Fin 2 × Fin 2, tree2Prob p0 p1 x *
        (if x.1 = h then (R x - β x) * tree2Score1 p1 h x.2 a else 0) =
      ∑ z1 : Fin 2, p0 h * p1 h z1 * R (h, z1) * tree2Score1 p1 h z1 a := by
  have hs := hp1 h
  rw [Fintype.sum_prod_type]
  simp only [Fin.sum_univ_two, tree2Prob, tree2Score1] at hs ⊢
  rcases Fin.exists_fin_two.mp ⟨h, rfl⟩ with rfl | rfl <;>
  rcases Fin.exists_fin_two.mp ⟨a, rfl⟩ with rfl | rfl <;>
  simp <;> rw [hβ]
  · linear_combination p0 0 * β (0, 0) * p1 0 0 * hs
  · linear_combination p0 0 * β (0, 0) * p1 0 1 * hs
  · linear_combination p0 1 * β (1, 0) * p1 1 0 * hs
  · linear_combination p0 1 * β (1, 0) * p1 1 1 * hs

theorem tree_unbiased {G : Nat} (p0 : Fin 2 → ℝ) (p1 : Fin 2 → Fin 2 → ℝ)
    (R : Fin 2 × Fin 2 → ℝ) (b : Fin G → (Fin G → Fin 2 × Fin 2) → ℝ) (h a : Fin 2)
    (hG : 2 ≤ G) (hp0 : ∑ z0 : Fin 2, p0 z0 = 1) (hp1 : ∀ z0, ∑ z1 : Fin 2, p1 z0 z1 = 1)
    (hb : ∀ g τ1 τ2, (τ1 g).1 = (τ2 g).1 → (∀ j : Fin G, j ≠ g → τ1 j = τ2 j) → b g τ1 = b g τ2) :
    tree2ExpEst p0 p1 R b h a =
      ∑ z1 : Fin 2, p0 h * p1 h z1 * R (h, z1) * tree2Score1 p1 h z1 a := by
  obtain ⟨n, rfl⟩ : ∃ n, G = n + 1 := ⟨G - 1, by omega⟩
  have hf : ∑ x : Fin 2 × Fin 2, tree2Prob p0 p1 x = 1 := by
    rw [Fintype.sum_prod_type]
    simp only [tree2Prob, ← Finset.mul_sum, hp1, mul_one, hp0]
  have key : ∀ g : Fin (n + 1),
      ∑ τ : Fin (n + 1) → Fin 2 × Fin 2, (∏ j, tree2Prob p0 p1 (τ j)) *
        (if (τ g).1 = h then (R (τ g) - b g τ) * tree2Score1 p1 h (τ g).2 a else 0) =
      ∑ z1 : Fin 2, p0 h * p1 h z1 * R (h, z1) * tree2Score1 p1 h z1 a := by
    intro g
    rw [← (Fin.insertNthEquiv (fun _ => Fin 2 × Fin 2) g).sum_comp, Fintype.sum_prod_type]
    simp only [Fin.insertNthEquiv_apply, Fin.prod_univ_succAbove _ g, Fin.insertNth_apply_same,
      Fin.insertNth_apply_succAbove]
    rw [Finset.sum_comm]
    have hr : ∀ r : Fin n → Fin 2 × Fin 2,
        ∑ x : Fin 2 × Fin 2, tree2Prob p0 p1 x * (∏ i, tree2Prob p0 p1 (r i)) *
          (if x.1 = h then (R x - b g (Fin.insertNth g x r)) * tree2Score1 p1 h x.2 a else 0) =
        (∏ i, tree2Prob p0 p1 (r i)) *
          ∑ z1 : Fin 2, p0 h * p1 h z1 * R (h, z1) * tree2Score1 p1 h z1 a := by
      intro r
      rw [← tree_inner p0 p1 R h a hp1 (fun x => b g (Fin.insertNth g x r)), Finset.mul_sum]
      · exact Finset.sum_congr rfl (fun _ _ => by ring)
      · apply hb g
        · simp
        · intro j hj
          obtain ⟨i, rfl⟩ := Fin.exists_succAbove_eq hj
          simp
    simp only [hr]
    rw [← Finset.sum_mul, ← Fintype.sum_pow, hf, one_pow, one_mul]
  unfold tree2ExpEst
  have hGne : ((n + 1 : Nat) : ℝ) ≠ 0 := by positivity
  calc ∑ τ : Fin (n + 1) → Fin 2 × Fin 2, (∏ g, tree2Prob p0 p1 (τ g)) *
        (((1 : ℝ) / ((n + 1 : Nat) : ℝ)) * ∑ g : Fin (n + 1),
          if (τ g).1 = h then (R (τ g) - b g τ) * tree2Score1 p1 h (τ g).2 a else 0)
      = ((1 : ℝ) / ((n + 1 : Nat) : ℝ)) * ∑ g : Fin (n + 1),
          ∑ τ : Fin (n + 1) → Fin 2 × Fin 2, (∏ j, tree2Prob p0 p1 (τ j)) *
            (if (τ g).1 = h then (R (τ g) - b g τ) * tree2Score1 p1 h (τ g).2 a else 0) := by
        simp only [Finset.mul_sum]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl (fun g _ => Finset.sum_congr rfl (fun τ _ => by ring))
    _ = _ := by
        simp only [key, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp

theorem sum_fin3 {α : Type} [Fintype α] (f : (Fin 3 → α) → ℝ) :
    ∑ τ : Fin 3 → α, f τ = ∑ x : α, ∑ y : α, ∑ z : α, f ![x, y, z] := by
  rw [← (Fin.consEquiv (fun _ => α)).sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl (fun x _ => ?_)
  rw [← (Fin.consEquiv (fun _ => α)).sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl (fun y _ => ?_)
  rw [← (Fin.consEquiv (fun _ => α)).sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl (fun z _ => ?_)
  rw [Fintype.sum_unique]
  simp only [Fin.consEquiv_apply]
  congr 1

set_option maxHeartbeats 4000000 in
theorem enum_eq (wi wo : Nat → ℝ) :
    symTreeEnumDepth1MSE3 wi wo = symTreeDepth1Risk 3 wi wo := by
  unfold symTreeEnumDepth1MSE3 symTreeDepth1Risk stratumRisk binomPmf
  rw [sum_fin3]
  simp [Fintype.sum_prod_type, Fin.sum_univ_succ, Finset.card_filter, Nat.choose, -Finset.sum_boole]
  ring

theorem Q3_UniformShrinkageImpossibility : Q3_UniformShrinkageImpossibility_Spec := by
  have part1 : ∀ (G : Nat) (k : ℝ), 3 ≤ G → 0 ≤ k →
      symTreeDepth1Risk G (fun _ => 1 / ((G - 1 : Nat) : ℝ)) (fun _ => 1 / ((G - 1 : Nat) : ℝ)) <
        symTreeDepth1Risk G (blupWin G · k) (blupWout G · k) := by
    intro G k hG hk
    have h := risk_strict G (1 / 2) (1 / 2) (1 / 4) (1 / 2) (1 / 2) (1 / 8) (1 / 8) k hG
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) hk
    unfold stratumRiskLOO at h
    unfold symTreeDepth1Risk
    linarith
  refine ⟨part1, ?_, ?_, ?_⟩
  · intro k hk
    rw [enum_eq, enum_eq]
    refine ⟨rfl, ?_⟩
    have h := part1 3 k le_rfl hk
    have h2 : (1 : ℝ) / ((3 - 1 : Nat) : ℝ) = 1 / 2 := by norm_num
    rw [h2] at h
    exact h
  · intro A p Q e hp hp1 _ hκ
    exact cs_lemma p Q e _ _ hp hp1 hκ rfl rfl
  · intro V J bstar lam h hl _
    have huv : 0 < (V - J) * (J - bstar) := by nlinarith
    have h3 := mul_pos hl huv
    nlinarith [sq_nonneg (lam * (V - J))]

set_option maxHeartbeats 4000000 in
theorem Q3_RadixFutureLeakageBias : Q3_RadixFutureLeakageBias_Spec := by
  refine ⟨fun p0 p1 R b h a hG _ hp0 _ hp1 hb => tree_unbiased p0 p1 R b h a hG hp0 hp1 hb, ?_⟩
  simp only [tree2ExpEst, tree2Prob, tree2Score1]
  rw [sum_fin3, sum_fin3, sum_fin3]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp; norm_num
  · simp [Fintype.sum_prod_type, Fin.sum_univ_succ, Fin.prod_univ_succ, -Finset.sum_boole]; norm_num
  · simp [Fintype.sum_prod_type, Fin.sum_univ_succ, Fin.prod_univ_succ, Finset.card_filter,
      -Finset.sum_boole]; norm_num
  · simp [Fintype.sum_prod_type, Fin.sum_univ_succ, Fin.prod_univ_succ, Fin.exists_fin_succ,
      Finset.card_filter, -Finset.sum_boole]; norm_num
  · simp [Fintype.sum_prod_type, Fin.sum_univ_succ, Fin.prod_univ_succ, Fin.exists_fin_succ,
      Finset.card_filter, -Finset.sum_boole]; norm_num

end HaloUnified.Wave3.Proofs.Q3
