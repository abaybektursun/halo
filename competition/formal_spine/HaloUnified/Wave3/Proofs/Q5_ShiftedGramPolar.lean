import HaloUnified.Wave3.Statements.Q5_ShiftedGramPolar
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FinCases
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.Chebyshev

open HaloUnified.Wave3.Statements.Q5

namespace HaloUnified.Wave3.Proofs.Q5

private lemma greedy_aux (T : ℝ → ℝ → ℝ) (A : ℝ → Prop)
    (hpres : ∀ r μ, 0 ≤ r → r ≤ 1 → A μ → 0 ≤ T r μ ∧ T r μ ≤ 1)
    (hmono : ∀ r1 r2 μ, 0 ≤ r1 → r1 ≤ r2 → r2 ≤ 1 → A μ → T r1 μ ≤ T r2 μ) :
    ∀ (S : Nat) (r0' r0 : ℝ) (μg μs : Fin S → ℝ), 0 ≤ r0' → r0' ≤ r0 → r0 ≤ 1 →
      (∀ i, A (μg i)) → (∀ i, A (μs i)) →
      (∀ (k : Fin S) (μ : ℝ), A μ →
        T (runSchedule T r0 (fun j : Fin k.val => μg ⟨j.val, lt_trans j.isLt k.isLt⟩)) μ ≤
        T (runSchedule T r0 (fun j : Fin k.val => μg ⟨j.val, lt_trans j.isLt k.isLt⟩)) (μg k)) →
      runSchedule T r0' μs ≤ runSchedule T r0 μg := by
  intro S
  induction S with
  | zero =>
    intro r0' r0 μg μs _ h _ _ _ _
    exact h
  | succ n ih =>
    intro r0' r0 μg μs h0 h01 h1 hAg hAs hgr
    have hr0 : 0 ≤ r0 := le_trans h0 h01
    have hr0' : r0' ≤ 1 := le_trans h01 h1
    have hstep : T r0' (μs 0) ≤ T r0 (μg 0) :=
      le_trans (hmono r0' r0 (μs 0) h0 h01 h1 (hAs 0)) (hgr 0 (μs 0) (hAs 0))
    show runSchedule T (T r0' (μs 0)) (fun i => μs i.succ) ≤
      runSchedule T (T r0 (μg 0)) (fun i => μg i.succ)
    refine ih _ _ _ _ (hpres r0' (μs 0) h0 hr0' (hAs 0)).1 hstep
      (hpres r0 (μg 0) hr0 h1 (hAg 0)).2 (fun i => hAg i.succ) (fun i => hAs i.succ) ?_
    intro k μ hμ
    exact hgr k.succ μ hμ

theorem Q5_OptimalCenteredShiftRatio : Q5_OptimalCenteredShiftRatio_Spec := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro φ h0 h1
    have hs : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
    have hpos : 0 < 1 + φ := by linarith
    have hid : (3 - 2 * Real.sqrt 2) - φ * (1 - φ) / (1 + φ)
        = (φ - (Real.sqrt 2 - 1)) ^ 2 / (1 + φ) := by
      field_simp
      linear_combination (-1 : ℝ) * hs
    have hnn : 0 ≤ (φ - (Real.sqrt 2 - 1)) ^ 2 / (1 + φ) := by positivity
    refine ⟨hid, by linarith, ?_⟩
    constructor
    · intro h
      have h0' : (φ - (Real.sqrt 2 - 1)) ^ 2 / (1 + φ) = 0 := by linarith
      rw [div_eq_zero_iff] at h0'
      rcases h0' with h0' | h0'
      · have := pow_eq_zero_iff (two_ne_zero) |>.mp h0'
        linarith
      · linarith
    · intro h
      have h0' : (φ - (Real.sqrt 2 - 1)) ^ 2 / (1 + φ) = 0 := by
        rw [h]; simp
      linarith
  · intro α hα hα2 tStar GStar MStar
    have harg : (0 : ℝ) ≤ 2 * (1 - α) := by linarith
    have ht : tStar ^ 2 = 2 * (1 - α) := Real.sq_sqrt harg
    have ht0 : 0 ≤ tStar := Real.sqrt_nonneg _
    have ht1 : 1 ≤ tStar := by nlinarith
    have ht2 : tStar ≤ 2 := by nlinarith
    refine ⟨?_, ?_, ?_⟩
    · have : 0 ≤ (tStar - 1) / α := div_nonneg (by linarith) hα.le
      simp only [GStar]; linarith
    · have : (tStar - 1) / α ≤ 1 / α := div_le_div_of_nonneg_right (by linarith) hα.le
      simp only [GStar]; linarith
    · intro G hG1 hG2
      have hD : 0 < 1 + α * (G - 1) := by nlinarith
      have hid : MStar - G * (1 - α * (G - 1)) / (1 + α * (G - 1))
          = (1 + α * (G - 1) - tStar) ^ 2 / (α * (1 + α * (G - 1))) := by
        simp only [MStar]
        field_simp
        linear_combination (-1 : ℝ) * ht
      have hnn : 0 ≤ (1 + α * (G - 1) - tStar) ^ 2 / (α * (1 + α * (G - 1))) := by positivity
      have hGs : G = GStar ↔ 1 + α * (G - 1) - tStar = 0 := by
        simp only [GStar]
        constructor
        · intro h; rw [h]; field_simp; ring
        · intro h
          have : G - 1 = (tStar - 1) / α := by
            rw [eq_div_iff hα.ne']; linarith
          linarith
      refine ⟨by linarith, ?_⟩
      rw [hGs]
      constructor
      · intro h
        have h0' : (1 + α * (G - 1) - tStar) ^ 2 / (α * (1 + α * (G - 1))) = 0 := by linarith
        rw [div_eq_zero_iff] at h0'
        rcases h0' with h0' | h0'
        · exact pow_eq_zero_iff (two_ne_zero) |>.mp h0'
        · exact absurd h0' (by positivity)
      · intro h
        rw [h] at hid
        simp at hid
        linarith
  · intro α μ r1 r2 hα hμ hr1 h12 h2 hφ
    have hr2 : 0 < r2 := lt_of_lt_of_le hr1 h12
    have hd1 : 0 < r1 ^ 2 + μ := by positivity
    have hd2 : 0 < r2 ^ 2 + μ := by positivity
    have hsq : r1 ^ 2 ≤ r2 ^ 2 := by nlinarith
    have hr2sq : r2 ^ 2 ≤ 1 := by nlinarith
    show r1 * Real.sqrt ((1 + μ) / (r1 ^ 2 + μ)) *
          (1 - α * (Real.sqrt ((1 + μ) / (r1 ^ 2 + μ)) - 1)) /
          (1 + α * (Real.sqrt ((1 + μ) / (r1 ^ 2 + μ)) - 1)) ≤
        r2 * Real.sqrt ((1 + μ) / (r2 ^ 2 + μ)) *
          (1 - α * (Real.sqrt ((1 + μ) / (r2 ^ 2 + μ)) - 1)) /
          (1 + α * (Real.sqrt ((1 + μ) / (r2 ^ 2 + μ)) - 1))
    have hX1 : 0 ≤ (1 + μ) / (r1 ^ 2 + μ) := by positivity
    have hX2 : 0 ≤ (1 + μ) / (r2 ^ 2 + μ) := by positivity
    have hG1sq := Real.sq_sqrt hX1
    have hG2sq := Real.sq_sqrt hX2
    have hG21 : Real.sqrt ((1 + μ) / (r2 ^ 2 + μ)) ≤ Real.sqrt ((1 + μ) / (r1 ^ 2 + μ)) :=
      Real.sqrt_le_sqrt (div_le_div_of_nonneg_left (by positivity) hd1 (by linarith))
    have hG2 : 1 ≤ Real.sqrt ((1 + μ) / (r2 ^ 2 + μ)) := by
      rw [Real.le_sqrt' one_pos, le_div_iff₀ hd2]; linarith
    have hG1n : 0 ≤ Real.sqrt ((1 + μ) / (r1 ^ 2 + μ)) := Real.sqrt_nonneg _
    generalize Real.sqrt ((1 + μ) / (r1 ^ 2 + μ)) = G1 at *
    generalize Real.sqrt ((1 + μ) / (r2 ^ 2 + μ)) = G2 at *
    have hrG : r1 * G1 ≤ r2 * G2 := by
      apply le_of_pow_le_pow_left₀ two_ne_zero (by positivity)
      rw [mul_pow, mul_pow, hG1sq, hG2sq, ← mul_div_assoc, ← mul_div_assoc,
        div_le_div_iff₀ hd1 hd2]
      nlinarith [mul_le_mul_of_nonneg_left hsq hμ, mul_nonneg hμ hμ, sq_nonneg r1]
    have hφ2 : 0 ≤ α * (G2 - 1) := mul_nonneg hα.le (by linarith)
    have hφ21 : α * (G2 - 1) ≤ α * (G1 - 1) :=
      mul_le_mul_of_nonneg_left (by linarith) hα.le
    generalize α * (G1 - 1) = p1 at *
    generalize α * (G2 - 1) = p2 at *
    have hfrac : (1 - p1) / (1 + p1) ≤ (1 - p2) / (1 + p2) := by
      rw [div_le_div_iff₀ (by linarith) (by linarith)]
      nlinarith
    have hf1 : 0 ≤ (1 - p1) / (1 + p1) := div_nonneg (by linarith) (by linarith)
    rw [mul_div_assoc, mul_div_assoc]
    exact mul_le_mul hrG hfrac hf1 (by positivity)
  · intro S T A r0 μg μs h0 h1 hpres hmono hAg hAs hgr
    exact greedy_aux T A hpres hmono S r0 r0 μg μs h0 le_rfl h1 hAg hAs hgr

private lemma circ2_eq (x y : ℝ) : circ2 x y = !![x, y; y, x] := rfl

private lemma circ2_mul (x1 y1 x2 y2 : ℝ) :
    circ2 x1 y1 * circ2 x2 y2 = circ2 (x1 * x2 + y1 * y2) (x1 * y2 + y1 * x2) := by
  simp only [circ2_eq, Matrix.mul_fin_two]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring

private lemma circ2_transpose (x y : ℝ) : (circ2 x y).transpose = circ2 x y := by
  simp only [circ2_eq]
  ext i j
  fin_cases i <;> fin_cases j <;> simp

private lemma circ2_sub_one (x y : ℝ) : circ2 x y - 1 = circ2 (x - 1) y := by
  simp only [circ2_eq, Matrix.one_fin_two]
  ext i j
  fin_cases i <;> fin_cases j <;> simp

private lemma inv_sqrt_two_sq : (1 / Real.sqrt 2) * (1 / Real.sqrt 2) = 1 / 2 := by
  have hs : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  rw [div_mul_div_comm, hs, one_mul]

private lemma hadamard2_eq : hadamard2 = (1 / Real.sqrt 2) • !![1, 1; 1, -1] := rfl

private lemma h0_transpose :
    (!![1, 1; 1, -1] : Matrix (Fin 2) (Fin 2) ℝ).transpose = !![1, 1; 1, -1] := by
  ext i j
  fin_cases i <;> fin_cases j <;> rfl

private lemma hadamard_diag (x y : ℝ) :
    hadamard2 * circ2 x y * hadamard2.transpose = Matrix.diagonal ![x + y, x - y] := by
  have hc := inv_sqrt_two_sq
  rw [hadamard2_eq, circ2_eq]
  generalize (1 / Real.sqrt 2) = c at hc
  rw [Matrix.transpose_smul, h0_transpose, Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul,
    smul_smul, hc]
  simp only [Matrix.mul_fin_two]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring

private lemma hadamard_orth : hadamard2 * hadamard2.transpose = 1 := by
  have hc := inv_sqrt_two_sq
  rw [hadamard2_eq]
  generalize (1 / Real.sqrt 2) = c at hc
  rw [Matrix.transpose_smul, h0_transpose, Matrix.smul_mul, Matrix.mul_smul, smul_smul, hc]
  simp only [Matrix.mul_fin_two]
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> norm_num

private lemma dyadic_int (x : ℝ) (h : InDyadic 8 x) (hx : 2 ≤ |x|) :
    ∃ X : ℤ, x = (X : ℝ) / 64 := by
  obtain ⟨m, e, hm, rfl⟩ := h
  have h2pos : (0 : ℝ) < (2 : ℝ) ^ e := zpow_pos (by norm_num) e
  by_cases he : e ≤ -7
  · exfalso
    have h1 : (2 : ℝ) ^ e ≤ (2 : ℝ) ^ (-7 : ℤ) := zpow_le_zpow_right₀ (by norm_num) he
    have h2 : (2 : ℝ) ^ (-7 : ℤ) = 1 / 128 := by norm_num
    have hm' : |m| ≤ 255 := by
      have : (2 : ℤ) ^ 8 = 256 := by norm_num
      omega
    have hm'' : |(m : ℝ)| ≤ 255 := by exact_mod_cast hm'
    rw [abs_mul, abs_of_pos h2pos] at hx
    have : |(m : ℝ)| * (2 : ℝ) ^ e ≤ 255 * (1 / 128) :=
      mul_le_mul hm'' (by rw [h2] at h1; exact h1) h2pos.le (by norm_num)
    linarith
  · obtain ⟨j, hj⟩ : ∃ j : ℕ, e = -6 + (j : ℤ) := ⟨(e + 6).toNat, by omega⟩
    refine ⟨m * 2 ^ j, ?_⟩
    rw [hj, zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0), zpow_natCast]
    push_cast
    norm_num
    ring

private lemma lower_bound (x y : ℝ) (hx : InDyadic 8 x) (hy : InDyadic 8 y) :
    (214279 : ℝ) / 4194304 ≤
      max (|((x + y) * ((7 / 4 : ℝ) + 49 / 32)) ^ 2 - 1|)
          (|((x - y) * ((7 / 4 : ℝ) - 49 / 32)) ^ 2 - 1|) := by
  by_contra hcon
  rw [not_le, max_lt_iff, abs_lt, abs_lt] at hcon
  obtain ⟨⟨h1l, h1u⟩, ⟨h2l, _⟩⟩ := hcon
  have hs2 : (x + y) ^ 2 < 1 / 10 := by nlinarith
  have hd2 : 19 < (x - y) ^ 2 := by nlinarith
  have hsl : -(1 / 3 : ℝ) < x + y := by nlinarith
  have hsu : x + y < 1 / 3 := by nlinarith
  have hxy : 2 ≤ |x| ∧ 2 ≤ |y| := by
    rcases le_or_gt 0 (x - y) with hd | hd
    · have : 4.35 < x - y := by nlinarith
      exact ⟨le_trans (by linarith) (le_abs_self x), le_trans (by linarith) (neg_le_abs y)⟩
    · have : x - y < -4.35 := by nlinarith
      exact ⟨le_trans (by linarith) (neg_le_abs x), le_trans (by linarith) (le_abs_self y)⟩
  obtain ⟨X, rfl⟩ := dyadic_int x hx hxy.1
  obtain ⟨Y, rfl⟩ := dyadic_int y hy hxy.2
  have e1 : (3980025 : ℝ) < 11025 * ((X : ℝ) + Y) ^ 2 := by nlinarith
  have e2 : 11025 * ((X : ℝ) + Y) ^ 2 < (4408583 : ℝ) := by nlinarith
  have e1' : (3980025 : ℤ) < 11025 * (X + Y) ^ 2 := by exact_mod_cast e1
  have e2' : 11025 * (X + Y) ^ 2 < (4408583 : ℤ) := by exact_mod_cast e2
  generalize X + Y = k at e1' e2'
  have hk1 : k < 20 := by nlinarith
  have hk2 : -20 < k := by nlinarith
  have hk3 : 0 ≤ (19 - k) * (19 + k) := mul_nonneg (by omega) (by omega)
  nlinarith

theorem Q5_CommutantLowerBound : Q5_CommutantLowerBound_Spec := by
  refine ⟨⟨circ2_mul, hadamard_orth, hadamard_diag, ?_⟩, ?_⟩
  · intro x y a b
    rw [circ2_mul, circ2_transpose, circ2_mul, circ2_sub_one, hadamard_diag]
    congr 1
    ext i
    fin_cases i <;> simp <;> ring
  · intro a b Lstar
    refine ⟨⟨7, -2, by norm_num, by norm_num [a]⟩, ⟨49, -5, by norm_num, by norm_num [b]⟩,
      by norm_num [a, b], lower_bound, by norm_num [Lstar], by norm_num [Lstar],
      ⟨133, -6, by norm_num, by norm_num⟩, ⟨-152, -6, by norm_num, by norm_num⟩, ?_⟩
    simp only [a, b, Lstar]
    norm_num [abs_of_neg]

private lemma dotVec_self_nonneg {m : Nat} (v : Fin m → ℝ) : 0 ≤ dotVec v v :=
  Finset.sum_nonneg (fun i _ => mul_self_nonneg (v i))

private lemma norm2_add_le {m : Nat} (u v : Fin m → ℝ) :
    norm2 (u + v) ≤ norm2 u + norm2 v := by
  unfold norm2
  have hA := dotVec_self_nonneg u
  have hB := dotVec_self_nonneg v
  have hcs : (dotVec u v) ^ 2 ≤ dotVec u u * dotVec v v := by
    have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v
    simpa [dotVec, sq] using this
  have hsA := Real.sq_sqrt hA
  have hsB := Real.sq_sqrt hB
  have hnA := Real.sqrt_nonneg (dotVec u u)
  have hnB := Real.sqrt_nonneg (dotVec v v)
  have huv : dotVec u v ≤ Real.sqrt (dotVec u u) * Real.sqrt (dotVec v v) := by
    apply le_of_abs_le
    apply abs_le_of_sq_le_sq _ (by positivity)
    rw [mul_pow, hsA, hsB]; exact hcs
  have hexp : dotVec (u + v) (u + v) = dotVec u u + 2 * dotVec u v + dotVec v v := by
    simp only [dotVec, Pi.add_apply, ← Finset.sum_add_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _; ring
  rw [Real.sqrt_le_left (by positivity), hexp]
  nlinarith

private lemma norm2_smul {m : Nat} (c : ℝ) (v : Fin m → ℝ) :
    norm2 (c • v) = |c| * norm2 v := by
  unfold norm2
  have : dotVec (c • v) (c • v) = c ^ 2 * dotVec v v := by
    simp only [dotVec, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _; ring
  rw [this, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

private lemma norm2_le_add {m : Nat} (u v : Fin m → ℝ) :
    norm2 u ≤ norm2 (u + v) + norm2 v := by
  have h := norm2_add_le (u + v) ((-1 : ℝ) • v)
  have e : u + v + (-1 : ℝ) • v = u := by
    ext i; simp
  rw [e, norm2_smul] at h
  simpa using h

theorem Q5_GramPerturbationAndCertifiability : Q5_GramPerturbationAndCertifiability_Spec := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a δ ha hδ x
    have hpos : 0 < a + δ := by linarith
    have hx : x / (1 + x) = δ / (a + δ) := by
      simp only [x]; field_simp
    have hxpos : 0 < x := div_pos hδ ha
    refine ⟨?_, ?_, ?_⟩
    · intro w
      rw [hx]
      by_contra hcon
      rw [not_le, max_lt_iff, abs_lt, abs_lt] at hcon
      obtain ⟨⟨h1, _⟩, ⟨_, h2⟩⟩ := hcon
      have e1 : δ / (a + δ) * (a + δ) = δ := div_mul_cancel₀ _ hpos.ne'
      have h3 : 1 < w ^ 2 * (a + δ) := by
        by_contra h
        rw [not_lt] at h
        have := mul_le_mul_of_nonneg_left h ha.le
        nlinarith
      nlinarith
    · intro wStar
      have hw : wStar ^ 2 = 1 / (a + δ) := by
        simp only [wStar]
        rw [div_pow, Real.sq_sqrt hpos.le, one_pow]
      have e1 : wStar ^ 2 * a - 1 = -(δ / (a + δ)) := by rw [hw]; field_simp; ring
      have e2 : wStar ^ 2 * (a + 2 * δ) - 1 = δ / (a + δ) := by rw [hw]; field_simp; ring
      have hnn : 0 ≤ δ / (a + δ) := by positivity
      rw [e1, e2, abs_neg, abs_of_nonneg hnn, max_self, hx]
    · intro ε hε0 hε1
      rw [div_le_iff₀ (by linarith), le_div_iff₀ (by linarith)]
      constructor <;> intro h <;> nlinarith
  · intro Hmin Hmax w0 hHmin hle
    have b1 : Hmax - w0 ≤ max (|Hmax - w0|) (|Hmin - w0|) :=
      le_trans (le_abs_self _) (le_max_left _ _)
    have b2 : -(Hmin - w0) ≤ max (|Hmax - w0|) (|Hmin - w0|) :=
      le_trans (neg_le_abs _) (le_max_right _ _)
    refine ⟨by linarith, ?_, ?_⟩
    · constructor
      · intro h; linarith
      · intro h
        have e1 : Hmax - w0 = (Hmax - Hmin) / 2 := by rw [h]; ring
        have e2 : Hmin - w0 = -((Hmax - Hmin) / 2) := by rw [h]; ring
        rw [e1, e2, abs_neg, max_self, abs_of_nonneg (by linarith)]
    · rw [div_lt_div_iff₀ (by positivity) hHmin]
      nlinarith
  · intro m W Hmin ωuR hHmin hω β
    refine ⟨?_, ?_⟩
    · intro hβ hW E hE v
      have h1 := norm2_le_add (W.mulVec v) (E.mulVec v)
      rw [← Matrix.add_mulVec] at h1
      have h2 := hE v
      have h3 : norm2 v ≤ norm2 (W.mulVec v) / Hmin := by
        rw [le_div_iff₀ hHmin, mul_comm]; exact hW v
      have h4 : ωuR * norm2 v ≤ β * norm2 (W.mulVec v) := by
        have := mul_le_mul_of_nonneg_left h3 hω
        simp only [β]
        calc ωuR * norm2 v ≤ ωuR * (norm2 (W.mulVec v) / Hmin) := this
          _ = ωuR / Hmin * norm2 (W.mulVec v) := by ring
      linarith
    · intro hβ v _ hWv
      have hωH : Hmin ≤ ωuR := by
        simp only [β] at hβ
        rwa [le_div_iff₀ hHmin, one_mul] at hβ
      refine ⟨(-Hmin) • (1 : Matrix (Fin m) (Fin m) ℝ), ?_, ?_⟩
      · intro z
        rw [Matrix.smul_mulVec, Matrix.one_mulVec, norm2_smul, abs_neg, abs_of_pos hHmin]
        have hz : 0 ≤ norm2 z := Real.sqrt_nonneg _
        exact mul_le_mul_of_nonneg_right hωH hz
      · rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, hWv, neg_smul]
        exact add_neg_cancel _
  · intro G σ hG hσ hσ1 μ μ'
    have hG0 : 0 < G := by linarith
    have hμ : 0 < μ := by simp only [μ]; positivity
    have hGμ : G ^ 2 * μ = 1 := by simp only [μ]; field_simp
    have hG21 : 0 < G ^ 2 - 1 := by nlinarith
    have hμ' : 0 < μ' := by simp only [μ']; positivity
    have hGμ' : (G ^ 2 - 1) * μ' = 1 := by simp only [μ']; field_simp
    have hσ2 : σ ^ 2 ≤ 1 := by nlinarith
    have hσ2p : 0 < σ ^ 2 := by positivity
    have hd : 0 < σ ^ 2 + μ := by linarith
    have hd' : 0 < σ ^ 2 + μ' := by linarith
    have hGσ : 0 < G ^ 2 * σ ^ 2 := by positivity
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · exact one_div_le_one_div_of_le (Real.sqrt_pos.mpr hd) (Real.sqrt_le_sqrt (by linarith))
    · rw [div_lt_iff₀ (Real.sqrt_pos.mpr hd)]
      have h1 : 1 / G < Real.sqrt (σ ^ 2 + μ) := by
        apply Real.lt_sqrt_of_sq_lt
        have : (1 / G) ^ 2 = μ := by simp only [μ]; rw [div_pow, one_pow]
        linarith
      have := mul_lt_mul_of_pos_left h1 hG0
      rwa [mul_one_div_cancel hG0.ne'] at this
    · rw [Real.le_sqrt' one_pos, le_div_iff₀ hd]; linarith
    · apply Real.sqrt_lt_sqrt (by positivity)
      rw [div_lt_iff₀ hd]
      nlinarith
    · rw [Real.le_sqrt' one_pos, le_div_iff₀ hd']; linarith
    · rw [Real.sqrt_lt' hG0, div_lt_iff₀ hd']
      nlinarith

end HaloUnified.Wave3.Proofs.Q5
