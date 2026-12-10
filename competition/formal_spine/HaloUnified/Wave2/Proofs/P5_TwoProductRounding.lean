import Mathlib.Tactic
import HaloUnified.Wave2.Statements.P5_TwoProductRounding

namespace HaloUnified.Wave2.Proofs.P5
open HaloUnified.Wave2.Statements.P5

lemma inDyadic_neg {p : Nat} {x : ℝ} (h : InDyadic p x) : InDyadic p (-x) := by
  obtain ⟨m, e, hm, rfl⟩ := h
  exact ⟨-m, e, by simpa using hm, by push_cast; ring⟩

lemma zpow_split (k e : ℤ) (h : k ≤ e) : ∃ d : ℕ, (2:ℝ)^e = 2^d * 2^k ∧ e - k = d := by
  obtain ⟨d, hd⟩ := Int.eq_ofNat_of_zero_le (sub_nonneg.mpr h)
  refine ⟨d, ?_, hd⟩
  rw [← zpow_natCast, ← zpow_add₀ (by norm_num), ← hd]; congr 1; ring

lemma lattice_gap (y : ℝ) (k : ℤ) (hy : InDyadic 8 y) :
    y ≤ 128 * (2:ℝ)^k ∨ 129 * (2:ℝ)^k ≤ y := by
  by_contra hcon
  push Not at hcon
  obtain ⟨h1, h2⟩ := hcon
  obtain ⟨m, e, hm, rfl⟩ := hy
  have hm' : m < 256 := by have := (abs_lt.mp hm).2; norm_num at this; exact this
  have he : (0:ℝ) < 2^e := by positivity
  have hK : (0:ℝ) < 2^k := by positivity
  rcases le_or_gt k e with hke | hke
  · obtain ⟨d, hd, -⟩ := zpow_split k e hke
    rw [hd, ← mul_assoc] at h1 h2
    have h1' := lt_of_mul_lt_mul_right h1 hK.le
    have h2' := lt_of_mul_lt_mul_right h2 hK.le
    have h1'' : (128:ℤ) < m * 2^d := by exact_mod_cast h1'
    have h2'' : m * 2^d < (129:ℤ) := by exact_mod_cast h2'
    generalize m * 2^d = n at h1'' h2''
    omega
  · obtain ⟨d, hd, hd'⟩ := zpow_split e k hke.le
    have hd1 : 1 ≤ d := by omega
    have h2d : (2:ℝ) ≤ 2^d := by
      calc (2:ℝ) = 2^1 := by norm_num
        _ ≤ 2^d := pow_le_pow_right₀ (by norm_num) hd1
    rw [hd] at h1
    have h3 : (256:ℝ) * 2^e < m * 2^e := by nlinarith
    have h4 := lt_of_mul_lt_mul_right h3 he.le
    have h5 : (256:ℤ) < m := by exact_mod_cast h4
    omega

lemma exists_a (c : ℝ) (hc : 0 < c) : ∃ a : ℝ, InDyadic 24 a ∧ 1 ≤ a ∧ a < 2 ∧
    ∀ y : ℝ, InDyadic 8 y → (2:ℝ)^(-9:ℤ) * (a*c) < |y - a*c| := by
  obtain ⟨k, hk1, hk2⟩ : ∃ k : ℤ, c ≤ 257/2 * (2:ℝ)^k ∧ 257/2 * (2:ℝ)^k < 2*c := by
    obtain ⟨n, hn1, hn2⟩ := exists_mem_Ico_zpow (show (0:ℝ) < c/128 by positivity)
      (show (1:ℝ) < 2 by norm_num)
    rw [zpow_add_one₀ (by norm_num)] at hn2
    have hp : (0:ℝ) < 2^n := by positivity
    by_cases h : c ≤ 257/2 * (2:ℝ)^n
    · exact ⟨n, h, by linarith⟩
    · push Not at h
      refine ⟨n+1, ?_, ?_⟩ <;> rw [zpow_add_one₀ (by norm_num)] <;> linarith
  have hgap := fun (y : ℝ) (hy : InDyadic 8 y) => lattice_gap y k hy
  generalize (2:ℝ)^k = K at hk1 hk2 hgap
  have hKpos : 0 < K := by linarith
  set r : ℝ := 257/2 * K / c with hr
  have hr1 : 1 ≤ r := by rw [hr, le_div_iff₀ hc]; linarith
  have hr2 : r < 2 := by rw [hr, div_lt_iff₀ hc]; linarith
  have hrc : r * c = 257/2 * K := by rw [hr]; field_simp
  have hNle : ((⌊r * 2^23⌋ : ℤ):ℝ) ≤ r * 2^23 := Int.floor_le _
  have hNgt : r * 2^23 < (⌊r * 2^23⌋ : ℤ) + 1 := Int.lt_floor_add_one _
  have hN1 : (2:ℤ)^23 ≤ ⌊r * 2^23⌋ := by apply Int.le_floor.mpr; push_cast; nlinarith
  have hN2 : ⌊r * 2^23⌋ < (2:ℤ)^24 := by apply Int.floor_lt.mpr; push_cast; nlinarith
  generalize ⌊r * 2^23⌋ = N at hNle hNgt hN1 hN2
  have hN1' : ((2:ℤ)^23 : ℝ) ≤ N := by exact_mod_cast hN1
  have hN2' : (N:ℝ) < ((2:ℤ)^24 : ℝ) := by exact_mod_cast hN2
  push_cast at hN1' hN2'
  refine ⟨N / 2^23, ⟨N, -23, ?_, ?_⟩, ?_, ?_, ?_⟩
  · rw [abs_lt]; constructor <;> omega
  · rw [zpow_neg]; norm_num; ring
  · rw [le_div_iff₀ (by positivity)]; linarith
  · rw [div_lt_iff₀ (by positivity)]; linarith
  · intro y hy
    have hA1 : (N:ℝ)/2^23 ≤ r := by rw [div_le_iff₀ (by positivity)]; exact hNle
    have hA2 : r - 1/2^23 < (N:ℝ)/2^23 := by rw [lt_div_iff₀ (by positivity)]; linarith
    have ht1 : N / 2^23 * c ≤ 257/2 * K := by nlinarith
    have ht2 : 257/2 * K - c / 2^23 < N/2^23 * c := by nlinarith
    generalize (N:ℝ)/2^23 * c = t at ht1 ht2 ⊢
    have h9 : (2:ℝ)^(-9:ℤ) = 1/512 := by norm_num
    rw [h9, lt_abs]
    rcases hgap y hy with h | h
    · right; linarith
    · left; linarith

lemma scaled (a b0 h y : ℝ) (hh : 0 < h)
    (hy : (2:ℝ)^(-9:ℤ) * (a*(b0/h)) < |y - a*(b0/h)|) :
    (2:ℝ)^(-9:ℤ) * (a*b0) < |y*h - a*b0| := by
  have e1 : y*h - a*b0 = h * (y - a*(b0/h)) := by field_simp
  have e2 : (2:ℝ)^(-9:ℤ) * (a*b0) = h * ((2:ℝ)^(-9:ℤ) * (a*(b0/h))) := by field_simp
  rw [e1, abs_mul, abs_of_pos hh, e2]
  exact mul_lt_mul_of_pos_left hy hh

theorem P5_HiLoImpossibility : P5_HiLoImpossibility_Spec := by
  intro b0 g hb hg
  by_cases hg0 : g = 0
  · subst hg0
    refine ⟨1, ⟨1, 0, by norm_num, by norm_num⟩, le_refl _, by norm_num, ?_⟩
    intro p1 _
    have h9 : (2:ℝ)^(-9:ℤ) = 1/512 := by norm_num
    rw [h9]; simp only [mul_zero, zero_sub, one_mul, abs_neg, abs_of_pos hb]; linarith
  · have hgabs : 0 < |g| := abs_pos.mpr hg0
    obtain ⟨a, ha, ha1, ha2, hy⟩ := exists_a (b0/|g|) (by positivity)
    refine ⟨a, ha, ha1, ha2, ?_⟩
    intro p1 hp1
    rcases lt_or_gt_of_ne hg0 with hneg | hpos
    · have := hy (-p1) (inDyadic_neg hp1)
      rw [abs_of_neg hneg] at this
      have := scaled a b0 (-g) (-p1) (by linarith) this
      rwa [neg_mul_neg] at this
    · have := hy p1 hp1
      rw [abs_of_pos hpos] at this
      exact scaled a b0 g p1 hpos this

theorem P5_SterbenzExact : P5_SterbenzExact_Spec := by
  intro p x y _ hx hy hy0 h1 h2
  obtain ⟨m, e, hm, rfl⟩ := hx
  obtain ⟨n, f, hn, rfl⟩ := hy
  have he : (0:ℝ) < 2^e := by positivity
  have hf : (0:ℝ) < 2^f := by positivity
  rcases le_total e f with hef | hef
  · obtain ⟨d, hfe, -⟩ := zpow_split e f hef
    rw [hfe] at h1 h2 hy0 ⊢
    refine ⟨m - n * 2^d, e, ?_, by push_cast; ring⟩
    have hb1 : ((m - n*2^d : ℤ):ℝ) * 2^e ≤ (m:ℝ) * 2^e := by push_cast; linarith
    have hb2 : ((-m : ℤ):ℝ) * 2^e ≤ ((m - n*2^d : ℤ):ℝ) * 2^e := by push_cast; linarith
    have hc1 := le_of_mul_le_mul_right hb1 he
    have hc2 := le_of_mul_le_mul_right hb2 he
    have hd1 : m - n*2^d ≤ m := by exact_mod_cast hc1
    have hd2 : -m ≤ m - n*2^d := by exact_mod_cast hc2
    have := abs_lt.mp hm
    rw [abs_lt]; constructor <;> linarith
  · obtain ⟨d, hfe, -⟩ := zpow_split f e hef
    rw [hfe] at h1 h2 ⊢
    refine ⟨m * 2^d - n, f, ?_, by push_cast; ring⟩
    have hb1 : ((m*2^d - n : ℤ):ℝ) * 2^f ≤ (n:ℝ) * 2^f := by push_cast; linarith
    have hb2 : ((-n : ℤ):ℝ) * 2^f ≤ ((m*2^d - n : ℤ):ℝ) * 2^f := by push_cast; linarith
    have hc1 := le_of_mul_le_mul_right hb1 hf
    have hc2 := le_of_mul_le_mul_right hb2 hf
    have hd1 : m*2^d - n ≤ n := by exact_mod_cast hc1
    have hd2 : -n ≤ m*2^d - n := by exact_mod_cast hc2
    have := abs_lt.mp hn
    rw [abs_lt]; constructor <;> linarith

theorem P5_PropB_TightBound : P5_PropB_TightBound_Spec := by
  constructor
  · intro k u u32 a b d1 d2 d3 d4 hk hu hu32 h1 h2 h3 h4 p1 p2 q1 q2 Ctight
    have hk1 : (0:ℝ) < k + 1 := by linarith
    have hk0 : (0:ℝ) ≤ k := by linarith
    have hid : p1 * q1 + p2 * q2 - a * b =
      (p1 + p2 - a) * b + (q1 - b) * (p1 - k * p2) + p2 * (q2 - (b - k * (q1 - b))) := by ring
    refine ⟨hid, ?_⟩
    rw [hid]
    have e1 : (p1 + p2 - a) * b = (a * b) * ((1 - k*d1) * d2 / (k+1)) := by
      simp only [p1, p2]; field_simp; ring
    have e2 : (q1 - b) * (p1 - k*p2) =
        (a*b) * (d3 * (k * (d1 + k*d1 - d2 + k*d1*d2)) / (k+1)) := by
      simp only [p1, p2, q1]; field_simp; ring
    have e3 : p2 * (q2 - (b - k*(q1-b))) =
        (a*b) * ((1 - k*d1)*(1+d2)*((1-k*d3)*d4)/(k+1)) := by
      simp only [p1, p2, q1, q2]; field_simp; ring
    obtain ⟨h1a, h1b⟩ := abs_le.mp h1
    obtain ⟨h2a, h2b⟩ := abs_le.mp h2
    obtain ⟨h3a, h3b⟩ := abs_le.mp h3
    have hkd1 : |k*d1| ≤ k*u := by rw [abs_mul, abs_of_nonneg hk0]; exact mul_le_mul_of_nonneg_left h1 hk0
    have hkd3 : |k*d3| ≤ k*u := by rw [abs_mul, abs_of_nonneg hk0]; exact mul_le_mul_of_nonneg_left h3 hk0
    have b1 : |1 - k*d1| ≤ 1 + k*u := by
      have := abs_le.mp hkd1; rw [abs_le]; constructor <;> linarith
    have b3 : |1 - k*d3| ≤ 1 + k*u := by
      have := abs_le.mp hkd3; rw [abs_le]; constructor <;> linarith
    have b2 : |1 + d2| ≤ 1 + u := by rw [abs_le]; constructor <;> linarith
    have hku : 0 ≤ k*u := by positivity
    have B1 : |(1 - k*d1) * d2| ≤ (1 + k*u) * u := by
      rw [abs_mul]; exact mul_le_mul b1 h2 (abs_nonneg _) (by linarith)
    have B2 : |d3 * (k * (d1 + k*d1 - d2 + k*d1*d2))| ≤ u * (k * (u * (k + 2 + k*u))) := by
      rw [abs_mul, abs_mul, abs_of_nonneg hk0]
      have hin : |d1 + k*d1 - d2 + k*d1*d2| ≤ u * (k + 2 + k*u) := by
        have hx : |k*d1*d2| ≤ k*u*u := by
          rw [abs_mul]; exact mul_le_mul hkd1 h2 (abs_nonneg _) hku
        calc |d1 + k*d1 - d2 + k*d1*d2| ≤ |d1| + |k*d1| + |d2| + |k*d1*d2| := by
              have := abs_add_le (d1 + k*d1 - d2) (k*d1*d2)
              have := abs_sub (d1 + k*d1) d2
              have := abs_add_le d1 (k*d1)
              linarith
          _ ≤ u * (k + 2 + k*u) := by linarith
      exact mul_le_mul h3 (mul_le_mul_of_nonneg_left hin hk0) (by positivity) hu.le
    have B3 : |(1 - k*d1)*(1+d2)*((1-k*d3)*d4)| ≤ (1+k*u)*(1+u)*((1+k*u)*(u+u32)) := by
      rw [abs_mul, abs_mul, abs_mul]
      have hp : (0:ℝ) ≤ 1 + k*u := by linarith
      exact mul_le_mul (mul_le_mul b1 b2 (abs_nonneg _) hp)
        (mul_le_mul b3 h4 (abs_nonneg _) hp) (by positivity) (by positivity)
    rw [e1, e2, e3, ← mul_add, ← mul_add, ← add_div, ← add_div, abs_mul, abs_div, abs_of_pos hk1]
    have hC : Ctight * |a| * |b| = |a*b| *
        (((1 + k*u) * u + u * (k * (u * (k + 2 + k*u))) + (1+k*u)*(1+u)*((1+k*u)*(u+u32))) / (k+1)) := by
      rw [abs_mul]; simp only [Ctight]; field_simp
    rw [hC]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
    apply div_le_div_of_nonneg_right _ hk1.le
    have := abs_add_three ((1 - k*d1) * d2) (d3 * (k * (d1 + k*d1 - d2 + k*d1*d2)))
      ((1 - k*d1)*(1+d2)*((1-k*d3)*d4))
    linarith
  · intro k u u32 a b hk hu hu32 ha hb p1 p2 q1 q2 Ctight
    have hk1 : (0:ℝ) < k + 1 := by linarith
    have hC : 0 < Ctight := by simp only [Ctight]; positivity
    have h : p1 * q1 + p2 * q2 - a * b = Ctight * a * b := by
      simp only [p1, p2, q1, q2, Ctight]; field_simp; ring
    rw [h, abs_of_pos ha, abs_of_pos hb, abs_of_pos (by positivity)]

end HaloUnified.Wave2.Proofs.P5
