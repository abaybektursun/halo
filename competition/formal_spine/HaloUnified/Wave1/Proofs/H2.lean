import HaloUnified.Wave1.Statements.H2

open scoped BigOperators
open HaloUnified.Wave1.Core.H2 HaloUnified.Wave1.Statements.H2

namespace HaloUnified.Wave1.Proofs.H2

/-! ### Part 1: E2M1 grid properties and non-vacuity -/

private lemma e2m1Grid_neg_mem {g : ℝ} (hg : g ∈ e2m1Grid) : -g ∈ e2m1Grid := by
  simp only [e2m1Grid, Finset.mem_insert, Finset.mem_singleton] at hg ⊢
  rcases hg with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    norm_num

private lemma rnE2M1Pos_mem (t : ℝ) : rnE2M1Pos t ∈ e2m1Grid := by
  unfold rnE2M1Pos
  split_ifs <;> simp [e2m1Grid]

private lemma abs_sub_le_of_mid {t q g : ℝ}
    (h1 : q < g → t ≤ (q + g) / 2) (h2 : g < q → (q + g) / 2 ≤ t) :
    |t - q| ≤ |t - g| := by
  rcases lt_trichotomy q g with hqg | rfl | hgq
  · have ht := h1 hqg
    rw [abs_le]
    rcases le_total t g with htg | hgt
    · rw [abs_of_nonpos (by linarith)]; constructor <;> linarith
    · rw [abs_of_nonneg (by linarith)]; constructor <;> linarith
  · exact le_rfl
  · have ht := h2 hgq
    rw [abs_le]
    rcases le_total t g with htg | hgt
    · rw [abs_of_nonpos (by linarith)]; constructor <;> linarith
    · rw [abs_of_nonneg (by linarith)]; constructor <;> linarith

private lemma rnE2M1Pos_nearest {t : ℝ} (ht : 0 ≤ t) :
    ∀ g ∈ e2m1Grid, |t - rnE2M1Pos t| ≤ |t - g| := by
  intro g hg
  simp only [e2m1Grid, Finset.mem_insert, Finset.mem_singleton] at hg
  unfold rnE2M1Pos
  split_ifs with h1 h2 h3 h4 h5 h6 h7 <;>
    rcases hg with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    exact abs_sub_le_of_mid (fun _ => by linarith) (fun _ => by linarith)

/-- Proof that `rnE2M1` is a valid nearest-grid E2M1 quantizer. -/
theorem H2_NearestGridInhabited : H2_NearestGridInhabited_Spec := by
  intro t
  unfold rnE2M1
  split_ifs with ht
  · exact ⟨rnE2M1Pos_mem t, rnE2M1Pos_nearest ht⟩
  · have hnt : 0 ≤ -t := by linarith
    refine ⟨e2m1Grid_neg_mem (rnE2M1Pos_mem (-t)), fun g hg => ?_⟩
    have h := rnE2M1Pos_nearest hnt (-g) (e2m1Grid_neg_mem hg)
    have h1 : |t - -rnE2M1Pos (-t)| = |-t - rnE2M1Pos (-t)| := by
      rw [← abs_neg]; congr 1; ring
    have h2 : |t - g| = |-t - -g| := by
      rw [← abs_neg]; congr 1; ring
    rw [h1, h2]
    exact h

private lemma isNearest_sq_le {q : ℝ → ℝ} (hq : IsNearestE2M1 q) (t : ℝ) {g : ℝ}
    (hg : g ∈ e2m1Grid) : (t - q t) ^ 2 ≤ (t - g) ^ 2 := by
  have h := (hq t).2 g hg
  nlinarith [sq_abs (t - q t), sq_abs (t - g), abs_nonneg (t - q t), abs_nonneg (t - g)]

private lemma isNearest_sq_neg {q : ℝ → ℝ} (hq : IsNearestE2M1 q) (t : ℝ) :
    ((-t) - q (-t)) ^ 2 = (t - q t) ^ 2 := by
  have h1 : ((-t) - q (-t)) ^ 2 ≤ (t - q t) ^ 2 := by
    have h := isNearest_sq_le hq (-t) (e2m1Grid_neg_mem (hq t).1)
    have heq : (-t - -q t) ^ 2 = (t - q t) ^ 2 := by ring
    linarith
  have h2 : (t - q t) ^ 2 ≤ ((-t) - q (-t)) ^ 2 := by
    have h := isNearest_sq_le hq t (e2m1Grid_neg_mem (hq (-t)).1)
    have heq : (t - -q (-t)) ^ 2 = (-t - q (-t)) ^ 2 := by ring
    linarith
  linarith

private lemma isNearest_sq_abs {q : ℝ → ℝ} (hq : IsNearestE2M1 q) (t : ℝ) :
    (t - q t) ^ 2 = (|t| - q |t|) ^ 2 := by
  rcases le_total 0 t with h | h
  · rw [abs_of_nonneg h]
  · rw [abs_of_nonpos h, isNearest_sq_neg hq t]

private lemma isNearest_sq_on_grid {q : ℝ → ℝ} (hq : IsNearestE2M1 q) {t : ℝ}
    (ht : t ∈ e2m1Grid) : (t - q t) ^ 2 = 0 := by
  have h1 := isNearest_sq_le hq t ht
  have h2 : 0 ≤ (t - q t) ^ 2 := sq_nonneg _
  linarith

private lemma isNearest_sq_at_five {q : ℝ → ℝ} (hq : IsNearestE2M1 q) :
    ((5 : ℝ) - q 5) ^ 2 = 1 := by
  have hub : ((5 : ℝ) - q 5) ^ 2 ≤ 1 := by
    have h := isNearest_sq_le hq 5 (by simp [e2m1Grid] : (4 : ℝ) ∈ e2m1Grid)
    linarith
  have hlb : (1 : ℝ) ≤ (5 - q 5) ^ 2 := by
    have hmem := (hq 5).1
    simp only [e2m1Grid, Finset.mem_insert, Finset.mem_singleton] at hmem
    rcases hmem with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;>
      rw [h] <;> norm_num
  linarith

private lemma isNearest_sq_at_quarter {q : ℝ → ℝ} (hq : IsNearestE2M1 q) :
    ((1 / 4 : ℝ) - q (1 / 4)) ^ 2 = 1 / 16 := by
  have hub : ((1 / 4 : ℝ) - q (1 / 4)) ^ 2 ≤ 1 / 16 := by
    have h := isNearest_sq_le hq (1 / 4) (by simp [e2m1Grid] : (0 : ℝ) ∈ e2m1Grid)
    linarith
  have hlb : (1 / 16 : ℝ) ≤ (1 / 4 - q (1 / 4)) ^ 2 := by
    have hmem := (hq (1 / 4)).1
    simp only [e2m1Grid, Finset.mem_insert, Finset.mem_singleton] at hmem
    rcases hmem with h | h | h | h | h | h | h | h | h | h | h | h | h | h | h <;>
      rw [h] <;> norm_num
  linarith

/-! ### Part 2: Dinkelbach proof of Claim 1, phase transition, and NVFP4/MXFP4 -/

private lemma Rstar_bounds {b : ℕ} (hb : 2 ≤ b) : 0 < Rstar b ∧ Rstar b < 1 := by
  have hk : (1 : ℝ) ≤ (b : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (b : ℝ) := by exact_mod_cast hb
    linarith
  unfold Rstar
  constructor
  · exact lt_of_lt_of_le (by positivity) (le_max_left _ _)
  · refine max_lt ?_ ?_
    · rw [div_lt_one (by linarith)]; linarith
    · rw [div_lt_one (by linarith)]; linarith

/-- Elementary cell-wise Dinkelbach upper bound on `[g₀, g₁]`. -/
private lemma dinkelbach_cell_bound {q : ℝ → ℝ} (hq : IsNearestE2M1 q)
    {g₀ g₁ lam t : ℝ} (hg₀ : g₀ ∈ e2m1Grid) (hg₁ : g₁ ∈ e2m1Grid)
    (hg₀_nn : 0 ≤ g₀) (hglt : g₀ < g₁) (ht0 : g₀ ≤ t) (ht1 : t ≤ g₁)
    (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) :
    (t - q t) ^ 2 - lam * t ^ 2 ≤ max 0 (((g₁ - g₀) / 2) ^ 2 - lam * ((g₀ + g₁) / 2) ^ 2) := by
  set μ := (g₀ + g₁) / 2
  set h := (g₁ - g₀) / 2
  have hμ_sub : μ - g₀ = h := by ring
  have hg₁_sub : g₁ - μ = h := by ring
  have hh_pos : 0 < h := by linarith
  rcases le_total t μ with hleft | hright
  · -- Left half `[g₀, μ]`: convex quadratic bound via endpoint combination
    have hsq : (t - q t) ^ 2 ≤ (t - g₀) ^ 2 := isNearest_sq_le hq t hg₀
    have hid : ((t - g₀) ^ 2 - lam * t ^ 2) * h =
        (μ - t) * (-lam * g₀ ^ 2) + (t - g₀) * (h ^ 2 - lam * μ ^ 2) -
          (1 - lam) * (t - g₀) * (μ - t) * h := by
      simp only [μ, h]; ring
    have hM0 : -lam * g₀ ^ 2 ≤ max 0 (h ^ 2 - lam * μ ^ 2) := by
      have : -lam * g₀ ^ 2 ≤ 0 := by nlinarith [sq_nonneg g₀]
      exact le_trans this (le_max_left _ _)
    have hM1 : h ^ 2 - lam * μ ^ 2 ≤ max 0 (h ^ 2 - lam * μ ^ 2) := le_max_right _ _
    have hquad_nonneg : 0 ≤ (1 - lam) * (t - g₀) * (μ - t) * h := by
      have h1 : 0 ≤ 1 - lam := by linarith
      have h2 : 0 ≤ t - g₀ := by linarith
      have h3 : 0 ≤ μ - t := by linarith
      positivity
    have hcomb : ((t - g₀) ^ 2 - lam * t ^ 2) * h ≤
        ((μ - t) + (t - g₀)) * max 0 (h ^ 2 - lam * μ ^ 2) := by
      have hm1 : (μ - t) * (-lam * g₀ ^ 2) ≤ (μ - t) * max 0 (h ^ 2 - lam * μ ^ 2) :=
        mul_le_mul_of_nonneg_left hM0 (by linarith)
      have hm2 : (t - g₀) * (h ^ 2 - lam * μ ^ 2) ≤ (t - g₀) * max 0 (h ^ 2 - lam * μ ^ 2) :=
        mul_le_mul_of_nonneg_left hM1 (by linarith)
      linarith
    have hsum_h : (μ - t) + (t - g₀) = h := by linarith
    rw [hsum_h] at hcomb
    have hbound : (t - g₀) ^ 2 - lam * t ^ 2 ≤ max 0 (h ^ 2 - lam * μ ^ 2) :=
      le_of_mul_le_mul_right (by linarith [hcomb]) hh_pos
    linarith
  · -- Right half `[μ, g₁]`: error decreases and `lam * t^2` increases
    have hsq : (t - q t) ^ 2 ≤ (t - g₁) ^ 2 := isNearest_sq_le hq t hg₁
    have herr : (t - g₁) ^ 2 ≤ h ^ 2 := by
      have : 0 ≤ g₁ - t := by linarith
      have : g₁ - t ≤ h := by linarith
      nlinarith
    have ht_sq : μ ^ 2 ≤ t ^ 2 := by
      have hμ_nn : 0 ≤ μ := by linarith
      nlinarith
    have : (t - q t) ^ 2 - lam * t ^ 2 ≤ h ^ 2 - lam * μ ^ 2 := by nlinarith
    exact le_trans this (le_max_right _ _)

/-- Single-coordinate Dinkelbach inequality for all `t ∈ [0, 6]`. -/
private lemma dinkelbach_coord_bound {b : ℕ} (hb : 2 ≤ b) {q : ℝ → ℝ} (hq : IsNearestE2M1 q)
    {t : ℝ} (ht0 : 0 ≤ t) (ht6 : t ≤ 6) :
    ((b : ℝ) - 1) * ((t - q t) ^ 2 - Rstar b * t ^ 2) ≤ 36 * Rstar b := by
  set k : ℝ := (b : ℝ) - 1
  set lam : ℝ := Rstar b
  have hk_pos : 0 < k := by
    have : (2 : ℝ) ≤ (b : ℝ) := by exact_mod_cast hb
    linarith
  have hlam_pos : 0 < lam := (Rstar_bounds hb).1
  have hlam_lt1 : lam < 1 := (Rstar_bounds hb).2
  have hlam_left : k / (36 + 25 * k) ≤ lam := le_max_left _ _
  have hlam_right : k / (576 + k) ≤ lam := le_max_right _ _
  have h36_25 : k ≤ lam * (36 + 25 * k) := (div_le_iff₀ (by linarith)).mp hlam_left
  have h576 : k ≤ lam * (576 + k) := (div_le_iff₀ (by linarith)).mp hlam_right
  -- Helper: from cell `[g₀, g₁]` and midpoint check `k * (h^2 - lam * μ^2) ≤ 36 * lam`
  have fromCell : ∀ g₀ g₁ : ℝ, g₀ ∈ e2m1Grid → g₁ ∈ e2m1Grid → 0 ≤ g₀ → g₀ < g₁ →
      g₀ ≤ t → t ≤ g₁ →
      k * (((g₁ - g₀) / 2) ^ 2 - lam * ((g₀ + g₁) / 2) ^ 2) ≤ 36 * lam →
      k * ((t - q t) ^ 2 - lam * t ^ 2) ≤ 36 * lam := by
    intro g₀ g₁ hg₀ hg₁ hg₀_nn hglt h0 h1 hmid
    have hcell := dinkelbach_cell_bound hq hg₀ hg₁ hg₀_nn hglt h0 h1 (le_of_lt hlam_pos) (le_of_lt hlam_lt1)
    have hmul : k * ((t - q t) ^ 2 - lam * t ^ 2) ≤
        k * max 0 (((g₁ - g₀) / 2) ^ 2 - lam * ((g₀ + g₁) / 2) ^ 2) :=
      mul_le_mul_of_nonneg_left hcell (le_of_lt hk_pos)
    refine le_trans hmul ?_
    rw [mul_max_of_nonneg _ _ (le_of_lt hk_pos), mul_zero]
    exact max_le (by positivity) hmid
  -- Split `[0, 6]` into the 7 E2M1 grid cells
  by_cases c1 : t ≤ 1 / 2
  · exact fromCell 0 (1 / 2) (by simp [e2m1Grid]) (by simp [e2m1Grid]) (by norm_num) (by norm_num)
      ht0 c1 (by linarith)
  by_cases c2 : t ≤ 1
  · exact fromCell (1 / 2) 1 (by simp [e2m1Grid]) (by simp [e2m1Grid]) (by norm_num) (by norm_num)
      (by linarith) c2 (by nlinarith)
  by_cases c3 : t ≤ 3 / 2
  · exact fromCell 1 (3 / 2) (by simp [e2m1Grid]) (by simp [e2m1Grid]) (by norm_num) (by norm_num)
      (by linarith) c3 (by nlinarith)
  by_cases c4 : t ≤ 2
  · exact fromCell (3 / 2) 2 (by simp [e2m1Grid]) (by simp [e2m1Grid]) (by norm_num) (by norm_num)
      (by linarith) c4 (by nlinarith)
  by_cases c5 : t ≤ 3
  · exact fromCell 2 3 (by simp [e2m1Grid]) (by simp [e2m1Grid]) (by norm_num) (by norm_num)
      (by linarith) c5 (by nlinarith)
  by_cases c6 : t ≤ 4
  · exact fromCell 3 4 (by simp [e2m1Grid]) (by simp [e2m1Grid]) (by norm_num) (by norm_num)
      (by linarith) c6 (by nlinarith)
  · exact fromCell 4 6 (by simp [e2m1Grid]) (by simp [e2m1Grid]) (by norm_num) (by norm_num)
      (by linarith) ht6 (by linarith)

private lemma le_vecAmax {b : ℕ} (hb : 0 < b) (v : Fin b → ℝ) (i : Fin b) :
    |v i| ≤ vecAmax hb v :=
  Finset.le_sup' (fun j => |v j|) (Finset.mem_univ i)

private lemma vecAmax_le {b : ℕ} (hb : 0 < b) (v : Fin b → ℝ) {c : ℝ}
    (h : ∀ i : Fin b, |v i| ≤ c) : vecAmax hb v ≤ c :=
  Finset.sup'_le _ _ fun i _ => h i

private lemma vecAmax_pos {b : ℕ} (hb : 0 < b) {v : Fin b → ℝ} (hv : v ≠ 0) :
    0 < vecAmax hb v := by
  have hex : ∃ i : Fin b, v i ≠ 0 := by
    by_contra hall
    push Not at hall
    exact hv (funext hall)
  obtain ⟨i, hi⟩ := hex
  have h1 : 0 < |v i| := abs_pos.mpr hi
  have h2 : |v i| ≤ vecAmax hb v := Finset.le_sup' (fun j => |v j|) (Finset.mem_univ i)
  linarith

private lemma vecAmax_attained {b : ℕ} (hb : 0 < b) (v : Fin b → ℝ) :
    ∃ i₀ : Fin b, |v i₀| = vecAmax hb v := by
  obtain ⟨i₀, _, hi₀⟩ := Finset.exists_mem_eq_sup' ⟨⟨0, hb⟩, Finset.mem_univ _⟩ (fun i => |v i|)
  exact ⟨i₀, hi₀.symm⟩

private lemma vecNormSq_pos {n : ℕ} {v : Fin n → ℝ} (hv : v ≠ 0) : 0 < vecNormSq v := by
  have hex : ∃ i : Fin n, v i ≠ 0 := by
    by_contra hall; push Not at hall; exact hv (funext hall)
  obtain ⟨i, hi⟩ := hex
  unfold vecNormSq
  exact Finset.sum_pos' (fun j _ => sq_nonneg (v j)) ⟨i, Finset.mem_univ i, sq_pos_of_ne_zero hi⟩

/-- Proof of THM-H2 Claim 1 phase transition and NVFP4 / MXFP4 specializations. -/
theorem H2_PhaseTransition : H2_PhaseTransition_Spec := by
  refine ⟨?_, ?_, ?_⟩
  · intro b hb
    have hk_pos : (0 : ℝ) < (b : ℝ) - 1 := by
      have : (2 : ℝ) ≤ (b : ℝ) := by exact_mod_cast hb
      linarith
    have hd1 : (0 : ℝ) < 36 + 25 * ((b : ℝ) - 1) := by linarith
    have hd2 : (0 : ℝ) < 576 + ((b : ℝ) - 1) := by linarith
    constructor
    · constructor
      · intro hge
        have hmul : ((b : ℝ) - 1) * (36 + 25 * ((b : ℝ) - 1)) ≤
            ((b : ℝ) - 1) * (576 + ((b : ℝ) - 1)) := by
          have := (div_le_div_iff₀ hd2 hd1).mp hge
          linarith
        have hlin : 36 + 25 * ((b : ℝ) - 1) ≤ 576 + ((b : ℝ) - 1) :=
          le_of_mul_le_mul_left hmul hk_pos
        have hb_real : (b : ℝ) ≤ 23.5 := by linarith
        by_contra hgt
        have h24 : (24 : ℝ) ≤ (b : ℝ) := by exact_mod_cast (show 24 ≤ b by omega)
        linarith
      · intro hle
        have hb_real : (b : ℝ) ≤ 23 := by exact_mod_cast hle
        rw [ge_iff_le, div_le_div_iff₀ hd2 hd1]
        nlinarith
    · omega
  · unfold Rstar
    norm_num
  · unfold Rstar
    norm_num

/-- Proof of THM-H2 Claim 1 (exact worst-case upper bound and both attainment regimes). -/
theorem H2_Claim1 : H2_Claim1_Spec := by
  intro b hb q hq
  have hb0 : 0 < b := by omega
  have hbm1 : (0 : ℝ) < (b : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (b : ℝ) := by exact_mod_cast hb
    linarith
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Upper bound for all nonzero v
    intro v hv
    have hamax_pos : 0 < vecAmax hb0 v := vecAmax_pos hb0 hv
    set s : ℝ := vecAmax hb0 v / 6
    have hs_pos : 0 < s := by positivity
    have hs_ne : s ≠ 0 := ne_of_gt hs_pos
    have hnorm_pos : 0 < vecNormSq v := vecNormSq_pos hv
    unfold blockRelMSE
    rw [div_le_iff₀ hnorm_pos]
    set t : Fin b → ℝ := fun i => |v i| / s
    have ht_bounds : ∀ i : Fin b, 0 ≤ t i ∧ t i ≤ 6 := by
      intro i
      refine ⟨by positivity, ?_⟩
      have hle : |v i| ≤ vecAmax hb0 v := Finset.le_sup' (fun j => |v j|) (Finset.mem_univ i)
      have hs_def : s = vecAmax hb0 v / 6 := rfl
      simp only [t]
      rw [div_le_iff₀ hs_pos]
      linarith [hle, hs_def]
    obtain ⟨i₀, hi₀⟩ := vecAmax_attained hb0 v
    have ht_i₀ : t i₀ = 6 := by
      simp only [t, s, hi₀]
      field_simp [ne_of_gt hamax_pos]
    have herr_eq : blockErrSq hb0 q v = s ^ 2 * ∑ i : Fin b, (t i - q (t i)) ^ 2 := by
      unfold blockErrSq blockQuant
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [s]
      rw [ite_eq_right hs_ne]
      have h1 : v i - s * q (v i / s) = s * (v i / s - q (v i / s)) := by
        field_simp [hs_ne]
      rw [h1, mul_pow, isNearest_sq_abs hq (v i / s), abs_div, abs_of_pos hs_pos]
    have hnorm_eq : vecNormSq v = s ^ 2 * ∑ i : Fin b, (t i) ^ 2 := by
      unfold vecNormSq
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hti : (t i) ^ 2 = (v i) ^ 2 / s ^ 2 := by
        simp only [t, div_pow, sq_abs]
      rw [hti]
      field_simp [hs_ne]
    rw [herr_eq, hnorm_eq]
    -- Cancel s^2 > 0
    have hcore : ∑ i : Fin b, (t i - q (t i)) ^ 2 ≤ Rstar b * ∑ i : Fin b, (t i) ^ 2 := by
      have hsub : ∑ i : Fin b, ((t i - q (t i)) ^ 2 - Rstar b * (t i) ^ 2) ≤ 0 := by
        rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i₀)]
        have hi₀_err : (t i₀ - q (t i₀)) ^ 2 = 0 := by
          rw [ht_i₀]
          exact isNearest_sq_on_grid hq (by simp [e2m1Grid])
        rw [hi₀_err, ht_i₀]
        have hsum_erase : ∑ i ∈ Finset.univ.erase i₀, ((t i - q (t i)) ^ 2 - Rstar b * (t i) ^ 2) ≤
            36 * Rstar b := by
          have hmul : ((b : ℝ) - 1) * ∑ i ∈ Finset.univ.erase i₀,
              ((t i - q (t i)) ^ 2 - Rstar b * (t i) ^ 2) ≤
              ((b : ℝ) - 1) * (36 * Rstar b) := by
            rw [Finset.mul_sum]
            have hle_each : ∑ i ∈ Finset.univ.erase i₀,
                ((b : ℝ) - 1) * ((t i - q (t i)) ^ 2 - Rstar b * (t i) ^ 2) ≤
                ∑ _i ∈ Finset.univ.erase i₀, (36 * Rstar b) :=
              Finset.sum_le_sum fun i _ => dinkelbach_coord_bound hb hq (ht_bounds i).1 (ht_bounds i).2
            refine le_trans hle_each ?_
            rw [Finset.sum_const, nsmul_eq_mul, Finset.card_erase_of_mem (Finset.mem_univ i₀),
                Finset.card_univ, Fintype.card_fin, Nat.cast_sub (by omega : 1 ≤ b), Nat.cast_one]
          exact le_of_mul_le_mul_left hmul hbm1
        linarith
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at hsub
      linarith
    nlinarith [sq_pos_of_pos hs_pos]
  · -- (2) Exact attainment for b ≤ 23 via (6, 5, ..., 5)
    intro hble
    let v : Fin b → ℝ := fun i => if i.val = 0 then 6 else 5
    have hv : v ≠ 0 := by
      intro h0
      have := congrFun h0 ⟨0, hb0⟩
      simp [v] at this
    refine ⟨hv, ?_⟩
    have hamax : vecAmax hb0 v = 6 := by
      unfold vecAmax
      apply le_antisymm
      · refine Finset.sup'_le _ _ fun i _ => ?_
        simp only [v]
        split_ifs <;> norm_num
      · have hle : |v ⟨0, hb0⟩| ≤ Finset.univ.sup' ⟨⟨0, hb0⟩, Finset.mem_univ _⟩ (fun i : Fin b => |v i|) :=
          Finset.le_sup' (fun i : Fin b => |v i|) (Finset.mem_univ ⟨0, hb0⟩)
        have h0 : |v ⟨0, hb0⟩| = 6 := by simp [v]
        linarith
    have hs : vecAmax hb0 v / 6 = 1 := by rw [hamax]; norm_num
    have hcard_erase : ((Finset.univ.erase (⟨0, hb0⟩ : Fin b)).card : ℝ) = (b : ℝ) - 1 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin,
          Nat.cast_sub (by omega : 1 ≤ b), Nat.cast_one]
    have herr : blockErrSq hb0 q v = (b : ℝ) - 1 := by
      unfold blockErrSq blockQuant
      simp only [hs, one_ne_zero, ↓reduceIte, one_mul, div_one]
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (⟨0, hb0⟩ : Fin b))]
      have h0 : (v ⟨0, hb0⟩ - q (v ⟨0, hb0⟩)) ^ 2 = 0 := by
        simp only [v, ↓reduceIte]
        exact isNearest_sq_on_grid hq (by simp [e2m1Grid])
      have hrest : ∑ i ∈ Finset.univ.erase (⟨0, hb0⟩ : Fin b), (v i - q (v i)) ^ 2 = (b : ℝ) - 1 := by
        have hcongr : ∀ i ∈ Finset.univ.erase (⟨0, hb0⟩ : Fin b), (v i - q (v i)) ^ 2 = 1 := by
          intro i hi
          have hne : i.val ≠ 0 := fun h => (Finset.mem_erase.mp hi).1 (Fin.ext h)
          simp only [v, ite_eq_right hne]
          exact isNearest_sq_at_five hq
        rw [Finset.sum_congr rfl hcongr, Finset.sum_const, nsmul_eq_mul, hcard_erase, mul_one]
      linarith
    have hnorm : vecNormSq v = 36 + 25 * ((b : ℝ) - 1) := by
      unfold vecNormSq
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (⟨0, hb0⟩ : Fin b))]
      have h0 : (v ⟨0, hb0⟩) ^ 2 = 36 := by simp [v]; norm_num
      have hrest : ∑ i ∈ Finset.univ.erase (⟨0, hb0⟩ : Fin b), (v i) ^ 2 = 25 * ((b : ℝ) - 1) := by
        have hcongr : ∀ i ∈ Finset.univ.erase (⟨0, hb0⟩ : Fin b), (v i) ^ 2 = 25 := by
          intro i hi
          have hne : i.val ≠ 0 := fun h => (Finset.mem_erase.mp hi).1 (Fin.ext h)
          simp [v, ite_eq_right hne]; norm_num
        rw [Finset.sum_congr rfl hcongr, Finset.sum_const, nsmul_eq_mul, hcard_erase]
        ring
      linarith
    have hR : Rstar b = ((b : ℝ) - 1) / (36 + 25 * ((b : ℝ) - 1)) := by
      unfold Rstar
      have hge := (H2_PhaseTransition.1 b hb).1.mpr hble
      exact max_eq_left hge
    unfold blockRelMSE
    rw [herr, hnorm, hR]
  · -- (3) Exact attainment for b ≥ 24 via (6, 1/4, ..., 1/4)
    intro hbge
    let v : Fin b → ℝ := fun i => if i.val = 0 then 6 else 1 / 4
    have hv : v ≠ 0 := by
      intro h0
      have := congrFun h0 ⟨0, hb0⟩
      simp [v] at this
    refine ⟨hv, ?_⟩
    have hamax : vecAmax hb0 v = 6 := by
      unfold vecAmax
      apply le_antisymm
      · refine Finset.sup'_le _ _ fun i _ => ?_
        simp only [v]
        split_ifs <;> norm_num
      · have hle : |v ⟨0, hb0⟩| ≤ Finset.univ.sup' ⟨⟨0, hb0⟩, Finset.mem_univ _⟩ (fun i : Fin b => |v i|) :=
          Finset.le_sup' (fun i : Fin b => |v i|) (Finset.mem_univ ⟨0, hb0⟩)
        have h0 : |v ⟨0, hb0⟩| = 6 := by simp [v]
        linarith
    have hs : vecAmax hb0 v / 6 = 1 := by rw [hamax]; norm_num
    have hcard_erase : ((Finset.univ.erase (⟨0, hb0⟩ : Fin b)).card : ℝ) = (b : ℝ) - 1 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin,
          Nat.cast_sub (by omega : 1 ≤ b), Nat.cast_one]
    have herr : blockErrSq hb0 q v = ((b : ℝ) - 1) / 16 := by
      unfold blockErrSq blockQuant
      simp only [hs, one_ne_zero, ↓reduceIte, one_mul, div_one]
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (⟨0, hb0⟩ : Fin b))]
      have h0 : (v ⟨0, hb0⟩ - q (v ⟨0, hb0⟩)) ^ 2 = 0 := by
        simp only [v, ↓reduceIte]
        exact isNearest_sq_on_grid hq (by simp [e2m1Grid])
      have hrest : ∑ i ∈ Finset.univ.erase (⟨0, hb0⟩ : Fin b), (v i - q (v i)) ^ 2 =
          ((b : ℝ) - 1) / 16 := by
        have hcongr : ∀ i ∈ Finset.univ.erase (⟨0, hb0⟩ : Fin b), (v i - q (v i)) ^ 2 = 1 / 16 := by
          intro i hi
          have hne : i.val ≠ 0 := fun h => (Finset.mem_erase.mp hi).1 (Fin.ext h)
          simp only [v, ite_eq_right hne]
          exact isNearest_sq_at_quarter hq
        rw [Finset.sum_congr rfl hcongr, Finset.sum_const, nsmul_eq_mul, hcard_erase]
        ring
      linarith
    have hnorm : vecNormSq v = 36 + ((b : ℝ) - 1) / 16 := by
      unfold vecNormSq
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (⟨0, hb0⟩ : Fin b))]
      have h0 : (v ⟨0, hb0⟩) ^ 2 = 36 := by simp [v]; norm_num
      have hrest : ∑ i ∈ Finset.univ.erase (⟨0, hb0⟩ : Fin b), (v i) ^ 2 = ((b : ℝ) - 1) / 16 := by
        have hcongr : ∀ i ∈ Finset.univ.erase (⟨0, hb0⟩ : Fin b), (v i) ^ 2 = 1 / 16 := by
          intro i hi
          have hne : i.val ≠ 0 := fun h => (Finset.mem_erase.mp hi).1 (Fin.ext h)
          simp [v, ite_eq_right hne]; norm_num
        rw [Finset.sum_congr rfl hcongr, Finset.sum_const, nsmul_eq_mul, hcard_erase]
        ring
      linarith
    have hR : Rstar b = ((b : ℝ) - 1) / (576 + ((b : ℝ) - 1)) := by
      unfold Rstar
      have hlt : ¬ (((b : ℝ) - 1) / (36 + 25 * ((b : ℝ) - 1)) ≥ ((b : ℝ) - 1) / (576 + ((b : ℝ) - 1))) := by
        intro hge
        have hle := (H2_PhaseTransition.1 b hb).1.mp hge
        omega
      exact max_eq_right (le_of_not_ge hlt)
    unfold blockRelMSE
    rw [herr, hnorm, hR]
    have hd : (576 : ℝ) + ((b : ℝ) - 1) ≠ 0 := by linarith
    field_simp [hd]
    ring

/-! ### Part 3: Sylvester Hadamard properties (Kronecker, Orthogonality, RHT Isometry) -/

private lemma bitDotParity_zero_right : ∀ m i : ℕ, bitDotParity m i 0 = false
  | 0, _ => rfl
  | m + 1, i => by
      simp [bitDotParity, bitDotParity_zero_right m (i / 2)]

private lemma bitDotParity_one_right {m : ℕ} (hm : 1 ≤ m) (i : ℕ) :
    bitDotParity m i 1 = decide (i % 2 = 1) := by
  cases m with
  | zero => omega
  | succ m' =>
    simp [bitDotParity, bitDotParity_zero_right m' (i / 2)]

private lemma bitDotParity_kronecker (m₁ : ℕ) :
    ∀ (m₂ c k p q : ℕ), p < 2 ^ m₂ → q < 2 ^ m₂ →
      bitDotParity (m₁ + m₂) (c * 2 ^ m₂ + p) (k * 2 ^ m₂ + q) =
        xor (bitDotParity m₁ c k) (bitDotParity m₂ p q)
  | 0, c, k, p, q, hp, hq => by
      have hp0 : p = 0 := by simp at hp; omega
      have hq0 : q = 0 := by simp at hq; omega
      subst hp0; subst hq0
      simp [bitDotParity]
  | m₂ + 1, c, k, p, q, hp, hq => by
      have hmod1 : (c * 2 ^ (m₂ + 1) + p) % 2 = p % 2 := by
        rw [Nat.pow_succ, ← mul_assoc, Nat.mul_add_mod_self_right]
      have hmod2 : (k * 2 ^ (m₂ + 1) + q) % 2 = q % 2 := by
        rw [Nat.pow_succ, ← mul_assoc, Nat.mul_add_mod_self_right]
      have hdiv1 : (c * 2 ^ (m₂ + 1) + p) / 2 = c * 2 ^ m₂ + p / 2 := by
        rw [Nat.pow_succ, ← mul_assoc, mul_comm (c * 2 ^ m₂) 2, Nat.mul_add_div (by norm_num : 0 < 2)]
      have hdiv2 : (k * 2 ^ (m₂ + 1) + q) / 2 = k * 2 ^ m₂ + q / 2 := by
        rw [Nat.pow_succ, ← mul_assoc, mul_comm (k * 2 ^ m₂) 2, Nat.mul_add_div (by norm_num : 0 < 2)]
      have hp' : p / 2 < 2 ^ m₂ := by rw [Nat.div_lt_iff_lt_mul (by norm_num)]; simpa [Nat.pow_succ] using hp
      have hq' : q / 2 < 2 ^ m₂ := by rw [Nat.div_lt_iff_lt_mul (by norm_num)]; simpa [Nat.pow_succ] using hq
      have hadd : m₁ + (m₂ + 1) = (m₁ + m₂) + 1 := by omega
      rw [hadd]
      simp only [bitDotParity, hmod1, hmod2, hdiv1, hdiv2]
      rw [bitDotParity_kronecker m₁ m₂ c k (p / 2) (q / 2) hp' hq']
      cases bitDotParity m₁ c k <;> cases decide (p % 2 = 1 ∧ q % 2 = 1) <;>
        cases bitDotParity m₂ (p / 2) (q / 2) <;> rfl

private lemma sylvester_kronecker (m₁ m₂ c k p q : ℕ) (hp : p < 2 ^ m₂) (hq : q < 2 ^ m₂) :
    sylvesterEntry (m₁ + m₂) (c * 2 ^ m₂ + p) (k * 2 ^ m₂ + q) =
      sylvesterEntry m₁ c k * sylvesterEntry m₂ p q := by
  unfold sylvesterEntry
  rw [bitDotParity_kronecker m₁ m₂ c k p q hp hq]
  cases bitDotParity m₁ c k <;> cases bitDotParity m₂ p q <;> norm_num

private lemma sylvester_orthog :
    ∀ (m : ℕ) (j k : Fin (2 ^ m)),
      ∑ i : Fin (2 ^ m), sylvesterEntry m i.val j.val * sylvesterEntry m i.val k.val =
        if j = k then (2 ^ m : ℝ) else 0
  | 0, j, k => by
      have hj : j = ⟨0, by norm_num⟩ := Fin.ext (by have := j.isLt; simp at this; omega)
      have hk : k = ⟨0, by norm_num⟩ := Fin.ext (by have := k.isLt; simp at this; omega)
      subst hj; subst hk
      simp [sylvesterEntry, bitDotParity]
  | m + 1, j, k => by
      -- Split `Fin (2^(m+1))` into even `2*i` and odd `2*i + 1`
      let e : Fin (2 ^ m) × Fin 2 ≃ Fin (2 ^ (m + 1)) :=
        { toFun := fun p => ⟨2 * p.1.val + p.2.val, by
            have h1 : p.1.val < 2 ^ m := p.1.isLt
            have h2 : p.2.val < 2 := p.2.isLt
            rw [Nat.pow_succ]; omega⟩
          invFun := fun idx => (⟨idx.val / 2, by
            have hlt : idx.val < 2 ^ m * 2 := by simpa [Nat.pow_succ] using idx.isLt
            omega⟩,
            ⟨idx.val % 2, Nat.mod_lt _ (by norm_num)⟩)
          left_inv := fun ⟨⟨a, ha⟩, ⟨b, hb⟩⟩ => by
            ext <;> dsimp <;> omega
          right_inv := fun ⟨x, hx⟩ => by
            ext; dsimp; omega }
      rw [← Fintype.sum_equiv e
        (fun p => sylvesterEntry (m + 1) (2 * p.1.val + p.2.val) j.val *
                  sylvesterEntry (m + 1) (2 * p.1.val + p.2.val) k.val)
        (fun i => sylvesterEntry (m + 1) i.val j.val * sylvesterEntry (m + 1) i.val k.val)
        (fun _ => rfl)]
      rw [Fintype.sum_prod_type]
      simp_rw [Fin.sum_univ_two]
      have hterm : ∀ i : Fin (2 ^ m),
          sylvesterEntry (m + 1) (2 * i.val + 0) j.val * sylvesterEntry (m + 1) (2 * i.val + 0) k.val +
          sylvesterEntry (m + 1) (2 * i.val + 1) j.val * sylvesterEntry (m + 1) (2 * i.val + 1) k.val =
          (if j.val % 2 = k.val % 2 then 2 else 0) *
            (sylvesterEntry m i.val (j.val / 2) * sylvesterEntry m i.val (k.val / 2)) := by
        intro i
        have h0 : (2 * i.val + 0) % 2 = 0 := by omega
        have h0d : (2 * i.val + 0) / 2 = i.val := by omega
        have h1 : (2 * i.val + 1) % 2 = 1 := by omega
        have h1d : (2 * i.val + 1) / 2 = i.val := by omega
        unfold sylvesterEntry
        simp only [bitDotParity, h0, h0d, h1, h1d]
        have hj2 : j.val % 2 = 0 ∨ j.val % 2 = 1 := Nat.mod_two_eq_zero_or_one j.val
        have hk2 : k.val % 2 = 0 ∨ k.val % 2 = 1 := Nat.mod_two_eq_zero_or_one k.val
        rcases hj2 with hj2 | hj2 <;> rcases hk2 with hk2 | hk2 <;>
          cases bitDotParity m i.val (j.val / 2) <;> cases bitDotParity m i.val (k.val / 2) <;>
          (simp only [hj2, hk2]; norm_num)
      simp only [Fin.val_zero, Fin.val_one]
      rw [Finset.sum_congr rfl fun i _ => hterm i]
      rw [← Finset.mul_sum]
      have hj' : j.val / 2 < 2 ^ m := by
        have hlt : j.val < 2 ^ m * 2 := by simpa [Nat.pow_succ] using j.isLt
        omega
      have hk' : k.val / 2 < 2 ^ m := by
        have hlt : k.val < 2 ^ m * 2 := by simpa [Nat.pow_succ] using k.isLt
        omega
      rw [sylvester_orthog m ⟨j.val / 2, hj'⟩ ⟨k.val / 2, hk'⟩]
      by_cases hmod : j.val % 2 = k.val % 2
      · by_cases hdiv : (⟨j.val / 2, hj'⟩ : Fin (2 ^ m)) = ⟨k.val / 2, hk'⟩
        · have heq : j = k := by
            ext; have hd : j.val / 2 = k.val / 2 := congrArg Fin.val hdiv; omega
          simp [heq, pow_succ, mul_comm]
        · have hne : j ≠ k := by
            intro h; apply hdiv; ext; simp [h]
          simp [hmod, hdiv, hne]
      · have hne : j ≠ k := by intro h; apply hmod; simp [h]
        simp [hmod, hne]

private lemma signVal_sq (b : Bool) : (signVal b) ^ 2 = 1 := by
  cases b <;> norm_num [signVal]

private lemma signVal_mul_self (b : Bool) : signVal b * signVal b = 1 := by
  cases b <;> norm_num [signVal]

private lemma rhtInverse_rhtForward (m : ℕ) (d : Fin (2 ^ m) → Bool) (x : Fin (2 ^ m) → ℝ) :
    rhtInverse m d (rhtForward m d x) = x := by
  funext k
  unfold rhtInverse rhtForward
  have hn_pos : (0 : ℝ) < (2 ^ m : ℝ) := by positivity
  have hsq : Real.sqrt (2 ^ m : ℝ) * Real.sqrt (2 ^ m : ℝ) = (2 ^ m : ℝ) :=
    Real.mul_self_sqrt (le_of_lt hn_pos)
  calc (1 / Real.sqrt (2 ^ m : ℝ)) * signVal (d k) *
        ∑ i : Fin (2 ^ m), sylvesterEntry m i.val k.val *
          ((1 / Real.sqrt (2 ^ m : ℝ)) * ∑ j : Fin (2 ^ m), sylvesterEntry m i.val j.val * (signVal (d j) * x j))
      = (1 / (2 ^ m : ℝ)) * signVal (d k) *
          ∑ j : Fin (2 ^ m), (signVal (d j) * x j) *
            ∑ i : Fin (2 ^ m), sylvesterEntry m i.val k.val * sylvesterEntry m i.val j.val := by
          have h1 : ∀ i : Fin (2 ^ m),
              sylvesterEntry m i.val k.val *
                ((1 / Real.sqrt (2 ^ m : ℝ)) * ∑ j : Fin (2 ^ m), sylvesterEntry m i.val j.val * (signVal (d j) * x j)) =
              (1 / Real.sqrt (2 ^ m : ℝ)) * ∑ j : Fin (2 ^ m),
                (signVal (d j) * x j) * (sylvesterEntry m i.val k.val * sylvesterEntry m i.val j.val) := by
            intro i
            rw [← mul_assoc, mul_comm (sylvesterEntry m i.val k.val), mul_assoc]
            congr 1
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => by ring
          simp_rw [h1, ← Finset.mul_sum]
          rw [Finset.sum_comm]
          simp_rw [← Finset.mul_sum]
          have hinv : (1 / Real.sqrt (2 ^ m : ℝ)) * (1 / Real.sqrt (2 ^ m : ℝ)) = 1 / (2 ^ m : ℝ) := by
            rw [one_div_mul_one_div, hsq]
          calc (1 / Real.sqrt (2 ^ m : ℝ)) * signVal (d k) *
                ((1 / Real.sqrt (2 ^ m : ℝ)) * ∑ j : Fin (2 ^ m), (signVal (d j) * x j) *
                  ∑ i : Fin (2 ^ m), sylvesterEntry m i.val k.val * sylvesterEntry m i.val j.val)
              = ((1 / Real.sqrt (2 ^ m : ℝ)) * (1 / Real.sqrt (2 ^ m : ℝ))) * signVal (d k) *
                  ∑ j : Fin (2 ^ m), (signVal (d j) * x j) *
                    ∑ i : Fin (2 ^ m), sylvesterEntry m i.val k.val * sylvesterEntry m i.val j.val := by ring
            _ = _ := by rw [hinv]
    _ = (1 / (2 ^ m : ℝ)) * signVal (d k) * ((signVal (d k) * x k) * (2 ^ m : ℝ)) := by
          congr 1
          simp_rw [sylvester_orthog m k]
          simp
    _ = x k := by
          have hne : (2 ^ m : ℝ) ≠ 0 := ne_of_gt hn_pos
          calc (1 / (2 ^ m : ℝ)) * signVal (d k) * ((signVal (d k) * x k) * (2 ^ m : ℝ))
              = ((1 / (2 ^ m : ℝ)) * (2 ^ m : ℝ)) * (signVal (d k) * signVal (d k)) * x k := by ring
            _ = x k := by rw [one_div_mul_cancel hne, signVal_mul_self, one_mul, one_mul]

private lemma rhtInverse_sub (m : ℕ) (d : Fin (2 ^ m) → Bool) (y₁ y₂ : Fin (2 ^ m) → ℝ) (j : Fin (2 ^ m)) :
    rhtInverse m d y₁ j - rhtInverse m d y₂ j = rhtInverse m d (fun i => y₁ i - y₂ i) j := by
  unfold rhtInverse
  rw [← mul_sub, ← Finset.sum_sub_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => by ring

private lemma rhtInverse_normSq (m : ℕ) (d : Fin (2 ^ m) → Bool) (z : Fin (2 ^ m) → ℝ) :
    vecNormSq (rhtInverse m d z) = vecNormSq z := by
  have hn_pos : (0 : ℝ) < (2 ^ m : ℝ) := by positivity
  have hsq : Real.sqrt (2 ^ m : ℝ) * Real.sqrt (2 ^ m : ℝ) = (2 ^ m : ℝ) :=
    Real.mul_self_sqrt (le_of_lt hn_pos)
  have hinv : (1 / Real.sqrt (2 ^ m : ℝ)) ^ 2 = 1 / (2 ^ m : ℝ) := by
    rw [sq, one_div_mul_one_div, hsq]
  -- Use symmetry of Sylvester matrix: `bitDotParity m i j = bitDotParity m j i`
  have hsym : ∀ a b : ℕ, bitDotParity m a b = bitDotParity m b a := by
    clear z d hn_pos hsq hinv
    induction m with
    | zero => intro a b; rfl
    | succ m ih =>
      intro a b
      simp only [bitDotParity, and_comm, ih (a / 2) (b / 2)]
  have hsymE : ∀ a b : ℕ, sylvesterEntry m a b = sylvesterEntry m b a := by
    intro a b; unfold sylvesterEntry; rw [hsym a b]
  unfold vecNormSq rhtInverse
  calc ∑ j : Fin (2 ^ m), ((1 / Real.sqrt (2 ^ m : ℝ)) * signVal (d j) *
          ∑ i : Fin (2 ^ m), sylvesterEntry m i.val j.val * z i) ^ 2
      = (1 / (2 ^ m : ℝ)) * ∑ j : Fin (2 ^ m),
          (∑ i₁ : Fin (2 ^ m), sylvesterEntry m j.val i₁.val * z i₁) *
          (∑ i₂ : Fin (2 ^ m), sylvesterEntry m j.val i₂.val * z i₂) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          have h1 : ((1 / Real.sqrt (2 ^ m : ℝ)) * signVal (d j) *
              ∑ i : Fin (2 ^ m), sylvesterEntry m i.val j.val * z i) ^ 2 =
            (1 / Real.sqrt (2 ^ m : ℝ)) ^ 2 * (signVal (d j)) ^ 2 *
              ((∑ i : Fin (2 ^ m), sylvesterEntry m j.val i.val * z i) *
               (∑ i : Fin (2 ^ m), sylvesterEntry m j.val i.val * z i)) := by
            have hsw : ∑ i : Fin (2 ^ m), sylvesterEntry m i.val j.val * z i =
                ∑ i : Fin (2 ^ m), sylvesterEntry m j.val i.val * z i :=
              Finset.sum_congr rfl fun i _ => by rw [hsymE]
            rw [hsw]; ring
          rw [h1, hinv, signVal_sq, mul_one]
    _ = (1 / (2 ^ m : ℝ)) * ∑ i₁ : Fin (2 ^ m), ∑ i₂ : Fin (2 ^ m),
          (z i₁ * z i₂) * ∑ j : Fin (2 ^ m), sylvesterEntry m j.val i₁.val * sylvesterEntry m j.val i₂.val := by
          congr 1
          simp_rw [Finset.sum_mul, Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun i₁ _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun i₂ _ => ?_
          refine Finset.sum_congr rfl fun j _ => by ring
    _ = (1 / (2 ^ m : ℝ)) * ∑ i₁ : Fin (2 ^ m), (z i₁ * z i₁) * (2 ^ m : ℝ) := by
          congr 1
          refine Finset.sum_congr rfl fun i₁ _ => ?_
          simp_rw [sylvester_orthog m i₁]
          simp
    _ = ∑ i₁ : Fin (2 ^ m), (z i₁) ^ 2 := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i₁ _ => ?_
          have hne : (2 ^ m : ℝ) ≠ 0 := ne_of_gt hn_pos
          calc (1 / (2 ^ m : ℝ)) * (z i₁ * z i₁ * (2 ^ m : ℝ))
              = ((1 / (2 ^ m : ℝ)) * (2 ^ m : ℝ)) * (z i₁) ^ 2 := by ring
            _ = (z i₁) ^ 2 := by rw [one_div_mul_cancel hne, one_mul]

/-- Equivalence splitting `Fin (2^(m₁+m₂))` into `(block r, offset p)`. -/
private def blockEquiv (m₁ m₂ : ℕ) : Fin (2 ^ m₁) × Fin (2 ^ m₂) ≃ Fin (2 ^ (m₁ + m₂)) where
  toFun := fun rp => ⟨rp.1.val * 2 ^ m₂ + rp.2.val, block_idx_lt rp.1.isLt rp.2.isLt⟩
  invFun := fun idx =>
    (⟨idx.val / 2 ^ m₂, by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos m₂), ← Nat.pow_add]; exact idx.isLt⟩,
     ⟨idx.val % 2 ^ m₂, Nat.mod_lt idx.val (Nat.two_pow_pos m₂)⟩)
  left_inv := fun ⟨⟨r, hr⟩, ⟨p, hp⟩⟩ => by
    have hb : 0 < 2 ^ m₂ := Nat.two_pow_pos m₂
    ext
    · dsimp
      rw [mul_comm r (2 ^ m₂), Nat.mul_add_div hb, Nat.div_eq_of_lt hp, add_zero]
    · dsimp
      rw [mul_comm r (2 ^ m₂), Nat.mul_add_mod, Nat.mod_eq_of_lt hp]
  right_inv := fun ⟨x, hx⟩ => by
    ext; dsimp
    rw [mul_comm, Nat.div_add_mod]

/-- Total rotated error equals the sum of per-block quantization errors on `y = T x`. -/
private lemma rht_errSq_eq_sum_blocks (m₁ m₂ : ℕ) (q : ℝ → ℝ)
    (d : Fin (2 ^ (m₁ + m₂)) → Bool) (x : Fin (2 ^ (m₁ + m₂)) → ℝ) :
    ∑ j : Fin (2 ^ (m₁ + m₂)), (x j - rhtReconstruct m₁ m₂ q d x j) ^ 2 =
      ∑ r : Fin (2 ^ m₁), blockErrSq (Nat.two_pow_pos m₂) q
        (extractBlock m₁ m₂ (rhtForward (m₁ + m₂) d x) r) := by
  set y := rhtForward (m₁ + m₂) d x
  have hinv : ∀ j, x j - rhtReconstruct m₁ m₂ q d x j =
      rhtInverse (m₁ + m₂) d (fun i => y i - quantBlocks m₁ m₂ q y i) j := by
    intro j
    unfold rhtReconstruct
    have hx : x j = rhtInverse (m₁ + m₂) d y j :=
      (congrFun (rhtInverse_rhtForward (m₁ + m₂) d x) j).symm
    rw [hx, rhtInverse_sub]
  simp_rw [hinv]
  change vecNormSq (rhtInverse (m₁ + m₂) d (fun i => y i - quantBlocks m₁ m₂ q y i)) = _
  rw [rhtInverse_normSq]
  unfold vecNormSq
  rw [← Fintype.sum_equiv (blockEquiv m₁ m₂)
    (fun rp => (y (blockEquiv m₁ m₂ rp) - quantBlocks m₁ m₂ q y (blockEquiv m₁ m₂ rp)) ^ 2)
    (fun i => (y i - quantBlocks m₁ m₂ q y i) ^ 2)
    (fun _ => rfl)]
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun r _ => ?_
  unfold blockErrSq
  refine Finset.sum_congr rfl fun p _ => ?_
  have hb : 0 < 2 ^ m₂ := Nat.two_pow_pos m₂
  have hdiv : (r.val * 2 ^ m₂ + p.val) / 2 ^ m₂ = r.val := by
    rw [mul_comm r.val (2 ^ m₂), Nat.mul_add_div hb, Nat.div_eq_of_lt p.isLt, add_zero]
  have hmod : (r.val * 2 ^ m₂ + p.val) % 2 ^ m₂ = p.val := by
    rw [mul_comm r.val (2 ^ m₂), Nat.mul_add_mod, Nat.mod_eq_of_lt p.isLt]
  have hblk_eq : quantBlocks m₁ m₂ q y ⟨r.val * 2 ^ m₂ + p.val, block_idx_lt r.isLt p.isLt⟩ =
      blockQuant hb q (extractBlock m₁ m₂ y r) p := by
    unfold quantBlocks
    have hr_eq : (⟨(r.val * 2 ^ m₂ + p.val) / 2 ^ m₂, by
        rw [Nat.div_lt_iff_lt_mul hb, ← Nat.pow_add]; exact block_idx_lt r.isLt p.isLt⟩ : Fin (2 ^ m₁)) = r :=
      Fin.ext hdiv
    have hp_eq : (⟨(r.val * 2 ^ m₂ + p.val) % 2 ^ m₂, Nat.mod_lt _ hb⟩ : Fin (2 ^ m₂)) = p :=
      Fin.ext hmod
    dsimp only
    rw [hr_eq, hp_eq]
  change (y ⟨r.val * 2 ^ m₂ + p.val, block_idx_lt r.isLt p.isLt⟩ -
      quantBlocks m₁ m₂ q y ⟨r.val * 2 ^ m₂ + p.val, block_idx_lt r.isLt p.isLt⟩) ^ 2 = _
  rw [hblk_eq]
  rfl

/-! ### Part 4: Claim 2b — Exact every-`D` oblivious adversary (`1 / 61`) -/

/-- Proof of THM-H2 Claim 2b: `x = e₀ + e₁ / 11` has exact rotated relative MSE `1 / 61` for every `D`. -/
theorem H2_Claim2b : H2_Claim2b_Spec := by
  intro m₁ m₂ hm₂ q hq d
  let m := m₁ + m₂
  let n := 2 ^ m
  let b := 2 ^ m₂
  have hm : 1 ≤ m := by omega
  have hn_ge2 : 2 ≤ n := by
    have : 2 ^ 1 ≤ 2 ^ m := Nat.pow_le_pow_right (by norm_num) hm
    simpa [n] using this
  have hn_ge2' : 2 ≤ 2 ^ (m₁ + m₂) := hn_ge2
  have hb_ge2 : 2 ≤ b := by
    have : 2 ^ 1 ≤ 2 ^ m₂ := Nat.pow_le_pow_right (by norm_num) hm₂
    simpa [b] using this
  have hb_pos : 0 < b := by omega
  have hb_even : 2 ∣ b := by
    have : m₂ = (m₂ - 1) + 1 := by omega
    rw [show b = 2 ^ m₂ from rfl, this, Nat.pow_succ]
    exact dvd_mul_left 2 _
  have hn_pos : (0 : ℝ) < (n : ℝ) := by positivity
  have hsqrt_pos : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.mpr hn_pos
  have hsqrt_ne : Real.sqrt (n : ℝ) ≠ 0 := ne_of_gt hsqrt_pos
  set x := obliviousAdversary n
  -- Norm squared of x = e₀ + (1/11) e₁ is 122 / 121
  have hnorm_x : vecNormSq x = 122 / 121 := by
    unfold vecNormSq
    let i0 : Fin n := ⟨0, by omega⟩
    let i1 : Fin n := ⟨1, by omega⟩
    have h01 : i1 ∈ Finset.univ.erase i0 := Finset.mem_erase.mpr ⟨by intro h; simp [i0, i1] at h, Finset.mem_univ _⟩
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i0)]
    rw [← Finset.add_sum_erase (Finset.univ.erase i0) _ h01]
    have hrest : ∑ j ∈ (Finset.univ.erase i0).erase i1, (x j) ^ 2 = 0 := by
      refine Finset.sum_eq_zero fun j hj => ?_
      have hj1 : j ≠ i1 := (Finset.mem_erase.mp hj).1
      have hj0 : j ≠ i0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
      have hne0 : j.val ≠ 0 := fun h => hj0 (Fin.ext h)
      have hne1 : j.val ≠ 1 := fun h => hj1 (Fin.ext h)
      simp [x, obliviousAdversary, hne0, hne1]
    rw [hrest, add_zero]
    simp [x, obliviousAdversary, i0, i1]
    norm_num
  -- Explicit formula for y = T x
  let s0 : ℝ := signVal (d ⟨0, by omega⟩)
  let s1 : ℝ := signVal (d ⟨1, by omega⟩)
  have hy_val : ∀ i : Fin n,
      rhtForward m d x i = (1 / Real.sqrt (n : ℝ)) * (s0 + (if i.val % 2 = 1 then -1 else 1) * (s1 / 11)) := by
    intro i
    unfold rhtForward
    have hcast : (2 ^ m : ℝ) = (n : ℝ) := by simp [n]
    rw [hcast]
    congr 1
    let j0 : Fin n := ⟨0, by omega⟩
    let j1 : Fin n := ⟨1, by omega⟩
    have h01 : j1 ∈ Finset.univ.erase j0 := Finset.mem_erase.mpr ⟨by intro h; simp [j0, j1] at h, Finset.mem_univ _⟩
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ j0)]
    rw [← Finset.add_sum_erase (Finset.univ.erase j0) _ h01]
    have hrest : ∑ j ∈ (Finset.univ.erase j0).erase j1,
        sylvesterEntry m i.val j.val * (signVal (d j) * x j) = 0 := by
      refine Finset.sum_eq_zero fun j hj => ?_
      have hj1 : j ≠ j1 := (Finset.mem_erase.mp hj).1
      have hj0 : j ≠ j0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
      have hne0 : j.val ≠ 0 := fun h => hj0 (Fin.ext h)
      have hne1 : j.val ≠ 1 := fun h => hj1 (Fin.ext h)
      simp [x, obliviousAdversary, hne0, hne1]
    rw [hrest, add_zero]
    have hE0 : sylvesterEntry m i.val 0 = 1 := by simp [sylvesterEntry, bitDotParity_zero_right]
    have hE1 : sylvesterEntry m i.val 1 = if i.val % 2 = 1 then -1 else 1 := by
      simp [sylvesterEntry, bitDotParity_one_right hm]
    simp only [j0, j1, x, obliviousAdversary, hE0, hE1, s0, s1]
    simp only [↓reduceIte, show (1 : ℕ) ≠ 0 by norm_num]
    ring
  -- Compute |y_i| for every i based on parity of i and whether s0 = s1
  have hy_abs : ∀ i : Fin n,
      |rhtForward m d x i| =
        if (i.val % 2 = 0) ↔ (d ⟨0, by omega⟩ = d ⟨1, by omega⟩)
        then 12 / (11 * Real.sqrt (n : ℝ))
        else 10 / (11 * Real.sqrt (n : ℝ)) := by
    intro i
    rw [hy_val i, abs_mul, abs_of_pos (by positivity : 0 < 1 / Real.sqrt (n : ℝ))]
    have hi2 : i.val % 2 = 0 ∨ i.val % 2 = 1 := Nat.mod_two_eq_zero_or_one i.val
    cases hd0 : d ⟨0, by omega⟩ <;> cases hd1 : d ⟨1, by omega⟩ <;> rcases hi2 with hi2 | hi2 <;>
      simp only [s0, s1, hd0, hd1, signVal, hi2] <;>
      simp <;> norm_num <;> ring
  -- Evaluate blockErrSq on EVERY aligned block r : Fin (2^m₁)
  have hblock_err : ∀ r : Fin (2 ^ m₁),
      blockErrSq hb_pos q (extractBlock m₁ m₂ (rhtForward m d x) r) =
        (2 * (b : ℝ)) / (121 * (n : ℝ)) := by
    intro r
    set blk := extractBlock m₁ m₂ (rhtForward m d x) r
    have hpar : ∀ p : Fin b, (r.val * b + p.val) % 2 = p.val % 2 := by
      intro p
      have h2b : 2 ∣ r.val * b := dvd_mul_of_dvd_right hb_even r.val
      obtain ⟨k, hk⟩ := h2b
      rw [hk, Nat.mul_add_mod_self_left]
    have hblk_abs : ∀ p : Fin b,
        |blk p| =
          if (p.val % 2 = 0) ↔ (d ⟨0, by omega⟩ = d ⟨1, by omega⟩)
          then 12 / (11 * Real.sqrt (n : ℝ))
          else 10 / (11 * Real.sqrt (n : ℝ)) := by
      intro p
      have h := hy_abs ⟨r.val * 2 ^ m₂ + p.val, block_idx_lt r.isLt p.isLt⟩
      have hp' : (r.val * 2 ^ m₂ + p.val) % 2 = p.val % 2 := hpar p
      simpa only [blk, extractBlock, hp'] using h
    have hamax : vecAmax hb_pos blk = 12 / (11 * Real.sqrt (n : ℝ)) := by
      apply le_antisymm
      · refine vecAmax_le hb_pos blk fun p => ?_
        rw [hblk_abs p]
        split_ifs
        · exact le_rfl
        · exact div_le_div_of_nonneg_right (by norm_num) (by positivity)
      · by_cases hdeq : d ⟨0, by omega⟩ = d ⟨1, by omega⟩
        · have hle : |blk ⟨0, by omega⟩| ≤ vecAmax hb_pos blk := le_vecAmax hb_pos blk ⟨0, by omega⟩
          have h0 : |blk ⟨0, by omega⟩| = 12 / (11 * Real.sqrt (n : ℝ)) := by
            rw [hblk_abs ⟨0, by omega⟩, ite_eq_left (by simp only [Nat.zero_mod, true_iff]; exact hdeq)]
          exact le_trans (le_of_eq h0.symm) hle
        · have hle : |blk ⟨1, by omega⟩| ≤ vecAmax hb_pos blk := le_vecAmax hb_pos blk ⟨1, by omega⟩
          have h1 : |blk ⟨1, by omega⟩| = 12 / (11 * Real.sqrt (n : ℝ)) := by
            rw [hblk_abs ⟨1, by omega⟩, ite_eq_left (by
              constructor
              · intro h; simp at h
              · intro h; exact absurd h hdeq)]
          exact le_trans (le_of_eq h1.symm) hle
    set sc : ℝ := 2 / (11 * Real.sqrt (n : ℝ))
    have hsc_eq : vecAmax hb_pos blk / 6 = sc := by
      rw [hamax]; simp only [sc]; field_simp [hsqrt_ne]; norm_num
    have hsc_pos : 0 < sc := by positivity
    have hsc_ne : sc ≠ 0 := ne_of_gt hsc_pos
    have hsc_sq : sc ^ 2 = 4 / (121 * (n : ℝ)) := by
      simp only [sc, div_pow, mul_pow, Real.sq_sqrt (le_of_lt hn_pos)]
      norm_num
    -- Evaluate each entry's squared error
    have hentry : ∀ p : Fin b,
        (blk p - blockQuant hb_pos q blk p) ^ 2 =
          if (p.val % 2 = 0) ↔ (d ⟨0, by omega⟩ = d ⟨1, by omega⟩) then 0 else sc ^ 2 := by
      intro p
      unfold blockQuant
      simp only [hsc_eq, ite_eq_right hsc_ne]
      have hfac : blk p - sc * q (blk p / sc) = sc * (blk p / sc - q (blk p / sc)) := by
        field_simp [hsc_ne]
      rw [hfac, mul_pow, isNearest_sq_abs hq (blk p / sc), abs_div, abs_of_pos hsc_pos, hblk_abs p]
      split_ifs
      · have h6 : (12 / (11 * Real.sqrt (n : ℝ))) / sc = 6 := by
          simp only [sc]; field_simp [hsqrt_ne]; norm_num
        rw [h6, isNearest_sq_on_grid hq (by simp [e2m1Grid]), mul_zero]
      · have h5 : (10 / (11 * Real.sqrt (n : ℝ))) / sc = 5 := by
          simp only [sc]; field_simp [hsqrt_ne]; norm_num
        rw [h5, isNearest_sq_at_five hq, mul_one]
    unfold blockErrSq
    simp_rw [hentry]
    -- Count entries in Fin b (b = 2^m₂ ≥ 2) matching each parity: pair (2k, 2k+1)
    have hb_two : b = 2 * 2 ^ (m₂ - 1) := by
      calc b = 2 ^ ((m₂ - 1) + 1) := by rw [show (m₂ - 1) + 1 = m₂ by omega]
        _ = 2 * 2 ^ (m₂ - 1) := by rw [Nat.pow_succ, mul_comm]
    let ePair : Fin (2 ^ (m₂ - 1)) × Fin 2 ≃ Fin b :=
      { toFun := fun q' => ⟨2 * q'.1.val + q'.2.val, by
          have h1 := q'.1.isLt; have h2 := q'.2.isLt; omega⟩
        invFun := fun p => (⟨p.val / 2, by have hp := p.isLt; omega⟩,
                            ⟨p.val % 2, Nat.mod_lt _ (by norm_num)⟩)
        left_inv := fun ⟨⟨u, _⟩, ⟨v, hv⟩⟩ => by ext <;> dsimp <;> omega
        right_inv := fun ⟨p, _⟩ => by ext; dsimp; omega }
    rw [← Fintype.sum_equiv ePair
      (fun q' => if ((2 * q'.1.val + q'.2.val) % 2 = 0) ↔ (d ⟨0, by omega⟩ = d ⟨1, by omega⟩) then (0 : ℝ) else sc ^ 2)
      (fun p => if (p.val % 2 = 0) ↔ (d ⟨0, by omega⟩ = d ⟨1, by omega⟩) then (0 : ℝ) else sc ^ 2)
      (fun _ => rfl)]
    rw [Fintype.sum_prod_type]
    simp_rw [Fin.sum_univ_two]
    have hpair : ∀ q' : Fin (2 ^ (m₂ - 1)),
        (if ((2 * q'.val + 0) % 2 = 0) ↔ (d ⟨0, by omega⟩ = d ⟨1, by omega⟩) then (0 : ℝ) else sc ^ 2) +
        (if ((2 * q'.val + 1) % 2 = 0) ↔ (d ⟨0, by omega⟩ = d ⟨1, by omega⟩) then (0 : ℝ) else sc ^ 2) = sc ^ 2 := by
      intro q'
      have h0 : (2 * q'.val + 0) % 2 = 0 := by omega
      have h1 : (2 * q'.val + 1) % 2 = 1 := by omega
      simp only [h0, h1, true_iff, one_ne_zero, false_iff]
      split_ifs <;> ring
    simp only [Fin.val_zero, Fin.val_one]
    rw [Finset.sum_congr rfl fun q' _ => hpair q']
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hsc_sq]
    have hpow : (2 : ℝ) * (2 ^ (m₂ - 1) : ℕ) = (b : ℝ) := by
      exact_mod_cast hb_two.symm
    have hn_ne : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
    calc ((2 ^ (m₂ - 1) : ℕ) : ℝ) * (4 / (121 * (n : ℝ)))
        = (2 * ((2 ^ (m₂ - 1) : ℕ) : ℝ)) * (2 / (121 * (n : ℝ))) := by ring
      _ = (b : ℝ) * (2 / (121 * (n : ℝ))) := by rw [hpow]
      _ = 2 * (b : ℝ) / (121 * (n : ℝ)) := by ring
  -- Sum over all 2^m₁ blocks and divide by ‖x‖² = 122 / 121
  unfold rhtRelMSE
  have hsum_err : ∑ j : Fin (2 ^ (m₁ + m₂)), (x j - rhtReconstruct m₁ m₂ q d x j) ^ 2 =
      ∑ r : Fin (2 ^ m₁), blockErrSq hb_pos q (extractBlock m₁ m₂ (rhtForward m d x) r) :=
    rht_errSq_eq_sum_blocks m₁ m₂ q d x
  rw [hsum_err]
  simp_rw [hblock_err]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hnorm_x]
  have hnb : ((2 ^ m₁ : ℕ) : ℝ) * (b : ℝ) = (n : ℝ) := by
    have hnat : 2 ^ m₁ * b = n := by simp [n, b, m, Nat.pow_add]
    exact_mod_cast hnat
  have hn_ne : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
  calc ((2 ^ m₁ : ℕ) : ℝ) * (2 * (b : ℝ) / (121 * (n : ℝ))) / (122 / 121)
      = (2 * (((2 ^ m₁ : ℕ) : ℝ) * (b : ℝ))) / (121 * (n : ℝ)) / (122 / 121) := by ring
    _ = (2 * (n : ℝ)) / (121 * (n : ℝ)) / (122 / 121) := by rw [hnb]
    _ = 1 / 61 := by field_simp [hn_ne]; norm_num

/-! ### Part 5: Claim 3a — Exact Sylvester Kronecker Block Reduction -/

private lemma blockErrSq_pos_homog {b : ℕ} (hb : 0 < b) {q : ℝ → ℝ}
    {c : ℝ} (hc : 0 < c) (v : Fin b → ℝ) :
    blockErrSq hb q (fun i => c * v i) = c ^ 2 * blockErrSq hb q v := by
  have hamax : vecAmax hb (fun i => c * v i) = c * vecAmax hb v := by
    apply le_antisymm
    · refine vecAmax_le hb (fun i => c * v i) fun i => ?_
      rw [abs_mul, abs_of_pos hc]
      exact mul_le_mul_of_nonneg_left (le_vecAmax hb v i) (le_of_lt hc)
    · obtain ⟨i₀, hi₀⟩ := vecAmax_attained hb v
      have hle : |c * v i₀| ≤ vecAmax hb (fun i => c * v i) := le_vecAmax hb (fun i => c * v i) i₀
      rw [abs_mul, abs_of_pos hc, hi₀] at hle
      exact hle
  unfold blockErrSq blockQuant
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hamax]
  by_cases hs : vecAmax hb v / 6 = 0
  · have hcs : c * vecAmax hb v / 6 = 0 := by rw [mul_div_assoc, hs, mul_zero]
    simp only [hs, hcs, ↓reduceIte, sub_zero, mul_pow]
  · have hcs : c * vecAmax hb v / 6 ≠ 0 := by
      rw [mul_div_assoc]
      exact mul_ne_zero (ne_of_gt hc) hs
    simp only [hs, hcs, ↓reduceIte]
    have hdiv : (c * v i) / (c * vecAmax hb v / 6) = v i / (vecAmax hb v / 6) := by
      have hcne : c ≠ 0 := ne_of_gt hc
      field_simp [hcne, hs]
    rw [hdiv, mul_div_assoc, mul_assoc, ← mul_sub, mul_pow]

/-- Sign-flip involution associated to block `r : Fin (2^m₁)`. -/
private def blockSignFlip (m₁ m₂ : ℕ) (r : Fin (2 ^ m₁)) :
    (Fin (2 ^ (m₁ + m₂)) → Bool) ≃ (Fin (2 ^ (m₁ + m₂)) → Bool) where
  toFun := fun d idx => xor (bitDotParity m₁ r.val (idx.val / 2 ^ m₂)) (d idx)
  invFun := fun d idx => xor (bitDotParity m₁ r.val (idx.val / 2 ^ m₂)) (d idx)
  left_inv := fun d => by
    funext idx; dsimp only
    cases bitDotParity m₁ r.val (idx.val / 2 ^ m₂) <;> cases d idx <;> rfl
  right_inv := fun d => by
    funext idx; dsimp only
    cases bitDotParity m₁ r.val (idx.val / 2 ^ m₂) <;> cases d idx <;> rfl

private lemma sylvester_mul_signVal (m₁ r c : ℕ) (b : Bool) :
    sylvesterEntry m₁ r c * signVal b = signVal (xor (bitDotParity m₁ r c) b) := by
  unfold sylvesterEntry signVal
  cases bitDotParity m₁ r c <;> cases b <;> norm_num

/-- Block `r` of `T x` equals `(1 / √n) H_{2^m₂} z(blockSignFlip r d)`. -/
private lemma extractBlock_rhtForward (m₁ m₂ : ℕ) (d : Fin (2 ^ (m₁ + m₂)) → Bool)
    (x : Fin (2 ^ (m₁ + m₂)) → ℝ) (r : Fin (2 ^ m₁)) :
    extractBlock m₁ m₂ (rhtForward (m₁ + m₂) d x) r =
      fun p => (1 / Real.sqrt (2 ^ (m₁ + m₂) : ℝ)) *
        hadamardMul m₂ (residueVec m₁ m₂ (blockSignFlip m₁ m₂ r d) x) p := by
  funext p
  unfold extractBlock rhtForward hadamardMul residueVec
  congr 1
  rw [← Fintype.sum_equiv (blockEquiv m₁ m₂)
    (fun cq => sylvesterEntry (m₁ + m₂) (r.val * 2 ^ m₂ + p.val) (blockEquiv m₁ m₂ cq).val *
      (signVal (d (blockEquiv m₁ m₂ cq)) * x (blockEquiv m₁ m₂ cq)))
    (fun j => sylvesterEntry (m₁ + m₂) (r.val * 2 ^ m₂ + p.val) j.val * (signVal (d j) * x j))
    (fun _ => rfl)]
  rw [Fintype.sum_prod_type, Finset.sum_comm]
  refine Finset.sum_congr rfl fun qIdx _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  have hb : 0 < 2 ^ m₂ := Nat.two_pow_pos m₂
  have hdiv : (c.val * 2 ^ m₂ + qIdx.val) / 2 ^ m₂ = c.val := by
    rw [mul_comm c.val (2 ^ m₂), Nat.mul_add_div hb, Nat.div_eq_of_lt qIdx.isLt, add_zero]
  change sylvesterEntry (m₁ + m₂) (r.val * 2 ^ m₂ + p.val) (c.val * 2 ^ m₂ + qIdx.val) *
      (signVal (d ⟨c.val * 2 ^ m₂ + qIdx.val, block_idx_lt c.isLt qIdx.isLt⟩) *
       x ⟨c.val * 2 ^ m₂ + qIdx.val, block_idx_lt c.isLt qIdx.isLt⟩) = _
  rw [sylvester_kronecker m₁ m₂ r.val c.val p.val qIdx.val p.isLt qIdx.isLt]
  simp only [blockSignFlip, Equiv.coe_fn_mk, hdiv]
  rw [← sylvester_mul_signVal m₁ r.val c.val]
  ring

/-- Proof of THM-H2 Claim 3a (Sylvester Kronecker factorization + exact uniform-sign block reduction). -/
theorem H2_Claim3a : H2_Claim3a_Spec := by
  refine ⟨sylvester_kronecker, ?_⟩
  intro m₁ m₂ q _hq x _hx
  congr 1
  have hn_pos : (0 : ℝ) < (2 ^ (m₁ + m₂) : ℝ) := by positivity
  have hc_pos : 0 < 1 / Real.sqrt (2 ^ (m₁ + m₂) : ℝ) := by positivity
  have hc_sq : (1 / Real.sqrt (2 ^ (m₁ + m₂) : ℝ)) ^ 2 = 1 / (2 ^ (m₁ + m₂) : ℝ) := by
    rw [one_div_pow, Real.sq_sqrt (le_of_lt hn_pos)]
  have h1 : ∀ d : Fin (2 ^ (m₁ + m₂)) → Bool,
      rhtRelMSE m₁ m₂ q d x =
        ∑ r : Fin (2 ^ m₁),
          ((1 / (2 ^ (m₁ + m₂) : ℝ)) *
            blockErrSq (Nat.two_pow_pos m₂) q
              (hadamardMul m₂ (residueVec m₁ m₂ (blockSignFlip m₁ m₂ r d) x))) / vecNormSq x := by
    intro d
    unfold rhtRelMSE
    rw [rht_errSq_eq_sum_blocks m₁ m₂ q d x, Finset.sum_div]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [extractBlock_rhtForward, blockErrSq_pos_homog (Nat.two_pow_pos m₂) hc_pos, hc_sq]
  simp_rw [h1]
  rw [Finset.sum_comm]
  have hblock_indep : ∀ r : Fin (2 ^ m₁),
      ∑ d : Fin (2 ^ (m₁ + m₂)) → Bool,
        ((1 / (2 ^ (m₁ + m₂) : ℝ)) *
          blockErrSq (Nat.two_pow_pos m₂) q
            (hadamardMul m₂ (residueVec m₁ m₂ (blockSignFlip m₁ m₂ r d) x))) / vecNormSq x =
      ∑ d : Fin (2 ^ (m₁ + m₂)) → Bool,
        ((1 / (2 ^ (m₁ + m₂) : ℝ)) *
          blockErrSq (Nat.two_pow_pos m₂) q (hadamardMul m₂ (residueVec m₁ m₂ d x))) / vecNormSq x := by
    intro r
    exact Fintype.sum_equiv (blockSignFlip m₁ m₂ r) _ _ (fun _ => rfl)
  simp_rw [hblock_indep]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun d _ => ?_
  have hpow : (2 ^ (m₁ + m₂) : ℝ) = (2 ^ m₁ : ℝ) * (2 ^ m₂ : ℝ) := by
    rw [pow_add]
  have hm1_ne : (2 ^ m₁ : ℝ) ≠ 0 := by positivity
  have hm2_ne : (2 ^ m₂ : ℝ) ≠ 0 := by positivity
  push_cast
  rw [hpow]
  field_simp [hm1_ne, hm2_ne]

end HaloUnified.Wave1.Proofs.H2
