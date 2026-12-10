import Mathlib.Tactic
import HaloUnified.Wave2.Statements.P4_MinimaxPolar

namespace HaloUnified.Wave2.Proofs.P4

open HaloUnified.Wave2.Statements.P4

theorem P4_KKTGlobalOptimality : P4_KKTGlobalOptimality_Spec := by
  intro q mL mU ρ υ w c δ t xL xU lam mu s hυ hw hfeas hL hU hδ hlam hmu hsum hs hstat c' δ' t' hfeas'
  -- duality identity for an arbitrary coefficient vector
  have key : ∀ d : Fin (q + 1) → ℝ,
      (∑ i, lam i * evalOdd d (xL i)) - (∑ i, mu i * evalOdd d (xU i))
        = (1 + ∑ i, mu i) * (υ * ∑ j, w j * (s j * d j)) := by
    intro d
    have h0 : ∑ j, d j * ((∑ i, lam i * (-oddBasis (xL i) j + υ * w j * s j)) +
          (∑ i, mu i * (oddBasis (xU i) j + υ * w j * s j))) = 0 :=
      Finset.sum_eq_zero (fun j _ => by rw [hstat j, mul_zero])
    have e1 : ∑ i, lam i * evalOdd d (xL i) = ∑ j, d j * ∑ i, lam i * oddBasis (xL i) j := by
      simp only [evalOdd, oddBasis, Finset.mul_sum]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun i _ => by ring))
    have e2 : ∑ i, mu i * evalOdd d (xU i) = ∑ j, d j * ∑ i, mu i * oddBasis (xU i) j := by
      simp only [evalOdd, oddBasis, Finset.mul_sum]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun i _ => by ring))
    have e3 : ∀ j, d j * ((∑ i, lam i * (-oddBasis (xL i) j + υ * w j * s j)) +
          (∑ i, mu i * (oddBasis (xU i) j + υ * w j * s j)))
        = -(d j * ∑ i, lam i * oddBasis (xL i) j) + d j * ∑ i, mu i * oddBasis (xU i) j
          + (1 + ∑ i, mu i) * (υ * (w j * (s j * d j))) := by
      intro j
      have a1 : ∑ i, lam i * (-oddBasis (xL i) j + υ * w j * s j)
          = -(∑ i, lam i * oddBasis (xL i) j) + υ * w j * s j := by
        simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hsum, mul_neg,
          Finset.sum_neg_distrib, one_mul]
      have a2 : ∑ i, mu i * (oddBasis (xU i) j + υ * w j * s j)
          = (∑ i, mu i * oddBasis (xU i) j) + (∑ i, mu i) * (υ * w j * s j) := by
        simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]
      rw [a1, a2]; ring
    simp only [e3, Finset.sum_add_distrib, Finset.sum_neg_distrib, ← Finset.mul_sum] at h0
    rw [e1, e2]; linarith
  have hM : 0 ≤ ∑ i, mu i := Finset.sum_nonneg (fun i _ => hmu i)
  -- bounds valid for any feasible triple
  have bound : ∀ (d : Fin (q + 1) → ℝ) (ε τ : ℝ), IsFeasibleLSIP ρ υ w d ε τ →
      τ ≤ (∑ i, lam i * evalOdd d (xL i)) - ε ∧
      (∑ i, mu i * evalOdd d (xU i)) + (∑ i, mu i) * ε ≤ ∑ i, mu i := by
    intro d ε τ hf
    constructor
    · have : ∑ i, lam i * τ ≤ ∑ i, lam i * (evalOdd d (xL i) - ε) :=
        Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left
          (hf.1 (xL i) (hL i).1 (hL i).2.1) (hlam i))
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hsum, one_mul] at this
      exact this
    · have : ∑ i, mu i * (evalOdd d (xU i) + ε) ≤ ∑ i, mu i * 1 :=
        Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left
          (hf.2.1 (xU i) (hU i).1 (hU i).2.1) (hmu i))
      simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, mul_one] at this
      exact this
  -- t' ≤ ∑ mu
  have h1 : t' ≤ ∑ i, mu i := by
    obtain ⟨b1, b2⟩ := bound c' δ' t' hfeas'
    have k := key c'
    have hd : υ * ∑ j, w j * (s j * c' j) ≤ δ' := by
      refine le_trans ?_ hfeas'.2.2
      unfold deltaH
      refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum (fun j _ => ?_)) hυ
      refine mul_le_mul_of_nonneg_left ?_ (hw j)
      calc s j * c' j ≤ |s j * c' j| := le_abs_self _
        _ = |s j| * |c' j| := abs_mul _ _
        _ ≤ 1 * |c' j| := mul_le_mul_of_nonneg_right (hs j).1 (abs_nonneg _)
        _ = |c' j| := one_mul _
    have := mul_le_mul_of_nonneg_left hd (by linarith : (0:ℝ) ≤ 1 + ∑ i, mu i)
    nlinarith
  -- t = ∑ mu
  have h2 : t = ∑ i, mu i := by
    have k := key c
    have hd : υ * ∑ j, w j * (s j * c j) = δ := by
      rw [hδ]; unfold deltaH
      simp only [(hs _).2]
    rw [hd] at k
    have eL : ∑ i, lam i * evalOdd c (xL i) = t + δ := by
      have : ∀ i, lam i * evalOdd c (xL i) = lam i * (t + δ) := by
        intro i; rw [← (hL i).2.2]; ring
      simp only [this, ← Finset.sum_mul, hsum, one_mul]
    have eU : ∑ i, mu i * evalOdd c (xU i) = (∑ i, mu i) * (1 - δ) := by
      have : ∀ i, mu i * evalOdd c (xU i) = mu i * (1 - δ) := by
        intro i; rw [← (hU i).2.2]; ring
      simp only [this, ← Finset.sum_mul]
    rw [eL, eU] at k
    linarith
  linarith

/-- Stall sufficiency in termwise form. -/
theorem stall_aux {q : Nat} (ρ υ : ℝ) (w : Fin (q + 1) → ℝ)
    (hρ0 : 0 < ρ) (hρ1 : ρ ≤ 1)
    (hg : ∀ j : Fin (q + 1), ρ * (1 - ρ ^ (2 * j.val)) ≤ υ * w j * (1 + ρ))
    (c : Fin (q + 1) → ℝ) (δ t : ℝ) (hf : IsFeasibleLSIP ρ υ w c δ t) : t ≤ ρ := by
  obtain ⟨hlo, hup, hd⟩ := hf
  have h1 := hlo ρ le_rfl hρ1
  have h2 := hup 1 zero_le_one le_rfl
  unfold deltaH at hd
  have hterm : ∀ j : Fin (q + 1),
      c j * ρ ^ (2 * j.val + 1) - ρ * (c j * 1 ^ (2 * j.val + 1))
        ≤ (1 + ρ) * (υ * (w j * |c j|)) := by
    intro j
    have hpow : ρ ^ (2 * j.val) ≤ 1 := pow_le_one₀ hρ0.le hρ1
    have hnn : 0 ≤ ρ * (1 - ρ ^ (2 * j.val)) := mul_nonneg hρ0.le (by linarith)
    have a1 : c j * ρ ^ (2 * j.val + 1) - ρ * (c j * 1 ^ (2 * j.val + 1))
        = (-c j) * (ρ * (1 - ρ ^ (2 * j.val))) := by rw [pow_succ]; ring
    have a2 : (-c j) * (ρ * (1 - ρ ^ (2 * j.val))) ≤ |c j| * (ρ * (1 - ρ ^ (2 * j.val))) :=
      mul_le_mul_of_nonneg_right (neg_le_abs _) hnn
    have a3 : |c j| * (ρ * (1 - ρ ^ (2 * j.val))) ≤ |c j| * (υ * w j * (1 + ρ)) :=
      mul_le_mul_of_nonneg_left (hg j) (abs_nonneg _)
    rw [a1]; linarith
  have hsum : evalOdd c ρ - ρ * evalOdd c 1 ≤ (1 + ρ) * (υ * ∑ j, w j * |c j|) := by
    unfold evalOdd
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_le_sum (fun j _ => by
      have := hterm j
      linarith)
  have h3 : (1 + ρ) * (υ * ∑ j, w j * |c j|) ≤ (1 + ρ) * δ :=
    mul_le_mul_of_nonneg_left hd (by linarith)
  nlinarith

theorem pow_sub_le (n : ℕ) (x y : ℝ) (hy : 0 ≤ y) (hxy : y ≤ x) (hx : x ≤ 1) :
    x ^ n - y ^ n ≤ n * (x - y) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hyn : y ^ n ≤ 1 := pow_le_one₀ hy (hxy.trans hx)
    have hyn0 : 0 ≤ y ^ n := pow_nonneg hy n
    have hxn : 0 ≤ x ^ n - y ^ n := sub_nonneg.mpr (pow_le_pow_left₀ hy hxy n)
    push_cast
    rw [pow_succ, pow_succ]
    nlinarith [mul_nonneg hxn (sub_nonneg.mpr hx), mul_nonneg (sub_nonneg.mpr hyn) (sub_nonneg.mpr hxy),
      mul_nonneg hxn (hy.trans hxy)]

theorem one_sub_pow_le (j : ℕ) (ρ : ℝ) (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1) :
    1 - ρ ^ (2 * j) ≤ j * (1 - ρ ^ 2) := by
  induction j with
  | zero => simp
  | succ n ih =>
    have hp1 : ρ ^ (2 * n) ≤ 1 := pow_le_one₀ h0 h1
    have hp0 : 0 ≤ ρ ^ (2 * n) := pow_nonneg h0 _
    have hsq : ρ ^ 2 ≤ 1 := pow_le_one₀ h0 h1
    have e : ρ ^ (2 * (n + 1)) = ρ ^ (2 * n) * ρ ^ 2 := by ring
    push_cast
    rw [e]
    nlinarith [mul_nonneg (sub_nonneg.mpr hp1) (sub_nonneg.mpr hsq)]

theorem gFunc_le_iff (j : ℕ) (ρ a : ℝ) (hρ : 0 < ρ) :
    gFunc j ρ ≤ a ↔ ρ * (1 - ρ ^ (2 * j)) ≤ a * (1 + ρ) := by
  unfold gFunc
  rw [div_le_iff₀ (by linarith)]

theorem P4_StandardStallAndHorizon : P4_StandardStallAndHorizon_Spec := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro q ρ υ w hρ0 hρ1 hυ hw0 hw hg c δ t hf
    refine stall_aux ρ υ w hρ0 hρ1 (fun j => ?_) c δ t hf
    by_cases hj : 1 ≤ j.val
    · exact (gFunc_le_iff _ _ _ hρ0).1 (hg j hj)
    · have hj0 : j.val = 0 := by omega
      have : 0 ≤ υ * w j * (1 + ρ) := mul_nonneg (mul_nonneg hυ (hw j)) (by linarith)
      simpa [hj0] using this
  · intro q ρ υ w hρ0 hρ1 hυ hw0 hw ⟨j, hj1, hgj⟩
    have hgj' : υ * w j * (1 + ρ) < ρ * (1 - ρ ^ (2 * j.val)) := by
      have := (not_congr (gFunc_le_iff j.val ρ (υ * w j) hρ0)).1 (not_le.mpr hgj)
      exact not_le.mp this
    have hj0 : j ≠ 0 := by
      intro h; rw [h] at hj1; simp at hj1
    set n : ℕ := 2 * j.val + 1 with hn
    set s : ℝ := 1 / (n : ℝ) with hs
    have hnpos : (0 : ℝ) < n := by positivity
    have hn3 : (3 : ℝ) ≤ n := by
      have : 3 ≤ n := by omega
      exact_mod_cast this
    have hs0 : 0 < s := by positivity
    have hsn : s * n = 1 := by rw [hs]; field_simp
    have hs1 : s ≤ 1 / 3 := by
      rw [hs]; exact one_div_le_one_div_of_le (by norm_num) hn3
    have hA : 0 ≤ υ * w j := mul_nonneg hυ (hw j)
    set N : ℝ := 1 - s + υ * w j * s with hN
    have hNpos : 0 < N := by nlinarith [mul_nonneg hA hs0.le]
    -- monotonicity of x - s x^n on [0,1]
    have mono : ∀ x y : ℝ, 0 ≤ y → y ≤ x → x ≤ 1 → y - s * y ^ n ≤ x - s * x ^ n := by
      intro x y hy hxy hx
      have h := pow_sub_le n x y hy hxy hx
      have := mul_le_mul_of_nonneg_left h hs0.le
      nlinarith
    let c : Fin (q + 1) → ℝ := fun i =>
      (if i = 0 then 1 else 0) * (1 / N) - (if i = j then s else 0) * (1 / N)
    have hev : ∀ x : ℝ, evalOdd c x = (x - s * x ^ n) / N := by
      intro x
      unfold evalOdd
      simp only [c, sub_mul, ite_mul, Finset.sum_sub_distrib, zero_mul, one_mul,
        Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      simp only [hn]
      simp
      ring
    have hdel : deltaH υ w c = υ * w j * s / N := by
      unfold deltaH
      have : ∀ i, w i * |c i| = if i = j then w j * (s / N) else 0 := by
        intro i
        by_cases hij : i = j
        · subst hij
          simp only [c, hj0, ↓reduceIte, zero_mul, zero_sub]
          rw [abs_neg, abs_of_nonneg (by positivity)]
          ring
        · by_cases hi0 : i = 0
          · subst hi0; simp [hw0, hij]
          · simp [c, hij, hi0]
      simp only [this, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      ring
    refine ⟨c, υ * w j * s / N, (ρ - s * ρ ^ n - υ * w j * s) / N, ⟨?_, ?_, hdel.le⟩, ?_⟩
    · intro x hx hx1
      rw [hev, ge_iff_le, ← sub_div]
      exact div_le_div_of_nonneg_right (by linarith [mono x ρ hρ0.le hx hx1]) hNpos.le
    · intro x hx hx1
      rw [hev, ← add_div, div_le_one hNpos]
      have := mono 1 x hx hx1 le_rfl
      rw [one_pow] at this
      rw [hN]; linarith
    · rw [lt_div_iff₀ hNpos, hN]
      have e : ρ ^ n = ρ * ρ ^ (2 * j.val) := by rw [hn, pow_succ]; ring
      rw [e]
      nlinarith [mul_lt_mul_of_pos_left hgj' hs0]
  · intro ρ υ w1 hρ0 hρ1 hυ hw1 h4 disc rhoM rhoP
    have hd0 : 0 < disc := Real.sqrt_pos.mpr (by linarith)
    have hd2 : disc ^ 2 = 1 - 4 * υ * w1 := Real.sq_sqrt (by linarith)
    have hg : gFunc 1 ρ = ρ * (1 - ρ) := by
      unfold gFunc
      rw [div_eq_iff (by linarith)]; ring
    refine ⟨?_, ?_⟩
    · rw [hg]
      simp only [rhoM, rhoP]
      constructor
      · intro h
        have hlt : (2 * ρ - 1) ^ 2 < disc ^ 2 := by nlinarith
        have := abs_lt_of_sq_lt_sq hlt hd0.le
        rw [abs_lt] at this
        constructor <;> linarith [this.1, this.2]
      · rintro ⟨ha, hb⟩
        nlinarith
    · simp only [rhoM]
      rw [one_div_div]
  · intro q hq ρ υ w hρ0 hρ1 hυ hw0 hwj h4 c δ t hf
    refine stall_aux ρ υ w hρ0 hρ1 (fun j => ?_) c δ t hf
    by_cases hj : 1 ≤ j.val
    · have h1 := one_sub_pow_le j.val ρ hρ0.le hρ1
      have h2 := hwj j hj
      have hjpos : (0 : ℝ) ≤ (j.val : ℝ) := Nat.cast_nonneg _
      -- ρ (1 - ρ) ≤ 1/4 ≤ υ w₁
      have h3 : ρ * (1 - ρ) ≤ υ * w ⟨1, by omega⟩ := by nlinarith [sq_nonneg (2 * ρ - 1)]
      have h4' : ρ * (1 - ρ ^ (2 * j.val)) ≤ ρ * ((j.val : ℝ) * (1 - ρ ^ 2)) :=
        mul_le_mul_of_nonneg_left h1 hρ0.le
      have h5 : (j.val : ℝ) * (ρ * (1 - ρ)) ≤ (j.val : ℝ) * (υ * w ⟨1, by omega⟩) :=
        mul_le_mul_of_nonneg_left h3 hjpos
      have h6 : υ * ((j.val : ℝ) * w ⟨1, by omega⟩) ≤ υ * w j :=
        mul_le_mul_of_nonneg_left h2 hυ.le
      have h7 : ((j.val : ℝ) * (ρ * (1 - ρ))) * (1 + ρ) ≤ (υ * w j) * (1 + ρ) :=
        mul_le_mul_of_nonneg_right (by linarith) (by linarith)
      nlinarith
    · have hj0 : j = 0 := Fin.ext (by simpa using (by omega : j.val = 0))
      subst hj0
      simp [hw0]

theorem P4_CentredQuadraticFloor : P4_CentredQuadraticFloor_Spec := by
  refine ⟨?_, ?_, ?_⟩
  · intro e υ x he hυ hz hυ2 hx1 hx2
    have hp1 : (3 / 2 : ℝ) * x - (1 / 2 : ℝ) * x ^ 3 ≤ 1 := by
      nlinarith [mul_nonneg (sq_nonneg (x - 1)) (by linarith : (0:ℝ) ≤ x + 2)]
    refine ⟨?_, hp1⟩
    show _ ≤ (3 / 2 : ℝ) * x - (1 / 2 : ℝ) * x ^ 3
    have hζ : 0 ≤ e + υ := by linarith
    have h3 : (e + υ) ^ 3 = (e + υ) ^ 2 * (e + υ) := by ring
    have hζ3 : 0 ≤ (e + υ) ^ 3 := by positivity
    rcases le_total x 1 with hx | hx
    · -- u = 1 - x ∈ [0, ζ]
      have hu0 : 0 ≤ 1 - x := by linarith
      have hu1 : 1 - x ≤ e + υ := by linarith
      have hsq : (1 - x) ^ 2 ≤ (e + υ) ^ 2 := by nlinarith
      have hu3 : 0 ≤ (1 - x) ^ 3 := by positivity
      nlinarith
    · have hv0 : 0 ≤ x - 1 := by linarith
      have hv1 : x - 1 ≤ e + υ := by linarith
      have hsq : (x - 1) ^ 2 ≤ (e + υ) ^ 2 := by nlinarith
      have hcu : (x - 1) ^ 3 ≤ (e + υ) ^ 3 := by
        have : (x - 1) ^ 2 * (x - 1) ≤ (e + υ) ^ 2 * (e + υ) :=
          mul_le_mul hsq hv1 hv0 (by positivity)
        nlinarith
      nlinarith
  · intro e υ he hυ hz hυ2 ζ l' u' r δR a rR
    have hζ0 : 0 ≤ ζ := by simp only [ζ]; linarith
    have hζ1 : ζ ≤ 1 := hz
    have hυζ : υ ≤ ζ := by simp only [ζ]; linarith
    have hr0 : 0 ≤ r := by
      simp only [r, u', l']; nlinarith
    have hr2 : r ≤ 2 * ζ := by
      simp only [r, u', l']; nlinarith
    have hu0 : 0 ≤ υ * u' := by simp only [u']; nlinarith
    have hδ0 : 0 ≤ δR := by simp only [δR]; positivity
    have hδ1 : δR ≤ υ * (1 + υ) * ζ := by
      simp only [δR]
      have := mul_le_mul_of_nonneg_left hr2 hu0
      simp only [u'] at this ⊢
      nlinarith
    have ha1 : a ≤ 1 := by
      simp only [a]
      have : 0 ≤ ζ ^ 3 := by positivity
      nlinarith [sq_nonneg ζ]
    refine ⟨hδ0, ?_⟩
    show _ ≤ rR
    simp only [rR]
    rw [le_div_iff₀ (by linarith)]
    have hK : 0 ≤ 2 * υ * (1 + υ) * ζ := by positivity
    have hKδ : 0 ≤ 2 * υ * (1 + υ) * ζ * δR := mul_nonneg hK hδ0
    have haδ : a * δR ≤ δR := by nlinarith
    simp only [a] at haδ ha1 ⊢
    nlinarith
  · intro υ hυ hυ2 e0 ζ l' u' r δR a rR
    have hζ0 : 0 ≤ ζ := by simp only [ζ, e0]; positivity
    have hζυ : ζ ≤ 17 / 16 * υ := by simp only [ζ, e0]; nlinarith
    have hζ1 : ζ ≤ 1 := by linarith
    have hυζ : υ ≤ ζ := by simp only [ζ, e0]; nlinarith
    have hr0 : 0 ≤ r := by
      simp only [r, u', l']; nlinarith
    have hr2 : r ≤ 2 * ζ := by
      simp only [r, u', l']; nlinarith
    have hu0 : 0 ≤ υ * u' := by simp only [u']; nlinarith
    have hδ0 : 0 ≤ δR := by simp only [δR]; positivity
    have hδ1 : δR ≤ υ * (1 + υ) * ζ := by
      simp only [δR]
      have := mul_le_mul_of_nonneg_left hr2 hu0
      simp only [u'] at this ⊢
      nlinarith
    have hδ2 : δR ≤ 9 / 8 * υ ^ 2 := by
      have h1 : υ * (1 + υ) * ζ ≤ υ * (1 + υ) * (17 / 16 * υ) :=
        mul_le_mul_of_nonneg_left hζυ (by positivity)
      nlinarith
    have hζ2 : ζ ^ 2 ≤ (17 / 16) ^ 2 * υ ^ 2 := by nlinarith
    have hζ3 : ζ ^ 3 ≤ ζ ^ 2 := by nlinarith [sq_nonneg ζ]
    have ha : 1 - a ≤ 7 / 4 * υ ^ 2 := by
      simp only [a]
      have : ζ ^ 3 ≤ 1 / 60 * ζ ^ 2 * 1 + ζ^2 * (17/16 * υ) - 1/60 * ζ^2 := by
        nlinarith [sq_nonneg ζ, mul_le_mul_of_nonneg_left hζυ (sq_nonneg ζ)]
      nlinarith [mul_le_mul_of_nonneg_left hζυ (sq_nonneg ζ), sq_nonneg ζ]
    have he0 : 0 ≤ e0 := by simp only [e0]; positivity
    have : 1 - e0 ≤ rR := by
      simp only [rR]
      rw [le_div_iff₀ (by linarith)]
      have : 0 ≤ e0 * δR := mul_nonneg he0 hδ0
      simp only [e0] at this ⊢
      nlinarith
    linarith

end HaloUnified.Wave2.Proofs.P4
