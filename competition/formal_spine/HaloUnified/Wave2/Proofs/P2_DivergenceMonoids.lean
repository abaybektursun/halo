import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Algebra.Polynomial.Roots
import HaloUnified.Wave2.Statements.P2_DivergenceMonoids

namespace HaloUnified.Wave2.Proofs.P2

open HaloUnified.Wave2.Statements.P2

/-! ### Basic facts on `Z` and `prob` -/

section Basics

variable {M : Nat}

lemma Z_pos [NeZero M] (x : Fin M → ℝ) : 0 < Z x := by
  unfold Z
  exact Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty

lemma prob_pos [NeZero M] (x : Fin M → ℝ) (i : Fin M) : 0 < prob x i :=
  div_pos (Real.exp_pos _) (Z_pos x)

lemma sum_prob [NeZero M] (x : Fin M → ℝ) : ∑ i, prob x i = 1 := by
  unfold prob
  rw [← Finset.sum_div]
  exact div_self (Z_pos x).ne'

lemma log_prob [NeZero M] (x : Fin M → ℝ) (i : Fin M) :
    Real.log (prob x i) = x i - Real.log (Z x) := by
  unfold prob
  rw [Real.log_div (Real.exp_pos _).ne' (Z_pos x).ne', Real.log_exp]

lemma sum_prob_mul [NeZero M] (x : Fin M → ℝ) (f : Fin M → ℝ) :
    ∑ i, prob x i * f i = (∑ i, f i * Real.exp (x i)) / Z x := by
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold prob
  ring

lemma kl_prob [NeZero M] (x y : Fin M → ℝ) :
    kl (prob x) (prob y) =
      (∑ i, prob x i * (x i - y i)) - Real.log (Z x) + Real.log (Z y) := by
  unfold kl
  have h : ∀ i, prob x i * Real.log (prob x i / prob y i) =
      prob x i * (x i - y i) - prob x i * (Real.log (Z x) - Real.log (Z y)) := by
    intro i
    rw [Real.log_div (prob_pos x i).ne' (prob_pos y i).ne', log_prob, log_prob]
    ring
  simp_rw [h]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, sum_prob]
  ring

lemma exp_shift [NeZero M] (x y : Fin M → ℝ) (i : Fin M) :
    Real.exp (y i - x i + Real.log (Z x / Z y)) = prob y i / prob x i := by
  have hx := Z_pos x
  have hy := Z_pos y
  rw [Real.exp_add, Real.exp_sub, Real.exp_log (div_pos hx hy)]
  unfold prob
  have := Real.exp_pos (x i)
  field_simp

lemma phi_nonneg (t : ℝ) : 0 ≤ phi t := by
  unfold phi
  linarith [Real.add_one_le_exp t]

lemma mul_phi_log {p m : ℝ} (hp : 0 < p) (hm : 0 < m) :
    p * phi (Real.log (m / p)) = m - p + p * Real.log (p / m) := by
  unfold phi
  rw [Real.exp_log (div_pos hm hp), Real.log_div hm.ne' hp.ne', Real.log_div hp.ne' hm.ne']
  field_simp
  ring

lemma mix_pos [NeZero M] (x y : Fin M → ℝ) {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1)
    (i : Fin M) : 0 < lam * prob x i + (1 - lam) * prob y i := by
  have := prob_pos x i
  have := prob_pos y i
  have : 0 < 1 - lam := by linarith
  positivity

lemma sum_mix [NeZero M] (x y : Fin M → ℝ) (lam : ℝ) :
    ∑ i, (lam * prob x i + (1 - lam) * prob y i) = 1 := by
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, sum_prob, sum_prob]
  ring

lemma logMix_shift [NeZero M] (x y : Fin M → ℝ) {lam : ℝ} (i : Fin M) :
    logMix lam (y i - x i + Real.log (Z x / Z y)) =
      Real.log ((lam * prob x i + (1 - lam) * prob y i) / prob x i) := by
  unfold logMix
  rw [exp_shift]
  have := prob_pos x i
  congr 1
  field_simp

lemma logMix_shift_sub [NeZero M] (x y : Fin M → ℝ) {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1)
    (i : Fin M) :
    logMix lam (y i - x i + Real.log (Z x / Z y)) - (y i - x i + Real.log (Z x / Z y)) =
      Real.log ((lam * prob x i + (1 - lam) * prob y i) / prob y i) := by
  have hp := prob_pos x i
  have hq := prob_pos y i
  have hm := mix_pos x y h0 h1 i
  have hv : y i - x i + Real.log (Z x / Z y) = Real.log (prob y i / prob x i) := by
    rw [← exp_shift, Real.log_exp]
  rw [logMix_shift, hv, Real.log_div hm.ne' hp.ne', Real.log_div hq.ne' hp.ne',
    Real.log_div hm.ne' hq.ne']
  ring

end Basics

/-! ### P2.1 -/

theorem P2_ForwardMonoidIdentities : P2_ForwardMonoidIdentities_Spec := by
  intro M _ x y α κ p q S1 S2 S3 S4 Sα Sx Sy
  have hx : 0 < Z x := Z_pos x
  have hy : 0 < Z y := Z_pos y
  have hS1 : S1 = Z x := rfl
  have hS2 : S2 = Z y := rfl
  have hklpq : kl p q = S3 / S1 - Real.log S1 + Real.log S2 := by
    show kl (prob x) (prob y) = _
    rw [kl_prob, sum_prob_mul, hS1, hS2]
  have hklqp : kl q p = -(S4 / S2) - Real.log S2 + Real.log S1 := by
    show kl (prob y) (prob x) = _
    rw [kl_prob, sum_prob_mul, hS1, hS2]
    have : ∑ i, (y i - x i) * Real.exp (y i) = -S4 := by
      show _ = -∑ i, (x i - y i) * Real.exp (y i)
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]
    ring
  have hS3 : S3 = Sx - Sy := by
    show ∑ i, (x i - y i) * Real.exp (x i) =
      ∑ i, x i * Real.exp (x i) - ∑ i, y i * Real.exp (x i)
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  refine ⟨hklpq, ?_, ?_, ?_⟩
  · rw [hklpq, hklqp]
    ring
  · show ∑ i, (prob x i) ^ α * (prob y i) ^ (1 - α) = Sα * S1 ^ (-α) * S2 ^ (α - 1)
    rw [hS1, hS2]
    show _ = (∑ i, Real.exp (α * x i + (1 - α) * y i)) * _ * _
    rw [Finset.sum_mul, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold prob
    rw [Real.div_rpow (Real.exp_pos _).le hx.le, Real.div_rpow (Real.exp_pos _).le hy.le,
      ← Real.exp_mul, ← Real.exp_mul, Real.rpow_neg hx.le,
      show α - 1 = -(1 - α) by ring, Real.rpow_neg hy.le, Real.exp_add,
      mul_comm α (x i), mul_comm (1 - α) (y i)]
    ring
  · have hent : entropy p = Real.log S1 - Sx / S1 := by
      show entropy (prob x) = _
      unfold entropy
      simp_rw [log_prob]
      have : ∀ i, prob x i * (x i - Real.log (Z x)) =
          prob x i * x i - prob x i * Real.log (Z x) := fun i => by ring
      simp_rw [this]
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, sum_prob, sum_prob_mul, hS1]
      ring
    rw [hent, hklpq, hS3]

/-! ### P2.2 -/

lemma kl_p_mix {M : Nat} [NeZero M] (x y : Fin M → ℝ) {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) :
    kl (prob x) (fun i => lam * prob x i + (1 - lam) * prob y i) =
      ∑ i, prob x i * phi (logMix lam (y i - x i + Real.log (Z x / Z y))) := by
  unfold kl
  have h : ∀ i, prob x i * phi (logMix lam (y i - x i + Real.log (Z x / Z y))) =
      (lam * prob x i + (1 - lam) * prob y i) - prob x i +
        prob x i * Real.log (prob x i / (lam * prob x i + (1 - lam) * prob y i)) := by
    intro i
    rw [logMix_shift, mul_phi_log (prob_pos x i) (mix_pos x y h0 h1 i)]
  simp_rw [h]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, sum_mix, sum_prob]
  ring

lemma kl_q_mix {M : Nat} [NeZero M] (x y : Fin M → ℝ) {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) :
    kl (prob y) (fun i => lam * prob x i + (1 - lam) * prob y i) =
      ∑ i, prob y i * phi (logMix lam (y i - x i + Real.log (Z x / Z y)) -
        (y i - x i + Real.log (Z x / Z y))) := by
  unfold kl
  have h : ∀ i, prob y i * phi (logMix lam (y i - x i + Real.log (Z x / Z y)) -
        (y i - x i + Real.log (Z x / Z y))) =
      (lam * prob x i + (1 - lam) * prob y i) - prob y i +
        prob y i * Real.log (prob y i / (lam * prob x i + (1 - lam) * prob y i)) := by
    intro i
    rw [logMix_shift_sub x y h0 h1, mul_phi_log (prob_pos y i) (mix_pos x y h0 h1 i)]
  simp_rw [h]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, sum_mix, sum_prob]
  ring

theorem P2_JSDNonNegativeTwoPass : P2_JSDNonNegativeTwoPass_Spec := by
  intro M _ x y lam h0 h1 p q m s v
  refine ⟨phi_nonneg, kl_p_mix x y h0 h1, kl_q_mix x y h0 h1, ?_, ?_⟩
  · intro i
    exact mul_nonneg (prob_pos x i).le (phi_nonneg _)
  · intro i
    exact mul_nonneg (prob_pos y i).le (phi_nonneg _)

/-! ### Calculus of `logMix` -/

/-- The logistic weight `σ(v) = (1-λ)e^v / (λ + (1-λ)e^v)`, derivative of `logMix`. -/
noncomputable def sig (lam v : ℝ) : ℝ :=
  (1 - lam) * Real.exp v / (lam + (1 - lam) * Real.exp v)

lemma den_pos {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (v : ℝ) :
    0 < lam + (1 - lam) * Real.exp v := by
  have := Real.exp_pos v
  have : 0 < 1 - lam := by linarith
  positivity

lemma sig_pos {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (v : ℝ) : 0 < sig lam v := by
  have := Real.exp_pos v
  have : 0 < 1 - lam := by linarith
  exact div_pos (by positivity) (den_pos h0 h1 v)

lemma sig_lt_one {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (v : ℝ) : sig lam v < 1 := by
  unfold sig
  rw [div_lt_one (den_pos h0 h1 v)]
  linarith

lemma hasDerivAt_logMix {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (v : ℝ) :
    HasDerivAt (logMix lam) (sig lam v) v := by
  have h : HasDerivAt (fun v => lam + (1 - lam) * Real.exp v) ((1 - lam) * Real.exp v) v :=
    ((Real.hasDerivAt_exp v).const_mul (1 - lam)).const_add lam
  exact h.log (den_pos h0 h1 v).ne'

lemma hasDerivAt_sig {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (v : ℝ) :
    HasDerivAt (sig lam) (sig lam v * (1 - sig lam v)) v := by
  have hN : HasDerivAt (fun v => (1 - lam) * Real.exp v) ((1 - lam) * Real.exp v) v :=
    (Real.hasDerivAt_exp v).const_mul (1 - lam)
  have hD : HasDerivAt (fun v => lam + (1 - lam) * Real.exp v) ((1 - lam) * Real.exp v) v :=
    hN.const_add lam
  have hne := (den_pos h0 h1 v).ne'
  have h : HasDerivAt (sig lam) _ v := hN.div hD hne
  convert h using 1
  unfold sig
  field_simp

/-- If `f'' ≥ 0` everywhere and `f' s = 0` then `s` is a global minimiser of `f`. -/
lemma min_of_deriv2_nonneg {f f' f'' : ℝ → ℝ} (h1 : ∀ t, HasDerivAt f (f' t) t)
    (h2 : ∀ t, HasDerivAt f' (f'' t) t) (h3 : ∀ t, 0 ≤ f'' t) {s : ℝ} (hs : f' s = 0)
    (t : ℝ) : f s ≤ f t := by
  have hmono : Monotone f' :=
    monotone_of_deriv_nonneg (fun t => (h2 t).differentiableAt)
      (fun t => by rw [(h2 t).deriv]; exact h3 t)
  rcases le_total s t with h | h
  · have hm : MonotoneOn f (Set.Ici s) :=
      monotoneOn_of_deriv_nonneg (convex_Ici s)
        (fun t _ => (h1 t).continuousAt.continuousWithinAt)
        (fun t _ => (h1 t).differentiableAt.differentiableWithinAt)
        (fun t ht => by
          rw [(h1 t).deriv]
          rw [interior_Ici] at ht
          exact hs ▸ hmono (le_of_lt ht))
    exact hm Set.self_mem_Ici h h
  · have hm : AntitoneOn f (Set.Iic s) :=
      antitoneOn_of_deriv_nonpos (convex_Iic s)
        (fun t _ => (h1 t).continuousAt.continuousWithinAt)
        (fun t _ => (h1 t).differentiableAt.differentiableWithinAt)
        (fun t ht => by
          rw [(h1 t).deriv]
          rw [interior_Iic] at ht
          exact hs ▸ hmono (le_of_lt ht))
    exact hm h Set.self_mem_Iic h

/-! ### P2.3 -/

section Shift

variable {M : Nat}

/-- First derivative of `shiftedJ`. -/
noncomputable def J1 (lam : ℝ) (x y : Fin M → ℝ) (s' : ℝ) : ℝ :=
  ∑ i, (-(lam * prob x i * sig lam (y i - x i + s')) -
    (1 - lam) * prob y i * (sig lam (y i - x i + s') - 1))

/-- Second derivative of `shiftedJ`. -/
noncomputable def J2 (lam : ℝ) (x y : Fin M → ℝ) (s' : ℝ) : ℝ :=
  ∑ i, -((lam * prob x i + (1 - lam) * prob y i) *
    (sig lam (y i - x i + s') * (1 - sig lam (y i - x i + s'))))

lemma shiftedJ_eq (lam : ℝ) (x y : Fin M → ℝ) :
    shiftedJ lam x y = fun s' => ∑ i, (-(lam * prob x i * logMix lam (y i - x i + s')) -
      (1 - lam) * prob y i * (logMix lam (y i - x i + s') - (y i - x i + s'))) := by
  funext s'
  unfold shiftedJ
  simp only
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

lemma hasDerivAt_shiftedJ {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (x y : Fin M → ℝ) (s' : ℝ) :
    HasDerivAt (shiftedJ lam x y) (J1 lam x y s') s' := by
  rw [shiftedJ_eq]
  unfold J1
  apply HasDerivAt.fun_sum
  intro i _
  have hL : HasDerivAt (fun s' => logMix lam (y i - x i + s')) (sig lam (y i - x i + s')) s' :=
    (hasDerivAt_logMix h0 h1 (y i - x i + s')).comp_const_add (y i - x i) s'
  have hid : HasDerivAt (fun s' : ℝ => y i - x i + s') 1 s' :=
    (hasDerivAt_id s').const_add (y i - x i)
  exact ((hL.const_mul (lam * prob x i)).neg).sub ((hL.sub hid).const_mul ((1 - lam) * prob y i))

lemma hasDerivAt_J1 {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (x y : Fin M → ℝ) (s' : ℝ) :
    HasDerivAt (J1 lam x y) (J2 lam x y s') s' := by
  unfold J1 J2
  apply HasDerivAt.fun_sum
  intro i _
  have hL : HasDerivAt (fun s' => sig lam (y i - x i + s'))
      (sig lam (y i - x i + s') * (1 - sig lam (y i - x i + s'))) s' :=
    (hasDerivAt_sig h0 h1 (y i - x i + s')).comp_const_add (y i - x i) s'
  have := ((hL.const_mul (lam * prob x i)).neg).sub
    ((hL.sub_const 1).const_mul ((1 - lam) * prob y i))
  convert this using 1
  ring

lemma J2_bounds [NeZero M] {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (x y : Fin M → ℝ) (s' : ℝ) :
    -((1 : ℝ) / 4) ≤ J2 lam x y s' ∧ J2 lam x y s' < 0 := by
  unfold J2
  rw [Finset.sum_neg_distrib]
  have hw : ∀ i, 0 < sig lam (y i - x i + s') * (1 - sig lam (y i - x i + s')) ∧
      sig lam (y i - x i + s') * (1 - sig lam (y i - x i + s')) ≤ 1 / 4 := by
    intro i
    have ha := sig_pos h0 h1 (y i - x i + s')
    have hb := sig_lt_one h0 h1 (y i - x i + s')
    exact ⟨mul_pos ha (by linarith), by nlinarith [sq_nonneg (sig lam (y i - x i + s') - 1 / 2)]⟩
  constructor
  · have : ∑ i, (lam * prob x i + (1 - lam) * prob y i) *
        (sig lam (y i - x i + s') * (1 - sig lam (y i - x i + s'))) ≤
        ∑ i, (lam * prob x i + (1 - lam) * prob y i) * (1 / 4) :=
      Finset.sum_le_sum fun i _ =>
        mul_le_mul_of_nonneg_left (hw i).2 (mix_pos x y h0 h1 i).le
    rw [← Finset.sum_mul, sum_mix] at this
    linarith
  · have : 0 < ∑ i, (lam * prob x i + (1 - lam) * prob y i) *
        (sig lam (y i - x i + s') * (1 - sig lam (y i - x i + s'))) :=
      Finset.sum_pos (fun i _ => mul_pos (mix_pos x y h0 h1 i) (hw i).1) Finset.univ_nonempty
    linarith

lemma J1_zero [NeZero M] {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (x y : Fin M → ℝ) :
    J1 lam x y (Real.log (Z x / Z y)) = 0 := by
  unfold J1
  apply Finset.sum_eq_zero
  intro i _
  have hp := prob_pos x i
  have hm := mix_pos x y h0 h1 i
  have hs : sig lam (y i - x i + Real.log (Z x / Z y)) =
      (1 - lam) * prob y i / (lam * prob x i + (1 - lam) * prob y i) := by
    unfold sig
    rw [exp_shift]
    field_simp
  rw [hs]
  field_simp
  ring

lemma shiftedJ_at [NeZero M] {lam : ℝ} (h0 : 0 < lam) (h1 : lam < 1) (x y : Fin M → ℝ) :
    shiftedJ lam x y (Real.log (Z x / Z y)) = skewJSD lam (prob x) (prob y) := by
  have hJ : shiftedJ lam x y (Real.log (Z x / Z y)) =
      lam * kl (prob x) (fun i => lam * prob x i + (1 - lam) * prob y i) +
      (1 - lam) * kl (prob y) (fun i => lam * prob x i + (1 - lam) * prob y i) := by
    rw [shiftedJ_eq]
    unfold kl
    simp only
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hp := prob_pos x i
    have hq := prob_pos y i
    have hm := mix_pos x y h0 h1 i
    rw [logMix_shift_sub x y h0 h1, logMix_shift, Real.log_div hm.ne' hp.ne',
      Real.log_div hm.ne' hq.ne', Real.log_div hp.ne' hm.ne', Real.log_div hq.ne' hm.ne']
    ring
  rw [hJ]
  rfl

end Shift

theorem P2_JSDShiftStationarity : P2_JSDShiftStationarity_Spec := by
  intro M _ x y lam h0 h1 s
  have hd1 : deriv (shiftedJ lam x y) = J1 lam x y :=
    funext fun t => (hasDerivAt_shiftedJ h0 h1 x y t).deriv
  have hd2 : deriv (deriv (shiftedJ lam x y)) = J2 lam x y := by
    rw [hd1]
    exact funext fun t => (hasDerivAt_J1 h0 h1 x y t).deriv
  have hJs : shiftedJ lam x y s = skewJSD lam (prob x) (prob y) := shiftedJ_at h0 h1 x y
  have hJ1s : J1 lam x y s = 0 := J1_zero h0 h1 x y
  refine ⟨hJs, ?_, ?_, ?_⟩
  · rw [hd1]
    exact hJ1s
  · intro s'
    rw [hd2]
    exact J2_bounds h0 h1 x y s'
  · intro s'
    rw [← hJs]
    constructor
    · have := min_of_deriv2_nonneg (f := fun t => -shiftedJ lam x y t)
        (f' := fun t => -J1 lam x y t) (f'' := fun t => -J2 lam x y t)
        (fun t => (hasDerivAt_shiftedJ h0 h1 x y t).neg)
        (fun t => (hasDerivAt_J1 h0 h1 x y t).neg)
        (fun t => by linarith [(J2_bounds h0 h1 x y t).2]) (s := s)
        (by simp only [hJ1s, neg_zero]) s'
      linarith
    · have hq : ∀ t : ℝ, HasDerivAt (fun t : ℝ => (t - s) ^ 2 / 8) ((t - s) / 4) t := by
        intro t
        have h : HasDerivAt (fun t : ℝ => (t - s) ^ 2 / 8) _ t :=
          (((hasDerivAt_id t).sub_const s).pow 2).div_const 8
        convert h using 1
        simp
        ring
      have hq' : ∀ t : ℝ, HasDerivAt (fun t : ℝ => (t - s) / 4) (1 / 4) t := by
        intro t
        exact ((hasDerivAt_id t).sub_const s).div_const 4
      have := min_of_deriv2_nonneg (f := fun t => shiftedJ lam x y t + (t - s) ^ 2 / 8)
        (f' := fun t => J1 lam x y t + (t - s) / 4) (f'' := fun t => J2 lam x y t + 1 / 4)
        (fun t => (hasDerivAt_shiftedJ h0 h1 x y t).add (hq t))
        (fun t => (hasDerivAt_J1 h0 h1 x y t).add (hq' t))
        (fun t => by linarith [(J2_bounds h0 h1 x y t).1]) (s := s)
        (by simp only [hJ1s, sub_self, zero_div, add_zero]) s'
      simp only [sub_self] at this
      norm_num at this
      linarith

/-! ### P2.4 -/

open Polynomial in
theorem P2_JSDRationalLinearIndependence : P2_JSDRationalLinearIndependence_Spec := by
  intro K lam d1 a b s c h0 h1 hab hinj H
  have hD : ∀ d, a < d → d < b → ∑ t, c t * sig lam (d + s t) = 0 := by
    intro d had hdb
    have hd : HasDerivAt (fun d => ∑ t, c t * (logMix lam (d + s t) - logMix lam (d1 + s t)))
        (∑ t, c t * sig lam (d + s t)) d := by
      apply HasDerivAt.fun_sum
      intro t _
      exact (((hasDerivAt_logMix h0 h1 (d + s t)).comp_add_const d (s t)).sub_const
        (logMix lam (d1 + s t))).const_mul (c t)
    have hz : HasDerivAt (fun d => ∑ t, c t * (logMix lam (d + s t) - logMix lam (d1 + s t)))
        0 d := by
      apply (hasDerivAt_const d (0 : ℝ)).congr_of_eventuallyEq
      filter_upwards [Ioo_mem_nhds had hdb] with e he
      exact H e he.1 he.2
    exact hd.unique hz
  have hlam : 0 < 1 - lam := by linarith
  set β : Fin K → ℝ := fun t => (1 - lam) * Real.exp (s t) with hβ
  have hβpos : ∀ t, 0 < β t := fun t => mul_pos hlam (Real.exp_pos _)
  have hβinj : ∀ t r, β t = β r → t = r := by
    intro t r h
    exact hinj (Real.exp_injective (mul_left_cancel₀ hlam.ne' h))
  let P : ℝ[X] := ∑ t, C (c t * β t) * X * ∏ r ∈ Finset.univ.erase t, (C lam + C (β r) * X)
  have hPeval : ∀ u : ℝ, P.eval u =
      ∑ t, c t * β t * u * ∏ r ∈ Finset.univ.erase t, (lam + β r * u) := by
    intro u
    simp [P, Polynomial.eval_finsetSum, Polynomial.eval_prod, mul_assoc]
  have hP0 : P = 0 := by
    apply Polynomial.eq_zero_of_infinite_isRoot
    apply Set.Infinite.mono (s := Set.Ioo (Real.exp a) (Real.exp b))
    · intro u hu
      have hu0 : 0 < u := lt_trans (Real.exp_pos a) hu.1
      have hsum := hD (Real.log u) ((Real.lt_log_iff_exp_lt hu0).2 hu.1)
        ((Real.log_lt_iff_lt_exp hu0).2 hu.2)
      show P.IsRoot u
      rw [Polynomial.IsRoot, hPeval]
      have hterm : ∀ t, c t * β t * u * ∏ r ∈ Finset.univ.erase t, (lam + β r * u) =
          (∏ r, (lam + β r * u)) * (c t * sig lam (Real.log u + s t)) := by
        intro t
        rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ t)]
        have hden : lam + β t * u ≠ 0 := by
          have := hβpos t
          positivity
        have hs : sig lam (Real.log u + s t) = β t * u / (lam + β t * u) := by
          unfold sig
          rw [Real.exp_add, Real.exp_log hu0]
          simp only [hβ]
          ring_nf
        rw [hs]
        field_simp
      simp_rw [hterm]
      rw [← Finset.mul_sum, hsum, mul_zero]
    · exact Set.Ioo_infinite (Real.exp_lt_exp.2 hab)
  intro r
  have hev := hPeval (-lam / β r)
  rw [hP0, Polynomial.eval_zero] at hev
  have hβr := (hβpos r).ne'
  rw [Finset.sum_eq_single r] at hev
  · have hprod : ∏ t ∈ Finset.univ.erase r, (lam + β t * (-lam / β r)) ≠ 0 := by
      rw [Finset.prod_ne_zero_iff]
      intro t ht
      have htr : t ≠ r := (Finset.mem_erase.1 ht).1
      have hne : β r - β t ≠ 0 := fun h => htr (hβinj t r (by linarith))
      have : lam + β t * (-lam / β r) = lam * (β r - β t) / β r := by
        field_simp
        ring
      rw [this]
      exact div_ne_zero (mul_ne_zero h0.ne' hne) hβr
    have hu : -lam / β r ≠ 0 := div_ne_zero (neg_ne_zero.2 h0.ne') hβr
    have h4 := hev.symm
    simp only [mul_eq_zero] at h4
    rcases h4 with ((h4 | h4) | h4) | h4
    · exact h4
    · exact absurd h4 hβr
    · exact absurd h4 hu
    · exact absurd h4 hprod
  · intro t _ htr
    have : ∏ q ∈ Finset.univ.erase t, (lam + β q * (-lam / β r)) = 0 := by
      apply Finset.prod_eq_zero (Finset.mem_erase.2 ⟨Ne.symm htr, Finset.mem_univ r⟩)
      field_simp
      ring
    rw [this, mul_zero]
  · intro h
    exact absurd (Finset.mem_univ r) h

/-! ### P2.5 -/

theorem P2_PilotIdentity : P2_PilotIdentity_Spec := by
  intro M _ x y c p q s
  have hx : 0 < Z x := Z_pos x
  have hy : 0 < Z y := Z_pos y
  have hmain : (∑ i : Fin M, p i * phi (y i - x i + c)) = kl p q + phi (c - s) := by
    show (∑ i : Fin M, prob x i * phi (y i - x i + c)) =
      kl (prob x) (prob y) + phi (c - Real.log (Z x / Z y))
    rw [kl_prob]
    unfold phi
    have hexp : Real.exp (c - Real.log (Z x / Z y)) = Real.exp c * (Z y / Z x) := by
      rw [Real.exp_sub, Real.exp_log (div_pos hx hy)]
      field_simp
    have hterm : ∀ i, prob x i * (Real.exp (y i - x i + c) - 1 - (y i - x i + c)) =
        Real.exp c * (Real.exp (y i) / Z x) + prob x i * (x i - y i) - prob x i * (1 + c) := by
      intro i
      rw [Real.exp_add, Real.exp_sub]
      unfold prob
      have := Real.exp_pos (x i)
      field_simp
      ring
    simp_rw [hterm]
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul,
      sum_prob, ← Finset.sum_div, hexp, Real.log_div hx.ne' hy.ne']
    show Real.exp c * (Z y / Z x) + _ - _ = _
    ring
  refine ⟨hmain, ?_⟩
  rw [hmain]
  linarith [phi_nonneg (c - s)]

end HaloUnified.Wave2.Proofs.P2
