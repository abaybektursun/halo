import HaloUnified.Wave3.Statements.Q2_ReweightedScoreFields
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FinCases
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.Rat.Cast.Order

open HaloUnified.Wave3.Statements.Q2

namespace HaloUnified.Wave3.Proofs.Q2

/-! ### Q2.1 -/

theorem sum_tuple_prod {Ω G : Nat} (F : Fin G → Fin Ω → ℝ) :
    ∑ ω : Fin G → Fin Ω, ∏ g : Fin G, F g (ω g) = ∏ g : Fin G, ∑ x : Fin Ω, F g x := by
  rw [Finset.prod_univ_sum, Fintype.piFinset_univ]

theorem sum_tuple_one {Ω G : Nat} (q f : Fin Ω → ℝ) (g0 : Fin G) :
    ∑ ω : Fin G → Fin Ω, (∏ g : Fin G, q (ω g)) * f (ω g0) =
      (∑ x : Fin Ω, q x) ^ (G - 1) * ∑ x : Fin Ω, q x * f x := by
  have h1 : ∀ ω : Fin G → Fin Ω, (∏ g : Fin G, q (ω g)) * f (ω g0) =
      ∏ g : Fin G, (q (ω g) * (if g = g0 then f (ω g) else 1)) := by
    intro ω
    rw [Finset.prod_mul_distrib, Finset.prod_ite_eq' Finset.univ g0 (fun g => f (ω g))]
    simp
  simp only [h1]
  rw [sum_tuple_prod (fun g x => q x * (if g = g0 then f x else 1)),
    ← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ g0)]
  have h2 : ∏ g ∈ Finset.univ.erase g0, ∑ x : Fin Ω, q x * (if g = g0 then f x else 1) =
      (∑ x : Fin Ω, q x) ^ (G - 1) := by
    rw [Finset.prod_congr rfl (g := fun _ => ∑ x : Fin Ω, q x)]
    · rw [Finset.prod_const, Finset.card_erase_of_mem (Finset.mem_univ g0), Finset.card_univ,
        Fintype.card_fin]
    · intro g hg
      simp [Finset.ne_of_mem_erase hg]
  rw [h2, mul_comm]
  simp

theorem sum_tuple_cross {Ω G : Nat} (q f h : Fin Ω → ℝ) (g1 g2 : Fin G) (hne : g1 ≠ g2)
    (hz : ∑ x : Fin Ω, q x * h x = 0) :
    ∑ ω : Fin G → Fin Ω, (∏ g : Fin G, q (ω g)) * (f (ω g1) * h (ω g2)) = 0 := by
  have h1 : ∀ ω : Fin G → Fin Ω, (∏ g : Fin G, q (ω g)) * (f (ω g1) * h (ω g2)) =
      ∏ g : Fin G, (q (ω g) * (if g = g1 then f (ω g) else 1) *
        (if g = g2 then h (ω g) else 1)) := by
    intro ω
    rw [Finset.prod_mul_distrib, Finset.prod_mul_distrib,
      Finset.prod_ite_eq' Finset.univ g1 (fun g => f (ω g)),
      Finset.prod_ite_eq' Finset.univ g2 (fun g => h (ω g))]
    simp [mul_assoc]
  simp only [h1]
  rw [sum_tuple_prod (fun g x => q x * (if g = g1 then f x else 1) * (if g = g2 then h x else 1))]
  apply Finset.prod_eq_zero (Finset.mem_univ g2)
  simpa [Ne.symm hne] using hz

theorem exp_uLOO {Ω G d : Nat} (p : Fin Ω → ℝ) (R : Fin Ω → ℝ) (s : Fin Ω → Fin d → ℝ)
    (hG : 2 ≤ G) (hsum : ∑ ω : Fin Ω, p ω = 1)
    (hs : ∀ j : Fin d, ∑ ω : Fin Ω, p ω * s ω j = 0) (j : Fin d) :
    (∑ ω : Fin G → Fin Ω, tupleProb p ω * uLOO R s ω j) = ∑ ω : Fin Ω, p ω * R ω * s ω j := by
  have hG0 : (G : ℝ) ≠ 0 := by
    have : (0 : ℝ) < G := by exact_mod_cast (by omega : 0 < G)
    exact this.ne'
  have hT : ∀ g' g : Fin G, ∑ ω : Fin G → Fin Ω, tupleProb p ω * (R (ω g') * s (ω g) j) =
      if g' = g then ∑ x : Fin Ω, p x * R x * s x j else 0 := by
    intro g' g
    split_ifs with h
    · subst h
      have := sum_tuple_one (G := G) p (fun x => R x * s x j) g'
      rw [hsum, one_pow, one_mul] at this
      simp only [tupleProb]
      rw [this]
      exact Finset.sum_congr rfl fun x _ => by ring
    · exact sum_tuple_cross p R (fun x => s x j) g' g h (hs j)
  have h1 : ∀ ω : Fin G → Fin Ω, tupleProb p ω * uLOO R s ω j =
      (1 / (G : ℝ)) * ∑ g : Fin G, (tupleProb p ω * (R (ω g) * s (ω g) j) -
        ((∑ g' : Fin G, tupleProb p ω * (R (ω g') * s (ω g) j)) -
          tupleProb p ω * (R (ω g) * s (ω g) j)) / ((G : ℝ) - 1)) := by
    intro ω
    unfold uLOO
    rw [mul_left_comm, Finset.mul_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro g _
    rw [← Finset.mul_sum, ← Finset.sum_mul]
    ring
  simp only [h1]
  rw [← Finset.mul_sum, Finset.sum_comm]
  have h2 : ∀ g : Fin G, ∑ ω : Fin G → Fin Ω, (tupleProb p ω * (R (ω g) * s (ω g) j) -
        ((∑ g' : Fin G, tupleProb p ω * (R (ω g') * s (ω g) j)) -
          tupleProb p ω * (R (ω g) * s (ω g) j)) / ((G : ℝ) - 1)) =
      ∑ x : Fin Ω, p x * R x * s x j := by
    intro g
    rw [Finset.sum_sub_distrib, ← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_comm]
    simp only [hT]
    simp
  simp only [h2]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

theorem exp_uGated {Ω G d : Nat} (p : Fin Ω → ℝ) (R : Fin Ω → ℝ) (s : Fin Ω → Fin d → ℝ)
    (a b : ℝ) (Γ : Fin d → ℝ)
    (hG : 2 ≤ G) (hsum : ∑ ω : Fin Ω, p ω = 1) (hR : ∀ ω, 0 ≤ R ω)
    (hs : ∀ j : Fin d, ∑ ω : Fin Ω, p ω * s ω j = 0) (j : Fin d) :
    (∑ ω : Fin G → Fin Ω, tupleProb p ω * uGated R s a b Γ ω j) =
      (∑ ω : Fin Ω, p ω * R ω * s ω j) +
        a * (∑ ω : Fin Ω, if R ω = 0 then p ω else 0) ^ G * Γ j +
        b * (∑ ω : Fin Ω, if R ω = 0 then p ω else 0) ^ (G - 1) *
          (∑ ω : Fin Ω, if 0 < R ω then p ω * s ω j else 0) := by
  have hG0 : (G : ℝ) ≠ 0 := by
    have : (0 : ℝ) < G := by exact_mod_cast (by omega : 0 < G)
    exact this.ne'
  have h1 : ∀ ω : Fin G → Fin Ω, tupleProb p ω * uGated R s a b Γ ω j =
      tupleProb p ω * uLOO R s ω j +
        (∏ g : Fin G, (if R (ω g) = 0 then p (ω g) else 0)) *
          (a * Γ j - b * (((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G, s (ω g) j)) := by
    intro ω
    unfold uGated
    split_ifs with hD
    · have e1 : uLOO R s ω j = 0 := by
        unfold uLOO
        simp [hD]
      have e2 : (∏ g : Fin G, (if R (ω g) = 0 then p (ω g) else 0)) = tupleProb p ω := by
        unfold tupleProb
        exact Finset.prod_congr rfl fun g _ => by simp [hD g]
      rw [e1, e2]; ring
    · rw [not_forall] at hD
      obtain ⟨g, hg⟩ := hD
      have e2 : (∏ g : Fin G, (if R (ω g) = 0 then p (ω g) else 0)) = 0 :=
        Finset.prod_eq_zero (Finset.mem_univ g) (by simp [hg])
      rw [e2]; ring
  simp only [h1]
  rw [Finset.sum_add_distrib, exp_uLOO p R s hG hsum hs j]
  have h3 : ∑ ω : Fin G → Fin Ω, ∏ g : Fin G, (if R (ω g) = 0 then p (ω g) else 0) =
      (∑ x : Fin Ω, if R x = 0 then p x else 0) ^ G := by
    rw [sum_tuple_prod (fun _ x => if R x = 0 then p x else 0), Finset.prod_const,
      Finset.card_univ, Fintype.card_fin]
  have h4 : ∑ x : Fin Ω, (if R x = 0 then p x else 0) * s x j =
      -(∑ x : Fin Ω, if 0 < R x then p x * s x j else 0) := by
    rw [eq_neg_iff_add_eq_zero, ← Finset.sum_add_distrib]
    refine Eq.trans ?_ (hs j)
    apply Finset.sum_congr rfl
    intro x _
    by_cases hx : R x = 0
    · simp [hx]
    · have : 0 < R x := lt_of_le_of_ne (hR x) (Ne.symm hx)
      simp [hx, this]
  have h2 : ∑ ω : Fin G → Fin Ω, (∏ g : Fin G, (if R (ω g) = 0 then p (ω g) else 0)) *
          (a * Γ j - b * (((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G, s (ω g) j)) =
      a * Γ j * (∑ ω : Fin G → Fin Ω, ∏ g : Fin G, (if R (ω g) = 0 then p (ω g) else 0)) -
        b * ((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G, ∑ ω : Fin G → Fin Ω,
          (∏ g' : Fin G, (if R (ω g') = 0 then p (ω g') else 0)) * s (ω g) j := by
    have h2' : ∀ ω : Fin G → Fin Ω, (∏ g : Fin G, (if R (ω g) = 0 then p (ω g) else 0)) *
          (a * Γ j - b * (((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G, s (ω g) j)) =
        a * Γ j * (∏ g : Fin G, (if R (ω g) = 0 then p (ω g) else 0)) -
          b * ((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G,
            (∏ g' : Fin G, (if R (ω g') = 0 then p (ω g') else 0)) * s (ω g) j := by
      intro ω
      rw [← Finset.mul_sum]; ring
    simp only [h2']
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_comm]
  rw [h2, h3]
  simp only [sum_tuple_one (fun x => if R x = 0 then p x else 0) (fun x => s x j), h4]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

theorem replay_hasDeriv (G : Nat) (c b y : ℝ) (hG : 1 ≤ G) :
    HasDerivAt (replayPotential G c b) (1 + c * (1 - y) ^ G + b * (1 - y) ^ (G - 1)) y := by
  have hG0 : (G : ℝ) ≠ 0 := by
    have : (0 : ℝ) < G := by exact_mod_cast hG
    exact this.ne'
  have hG1 : ((G + 1 : Nat) : ℝ) ≠ 0 := by positivity
  have h0 : HasDerivAt (fun x : ℝ => 1 - x) (-1) y := by
    simpa using (hasDerivAt_id y).const_sub 1
  have h1 := ((h0.pow (G + 1)).const_mul c).div_const ((G + 1 : Nat) : ℝ)
  have h2 := ((h0.pow G).const_mul b).div_const (G : ℝ)
  have h3 := ((hasDerivAt_id y).sub h1).sub h2
  have h4 : HasDerivAt (replayPotential G c b)
      (1 - c * (((G + 1 : Nat) : ℝ) * (1 - y) ^ (G + 1 - 1) * -1) / ((G + 1 : Nat) : ℝ) -
        b * ((G : ℝ) * (1 - y) ^ (G - 1) * -1) / (G : ℝ)) y := h3
  have e1 : c * (((G + 1 : Nat) : ℝ) * (1 - y) ^ G * -1) / ((G + 1 : Nat) : ℝ) =
      -(c * (1 - y) ^ G) := by
    field_simp
  have e2 : b * ((G : ℝ) * (1 - y) ^ (G - 1) * -1) / (G : ℝ) = -(b * (1 - y) ^ (G - 1)) := by
    field_simp
  rw [Nat.add_sub_cancel, e1, e2] at h4
  convert h4 using 1
  ring

theorem Q2_GatedReweightingPotential : Q2_GatedReweightingPotential_Spec := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro Ω G d p R s a b Γ hG _ hsum hR hs gradJ P0 gradPpos j
    exact ⟨exp_uLOO p R s hG hsum hs j, exp_uGated p R s a b Γ hG hsum hR hs j⟩
  · intro G c b x hG hc hb hx0 hx1
    have hd1 : deriv (replayPotential G c b) =
        fun y => 1 + c * (1 - y) ^ G + b * (1 - y) ^ (G - 1) :=
      funext fun y => (replay_hasDeriv G c b y (by omega)).deriv
    have hd2 : deriv (deriv (replayPotential G c b)) x =
        -(c * (G : ℝ) * (1 - x) ^ (G - 1) + b * ((G - 1 : Nat) : ℝ) * (1 - x) ^ (G - 2)) := by
      rw [hd1]
      have h0 : HasDerivAt (fun x : ℝ => 1 - x) (-1) x := by
        simpa using (hasDerivAt_id x).const_sub 1
      have h1 := (h0.pow G).const_mul c
      have h2 := (h0.pow (G - 1)).const_mul b
      have e : G - 1 - 1 = G - 2 := by omega
      have h3 : HasDerivAt (fun y : ℝ => 1 + c * (1 - y) ^ G + b * (1 - y) ^ (G - 1))
          (-(c * (G : ℝ) * (1 - x) ^ (G - 1) + b * ((G - 1 : Nat) : ℝ) * (1 - x) ^ (G - 2))) x := by
        have h4 := ((hasDerivAt_const x (1 : ℝ)).add h1).add h2
        rw [e] at h4
        convert h4 using 1
        ring
      exact h3.deriv
    have hx : 0 ≤ 1 - x := by linarith
    refine ⟨by rw [hd1], ?_, hd2, ?_⟩
    · rw [hd1]
      have h1 : 0 ≤ c * (1 - x) ^ G := by positivity
      have h2 : 0 ≤ b * (1 - x) ^ (G - 1) := by positivity
      simp only
      linarith
    · rw [hd2]
      have h1 : 0 ≤ c * (G : ℝ) * (1 - x) ^ (G - 1) := by positivity
      have h2 : 0 ≤ b * ((G - 1 : Nat) : ℝ) * (1 - x) ^ (G - 2) := by positivity
      linarith
  · intro p R s gradJ gradPpos P0 b eu
    have g0 : gradJ 0 = -2 / 12500 := by
      simp [gradJ, p, R, s, Fin.sum_univ_three]; norm_num
    have g1 : gradJ 1 = 2 / 12500 := by
      simp [gradJ, p, R, s, Fin.sum_univ_three]; norm_num
    have q0 : gradPpos 0 = 2 / 25 := by
      simp [gradPpos, p, R, s, Fin.sum_univ_three]; norm_num
    have q1 : gradPpos 1 = -2 / 25 := by
      simp [gradPpos, p, R, s, Fin.sum_univ_three]; norm_num
    refine ⟨?_, ?_⟩
    · rw [Fin.sum_univ_two, g0, g1]; norm_num
    · simp only [Fin.sum_univ_two, eu, g0, g1, q0, q1, b, P0]; norm_num
  · intro G J1 J2 P01 P02 b hG hb h1 h1' h2 h2' h
    have hGpos : (0 : ℝ) < G := by exact_mod_cast hG
    have hbG : 0 ≤ b / (G : ℝ) := by positivity
    have e1 : P02 ^ G ≤ 1 := pow_le_one₀ h2 h2'
    have e2 : 0 ≤ P01 ^ G := by positivity
    nlinarith [mul_nonneg hbG (sub_nonneg.mpr e1), mul_nonneg hbG e2]

/-! ### Q2.2 -/

def looQ (ω : Fin 4 → Fin 2 × Bool) (g : Fin 4) : ℚ :=
  (if (ω g).2 then 1 else 0) -
    ((∑ i : Fin 4, (if (ω i).2 then (1 : ℚ) else 0)) - (if (ω g).2 then 1 else 0)) / 3

def covQ (ω : Fin 4 → Fin 2 × Bool) (g : Fin 4) : ℚ :=
  ((if (ω g).1 = 0 then 1 else 0) - (∑ i : Fin 4, (if (ω i).1 = 0 then (1 : ℚ) else 0)) / 4) *
    looQ ω g

def detQ (ω : Fin 4 → Fin 2 × Bool) (g : Fin 4) : Bool :=
  decide (0 < covQ ω g ∧ (∀ i : Fin 4, covQ ω i ≤ covQ ω g) ∧
    (∀ i : Fin 4, i < g → covQ ω i < covQ ω g))

def probQ (p0 q0 q1 : ℚ) (o : Fin 2 × Bool) : ℚ :=
  (if o.1 = 0 then p0 else 1 - p0) *
    (if o.2 then (if o.1 = 0 then q0 else q1) else 1 - (if o.1 = 0 then q0 else q1))

def catQ (p0 : ℚ) (a b : Fin 2) : ℚ :=
  (if b = a then 1 else 0) - (if b = 0 then p0 else 1 - p0)

def expUnQ (p0 q0 q1 : ℚ) (j : Fin 2) : ℚ :=
  ∑ ω : Fin 4 → Fin 2 × Bool,
    (∏ g : Fin 4, probQ p0 q0 q1 (ω g)) *
      (((1 : ℚ) / 4) * ∑ g : Fin 4, looQ ω g * catQ p0 (ω g).1 j)

def expCovQ (p0 q0 q1 : ℚ) (j : Fin 2) : ℚ :=
  ∑ ω : Fin 4 → Fin 2 × Bool,
    (∏ g : Fin 4, probQ p0 q0 q1 (ω g)) *
      (((1 : ℚ) / 4) * ∑ g : Fin 4,
        (if detQ ω g then (0 : ℚ) else looQ ω g) * catQ p0 (ω g).1 j)

theorem looQ_cast (ω : Fin 4 → Fin 2 × Bool) (g : Fin 4) : ((looQ ω g : ℚ) : ℝ) = looAdv4 ω g := by
  simp only [looQ, looAdv4]
  push_cast [apply_ite (Rat.cast (K := ℝ))]
  rfl

theorem covQ_cast (ω : Fin 4 → Fin 2 × Bool) (g : Fin 4) :
    ((covQ ω g : ℚ) : ℝ) = batchCovScore4 ω g := by
  simp only [covQ, batchCovScore4, ← looQ_cast]
  push_cast [apply_ite (Rat.cast (K := ℝ))]
  rfl

theorem detQ_eq (ω : Fin 4 → Fin 2 × Bool) (g : Fin 4) : detTop1Cov4 ω g = detQ ω g := by
  simp only [detTop1Cov4, detQ, ← covQ_cast]
  apply decide_eq_decide.mpr
  simp only [Rat.cast_pos, Rat.cast_le, Rat.cast_lt]

theorem probQ_cast (p0 q0 q1 : ℚ) (o : Fin 2 × Bool) :
    ((probQ p0 q0 q1 o : ℚ) : ℝ) = binOutcomeProb p0 q0 q1 o := by
  simp only [probQ, binOutcomeProb]
  push_cast [apply_ite (Rat.cast (K := ℝ))]
  rfl

theorem catQ_cast (p0 : ℚ) (a b : Fin 2) :
    ((catQ p0 a b : ℚ) : ℝ) = catScore ![(p0 : ℝ), 1 - (p0 : ℝ)] a b := by
  fin_cases b <;> simp [catQ, catScore, apply_ite (Rat.cast (K := ℝ))]

theorem expUnQ_cast (p0 q0 q1 : ℚ) (j : Fin 2) :
    expUngated4 p0 q0 q1 j = ((expUnQ p0 q0 q1 j : ℚ) : ℝ) := by
  simp only [expUngated4, expUnQ, ← looQ_cast, ← probQ_cast, ← catQ_cast]
  push_cast
  rfl

theorem expCovQ_cast (p0 q0 q1 : ℚ) (j : Fin 2) :
    expCovGated4 p0 q0 q1 j = ((expCovQ p0 q0 q1 j : ℚ) : ℝ) := by
  simp only [expCovGated4, expCovQ, ← looQ_cast, ← probQ_cast, ← catQ_cast, detQ_eq]
  push_cast [apply_ite (Rat.cast (K := ℝ))]
  rfl


theorem unA0 : expUnQ (9/10) (51/100) (49/100) 0 = 9/5000 := by decide +kernel
theorem unA1 : expUnQ (9/10) (51/100) (49/100) 1 = -9/5000 := by decide +kernel
theorem covA0 : expCovQ (9/10) (51/100) (49/100) 0 = -37649760381/2000000000000 := by
  decide +kernel
theorem covA1 : expCovQ (9/10) (51/100) (49/100) 1 = 37649760381/2000000000000 := by
  decide +kernel
theorem unB0 : expUnQ (9/10) (1/2) (1/2) 0 = 0 := by decide +kernel
theorem unB1 : expUnQ (9/10) (1/2) (1/2) 1 = 0 := by decide +kernel
theorem covB0 : expCovQ (9/10) (1/2) (1/2) 0 = -6381/320000 := by decide +kernel
theorem covB1 : expCovQ (9/10) (1/2) (1/2) 1 = 6381/320000 := by decide +kernel

theorem expUn_val (P0 Q0 Q1 : ℝ) (p0 q0 q1 v : ℚ) (j : Fin 2) (h0 : P0 = p0) (h1 : Q0 = q0)
    (h2 : Q1 = q1) (hv : expUnQ p0 q0 q1 j = v) : expUngated4 P0 Q0 Q1 j = v := by
  subst h0 h1 h2
  rw [expUnQ_cast, hv]

theorem expCov_val (P0 Q0 Q1 : ℝ) (p0 q0 q1 v : ℚ) (j : Fin 2) (h0 : P0 = p0) (h1 : Q0 = q0)
    (h2 : Q1 = q1) (hv : expCovQ p0 q0 q1 j = v) : expCovGated4 P0 Q0 Q1 j = v := by
  subst h0 h1 h2
  rw [expCovQ_cast, hv]

theorem catScore_sq_le {K : Nat} (p : Fin K → ℝ) (hp : ∀ b, 0 ≤ p b)
    (hs : ∑ b : Fin K, p b = 1) (a : Fin K) : ∑ b : Fin K, (catScore p a b) ^ 2 ≤ 2 := by
  have hle : ∀ b, p b ≤ 1 := fun b =>
    hs ▸ Finset.single_le_sum (fun i _ => hp i) (Finset.mem_univ b)
  have h1 : ∀ b, (catScore p a b) ^ 2 =
      (if b = a then 1 else 0) - 2 * (if b = a then p b else 0) + p b ^ 2 := by
    intro b; unfold catScore; split_ifs <;> ring
  simp only [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have h2 : ∑ b : Fin K, p b ^ 2 ≤ ∑ b : Fin K, p b :=
    Finset.sum_le_sum (fun b _ => by nlinarith [hp b, hle b])
  linarith [hp a]

theorem diff_bound {K G : Nat} (p : Fin K → ℝ) (A : Fin G → ℝ) (act : Fin G → Fin K)
    (det : Fin G → Bool) (M : ℝ) (hG : 1 ≤ G) (hM : 0 ≤ M)
    (hp : ∀ b, 0 ≤ p b) (hs : ∑ b : Fin K, p b = 1) (hA : ∀ g, |A g| ≤ M) :
    Real.sqrt (∑ b : Fin K, (((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G,
        (if det g then (0 : ℝ) else A g) * catScore p (act g) b -
      ((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G, A g * catScore p (act g) b) ^ 2) ≤
    Real.sqrt 2 * (((Finset.univ.filter (fun g : Fin G => det g = true)).card : Nat) : ℝ) * M /
      (G : ℝ) := by
  generalize hS : Finset.univ.filter (fun g : Fin G => det g = true) = S
  have hGpos : (0 : ℝ) < G := by exact_mod_cast hG
  have hd : ∀ b, ((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G,
        (if det g then (0 : ℝ) else A g) * catScore p (act g) b -
      ((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G, A g * catScore p (act g) b =
      -(1 / (G : ℝ)) * ∑ g ∈ S, A g * catScore p (act g) b := by
    intro b
    rw [← hS, Finset.sum_filter, ← mul_sub, ← Finset.sum_sub_distrib, neg_mul, ← mul_neg,
      ← Finset.sum_neg_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro g _
    cases det g <;> simp
  simp only [hd]
  rw [Real.sqrt_le_iff]
  constructor
  · positivity
  · have key : ∀ b, (-(1 / (G : ℝ)) * ∑ g ∈ S, A g * catScore p (act g) b) ^ 2 ≤
        (1 / (G : ℝ)) ^ 2 * ((S.card : ℝ) * ∑ g ∈ S, (A g * catScore p (act g) b) ^ 2) := by
      intro b
      rw [mul_pow, neg_sq]
      exact mul_le_mul_of_nonneg_left sq_sum_le_card_mul_sum_sq (by positivity)
    calc ∑ b : Fin K, (-(1 / (G : ℝ)) * ∑ g ∈ S, A g * catScore p (act g) b) ^ 2
        ≤ ∑ b : Fin K, (1 / (G : ℝ)) ^ 2 *
            ((S.card : ℝ) * ∑ g ∈ S, (A g * catScore p (act g) b) ^ 2) :=
          Finset.sum_le_sum (fun b _ => key b)
      _ = (1 / (G : ℝ)) ^ 2 * ((S.card : ℝ) *
            ∑ g ∈ S, A g ^ 2 * ∑ b : Fin K, catScore p (act g) b ^ 2) := by
          rw [← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_comm]
          simp only [mul_pow, Finset.mul_sum]
      _ ≤ (1 / (G : ℝ)) ^ 2 * ((S.card : ℝ) * ∑ _g ∈ S, M ^ 2 * 2) := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          apply Finset.sum_le_sum
          intro g _
          apply mul_le_mul _ (catScore_sq_le p hp hs _) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
            (sq_nonneg _)
          exact sq_le_sq' (by linarith [(abs_le.mp (hA g)).1]) (abs_le.mp (hA g)).2
      _ = (Real.sqrt 2 * (S.card : ℝ) * M / (G : ℝ)) ^ 2 := by
          have e : (Real.sqrt 2 * (S.card : ℝ) * M / (G : ℝ)) ^ 2 =
              Real.sqrt 2 ^ 2 * (S.card : ℝ) ^ 2 * M ^ 2 / (G : ℝ) ^ 2 := by ring
          rw [Finset.sum_const, nsmul_eq_mul, e, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
          ring

theorem Q2_CovarianceGateReversal : Q2_CovarianceGateReversal_Spec := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro K G p A act det M hG hM hp hs hA
    refine ⟨catScore_sq_le p hp hs, ?_⟩
    intro m diff
    exact diff_bound p A act det M hG hM hp hs hA
  · have u0 := expUn_val (9 / 10) (51 / 100) (49 / 100) _ _ _ _ 0 (by norm_num) (by norm_num)
      (by norm_num) unA0
    have u1 := expUn_val (9 / 10) (51 / 100) (49 / 100) _ _ _ _ 1 (by norm_num) (by norm_num)
      (by norm_num) unA1
    have c0 := expCov_val (9 / 10) (51 / 100) (49 / 100) _ _ _ _ 0 (by norm_num) (by norm_num)
      (by norm_num) covA0
    have c1 := expCov_val (9 / 10) (51 / 100) (49 / 100) _ _ _ _ 1 (by norm_num) (by norm_num)
      (by norm_num) covA1
    intro p gradJ
    have g0 : gradJ 0 = 9 / 5000 := by
      simp only [gradJ, p, catScore]; norm_num
    have g1 : gradJ 1 = -9 / 5000 := by
      simp only [gradJ, p, catScore]; norm_num
    refine ⟨?_, ?_, ?_⟩
    · intro j
      fin_cases j
      · simp only [Fin.zero_eta]; rw [u0, g0]; norm_num
      · simp only [Fin.mk_one]; rw [u1, g1]; norm_num
    · rw [Fin.sum_univ_two, g0, g1]; norm_num
    · rw [Fin.sum_univ_two, Fin.sum_univ_two, g0, g1, c0, c1]; norm_num
  · have u0 := expUn_val (9 / 10) (1 / 2) (1 / 2) _ _ _ _ 0 (by norm_num) (by norm_num)
      (by norm_num) unB0
    have u1 := expUn_val (9 / 10) (1 / 2) (1 / 2) _ _ _ _ 1 (by norm_num) (by norm_num)
      (by norm_num) unB1
    intro j
    fin_cases j
    · simp only [Fin.zero_eta]; rw [u0]; norm_num
    · simp only [Fin.mk_one]; rw [u1]; norm_num
  · have c0 := expCov_val (9 / 10) (1 / 2) (1 / 2) _ _ _ _ 0 (by norm_num) (by norm_num)
      (by norm_num) covB0
    have c1 := expCov_val (9 / 10) (1 / 2) (1 / 2) _ _ _ _ 1 (by norm_num) (by norm_num)
      (by norm_num) covB1
    rw [c0, c1]; norm_num

/-! ### Q2.3 -/

theorem quad_major {n : Nat} (w ρ : Fin n → ℝ) (c α β γ : ℝ)
    (hw : ∀ i, 0 ≤ w i) (hsum : ∑ i : Fin n, w i = 1)
    (hρ : ∀ i, 0 ≤ ρ i) (hmean : ∑ i : Fin n, w i * ρ i = 1)
    (h : ∀ r : ℝ, 0 ≤ r → max (r - c) 0 ≤ α * (r - 1) ^ 2 + β * (r - 1) + γ) :
    ∑ i : Fin n, w i * max (ρ i - c) 0 ≤ α * (∑ i : Fin n, w i * (ρ i - 1) ^ 2) + γ := by
  calc ∑ i : Fin n, w i * max (ρ i - c) 0
      ≤ ∑ i : Fin n, w i * (α * (ρ i - 1) ^ 2 + β * (ρ i - 1) + γ) :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h _ (hρ i)) (hw i)
    _ = α * (∑ i : Fin n, w i * (ρ i - 1) ^ 2) +
          (β * (∑ i : Fin n, w i * ρ i) - β * (∑ i : Fin n, w i)) + γ * (∑ i : Fin n, w i) := by
        simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
    _ = α * (∑ i : Fin n, w i * (ρ i - 1) ^ 2) + γ := by rw [hmean, hsum]; ring

theorem frontier_upper {n : Nat} (c : ℝ) (hc : 1 < c) (w ρ : Fin n → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hsum : ∑ i : Fin n, w i = 1)
    (hρ : ∀ i, 0 ≤ ρ i) (hmean : ∑ i : Fin n, w i * ρ i = 1) :
    (∑ i : Fin n, w i * max (ρ i - c) 0) ≤ scarfBound c (∑ i : Fin n, w i * (ρ i - 1) ^ 2) := by
  have hV : 0 ≤ ∑ i : Fin n, w i * (ρ i - 1) ^ 2 :=
    Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  generalize hVdef : (∑ i : Fin n, w i * (ρ i - 1) ^ 2) = V at hV
  unfold scarfBound
  split_ifs with hb
  · have hpos : 0 < V + (c - 1) ^ 2 := by nlinarith [sq_pos_of_pos (sub_pos.mpr hc)]
    have ht : 0 < Real.sqrt (V + (c - 1) ^ 2) := Real.sqrt_pos.mpr hpos
    have ht2 : Real.sqrt (V + (c - 1) ^ 2) ^ 2 = V + (c - 1) ^ 2 := Real.sq_sqrt hpos.le
    generalize Real.sqrt (V + (c - 1) ^ 2) = t at ht ht2
    have key := quad_major w ρ c (1 / (4 * t)) (1 / 2 - (c - 1) / (2 * t))
      (-(c - 1) / 2 + ((c - 1) ^ 2 + t ^ 2) / (4 * t)) hw hsum hρ hmean (by
        intro r _
        rw [max_le_iff]
        constructor
        · have e : 1 / (4 * t) * (r - 1) ^ 2 + (1 / 2 - (c - 1) / (2 * t)) * (r - 1) +
              (-(c - 1) / 2 + ((c - 1) ^ 2 + t ^ 2) / (4 * t)) =
              (r - c) + (r - c - t) ^ 2 / (4 * t) := by
            field_simp; ring
          rw [e]
          have : 0 ≤ (r - c - t) ^ 2 / (4 * t) := by positivity
          linarith
        · have e : 1 / (4 * t) * (r - 1) ^ 2 + (1 / 2 - (c - 1) / (2 * t)) * (r - 1) +
              (-(c - 1) / 2 + ((c - 1) ^ 2 + t ^ 2) / (4 * t)) =
              (r - c + t) ^ 2 / (4 * t) := by
            field_simp; ring
          rw [e]; positivity)
    rw [hVdef] at key
    have e2 : 1 / (4 * t) * V + (-(c - 1) / 2 + ((c - 1) ^ 2 + t ^ 2) / (4 * t)) =
        (t - (c - 1)) / 2 := by
      have : V = t ^ 2 - (c - 1) ^ 2 := by linarith
      rw [this]; field_simp; ring
    linarith
  · have hb' : 2 * c - 1 < V := not_le.mp hb
    have hr0 : 0 < 1 + V := by linarith
    have key := quad_major w ρ c (c / (1 + V) ^ 2)
      (1 - 2 * c / (1 + V) + 2 * c / (1 + V) ^ 2)
      (1 - 2 * c / (1 + V) + c / (1 + V) ^ 2) hw hsum hρ hmean (by
        intro r hr
        rw [max_le_iff]
        constructor
        · have e : c / (1 + V) ^ 2 * (r - 1) ^ 2 +
              (1 - 2 * c / (1 + V) + 2 * c / (1 + V) ^ 2) * (r - 1) +
              (1 - 2 * c / (1 + V) + c / (1 + V) ^ 2) =
              (r - c) + c * (r - (1 + V)) ^ 2 / (1 + V) ^ 2 := by
            field_simp; ring
          rw [e]
          have : 0 ≤ c * (r - (1 + V)) ^ 2 / (1 + V) ^ 2 := by positivity
          linarith
        · have e : c / (1 + V) ^ 2 * (r - 1) ^ 2 +
              (1 - 2 * c / (1 + V) + 2 * c / (1 + V) ^ 2) * (r - 1) +
              (1 - 2 * c / (1 + V) + c / (1 + V) ^ 2) =
              r * ((1 + V) - 2 * c) / (1 + V) + c * r ^ 2 / (1 + V) ^ 2 := by
            field_simp; ring
          rw [e]
          have h1 : 0 ≤ r * ((1 + V) - 2 * c) / (1 + V) :=
            div_nonneg (mul_nonneg hr (by linarith)) hr0.le
          have h2 : 0 ≤ c * r ^ 2 / (1 + V) ^ 2 := by positivity
          linarith)
    rw [hVdef] at key
    have e2 : c / (1 + V) ^ 2 * V + (1 - 2 * c / (1 + V) + c / (1 + V) ^ 2) =
        1 - c / (1 + V) := by
      field_simp; ring
    linarith

theorem scarf_le (c V : ℝ) (hc : 1 < c) (hV : 0 ≤ V) : scarfBound c V ≤ V / (4 * (c - 1)) := by
  have hc1 : 0 < c - 1 := sub_pos.mpr hc
  unfold scarfBound
  split_ifs with hb
  · have h1 : Real.sqrt (V + (c - 1) ^ 2) ≤ (c - 1) + V / (2 * (c - 1)) := by
      rw [Real.sqrt_le_iff]
      constructor
      · positivity
      · have e : ((c - 1) + V / (2 * (c - 1))) ^ 2 =
            V + (c - 1) ^ 2 + (V / (2 * (c - 1))) ^ 2 := by
          field_simp; ring
        rw [e]; nlinarith [sq_nonneg (V / (2 * (c - 1)))]
    have e : V / (4 * (c - 1)) = (V / (2 * (c - 1))) / 2 := by field_simp; ring
    rw [e]; linarith
  · have hb' : 2 * c - 1 < V := not_le.mp hb
    have hr0 : 0 < 1 + V := by linarith
    have e : V / (4 * (c - 1)) - (1 - c / (1 + V)) =
        ((1 + V - 2 * c) ^ 2 + 3 * (1 + V - 2 * c) + 2 * c) / (4 * (c - 1) * (1 + V)) := by
      field_simp; ring
    have h2 : 0 ≤ ((1 + V - 2 * c) ^ 2 + 3 * (1 + V - 2 * c) + 2 * c) / (4 * (c - 1) * (1 + V)) := by
      apply div_nonneg
      · nlinarith [sq_nonneg (1 + V - 2 * c)]
      · positivity
    linarith

theorem attain (c V : ℝ) (hc : 1 < c) (hV : 0 ≤ V) :
    ∃ (w ρ : Fin 2 → ℝ),
        (∀ i, 0 ≤ w i) ∧ (∑ i : Fin 2, w i = 1) ∧
        (∀ i, 0 ≤ ρ i) ∧ (∑ i : Fin 2, w i * ρ i = 1) ∧
        (∑ i : Fin 2, w i * (ρ i - 1) ^ 2 = V) ∧
        (∑ i : Fin 2, w i * max (ρ i - c) 0 = scarfBound c V) := by
  have hc1 : 0 < c - 1 := sub_pos.mpr hc
  unfold scarfBound
  split_ifs with hb
  · have hpos : 0 < V + (c - 1) ^ 2 := by nlinarith [sq_pos_of_pos hc1]
    have ht : 0 < Real.sqrt (V + (c - 1) ^ 2) := Real.sqrt_pos.mpr hpos
    have ht2 : Real.sqrt (V + (c - 1) ^ 2) ^ 2 = V + (c - 1) ^ 2 := Real.sq_sqrt hpos.le
    generalize Real.sqrt (V + (c - 1) ^ 2) = t at ht ht2
    have htc : c - 1 ≤ t := by nlinarith
    have htc' : t ≤ c := by nlinarith
    refine ⟨![1 - (t - (c - 1)) / (2 * t), (t - (c - 1)) / (2 * t)], ![c - t, c + t], ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro i
      fin_cases i
      · have : 1 - (t - (c - 1)) / (2 * t) = (t + (c - 1)) / (2 * t) := by field_simp; ring
        simp only [Fin.zero_eta, Matrix.cons_val_zero]
        rw [this]; positivity
      · simp only [Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero]
        exact div_nonneg (by linarith) (by positivity)
    · simp [Fin.sum_univ_two]
    · intro i
      fin_cases i
      · simp only [Fin.zero_eta, Matrix.cons_val_zero]; linarith
      · simp only [Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero]; linarith
    · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
      field_simp; ring
    · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
      have : V = t ^ 2 - (c - 1) ^ 2 := by linarith
      rw [this]; field_simp; ring
    · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
      rw [max_eq_right (by linarith), max_eq_left (by linarith)]
      field_simp; ring
  · have hb' : 2 * c - 1 < V := not_le.mp hb
    have hr0 : 0 < 1 + V := by linarith
    refine ⟨![1 - 1 / (1 + V), 1 / (1 + V)], ![0, 1 + V], ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro i
      fin_cases i
      · have : 1 - 1 / (1 + V) = V / (1 + V) := by field_simp; ring
        simp only [Fin.zero_eta, Matrix.cons_val_zero]
        rw [this]; positivity
      · simp only [Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero]
        positivity
    · simp [Fin.sum_univ_two]
    · intro i
      fin_cases i
      · simp
      · simp only [Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero]; linarith
    · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
      field_simp; ring
    · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
      field_simp; ring
    · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
      rw [max_eq_right (by linarith), max_eq_left (by linarith)]
      field_simp; ring

theorem guard (σ c η δ : ℝ) (N : Nat) (hσ : 0 < σ) (hc : 1 < c) (hη : 0 < η) (hη1 : η < 1)
    (hδ : 0 < δ) (_hδ1 : δ < 1) :
    ∃ (q a b : ℝ),
      0 < q ∧ q < 1 ∧ 0 < a ∧ a < c ∧ c < b ∧
      (1 - q) * a + q * b = 1 ∧
      q * (1 - q) * (Real.log (b / a)) ^ 2 ≤ σ ∧
      1 - δ ≤ (1 - q) ^ N ∧
      η ≤ q * (b - c) := by
  obtain ⟨a, ha⟩ : ∃ a : ℝ, a = (1 - η) / 2 := ⟨_, rfl⟩
  have ha0 : 0 < a := by rw [ha]; linarith
  have ha1 : a < 1 / 2 := by rw [ha]; linarith
  obtain ⟨u, hu⟩ : ∃ u : ℝ, u = min (min (σ * a ^ 2 / 16) (a / c)) (min (δ / ((N : ℝ) + 1)) (1 / 2)) :=
    ⟨_, rfl⟩
  have hN : (0 : ℝ) < (N : ℝ) + 1 := by positivity
  have hc0 : 0 < c := by linarith
  have hu0 : 0 < u := by
    rw [hu]; exact lt_min (lt_min (by positivity) (by positivity)) (lt_min (by positivity) (by norm_num))
  have hu1 : u ≤ σ * a ^ 2 / 16 := by rw [hu]; exact (min_le_left _ _).trans (min_le_left _ _)
  have hu2 : u ≤ a / c := by rw [hu]; exact (min_le_left _ _).trans (min_le_right _ _)
  have hu3 : u ≤ δ / ((N : ℝ) + 1) := by rw [hu]; exact (min_le_right _ _).trans (min_le_left _ _)
  have hu4 : u ≤ 1 / 2 := by rw [hu]; exact (min_le_right _ _).trans (min_le_right _ _)
  have hq0 : 0 < u ^ 4 := by positivity
  have hqu : u ^ 4 ≤ u := by
    have : u ^ 4 ≤ u ^ 1 := pow_le_pow_of_le_one hu0.le (by linarith) (by norm_num)
    simpa using this
  have hq1 : u ^ 4 < 1 := by linarith
  have huc : u * c ≤ a := by rwa [le_div_iff₀ hc0] at hu2
  have hqc : u ^ 4 * c ≤ a := le_trans (mul_le_mul_of_nonneg_right hqu hc0.le) huc
  have hqa : 0 < u ^ 4 * a := by positivity
  refine ⟨u ^ 4, a, (1 - (1 - u ^ 4) * a) / u ^ 4, hq0, hq1, ha0, by linarith, ?_, ?_, ?_, ?_, ?_⟩
  · rw [lt_div_iff₀ hq0]; nlinarith
  · field_simp; ring
  · have hb1 : (1 - (1 - u ^ 4) * a) / u ^ 4 / a ≤ (1 / (u * a)) ^ 4 := by
      have e : (1 / (u * a)) ^ 4 = 1 / (u ^ 4 * a ^ 4) := by rw [div_pow, one_pow, mul_pow]
      rw [e, div_div, div_le_div_iff₀ hqa (by positivity)]
      have ha4 : a ^ 4 ≤ a := by
        have : a ^ 4 ≤ a ^ 1 := pow_le_pow_of_le_one ha0.le (by linarith) (by norm_num)
        simpa using this
      have h1 : (1 - (1 - u ^ 4) * a) ≤ 1 := by nlinarith
      have h2 : 0 ≤ 1 - (1 - u ^ 4) * a := by nlinarith
      calc (1 - (1 - u ^ 4) * a) * (u ^ 4 * a ^ 4) ≤ 1 * (u ^ 4 * a) := by
            apply mul_le_mul h1 _ (by positivity) (by norm_num)
            exact mul_le_mul_of_nonneg_left ha4 hq0.le
        _ = 1 * (u ^ 4 * a) := rfl
    have hbpos : 1 ≤ (1 - (1 - u ^ 4) * a) / u ^ 4 / a := by
      rw [div_div, le_div_iff₀ hqa]; nlinarith
    have hl0 : 0 ≤ Real.log ((1 - (1 - u ^ 4) * a) / u ^ 4 / a) := Real.log_nonneg hbpos
    have hua : 0 < 1 / (u * a) := by positivity
    have hl1 : Real.log ((1 - (1 - u ^ 4) * a) / u ^ 4 / a) ≤ 4 / (u * a) := by
      calc Real.log ((1 - (1 - u ^ 4) * a) / u ^ 4 / a)
          ≤ Real.log ((1 / (u * a)) ^ 4) := Real.log_le_log (by linarith) hb1
        _ = 4 * Real.log (1 / (u * a)) := by rw [Real.log_pow]; norm_num
        _ ≤ 4 * (1 / (u * a) - 1) := by
            have := Real.log_le_sub_one_of_pos hua
            linarith
        _ ≤ 4 / (u * a) := by
            have : 4 / (u * a) = 4 * (1 / (u * a)) := by ring
            rw [this]; linarith
    have hl2 : Real.log ((1 - (1 - u ^ 4) * a) / u ^ 4 / a) ^ 2 ≤ (4 / (u * a)) ^ 2 :=
      pow_le_pow_left₀ hl0 hl1 2
    have h3 : u ^ 4 * (1 - u ^ 4) ≤ u ^ 4 := by nlinarith
    calc u ^ 4 * (1 - u ^ 4) * Real.log ((1 - (1 - u ^ 4) * a) / u ^ 4 / a) ^ 2
        ≤ u ^ 4 * (4 / (u * a)) ^ 2 :=
          mul_le_mul h3 hl2 (sq_nonneg _) hq0.le
      _ = 16 * u ^ 2 / a ^ 2 := by field_simp; ring
      _ ≤ σ := by
          rw [div_le_iff₀ (by positivity)]
          have : u ^ 2 ≤ u := by nlinarith
          nlinarith
  · have hb := one_add_mul_le_pow (a := -(u ^ 4)) (by linarith) N
    have e : (1 : ℝ) + -(u ^ 4) = 1 - u ^ 4 := by ring
    rw [e] at hb
    have h4 : (N : ℝ) * u ^ 4 ≤ δ := by
      have h5 : u * ((N : ℝ) + 1) ≤ δ := by rwa [le_div_iff₀ hN] at hu3
      have h6 : (N : ℝ) * u ^ 4 ≤ (N : ℝ) * u := mul_le_mul_of_nonneg_left hqu (by positivity)
      nlinarith
    linarith
  · have e : u ^ 4 * ((1 - (1 - u ^ 4) * a) / u ^ 4 - c) = 1 - (1 - u ^ 4) * a - u ^ 4 * c := by
      field_simp
    rw [e]
    have : η = 1 - 2 * a := by rw [ha]; ring
    nlinarith

theorem Q2_TruncationFrontierAndGuardImpossibility :
    Q2_TruncationFrontierAndGuardImpossibility_Spec := by
  refine ⟨?_, ?_⟩
  · intro c hc
    have hc1 : 0 < c - 1 := sub_pos.mpr hc
    refine ⟨?_, ?_, ?_⟩
    · intro r _
      rw [max_le_iff]
      constructor
      · rw [le_div_iff₀ (by linarith)]
        nlinarith [sq_nonneg (r - 1 - 2 * (c - 1))]
      · exact div_nonneg (sq_nonneg _) (by linarith)
    · intro n w ρ hw hsum hρ hmean V
      exact ⟨frontier_upper c hc w ρ hw hsum hρ hmean,
        scarf_le c V hc (Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _))⟩
    · intro V hV
      exact attain c V hc hV
  · intro σ c η δ N hσ hc hη hη1 hδ hδ1
    exact guard σ c η δ N hσ hc hη hη1 hδ hδ1

end HaloUnified.Wave3.Proofs.Q2
