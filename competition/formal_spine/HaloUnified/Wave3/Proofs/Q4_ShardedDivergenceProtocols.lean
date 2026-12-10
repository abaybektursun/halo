import HaloUnified.Wave3.Statements.Q4_ShardedDivergenceProtocols
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.LinearCombination
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.LinearAlgebra.FiniteDimensional.Defs

open HaloUnified.Wave3.Statements.Q4

namespace HaloUnified.Wave3.Proofs.Q4

theorem Zsum_pos {M : Nat} [NeZero M] (x : Fin M → ℝ) : 0 < Zsum x := by
  unfold Zsum
  exact Finset.sum_pos (fun i _ => Real.exp_pos _) ⟨0, Finset.mem_univ _⟩

theorem expProb_pos {M : Nat} [NeZero M] (x : Fin M → ℝ) (i : Fin M) : 0 < expProb x i :=
  div_pos (Real.exp_pos _) (Zsum_pos x)

theorem hasDerivAt_expProb {M : Nat} [NeZero M] (x : Fin M → ℝ) (i j : Fin M) :
    HasDerivAt (fun t => expProb (Function.update x j t) i)
      ((if i = j then expProb x j else 0) - expProb x i * expProb x j) (x j) := by
  have hZ : HasDerivAt (fun t => Zsum (Function.update x j t)) (Real.exp (x j)) (x j) := by
    have h : ∀ l ∈ (Finset.univ : Finset (Fin M)),
        HasDerivAt (fun t => Real.exp (Function.update x j t l))
          (if l = j then Real.exp (x j) else 0) (x j) := by
      intro l _
      by_cases hl : l = j
      · subst hl
        simpa using Real.hasDerivAt_exp (x l)
      · simpa [hl, Function.update_of_ne hl] using hasDerivAt_const (x j) (Real.exp (x l))
    have h2 := HasDerivAt.fun_sum h
    simpa [Zsum] using h2
  have hE : HasDerivAt (fun t => Real.exp (Function.update x j t i))
      (if i = j then Real.exp (x j) else 0) (x j) := by
    by_cases hl : i = j
    · subst hl
      simpa using Real.hasDerivAt_exp (x i)
    · simpa [hl, Function.update_of_ne hl] using hasDerivAt_const (x j) (Real.exp (x i))
  have hZne : Zsum (Function.update x j (x j)) ≠ 0 := by
    rw [Function.update_eq_self]; exact (Zsum_pos x).ne'
  have h := hE.div hZ hZne
  rw [Function.update_eq_self] at h hZne
  have hfun : (fun t => expProb (Function.update x j t) i) =
      (fun t => Real.exp (Function.update x j t i)) / (fun t => Zsum (Function.update x j t)) := by
    funext t; rfl
  rw [hfun]
  convert h using 1
  unfold expProb
  by_cases hl : i = j
  · subst hl
    simp only [ite_true]
    field_simp
  · simp only [hl, ite_false]
    field_simp
    ring

theorem sum_shard {M P : Nat} (shard : Fin M → Fin P) (g : Fin M → ℝ) :
    (∑ s : Fin P, ∑ i : Fin M, if shard i = s then g i else 0) = ∑ i : Fin M, g i := by
  rw [Finset.sum_comm]
  simp

theorem comp_term (f f' g : ℝ → ℝ) (g' a c : ℝ) (hg : HasDerivAt g g' a)
    (hf : HasDerivAt f (f' (g a)) (g a)) :
    HasDerivAt (fun t => c * f (g t)) (c * (f' (g a) * g')) a :=
  (hf.comp a hg).const_mul c

theorem comp_term2 (f f' g : ℝ → ℝ) (g' a c : ℝ) (hg : HasDerivAt g g' a) (hne : g a ≠ 0)
    (hf : HasDerivAt f (f' (c / g a)) (c / g a)) :
    HasDerivAt (fun t => g t * f (c / g t))
      (g' * f (c / g a) + g a * (f' (c / g a) * ((0 * g a - c * g') / g a ^ 2))) a := by
  have h1 : HasDerivAt (fun t => c / g t) ((0 * g a - c * g') / g a ^ 2) a :=
    (hasDerivAt_const a c).div hg hne
  exact hg.mul (hf.comp a h1)

theorem fDiv_dx {M : Nat} [NeZero M] (x y : Fin M → ℝ) (f f' : ℝ → ℝ)
    (hf : ∀ r : ℝ, 0 < r → HasDerivAt f (f' r) r) (j : Fin M) :
    HasDerivAt (fun t => fDiv f (Function.update x j t) y)
      (expProb x j * (f' (expProb x j / expProb y j) -
        ∑ i : Fin M, expProb x i * f' (expProb x i / expProb y i))) (x j) := by
  have hq : ∀ i, 0 < expProb y i := expProb_pos y
  have hp : ∀ i, 0 < expProb x i := expProb_pos x
  have hterm : ∀ i ∈ (Finset.univ : Finset (Fin M)),
      HasDerivAt (fun t => expProb y i *
        f (expProb (Function.update x j t) i / expProb y i))
        (f' (expProb x i / expProb y i) *
          ((if i = j then expProb x j else 0) - expProb x i * expProb x j)) (x j) := by
    intro i _
    have h1 : HasDerivAt (fun t => expProb (Function.update x j t) i / expProb y i)
        (((if i = j then expProb x j else 0) - expProb x i * expProb x j) / expProb y i) (x j) :=
      (hasDerivAt_expProb x i j).div_const (expProb y i)
    have h3 := comp_term f f' (fun t => expProb (Function.update x j t) i / expProb y i)
      _ (x j) (expProb y i) h1
      (by rw [Function.update_eq_self]; exact hf _ (div_pos (hp i) (hq i)))
    beta_reduce at h3
    rw [Function.update_eq_self] at h3
    convert h3 using 1
    field_simp [(hq i).ne']
  have hsum := HasDerivAt.fun_sum hterm
  have hfun : (fun t => fDiv f (Function.update x j t) y) =
      fun t => ∑ i : Fin M, expProb y i *
        f (expProb (Function.update x j t) i / expProb y i) := by
    funext t; rfl
  rw [hfun]
  convert hsum using 1
  simp only [mul_sub, Finset.sum_sub_distrib, mul_ite, mul_zero, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true, Finset.mul_sum]
  congr 1
  · ring
  · apply Finset.sum_congr rfl; intro i _; ring

theorem fDiv_dy {M : Nat} [NeZero M] (x y : Fin M → ℝ) (f f' : ℝ → ℝ)
    (hf : ∀ r : ℝ, 0 < r → HasDerivAt f (f' r) r) (j : Fin M) :
    HasDerivAt (fun t => fDiv f x (Function.update y j t))
      (expProb y j * (f (expProb x j / expProb y j) -
          expProb x j / expProb y j * f' (expProb x j / expProb y j) -
        ∑ i : Fin M, expProb y i * (f (expProb x i / expProb y i) -
          expProb x i / expProb y i * f' (expProb x i / expProb y i)))) (y j) := by
  have hq : ∀ i, 0 < expProb y i := expProb_pos y
  have hp : ∀ i, 0 < expProb x i := expProb_pos x
  have hterm : ∀ i ∈ (Finset.univ : Finset (Fin M)),
      HasDerivAt (fun t => expProb (Function.update y j t) i *
        f (expProb x i / expProb (Function.update y j t) i))
        ((f (expProb x i / expProb y i) -
            expProb x i / expProb y i * f' (expProb x i / expProb y i)) *
          ((if i = j then expProb y j else 0) - expProb y i * expProb y j)) (y j) := by
    intro i _
    have h0 := hasDerivAt_expProb y i j
    have h3 := comp_term2 f f' (fun t => expProb (Function.update y j t) i)
      _ (y j) (expProb x i) h0
      (by rw [Function.update_eq_self]; exact (hq i).ne')
      (by rw [Function.update_eq_self]; exact hf _ (div_pos (hp i) (hq i)))
    beta_reduce at h3
    rw [Function.update_eq_self] at h3
    convert h3 using 1
    field_simp [(hq i).ne']
    ring
  have hsum := HasDerivAt.fun_sum hterm
  have hfun : (fun t => fDiv f x (Function.update y j t)) =
      fun t => ∑ i : Fin M, expProb (Function.update y j t) i *
        f (expProb x i / expProb (Function.update y j t) i) := by
    funext t; rfl
  rw [hfun]
  convert hsum using 1
  have hrew : ∀ i : Fin M, (f (expProb x i / expProb y i) -
        expProb x i / expProb y i * f' (expProb x i / expProb y i)) *
        ((if i = j then expProb y j else 0) - expProb y i * expProb y j) =
      (if i = j then (f (expProb x i / expProb y i) -
        expProb x i / expProb y i * f' (expProb x i / expProb y i)) * expProb y j else 0) -
      expProb y j * (expProb y i * (f (expProb x i / expProb y i) -
        expProb x i / expProb y i * f' (expProb x i / expProb y i))) := by
    intro i
    split_ifs <;> ring
  simp only [hrew, Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
    ← Finset.mul_sum]
  ring

theorem Q4_UniversalTwoRoundFDivergence : Q4_UniversalTwoRoundFDivergence_Spec := by
  refine ⟨?_, ?_⟩
  · intro M P _ shard x y f f' hf ZpShard ZqShard p q r ApShard AqShard Ap Aq
    have hAp : Ap = ∑ i : Fin M, p i * f' (r i) := sum_shard shard _
    have hAq : Aq = ∑ i : Fin M, q i * (f (r i) - r i * f' (r i)) := sum_shard shard _
    have hq : ∀ i, 0 < q i := expProb_pos y
    have hqr : ∀ i, q i * r i = p i := fun i => by
      simp only [r]; field_simp [(hq i).ne']
    refine ⟨sum_shard shard _, sum_shard shard _, ?_, ?_, ?_⟩
    · rw [hAp, hAq, ← Finset.sum_add_distrib]
      unfold fDiv
      apply Finset.sum_congr rfl
      intro i _
      show q i * f (r i) = _
      rw [← hqr i]; ring
    · intro j
      rw [hAp]
      exact fDiv_dx x y f f' hf j
    · intro j
      rw [hAq]
      exact fDiv_dy x y f f' hf j
  · refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro a; cases a <;> exact ⟨rfl, rfl⟩
    · intro a b
      rcases a with _ | ⟨m1, s1⟩ <;> rcases b with _ | ⟨m2, s2⟩ <;> try rfl
      simp only [maxShiftMerge, max_comm m1 m2, add_comm]
    · intro a b c
      rcases a with _ | ⟨m1, s1⟩ <;> rcases b with _ | ⟨m2, s2⟩ <;>
        rcases c with _ | ⟨m3, s3⟩ <;> try rfl
      simp only [maxShiftMerge, Option.some.injEq, Prod.mk.injEq]
      refine ⟨max_assoc _ _ _, ?_⟩
      rw [max_assoc]
      simp only [add_mul, mul_assoc, ← Real.exp_add, sub_add_sub_cancel, add_assoc]
    · intro m1 m2
      exact ⟨Real.exp_pos _, by
        rw [Real.exp_le_one_iff]; linarith [le_max_left m1 m2]⟩
    · intro a b
      rcases a with _ | ⟨m1, s1⟩ <;> rcases b with _ | ⟨m2, s2⟩ <;>
        simp only [maxShiftMerge, maxShiftEval, zero_add, add_zero]
      simp only [add_mul, mul_assoc, ← Real.exp_add, sub_add_cancel]

theorem fiber_bound {R ns nt Ntot : Nat} [NeZero R] (m : Fin R → Nat)
    (J_round : ∀ r : Fin R, Matrix (Fin (m r)) (Fin nt) ℝ)
    (C : Matrix (Fin Ntot) (Sigma (fun r : Fin R => Fin (m r))) ℝ)
    (G : Matrix (Fin ns) (Fin Ntot) ℝ) :
    Module.finrank ℝ (LinearMap.range
      ((G * (C * (Matrix.of (fun (ra : Sigma (fun r : Fin R => Fin (m r))) j =>
        J_round ra.1 ra.2 j)))).mulVecLin.domRestrict
        (LinearMap.ker (J_round 0).mulVecLin))) ≤
      ∑ r ∈ Finset.univ.erase (0 : Fin R), m r := by
  classical
  set J_stack : Matrix (Sigma (fun r : Fin R => Fin (m r))) (Fin nt) ℝ :=
    Matrix.of (fun ra j => J_round ra.1 ra.2 j) with hJ
  let Idx := Sigma (fun r : {r : Fin R // r ≠ 0} => Fin (m r.1))
  let E : Matrix (Sigma (fun r : Fin R => Fin (m r))) Idx ℝ :=
    Matrix.of (fun ra sb => if ra = ⟨sb.1.1, sb.2⟩ then 1 else 0)
  let Jr : Matrix Idx (Fin nt) ℝ := Matrix.of (fun sb j => J_round sb.1.1 sb.2 j)
  have key : ∀ v : Fin nt → ℝ, (J_round 0).mulVec v = 0 →
      J_stack.mulVec v = E.mulVec (Jr.mulVec v) := by
    intro v hv
    funext ⟨r, a⟩
    by_cases hr : r = 0
    · subst hr
      have h0 : J_stack.mulVec v ⟨0, a⟩ = (J_round 0).mulVec v a := rfl
      rw [h0, hv]
      symm
      simp only [Matrix.mulVec, dotProduct, Pi.zero_apply]
      apply Finset.sum_eq_zero
      intro sb _
      have hne : ¬ ((⟨0, a⟩ : Sigma (fun r : Fin R => Fin (m r))) = ⟨sb.1.1, sb.2⟩) := by
        intro h
        exact sb.1.2 (congrArg Sigma.fst h).symm
      simp [E, hne]
    · have h1 : E.mulVec (Jr.mulVec v) ⟨r, a⟩ = Jr.mulVec v ⟨⟨r, hr⟩, a⟩ := by
        simp only [Matrix.mulVec, dotProduct]
        rw [Finset.sum_eq_single (⟨⟨r, hr⟩, a⟩ : Idx)]
        · simp [E]
        · intro sb _ hsb
          have hne : ¬ ((⟨r, a⟩ : Sigma (fun r : Fin R => Fin (m r))) = ⟨sb.1.1, sb.2⟩) := by
            intro h
            apply hsb
            obtain ⟨⟨r', hr'⟩, a'⟩ := sb
            simp only [Sigma.mk.injEq] at h
            obtain ⟨h1, h2⟩ := h
            subst h1
            simp at h2
            subst h2
            rfl
          simp [E, hne]
        · intro h; exact absurd (Finset.mem_univ _) h
      rw [h1]
      rfl
  have hle : LinearMap.range ((G * (C * J_stack)).mulVecLin.domRestrict
      (LinearMap.ker (J_round 0).mulVecLin)) ≤ LinearMap.range (G * (C * E)).mulVecLin := by
    rintro w ⟨⟨v, hv⟩, rfl⟩
    refine ⟨Jr.mulVec v, ?_⟩
    have hv' : (J_round 0).mulVec v = 0 := by simpa using hv
    simp only [LinearMap.domRestrict_apply, Matrix.mulVecLin_apply]
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
      ← Matrix.mulVec_mulVec, key v hv']
  calc Module.finrank ℝ _ ≤ Module.finrank ℝ (LinearMap.range (G * (C * E)).mulVecLin) :=
        Submodule.finrank_mono hle
    _ = (G * (C * E)).rank := rfl
    _ ≤ (C * E).rank := Matrix.rank_mul_le_right _ _
    _ ≤ Fintype.card Idx := Matrix.rank_le_card_width _
    _ = ∑ r ∈ Finset.univ.erase (0 : Fin R), m r := by
        simp only [Idx, Fintype.card_sigma, Fintype.card_fin]
        rw [← Finset.sum_subtype (Finset.univ.erase (0 : Fin R)) (by simp) (fun r => m r)]

theorem Q4_AbelsonAndMultiRoundRankLowerBound : Q4_AbelsonAndMultiRoundRankLowerBound_Spec := by
  refine ⟨?_, ?_, ?_⟩
  · intro k ns nt DA_s Φ DA_t
    calc (DA_s.transpose * Φ * DA_t).rank ≤ (DA_s.transpose * Φ).rank :=
          Matrix.rank_mul_le_left _ _
      _ ≤ Fintype.card (Fin k) := Matrix.rank_le_card_width _
      _ = k := Fintype.card_fin k
  · intro k ns nt J DA_s B S
    have hS : S = DA_s.transpose *
        (Matrix.of (fun (a : Fin k) (wj : Fin J × Fin nt) => B wj.1 a wj.2)) := by
      ext i wj
      simp [S, Matrix.mul_apply]
    rw [hS]
    calc _ ≤ (DA_s.transpose).rank := Matrix.rank_mul_le_left _ _
      _ ≤ Fintype.card (Fin k) := Matrix.rank_le_card_width _
      _ = k := Fintype.card_fin k
  · intro R ns nt Ntot _ m J_round C G J_stack H_st T
    refine ⟨?_, fiber_bound m J_round C G⟩
    calc H_st.rank ≤ (C * J_stack).rank := Matrix.rank_mul_le_right _ _
      _ ≤ J_stack.rank := Matrix.rank_mul_le_right _ _
      _ ≤ Fintype.card (Sigma (fun r : Fin R => Fin (m r))) := Matrix.rank_le_card_height _
      _ = ∑ r : Fin R, m r := by simp

theorem rank4 {ns nt : Nat} (R_s E_s : Matrix (Fin 2) (Fin (2 * ns)) ℝ)
    (R_t Y_t : Matrix (Fin 2) (Fin (2 * nt)) ℝ) :
    (R_s.transpose * Y_t + E_s.transpose * R_t).rank ≤ 4 := by
  rw [← Matrix.fromCols_mul_fromRows]
  calc _ ≤ (Matrix.fromCols R_s.transpose E_s.transpose).rank := Matrix.rank_mul_le_left _ _
    _ ≤ Fintype.card (Fin 2 ⊕ Fin 2) := Matrix.rank_le_card_width _
    _ = 4 := by simp

theorem hasDerivAt_logexp (σ : ℝ) :
    HasDerivAt (fun t => Real.log (Real.exp t + 1)) (Real.exp σ / (Real.exp σ + 1)) σ :=
  ((Real.hasDerivAt_exp σ).add_const 1).log (by positivity)

theorem hasDerivAt_L (σ : ℝ) :
    HasDerivAt (fun t => t + Real.log 2 - Real.log (Real.exp t + 1))
      (1 - Real.exp σ / (Real.exp σ + 1)) σ :=
  ((hasDerivAt_id σ).add_const (Real.log 2)).sub (hasDerivAt_logexp σ)

theorem hasDerivAt_jsdG (σ : ℝ) : HasDerivAt jsdG (jsdGp σ) σ := by
  have h := ((((Real.hasDerivAt_exp σ).mul (hasDerivAt_L σ)).add_const (Real.log 2)).sub
    (hasDerivAt_logexp σ)).const_mul (1 / 2 : ℝ)
  have hfun : jsdG = fun t => (1 / 2 : ℝ) * (Real.exp t * (t + Real.log 2 -
      Real.log (Real.exp t + 1)) + Real.log 2 - Real.log (Real.exp t + 1)) := by
    funext t; rfl
  rw [hfun]
  convert h using 1
  unfold jsdGp
  have : Real.exp σ + 1 ≠ 0 := by positivity
  field_simp
  ring

theorem hasDerivAt_jsdGp (σ : ℝ) : HasDerivAt jsdGp (jsdGpp σ) σ := by
  have h := ((Real.hasDerivAt_exp σ).const_mul (1 / 2 : ℝ)).mul (hasDerivAt_L σ)
  have hfun : jsdGp = fun t => (1 / 2 : ℝ) * Real.exp t * (t + Real.log 2 -
      Real.log (Real.exp t + 1)) := by
    funext t; rfl
  rw [hfun]
  convert h using 1
  unfold jsdGpp jsdGp
  have : Real.exp σ + 1 ≠ 0 := by positivity
  field_simp
  ring

theorem hasDerivAt_jsdH (u : ℝ) :
    HasDerivAt jsdH ((1 / 2 : ℝ) * (1 - Real.exp u / (Real.exp u + 1))) u :=
  (hasDerivAt_L u).const_mul (1 / 2 : ℝ)

theorem four_indep (c1 c2 c3 c4 : ℝ)
    (h1 : ∀ σ : ℝ, c1 * Real.exp σ + c3 * (-jsdGpp σ) + c4 * (jsdGpp σ - jsdGp σ) = 0)
    (h2 : ∀ σ : ℝ, c2 + c3 * (jsdGpp σ - jsdGp σ) +
      c4 * (2 * jsdGp σ - jsdG σ - jsdGpp σ) = 0) :
    c1 = 0 ∧ c2 = 0 ∧ c3 = 0 ∧ c4 = 0 := by
  have h3pos : (0 : ℝ) < 3 := by norm_num
  have h4 : Real.log (3 + 1) = 2 * Real.log 2 := by
    rw [show (3 : ℝ) + 1 = 2 ^ 2 by norm_num, Real.log_pow]; norm_num
  have h43 : Real.log (3⁻¹ + 1) = 2 * Real.log 2 - Real.log 3 := by
    rw [show (3 : ℝ)⁻¹ + 1 = 2 ^ 2 / 3 by norm_num, Real.log_div (by norm_num) (by norm_num),
      Real.log_pow]
    norm_num
  have hlt : Real.log 3 < 2 * Real.log 2 := by
    rw [← h4]; exact Real.log_lt_log h3pos (by norm_num)
  have hA := h1 0
  have hB := h1 (Real.log 3)
  have hC := h1 (-Real.log 3)
  simp only [jsdGpp, jsdGp] at hA hB hC
  rw [Real.exp_zero, show (1 : ℝ) + 1 = 2 by norm_num] at hA
  rw [Real.exp_log h3pos, h4] at hB
  rw [Real.exp_neg, Real.exp_log h3pos, h43] at hC
  have h3 : c3 * (2 * Real.log 2 - Real.log 3) = 0 := by
    linear_combination (2 / 3 : ℝ) * hB + 6 * hC - 4 * hA
  have hc3 : c3 = 0 := by
    rcases mul_eq_zero.mp h3 with h | h
    · exact h
    · linarith
  subst hc3
  have hc4 : c4 = 0 := by linear_combination 24 * hC - 8 * hA
  subst hc4
  have hc1 : c1 = 0 := by linear_combination hA
  have hD := h2 0
  simp only [zero_mul, add_zero] at hD
  exact ⟨hc1, hD, rfl, rfl⟩

theorem indep_shift {n : Nat} (d : Fin n → ℝ) (hd : Function.Injective d)
    (c : Fin n → ℝ) (c0 : ℝ)
    (h : ∀ s : ℝ, (∑ i : Fin n, c i * jsdH (d i - s)) + c0 = 0) :
    (∀ i : Fin n, c i = 0) ∧ c0 = 0 := by
  classical
  -- derivative identity
  have hder : ∀ s : ℝ, ∑ i : Fin n, c i / (Real.exp (d i - s) + 1) = 0 := by
    intro s
    have hterm : ∀ i ∈ (Finset.univ : Finset (Fin n)),
        HasDerivAt (fun t => c i * jsdH (d i - t))
          (c i * ((1 / 2 : ℝ) * (1 - Real.exp (d i - s) / (Real.exp (d i - s) + 1)) * (0 - 1)))
          s := by
      intro i _
      have hin : HasDerivAt (fun t => d i - t) (0 - 1) s :=
        (hasDerivAt_const s (d i)).sub (hasDerivAt_id s)
      exact ((hasDerivAt_jsdH (d i - s)).comp s hin).const_mul (c i)
    have hsum := (HasDerivAt.fun_sum hterm).add_const c0
    have hfun : (fun t => (∑ i : Fin n, c i * jsdH (d i - t)) + c0) = fun _ => (0 : ℝ) := by
      funext t; exact h t
    rw [hfun] at hsum
    have h0 := hsum.unique (hasDerivAt_const s (0 : ℝ))
    have hrew : ∀ i : Fin n, c i / (Real.exp (d i - s) + 1) =
        -2 * (c i * ((1 / 2 : ℝ) * (1 - Real.exp (d i - s) / (Real.exp (d i - s) + 1)) *
          (0 - 1))) := by
      intro i
      have : Real.exp (d i - s) + 1 ≠ 0 := by positivity
      field_simp
      ring
    simp only [hrew, ← Finset.mul_sum, h0, mul_zero]
  -- polynomial identity
  let b : Fin n → ℝ := fun i => Real.exp (d i)
  have hbpos : ∀ i, 0 < b i := fun i => Real.exp_pos _
  let P : Polynomial ℝ := ∑ i : Fin n, Polynomial.C (c i) *
    ∏ j ∈ Finset.univ.erase i, (Polynomial.C (b j) * Polynomial.X + 1)
  have heval : ∀ τ : ℝ, P.eval τ = ∑ i : Fin n, c i *
      ∏ j ∈ Finset.univ.erase i, (b j * τ + 1) := by
    intro τ
    simp [P, Polynomial.eval_finsetSum, Polynomial.eval_prod]
  have hroot : ∀ τ : ℝ, 0 < τ → P.eval τ = 0 := by
    intro τ hτ
    have hs := hder (-Real.log τ)
    have hexp : ∀ i : Fin n, Real.exp (d i - -Real.log τ) = b i * τ := by
      intro i
      rw [sub_neg_eq_add, Real.exp_add, Real.exp_log hτ]
    simp only [hexp] at hs
    rw [heval]
    have hne : ∀ i : Fin n, b i * τ + 1 ≠ 0 := fun i => by
      have := mul_pos (hbpos i) hτ
      linarith
    have : ∑ i : Fin n, c i * ∏ j ∈ Finset.univ.erase i, (b j * τ + 1) =
        (∏ j : Fin n, (b j * τ + 1)) * ∑ i : Fin n, c i / (b i * τ + 1) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      rw [← Finset.mul_prod_erase Finset.univ (fun j => b j * τ + 1) (Finset.mem_univ i)]
      generalize ∏ j ∈ Finset.univ.erase i, (b j * τ + 1) = Q
      have hne' := hne i
      field_simp
    rw [this, hs, mul_zero]
  have hP : P = 0 := by
    apply Polynomial.eq_zero_of_infinite_isRoot
    exact Set.Infinite.mono (fun τ hτ => hroot τ hτ) (Set.Ioi_infinite (0 : ℝ))
  have hc : ∀ k : Fin n, c k = 0 := by
    intro k
    have hk := heval (-1 / b k)
    rw [hP, Polynomial.eval_zero] at hk
    rw [Finset.sum_eq_single k] at hk
    · rcases mul_eq_zero.mp hk.symm with h' | h'
      · exact h'
      · exfalso
        rw [Finset.prod_eq_zero_iff] at h'
        obtain ⟨j, hj, hj0⟩ := h'
        have hjk : j ≠ k := Finset.ne_of_mem_erase hj
        have hbk : b k ≠ 0 := (hbpos k).ne'
        have : b j = b k := by
          field_simp at hj0
          linarith
        exact hjk (hd (Real.exp_injective this))
    · intro i _ hik
      have : ∏ j ∈ Finset.univ.erase i, (b j * (-1 / b k) + 1) = 0 := by
        apply Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨Ne.symm hik, Finset.mem_univ k⟩)
        have hbk : b k ≠ 0 := (hbpos k).ne'
        field_simp
        ring
      rw [this, mul_zero]
    · intro hk'; exact absurd (Finset.mem_univ k) hk'
  refine ⟨hc, ?_⟩
  have h0 := h 0
  simpa [hc] using h0

theorem full_rank {n : Nat} (d : Fin n → ℝ) (hd : Function.Injective d) :
    ∃ s : Fin n → ℝ, (Matrix.of (fun i j : Fin n => jsdH (d i - s j))).rank = n := by
  classical
  let v : ℝ → (Fin n → ℝ) := fun s i => jsdH (d i - s)
  have hspan : Submodule.span ℝ (Set.range v) = ⊤ := by
    by_contra hne
    obtain ⟨φ, hφ, hle⟩ := Submodule.exists_le_ker_of_lt_top _ (lt_top_iff_ne_top.mpr hne)
    apply hφ
    have hc := (indep_shift d hd (fun i => φ (fun j => if i = j then 1 else 0)) 0 (by
      intro s
      have hmem : v s ∈ LinearMap.ker φ := hle (Submodule.subset_span ⟨s, rfl⟩)
      rw [LinearMap.mem_ker, LinearMap.pi_apply_eq_sum_univ] at hmem
      rw [add_zero]
      refine Eq.trans ?_ hmem
      apply Finset.sum_congr rfl
      intro i _
      exact mul_comm (G := ℝ) _ _)).1
    apply LinearMap.ext
    intro w
    rw [LinearMap.pi_apply_eq_sum_univ]
    simp [hc]
  obtain ⟨b, hb, hbspan, hli⟩ := exists_linearIndependent ℝ (Set.range v)
  rw [hspan] at hbspan
  let B : Module.Basis b ℝ (Fin n → ℝ) := Module.Basis.mk hli (by
    rw [Subtype.range_coe, hbspan])
  have : Fintype b := FiniteDimensional.fintypeBasisIndex B
  have hcard : Fintype.card b = n := by
    rw [← Module.finrank_eq_card_basis B, Module.finrank_fin_fun]
  let e : b ≃ Fin n := Fintype.equivFinOfCardEq hcard
  have hch : ∀ j : Fin n, ∃ s : ℝ, v s = (e.symm j : Fin n → ℝ) := fun j => hb (e.symm j).2
  choose s hs using hch
  refine ⟨s, ?_⟩
  have hrow : LinearIndependent ℝ
      (Matrix.of (fun i j : Fin n => jsdH (d i - s j))).transpose.row := by
    have h2 : LinearIndependent ℝ (fun j : Fin n => (e.symm j : Fin n → ℝ)) :=
      hli.comp e.symm e.symm.injective
    convert h2 using 1
    funext j
    rw [← hs j]
    rfl
  have := hrow.rank_matrix
  rw [Matrix.rank_transpose, Fintype.card_fin] at this
  exact this

theorem Q4_PointwiseRankFourAndStackedSeparation :
    Q4_PointwiseRankFourAndStackedSeparation_Spec := by
  refine ⟨?_, ⟨?_, ?_⟩, ?_⟩
  · intro ns nt R_s E_s R_t Y_t
    exact rank4 R_s E_s R_t Y_t
  · intro σ
    exact ⟨hasDerivAt_jsdG σ, hasDerivAt_jsdGp σ⟩
  · intro c1 c2 c3 c4 h1 h2
    exact four_indep c1 c2 c3 c4 h1 h2
  · intro n d hd
    exact ⟨fun c c0 h => indep_shift d hd c c0 h, full_rank d hd⟩

end HaloUnified.Wave3.Proofs.Q4
