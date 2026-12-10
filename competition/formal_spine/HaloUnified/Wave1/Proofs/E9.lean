import HaloUnified.Wave1.Statements.E9

open scoped BigOperators Topology
open HaloUnified.Wave1.Core.E9 HaloUnified.Wave1.Statements.E9

namespace HaloUnified.Wave1.Proofs.E9

private lemma sum_prob_eq_one_at {Ω E : Type*} [Fintype Ω] [TopologicalSpace E]
    {p : E → Ω → ℝ} {θ : E} (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    ∑ ω : Ω, p θ ω = 1 :=
  hsum.self_of_nhds

private lemma score_mul_prob {Ω E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} {θ : E} {ω : Ω}
    (hpos : 0 < p θ ω) (hdiff : DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    p θ ω • scoreFn p θ ω = fderiv ℝ (fun θ' => p θ' ω) θ := by
  have hne : p θ ω ≠ 0 := ne_of_gt hpos
  have hlog : HasFDerivAt (fun θ' => Real.log (p θ' ω))
      ((p θ ω)⁻¹ • fderiv ℝ (fun θ' => p θ' ω) θ) θ :=
    hdiff.hasFDerivAt.log hne
  unfold scoreFn
  rw [hlog.fderiv, smul_smul, mul_inv_cancel₀ hne, one_smul]

private lemma expected_score_eq_zero {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1) :
    ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := by
  have h1 : (∑ ω : Ω, p θ ω • scoreFn p θ ω) = ∑ ω : Ω, fderiv ℝ (fun θ' => p θ' ω) θ :=
    Finset.sum_congr rfl fun ω _ => score_mul_prob (hpos ω) (hdiff ω)
  rw [h1]
  have hf : HasFDerivAt (fun θ' => ∑ ω : Ω, p θ' ω)
      (∑ ω : Ω, fderiv ℝ (fun θ' => p θ' ω) θ) θ :=
    HasFDerivAt.fun_sum fun ω _ => (hdiff ω).hasFDerivAt
  rw [← hf.fderiv]
  have hconst : fderiv ℝ (fun θ' => ∑ ω : Ω, p θ' ω) θ = fderiv ℝ (fun _ : E => (1 : ℝ)) θ :=
    Filter.EventuallyEq.fderiv_eq hsum
  rw [hconst, fderiv_const_apply]

private lemma expectedVal_hasFDerivAt {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} (f : Ω → ℝ) {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    HasFDerivAt (fun θ' => expectedVal (p θ') f)
      (∑ ω : Ω, (p θ ω * f ω) • scoreFn p θ ω) θ := by
  unfold expectedVal
  have hterm : ∀ ω : Ω, HasFDerivAt (fun θ' => p θ' ω * f ω)
      ((p θ ω * f ω) • scoreFn p θ ω) θ := by
    intro ω
    have hmul := (hdiff ω).hasFDerivAt.mul_const (f ω)
    have heq : f ω • fderiv ℝ (fun θ' => p θ' ω) θ = (p θ ω * f ω) • scoreFn p θ ω := by
      rw [← score_mul_prob (hpos ω) (hdiff ω), smul_smul, mul_comm]
    simpa [heq] using hmul
  exact HasFDerivAt.fun_sum fun ω _ => hterm ω

private lemma expectedVal_fderiv {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : E → Ω → ℝ} (f : Ω → ℝ) {θ : E}
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    ∑ ω : Ω, (p θ ω * f ω) • scoreFn p θ ω = fderiv ℝ (fun θ' => expectedVal (p θ') f) θ :=
  (expectedVal_hasFDerivAt f hpos hdiff).fderiv.symm

private lemma sum_rolloutProb_eq_one {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hsum : ∑ ω : Ω, q ω = 1) :
    ∑ τ : Fin G → Ω, rolloutProb q τ = 1 := by
  unfold rolloutProb
  rw [← Fintype.prod_sum]
  simp [hsum]

/-- Splitting a product sum over `Fin G → Ω` at coordinate `g`. -/
private lemma sum_split_at {Ω M : Type*} [Fintype Ω] [AddCommMonoid M] {G : ℕ}
    (g : Fin G) (F : (Fin G → Ω) → M) :
    ∑ τ : Fin G → Ω, F τ =
      ∑ ω : Ω, ∑ τ' : ({j : Fin G // j ≠ g} → Ω),
        F ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) := by
  rw [← Fintype.sum_prod_type']
  exact Fintype.sum_equiv (Equiv.piSplitAt g (fun _ : Fin G => Ω))
    F (fun p => F ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm p))
    (fun τ => congrArg F ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm_apply_apply τ).symm)

private lemma piSplitAt_symm_apply_self {Ω : Type*} {G : ℕ} (g : Fin G)
    (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω) :
    (Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ') g = ω := by
  simp [Equiv.piSplitAt]

private lemma piSplitAt_symm_apply_ne {Ω : Type*} {G : ℕ} (g : Fin G)
    (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω) {j : Fin G} (hj : j ≠ g) :
    (Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ') j = τ' ⟨j, hj⟩ := by
  simp [Equiv.piSplitAt, hj]

private lemma rolloutProb_split_at {Ω : Type*} {G : ℕ} (q : Ω → ℝ) (g : Fin G)
    (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω) :
    rolloutProb q ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ')) =
      q ω * ∏ j : {j : Fin G // j ≠ g}, q (τ' j) := by
  unfold rolloutProb
  rw [← Finset.mul_prod_erase Finset.univ (fun j => q ((Equiv.piSplitAt g (fun _ : Fin G => Ω)).symm (ω, τ') j)) (Finset.mem_univ g)]
  rw [piSplitAt_symm_apply_self]
  congr 1
  refine Finset.prod_bij (fun j hj => ⟨j, (Finset.mem_erase.mp hj).1⟩)
    (fun _ _ => Finset.mem_univ _)
    (fun a₁ _ a₂ _ h => congrArg Subtype.val h)
    (fun b _ => ⟨b.1, Finset.mem_erase.mpr ⟨b.2, Finset.mem_univ _⟩, rfl⟩)
    (fun j hj => ?_)
  rw [piSplitAt_symm_apply_ne g ω τ' (Finset.mem_erase.mp hj).1]

/-- Key U-statistic factorization lemma: if `α` does not depend on coordinate `g`,
the `G`-rollout expectation of `α(τ) • v(τ g)` factors as `E[α] • E[v]`. -/
private lemma factor_excl_expectation {Ω V : Type*} [Fintype Ω]
    [AddCommGroup V] [Module ℝ V] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1)
    (g : Fin G) (α : (Fin G → Ω) → ℝ)
    (hα : ∀ τ₁ τ₂, (∀ j ≠ g, τ₁ j = τ₂ j) → α τ₁ = α τ₂)
    (v : Ω → V) :
    ∑ τ : Fin G → Ω, rolloutProb q τ • (α τ • v (τ g)) =
      (∑ τ : Fin G → Ω, rolloutProb q τ * α τ) • (∑ ω : Ω, q ω • v ω) := by
  -- Pick a dummy ω₀ from Ω (if Ω is empty, both sums are 0 via hq contradiction)
  by_cases hne : Nonempty Ω
  · obtain ⟨ω₀⟩ := hne
    let e := Equiv.piSplitAt g (fun _ : Fin G => Ω)
    have hα_const : ∀ (ω : Ω) (τ' : {j : Fin G // j ≠ g} → Ω),
        α (e.symm (ω, τ')) = α (e.symm (ω₀, τ')) := by
      intro ω τ'
      apply hα
      intro j hj
      rw [piSplitAt_symm_apply_ne g ω τ' hj, piSplitAt_symm_apply_ne g ω₀ τ' hj]
    -- Expand LHS
    rw [sum_split_at g (fun τ => rolloutProb q τ • (α τ • v (τ g)))]
    have hLHS : (∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
        rolloutProb q (e.symm (ω, τ')) • (α (e.symm (ω, τ')) • v (e.symm (ω, τ') g))) =
        (∑ τ' : {j : Fin G // j ≠ g} → Ω,
          (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) •
        (∑ ω : Ω, q ω • v ω) := by
      calc ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
            rolloutProb q (e.symm (ω, τ')) • (α (e.symm (ω, τ')) • v (e.symm (ω, τ') g))
          = ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              ((∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) • (q ω • v ω) := by
              refine Finset.sum_congr rfl fun ω _ => Finset.sum_congr rfl fun τ' _ => ?_
              rw [rolloutProb_split_at, piSplitAt_symm_apply_self, hα_const ω τ', smul_smul, smul_smul]
              congr 1; ring
        _ = ∑ ω : Ω, (∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) • (q ω • v ω) := by
              refine Finset.sum_congr rfl fun ω _ => ?_
              rw [Finset.sum_smul]
        _ = (∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ'))) •
            (∑ ω : Ω, q ω • v ω) := by
              rw [← Finset.smul_sum]
    -- Expand scalar expectation factor
    have hScalar : (∑ τ : Fin G → Ω, rolloutProb q τ * α τ) =
        ∑ τ' : {j : Fin G // j ≠ g} → Ω,
          (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
      rw [sum_split_at g (fun τ => rolloutProb q τ * α τ)]
      calc ∑ ω : Ω, ∑ τ' : {j : Fin G // j ≠ g} → Ω,
            rolloutProb q (e.symm (ω, τ')) * α (e.symm (ω, τ'))
          = ∑ ω : Ω, q ω * ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
              refine Finset.sum_congr rfl fun ω _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun τ' _ => ?_
              rw [rolloutProb_split_at, hα_const ω τ', mul_assoc]
        _ = (∑ ω : Ω, q ω) * ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
              rw [← Finset.sum_mul]
        _ = ∑ τ' : {j : Fin G // j ≠ g} → Ω,
              (∏ j : {j : Fin G // j ≠ g}, q (τ' j)) * α (e.symm (ω₀, τ')) := by
              rw [hq, one_mul]
    rw [hLHS, hScalar]
  · exfalso
    have : IsEmpty Ω := not_nonempty_iff.mp hne
    simp at hq

private lemma looMean_excl {Ω : Type*} {G : ℕ} (f : Ω → ℝ) (g : Fin G) :
    ∀ τ₁ τ₂ : Fin G → Ω, (∀ j ≠ g, τ₁ j = τ₂ j) → looMean f g τ₁ = looMean f g τ₂ := by
  intro τ₁ τ₂ h
  unfold looMean
  congr 1
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [h j (Finset.mem_erase.mp hj).1]

private lemma expected_coord {Ω : Type*} [Fintype Ω] {G : ℕ}
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (f : Ω → ℝ) (j : Fin G) :
    ∑ τ : Fin G → Ω, rolloutProb q τ * f (τ j) = expectedVal q f := by
  have hfac := factor_excl_expectation (V := ℝ) q hq j (fun _ => (1 : ℝ))
    (fun _ _ _ => rfl) f
  simp only [smul_eq_mul, mul_one, one_mul] at hfac
  rw [hfac, sum_rolloutProb_eq_one q hq, one_mul]
  rfl

private lemma expected_looMean {Ω : Type*} [Fintype Ω] {G : ℕ} (hG : 2 ≤ G)
    (q : Ω → ℝ) (hq : ∑ ω : Ω, q ω = 1) (f : Ω → ℝ) (g : Fin G) :
    ∑ τ : Fin G → Ω, rolloutProb q τ * looMean f g τ = expectedVal q f := by
  have hGm1 : ((G : ℝ) - 1) ≠ 0 := by
    have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  unfold looMean
  calc ∑ τ : Fin G → Ω, rolloutProb q τ * ((1 / ((G : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g, f (τ j))
      = (1 / ((G : ℝ) - 1)) * ∑ τ : Fin G → Ω, ∑ j ∈ Finset.univ.erase g, rolloutProb q τ * f (τ j) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun τ _ => ?_
          rw [← mul_assoc, mul_comm (rolloutProb q τ), mul_assoc, Finset.mul_sum]
    _ = (1 / ((G : ℝ) - 1)) * ∑ j ∈ Finset.univ.erase g, ∑ τ : Fin G → Ω, rolloutProb q τ * f (τ j) := by
          rw [Finset.sum_comm]
    _ = (1 / ((G : ℝ) - 1)) * ∑ _j ∈ Finset.univ.erase g, expectedVal q f := by
          congr 1
          refine Finset.sum_congr rfl fun j _ => expected_coord q hq f j
    _ = (1 / ((G : ℝ) - 1)) * (((Finset.univ.erase g).card : ℝ) * expectedVal q f) := by
          rw [Finset.sum_const, nsmul_eq_mul]
    _ = expectedVal q f := by
          have hcard : ((Finset.univ.erase g).card : ℝ) = (G : ℝ) - 1 := by
            rw [Finset.card_erase_of_mem (Finset.mem_univ g), Finset.card_univ, Fintype.card_fin]
            have h1 : 1 ≤ G := by omega
            simp [Nat.cast_sub h1]
          rw [hcard, ← mul_assoc, one_div, inv_mul_cancel₀ hGm1, one_mul]

/-- Per-rollout expectation for Theorem LP advantage. -/
private lemma expected_single_rollout_LP {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E] {G : ℕ} (hG : 2 ≤ G)
    (p : E → Ω → ℝ) (R L : Ω → ℝ) (b : Fin G → (Fin G → Ω) → ℝ)
    (β ℓ₀ ℓ₁ : ℝ) (θ : E) (g : Fin G)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ)
    (hsum : ∀ᶠ θ' in 𝓝 θ, ∑ ω : Ω, p θ' ω = 1)
    (hb : IsExclMeasurable b) :
    ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (theoremLPAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) =
      (1 - β * ℓ₁ * expectedVal (p θ) L) • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ -
      (β * (ℓ₀ + ℓ₁ * expectedVal (p θ) R)) • fderiv ℝ (fun θ' => expectedVal (p θ') L) θ := by
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hdR : ∑ ω : Ω, p θ ω • (R ω • scoreFn p θ ω) = fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [← expectedVal_fderiv R hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  have hdL : ∑ ω : Ω, p θ ω • (L ω • scoreFn p θ ω) = fderiv ℝ (fun θ' => expectedVal (p θ') L) θ := by
    rw [← expectedVal_fderiv L hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  -- Split theoremLPAdvantage into 4 terms: (i) - (ii) - (iii) + (iv)
  have hdecomp : ∀ τ : Fin G → Ω,
      rolloutProb (p θ) τ • (theoremLPAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) =
      rolloutProb (p θ) τ • ((1 - β * ℓ₁ * looMean L g τ) • (R (τ g) • scoreFn p θ (τ g))) -
      rolloutProb (p θ) τ • (((1 - β * ℓ₁ * looMean L g τ) * b g τ) • scoreFn p θ (τ g)) -
      rolloutProb (p θ) τ • ((β * (ℓ₀ + ℓ₁ * looMean R g τ)) • (L (τ g) • scoreFn p θ (τ g))) +
      rolloutProb (p θ) τ • ((β * (ℓ₀ + ℓ₁ * looMean R g τ) * looMean L g τ) • scoreFn p θ (τ g)) := by
    intro τ
    ext x
    unfold theoremLPAdvantage
    simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul, Pi.sub_apply, Pi.add_apply,
      Pi.smul_apply, smul_eq_mul]
    ring
  simp_rw [hdecomp, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  -- Evaluate each of the 4 sums via factor_excl_expectation
  have hT1 : ∑ τ : Fin G → Ω,
      rolloutProb (p θ) τ • ((1 - β * ℓ₁ * looMean L g τ) • (R (τ g) • scoreFn p θ (τ g))) =
      (1 - β * ℓ₁ * expectedVal (p θ) L) • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [factor_excl_expectation (p θ) hq g (fun τ => 1 - β * ℓ₁ * looMean L g τ)
      (fun τ₁ τ₂ h => by rw [looMean_excl L g τ₁ τ₂ h]) (fun ω => R ω • scoreFn p θ ω)]
    rw [hdR]
    congr 1
    simp_rw [mul_sub, mul_one, Finset.sum_sub_distrib, sum_rolloutProb_eq_one (p θ) hq]
    have hmul : ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * (β * ℓ₁ * looMean L g τ) =
        β * ℓ₁ * expectedVal (p θ) L := by
      calc ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * (β * ℓ₁ * looMean L g τ)
          = β * ℓ₁ * ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * looMean L g τ := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun τ _ => by ring
        _ = β * ℓ₁ * expectedVal (p θ) L := by rw [expected_looMean hG (p θ) hq L g]
    rw [hmul]
  have hT2 : ∑ τ : Fin G → Ω,
      rolloutProb (p θ) τ • (((1 - β * ℓ₁ * looMean L g τ) * b g τ) • scoreFn p θ (τ g)) = 0 := by
    rw [factor_excl_expectation (p θ) hq g (fun τ => (1 - β * ℓ₁ * looMean L g τ) * b g τ)
      (fun τ₁ τ₂ h => by rw [looMean_excl L g τ₁ τ₂ h, hb g τ₁ τ₂ h]) (scoreFn p θ)]
    rw [hS0, smul_zero]
  have hT3 : ∑ τ : Fin G → Ω,
      rolloutProb (p θ) τ • ((β * (ℓ₀ + ℓ₁ * looMean R g τ)) • (L (τ g) • scoreFn p θ (τ g))) =
      (β * (ℓ₀ + ℓ₁ * expectedVal (p θ) R)) • fderiv ℝ (fun θ' => expectedVal (p θ') L) θ := by
    rw [factor_excl_expectation (p θ) hq g (fun τ => β * (ℓ₀ + ℓ₁ * looMean R g τ))
      (fun τ₁ τ₂ h => by rw [looMean_excl R g τ₁ τ₂ h]) (fun ω => L ω • scoreFn p θ ω)]
    rw [hdL]
    congr 1
    have hmul : ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * (β * (ℓ₀ + ℓ₁ * looMean R g τ)) =
        β * (ℓ₀ + ℓ₁ * expectedVal (p θ) R) := by
      calc ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * (β * (ℓ₀ + ℓ₁ * looMean R g τ))
          = (β * ℓ₀) * (∑ τ : Fin G → Ω, rolloutProb (p θ) τ) +
            (β * ℓ₁) * (∑ τ : Fin G → Ω, rolloutProb (p θ) τ * looMean R g τ) := by
              rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun τ _ => by ring
        _ = (β * ℓ₀) * 1 + (β * ℓ₁) * expectedVal (p θ) R := by
              rw [sum_rolloutProb_eq_one (p θ) hq, expected_looMean hG (p θ) hq R g]
        _ = β * (ℓ₀ + ℓ₁ * expectedVal (p θ) R) := by ring
    rw [hmul]
  have hT4 : ∑ τ : Fin G → Ω,
      rolloutProb (p θ) τ • ((β * (ℓ₀ + ℓ₁ * looMean R g τ) * looMean L g τ) • scoreFn p θ (τ g)) = 0 := by
    rw [factor_excl_expectation (p θ) hq g
      (fun τ => β * (ℓ₀ + ℓ₁ * looMean R g τ) * looMean L g τ)
      (fun τ₁ τ₂ h => by rw [looMean_excl R g τ₁ τ₂ h, looMean_excl L g τ₁ τ₂ h]) (scoreFn p θ)]
    rw [hS0, smul_zero]
  rw [hT1, hT2, hT3, hT4, sub_zero, add_zero]

private lemma objectiveU_fderiv {Ω E : Type*} [Fintype Ω]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p : E → Ω → ℝ) (R L : Ω → ℝ) (β ℓ₀ ℓ₁ : ℝ) (θ : E)
    (hpos : ∀ ω, 0 < p θ ω)
    (hdiff : ∀ ω, DifferentiableAt ℝ (fun θ' => p θ' ω) θ) :
    fderiv ℝ (objectiveU p R L β ℓ₀ ℓ₁) θ =
      (1 - β * ℓ₁ * expectedVal (p θ) L) • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ -
      (β * (ℓ₀ + ℓ₁ * expectedVal (p θ) R)) • fderiv ℝ (fun θ' => expectedVal (p θ') L) θ := by
  have hJ : HasFDerivAt (fun θ' => expectedVal (p θ') R)
      (fderiv ℝ (fun θ' => expectedVal (p θ') R) θ) θ :=
    (expectedVal_hasFDerivAt R hpos hdiff).differentiableAt.hasFDerivAt
  have hL : HasFDerivAt (fun θ' => expectedVal (p θ') L)
      (fderiv ℝ (fun θ' => expectedVal (p θ') L) θ) θ :=
    (expectedVal_hasFDerivAt L hpos hdiff).differentiableAt.hasFDerivAt
  have hlin : HasFDerivAt (fun θ' => β * (ℓ₀ + ℓ₁ * expectedVal (p θ') R))
      ((β * ℓ₁) • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ) θ := by
    have h1 := ((hJ.const_mul ℓ₁).const_add ℓ₀).const_mul β
    simpa [smul_smul] using h1
  have hprod := hlin.mul hL
  have hU : HasFDerivAt (objectiveU p R L β ℓ₀ ℓ₁)
      (fderiv ℝ (fun θ' => expectedVal (p θ') R) θ -
        ((β * (ℓ₀ + ℓ₁ * expectedVal (p θ) R)) • fderiv ℝ (fun θ' => expectedVal (p θ') L) θ +
          expectedVal (p θ) L • ((β * ℓ₁) • fderiv ℝ (fun θ' => expectedVal (p θ') R) θ))) θ :=
    hJ.sub hprod
  rw [hU.fderiv]
  ext x
  simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul,
    Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- Proof of THM-E9 Theorem LP. -/
theorem E9_TheoremLP : E9_TheoremLP_Spec := by
  intro Ω E _ _ _ G hG p R L b β ℓ₀ ℓ₁ θ hpos hdiff hsum hb
  have hGne : (G : ℝ) ≠ 0 := by
    have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  unfold expectedGroupGrad
  calc ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G,
          theoremLPAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g))
      = ((1 : ℝ) / G) • ∑ g : Fin G, ∑ τ : Fin G → Ω,
          rolloutProb (p θ) τ • (theoremLPAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) := by
          have h1 : ∀ τ : Fin G → Ω,
              rolloutProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G,
                theoremLPAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) =
              ((1 : ℝ) / G) • ∑ g : Fin G,
                rolloutProb (p θ) τ • (theoremLPAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) := by
            intro τ
            rw [smul_comm, Finset.smul_sum]
          simp_rw [h1]
          rw [← Finset.smul_sum, Finset.sum_comm]
    _ = ((1 : ℝ) / G) • ∑ _g : Fin G, fderiv ℝ (objectiveU p R L β ℓ₀ ℓ₁) θ := by
          congr 1
          refine Finset.sum_congr rfl fun g _ => ?_
          rw [expected_single_rollout_LP hG p R L b β ℓ₀ ℓ₁ θ g hpos hdiff hsum hb,
              objectiveU_fderiv p R L β ℓ₀ ℓ₁ θ hpos hdiff]
    _ = fderiv ℝ (objectiveU p R L β ℓ₀ ℓ₁) θ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
              smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]

/-- Proof of THM-E9 Corollary 2 (exact expectation of naive length advantage). -/
theorem E9_NaiveFieldExpectation : E9_NaiveFieldExpectation_Spec := by
  intro Ω E _ _ _ G hG p R L b β ℓ₀ ℓ₁ θ hpos hdiff hsum hb
  have hGne : (G : ℝ) ≠ 0 := by
    have : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hq : ∑ ω : Ω, p θ ω = 1 := sum_prob_eq_one_at hsum
  have hS0 : ∑ ω : Ω, p θ ω • scoreFn p θ ω = 0 := expected_score_eq_zero hpos hdiff hsum
  have hdR : ∑ ω : Ω, p θ ω • (R ω • scoreFn p θ ω) = fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
    rw [← expectedVal_fderiv R hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  have hdL : ∑ ω : Ω, p θ ω • (L ω • scoreFn p θ ω) = fderiv ℝ (fun θ' => expectedVal (p θ') L) θ := by
    rw [← expectedVal_fderiv L hpos hdiff]
    refine Finset.sum_congr rfl fun ω _ => by rw [smul_smul]
  have hsingle : ∀ g : Fin G,
      ∑ τ : Fin G → Ω, rolloutProb (p θ) τ •
        (naiveLengthAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) =
      naiveOneForm (fun θ' => expectedVal (p θ') R) (fun θ' => expectedVal (p θ') L) β ℓ₀ ℓ₁ θ := by
    intro g
    have hdecomp : ∀ τ : Fin G → Ω,
        rolloutProb (p θ) τ • (naiveLengthAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) =
        rolloutProb (p θ) τ • ((1 : ℝ) • (R (τ g) • scoreFn p θ (τ g))) -
        rolloutProb (p θ) τ • (b g τ • scoreFn p θ (τ g)) -
        rolloutProb (p θ) τ • ((β * (ℓ₀ + ℓ₁ * looMean R g τ)) • (L (τ g) • scoreFn p θ (τ g))) +
        rolloutProb (p θ) τ • ((β * (ℓ₀ + ℓ₁ * looMean R g τ) * looMean L g τ) • scoreFn p θ (τ g)) := by
      intro τ
      ext x
      unfold naiveLengthAdvantage
      simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul,
        Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring
    simp_rw [hdecomp, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have hT1 : ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • ((1 : ℝ) • (R (τ g) • scoreFn p θ (τ g))) =
        fderiv ℝ (fun θ' => expectedVal (p θ') R) θ := by
      rw [factor_excl_expectation (p θ) hq g (fun _ => (1 : ℝ)) (fun _ _ _ => rfl)
          (fun ω => R ω • scoreFn p θ ω)]
      simp only [mul_one, sum_rolloutProb_eq_one (p θ) hq, one_smul, hdR]
    have hT2 : ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (b g τ • scoreFn p θ (τ g)) = 0 := by
      rw [factor_excl_expectation (p θ) hq g (b g) (hb g) (scoreFn p θ), hS0, smul_zero]
    have hT3 : ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • ((β * (ℓ₀ + ℓ₁ * looMean R g τ)) • (L (τ g) • scoreFn p θ (τ g))) =
        (β * (ℓ₀ + ℓ₁ * expectedVal (p θ) R)) • fderiv ℝ (fun θ' => expectedVal (p θ') L) θ := by
      rw [factor_excl_expectation (p θ) hq g (fun τ => β * (ℓ₀ + ℓ₁ * looMean R g τ))
          (fun τ₁ τ₂ h => by rw [looMean_excl R g τ₁ τ₂ h]) (fun ω => L ω • scoreFn p θ ω), hdL]
      congr 1
      calc ∑ τ : Fin G → Ω, rolloutProb (p θ) τ * (β * (ℓ₀ + ℓ₁ * looMean R g τ))
          = (β * ℓ₀) * (∑ τ : Fin G → Ω, rolloutProb (p θ) τ) +
            (β * ℓ₁) * (∑ τ : Fin G → Ω, rolloutProb (p θ) τ * looMean R g τ) := by
              rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun τ _ => by ring
        _ = β * (ℓ₀ + ℓ₁ * expectedVal (p θ) R) := by
              rw [sum_rolloutProb_eq_one (p θ) hq, expected_looMean hG (p θ) hq R g]; ring
    have hT4 : ∑ τ : Fin G → Ω,
        rolloutProb (p θ) τ • ((β * (ℓ₀ + ℓ₁ * looMean R g τ) * looMean L g τ) • scoreFn p θ (τ g)) = 0 := by
      rw [factor_excl_expectation (p θ) hq g
          (fun τ => β * (ℓ₀ + ℓ₁ * looMean R g τ) * looMean L g τ)
          (fun τ₁ τ₂ h => by rw [looMean_excl R g τ₁ τ₂ h, looMean_excl L g τ₁ τ₂ h]) (scoreFn p θ)]
      rw [hS0, smul_zero]
    rw [hT1, hT2, hT3, hT4, sub_zero, add_zero]
    rfl
  unfold expectedGroupGrad
  calc ∑ τ : Fin G → Ω, rolloutProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G,
          naiveLengthAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g))
      = ((1 : ℝ) / G) • ∑ g : Fin G, ∑ τ : Fin G → Ω,
          rolloutProb (p θ) τ • (naiveLengthAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) := by
          have h1 : ∀ τ : Fin G → Ω,
              rolloutProb (p θ) τ • (((1 : ℝ) / G) • ∑ g : Fin G,
                naiveLengthAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) =
              ((1 : ℝ) / G) • ∑ g : Fin G,
                rolloutProb (p θ) τ • (naiveLengthAdvantage R L b β ℓ₀ ℓ₁ g τ • scoreFn p θ (τ g)) := by
            intro τ
            rw [smul_comm, Finset.smul_sum]
          simp_rw [h1]
          rw [← Finset.smul_sum, Finset.sum_comm]
    _ = ((1 : ℝ) / G) • ∑ _g : Fin G,
          naiveOneForm (fun θ' => expectedVal (p θ') R) (fun θ' => expectedVal (p θ') L) β ℓ₀ ℓ₁ θ := by
          congr 1
          exact Finset.sum_congr rfl fun g _ => hsingle g
    _ = naiveOneForm (fun θ' => expectedVal (p θ') R) (fun θ' => expectedVal (p θ') L) β ℓ₀ ℓ₁ θ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ,
              smul_smul, one_div, inv_mul_cancel₀ hGne, one_smul]

/-- Proof of THM-E9 Corollary 2 (Non-exact 1-form obstruction via Clairaut / Schwarz symmetry). -/
theorem E9_NonExactOneForm : E9_NonExactOneForm_Spec := by
  intro E _ _ J EL β ℓ₀ ℓ₁ θ u v hJ2 hEL2 hβℓ hne
  rintro ⟨U, hU2, hUeq⟩
  have hmin2 : minSmoothness ℝ 2 ≤ (2 : WithTop ℕ∞) := by simp
  have hsymU : fderiv ℝ (fderiv ℝ U) θ u v = fderiv ℝ (fderiv ℝ U) θ v u :=
    hU2.isSymmSndFDerivAt hmin2 u v
  have hsymJ : fderiv ℝ (fderiv ℝ J) θ u v = fderiv ℝ (fderiv ℝ J) θ v u :=
    hJ2.isSymmSndFDerivAt hmin2 u v
  have hsymEL : fderiv ℝ (fderiv ℝ EL) θ u v = fderiv ℝ (fderiv ℝ EL) θ v u :=
    hEL2.isSymmSndFDerivAt hmin2 u v
  have hJdiff : DifferentiableAt ℝ J θ := hJ2.differentiableAt two_ne_zero
  have hdJdiff : DifferentiableAt ℝ (fderiv ℝ J) θ :=
    (hJ2.fderiv_right (m := 1) le_rfl).differentiableAt one_ne_zero
  have hdELdiff : DifferentiableAt ℝ (fderiv ℝ EL) θ :=
    (hEL2.fderiv_right (m := 1) le_rfl).differentiableAt one_ne_zero
  -- Compute fderiv of naiveOneForm at θ
  have hc : HasFDerivAt (fun θ' => β * (ℓ₀ + ℓ₁ * J θ')) ((β * ℓ₁) • fderiv ℝ J θ) θ := by
    have h := ((hJdiff.hasFDerivAt.const_mul ℓ₁).const_add ℓ₀).const_mul β
    simpa [smul_smul] using h
  have hprod : HasFDerivAt (fun θ' => (β * (ℓ₀ + ℓ₁ * J θ')) • fderiv ℝ EL θ')
      ((β * (ℓ₀ + ℓ₁ * J θ)) • fderiv ℝ (fderiv ℝ EL) θ +
        ((β * ℓ₁) • fderiv ℝ J θ).smulRight (fderiv ℝ EL θ)) θ :=
    hc.smul hdELdiff.hasFDerivAt
  have hω : HasFDerivAt (naiveOneForm J EL β ℓ₀ ℓ₁)
      (fderiv ℝ (fderiv ℝ J) θ -
        ((β * (ℓ₀ + ℓ₁ * J θ)) • fderiv ℝ (fderiv ℝ EL) θ +
          ((β * ℓ₁) • fderiv ℝ J θ).smulRight (fderiv ℝ EL θ))) θ :=
    hdJdiff.hasFDerivAt.sub hprod
  have hEqFDeriv : fderiv ℝ (fderiv ℝ U) θ = fderiv ℝ (naiveOneForm J EL β ℓ₀ ℓ₁) θ :=
    Filter.EventuallyEq.fderiv_eq hUeq
  have heval : ∀ a b : E,
      fderiv ℝ (fderiv ℝ U) θ a b =
        fderiv ℝ (fderiv ℝ J) θ a b -
        (β * (ℓ₀ + ℓ₁ * J θ)) * fderiv ℝ (fderiv ℝ EL) θ a b -
        (β * ℓ₁) * fderiv ℝ J θ a * fderiv ℝ EL θ b := by
    intro a b
    rw [hEqFDeriv, hω.fderiv]
    simp only [FunLike.coe_sub, FunLike.coe_add, FunLike.coe_smul,
      ContinuousLinearMap.smulRight_apply, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have huv := heval u v
  have hvu := heval v u
  rw [hsymU, hsymJ, hsymEL] at huv
  have hzero : (β * ℓ₁) * (fderiv ℝ J θ u * fderiv ℝ EL θ v - fderiv ℝ J θ v * fderiv ℝ EL θ u) = 0 := by
    linear_combination huv - hvu
  rcases mul_eq_zero.mp hzero with h1 | h2
  · exact hβℓ h1
  · exact hne (sub_eq_zero.mp h2)

private lemma softmax3_denom_pos (θ : ℝ × ℝ) : 0 < Real.exp θ.1 + Real.exp θ.2 + 1 := by
  positivity

private lemma witnessJ_eq (θ : ℝ × ℝ) :
    witnessJ θ = Real.exp θ.1 / (Real.exp θ.1 + Real.exp θ.2 + 1) := by
  unfold witnessJ expectedVal softmax3 witnessR
  rw [Fin.sum_univ_three]
  simp

private lemma witnessEL_eq (θ : ℝ × ℝ) :
    witnessEL θ = (Real.exp θ.1 + 2 * Real.exp θ.2 + 3) / (Real.exp θ.1 + Real.exp θ.2 + 1) := by
  unfold witnessEL expectedVal softmax3 witnessL
  rw [Fin.sum_univ_three]
  simp
  ring

/-- Proof of THM-E9 concrete 2-parameter softmax witness. -/
theorem E9_ConcreteWitness : E9_ConcreteWitness_Spec := by
  have hpos : ∀ θ ω, 0 < softmax3 θ ω := by
    intro θ ω
    have hZ := softmax3_denom_pos θ
    fin_cases ω <;> simp only [softmax3] <;> positivity
  have hsum : ∀ θ, ∑ ω : Fin 3, softmax3 θ ω = 1 := by
    intro θ
    rw [Fin.sum_univ_three]
    have hZ : Real.exp θ.1 + Real.exp θ.2 + 1 ≠ 0 := ne_of_gt (softmax3_denom_pos θ)
    simp [softmax3]
    field_simp [hZ]
  have hJ_fun : witnessJ = fun θ : ℝ × ℝ => Real.exp θ.1 / (Real.exp θ.1 + Real.exp θ.2 + 1) :=
    funext witnessJ_eq
  have hEL_fun : witnessEL = fun θ : ℝ × ℝ =>
      (Real.exp θ.1 + 2 * Real.exp θ.2 + 3) / (Real.exp θ.1 + Real.exp θ.2 + 1) :=
    funext witnessEL_eq
  -- Smoothness (C^2) of witnessJ and witnessEL
  have hJ_c2 : ContDiffAt ℝ 2 witnessJ (0, 0) := by
    rw [hJ_fun]
    have h1 : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.1) := Real.contDiff_exp.comp contDiff_fst
    have h2 : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.2) := Real.contDiff_exp.comp contDiff_snd
    have hZ : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1) :=
      (h1.add h2).add contDiff_const
    exact (h1.div hZ (fun θ => ne_of_gt (softmax3_denom_pos θ))).contDiffAt
  have hEL_c2 : ContDiffAt ℝ 2 witnessEL (0, 0) := by
    rw [hEL_fun]
    have h1 : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.1) := Real.contDiff_exp.comp contDiff_fst
    have h2 : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.2) := Real.contDiff_exp.comp contDiff_snd
    have hnum : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.1 + 2 * Real.exp θ.2 + 3) :=
      (h1.add (contDiff_const.mul h2)).add contDiff_const
    have hZ : ContDiff ℝ 2 (fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1) :=
      (h1.add h2).add contDiff_const
    exact (hnum.div hZ (fun θ => ne_of_gt (softmax3_denom_pos θ))).contDiffAt
  -- Exact Fréchet derivatives at (0, 0)
  have he1 : HasFDerivAt (fun θ : ℝ × ℝ => Real.exp θ.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) (0, 0) := by
    have := (hasFDerivAt_fst (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := (0, 0))).exp
    simpa [Real.exp_zero] using this
  have he2 : HasFDerivAt (fun θ : ℝ × ℝ => Real.exp θ.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) (0, 0) := by
    have := (hasFDerivAt_snd (𝕜 := ℝ) (E := ℝ) (F := ℝ) (p := (0, 0))).exp
    simpa [Real.exp_zero] using this
  have hZd : HasFDerivAt (fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1)
      (ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ) (0, 0) := by
    simpa using (he1.add he2).add_const (1 : ℝ)
  have hZne : Real.exp (0 : ℝ) + Real.exp (0 : ℝ) + 1 ≠ 0 := by norm_num
  have hZinv := (hasDerivAt_inv hZne).comp_hasFDerivAt (0, 0) hZd
  have hJd := he1.mul hZinv
  have hnumd : HasFDerivAt (fun θ : ℝ × ℝ => Real.exp θ.1 + 2 * Real.exp θ.2 + 3)
      (ContinuousLinearMap.fst ℝ ℝ ℝ + (2 : ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) (0, 0) := by
    simpa using (he1.add (he2.const_mul 2)).add_const (3 : ℝ)
  have hELd := hnumd.mul hZinv
  have hJ_mul : witnessJ =
      (fun θ : ℝ × ℝ => Real.exp θ.1) * ((fun y : ℝ => y⁻¹) ∘ fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1) := by
    rw [hJ_fun]; funext θ; exact div_eq_mul_inv _ _
  have hEL_mul : witnessEL =
      (fun θ : ℝ × ℝ => Real.exp θ.1 + 2 * Real.exp θ.2 + 3) *
      ((fun y : ℝ => y⁻¹) ∘ fun θ : ℝ × ℝ => Real.exp θ.1 + Real.exp θ.2 + 1) := by
    rw [hEL_fun]; funext θ; exact div_eq_mul_inv _ _
  have hwedge :
      fderiv ℝ witnessJ (0, 0) (1, 0) * fderiv ℝ witnessEL (0, 0) (0, 1) ≠
      fderiv ℝ witnessJ (0, 0) (0, 1) * fderiv ℝ witnessEL (0, 0) (1, 0) := by
    rw [hJ_mul, hEL_mul, hJd.fderiv, hELd.fderiv]
    norm_num
  refine ⟨hpos, hsum, hwedge, ?_⟩
  intro β ℓ₀ ℓ₁ hβℓ
  exact E9_NonExactOneForm witnessJ witnessEL β ℓ₀ ℓ₁ (0, 0) (1, 0) (0, 1) hJ_c2 hEL_c2 hβℓ hwedge

end HaloUnified.Wave1.Proofs.E9
