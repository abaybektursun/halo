import HaloUnified.Wave1.Statements.G3

open HaloUnified.Wave1.Core.G3 HaloUnified.Wave1.Statements.G3

namespace HaloUnified.Wave1.Proofs.G3

/-! ### Part 1: Soundness and completeness of `allContigPartitions` -/

private lemma flatten_eq_nil_of_nonempty {chunks : List (List ℕ)}
    (hflat : chunks.flatten = []) (hne : ∀ c ∈ chunks, c ≠ []) : chunks = [] := by
  cases chunks with
  | nil => rfl
  | cons c cs =>
    exfalso
    have hc : c ≠ [] := hne c (by simp)
    simp only [List.flatten_cons, List.append_eq_nil_iff] at hflat
    exact hc hflat.1

private lemma mem_allContigPartitions_iff :
    ∀ (shards : List ℕ) (chunks : List (List ℕ)),
      chunks ∈ allContigPartitions shards ↔ IsContigPartition shards chunks
  | [], chunks => by
      simp only [allContigPartitions, List.mem_singleton, IsContigPartition]
      constructor
      · rintro rfl; exact ⟨rfl, by simp⟩
      · rintro ⟨hflat, hne⟩; exact flatten_eq_nil_of_nonempty hflat hne
  | [x], chunks => by
      simp only [allContigPartitions, List.mem_singleton, IsContigPartition]
      constructor
      · rintro rfl; exact ⟨rfl, by simp⟩
      · rintro ⟨hflat, hne⟩
        cases chunks with
        | nil => simp at hflat
        | cons c cs =>
          have hc : c ≠ [] := hne c (by simp)
          cases c with
          | nil => exact (hc rfl).elim
          | cons a rest =>
            simp only [List.flatten_cons, List.cons_append, List.cons.injEq] at hflat
            obtain ⟨rfl, hrest⟩ := hflat
            simp only [List.append_eq_nil_iff] at hrest
            obtain ⟨rfl, hcs_flat⟩ := hrest
            have hcs_ne : ∀ d ∈ cs, d ≠ [] := fun d hd => hne d (by simp [hd])
            rw [flatten_eq_nil_of_nonempty hcs_flat hcs_ne]
  | x :: y :: ys, chunks => by
      simp only [allContigPartitions, List.mem_flatMap, IsContigPartition]
      constructor
      · rintro ⟨ps, hps_mem, hchunks⟩
        have hps : IsContigPartition (y :: ys) ps :=
          (mem_allContigPartitions_iff (y :: ys) ps).mp hps_mem
        cases ps with
        | nil =>
          simp [IsContigPartition] at hps
        | cons c cs =>
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hchunks
          rcases hchunks with rfl | rfl
          · refine ⟨?_, ?_⟩
            · simp [hps.1]
            · intro d hd
              simp only [List.mem_cons] at hd
              rcases hd with rfl | hd
              · simp
              · exact hps.2 d (List.mem_cons.mpr hd)
          · refine ⟨?_, ?_⟩
            · simp [← hps.1]
            · intro d hd
              simp only [List.mem_cons] at hd
              rcases hd with rfl | hd
              · simp
              · exact hps.2 d (by simp [hd])
      · rintro ⟨hflat, hne⟩
        cases chunks with
        | nil => simp at hflat
        | cons c cs =>
          have hc : c ≠ [] := hne c (by simp)
          cases c with
          | nil => exact (hc rfl).elim
          | cons a rest =>
            simp only [List.flatten_cons, List.cons_append, List.cons.injEq] at hflat
            obtain ⟨rfl, hrest⟩ := hflat
            cases rest with
            | nil =>
              have hcs_part : IsContigPartition (y :: ys) cs :=
                ⟨by simpa using hrest, fun d hd => hne d (by simp [hd])⟩
              have hcs_mem : cs ∈ allContigPartitions (y :: ys) :=
                (mem_allContigPartitions_iff (y :: ys) cs).mpr hcs_part
              cases hcs_eq : cs with
              | nil => simp [hcs_eq] at hrest
              | cons d ds =>
                refine ⟨d :: ds, hcs_eq ▸ hcs_mem, ?_⟩
                simp
            | cons b bs =>
              have hps_part : IsContigPartition (y :: ys) ((b :: bs) :: cs) := by
                refine ⟨by simpa using hrest, ?_⟩
                intro d hd
                simp only [List.mem_cons] at hd
                rcases hd with rfl | hd
                · simp
                · exact hne d (by simp [hd])
              have hps_mem : (b :: bs) :: cs ∈ allContigPartitions (y :: ys) :=
                (mem_allContigPartitions_iff (y :: ys) ((b :: bs) :: cs)).mpr hps_part
              refine ⟨(b :: bs) :: cs, hps_mem, ?_⟩
              simp

/-! ### Part 2: Pure kernel-decidable refutations (Claims 5, 1, 7) -/

/-- Proof of THM-G3 Claim 5: refutation of "double buffering suffices" on `(2, 1, 2)`. -/
theorem G3_Claim5_DoubleBufferingRefutation : G3_Claim5_DoubleBufferingRefutation_Spec := by
  dsimp only [G3_Claim5_DoubleBufferingRefutation_Spec]
  refine ⟨by decide, ?_⟩
  intro chunks hpart
  have hmem : chunks ∈ allContigPartitions [2, 1, 2] :=
    (mem_allContigPartitions_iff [2, 1, 2] chunks).mpr hpart
  have hall : ∀ ps ∈ allContigPartitions [2, 1, 2],
      (IsFeasiblePartition ⟨0, 1, 0, 1, 0, 6, 2⟩ Variant.V ps →
        8 ≤ fifoMakespan ⟨0, 1, 0, 1, 0, 6, 2⟩ Variant.V ps) ∧
      (IsFeasiblePartition ⟨0, 1, 0, 1, 0, 6, 2⟩ Variant.F ps →
        8 ≤ fifoMakespan ⟨0, 1, 0, 1, 0, 6, 2⟩ Variant.F ps) := by
    decide
  exact hall chunks hmem

/-- Explicit non-FIFO schedule on `[[2], [1], [1], [1]]` achieving makespan `74` (`9.25 × 8`). -/
private def nonFifoWitness : Schedule 4 where
  σ  := ![0, 21, 44, 57]
  G  := ![21, 34, 57, 70]
  ws := ![44, 40, 57, 70]
  W  := ![52, 44, 61, 74]

private lemma nonFifoWitness_alive_lt74 :
    ∀ t' : Fin 74,
      let chunks : List (List ℕ) := [[2], [1], [1], [1]]
      let alive := Finset.univ.filter fun i : Fin chunks.length =>
        nonFifoWitness.σ i ≤ t'.val ∧ t'.val < nonFifoWitness.W i
      alive.card ≤ 3 ∧ (∑ i ∈ alive, (chunks[i]).sum) ≤ 3 := by
  decide

/-- Proof of THM-G3 Claim 1: FIFO wire is strictly suboptimal (`74` non-FIFO vs `≥ 78` all FIFO). -/
theorem G3_Claim1_NonFifoRefutation : G3_Claim1_NonFifoRefutation_Spec := by
  dsimp only [G3_Claim1_NonFifoRefutation_Spec]
  constructor
  · intro ps hpart
    have hmem : ps ∈ allContigPartitions [2, 1, 1, 1] :=
      (mem_allContigPartitions_iff [2, 1, 1, 1] ps).mpr hpart
    have hall : ∀ qs ∈ allContigPartitions [2, 1, 1, 1],
        IsFeasiblePartition ⟨5, 8, 0, 4, 40, 3, 3⟩ Variant.V qs →
          78 ≤ fifoMakespan ⟨5, 8, 0, 4, 40, 3, 3⟩ Variant.V qs := by
      decide
    exact hall ps hmem
  · refine ⟨nonFifoWitness, by decide, ?_, by decide⟩
    unfold IsFeasibleNonFifoV
    refine ⟨by decide, by decide, by decide, by decide, by decide, ?_⟩
    intro t
    by_cases ht : t < 74
    · exact nonFifoWitness_alive_lt74 ⟨t, ht⟩
    · have hempty : (Finset.univ.filter fun i : Fin ([[2], [1], [1], [1]] : List (List ℕ)).length =>
          nonFifoWitness.σ i ≤ t ∧ t < nonFifoWitness.W i) = ∅ := by
        rw [Finset.filter_eq_empty_iff]
        intro i _ h
        have hW : nonFifoWitness.W i ≤ 74 := by
          fin_cases i <;> decide
        omega
      simp [hempty]

/-- Proof of THM-G3 Claim 7: arena unimodality refutation on 5 unit shards (`28` vs `≥ 29`). -/
theorem G3_Claim7_UnimodalityRefutation : G3_Claim7_UnimodalityRefutation_Spec := by
  dsimp only [G3_Claim7_UnimodalityRefutation_Spec]
  refine ⟨by decide, ?_, ?_⟩
  · intro ps hpart
    have hmem : ps ∈ allContigPartitions [1, 1, 1, 1, 1] :=
      (mem_allContigPartitions_iff [1, 1, 1, 1, 1] ps).mpr hpart
    have hall : ∀ qs ∈ allContigPartitions [1, 1, 1, 1, 1],
        IsFeasiblePartition ⟨0, 2, 3, 3, 0, 3, 2⟩ Variant.V qs →
        fifoMakespan ⟨0, 2, 3, 3, 0, 3, 2⟩ Variant.V qs ≤ 28 →
        qs = [[1, 1], [1], [1, 1]] := by
      decide
    exact hall ps hmem
  · intro ps hpart
    have hmem : ps ∈ allContigPartitions [1, 1, 1, 1, 1] :=
      (mem_allContigPartitions_iff [1, 1, 1, 1, 1] ps).mpr hpart
    have hall : ∀ qs ∈ allContigPartitions [1, 1, 1, 1, 1],
        IsFeasiblePartition ⟨0, 2, 3, 3, 0, 3, 2⟩ Variant.V qs →
        IsUnimodal (qs.map List.sum) →
        29 ≤ fifoMakespan ⟨0, 2, 3, 3, 0, 3, 2⟩ Variant.V qs := by
      decide
    exact hall ps hmem

/-! ### Part 3: Claim 3 — General real-valued barrier decomposition `C_max(π, θ) = max(C_0, θ + D)` -/

private lemma withBot_max_add (x y : WithBot ℝ) (c : ℝ) :
    max x y + (c : WithBot ℝ) = max (x + (c : WithBot ℝ)) (y + (c : WithBot ℝ)) := by
  cases x with
  | bot => simp
  | coe a =>
    cases y with
    | bot => simp
    | coe b =>
      norm_cast
      exact (max_add_add_right a b c).symm

private lemma withBot_add_max (c : ℝ) (x y : WithBot ℝ) :
    (c : WithBot ℝ) + max x y = max ((c : WithBot ℝ) + x) ((c : WithBot ℝ) + y) := by
  cases x with
  | bot => simp
  | coe a =>
    cases y with
    | bot => simp
    | coe b =>
      norm_cast
      exact add_max c a b

private lemma withBot_max_pair (a a' : ℝ) (θ : ℝ) (d d' : WithBot ℝ) :
    max (max (a : WithBot ℝ) ((θ : WithBot ℝ) + d)) (max (a' : WithBot ℝ) ((θ : WithBot ℝ) + d')) =
      max ((max a a' : ℝ) : WithBot ℝ) ((θ : WithBot ℝ) + max d d') := by
  rw [WithBot.coe_max, withBot_add_max]
  ac_rfl

private lemma withBot_recGW_decomp {K : ℕ} (γ ω : Fin K → ℝ) (l : Fin K → ℕ)
    (hl : ∀ i, l i ≤ i.val) (θ : ℝ) :
    ∀ (n : ℕ) (hn : n ≤ K),
      ((recGW γ ω l hl θ n hn).1 : WithBot ℝ) =
        max ((noBarrierGW γ ω l hl n hn).1 : WithBot ℝ) ((θ : WithBot ℝ) + (barrierPathGW γ ω l hl n hn).1) ∧
      ((recGW γ ω l hl θ n hn).2 : WithBot ℝ) =
        max ((noBarrierGW γ ω l hl n hn).2 : WithBot ℝ) ((θ : WithBot ℝ) + (barrierPathGW γ ω l hl n hn).2) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro hn
    cases n with
    | zero =>
      simp [recGW, noBarrierGW, barrierPathGW]
    | succ m =>
      have hm : m ≤ K := Nat.le_of_succ_le hn
      have hprev := ih m (Nat.lt_succ_self m) hm
      let i : Fin K := ⟨m, hn⟩
      have hli : l i ≤ m := hl i
      have hli_lt : l i < m + 1 := Nat.lt_succ_of_le hli
      have hli_K : l i ≤ K := le_trans hli hm
      have hL := ih (l i) hli_lt hli_K
      have hG : ((recGW γ ω l hl θ (m + 1) hn).1 : WithBot ℝ) =
          max ((noBarrierGW γ ω l hl (m + 1) hn).1 : WithBot ℝ)
              ((θ : WithBot ℝ) + (barrierPathGW γ ω l hl (m + 1) hn).1) := by
        simp only [recGW, noBarrierGW, barrierPathGW]
        rw [WithBot.coe_add, WithBot.coe_max, hprev.1, hL.2, withBot_max_pair,
            withBot_max_add, WithBot.coe_add, add_assoc]
      have hW : ((recGW γ ω l hl θ (m + 1) hn).2 : WithBot ℝ) =
          max ((noBarrierGW γ ω l hl (m + 1) hn).2 : WithBot ℝ)
              ((θ : WithBot ℝ) + (barrierPathGW γ ω l hl (m + 1) hn).2) := by
        simp only [recGW, noBarrierGW, barrierPathGW]
        rw [WithBot.coe_add, WithBot.coe_max, WithBot.coe_max]
        have hG' : ((max (recGW γ ω l hl θ m hm).1 (recGW γ ω l hl θ (l i) hli_K).2 + γ i : ℝ) : WithBot ℝ) =
            max ((max (noBarrierGW γ ω l hl m hm).1 (noBarrierGW γ ω l hl (l i) hli_K).2 + γ i : ℝ) : WithBot ℝ)
                ((θ : WithBot ℝ) + (max (barrierPathGW γ ω l hl m hm).1 (barrierPathGW γ ω l hl (l i) hli_K).2 + (γ i : WithBot ℝ))) := by
          simpa [recGW, noBarrierGW, barrierPathGW] using hG
        rw [hG', hprev.2, withBot_max_pair]
        have hθ0 : (θ : WithBot ℝ) = (θ : WithBot ℝ) + (0 : WithBot ℝ) := by
          norm_cast; ring
        have hstep : max (max ((max (max (noBarrierGW γ ω l hl m hm).1 (noBarrierGW γ ω l hl (l i) hli_K).2 + γ i)
            (noBarrierGW γ ω l hl m hm).2 : ℝ) : WithBot ℝ)
            ((θ : WithBot ℝ) + max (max (barrierPathGW γ ω l hl m hm).1 (barrierPathGW γ ω l hl (l i) hli_K).2 + (γ i : WithBot ℝ))
              (barrierPathGW γ ω l hl m hm).2)) (θ : WithBot ℝ) =
          max ((max (max (noBarrierGW γ ω l hl m hm).1 (noBarrierGW γ ω l hl (l i) hli_K).2 + γ i)
            (noBarrierGW γ ω l hl m hm).2 : ℝ) : WithBot ℝ)
            ((θ : WithBot ℝ) + max (max (max (barrierPathGW γ ω l hl m hm).1 (barrierPathGW γ ω l hl (l i) hli_K).2 + (γ i : WithBot ℝ))
              (barrierPathGW γ ω l hl m hm).2) (0 : WithBot ℝ)) := by
          rw [max_assoc]
          congr 1
          conv_lhs => rhs; rw [hθ0]
          rw [← withBot_add_max]
        rw [hstep, withBot_max_add, WithBot.coe_add, add_assoc]
      exact ⟨hG, hW⟩

private lemma barrierPathGW_snd_ne_bot {K : ℕ} (γ ω : Fin K → ℝ) (l : Fin K → ℕ)
    (hl : ∀ i, l i ≤ i.val) {n : ℕ} (hn1 : 1 ≤ n) (hnK : n ≤ K) :
    (barrierPathGW γ ω l hl n hnK).2 ≠ ⊥ := by
  cases n with
  | zero => omega
  | succ m =>
    simp only [barrierPathGW]
    intro hbot
    have hle : (0 : WithBot ℝ) ≤ max (max (max (barrierPathGW γ ω l hl m (Nat.le_of_succ_le hnK)).1
        (barrierPathGW γ ω l hl (l ⟨m, hnK⟩) (le_trans (hl ⟨m, hnK⟩) (Nat.le_of_succ_le hnK))).2 +
        (γ ⟨m, hnK⟩ : WithBot ℝ)) (barrierPathGW γ ω l hl m (Nat.le_of_succ_le hnK)).2) (0 : WithBot ℝ) :=
      le_max_right _ _
    have hne : max (max (max (barrierPathGW γ ω l hl m (Nat.le_of_succ_le hnK)).1
        (barrierPathGW γ ω l hl (l ⟨m, hnK⟩) (le_trans (hl ⟨m, hnK⟩) (Nat.le_of_succ_le hnK))).2 +
        (γ ⟨m, hnK⟩ : WithBot ℝ)) (barrierPathGW γ ω l hl m (Nat.le_of_succ_le hnK)).2) (0 : WithBot ℝ) ≠ ⊥ := by
      intro h0
      rw [h0] at hle
      exact absurd hle (by simp)
    obtain ⟨r, hr⟩ := WithBot.ne_bot_iff_exists.mp hne
    rw [← hr] at hbot
    exact absurd hbot (by norm_cast)

/-- Proof of THM-G3 Claim 3: exact barrier decomposition, monotonicity, and optimal `t_q*` characterization. -/
theorem G3_Claim3_BarrierDecomp : G3_Claim3_BarrierDecomp_Spec := by
  intro K hK γ ω l hl
  have hne : (barrierPathGW γ ω l hl K le_rfl).2 ≠ ⊥ :=
    barrierPathGW_snd_ne_bot γ ω l hl hK le_rfl
  obtain ⟨D, hD⟩ := WithBot.ne_bot_iff_exists.mp hne
  have hD' : (barrierPathGW γ ω l hl K le_rfl).2 = (D : WithBot ℝ) := hD.symm
  have hdecomp : ∀ θ : ℝ, realMakespan γ ω l hl θ = max (noBarrierMakespan γ ω l hl) (θ + D) := by
    intro θ
    have hwb := (withBot_recGW_decomp γ ω l hl θ K le_rfl).2
    rw [hD'] at hwb
    have hwb' : ((realMakespan γ ω l hl θ : ℝ) : WithBot ℝ) =
        ((max (noBarrierMakespan γ ω l hl) (θ + D) : ℝ) : WithBot ℝ) := by
      simpa [realMakespan, noBarrierMakespan, WithBot.coe_max, WithBot.coe_add] using hwb
    exact WithBot.coe_eq_coe.mp hwb'
  refine ⟨D, hD', hdecomp, ?_, ?_⟩
  · intro θ₁ θ₂ hle
    rw [hdecomp θ₁, hdecomp θ₂]
    exact max_le_max_left _ (by linarith)
  · intro Cstar τ t_q
    rw [hdecomp (t_q + τ), max_le_iff]
    constructor
    · rintro ⟨h1, h2⟩; exact ⟨h1, by linarith⟩
    · rintro ⟨h1, h2⟩; exact ⟨h1, by linarith⟩

end HaloUnified.Wave1.Proofs.G3
