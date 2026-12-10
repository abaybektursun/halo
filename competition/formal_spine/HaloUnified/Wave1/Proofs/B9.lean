import HaloUnified.Wave1.Statements.B9

open HaloUnified.Wave1.Core.B9 HaloUnified.Wave1.Statements.B9

namespace HaloUnified.Wave1.Proofs.B9

/-- Proof of THM-B9 H100/B200 promotion dominance for `K ≥ 20` and exact exception characterization. -/
theorem B9_H100PromDominance : B9_H100PromDominance_Spec := by
  have hcore : ∀ K : ℕ, 20 ≤ K → let m := min K 128; 19 * ((m + 15) / 16) ≤ 2 * (m - 1) := by
    intro K hK
    dsimp only
    omega
  refine ⟨hcore, ?_, ?_, ?_, ?_⟩
  · intro K hK
    have hnat : 19 * ((min K 128 + 15) / 16) ≤ 2 * (min K 128 - 1) := hcore K hK
    have hreal : (19 : ℝ) * (((min K 128 + 15) / 16 : ℕ) : ℝ) ≤
        (2 : ℝ) * ((min K 128 - 1 : ℕ) : ℝ) := by
      exact_mod_cast hnat
    unfold h100PromReal rnTreeReal
    linarith
  · intro K hK
    unfold h100PromIndex2 rnTreeIndex2 h100Exceptions
    simp only [Finset.mem_insert, Finset.mem_singleton]
    omega
  · unfold h100PromReal; norm_num
  · unfold rnTreeReal; norm_num

end HaloUnified.Wave1.Proofs.B9
