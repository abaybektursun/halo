import HaloUnified.Wave1.Core.G3

open HaloUnified.Wave1.Core.G3

namespace HaloUnified.Wave1.Statements.G3

/-- Claim 5 (Refutation of "double buffering suffices", sizes `(2, 1, 2)`):
Under `(α_g, β_g, α_w, β_w, θ, M) = (0, 1, 0, 1, 0, 6)`:
1. With `k = 3`, `[[2], [1], [2]]` is feasible in both Variant V and Variant F with makespan `7`;
2. With `k = 2`, EVERY feasible contiguous partition of `[2, 1, 2]` (Variant V or F) has makespan `≥ 8`. -/
def G3_Claim5_DoubleBufferingRefutation_Spec : Prop :=
  let p3 : ParamsNat := ⟨0, 1, 0, 1, 0, 6, 3⟩
  let p2 : ParamsNat := ⟨0, 1, 0, 1, 0, 6, 2⟩
  let shards : List ℕ := [2, 1, 2]
  let wit : List (List ℕ) := [[2], [1], [2]]
  (IsContigPartition shards wit ∧
    IsFeasiblePartition p3 Variant.V wit ∧ fifoMakespan p3 Variant.V wit = 7 ∧
    IsFeasiblePartition p3 Variant.F wit ∧ fifoMakespan p3 Variant.F wit = 7) ∧
  (∀ chunks : List (List ℕ), IsContigPartition shards chunks →
    (IsFeasiblePartition p2 Variant.V chunks → 8 ≤ fifoMakespan p2 Variant.V chunks) ∧
    (IsFeasiblePartition p2 Variant.F chunks → 8 ≤ fifoMakespan p2 Variant.F chunks))

/-- Claim 1 (FIFO wire is strictly restrictive — non-FIFO beats ALL FIFO partitions):
Scaled `× 8` into `ℕ`: sizes `[2, 1, 1, 1]`, `k = 3`, `M = 3`,
`(α_g, β_g, α_w, β_w, θ) = (5, 8, 0, 4, 40)` representing `(0.625, 1, 0, 0.5, 5)`:
1. EVERY feasible FIFO contiguous partition of `[2, 1, 1, 1]` has makespan `≥ 78` (`= 9.75 × 8`);
2. There exists a feasible non-FIFO Variant V schedule on `[[2], [1], [1], [1]]` with
   makespan `74` (`= 9.25 × 8 < 78`). -/
def G3_Claim1_NonFifoRefutation_Spec : Prop :=
  let p : ParamsNat := ⟨5, 8, 0, 4, 40, 3, 3⟩
  let shards : List ℕ := [2, 1, 1, 1]
  let chunks : List (List ℕ) := [[2], [1], [1], [1]]
  (∀ ps : List (List ℕ), IsContigPartition shards ps →
    IsFeasiblePartition p Variant.V ps → 78 ≤ fifoMakespan p Variant.V ps) ∧
  (∃ S : Schedule chunks.length,
    IsContigPartition shards chunks ∧
    IsFeasibleNonFifoV p chunks S ∧
    scheduleMakespan S = 74)

/-- Claim 7 (Arena unimodality refutation, 5 unit shards):
Scaled `× 2` into `ℕ`: sizes `[1, 1, 1, 1, 1]`, `k = 2`, `M = 3`, Variant V,
`(α_g, β_g, α_w, β_w, θ) = (0, 2, 3, 3, 0)` representing `(0, 1, 1.5, 1.5, 0)`:
1. `[[1, 1], [1], [1, 1]]` (chunk sizes `(2, 1, 2)`) is feasible, non-unimodal, with makespan `28` (`14 × 2`);
2. It is the UNIQUE feasible partition achieving `≤ 28`;
3. EVERY feasible unimodal partition has makespan `≥ 29` (`14.5 × 2`). -/
def G3_Claim7_UnimodalityRefutation_Spec : Prop :=
  let p : ParamsNat := ⟨0, 2, 3, 3, 0, 3, 2⟩
  let shards : List ℕ := [1, 1, 1, 1, 1]
  let opt : List (List ℕ) := [[1, 1], [1], [1, 1]]
  (IsContigPartition shards opt ∧
    IsFeasiblePartition p Variant.V opt ∧
    fifoMakespan p Variant.V opt = 28 ∧
    ¬ IsUnimodal (opt.map List.sum)) ∧
  (∀ ps : List (List ℕ), IsContigPartition shards ps →
    IsFeasiblePartition p Variant.V ps →
    fifoMakespan p Variant.V ps ≤ 28 → ps = opt) ∧
  (∀ ps : List (List ℕ), IsContigPartition shards ps →
    IsFeasiblePartition p Variant.V ps →
    IsUnimodal (ps.map List.sum) → 29 ≤ fifoMakespan p Variant.V ps)

/-- Claim 3 (Exact barrier decomposition `C_max(π, θ) = max(C_0(π), θ + D(π))`):
For ANY `K ≥ 1`, ANY chunk durations `γ ω : Fin K → ℝ`, and ANY valid arena-start map `l`
(`l i ≤ i`), there exists a barrier-independent real `D` (`barrierPathGW = ↑D`) such that:
1. For every `θ : ℝ`, `realMakespan γ ω l hl θ = max (noBarrierMakespan γ ω l hl) (θ + D)`;
2. `realMakespan` is monotone non-decreasing in `θ`;
3. For any `Cstar τ t_q : ℝ`,
   `realMakespan γ ω l hl (t_q + τ) ≤ Cstar ↔ noBarrierMakespan γ ω l hl ≤ Cstar ∧ t_q ≤ Cstar - τ - D`. -/
def G3_Claim3_BarrierDecomp_Spec : Prop :=
  ∀ {K : ℕ} (_hK : 1 ≤ K) (γ ω : Fin K → ℝ) (l : Fin K → ℕ) (hl : ∀ i, l i ≤ i.val),
    ∃ D : ℝ,
      (barrierPathGW γ ω l hl K le_rfl).2 = (D : WithBot ℝ) ∧
      (∀ θ : ℝ, realMakespan γ ω l hl θ = max (noBarrierMakespan γ ω l hl) (θ + D)) ∧
      (∀ θ₁ θ₂ : ℝ, θ₁ ≤ θ₂ → realMakespan γ ω l hl θ₁ ≤ realMakespan γ ω l hl θ₂) ∧
      (∀ Cstar τ t_q : ℝ,
        realMakespan γ ω l hl (t_q + τ) ≤ Cstar ↔
          noBarrierMakespan γ ω l hl ≤ Cstar ∧ t_q ≤ Cstar - τ - D)

end HaloUnified.Wave1.Statements.G3
