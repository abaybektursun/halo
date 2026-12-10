import HaloUnified.Wave1.Core.B9

open HaloUnified.Wave1.Core.B9

namespace HaloUnified.Wave1.Statements.B9

/-- Frozen specification for THM-B9 H100/B200 DeepGEMM 128-tile promotion dominance:
1. For all `K ≥ 20`, `19 * ((m + 15) / 16) ≤ 2 * (m - 1)` where `m = min K 128`;
2. For all `K ≥ 20`, `h100PromReal K ≤ rnTreeReal K`;
3. For all `K ≥ 1`, `h100PromIndex2 K ≤ rnTreeIndex2 K ↔ K ∉ {1..10, 17, 18, 19}`;
4. Exact table values at `K ∈ {128, 1024, 8192, 32768}`. -/
def B9_H100PromDominance_Spec : Prop :=
  (∀ K : ℕ, 20 ≤ K → let m := min K 128; 19 * ((m + 15) / 16) ≤ 2 * (m - 1)) ∧
  (∀ K : ℕ, 20 ≤ K → h100PromReal K ≤ rnTreeReal K) ∧
  (∀ K : ℕ, 1 ≤ K → (h100PromIndex2 K ≤ rnTreeIndex2 K ↔ K ∉ h100Exceptions)) ∧
  (h100PromReal 128 = 76 ∧ h100PromReal 1024 = 83 ∧ h100PromReal 8192 = 139 ∧ h100PromReal 32768 = 331) ∧
  (rnTreeReal 128 = 127 ∧ rnTreeReal 1024 = 134 ∧ rnTreeReal 8192 = 190 ∧ rnTreeReal 32768 = 382)

end HaloUnified.Wave1.Statements.B9
