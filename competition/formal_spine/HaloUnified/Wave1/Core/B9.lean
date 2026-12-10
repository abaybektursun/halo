import Mathlib.Basic.Real.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Tactic

namespace HaloUnified.Wave1.Core.B9

/-- Twice the H100/B200 promoted 128-tile accumulation index (`Δ = 9.5`, `N_FMA = 16`). -/
def h100PromIndex2 (K : ℕ) : ℕ :=
  19 * ((min K 128 + 15) / 16) + 2 * ((K + 127) / 128 - 1)

/-- Twice the RN binary32 128-tile summation-tree index. -/
def rnTreeIndex2 (K : ℕ) : ℕ :=
  2 * (min K 128 - 1) + 2 * ((K + 127) / 128 - 1)

/-- Real-valued H100/B200 promoted 128-tile index `h_acc(K)` (in units of `u = 2⁻²⁴`). -/
noncomputable def h100PromReal (K : ℕ) : ℝ :=
  (19 / 2 : ℝ) * (((min K 128 + 15) / 16 : ℕ) : ℝ) + (((K + 127) / 128 - 1 : ℕ) : ℝ)

/-- Real-valued RN 128-tile tree height `h_rn(K)` (in units of `u = 2⁻²⁴`). -/
noncomputable def rnTreeReal (K : ℕ) : ℝ :=
  ((min K 128 - 1 : ℕ) : ℝ) + (((K + 127) / 128 - 1 : ℕ) : ℝ)

/-- Exact exception set `{1..10, 17, 18, 19}` where H100 promoted exceeds RN. -/
def h100Exceptions : Finset ℕ :=
  {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 18, 19}

end HaloUnified.Wave1.Core.B9
