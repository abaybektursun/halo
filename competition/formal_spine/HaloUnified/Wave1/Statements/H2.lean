import HaloUnified.Wave1.Core.H2

open scoped BigOperators
open HaloUnified.Wave1.Core.H2

namespace HaloUnified.Wave1.Statements.H2

/-- Frozen specification for non-vacuity of `IsNearestE2M1`: the explicit `rnE2M1` is a valid
nearest-grid E2M1 quantizer. -/
def H2_NearestGridInhabited_Spec : Prop :=
  IsNearestE2M1 rnE2M1

/-- Frozen specification for THM-H2 Claim 1 (exact per-block worst-case relative MSE):
For every block size `b ≥ 2` and every tie-agnostic nearest-grid E2M1 quantizer `q`,
1. `blockRelMSE q v ≤ R*(b)` for all nonzero `v ∈ ℝ^b`;
2. for `b ≤ 23`, `(6, 5, ..., 5)` attains `R*(b)`;
3. for `b ≥ 24`, `(6, 1/4, ..., 1/4)` attains `R*(b)`. -/
def H2_Claim1_Spec : Prop :=
  ∀ (b : ℕ) (hb : 2 ≤ b) (q : ℝ → ℝ),
    IsNearestE2M1 q →
    (∀ v : Fin b → ℝ, v ≠ 0 → blockRelMSE (by omega) q v ≤ Rstar b) ∧
    (b ≤ 23 →
      let v : Fin b → ℝ := fun i => if i.val = 0 then 6 else 5
      v ≠ 0 ∧ blockRelMSE (by omega) q v = Rstar b) ∧
    (24 ≤ b →
      let v : Fin b → ℝ := fun i => if i.val = 0 then 6 else 1 / 4
      v ≠ 0 ∧ blockRelMSE (by omega) q v = Rstar b)

/-- Frozen specification for THM-H2 Claim 1 phase transition and NVFP4/MXFP4 specializations:
`b ≤ 23 ↔ 24*(b-1) ≤ 540 ↔` the `t = 5` branch dominates `t = 1/4`;
`R*(16) = 5 / 137` (NVFP4) and `R*(32) = 31 / 607` (MXFP4). -/
def H2_PhaseTransition_Spec : Prop :=
  (∀ b : ℕ, 2 ≤ b →
    ((((b : ℝ) - 1) / (36 + 25 * ((b : ℝ) - 1)) ≥ ((b : ℝ) - 1) / (576 + ((b : ℝ) - 1)) ↔ b ≤ 23) ∧
     (24 * (b - 1) ≤ 540 ↔ b ≤ 23))) ∧
  Rstar 16 = 5 / 137 ∧
  Rstar 32 = 31 / 607

/-- Frozen specification for THM-H2 Claim 2b (exact every-`D` oblivious adversary):
For any `n = 2^(m₁ + m₂)` with `b = 2^m₂ ≥ 2` (`m₂ ≥ 1`), any nearest-grid E2M1 quantizer `q`,
and EVERY sign vector `d ∈ {±1}^n`, the oblivious vector `x = e₀ + e₁ / 11` suffers exact
rotated relative MSE `1 / 61`. -/
def H2_Claim2b_Spec : Prop :=
  ∀ (m₁ m₂ : ℕ) (_hm₂ : 1 ≤ m₂) (q : ℝ → ℝ),
    IsNearestE2M1 q →
    ∀ (d : Fin (2 ^ (m₁ + m₂)) → Bool),
      rhtRelMSE m₁ m₂ q d (obliviousAdversary (2 ^ (m₁ + m₂))) = 1 / 61

/-- Frozen specification for THM-H2 Claim 3a (Sylvester Kronecker exact block reduction):
1. Exact Kronecker factorization `H_{2^(m₁+m₂)} = H_{2^m₁} ⊗ H_{2^m₂}`;
2. For every `x ≠ 0`, the uniform average of rotated relative MSE over all `2^n` sign flips `d`
   equals the uniform average of `err(H_b z(d)) / (b ‖x‖²)`. -/
def H2_Claim3a_Spec : Prop :=
  (∀ (m₁ m₂ c k p q : ℕ), p < 2 ^ m₂ → q < 2 ^ m₂ →
    sylvesterEntry (m₁ + m₂) (c * 2 ^ m₂ + p) (k * 2 ^ m₂ + q) =
      sylvesterEntry m₁ c k * sylvesterEntry m₂ p q) ∧
  ∀ (m₁ m₂ : ℕ) (q : ℝ → ℝ),
    IsNearestE2M1 q →
    ∀ (x : Fin (2 ^ (m₁ + m₂)) → ℝ), x ≠ 0 →
      (∑ d : Fin (2 ^ (m₁ + m₂)) → Bool, rhtRelMSE m₁ m₂ q d x) / (2 ^ (2 ^ (m₁ + m₂)) : ℝ) =
      (∑ d : Fin (2 ^ (m₁ + m₂)) → Bool,
        blockErrSq (Nat.two_pow_pos m₂) q (hadamardMul m₂ (residueVec m₁ m₂ d x)) /
          ((2 ^ m₂ : ℝ) * vecNormSq x)) / (2 ^ (2 ^ (m₁ + m₂)) : ℝ)

end HaloUnified.Wave1.Statements.H2
