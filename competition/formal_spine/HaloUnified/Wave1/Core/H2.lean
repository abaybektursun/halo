import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Finset.Basic
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Tactic

open scoped BigOperators

namespace HaloUnified.Wave1.Core.H2

/-- The E2M1 (FP4) representable grid `G = {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`. -/
noncomputable def e2m1Grid : Finset ℝ :=
  {0, 1 / 2, -(1 / 2), 1, -1, 3 / 2, -(3 / 2), 2, -2, 3, -3, 4, -4, 6, -6}

/-- A quantizer `q : ℝ → ℝ` is a tie-agnostic nearest-point projection onto `e2m1Grid`. -/
def IsNearestE2M1 (q : ℝ → ℝ) : Prop :=
  ∀ t : ℝ, q t ∈ e2m1Grid ∧ ∀ g ∈ e2m1Grid, |t - q t| ≤ |t - g|

/-- Concrete nearest-grid E2M1 quantizer on nonnegative reals (ties to upper/even). -/
noncomputable def rnE2M1Pos (t : ℝ) : ℝ :=
  if t ≤ 1 / 4 then 0
  else if t ≤ 3 / 4 then 1 / 2
  else if t ≤ 5 / 4 then 1
  else if t ≤ 7 / 4 then 3 / 2
  else if t ≤ 5 / 2 then 2
  else if t ≤ 7 / 2 then 3
  else if t ≤ 5 then 4
  else 6

/-- Concrete odd-symmetric nearest-grid E2M1 quantizer. -/
noncomputable def rnE2M1 (t : ℝ) : ℝ :=
  if 0 ≤ t then rnE2M1Pos t else -rnE2M1Pos (-t)

/-- Squared Euclidean norm `‖v‖² = ∑ i, (v i)²`. -/
def vecNormSq {n : ℕ} (v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, (v i) ^ 2

/-- Block `amax = max_i |v_i|`. -/
noncomputable def vecAmax {b : ℕ} (hb : 0 < b) (v : Fin b → ℝ) : ℝ :=
  Finset.univ.sup' ⟨⟨0, hb⟩, Finset.mem_univ _⟩ (fun i => |v i|)

/-- Exact-scale (`s = amax / 6`) block E2M1 quantizer. -/
noncomputable def blockQuant {b : ℕ} (hb : 0 < b) (q : ℝ → ℝ) (v : Fin b → ℝ) : Fin b → ℝ :=
  fun i =>
    let s := vecAmax hb v / 6
    if s = 0 then 0 else s * q (v i / s)

/-- Block squared quantization error `‖v - Q(v)‖²`. -/
noncomputable def blockErrSq {b : ℕ} (hb : 0 < b) (q : ℝ → ℝ) (v : Fin b → ℝ) : ℝ :=
  ∑ i : Fin b, (v i - blockQuant hb q v i) ^ 2

/-- Block relative MSE `‖v - Q(v)‖² / ‖v‖²`. -/
noncomputable def blockRelMSE {b : ℕ} (hb : 0 < b) (q : ℝ → ℝ) (v : Fin b → ℝ) : ℝ :=
  blockErrSq hb q v / vecNormSq v

/-- Closed-form worst-case relative MSE `R*(b) = max{(b-1)/(36+25(b-1)), (b-1)/(576+(b-1))}`. -/
noncomputable def Rstar (b : ℕ) : ℝ :=
  max (((b : ℝ) - 1) / (36 + 25 * ((b : ℝ) - 1))) (((b : ℝ) - 1) / (576 + ((b : ℝ) - 1)))

/-- Bitwise inner product parity `⟨i, j⟩ mod 2` over the low `m` bits. -/
def bitDotParity : ℕ → ℕ → ℕ → Bool
  | 0, _, _ => false
  | m + 1, i, j => xor (decide (i % 2 = 1 ∧ j % 2 = 1)) (bitDotParity m (i / 2) (j / 2))

/-- Entry `(i, j)` of the unnormalized Sylvester Hadamard matrix `H_{2^m}` in `{±1}`. -/
def sylvesterEntry (m : ℕ) (i j : ℕ) : ℝ :=
  if bitDotParity m i j then -1 else 1

/-- Convert a Boolean sign into `{+1, -1}`. -/
def signVal (b : Bool) : ℝ :=
  if b then 1 else -1

/-- Forward randomized Hadamard transform `y = (H D / √n) x` for `n = 2^m`. -/
noncomputable def rhtForward (m : ℕ) (d : Fin (2 ^ m) → Bool) (x : Fin (2 ^ m) → ℝ) :
    Fin (2 ^ m) → ℝ :=
  fun i => (1 / Real.sqrt (2 ^ m : ℝ)) *
    ∑ j : Fin (2 ^ m), sylvesterEntry m i.val j.val * (signVal (d j) * x j)

/-- Inverse (transpose) randomized Hadamard transform `x̂ = (D H / √n) y` for `n = 2^m`. -/
noncomputable def rhtInverse (m : ℕ) (d : Fin (2 ^ m) → Bool) (y : Fin (2 ^ m) → ℝ) :
    Fin (2 ^ m) → ℝ :=
  fun j => (1 / Real.sqrt (2 ^ m : ℝ)) * signVal (d j) *
    ∑ i : Fin (2 ^ m), sylvesterEntry m i.val j.val * y i

/-- Helper bound: `r * 2^m₂ + p < 2^(m₁ + m₂)` when `r < 2^m₁` and `p < 2^m₂`. -/
lemma block_idx_lt {m₁ m₂ r p : ℕ} (hr : r < 2 ^ m₁) (hp : p < 2 ^ m₂) :
    r * 2 ^ m₂ + p < 2 ^ (m₁ + m₂) := by
  rw [Nat.pow_add]
  have h1 : (r + 1) * 2 ^ m₂ ≤ 2 ^ m₁ * 2 ^ m₂ := Nat.mul_le_mul_right (2 ^ m₂) hr
  linarith

/-- Extract contiguous block `r` of size `2^m₂` from a vector of length `2^(m₁ + m₂)`. -/
def extractBlock (m₁ m₂ : ℕ) (y : Fin (2 ^ (m₁ + m₂)) → ℝ) (r : Fin (2 ^ m₁)) :
    Fin (2 ^ m₂) → ℝ :=
  fun p => y ⟨r.val * 2 ^ m₂ + p.val, block_idx_lt r.isLt p.isLt⟩

/-- Blockwise E2M1 quantization of a length-`2^(m₁ + m₂)` vector in aligned blocks of size `2^m₂`. -/
noncomputable def quantBlocks (m₁ m₂ : ℕ) (q : ℝ → ℝ) (y : Fin (2 ^ (m₁ + m₂)) → ℝ) :
    Fin (2 ^ (m₁ + m₂)) → ℝ :=
  fun idx =>
    have hb : 0 < 2 ^ m₂ := Nat.two_pow_pos m₂
    have hr : idx.val / 2 ^ m₂ < 2 ^ m₁ := by
      rw [Nat.div_lt_iff_lt_mul hb, ← Nat.pow_add]
      exact idx.isLt
    have hp : idx.val % 2 ^ m₂ < 2 ^ m₂ := Nat.mod_lt idx.val hb
    blockQuant hb q (extractBlock m₁ m₂ y ⟨idx.val / 2 ^ m₂, hr⟩) ⟨idx.val % 2 ^ m₂, hp⟩

/-- Full RHT + block-E2M1 quantization + inverse RHT reconstruction `x̂ = Tᵀ Q(T x)`. -/
noncomputable def rhtReconstruct (m₁ m₂ : ℕ) (q : ℝ → ℝ)
    (d : Fin (2 ^ (m₁ + m₂)) → Bool) (x : Fin (2 ^ (m₁ + m₂)) → ℝ) : Fin (2 ^ (m₁ + m₂)) → ℝ :=
  rhtInverse (m₁ + m₂) d (quantBlocks m₁ m₂ q (rhtForward (m₁ + m₂) d x))

/-- End-to-end rotated relative MSE `‖x - x̂‖² / ‖x‖²`. -/
noncomputable def rhtRelMSE (m₁ m₂ : ℕ) (q : ℝ → ℝ)
    (d : Fin (2 ^ (m₁ + m₂)) → Bool) (x : Fin (2 ^ (m₁ + m₂)) → ℝ) : ℝ :=
  (∑ j : Fin (2 ^ (m₁ + m₂)), (x j - rhtReconstruct m₁ m₂ q d x j) ^ 2) / vecNormSq x

/-- The oblivious adversary vector `x = e₀ + (1/11) e₁`. -/
noncomputable def obliviousAdversary (n : ℕ) : Fin n → ℝ :=
  fun j => if j.val = 0 then 1 else if j.val = 1 then 1 / 11 else 0

/-- Residue-class Rademacher sum `z_q(d) = ∑_{c < 2^m₁} d_{c*2^m₂ + q} x_{c*2^m₂ + q}`. -/
def residueVec (m₁ m₂ : ℕ) (d : Fin (2 ^ (m₁ + m₂)) → Bool)
    (x : Fin (2 ^ (m₁ + m₂)) → ℝ) : Fin (2 ^ m₂) → ℝ :=
  fun qIdx =>
    ∑ c : Fin (2 ^ m₁),
      signVal (d ⟨c.val * 2 ^ m₂ + qIdx.val, block_idx_lt c.isLt qIdx.isLt⟩) *
        x ⟨c.val * 2 ^ m₂ + qIdx.val, block_idx_lt c.isLt qIdx.isLt⟩

/-- Unnormalized size-`2^m` Sylvester Hadamard matrix-vector product `H_{2^m} z`. -/
def hadamardMul (m : ℕ) (z : Fin (2 ^ m) → ℝ) : Fin (2 ^ m) → ℝ :=
  fun p => ∑ qIdx : Fin (2 ^ m), sylvesterEntry m p.val qIdx.val * z qIdx

end HaloUnified.Wave1.Core.H2
