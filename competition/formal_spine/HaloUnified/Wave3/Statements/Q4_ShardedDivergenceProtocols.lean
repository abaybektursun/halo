import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Dimension.Finrank

/-!
# Problem Q4: Sharded Two-Round `f`-Divergence Protocols and Algebraic Mixed-Hessian Rank Lower Bounds

Pure information geometry, monoid algebra, and communication-rank linear algebra:
1. `Q4_UniversalTwoRoundFDivergence`: Exact universal 2-round `2 + 2`-scalar sharded protocol
   for ANY differentiable `f`-divergence `D_f(p, q) = ∑ q_i f(p_i / q_i)` reproducing both the
   value and EVERY local coordinate derivative with zero extra rounds; plus the folded max-shift
   associative commutative monoid with guarded empty-shard identity avoiding `-∞ - (-∞)` cancellation.
2. `Q4_AbelsonAndMultiRoundRankLowerBound`: Linear-algebraic rank lower bounds for smooth sharded
   protocols — 1-round Abelson bound `rank H ≤ k` (not `k²`), horizontally stacked Nerode bound
   `rank S ≤ k`, multi-round bound `rank H_st ≤ ∑_r m_r`, and round-1 fiber bound `≤ ∑_{r ≠ 0} m_r`.
3. `Q4_PointwiseRankFourAndStackedSeparation`: Universal pointwise mixed-Hessian rank `≤ 4` for
   all exponentially-normalized separable objectives, exact 4-function linear independence certifying pointwise
   rank 4 for symmetric Jensen–Shannon divergence `JSD_{1/2}`, and unbounded stacked rank `n` for
   every `n ≥ 1` proving 1-round impossibility for `JSD_{1/2}`.
-/

namespace HaloUnified.Wave3.Statements.Q4

/-- Partition sum `Z(x) = ∑ exp(x_i)`. -/
noncomputable def Zsum {M : Nat} (x : Fin M → ℝ) : ℝ :=
  ∑ i : Fin M, Real.exp (x i)

/-- Exponentially normalized distribution `p_i = exp(x_i) / Z(x)`. -/
noncomputable def expProb {M : Nat} (x : Fin M → ℝ) (i : Fin M) : ℝ :=
  Real.exp (x i) / Zsum x

/-- Smooth `f`-divergence `D_f(x, y) = ∑ q_i * f(p_i / q_i)` on unnormalized real vectors. -/
noncomputable def fDiv {M : Nat} (f : ℝ → ℝ) (x y : Fin M → ℝ) : ℝ :=
  ∑ i : Fin M, expProb y i * f (expProb x i / expProb y i)

/-- Stabilized folded max-shift state (`none` represents an empty shard; `some (m, S)` stores
running maximum `m` and shifted sum `S`). -/
abbrev MaxShiftState := Option (ℝ × ℝ)

/-- Associative, commutative folded max-shift merge with guarded empty-shard identity. -/
noncomputable def maxShiftMerge : MaxShiftState → MaxShiftState → MaxShiftState
  | none, b => b
  | a, none => a
  | some (m1, s1), some (m2, s2) =>
      let M := max m1 m2
      some (M, s1 * Real.exp (m1 - M) + s2 * Real.exp (m2 - M))

/-- Invariant value recovered from a stabilized max-shift state. -/
noncomputable def maxShiftEval : MaxShiftState → ℝ
  | none => 0
  | some (m, s) => s * Real.exp m

/-- **Spec Q4.1 (Universal 2-Round `2 + 2`-Scalar `f`-Divergence Protocol & Folded Max-Shift Monoid):**
1. *(Universal 2-round `2 + 2`-scalar value & coordinate-derivative identities)*
   For any `M ≥ 1`, shard count `P ≥ 1`, shard assignment `shard : Fin M → Fin P`, vectors
   `x, y : Fin M → ℝ`, and ANY `f, f' : ℝ → ℝ` with `∀ r > 0, HasDerivAt f (f' r) r`:
   defining Round-1 shard sums `Zp_s = ∑_{shard i = s} exp(x_i)`, `Zq_s = ∑_{shard i = s} exp(y_i)`
   and Round-2 shard sums `Ap_s = ∑_{shard i = s} p_i f'(r_i)`, `Aq_s = ∑_{shard i = s} q_i (f(r_i) - r_i f'(r_i))`:
   - `∑ s, Zp_s = Zsum x` and `∑ s, Zq_s = Zsum y`;
   - `fDiv f x y = (∑ s, Ap_s) + (∑ s, Aq_s)`;
   - `∀ j : Fin M, HasDerivAt (fun t => fDiv f (Function.update x j t) y) (p j * (f' (r j) - ∑ s, Ap_s)) (x j)`;
   - `∀ j : Fin M, HasDerivAt (fun t => fDiv f x (Function.update y j t)) (q j * (f (r j) - r j * f' (r j) - ∑ s, Aq_s)) (y j)`.
2. *(Folded max-shift associative commutative monoid)*
   - `maxShiftMerge none a = a` and `maxShiftMerge a none = a`;
   - `maxShiftMerge a b = maxShiftMerge b a`;
   - `maxShiftMerge (maxShiftMerge a b) c = maxShiftMerge a (maxShiftMerge b c)`;
   - `∀ m1 m2 : ℝ, 0 < Real.exp (m1 - max m1 m2) ∧ Real.exp (m1 - max m1 m2) ≤ 1`;
   - `∀ a b : MaxShiftState, maxShiftEval (maxShiftMerge a b) = maxShiftEval a + maxShiftEval b`. -/
def Q4_UniversalTwoRoundFDivergence_Spec : Prop :=
  (∀ {M P : Nat} [NeZero M] (shard : Fin M → Fin P) (x y : Fin M → ℝ) (f f' : ℝ → ℝ),
    (∀ r : ℝ, 0 < r → HasDerivAt f (f' r) r) →
    let ZpShard : Fin P → ℝ := fun s => ∑ i : Fin M, if shard i = s then Real.exp (x i) else 0
    let ZqShard : Fin P → ℝ := fun s => ∑ i : Fin M, if shard i = s then Real.exp (y i) else 0
    let p := expProb x
    let q := expProb y
    let r : Fin M → ℝ := fun i => p i / q i
    let ApShard : Fin P → ℝ := fun s => ∑ i : Fin M, if shard i = s then p i * f' (r i) else 0
    let AqShard : Fin P → ℝ := fun s =>
      ∑ i : Fin M, if shard i = s then q i * (f (r i) - r i * f' (r i)) else 0
    let Ap : ℝ := ∑ s : Fin P, ApShard s
    let Aq : ℝ := ∑ s : Fin P, AqShard s
    (∑ s : Fin P, ZpShard s) = Zsum x ∧
    (∑ s : Fin P, ZqShard s) = Zsum y ∧
    fDiv f x y = Ap + Aq ∧
    (∀ j : Fin M, HasDerivAt (fun t => fDiv f (Function.update x j t) y)
      (p j * (f' (r j) - Ap)) (x j)) ∧
    (∀ j : Fin M, HasDerivAt (fun t => fDiv f x (Function.update y j t))
      (q j * (f (r j) - r j * f' (r j) - Aq)) (y j))) ∧
  ((∀ a : MaxShiftState, maxShiftMerge none a = a ∧ maxShiftMerge a none = a) ∧
   (∀ a b : MaxShiftState, maxShiftMerge a b = maxShiftMerge b a) ∧
   (∀ a b c : MaxShiftState,
     maxShiftMerge (maxShiftMerge a b) c = maxShiftMerge a (maxShiftMerge b c)) ∧
   (∀ m1 m2 : ℝ, 0 < Real.exp (m1 - max m1 m2) ∧ Real.exp (m1 - max m1 m2) ≤ 1) ∧
   (∀ a b : MaxShiftState, maxShiftEval (maxShiftMerge a b) = maxShiftEval a + maxShiftEval b))

/-- **Spec Q4.2 (Abelson 1-Round, Stacked Nerode, Multi-Round & Fiber Mixed-Hessian Rank Bounds):**
1. *(1-round Abelson rank bound `≤ k`, not `k²`)* For any `DA_s : Matrix (Fin k) (Fin ns) ℝ`,
   `Φ_st : Matrix (Fin k) (Fin k) ℝ`, `DA_t : Matrix (Fin k) (Fin nt) ℝ`:
   `(DA_sᵀ * Φ_st * DA_t).rank ≤ k`.
2. *(Stacked / Nerode mixed-Hessian rank bound `≤ k`)* For any fixed `DA_s : Matrix (Fin k) (Fin ns) ℝ`
   and any `J`-indexed family `B : Fin J → Matrix (Fin k) (Fin nt) ℝ`, the horizontally stacked matrix
   `S : Matrix (Fin ns) (Fin J × Fin nt) ℝ` with `S i (w, j) = (DA_sᵀ * B w) i j` satisfies `S.rank ≤ k`.
3. *(Multi-round communication rank bound & round-1 fiber bound)* For `R ≥ 1` rounds with per-round
   scalar counts `m : Fin R → Nat`, round Jacobians `J_round : ∀ r : Fin R, Matrix (Fin (m r)) (Fin nt) ℝ`,
   stacked Jacobian `J_stack : Matrix (Sigma (fun r : Fin R => Fin (m r))) (Fin nt) ℝ` given by
   `J_stack ⟨r, a⟩ j = J_round r a j`, any broadcast-combination matrix `C : Matrix (Fin Ntot) _ ℝ`,
   and decoder Jacobian `G_β : Matrix (Fin ns) (Fin Ntot) ℝ`:
   with `H_st = G_β * (C * J_stack)`:
   - `H_st.rank ≤ ∑ r : Fin R, m r`;
   - Restricting `H_st.mulVecLin` to the round-1 fiber `T = LinearMap.ker (J_round 0).mulVecLin`,
     `Module.finrank ℝ (LinearMap.range (H_st.mulVecLin.domRestrict T)) ≤ ∑ r ∈ Finset.univ.erase (0 : Fin R), m r`. -/
def Q4_AbelsonAndMultiRoundRankLowerBound_Spec : Prop :=
  (∀ {k ns nt : Nat} (DA_s : Matrix (Fin k) (Fin ns) ℝ)
    (Φ_st : Matrix (Fin k) (Fin k) ℝ) (DA_t : Matrix (Fin k) (Fin nt) ℝ),
    (DA_s.transpose * Φ_st * DA_t).rank ≤ k) ∧
  (∀ {k ns nt J : Nat} (DA_s : Matrix (Fin k) (Fin ns) ℝ)
    (B : Fin J → Matrix (Fin k) (Fin nt) ℝ),
    let S : Matrix (Fin ns) (Fin J × Fin nt) ℝ :=
      Matrix.of (fun i wj => (DA_s.transpose * B wj.1) i wj.2)
    S.rank ≤ k) ∧
  (∀ {R ns nt Ntot : Nat} [NeZero R] (m : Fin R → Nat)
    (J_round : ∀ r : Fin R, Matrix (Fin (m r)) (Fin nt) ℝ)
    (C : Matrix (Fin Ntot) (Sigma (fun r : Fin R => Fin (m r))) ℝ)
    (G_β : Matrix (Fin ns) (Fin Ntot) ℝ),
    let J_stack : Matrix (Sigma (fun r : Fin R => Fin (m r))) (Fin nt) ℝ :=
      Matrix.of (fun ra j => J_round ra.1 ra.2 j)
    let H_st : Matrix (Fin ns) (Fin nt) ℝ := G_β * (C * J_stack)
    let T : Submodule ℝ (Fin nt → ℝ) := LinearMap.ker (J_round 0).mulVecLin
    H_st.rank ≤ (∑ r : Fin R, m r) ∧
    Module.finrank ℝ (LinearMap.range (H_st.mulVecLin.domRestrict T)) ≤
      ∑ r ∈ Finset.univ.erase (0 : Fin R), m r)

/-- Log-ratio generator `g(σ) = f(exp σ)` for symmetric Jensen–Shannon divergence `JSD_{1/2}`. -/
noncomputable def jsdG (σ : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (Real.exp σ * (σ + Real.log 2 - Real.log (Real.exp σ + 1)) +
    Real.log 2 - Real.log (Real.exp σ + 1))

/-- First derivative `g'(σ)` of `jsdG`. -/
noncomputable def jsdGp (σ : ℝ) : ℝ :=
  (1 / 2 : ℝ) * Real.exp σ * (σ + Real.log 2 - Real.log (Real.exp σ + 1))

/-- Second derivative `g''(σ)` of `jsdG`. -/
noncomputable def jsdGpp (σ : ℝ) : ℝ :=
  jsdGp σ + (1 / 2 : ℝ) * Real.exp σ / (Real.exp σ + 1)

/-- Normalized derivative curve `h(u) = (1/2) (u + log 2 - log(exp u + 1))` of `JSD_{1/2}`. -/
noncomputable def jsdH (u : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (u + Real.log 2 - Real.log (Real.exp u + 1))

/-- **Spec Q4.3 (Universal Pointwise Rank `≤ 4`, Exact Rank-4 Attainment & Unbounded Stacked Rank for `JSD_{1/2}`):**
1. *(Universal pointwise rank `≤ 4`)* For any `ns, nt : Nat` and matrices
   `R_s, E_s : Matrix (Fin 2) (Fin (2 * ns)) ℝ` and `R_t, Y_t : Matrix (Fin 2) (Fin (2 * nt)) ℝ`:
   `(R_sᵀ * Y_t + E_sᵀ * R_t).rank ≤ 4`.
2. *(Exact 4-function linear independence for `JSD_{1/2}`)*
   - `∀ σ : ℝ, HasDerivAt jsdG (jsdGp σ) σ ∧ HasDerivAt jsdGp (jsdGpp σ) σ`;
   - With `r₁ σ = (exp σ, 0)`, `r₂ σ = (0, 1)`, `r₃ σ = (-jsdGpp σ, jsdGpp σ - jsdGp σ)`,
     `r₄ σ = (jsdGpp σ - jsdGp σ, 2 * jsdGp σ - jsdG σ - jsdGpp σ)`:
     for any `c1 c2 c3 c4 : ℝ`, if
     `(∀ σ : ℝ, c1 * Real.exp σ + c3 * (-jsdGpp σ) + c4 * (jsdGpp σ - jsdGp σ) = 0)` and
     `(∀ σ : ℝ, c2 + c3 * (jsdGpp σ - jsdGp σ) + c4 * (2 * jsdGp σ - jsdG σ - jsdGpp σ) = 0)`,
     then `c1 = 0 ∧ c2 = 0 ∧ c3 = 0 ∧ c4 = 0`.
3. *(Unbounded stacked rank `n` for every `n ≥ 1`, refuting any fixed-`k` 1-round protocol for `JSD_{1/2}`)*
   For every `n : Nat` and every injective `d : Fin n → ℝ`:
   - For any `c : Fin n → ℝ` and `c0 : ℝ`, if `∀ s : ℝ, (∑ i : Fin n, c i * jsdH (d i - s)) + c0 = 0`,
     then `(∀ i, c i = 0) ∧ c0 = 0`;
   - There exists `s : Fin n → ℝ` such that the `n × n` evaluation matrix
     `M = Matrix.of (fun i j : Fin n => jsdH (d i - s j))` has full rank `M.rank = n`. -/
def Q4_PointwiseRankFourAndStackedSeparation_Spec : Prop :=
  (∀ {ns nt : Nat} (R_s E_s : Matrix (Fin 2) (Fin (2 * ns)) ℝ)
    (R_t Y_t : Matrix (Fin 2) (Fin (2 * nt)) ℝ),
    (R_s.transpose * Y_t + E_s.transpose * R_t).rank ≤ 4) ∧
  ((∀ σ : ℝ, HasDerivAt jsdG (jsdGp σ) σ ∧ HasDerivAt jsdGp (jsdGpp σ) σ) ∧
   (∀ c1 c2 c3 c4 : ℝ,
     (∀ σ : ℝ, c1 * Real.exp σ + c3 * (-jsdGpp σ) + c4 * (jsdGpp σ - jsdGp σ) = 0) →
     (∀ σ : ℝ, c2 + c3 * (jsdGpp σ - jsdGp σ) + c4 * (2 * jsdGp σ - jsdG σ - jsdGpp σ) = 0) →
     c1 = 0 ∧ c2 = 0 ∧ c3 = 0 ∧ c4 = 0)) ∧
  (∀ {n : Nat} (d : Fin n → ℝ), Function.Injective d →
    (∀ (c : Fin n → ℝ) (c0 : ℝ),
      (∀ s : ℝ, (∑ i : Fin n, c i * jsdH (d i - s)) + c0 = 0) →
      (∀ i : Fin n, c i = 0) ∧ c0 = 0) ∧
    (∃ s : Fin n → ℝ,
      (Matrix.of (fun i j : Fin n => jsdH (d i - s j))).rank = n))

end HaloUnified.Wave3.Statements.Q4
