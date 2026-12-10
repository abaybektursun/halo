import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Fin.VecNotation

/-!
# Problem Q5: Shifted Centered Gram-Space Polar Iterations — Optimal Ratio `φ* = √2 - 1`, Exact Commutant Lower Bound, and Certifiability Threshold

Pure numerical linear algebra & floating-point perturbation analysis:
1. `Q5_OptimalCenteredShiftRatio`: Exact universal per-segment optimum `φ* = √2 - 1` via the
   square identity `(3 - 2√2) - φ(1-φ)/(1+φ) = (φ - (√2 - 1))²/(1 + φ)`, exact finite-noise
   centered gain maximizer `t* = √(2(1 - α))` (`0 < α ≤ 1/2`), and monotonicity of the
   Tikhonov-shifted segment map implying greedy optimality across `S` segments.
2. `Q5_CommutantLowerBound`: Closed `2×2` symmetric circulant commutant algebra and an
   exact-algebra universal lower bound over the ENTIRE `(1, 8, 7)` dyadic lattice `𝔽_8`:
   at `a = 7/4`, `b = 49/32` (`κ = 15`), every `x, y ∈ 𝔽_8` incurs orthogonality error
   `≥ 214279 / 4194304 > 0.05` (and `> 0.84 * 2⁻⁸ * 15`), attained at `x = 133/64`, `y = -152/64`.
3. `Q5_GramPerturbationAndCertifiability`: Universal `x / (1 + x)` worst-case lower bound for
   ANY Gram-space algorithm, exact two-sided certifiability threshold `β < 1` (sufficiency via
   multiplicative lower bound `(1 - β)‖Wv‖` and necessity via admissible rank-1 singularity when
   `β ≥ 1`), and unconditional Tikhonov shift rescue capping `κ(W_μ) ≤ G`.
-/

namespace HaloUnified.Wave3.Statements.Q5

/-- Unbounded dyadic floating-point lattice `𝔽_p` with `p`-bit signed integer significand. -/
def InDyadic (p : Nat) (x : ℝ) : Prop :=
  ∃ (m : ℤ) (e : ℤ), |m| < (2 : ℤ) ^ p ∧ x = (m : ℝ) * (2 : ℝ) ^ e

/-- Tikhonov-shifted centered segment output ratio `R(α, r, μ)`. -/
noncomputable def shiftedSegRatio (α r μ : ℝ) : ℝ :=
  let Geff := Real.sqrt ((1 + μ) / (r ^ 2 + μ))
  let φ := α * (Geff - 1)
  r * Geff * (1 - φ) / (1 + φ)

/-- Recursively iterate a schedule `μs : Fin S → ℝ` under a segment map `T : ℝ → ℝ → ℝ`. -/
def runSchedule (T : ℝ → ℝ → ℝ) : {S : Nat} → ℝ → (Fin S → ℝ) → ℝ
  | 0, r0, _ => r0
  | _ + 1, r0, μs => runSchedule T (T r0 (μs 0)) (fun i => μs i.succ)

/-- **Spec Q5.1 (Optimal Centered Shift Ratio `φ* = √2 - 1`, Finite-`α` Maximizer & Greedy Optimality):**
1. *(Universal dimensionless optimum `φ* = √2 - 1`)* For all `φ ∈ [0, 1]`:
   - `(3 - 2 * Real.sqrt 2) - φ * (1 - φ) / (1 + φ) = (φ - (Real.sqrt 2 - 1)) ^ 2 / (1 + φ)`;
   - `φ * (1 - φ) / (1 + φ) ≤ 3 - 2 * Real.sqrt 2`, with equality iff `φ = Real.sqrt 2 - 1`.
2. *(Exact finite-`α` centered maximizer)* For `0 < α ≤ 1 / 2`:
   with `t* = Real.sqrt (2 * (1 - α))`, `G* = 1 + (t* - 1) / α`, and `M* = (3 - α - 2 * t*) / α`:
   `1 ≤ G*`, `G* ≤ 1 + 1 / α`, and for every `G` with `1 ≤ G ≤ 1 + 1 / α`:
   `G * (1 - α * (G - 1)) / (1 + α * (G - 1)) ≤ M*`, with equality iff `G = G*`.
3. *(Monotonicity & greedy schedule optimality)*
   - For `α > 0`, `μ ≥ 0`, and `0 < r₁ ≤ r₂ ≤ 1`: if `α * (Real.sqrt ((1 + μ) / (r₁ ^ 2 + μ)) - 1) < 1`,
     then `shiftedSegRatio α r₁ μ ≤ shiftedSegRatio α r₂ μ`.
   - For any segment map `T : ℝ → ℝ → ℝ` that is nondecreasing in its first argument on `Set.Icc 0 1`
     and preserves `[0, 1]` on an admissible set `A ⊆ ℝ`: if a schedule `μg : Fin S → ℝ` chooses at
     each step `s` a shift in `A` maximizing `T r_s μ` over `μ ∈ A`, then for EVERY schedule
     `μs : Fin S → ℝ` taking values in `A`, `runSchedule T r0 μs ≤ runSchedule T r0 μg`. -/
def Q5_OptimalCenteredShiftRatio_Spec : Prop :=
  (∀ φ : ℝ, 0 ≤ φ → φ ≤ 1 →
    (3 - 2 * Real.sqrt 2) - φ * (1 - φ) / (1 + φ) = (φ - (Real.sqrt 2 - 1)) ^ 2 / (1 + φ) ∧
    φ * (1 - φ) / (1 + φ) ≤ 3 - 2 * Real.sqrt 2 ∧
    (φ * (1 - φ) / (1 + φ) = 3 - 2 * Real.sqrt 2 ↔ φ = Real.sqrt 2 - 1)) ∧
  (∀ α : ℝ, 0 < α → α ≤ 1 / 2 →
    let tStar : ℝ := Real.sqrt (2 * (1 - α))
    let GStar : ℝ := 1 + (tStar - 1) / α
    let MStar : ℝ := (3 - α - 2 * tStar) / α
    1 ≤ GStar ∧ GStar ≤ 1 + 1 / α ∧
    ∀ G : ℝ, 1 ≤ G → G ≤ 1 + 1 / α →
      G * (1 - α * (G - 1)) / (1 + α * (G - 1)) ≤ MStar ∧
      (G * (1 - α * (G - 1)) / (1 + α * (G - 1)) = MStar ↔ G = GStar)) ∧
  (∀ (α μ r1 r2 : ℝ), 0 < α → 0 ≤ μ → 0 < r1 → r1 ≤ r2 → r2 ≤ 1 →
    α * (Real.sqrt ((1 + μ) / (r1 ^ 2 + μ)) - 1) < 1 →
    shiftedSegRatio α r1 μ ≤ shiftedSegRatio α r2 μ) ∧
  (∀ {S : Nat} (T : ℝ → ℝ → ℝ) (A : ℝ → Prop) (r0 : ℝ) (μg μs : Fin S → ℝ),
    0 ≤ r0 → r0 ≤ 1 →
    (∀ r μ, 0 ≤ r → r ≤ 1 → A μ → 0 ≤ T r μ ∧ T r μ ≤ 1) →
    (∀ r1 r2 μ, 0 ≤ r1 → r1 ≤ r2 → r2 ≤ 1 → A μ → T r1 μ ≤ T r2 μ) →
    (∀ i, A (μg i)) → (∀ i, A (μs i)) →
    (∀ (k : Fin S) (μ : ℝ), A μ →
      let rk := runSchedule T r0 (fun j : Fin k.val => μg ⟨j.val, lt_trans j.isLt k.isLt⟩)
      T rk μ ≤ T rk (μg k)) →
    runSchedule T r0 μs ≤ runSchedule T r0 μg)

/-- `2×2` symmetric circulant matrix `[[x, y], [y, x]]`. -/
def circ2 (x y : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  ![![x, y], ![y, x]]

/-- Orthogonal `2×2` Hadamard eigenvector matrix `(1 / √2) * [[1, 1], [1, -1]]`. -/
noncomputable def hadamard2 : Matrix (Fin 2) (Fin 2) ℝ :=
  (1 / Real.sqrt 2) • ![![1, 1], ![1, -1]]

/-- **Spec Q5.2 (Commutant Closure & Exact-Algebra `≥ 0.84 u κ` Lower Bound on `𝔽_8`):**
1. *(Commutant algebra & spectral diagonalization)*
   - `∀ x1 y1 x2 y2, circ2 x1 y1 * circ2 x2 y2 = circ2 (x1 * x2 + y1 * y2) (x1 * y2 + y1 * x2)`;
   - `hadamard2 * hadamard2.transpose = 1`;
   - `∀ x y, hadamard2 * circ2 x y * hadamard2.transpose = Matrix.diagonal ![x + y, x - y]`;
   - `∀ x y a b, hadamard2 * ((circ2 x y * circ2 a b) * (circ2 x y * circ2 a b).transpose - 1) * hadamard2.transpose = Matrix.diagonal ![((x + y) * (a + b)) ^ 2 - 1, ((x - y) * (a - b)) ^ 2 - 1]`.
2. *(Exact-algebra universal lower bound over ALL `x, y ∈ 𝔽_8`)*
   At `a = 7 / 4` and `b = 49 / 32`:
   - `InDyadic 8 a ∧ InDyadic 8 b ∧ (a + b) / (a - b) = 15`;
   - For EVERY `x, y : ℝ` with `InDyadic 8 x` and `InDyadic 8 y`:
     `max (|((x + y) * (a + b)) ^ 2 - 1|) (|((x - y) * (a - b)) ^ 2 - 1|) ≥ (214279 : ℝ) / 4194304`;
   - Threshold consequences:
     `(1 : ℝ) / 20 < (214279 : ℝ) / 4194304` and
     `(84 / 100 : ℝ) * (2 : ℝ) ^ (-8 : ℤ) * 15 < (214279 : ℝ) / 4194304`;
   - Exact attainment at `x = 133 / 64`, `y = -152 / 64` (both in `InDyadic 8`). -/
def Q5_CommutantLowerBound_Spec : Prop :=
  ((∀ x1 y1 x2 y2 : ℝ,
      circ2 x1 y1 * circ2 x2 y2 = circ2 (x1 * x2 + y1 * y2) (x1 * y2 + y1 * x2)) ∧
   hadamard2 * hadamard2.transpose = 1 ∧
   (∀ x y : ℝ,
      hadamard2 * circ2 x y * hadamard2.transpose = Matrix.diagonal ![x + y, x - y]) ∧
   (∀ x y a b : ℝ,
      hadamard2 * ((circ2 x y * circ2 a b) * (circ2 x y * circ2 a b).transpose - 1) *
        hadamard2.transpose =
      Matrix.diagonal ![((x + y) * (a + b)) ^ 2 - 1, ((x - y) * (a - b)) ^ 2 - 1])) ∧
  (let a : ℝ := 7 / 4
   let b : ℝ := 49 / 32
   let Lstar : ℝ := 214279 / 4194304
   InDyadic 8 a ∧ InDyadic 8 b ∧ (a + b) / (a - b) = 15 ∧
   (∀ x y : ℝ, InDyadic 8 x → InDyadic 8 y →
     Lstar ≤ max (|((x + y) * (a + b)) ^ 2 - 1|) (|((x - y) * (a - b)) ^ 2 - 1|)) ∧
   ((1 : ℝ) / 20 < Lstar) ∧
   ((84 / 100 : ℝ) * (2 : ℝ) ^ (-8 : ℤ) * 15 < Lstar) ∧
   (InDyadic 8 (133 / 64) ∧ InDyadic 8 (-152 / 64) ∧
     max (|(((133 / 64 : ℝ) + (-152 / 64)) * (a + b)) ^ 2 - 1|)
         (|(((133 / 64 : ℝ) - (-152 / 64)) * (a - b)) ^ 2 - 1|) = Lstar))

/-- Euclidean inner product on `Fin m → ℝ`. -/
def dotVec {m : Nat} (u v : Fin m → ℝ) : ℝ :=
  ∑ i : Fin m, u i * v i

/-- Euclidean `ℓ₂` norm on `Fin m → ℝ`. -/
noncomputable def norm2 {m : Nat} (v : Fin m → ℝ) : ℝ :=
  Real.sqrt (dotVec v v)

/-- **Spec Q5.3 (Universal Gram Lower Bound `x / (1 + x)`, Exact Certifiability Threshold `β < 1` & Shift Rescue):**
1. *(Universal Gram-algorithm lower bound)* For all `a > 0`, `δ > 0`, letting `x = δ / a`:
   - For EVERY `w : ℝ`, `x / (1 + x) ≤ max (|w ^ 2 * a - 1|) (|w ^ 2 * (a + 2 * δ) - 1|)`;
   - Attained with equality at `w = 1 / Real.sqrt (a + δ)`;
   - For `0 < ε < 1`, `x / (1 + x) ≤ ε ↔ x ≤ ε / (1 - ε)`.
2. *(Optimal centering halves operator spread)* For `0 < Hmin ≤ Hmax` and every `w0 : ℝ`:
   `(Hmax - Hmin) / 2 ≤ max (|Hmax - w0|) (|Hmin - w0|)`, with equality iff `w0 = (Hmin + Hmax) / 2`,
   and `(Hmax - Hmin) / (2 * Hmin) < Hmax / Hmin`.
3. *(Exact two-sided certifiability threshold `β < 1`)* For `m : Nat`, `W : Matrix (Fin m) (Fin m) ℝ`,
   `Hmin > 0`, `ωuR ≥ 0`, with `β = ωuR / Hmin`:
   - *(Sufficiency)* If `β < 1`, `∀ v, Hmin * norm2 v ≤ norm2 (W.mulVec v)`, and
     `E : Matrix (Fin m) (Fin m) ℝ` satisfies `∀ v, norm2 (E.mulVec v) ≤ ωuR * norm2 v`, then
     `∀ v, (1 - β) * norm2 (W.mulVec v) ≤ norm2 ((W + E).mulVec v)`;
   - *(Necessity)* If `1 ≤ β` and `v : Fin m → ℝ` satisfies `v ≠ 0` and `W.mulVec v = Hmin • v`,
     then there exists `E : Matrix (Fin m) (Fin m) ℝ` such that
     `(∀ z, norm2 (E.mulVec z) ≤ ωuR * norm2 z)` yet `(W + E).mulVec v = 0`.
4. *(Tikhonov shift rescue)* For every `G > 1` and every `σ ∈ (0, 1]`:
   - With `μ = 1 / G ^ 2`: `1 / Real.sqrt (1 + μ) ≤ 1 / Real.sqrt (σ ^ 2 + μ)`,
     `1 / Real.sqrt (σ ^ 2 + μ) < G`, and
     `1 ≤ Real.sqrt ((1 + μ) / (σ ^ 2 + μ)) ∧ Real.sqrt ((1 + μ) / (σ ^ 2 + μ)) < Real.sqrt (G ^ 2 + 1)`;
   - With `μ' = 1 / (G ^ 2 - 1)`:
     `1 ≤ Real.sqrt ((1 + μ') / (σ ^ 2 + μ')) ∧ Real.sqrt ((1 + μ') / (σ ^ 2 + μ')) < G`. -/
def Q5_GramPerturbationAndCertifiability_Spec : Prop :=
  (∀ (a δ : ℝ), 0 < a → 0 < δ →
    let x : ℝ := δ / a
    (∀ w : ℝ, x / (1 + x) ≤ max (|w ^ 2 * a - 1|) (|w ^ 2 * (a + 2 * δ) - 1|)) ∧
    (let wStar : ℝ := 1 / Real.sqrt (a + δ)
     max (|wStar ^ 2 * a - 1|) (|wStar ^ 2 * (a + 2 * δ) - 1|) = x / (1 + x)) ∧
    (∀ ε : ℝ, 0 < ε → ε < 1 → (x / (1 + x) ≤ ε ↔ x ≤ ε / (1 - ε)))) ∧
  (∀ (Hmin Hmax w0 : ℝ), 0 < Hmin → Hmin ≤ Hmax →
    (Hmax - Hmin) / 2 ≤ max (|Hmax - w0|) (|Hmin - w0|) ∧
    ((Hmax - Hmin) / 2 = max (|Hmax - w0|) (|Hmin - w0|) ↔ w0 = (Hmin + Hmax) / 2) ∧
    (Hmax - Hmin) / (2 * Hmin) < Hmax / Hmin) ∧
  (∀ {m : Nat} (W : Matrix (Fin m) (Fin m) ℝ) (Hmin ωuR : ℝ),
    0 < Hmin → 0 ≤ ωuR →
    let β : ℝ := ωuR / Hmin
    (β < 1 → (∀ v, Hmin * norm2 v ≤ norm2 (W.mulVec v)) →
      ∀ E : Matrix (Fin m) (Fin m) ℝ, (∀ v, norm2 (E.mulVec v) ≤ ωuR * norm2 v) →
      ∀ v, (1 - β) * norm2 (W.mulVec v) ≤ norm2 ((W + E).mulVec v)) ∧
    (1 ≤ β → ∀ v : Fin m → ℝ, v ≠ 0 → W.mulVec v = Hmin • v →
      ∃ E : Matrix (Fin m) (Fin m) ℝ,
        (∀ z, norm2 (E.mulVec z) ≤ ωuR * norm2 z) ∧ (W + E).mulVec v = 0)) ∧
  (∀ (G σ : ℝ), 1 < G → 0 < σ → σ ≤ 1 →
    let μ : ℝ := 1 / G ^ 2
    let μ' : ℝ := 1 / (G ^ 2 - 1)
    1 / Real.sqrt (1 + μ) ≤ 1 / Real.sqrt (σ ^ 2 + μ) ∧
    1 / Real.sqrt (σ ^ 2 + μ) < G ∧
    1 ≤ Real.sqrt ((1 + μ) / (σ ^ 2 + μ)) ∧
    Real.sqrt ((1 + μ) / (σ ^ 2 + μ)) < Real.sqrt (G ^ 2 + 1) ∧
    1 ≤ Real.sqrt ((1 + μ') / (σ ^ 2 + μ')) ∧
    Real.sqrt ((1 + μ') / (σ ^ 2 + μ')) < G)

end HaloUnified.Wave3.Statements.Q5
