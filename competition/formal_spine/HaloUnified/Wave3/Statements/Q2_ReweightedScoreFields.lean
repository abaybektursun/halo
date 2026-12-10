import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Fintype.Pi

/-!
# Problem Q2: Gated Importance-Ratio Reweighting, Covariance-Filtered Score Fields, and Truncation Frontiers

Pure probability theory & stochastic variational calculus:
1. `Q2_GatedReweightingPotential`: Exact expectation identity for leave-one-out score estimators
   augmented on the all-zero payoff event `D` by an independent auxiliary mean `Γ` and baseline `b`,
   conservative increasing concave potential `Φ` for binary payoffs, and an explicit graded-payoff
   inner-product sign reversal `⟨E[U_gated], ∇J⟩ < -5 ‖∇J‖²` alongside a sharp `b / G` value-loss bound.
2. `Q2_CovarianceGateReversal`: General `ℓ₂` pathwise change bound `≤ √2 (m / G) max |A_g|` for
   detaching `m` samples, explicit covariance-filtered top-1 detachment direction reversal
   `⟨E[U_gated], ∇J⟩ < -10 ‖∇J‖²` on `G = 4` binary-payoff draws, and nonzero drift under flat payoffs.
3. `Q2_TruncationFrontierAndGuardImpossibility`: Exact tight variance frontier for truncated
   mean-one nonnegative ratios `E[(ρ - c)⁺]` with two-point attainment on both branches, and a
   universal impossibility theorem proving no log-variance threshold and no finite `N`-draw test
   can uniformly bound truncation mass loss.
-/

namespace HaloUnified.Wave3.Statements.Q2

/-- Product probability weight of an i.i.d. `G`-tuple of outcomes from `Fin Ω`. -/
def tupleProb {Ω G : Nat} (p : Fin Ω → ℝ) (ω : Fin G → Fin Ω) : ℝ :=
  ∏ g : Fin G, p (ω g)

/-- Leave-one-out centered score estimator on a `G`-tuple (`G ≥ 2`). -/
noncomputable def uLOO {Ω G d : Nat} (R : Fin Ω → ℝ) (s : Fin Ω → Fin d → ℝ)
    (ω : Fin G → Fin Ω) (j : Fin d) : ℝ :=
  ((1 : ℝ) / (G : ℝ)) *
    ∑ g : Fin G,
      (R (ω g) - ((∑ g' : Fin G, R (ω g')) - R (ω g)) / ((G : ℝ) - 1)) * s (ω g) j

/-- Gated reweighted score estimator: coincides with `uLOO` outside the all-zero event
`D = {∀ g, R (ω g) = 0}`, and replaces `D` with auxiliary mean `a * Γ` and baseline push `-b`. -/
noncomputable def uGated {Ω G d : Nat} (R : Fin Ω → ℝ) (s : Fin Ω → Fin d → ℝ)
    (a b : ℝ) (Γ : Fin d → ℝ) (ω : Fin G → Fin Ω) (j : Fin d) : ℝ :=
  if ∀ g : Fin G, R (ω g) = 0 then
    a * Γ j - b * (((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G, s (ω g) j)
  else
    uLOO R s ω j

/-- Scalar conservative potential `Φ(x) = x - c (1-x)^(G+1)/(G+1) - b (1-x)^G/G`. -/
noncomputable def replayPotential (G : Nat) (c b x : ℝ) : ℝ :=
  x - c * (1 - x) ^ (G + 1) / ((G + 1 : Nat) : ℝ) - b * (1 - x) ^ G / (G : ℝ)

/-- **Spec Q2.1 (Exact Gated Expectation Bias, Conservative Potential & Graded Sign Reversal):**
1. *(Exact expectation)* For `G ≥ 2`, probability weights `p` on `Fin Ω`, nonnegative payoffs `R`,
   and zero-mean scores `s` (`∑ ω, p ω * s ω j = 0`):
   `E[uLOO]_j = gradJ j`, and
   `E[uGated]_j = gradJ j + a * P0 ^ G * Γ j + b * P0 ^ (G - 1) * gradPpos j`.
2. *(Conservative potential)* For `G ≥ 2`, `c ≥ 0`, `b ≥ 0`, and `x ∈ [0, 1]`:
   `deriv (replayPotential G c b) x = 1 + c * (1 - x)^G + b * (1 - x)^(G - 1) ≥ 1` and
   `deriv (deriv (replayPotential G c b)) x = -(c * (G : ℝ) * (1 - x)^(G - 1) + b * ((G - 1 : Nat) : ℝ) * (1 - x)^(G - 2)) ≤ 0`.
3. *(Graded-payoff sign reversal & suboptimality bound)*
   - For the 3-outcome law with probabilities `(1/5, 2/5, 2/5)`, payoffs `(499/1000, 1, 0)`,
     categorical scores `s(0) = (4/5, -4/5)` and `s(1) = s(2) = (-1/5, 1/5)`, group size `G = 4`,
     and conditional positive-payoff baseline `b = ((1/5)*(499/1000) + (2/5)*1) / ((3/5)*4)`:
     the baseline-only gated expectation `eu j = gradJ j + b * (2/5)^3 * gradPpos j` satisfies
     `0 < ∑ j, (gradJ j)^2` and `∑ j, eu j * gradJ j < -5 * ∑ j, (gradJ j)^2`.
   - For any `G ≥ 1`, `b ≥ 0`, `P0₁, P0₂ ∈ [0, 1]`, if
     `J₁ + (b / G) * (1 - P0₁^G) ≥ J₂ + (b / G) * (1 - P0₂^G)`, then `J₁ ≥ J₂ - b / G`. -/
def Q2_GatedReweightingPotential_Spec : Prop :=
  (∀ {Ω G d : Nat} (p : Fin Ω → ℝ) (R : Fin Ω → ℝ) (s : Fin Ω → Fin d → ℝ)
    (a b : ℝ) (Γ : Fin d → ℝ),
    2 ≤ G →
    (∀ ω, 0 ≤ p ω) → (∑ ω : Fin Ω, p ω = 1) →
    (∀ ω, 0 ≤ R ω) →
    (∀ j : Fin d, ∑ ω : Fin Ω, p ω * s ω j = 0) →
    let gradJ : Fin d → ℝ := fun j => ∑ ω : Fin Ω, p ω * R ω * s ω j
    let P0 : ℝ := ∑ ω : Fin Ω, if R ω = 0 then p ω else 0
    let gradPpos : Fin d → ℝ := fun j => ∑ ω : Fin Ω, if 0 < R ω then p ω * s ω j else 0
    ∀ j : Fin d,
      (∑ ω : Fin G → Fin Ω, tupleProb p ω * uLOO R s ω j) = gradJ j ∧
      (∑ ω : Fin G → Fin Ω, tupleProb p ω * uGated R s a b Γ ω j) =
        gradJ j + a * P0 ^ G * Γ j + b * P0 ^ (G - 1) * gradPpos j) ∧
  (∀ (G : Nat) (c b x : ℝ), 2 ≤ G → 0 ≤ c → 0 ≤ b → 0 ≤ x → x ≤ 1 →
    deriv (replayPotential G c b) x = 1 + c * (1 - x) ^ G + b * (1 - x) ^ (G - 1) ∧
    1 ≤ deriv (replayPotential G c b) x ∧
    deriv (deriv (replayPotential G c b)) x =
      -(c * (G : ℝ) * (1 - x) ^ (G - 1) + b * ((G - 1 : Nat) : ℝ) * (1 - x) ^ (G - 2)) ∧
    deriv (deriv (replayPotential G c b)) x ≤ 0) ∧
  (let p : Fin 3 → ℝ := ![1 / 5, 2 / 5, 2 / 5]
   let R : Fin 3 → ℝ := ![499 / 1000, 1, 0]
   let s : Fin 3 → Fin 2 → ℝ :=
     ![![4 / 5, -4 / 5], ![-1 / 5, 1 / 5], ![-1 / 5, 1 / 5]]
   let gradJ : Fin 2 → ℝ := fun j => ∑ ω : Fin 3, p ω * R ω * s ω j
   let gradPpos : Fin 2 → ℝ := fun j => ∑ ω : Fin 3, if 0 < R ω then p ω * s ω j else 0
   let P0 : ℝ := 2 / 5
   let b : ℝ := ((1 / 5 : ℝ) * (499 / 1000) + (2 / 5) * 1) / (((3 / 5 : ℝ)) * 4)
   let eu : Fin 2 → ℝ := fun j => gradJ j + b * P0 ^ 3 * gradPpos j
   0 < (∑ j : Fin 2, gradJ j ^ 2) ∧
   (∑ j : Fin 2, eu j * gradJ j) < -5 * (∑ j : Fin 2, gradJ j ^ 2)) ∧
  (∀ (G : Nat) (J1 J2 P01 P02 b : ℝ),
    1 ≤ G → 0 ≤ b → 0 ≤ P01 → P01 ≤ 1 → 0 ≤ P02 → P02 ≤ 1 →
    J1 + (b / (G : ℝ)) * (1 - P01 ^ G) ≥ J2 + (b / (G : ℝ)) * (1 - P02 ^ G) →
    J1 ≥ J2 - b / (G : ℝ))

/-- Categorical score vector `s(a)_b = δ_{a,b} - p_b`. -/
def catScore {K : Nat} (p : Fin K → ℝ) (a b : Fin K) : ℝ :=
  (if b = a then 1 else 0) - p b

/-- Outcome probability on `Fin 2 × Bool` for category distribution `(p0, 1 - p0)` and
Bernoulli payoff means `(q0, q1)`. -/
def binOutcomeProb (p0 q0 q1 : ℝ) (o : Fin 2 × Bool) : ℝ :=
  let pa := if o.1 = 0 then p0 else 1 - p0
  let qa := if o.1 = 0 then q0 else q1
  pa * (if o.2 then qa else 1 - qa)

/-- Leave-one-out centered payoff for index `g : Fin 4` in a 4-sample group. -/
noncomputable def looAdv4 (ω : Fin 4 → Fin 2 × Bool) (g : Fin 4) : ℝ :=
  let R : Fin 4 → ℝ := fun i => if (ω i).2 then 1 else 0
  R g - ((∑ i : Fin 4, R i) - R g) / 3

/-- Normalized batch-covariance score `C_g = (1_{a_g = 0} - n_0 / 4) * A_g` on `Fin 4`
(positive scalar multiple `1 / (log p0 - log p1)` of the centered log-probability covariance
whenever `p0 > 1 / 2`). -/
noncomputable def batchCovScore4 (ω : Fin 4 → Fin 2 × Bool) (g : Fin 4) : ℝ :=
  let ind0 : Fin 4 → ℝ := fun i => if (ω i).1 = 0 then 1 else 0
  (ind0 g - (∑ i : Fin 4, ind0 i) / 4) * looAdv4 ω g

/-- Deterministic index-tie-broken first maximizer among `Fin 4` for the batch-covariance score,
detaching sample `g` iff it is the first maximizer and its score is strictly positive. -/
noncomputable def detTop1Cov4 (ω : Fin 4 → Fin 2 × Bool) (g : Fin 4) : Bool :=
  let C := batchCovScore4 ω
  decide (0 < C g ∧ (∀ i : Fin 4, C i ≤ C g) ∧ (∀ i : Fin 4, i < g → C i < C g))

/-- Exact expectation of the ungated LOO estimator on `G = 4` binary-payoff draws. -/
noncomputable def expUngated4 (p0 q0 q1 : ℝ) (j : Fin 2) : ℝ :=
  let p : Fin 2 → ℝ := ![p0, 1 - p0]
  ∑ ω : Fin 4 → Fin 2 × Bool,
    (∏ g : Fin 4, binOutcomeProb p0 q0 q1 (ω g)) *
      (((1 : ℝ) / 4) * ∑ g : Fin 4, looAdv4 ω g * catScore p (ω g).1 j)

/-- Exact expectation of the top-1 covariance-gated estimator on `G = 4` binary-payoff draws. -/
noncomputable def expCovGated4 (p0 q0 q1 : ℝ) (j : Fin 2) : ℝ :=
  let p : Fin 2 → ℝ := ![p0, 1 - p0]
  ∑ ω : Fin 4 → Fin 2 × Bool,
    (∏ g : Fin 4, binOutcomeProb p0 q0 q1 (ω g)) *
      (((1 : ℝ) / 4) * ∑ g : Fin 4,
        (if detTop1Cov4 ω g then (0 : ℝ) else looAdv4 ω g) * catScore p (ω g).1 j)

/-- **Spec Q2.2 (Covariance-Gated Pathwise Bound, Explicit Direction Reversal & Flat-Payoff Drift):**
1. *(General `ℓ₂` pathwise change bound)* For any `K ≥ 1`, `G ≥ 1`, distribution `p` on `Fin K`,
   arbitrary centered weights `A : Fin G → ℝ` bounded by `|A g| ≤ M`, categories `act : Fin G → Fin K`,
   and any detachment mask `det : Fin G → Bool` with `m = #{g | det g = true}`:
   `∀ a, ∑ b, (catScore p a b)^2 ≤ 2`, and the `ℓ₂` difference between the gated and ungated
   sample-averaged score vectors is at most `√2 * m * M / G`.
2. *(Explicit direction reversal `< -10 ‖∇J‖²`)* At `p0 = 9/10`, `q0 = 51/100`, `q1 = 49/100`:
   with `gradJ j = p0 * q0 * catScore p 0 j + (1 - p0) * q1 * catScore p 1 j`,
   - `∀ j, expUngated4 (9/10) (51/100) (49/100) j = gradJ j`;
   - `0 < ∑ j, (gradJ j)^2`;
   - `∑ j, expCovGated4 (9/10) (51/100) (49/100) j * gradJ j < -10 * ∑ j, (gradJ j)^2`.
3. *(Flat-payoff nonzero entropy-raising drift)* At `p0 = 9/10`, `q0 = 1/2`, `q1 = 1/2`:
   `∀ j, expUngated4 (9/10) (1/2) (1/2) j = 0`, yet
   `expCovGated4 (9/10) (1/2) (1/2) 1 - expCovGated4 (9/10) (1/2) (1/2) 0 > 0`. -/
def Q2_CovarianceGateReversal_Spec : Prop :=
  (∀ {K G : Nat} (p : Fin K → ℝ) (A : Fin G → ℝ) (act : Fin G → Fin K)
    (det : Fin G → Bool) (M : ℝ),
    1 ≤ G → 0 ≤ M →
    (∀ b, 0 ≤ p b) → (∑ b : Fin K, p b = 1) → (∀ g, |A g| ≤ M) →
    (∀ a : Fin K, ∑ b : Fin K, (catScore p a b) ^ 2 ≤ 2) ∧
    let m : Nat := (Finset.univ.filter (fun g : Fin G => det g = true)).card
    let diff : Fin K → ℝ := fun b =>
      ((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G,
        (if det g then (0 : ℝ) else A g) * catScore p (act g) b -
      ((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G, A g * catScore p (act g) b
    Real.sqrt (∑ b : Fin K, diff b ^ 2) ≤ Real.sqrt 2 * (m : ℝ) * M / (G : ℝ)) ∧
  (let p : Fin 2 → ℝ := ![9 / 10, 1 / 10]
   let gradJ : Fin 2 → ℝ := fun j =>
     (9 / 10 : ℝ) * (51 / 100) * catScore p 0 j + (1 / 10 : ℝ) * (49 / 100) * catScore p 1 j
   (∀ j : Fin 2, expUngated4 (9 / 10) (51 / 100) (49 / 100) j = gradJ j) ∧
   0 < (∑ j : Fin 2, gradJ j ^ 2) ∧
   (∑ j : Fin 2, expCovGated4 (9 / 10) (51 / 100) (49 / 100) j * gradJ j) <
     -10 * (∑ j : Fin 2, gradJ j ^ 2)) ∧
  ((∀ j : Fin 2, expUngated4 (9 / 10) (1 / 2) (1 / 2) j = 0) ∧
   0 < expCovGated4 (9 / 10) (1 / 2) (1 / 2) 1 - expCovGated4 (9 / 10) (1 / 2) (1 / 2) 0)

/-- Sharp variance-based truncation frontier `B(c, V)` for mean-one nonnegative random variables. -/
noncomputable def scarfBound (c V : ℝ) : ℝ :=
  if V ≤ 2 * c - 1 then
    (Real.sqrt (V + (c - 1) ^ 2) - (c - 1)) / 2
  else
    1 - c / (1 + V)

/-- **Spec Q2.3 (Exact Truncation Variance Frontier & Uniform Guard Impossibility):**
1. *(Pointwise quadratic bound & exact tight frontier)* For any `c > 1`:
   - `∀ r : ℝ, 0 ≤ r → max (r - c) 0 ≤ (r - 1) ^ 2 / (4 * (c - 1))`;
   - For any finite distribution `(w, ρ)` on `Fin n` with `w ≥ 0`, `∑ w = 1`, `ρ ≥ 0`, `∑ w * ρ = 1`,
     and variance `V = ∑ w * (ρ - 1)^2`:
     `∑ i, w i * max (ρ i - c) 0 ≤ scarfBound c V` and `scarfBound c V ≤ V / (4 * (c - 1))`;
   - *(Exact two-point attainment)* For every `c > 1` and `V ≥ 0`, there exist `w, ρ : Fin 2 → ℝ`
     with `w ≥ 0`, `∑ w = 1`, `ρ ≥ 0`, `∑ w * ρ = 1`, `∑ w * (ρ - 1)^2 = V`, and
     `∑ i, w i * max (ρ i - c) 0 = scarfBound c V`.
2. *(Universal log-variance & finite-sample staleness-guard impossibility)*
   For EVERY log-variance budget `σ2_max > 0`, EVERY truncation threshold `c > 1`, EVERY target
   mass-loss fraction `η ∈ (0, 1)`, EVERY sample budget `N : Nat`, and EVERY failure tolerance
   `δ ∈ (0, 1)`: there exist `q, a, b : ℝ` with `0 < q < 1` and `0 < a < c < b` such that:
   - unit mean: `(1 - q) * a + q * b = 1`;
   - passes log-variance guard: `q * (1 - q) * (Real.log (b / a)) ^ 2 ≤ σ2_max`;
   - evades any `N`-sample detector with probability `≥ 1 - δ`: `(1 - q) ^ N ≥ 1 - δ`;
   - yet truncation at `c` destroys at least fraction `η` of mass: `q * (b - c) ≥ η`. -/
def Q2_TruncationFrontierAndGuardImpossibility_Spec : Prop :=
  (∀ (c : ℝ), 1 < c →
    (∀ r : ℝ, 0 ≤ r → max (r - c) 0 ≤ (r - 1) ^ 2 / (4 * (c - 1))) ∧
    (∀ {n : Nat} (w ρ : Fin n → ℝ),
      (∀ i, 0 ≤ w i) → (∑ i : Fin n, w i = 1) →
      (∀ i, 0 ≤ ρ i) → (∑ i : Fin n, w i * ρ i = 1) →
      let V : ℝ := ∑ i : Fin n, w i * (ρ i - 1) ^ 2
      (∑ i : Fin n, w i * max (ρ i - c) 0) ≤ scarfBound c V ∧
      scarfBound c V ≤ V / (4 * (c - 1))) ∧
    (∀ V : ℝ, 0 ≤ V →
      ∃ (w ρ : Fin 2 → ℝ),
        (∀ i, 0 ≤ w i) ∧ (∑ i : Fin 2, w i = 1) ∧
        (∀ i, 0 ≤ ρ i) ∧ (∑ i : Fin 2, w i * ρ i = 1) ∧
        (∑ i : Fin 2, w i * (ρ i - 1) ^ 2 = V) ∧
        (∑ i : Fin 2, w i * max (ρ i - c) 0 = scarfBound c V))) ∧
  (∀ (σ2_max c η δ : ℝ) (N : Nat),
    0 < σ2_max → 1 < c → 0 < η → η < 1 → 0 < δ → δ < 1 →
    ∃ (q a b : ℝ),
      0 < q ∧ q < 1 ∧ 0 < a ∧ a < c ∧ c < b ∧
      (1 - q) * a + q * b = 1 ∧
      q * (1 - q) * (Real.log (b / a)) ^ 2 ≤ σ2_max ∧
      1 - δ ≤ (1 - q) ^ N ∧
      η ≤ q * (b - c))

end HaloUnified.Wave3.Statements.Q2
