import Mathlib.Analysis.Real.Sqrt
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Data.Fintype.Pi

/-!
# Problem Q3: Empirical-Bayes Prefix-Tree Shrinkage — Exact Risk Decomposition, Uniform No-Regression Impossibility, and Future-Branch Leakage Bias

Pure statistical decision theory & tree-structured estimation:
Consider `G ≥ 2` i.i.d. draws from a finite tree-structured process and a leave-one-out
empirical-Bayes (Bühlmann–GLS) credibility baseline with shrinkage constant `k ≥ 0`.
1. `Q3_BLUPExactUnbiasednessAndRiskDecomposition`: Exact weight normalization (`n w_in + m w_out = 1`),
   boundary reduction to LOO (`n = 0`, `m = 0`, `G = 2`), strict ordering `w_in > 1/(G-1) > w_out`,
   and the exact three-mechanism per-stratum risk difference `Δ_target + Δ_var + Δ_pair`.
2. `Q3_UniformShrinkageImpossibility`: Universal no-regression impossibility — for EVERY group size
   `G ≥ 3` and EVERY finite shrinkage constant `k ≥ 0`, there exists a fixed symmetric 2-level binary
   tree model on which credibility shrinkage has STRICTLY higher MSE than plain leave-one-out
   (pinned both by the closed-form risk for all `G ≥ 3` and by exact 64-tuple enumeration at `G = 3`);
   plus the exact Cauchy–Schwarz misalignment bound `|b* - V| ≤ σ_Q * CV_e` and opposite-side target witness.
3. `Q3_RadixFutureLeakageBias`: Exact unbiasedness of every prefix-and-other-sample measurable
   depth-1 baseline on a 2-step tree for any `G ≥ 2`, contrasted with an explicit `G = 3` proof
   that choosing `k` using realized branch structure (whether a tree node splits in the group)
   induces a strictly nonzero bias `-1 / 54 ≠ 0`.
-/

namespace HaloUnified.Wave3.Statements.Q3

/-- Bühlmann–GLS in-stratum leave-one-out credibility weight `w_in(G, n, k)` for `0 ≤ n ≤ G - 1`. -/
noncomputable def blupWin (G n : Nat) (k : ℝ) : ℝ :=
  if n = 0 then 0
  else if k = 0 then 1 / (n : ℝ)
  else
    let m : ℝ := ((G - 1 - n : Nat) : ℝ)
    let zb : ℝ := k / ((n : ℝ) + k)
    let D : ℝ := (n : ℝ) * zb + m
    1 / ((n : ℝ) + k) + zb ^ 2 / D

/-- Bühlmann–GLS out-of-stratum leave-one-out credibility weight `w_out(G, n, k)` for `0 ≤ n ≤ G - 1`. -/
noncomputable def blupWout (G n : Nat) (k : ℝ) : ℝ :=
  if n = 0 then 1 / ((G - 1 : Nat) : ℝ)
  else if k = 0 then 0
  else
    let m : ℝ := ((G - 1 - n : Nat) : ℝ)
    let zb : ℝ := k / ((n : ℝ) + k)
    let D : ℝ := (n : ℝ) * zb + m
    zb / D

/-- Binomial probability mass `C(N, n) * π^n * (1 - π)^(N - n)`. -/
def binomPmf (N n : Nat) (π : ℝ) : ℝ :=
  (Nat.choose N n : ℝ) * π ^ n * (1 - π) ^ (N - n)

/-- Exact per-stratum risk `r_h` of a node-local affine leave-one-out baseline `(wi, wo)`
for a stratum with probability `π`, conditional/complement payoff moments `(V, σ2, Vbar, σbar2)`,
score energy `κ`, score-weighted mean `bstar`, irreducible variance `ι`, and local gradient energy `g2`. -/
noncomputable def stratumRisk (G : Nat) (π V σ2 Vbar σbar2 κ bstar ι g2 : ℝ)
    (wi wo : Nat → ℝ) : ℝ :=
  let diag : ℝ :=
    (π / (G : ℝ)) * ∑ n : Fin G,
      binomPmf (G - 1) n.val π *
        (ι + κ * (((n.val : ℝ) * wi n.val * V + ((G - 1 - n.val : Nat) : ℝ) * wo n.val * Vbar - bstar) ^ 2 +
          ((n.val : ℝ) * (wi n.val) ^ 2 * σ2 + ((G - 1 - n.val : Nat) : ℝ) * (wo n.val) ^ 2 * σbar2)))
  let pair : ℝ :=
    (((G - 1 : Nat) : ℝ) / (G : ℝ)) * π ^ 2 * g2 *
      ∑ j : Fin (G - 1), binomPmf (G - 2) j.val π * (1 + (wi (j.val + 1)) ^ 2)
  diag + pair - π ^ 2 * g2

/-- Exact per-stratum LOO baseline risk (`w_in = w_out = 1 / (G - 1)`). -/
noncomputable def stratumRiskLOO (G : Nat) (π V σ2 Vbar σbar2 κ bstar ι g2 : ℝ) : ℝ :=
  stratumRisk G π V σ2 Vbar σbar2 κ bstar ι g2
    (fun _ => 1 / ((G - 1 : Nat) : ℝ)) (fun _ => 1 / ((G - 1 : Nat) : ℝ))

/-- **Spec Q3.1 (BLUP Credibility Weight Invariants & Exact Three-Mechanism Risk Decomposition):**
1. *(Weight invariants)* For `G ≥ 2`, `0 ≤ n ≤ G - 1`, `k ≥ 0`:
   - Affine normalization: `(n : ℝ) * blupWin G n k + ((G - 1 - n : Nat) : ℝ) * blupWout G n k = 1`;
   - Boundaries: `blupWout G 0 k = 1 / (G - 1)`, `blupWin G (G - 1) k = 1 / (G - 1)`;
   - Strict interior separation: if `1 ≤ n` and `n < G - 1`, then
     `blupWout G n k < 1 / ((G - 1 : Nat) : ℝ)` and `1 / ((G - 1 : Nat) : ℝ) < blupWin G n k`,
     and when `0 < k`, with `m = (G - 1 - n : ℝ)` and `D = n * (k / (n + k)) + m`,
     `blupWin G n k - blupWout G n k = m / (((n : ℝ) + k) * D)`.
2. *(Exact three-mechanism risk decomposition)* For `G ≥ 2`, any stratum parameters, and any
   node-local affine weights `(wi, wo)`:
   `stratumRisk ... wi wo - stratumRiskLOO ... = Δ_target + Δ_var + Δ_pair`.
   Moreover, if `3 ≤ G`, `0 < π < 1`, `0 < σ2`, `0 < κ`, `0 ≤ g2`, `0 ≤ k`, `V = Vbar`, and `σbar2 = σ2`,
   then for `(blupWin G · k, blupWout G · k)`:
   `Δ_target = 0`, `0 < Δ_var`, and `0 ≤ Δ_pair` (hence `stratumRisk > stratumRiskLOO` strictly!). -/
def Q3_BLUPExactUnbiasednessAndRiskDecomposition_Spec : Prop :=
  (∀ (G n : Nat) (k : ℝ), 2 ≤ G → n ≤ G - 1 → 0 ≤ k →
    (n : ℝ) * blupWin G n k + ((G - 1 - n : Nat) : ℝ) * blupWout G n k = 1 ∧
    blupWout G 0 k = 1 / ((G - 1 : Nat) : ℝ) ∧
    blupWin G (G - 1) k = 1 / ((G - 1 : Nat) : ℝ) ∧
    (1 ≤ n → n < G - 1 →
      blupWout G n k < 1 / ((G - 1 : Nat) : ℝ) ∧
      1 / ((G - 1 : Nat) : ℝ) < blupWin G n k ∧
      (0 < k →
        let m : ℝ := ((G - 1 - n : Nat) : ℝ)
        let D : ℝ := (n : ℝ) * (k / ((n : ℝ) + k)) + m
        blupWin G n k - blupWout G n k = m / (((n : ℝ) + k) * D)))) ∧
  (∀ (G : Nat) (π V σ2 Vbar σbar2 κ bstar ι g2 : ℝ) (wi wo : Nat → ℝ),
    2 ≤ G →
    let loo : ℝ := 1 / ((G - 1 : Nat) : ℝ)
    let βr : Nat → ℝ := fun n => (n : ℝ) * wi n * V + ((G - 1 - n : Nat) : ℝ) * wo n * Vbar
    let βl : Nat → ℝ := fun n => (n : ℝ) * loo * V + ((G - 1 - n : Nat) : ℝ) * loo * Vbar
    let vr : Nat → ℝ := fun n => (n : ℝ) * (wi n) ^ 2 * σ2 + ((G - 1 - n : Nat) : ℝ) * (wo n) ^ 2 * σbar2
    let vl : Nat → ℝ := fun n => (n : ℝ) * loo ^ 2 * σ2 + ((G - 1 - n : Nat) : ℝ) * loo ^ 2 * σbar2
    let Δtarget : ℝ := (π * κ / (G : ℝ)) *
      ∑ n : Fin G, binomPmf (G - 1) n.val π * ((βr n.val - bstar) ^ 2 - (βl n.val - bstar) ^ 2)
    let Δvar : ℝ := (π * κ / (G : ℝ)) *
      ∑ n : Fin G, binomPmf (G - 1) n.val π * (vr n.val - vl n.val)
    let Δpair : ℝ := (((G - 1 : Nat) : ℝ) / (G : ℝ)) * π ^ 2 * g2 *
      ∑ j : Fin (G - 1), binomPmf (G - 2) j.val π * ((wi (j.val + 1)) ^ 2 - loo ^ 2)
    stratumRisk G π V σ2 Vbar σbar2 κ bstar ι g2 wi wo -
      stratumRiskLOO G π V σ2 Vbar σbar2 κ bstar ι g2 = Δtarget + Δvar + Δpair) ∧
  (∀ (G : Nat) (π V σ2 κ bstar ι g2 k : ℝ),
    3 ≤ G → 0 < π → π < 1 → 0 < σ2 → 0 < κ → 0 ≤ g2 → 0 ≤ k →
    stratumRiskLOO G π V σ2 V σ2 κ bstar ι g2 <
      stratumRisk G π V σ2 V σ2 κ bstar ι g2 (blupWin G · k) (blupWout G · k))

/-- Exact total depth-1 risk on the symmetric 2-level binary tree (4 equiprobable paths,
last-step binary payoff `R(z0, z1) = z1`): two identical strata with `π = 1/2`, `V = Vbar = 1/2`,
`σ2 = σbar2 = 1/4`, `κ = 1/2`, `bstar = 1/2`, `ι = 1/8`, `g2 = 1/8`. -/
noncomputable def symTreeDepth1Risk (G : Nat) (wi wo : Nat → ℝ) : ℝ :=
  2 * stratumRisk G (1 / 2) (1 / 2) (1 / 4) (1 / 2) (1 / 4) (1 / 2) (1 / 2) (1 / 8) (1 / 8) wi wo

/-- Exact enumerated depth-1 MSE for `G = 3` on the symmetric 2-level binary tree (`4^3 = 64` triples). -/
noncomputable def symTreeEnumDepth1MSE3 (wi wo : Nat → ℝ) : ℝ :=
  let score1 : Fin 2 → Fin 2 → ℝ := fun z1 a => (if a = z1 then 1 else 0) - 1 / 2
  let R : Fin 2 × Fin 2 → ℝ := fun tr => if tr.2 = 1 then 1 else 0
  let grad1 : Fin 2 → Fin 2 → ℝ := fun _ a =>
    (1 / 4 : ℝ) * score1 1 a
  ∑ τ : Fin 3 → Fin 2 × Fin 2,
    ((1 : ℝ) / 64) *
      ∑ h : Fin 2, ∑ a : Fin 2,
        ((((1 : ℝ) / 3) * ∑ g : Fin 3,
          if (τ g).1 = h then
            let nIn : Nat := (Finset.univ.filter (fun j : Fin 3 => j ≠ g ∧ (τ j).1 = h)).card
            let sumIn : ℝ := ∑ j : Fin 3, if j ≠ g ∧ (τ j).1 = h then R (τ j) else 0
            let sumOut : ℝ := ∑ j : Fin 3, if j ≠ g ∧ (τ j).1 ≠ h then R (τ j) else 0
            let bg : ℝ := wi nIn * sumIn + wo nIn * sumOut
            (R (τ g) - bg) * score1 (τ g).2 a
          else 0) - grad1 h a) ^ 2

/-- **Spec Q3.2 (Universal Finite-`k` Shrinkage No-Regression Impossibility & Target-Misalignment Bound):**
1. *(Universal impossibility for EVERY `G ≥ 3` and EVERY finite `k ≥ 0`)*
   On the symmetric 2-level binary tree,
   `symTreeDepth1Risk G (fun _ => 1 / (G - 1)) (fun _ => 1 / (G - 1)) < symTreeDepth1Risk G (blupWin G · k) (blupWout G · k)`.
   Moreover, for `G = 3` and every `k ≥ 0`, exact 64-tuple enumeration agrees with the closed form:
   `symTreeEnumDepth1MSE3 (blupWin 3 · k) (blupWout 3 · k) - symTreeEnumDepth1MSE3 (fun _ => 1/2) (fun _ => 1/2) =
    symTreeDepth1Risk 3 (blupWin 3 · k) (blupWout 3 · k) - symTreeDepth1Risk 3 (fun _ => 1/2) (fun _ => 1/2) > 0`.
2. *(Cauchy–Schwarz target-misalignment bound)* For any `A : Nat`, distribution `p` on `Fin A`,
   payoff `Q : Fin A → ℝ`, and nonnegative energy `e : Fin A → ℝ` with `κ = ∑ p a * e a > 0`,
   letting `V = ∑ p a * Q a` and `bstar = (∑ p a * Q a * e a) / κ`:
   `|bstar - V| ≤ Real.sqrt (∑ a, p a * (Q a - V)^2) * Real.sqrt (∑ a, p a * (e a - κ)^2) / κ`.
3. *(Opposite-side target amplification)* Whenever `V` and `bstar` lie on strictly opposite sides of `J`
   (`(V - J) * (bstar - J) < 0`), every convex shrinkage `β = λ * V + (1 - λ) * J` with `0 < λ ≤ 1`
   strictly increases target squared error: `(J - bstar) ^ 2 < (β - bstar) ^ 2`. -/
def Q3_UniformShrinkageImpossibility_Spec : Prop :=
  (∀ (G : Nat) (k : ℝ), 3 ≤ G → 0 ≤ k →
    symTreeDepth1Risk G (fun _ => 1 / ((G - 1 : Nat) : ℝ)) (fun _ => 1 / ((G - 1 : Nat) : ℝ)) <
      symTreeDepth1Risk G (blupWin G · k) (blupWout G · k)) ∧
  (∀ (k : ℝ), 0 ≤ k →
    symTreeEnumDepth1MSE3 (blupWin 3 · k) (blupWout 3 · k) -
      symTreeEnumDepth1MSE3 (fun _ => 1 / 2) (fun _ => 1 / 2) =
    symTreeDepth1Risk 3 (blupWin 3 · k) (blupWout 3 · k) -
      symTreeDepth1Risk 3 (fun _ => 1 / 2) (fun _ => 1 / 2) ∧
    symTreeEnumDepth1MSE3 (fun _ => 1 / 2) (fun _ => 1 / 2) <
      symTreeEnumDepth1MSE3 (blupWin 3 · k) (blupWout 3 · k)) ∧
  (∀ {A : Nat} (p Q e : Fin A → ℝ),
    (∀ a, 0 ≤ p a) → (∑ a : Fin A, p a = 1) →
    (∀ a, 0 ≤ e a) → 0 < (∑ a : Fin A, p a * e a) →
    let κ : ℝ := ∑ a : Fin A, p a * e a
    let V : ℝ := ∑ a : Fin A, p a * Q a
    let bstar : ℝ := (∑ a : Fin A, p a * Q a * e a) / κ
    |bstar - V| ≤
      Real.sqrt (∑ a : Fin A, p a * (Q a - V) ^ 2) *
      Real.sqrt (∑ a : Fin A, p a * (e a - κ) ^ 2) / κ) ∧
  (∀ (V J bstar lam : ℝ),
    (V - J) * (bstar - J) < 0 → 0 < lam → lam ≤ 1 →
    (J - bstar) ^ 2 < (lam * V + (1 - lam) * J - bstar) ^ 2)

/-- Step-1 trajectory probability on a 2-step binary tree `Fin 2 × Fin 2`. -/
def tree2Prob (p0 : Fin 2 → ℝ) (p1 : Fin 2 → Fin 2 → ℝ) (tr : Fin 2 × Fin 2) : ℝ :=
  p0 tr.1 * p1 tr.1 tr.2

/-- Step-1 score vector at history `h : Fin 2`, step-1 action `z1 : Fin 2`, coordinate `a : Fin 2`. -/
def tree2Score1 (p1 : Fin 2 → Fin 2 → ℝ) (h z1 a : Fin 2) : ℝ :=
  (if a = z1 then 1 else 0) - p1 h a

/-- Expected step-1 score estimator at `(h, a)` for an arbitrary per-sample baseline `b`. -/
noncomputable def tree2ExpEst {G : Nat} (p0 : Fin 2 → ℝ) (p1 : Fin 2 → Fin 2 → ℝ)
    (R : Fin 2 × Fin 2 → ℝ) (b : Fin G → (Fin G → Fin 2 × Fin 2) → ℝ)
    (h a : Fin 2) : ℝ :=
  ∑ τ : Fin G → Fin 2 × Fin 2,
    (∏ g : Fin G, tree2Prob p0 p1 (τ g)) *
      (((1 : ℝ) / (G : ℝ)) * ∑ g : Fin G,
        if (τ g).1 = h then (R (τ g) - b g τ) * tree2Score1 p1 h (τ g).2 a else 0)

/-- **Spec Q3.3 (Exact Unbiasedness of Predictable Baselines vs Future-Branch Structural-`k` Bias):**
1. *(Exact unbiasedness of predictable leave-one-out baselines)* For any `G ≥ 2`, transition laws
   `p0, p1` on `Fin 2`, payoff `R : Fin 2 × Fin 2 → ℝ`, and ANY baseline `b` whose value for sample `g`
   does not depend on sample `g`'s own outcome (`∀ g τ₁ τ₂, (∀ j ≠ g, τ₁ j = τ₂ j) → b g τ₁ = b g τ₂`):
   `tree2ExpEst p0 p1 R b h a = ∑ z1 : Fin 2, p0 h * p1 h z1 * R (h, z1) * tree2Score1 p1 h z1 a`.
2. *(Explicit radix/future-branch leakage bias at `G = 3`)*
   With `p0 = (1/2, 1/2)`, `p1 0 = (1/3, 2/3)`, `p1 1 = (1/2, 1/2)`, and `R(z0, z1) = 1` iff `(z0, z1) = (0, 1)`:
   - Exact target derivative at `(h = 0, a = 0)` is `-1 / 9`;
   - Plain LOO (`k = ∞`) and count-only sibling mean (`k = 0`) both have exact expectation `-1 / 9`;
   - The branch-structure-dependent baseline `bStruct` (using sibling mean when the realized group
     contains samples taking BOTH step-1 outcomes `0` and `1` at `h = 0`, and plain LOO otherwise)
     has exact expectation `-7 / 54`, hence strictly nonzero bias `-7 / 54 - (-1 / 9) = -1 / 54 ≠ 0`! -/
def Q3_RadixFutureLeakageBias_Spec : Prop :=
  (∀ {G : Nat} (p0 : Fin 2 → ℝ) (p1 : Fin 2 → Fin 2 → ℝ)
    (R : Fin 2 × Fin 2 → ℝ) (b : Fin G → (Fin G → Fin 2 × Fin 2) → ℝ) (h a : Fin 2),
    2 ≤ G →
    (∀ z0, 0 ≤ p0 z0) → (∑ z0 : Fin 2, p0 z0 = 1) →
    (∀ z0 z1, 0 ≤ p1 z0 z1) → (∀ z0, ∑ z1 : Fin 2, p1 z0 z1 = 1) →
    (∀ g τ1 τ2, (τ1 g).1 = (τ2 g).1 → (∀ j : Fin G, j ≠ g → τ1 j = τ2 j) → b g τ1 = b g τ2) →
    tree2ExpEst p0 p1 R b h a =
      ∑ z1 : Fin 2, p0 h * p1 h z1 * R (h, z1) * tree2Score1 p1 h z1 a) ∧
  (let p0 : Fin 2 → ℝ := ![1 / 2, 1 / 2]
   let p1 : Fin 2 → Fin 2 → ℝ := ![![1 / 3, 2 / 3], ![1 / 2, 1 / 2]]
   let R : Fin 2 × Fin 2 → ℝ := fun tr => if tr.1 = 0 ∧ tr.2 = 1 then 1 else 0
   let bLOO : Fin 3 → (Fin 3 → Fin 2 × Fin 2) → ℝ := fun g τ =>
     ((∑ j : Fin 3, R (τ j)) - R (τ g)) / 2
   let bSib : Fin 3 → (Fin 3 → Fin 2 × Fin 2) → ℝ := fun g τ =>
     let nIn : Nat := (Finset.univ.filter (fun j : Fin 3 => j ≠ g ∧ (τ j).1 = 0)).card
     if nIn = 0 then bLOO g τ
     else (∑ j : Fin 3, if j ≠ g ∧ (τ j).1 = 0 then R (τ j) else 0) / (nIn : ℝ)
   let bStruct : Fin 3 → (Fin 3 → Fin 2 × Fin 2) → ℝ := fun g τ =>
     if (∃ i : Fin 3, τ i = (0, 0)) ∧ (∃ j : Fin 3, τ j = (0, 1)) then bSib g τ else bLOO g τ
   let target : ℝ := ∑ z1 : Fin 2, p0 0 * p1 0 z1 * R (0, z1) * tree2Score1 p1 0 z1 0
   target = -1 / 9 ∧
   tree2ExpEst p0 p1 R bLOO 0 0 = target ∧
   tree2ExpEst p0 p1 R bSib 0 0 = target ∧
   tree2ExpEst p0 p1 R bStruct 0 0 = -7 / 54 ∧
   tree2ExpEst p0 p1 R bStruct 0 0 ≠ target)

end HaloUnified.Wave3.Statements.Q3
