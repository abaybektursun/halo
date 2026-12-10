import Mathlib.Basic.Real.Basic
import Mathlib.Order.WithBot
import Mathlib.Data.List.Basic
import Mathlib.Tactic

namespace HaloUnified.Wave1.Core.G3

/-! ### Part 1: Discrete integer ring-arena model (for exact kernel-decidable refutations) -/

/-- Arena allocation variant: `V` (variable ring) or `F` (fixed-size slots). -/
inductive Variant where
  | V : Variant
  | F : Variant
  deriving DecidableEq, Repr

/-- Discrete integer parameters for a gather → wire ring-arena instance. -/
structure ParamsNat where
  α_g : ℕ
  β_g : ℕ
  α_w : ℕ
  β_w : ℕ
  θ   : ℕ
  M   : ℕ
  k   : ℕ
  deriving DecidableEq, Repr

/-- A list of non-empty chunks `chunks` is a contiguous partition of `shards`. -/
def IsContigPartition (shards : List ℕ) (chunks : List (List ℕ)) : Prop :=
  chunks.flatten = shards ∧ ∀ c ∈ chunks, c ≠ []

instance (shards : List ℕ) (chunks : List (List ℕ)) : Decidable (IsContigPartition shards chunks) := by
  unfold IsContigPartition; infer_instance

/-- Computable enumerator of all contiguous partitions of `shards`. -/
def allContigPartitions : List ℕ → List (List (List ℕ))
  | [] => [[]]
  | [x] => [[[x]]]
  | x :: y :: ys =>
      (allContigPartitions (y :: ys)).flatMap fun ps =>
        match ps with
        | [] => [[[x]]]
        | c :: cs => ([x] :: c :: cs) :: ((x :: c) :: cs) :: []

/-- Feasibility of a contiguous chunk partition under Variant V or Variant F. -/
def IsFeasiblePartition (p : ParamsNat) (v : Variant) (chunks : List (List ℕ)) : Prop :=
  1 ≤ p.k ∧
    match v with
    | Variant.V => ∀ c ∈ chunks, c.sum ≤ p.M
    | Variant.F => ∀ c ∈ chunks, p.k * c.sum ≤ p.M

instance (p : ParamsNat) (v : Variant) (chunks : List (List ℕ)) :
    Decidable (IsFeasiblePartition p v chunks) := by
  unfold IsFeasiblePartition
  cases v <;> infer_instance

/-- Sum of chunk byte sizes over indices `l, l+1, ..., i` (inclusive). -/
def rangeBytes (Bs : List ℕ) (l i : ℕ) : ℕ :=
  ((Bs.drop l).take (i + 1 - l)).sum

/-- Smallest 0-indexed co-alive start `l(i) ≤ i` for chunk `i` (structural for kernel `decide`). -/
def findStartV (p : ParamsNat) (Bs : List ℕ) (i : ℕ) : ℕ :=
  ((List.range (i + 1)).find? fun l => decide (i - l + 1 ≤ p.k ∧ rangeBytes Bs l i ≤ p.M)).getD i

def arenaStart (p : ParamsNat) (v : Variant) (Bs : List ℕ) (i : ℕ) : ℕ :=
  match v with
  | Variant.V => findStartV p Bs i
  | Variant.F => if i + 1 ≤ p.k then 0 else i + 1 - p.k

/-- Compute the array of `(G_0, W_0), (G_1, W_1), ..., (G_K, W_K)` for a FIFO ring-arena schedule. -/
def runFifoRec (p : ParamsNat) (v : Variant) (chunks : List (List ℕ)) : List (ℕ × ℕ) :=
  let Bs := chunks.map List.sum
  let rec loop (i : ℕ) (rem : List (List ℕ)) (hist : List (ℕ × ℕ)) : List (ℕ × ℕ) :=
    match rem with
    | [] => hist
    | c :: cs =>
        let B := c.sum
        let γ := p.α_g * c.length + p.β_g * B
        let ω := p.α_w + p.β_w * B
        let prev := hist.getLast!
        let l := arenaStart p v Bs i
        let wPrev := (hist.getD l (0, 0)).2
        let gCur := max prev.1 wPrev + γ
        let wCur := max (max gCur prev.2) p.θ + ω
        loop (i + 1) cs (hist ++ [(gCur, wCur)])
  loop 0 chunks [(0, 0)]

/-- FIFO earliest-start makespan `W_K` of a contiguous chunk partition. -/
def fifoMakespan (p : ParamsNat) (v : Variant) (chunks : List (List ℕ)) : ℕ :=
  (runFifoRec p v chunks).getLast!.2

/-- General (possibly non-FIFO) schedule for a chunk list `chunks` of length `K`. -/
structure Schedule (K : ℕ) where
  σ  : Fin K → ℕ  -- gather admission time
  G  : Fin K → ℕ  -- gather completion time
  ws : Fin K → ℕ  -- wire send start time
  W  : Fin K → ℕ  -- wire send completion time

/-- Feasibility of a general (possibly non-FIFO) Variant V schedule at every time instant `t : ℕ`. -/
def IsFeasibleNonFifoV (p : ParamsNat) (chunks : List (List ℕ)) (S : Schedule chunks.length) : Prop :=
  let B (i : Fin chunks.length) : ℕ := (chunks[i]).sum
  let γ (i : Fin chunks.length) : ℕ := p.α_g * (chunks[i]).length + p.β_g * B i
  let ω (i : Fin chunks.length) : ℕ := p.α_w + p.β_w * B i
  (∀ i, S.G i = S.σ i + γ i) ∧
  (∀ i j : Fin chunks.length, i.val + 1 = j.val → S.G i ≤ S.σ j) ∧
  (∀ i, S.W i = S.ws i + ω i) ∧
  (∀ i, S.G i ≤ S.ws i ∧ p.θ ≤ S.ws i) ∧
  (∀ i j : Fin chunks.length, i ≠ j → S.W i ≤ S.ws j ∨ S.W j ≤ S.ws i) ∧
  (∀ t : ℕ,
    let alive := Finset.univ.filter fun i : Fin chunks.length => S.σ i ≤ t ∧ t < S.W i
    alive.card ≤ p.k ∧ (∑ i ∈ alive, B i) ≤ p.M)

/-- Makespan of a general schedule `max_i W_i`. -/
def scheduleMakespan {K : ℕ} (S : Schedule K) : ℕ :=
  Finset.univ.sup S.W

/-- A sequence of chunk sizes is unimodal iff it has a peak index `p` before which it is
non-decreasing and after which it is non-increasing. -/
def IsUnimodal (xs : List ℕ) : Prop :=
  ∃ p ≤ xs.length,
    (∀ (i j : Fin xs.length), i.val ≤ j.val → j.val ≤ p → xs[i] ≤ xs[j]) ∧
    (∀ (i j : Fin xs.length), p ≤ i.val → i.val ≤ j.val → xs[j] ≤ xs[i])

instance (xs : List ℕ) : Decidable (IsUnimodal xs) := by
  unfold IsUnimodal
  have hiff : (∃ p ≤ xs.length,
      (∀ (i j : Fin xs.length), i.val ≤ j.val → j.val ≤ p → xs[i] ≤ xs[j]) ∧
      (∀ (i j : Fin xs.length), p ≤ i.val → i.val ≤ j.val → xs[j] ≤ xs[i])) ↔
      ∃ p : Fin (xs.length + 1),
        (∀ (i j : Fin xs.length), i.val ≤ j.val → j.val ≤ p.val → xs[i] ≤ xs[j]) ∧
        (∀ (i j : Fin xs.length), p.val ≤ i.val → i.val ≤ j.val → xs[j] ≤ xs[i]) := by
    constructor
    · rintro ⟨p, hp, h1, h2⟩; exact ⟨⟨p, Nat.lt_succ_of_le hp⟩, h1, h2⟩
    · rintro ⟨⟨p, hp⟩, h1, h2⟩; exact ⟨p, Nat.le_of_lt_succ hp, h1, h2⟩
  exact decidable_of_iff _ hiff.symm

/-! ### Part 2: General real-valued recurrence for Claim 3 barrier decomposition -/

/-- General FIFO ring-arena recurrence `(G_n, W_n)` with barrier `θ` over `ℝ`.
Index `n = 0` gives `(0, 0)`; step `n + 1` (for `n < K`) processes chunk `⟨n, _⟩`. -/
def recGW {K : ℕ} (γ ω : Fin K → ℝ) (l : Fin K → ℕ) (hl : ∀ i, l i ≤ i.val) (θ : ℝ) :
    (n : ℕ) → n ≤ K → ℝ × ℝ
  | 0, _ => (0, 0)
  | n + 1, hn =>
      let prev := recGW γ ω l hl θ n (Nat.le_of_succ_le hn)
      let i : Fin K := ⟨n, hn⟩
      let wL := (recGW γ ω l hl θ (l i) (le_trans (hl i) (Nat.le_of_succ_le hn))).2
      let gCur := max prev.1 wL + γ i
      let wCur := max (max gCur prev.2) θ + ω i
      (gCur, wCur)
termination_by n _ => n
decreasing_by
  · exact Nat.lt_succ_self n
  · exact Nat.lt_succ_of_le (hl ⟨n, hn⟩)

/-- No-barrier recurrence `(aG_n, aW_n)` over `ℝ`. -/
def noBarrierGW {K : ℕ} (γ ω : Fin K → ℝ) (l : Fin K → ℕ) (hl : ∀ i, l i ≤ i.val) :
    (n : ℕ) → n ≤ K → ℝ × ℝ
  | 0, _ => (0, 0)
  | n + 1, hn =>
      let prev := noBarrierGW γ ω l hl n (Nat.le_of_succ_le hn)
      let i : Fin K := ⟨n, hn⟩
      let wL := (noBarrierGW γ ω l hl (l i) (le_trans (hl i) (Nat.le_of_succ_le hn))).2
      let gCur := max prev.1 wL + γ i
      let wCur := max gCur prev.2 + ω i
      (gCur, wCur)
termination_by n _ => n
decreasing_by
  · exact Nat.lt_succ_self n
  · exact Nat.lt_succ_of_le (hl ⟨n, hn⟩)

/-- Barrier-to-node longest-path recurrence `(dG_n, dW_n)` over `WithBot ℝ`, started from `(⊥, ⊥)`. -/
def barrierPathGW {K : ℕ} (γ ω : Fin K → ℝ) (l : Fin K → ℕ) (hl : ∀ i, l i ≤ i.val) :
    (n : ℕ) → n ≤ K → WithBot ℝ × WithBot ℝ
  | 0, _ => (⊥, ⊥)
  | n + 1, hn =>
      let prev := barrierPathGW γ ω l hl n (Nat.le_of_succ_le hn)
      let i : Fin K := ⟨n, hn⟩
      let dWL := (barrierPathGW γ ω l hl (l i) (le_trans (hl i) (Nat.le_of_succ_le hn))).2
      let dG := max prev.1 dWL + (γ i : WithBot ℝ)
      let dW := max (max dG prev.2) (0 : WithBot ℝ) + (ω i : WithBot ℝ)
      (dG, dW)
termination_by n _ => n
decreasing_by
  · exact Nat.lt_succ_self n
  · exact Nat.lt_succ_of_le (hl ⟨n, hn⟩)

/-- Makespan `C_max(π, θ) = W_K(θ)` for a fixed partition's `(γ, ω, l)`. -/
def realMakespan {K : ℕ} (γ ω : Fin K → ℝ) (l : Fin K → ℕ) (hl : ∀ i, l i ≤ i.val) (θ : ℝ) : ℝ :=
  (recGW γ ω l hl θ K le_rfl).2

/-- No-barrier makespan `C_0(π) = aW_K`. -/
def noBarrierMakespan {K : ℕ} (γ ω : Fin K → ℝ) (l : Fin K → ℕ) (hl : ∀ i, l i ≤ i.val) : ℝ :=
  (noBarrierGW γ ω l hl K le_rfl).2

end HaloUnified.Wave1.Core.G3
