import Mathlib.Data.List.Sort
import Mathlib.Data.Nat.Log
import Mathlib.Tactic.Ring

/-!
# Problem P1: Combinatorial Best-Fit-Decreasing (Interval-Sweep & Phase-Split Equivalence)

Pure discrete combinatorics / online bin packing with bounded integer weights `w ∈ {1, ..., C}`
and smallest-index tie breaking: among open bins with `res ≥ w`, select the bin minimizing
`(res, index)` lexicographically; if none exists, open a new bin with initial residual `C`.
-/

namespace HaloUnified.Wave2.Statements.P1

/-- An interval of consecutive bin indices `[lo, hi)` all sharing residual `res`. -/
structure Interval where
  lo : Nat
  hi : Nat
  res : Nat
  deriving DecidableEq, Repr

/-- Lexicographic key `(res, lo)` used to select the best-fit smallest-index bin/interval. -/
def Interval.lexLe (a b : Interval) : Bool :=
  a.res < b.res || (a.res == b.res && a.lo ≤ b.lo)

/-- A compact assignment record `(off, lo, hi, q)`:
for `0 ≤ j < (hi - lo) * q`, item `off + j` goes to bin `lo + j / q`. -/
structure Record where
  off : Nat
  lo : Nat
  hi : Nat
  q : Nat
  deriving DecidableEq, Repr

/-- Pair each element of `bins` with its 0-based index `(idx, res)`. -/
def indexBins (bins : List Nat) : List (Nat × Nat) :=
  (List.range bins.length).zip bins

/-- Exact item-by-item REF-BFD single placement into a residual list `bins` of capacity `C`.
Returns `(chosenBinIndex, updatedBins)`. -/
def refPlaceOne (C w : Nat) (bins : List Nat) : Nat × List Nat :=
  let indexed := indexBins bins
  let feasible := indexed.filter (fun p => w ≤ p.2)
  match feasible.foldl
      (fun acc p =>
        match acc with
        | none => some p
        | some best =>
          if p.2 < best.2 || (p.2 == best.2 && p.1 < best.1) then some p else some best)
      none with
  | some (idx, r) => (idx, bins.set idx (r - w))
  | none => (bins.length, bins ++ [C - w])

/-- Run REF-BFD on `n` identical items of weight `w` starting from `bins`.
Returns `(assignedBinIndices, updatedBins)`. -/
def refRun (C w : Nat) : Nat → List Nat → List Nat × List Nat
  | 0, bins => ([], bins)
  | n + 1, bins =>
    let (b, bins') := refPlaceOne C w bins
    let (bs, bins'') := refRun C w n bins'
    (b :: bs, bins'')

/-- Expand a list of records into the sequence of assigned bin indices. -/
def expandRecord (rec : Record) : List Nat :=
  (List.range (rec.hi - rec.lo)).flatMap (fun d => List.replicate rec.q (rec.lo + d))

def expandRecords (recs : List Record) : List Nat :=
  recs.flatMap expandRecord

/-- Run-sweep single step over a sorted list of feasible `(binIdx, res)` pairs, then new bins. -/
def sweepFeasible (w : Nat) : Nat → List (Nat × Nat) → List Nat → List Nat × List Nat
  | 0, _, bins => ([], bins)
  | _, [], bins => ([], bins)
  | n, (idx, r) :: rest, bins =>
    let q := r / w
    if n ≤ q then
      (List.replicate n idx, bins.set idx (r - n * w))
    else
      let bins' := bins.set idx (r - q * w)
      let (bs, bins'') := sweepFeasible w (n - q) rest bins'
      (List.replicate q idx ++ bs, bins'')

/-- Open fresh capacity-`C` bins for remaining `n` items of weight `w`. -/
def sweepNewBins (C w : Nat) : Nat → List Nat → List Nat × List Nat
  | 0, bins => ([], bins)
  | n + 1, bins =>
    if hq : C / w = 0 then ([], bins)
    else
      let idx := bins.length
      if n + 1 ≤ C / w then
        (List.replicate (n + 1) idx, bins ++ [C - (n + 1) * w])
      else
        let (bs, bins') := sweepNewBins C w (n + 1 - C / w) (bins ++ [C - (C / w) * w])
        (List.replicate (C / w) idx ++ bs, bins')
termination_by n => n
decreasing_by
  exact Nat.sub_lt (Nat.succ_pos n) (Nat.pos_of_ne_zero hq)

/-- Full run-sweep for `n` items of weight `w` (`1 ≤ w ≤ C`). -/
def sweepRun (C w n : Nat) (bins : List Nat) : List Nat × List Nat :=
  let feasible := ((indexBins bins).filter (fun p => w ≤ p.2)).mergeSort
    (fun a b => a.2 < b.2 || (a.2 == b.2 && a.1 ≤ b.1))
  let (bs1, bins1) := sweepFeasible w n feasible bins
  let (bs2, bins2) := sweepNewBins C w (n - bs1.length) bins1
  (bs1 ++ bs2, bins2)

/-- Functional interval-sweep state: list of disjoint intervals partitioning `[0, nextBin)`. -/
structure ISState where
  nextBin : Nat
  intervals : List Interval
  deriving DecidableEq, Repr

/-- Process a sorted list of feasible intervals (`res ≥ w`, sorted by `(res, lo)`) for run `(w, n)`. -/
def isProcessFeasible (w : Nat) :
    Nat → Nat → List Interval → List Record × List Interval × Nat × Nat
  | off, 0, ivs => ([], ivs, off, 0)
  | off, n, [] => ([], [], off, n)
  | off, n, iv :: rest =>
    let len := iv.hi - iv.lo
    let q := iv.res / w
    let cap := len * q
    if cap == 0 then
      let (recs, outIvs, off', rem) := isProcessFeasible w off n rest
      (recs, iv :: outIvs, off', rem)
    else if cap ≤ n then
      let r : Record := ⟨off, iv.lo, iv.hi, q⟩
      let iv' : Interval := ⟨iv.lo, iv.hi, iv.res % w⟩
      let (recs, outIvs, off', rem) := isProcessFeasible w (off + cap) (n - cap) rest
      (r :: recs, iv' :: outIvs, off', rem)
    else
      let f := n / q
      let k := n % q
      let recs1 : List Record := if f > 0 then [⟨off, iv.lo, iv.lo + f, q⟩] else []
      let recs2 : List Record := if k > 0 then [⟨off + f * q, iv.lo + f, iv.lo + f + 1, k⟩] else []
      let iv1 : List Interval := if f > 0 then [⟨iv.lo, iv.lo + f, iv.res % w⟩] else []
      let iv2 : List Interval := if k > 0 then [⟨iv.lo + f, iv.lo + f + 1, iv.res - k * w⟩] else []
      let tailStart := iv.lo + f + (if k > 0 then 1 else 0)
      let iv3 : List Interval := if tailStart < iv.hi then [⟨tailStart, iv.hi, iv.res⟩] else []
      (recs1 ++ recs2, iv1 ++ iv2 ++ iv3 ++ rest, off + n, 0)

/-- Open new intervals of capacity-`C` bins for leftover `n` items of weight `w`. -/
def isOpenNew (C w off n nextBin : Nat) : List Record × List Interval × Nat × Nat :=
  if n == 0 || C / w == 0 then ([], [], off, nextBin)
  else
    let q := C / w
    let f := n / q
    let k := n % q
    let recs1 : List Record := if f > 0 then [⟨off, nextBin, nextBin + f, q⟩] else []
    let recs2 : List Record := if k > 0 then [⟨off + f * q, nextBin + f, nextBin + f + 1, k⟩] else []
    let iv1 : List Interval := if f > 0 then [⟨nextBin, nextBin + f, C % w⟩] else []
    let iv2 : List Interval := if k > 0 then [⟨nextBin + f, nextBin + f + 1, C - k * w⟩] else []
    let added := f + (if k > 0 then 1 else 0)
    (recs1 ++ recs2, iv1 ++ iv2, off + n, nextBin + added)

/-- One run of the reference Interval-Sweep machine (IS-BFD). -/
def isRunStep (C w n off : Nat) (st : ISState) : List Record × Nat × ISState :=
  let (feas, infeas) := st.intervals.partition (fun iv => w ≤ iv.res)
  let feasSorted := feas.mergeSort Interval.lexLe
  let (recs1, outFeas, off1, rem) := isProcessFeasible w off n feasSorted
  let (recs2, newIvs, off2, nextB) := isOpenNew C w off1 rem st.nextBin
  (recs1 ++ recs2, off2, ⟨nextB, infeas ++ outFeas ++ newIvs⟩)

/-- Run IS-BFD across a list of `(weight, multiplicity)` runs. -/
def isRunAll (C : Nat) : List (Nat × Nat) → Nat → ISState → List Record × ISState
  | [], _, st => ([], st)
  | (w, n) :: runs, off, st =>
    let (r1, off1, st1) := isRunStep C w n off st
    let (r2, st2) := isRunAll C runs off1 st1
    (r1 ++ r2, st2)

/-- Functional Phase-Split machine (PS-BFD):
`stack` holds readable intervals (`res ≥ w`) sorted by `(res, lo)` ascending (minimum on top);
`buckets` holds filling intervals (`res < w`) unordered. -/
structure PSState where
  nextBin : Nat
  stack : List Interval
  buckets : List Interval
  deriving DecidableEq, Repr

/-- Transition when run weight drops to `w`: pull all intervals with `res ≥ w` from `buckets`,
sort each residual group once by `lo` (equivalently sort pulled intervals by `(res, lo)` ascending)
and push onto `stack` so smaller residuals stay on top. -/
def psTransition (w : Nat) (st : PSState) : PSState :=
  let (ready, stay) := st.buckets.partition (fun iv => w ≤ iv.res)
  let readySorted := ready.mergeSort Interval.lexLe
  ⟨st.nextBin, readySorted ++ st.stack, stay⟩

/-- Drain phase of PS-BFD: pop from `stack` top; full visits go to `buckets` (`res % w < w`);
a split pushes the remainder piece (`res - k*w ∈ [w, res)`) back onto `stack` top. -/
def psDrain (w : Nat) :
    Nat → Nat → List Interval → List Interval →
      List Record × List Interval × List Interval × Nat × Nat
  | off, 0, stk, bkts => ([], stk, bkts, off, 0)
  | off, n, [], bkts => ([], [], bkts, off, n)
  | off, n, iv :: rest, bkts =>
    let len := iv.hi - iv.lo
    let q := iv.res / w
    let cap := len * q
    if cap == 0 then
      psDrain w off n rest (iv :: bkts)
    else if cap ≤ n then
      let r : Record := ⟨off, iv.lo, iv.hi, q⟩
      let iv' : Interval := ⟨iv.lo, iv.hi, iv.res % w⟩
      let (recs, stk', bkts', off', rem) := psDrain w (off + cap) (n - cap) rest (iv' :: bkts)
      (r :: recs, stk', bkts', off', rem)
    else
      let f := n / q
      let k := n % q
      let recs1 : List Record := if f > 0 then [⟨off, iv.lo, iv.lo + f, q⟩] else []
      let recs2 : List Record := if k > 0 then [⟨off + f * q, iv.lo + f, iv.lo + f + 1, k⟩] else []
      let bkts' := if f > 0 then ⟨iv.lo, iv.lo + f, iv.res % w⟩ :: bkts else bkts
      let tailStart := iv.lo + f + (if k > 0 then 1 else 0)
      let stk1 := if tailStart < iv.hi then ⟨tailStart, iv.hi, iv.res⟩ :: rest else rest
      let stk2 := if k > 0 then ⟨iv.lo + f, iv.lo + f + 1, iv.res - k * w⟩ :: stk1 else stk1
      (recs1 ++ recs2, stk2, bkts', off + n, 0)

/-- One run of PS-BFD for `(w, n)`. -/
def psRunStep (C w n off : Nat) (st : PSState) : List Record × Nat × PSState :=
  let st0 := psTransition w st
  let (recs1, stk1, bkts1, off1, rem) := psDrain w off n st0.stack st0.buckets
  let (recs2, newIvs, off2, nextB) := isOpenNew C w off1 rem st0.nextBin
  let (newStk, newBkts) := newIvs.partition (fun iv => w ≤ iv.res)
  -- At most 1 new interval has res ≥ w (the remainder new bin, when stack is empty)
  (recs1 ++ recs2, off2, ⟨nextB, newStk ++ stk1, newBkts ++ bkts1⟩)

/-- Run PS-BFD across a strictly decreasing list of `(weight, multiplicity)` runs. -/
def psRunAll (C : Nat) : List (Nat × Nat) → Nat → PSState → List Record × PSState
  | [], _, st => ([], st)
  | (w, n) :: runs, off, st =>
    let (r1, off1, st1) := psRunStep C w n off st
    let (r2, st2) := psRunAll C runs off1 st1
    (r1 ++ r2, st2)

/-- Strict weight monotonicity & validity of a run list `runs` for capacity `C`. -/
def ValidRuns (C : Nat) (runs : List (Nat × Nat)) : Prop :=
  (∀ p ∈ runs, 1 ≤ p.1 ∧ p.1 ≤ C ∧ 1 ≤ p.2) ∧
  (runs.map Prod.fst).Pairwise (· > ·)

/-- **Spec P1.1 (Halving Lemma):** For integers `1 ≤ w ≤ r`, `r % w ≤ (r - 1) / 2` and
`(r % w) + 1 ≤ (r + 1) / 2`. -/
def P1_HalvingLemma_Spec : Prop :=
  ∀ w r : Nat, 1 ≤ w → w ≤ r →
    r % w ≤ (r - 1) / 2 ∧ (r % w) + 1 ≤ (r + 1) / 2

/-- **Spec P1.2 (Run-Sweep Equivalence):** For any capacity `C ≥ 1`, weight `1 ≤ w ≤ C`,
count `n`, and current residual list `bins` (every residual `≤ C`), item-by-item REF-BFD
produces the exact same bin assignment sequence and final residual list as `sweepRun`. -/
def P1_RunSweepEquiv_Spec : Prop :=
  ∀ (C w n : Nat) (bins : List Nat),
    1 ≤ w → w ≤ C → (∀ r ∈ bins, r ≤ C) →
    refRun C w n bins = sweepRun C w n bins

/-- **Spec P1.3 (Record Count Upper Bound):** On any valid strictly decreasing run sequence
of length `D = runs.length`, total items `N = (runs.map Prod.snd).sum`, and capacity `C ≥ 1`,
IS-BFD emits `T` records satisfying:
  1. `T ≤ N`,
  2. `T ≤ D * (D + 1)`, and
  3. `T ≤ D * (2 * Nat.log 2 (C + 1) + 2)`. -/
def P1_RecordBound_Spec : Prop :=
  ∀ (C : Nat) (runs : List (Nat × Nat)),
    1 ≤ C → ValidRuns C runs →
    let T := (isRunAll C runs 0 ⟨0, []⟩).1.length
    let D := runs.length
    let N := (runs.map Prod.snd).sum
    T ≤ N ∧ T ≤ D * (D + 1) ∧ T ≤ D * (2 * Nat.log 2 (C + 1) + 2)

/-- **Spec P1.4 (Phase-Split Machine Bit-Exact Equivalence):** On any valid strictly decreasing
run sequence for capacity `C ≥ 1`, the heap-free, successor-query-free Phase-Split machine
(`psRunAll`) emits the **exact same record list** as Interval-Sweep (`isRunAll`). -/
def P1_PhaseSplitEquiv_Spec : Prop :=
  ∀ (C : Nat) (runs : List (Nat × Nat)),
    1 ≤ C → ValidRuns C runs →
    (psRunAll C runs 0 ⟨0, [], []⟩).1 = (isRunAll C runs 0 ⟨0, []⟩).1

end HaloUnified.Wave2.Statements.P1
