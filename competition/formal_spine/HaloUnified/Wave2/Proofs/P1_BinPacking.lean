import HaloUnified.Wave2.Statements.P1_BinPacking
import Mathlib.Tactic

/-!
# P1 proofs: Best-Fit-Decreasing, interval sweep and phase-split equivalence

* `P1_HalvingLemma`: elementary arithmetic.
* `P1_RunSweepEquiv`: induction on the item count, carrying a strictly sorted list of the
  feasible `(index, residual)` pairs (`IsFeas`) through each single placement.
* `P1_RecordBound`: per-run counting bounds plus the potential `Phi = ∑ log₂ (res + 1)`.
* `P1_PhaseSplitEquiv`: simulation invariant `Inv` between the two machines.
-/

namespace HaloUnified.Wave2.Proofs.P1
open HaloUnified.Wave2.Statements.P1

theorem P1_HalvingLemma : P1_HalvingLemma_Spec := by
  intro w r hw hwr
  have h1 : r % w < w := Nat.mod_lt _ (by omega)
  have h2 : r % w + w ≤ r := by
    have h0 := Nat.div_add_mod r w
    have h3 : 1 ≤ r / w := Nat.div_pos hwr (by omega)
    have h4 : w * 1 ≤ w * (r / w) := Nat.mul_le_mul_left _ h3
    omega
  omega

/-! ### P1.2 -/

def kle (a b : Nat × Nat) : Prop := a.2 < b.2 ∨ (a.2 = b.2 ∧ a.1 ≤ b.1)
def klt (a b : Nat × Nat) : Prop := a.2 < b.2 ∨ (a.2 = b.2 ∧ a.1 < b.1)

def refFold : Option (Nat × Nat) → (Nat × Nat) → Option (Nat × Nat) := fun acc p =>
  match acc with
  | none => some p
  | some best =>
    if p.2 < best.2 || (p.2 == best.2 && p.1 < best.1) then some p else some best

theorem refFold_some (L : List (Nat × Nat)) : ∀ m : Nat × Nat,
    ∃ m', L.foldl refFold (some m) = some m' ∧ (m' = m ∨ m' ∈ L) ∧ kle m' m ∧ ∀ p ∈ L, kle m' p := by
  induction L with
  | nil => intro m; exact ⟨m, rfl, Or.inl rfl, by unfold kle; omega, by simp⟩
  | cons p L ih =>
    intro m
    by_cases h : (p.2 < m.2 || (p.2 == m.2 && p.1 < m.1)) = true
    · obtain ⟨m', h1, h2, h3, h4⟩ := ih p
      refine ⟨m', ?_, ?_, ?_, ?_⟩
      · simp only [List.foldl_cons, refFold, h, ite_true]; exact h1
      · rcases h2 with h2 | h2
        · exact Or.inr (by simp [h2])
        · exact Or.inr (by simp [h2])
      · simp at h; unfold kle at *; omega
      · intro q hq
        rcases List.mem_cons.1 hq with rfl | hq
        · exact h3
        · exact h4 q hq
    · obtain ⟨m', h1, h2, h3, h4⟩ := ih m
      refine ⟨m', ?_, ?_, h3, ?_⟩
      · simp only [List.foldl_cons, refFold, h]; exact h1
      · rcases h2 with h2 | h2
        · exact Or.inl h2
        · exact Or.inr (by simp [h2])
      · intro q hq
        rcases List.mem_cons.1 hq with rfl | hq
        · simp at h; unfold kle at *; omega
        · exact h4 q hq

theorem refFold_none (L : List (Nat × Nat)) :
    (L = [] ∧ L.foldl refFold none = none) ∨
    ∃ m', L.foldl refFold none = some m' ∧ m' ∈ L ∧ ∀ p ∈ L, kle m' p := by
  cases L with
  | nil => exact Or.inl ⟨rfl, rfl⟩
  | cons p L =>
    right
    obtain ⟨m', h1, h2, h3, h4⟩ := refFold_some L p
    refine ⟨m', h1, ?_, ?_⟩
    · rcases h2 with h2 | h2 <;> simp [h2]
    · intro q hq
      rcases List.mem_cons.1 hq with rfl | hq
      · exact h3
      · exact h4 q hq

theorem mem_indexBins (bins : List Nat) (p : Nat × Nat) :
    p ∈ indexBins bins ↔ bins[p.1]? = some p.2 := by
  obtain ⟨i, r⟩ := p
  unfold indexBins
  rw [List.mem_iff_getElem?]
  constructor
  · rintro ⟨j, hj⟩
    rw [List.getElem?_zip_eq_some] at hj
    obtain ⟨h1, h2⟩ := hj
    rw [List.getElem?_eq_some_iff] at h1
    obtain ⟨h3, h4⟩ := h1
    rw [List.getElem_range] at h4
    subst h4
    exact h2
  · intro h
    refine ⟨i, ?_⟩
    rw [List.getElem?_zip_eq_some]
    have h3 := (List.getElem?_eq_some_iff.1 h).1
    refine ⟨?_, h⟩
    rw [List.getElem?_eq_some_iff]
    exact ⟨by simpa using h3, by simp⟩

def IsFeas (w : Nat) (F : List (Nat × Nat)) (bins : List Nat) : Prop :=
  F.Pairwise klt ∧ ∀ p : Nat × Nat, p ∈ F ↔ (bins[p.1]? = some p.2 ∧ w ≤ p.2)

def refStepBins (C w : Nat) (F : List (Nat × Nat)) (bins : List Nat) : Nat × List Nat :=
  match F with
  | [] => (bins.length, bins ++ [C - w])
  | (i, r) :: _ => (i, bins.set i (r - w))

def nextF (C w : Nat) (F : List (Nat × Nat)) (bins : List Nat) : List (Nat × Nat) :=
  match F with
  | [] => if w ≤ C - w then [(bins.length, C - w)] else []
  | (i, r) :: rest => if w ≤ r - w then (i, r - w) :: rest else rest

theorem refPlaceOne_eq {C w : Nat} {F : List (Nat × Nat)} {bins : List Nat}
    (hF : IsFeas w F bins) : refPlaceOne C w bins = refStepBins C w F bins := by
  have hmem : ∀ p, p ∈ (indexBins bins).filter (fun p => w ≤ p.2) ↔ p ∈ F := by
    intro p; rw [List.mem_filter, mem_indexBins, hF.2 p]; simp
  have hdef : refPlaceOne C w bins =
      match ((indexBins bins).filter (fun p => w ≤ p.2)).foldl refFold none with
      | some (idx, r) => (idx, bins.set idx (r - w))
      | none => (bins.length, bins ++ [C - w]) := rfl
  rw [hdef]
  rcases refFold_none ((indexBins bins).filter (fun p => w ≤ p.2)) with ⟨h1, h2⟩ | ⟨m, h1, h2, h3⟩
  · rw [h2]
    cases F with
    | nil => rfl
    | cons p F => have := (hmem p).2 (by simp); rw [h1] at this; simp at this
  · rw [h1]
    cases F with
    | nil => have := (hmem m).1 h2; simp at this
    | cons p F =>
      have hp := h3 p ((hmem p).2 (by simp))
      have hm := (hmem m).1 h2
      have : m = p := by
        rcases List.mem_cons.1 hm with h | h
        · exact h
        · have := List.rel_of_pairwise_cons hF.1 h
          unfold klt at this; unfold kle at hp; omega
      subst this; rfl

theorem isFeas_next {C w : Nat} {F : List (Nat × Nat)} {bins : List Nat} (hw : 1 ≤ w)
    (hF : IsFeas w F bins) : IsFeas w (nextF C w F bins) (refStepBins C w F bins).2 := by
  obtain ⟨hF1, hF2⟩ := hF
  cases F with
  | nil =>
    have hno : ∀ (j v : Nat), bins[j]? = some v → ¬ w ≤ v := by
      intro j v h1 h2
      have := (hF2 (j, v)).2 ⟨h1, h2⟩
      simp at this
    have key : ∀ p : Nat × Nat, ((bins ++ [C - w])[p.1]? = some p.2 ∧ w ≤ p.2) ↔
        (w ≤ C - w ∧ p = (bins.length, C - w)) := by
      rintro ⟨j, v⟩
      rcases Nat.lt_trichotomy j bins.length with h | h | h
      · rw [List.getElem?_append_left h]
        constructor
        · rintro ⟨h1, h2⟩; exact absurd h2 (hno j v h1)
        · rintro ⟨_, h2⟩; simp at h2; omega
      · subst h
        simp
        constructor
        · rintro ⟨h1, h2⟩; subst h1; exact ⟨h2, rfl⟩
        · rintro ⟨h1, h2⟩; subst h2; exact ⟨rfl, h1⟩
      · rw [List.getElem?_append_right (by omega)]
        have : j - bins.length = (j - bins.length - 1) + 1 := by omega
        rw [this]
        simp
        omega
    refine ⟨?_, ?_⟩
    · show (if w ≤ C - w then [(bins.length, C - w)] else []).Pairwise klt
      split <;> simp
    · intro p
      show p ∈ (if w ≤ C - w then [(bins.length, C - w)] else []) ↔
        ((bins ++ [C - w])[p.1]? = some p.2 ∧ w ≤ p.2)
      rw [key p]
      split <;> rename_i h <;> simp [h]
  | cons a rest =>
    obtain ⟨i, r⟩ := a
    have hir := (hF2 (i, r)).1 (by simp)
    simp only at hir
    obtain ⟨hir1, hir2⟩ := hir
    have hilt : i < bins.length := (List.getElem?_eq_some_iff.1 hir1).1
    have hrest : ∀ p ∈ rest, klt (i, r) p := fun p hp => List.rel_of_pairwise_cons hF1 hp
    have hrest' : rest.Pairwise klt := (List.pairwise_cons.1 hF1).2
    have hne : ∀ p ∈ rest, p.1 ≠ i := by
      intro p hp hpi
      have h1 := ((hF2 p).1 (by simp [hp])).1
      rw [hpi, hir1] at h1
      have h2 := hrest p hp
      unfold klt at h2
      simp at h1 h2
      omega
    refine ⟨?_, ?_⟩
    · show (if w ≤ r - w then (i, r - w) :: rest else rest).Pairwise klt
      split
      · refine List.pairwise_cons.2 ⟨?_, hrest'⟩
        intro p hp
        have := hrest p hp
        unfold klt at *
        simp at *
        omega
      · exact hrest'
    · rintro ⟨j, v⟩
      show (j, v) ∈ (if w ≤ r - w then (i, r - w) :: rest else rest) ↔
        ((bins.set i (r - w))[j]? = some v ∧ w ≤ v)
      rw [List.getElem?_set]
      by_cases hji : i = j
      · subst hji
        simp only [ite_true, hilt]
        have hn : (i, v) ∉ rest := fun h => hne _ h rfl
        split <;> simp [hn] <;> omega
      · simp only [hji, ite_false]
        have hji' : ¬ j = i := fun h => hji h.symm
        have h0 := hF2 (j, v)
        simp only [List.mem_cons, Prod.mk.injEq, hji', false_and, false_or] at h0
        rw [← h0]
        split <;> simp [hji']

theorem sweepFeasible_zero (w : Nat) (F : List (Nat × Nat)) (bins : List Nat) :
    sweepFeasible w 0 F bins = ([], bins) := by
  rw [sweepFeasible]

theorem sweepFeasible_nil (w n : Nat) (bins : List Nat) :
    sweepFeasible w n [] bins = ([], bins) := by
  cases n
  · rw [sweepFeasible]
  · rw [sweepFeasible]
    exact Nat.succ_ne_zero _

theorem sweepFeasible_step {C w r i n : Nat} {rest : List (Nat × Nat)} {bins : List Nat}
    (hw : 1 ≤ w) (hr : w ≤ r) :
    sweepFeasible w (n + 1) ((i, r) :: rest) bins =
      (i :: (sweepFeasible w n (nextF C w ((i, r) :: rest) bins) (bins.set i (r - w))).1,
        (sweepFeasible w n (nextF C w ((i, r) :: rest) bins) (bins.set i (r - w))).2) := by
  have hq1 : (r - w) / w = r / w - 1 := by
    have := Nat.sub_mul_div r w 1
    simpa using this
  have hq0 : 1 ≤ r / w := Nat.div_pos hr (by omega)
  obtain ⟨q, hq⟩ : ∃ q, r / w = q + 1 := ⟨r / w - 1, by omega⟩
  rw [hq] at hq1
  simp only [Nat.add_sub_cancel] at hq1
  rw [sweepFeasible]
  on_goal 2 => exact Nat.succ_ne_zero _
  simp only [hq]
  by_cases h2 : w ≤ r - w
  · have hnf : nextF C w ((i, r) :: rest) bins = (i, r - w) :: rest := by simp [nextF, h2]
    rw [hnf]
    cases n with
    | zero => simp [sweepFeasible_zero]
    | succ m =>
      rw [sweepFeasible]
      on_goal 2 => exact Nat.succ_ne_zero _
      simp only [hq1]
      by_cases h3 : m + 1 ≤ q
      · have h4 : m + 1 + 1 ≤ q + 1 := by omega
        have h5 : r - (m + 1 + 1) * w = r - w - (m + 1) * w := by
          rw [Nat.succ_mul (m + 1) w]; omega
        simp [h3, h4, List.replicate_succ, h5]
      · have h4 : ¬ m + 1 + 1 ≤ q + 1 := by omega
        have h5 : r - (q + 1) * w = r - w - q * w := by
          rw [Nat.succ_mul q w]; omega
        have h6 : m + 1 + 1 - (q + 1) = m + 1 - q := by omega
        simp [h3, h4, List.replicate_succ, h5, h6]
  · have hnf : nextF C w ((i, r) :: rest) bins = rest := by simp [nextF, h2]
    rw [hnf]
    have hq' : q = 0 := by
      by_contra hne
      have h3 : 2 ≤ r / w := by omega
      have h4 := Nat.mul_le_of_le_div _ _ _ h3
      omega
    subst hq'
    cases n with
    | zero => simp [sweepFeasible_zero]
    | succ m => simp

def sweepGen (C w n : Nat) (F : List (Nat × Nat)) (bins : List Nat) : List Nat × List Nat :=
  ((sweepFeasible w n F bins).1 ++
      (sweepNewBins C w (n - (sweepFeasible w n F bins).1.length) (sweepFeasible w n F bins).2).1,
    (sweepNewBins C w (n - (sweepFeasible w n F bins).1.length) (sweepFeasible w n F bins).2).2)

theorem sweepNewBins_zero (C w : Nat) (bins : List Nat) : sweepNewBins C w 0 bins = ([], bins) := by
  rw [sweepNewBins]

theorem sweepGen_step {C w n : Nat} {F : List (Nat × Nat)} {bins : List Nat}
    (hw : 1 ≤ w) (hC : w ≤ C) (hF : ∀ p ∈ F, w ≤ p.2) :
    sweepGen C w (n + 1) F bins =
      ((refStepBins C w F bins).1 ::
          (sweepGen C w n (nextF C w F bins) (refStepBins C w F bins).2).1,
        (sweepGen C w n (nextF C w F bins) (refStepBins C w F bins).2).2) := by
  cases F with
  | cons a rest =>
    obtain ⟨i, r⟩ := a
    have hr : w ≤ r := hF (i, r) (by simp)
    unfold sweepGen
    rw [sweepFeasible_step (C := C) hw hr]
    simp [refStepBins]
  | nil =>
    have hq1 : (C - w) / w = C / w - 1 := by
      have := Nat.sub_mul_div C w 1
      simpa using this
    have hq0 : 1 ≤ C / w := Nat.div_pos hC (by omega)
    obtain ⟨q, hq⟩ : ∃ q, C / w = q + 1 := ⟨C / w - 1, by omega⟩
    rw [hq] at hq1
    simp only [Nat.add_sub_cancel] at hq1
    unfold sweepGen
    simp only [sweepFeasible_nil, List.length_nil, Nat.sub_zero, List.nil_append, refStepBins]
    rw [sweepNewBins]
    simp only [hq]
    by_cases h2 : w ≤ C - w
    · have hnf : nextF C w [] bins = [(bins.length, C - w)] := by simp [nextF, h2]
      rw [hnf]
      cases n with
      | zero => simp [sweepFeasible_zero, sweepNewBins_zero]
      | succ m =>
        rw [sweepFeasible]
        on_goal 2 => exact Nat.succ_ne_zero _
        simp only [hq1, sweepFeasible_nil]
        by_cases h3 : m + 1 ≤ q
        · have h4 : m + 1 + 1 ≤ q + 1 := by omega
          have h5 : C - (m + 1 + 1) * w = C - w - (m + 1) * w := by
            rw [Nat.succ_mul (m + 1) w]; omega
          simp [h3, h4, List.replicate_succ, h5, sweepNewBins_zero]
        · have h4 : ¬ m + 1 + 1 ≤ q + 1 := by omega
          have h5 : C - (q + 1) * w = C - w - q * w := by
            rw [Nat.succ_mul q w]; omega
          have h6 : m + 1 + 1 - (q + 1) = m + 1 - q := by omega
          simp [h3, h4, List.replicate_succ, h5, h6]
    · have hnf : nextF C w [] bins = [] := by simp [nextF, h2]
      rw [hnf]
      have hq' : q = 0 := by
        by_contra hne
        have h3 : 2 ≤ C / w := by omega
        have h4 := Nat.mul_le_of_le_div _ _ _ h3
        omega
      subst hq'
      cases n with
      | zero => simp [sweepFeasible_nil, sweepNewBins_zero]
      | succ m => simp [sweepFeasible_nil]

theorem refRun_eq_sweepGen {C w : Nat} (hw : 1 ≤ w) (hC : w ≤ C) :
    ∀ (n : Nat) (F : List (Nat × Nat)) (bins : List Nat), IsFeas w F bins →
      refRun C w n bins = sweepGen C w n F bins := by
  intro n
  induction n with
  | zero =>
    intro F bins _
    simp [refRun, sweepGen, sweepFeasible_zero, sweepNewBins_zero]
  | succ n ih =>
    intro F bins hF
    have h1 : refRun C w (n + 1) bins =
        ((refPlaceOne C w bins).1 :: (refRun C w n (refPlaceOne C w bins).2).1,
          (refRun C w n (refPlaceOne C w bins).2).2) := rfl
    rw [h1, refPlaceOne_eq hF, ih _ _ (isFeas_next hw hF),
      sweepGen_step hw hC (fun p hp => ((hF.2 p).1 hp).2)]

theorem P1_RunSweepEquiv : P1_RunSweepEquiv_Spec := by
  intro C w n bins hw hC _
  have h1 : sweepRun C w n bins = sweepGen C w n
      (((indexBins bins).filter (fun p => w ≤ p.2)).mergeSort
        (fun a b => a.2 < b.2 || (a.2 == b.2 && a.1 ≤ b.1))) bins := rfl
  rw [h1]
  apply refRun_eq_sweepGen hw hC
  refine ⟨?_, ?_⟩
  · have hs := List.pairwise_mergeSort
      (le := fun (a b : Nat × Nat) => a.2 < b.2 || (a.2 == b.2 && a.1 ≤ b.1))
      (by intro a b c; simp; omega) (by intro a b; simp; omega)
      ((indexBins bins).filter (fun p => w ≤ p.2))
    have hnd : (indexBins bins).Nodup := by
      apply List.Nodup.of_map Prod.fst
      unfold indexBins
      rw [List.map_fst_zip (by simp)]
      exact List.nodup_range
    have hnd2 := (List.mergeSort_perm ((indexBins bins).filter (fun p => w ≤ p.2))
      (fun a b => a.2 < b.2 || (a.2 == b.2 && a.1 ≤ b.1))).nodup_iff.2 (hnd.filter _)
    refine (hs.and hnd2).imp ?_
    rintro ⟨a1, a2⟩ ⟨b1, b2⟩ ⟨h1, h2⟩
    unfold klt
    simp at h1 h2 ⊢
    omega
  · intro p
    rw [(List.mergeSort_perm _ _).mem_iff, List.mem_filter, mem_indexBins]
    simp

/-! ### Shared unfolding lemmas for the interval machines -/

def splitRecs (off lo q n : Nat) : List Record :=
  (if n / q > 0 then [⟨off, lo, lo + n / q, q⟩] else []) ++
    (if n % q > 0 then [⟨off + n / q * q, lo + n / q, lo + n / q + 1, n % q⟩] else [])

def sp1 (w n lo res : Nat) : List Interval :=
  if n / (res / w) > 0 then [⟨lo, lo + n / (res / w), res % w⟩] else []

def sp2 (w n lo res : Nat) : List Interval :=
  if n % (res / w) > 0 then
    [⟨lo + n / (res / w), lo + n / (res / w) + 1, res - n % (res / w) * w⟩] else []

def sp3 (w n : Nat) (iv : Interval) : List Interval :=
  if iv.lo + n / (iv.res / w) + (if n % (iv.res / w) > 0 then 1 else 0) < iv.hi then
    [⟨iv.lo + n / (iv.res / w) + (if n % (iv.res / w) > 0 then 1 else 0), iv.hi, iv.res⟩] else []

theorem PF_zero (w off : Nat) (S : List Interval) :
    isProcessFeasible w off 0 S = ([], S, off, 0) := by
  rw [isProcessFeasible]

theorem PF_nil (w off n : Nat) : isProcessFeasible w off n [] = ([], [], off, n) := by
  cases n
  · rw [isProcessFeasible]
  · rw [isProcessFeasible]
    exact Nat.succ_ne_zero _

theorem PF_cons {w off n : Nat} {iv : Interval} {rest : List Interval} (hn : n ≠ 0) :
    isProcessFeasible w off n (iv :: rest) =
      if (iv.hi - iv.lo) * (iv.res / w) = 0 then
        ((isProcessFeasible w off n rest).1, iv :: (isProcessFeasible w off n rest).2.1,
          (isProcessFeasible w off n rest).2.2.1, (isProcessFeasible w off n rest).2.2.2)
      else if (iv.hi - iv.lo) * (iv.res / w) ≤ n then
        (⟨off, iv.lo, iv.hi, iv.res / w⟩ ::
            (isProcessFeasible w (off + (iv.hi - iv.lo) * (iv.res / w))
              (n - (iv.hi - iv.lo) * (iv.res / w)) rest).1,
          ⟨iv.lo, iv.hi, iv.res % w⟩ ::
            (isProcessFeasible w (off + (iv.hi - iv.lo) * (iv.res / w))
              (n - (iv.hi - iv.lo) * (iv.res / w)) rest).2.1,
          (isProcessFeasible w (off + (iv.hi - iv.lo) * (iv.res / w))
              (n - (iv.hi - iv.lo) * (iv.res / w)) rest).2.2.1,
          (isProcessFeasible w (off + (iv.hi - iv.lo) * (iv.res / w))
              (n - (iv.hi - iv.lo) * (iv.res / w)) rest).2.2.2)
      else
        (splitRecs off iv.lo (iv.res / w) n,
          sp1 w n iv.lo iv.res ++ sp2 w n iv.lo iv.res ++ sp3 w n iv ++ rest, off + n, 0) := by
  rw [isProcessFeasible]
  on_goal 2 => exact hn
  by_cases h1 : (iv.hi - iv.lo) * (iv.res / w) = 0
  · simp only [h1, beq_self_eq_true, ite_true]
  · by_cases h2 : (iv.hi - iv.lo) * (iv.res / w) ≤ n
    · simp only [h1, h2, beq_iff_eq, ite_true, ite_false]
    · simp only [h1, h2, beq_iff_eq, ite_false]
      rfl

theorem ON_eq (C w off n nb : Nat) :
    isOpenNew C w off n nb =
      if n = 0 ∨ C / w = 0 then ([], [], off, nb)
      else (splitRecs off nb (C / w) n, sp1 w n nb C ++ sp2 w n nb C, off + n,
        nb + (n / (C / w) + (if n % (C / w) > 0 then 1 else 0))) := by
  unfold isOpenNew
  by_cases h : n = 0 ∨ C / w = 0
  · have h' : (n == 0 || C / w == 0) = true := by simpa using h
    simp only [h, h', ite_true]
  · have h' : ¬ (n == 0 || C / w == 0) = true := by simpa using h
    simp only [h, h', ite_false]
    rfl

theorem PD_zero (w off : Nat) (S bk : List Interval) :
    psDrain w off 0 S bk = ([], S, bk, off, 0) := by
  rw [psDrain]

theorem PD_nil (w off n : Nat) (bk : List Interval) :
    psDrain w off n [] bk = ([], [], bk, off, n) := by
  cases n
  · rw [psDrain]
  · rw [psDrain]
    exact Nat.succ_ne_zero _

theorem PD_cons {w off n : Nat} {iv : Interval} {rest bk : List Interval} (hn : n ≠ 0) :
    psDrain w off n (iv :: rest) bk =
      if (iv.hi - iv.lo) * (iv.res / w) = 0 then psDrain w off n rest (iv :: bk)
      else if (iv.hi - iv.lo) * (iv.res / w) ≤ n then
        (⟨off, iv.lo, iv.hi, iv.res / w⟩ ::
            (psDrain w (off + (iv.hi - iv.lo) * (iv.res / w))
              (n - (iv.hi - iv.lo) * (iv.res / w)) rest (⟨iv.lo, iv.hi, iv.res % w⟩ :: bk)).1,
          (psDrain w (off + (iv.hi - iv.lo) * (iv.res / w))
              (n - (iv.hi - iv.lo) * (iv.res / w)) rest (⟨iv.lo, iv.hi, iv.res % w⟩ :: bk)).2)
      else
        (splitRecs off iv.lo (iv.res / w) n,
          sp2 w n iv.lo iv.res ++ sp3 w n iv ++ rest, sp1 w n iv.lo iv.res ++ bk, off + n, 0) := by
  rw [psDrain]
  on_goal 2 => exact hn
  by_cases h1 : (iv.hi - iv.lo) * (iv.res / w) = 0
  · simp only [h1, beq_self_eq_true, ite_true]
  · by_cases h2 : (iv.hi - iv.lo) * (iv.res / w) ≤ n
    · simp only [h1, h2, beq_iff_eq, ite_true, ite_false]
    · simp only [h1, h2, beq_iff_eq, ite_false]
      unfold splitRecs sp1 sp2 sp3
      split_ifs <;> rfl



/-! ### P1.3 -/

def Phi (l : List Interval) : Nat := (l.map (fun iv => Nat.log 2 (iv.res + 1))).sum

@[simp] theorem Phi_nil : Phi [] = 0 := rfl
@[simp] theorem Phi_cons (iv : Interval) (l : List Interval) :
    Phi (iv :: l) = Nat.log 2 (iv.res + 1) + Phi l := by simp [Phi]
@[simp] theorem Phi_append (l₁ l₂ : List Interval) : Phi (l₁ ++ l₂) = Phi l₁ + Phi l₂ := by
  simp [Phi]

theorem Phi_perm {l₁ l₂ : List Interval} (h : l₁.Perm l₂) : Phi l₁ = Phi l₂ :=
  (h.map _).sum_eq

theorem Phi_le {C : Nat} : ∀ (l : List Interval), (∀ iv ∈ l, iv.res ≤ C) →
    Phi l ≤ l.length * Nat.log 2 (C + 1) := by
  intro l
  induction l with
  | nil => intro _; simp
  | cons iv l ih =>
    intro h
    have h1 := ih (fun x hx => h x (by simp [hx]))
    have h2 : Nat.log 2 (iv.res + 1) ≤ Nat.log 2 (C + 1) :=
      Nat.log_mono_right (by have := h iv (by simp); omega)
    simp only [Phi_cons, List.length_cons, Nat.succ_mul]
    omega

theorem log_halve {w r : Nat} (hw : 1 ≤ w) (hr : w ≤ r) :
    Nat.log 2 (r % w + 1) + 1 ≤ Nat.log 2 (r + 1) := by
  have h1 := (P1_HalvingLemma w r hw hr).2
  have h2 : Nat.log 2 (r % w + 1) ≤ Nat.log 2 ((r + 1) / 2) := Nat.log_mono_right h1
  rw [Nat.log_div_base] at h2
  have h3 : 0 < Nat.log 2 (r + 1) := Nat.log_pos (by omega) (by omega)
  omega

theorem splitRecs_length (off lo q n : Nat) :
    (splitRecs off lo q n).length ≤ 2 ∧ (splitRecs off lo q n).length ≤ n := by
  unfold splitRecs
  by_cases h1 : n / q > 0
  · obtain ⟨hq, hqn⟩ := Nat.div_pos_iff.1 h1
    by_cases h2 : n % q > 0
    · have := Nat.mod_lt n hq
      simp [h1, h2]; omega
    · simp [h1, h2]; omega
  · by_cases h2 : n % q > 0
    · have := Nat.mod_le n q
      simp [h1, h2]; omega
    · simp [h1, h2]

theorem sp1_length (w n lo res : Nat) : (sp1 w n lo res).length ≤ 1 := by
  unfold sp1; split <;> simp
theorem sp2_length (w n lo res : Nat) : (sp2 w n lo res).length ≤ 1 := by
  unfold sp2; split <;> simp
theorem sp3_length (w n : Nat) (iv : Interval) : (sp3 w n iv).length ≤ 1 := by
  unfold sp3; split_ifs <;> simp

theorem sp1_res {w n lo res : Nat} : ∀ x ∈ sp1 w n lo res, x.res ≤ res := by
  intro x hx
  unfold sp1 at hx
  split at hx
  · simp at hx; subst hx; exact Nat.mod_le _ _
  · simp at hx
theorem sp2_res {w n lo res : Nat} : ∀ x ∈ sp2 w n lo res, x.res ≤ res := by
  intro x hx
  unfold sp2 at hx
  split at hx
  · simp at hx; subst hx; exact Nat.sub_le _ _
  · simp at hx
theorem sp3_res {w n : Nat} {iv : Interval} : ∀ x ∈ sp3 w n iv, x.res = iv.res := by
  intro x hx
  unfold sp3 at hx
  split_ifs at hx <;> simp at hx <;> rw [hx]

theorem Phi_sp3 (w n : Nat) (iv : Interval) : Phi (sp3 w n iv) ≤ Nat.log 2 (iv.res + 1) := by
  unfold sp3; split_ifs <;> simp

theorem PF_count (w : Nat) : ∀ (S : List Interval) (off n : Nat),
    (isProcessFeasible w off n S).1.length + (isProcessFeasible w off n S).2.2.2 ≤ n ∧
    (isProcessFeasible w off n S).1.length ≤ S.length + 1 ∧
    (isProcessFeasible w off n S).2.1.length ≤ S.length + 2 ∧
    (0 < (isProcessFeasible w off n S).2.2.2 →
      (isProcessFeasible w off n S).1.length ≤ S.length ∧
      (isProcessFeasible w off n S).2.1.length = S.length) := by
  intro S
  induction S with
  | nil => intro off n; simp [PF_nil]
  | cons iv rest ih =>
    intro off n
    by_cases hn : n = 0
    · subst hn; simp [PF_zero]
    · rw [PF_cons hn]
      split_ifs with h1 h2
      · have := ih off n
        simp only [List.length_cons]
        omega
      · have := ih (off + (iv.hi - iv.lo) * (iv.res / w)) (n - (iv.hi - iv.lo) * (iv.res / w))
        simp only [List.length_cons]
        omega
      · have h3 := splitRecs_length off iv.lo (iv.res / w) n
        have h4 := sp1_length w n iv.lo iv.res
        have h5 := sp2_length w n iv.lo iv.res
        have h6 := sp3_length w n iv
        simp only [List.length_cons, List.length_append]
        omega

theorem PF_pot {C w : Nat} (hw : 1 ≤ w) : ∀ (S : List Interval) (off n : Nat),
    (∀ iv ∈ S, w ≤ iv.res ∧ iv.res ≤ C) →
    (∀ iv ∈ (isProcessFeasible w off n S).2.1, iv.res ≤ C) ∧
    (isProcessFeasible w off n S).1.length + Phi (isProcessFeasible w off n S).2.1 ≤
      Phi S + (2 * Nat.log 2 (C + 1) + 2) ∧
    (0 < (isProcessFeasible w off n S).2.2.2 →
      (isProcessFeasible w off n S).1.length + Phi (isProcessFeasible w off n S).2.1 ≤ Phi S) := by
  intro S
  induction S with
  | nil => intro off n _; simp [PF_nil]
  | cons iv rest ih =>
    intro off n hS
    have hiv := hS iv (by simp)
    have hrest : ∀ x ∈ rest, w ≤ x.res ∧ x.res ≤ C := fun x hx => hS x (by simp [hx])
    by_cases hn : n = 0
    · subst hn
      simp only [PF_zero]
      exact ⟨fun x hx => (hS x hx).2, by simp, by simp⟩
    · have hpf := PF_cons (w := w) (off := off) (iv := iv) (rest := rest) hn
      split_ifs at hpf with h1 h2 <;> rw [hpf]
      · obtain ⟨ih1, ih2, ih3⟩ := ih off n hrest
        refine ⟨?_, ?_, ?_⟩
        · intro x hx
          rcases List.mem_cons.1 hx with rfl | hx
          · exact hiv.2
          · exact ih1 x hx
        · simp only [Phi_cons]
          omega
        · simp only [Phi_cons]
          omega
      · obtain ⟨ih1, ih2, ih3⟩ := ih (off + (iv.hi - iv.lo) * (iv.res / w))
          (n - (iv.hi - iv.lo) * (iv.res / w)) hrest
        have hl := log_halve hw hiv.1
        refine ⟨?_, ?_, ?_⟩
        · intro x hx
          rcases List.mem_cons.1 hx with rfl | hx
          · exact le_trans (Nat.mod_le _ _) hiv.2
          · exact ih1 x hx
        · simp only [Phi_cons, List.length_cons]
          omega
        · simp only [Phi_cons, List.length_cons]
          omega
      · have h3 := (splitRecs_length off iv.lo (iv.res / w) n).1
        have r1 : ∀ x ∈ sp1 w n iv.lo iv.res, x.res ≤ C := fun x hx => le_trans (sp1_res x hx) hiv.2
        have r2 : ∀ x ∈ sp2 w n iv.lo iv.res, x.res ≤ C := fun x hx => le_trans (sp2_res x hx) hiv.2
        have p1 := Phi_le _ r1
        have p2 := Phi_le _ r2
        have p3 := Phi_sp3 w n iv
        have h4 := sp1_length w n iv.lo iv.res
        have h5 := sp2_length w n iv.lo iv.res
        have p1' := le_trans p1 (Nat.mul_le_mul_right _ h4)
        have p2' := le_trans p2 (Nat.mul_le_mul_right _ h5)
        refine ⟨?_, ?_, ?_⟩
        · intro x hx
          simp only [List.mem_append] at hx
          rcases hx with ((hx | hx) | hx) | hx
          · exact r1 x hx
          · exact r2 x hx
          · rw [sp3_res x hx]; exact hiv.2
          · exact (hrest x hx).2
        · simp only [Phi_cons, Phi_append]
          omega
        · intro h; exact absurd h (Nat.lt_irrefl 0)

theorem ON_bounds (C w off n nb : Nat) :
    (isOpenNew C w off n nb).1.length ≤ n ∧ (isOpenNew C w off n nb).1.length ≤ 2 ∧
    (isOpenNew C w off n nb).2.1.length ≤ 2 ∧
    (∀ iv ∈ (isOpenNew C w off n nb).2.1, iv.res ≤ C) ∧
    (n = 0 → (isOpenNew C w off n nb).1 = [] ∧ (isOpenNew C w off n nb).2.1 = []) := by
  rw [ON_eq]
  by_cases h : n = 0 ∨ C / w = 0
  · simp only [h, ite_true]
    simp
  · simp only [h, ite_false]
    have h3 := splitRecs_length off nb (C / w) n
    have h4 := sp1_length w n nb C
    have h5 := sp2_length w n nb C
    refine ⟨h3.2, h3.1, by simp only [List.length_append]; omega, ?_, fun h0 => absurd (Or.inl h0) h⟩
    intro x hx
    simp only [List.mem_append] at hx
    rcases hx with hx | hx
    · exact sp1_res x hx
    · exact sp2_res x hx

def feasS (w : Nat) (I : List Interval) : List Interval :=
  (I.filter (fun iv => w ≤ iv.res)).mergeSort Interval.lexLe

def infeasL (w : Nat) (I : List Interval) : List Interval :=
  I.filter (fun iv => !decide (w ≤ iv.res))

theorem isRunStep_eq (C w n off : Nat) (st : ISState) :
    isRunStep C w n off st =
      ((isProcessFeasible w off n (feasS w st.intervals)).1 ++
          (isOpenNew C w (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
            (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 st.nextBin).1,
        (isOpenNew C w (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
            (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 st.nextBin).2.2.1,
        ⟨(isOpenNew C w (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
            (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 st.nextBin).2.2.2,
          infeasL w st.intervals ++ (isProcessFeasible w off n (feasS w st.intervals)).2.1 ++
          (isOpenNew C w (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
            (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 st.nextBin).2.1⟩) := by
  unfold isRunStep
  rw [List.partition_eq_filter_filter]
  rfl

theorem feas_infeas_perm (w : Nat) (I : List Interval) : (feasS w I ++ infeasL w I).Perm I :=
  ((List.mergeSort_perm _ _).append_right _).trans (List.filter_append_perm _ I)

theorem RS_bounds (C w n off : Nat) (st : ISState) :
    (isRunStep C w n off st).1.length ≤ n ∧
    (isRunStep C w n off st).1.length ≤ st.intervals.length + 2 ∧
    (isRunStep C w n off st).2.2.intervals.length ≤ st.intervals.length + 2 ∧
    (1 ≤ w → (∀ iv ∈ st.intervals, iv.res ≤ C) →
      (∀ iv ∈ (isRunStep C w n off st).2.2.intervals, iv.res ≤ C) ∧
      (isRunStep C w n off st).1.length + Phi (isRunStep C w n off st).2.2.intervals ≤
        Phi st.intervals + (2 * Nat.log 2 (C + 1) + 2)) := by
  rw [isRunStep_eq]
  have hperm := feas_infeas_perm w st.intervals
  have hlen := hperm.length_eq
  have hphi := Phi_perm hperm
  simp only [List.length_append, Phi_append] at hlen hphi
  obtain ⟨c1, c2, c3, c4⟩ := PF_count w (feasS w st.intervals) off n
  obtain ⟨o1, o2, o3, o4, o5⟩ := ON_bounds C w (isProcessFeasible w off n (feasS w st.intervals)).2.2.1
    (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 st.nextBin
  have o6 := Phi_le _ o4
  have o7 := le_trans o6 (Nat.mul_le_mul_right _ o3)
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [List.length_append]; omega
  · simp only [List.length_append]
    rcases Nat.eq_zero_or_pos (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 with h | h
    · have := (o5 h).1
      rw [this]; simp only [List.length_nil]; omega
    · have := c4 h; omega
  · simp only [List.length_append]
    rcases Nat.eq_zero_or_pos (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 with h | h
    · have := (o5 h).2
      rw [this]; simp only [List.length_nil]; omega
    · have := c4 h; omega
  · intro hw hC
    have hS : ∀ iv ∈ feasS w st.intervals, w ≤ iv.res ∧ iv.res ≤ C := by
      intro iv hiv
      have h1 : iv ∈ st.intervals.filter (fun iv => w ≤ iv.res) :=
        (List.mergeSort_perm _ _).mem_iff.1 hiv
      rw [List.mem_filter] at h1
      exact ⟨by simpa using h1.2, hC iv h1.1⟩
    obtain ⟨p1, p2, p3⟩ := PF_pot (C := C) hw (feasS w st.intervals) off n hS
    refine ⟨?_, ?_⟩
    · intro iv hiv
      simp only [List.mem_append] at hiv
      rcases hiv with (hiv | hiv) | hiv
      · exact hC iv (List.mem_filter.1 hiv).1
      · exact p1 iv hiv
      · exact o4 iv hiv
    · simp only [List.length_append, Phi_append]
      rcases Nat.eq_zero_or_pos (isProcessFeasible w off n (feasS w st.intervals)).2.2.2 with h | h
      · have h1 := (o5 h).1
        have h2 := (o5 h).2
        rw [h1, h2]
        simp only [List.length_nil, Phi_nil]
        omega
      · have := p3 h
        omega

theorem RA_count (C : Nat) : ∀ (runs : List (Nat × Nat)) (off : Nat) (st : ISState),
    (isRunAll C runs off st).1.length ≤ (runs.map Prod.snd).sum ∧
    (isRunAll C runs off st).1.length ≤ runs.length * (st.intervals.length + runs.length + 1) := by
  intro runs
  induction runs with
  | nil => intro off st; simp [isRunAll]
  | cons p runs ih =>
    intro off st
    obtain ⟨w, n⟩ := p
    have he : isRunAll C ((w, n) :: runs) off st =
      ((isRunStep C w n off st).1 ++
        (isRunAll C runs (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2).1,
        (isRunAll C runs (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2).2) := rfl
    rw [he]
    obtain ⟨b1, b2, b3, _⟩ := RS_bounds C w n off st
    obtain ⟨i1, i2⟩ := ih (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2
    refine ⟨?_, ?_⟩
    · simp only [List.length_append, List.map_cons, List.sum_cons]; omega
    · simp only [List.length_append, List.length_cons]
      have h1 : runs.length * ((isRunStep C w n off st).2.2.intervals.length + runs.length + 1) ≤
          runs.length * (st.intervals.length + 2 + runs.length + 1) :=
        Nat.mul_le_mul_left _ (by omega)
      have h2 : (runs.length + 1) * (st.intervals.length + (runs.length + 1) + 1) =
          runs.length * (st.intervals.length + 2 + runs.length + 1) +
            (st.intervals.length + 2) := by ring
      omega

theorem RA_pot (C : Nat) : ∀ (runs : List (Nat × Nat)) (off : Nat) (st : ISState),
    (∀ p ∈ runs, 1 ≤ p.1) → (∀ iv ∈ st.intervals, iv.res ≤ C) →
    (isRunAll C runs off st).1.length ≤
      Phi st.intervals + runs.length * (2 * Nat.log 2 (C + 1) + 2) := by
  intro runs
  induction runs with
  | nil => intro off st _ _; simp [isRunAll]
  | cons p runs ih =>
    intro off st hr hC
    obtain ⟨w, n⟩ := p
    have he : isRunAll C ((w, n) :: runs) off st =
      ((isRunStep C w n off st).1 ++
        (isRunAll C runs (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2).1,
        (isRunAll C runs (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2).2) := rfl
    rw [he]
    obtain ⟨_, _, _, b4⟩ := RS_bounds C w n off st
    obtain ⟨b5, b6⟩ := b4 (hr (w, n) (by simp)) hC
    have i1 := ih (isRunStep C w n off st).2.1 (isRunStep C w n off st).2.2
      (fun p hp => hr p (by simp [hp])) b5
    have hm : (runs.length + 1) * (2 * Nat.log 2 (C + 1) + 2) =
        runs.length * (2 * Nat.log 2 (C + 1) + 2) + (2 * Nat.log 2 (C + 1) + 2) := Nat.succ_mul _ _
    simp only [List.length_append, List.length_cons]
    omega

theorem P1_RecordBound : P1_RecordBound_Spec := by
  intro C runs _ hv
  have h1 := RA_count C runs 0 ⟨0, []⟩
  have h2 := RA_pot C runs 0 ⟨0, []⟩ (fun p hp => (hv.1 p hp).1) (by simp)
  simp only [List.length_nil, Nat.zero_add, Phi_nil] at h1 h2
  exact ⟨h1.1, h1.2, h2⟩



/-! ### P1.4 -/

def Dj (a b : Interval) : Prop := a.hi ≤ b.lo ∨ b.hi ≤ a.lo

instance : Std.Symm Dj := ⟨fun _ _ h => h.symm⟩

def DJ (nb : Nat) (l : List Interval) : Prop :=
  (∀ iv ∈ l, iv.lo < iv.hi ∧ iv.hi ≤ nb) ∧ l.Pairwise Dj

theorem DJ_perm {nb : Nat} {l₁ l₂ : List Interval} (h : l₁.Perm l₂) (hd : DJ nb l₁) :
    DJ nb l₂ :=
  ⟨fun iv hiv => hd.1 iv (h.mem_iff.2 hiv), (h.pairwise_iff (fun h => h.symm)).1 hd.2⟩

theorem DJ_replace {nb : Nat} {a b : Interval} {L : List Interval} (h1 : a.lo = b.lo)
    (h2 : a.hi = b.hi) (hd : DJ nb (a :: L)) : DJ nb (b :: L) := by
  obtain ⟨hd1, hd2⟩ := hd
  rw [List.pairwise_cons] at hd2
  refine ⟨?_, List.pairwise_cons.2 ⟨?_, hd2.2⟩⟩
  · intro x hx
    rcases List.mem_cons.1 hx with rfl | hx
    · have := hd1 a (by simp); omega
    · exact hd1 x (by simp [hx])
  · intro x hx
    have := hd2.1 x hx
    unfold Dj at *
    omega

theorem DJ_split {nb w n : Nat} {iv : Interval} {Y : List Interval} (hd : DJ nb (iv :: Y))
    (hfit : iv.lo + n / (iv.res / w) + (if n % (iv.res / w) > 0 then 1 else 0) ≤ iv.hi) :
    DJ nb (sp1 w n iv.lo iv.res ++ sp2 w n iv.lo iv.res ++ sp3 w n iv ++ Y) := by
  obtain ⟨hd1, hd2⟩ := hd
  rw [List.pairwise_cons] at hd2
  have hA : ∀ x ∈ sp1 w n iv.lo iv.res ++ sp2 w n iv.lo iv.res ++ sp3 w n iv,
      iv.lo ≤ x.lo ∧ x.lo < x.hi ∧ x.hi ≤ iv.hi := by
    intro x hx
    simp only [List.mem_append] at hx
    rcases hx with (hx | hx) | hx
    · unfold sp1 at hx
      generalize n / (iv.res / w) = f at *
      generalize n % (iv.res / w) = k at *
      split_ifs at hx hfit <;> simp at hx <;> subst hx <;> simp <;> omega
    · unfold sp2 at hx
      generalize n / (iv.res / w) = f at *
      generalize n % (iv.res / w) = k at *
      split_ifs at hx hfit
      · simp at hx; subst hx; simp; omega
      · simp at hx
    · unfold sp3 at hx
      generalize n / (iv.res / w) = f at *
      generalize n % (iv.res / w) = k at *
      split_ifs at hx hfit <;> simp at hx <;> subst hx <;> simp <;> omega
  have hAp : (sp1 w n iv.lo iv.res ++ sp2 w n iv.lo iv.res ++ sp3 w n iv).Pairwise Dj := by
    unfold sp1 sp2 sp3
    split_ifs <;> simp [Dj]
  have hivb := hd1 iv (by simp)
  refine ⟨?_, ?_⟩
  · intro x hx
    rcases List.mem_append.1 hx with hx | hx
    · have := hA x hx; omega
    · exact hd1 x (by simp [hx])
  · refine List.pairwise_append.2 ⟨hAp, hd2.2, ?_⟩
    intro a ha b hb
    have h1 := hA a ha
    have h2 := hd2.1 b hb
    unfold Dj at *
    omega

theorem DJ_new {nb C w off n : Nat} {L : List Interval} (hd : DJ nb L) :
    DJ (isOpenNew C w off n nb).2.2.2 ((isOpenNew C w off n nb).2.1 ++ L) := by
  rw [ON_eq]
  by_cases h : n = 0 ∨ C / w = 0
  · simp only [h, ite_true]
    simpa using hd
  · simp only [h, ite_false]
    have hadd : 1 ≤ n / (C / w) + (if n % (C / w) > 0 then 1 else 0) := by
      have := Nat.div_add_mod n (C / w)
      generalize n / (C / w) = f at *
      generalize n % (C / w) = k at *
      split_ifs with hk
      · omega
      · have h0 : k = 0 := by omega
        rw [h0] at this
        rcases Nat.eq_zero_or_pos f with h1 | h1
        · rw [h1] at this; simp at this; omega
        · omega
    have hd' : DJ (nb + (n / (C / w) + (if n % (C / w) > 0 then 1 else 0)))
        (⟨nb, nb + (n / (C / w) + (if n % (C / w) > 0 then 1 else 0)), C⟩ :: L) := by
      refine ⟨?_, List.pairwise_cons.2 ⟨?_, hd.2⟩⟩
      · intro x hx
        rcases List.mem_cons.1 hx with rfl | hx
        · simp only; omega
        · have := hd.1 x hx; omega
      · intro x hx
        have := hd.1 x hx
        unfold Dj
        simp only
        omega
    have hs := DJ_split (w := w) (n := n) hd' (by simp only; omega)
    have h3 : sp3 w n ⟨nb, nb + (n / (C / w) + (if n % (C / w) > 0 then 1 else 0)), C⟩ = [] := by
      unfold sp3
      simp only
      rw [ite_eq_right_iff]
      intro hlt
      omega
    rw [h3] at hs
    simpa using hs

theorem PF_DJ {nb w : Nat} : ∀ (S : List Interval) (off n : Nat) (X : List Interval),
    DJ nb (S ++ X) → DJ nb ((isProcessFeasible w off n S).2.1 ++ X) := by
  intro S
  induction S with
  | nil => intro off n X h; simpa [PF_nil] using h
  | cons iv rest ih =>
    intro off n X hd
    by_cases hn : n = 0
    · subst hn; simpa [PF_zero] using hd
    · have hpf := PF_cons (w := w) (off := off) (iv := iv) (rest := rest) hn
      split_ifs at hpf with h1 h2 <;> rw [hpf]
      · have h3 : DJ nb (rest ++ iv :: X) := DJ_perm List.perm_middle.symm hd
        exact DJ_perm List.perm_middle (ih off n _ h3)
      · have h3 : DJ nb (rest ++ ⟨iv.lo, iv.hi, iv.res % w⟩ :: X) :=
          DJ_perm List.perm_middle.symm
            (DJ_replace (a := iv) (b := ⟨iv.lo, iv.hi, iv.res % w⟩) (L := rest ++ X) rfl rfl hd)
        exact DJ_perm List.perm_middle (ih _ _ _ h3)
      · have hq : 0 < iv.res / w := by
          rcases Nat.eq_zero_or_pos (iv.res / w) with h | h
          · rw [h] at h1; simp at h1
          · exact h
        have h3 : n / (iv.res / w) < iv.hi - iv.lo :=
          Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)
        have hfit : iv.lo + n / (iv.res / w) + (if n % (iv.res / w) > 0 then 1 else 0) ≤ iv.hi := by
          generalize n / (iv.res / w) = f at *
          split_ifs <;> omega
        have := DJ_split (w := w) (n := n) (Y := rest ++ X) hd hfit
        simpa [List.append_assoc] using this

theorem cap_ne_zero {w : Nat} {iv : Interval} (hw : 1 ≤ w) (h1 : iv.lo < iv.hi)
    (h2 : w ≤ iv.res) : (iv.hi - iv.lo) * (iv.res / w) ≠ 0 := by
  have h3 : 0 < iv.res / w := Nat.div_pos h2 (by omega)
  exact Nat.mul_ne_zero (by omega) (by omega)

theorem PF_rem {w : Nat} (hw : 1 ≤ w) : ∀ (S : List Interval) (off n : Nat),
    (∀ iv ∈ S, iv.lo < iv.hi ∧ w ≤ iv.res) →
    0 < (isProcessFeasible w off n S).2.2.2 →
    ∀ x ∈ (isProcessFeasible w off n S).2.1, x.res < w := by
  intro S
  induction S with
  | nil => intro off n _; simp [PF_nil]
  | cons iv rest ih =>
    intro off n hS
    have hiv := hS iv (by simp)
    have hrest : ∀ x ∈ rest, x.lo < x.hi ∧ w ≤ x.res := fun x hx => hS x (by simp [hx])
    by_cases hn : n = 0
    · subst hn; simp [PF_zero]
    · have hpf := PF_cons (w := w) (off := off) (iv := iv) (rest := rest) hn
      split_ifs at hpf with h1 h2 <;> rw [hpf]
      · exact absurd h1 (cap_ne_zero hw hiv.1 hiv.2)
      · intro hrem x hx
        rcases List.mem_cons.1 hx with rfl | hx
        · exact Nat.mod_lt _ (by omega)
        · exact ih _ _ hrest hrem x hx
      · intro h; exact absurd h (Nat.lt_irrefl 0)

theorem lexLe_iff (a b : Interval) :
    a.lexLe b = true ↔ a.res < b.res ∨ (a.res = b.res ∧ a.lo ≤ b.lo) := by
  simp [Interval.lexLe]

theorem sp1_lt {w n lo res : Nat} (hw : 1 ≤ w) : ∀ x ∈ sp1 w n lo res, x.res < w := by
  intro x hx
  unfold sp1 at hx
  split at hx
  · simp at hx; subst hx; exact Nat.mod_lt _ (by omega)
  · simp at hx

theorem sp2_ge {w n lo res : Nat} (hw : 1 ≤ w) (hres : w ≤ res) :
    ∀ x ∈ sp2 w n lo res, w ≤ x.res ∧ x.res < res := by
  intro x hx
  unfold sp2 at hx
  split at hx
  · rename_i hk
    simp at hx; subst hx
    have hq : 0 < res / w := Nat.div_pos hres (by omega)
    have h1 := Nat.mod_lt n hq
    have h2 : (n % (res / w) + 1) * w ≤ (res / w) * w := Nat.mul_le_mul_right w (by omega)
    have h3 : res / w * w ≤ res := Nat.div_mul_le_self res w
    have h4 : 1 * w ≤ n % (res / w) * w := Nat.mul_le_mul_right w (by omega)
    rw [Nat.succ_mul] at h2
    simp only
    generalize n % (res / w) = k at *
    generalize res / w * w = qw at *
    omega
  · simp at hx

theorem sp3_mem {w n : Nat} {iv : Interval} :
    ∀ x ∈ sp3 w n iv, x.res = iv.res ∧ x.lo < iv.hi := by
  intro x hx
  unfold sp3 at hx
  split_ifs at hx <;> simp at hx <;> subst hx <;> simp <;> omega

theorem sp1_reverse (w n lo res : Nat) : (sp1 w n lo res).reverse = sp1 w n lo res := by
  unfold sp1; split <;> simp

theorem sp2_pairwise (R : Interval → Interval → Prop) (w n lo res : Nat) :
    (sp2 w n lo res).Pairwise R := by
  unfold sp2; split <;> simp

theorem sp3_pairwise (R : Interval → Interval → Prop) (w n : Nat) (iv : Interval) :
    (sp3 w n iv).Pairwise R := by
  unfold sp3; split_ifs <;> simp

theorem split_filter {w n : Nat} {iv : Interval} {rest : List Interval} (hw : 1 ≤ w)
    (hiv : w ≤ iv.res) (hrest : ∀ x ∈ rest, w ≤ x.res) :
    (sp1 w n iv.lo iv.res ++ sp2 w n iv.lo iv.res ++ sp3 w n iv ++ rest).filter
        (fun x => decide (w ≤ x.res)) = sp2 w n iv.lo iv.res ++ sp3 w n iv ++ rest ∧
    (sp1 w n iv.lo iv.res ++ sp2 w n iv.lo iv.res ++ sp3 w n iv ++ rest).filter
        (fun x => !decide (w ≤ x.res)) = sp1 w n iv.lo iv.res := by
  have a1 : (sp1 w n iv.lo iv.res).filter (fun x => decide (w ≤ x.res)) = [] :=
    List.filter_eq_nil_iff.2 (fun x hx => by have := sp1_lt hw x hx; simp; omega)
  have a2 : (sp1 w n iv.lo iv.res).filter (fun x => !decide (w ≤ x.res)) = sp1 w n iv.lo iv.res :=
    List.filter_eq_self.2 (fun x hx => by have := sp1_lt hw x hx; simp; omega)
  have b1 : (sp2 w n iv.lo iv.res).filter (fun x => decide (w ≤ x.res)) = sp2 w n iv.lo iv.res :=
    List.filter_eq_self.2 (fun x hx => by have := sp2_ge hw hiv x hx; simp; omega)
  have b2 : (sp2 w n iv.lo iv.res).filter (fun x => !decide (w ≤ x.res)) = [] :=
    List.filter_eq_nil_iff.2 (fun x hx => by have := sp2_ge hw hiv x hx; simp; omega)
  have c1 : (sp3 w n iv).filter (fun x => decide (w ≤ x.res)) = sp3 w n iv :=
    List.filter_eq_self.2 (fun x hx => by have := sp3_mem x hx; simp; omega)
  have c2 : (sp3 w n iv).filter (fun x => !decide (w ≤ x.res)) = [] :=
    List.filter_eq_nil_iff.2 (fun x hx => by have := sp3_mem x hx; simp; omega)
  have d1 : rest.filter (fun x => decide (w ≤ x.res)) = rest :=
    List.filter_eq_self.2 (fun x hx => by have := hrest x hx; simpa using this)
  have d2 : rest.filter (fun x => !decide (w ≤ x.res)) = [] :=
    List.filter_eq_nil_iff.2 (fun x hx => by have := hrest x hx; simpa using this)
  simp only [List.filter_append, a1, a2, b1, b2, c1, c2, d1, d2, List.nil_append, List.append_nil,
    and_self]

theorem psDrain_eq {w : Nat} (hw : 1 ≤ w) : ∀ (S : List Interval) (off n : Nat)
    (bk : List Interval), (∀ iv ∈ S, iv.lo < iv.hi ∧ w ≤ iv.res) →
    psDrain w off n S bk =
      ((isProcessFeasible w off n S).1,
        (isProcessFeasible w off n S).2.1.filter (fun x => decide (w ≤ x.res)),
        ((isProcessFeasible w off n S).2.1.filter (fun x => !decide (w ≤ x.res))).reverse ++ bk,
        (isProcessFeasible w off n S).2.2.1, (isProcessFeasible w off n S).2.2.2) := by
  intro S
  induction S with
  | nil => intro off n bk _; simp [PF_nil, PD_nil]
  | cons iv rest ih =>
    intro off n bk hS
    have hiv := hS iv (by simp)
    have hrest : ∀ x ∈ rest, x.lo < x.hi ∧ w ≤ x.res := fun x hx => hS x (by simp [hx])
    have d1 : ∀ (l : List Interval), (∀ x ∈ l, x.lo < x.hi ∧ w ≤ x.res) →
        l.filter (fun x => decide (w ≤ x.res)) = l := fun l hl =>
      List.filter_eq_self.2 (fun x hx => by have := (hl x hx).2; simpa using this)
    have d2 : ∀ (l : List Interval), (∀ x ∈ l, x.lo < x.hi ∧ w ≤ x.res) →
        l.filter (fun x => !decide (w ≤ x.res)) = [] := fun l hl =>
      List.filter_eq_nil_iff.2 (fun x hx => by have := (hl x hx).2; simpa using this)
    by_cases hn : n = 0
    · subst hn
      simp only [PF_zero, PD_zero, d1 _ hS, d2 _ hS, List.reverse_nil, List.nil_append]
    · have hpf := PF_cons (w := w) (off := off) (iv := iv) (rest := rest) hn
      have hpd := PD_cons (w := w) (off := off) (iv := iv) (rest := rest) (bk := bk) hn
      split_ifs at hpf hpd with h1 h2 <;> rw [hpf, hpd]
      · exact absurd h1 (cap_ne_zero hw hiv.1 hiv.2)
      · rw [ih _ _ _ hrest]
        have hlt : iv.res % w < w := Nat.mod_lt _ (by omega)
        have e1 : decide (w ≤ iv.res % w) = false := by simpa using hlt
        simp [e1]
      · obtain ⟨f1, f2⟩ := split_filter (n := n) hw hiv.2 (fun x hx => (hrest x hx).2)
        simp only [f1, f2, sp1_reverse]

theorem PF_sorted {w : Nat} (hw : 1 ≤ w) : ∀ (S : List Interval) (off n : Nat),
    (∀ iv ∈ S, iv.lo < iv.hi ∧ w ≤ iv.res) →
    S.Pairwise (fun a b => a.lexLe b = true) → S.Pairwise Dj →
    ((isProcessFeasible w off n S).2.1.filter (fun x => decide (w ≤ x.res))).Pairwise
      (fun a b => a.lexLe b = true) := by
  intro S
  induction S with
  | nil => intro off n _ _ _; simp [PF_nil]
  | cons iv rest ih =>
    intro off n hS hs hd
    have hiv := hS iv (by simp)
    have hrest : ∀ x ∈ rest, x.lo < x.hi ∧ w ≤ x.res := fun x hx => hS x (by simp [hx])
    rw [List.pairwise_cons] at hs hd
    by_cases hn : n = 0
    · subst hn
      simp only [PF_zero]
      exact (List.pairwise_cons.2 hs).filter _
    · have hpf := PF_cons (w := w) (off := off) (iv := iv) (rest := rest) hn
      split_ifs at hpf with h1 h2 <;> rw [hpf]
      · exact absurd h1 (cap_ne_zero hw hiv.1 hiv.2)
      · have hlt : iv.res % w < w := Nat.mod_lt _ (by omega)
        have e1 : decide (w ≤ iv.res % w) = false := by simpa using hlt
        simp only [List.filter_cons, e1]
        exact ih _ _ hrest hs.2 hd.2
      · obtain ⟨f1, _⟩ := split_filter (n := n) hw hiv.2 (fun x hx => (hrest x hx).2)
        simp only [f1]
        have hrb : ∀ b ∈ rest, iv.res ≤ b.res := by
          intro b hb
          have := (lexLe_iff iv b).1 (hs.1 b hb)
          omega
        rw [List.append_assoc]
        refine List.pairwise_append.2 ⟨sp2_pairwise _ _ _ _ _, ?_, ?_⟩
        · refine List.pairwise_append.2 ⟨sp3_pairwise _ _ _ _, hs.2, ?_⟩
          intro a ha b hb
          have h3 := sp3_mem a ha
          have h4 := (lexLe_iff iv b).1 (hs.1 b hb)
          have h5 := hd.1 b hb
          have h6 := (hrest b hb).1
          rw [lexLe_iff]
          unfold Dj at h5
          omega
        · intro a ha b hb
          have h3 := sp2_ge hw hiv.2 a ha
          rw [lexLe_iff]
          rcases List.mem_append.1 hb with hb | hb
          · have := sp3_mem b hb; omega
          · have := hrb b hb; omega

theorem ON_filter_pairwise (R : Interval → Interval → Prop) {C w : Nat} (off n nb : Nat)
    (hw : 1 ≤ w) :
    ((isOpenNew C w off n nb).2.1.filter (fun x => decide (w ≤ x.res))).Pairwise R := by
  rw [ON_eq]
  by_cases h : n = 0 ∨ C / w = 0
  · simp only [h, ite_true]
    simp
  · simp only [h, ite_false]
    have a1 : (sp1 w n nb C).filter (fun x => decide (w ≤ x.res)) = [] :=
      List.filter_eq_nil_iff.2 (fun x hx => by have := sp1_lt hw x hx; simp; omega)
    rw [List.filter_append, a1, List.nil_append]
    exact (sp2_pairwise R _ _ _ _).filter _

theorem psRunStep_eq (C w n off : Nat) (st : PSState) :
    psRunStep C w n off st =
      ((psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).1 ++
          (isOpenNew C w
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.1
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.2
            st.nextBin).1,
        (isOpenNew C w
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.1
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.2
            st.nextBin).2.2.1,
        ⟨(isOpenNew C w
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.1
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.2
            st.nextBin).2.2.2,
          (isOpenNew C w
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.1
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.2
            st.nextBin).2.1.filter (fun x => decide (w ≤ x.res)) ++
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.1,
          (isOpenNew C w
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.1
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.2.2
            st.nextBin).2.1.filter (fun x => !decide (w ≤ x.res)) ++
            (psDrain w off n (feasS w st.buckets ++ st.stack) (infeasL w st.buckets)).2.2.1⟩) := by
  unfold psRunStep psTransition
  simp only [List.partition_eq_filter_filter]
  rfl

theorem feasS_sorted (w : Nat) (I : List Interval) :
    (feasS w I).Pairwise (fun a b => a.lexLe b = true) :=
  List.pairwise_mergeSort (le := Interval.lexLe)
    (by intro a b c; simp only [lexLe_iff]; omega)
    (by intro a b; simp [Interval.lexLe]; omega) _

theorem feasS_perm (w : Nat) (I : List Interval) :
    (feasS w I).Perm (I.filter (fun x => decide (w ≤ x.res))) := List.mergeSort_perm _ _

def Inv (W : Nat) (stI : ISState) (stP : PSState) : Prop :=
  stP.nextBin = stI.nextBin ∧ (stP.stack ++ stP.buckets).Perm stI.intervals ∧
  stP.stack.Pairwise (fun a b => a.lexLe b = true) ∧ (∀ iv ∈ stP.stack, W ≤ iv.res) ∧
  (∀ iv ∈ stP.buckets, iv.res < W) ∧ DJ stI.nextBin stI.intervals

theorem step_inv {C w n off W : Nat} {stI : ISState} {stP : PSState} (hw : 1 ≤ w) (hW : w < W)
    (hinv : Inv W stI stP) :
    (psRunStep C w n off stP).1 = (isRunStep C w n off stI).1 ∧
    (psRunStep C w n off stP).2.1 = (isRunStep C w n off stI).2.1 ∧
    Inv w (isRunStep C w n off stI).2.2 (psRunStep C w n off stP).2.2 := by
  obtain ⟨hnb, hperm, hsort, hstk, hbk, hdj⟩ := hinv
  obtain ⟨nbI, I⟩ := stI
  obtain ⟨nbP, stk, bk⟩ := stP
  simp only at hnb hperm hsort hstk hbk hdj
  subst hnb
  have hstk1 : stk.filter (fun x => decide (w ≤ x.res)) = stk :=
    List.filter_eq_self.2 (fun x hx => by have := hstk x hx; simp; omega)
  have hstk2 : stk.filter (fun x => !decide (w ≤ x.res)) = [] :=
    List.filter_eq_nil_iff.2 (fun x hx => by have := hstk x hx; simp; omega)
  have hSperm : (feasS w bk ++ stk).Perm (feasS w I) := by
    have h2 : (feasS w bk ++ stk).Perm (stk ++ bk.filter (fun x => decide (w ≤ x.res))) :=
      ((feasS_perm w bk).append_right stk).trans List.perm_append_comm
    have h5 : stk ++ bk.filter (fun x => decide (w ≤ x.res)) =
        (stk ++ bk).filter (fun x => decide (w ≤ x.res)) := by rw [List.filter_append, hstk1]
    rw [h5] at h2
    exact (h2.trans (hperm.filter _)).trans (feasS_perm w I).symm
  have hSI : ∀ x ∈ feasS w I, x ∈ I ∧ w ≤ x.res := by
    intro x hx
    have := (feasS_perm w I).mem_iff.1 hx
    rw [List.mem_filter] at this
    exact ⟨this.1, by simpa using this.2⟩
  have hSeq : feasS w bk ++ stk = feasS w I := by
    refine List.Perm.eq_of_pairwise (le := fun a b => a.lexLe b = true) ?_ ?_
      (feasS_sorted w I) hSperm
    · intro a b ha hb hab hba
      have ha' := (hSI a (hSperm.mem_iff.1 ha)).1
      have hb' := (hSI b hb).1
      by_contra hne
      have h1 := hdj.2.forall ha' hb' hne
      have h2 := (hdj.1 a ha').1
      have h3 := (hdj.1 b hb').1
      rw [lexLe_iff] at hab hba
      unfold Dj at h1
      omega
    · refine List.pairwise_append.2 ⟨feasS_sorted w bk, hsort, ?_⟩
      intro a ha b hb
      have h1 := (feasS_perm w bk).mem_iff.1 ha
      rw [List.mem_filter] at h1
      have h2 := hbk a h1.1
      have h3 := hstk b hb
      rw [lexLe_iff]
      omega
  have hstay : (infeasL w bk).Perm (infeasL w I) := by
    have h1 := hperm.filter (fun x => !decide (w ≤ x.res))
    rw [List.filter_append, hstk2, List.nil_append] at h1
    exact h1
  have hSmem : ∀ iv ∈ feasS w I, iv.lo < iv.hi ∧ w ≤ iv.res := fun x hx =>
    ⟨(hdj.1 x (hSI x hx).1).1, (hSI x hx).2⟩
  have hdj1 : DJ nbP (feasS w I ++ infeasL w I) := DJ_perm (feas_infeas_perm w I).symm hdj
  have hA := PF_sorted hw (feasS w I) off n hSmem (feasS_sorted w I)
    (List.pairwise_append.1 hdj1.2).1
  have hB := PF_DJ (w := w) (feasS w I) off n (infeasL w I) hdj1
  have hC := PF_rem hw (feasS w I) off n hSmem
  rw [psRunStep_eq, isRunStep_eq]
  simp only
  rw [hSeq, psDrain_eq hw _ _ _ _ hSmem]
  simp only
  generalize isProcessFeasible w off n (feasS w I) = pf at *
  obtain ⟨recs, out, off', rem⟩ := pf
  simp only at hA hB hC ⊢
  have hD := DJ_new (C := C) (w := w) (off := off') (n := rem) hB
  have hE := (ON_bounds C w off' rem nbP).2.2.2.2
  have hF := ON_filter_pairwise (fun a b => a.lexLe b = true) (C := C) off' rem nbP hw
  generalize isOpenNew C w off' rem nbP = on at *
  obtain ⟨recs2, new, off2, nb2⟩ := on
  simp only at hD hE hF ⊢
  refine ⟨trivial, trivial, rfl, ?_, ?_, ?_, ?_, ?_⟩ <;> dsimp only
  · rw [List.perm_iff_count]
    intro a
    have h1 := (List.filter_append_perm (fun x => decide (w ≤ x.res)) new).count_eq a
    have h2 := (List.filter_append_perm (fun x => decide (w ≤ x.res)) out).count_eq a
    have h3 := hstay.count_eq a
    simp only [List.count_append, List.count_reverse] at h1 h2 h3 ⊢
    omega
  · rcases Nat.eq_zero_or_pos rem with h | h
    · rw [(hE h).2]
      simpa using hA
    · have h1 : out.filter (fun x => decide (w ≤ x.res)) = [] :=
        List.filter_eq_nil_iff.2 (fun x hx => by have := hC h x hx; simp; omega)
      rw [h1, List.append_nil]
      exact hF
  · intro iv hiv
    rcases List.mem_append.1 hiv with h | h
    · simpa using (List.mem_filter.1 h).2
    · simpa using (List.mem_filter.1 h).2
  · intro iv hiv
    simp only [List.mem_append, List.mem_reverse] at hiv
    rcases hiv with h | h | h
    · simpa using (List.mem_filter.1 h).2
    · simpa using (List.mem_filter.1 h).2
    · simpa using (List.mem_filter.1 h).2
  · refine DJ_perm ?_ hD
    rw [List.perm_iff_count]
    intro a
    simp only [List.count_append]
    omega

theorem PS_eq_IS (C : Nat) : ∀ (runs : List (Nat × Nat)) (off W : Nat) (stI : ISState)
    (stP : PSState), Inv W stI stP → (∀ p ∈ runs, 1 ≤ p.1 ∧ p.1 < W) →
    (runs.map Prod.fst).Pairwise (· > ·) →
    (psRunAll C runs off stP).1 = (isRunAll C runs off stI).1 := by
  intro runs
  induction runs with
  | nil => intro off W stI stP _ _ _; rfl
  | cons p runs ih =>
    intro off W stI stP hinv hr hp
    obtain ⟨w, n⟩ := p
    have he : isRunAll C ((w, n) :: runs) off stI =
      ((isRunStep C w n off stI).1 ++
        (isRunAll C runs (isRunStep C w n off stI).2.1 (isRunStep C w n off stI).2.2).1,
        (isRunAll C runs (isRunStep C w n off stI).2.1 (isRunStep C w n off stI).2.2).2) := rfl
    have he' : psRunAll C ((w, n) :: runs) off stP =
      ((psRunStep C w n off stP).1 ++
        (psRunAll C runs (psRunStep C w n off stP).2.1 (psRunStep C w n off stP).2.2).1,
        (psRunAll C runs (psRunStep C w n off stP).2.1 (psRunStep C w n off stP).2.2).2) := rfl
    have hw := hr (w, n) (by simp)
    obtain ⟨s1, s2, s3⟩ := step_inv (C := C) (n := n) (off := off) hw.1 hw.2 hinv
    simp only [List.map_cons, List.pairwise_cons] at hp
    have hr' : ∀ p ∈ runs, 1 ≤ p.1 ∧ p.1 < w := fun p hp' =>
      ⟨(hr p (by simp [hp'])).1, hp.1 p.1 (List.mem_map_of_mem hp')⟩
    rw [he, he']
    simp only
    rw [s1, s2, ih _ w _ _ s3 hr' hp.2]

theorem P1_PhaseSplitEquiv : P1_PhaseSplitEquiv_Spec := by
  intro C runs _ hv
  refine PS_eq_IS C runs 0 (C + 1) ⟨0, []⟩ ⟨0, [], []⟩ ?_ ?_ hv.2
  · exact ⟨rfl, by simp, by simp, by simp, by simp, by simp [DJ]⟩
  · intro p hp
    have := hv.1 p hp
    omega

end HaloUnified.Wave2.Proofs.P1
