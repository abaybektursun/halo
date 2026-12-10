import Mathlib.Tactic
import HaloUnified.Wave2.Statements.P3_TruncatingAccum

namespace HaloUnified.Wave2.Proofs.P3

open HaloUnified.Wave2.Statements.P3

theorem P3_ProfileConstants : P3_ProfileConstants_Spec := by
  unfold P3_ProfileConstants_Spec deltaConst u32
  refine ⟨?_, ?_, ?_⟩ <;> norm_num

theorem pow_lin (Δ : ℚ) (hΔ : 0 ≤ Δ) (n : ℕ) : (1 + Δ) ^ n * (1 - n * Δ) ≤ 1 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hp : 0 ≤ (1 + Δ) ^ n := by positivity
    have : (1 + Δ) ^ (n + 1) * (1 - ((n + 1 : ℕ) : ℚ) * Δ)
        = (1 + Δ) ^ n * (1 - n * Δ) - (1 + Δ) ^ n * ((n + 1) * Δ ^ 2) := by
      push_cast; ring
    rw [this]
    have : 0 ≤ (1 + Δ) ^ n * ((n + 1) * Δ ^ 2) := by positivity
    linarith

theorem pow_lin2 (Δ u : ℚ) (hΔ : 0 ≤ Δ) (hu : 0 ≤ u) (b a : ℕ) :
    (1 + Δ) ^ a * (1 + u) ^ b * (1 - (a * Δ + b * u)) ≤ 1 := by
  induction a with
  | zero => simpa using pow_lin u hu b
  | succ n ih =>
    have hp : 0 ≤ (1 + Δ) ^ n * (1 + u) ^ b := by positivity
    have : (1 + Δ) ^ (n + 1) * (1 + u) ^ b * (1 - (((n + 1 : ℕ) : ℚ) * Δ + b * u))
        = (1 + Δ) ^ n * (1 + u) ^ b * (1 - (n * Δ + b * u))
          - (1 + Δ) ^ n * (1 + u) ^ b * (Δ * ((n + 1) * Δ + b * u)) := by
      push_cast; ring
    rw [this]
    have : 0 ≤ (1 + Δ) ^ n * (1 + u) ^ b * (Δ * ((n + 1) * Δ + b * u)) := by positivity
    linarith


theorem truncStep_mul (q : ℚ) (hq : 0 < q) (k : ℤ) : truncStep q (k * q) = k * q := by
  unfold truncStep
  have hq' : q ≠ 0 := hq.ne'
  split_ifs with h
  · rw [mul_div_assoc, div_self hq', mul_one, Int.floor_intCast]; ring
  · rw [show -((k : ℚ) * q) / q = ((-k : ℤ) : ℚ) by push_cast; field_simp, Int.floor_intCast]
    push_cast; ring

theorem floor_facts (q : ℚ) (hq : 0 < q) (x : ℚ) (hx : 0 ≤ x) :
    0 ≤ q * (Int.floor (x / q) : ℚ) ∧ q * (Int.floor (x / q) : ℚ) ≤ x ∧
      x < q * (Int.floor (x / q) : ℚ) + q := by
  have h1 : (Int.floor (x / q) : ℚ) ≤ x / q := Int.floor_le _
  have h2 : x / q < (Int.floor (x / q) : ℚ) + 1 := Int.lt_floor_add_one _
  have h0 : (0 : ℚ) ≤ (Int.floor (x / q) : ℚ) := by
    exact_mod_cast Int.floor_nonneg.2 (div_nonneg hx hq.le)
  rw [le_div_iff₀ hq] at h1
  rw [div_lt_iff₀ hq] at h2
  refine ⟨by positivity, by linarith, by linarith⟩

theorem truncStep_spec (q : ℚ) (hq : 0 < q) (x : ℚ) :
    (∃ k : ℤ, truncStep q x = k * q) ∧ |x - truncStep q x| < q ∧ |truncStep q x| ≤ |x| ∧
      (0 ≤ x → 0 ≤ truncStep q x ∧ truncStep q x ≤ x) := by
  unfold truncStep
  split_ifs with h
  · obtain ⟨a, b, c⟩ := floor_facts q hq x h
    refine ⟨⟨_, mul_comm _ _⟩, ?_, ?_, fun _ => ⟨a, b⟩⟩
    · rw [abs_lt]; constructor <;> linarith
    · rw [abs_of_nonneg a, abs_of_nonneg h]; exact b
  · have h' : 0 ≤ -x := by linarith
    obtain ⟨a, b, c⟩ := floor_facts q hq (-x) h'
    refine ⟨⟨-Int.floor (-x / q), by push_cast; ring⟩, ?_, ?_, fun h0 => absurd h0 h⟩
    · rw [abs_lt]; constructor <;> linarith
    · rw [abs_neg, abs_of_nonneg a, abs_of_neg (by linarith)]; exact b

theorem sum_mult (q : ℚ) (f : ℚ → ℚ) (l : List ℚ) (h : ∀ x ∈ l, ∃ k : ℤ, f x = k * q) :
    ∃ k : ℤ, (l.map f).sum = k * q := by
  induction l with
  | nil => exact ⟨0, by simp⟩
  | cons a t ih =>
    obtain ⟨k1, h1⟩ := h a (by simp)
    obtain ⟨k2, h2⟩ := ih (fun x hx => h x (by simp [hx]))
    exact ⟨k1 + k2, by simp [h1, h2]; ring⟩

theorem sum_abs_le (f : ℚ → ℚ) (l : List ℚ) (h : ∀ x ∈ l, |f x| ≤ |x|) :
    |(l.map f).sum| ≤ (l.map (fun x => |x|)).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    simp only [List.map_cons, List.sum_cons]
    exact (abs_add_le _ _).trans (add_le_add h1 h2)

theorem sum_abs_nonneg (l : List ℚ) : 0 ≤ (l.map (fun x => |x|)).sum := by
  induction l with
  | nil => simp
  | cons a t ih => simp only [List.map_cons, List.sum_cons]; positivity

theorem mem_le_sum_abs (l : List ℚ) (x : ℚ) (hx : x ∈ l) : |x| ≤ (l.map (fun x => |x|)).sum := by
  induction l with
  | nil => simp at hx
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.1 hx with rfl | h
    · have := sum_abs_nonneg t; linarith
    · have := ih h; have := abs_nonneg a; linarith

theorem sum_diff_le_all (q : ℚ) (f : ℚ → ℚ) (l : List ℚ) (h : ∀ x ∈ l, |x - f x| ≤ q) :
    |l.sum - (l.map f).sum| ≤ l.length * q := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    rw [show a + t.sum - (f a + (t.map f).sum) = (a - f a) + (t.sum - (t.map f).sum) by ring]
    push_cast
    have := abs_add_le (a - f a) (t.sum - (t.map f).sum)
    linarith

theorem sum_diff_le (q : ℚ) (f : ℚ → ℚ) (l : List ℚ) (h : ∀ x ∈ l, |x - f x| ≤ q)
    (hex : ∃ x ∈ l, f x = x) :
    |l.sum - (l.map f).sum| + q ≤ l.length * q := by
  induction l with
  | nil => obtain ⟨x, hx, _⟩ := hex; simp at hx
  | cons a t ih =>
    have h1 := h a (by simp)
    have ht : ∀ x ∈ t, |x - f x| ≤ q := fun x hx => h x (by simp [hx])
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    rw [show a + t.sum - (f a + (t.map f).sum) = (a - f a) + (t.sum - (t.map f).sum) by ring]
    push_cast
    have h3 := abs_add_le (a - f a) (t.sum - (t.map f).sum)
    obtain ⟨x, hx, hfx⟩ := hex
    rcases List.mem_cons.1 hx with rfl | hxt
    · have h2 := sum_diff_le_all q f t ht
      rw [hfx, sub_self, abs_zero] at h3
      rw [hfx, sub_self]
      linarith
    · have h2 := ih ht ⟨x, hxt, hfx⟩
      linarith

theorem sum_le_of_nonneg (f : ℚ → ℚ) (l : List ℚ) (h : ∀ x ∈ l, 0 ≤ f x ∧ f x ≤ x) :
    0 ≤ (l.map f).sum ∧ (l.map f).sum ≤ l.sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    simp only [List.map_cons, List.sum_cons]
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

theorem sum_abs_eq (l : List ℚ) (h : ∀ x ∈ l, 0 ≤ x) : (l.map (fun x => |x|)).sum = l.sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih (fun x hx => h x (by simp [hx])), abs_of_nonneg (h a (by simp))]

theorem two_zpow_split (a b : ℤ) (hba : b ≤ a) :
    ∃ j : ℕ, (2 : ℚ) ^ a = ((2 ^ j : ℤ) : ℚ) * (2 : ℚ) ^ b := by
  obtain ⟨j, hj⟩ := Int.eq_ofNat_of_zero_le (sub_nonneg.2 hba)
  refine ⟨j, ?_⟩
  have : a = (j : ℤ) + b := by omega
  rw [this, zpow_add₀ (by norm_num), zpow_natCast]; push_cast; ring

theorem trunc_exact (a b : ℤ) (hba : b ≤ a) (k : ℤ) :
    truncStep ((2 : ℚ) ^ b) (k * (2 : ℚ) ^ a) = k * (2 : ℚ) ^ a := by
  obtain ⟨j, hj⟩ := two_zpow_split a b hba
  have := truncStep_mul ((2 : ℚ) ^ b) (by positivity) (k * 2 ^ j)
  rw [hj]
  push_cast at this ⊢
  rw [← mul_assoc]; exact this

theorem trunc_loss (a b : ℤ) (hab : a ≤ b) (k : ℤ) :
    |k * (2 : ℚ) ^ a - truncStep ((2 : ℚ) ^ b) (k * (2 : ℚ) ^ a)| ≤ (2 : ℚ) ^ b - (2 : ℚ) ^ a := by
  obtain ⟨j, hj⟩ := two_zpow_split b a hab
  have hq : (0 : ℚ) < (2 : ℚ) ^ a := by positivity
  obtain ⟨⟨k', hk'⟩, hlt, -, -⟩ := truncStep_spec ((2 : ℚ) ^ b) (by positivity) (k * (2 : ℚ) ^ a)
  rw [hk'] at hlt ⊢
  rw [hj] at hlt ⊢
  have e : (k : ℚ) * 2 ^ a - k' * (((2 ^ j : ℤ) : ℚ) * 2 ^ a)
      = ((k - k' * 2 ^ j : ℤ) : ℚ) * 2 ^ a := by push_cast; ring
  rw [e, abs_mul, abs_of_pos hq] at hlt ⊢
  have h1 : |((k - k' * 2 ^ j : ℤ) : ℚ)| < ((2 ^ j : ℤ) : ℚ) := lt_of_mul_lt_mul_right hlt hq.le
  rw [← Int.cast_abs, Int.cast_lt] at h1
  have h2 : |k - k' * 2 ^ j| ≤ 2 ^ j - 1 := by omega
  have h3 : ((|k - k' * 2 ^ j| : ℤ) : ℚ) ≤ ((2 ^ j - 1 : ℤ) : ℚ) := Int.cast_le.2 h2
  rw [← Int.cast_abs]
  push_cast at h3 ⊢
  nlinarith

theorem binExp_bounds (s : ℚ) (hs : s ≠ 0) : (2 : ℚ) ^ binExp s ≤ |s| := by
  unfold binExp
  split_ifs with h
  · exact absurd h hs
  have := Int.zpow_log_le_self (b := 2) (by norm_num) (abs_pos.2 hs)
  exact_mod_cast this

theorem P3_Lemma1_OneBlock : P3_Lemma1_OneBlock_Spec := by
  intro N neab E addends hN hvalid
  obtain ⟨hlen, ⟨xs, hxs, hxs0, hxsE⟩, -, hmul⟩ := hvalid
  intro X A d Δ
  have hq : (0 : ℚ) < (2 : ℚ) ^ (E - (23 + (neab : ℤ))) := by positivity
  generalize hqdef : (2 : ℚ) ^ (E - (23 + (neab : ℤ))) = q at hq
  have hd : d = rz24 ((addends.map (truncStep q)).sum) := by
    rw [← hqdef]; rfl
  generalize hsdef : (addends.map (truncStep q)).sum = s at hd
  have hNq : (1 : ℚ) ≤ N := by exact_mod_cast hN
  have hpn : (1 : ℚ) ≤ (2 : ℚ) ^ neab := one_le_pow₀ (by norm_num)
  -- power identities
  have e23 : (2 : ℚ) ^ (E - 23) = (2 : ℚ) ^ neab * q := by
    rw [← hqdef, ← zpow_natCast, ← zpow_add₀ (by norm_num)]; congr 1; ring
  have eE : q = (2 : ℚ) ^ (-(23 + (neab : ℤ))) * (2 : ℚ) ^ E := by
    rw [← hqdef, ← zpow_add₀ (by norm_num)]; congr 1; ring
  have eE1 : q = (2 : ℚ) ^ (-(23 + (neab : ℤ) + 1)) * (2 : ℚ) ^ (E + 1) := by
    rw [← hqdef, ← zpow_add₀ (by norm_num)]; congr 1; ring
  -- the top addend is exact
  have hxs_exact : truncStep q xs = xs := by
    obtain ⟨m, hm⟩ := hmul xs hxs hxs0
    rw [hxsE, e23] at hm
    have := truncStep_mul q hq (m * 2 ^ neab)
    push_cast at this
    rw [hm, ← mul_assoc]; exact this
  have h1 : |X - s| + q ≤ N * q + q := by
    have := sum_diff_le q (truncStep q) addends
      (fun x _ => (truncStep_spec q hq x).2.1.le) ⟨xs, hxs, hxs_exact⟩
    rw [hsdef] at this
    have hl : (addends.length : ℚ) ≤ N + 1 := by exact_mod_cast hlen
    nlinarith
  have h2 : |s| ≤ A := by
    rw [← hsdef]; exact sum_abs_le _ _ (fun x _ => (truncStep_spec q hq x).2.2.1)
  obtain ⟨k, hk⟩ : ∃ k : ℤ, s = k * q := by
    rw [← hsdef]; exact sum_mult q _ _ (fun x _ => (truncStep_spec q hq x).1)
  have h4 : (2 : ℚ) ^ E ≤ A := by
    have := binExp_bounds xs hxs0
    rw [hxsE] at this
    exact this.trans (mem_le_sum_abs _ _ hxs)
  have hA0 : 0 ≤ A := sum_abs_nonneg _
  have hΔ1 : ((N : ℚ) + (2 : ℚ) ^ neab - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ))) ≤ Δ :=
    le_max_left _ _
  have hΔ2 : ((N : ℚ) - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ) + 1)) + (2 : ℚ) ^ (-23 : ℤ) ≤ Δ :=
    le_max_right _ _
  have hz1 : (0 : ℚ) < (2 : ℚ) ^ (-(23 + (neab : ℤ))) := by positivity
  have hz2 : (0 : ℚ) < (2 : ℚ) ^ (-(23 + (neab : ℤ) + 1)) := by positivity
  have hz3 : (0 : ℚ) < (2 : ℚ) ^ (-23 : ℤ) := by positivity
  have hΔ0 : 0 ≤ Δ := by
    refine le_trans ?_ hΔ1
    have : (0 : ℚ) ≤ (N : ℚ) + (2 : ℚ) ^ neab - 1 := by linarith
    positivity
  have main : |X - d| ≤ Δ * A := by
    have htri : |X - d| ≤ |X - s| + |s - d| := by
      have := abs_add_le (X - s) (s - d); rwa [sub_add_sub_cancel] at this
    by_cases hs : s = 0
    · have hd0 : d = s := by rw [hd, hs]; simp [rz24]
      rw [hd0]
      calc |X - s| ≤ N * q := by linarith
        _ ≤ ((N : ℚ) + (2 : ℚ) ^ neab - 1) * q := by nlinarith
        _ = ((N : ℚ) + (2 : ℚ) ^ neab - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ))) * (2 : ℚ) ^ E := by
            rw [eE]; ring
        _ ≤ ((N : ℚ) + (2 : ℚ) ^ neab - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ))) * A := by
            apply mul_le_mul_of_nonneg_left h4
            have : (0 : ℚ) ≤ (N : ℚ) + (2 : ℚ) ^ neab - 1 := by linarith
            positivity
        _ ≤ Δ * A := mul_le_mul_of_nonneg_right hΔ1 hA0
    · have hd' : d = truncStep ((2 : ℚ) ^ (binExp s - 23)) s := by
        rw [hd]; simp [rz24, hs]
      have hbs := binExp_bounds s hs
      rcases le_or_gt (binExp s - 23) (E - (23 + (neab : ℤ))) with hc | hc
      · -- rounding is exact
        have hd0 : d = s := by
          have := trunc_exact _ (binExp s - 23) hc k
          rw [hqdef, ← hk] at this
          rw [hd']; exact this
        rw [hd0]
        calc |X - s| ≤ N * q := by linarith
          _ ≤ ((N : ℚ) + (2 : ℚ) ^ neab - 1) * q := by nlinarith
          _ = ((N : ℚ) + (2 : ℚ) ^ neab - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ))) * (2 : ℚ) ^ E := by
              rw [eE]; ring
          _ ≤ ((N : ℚ) + (2 : ℚ) ^ neab - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ))) * A := by
              apply mul_le_mul_of_nonneg_left h4
              have : (0 : ℚ) ≤ (N : ℚ) + (2 : ℚ) ^ neab - 1 := by linarith
              positivity
          _ ≤ Δ * A := mul_le_mul_of_nonneg_right hΔ1 hA0
      · have hloss : |s - d| ≤ (2 : ℚ) ^ (binExp s - 23) - q := by
          have := trunc_loss _ (binExp s - 23) hc.le k
          rw [hqdef, ← hk] at this
          rw [hd']; exact this
        rcases le_or_gt (binExp s) E with hE | hE
        · have hmono : (2 : ℚ) ^ (binExp s - 23) ≤ (2 : ℚ) ^ (E - 23) :=
            zpow_le_zpow_right₀ (by norm_num) (by omega)
          calc |X - d| ≤ ((N : ℚ) + (2 : ℚ) ^ neab - 1) * q := by rw [e23] at hmono; linarith
            _ = ((N : ℚ) + (2 : ℚ) ^ neab - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ))) * (2 : ℚ) ^ E := by
                rw [eE]; ring
            _ ≤ ((N : ℚ) + (2 : ℚ) ^ neab - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ))) * A := by
                apply mul_le_mul_of_nonneg_left h4
                have : (0 : ℚ) ≤ (N : ℚ) + (2 : ℚ) ^ neab - 1 := by linarith
                positivity
            _ ≤ Δ * A := mul_le_mul_of_nonneg_right hΔ1 hA0
        · have hmono : (2 : ℚ) ^ (E + 1) ≤ (2 : ℚ) ^ (binExp s) :=
            zpow_le_zpow_right₀ (by norm_num) (by omega)
          have hsA : (2 : ℚ) ^ (binExp s) ≤ A := hbs.trans h2
          have e3 : (2 : ℚ) ^ (binExp s - 23) = (2 : ℚ) ^ (-23 : ℤ) * (2 : ℚ) ^ (binExp s) := by
            rw [← zpow_add₀ (by norm_num)]; congr 1; ring
          calc |X - d| ≤ ((N : ℚ) - 1) * q + (2 : ℚ) ^ (binExp s - 23) := by linarith
            _ = ((N : ℚ) - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ) + 1)) * (2 : ℚ) ^ (E + 1)
                  + (2 : ℚ) ^ (-23 : ℤ) * (2 : ℚ) ^ (binExp s) := by
                rw [e3, eE1]; ring
            _ ≤ ((N : ℚ) - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ) + 1)) * A
                  + (2 : ℚ) ^ (-23 : ℤ) * A := by
                have hc1 : (0 : ℚ) ≤ ((N : ℚ) - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ) + 1)) :=
                  mul_nonneg (by linarith) hz2.le
                have := mul_le_mul_of_nonneg_left (hmono.trans hsA) hc1
                have := mul_le_mul_of_nonneg_left hsA hz3.le
                linarith
            _ = (((N : ℚ) - 1) * (2 : ℚ) ^ (-(23 + (neab : ℤ) + 1)) + (2 : ℚ) ^ (-23 : ℤ)) * A := by
                ring
            _ ≤ Δ * A := mul_le_mul_of_nonneg_right hΔ2 hA0
  refine ⟨main, fun hnn => ?_⟩
  have hAX : A = X := sum_abs_eq _ hnn
  obtain ⟨hs0, hsX⟩ := sum_le_of_nonneg (truncStep q) addends
    (fun x hx => (truncStep_spec q hq x).2.2.2 (hnn x hx))
  rw [hsdef] at hs0 hsX
  have hds : 0 ≤ d ∧ d ≤ s := by
    by_cases hs : s = 0
    · have hd0 : d = s := by rw [hd, hs]; simp [rz24]
      rw [hd0]; exact ⟨hs0, le_refl _⟩
    · have hd' : d = truncStep ((2 : ℚ) ^ (binExp s - 23)) s := by
        rw [hd]; simp [rz24, hs]
      rw [hd']
      exact (truncStep_spec _ (by positivity) s).2.2.2 hs0
  have hdX : d ≤ X := hds.2.trans hsX
  refine ⟨?_, hdX⟩
  rw [hAX, abs_of_nonneg (by linarith)] at main
  linarith

theorem chain_i (B : ℕ) (Δ : ℚ) (P R cHat : ℕ → ℚ) (hΔ : 0 ≤ Δ) (h0 : cHat 0 = 0)
    (hPR : ∀ b < B, |P b| ≤ R b)
    (hstep : ∀ b < B, |cHat (b + 1) - (cHat b + P b)| ≤ Δ * (|cHat b| + R b)) :
    |cHat B - ∑ b ∈ Finset.range B, P b| ≤
      ((1 + Δ) ^ B - 1) * (∑ b ∈ Finset.range B, R b) := by
  have key : ∀ n ≤ B, |cHat n - ∑ b ∈ Finset.range n, P b| ≤
      ((1 + Δ) ^ n - 1) * (∑ b ∈ Finset.range n, R b) ∧
      |∑ b ∈ Finset.range n, P b| ≤ ∑ b ∈ Finset.range n, R b ∧
      0 ≤ ∑ b ∈ Finset.range n, R b := by
    intro n
    induction n with
    | zero => intro _; simp [h0]
    | succ n ih =>
      intro hn
      obtain ⟨ih1, ih2, ih3⟩ := ih (by omega)
      have hpr := hPR n (by omega)
      have hst := hstep n (by omega)
      have hR : 0 ≤ R n := (abs_nonneg _).trans hpr
      rw [Finset.sum_range_succ, Finset.sum_range_succ]
      set S := ∑ b ∈ Finset.range n, P b
      set T := ∑ b ∈ Finset.range n, R b
      have hpow : 1 ≤ (1 + Δ) ^ n := one_le_pow₀ (by linarith)
      refine ⟨?_, (abs_add_le _ _).trans (by linarith), by linarith⟩
      have t1 : |cHat (n + 1) - (S + P n)| ≤
          |cHat (n + 1) - (cHat n + P n)| + |cHat n - S| := by
        have := abs_add_le (cHat (n + 1) - (cHat n + P n)) (cHat n - S)
        rwa [show cHat (n + 1) - (cHat n + P n) + (cHat n - S) = cHat (n + 1) - (S + P n) by
          ring] at this
      have t2 : |cHat n| ≤ T + ((1 + Δ) ^ n - 1) * T := by
        have := abs_add_le (cHat n - S) S
        rw [sub_add_cancel] at this
        linarith
      have t3 : Δ * (|cHat n| + R n) ≤ Δ * (T + ((1 + Δ) ^ n - 1) * T + R n) :=
        mul_le_mul_of_nonneg_left (by linarith) hΔ
      have t4 : 0 ≤ ((1 + Δ) ^ (n + 1) - 1 - Δ) * R n := by
        apply mul_nonneg _ hR
        rw [pow_succ]; nlinarith
      rw [pow_succ] at t4 ⊢
      nlinarith
  exact (key B le_rfl).1

theorem chain_iii (B : ℕ) (Δ : ℚ) (P cHat : ℕ → ℚ) (hΔ : 0 ≤ Δ) (hΔ1 : Δ ≤ 1) (h0 : cHat 0 = 0)
    (hP : ∀ b < B, 0 ≤ P b)
    (hstep : ∀ b < B, (1 - Δ) * (cHat b + P b) ≤ cHat (b + 1) ∧ cHat (b + 1) ≤ cHat b + P b) :
    (1 - Δ) ^ B * (∑ b ∈ Finset.range B, P b) ≤ cHat B ∧
      cHat B ≤ ∑ b ∈ Finset.range B, P b := by
  have key : ∀ n ≤ B, (1 - Δ) ^ n * (∑ b ∈ Finset.range n, P b) ≤ cHat n ∧
      cHat n ≤ ∑ b ∈ Finset.range n, P b := by
    intro n
    induction n with
    | zero => intro _; simp [h0]
    | succ n ih =>
      intro hn
      obtain ⟨ih1, ih2⟩ := ih (by omega)
      obtain ⟨s1, s2⟩ := hstep n (by omega)
      have hp := hP n (by omega)
      rw [Finset.sum_range_succ]
      set S := ∑ b ∈ Finset.range n, P b
      refine ⟨?_, by linarith⟩
      have hd : 0 ≤ 1 - Δ := by linarith
      have hpow0 : 0 ≤ (1 - Δ) ^ n := pow_nonneg hd n
      have hpow1 : (1 - Δ) ^ n ≤ 1 := pow_le_one₀ hd (by linarith)
      have a1 : (1 - Δ) ^ n * P n ≤ P n := by nlinarith
      have a2 : (1 - Δ) * ((1 - Δ) ^ n * S + (1 - Δ) ^ n * P n) ≤ (1 - Δ) * (cHat n + P n) :=
        mul_le_mul_of_nonneg_left (by linarith) hd
      rw [pow_succ]
      linarith [show (1 - Δ) ^ n * (1 - Δ) * (S + P n)
        = (1 - Δ) * ((1 - Δ) ^ n * S + (1 - Δ) ^ n * P n) by ring]
  exact key B le_rfl

/-- Clause (ii) of P3.3 (Higham inequality), which holds as stated. -/
theorem chain_ii (B : ℕ) (Δ : ℚ) (hΔ : 0 ≤ Δ) (hB : (B : ℚ) * Δ < 1) :
    (1 + Δ) ^ B - 1 ≤ ((B : ℚ) * Δ) / (1 - (B : ℚ) * Δ) := by
  have h := pow_lin Δ hΔ B
  have h1 : 0 < 1 - (B : ℚ) * Δ := by linarith
  rw [le_div_iff₀ h1]
  linarith

theorem P3_Thm2_ChainBound : P3_Thm2_ChainBound_Spec := by
  intro B Δ P R cHat hΔ hΔ1 h0 hPR hstep
  refine ⟨chain_i B Δ P R cHat hΔ h0 hPR hstep,
          fun hB => chain_ii B Δ hΔ hB,
          fun ⟨hP, hmono⟩ => chain_iii B Δ P cHat hΔ (le_of_lt hΔ1) h0 hP hmono⟩

theorem P3_LemmaT_PromotedIndex : P3_LemmaT_PromotedIndex_Spec := by
  intro Bt T Δ u hΔ hu _ θ hθ
  have h := pow_lin2 Δ u hΔ hu (T - 1) Bt
  have h1 : 0 < 1 - θ := by linarith
  rw [le_div_iff₀ h1]
  have : (1 + Δ) ^ Bt * (1 + u) ^ (T - 1) * (1 - θ) ≤ 1 := h
  linarith


end HaloUnified.Wave2.Proofs.P3
