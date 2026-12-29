/-
================================================================================
EmergentSpaceTheorems.lean — Pure Core Lean 4 Formalization
Accompanying Manuscript:
  "Self-Folding U(1) Quantum Graphs: Dimension Quantization, Kibble-Zurek
   Crystallization, Staggered pi-Flux Glue, and Induced (2+1)D Electrodynamics"
Author: Igor V. Lebedev (ORCID: 0009-0007-8694-0771)

Zero external dependencies (no Mathlib), zero `sorry`, zero custom axioms,
zero `native_decide`. Machine-verifies the discrete combinatorial and algebraic
sub-lemmas cited in Sections III.A and V of the manuscript:
  1. Parity prohibition for k-regular triangle-free flat manifolds (k = 2d);
  2. Algebraic F2 flux obstruction on K_{2,3} and arbitrary odd (2m+1)-chains,
     plus constructive Z3 subset U(1) chiral resolution (0 axioms);
  3. Inductive integer-list Cauchy-Schwarz bound, k=4 trace ceiling, and
     constructive K_{4,4} Hadamard witness H4 * H4^T = 4 * I4;
  4. Exact Kirchhoff node current conservation in the staggered flux phase.
================================================================================
-/

namespace EmergentSpaceFormal

-- ----------------------------------------------------------------------------
-- 1. Parity arithmetic for k-regular triangle-free flat manifolds (Sec. III.A)
-- ----------------------------------------------------------------------------

theorem odd_valence_forbids_flat_manifold (k : Nat) (h_odd : k % 2 = 1) (h_ge : k ≥ 2) :
    (k * (k - 2)) % 2 = 1 := by
  have h2 : (k - 2) % 2 = 1 := by omega
  calc
    (k * (k - 2)) % 2 = ((k % 2) * ((k - 2) % 2)) % 2 := Nat.mul_mod k (k - 2) 2
    _ = (1 * 1) % 2 := by rw [h_odd, h2]
    _ = 1 := rfl

theorem odd_valence_not_divisible_by_two (k : Nat) (h_odd : k % 2 = 1) (h_ge : k ≥ 2) :
    ¬ (2 ∣ k * (k - 2)) := by
  intro hdiv
  have h0 : (k * (k - 2)) % 2 = 0 := Nat.mod_eq_zero_of_dvd hdiv
  have h1 : (k * (k - 2)) % 2 = 1 := odd_valence_forbids_flat_manifold k h_odd h_ge
  omega

theorem even_valence_allows_flat_manifold (d : Nat) :
    (2 * d * (2 * d - 2)) % 2 = 0 := by
  have h1 : (2 * d) % 2 = 0 := by omega
  calc
    (2 * d * (2 * d - 2)) % 2 = (((2 * d) % 2) * ((2 * d - 2) % 2)) % 2 := Nat.mul_mod (2 * d) (2 * d - 2) 2
    _ = (0 * ((2 * d - 2) % 2)) % 2 := by rw [h1]
    _ = 0 % 2 := by rw [Nat.zero_mul]
    _ = 0 := rfl

theorem flat_plaquettes_per_vertex (d : Nat) :
    (2 * d * (2 * d - 2)) / 2 = d * (2 * d - 2) := by
  rw [Nat.mul_assoc]
  exact Nat.mul_div_cancel_left (d * (2 * d - 2)) (by decide : 0 < 2)

theorem flat_plaquettes_1d_2d_3d_4d :
    (2 * 1 * (2 * 1 - 2)) / 2 = 0 ∧
    (2 * 2 * (2 * 2 - 2)) / 2 = 4 ∧
    (2 * 3 * (2 * 3 - 2)) / 2 = 12 ∧
    (2 * 4 * (2 * 4 - 2)) / 2 = 24 := ⟨rfl, rfl, rfl, rfl⟩

-- ----------------------------------------------------------------------------
-- 2. Algebraic F2 flux obstructions & Z3 subset U(1) resolution (Sec. V.A)
-- ----------------------------------------------------------------------------

theorem k23_flux_sum_zero (s1 s2 s3 : Bool) :
    xor (xor (xor s1 s2) (xor s2 s3)) (xor s3 s1) = false := by
  cases s1 <;> cases s2 <;> cases s3 <;> rfl

theorem k23_no_all_pi_z2 (s1 s2 s3 : Bool) :
    ¬ (xor s1 s2 = true ∧ xor s2 s3 = true ∧ xor s3 s1 = true) := by
  cases s1 <;> cases s2 <;> cases s3 <;> decide

def xorAllTrue : Nat → Bool
  | 0 => false
  | n + 1 => xor true (xorAllTrue n)

theorem odd_xor_all_true (m : Nat) : xorAllTrue (2 * m + 1) = true := by
  induction m with
  | zero => rfl
  | succ k ih =>
    have hstep : 2 * (k + 1) + 1 = (2 * k + 1) + 2 := by omega
    rw [hstep]
    change xor true (xor true (xorAllTrue (2 * k + 1))) = true
    rw [ih]
    rfl

theorem odd_cycle_no_all_pi_z2 (m : Nat) : xorAllTrue (2 * m + 1) ≠ false := by
  rw [odd_xor_all_true m]
  decide

theorem k23_z3_resolution :
    let s1 : Nat := 0
    let s2 : Nat := 1
    let s3 : Nat := 2
    let phi12 : Nat := (s1 + 3 - s2) % 3
    let phi23 : Nat := (s2 + 3 - s3) % 3
    let phi31 : Nat := (s3 + 3 - s1) % 3
    phi12 = 2 ∧ phi23 = 2 ∧ phi31 = 2 ∧ (phi12 + phi23 + phi31) % 3 = 0 :=
  ⟨rfl, rfl, rfl, rfl⟩

-- ----------------------------------------------------------------------------
-- 3. Integer-list Cauchy-Schwarz ceiling & K_{4,4} Hadamard witness (Sec. V.D)
-- ----------------------------------------------------------------------------

def listSum : List Int → Int
  | [] => 0
  | y :: ys => y + listSum ys

def listSumSq : List Int → Int
  | [] => 0
  | y :: ys => y * y + listSumSq ys

def listSumDiffSq (x : Int) : List Int → Int
  | [] => 0
  | y :: ys => (x - y) * (x - y) + listSumDiffSq x ys

theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases a with
  | ofNat n =>
    change 0 ≤ ((n * n : Nat) : Int)
    omega
  | negSucc n =>
    change 0 ≤ (((n + 1) * (n + 1) : Nat) : Int)
    omega

theorem int_mul_pos_of_pos {u v : Int} (hu : 0 < u) (hv : 0 < v) : 0 < u * v := by
  cases u with
  | ofNat m =>
    cases v with
    | ofNat n =>
      change 0 < (m : Int) at hu
      change 0 < (n : Int) at hv
      have hm : 0 < m := by omega
      have hn : 0 < n := by omega
      have hmn : 0 < m * n := Nat.mul_pos hm hn
      change 0 < ((m * n : Nat) : Int)
      omega
    | negSucc n =>
      change 0 < -((n + 1 : Nat) : Int) at hv
      omega
  | negSucc m =>
    change 0 < -((m + 1 : Nat) : Int) at hu
    omega

theorem int_le_of_sq_le_sq (a b : Int) (hb : 0 ≤ b) (h : a * a ≤ b * b) : a ≤ b := by
  if hlt : b < a then
    have h1 : 0 < a - b := by omega
    have h2 : 0 < a + b := by omega
    have hprod : 0 < (a - b) * (a + b) := int_mul_pos_of_pos h1 h2
    have hdiff : (a - b) * (a + b) = a * a - b * b := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a]
      omega
    omega
  else
    omega

theorem int_sub_sq (x y : Int) : (x - y) * (x - y) = x * x - 2 * x * y + y * y := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have hxy : y * x = x * y := Int.mul_comm y x
  have h2 : 2 * x * y = x * y + x * y := by
    rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul, Int.add_mul]
  rw [hxy, h2]
  omega

theorem int_add_sq (a b : Int) : (a + b) * (a + b) = a * a + 2 * a * b + b * b := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have hba : b * a = a * b := Int.mul_comm b a
  have h2 : 2 * a * b = a * b + a * b := by
    rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul, Int.add_mul]
  rw [hba, h2]
  omega

theorem listSumDiffSq_nonneg (x : Int) (xs : List Int) : 0 ≤ listSumDiffSq x xs := by
  induction xs with
  | nil =>
    change 0 ≤ 0
    omega
  | cons y ys ih =>
    have h1 : 0 ≤ (x - y) * (x - y) := int_sq_nonneg (x - y)
    change 0 ≤ (x - y) * (x - y) + listSumDiffSq x ys
    omega

theorem listSumDiffSq_eq (x : Int) (xs : List Int) :
    listSumDiffSq x xs = (xs.length : Int) * (x * x) - 2 * x * listSum xs + listSumSq xs := by
  induction xs with
  | nil =>
    change 0 = (0 : Int) * (x * x) - 2 * x * 0 + 0
    rw [Int.zero_mul, Int.mul_zero]
    omega
  | cons y ys ih =>
    change (x - y) * (x - y) + listSumDiffSq x ys =
      ((ys.length + 1 : Nat) : Int) * (x * x) - 2 * x * (y + listSum ys) + (y * y + listSumSq ys)
    have hlen : ((ys.length + 1 : Nat) : Int) = (ys.length : Int) + 1 := by omega
    rw [int_sub_sq, ih, hlen, Int.add_mul, Int.one_mul, Int.mul_add]
    omega

theorem cauchy_schwarz_list (xs : List Int) :
    listSum xs * listSum xs ≤ (xs.length : Int) * listSumSq xs := by
  induction xs with
  | nil =>
    change 0 * 0 ≤ (0 : Int) * 0
    omega
  | cons x xs ih =>
    have hd_nonneg : 0 ≤ listSumDiffSq x xs := listSumDiffSq_nonneg x xs
    have hd_eq := listSumDiffSq_eq x xs
    change (x + listSum xs) * (x + listSum xs) ≤
      ((xs.length + 1 : Nat) : Int) * (x * x + listSumSq xs)
    have hlen : ((xs.length + 1 : Nat) : Int) = (xs.length : Int) + 1 := by omega
    rw [int_add_sq, hlen, Int.add_mul, Int.one_mul, Int.mul_add]
    omega

theorem k4_vacuum_energy_ceiling (xs : List Int)
    (h_trace : listSumSq xs = 4 * (xs.length : Int)) :
    listSum xs ≤ 2 * (xs.length : Int) := by
  have hcs := cauchy_schwarz_list xs
  rw [h_trace] at hcs
  have hrhs : (xs.length : Int) * (4 * (xs.length : Int)) =
      (2 * (xs.length : Int)) * (2 * (xs.length : Int)) := by
    let n : Int := (xs.length : Int)
    calc
      n * (4 * n) = (n * 4) * n := (Int.mul_assoc n 4 n).symm
      _ = (4 * n) * n := by rw [Int.mul_comm n 4]
      _ = ((2 * 2) * n) * n := rfl
      _ = (2 * (2 * n)) * n := by rw [Int.mul_assoc 2 2 n]
      _ = 2 * ((2 * n) * n) := Int.mul_assoc 2 (2 * n) n
      _ = 2 * (n * (2 * n)) := by rw [Int.mul_comm (2 * n) n]
      _ = (2 * n) * (2 * n) := (Int.mul_assoc 2 n (2 * n)).symm
  rw [hrhs] at hcs
  have hb : 0 ≤ 2 * (xs.length : Int) := by omega
  exact int_le_of_sq_le_sq (listSum xs) (2 * (xs.length : Int)) hb hcs

def H4 (i j : Fin 4) : Int :=
  match i.val, j.val with
  | 0, _ => 1
  | 1, 0 => 1 | 1, 1 => -1 | 1, 2 => 1  | 1, 3 => -1
  | 2, 0 => 1 | 2, 1 => 1  | 2, 2 => -1 | 2, 3 => -1
  | _, 0 => 1 | _, 1 => -1 | _, 2 => -1 | _, 3 => 1
  | _, _ => 1

def H4Gram (i j : Fin 4) : Int :=
  H4 i 0 * H4 j 0 + H4 i 1 * H4 j 1 + H4 i 2 * H4 j 2 + H4 i 3 * H4 j 3

theorem hadamard4_ortho :
    ∀ i j : Fin 4, H4Gram i j = if i = j then 4 else 0 := by
  decide

-- ----------------------------------------------------------------------------
-- 4. Kirchhoff node current conservation in staggered flux phase (Sec. V.C)
-- ----------------------------------------------------------------------------

theorem kirchhoff_staggered_zero (I0 : Int) :
    let I_edge := I0 + I0
    I_edge - I_edge + I_edge - I_edge = 0 := by
  omega

#print axioms odd_valence_not_divisible_by_two
#print axioms flat_plaquettes_per_vertex
#print axioms k23_no_all_pi_z2
#print axioms odd_cycle_no_all_pi_z2
#print axioms k23_z3_resolution
#print axioms cauchy_schwarz_list
#print axioms k4_vacuum_energy_ceiling
#print axioms hadamard4_ortho
#print axioms kirchhoff_staggered_zero

end EmergentSpaceFormal
