/-
  MinimalCore.lean
  Self-contained, zero-dependency Lean 4 Core formalisation of:
  "Algebra for Imperfect Views" (Minimal Core).

  Toolchain : leanprover/lean4:v4.36.0 (`Init` only — zero external dependencies)
  Guarantees: autoImplicit = false, 0 `sorry`, 0 custom `axiom`s, 0 warnings.
-/

set_option autoImplicit false

namespace MinimalCore

universe u v w

/-! ## 0. Decidable Conditional Helpers & Algebraic Foundation -/

theorem ite_true_eq {α : Sort w} {P : Prop} [Decidable P] (h : P) (a b : α) :
    (if P then a else b) = a := by
  cases ‹Decidable P› with
  | isTrue _ => rfl
  | isFalse hn => exact absurd h hn

theorem ite_false_eq {α : Sort w} {P : Prop} [Decidable P] (h : ¬ P) (a b : α) :
    (if P then a else b) = b := by
  cases ‹Decidable P› with
  | isTrue hp => exact absurd hp h
  | isFalse _ => rfl

class CommRing (R : Type u) extends Add R, Sub R, Neg R, Mul R, Zero R, One R where
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm  : ∀ a b : R, a + b = b + a
  zero_add  : ∀ a : R, 0 + a = a
  add_zero  : ∀ a : R, a + 0 = a
  add_neg   : ∀ a : R, a + (-a) = 0
  sub_eq_add_neg : ∀ a b : R, a - b = a + (-b)
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm  : ∀ a b : R, a * b = b * a
  one_mul   : ∀ a : R, 1 * a = a
  mul_one   : ∀ a : R, a * 1 = a
  left_distrib  : ∀ a b c : R, a * (b + c) = a * b + a * c
  right_distrib : ∀ a b c : R, (a + b) * c = a * c + b * c

namespace RingLemmas
section
variable {R : Type u} [CommRing R]

theorem neg_add (a : R) : (-a) + a = 0 := by
  rw [CommRing.add_comm, CommRing.add_neg]

theorem add_right_cancel {a b c : R} (h : a + c = b + c) : a = b := by
  calc a = a + 0 := (CommRing.add_zero a).symm
    _ = a + (c + (-c)) := by rw [CommRing.add_neg]
    _ = (a + c) + (-c) := (CommRing.add_assoc a c (-c)).symm
    _ = (b + c) + (-c) := by rw [h]
    _ = b + (c + (-c)) := CommRing.add_assoc b c (-c)
    _ = b + 0 := by rw [CommRing.add_neg]
    _ = b := CommRing.add_zero b

theorem add_left_cancel {a b c : R} (h : c + a = c + b) : a = b := by
  apply add_right_cancel (c := c)
  rw [CommRing.add_comm a c, CommRing.add_comm b c]
  exact h

theorem mul_zero (a : R) : a * 0 = 0 := by
  apply add_left_cancel (c := a * 0)
  calc a * 0 + a * 0 = a * (0 + 0) := (CommRing.left_distrib a 0 0).symm
    _ = a * 0 := by rw [CommRing.add_zero]
    _ = a * 0 + 0 := (CommRing.add_zero (a * 0)).symm

theorem zero_mul (a : R) : 0 * a = 0 := by
  rw [CommRing.mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : R} (h : a + b = 0) : b = -a := by
  apply add_left_cancel (c := a)
  rw [h, CommRing.add_neg]

theorem neg_zero : -(0 : R) = 0 :=
  (neg_eq_of_add_eq_zero (CommRing.add_zero 0)).symm

theorem neg_neg (a : R) : -(-a) = a :=
  (neg_eq_of_add_eq_zero (neg_add a)).symm

theorem neg_add_distrib (a b : R) : -(a + b) = (-a) + (-b) := by
  symm
  apply neg_eq_of_add_eq_zero
  calc (a + b) + ((-a) + (-b))
      = a + (b + ((-a) + (-b))) := CommRing.add_assoc a b _
    _ = a + (b + ((-b) + (-a))) := by rw [CommRing.add_comm (-a) (-b)]
    _ = a + ((b + (-b)) + (-a)) := by rw [← CommRing.add_assoc b (-b) (-a)]
    _ = a + (0 + (-a)) := by rw [CommRing.add_neg]
    _ = a + (-a) := by rw [CommRing.zero_add]
    _ = 0 := CommRing.add_neg a

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  apply neg_eq_of_add_eq_zero
  rw [← CommRing.left_distrib, CommRing.add_neg, mul_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  rw [CommRing.mul_comm, mul_neg, CommRing.mul_comm]

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [mul_neg, neg_mul, neg_neg]

theorem mul_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.left_distrib, mul_neg]

theorem sub_mul (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.right_distrib, neg_mul]

theorem sub_self (a : R) : a - a = 0 := by
  rw [CommRing.sub_eq_add_neg, CommRing.add_neg]

theorem sub_zero (a : R) : a - 0 = a := by
  rw [CommRing.sub_eq_add_neg, neg_zero, CommRing.add_zero]

theorem add_sub_cancel (a b : R) : (a + b) - b = a := by
  rw [CommRing.sub_eq_add_neg, CommRing.add_assoc, CommRing.add_neg, CommRing.add_zero]

theorem sub_add_cancel (a b : R) : (a - b) + b = a := by
  rw [CommRing.sub_eq_add_neg, CommRing.add_assoc, neg_add, CommRing.add_zero]

theorem sub_eq_zero_iff {a b : R} : a - b = 0 ↔ a = b := by
  constructor
  · intro h
    calc a = (a - b) + b := (sub_add_cancel a b).symm
      _ = 0 + b := by rw [h]
      _ = b := CommRing.zero_add b
  · intro h; rw [h, sub_self]

theorem sub_ne_zero_of_ne {a b : R} (h : a ≠ b) : a - b ≠ 0 := by
  intro h0
  exact h (sub_eq_zero_iff.mp h0)

theorem add_four (a b c d : R) : (a + b) + (c + d) = (a + c) + (b + d) := by
  calc (a + b) + (c + d)
      = a + (b + (c + d)) := CommRing.add_assoc a b _
    _ = a + ((b + c) + d) := by rw [← CommRing.add_assoc b c d]
    _ = a + ((c + b) + d) := by rw [CommRing.add_comm b c]
    _ = a + (c + (b + d)) := by rw [CommRing.add_assoc c b d]
    _ = (a + c) + (b + d) := (CommRing.add_assoc a c _).symm

end
end RingLemmas

class LinearOrderedCommRing (R : Type u) extends CommRing R, LT R, LE R where
  lt_irrefl : ∀ a : R, ¬ (a < a)
  lt_trans  : ∀ {a b c : R}, a < b → b < c → a < c
  le_iff_lt_or_eq : ∀ a b : R, a ≤ b ↔ a < b ∨ a = b
  add_lt_add_left : ∀ {a b : R}, a < b → ∀ c : R, c + a < c + b
  mul_pos   : ∀ {a b : R}, 0 < a → 0 < b → 0 < a * b
  zero_lt_one : (0 : R) < 1
  sq_nonneg : ∀ a : R, 0 ≤ a * a

namespace OrderLemmas
section
variable {R : Type u} [LinearOrderedCommRing R]

theorem le_refl (a : R) : a ≤ a :=
  (LinearOrderedCommRing.le_iff_lt_or_eq a a).mpr (Or.inr rfl)

theorem le_of_lt {a b : R} (h : a < b) : a ≤ b :=
  (LinearOrderedCommRing.le_iff_lt_or_eq a b).mpr (Or.inl h)

theorem add_pos_of_pos_of_nonneg {a b : R} (ha : 0 < a) (hb : 0 ≤ b) : 0 < a + b := by
  cases (LinearOrderedCommRing.le_iff_lt_or_eq 0 b).mp hb with
  | inl hlt =>
    have h1 : a + 0 < a + b := LinearOrderedCommRing.add_lt_add_left hlt a
    rw [CommRing.add_zero] at h1
    exact LinearOrderedCommRing.lt_trans ha h1
  | inr heq =>
    rw [← heq, CommRing.add_zero]
    exact ha

theorem add_lt_of_pos_right (a : R) {b : R} (hb : 0 < b) : a < a + b := by
  have h1 : a + 0 < a + b := LinearOrderedCommRing.add_lt_add_left hb a
  rw [CommRing.add_zero] at h1
  exact h1

theorem add_nonneg {a b : R} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  cases (LinearOrderedCommRing.le_iff_lt_or_eq 0 a).mp ha with
  | inl hal => exact le_of_lt (add_pos_of_pos_of_nonneg hal hb)
  | inr hae => rw [← hae, CommRing.zero_add]; exact hb

theorem mul_nonneg {a b : R} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  cases (LinearOrderedCommRing.le_iff_lt_or_eq 0 a).mp ha with
  | inl hal =>
    cases (LinearOrderedCommRing.le_iff_lt_or_eq 0 b).mp hb with
    | inl hbl => exact le_of_lt (LinearOrderedCommRing.mul_pos hal hbl)
    | inr hbe => rw [← hbe, RingLemmas.mul_zero]; exact le_refl 0
  | inr hae => rw [← hae, RingLemmas.zero_mul]; exact le_refl 0

end
end OrderLemmas

/-- Concrete `CommRing Int` instance confirming non-vacuity of the algebraic axioms in Lean 4 Core. -/
instance : CommRing Int where
  add_assoc := Int.add_assoc
  add_comm  := Int.add_comm
  zero_add  := Int.zero_add
  add_zero  := Int.add_zero
  add_neg   := Int.add_right_neg
  sub_eq_add_neg := fun a b => Int.sub_eq_add_neg (a := a) (b := b)
  mul_assoc := Int.mul_assoc
  mul_comm  := Int.mul_comm
  one_mul   := Int.one_mul
  mul_one   := Int.mul_one
  left_distrib  := Int.mul_add
  right_distrib := Int.add_mul

/-! ## 1. Finite Sums, Vectors, and Matrices -/

def finSum {R : Type u} [CommRing R] : {n : Nat} → (Fin n → R) → R
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f ⟨i.1, Nat.lt_succ_of_lt i.2⟩) + f ⟨n, Nat.lt_succ_self n⟩

section FinSumLemmas
variable {R : Type u} [CommRing R]

theorem finSum_zero : ∀ {n : Nat}, finSum (fun _ : Fin n => (0 : R)) = 0
  | 0 => rfl
  | n + 1 => by
    unfold finSum
    rw [finSum_zero, CommRing.add_zero]

theorem finSum_add : ∀ {n : Nat} (f g : Fin n → R),
    finSum (fun i => f i + g i) = finSum f + finSum g
  | 0, _, _ => (CommRing.add_zero 0).symm
  | n + 1, f, g => by
    unfold finSum
    rw [finSum_add, RingLemmas.add_four]

theorem finSum_neg : ∀ {n : Nat} (f : Fin n → R),
    finSum (fun i => - f i) = - finSum f
  | 0, _ => RingLemmas.neg_zero.symm
  | n + 1, f => by
    unfold finSum
    rw [finSum_neg, RingLemmas.neg_add_distrib]

theorem finSum_sub {n : Nat} (f g : Fin n → R) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  have h : (fun i => f i - g i) = (fun i => f i + (- g i)) := by
    funext i; exact CommRing.sub_eq_add_neg (f i) (g i)
  rw [h, finSum_add, finSum_neg, ← CommRing.sub_eq_add_neg]

theorem mul_finSum : ∀ {n : Nat} (c : R) (f : Fin n → R),
    c * finSum f = finSum (fun i => c * f i)
  | 0, c, _ => RingLemmas.mul_zero c
  | n + 1, c, f => by
    unfold finSum
    rw [CommRing.left_distrib, mul_finSum]

theorem finSum_mul : ∀ {n : Nat} (f : Fin n → R) (c : R),
    finSum f * c = finSum (fun i => f i * c)
  | 0, _, c => RingLemmas.zero_mul c
  | n + 1, f, c => by
    unfold finSum
    rw [CommRing.right_distrib, finSum_mul]

theorem finSum_comm : ∀ {m n : Nat} (h : Fin m → Fin n → R),
    finSum (fun i => finSum (fun j => h i j)) = finSum (fun j => finSum (fun i => h i j))
  | 0, n, _ => by
    change (0 : R) = finSum (fun _ : Fin n => (0 : R))
    exact (finSum_zero (R := R)).symm
  | m + 1, n, h => by
    change finSum (fun i : Fin m => finSum (fun j : Fin n => h ⟨i.1, Nat.lt_succ_of_lt i.2⟩ j)) +
        finSum (fun j : Fin n => h ⟨m, Nat.lt_succ_self m⟩ j) =
      finSum (fun j : Fin n =>
        finSum (fun i : Fin m => h ⟨i.1, Nat.lt_succ_of_lt i.2⟩ j) + h ⟨m, Nat.lt_succ_self m⟩ j)
    rw [finSum_comm (m := m), ← finSum_add]

theorem finSum_ite_eq : ∀ {n : Nat} (i₀ : Fin n) (f : Fin n → R),
    finSum (fun j => if i₀.1 = j.1 then f j else 0) = f i₀
  | 0, i₀, _ => Fin.elim0 i₀
  | n + 1, i₀, f => by
    unfold finSum
    dsimp only
    cases Nat.decEq i₀.1 n with
    | isTrue hEq =>
      have hPre : (fun i : Fin n => if i₀.1 = i.1 then f ⟨i.1, Nat.lt_succ_of_lt i.2⟩ else 0) =
          (fun _ : Fin n => (0 : R)) := by
        funext i
        have hne : i₀.1 ≠ i.1 := by
          intro hc
          have h1 : i.1 < i₀.1 := Nat.lt_of_lt_of_eq i.2 hEq.symm
          exact Nat.lt_irrefl i.1 (hc ▸ h1)
        exact ite_false_eq hne _ _
      rw [hPre, finSum_zero, CommRing.zero_add, ite_true_eq hEq]
      have hFin : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) = i₀ := by
        cases i₀ with
        | mk val isLt =>
          dsimp only at hEq
          subst hEq
          rfl
      rw [hFin]
    | isFalse hNe =>
      have hLt : i₀.1 < n := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ i₀.2) hNe
      let i' : Fin n := ⟨i₀.1, hLt⟩
      have hIH := finSum_ite_eq i' (fun i : Fin n => f ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
      change finSum (fun i : Fin n => if i'.1 = i.1 then f ⟨i.1, Nat.lt_succ_of_lt i.2⟩ else 0) +
        (if i₀.1 = n then f ⟨n, Nat.lt_succ_self n⟩ else 0) = f i₀
      rw [hIH, ite_false_eq hNe, CommRing.add_zero]

theorem finSum_nonneg {R : Type u} [LinearOrderedCommRing R] :
    ∀ {n : Nat} (f : Fin n → R), (∀ i, 0 ≤ f i) → 0 ≤ finSum f
  | 0, _, _ => OrderLemmas.le_refl 0
  | n + 1, f, hf => by
    unfold finSum
    exact OrderLemmas.add_nonneg
      (finSum_nonneg _ (fun i => hf ⟨i.1, Nat.lt_succ_of_lt i.2⟩))
      (hf ⟨n, Nat.lt_succ_self n⟩)

end FinSumLemmas

abbrev Vec (n : Nat) (R : Type u) := Fin n → R
abbrev Mat (m n : Nat) (R : Type u) := Fin m → Fin n → R

namespace Vec
section
variable {n : Nat} {R : Type u} [CommRing R]

def zero : Vec n R := fun _ => 0
def add (u v : Vec n R) : Vec n R := fun i => u i + v i
def sub (u v : Vec n R) : Vec n R := fun i => u i - v i
def neg (u : Vec n R) : Vec n R := fun i => - u i
def smul (c : R) (u : Vec n R) : Vec n R := fun i => c * u i
def dot (u v : Vec n R) : R := finSum (fun i => u i * v i)

instance : Zero (Vec n R) := ⟨zero⟩
instance : Add (Vec n R) := ⟨add⟩
instance : Sub (Vec n R) := ⟨sub⟩
instance : Neg (Vec n R) := ⟨neg⟩

theorem zero_add (u : Vec n R) : 0 + u = u := by
  funext i; exact CommRing.zero_add (u i)

theorem add_zero (u : Vec n R) : u + 0 = u := by
  funext i; exact CommRing.add_zero (u i)

theorem sub_zero (u : Vec n R) : u - 0 = u := by
  funext i; exact RingLemmas.sub_zero (u i)

theorem add_comm (u v : Vec n R) : u + v = v + u := by
  funext i; exact CommRing.add_comm (u i) (v i)

theorem add_assoc (u v w : Vec n R) : (u + v) + w = u + (v + w) := by
  funext i; exact CommRing.add_assoc (u i) (v i) (w i)

theorem add_sub_cancel (u v : Vec n R) : (u + v) - v = u := by
  funext i; exact RingLemmas.add_sub_cancel (u i) (v i)

theorem sub_self (u : Vec n R) : u - u = 0 := by
  funext i; exact RingLemmas.sub_self (u i)

theorem sub_ne_zero_of_ne {u v : Vec n R} (h : u ≠ v) : u - v ≠ 0 := by
  intro h0
  apply h
  funext i
  have hi : u i - v i = 0 := congrFun h0 i
  exact RingLemmas.sub_eq_zero_iff.mp hi

theorem dot_comm (u v : Vec n R) : dot u v = dot v u := by
  unfold dot
  have h : (fun i => u i * v i) = (fun i => v i * u i) := by
    funext i; exact CommRing.mul_comm (u i) (v i)
  rw [h]

theorem dot_add_left (u v w : Vec n R) : dot (u + v) w = dot u w + dot v w := by
  change finSum (fun i => (u i + v i) * w i) = finSum (fun i => u i * w i) + finSum (fun i => v i * w i)
  have h : (fun i => (u i + v i) * w i) = (fun i => u i * w i + v i * w i) := by
    funext i; exact CommRing.right_distrib (u i) (v i) (w i)
  rw [h, finSum_add]

theorem dot_add_right (u v w : Vec n R) : dot u (v + w) = dot u v + dot u w := by
  rw [dot_comm u (v + w), dot_add_left, dot_comm v u, dot_comm w u]

theorem dot_sub_left (u v w : Vec n R) : dot (u - v) w = dot u w - dot v w := by
  change finSum (fun i => (u i - v i) * w i) = finSum (fun i => u i * w i) - finSum (fun i => v i * w i)
  have h : (fun i => (u i - v i) * w i) = (fun i => u i * w i - v i * w i) := by
    funext i; exact RingLemmas.sub_mul (u i) (v i) (w i)
  rw [h, finSum_sub]

theorem dot_sub_right (u v w : Vec n R) : dot u (v - w) = dot u v - dot u w := by
  rw [dot_comm u (v - w), dot_sub_left, dot_comm v u, dot_comm w u]

theorem dot_zero_left (u : Vec n R) : dot 0 u = 0 := by
  change finSum (fun i => (0 : R) * u i) = 0
  have h : (fun i => (0 : R) * u i) = (fun _ => (0 : R)) := by
    funext i; exact RingLemmas.zero_mul (u i)
  rw [h, finSum_zero]

theorem dot_zero_right (u : Vec n R) : dot u 0 = 0 := by
  rw [dot_comm, dot_zero_left]

end
end Vec

namespace Mat
section
variable {R : Type u} [CommRing R]

def zero {m n : Nat} : Mat m n R := fun _ _ => 0
def add {m n : Nat} (A B : Mat m n R) : Mat m n R := fun i j => A i j + B i j
def sub {m n : Nat} (A B : Mat m n R) : Mat m n R := fun i j => A i j - B i j
def smul {m n : Nat} (c : R) (A : Mat m n R) : Mat m n R := fun i j => c * A i j
def transpose {m n : Nat} (A : Mat m n R) : Mat n m R := fun i j => A j i
def eye {n : Nat} : Mat n n R := fun i j => if i.1 = j.1 then 1 else 0
def mul {l m n : Nat} (A : Mat l m R) (B : Mat m n R) : Mat l n R :=
  fun i k => finSum (fun j => A i j * B j k)

instance {m n : Nat} : Zero (Mat m n R) := ⟨zero⟩
instance {m n : Nat} : Add (Mat m n R) := ⟨add⟩
instance {m n : Nat} : Sub (Mat m n R) := ⟨sub⟩
instance {l m n : Nat} : HMul (Mat l m R) (Mat m n R) (Mat l n R) := ⟨mul⟩

postfix:max "ᵀ" => Mat.transpose

def mulVec {m n : Nat} (A : Mat m n R) (x : Vec n R) : Vec m R :=
  fun i => finSum (fun j => A i j * x j)

def quadForm {n : Nat} (Q : Mat n n R) (x : Vec n R) : R :=
  Vec.dot x (mulVec Q x)

def IsSymm {n : Nat} (Q : Mat n n R) : Prop := Qᵀ = Q

def IsLeftInverse {m n : Nat} (L : Mat n m R) (A : Mat m n R) : Prop :=
  L * A = eye

def IsInvertible {n : Nat} (M Minv : Mat n n R) : Prop :=
  M * Minv = eye ∧ Minv * M = eye

/-- `{1}`-generalised inverse (`M G M = M`). -/
def IsInnerGenInverse {m n : Nat} (M : Mat m n R) (G : Mat n m R) : Prop :=
  M * G * M = M

theorem add_zero {m n : Nat} (A : Mat m n R) : A + 0 = A := by
  funext i j; exact CommRing.add_zero (A i j)

theorem zero_add {m n : Nat} (A : Mat m n R) : 0 + A = A := by
  funext i j; exact CommRing.zero_add (A i j)

theorem add_comm {m n : Nat} (A B : Mat m n R) : A + B = B + A := by
  funext i j; exact CommRing.add_comm (A i j) (B i j)

theorem add_assoc {m n : Nat} (A B C : Mat m n R) : (A + B) + C = A + (B + C) := by
  funext i j; exact CommRing.add_assoc (A i j) (B i j) (C i j)

theorem add_sub_cancel {m n : Nat} (A B : Mat m n R) : (A + B) - B = A := by
  funext i j; exact RingLemmas.add_sub_cancel (A i j) (B i j)

theorem add_sub_cancel_left {m n : Nat} (A B : Mat m n R) : (A + B) - A = B := by
  rw [add_comm A B]
  exact add_sub_cancel B A

theorem mul_zero {l m n : Nat} (A : Mat l m R) : A * (0 : Mat m n R) = 0 := by
  funext i k
  change finSum (fun j => A i j * 0) = 0
  have h : (fun j : Fin m => A i j * (0 : R)) = (fun _ => 0) := by
    funext j; exact RingLemmas.mul_zero (A i j)
  rw [h, finSum_zero]

theorem zero_mul {l m n : Nat} (A : Mat m n R) : (0 : Mat l m R) * A = 0 := by
  funext i k
  change finSum (fun j => 0 * A j k) = 0
  have h : (fun j : Fin m => (0 : R) * A j k) = (fun _ => 0) := by
    funext j; exact RingLemmas.zero_mul (A j k)
  rw [h, finSum_zero]

theorem mul_assoc {k l m n : Nat} (A : Mat k l R) (B : Mat l m R) (C : Mat m n R) :
    (A * B) * C = A * (B * C) := by
  funext i q
  change finSum (fun p => finSum (fun j => A i j * B j p) * C p q) =
    finSum (fun j => A i j * finSum (fun p => B j p * C p q))
  have hL : (fun p => finSum (fun j => A i j * B j p) * C p q) =
      (fun p => finSum (fun j => (A i j * B j p) * C p q)) := by
    funext p; exact finSum_mul _ (C p q)
  have hR : (fun j => A i j * finSum (fun p => B j p * C p q)) =
      (fun j => finSum (fun p => A i j * (B j p * C p q))) := by
    funext j; exact mul_finSum (A i j) _
  rw [hL, hR, finSum_comm]
  have hA : (fun j => finSum (fun p => (A i j * B j p) * C p q)) =
      (fun j => finSum (fun p => A i j * (B j p * C p q))) := by
    funext j
    have hj : (fun p => (A i j * B j p) * C p q) = (fun p => A i j * (B j p * C p q)) := by
      funext p; exact CommRing.mul_assoc (A i j) (B j p) (C p q)
    rw [hj]
  rw [hA]

theorem eye_mul {m n : Nat} (A : Mat m n R) : (eye : Mat m m R) * A = A := by
  funext i k
  change finSum (fun j => (if i.1 = j.1 then (1 : R) else 0) * A j k) = A i k
  have h : (fun j : Fin m => (if i.1 = j.1 then (1 : R) else 0) * A j k) =
      (fun j : Fin m => if i.1 = j.1 then A j k else 0) := by
    funext j
    cases Nat.decEq i.1 j.1 with
    | isTrue heq => rw [ite_true_eq heq, ite_true_eq heq, CommRing.one_mul]
    | isFalse hne => rw [ite_false_eq hne, ite_false_eq hne, RingLemmas.zero_mul]
  rw [h, finSum_ite_eq]

theorem mul_eye {m n : Nat} (A : Mat m n R) : A * (eye : Mat n n R) = A := by
  funext i k
  change finSum (fun j => A i j * (if j.1 = k.1 then (1 : R) else 0)) = A i k
  have h : (fun j : Fin n => A i j * (if j.1 = k.1 then (1 : R) else 0)) =
      (fun j : Fin n => if k.1 = j.1 then A i j else 0) := by
    funext j
    cases Nat.decEq k.1 j.1 with
    | isTrue heq =>
      rw [ite_true_eq heq.symm, ite_true_eq heq, CommRing.mul_one]
    | isFalse hne =>
      have hne' : j.1 ≠ k.1 := fun hc => hne hc.symm
      rw [ite_false_eq hne', ite_false_eq hne, RingLemmas.mul_zero]
  rw [h, finSum_ite_eq]

theorem add_mul {l m n : Nat} (A B : Mat l m R) (C : Mat m n R) :
    (A + B) * C = A * C + B * C := by
  funext i k
  change finSum (fun j => (A i j + B i j) * C j k) = _
  have h : (fun j => (A i j + B i j) * C j k) = (fun j => A i j * C j k + B i j * C j k) := by
    funext j; exact CommRing.right_distrib (A i j) (B i j) (C j k)
  rw [h, finSum_add]
  rfl

theorem mul_add {l m n : Nat} (A : Mat l m R) (B C : Mat m n R) :
    A * (B + C) = A * B + A * C := by
  funext i k
  change finSum (fun j => A i j * (B j k + C j k)) = _
  have h : (fun j => A i j * (B j k + C j k)) = (fun j => A i j * B j k + A i j * C j k) := by
    funext j; exact CommRing.left_distrib (A i j) (B j k) (C j k)
  rw [h, finSum_add]
  rfl

theorem sub_mul {l m n : Nat} (A B : Mat l m R) (C : Mat m n R) :
    (A - B) * C = A * C - B * C := by
  funext i k
  change finSum (fun j => (A i j - B i j) * C j k) = _
  have h : (fun j => (A i j - B i j) * C j k) = (fun j => A i j * C j k - B i j * C j k) := by
    funext j; exact RingLemmas.sub_mul (A i j) (B i j) (C j k)
  rw [h, finSum_sub]
  rfl

theorem mul_sub {l m n : Nat} (A : Mat l m R) (B C : Mat m n R) :
    A * (B - C) = A * B - A * C := by
  funext i k
  change finSum (fun j => A i j * (B j k - C j k)) = _
  have h : (fun j => A i j * (B j k - C j k)) = (fun j => A i j * B j k - A i j * C j k) := by
    funext j; exact RingLemmas.mul_sub (A i j) (B j k) (C j k)
  rw [h, finSum_sub]
  rfl

omit [CommRing R] in
theorem transpose_transpose {m n : Nat} (A : Mat m n R) : (Aᵀ)ᵀ = A := rfl

theorem transpose_eye {n : Nat} : (eye : Mat n n R)ᵀ = eye := by
  funext i j
  unfold transpose eye
  cases Nat.decEq i.1 j.1 with
  | isTrue h => rw [ite_true_eq h.symm, ite_true_eq h]
  | isFalse h =>
    have h' : j.1 ≠ i.1 := fun hc => h hc.symm
    rw [ite_false_eq h', ite_false_eq h]

theorem transpose_mul {l m n : Nat} (A : Mat l m R) (B : Mat m n R) :
    (A * B)ᵀ = Bᵀ * Aᵀ := by
  funext i k
  change finSum (fun j => A k j * B j i) = finSum (fun j => B j i * A k j)
  have h : (fun j => A k j * B j i) = (fun j => B j i * A k j) := by
    funext j; exact CommRing.mul_comm (A k j) (B j i)
  rw [h]

theorem transpose_smul {m n : Nat} (c : R) (A : Mat m n R) :
    (smul c A)ᵀ = smul c (Aᵀ) := rfl

theorem smul_mul {l m n : Nat} (c : R) (A : Mat l m R) (B : Mat m n R) :
    smul c A * B = smul c (A * B) := by
  funext i k
  change finSum (fun j => (c * A i j) * B j k) = c * finSum (fun j => A i j * B j k)
  rw [mul_finSum]
  have h : (fun j => (c * A i j) * B j k) = (fun j => c * (A i j * B j k)) := by
    funext j; exact CommRing.mul_assoc c (A i j) (B j k)
  rw [h]

theorem mul_smul {l m n : Nat} (c : R) (A : Mat l m R) (B : Mat m n R) :
    A * smul c B = smul c (A * B) := by
  funext i k
  change finSum (fun j => A i j * (c * B j k)) = c * finSum (fun j => A i j * B j k)
  rw [mul_finSum]
  have h : (fun j => A i j * (c * B j k)) = (fun j => c * (A i j * B j k)) := by
    funext j
    calc A i j * (c * B j k)
        = (A i j * c) * B j k := (CommRing.mul_assoc (A i j) c (B j k)).symm
      _ = (c * A i j) * B j k := by rw [CommRing.mul_comm (A i j) c]
      _ = c * (A i j * B j k) := CommRing.mul_assoc c (A i j) (B j k)
  rw [h]

theorem transpose_mul_transpose_of_left_inv {m n : Nat} {L : Mat n m R} {A : Mat m n R}
    (h : IsLeftInverse L A) : Aᵀ * Lᵀ = eye := by
  rw [← transpose_mul L A, h, transpose_eye]

theorem mulVec_zero {m n : Nat} (A : Mat m n R) : mulVec A 0 = 0 := by
  funext i
  change finSum (fun j => A i j * 0) = 0
  have h : (fun j => A i j * (0 : R)) = (fun _ => 0) := by
    funext j; exact RingLemmas.mul_zero (A i j)
  rw [h, finSum_zero]

theorem zero_mulVec {m n : Nat} (x : Vec n R) : mulVec (0 : Mat m n R) x = 0 := by
  funext i
  change finSum (fun j => 0 * x j) = 0
  have h : (fun j => (0 : R) * x j) = (fun _ => 0) := by
    funext j; exact RingLemmas.zero_mul (x j)
  rw [h, finSum_zero]

theorem eye_mulVec {n : Nat} (x : Vec n R) : mulVec eye x = x := by
  funext i
  change finSum (fun j => (if i.1 = j.1 then (1 : R) else 0) * x j) = x i
  have h : (fun j : Fin n => (if i.1 = j.1 then (1 : R) else 0) * x j) =
      (fun j : Fin n => if i.1 = j.1 then x j else 0) := by
    funext j
    cases Nat.decEq i.1 j.1 with
    | isTrue heq => rw [ite_true_eq heq, ite_true_eq heq, CommRing.one_mul]
    | isFalse hne => rw [ite_false_eq hne, ite_false_eq hne, RingLemmas.zero_mul]
  rw [h, finSum_ite_eq]

theorem mulVec_add {m n : Nat} (A : Mat m n R) (x y : Vec n R) :
    mulVec A (x + y) = mulVec A x + mulVec A y := by
  funext i
  change finSum (fun j => A i j * (x j + y j)) = _
  have h : (fun j => A i j * (x j + y j)) = (fun j => A i j * x j + A i j * y j) := by
    funext j; exact CommRing.left_distrib (A i j) (x j) (y j)
  rw [h, finSum_add]
  rfl

theorem mulVec_sub {m n : Nat} (A : Mat m n R) (x y : Vec n R) :
    mulVec A (x - y) = mulVec A x - mulVec A y := by
  funext i
  change finSum (fun j => A i j * (x j - y j)) = _
  have h : (fun j => A i j * (x j - y j)) = (fun j => A i j * x j - A i j * y j) := by
    funext j; exact RingLemmas.mul_sub (A i j) (x j) (y j)
  rw [h, finSum_sub]
  rfl

theorem add_mulVec {m n : Nat} (A B : Mat m n R) (x : Vec n R) :
    mulVec (A + B) x = mulVec A x + mulVec B x := by
  funext i
  change finSum (fun j => (A i j + B i j) * x j) = _
  have h : (fun j => (A i j + B i j) * x j) = (fun j => A i j * x j + B i j * x j) := by
    funext j; exact CommRing.right_distrib (A i j) (B i j) (x j)
  rw [h, finSum_add]
  rfl

theorem sub_mulVec {m n : Nat} (A B : Mat m n R) (x : Vec n R) :
    mulVec (A - B) x = mulVec A x - mulVec B x := by
  funext i
  change finSum (fun j => (A i j - B i j) * x j) = _
  have h : (fun j => (A i j - B i j) * x j) = (fun j => A i j * x j - B i j * x j) := by
    funext j; exact RingLemmas.sub_mul (A i j) (B i j) (x j)
  rw [h, finSum_sub]
  rfl

theorem mulVec_mulVec {l m n : Nat} (A : Mat l m R) (B : Mat m n R) (x : Vec n R) :
    mulVec A (mulVec B x) = mulVec (A * B) x := by
  funext i
  change finSum (fun j => A i j * finSum (fun k => B j k * x k)) =
    finSum (fun k => finSum (fun j => A i j * B j k) * x k)
  have hL : (fun j => A i j * finSum (fun k => B j k * x k)) =
      (fun j => finSum (fun k => A i j * (B j k * x k))) := by
    funext j; exact mul_finSum (A i j) _
  have hR : (fun k => finSum (fun j => A i j * B j k) * x k) =
      (fun k => finSum (fun j => (A i j * B j k) * x k)) := by
    funext k; exact finSum_mul _ (x k)
  rw [hL, hR, finSum_comm]
  have hA : (fun k => finSum (fun j => A i j * (B j k * x k))) =
      (fun k => finSum (fun j => (A i j * B j k) * x k)) := by
    funext k
    have hk : (fun j => A i j * (B j k * x k)) = (fun j => (A i j * B j k) * x k) := by
      funext j; exact (CommRing.mul_assoc (A i j) (B j k) (x k)).symm
    rw [hk]
  rw [hA]

theorem dot_mulVec {m n : Nat} (u : Vec m R) (A : Mat m n R) (v : Vec n R) :
    Vec.dot u (mulVec A v) = Vec.dot (mulVec (Aᵀ) u) v := by
  unfold Vec.dot mulVec transpose
  have hL : (fun i => u i * finSum (fun j => A i j * v j)) =
      (fun i => finSum (fun j => u i * (A i j * v j))) := by
    funext i; exact mul_finSum (u i) _
  have hR : (fun j => finSum (fun i => A i j * u i) * v j) =
      (fun j => finSum (fun i => (A i j * u i) * v j)) := by
    funext j; exact finSum_mul _ (v j)
  rw [hL, hR, finSum_comm]
  have hEq : (fun j => finSum (fun i => u i * (A i j * v j))) =
      (fun j => finSum (fun i => (A i j * u i) * v j)) := by
    funext j
    have hj : (fun i => u i * (A i j * v j)) = (fun i => (A i j * u i) * v j) := by
      funext i
      calc u i * (A i j * v j)
          = (u i * A i j) * v j := (CommRing.mul_assoc (u i) (A i j) (v j)).symm
        _ = (A i j * u i) * v j := by rw [CommRing.mul_comm (u i) (A i j)]
    rw [hj]
  rw [hEq]

theorem quadForm_symm_cross {n : Nat} {Q : Mat n n R} (hQ : IsSymm Q) (u v : Vec n R) :
    Vec.dot u (mulVec Q v) = Vec.dot v (mulVec Q u) := by
  calc Vec.dot u (mulVec Q v)
      = Vec.dot (mulVec (Qᵀ) u) v := dot_mulVec u Q v
    _ = Vec.dot (mulVec Q u) v := by rw [hQ]
    _ = Vec.dot v (mulVec Q u) := Vec.dot_comm _ v

theorem quadForm_add {n : Nat} {Q : Mat n n R} (hQ : IsSymm Q) (u d : Vec n R) :
    quadForm Q (u + d) = quadForm Q u + (Vec.dot u (mulVec Q d) + Vec.dot u (mulVec Q d)) + quadForm Q d := by
  unfold quadForm
  rw [mulVec_add, Vec.dot_add_left, Vec.dot_add_right, Vec.dot_add_right,
      quadForm_symm_cross hQ d u]
  calc (Vec.dot u (mulVec Q u) + Vec.dot u (mulVec Q d)) + (Vec.dot u (mulVec Q d) + Vec.dot d (mulVec Q d))
      = ((Vec.dot u (mulVec Q u) + Vec.dot u (mulVec Q d)) + Vec.dot u (mulVec Q d)) + Vec.dot d (mulVec Q d) :=
        (CommRing.add_assoc _ _ _).symm
    _ = (Vec.dot u (mulVec Q u) + (Vec.dot u (mulVec Q d) + Vec.dot u (mulVec Q d))) + Vec.dot d (mulVec Q d) := by
        rw [CommRing.add_assoc (Vec.dot u (mulVec Q u))]

def IsPSD {n : Nat} {R : Type u} [LinearOrderedCommRing R] (Q : Mat n n R) : Prop :=
  ∀ x : Vec n R, 0 ≤ quadForm Q x

def IsPD {n : Nat} {R : Type u} [LinearOrderedCommRing R] (Q : Mat n n R) : Prop :=
  ∀ x : Vec n R, x ≠ 0 → 0 < quadForm Q x

theorem conj_isPSD {m n : Nat} {R : Type u} [LinearOrderedCommRing R]
    (M : Mat m n R) {Q : Mat n n R} (hQ : IsPSD Q) : IsPSD (M * Q * Mᵀ) := by
  intro x
  unfold quadForm
  rw [mul_assoc M Q Mᵀ, ← mulVec_mulVec M (Q * Mᵀ) x, ← mulVec_mulVec Q Mᵀ x, dot_mulVec x M _]
  exact hQ (mulVec Mᵀ x)

end
end Mat

/-! ## 2. Expectation–Covariance Space & §1 Two-Part Observation Model -/

structure ExpectationCovSpace (Ω : Type v) (R : Type u) [CommRing R] where
  E   : {d : Nat} → (Ω → Vec d R) → Vec d R
  Cov : {d₁ d₂ : Nat} → (Ω → Vec d₁ R) → (Ω → Vec d₂ R) → Mat d₁ d₂ R
  E_add : ∀ {d : Nat} (X Y : Ω → Vec d R),
    E (fun ω => X ω + Y ω) = E X + E Y
  E_mulVec : ∀ {d₁ d₂ : Nat} (A : Mat d₁ d₂ R) (X : Ω → Vec d₂ R),
    E (fun ω => Mat.mulVec A (X ω)) = Mat.mulVec A (E X)
  Cov_shift_right : ∀ {d₁ d₂ : Nat} (X : Ω → Vec d₁ R) (Y : Ω → Vec d₂ R) (c : Vec d₂ R),
    Cov X (fun ω => Y ω + c) = Cov X Y
  Cov_shift_left : ∀ {d₁ d₂ : Nat} (X : Ω → Vec d₁ R) (Y : Ω → Vec d₂ R) (c : Vec d₁ R),
    Cov (fun ω => X ω + c) Y = Cov X Y
  Cov_add_left : ∀ {d₁ d₂ : Nat} (X₁ X₂ : Ω → Vec d₁ R) (Y : Ω → Vec d₂ R),
    Cov (fun ω => X₁ ω + X₂ ω) Y = Cov X₁ Y + Cov X₂ Y
  Cov_add_right : ∀ {d₁ d₂ : Nat} (X : Ω → Vec d₁ R) (Y₁ Y₂ : Ω → Vec d₂ R),
    Cov X (fun ω => Y₁ ω + Y₂ ω) = Cov X Y₁ + Cov X Y₂
  Cov_mulVec_left : ∀ {d₁ k d₂ : Nat} (A : Mat d₁ k R) (X : Ω → Vec k R) (Y : Ω → Vec d₂ R),
    Cov (fun ω => Mat.mulVec A (X ω)) Y = A * Cov X Y
  Cov_mulVec_right : ∀ {d₁ k d₂ : Nat} (X : Ω → Vec d₁ R) (B : Mat d₂ k R) (Y : Ω → Vec k R),
    Cov X (fun ω => Mat.mulVec B (Y ω)) = Cov X Y * (Bᵀ)

namespace ExpectationCovSpace
section
variable {Ω : Type v} {R : Type u} [CommRing R] (P : ExpectationCovSpace Ω R)

theorem Cov_zero_left {d₁ d₂ : Nat} (Y : Ω → Vec d₂ R) :
    P.Cov (fun _ : Ω => (0 : Vec d₁ R)) Y = 0 := by
  have hAdd := P.Cov_add_left (fun _ : Ω => (0 : Vec d₁ R)) (fun _ : Ω => (0 : Vec d₁ R)) Y
  have hZ : (fun _ : Ω => (0 : Vec d₁ R) + 0) = (fun _ : Ω => (0 : Vec d₁ R)) := by
    funext _; exact Vec.zero_add 0
  rw [hZ] at hAdd
  funext i j
  apply RingLemmas.add_left_cancel (c := P.Cov (fun _ : Ω => (0 : Vec d₁ R)) Y i j)
  calc P.Cov (fun _ : Ω => (0 : Vec d₁ R)) Y i j + P.Cov (fun _ : Ω => (0 : Vec d₁ R)) Y i j
      = (P.Cov (fun _ : Ω => (0 : Vec d₁ R)) Y + P.Cov (fun _ : Ω => (0 : Vec d₁ R)) Y) i j := rfl
    _ = P.Cov (fun _ : Ω => (0 : Vec d₁ R)) Y i j := congrFun (congrFun hAdd.symm i) j
    _ = P.Cov (fun _ : Ω => (0 : Vec d₁ R)) Y i j + 0 := (CommRing.add_zero _).symm

theorem Cov_zero_right {d₁ d₂ : Nat} (X : Ω → Vec d₁ R) :
    P.Cov X (fun _ : Ω => (0 : Vec d₂ R)) = 0 := by
  have hAdd := P.Cov_add_right X (fun _ : Ω => (0 : Vec d₂ R)) (fun _ : Ω => (0 : Vec d₂ R))
  have hZ : (fun _ : Ω => (0 : Vec d₂ R) + 0) = (fun _ : Ω => (0 : Vec d₂ R)) := by
    funext _; exact Vec.zero_add 0
  rw [hZ] at hAdd
  funext i j
  apply RingLemmas.add_left_cancel (c := P.Cov X (fun _ : Ω => (0 : Vec d₂ R)) i j)
  calc P.Cov X (fun _ : Ω => (0 : Vec d₂ R)) i j + P.Cov X (fun _ : Ω => (0 : Vec d₂ R)) i j
      = (P.Cov X (fun _ : Ω => (0 : Vec d₂ R)) + P.Cov X (fun _ : Ω => (0 : Vec d₂ R))) i j := rfl
    _ = P.Cov X (fun _ : Ω => (0 : Vec d₂ R)) i j := congrFun (congrFun hAdd.symm i) j
    _ = P.Cov X (fun _ : Ω => (0 : Vec d₂ R)) i j + 0 := (CommRing.add_zero _).symm

theorem Cov_sub_left {d₁ d₂ : Nat} (X₁ X₂ : Ω → Vec d₁ R) (Y : Ω → Vec d₂ R) :
    P.Cov (fun ω => X₁ ω - X₂ ω) Y = P.Cov X₁ Y - P.Cov X₂ Y := by
  have h0 : (fun ω => X₂ ω + Vec.neg (X₂ ω)) = (fun _ : Ω => (0 : Vec d₁ R)) := by
    funext ω i; exact CommRing.add_neg (X₂ ω i)
  have hNegAdd := P.Cov_add_left X₂ (fun ω => Vec.neg (X₂ ω)) Y
  rw [h0, P.Cov_zero_left] at hNegAdd
  have hSub : (fun ω => X₁ ω - X₂ ω) = (fun ω => X₁ ω + Vec.neg (X₂ ω)) := by
    funext ω i; exact CommRing.sub_eq_add_neg (X₁ ω i) (X₂ ω i)
  rw [hSub, P.Cov_add_left]
  funext i j
  have hNegIJ : P.Cov (fun ω => Vec.neg (X₂ ω)) Y i j = - (P.Cov X₂ Y i j) :=
    RingLemmas.neg_eq_of_add_eq_zero (congrFun (congrFun hNegAdd.symm i) j)
  change P.Cov X₁ Y i j + P.Cov (fun ω => Vec.neg (X₂ ω)) Y i j = P.Cov X₁ Y i j - P.Cov X₂ Y i j
  rw [hNegIJ, ← CommRing.sub_eq_add_neg]

theorem Cov_sub_right {d₁ d₂ : Nat} (X : Ω → Vec d₁ R) (Y₁ Y₂ : Ω → Vec d₂ R) :
    P.Cov X (fun ω => Y₁ ω - Y₂ ω) = P.Cov X Y₁ - P.Cov X Y₂ := by
  have h0 : (fun ω => Y₂ ω + Vec.neg (Y₂ ω)) = (fun _ : Ω => (0 : Vec d₂ R)) := by
    funext ω i; exact CommRing.add_neg (Y₂ ω i)
  have hNegAdd := P.Cov_add_right X Y₂ (fun ω => Vec.neg (Y₂ ω))
  rw [h0, P.Cov_zero_right] at hNegAdd
  have hSub : (fun ω => Y₁ ω - Y₂ ω) = (fun ω => Y₁ ω + Vec.neg (Y₂ ω)) := by
    funext ω i; exact CommRing.sub_eq_add_neg (Y₁ ω i) (Y₂ ω i)
  rw [hSub, P.Cov_add_right]
  funext i j
  have hNegIJ : P.Cov X (fun ω => Vec.neg (Y₂ ω)) i j = - (P.Cov X Y₂ i j) :=
    RingLemmas.neg_eq_of_add_eq_zero (congrFun (congrFun hNegAdd.symm i) j)
  change P.Cov X Y₁ i j + P.Cov X (fun ω => Vec.neg (Y₂ ω)) i j = P.Cov X Y₁ i j - P.Cov X Y₂ i j
  rw [hNegIJ, ← CommRing.sub_eq_add_neg]

end
end ExpectationCovSpace

/-- Equation (1): Minimal two-part additive observation model `h_m = A_m s + ε_m`. -/
def obs {D_m K : Nat} {R : Type u} [CommRing R]
    (A_m : Mat D_m K R) (s : Vec K R) (ε_m : Vec D_m R) : Vec D_m R :=
  Mat.mulVec A_m s + ε_m

/-- Standing Assumption (A1): Cross-view error orthogonality & signal-error orthogonality. -/
structure CrossViewOrthogonal {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {M K : Nat} {D : Fin M → Nat}
    (s : Ω → Vec K R) (ε : (m : Fin M) → Ω → Vec (D m) R) : Prop where
  err_orthog     : ∀ (i j : Fin M), i ≠ j → P.Cov (ε i) (ε j) = 0
  sig_err_orthog : ∀ (m : Fin M), P.Cov s (ε m) = 0
  err_sig_orthog : ∀ (m : Fin M), P.Cov (ε m) s = 0

/-! ## 3. §2 Identifiability: M=1 Offset, Lemma 1, Theorem 1, Basis Change & Corollary 2 -/

/-- M = 1 identifies private offset `μ_m = E[h_m] = E[ε_m]` relative to `E[s] = 0`. -/
theorem offset_identifiable_M1 {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D_m K : Nat}
    (A_m : Mat D_m K R) (s : Ω → Vec K R) (ε_m : Ω → Vec D_m R) (hs : P.E s = 0) :
    P.E (fun ω => obs A_m (s ω) (ε_m ω)) = P.E ε_m := by
  unfold obs
  rw [P.E_add, P.E_mulVec, hs, Mat.mulVec_zero, Vec.zero_add]

/-- Lemma 1 (off-diagonal): Under (A1), for `i ≠ j`, `Σ_{ij} = A_i Σ_s A_jᵀ` (independent of `μ_i, μ_j, Ψ_i, Ψ_j`). -/
theorem off_diag_annihilation {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {M K : Nat} {D : Fin M → Nat}
    (A : (m : Fin M) → Mat (D m) K R) (s : Ω → Vec K R) (ε : (m : Fin M) → Ω → Vec (D m) R)
    (hA1 : CrossViewOrthogonal P s ε) {i j : Fin M} (hij : i ≠ j) :
    P.Cov (fun ω => obs (A i) (s ω) (ε i ω)) (fun ω => obs (A j) (s ω) (ε j ω)) =
      A i * P.Cov s s * (A j)ᵀ := by
  unfold obs
  rw [P.Cov_add_left, P.Cov_add_right, P.Cov_add_right,
      P.Cov_mulVec_left, P.Cov_mulVec_right,
      P.Cov_mulVec_left, hA1.sig_err_orthog j, Mat.mul_zero,
      P.Cov_mulVec_right, hA1.err_sig_orthog i, Mat.zero_mul,
      hA1.err_orthog i j hij, Mat.add_zero, Mat.zero_add, Mat.add_zero,
      ← Mat.mul_assoc]

/-- Lemma 1 (diagonal): Under (A1), `Σ_{ii} = A_i Σ_s A_iᵀ + Ψ_i`. -/
theorem diag_cov_split {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {M K : Nat} {D : Fin M → Nat}
    (A : (m : Fin M) → Mat (D m) K R) (s : Ω → Vec K R) (ε : (m : Fin M) → Ω → Vec (D m) R)
    (hA1 : CrossViewOrthogonal P s ε) (i : Fin M) :
    P.Cov (fun ω => obs (A i) (s ω) (ε i ω)) (fun ω => obs (A i) (s ω) (ε i ω)) =
      A i * P.Cov s s * (A i)ᵀ + P.Cov (ε i) (ε i) := by
  unfold obs
  rw [P.Cov_add_left, P.Cov_add_right, P.Cov_add_right,
      P.Cov_mulVec_left, P.Cov_mulVec_right,
      P.Cov_mulVec_left, hA1.sig_err_orthog i, Mat.mul_zero,
      P.Cov_mulVec_right, hA1.err_sig_orthog i, Mat.zero_mul,
      Mat.add_zero, Mat.zero_add, ← Mat.mul_assoc]

/-- Core `{1}`-inverse cancellation lemma: `A_bᵀ G A_c = Σ_s⁻¹` for *every* `{1}`-inverse `G` of `Σ_{cb}`. -/
theorem inner_gen_inverse_core_eq_inv {D_b D_c K : Nat} {R : Type u} [CommRing R]
    {A_b : Mat D_b K R} {A_c : Mat D_c K R} {Sigma_s Sigma_s_inv : Mat K K R}
    {L_b : Mat K D_b R} {L_c : Mat K D_c R} {G : Mat D_b D_c R}
    (hLb : Mat.IsLeftInverse L_b A_b) (hLc : Mat.IsLeftInverse L_c A_c)
    (hS : Mat.IsInvertible Sigma_s Sigma_s_inv)
    (hG : Mat.IsInnerGenInverse (A_c * Sigma_s * (A_b)ᵀ) G) :
    (A_b)ᵀ * G * A_c = Sigma_s_inv := by
  unfold Mat.IsInnerGenInverse at hG
  have hLbT : (A_b)ᵀ * (L_b)ᵀ = Mat.eye := Mat.transpose_mul_transpose_of_left_inv hLb
  have hLc_eq : L_c * A_c = Mat.eye := hLc
  have hLeft : (Sigma_s_inv * L_c) * (A_c * Sigma_s * (A_b)ᵀ) = (A_b)ᵀ := by
    calc (Sigma_s_inv * L_c) * (A_c * Sigma_s * (A_b)ᵀ)
        = ((Sigma_s_inv * L_c) * A_c) * Sigma_s * (A_b)ᵀ := by simp only [Mat.mul_assoc]
      _ = (Sigma_s_inv * (L_c * A_c)) * Sigma_s * (A_b)ᵀ := by rw [Mat.mul_assoc Sigma_s_inv L_c A_c]
      _ = (Sigma_s_inv * Sigma_s) * (A_b)ᵀ := by rw [hLc_eq, Mat.mul_eye]
      _ = (A_b)ᵀ := by rw [hS.2, Mat.eye_mul]
  have hRight : (A_c * Sigma_s * (A_b)ᵀ) * ((L_b)ᵀ * Sigma_s_inv) = A_c := by
    calc (A_c * Sigma_s * (A_b)ᵀ) * ((L_b)ᵀ * Sigma_s_inv)
        = A_c * Sigma_s * ((A_b)ᵀ * (L_b)ᵀ) * Sigma_s_inv := by simp only [Mat.mul_assoc]
      _ = A_c * (Sigma_s * Sigma_s_inv) := by rw [hLbT, Mat.mul_eye]; simp only [Mat.mul_assoc]
      _ = A_c := by rw [hS.1, Mat.mul_eye]
  calc (A_b)ᵀ * G * A_c
      = ((Sigma_s_inv * L_c) * (A_c * Sigma_s * (A_b)ᵀ)) * G *
          ((A_c * Sigma_s * (A_b)ᵀ) * ((L_b)ᵀ * Sigma_s_inv)) := by rw [hLeft, hRight]
    _ = (Sigma_s_inv * L_c) * ((A_c * Sigma_s * (A_b)ᵀ) * G * (A_c * Sigma_s * (A_b)ᵀ)) *
          ((L_b)ᵀ * Sigma_s_inv) := by simp only [Mat.mul_assoc]
    _ = (Sigma_s_inv * L_c) * (A_c * Sigma_s * (A_b)ᵀ) * ((L_b)ᵀ * Sigma_s_inv) := by rw [hG]
    _ = (A_b)ᵀ * ((L_b)ᵀ * Sigma_s_inv) := by rw [hLeft]
    _ = ((A_b)ᵀ * (L_b)ᵀ) * Sigma_s_inv := (Mat.mul_assoc _ _ _).symm
    _ = Sigma_s_inv := by rw [hLbT, Mat.eye_mul]

/-- Theorem 1 (Part 1 — Matrix Three-Cornered Hat): recovers `P_a` and `Ψ_a` with NO rank condition on `A_a`. -/
theorem matrix_three_cornered_hat {D_a D_b D_c K : Nat} {R : Type u} [CommRing R]
    (A_a : Mat D_a K R) (A_b : Mat D_b K R) (A_c : Mat D_c K R)
    (Sigma_s Sigma_s_inv : Mat K K R) (Ψ_a : Mat D_a D_a R)
    {L_b : Mat K D_b R} {L_c : Mat K D_c R} (G : Mat D_b D_c R)
    (hLb : Mat.IsLeftInverse L_b A_b) (hLc : Mat.IsLeftInverse L_c A_c)
    (hS : Mat.IsInvertible Sigma_s Sigma_s_inv)
    (hG : Mat.IsInnerGenInverse (A_c * Sigma_s * (A_b)ᵀ) G) :
    let Sigma_ab := A_a * Sigma_s * (A_b)ᵀ
    let Sigma_ca := A_c * Sigma_s * (A_a)ᵀ
    let Sigma_aa := A_a * Sigma_s * (A_a)ᵀ + Ψ_a
    let P_a := Sigma_ab * G * Sigma_ca
    P_a = A_a * Sigma_s * (A_a)ᵀ ∧ Sigma_aa - P_a = Ψ_a := by
  have hCore : (A_b)ᵀ * G * A_c = Sigma_s_inv := inner_gen_inverse_core_eq_inv hLb hLc hS hG
  have hP : (A_a * Sigma_s * (A_b)ᵀ) * G * (A_c * Sigma_s * (A_a)ᵀ) = A_a * Sigma_s * (A_a)ᵀ := by
    calc (A_a * Sigma_s * (A_b)ᵀ) * G * (A_c * Sigma_s * (A_a)ᵀ)
        = A_a * Sigma_s * ((A_b)ᵀ * G * A_c) * Sigma_s * (A_a)ᵀ := by simp only [Mat.mul_assoc]
      _ = A_a * (Sigma_s * Sigma_s_inv) * Sigma_s * (A_a)ᵀ := by rw [hCore]; simp only [Mat.mul_assoc]
      _ = A_a * Sigma_s * (A_a)ᵀ := by rw [hS.1, Mat.mul_eye]
  refine ⟨hP, ?_⟩
  rw [hP]
  exact Mat.add_sub_cancel_left (A_a * Sigma_s * (A_a)ᵀ) Ψ_a

/-- Theorem 1 (Part 2 — Rational Anchor-Row Aligned Lenses & Glasses, Zero Square Roots):
    Given full-rank partners `c, d` of `b` (recovering `P_b = Σ_{bc} G_{dc} Σ_{db}` via Part 1),
    `T := S_b A_b` invertible (`T T⁻¹ = T⁻¹ T = I_K`), and `Σ_s` invertible:
    1. `P_b = A_b Σ_s A_bᵀ` and `Σ̃_s := S_b P_b S_bᵀ` is invertible with `Σ̃_s⁻¹ = (T⁻¹)ᵀ Σ_s⁻¹ T⁻¹`.
    2. Partner `b` lens: `Ã_b := P_b S_bᵀ Σ̃_s⁻¹ = A_b T⁻¹`.
    3. Off-diagonal (`m ≠ b`) lens locking: `Ã_m := Σ_{mb} S_bᵀ Σ̃_s⁻¹ = A_m T⁻¹`.
    4. Arbitrary-rank projection: `L_m (h_m - μ_m) = (L_m Ã_m)(T s) + L_m (ε_m - μ_m)`.
    5. Full-rank glasses (`L_m Ã_m = I_K`): `L_m (h_m - μ_m) = T s + L_m (ε_m - μ_m)`. -/
theorem rational_aligned_lenses_and_glasses {D_m D_b D_c D_d K : Nat} {R : Type u} [CommRing R]
    (A_m : Mat D_m K R) (A_b : Mat D_b K R) (A_c : Mat D_c K R) (A_d : Mat D_d K R)
    {L_c : Mat K D_c R} {L_d : Mat K D_d R} (G_dc : Mat D_c D_d R)
    (S_b : Mat K D_b R) (Sigma_s Sigma_s_inv : Mat K K R) (T_inv : Mat K K R)
    (L_m : Mat K D_m R) (s : Vec K R) (ε_m μ_m : Vec D_m R)
    (hLc : Mat.IsLeftInverse L_c A_c) (hLd : Mat.IsLeftInverse L_d A_d)
    (hSs : Mat.IsInvertible Sigma_s Sigma_s_inv)
    (hG_dc : Mat.IsInnerGenInverse (A_d * Sigma_s * (A_c)ᵀ) G_dc)
    (hT : Mat.IsInvertible (S_b * A_b) T_inv) :
    let P_b := (A_b * Sigma_s * (A_c)ᵀ) * G_dc * (A_d * Sigma_s * (A_b)ᵀ)
    let Sigma_mb := A_m * Sigma_s * (A_b)ᵀ
    let Sigma_tilde := S_b * P_b * (S_b)ᵀ
    let Sigma_tilde_inv := (T_inv)ᵀ * Sigma_s_inv * T_inv
    let A_tilde_b := P_b * (S_b)ᵀ * Sigma_tilde_inv
    let A_tilde_m := Sigma_mb * (S_b)ᵀ * Sigma_tilde_inv
    let s_tilde := Mat.mulVec (S_b * A_b) s
    let h_m := obs A_m s ε_m
    P_b = A_b * Sigma_s * (A_b)ᵀ ∧
    Mat.IsInvertible Sigma_tilde Sigma_tilde_inv ∧
    A_tilde_b = A_b * T_inv ∧
    A_tilde_m = A_m * T_inv ∧
    Mat.mulVec L_m (h_m - μ_m) =
      Mat.mulVec (L_m * A_tilde_m) s_tilde + Mat.mulVec L_m (ε_m - μ_m) ∧
    (Mat.IsLeftInverse L_m A_tilde_m →
      Mat.mulVec L_m (h_m - μ_m) = s_tilde + Mat.mulVec L_m (ε_m - μ_m)) := by
  dsimp only
  have hPb : (A_b * Sigma_s * (A_c)ᵀ) * G_dc * (A_d * Sigma_s * (A_b)ᵀ) =
      A_b * Sigma_s * (A_b)ᵀ :=
    (matrix_three_cornered_hat A_b A_c A_d Sigma_s Sigma_s_inv 0 G_dc hLc hLd hSs hG_dc).1
  rw [hPb]
  let T := S_b * A_b
  have hTT_right : Tᵀ * (T_inv)ᵀ = Mat.eye := by
    rw [← Mat.transpose_mul T_inv T, hT.2, Mat.transpose_eye]
  have hTT_left : (T_inv)ᵀ * Tᵀ = Mat.eye := by
    rw [← Mat.transpose_mul T T_inv, hT.1, Mat.transpose_eye]
  have hAbSb : (A_b)ᵀ * (S_b)ᵀ = Tᵀ := (Mat.transpose_mul S_b A_b).symm
  have hStEq : S_b * (A_b * Sigma_s * (A_b)ᵀ) * (S_b)ᵀ = T * Sigma_s * Tᵀ := by
    unfold T
    rw [Mat.transpose_mul S_b A_b]
    simp only [Mat.mul_assoc]
  have hInv : Mat.IsInvertible (S_b * (A_b * Sigma_s * (A_b)ᵀ) * (S_b)ᵀ) ((T_inv)ᵀ * Sigma_s_inv * T_inv) := by
    rw [hStEq]
    refine ⟨?_, ?_⟩
    · calc (T * Sigma_s * Tᵀ) * ((T_inv)ᵀ * Sigma_s_inv * T_inv)
          = T * Sigma_s * (Tᵀ * (T_inv)ᵀ) * Sigma_s_inv * T_inv := by simp only [Mat.mul_assoc]
        _ = T * (Sigma_s * Sigma_s_inv) * T_inv := by rw [hTT_right, Mat.mul_eye]; simp only [Mat.mul_assoc]
        _ = Mat.eye := by rw [hSs.1, Mat.mul_eye, hT.1]
    · calc ((T_inv)ᵀ * Sigma_s_inv * T_inv) * (T * Sigma_s * Tᵀ)
          = (T_inv)ᵀ * Sigma_s_inv * (T_inv * T) * Sigma_s * Tᵀ := by simp only [Mat.mul_assoc]
        _ = (T_inv)ᵀ * (Sigma_s_inv * Sigma_s) * Tᵀ := by rw [hT.2, Mat.mul_eye]; simp only [Mat.mul_assoc]
        _ = Mat.eye := by rw [hSs.2, Mat.mul_eye, hTT_left]
  have hLock : ∀ {D_x : Nat} (A_x : Mat D_x K R),
      (A_x * Sigma_s * (A_b)ᵀ) * (S_b)ᵀ * ((T_inv)ᵀ * Sigma_s_inv * T_inv) = A_x * T_inv := by
    intro D_x A_x
    calc (A_x * Sigma_s * (A_b)ᵀ) * (S_b)ᵀ * ((T_inv)ᵀ * Sigma_s_inv * T_inv)
        = A_x * Sigma_s * ((A_b)ᵀ * (S_b)ᵀ) * (T_inv)ᵀ * Sigma_s_inv * T_inv := by simp only [Mat.mul_assoc]
      _ = A_x * Sigma_s * (Tᵀ * (T_inv)ᵀ) * Sigma_s_inv * T_inv := by rw [hAbSb]; simp only [Mat.mul_assoc]
      _ = A_x * (Sigma_s * Sigma_s_inv) * T_inv := by rw [hTT_right, Mat.mul_eye]; simp only [Mat.mul_assoc]
      _ = A_x * T_inv := by rw [hSs.1, Mat.mul_eye]
  have hLb := hLock A_b
  have hLm := hLock A_m
  have hShift : obs A_m s ε_m - μ_m = Mat.mulVec (A_m * T_inv) (Mat.mulVec T s) + (ε_m - μ_m) := by
    have hAm : Mat.mulVec (A_m * T_inv) (Mat.mulVec T s) = Mat.mulVec A_m s := by
      rw [Mat.mulVec_mulVec, Mat.mul_assoc A_m T_inv T, hT.2, Mat.mul_eye]
    rw [hAm]
    unfold obs
    funext i
    change (Mat.mulVec A_m s i + ε_m i) - μ_m i = Mat.mulVec A_m s i + (ε_m i - μ_m i)
    rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc]
  have hProj : Mat.mulVec L_m (obs A_m s ε_m - μ_m) =
      Mat.mulVec (L_m * ((A_m * Sigma_s * (A_b)ᵀ) * (S_b)ᵀ * ((T_inv)ᵀ * Sigma_s_inv * T_inv))) (Mat.mulVec T s) +
      Mat.mulVec L_m (ε_m - μ_m) := by
    rw [hLm, hShift, Mat.mulVec_add, Mat.mulVec_mulVec]
  refine ⟨rfl, hInv, hLb, hLm, hProj, ?_⟩
  intro hLeftInv
  rw [hProj, hLeftInv, Mat.eye_mulVec]

/-- Why `m ≠ b` uses `Σ_{mb}` while `m = b` uses `P_b`: applying `· S_bᵀ Σ̃_s⁻¹` to `Σ_{bb} = P_b + Ψ_b`
    injects `Ψ_b S_bᵀ Σ̃_s⁻¹`. -/
theorem self_block_lens_bias {D_b K : Nat} {R : Type u} [CommRing R]
    (P_b Ψ_b : Mat D_b D_b R) (S_b : Mat K D_b R) (Sigma_tilde_inv : Mat K K R) :
    (P_b + Ψ_b) * (S_b)ᵀ * Sigma_tilde_inv =
      P_b * (S_b)ᵀ * Sigma_tilde_inv + Ψ_b * (S_b)ᵀ * Sigma_tilde_inv := by
  rw [Mat.add_mul, Mat.add_mul]

/-- Rational full-column-rank Gram left inverse (`(Aᵀ A)⁻¹ Aᵀ`, zero square roots):
    Whenever `Aᵀ A` is invertible with inverse `G_inv`, `L := G_inv * Aᵀ` satisfies `L A = I_K`. -/
theorem full_rank_gram_left_inverse {D K : Nat} {R : Type u} [CommRing R]
    (A : Mat D K R) (G_inv : Mat K K R)
    (hG : Mat.IsInvertible (Aᵀ * A) G_inv) :
    Mat.IsLeftInverse (G_inv * Aᵀ) A := by
  unfold Mat.IsLeftInverse
  rw [Mat.mul_assoc, hG.2]

/-- Every `{1}`-generalised inverse `G_F` of `F_O` (`F_O G_F F_O = F_O`) satisfies `F_O G_F b = b`
    on any vector `b = F_O u` in the column space of `F_O`. -/
theorem inner_gen_inverse_proj_col {K : Nat} {R : Type u} [CommRing R]
    (F_O G_F : Mat K K R) (u : Vec K R)
    (hG : Mat.IsInnerGenInverse F_O G_F) :
    Mat.mulVec (F_O * G_F) (Mat.mulVec F_O u) = Mat.mulVec F_O u := by
  rw [Mat.mulVec_mulVec, hG]

/-- Corollary 1: Any invertible basis change `T` (`T T⁻¹ = T⁻¹ T = I_K`) and origin shift `c`
    cancels identically in Equation (1) (`(A_m T⁻¹)(T s - c) + (ε_m + A_m T⁻¹ c) = A_m s + ε_m`),
    preserves `(A1)` cross-view error orthogonality, maps `Cov(s) ↦ T Cov(s) Tᵀ`,
    and leaves `(P_m, Ψ_m)` invariant. -/
theorem coordinate_change_invariance {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {M K : Nat} {D : Fin M → Nat}
    (A : (m : Fin M) → Mat (D m) K R) (T T_inv : Mat K K R) (c : Vec K R)
    (s : Ω → Vec K R) (ε : (m : Fin M) → Ω → Vec (D m) R)
    (hT : Mat.IsInvertible T T_inv) (hA1 : CrossViewOrthogonal P s ε) :
    let s' := fun ω => Mat.mulVec T (s ω) - c
    let A' := fun m => A m * T_inv
    let ε' := fun m ω => ε m ω + Mat.mulVec (A m * T_inv) c
    (∀ m ω, obs (A' m) (s' ω) (ε' m ω) = obs (A m) (s ω) (ε m ω)) ∧
    CrossViewOrthogonal P s' ε' ∧
    P.Cov s' s' = T * P.Cov s s * Tᵀ ∧
    (∀ m, P.Cov (ε' m) (ε' m) = P.Cov (ε m) (ε m)) ∧
    (∀ m, A' m * P.Cov s' s' * (A' m)ᵀ = A m * P.Cov s s * (A m)ᵀ) := by
  dsimp only
  have hsShift : (fun ω => Mat.mulVec T (s ω) - c) = (fun ω => Mat.mulVec T (s ω) + Vec.neg c) := by
    funext ω i; exact CommRing.sub_eq_add_neg _ _
  have hCovS' : P.Cov (fun ω => Mat.mulVec T (s ω) - c) (fun ω => Mat.mulVec T (s ω) - c) =
      T * P.Cov s s * Tᵀ := by
    rw [hsShift, P.Cov_shift_left, P.Cov_shift_right, P.Cov_mulVec_left, P.Cov_mulVec_right, ← Mat.mul_assoc]
  have hTT : Tᵀ * (T_inv)ᵀ = Mat.eye := by
    rw [← Mat.transpose_mul T_inv T, hT.2, Mat.transpose_eye]
  refine ⟨?_, ?_, hCovS', ?_, ?_⟩
  · intro m ω
    unfold obs
    rw [Mat.mulVec_sub, Mat.mulVec_mulVec, Mat.mul_assoc, hT.2, Mat.mul_eye]
    funext i
    change (Mat.mulVec (A m) (s ω) i - Mat.mulVec (A m * T_inv) c i) +
        (ε m ω i + Mat.mulVec (A m * T_inv) c i) = Mat.mulVec (A m) (s ω) i + ε m ω i
    calc (Mat.mulVec (A m) (s ω) i - Mat.mulVec (A m * T_inv) c i) +
          (ε m ω i + Mat.mulVec (A m * T_inv) c i)
        = (Mat.mulVec (A m) (s ω) i - Mat.mulVec (A m * T_inv) c i) +
            (Mat.mulVec (A m * T_inv) c i + ε m ω i) := by rw [CommRing.add_comm (ε m ω i)]
      _ = ((Mat.mulVec (A m) (s ω) i - Mat.mulVec (A m * T_inv) c i) +
            Mat.mulVec (A m * T_inv) c i) + ε m ω i := (CommRing.add_assoc _ _ _).symm
      _ = Mat.mulVec (A m) (s ω) i + ε m ω i := by rw [RingLemmas.sub_add_cancel]
  · refine ⟨?_, ?_, ?_⟩
    · intro i j hij
      rw [P.Cov_shift_left, P.Cov_shift_right]; exact hA1.err_orthog i j hij
    · intro m
      rw [hsShift, P.Cov_shift_left, P.Cov_shift_right, P.Cov_mulVec_left, hA1.sig_err_orthog m, Mat.mul_zero]
    · intro m
      rw [hsShift, P.Cov_shift_left, P.Cov_shift_right, P.Cov_mulVec_right, hA1.err_sig_orthog m, Mat.zero_mul]
  · intro m
    rw [P.Cov_shift_left, P.Cov_shift_right]
  · intro m
    rw [hCovS', Mat.transpose_mul (A m) T_inv]
    calc (A m * T_inv) * (T * P.Cov s s * Tᵀ) * ((T_inv)ᵀ * (A m)ᵀ)
        = A m * (T_inv * T) * P.Cov s s * (Tᵀ * (T_inv)ᵀ) * (A m)ᵀ := by simp only [Mat.mul_assoc]
      _ = A m * P.Cov s s * (A m)ᵀ := by rw [hT.2, hTT, Mat.mul_eye, Mat.mul_eye]

/-- Corollary 2 (Over-identification): Every full-rank partner pair `(b_1, c_1)` and `(b_2, c_2)` predicts identical `P_a`. -/
theorem over_identification {D_a D_b1 D_c1 D_b2 D_c2 K : Nat} {R : Type u} [CommRing R]
    (A_a : Mat D_a K R)
    (A_b1 : Mat D_b1 K R) (A_c1 : Mat D_c1 K R)
    (A_b2 : Mat D_b2 K R) (A_c2 : Mat D_c2 K R)
    (Sigma_s Sigma_s_inv : Mat K K R)
    {L_b1 : Mat K D_b1 R} {L_c1 : Mat K D_c1 R}
    {L_b2 : Mat K D_b2 R} {L_c2 : Mat K D_c2 R}
    (G1 : Mat D_b1 D_c1 R) (G2 : Mat D_b2 D_c2 R)
    (hLb1 : Mat.IsLeftInverse L_b1 A_b1) (hLc1 : Mat.IsLeftInverse L_c1 A_c1)
    (hLb2 : Mat.IsLeftInverse L_b2 A_b2) (hLc2 : Mat.IsLeftInverse L_c2 A_c2)
    (hS : Mat.IsInvertible Sigma_s Sigma_s_inv)
    (hG1 : Mat.IsInnerGenInverse (A_c1 * Sigma_s * (A_b1)ᵀ) G1)
    (hG2 : Mat.IsInnerGenInverse (A_c2 * Sigma_s * (A_b2)ᵀ) G2) :
    (A_a * Sigma_s * (A_b1)ᵀ) * G1 * (A_c1 * Sigma_s * (A_a)ᵀ) =
    (A_a * Sigma_s * (A_b2)ᵀ) * G2 * (A_c2 * Sigma_s * (A_a)ᵀ) := by
  have h1 := (matrix_three_cornered_hat A_a A_b1 A_c1 Sigma_s Sigma_s_inv 0 G1 hLb1 hLc1 hS hG1).1
  have h2 := (matrix_three_cornered_hat A_a A_b2 A_c2 Sigma_s Sigma_s_inv 0 G2 hLb2 hLc2 hS hG2).1
  rw [h1, h2]

/-- Corollary 2 (Why baseline spread tests (A1)–(A2) rather than (A3)):
    Even when `Σ_s = U Λ Uᵀ` has rank `K' < K` (`Λ` invertible on `R^{K'}`), every full-rank partner pair
    still yields the exact same `P_a = A_a Σ_s A_aᵀ` (zero baseline spread). -/
theorem singular_signal_zero_baseline_spread {D_a D_b D_c K K' : Nat} {R : Type u} [CommRing R]
    (A_a : Mat D_a K R) (A_b : Mat D_b K R) (A_c : Mat D_c K R)
    (U : Mat K K' R) (Λ Λ_inv : Mat K' K' R)
    {L_bU : Mat K' D_b R} {L_cU : Mat K' D_c R} (G : Mat D_b D_c R)
    (hLbU : Mat.IsLeftInverse L_bU (A_b * U)) (hLcU : Mat.IsLeftInverse L_cU (A_c * U))
    (hΛ : Mat.IsInvertible Λ Λ_inv)
    (hG : Mat.IsInnerGenInverse (A_c * (U * Λ * Uᵀ) * (A_b)ᵀ) G) :
    (A_a * (U * Λ * Uᵀ) * (A_b)ᵀ) * G * (A_c * (U * Λ * Uᵀ) * (A_a)ᵀ) =
      A_a * (U * Λ * Uᵀ) * (A_a)ᵀ := by
  have hRew : ∀ {D1 D2 : Nat} (X : Mat D1 K R) (Y : Mat D2 K R),
      X * (U * Λ * Uᵀ) * Yᵀ = (X * U) * Λ * (Y * U)ᵀ := by
    intro D1 D2 X Y
    rw [Mat.transpose_mul Y U]
    simp only [Mat.mul_assoc]
  rw [hRew A_c A_b] at hG
  rw [hRew A_a A_b, hRew A_c A_a, hRew A_a A_a]
  exact (matrix_three_cornered_hat (A_a * U) (A_b * U) (A_c * U) Λ Λ_inv 0 G hLbU hLcU hΛ hG).1

/-! ## 4. §3 Precision Fusion, Regime–Conflict Split, Single-View Deployment & Target Readout -/

def fusionPrecision {M K : Nat} {D : Fin M → Nat} {R : Type u} [CommRing R]
    (Λ₀ : Mat K K R) (A : (m : Fin M) → Mat (D m) K R) (W : (m : Fin M) → Mat (D m) (D m) R) : Mat K K R :=
  Λ₀ + (fun i j => finSum (fun m => ((A m)ᵀ * W m * A m) i j))

def fusionRHS {M K : Nat} {D : Fin M → Nat} {R : Type u} [CommRing R]
    (A : (m : Fin M) → Mat (D m) K R) (W : (m : Fin M) → Mat (D m) (D m) R)
    (h μ : (m : Fin M) → Vec (D m) R) : Vec K R :=
  fun i => finSum (fun m => Mat.mulVec ((A m)ᵀ * W m) (h m - μ m) i)

def fusionObjective {M K : Nat} {D : Fin M → Nat} {R : Type u} [CommRing R]
    (Λ₀ : Mat K K R) (A : (m : Fin M) → Mat (D m) K R) (W : (m : Fin M) → Mat (D m) (D m) R)
    (h μ : (m : Fin M) → Vec (D m) R) (s : Vec K R) : R :=
  Mat.quadForm Λ₀ s + finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s))

theorem mulVec_fusionPrecision {M K : Nat} {D : Fin M → Nat} {R : Type u} [CommRing R]
    (Λ₀ : Mat K K R) (A : (m : Fin M) → Mat (D m) K R) (W : (m : Fin M) → Mat (D m) (D m) R) (x : Vec K R) :
    Mat.mulVec (fusionPrecision Λ₀ A W) x =
      Mat.mulVec Λ₀ x + (fun i => finSum (fun m => Mat.mulVec ((A m)ᵀ * W m * A m) x i)) := by
  unfold fusionPrecision
  rw [Mat.add_mulVec]
  have hS : Mat.mulVec (fun i j => finSum (fun m => ((A m)ᵀ * W m * A m) i j)) x =
      (fun i => finSum (fun m => Mat.mulVec ((A m)ᵀ * W m * A m) x i)) := by
    funext i
    change finSum (fun j => finSum (fun m => ((A m)ᵀ * W m * A m) i j) * x j) =
      finSum (fun m => finSum (fun j => ((A m)ᵀ * W m * A m) i j * x j))
    have h1 : (fun j => finSum (fun m => ((A m)ᵀ * W m * A m) i j) * x j) =
        (fun j => finSum (fun m => ((A m)ᵀ * W m * A m) i j * x j)) := by
      funext j; exact finSum_mul _ (x j)
    rw [h1, finSum_comm]
  rw [hS]

/-- Equation (4) & (5): Exact completion of squares `J(s) = Δ²(h_O) + (s - ŝ_O)ᵀ Λ_O (s - ŝ_O)`. -/
theorem fusion_completion_of_squares {M K : Nat} {D : Fin M → Nat} {R : Type u} [CommRing R]
    {Λ₀ : Mat K K R} (A : (m : Fin M) → Mat (D m) K R) {W : (m : Fin M) → Mat (D m) (D m) R}
    (h μ : (m : Fin M) → Vec (D m) R) (s_hat s : Vec K R)
    (hΛ₀ : Mat.IsSymm Λ₀) (hW : ∀ m, Mat.IsSymm (W m))
    (hNormal : Mat.mulVec (fusionPrecision Λ₀ A W) s_hat = fusionRHS A W h μ) :
    fusionObjective Λ₀ A W h μ s =
      fusionObjective Λ₀ A W h μ s_hat + Mat.quadForm (fusionPrecision Λ₀ A W) (s - s_hat) := by
  let δ := s - s_hat
  have hs : s = s_hat + δ := by
    funext i
    change s i = s_hat i + (s i - s_hat i)
    rw [CommRing.add_comm (s_hat i), RingLemmas.sub_add_cancel]
  have hLHS_eq : fusionObjective Λ₀ A W h μ s = fusionObjective Λ₀ A W h μ (s_hat + δ) := by
    rw [← hs]
  rw [hLHS_eq]
  unfold fusionObjective
  have hTerm0 := Mat.quadForm_add hΛ₀ s_hat δ
  have hEach : ∀ m, Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) (s_hat + δ)) =
      Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_hat) -
      (Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat)) +
       Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat))) +
      Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m * A m) δ) := by
    intro m
    let r_m := h m - μ m - Mat.mulVec (A m) s_hat
    let u_m := Mat.mulVec (A m) δ
    have hSplit : h m - μ m - Mat.mulVec (A m) (s_hat + δ) = r_m + Vec.neg u_m := by
      rw [Mat.mulVec_add]
      funext i
      let x := h m i - μ m i
      let b := Mat.mulVec (A m) s_hat i
      let c := Mat.mulVec (A m) δ i
      change x - (b + c) = (x - b) + (- c)
      rw [CommRing.sub_eq_add_neg x (b + c), RingLemmas.neg_add_distrib b c,
          ← CommRing.add_assoc x (-b) (-c), ← CommRing.sub_eq_add_neg x b]
    rw [hSplit, Mat.quadForm_add (hW m) r_m (Vec.neg u_m)]
    have hNegCross : Vec.dot r_m (Mat.mulVec (W m) (Vec.neg u_m)) =
        - Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) r_m) := by
      have h1 : Mat.mulVec (W m) (Vec.neg u_m) = Vec.neg (Mat.mulVec (W m) u_m) := by
        funext i
        change finSum (fun j => W m i j * (- u_m j)) = - finSum (fun j => W m i j * u_m j)
        have hj : (fun j => W m i j * (- u_m j)) = (fun j => - (W m i j * u_m j)) := by
          funext j; exact RingLemmas.mul_neg (W m i j) (u_m j)
        rw [hj, finSum_neg]
      have h2 : Vec.dot r_m (Vec.neg (Mat.mulVec (W m) u_m)) = - Vec.dot r_m (Mat.mulVec (W m) u_m) := by
        unfold Vec.dot Vec.neg
        have hj : (fun i => r_m i * (- Mat.mulVec (W m) u_m i)) =
            (fun i => - (r_m i * Mat.mulVec (W m) u_m i)) := by
          funext i; exact RingLemmas.mul_neg (r_m i) _
        rw [hj, finSum_neg]
      have h3 : Vec.dot r_m (Mat.mulVec (W m) u_m) = Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) r_m) := by
        calc Vec.dot r_m (Mat.mulVec (W m) (Mat.mulVec (A m) δ))
            = Vec.dot (Mat.mulVec (A m) δ) (Mat.mulVec (W m) r_m) :=
                Mat.quadForm_symm_cross (hW m) r_m (Mat.mulVec (A m) δ)
          _ = Vec.dot (Mat.mulVec (W m) r_m) (Mat.mulVec (A m) δ) := Vec.dot_comm _ _
          _ = Vec.dot (Mat.mulVec ((A m)ᵀ) (Mat.mulVec (W m) r_m)) δ := Mat.dot_mulVec _ (A m) δ
          _ = Vec.dot (Mat.mulVec ((A m)ᵀ * W m) r_m) δ := by rw [Mat.mulVec_mulVec]
          _ = Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) r_m) := Vec.dot_comm _ δ
      rw [h1, h2, h3]
    have hQuadNeg : Mat.quadForm (W m) (Vec.neg u_m) = Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m * A m) δ) := by
      have h1 : (fun i => (- u_m i) * finSum (fun j => W m i j * (- u_m j))) =
          (fun i => u_m i * finSum (fun j => W m i j * u_m j)) := by
        funext i
        have hj : (fun j => W m i j * (- u_m j)) = (fun j => - (W m i j * u_m j)) := by
          funext j; exact RingLemmas.mul_neg (W m i j) (u_m j)
        rw [hj, finSum_neg, RingLemmas.neg_mul_neg]
      change finSum (fun i => (- u_m i) * finSum (fun j => W m i j * (- u_m j))) = _
      rw [h1]
      change Vec.dot (Mat.mulVec (A m) δ) (Mat.mulVec (W m) (Mat.mulVec (A m) δ)) = _
      calc Vec.dot (Mat.mulVec (A m) δ) (Mat.mulVec (W m) (Mat.mulVec (A m) δ))
          = Vec.dot (Mat.mulVec (W m) (Mat.mulVec (A m) δ)) (Mat.mulVec (A m) δ) := Vec.dot_comm _ _
        _ = Vec.dot (Mat.mulVec ((A m)ᵀ) (Mat.mulVec (W m) (Mat.mulVec (A m) δ))) δ :=
              Mat.dot_mulVec (Mat.mulVec (W m) (Mat.mulVec (A m) δ)) (A m) δ
        _ = Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m * A m) δ) := by
              rw [Mat.mulVec_mulVec, Mat.mulVec_mulVec, Mat.mul_assoc, Vec.dot_comm]
    rw [hNegCross, hQuadNeg, ← RingLemmas.neg_add_distrib, ← CommRing.sub_eq_add_neg]
  have hSumEach : (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) (s_hat + δ))) =
      (fun m => (Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_hat) -
        (Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat)) +
         Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat)))) +
        Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m * A m) δ)) := by
    funext m; exact hEach m
  rw [hTerm0, hSumEach, finSum_add, finSum_sub, finSum_add]
  have hCrossZero : Vec.dot s_hat (Mat.mulVec Λ₀ δ) =
      finSum (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat))) := by
    have hSym0 : Vec.dot s_hat (Mat.mulVec Λ₀ δ) = Vec.dot δ (Mat.mulVec Λ₀ s_hat) :=
      Mat.quadForm_symm_cross hΛ₀ s_hat δ
    have hDotSum : ∀ (f : Fin M → Vec K R),
        finSum (fun m => Vec.dot δ (f m)) = Vec.dot δ (fun i => finSum (fun m => f m i)) := by
      intro f
      unfold Vec.dot
      rw [finSum_comm]
      have hi : (fun i => finSum (fun m => δ i * f m i)) = (fun i => δ i * finSum (fun m => f m i)) := by
        funext i; exact (mul_finSum (δ i) _).symm
      rw [hi]
    have hSplitM : (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat))) =
        (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m)) -
                  Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m * A m) s_hat)) := by
      funext m
      rw [Mat.mulVec_sub, Vec.dot_sub_right, Mat.mulVec_mulVec]
    rw [hSplitM, finSum_sub, hDotSum, hDotSum]
    change Vec.dot s_hat (Mat.mulVec Λ₀ δ) =
      Vec.dot δ (fusionRHS A W h μ) - Vec.dot δ (fun i => finSum (fun m => Mat.mulVec ((A m)ᵀ * W m * A m) s_hat i))
    rw [← hNormal, mulVec_fusionPrecision, Vec.dot_add_right, RingLemmas.add_sub_cancel, hSym0]
  have hQuadFusion : Mat.quadForm (fusionPrecision Λ₀ A W) δ =
      Mat.quadForm Λ₀ δ + finSum (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m * A m) δ)) := by
    unfold Mat.quadForm
    rw [mulVec_fusionPrecision, Vec.dot_add_right]
    have hDotSum : finSum (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m * A m) δ)) =
        Vec.dot δ (fun i => finSum (fun m => Mat.mulVec ((A m)ᵀ * W m * A m) δ i)) := by
      unfold Vec.dot
      rw [finSum_comm]
      have hi : (fun i => finSum (fun m => δ i * Mat.mulVec ((A m)ᵀ * W m * A m) δ i)) =
          (fun i => δ i * finSum (fun m => Mat.mulVec ((A m)ᵀ * W m * A m) δ i)) := by
        funext i; exact (mul_finSum (δ i) _).symm
      rw [hi]
    rw [hDotSum]
  change (Mat.quadForm Λ₀ s_hat +
      (Vec.dot s_hat (Mat.mulVec Λ₀ δ) + Vec.dot s_hat (Mat.mulVec Λ₀ δ)) + Mat.quadForm Λ₀ δ) +
      ((finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_hat)) -
        (finSum (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat))) +
         finSum (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat))))) +
       finSum (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m * A m) δ))) =
    (Mat.quadForm Λ₀ s_hat + finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_hat))) +
      Mat.quadForm (fusionPrecision Λ₀ A W) δ
  rw [hCrossZero, hQuadFusion]
  let A0 := Mat.quadForm Λ₀ s_hat
  let B0 := finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_hat))
  let C0 := finSum (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat))) +
            finSum (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m) (h m - μ m - Mat.mulVec (A m) s_hat)))
  let D0 := Mat.quadForm Λ₀ δ
  let E0 := finSum (fun m => Vec.dot δ (Mat.mulVec ((A m)ᵀ * W m * A m) δ))
  change ((A0 + C0) + D0) + ((B0 - C0) + E0) = (A0 + B0) + (D0 + E0)
  calc ((A0 + C0) + D0) + ((B0 - C0) + E0)
      = ((A0 + C0) + (B0 - C0)) + (D0 + E0) := RingLemmas.add_four (A0 + C0) D0 (B0 - C0) E0
    _ = (A0 + (C0 + (B0 - C0))) + (D0 + E0) := by rw [CommRing.add_assoc A0 C0 (B0 - C0)]
    _ = (A0 + ((B0 - C0) + C0)) + (D0 + E0) := by rw [CommRing.add_comm C0 (B0 - C0)]
    _ = (A0 + B0) + (D0 + E0) := by rw [RingLemmas.sub_add_cancel B0 C0]

/-- Strict global optimality of the precision-weighted fusion estimator `ŝ_O` (Eq. 4). -/
theorem fusion_unique_minimizer {M K : Nat} {D : Fin M → Nat} {R : Type u} [LinearOrderedCommRing R]
    {Λ₀ : Mat K K R} (A : (m : Fin M) → Mat (D m) K R) {W : (m : Fin M) → Mat (D m) (D m) R}
    (h μ : (m : Fin M) → Vec (D m) R) (s_hat s : Vec K R)
    (hΛ₀ : Mat.IsSymm Λ₀) (hW : ∀ m, Mat.IsSymm (W m))
    (hNormal : Mat.mulVec (fusionPrecision Λ₀ A W) s_hat = fusionRHS A W h μ)
    (hPD : Mat.IsPD (fusionPrecision Λ₀ A W)) (hne : s ≠ s_hat) :
    fusionObjective Λ₀ A W h μ s_hat < fusionObjective Λ₀ A W h μ s := by
  rw [fusion_completion_of_squares A h μ s_hat s hΛ₀ hW hNormal]
  exact OrderLemmas.add_lt_of_pos_right _ (hPD (s - s_hat) (Vec.sub_ne_zero_of_ne hne))

/-- Missing coordinates: Coordinate restriction `E_J : Mat d_obs D_m R` onto observed indices
    `ι : Fin d_obs → Fin D_m` makes zero-padded precision `W_pad = E_Jᵀ W_JJ E_J` on `R^{D_m}`
    identically equal to restricting directly to the observed subvector on `R^{d_obs}`. -/
def obsSelector {d_obs D_m : Nat} {R : Type u} [CommRing R] (ι : Fin d_obs → Fin D_m) : Mat d_obs D_m R :=
  fun r j => if (ι r).1 = j.1 then 1 else 0

theorem missing_coord_zero_pad_equiv {d_obs D_m K : Nat} {R : Type u} [CommRing R]
    (ι : Fin d_obs → Fin D_m) (A_m : Mat D_m K R) (W_JJ : Mat d_obs d_obs R) (v : Vec D_m R) :
    let E_J := obsSelector (R := R) ι
    let W_pad := (E_J)ᵀ * W_JJ * E_J
    let A_J : Mat d_obs K R := fun r k => A_m (ι r) k
    let v_J : Vec d_obs R := fun r => v (ι r)
    Mat.mulVec E_J v = v_J ∧
    E_J * A_m = A_J ∧
    (A_m)ᵀ * W_pad * A_m = (A_J)ᵀ * W_JJ * A_J ∧
    Mat.mulVec ((A_m)ᵀ * W_pad) v = Mat.mulVec ((A_J)ᵀ * W_JJ) v_J ∧
    Mat.quadForm W_pad v = Mat.quadForm W_JJ v_J := by
  dsimp only
  let E_J := obsSelector (R := R) ι
  have hVec : Mat.mulVec E_J v = (fun r => v (ι r)) := by
    funext r
    change finSum (fun j => (if (ι r).1 = j.1 then (1 : R) else 0) * v j) = v (ι r)
    have h : (fun j : Fin D_m => (if (ι r).1 = j.1 then (1 : R) else 0) * v j) =
        (fun j : Fin D_m => if (ι r).1 = j.1 then v j else 0) := by
      funext j
      cases Nat.decEq (ι r).1 j.1 with
      | isTrue heq => rw [ite_true_eq heq, ite_true_eq heq, CommRing.one_mul]
      | isFalse hne => rw [ite_false_eq hne, ite_false_eq hne, RingLemmas.zero_mul]
    rw [h, finSum_ite_eq]
  have hMat : E_J * A_m = (fun r k => A_m (ι r) k) := by
    funext r k
    change finSum (fun j => (if (ι r).1 = j.1 then (1 : R) else 0) * A_m j k) = A_m (ι r) k
    have h : (fun j : Fin D_m => (if (ι r).1 = j.1 then (1 : R) else 0) * A_m j k) =
        (fun j : Fin D_m => if (ι r).1 = j.1 then A_m j k else 0) := by
      funext j
      cases Nat.decEq (ι r).1 j.1 with
      | isTrue heq => rw [ite_true_eq heq, ite_true_eq heq, CommRing.one_mul]
      | isFalse hne => rw [ite_false_eq hne, ite_false_eq hne, RingLemmas.zero_mul]
    rw [h, finSum_ite_eq]
  have hFish : (A_m)ᵀ * ((E_J)ᵀ * W_JJ * E_J) * A_m =
      (E_J * A_m)ᵀ * W_JJ * (E_J * A_m) := by
    rw [Mat.transpose_mul E_J A_m]
    simp only [Mat.mul_assoc]
  have hRHS : Mat.mulVec ((A_m)ᵀ * ((E_J)ᵀ * W_JJ * E_J)) v =
      Mat.mulVec ((E_J * A_m)ᵀ * W_JJ) (Mat.mulVec E_J v) := by
    rw [Mat.transpose_mul E_J A_m, Mat.mulVec_mulVec]
    simp only [Mat.mul_assoc]
  have hQF : Mat.quadForm ((E_J)ᵀ * W_JJ * E_J) v = Mat.quadForm W_JJ (Mat.mulVec E_J v) := by
    unfold Mat.quadForm
    rw [Mat.mul_assoc (E_J)ᵀ W_JJ E_J, ← Mat.mulVec_mulVec (E_J)ᵀ (W_JJ * E_J) v,
        ← Mat.mulVec_mulVec W_JJ E_J v, Mat.dot_mulVec v (E_J)ᵀ _, Mat.transpose_transpose]
  refine ⟨hVec, hMat, ?_, ?_, ?_⟩
  · rw [hFish, hMat]
  · rw [hRHS, hMat, hVec]
  · rw [hQF, hVec]

/-- Equation (5): Exact additive split of `Δ²(h_O)` into shared-subspace regime form + cross-view
    conflict form, valid for *every* `F_O = Λ_O - Λ₀` via any `{1}`-inverse `G_F` of `F_O` (`F_O G_F b = b`),
    with both summands invariant to the choice of `{1}`-inverse `G_F`. -/
theorem delta_sq_regime_conflict_split {M K : Nat} {D : Fin M → Nat} {R : Type u} [CommRing R]
    {Λ₀ : Mat K K R} (A : (m : Fin M) → Mat (D m) K R) {W : (m : Fin M) → Mat (D m) (D m) R}
    (h μ : (m : Fin M) → Vec (D m) R)
    (Λ_inv G_F : Mat K K R)
    (hΛ₀ : Mat.IsSymm Λ₀) (hW : ∀ m, Mat.IsSymm (W m))
    (hΛ_inv : Mat.IsInvertible (fusionPrecision Λ₀ A W) Λ_inv)
    (hF_symm : Mat.IsSymm (fusionPrecision 0 A W))
    (hProj : Mat.mulVec (fusionPrecision 0 A W * G_F) (fusionRHS A W h μ) = fusionRHS A W h μ) :
    let F_O := fusionPrecision 0 A W
    let b   := fusionRHS A W h μ
    let s_hat   := Mat.mulVec Λ_inv b
    let s_tilde := Mat.mulVec G_F b
    let regime   := Mat.quadForm (F_O - F_O * Λ_inv * F_O) s_tilde
    let conflict := finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_tilde))
    fusionObjective Λ₀ A W h μ s_hat = regime + conflict ∧
    (∀ G_F' : Mat K K R, Mat.mulVec (F_O * G_F') b = b →
      let s_tilde' := Mat.mulVec G_F' b
      Mat.quadForm (F_O - F_O * Λ_inv * F_O) s_tilde' = regime ∧
      finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_tilde')) = conflict) := by
  dsimp only
  let Λ_O := fusionPrecision Λ₀ A W
  let F_O := fusionPrecision 0 A W
  let b   := fusionRHS A W h μ
  let s_hat   := Mat.mulVec Λ_inv b
  let s_tilde := Mat.mulVec G_F b
  have hNormal : Mat.mulVec Λ_O s_hat = b := by
    unfold s_hat
    rw [Mat.mulVec_mulVec, hΛ_inv.1, Mat.eye_mulVec]
  have hAtZero := fusion_completion_of_squares A h μ s_hat 0 hΛ₀ hW hNormal
  have hObj0 : fusionObjective Λ₀ A W h μ 0 = finSum (fun m => Mat.quadForm (W m) (h m - μ m)) := by
    change Mat.quadForm Λ₀ (0 : Vec K R) +
        finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) (0 : Vec K R))) =
      finSum (fun m => Mat.quadForm (W m) (h m - μ m))
    have hq0 : Mat.quadForm Λ₀ (0 : Vec K R) = 0 := Vec.dot_zero_left _
    have hm0 : (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) (0 : Vec K R))) =
        (fun m => Mat.quadForm (W m) (h m - μ m)) := by
      funext m; rw [Mat.mulVec_zero, Vec.sub_zero]
    rw [hq0, hm0, CommRing.zero_add]
  have hNegShat : Mat.quadForm Λ_O ((0 : Vec K R) - s_hat) = Vec.dot b s_hat := by
    unfold Mat.quadForm
    have hneg : ((0 : Vec K R) - s_hat) = Vec.neg s_hat := by
      funext i
      change (0 : R) - s_hat i = - s_hat i
      rw [CommRing.sub_eq_add_neg, CommRing.zero_add]
    have hmv : Mat.mulVec Λ_O (Vec.neg s_hat) = Vec.neg b := by
      have h1 : Mat.mulVec Λ_O (Vec.neg s_hat) = Vec.neg (Mat.mulVec Λ_O s_hat) := by
        funext i
        change finSum (fun j => Λ_O i j * (- s_hat j)) = - finSum (fun j => Λ_O i j * s_hat j)
        have hj : (fun j => Λ_O i j * (- s_hat j)) = (fun j => - (Λ_O i j * s_hat j)) := by
          funext j; exact RingLemmas.mul_neg (Λ_O i j) (s_hat j)
        rw [hj, finSum_neg]
      rw [h1, hNormal]
    rw [hneg, hmv]
    unfold Vec.dot Vec.neg
    have hi : (fun i => (- s_hat i) * (- b i)) = (fun i => b i * s_hat i) := by
      funext i; rw [RingLemmas.neg_mul_neg, CommRing.mul_comm]
    rw [hi]
  have hZeroSymm : Mat.IsSymm (0 : Mat K K R) := rfl
  have hObj0F : fusionObjective 0 A W h μ 0 = finSum (fun m => Mat.quadForm (W m) (h m - μ m)) := by
    change Mat.quadForm (0 : Mat K K R) (0 : Vec K R) +
        finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) (0 : Vec K R))) =
      finSum (fun m => Mat.quadForm (W m) (h m - μ m))
    have hq0 : Mat.quadForm (0 : Mat K K R) (0 : Vec K R) = 0 := Vec.dot_zero_left _
    have hm0 : (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) (0 : Vec K R))) =
        (fun m => Mat.quadForm (W m) (h m - μ m)) := by
      funext m; rw [Mat.mulVec_zero, Vec.sub_zero]
    rw [hq0, hm0, CommRing.zero_add]
  have hForAny : ∀ (s_t : Vec K R), Mat.mulVec F_O s_t = b →
      Mat.quadForm (F_O - F_O * Λ_inv * F_O) s_t = Vec.dot b s_t - Vec.dot b s_hat ∧
      finSum (fun m => Mat.quadForm (W m) (h m - μ m)) =
        finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_t)) + Vec.dot b s_t := by
    intro s_t hNF
    have hAtZeroFt := fusion_completion_of_squares (Λ₀ := 0) A h μ s_t 0 hZeroSymm hW hNF
    have hObjTildeFt : fusionObjective 0 A W h μ s_t =
        finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_t)) := by
      change Vec.dot s_t (Mat.mulVec (0 : Mat K K R) s_t) + _ = _
      rw [Mat.zero_mulVec, Vec.dot_zero_right, CommRing.zero_add]
    have hNegSt : Mat.quadForm F_O ((0 : Vec K R) - s_t) = Vec.dot b s_t := by
      unfold Mat.quadForm
      have hneg : ((0 : Vec K R) - s_t) = Vec.neg s_t := by
        funext i
        change (0 : R) - s_t i = - s_t i
        rw [CommRing.sub_eq_add_neg, CommRing.zero_add]
      have hmv : Mat.mulVec F_O (Vec.neg s_t) = Vec.neg b := by
        have h1 : Mat.mulVec F_O (Vec.neg s_t) = Vec.neg (Mat.mulVec F_O s_t) := by
          funext i
          change finSum (fun j => F_O i j * (- s_t j)) = - finSum (fun j => F_O i j * s_t j)
          have hj : (fun j => F_O i j * (- s_t j)) = (fun j => - (F_O i j * s_t j)) := by
            funext j; exact RingLemmas.mul_neg (F_O i j) (s_t j)
          rw [hj, finSum_neg]
        rw [h1, hNF]
      rw [hneg, hmv]
      unfold Vec.dot Vec.neg
      have hi : (fun i => (- s_t i) * (- b i)) = (fun i => b i * s_t i) := by
        funext i; rw [RingLemmas.neg_mul_neg, CommRing.mul_comm]
      rw [hi]
    have hRegt : Mat.quadForm (F_O - F_O * Λ_inv * F_O) s_t = Vec.dot b s_t - Vec.dot b s_hat := by
      unfold Mat.quadForm
      rw [Mat.sub_mulVec, Vec.dot_sub_right, hNF, Vec.dot_comm s_t b]
      have hSecond : Vec.dot s_t (Mat.mulVec (F_O * Λ_inv * F_O) s_t) = Vec.dot b s_hat := by
        rw [Mat.mul_assoc F_O Λ_inv F_O, ← Mat.mulVec_mulVec F_O (Λ_inv * F_O) s_t,
            ← Mat.mulVec_mulVec Λ_inv F_O s_t, hNF,
            Mat.dot_mulVec s_t F_O s_hat, hF_symm, hNF]
      rw [hSecond]
    rw [hObj0F, hObjTildeFt, hNegSt] at hAtZeroFt
    exact ⟨hRegt, hAtZeroFt⟩
  have hNormalF : Mat.mulVec F_O s_tilde = b := by
    unfold s_tilde
    rw [Mat.mulVec_mulVec]
    exact hProj
  have ⟨hRegime, hAtZeroF⟩ := hForAny s_tilde hNormalF
  rw [hObj0, hNegShat] at hAtZero
  refine ⟨?_, ?_⟩
  · change fusionObjective Λ₀ A W h μ s_hat =
      Mat.quadForm (F_O - F_O * Λ_inv * F_O) s_tilde +
        finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_tilde))
    rw [hRegime]
    apply RingLemmas.add_right_cancel (c := Vec.dot b s_hat)
    rw [← hAtZero]
    let C := finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_tilde))
    calc finSum (fun m => Mat.quadForm (W m) (h m - μ m))
        = C + Vec.dot b s_tilde := hAtZeroF
      _ = C + ((Vec.dot b s_tilde - Vec.dot b s_hat) + Vec.dot b s_hat) := by
          rw [RingLemmas.sub_add_cancel]
      _ = ((Vec.dot b s_tilde - Vec.dot b s_hat) + C) + Vec.dot b s_hat := by
          rw [← CommRing.add_assoc C, CommRing.add_comm C]
  · intro G_F' hProj'
    let s_tilde' := Mat.mulVec G_F' b
    have hNF' : Mat.mulVec F_O s_tilde' = b := by
      unfold s_tilde'
      rw [Mat.mulVec_mulVec]
      exact hProj'
    have ⟨hRegime', hAtZeroF'⟩ := hForAny s_tilde' hNF'
    have hDotEq : Vec.dot b s_tilde' = Vec.dot b s_tilde := by
      calc Vec.dot b s_tilde'
          = Vec.dot (Mat.mulVec F_O s_tilde) s_tilde' := by rw [hNormalF]
        _ = Vec.dot (Mat.mulVec (F_O)ᵀ s_tilde) s_tilde' := by rw [hF_symm]
        _ = Vec.dot s_tilde (Mat.mulVec F_O s_tilde') := (Mat.dot_mulVec s_tilde F_O s_tilde').symm
        _ = Vec.dot b s_tilde := by rw [hNF', Vec.dot_comm]
    refine ⟨by rw [hRegime', hRegime, hDotEq], ?_⟩
    apply RingLemmas.add_right_cancel (c := Vec.dot b s_tilde)
    calc finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_tilde')) + Vec.dot b s_tilde
        = finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_tilde')) + Vec.dot b s_tilde' := by
            rw [hDotEq]
      _ = finSum (fun m => Mat.quadForm (W m) (h m - μ m)) := hAtZeroF'.symm
      _ = finSum (fun m => Mat.quadForm (W m) (h m - μ m - Mat.mulVec (A m) s_tilde)) + Vec.dot b s_tilde := hAtZeroF

/-- Section 3.2 (Eq. 6): Single-view basis-free signal-to-total covariance ratio
    `A_m Λ_{m}⁻¹ A_mᵀ Ψ_m⁻¹ = P_m Σ_{mm}⁻¹`. -/
theorem signal_to_total_cov_ratio {D_m K : Nat} {R : Type u} [CommRing R]
    (A_m : Mat D_m K R) (Sigma_s Sigma_s_inv : Mat K K R)
    (Ψ_m Ψ_m_inv : Mat D_m D_m R) (Λ_m_inv : Mat K K R) (Sigma_mm_inv : Mat D_m D_m R)
    (hSs : Mat.IsInvertible Sigma_s Sigma_s_inv) (hΨ : Mat.IsInvertible Ψ_m Ψ_m_inv)
    (hΛ : Mat.IsInvertible (Sigma_s_inv + (A_m)ᵀ * Ψ_m_inv * A_m) Λ_m_inv)
    (hSmm : Mat.IsInvertible (A_m * Sigma_s * (A_m)ᵀ + Ψ_m) Sigma_mm_inv) :
    A_m * Λ_m_inv * (A_m)ᵀ * Ψ_m_inv = (A_m * Sigma_s * (A_m)ᵀ) * Sigma_mm_inv := by
  let P_m := A_m * Sigma_s * (A_m)ᵀ
  let Sigma_mm := P_m + Ψ_m
  let Λ_m := Sigma_s_inv + (A_m)ᵀ * Ψ_m_inv * A_m
  have hPush : Λ_m * Sigma_s * (A_m)ᵀ = (A_m)ᵀ * Ψ_m_inv * Sigma_mm := by
    have hL : Λ_m * Sigma_s * (A_m)ᵀ = (A_m)ᵀ + (A_m)ᵀ * Ψ_m_inv * P_m := by
      unfold Λ_m P_m
      rw [Mat.add_mul, Mat.add_mul, hSs.2, Mat.eye_mul]
      simp only [Mat.mul_assoc]
    have hR : (A_m)ᵀ * Ψ_m_inv * Sigma_mm = (A_m)ᵀ + (A_m)ᵀ * Ψ_m_inv * P_m := by
      unfold Sigma_mm
      rw [Mat.mul_add, Mat.mul_assoc (A_m)ᵀ Ψ_m_inv Ψ_m, hΨ.2, Mat.mul_eye, Mat.add_comm]
    rw [hL, hR]
  calc A_m * Λ_m_inv * (A_m)ᵀ * Ψ_m_inv
      = A_m * Λ_m_inv * (A_m)ᵀ * Ψ_m_inv * (Sigma_mm * Sigma_mm_inv) := by
          rw [hSmm.1, Mat.mul_eye]
    _ = (A_m * Λ_m_inv) * ((A_m)ᵀ * Ψ_m_inv * Sigma_mm) * Sigma_mm_inv := by simp only [Mat.mul_assoc]
    _ = (A_m * Λ_m_inv) * (Λ_m * Sigma_s * (A_m)ᵀ) * Sigma_mm_inv := by rw [hPush]
    _ = A_m * (Λ_m_inv * Λ_m) * Sigma_s * (A_m)ᵀ * Sigma_mm_inv := by simp only [Mat.mul_assoc]
    _ = (A_m * Sigma_s * (A_m)ᵀ) * Sigma_mm_inv := by rw [hΛ.2, Mat.mul_eye]

/-- Equation (5): Two-sided Woodbury precision identity
    `IsInvertible (A Σ_s Aᵀ + Ψ) (Ψ⁻¹ - Ψ⁻¹ A Λ⁻¹ Aᵀ Ψ⁻¹)`. -/
theorem woodbury_precision_identity {D K : Nat} {R : Type u} [CommRing R]
    (A : Mat D K R) (Sigma_s Sigma_s_inv : Mat K K R)
    (Ψ Ψ_inv : Mat D D R) (Λ_inv : Mat K K R)
    (hSs : Mat.IsInvertible Sigma_s Sigma_s_inv) (hΨ : Mat.IsInvertible Ψ Ψ_inv)
    (hΛ : Mat.IsInvertible (Sigma_s_inv + Aᵀ * Ψ_inv * A) Λ_inv) :
    Mat.IsInvertible (A * Sigma_s * Aᵀ + Ψ) (Ψ_inv - Ψ_inv * A * Λ_inv * Aᵀ * Ψ_inv) := by
  let Sigma_O := A * Sigma_s * Aᵀ + Ψ
  let Λ := Sigma_s_inv + Aᵀ * Ψ_inv * A
  refine ⟨?_, ?_⟩
  · have hPull : Sigma_O * Ψ_inv * A = A * Sigma_s * Λ := by
      have hL : Sigma_O * Ψ_inv * A = A * Sigma_s * (Aᵀ * Ψ_inv * A) + A := by
        unfold Sigma_O
        rw [Mat.add_mul, Mat.add_mul, hΨ.1, Mat.eye_mul]
        simp only [Mat.mul_assoc]
      have hR : A * Sigma_s * Λ = A + A * Sigma_s * (Aᵀ * Ψ_inv * A) := by
        unfold Λ
        rw [Mat.mul_add, Mat.mul_assoc A Sigma_s Sigma_s_inv, hSs.1, Mat.mul_eye]
      rw [hL, hR, Mat.add_comm]
    have hFirst : Sigma_O * Ψ_inv = A * Sigma_s * Aᵀ * Ψ_inv + Mat.eye := by
      unfold Sigma_O
      rw [Mat.add_mul, hΨ.1]
    have hSec : Sigma_O * (Ψ_inv * A * Λ_inv * Aᵀ * Ψ_inv) = A * Sigma_s * Aᵀ * Ψ_inv := by
      calc Sigma_O * (Ψ_inv * A * Λ_inv * Aᵀ * Ψ_inv)
          = (Sigma_O * Ψ_inv * A) * Λ_inv * Aᵀ * Ψ_inv := by simp only [Mat.mul_assoc]
        _ = A * Sigma_s * (Λ * Λ_inv) * Aᵀ * Ψ_inv := by rw [hPull]; simp only [Mat.mul_assoc]
        _ = A * Sigma_s * Aᵀ * Ψ_inv := by rw [hΛ.1, Mat.mul_eye]
    change Sigma_O * (Ψ_inv - Ψ_inv * A * Λ_inv * Aᵀ * Ψ_inv) = Mat.eye
    rw [Mat.mul_sub, hFirst, hSec]
    exact Mat.add_sub_cancel_left (A * Sigma_s * Aᵀ * Ψ_inv) Mat.eye
  · have hPullR : Aᵀ * Ψ_inv * Sigma_O = Λ * Sigma_s * Aᵀ := by
      have hL : Aᵀ * Ψ_inv * Sigma_O = (Aᵀ * Ψ_inv * A) * Sigma_s * Aᵀ + Aᵀ := by
        unfold Sigma_O
        rw [Mat.mul_add, Mat.mul_assoc (Aᵀ) Ψ_inv Ψ, hΨ.2, Mat.mul_eye]
        simp only [Mat.mul_assoc]
      have hR : Λ * Sigma_s * Aᵀ = Aᵀ + (Aᵀ * Ψ_inv * A) * Sigma_s * Aᵀ := by
        unfold Λ
        rw [Mat.add_mul, Mat.add_mul, hSs.2, Mat.eye_mul]
      rw [hL, hR, Mat.add_comm]
    have hFirstL : Ψ_inv * Sigma_O = Ψ_inv * A * Sigma_s * Aᵀ + Mat.eye := by
      unfold Sigma_O
      rw [Mat.mul_add, hΨ.2]
      simp only [Mat.mul_assoc]
    have hSecL : (Ψ_inv * A * Λ_inv * Aᵀ * Ψ_inv) * Sigma_O = Ψ_inv * A * Sigma_s * Aᵀ := by
      calc (Ψ_inv * A * Λ_inv * Aᵀ * Ψ_inv) * Sigma_O
          = Ψ_inv * A * Λ_inv * (Aᵀ * Ψ_inv * Sigma_O) := by simp only [Mat.mul_assoc]
        _ = Ψ_inv * A * (Λ_inv * Λ) * Sigma_s * Aᵀ := by rw [hPullR]; simp only [Mat.mul_assoc]
        _ = Ψ_inv * A * Sigma_s * Aᵀ := by rw [hΛ.2, Mat.mul_eye]
    change (Ψ_inv - Ψ_inv * A * Λ_inv * Aᵀ * Ψ_inv) * Sigma_O = Mat.eye
    rw [Mat.sub_mul, hFirstL, hSecL]
    exact Mat.add_sub_cancel_left (Ψ_inv * A * Sigma_s * Aᵀ) Mat.eye

/-- Equation (5): Minimum precision objective `ŝᵀ Λ₀ ŝ + (r - A ŝ)ᵀ W (r - A ŝ)` equals the joint
    precision quadratic form `rᵀ (W - W A Λ⁻¹ Aᵀ W) r`. -/
theorem joint_precision_quadForm_identity {D K : Nat} {R : Type u} [CommRing R]
    (Λ₀ : Mat K K R) (A : Mat D K R) (W : Mat D D R) (Λ_inv : Mat K K R) (r : Vec D R)
    (hW : Mat.IsSymm W) (hΛ : Mat.IsInvertible (Λ₀ + Aᵀ * W * A) Λ_inv) :
    let s_hat := Mat.mulVec (Λ_inv * Aᵀ * W) r
    Mat.quadForm Λ₀ s_hat + Mat.quadForm W (r - Mat.mulVec A s_hat) =
      Mat.quadForm (W - W * A * Λ_inv * Aᵀ * W) r := by
  dsimp only
  let s_hat := Mat.mulVec (Λ_inv * Aᵀ * W) r
  let u := r - Mat.mulVec A s_hat
  let v := Mat.mulVec A s_hat
  have hSubAdd : ∀ (a b : R), (b + a) - b = a := by
    intro a b
    apply RingLemmas.add_right_cancel (c := b)
    rw [RingLemmas.sub_add_cancel, CommRing.add_comm a b]
  have hr : r = u + v := by
    funext i
    exact (RingLemmas.sub_add_cancel (r i) (v i)).symm
  have hNormal : Mat.mulVec (Λ₀ + Aᵀ * W * A) s_hat = Mat.mulVec (Aᵀ * W) r := by
    unfold s_hat
    rw [Mat.mulVec_mulVec]
    have hM : (Λ₀ + Aᵀ * W * A) * (Λ_inv * Aᵀ * W) = Aᵀ * W := by
      calc (Λ₀ + Aᵀ * W * A) * (Λ_inv * Aᵀ * W)
          = ((Λ₀ + Aᵀ * W * A) * Λ_inv) * Aᵀ * W := by simp only [Mat.mul_assoc]
        _ = Aᵀ * W := by rw [hΛ.1, Mat.eye_mul]
    rw [hM]
  have hAu : Mat.mulVec (Aᵀ * W) u = Mat.mulVec Λ₀ s_hat := by
    unfold u
    rw [Mat.mulVec_sub, ← hNormal, Mat.add_mulVec, Mat.mulVec_mulVec (Aᵀ * W) A s_hat]
    funext i
    change (Mat.mulVec Λ₀ s_hat i + Mat.mulVec (Aᵀ * W * A) s_hat i) - Mat.mulVec (Aᵀ * W * A) s_hat i =
      Mat.mulVec Λ₀ s_hat i
    rw [CommRing.add_comm (Mat.mulVec Λ₀ s_hat i), hSubAdd]
  have hCross : Vec.dot u (Mat.mulVec W v) = Mat.quadForm Λ₀ s_hat := by
    rw [Mat.quadForm_symm_cross hW u v]
    unfold v Mat.quadForm
    rw [Vec.dot_comm, Mat.dot_mulVec (Mat.mulVec W u) A s_hat, Vec.dot_comm, Mat.mulVec_mulVec, hAu]
  have hQuadV : Mat.quadForm W v = Vec.dot s_hat (Mat.mulVec (Aᵀ * W * A) s_hat) := by
    unfold v Mat.quadForm
    rw [Vec.dot_comm, Mat.dot_mulVec _ A s_hat, Vec.dot_comm, Mat.mulVec_mulVec, Mat.mulVec_mulVec]
  have hSumS : Mat.quadForm Λ₀ s_hat + Mat.quadForm W v =
      Mat.quadForm (W * A * Λ_inv * Aᵀ * W) r := by
    rw [hQuadV]
    unfold Mat.quadForm
    rw [← Vec.dot_add_right, ← Mat.add_mulVec, hNormal]
    have hPullR : Vec.dot r (Mat.mulVec (W * A * Λ_inv * Aᵀ * W) r) =
        Vec.dot s_hat (Mat.mulVec (Aᵀ * W) r) := by
      have hM : (W * A * Λ_inv * Aᵀ * W) = W * (A * (Λ_inv * Aᵀ * W)) := by simp only [Mat.mul_assoc]
      rw [hM, ← Mat.mulVec_mulVec W _ r, ← Mat.mulVec_mulVec A _ r]
      change Vec.dot r (Mat.mulVec W (Mat.mulVec A s_hat)) = _
      rw [Mat.dot_mulVec r W _, hW, Mat.dot_mulVec _ A s_hat, Mat.mulVec_mulVec, Vec.dot_comm]
    rw [hPullR]
  have hWr : Mat.quadForm W r =
      (Mat.quadForm Λ₀ s_hat + Mat.quadForm W u) + Mat.quadForm (W * A * Λ_inv * Aᵀ * W) r := by
    have h0 : Mat.quadForm W r = Mat.quadForm W (u + v) := by rw [← hr]
    rw [h0, Mat.quadForm_add hW u v, hCross, ← hSumS]
    calc (Mat.quadForm W u + (Mat.quadForm Λ₀ s_hat + Mat.quadForm Λ₀ s_hat)) + Mat.quadForm W v
        = ((Mat.quadForm W u + Mat.quadForm Λ₀ s_hat) + Mat.quadForm Λ₀ s_hat) + Mat.quadForm W v := by
            rw [← CommRing.add_assoc (Mat.quadForm W u)]
      _ = (Mat.quadForm Λ₀ s_hat + Mat.quadForm W u) + (Mat.quadForm Λ₀ s_hat + Mat.quadForm W v) := by
            rw [CommRing.add_comm (Mat.quadForm W u) (Mat.quadForm Λ₀ s_hat), CommRing.add_assoc]
  have hRHS : Mat.quadForm (W - W * A * Λ_inv * Aᵀ * W) r =
      Mat.quadForm W r - Mat.quadForm (W * A * Λ_inv * Aᵀ * W) r := by
    unfold Mat.quadForm
    rw [Mat.sub_mulVec]
    change finSum (fun i => r i * (Mat.mulVec W r i - Mat.mulVec (W * A * Λ_inv * Aᵀ * W) r i)) =
      finSum (fun i => r i * Mat.mulVec W r i) - finSum (fun i => r i * Mat.mulVec (W * A * Λ_inv * Aᵀ * W) r i)
    have hfn : (fun i => r i * (Mat.mulVec W r i - Mat.mulVec (W * A * Λ_inv * Aᵀ * W) r i)) =
        (fun i => r i * Mat.mulVec W r i - r i * Mat.mulVec (W * A * Λ_inv * Aᵀ * W) r i) := by
      funext i; exact RingLemmas.mul_sub _ _ _
    rw [hfn, finSum_sub]
  rw [hRHS, hWr, CommRing.add_comm (Mat.quadForm Λ₀ s_hat + Mat.quadForm W u)]
  exact (hSubAdd _ _).symm

/-- Equation (4) Error–Observation Orthogonality: Under `(A1)` with `Cov(s) = Λ₀⁻¹`,
    `Cov(ŝ, h) = Cov(s, h)` and `Cov(s - ŝ, h) = 0`. -/
theorem fusion_error_orthogonality {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D K : Nat}
    (A : Mat D K R) (s : Ω → Vec K R) (ε : Ω → Vec D R) (μ : Vec D R)
    (Sigma_s_inv : Mat K K R) (Ψ_inv : Mat D D R) (Λ_inv : Mat K K R)
    (hOrth1 : P.Cov s ε = 0) (hOrth2 : P.Cov ε s = 0)
    (hSs : Mat.IsInvertible (P.Cov s s) Sigma_s_inv)
    (hΨ : Mat.IsInvertible (P.Cov ε ε) Ψ_inv)
    (hΛ : Mat.IsInvertible (Sigma_s_inv + Aᵀ * Ψ_inv * A) Λ_inv) :
    let h := fun ω => obs A (s ω) (ε ω)
    let s_hat := fun ω => Mat.mulVec (Λ_inv * Aᵀ * Ψ_inv) (h ω - μ)
    P.Cov s_hat h = P.Cov s h ∧ P.Cov (fun ω => s ω - s_hat ω) h = 0 := by
  dsimp only
  let Sigma_s := P.Cov s s
  let Ψ := P.Cov ε ε
  let Λ := Sigma_s_inv + Aᵀ * Ψ_inv * A
  have hSubShift : (fun ω => obs A (s ω) (ε ω) - μ) = (fun ω => obs A (s ω) (ε ω) + Vec.neg μ) := by
    funext ω i; exact CommRing.sub_eq_add_neg _ _
  have hCovSH : P.Cov s (fun ω => obs A (s ω) (ε ω)) = Sigma_s * Aᵀ := by
    unfold obs
    rw [P.Cov_add_right, P.Cov_mulVec_right, hOrth1, Mat.add_zero]
  have hCovHH : P.Cov (fun ω => obs A (s ω) (ε ω)) (fun ω => obs A (s ω) (ε ω)) =
      A * Sigma_s * Aᵀ + Ψ := by
    unfold obs
    rw [P.Cov_add_left, P.Cov_add_right, P.Cov_add_right,
        P.Cov_mulVec_left, P.Cov_mulVec_right,
        P.Cov_mulVec_left, hOrth1, Mat.mul_zero,
        P.Cov_mulVec_right, hOrth2, Mat.zero_mul,
        Mat.add_zero, Mat.zero_add, ← Mat.mul_assoc]
  have hPush : Aᵀ * Ψ_inv * (A * Sigma_s * Aᵀ + Ψ) = Λ * Sigma_s * Aᵀ := by
    have hL : Aᵀ * Ψ_inv * (A * Sigma_s * Aᵀ + Ψ) = Aᵀ + Aᵀ * Ψ_inv * (A * Sigma_s * Aᵀ) := by
      rw [Mat.mul_add, Mat.mul_assoc (Aᵀ) Ψ_inv Ψ, hΨ.2, Mat.mul_eye, Mat.add_comm]
    have hR : Λ * Sigma_s * Aᵀ = Aᵀ + Aᵀ * Ψ_inv * (A * Sigma_s * Aᵀ) := by
      unfold Λ
      rw [Mat.add_mul, Mat.add_mul, hSs.2, Mat.eye_mul]
      simp only [Mat.mul_assoc]
    rw [hL, hR]
  have hEq : P.Cov (fun ω => Mat.mulVec (Λ_inv * Aᵀ * Ψ_inv) (obs A (s ω) (ε ω) - μ))
      (fun ω => obs A (s ω) (ε ω)) = P.Cov s (fun ω => obs A (s ω) (ε ω)) := by
    rw [P.Cov_mulVec_left, hSubShift, P.Cov_shift_left, hCovHH, hCovSH]
    calc (Λ_inv * Aᵀ * Ψ_inv) * (A * Sigma_s * Aᵀ + Ψ)
        = Λ_inv * (Aᵀ * Ψ_inv * (A * Sigma_s * Aᵀ + Ψ)) := by simp only [Mat.mul_assoc]
      _ = (Λ_inv * Λ) * Sigma_s * Aᵀ := by rw [hPush]; simp only [Mat.mul_assoc]
      _ = Sigma_s * Aᵀ := by rw [hΛ.2, Mat.eye_mul]
  refine ⟨hEq, ?_⟩
  rw [P.Cov_sub_left, hEq]
  funext i j
  exact RingLemmas.sub_self _

/-- Equation (4) Fusion Error Covariance: Under `(A1)` with `Cov(s) = Λ₀⁻¹`,
    `Cov(s - ŝ) = Λ⁻¹ = (Λ₀ + Aᵀ Ψ⁻¹ A)⁻¹`. -/
theorem fusion_error_covariance {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D K : Nat}
    (A : Mat D K R) (s : Ω → Vec K R) (ε : Ω → Vec D R) (μ : Vec D R)
    (Sigma_s_inv : Mat K K R) (Ψ_inv : Mat D D R) (Λ_inv : Mat K K R)
    (hOrth1 : P.Cov s ε = 0) (hOrth2 : P.Cov ε s = 0)
    (hSs : Mat.IsInvertible (P.Cov s s) Sigma_s_inv)
    (hΨ : Mat.IsInvertible (P.Cov ε ε) Ψ_inv)
    (hΛ : Mat.IsInvertible (Sigma_s_inv + Aᵀ * Ψ_inv * A) Λ_inv)
    (hSs_symm : Mat.IsSymm Sigma_s_inv) (hΨ_symm : Mat.IsSymm Ψ_inv) (hΛ_symm : Mat.IsSymm Λ_inv) :
    let h := fun ω => obs A (s ω) (ε ω)
    let s_hat := fun ω => Mat.mulVec (Λ_inv * Aᵀ * Ψ_inv) (h ω - μ)
    P.Cov (fun ω => s ω - s_hat ω) (fun ω => s ω - s_hat ω) = Λ_inv := by
  dsimp only
  let Kg := Λ_inv * Aᵀ * Ψ_inv
  let negKg := Mat.smul (- (1 : R)) Kg
  have h1mKA : Mat.eye - Kg * A = Λ_inv * Sigma_s_inv := by
    have hKA : Kg * A = Λ_inv * (Aᵀ * Ψ_inv * A) := by
      unfold Kg; simp only [Mat.mul_assoc]
    calc (Mat.eye : Mat K K R) - Kg * A
        = (Λ_inv * (Aᵀ * Ψ_inv * A) + Λ_inv * Sigma_s_inv) - Λ_inv * (Aᵀ * Ψ_inv * A) := by
            rw [← Mat.mul_add, Mat.add_comm (Aᵀ * Ψ_inv * A) Sigma_s_inv, hΛ.2, hKA]
      _ = Λ_inv * Sigma_s_inv := Mat.add_sub_cancel_left _ _
  have hNegOneMul : ∀ (x : R), (- (1 : R)) * x = - x := by
    intro x; rw [CommRing.mul_comm (- (1 : R)) x, RingLemmas.mul_neg, CommRing.mul_one]
  have hSmulNegVec : ∀ (v : Vec D R), Mat.mulVec negKg v = Vec.neg (Mat.mulVec Kg v) := by
    intro v
    funext i
    change finSum (fun k => ((- (1 : R)) * Kg i k) * v k) = - finSum (fun k => Kg i k * v k)
    have hfn : (fun k => ((- (1 : R)) * Kg i k) * v k) = (fun k => - (Kg i k * v k)) := by
      funext k; rw [CommRing.mul_assoc (- (1 : R)), hNegOneMul]
    rw [hfn, finSum_neg]
  have hMulVecNeg : Mat.mulVec Kg (Vec.neg μ) = Vec.neg (Mat.mulVec Kg μ) := by
    funext i
    change finSum (fun k => Kg i k * (- μ k)) = - finSum (fun k => Kg i k * μ k)
    have hfn : (fun k => Kg i k * (- μ k)) = (fun k => - (Kg i k * μ k)) := by
      funext k; exact RingLemmas.mul_neg _ _
    rw [hfn, finSum_neg]
  have hDecomp : (fun ω => s ω - Mat.mulVec Kg (obs A (s ω) (ε ω) - μ)) =
      (fun ω => (Mat.mulVec (Λ_inv * Sigma_s_inv) (s ω) + Mat.mulVec negKg (ε ω)) + Mat.mulVec Kg μ) := by
    funext ω i
    have hv : s ω - Mat.mulVec Kg (obs A (s ω) (ε ω) - μ) =
        (Mat.mulVec (Mat.eye - Kg * A) (s ω) + Mat.mulVec negKg (ε ω)) + Mat.mulVec Kg μ := by
      unfold obs
      have hSubM : Mat.mulVec A (s ω) + ε ω - μ = (Mat.mulVec A (s ω) + ε ω) + Vec.neg μ := by
        funext j; exact CommRing.sub_eq_add_neg _ _
      rw [hSubM, Mat.mulVec_add, Mat.mulVec_add, Mat.mulVec_mulVec,
          hMulVecNeg, Mat.sub_mulVec, Mat.eye_mulVec, hSmulNegVec]
      funext j
      change s ω j - ((Mat.mulVec (Kg * A) (s ω) j + Mat.mulVec Kg (ε ω) j) + (- Mat.mulVec Kg μ j)) =
        ((s ω j - Mat.mulVec (Kg * A) (s ω) j) + (- Mat.mulVec Kg (ε ω) j)) + Mat.mulVec Kg μ j
      rw [CommRing.sub_eq_add_neg (s ω j), CommRing.sub_eq_add_neg (s ω j),
          RingLemmas.neg_add_distrib, RingLemmas.neg_add_distrib, RingLemmas.neg_neg]
      simp only [CommRing.add_assoc]
    rw [← h1mKA]
    exact congrArg (fun v => v i) hv
  rw [hDecomp, P.Cov_shift_left, P.Cov_shift_right,
      P.Cov_add_left, P.Cov_add_right, P.Cov_add_right,
      P.Cov_mulVec_left, P.Cov_mulVec_right,
      P.Cov_mulVec_left, P.Cov_mulVec_right, hOrth1, Mat.zero_mul, Mat.mul_zero,
      P.Cov_mulVec_left, P.Cov_mulVec_right, hOrth2, Mat.zero_mul, Mat.mul_zero,
      P.Cov_mulVec_left, P.Cov_mulVec_right,
      Mat.add_zero, Mat.zero_add, ← Mat.mul_assoc, ← Mat.mul_assoc]
  have hT1 : (Λ_inv * Sigma_s_inv) * P.Cov s s * (Λ_inv * Sigma_s_inv)ᵀ = Λ_inv * Sigma_s_inv * Λ_inv := by
    rw [Mat.transpose_mul, hSs_symm, hΛ_symm]
    calc (Λ_inv * Sigma_s_inv) * P.Cov s s * (Sigma_s_inv * Λ_inv)
        = Λ_inv * (Sigma_s_inv * P.Cov s s) * Sigma_s_inv * Λ_inv := by simp only [Mat.mul_assoc]
      _ = Λ_inv * Sigma_s_inv * Λ_inv := by rw [hSs.2, Mat.mul_eye]
  have hNegNeg : negKg * P.Cov ε ε * negKgᵀ = Kg * P.Cov ε ε * Kgᵀ := by
    unfold negKg
    rw [Mat.transpose_smul, Mat.smul_mul, Mat.smul_mul, Mat.mul_smul]
    have h11 : (- (1 : R)) * (- (1 : R)) = 1 := by
      rw [hNegOneMul, RingLemmas.neg_neg]
    funext i j
    change (- (1 : R)) * ((- (1 : R)) * ((Kg * P.Cov ε ε * Kgᵀ) i j)) = (Kg * P.Cov ε ε * Kgᵀ) i j
    rw [← CommRing.mul_assoc, h11, CommRing.one_mul]
  have hT2 : Kg * P.Cov ε ε * Kgᵀ = Λ_inv * (Aᵀ * Ψ_inv * A) * Λ_inv := by
    unfold Kg
    rw [Mat.transpose_mul, Mat.transpose_mul, hΨ_symm, Mat.transpose_transpose, hΛ_symm]
    calc (Λ_inv * Aᵀ * Ψ_inv) * P.Cov ε ε * (Ψ_inv * (A * Λ_inv))
        = Λ_inv * Aᵀ * (Ψ_inv * P.Cov ε ε) * Ψ_inv * A * Λ_inv := by simp only [Mat.mul_assoc]
      _ = Λ_inv * (Aᵀ * Ψ_inv * A) * Λ_inv := by rw [hΨ.2, Mat.mul_eye]; simp only [Mat.mul_assoc]
  rw [hNegNeg, hT1, hT2]
  calc Λ_inv * Sigma_s_inv * Λ_inv + Λ_inv * (Aᵀ * Ψ_inv * A) * Λ_inv
      = (Λ_inv * Sigma_s_inv + Λ_inv * (Aᵀ * Ψ_inv * A)) * Λ_inv := (Mat.add_mul _ _ Λ_inv).symm
    _ = (Λ_inv * (Sigma_s_inv + Aᵀ * Ψ_inv * A)) * Λ_inv := by rw [← Mat.mul_add]
    _ = Λ_inv := by rw [hΛ.2, Mat.eye_mul]

/-- Section 3.1 Minimum Error Covariance over Linear/Affine Estimators:
    Whenever `Cov(s - ŝ, h) = 0` and `Cov(h, s - ŝ) = 0`, every affine estimator `š = c + L (h - μ)`
    has error covariance `Cov(s - š) = Cov(s - ŝ) + Cov(ŝ - š)` with PSD excess
    `Cov(ŝ - š) = (Kg - L) Cov(h, h) (Kg - L)ᵀ ⪰ 0` (by `Mat.conj_isPSD`). -/
theorem fusion_linear_optimality {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D K : Nat}
    (Kg L : Mat K D R) (s : Ω → Vec K R) (h : Ω → Vec D R) (μ : Vec D R) (c : Vec K R)
    (hOrthR : P.Cov (fun ω => s ω - Mat.mulVec Kg (h ω - μ)) h = 0)
    (hOrthL : P.Cov h (fun ω => s ω - Mat.mulVec Kg (h ω - μ)) = 0) :
    let s_hat   := fun ω => Mat.mulVec Kg (h ω - μ)
    let s_check := fun ω => c + Mat.mulVec L (h ω - μ)
    P.Cov (fun ω => s ω - s_check ω) (fun ω => s ω - s_check ω) =
      P.Cov (fun ω => s ω - s_hat ω) (fun ω => s ω - s_hat ω) +
      P.Cov (fun ω => s_hat ω - s_check ω) (fun ω => s_hat ω - s_check ω) ∧
    P.Cov (fun ω => s_hat ω - s_check ω) (fun ω => s_hat ω - s_check ω) =
      (Kg - L) * P.Cov h h * (Kg - L)ᵀ := by
  dsimp only
  let s_hat   := fun ω => Mat.mulVec Kg (h ω - μ)
  let s_check := fun ω => c + Mat.mulVec L (h ω - μ)
  let e := fun ω => s ω - s_hat ω
  let d := fun ω => s_hat ω - s_check ω
  let shift : Vec K R := Vec.neg (Mat.mulVec (Kg - L) μ) + Vec.neg c
  have hd : d = (fun ω => Mat.mulVec (Kg - L) (h ω) + shift) := by
    funext ω i
    have hm : Mat.mulVec Kg (h ω - μ) - Mat.mulVec L (h ω - μ) =
        Mat.mulVec (Kg - L) (h ω) - Mat.mulVec (Kg - L) μ := by
      rw [← Mat.sub_mulVec Kg L (h ω - μ), Mat.mulVec_sub]
    let x := Mat.mulVec Kg (h ω - μ) i
    let y := Mat.mulVec L (h ω - μ) i
    change x - (c i + y) = Mat.mulVec (Kg - L) (h ω) i + ((- Mat.mulVec (Kg - L) μ i) + (- c i))
    have hxy : x - (c i + y) = (x - y) + (- c i) := by
      rw [CommRing.sub_eq_add_neg x (c i + y), RingLemmas.neg_add_distrib (c i) y,
          CommRing.add_comm (- c i) (- y), ← CommRing.add_assoc x (- y) (- c i),
          ← CommRing.sub_eq_add_neg x y]
    rw [hxy]
    have hm_i : x - y = Mat.mulVec (Kg - L) (h ω) i + (- Mat.mulVec (Kg - L) μ i) := by
      change (Mat.mulVec Kg (h ω - μ) - Mat.mulVec L (h ω - μ)) i = _
      rw [hm]
      exact CommRing.sub_eq_add_neg _ _
    rw [hm_i, CommRing.add_assoc]
  have hsSplit : (fun ω => s ω - s_check ω) = (fun ω => e ω + d ω) := by
    funext ω i
    let a := s ω i
    let b := s_hat ω i
    let q := s_check ω i
    change a - q = (a - b) + (b - q)
    calc a - q
        = a + (- q) := CommRing.sub_eq_add_neg a q
      _ = a + (0 + (- q)) := by rw [CommRing.zero_add]
      _ = a + (((- b) + b) + (- q)) := by rw [RingLemmas.neg_add b]
      _ = a + ((- b) + (b + (- q))) := by rw [CommRing.add_assoc (- b) b (- q)]
      _ = (a + (- b)) + (b + (- q)) := (CommRing.add_assoc a (- b) _).symm
      _ = (a - b) + (b - q) := by rw [← CommRing.sub_eq_add_neg a b, ← CommRing.sub_eq_add_neg b q]
  have hCovED : P.Cov e d = 0 := by
    rw [hd, P.Cov_shift_right, P.Cov_mulVec_right, hOrthR, Mat.zero_mul]
  have hCovDE : P.Cov d e = 0 := by
    rw [hd, P.Cov_shift_left, P.Cov_mulVec_left, hOrthL, Mat.mul_zero]
  have hCovDD : P.Cov d d = (Kg - L) * P.Cov h h * (Kg - L)ᵀ := by
    rw [hd, P.Cov_shift_left, P.Cov_shift_right, P.Cov_mulVec_left, P.Cov_mulVec_right, ← Mat.mul_assoc]
  refine ⟨?_, hCovDD⟩
  rw [hsSplit, P.Cov_add_left, P.Cov_add_right, P.Cov_add_right, hCovED, hCovDE, Mat.add_zero, Mat.zero_add]

/-- Section 3.2 (Strict directional uncertainty reduction `Λ_{m}⁻¹ ≻ Λ_{1..M}⁻¹` via Hua's identity):
    `A⁻¹ - (A + B)⁻¹ = (A + B)⁻¹ (B + B A⁻¹ B) (A + B)⁻¹`, hence `B ≻ 0` and `A⁻¹ ⪰ 0` force
    `xᵀ (A⁻¹ - (A + B)⁻¹) x > 0` for every `x ≠ 0` over any `LinearOrderedCommRing`. -/
theorem ensemble_cov_strictly_smaller {K : Nat} {R : Type u} [LinearOrderedCommRing R]
    (A A_inv B AB_inv : Mat K K R)
    (hA : Mat.IsInvertible A A_inv)
    (hAB : Mat.IsInvertible (A + B) AB_inv)
    (hAB_inv_symm : Mat.IsSymm AB_inv)
    (hB_symm : Mat.IsSymm B)
    (hAinv_PSD : Mat.IsPSD A_inv)
    (hB_PD : Mat.IsPD B) :
    Mat.IsPD (A_inv - AB_inv) := by
  have hHua : A_inv - AB_inv = AB_inv * (B + B * A_inv * B) * AB_inv := by
    have hMid : (A + B) * A_inv * (A + B) - (A + B) = B + B * A_inv * B := by
      calc (A + B) * A_inv * (A + B) - (A + B)
          = ((A * A_inv + B * A_inv) * (A + B)) - (A + B) := by rw [Mat.add_mul]
        _ = ((Mat.eye + B * A_inv) * (A + B)) - (A + B) := by rw [hA.1]
        _ = (Mat.eye * (A + B) + (B * A_inv) * (A + B)) - (A + B) := by rw [Mat.add_mul]
        _ = ((A + B) + (B * A_inv * A + B * A_inv * B)) - (A + B) := by rw [Mat.eye_mul, Mat.mul_add]
        _ = (B * A_inv * A + B * A_inv * B) := Mat.add_sub_cancel_left (A + B) _
        _ = (B * (A_inv * A) + B * A_inv * B) := by rw [Mat.mul_assoc B A_inv A]
        _ = B + B * A_inv * B := by rw [hA.2, Mat.mul_eye]
    calc A_inv - AB_inv
        = (AB_inv * (A + B)) * A_inv * ((A + B) * AB_inv) - AB_inv * ((A + B) * AB_inv) := by
            rw [hAB.2, hAB.1, Mat.eye_mul, Mat.mul_eye, Mat.mul_eye]
      _ = AB_inv * ((A + B) * A_inv * (A + B)) * AB_inv - AB_inv * (A + B) * AB_inv := by
            simp only [Mat.mul_assoc]
      _ = AB_inv * ((A + B) * A_inv * (A + B) - (A + B)) * AB_inv := by
            rw [← Mat.sub_mul, ← Mat.mul_sub]
      _ = AB_inv * (B + B * A_inv * B) * AB_inv := by rw [hMid]
  intro x hx
  rw [hHua]
  let y := Mat.mulVec AB_inv x
  have hy : y ≠ 0 := by
    intro hy0
    apply hx
    calc x = Mat.mulVec Mat.eye x := (Mat.eye_mulVec x).symm
      _ = Mat.mulVec ((A + B) * AB_inv) x := by rw [hAB.1]
      _ = Mat.mulVec (A + B) y := (Mat.mulVec_mulVec (A + B) AB_inv x).symm
      _ = Mat.mulVec (A + B) 0 := by rw [hy0]
      _ = 0 := Mat.mulVec_zero (A + B)
  have hQF : Mat.quadForm (AB_inv * (B + B * A_inv * B) * AB_inv) x =
      Mat.quadForm B y + Mat.quadForm A_inv (Mat.mulVec B y) := by
    unfold Mat.quadForm
    rw [Mat.mul_assoc AB_inv (B + B * A_inv * B) AB_inv,
        ← Mat.mulVec_mulVec AB_inv ((B + B * A_inv * B) * AB_inv) x,
        ← Mat.mulVec_mulVec (B + B * A_inv * B) AB_inv x,
        Mat.dot_mulVec x AB_inv _, hAB_inv_symm]
    change Vec.dot y (Mat.mulVec (B + B * A_inv * B) y) = _
    rw [Mat.add_mulVec, Vec.dot_add_right]
    have hTerm2 : Vec.dot y (Mat.mulVec (B * A_inv * B) y) =
        Vec.dot (Mat.mulVec B y) (Mat.mulVec A_inv (Mat.mulVec B y)) := by
      rw [Mat.mul_assoc B A_inv B, ← Mat.mulVec_mulVec B (A_inv * B) y,
          ← Mat.mulVec_mulVec A_inv B y, Mat.dot_mulVec y B _, hB_symm]
    rw [hTerm2]
  rw [hQF]
  exact OrderLemmas.add_pos_of_pos_of_nonneg (hB_PD y hy) (hAinv_PSD (Mat.mulVec B y))

/-- Decoded predictions `ĥ_ref = μ_ref + A_ref ŝ_O` and propagated covariances `A_ref Λ_O⁻¹ A_refᵀ`
    are invariant to invertible basis changes `T`. -/
theorem decoded_basis_invariant {D_ref K : Nat} {R : Type u} [CommRing R]
    (A_ref : Mat D_ref K R) (μ_ref : Vec D_ref R)
    (T T_inv Λ_inv : Mat K K R) (rhs : Vec K R)
    (hT : Mat.IsInvertible T T_inv) :
    let A_ref' := A_ref * T_inv
    let Λ_inv' := T * Λ_inv * Tᵀ
    let rhs'   := Mat.mulVec (T_inv)ᵀ rhs
    μ_ref + Mat.mulVec A_ref' (Mat.mulVec Λ_inv' rhs') =
      μ_ref + Mat.mulVec A_ref (Mat.mulVec Λ_inv rhs) ∧
    A_ref' * Λ_inv' * (A_ref')ᵀ = A_ref * Λ_inv * (A_ref)ᵀ := by
  dsimp only
  have hTT : Tᵀ * (T_inv)ᵀ = Mat.eye := by
    rw [← Mat.transpose_mul T_inv T, hT.2, Mat.transpose_eye]
  have hMat : (A_ref * T_inv) * (T * Λ_inv * Tᵀ) * (T_inv)ᵀ = A_ref * Λ_inv := by
    calc (A_ref * T_inv) * (T * Λ_inv * Tᵀ) * (T_inv)ᵀ
        = A_ref * (T_inv * T) * Λ_inv * (Tᵀ * (T_inv)ᵀ) := by simp only [Mat.mul_assoc]
      _ = A_ref * Λ_inv := by rw [hT.2, hTT, Mat.mul_eye, Mat.mul_eye]
  refine ⟨?_, ?_⟩
  · rw [Mat.mulVec_mulVec, Mat.mulVec_mulVec, Mat.mulVec_mulVec, hMat]
  · rw [Mat.transpose_mul A_ref T_inv]
    calc (A_ref * T_inv) * (T * Λ_inv * Tᵀ) * ((T_inv)ᵀ * (A_ref)ᵀ)
        = ((A_ref * T_inv) * (T * Λ_inv * Tᵀ) * (T_inv)ᵀ) * (A_ref)ᵀ := by simp only [Mat.mul_assoc]
      _ = A_ref * Λ_inv * (A_ref)ᵀ := by rw [hMat]

/-- Connection from Equation (4) (`fusion_error_orthogonality`) to §3.3 (`target_readout_identification` & `target_readout_deploy`):
    If `h = A s + ε`, `ŝ = Kg (h - μ)` satisfies `Cov(s - ŝ, h) = 0` and `Cov(h, s - ŝ) = 0`, and target error `ε_y`
    is orthogonal in covariance to `(s, ε)`, then all readout orthogonality hypotheses hold automatically. -/
theorem fusion_readout_orthogonality {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D_y D K : Nat}
    (A : Mat D K R) (Kg : Mat K D R) (s : Ω → Vec K R) (ε : Ω → Vec D R) (μ : Vec D R)
    (ε_y : Ω → Vec D_y R)
    (hOrth_eh : P.Cov (fun ω => s ω - Mat.mulVec Kg (obs A (s ω) (ε ω) - μ)) (fun ω => obs A (s ω) (ε ω)) = 0)
    (hOrth_he : P.Cov (fun ω => obs A (s ω) (ε ω)) (fun ω => s ω - Mat.mulVec Kg (obs A (s ω) (ε ω) - μ)) = 0)
    (h_eys : P.Cov ε_y s = 0) (h_sey : P.Cov s ε_y = 0)
    (h_eye : P.Cov ε_y ε = 0) (h_eey : P.Cov ε ε_y = 0) :
    let h := fun ω => obs A (s ω) (ε ω)
    let s_hat := fun ω => Mat.mulVec Kg (h ω - μ)
    let e := fun ω => s ω - s_hat ω
    P.Cov e s_hat = 0 ∧ P.Cov s_hat e = 0 ∧
    P.Cov ε_y h = 0 ∧ P.Cov ε_y s_hat = 0 ∧
    P.Cov e ε_y = 0 ∧ P.Cov ε_y e = 0 := by
  dsimp only
  let h := fun ω => obs A (s ω) (ε ω)
  let s_hat := fun ω => Mat.mulVec Kg (h ω - μ)
  let e := fun ω => s ω - s_hat ω
  have hSub : (fun ω => h ω - μ) = (fun ω => h ω + Vec.neg μ) := by
    funext ω i; exact CommRing.sub_eq_add_neg _ _
  have h1 : P.Cov e s_hat = 0 := by
    unfold s_hat
    rw [P.Cov_mulVec_right, hSub, P.Cov_shift_right, hOrth_eh, Mat.zero_mul]
  have h2 : P.Cov s_hat e = 0 := by
    unfold s_hat
    rw [P.Cov_mulVec_left, hSub, P.Cov_shift_left, hOrth_he, Mat.mul_zero]
  have h3 : P.Cov ε_y h = 0 := by
    unfold h obs
    rw [P.Cov_add_right, P.Cov_mulVec_right, h_eys, h_eye, Mat.zero_mul, Mat.add_zero]
  have h3_sym : P.Cov h ε_y = 0 := by
    unfold h obs
    rw [P.Cov_add_left, P.Cov_mulVec_left, h_sey, h_eey, Mat.mul_zero, Mat.add_zero]
  have h4 : P.Cov ε_y s_hat = 0 := by
    unfold s_hat
    rw [P.Cov_mulVec_right, hSub, P.Cov_shift_right, h3, Mat.zero_mul]
  have h4_sym : P.Cov s_hat ε_y = 0 := by
    unfold s_hat
    rw [P.Cov_mulVec_left, hSub, P.Cov_shift_left, h3_sym, Mat.mul_zero]
  have h5 : P.Cov e ε_y = 0 := by
    unfold e
    rw [P.Cov_sub_left, h_sey, h4_sym]
    funext i j; exact RingLemmas.sub_self _
  have h6 : P.Cov ε_y e = 0 := by
    unfold e
    rw [P.Cov_sub_right, h_eys, h4]
    funext i j; exact RingLemmas.sub_self _
  exact ⟨h1, h2, h3, h4, h5, h6⟩

/-- Section 3.3 (Eq. 7): Exact second-moment target readout identification from input-calibrated fused states
    `ŝ_tr` (`e := s - ŝ_tr` orthogonal in covariance to `ŝ_tr`): identifies `μ_y = E[y]`,
    `Σ_{ŝ} = Σ_s - Cov(e)`, `A_y = Cov(y, ŝ_tr) Σ_{ŝ}⁻¹`, and `Ψ_y = Cov(y - A_y ŝ_tr) - A_y Cov(e) A_yᵀ`. -/
theorem target_readout_identification {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D_y K : Nat}
    (A_y : Mat D_y K R) (s s_hat : Ω → Vec K R) (ε_y : Ω → Vec D_y R)
    (Sigma_shat_inv : Mat K K R)
    (hEs : P.E s = 0)
    (hOrth_e_shat : P.Cov (fun ω => s ω - s_hat ω) s_hat = 0)
    (hOrth_shat_e : P.Cov s_hat (fun ω => s ω - s_hat ω) = 0)
    (hOrth_ey_shat : P.Cov ε_y s_hat = 0)
    (hOrth_e_ey : P.Cov (fun ω => s ω - s_hat ω) ε_y = 0)
    (hOrth_ey_e : P.Cov ε_y (fun ω => s ω - s_hat ω) = 0)
    (hInv : Mat.IsInvertible (P.Cov s_hat s_hat) Sigma_shat_inv) :
    let y := fun ω => obs A_y (s ω) (ε_y ω)
    let e := fun ω => s ω - s_hat ω
    P.E y = P.E ε_y ∧
    P.Cov s_hat s_hat = P.Cov s s - P.Cov e e ∧
    P.Cov y s_hat * Sigma_shat_inv = A_y ∧
    P.Cov (fun ω => y ω - Mat.mulVec A_y (s_hat ω))
          (fun ω => y ω - Mat.mulVec A_y (s_hat ω)) -
      A_y * P.Cov e e * (A_y)ᵀ = P.Cov ε_y ε_y := by
  dsimp only
  let e := fun ω => s ω - s_hat ω
  have hsSplit : s = (fun ω => s_hat ω + e ω) := by
    funext ω i
    change s ω i = s_hat ω i + (s ω i - s_hat ω i)
    rw [CommRing.add_comm (s_hat ω i), RingLemmas.sub_add_cancel]
  have hCovS : P.Cov s s = P.Cov s_hat s_hat + P.Cov e e := by
    have h0 : P.Cov s s = P.Cov (fun ω => s_hat ω + e ω) (fun ω => s_hat ω + e ω) := by
      rw [← hsSplit]
    rw [h0, P.Cov_add_left, P.Cov_add_right, P.Cov_add_right,
        hOrth_shat_e, hOrth_e_shat, Mat.add_zero, Mat.zero_add]
  have hySplit : (fun ω => obs A_y (s ω) (ε_y ω)) =
      (fun ω => (Mat.mulVec A_y (s_hat ω) + Mat.mulVec A_y (e ω)) + ε_y ω) := by
    funext ω
    unfold obs
    rw [congrFun hsSplit ω, Mat.mulVec_add]
  have hRes : (fun ω => obs A_y (s ω) (ε_y ω) - Mat.mulVec A_y (s_hat ω)) =
      (fun ω => Mat.mulVec A_y (e ω) + ε_y ω) := by
    funext ω i
    have hm : Mat.mulVec A_y (e ω) = Mat.mulVec A_y (s ω) - Mat.mulVec A_y (s_hat ω) :=
      Mat.mulVec_sub A_y (s ω) (s_hat ω)
    change (Mat.mulVec A_y (s ω) i + ε_y ω i) - Mat.mulVec A_y (s_hat ω) i =
      Mat.mulVec A_y (e ω) i + ε_y ω i
    rw [congrFun hm i]
    change (Mat.mulVec A_y (s ω) i + ε_y ω i) - Mat.mulVec A_y (s_hat ω) i =
      (Mat.mulVec A_y (s ω) i - Mat.mulVec A_y (s_hat ω) i) + ε_y ω i
    rw [CommRing.sub_eq_add_neg, CommRing.sub_eq_add_neg, CommRing.add_assoc,
        CommRing.add_comm (ε_y ω i), ← CommRing.add_assoc]
  refine ⟨offset_identifiable_M1 P A_y s ε_y hEs, ?_, ?_, ?_⟩
  · rw [hCovS, Mat.add_sub_cancel]
  · rw [hySplit, P.Cov_add_left, P.Cov_add_left,
        P.Cov_mulVec_left, P.Cov_mulVec_left, hOrth_e_shat, hOrth_ey_shat,
        Mat.mul_zero, Mat.add_zero, Mat.add_zero,
        Mat.mul_assoc A_y _ Sigma_shat_inv, hInv.1, Mat.mul_eye]
  · rw [hRes, P.Cov_add_left, P.Cov_add_right, P.Cov_add_right,
        P.Cov_mulVec_left, P.Cov_mulVec_right,
        P.Cov_mulVec_left, hOrth_e_ey, Mat.mul_zero,
        P.Cov_mulVec_right, hOrth_ey_e, Mat.zero_mul,
        Mat.add_zero, Mat.zero_add, ← Mat.mul_assoc]
    exact Mat.add_sub_cancel_left (A_y * P.Cov e e * (A_y)ᵀ) (P.Cov ε_y ε_y)

/-- Section 3.3 Target Readout Deployment: On *any* observed subset `O` and *every* `K ≥ 1`,
    `ŷ_O = μ_y + A_y ŝ_O` satisfies `Cov(y - ŷ_O, h_O) = 0` and
    `Cov(y - ŷ_O) = A_y Cov(s - ŝ_O) A_yᵀ + Ψ_y`. -/
theorem target_readout_deploy {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {D_y D_O K : Nat}
    (A_y : Mat D_y K R) (μ_y : Vec D_y R)
    (s s_hat : Ω → Vec K R) (ε_y : Ω → Vec D_y R) (h : Ω → Vec D_O R)
    (hOrth_err_h : P.Cov (fun ω => s ω - s_hat ω) h = 0)
    (hOrth_ey_h : P.Cov ε_y h = 0)
    (hOrth_err_ey : P.Cov (fun ω => s ω - s_hat ω) ε_y = 0)
    (hOrth_ey_err : P.Cov ε_y (fun ω => s ω - s_hat ω) = 0) :
    let y := fun ω => obs A_y (s ω) (ε_y ω)
    let y_hat := fun ω => μ_y + Mat.mulVec A_y (s_hat ω)
    let e_O := fun ω => s ω - s_hat ω
    P.Cov (fun ω => y ω - y_hat ω) h = 0 ∧
    P.Cov (fun ω => y ω - y_hat ω) (fun ω => y ω - y_hat ω) =
      A_y * P.Cov e_O e_O * (A_y)ᵀ + P.Cov ε_y ε_y := by
  dsimp only
  let e_O := fun ω => s ω - s_hat ω
  have hErr : (fun ω => obs A_y (s ω) (ε_y ω) - (μ_y + Mat.mulVec A_y (s_hat ω))) =
      (fun ω => (Mat.mulVec A_y (e_O ω) + ε_y ω) + Vec.neg μ_y) := by
    funext ω i
    have hm : Mat.mulVec A_y (e_O ω) = Mat.mulVec A_y (s ω) - Mat.mulVec A_y (s_hat ω) :=
      Mat.mulVec_sub A_y (s ω) (s_hat ω)
    let a := Mat.mulVec A_y (s ω) i
    let b := ε_y ω i
    let m := μ_y i
    let c := Mat.mulVec A_y (s_hat ω) i
    change (a + b) - (m + c) = (Mat.mulVec A_y (e_O ω) i + b) + (- m)
    rw [congrFun hm i]
    change (a + b) - (m + c) = ((a - c) + b) + (- m)
    rw [CommRing.sub_eq_add_neg (a + b) (m + c), RingLemmas.neg_add_distrib m c,
        CommRing.add_comm (- m) (- c), ← CommRing.add_assoc (a + b) (- c) (- m),
        CommRing.add_assoc a b (- c), CommRing.add_comm b (- c),
        ← CommRing.add_assoc a (- c) b, ← CommRing.sub_eq_add_neg a c]
  refine ⟨?_, ?_⟩
  · rw [hErr, P.Cov_shift_left, P.Cov_add_left, P.Cov_mulVec_left,
        hOrth_err_h, hOrth_ey_h, Mat.mul_zero, Mat.add_zero]
  · rw [hErr, P.Cov_shift_left, P.Cov_shift_right,
        P.Cov_add_left, P.Cov_add_right, P.Cov_add_right,
        P.Cov_mulVec_left, P.Cov_mulVec_right,
        P.Cov_mulVec_left, hOrth_err_ey, Mat.mul_zero,
        P.Cov_mulVec_right, hOrth_ey_err, Mat.zero_mul,
        Mat.add_zero, Mat.zero_add, ← Mat.mul_assoc]

/-! ## 5. §4 Four Hard Limits (Limits 1–4) -/

/-- Limit 1 (Second-moment distribution indistinguishability): Any two state distributions `s₁, s₂` sharing
    mean `E[s₁] = E[s₂]` and covariance `Σ_s` induce *identical* view means `E[h_m]` and blocks `Σ_{ij}`. -/
theorem limit1_second_moment_indistinguishability {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {M K : Nat} {D : Fin M → Nat}
    (A : (m : Fin M) → Mat (D m) K R)
    (s₁ s₂ : Ω → Vec K R) (ε : (m : Fin M) → Ω → Vec (D m) R)
    (hMeanEq : P.E s₁ = P.E s₂) (hCovEq : P.Cov s₁ s₁ = P.Cov s₂ s₂)
    (hA1_1 : CrossViewOrthogonal P s₁ ε) (hA1_2 : CrossViewOrthogonal P s₂ ε) :
    (∀ m, P.E (fun ω => obs (A m) (s₁ ω) (ε m ω)) = P.E (fun ω => obs (A m) (s₂ ω) (ε m ω))) ∧
    (∀ i j, i ≠ j →
      P.Cov (fun ω => obs (A i) (s₁ ω) (ε i ω)) (fun ω => obs (A j) (s₁ ω) (ε j ω)) =
      P.Cov (fun ω => obs (A i) (s₂ ω) (ε i ω)) (fun ω => obs (A j) (s₂ ω) (ε j ω))) ∧
    (∀ i,
      P.Cov (fun ω => obs (A i) (s₁ ω) (ε i ω)) (fun ω => obs (A i) (s₁ ω) (ε i ω)) =
      P.Cov (fun ω => obs (A i) (s₂ ω) (ε i ω)) (fun ω => obs (A i) (s₂ ω) (ε i ω))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro m
    unfold obs
    rw [P.E_add, P.E_mulVec, hMeanEq, ← P.E_mulVec, ← P.E_add]
  · intro i j hij
    rw [off_diag_annihilation P A s₁ ε hA1_1 hij,
        off_diag_annihilation P A s₂ ε hA1_2 hij, hCovEq]
  · intro i
    rw [diag_cov_split P A s₁ ε hA1_1 i,
        diag_cov_split P A s₂ ε hA1_2 i, hCovEq]

/-- Limit 2 (Two-view barrier): Two-view rescaling `(α A₁, α⁻¹ A₂)` preserves all four covariance blocks
    `(Σ₁₁, Σ₁₂, Σ₂₁, Σ₂₂)` identically while scaling `P'₁ = α² P₁`. -/
theorem limit2_two_view_nonidentifiability {D₁ D₂ K : Nat} {R : Type u} [CommRing R]
    (A₁ : Mat D₁ K R) (A₂ : Mat D₂ K R) (Sigma_s : Mat K K R)
    (Ψ₁ : Mat D₁ D₁ R) (Ψ₂ : Mat D₂ D₂ R) {α α_inv : R} (hα : α * α_inv = 1) :
    let P₁ := A₁ * Sigma_s * (A₁)ᵀ
    let P₂ := A₂ * Sigma_s * (A₂)ᵀ
    let A'₁ := Mat.smul α A₁
    let A'₂ := Mat.smul α_inv A₂
    let P'₁ := A'₁ * Sigma_s * (A'₁)ᵀ
    let P'₂ := A'₂ * Sigma_s * (A'₂)ᵀ
    let Ψ'₁ := Ψ₁ + Mat.smul (1 - α * α) P₁
    let Ψ'₂ := Ψ₂ + Mat.smul (1 - α_inv * α_inv) P₂
    A'₁ * Sigma_s * (A'₂)ᵀ = A₁ * Sigma_s * (A₂)ᵀ ∧
    A'₂ * Sigma_s * (A'₁)ᵀ = A₂ * Sigma_s * (A₁)ᵀ ∧
    P'₁ + Ψ'₁ = P₁ + Ψ₁ ∧
    P'₂ + Ψ'₂ = P₂ + Ψ₂ ∧
    P'₁ = Mat.smul (α * α) P₁ ∧
    P'₂ = Mat.smul (α_inv * α_inv) P₂ := by
  dsimp only
  have hScale : ∀ {d₁ d₂ : Nat} (c₁ c₂ : R) (X : Mat d₁ K R) (Y : Mat d₂ K R),
      Mat.smul c₁ X * Sigma_s * (Mat.smul c₂ Y)ᵀ = Mat.smul (c₁ * c₂) (X * Sigma_s * Yᵀ) := by
    intro d₁ d₂ c₁ c₂ X Y
    rw [Mat.transpose_smul, Mat.smul_mul, Mat.smul_mul, Mat.mul_smul]
    funext i j
    exact (CommRing.mul_assoc c₁ c₂ ((X * Sigma_s * Yᵀ) i j)).symm
  have hP1 := hScale α α A₁ A₁
  have hP2 := hScale α_inv α_inv A₂ A₂
  have h12 : Mat.smul α A₁ * Sigma_s * (Mat.smul α_inv A₂)ᵀ = A₁ * Sigma_s * (A₂)ᵀ := by
    rw [hScale α α_inv A₁ A₂, hα]
    funext i j; exact CommRing.one_mul _
  have h21 : Mat.smul α_inv A₂ * Sigma_s * (Mat.smul α A₁)ᵀ = A₂ * Sigma_s * (A₁)ᵀ := by
    rw [hScale α_inv α A₂ A₁, CommRing.mul_comm α_inv α, hα]
    funext i j; exact CommRing.one_mul _
  have hCancel : ∀ {d : Nat} (c2 : R) (P Ψ : Mat d d R),
      Mat.smul c2 P + (Ψ + Mat.smul (1 - c2) P) = P + Ψ := by
    intro d c2 P Ψ
    funext i j
    change c2 * P i j + (Ψ i j + (1 - c2) * P i j) = P i j + Ψ i j
    calc c2 * P i j + (Ψ i j + (1 - c2) * P i j)
        = (c2 * P i j + (1 - c2) * P i j) + Ψ i j := by
            rw [CommRing.add_comm (Ψ i j), ← CommRing.add_assoc]
      _ = (c2 + (1 - c2)) * P i j + Ψ i j := by rw [← CommRing.right_distrib]
      _ = P i j + Ψ i j := by
            rw [CommRing.add_comm c2 (1 - c2), RingLemmas.sub_add_cancel, CommRing.one_mul]
  refine ⟨h12, h21, ?_, ?_, hP1, hP2⟩
  · rw [hP1]; exact hCancel (α * α) _ Ψ₁
  · rw [hP2]; exact hCancel (α_inv * α_inv) _ Ψ₂

/-- Limit 3 (Shared confounders — failure of (A1)): Any disturbance `c` entering `≥ 2` views via `B_m c`
    adds `B_i Σ_c B_jᵀ` to off-diagonal blocks `Σ_{ij}` (`i ≠ j`), and across `≥ 3` merges into Part 1. -/
theorem limit3_universal_confounder {Ω : Type v} {R : Type u} [CommRing R]
    (P : ExpectationCovSpace Ω R) {M K Kc : Nat} {D : Fin M → Nat}
    (A : (m : Fin M) → Mat (D m) K R) (B : (m : Fin M) → Mat (D m) Kc R)
    (s : Ω → Vec K R) (c : Ω → Vec Kc R) (ε : (m : Fin M) → Ω → Vec (D m) R)
    (hA1_s : CrossViewOrthogonal P s ε) (hA1_c : CrossViewOrthogonal P c ε)
    (hsc : P.Cov s c = 0) (hcs : P.Cov c s = 0) {i j : Fin M} (hij : i ≠ j) :
    P.Cov (fun ω => Mat.mulVec (A i) (s ω) + Mat.mulVec (B i) (c ω) + ε i ω)
          (fun ω => Mat.mulVec (A j) (s ω) + Mat.mulVec (B j) (c ω) + ε j ω) =
      A i * P.Cov s s * (A j)ᵀ + B i * P.Cov c c * (B j)ᵀ := by
  rw [P.Cov_add_left, P.Cov_add_left,
      P.Cov_add_right, P.Cov_add_right,
      P.Cov_add_right, P.Cov_add_right,
      P.Cov_add_right, P.Cov_add_right,
      P.Cov_mulVec_left, P.Cov_mulVec_right,
      P.Cov_mulVec_left, P.Cov_mulVec_right, hsc, Mat.zero_mul, Mat.mul_zero,
      P.Cov_mulVec_left, hA1_s.sig_err_orthog j, Mat.mul_zero,
      P.Cov_mulVec_left, P.Cov_mulVec_right, hcs, Mat.zero_mul, Mat.mul_zero,
      P.Cov_mulVec_left, P.Cov_mulVec_right,
      P.Cov_mulVec_left, hA1_c.sig_err_orthog j, Mat.mul_zero,
      P.Cov_mulVec_right, hA1_s.err_sig_orthog i, Mat.zero_mul,
      P.Cov_mulVec_right, hA1_c.err_sig_orthog i, Mat.zero_mul,
      hA1_s.err_orthog i j hij,
      Mat.add_zero, Mat.add_zero, Mat.zero_add, Mat.add_zero, Mat.add_zero, Mat.add_zero, Mat.add_zero,
      ← Mat.mul_assoc, ← Mat.mul_assoc]

/-- Limit 4a (Active in 0 views — preservation of independence under arbitrary post-processing):
    If `s_new` (on `Fin N_x`) is statistically independent of `h` (on `Fin N_h`), then for *every*
    post-hoc readout `f̂ : Fin N_h → Fin N_z` and functions `g, r`, `s_new` is independent of `f̂(h)`
    (`p(x, z) = p(x) p(z)`), joint expectations factorise (`E[g(s_new) r(f̂(h))] = E[g(s_new)] E[r(f̂(h))]`),
    and finite-table covariance vanishes (`Cov(g(s_new), r(f̂(h))) = 0`) whenever `∑_x p(x) = 1`. -/
theorem limit4_independence_preserved {N_x N_h N_z : Nat} {R : Type u} [CommRing R]
    (pX : Fin N_x → R) (pH : Fin N_h → R) (pXH : Fin N_x → Fin N_h → R)
    (hIndep : ∀ x y, pXH x y = pX x * pH y)
    (f_hat : Fin N_h → Fin N_z) (g : Fin N_x → R) (r : Fin N_z → R) :
    let pZ  := fun (z : Fin N_z) => finSum (fun y => if (f_hat y).1 = z.1 then pH y else 0)
    let pXZ := fun (x : Fin N_x) (z : Fin N_z) => finSum (fun y => if (f_hat y).1 = z.1 then pXH x y else 0)
    let EX  := finSum (fun x => pX x * g x)
    let EZ  := finSum (fun z => pZ z * r z)
    (∀ x z, pXZ x z = pX x * pZ z) ∧
    finSum (fun x => finSum (fun z => pXZ x z * (g x * r z))) = EX * EZ ∧
    (finSum pX = 1 →
      finSum (fun x => finSum (fun z => pXZ x z * ((g x - EX) * (r z - EZ)))) = 0) := by
  dsimp only
  let pZ  := fun (z : Fin N_z) => finSum (fun y => if (f_hat y).1 = z.1 then pH y else 0)
  let pXZ := fun (x : Fin N_x) (z : Fin N_z) => finSum (fun y => if (f_hat y).1 = z.1 then pXH x y else 0)
  have hProd : ∀ x z, pXZ x z = pX x * pZ z := by
    intro x z
    unfold pXZ pZ
    rw [mul_finSum]
    have h : (fun y : Fin N_h => if (f_hat y).1 = z.1 then pXH x y else 0) =
        (fun y : Fin N_h => pX x * (if (f_hat y).1 = z.1 then pH y else 0)) := by
      funext y
      cases Nat.decEq (f_hat y).1 z.1 with
      | isTrue heq => rw [ite_true_eq heq, ite_true_eq heq, hIndep x y]
      | isFalse hne => rw [ite_false_eq hne, ite_false_eq hne, RingLemmas.mul_zero]
    rw [h]
  have hFact : ∀ (g₀ : Fin N_x → R) (r₀ : Fin N_z → R),
      finSum (fun x => finSum (fun z => pXZ x z * (g₀ x * r₀ z))) =
        finSum (fun x => pX x * g₀ x) * finSum (fun z => pZ z * r₀ z) := by
    intro g₀ r₀
    let EZ₀ := finSum (fun z => pZ z * r₀ z)
    have hOuter : (fun x => finSum (fun z => pXZ x z * (g₀ x * r₀ z))) =
        (fun x => (pX x * g₀ x) * EZ₀) := by
      funext x
      have hz : (fun z => pXZ x z * (g₀ x * r₀ z)) = (fun z => (pX x * g₀ x) * (pZ z * r₀ z)) := by
        funext z
        rw [hProd x z]
        calc (pX x * pZ z) * (g₀ x * r₀ z)
            = pX x * (pZ z * (g₀ x * r₀ z)) := CommRing.mul_assoc _ _ _
          _ = pX x * ((pZ z * g₀ x) * r₀ z) := by rw [← CommRing.mul_assoc (pZ z) (g₀ x) (r₀ z)]
          _ = pX x * ((g₀ x * pZ z) * r₀ z) := by rw [CommRing.mul_comm (pZ z) (g₀ x)]
          _ = pX x * (g₀ x * (pZ z * r₀ z)) := by rw [CommRing.mul_assoc (g₀ x) (pZ z) (r₀ z)]
          _ = (pX x * g₀ x) * (pZ z * r₀ z) := (CommRing.mul_assoc _ _ _).symm
      rw [hz, ← mul_finSum]
    rw [hOuter, ← finSum_mul]
  refine ⟨hProd, hFact g r, ?_⟩
  intro hpX1
  let EX := finSum (fun x => pX x * g x)
  let EZ := finSum (fun z => pZ z * r z)
  rw [hFact (fun x => g x - EX) (fun z => r z - EZ)]
  have hSubX : (fun x => pX x * (g x - EX)) = (fun x => pX x * g x - pX x * EX) := by
    funext x; exact RingLemmas.mul_sub _ _ _
  rw [hSubX, finSum_sub, ← finSum_mul pX EX, hpX1, CommRing.one_mul]
  change (EX - EX) * finSum (fun z => pZ z * (r z - EZ)) = 0
  rw [RingLemmas.sub_self, RingLemmas.zero_mul]

/-- Limit 4b (Unobserved or unexcited modes — per-mode failure of (A2) or (A3)):
    1. Unexcited support (`s_new = 0`): `A_m s_prev + A_{m,new} 0 + ε_m = obs A_m s_prev ε_m` (drops `A_{m,new}`).
    2. Off-diagonal annihilation (`A_{i,new} = 0 ∨ A_{j,new} = 0 ∨ Σ_new = 0`): `Σ_{ij}` vanishes identically along `s_new`.
    3. Single-view confounding: any single view `m*` carrying `s_new` absorbs `A_{m*,new} Σ_new A_{m*,new}ᵀ` into `Ψ_{m*}`. -/
theorem limit4_unobserved_or_unexcited {D_i D_j D_m K K_new : Nat} {R : Type u} [CommRing R]
    (A_i : Mat D_i K R) (A_j : Mat D_j K R) (A_m : Mat D_m K R)
    (A_i_new : Mat D_i K_new R) (A_j_new : Mat D_j K_new R) (A_m_new : Mat D_m K_new R)
    (Sigma_prev : Mat K K R) (Sigma_new : Mat K_new K_new R) (Ψ_m : Mat D_m D_m R)
    (s_prev : Vec K R) (ε_m : Vec D_m R)
    (hVanish : A_i_new = 0 ∨ A_j_new = 0 ∨ Sigma_new = 0) :
    (Mat.mulVec A_m s_prev + Mat.mulVec A_m_new 0 + ε_m = obs A_m s_prev ε_m) ∧
    (A_i * Sigma_prev * (A_j)ᵀ + A_i_new * Sigma_new * (A_j_new)ᵀ = A_i * Sigma_prev * (A_j)ᵀ) ∧
    ((A_m * Sigma_prev * (A_m)ᵀ + A_m_new * Sigma_new * (A_m_new)ᵀ) + Ψ_m =
      A_m * Sigma_prev * (A_m)ᵀ + (A_m_new * Sigma_new * (A_m_new)ᵀ + Ψ_m)) := by
  refine ⟨by unfold obs; rw [Mat.mulVec_zero, Vec.add_zero], ?_, Mat.add_assoc _ _ _⟩
  cases hVanish with
  | inl hi =>
    rw [hi, Mat.zero_mul, Mat.zero_mul, Mat.add_zero]
  | inr hrest =>
    cases hrest with
    | inl hj =>
      have hjT : (A_j_new)ᵀ = 0 := by rw [hj]; rfl
      rw [hjT, Mat.mul_zero, Mat.add_zero]
    | inr hs =>
      rw [hs, Mat.mul_zero, Mat.zero_mul, Mat.add_zero]

end MinimalCore

-- Kernel axiom verification (`0 sorry`, `0` custom axioms):
#print axioms MinimalCore.offset_identifiable_M1
#print axioms MinimalCore.off_diag_annihilation
#print axioms MinimalCore.diag_cov_split
#print axioms MinimalCore.matrix_three_cornered_hat
#print axioms MinimalCore.rational_aligned_lenses_and_glasses
#print axioms MinimalCore.self_block_lens_bias
#print axioms MinimalCore.full_rank_gram_left_inverse
#print axioms MinimalCore.inner_gen_inverse_proj_col
#print axioms MinimalCore.coordinate_change_invariance
#print axioms MinimalCore.over_identification
#print axioms MinimalCore.singular_signal_zero_baseline_spread
#print axioms MinimalCore.fusion_completion_of_squares
#print axioms MinimalCore.fusion_unique_minimizer
#print axioms MinimalCore.missing_coord_zero_pad_equiv
#print axioms MinimalCore.delta_sq_regime_conflict_split
#print axioms MinimalCore.signal_to_total_cov_ratio
#print axioms MinimalCore.woodbury_precision_identity
#print axioms MinimalCore.joint_precision_quadForm_identity
#print axioms MinimalCore.fusion_error_orthogonality
#print axioms MinimalCore.fusion_error_covariance
#print axioms MinimalCore.fusion_linear_optimality
#print axioms MinimalCore.ensemble_cov_strictly_smaller
#print axioms MinimalCore.decoded_basis_invariant
#print axioms MinimalCore.fusion_readout_orthogonality
#print axioms MinimalCore.target_readout_identification
#print axioms MinimalCore.target_readout_deploy
#print axioms MinimalCore.limit1_second_moment_indistinguishability
#print axioms MinimalCore.limit2_two_view_nonidentifiability
#print axioms MinimalCore.limit3_universal_confounder
#print axioms MinimalCore.limit4_independence_preserved
#print axioms MinimalCore.limit4_unobserved_or_unexcited
