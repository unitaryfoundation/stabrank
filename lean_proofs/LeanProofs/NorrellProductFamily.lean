/-
Generalized deduplicated ternary-code product stabilizer-rank upper bounds for
tensor powers of the qutrit Norrell magic state `|N⟩ = (|0⟩ + |1⟩ - 2|2⟩) / √6`.

For ALL natural numbers `t, s : ℕ`, writing `m = 3 * t + s`, we prove:

  stabRank IsProdStab3 (norrellVec (3 * t + s)) ≤ norrellProdBound t s
  stabRankP 3 (norrellVec (3 * t + s))          ≤ norrellProdBound t s
  stabRank IsStab (norrellVec (3 * t + s))      ≤ norrellProdBound t s

where `IsProdStab3` requires every term to be a pure tensor product of
single-qutrit stabilizer states (`IsStabP 3`), and

  norrellProdBound t s =
    3 ^ (t + 1) + ∑_{j=0}^{t} ∑_{l=0}^{s} 1[3 ≤ (t - j) + (s - l)] · C(t,j) · C(s,l) · 3 ^ j.

In the pure-triple family (`s = 0`, `t ≥ 3`), we also prove the closed form:
  2 * (norrellProdBound t 0 : ℤ) = 2 * 4 ^ t - (t + 9) * (t - 4) * 3 ^ (t - 2).

Key instantiations (all verified with zero `sorry` and zero `native_decide`):
- `m = 2`  (`t = 0, s = 2`): `rank ≤ 3`
- `m = 5`  (`t = 1, s = 2`): `rank ≤ 10`   (`γ ≤ log₃(10)/5 ≈ 0.419181`, matches PR #171/#194)
- `m = 8`  (`t = 2, s = 2`): `rank ≤ 36`   (`γ < 0.407733`, matches Pullagurla 2026-12-04,
                                             doi:10.5281/zenodo.24829791; first Lean 4 proof)
- `m = 10` (`t = 3, s = 1`): `rank ≤ 92`   (matches Pullagurla 2026-12-04)
- `m = 13` (`t = 4, s = 1`): `rank ≤ 323`  (first strict improvement over `m = 8, rank = 36`)
- `m = 15` (`t = 5, s = 0`): `rank ≤ 835`
- `m = 16` (`t = 5, s = 1`): `rank ≤ 1211`
- `m = 18` (`t = 6, s = 0`): `rank ≤ 2881`
- `m = 21` (`t = 7, s = 0`): `rank ≤ 10552` (`γ < 0.401549`, base `< 1.554488`,
                                              `log₂(10552)/21 < 0.636440`)

Proof strategy:
Write `norrellAmp1 v = norScalar * norA v` with `norA = (1, 1, -2)` and `norB = (-1, -1, -1)`.
The four single-qutrit states `norB` and `norP k := norA + ω₃^k * norB` (`k ∈ ZMod 3`) are
exact nonzero scalar multiples of 1-qutrit stabilizer states (`|2⟩`, `|+⟩`, and two diagonal
quadratic-phase states). Triple phase averaging produces
`Ψ₃(k) = (1/3) ∑_{u ∈ ZMod 3} norP u ⊗ norP u ⊗ norP (u + k) = norA^{⊗3} + ω₃^k norB^{⊗3}`
using 3 product terms. Applying a single outer mod-3 phase average across `t` triples and `s`
singletons isolates `∏ X_i` plus cross-terms of weight `3 ≤ |K|` with `3 ∣ |K|`. Substituting
`X_i = (X_i + Y_i) - Y_i` on `Kᶜ` and collecting by `M = K ∪ J` (`|M| ≥ 3`) deduplicates all
remaining cross-terms into `∑_{|M| ≥ 3} c(|M|) (∏_{i ∉ M} (X_i + Y_i)) (∏_{i ∈ M} Y_i)`.
-/
import LeanProofs.ReflectQutrit
import LeanProofs.Stabilizer.TensorP
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Order.LiminfLimsup

namespace StabRank

open Stabilizer
open scoped BigOperators

/-! ### 1. Pure product stabilizer predicate and inclusion into `IsStabP 3` -/

/-- A `3^n`-dimensional vector is a pure product of `n` single-qutrit stabilizer states
    (each carrying its own nonzero complex scalar, matching `IsStabP 3`). -/
def IsProdStab3 {n : ℕ} (v : Fin (3 ^ n) → ℂ) : Prop :=
  ∃ f : Fin n → (ZMod 3 → ℂ),
    (∀ i, IsStabP 3 (fun idx : Fin (3 ^ 1) => f i (digitsP 3 1 idx 0))) ∧
    v = fun idx => ∏ i, f i (digitsP 3 n idx i)

/-- Every pure product of single-qutrit stabilizer states is an `n`-qutrit stabilizer state. -/
theorem IsProdStab3.toIsStabP {n : ℕ} {v : Fin (3 ^ n) → ℂ} (hv : IsProdStab3 v) :
    IsStabP 3 v := by
  obtain ⟨f, hf, rfl⟩ := hv
  induction n with
  | zero =>
    refine ⟨1, 0, Fin.elim0, Fin.elim0, fun i _ => Fin.elim0 i, Fin.elim0,
      one_ne_zero, Function.injective_of_subsingleton _, ?_⟩
    funext idx
    rw [stabVecP_zero, one_mul, if_pos (Subsingleton.elim _ _)]
    simp
  | succ n ih =>
    let vL : Fin (3 ^ n) → ℂ :=
      fun idx => ∏ i : Fin n, f i.castSucc (digitsP 3 n idx i)
    let vR : Fin (3 ^ 1) → ℂ :=
      fun idx => f (Fin.last n) (digitsP 3 1 idx 0)
    have hL : IsStabP 3 vL := ih (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have hR : IsStabP 3 vR := hf (Fin.last n)
    have heq : (fun idx : Fin (3 ^ (n + 1)) => ∏ i : Fin (n + 1), f i (digitsP 3 (n + 1) idx i))
        = tensorP 3 vL vR := by
      funext idx
      simp only [tensorP, vL, vR, Equiv.apply_symm_apply, splitLP, splitRP, Fin.prod_univ_castSucc]
      rfl
    rw [heq]
    exact hL.tensor hR

/-- Upper bound on product stabilizer rank (and hence `stabRankP 3` and `stabRank IsStab`)
    from an indexed finite family of pure product stabilizer vectors. -/
theorem prodStabRank_le_of_family {n : ℕ} {ι : Type*} [Fintype ι]
    (σ : ι → (Fin (3 ^ n) → ℂ)) (α : ι → ℂ)
    (hσ : ∀ j, IsProdStab3 (σ j))
    {ψ : Fin (3 ^ n) → ℂ} (h : ψ = ∑ j, α j • σ j) :
    Stabilizer.stabRank (IsProdStab3 (n := n)) ψ ≤ Fintype.card ι := by
  classical
  refine le_trans (Stabilizer.stabRank_le_of_decomp (S := Finset.univ.image σ) ?_ ?_)
    (le_trans Finset.card_image_le (by simp))
  · intro τ hτ
    obtain ⟨j, _, rfl⟩ := Finset.mem_image.mp hτ
    exact hσ j
  · rw [h]
    exact Submodule.sum_mem _ fun j _ =>
      Submodule.smul_mem _ _ (Submodule.subset_span (by simp))

/-- Any witness for `IsProdStab3` also gives the same upper bound for `stabRankP 3`. -/
theorem stabRankP_le_of_prod_family {n : ℕ} {ι : Type*} [Fintype ι]
    (σ : ι → (Fin (3 ^ n) → ℂ)) (α : ι → ℂ)
    (hσ : ∀ j, IsProdStab3 (σ j))
    {ψ : Fin (3 ^ n) → ℂ} (h : ψ = ∑ j, α j • σ j) :
    stabRankP 3 ψ ≤ Fintype.card ι := by
  classical
  refine le_trans (Stabilizer.stabRank_le_of_decomp (S := Finset.univ.image σ) ?_ ?_)
    (le_trans Finset.card_image_le (by simp))
  · intro τ hτ
    obtain ⟨j, _, rfl⟩ := Finset.mem_image.mp hτ
    exact (hσ j).toIsStabP
  · rw [h]
    exact Submodule.sum_mem _ fun j _ =>
      Submodule.smul_mem _ _ (Submodule.subset_span (by simp))

/-! ### 2. Single-qutrit stabilizer atoms for `norrellAmp1` -/

namespace NorrellProduct

/-- The single-qutrit Norrell normalization scalar `√2 · √3 / 6 = 1 / √6`. -/
noncomputable def norScalar : ℂ :=
  (Real.sqrt 2 : ℂ) * (Real.sqrt 3 : ℂ) / 6

/-- Unnormalized Norrell digit vector `(1, 1, -2)` matching `norrellAmp1`. -/
noncomputable def norA (v : ZMod 3) : ℂ :=
  ((norZ v : ℤ) : ℂ)

/-- Unnormalized negated `|+⟩` vector `(-1, -1, -1)`. -/
def norB (_ : ZMod 3) : ℂ := -1

/-- The three phase-twisted atoms `norP k = norA + ω₃^k · norB` (`k ∈ ZMod 3`). -/
noncomputable def norP (k : ZMod 3) (v : ZMod 3) : ℂ :=
  norA v + omega3 ^ k.val * norB v

theorem norrellAmp1_eq_norScalar_mul_norA (v : ZMod 3) :
    norrellAmp1 v = norScalar * norA v :=
  norrellAmp1_eq v

theorem one_sub_omega3_ne_zero : (1 : ℂ) - omega3 ≠ 0 := by
  intro h
  have h1 : omega3 = 1 := by linear_combination -h
  have h2 := omega3_sq_add_omega3_add_one
  rw [h1] at h2
  norm_num at h2

theorem one_sub_omega3_sq_ne_zero : (1 : ℂ) - omega3 ^ 2 ≠ 0 := by
  intro h
  have hsq : omega3 ^ 2 = 1 := by linear_combination -h
  have h1 : omega3 = 1 := by
    have h3 := omega3_pow_three
    calc omega3 = omega3 * 1 := (mul_one _).symm
      _ = omega3 * omega3 ^ 2 := by rw [hsq]
      _ = omega3 ^ 3 := by ring
      _ = 1 := h3
  have h2 := omega3_sq_add_omega3_add_one
  rw [h1] at h2
  norm_num at h2

private theorem affinePtP_id1_inj :
    Function.Injective (affinePtP (p := 3) (n := 1) (k := 1) 0 ![![1]]) :=
  affinePtP_injective_of_pivots 0 ![![1]] ![0] (by decide +kernel)

private theorem stabVecP_1_1 (q : ZMod 3) (l : ZMod (stabPeriod 3)) (x : Fin 1 → ZMod 3) :
    stabVecP 3 1 1 0 ![![1]] ![![q]] ![l] x =
      omega3 ^ (q.val * (x 0).val * (x 0).val + l.val * (x 0).val) := by
  have hpt : ∀ y : Fin 1 → ZMod 3, affinePtP (p := 3) 0 ![![1]] y = y := by
    intro y; funext i; fin_cases i; simp [affinePtP]
  unfold stabVecP
  simp only [hpt]
  rw [Finset.sum_eq_single x]
  · simp [quadPhaseP, zeta_three, stabPeriod_three]
  · intro y _ hyx; rw [if_neg (Ne.symm hyx)]
  · simp

theorem norB_isStabP :
    IsStabP 3 (fun idx : Fin (3 ^ 1) => norB (digitsP 3 1 idx 0)) := by
  refine ⟨-1, 1, 0, ![![1]], ![![0]], ![0], by norm_num, affinePtP_id1_inj, ?_⟩
  funext idx
  rw [stabVecP_1_1]
  simp [norB]

theorem norP_zero_isStabP :
    IsStabP 3 (fun idx : Fin (3 ^ 1) => norP 0 (digitsP 3 1 idx 0)) := by
  refine ⟨-3, 0, ![2], Fin.elim0, fun i _ => Fin.elim0 i, Fin.elim0,
    by norm_num, Function.injective_of_subsingleton _, ?_⟩
  funext idx
  rw [stabVecP_zero]
  have hiff : digitsP 3 1 idx = ![2] ↔ digitsP 3 1 idx 0 = 2 := by
    constructor
    · intro h; simpa using congrFun h 0
    · intro h; funext i; fin_cases i; exact h
  rw [if_congr hiff rfl rfl]
  generalize digitsP 3 1 idx 0 = v
  rcases zmod3_cases v with rfl | rfl | rfl <;>
    simp [norP, norA, norB, norZ_zero, norZ_one, norZ_two,
      show (0 : ZMod 3) ≠ 2 by decide, show (1 : ZMod 3) ≠ 2 by decide]
  norm_num

theorem norP_one_isStabP :
    IsStabP 3 (fun idx : Fin (3 ^ 1) => norP 1 (digitsP 3 1 idx 0)) := by
  refine ⟨1 - omega3, 1, 0, ![![1]], ![![1]], ![2],
    one_sub_omega3_ne_zero, affinePtP_id1_inj, ?_⟩
  funext idx
  rw [stabVecP_1_1]
  generalize digitsP 3 1 idx 0 = v
  rcases zmod3_cases v with rfl | rfl | rfl
  · simp [norP, norA, norB, norZ_zero, ZMod.val_one]; ring
  · have hm : ((1 : ZMod 3).val * (1 : ZMod 3).val * (1 : ZMod 3).val
        + (2 : ZMod (stabPeriod 3)).val * (1 : ZMod 3).val) % 3 = 0 % 3 := by decide
    rw [omega3_pow_eq_of_mod hm]
    simp [norP, norA, norB, norZ_one, ZMod.val_one]; ring
  · have hm : ((1 : ZMod 3).val * (2 : ZMod 3).val * (2 : ZMod 3).val
        + (2 : ZMod (stabPeriod 3)).val * (2 : ZMod 3).val) % 3 = 2 % 3 := by decide
    rw [omega3_pow_eq_of_mod hm]
    simp only [norP, norA, norB, norZ_two, Int.cast_neg, Int.cast_ofNat, ZMod.val_one, pow_one]
    have h2 := omega3_sq_add_omega3_add_one
    have h3 := omega3_pow_three
    linear_combination h3 - h2

theorem norP_two_isStabP :
    IsStabP 3 (fun idx : Fin (3 ^ 1) => norP 2 (digitsP 3 1 idx 0)) := by
  refine ⟨1 - omega3 ^ 2, 1, 0, ![![1]], ![![2]], ![1],
    one_sub_omega3_sq_ne_zero, affinePtP_id1_inj, ?_⟩
  funext idx
  rw [stabVecP_1_1]
  have hv2 : (2 : ZMod 3).val = 2 := rfl
  generalize digitsP 3 1 idx 0 = v
  rcases zmod3_cases v with rfl | rfl | rfl
  · simp [norP, norA, norB, norZ_zero, hv2]; ring
  · have hm : ((2 : ZMod 3).val * (1 : ZMod 3).val * (1 : ZMod 3).val
        + (1 : ZMod (stabPeriod 3)).val * (1 : ZMod 3).val) % 3 = 0 % 3 := by decide
    rw [show omega3 ^ ((2 : ZMod 3).val * (1 : ZMod 3).val * (1 : ZMod 3).val
        + (1 : ZMod (stabPeriod 3)).val * (1 : ZMod 3).val) = omega3 ^ 0 from
      omega3_pow_eq_of_mod hm]
    simp [norP, norA, norB, norZ_one, hv2]; ring
  · have hm : ((2 : ZMod 3).val * (2 : ZMod 3).val * (2 : ZMod 3).val
        + (1 : ZMod (stabPeriod 3)).val * (2 : ZMod 3).val) % 3 = 1 % 3 := by decide
    rw [show omega3 ^ ((2 : ZMod 3).val * (2 : ZMod 3).val * (2 : ZMod 3).val
        + (1 : ZMod (stabPeriod 3)).val * (2 : ZMod 3).val) = omega3 ^ 1 from
      omega3_pow_eq_of_mod hm]
    simp only [norP, norA, norB, norZ_two, Int.cast_neg, Int.cast_ofNat, hv2, pow_one]
    have h2 := omega3_sq_add_omega3_add_one
    have h3 := omega3_pow_three
    linear_combination h3 - h2

theorem norP_isStabP (k : ZMod 3) :
    IsStabP 3 (fun idx : Fin (3 ^ 1) => norP k (digitsP 3 1 idx 0)) := by
  rcases zmod3_cases k with rfl | rfl | rfl
  · exact norP_zero_isStabP
  · exact norP_one_isStabP
  · exact norP_two_isStabP

/-! ### 3. Cube-root orthogonality and the triple-block identity -/

theorem sum_zmod3 (f : ZMod 3 → ℂ) :
    ∑ u : ZMod 3, f u = f 0 + f 1 + f 2 := by
  rw [show (Finset.univ : Finset (ZMod 3)) = {0, 1, 2} by decide +kernel,
    Finset.sum_insert (by decide), Finset.sum_insert (by decide), Finset.sum_singleton]
  ring

theorem third_sum_omega3_pow (m : ℕ) :
    (1 / 3 : ℂ) * ∑ u : ZMod 3, (omega3 ^ u.val) ^ m = if 3 ∣ m then 1 else 0 := by
  rw [sum_zmod3]
  have h0 : ((0 : ZMod 3).val) = 0 := rfl
  have h1 : ((1 : ZMod 3).val) = 1 := rfl
  have h2 : ((2 : ZMod 3).val) = 2 := rfl
  simp only [h0, h1, h2, pow_zero, one_pow, pow_one, ← pow_mul]
  have hr : m % 3 = 0 ∨ m % 3 = 1 ∨ m % 3 = 2 := by omega
  rcases hr with h | h | h
  · have hdvd : 3 ∣ m := Nat.dvd_of_mod_eq_zero h
    rw [if_pos hdvd]
    have hm1 : omega3 ^ m = 1 := by
      rw [omega3_pow_eq_of_mod (b := 0) (by omega), pow_zero]
    have hm2 : omega3 ^ (2 * m) = 1 := by
      rw [omega3_pow_eq_of_mod (b := 0) (by omega), pow_zero]
    rw [hm1, hm2]; norm_num
  · have hndvd : ¬ 3 ∣ m := by omega
    rw [if_neg hndvd]
    have hm1 : omega3 ^ m = omega3 := by
      rw [omega3_pow_eq_of_mod (b := 1) (by omega), pow_one]
    have hm2 : omega3 ^ (2 * m) = omega3 ^ 2 :=
      omega3_pow_eq_of_mod (b := 2) (by omega)
    rw [hm1, hm2]
    linear_combination (1 / 3 : ℂ) * omega3_sq_add_omega3_add_one
  · have hndvd : ¬ 3 ∣ m := by omega
    rw [if_neg hndvd]
    have hm1 : omega3 ^ m = omega3 ^ 2 := omega3_pow_eq_of_mod (b := 2) (by omega)
    have hm2 : omega3 ^ (2 * m) = omega3 := by
      rw [omega3_pow_eq_of_mod (b := 1) (by omega), pow_one]
    rw [hm1, hm2]
    linear_combination (1 / 3 : ℂ) * omega3_sq_add_omega3_add_one

/-- Triple-block phase averaging:
    `(1/3) ∑_{u ∈ ZMod 3} norP u x₀ · norP u x₁ · norP (u + k) x₂
      = norA x₀ · norA x₁ · norA x₂ + ω₃^k · (norB x₀ · norB x₁ · norB x₂)`. -/
theorem triple_phase_avg (k x0 x1 x2 : ZMod 3) :
    (1 / 3 : ℂ) * ∑ u : ZMod 3, norP u x0 * norP u x1 * norP (u + k) x2
      = norA x0 * norA x1 * norA x2
        + omega3 ^ k.val * (norB x0 * norB x1 * norB x2) := by
  have h2 := omega3_sq_add_omega3_add_one
  have h3 := omega3_pow_three
  have hv0 : (0 : ZMod 3).val = 0 := rfl
  have hv1 : (1 : ZMod 3).val = 1 := rfl
  have hv2 : (2 : ZMod 3).val = 2 := rfl
  rw [sum_zmod3]
  rcases zmod3_cases k with rfl | rfl | rfl <;>
    simp only [norP, add_zero, zero_add,
      show (1 : ZMod 3) + 1 = 2 by decide,
      show (1 : ZMod 3) + 2 = 0 by decide,
      show (2 : ZMod 3) + 1 = 0 by decide,
      show (2 : ZMod 3) + 2 = 1 by decide,
      hv0, hv1, hv2, pow_zero, pow_one]
  · linear_combination
      (1 / 3 : ℂ) * (norA x0 * norA x1 * norB x2 + norA x0 * norB x1 * norA x2
        + norB x0 * norA x1 * norA x2 + norA x0 * norB x1 * norB x2
        + norB x0 * norA x1 * norB x2 + norB x0 * norB x1 * norA x2) * h2
      + (1 / 3 : ℂ) * (norA x0 * norB x1 * norB x2 + norB x0 * norA x1 * norB x2
        + norB x0 * norB x1 * norA x2) * omega3 * h3
      + (1 / 3 : ℂ) * (norB x0 * norB x1 * norB x2) * (2 + omega3 ^ 3) * h3
  · linear_combination
      (1 / 3 : ℂ) * (norA x0 * norA x1 * norB x2 + norA x0 * norB x1 * norA x2
        + norB x0 * norA x1 * norA x2 + norA x0 * norB x1 * norB x2
        + norB x0 * norA x1 * norB x2 + norB x0 * norB x1 * norA x2) * h2
      + (1 / 3 : ℂ) * (norA x0 * norB x1 * norB x2 + norB x0 * norA x1 * norB x2) * h3
      + (1 / 3 : ℂ) * (norB x0 * norB x1 * norA x2) * omega3 * h3
      + (2 / 3 : ℂ) * (norB x0 * norB x1 * norB x2) * omega3 * h3
  · linear_combination
      (1 / 3 : ℂ) * (norA x0 * norA x1 * norB x2 + norA x0 * norB x1 * norA x2
        + norB x0 * norA x1 * norA x2 + norA x0 * norB x1 * norB x2
        + norB x0 * norA x1 * norB x2 + norB x0 * norB x1 * norA x2) * h2
      + (1 / 3 : ℂ) * (norA x0 * norB x1 * norB x2 + norB x0 * norA x1 * norB x2) * h3
      + (1 / 3 : ℂ) * (norB x0 * norB x1 * norA x2) * omega3 * h3
      + (1 / 3 : ℂ) * (norB x0 * norB x1 * norB x2) * omega3 ^ 2 * h3

/-! ### 4. Universal outer phase-averaging + inclusion-exclusion identity -/

/-- Exact integer inclusion-exclusion coefficient:
    `c(u) = - ∑_{3 ≤ k ≤ u, 3 ∣ k} C(u, k) · (-1)^(u - k)`. -/
def inclExclCoeff (u : ℕ) : ℤ :=
  - ∑ k ∈ (Finset.range (u + 1)).filter (fun k => 3 ∣ k ∧ 3 ≤ k),
      (u.choose k : ℤ) * (-1) ^ (u - k)

theorem sum_powerset_eq_inclExclCoeff {α : Type*} (M : Finset α) :
    - ∑ K ∈ M.powerset.filter (fun K => 3 ∣ K.card ∧ 3 ≤ K.card),
        (-1 : ℂ) ^ (M.card - K.card)
      = (inclExclCoeff M.card : ℂ) := by
  classical
  unfold inclExclCoeff
  push_cast
  congr 1
  have hmaps : ∀ K ∈ M.powerset.filter (fun K => 3 ∣ K.card ∧ 3 ≤ K.card),
      K.card ∈ (Finset.range (M.card + 1)).filter (fun k => 3 ∣ k ∧ 3 ≤ k) := by
    intro K hK
    simp only [Finset.mem_filter, Finset.mem_powerset, Finset.mem_range] at hK ⊢
    exact ⟨Nat.lt_succ_of_le (Finset.card_le_card hK.1), hK.2⟩
  rw [← Finset.sum_fiberwise_of_maps_to hmaps]
  refine Finset.sum_congr rfl fun k hk => ?_
  simp only [Finset.mem_filter, Finset.mem_range] at hk
  have hfib : (M.powerset.filter (fun K => 3 ∣ K.card ∧ 3 ≤ K.card)).filter
      (fun K => K.card = k) = M.powersetCard k := by
    ext K
    simp only [Finset.mem_filter, Finset.mem_powerset, Finset.mem_powersetCard]
    constructor
    · rintro ⟨⟨hsub, _⟩, hcard⟩; exact ⟨hsub, hcard⟩
    · rintro ⟨hsub, hcard⟩; exact ⟨⟨hsub, hcard ▸ hk.2⟩, hcard⟩
  rw [hfib]
  trans ∑ _K ∈ M.powersetCard k, (-1 : ℂ) ^ (M.card - k)
  · refine Finset.sum_congr rfl fun K hK => ?_
    rw [(Finset.mem_powersetCard.mp hK).2]
  · rw [Finset.sum_const, Finset.card_powersetCard, nsmul_eq_mul]

/-- Universal phase-averaging expansion over any finite index type `α`. -/
theorem phase_avg_prod {α : Type*} [Fintype α] [DecidableEq α] (X Y : α → ℂ) :
    (1 / 3 : ℂ) * ∑ w : ZMod 3, ∏ i : α, (X i + omega3 ^ w.val * Y i)
      = ∑ K ∈ (Finset.univ : Finset (Finset α)).filter (fun K => 3 ∣ K.card),
          (∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i) := by
  have hexp : ∀ w : ZMod 3,
      ∏ i : α, (X i + omega3 ^ w.val * Y i)
        = ∑ K : Finset α, (omega3 ^ w.val) ^ K.card * ((∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i)) := by
    intro w
    simp_rw [add_comm (X _) (omega3 ^ w.val * Y _)]
    rw [Finset.prod_add]
    simp only [Finset.powerset_univ, Finset.prod_mul_distrib, Finset.prod_const]
    refine Finset.sum_congr rfl fun K _ => ?_
    rw [show (Finset.univ \ K : Finset α) = Kᶜ from rfl]
    ring
  simp_rw [hexp]
  rw [Finset.sum_comm, Finset.mul_sum]
  calc ∑ K : Finset α,
          (1 / 3 : ℂ) * ∑ w : ZMod 3,
            (omega3 ^ w.val) ^ K.card * ((∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i))
      = ∑ K : Finset α,
          ((1 / 3 : ℂ) * ∑ w : ZMod 3, (omega3 ^ w.val) ^ K.card)
            * ((∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i)) := by
        refine Finset.sum_congr rfl fun K _ => ?_
        rw [← Finset.sum_mul, mul_assoc]
    _ = ∑ K : Finset α,
          (if 3 ∣ K.card then (1 : ℂ) else 0) * ((∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i)) := by
        refine Finset.sum_congr rfl fun K _ => by rw [third_sum_omega3_pow]
    _ = ∑ K ∈ (Finset.univ : Finset (Finset α)).filter (fun K => 3 ∣ K.card),
          (∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i) := by
        rw [Finset.sum_filter]
        refine Finset.sum_congr rfl fun K _ => by split_ifs <;> simp

/-- Inclusion-exclusion expansion of a single cross term `(∏_{Kᶜ} X) (∏_K Y)`
    in terms of `(∏_{Mᶜ} (X + Y)) (∏_M Y)` over supersets `M ⊇ K`. -/
theorem cross_term_expand {α : Type*} [Fintype α] [DecidableEq α]
    (X Y : α → ℂ) (K : Finset α) :
    (∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i)
      = ∑ M ∈ (Finset.univ : Finset (Finset α)).filter (fun M => K ⊆ M),
          (-1 : ℂ) ^ (M.card - K.card) * ((∏ i ∈ Mᶜ, (X i + Y i)) * (∏ i ∈ M, Y i)) := by
  have hX : ∀ i, X i = (-Y i) + (X i + Y i) := fun i => by ring
  calc (∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i)
      = (∏ i ∈ Kᶜ, ((-Y i) + (X i + Y i))) * (∏ i ∈ K, Y i) := by
        simp_rw [← hX]
    _ = (∑ J ∈ Kᶜ.powerset, (∏ i ∈ Kᶜ \ J, (X i + Y i)) * (∏ i ∈ J, (-Y i)))
          * (∏ i ∈ K, Y i) := by
        rw [Finset.prod_add]
        refine congrArg (· * _) (Finset.sum_congr rfl fun J _ => mul_comm _ _)
    _ = ∑ J ∈ Kᶜ.powerset,
          (-1 : ℂ) ^ J.card * ((∏ i ∈ (K ∪ J)ᶜ, (X i + Y i)) * (∏ i ∈ K ∪ J, Y i)) := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun J hJ => ?_
        have hdisj : Disjoint K J := by
          rw [Finset.disjoint_left]
          intro i hiK hiJ
          exact (Finset.mem_compl.mp (Finset.mem_powerset.mp hJ hiJ)) hiK
        have hcompl : Kᶜ \ J = (K ∪ J)ᶜ := by
          ext i; simp
        rw [hcompl, Finset.prod_neg, Finset.prod_union hdisj]
        ring
    _ = ∑ M ∈ (Finset.univ : Finset (Finset α)).filter (fun M => K ⊆ M),
          (-1 : ℂ) ^ (M.card - K.card) * ((∏ i ∈ Mᶜ, (X i + Y i)) * (∏ i ∈ M, Y i)) := by
        refine Finset.sum_nbij (fun J => K ∪ J) ?_ ?_ ?_ ?_
        · intro J _
          simp [Finset.subset_union_left]
        · intro J₁ hJ₁ J₂ hJ₂ heq
          dsimp only at heq
          have hd₁ : Disjoint K J₁ := Disjoint.mono_right
            (Finset.mem_powerset.mp (Finset.mem_coe.mp hJ₁)) disjoint_compl_right
          have hd₂ : Disjoint K J₂ := Disjoint.mono_right
            (Finset.mem_powerset.mp (Finset.mem_coe.mp hJ₂)) disjoint_compl_right
          have h1 : (K ∪ J₁) \ K = J₁ := Finset.union_sdiff_cancel_left hd₁
          have h2 : (K ∪ J₂) \ K = J₂ := Finset.union_sdiff_cancel_left hd₂
          rw [← h1, ← h2, heq]
        · intro M hM
          simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and] at hM
          refine ⟨M \ K, ?_, Finset.union_sdiff_of_subset hM⟩
          simp only [Finset.mem_coe, Finset.mem_powerset]
          intro i hi
          exact Finset.mem_compl.mpr (Finset.mem_sdiff.mp hi).2
        · intro J hJ
          have hd : Disjoint K J := Disjoint.mono_right
            (Finset.mem_powerset.mp hJ) disjoint_compl_right
          rw [Finset.card_union_of_disjoint hd, Nat.add_sub_cancel_left]

/-- **Universal deduplicated ternary phase-averaging identity.**
    Holds for EVERY finite type `α` and arbitrary complex vectors `X, Y : α → ℂ`. -/
theorem universal_dedup_identity {α : Type*} [Fintype α] [DecidableEq α] (X Y : α → ℂ) :
    ∏ i : α, X i
      = (1 / 3 : ℂ) * ∑ w : ZMod 3, ∏ i : α, (X i + omega3 ^ w.val * Y i)
        + ∑ M ∈ (Finset.univ : Finset (Finset α)).filter (fun M => 3 ≤ M.card),
            (inclExclCoeff M.card : ℂ) * ((∏ i ∈ Mᶜ, (X i + Y i)) * (∏ i ∈ M, Y i)) := by
  have hsplit :
      (Finset.univ : Finset (Finset α)).filter (fun K => 3 ∣ K.card)
        = insert ∅ ((Finset.univ : Finset (Finset α)).filter
            (fun K => 3 ∣ K.card ∧ 3 ≤ K.card)) := by
    ext K
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    constructor
    · intro hd
      by_cases h0 : K = ∅
      · exact Or.inl h0
      · have hpos : 0 < K.card := Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr h0)
        exact Or.inr ⟨hd, by omega⟩
    · rintro (rfl | ⟨hd, _⟩)
      · simp
      · exact hd
  have hnotmem : (∅ : Finset α) ∉ (Finset.univ : Finset (Finset α)).filter
      (fun K => 3 ∣ K.card ∧ 3 ≤ K.card) := by
    simp
  have havg := phase_avg_prod X Y
  rw [hsplit, Finset.sum_insert hnotmem] at havg
  simp only [Finset.compl_empty, Finset.prod_empty, mul_one] at havg
  have hcorr :
      ∑ M ∈ (Finset.univ : Finset (Finset α)).filter (fun M => 3 ≤ M.card),
          (inclExclCoeff M.card : ℂ) * ((∏ i ∈ Mᶜ, (X i + Y i)) * (∏ i ∈ M, Y i))
        = - ∑ K ∈ (Finset.univ : Finset (Finset α)).filter (fun K => 3 ∣ K.card ∧ 3 ≤ K.card),
            (∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i) := by
    simp_rw [← sum_powerset_eq_inclExclCoeff, neg_mul, Finset.sum_neg_distrib]
    congr 1
    calc ∑ M ∈ (Finset.univ : Finset (Finset α)).filter (fun M => 3 ≤ M.card),
            (∑ K ∈ M.powerset.filter (fun K => 3 ∣ K.card ∧ 3 ≤ K.card),
              (-1 : ℂ) ^ (M.card - K.card))
              * ((∏ i ∈ Mᶜ, (X i + Y i)) * (∏ i ∈ M, Y i))
        = ∑ M : Finset α, ∑ K : Finset α,
            if 3 ∣ K.card ∧ 3 ≤ K.card ∧ K ⊆ M then
              (-1 : ℂ) ^ (M.card - K.card) * ((∏ i ∈ Mᶜ, (X i + Y i)) * (∏ i ∈ M, Y i))
            else 0 := by
          rw [Finset.sum_filter]
          refine Finset.sum_congr rfl fun M _ => ?_
          by_cases hM : 3 ≤ M.card
          · rw [if_pos hM, Finset.sum_mul, Finset.sum_filter]
            rw [show M.powerset = (Finset.univ : Finset (Finset α)).filter (fun K => K ⊆ M)
              by ext K; simp]
            rw [Finset.sum_filter]
            refine Finset.sum_congr rfl fun K _ => ?_
            by_cases h1 : K ⊆ M <;> by_cases h2 : 3 ∣ K.card ∧ 3 ≤ K.card <;>
              simp [h1, h2]
          · rw [if_neg hM]
            symm
            refine Finset.sum_eq_zero fun K _ => ?_
            rw [if_neg]
            rintro ⟨_, hK3, hsub⟩
            exact hM (le_trans hK3 (Finset.card_le_card hsub))
      _ = ∑ K : Finset α, ∑ M : Finset α,
            if 3 ∣ K.card ∧ 3 ≤ K.card ∧ K ⊆ M then
              (-1 : ℂ) ^ (M.card - K.card) * ((∏ i ∈ Mᶜ, (X i + Y i)) * (∏ i ∈ M, Y i))
            else 0 := Finset.sum_comm
      _ = ∑ K ∈ (Finset.univ : Finset (Finset α)).filter (fun K => 3 ∣ K.card ∧ 3 ≤ K.card),
            ∑ M ∈ (Finset.univ : Finset (Finset α)).filter (fun M => K ⊆ M),
              (-1 : ℂ) ^ (M.card - K.card) * ((∏ i ∈ Mᶜ, (X i + Y i)) * (∏ i ∈ M, Y i)) := by
          rw [Finset.sum_filter]
          refine Finset.sum_congr rfl fun K _ => ?_
          by_cases hK : 3 ∣ K.card ∧ 3 ≤ K.card
          · rw [if_pos hK, Finset.sum_filter]
            refine Finset.sum_congr rfl fun M _ => ?_
            by_cases hsub : K ⊆ M <;> simp [hK, hsub]
          · rw [if_neg hK]
            refine Finset.sum_eq_zero fun M _ => ?_
            rw [if_neg]
            rintro ⟨h1, h2, _⟩
            exact hK ⟨h1, h2⟩
      _ = ∑ K ∈ (Finset.univ : Finset (Finset α)).filter (fun K => 3 ∣ K.card ∧ 3 ≤ K.card),
            (∏ i ∈ Kᶜ, X i) * (∏ i ∈ K, Y i) := by
          refine Finset.sum_congr rfl fun K _ => (cross_term_expand X Y K).symm
  rw [hcorr]
  linear_combination -havg

/-! ### 5. The `(t, s)` generalized product-stabilizer rank bound `R(t, s)` -/

/-- Exact product stabilizer rank upper bound `R(t, s)` on `3 * t + s` copies of `|N⟩`. -/
def norrellProdBound (t s : ℕ) : ℕ :=
  3 ^ (t + 1) +
    ∑ j ∈ Finset.range (t + 1),
      ∑ l ∈ Finset.range (s + 1),
        if 3 ≤ (t - j) + (s - l) then t.choose j * s.choose l * 3 ^ j else 0

/-- Indexing equivalence splitting `Fin (3 * t + s)` into `t` triples (`Fin t × Fin 3`)
    and `s` singletons (`Fin s`). -/
def coordEquiv (t s : ℕ) : (Fin t × Fin 3) ⊕ Fin s ≃ Fin (3 * t + s) :=
  ((finProdFinEquiv (m := t) (n := 3)).trans (finCongr (Nat.mul_comm t 3))).sumCongr
    (Equiv.refl (Fin s)) |>.trans finSumFinEquiv

/-- The product of `g` over `Fin (3 * t + s)` splits into `t` triples and `s` singletons. -/
theorem prod_coordEquiv {t s : ℕ} (g : Fin (3 * t + s) → ℂ) :
    ∏ p : Fin (3 * t + s), g p
      = (∏ i : Fin t,
          g (coordEquiv t s (Sum.inl (i, 0)))
          * g (coordEquiv t s (Sum.inl (i, 1)))
          * g (coordEquiv t s (Sum.inl (i, 2))))
        * (∏ q : Fin s, g (coordEquiv t s (Sum.inr q))) := by
  rw [← Equiv.prod_comp (coordEquiv t s) g, Fintype.prod_sum_type, Fintype.prod_prod_type]
  congr 1
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [Fin.prod_univ_three]

/-- The finite index type of all pure-product stabilizer terms in the `(t, s)` decomposition:
    - `Sum.inl (w, u)`: outer parity check (`3 * 3^t = 3^(t+1)` terms),
    - `Sum.inr ⟨⟨(S, T), hU⟩, u⟩`: deduplicated correction layer (`3^|S|` terms per `(S, T)`
      with `(t - |S|) + (s - |T|) ≥ 3`). -/
abbrev CorrBase (t s : ℕ) : Type :=
  { p : Finset (Fin t) × Finset (Fin s) // 3 ≤ (t - p.1.card) + (s - p.2.card) }

abbrev TermIdx (t s : ℕ) : Type :=
  (ZMod 3 × (Fin t → ZMod 3)) ⊕ (Σ b : CorrBase t s, (b.1.1 → ZMod 3))

/-- Exact cardinality of `TermIdx t s` equals `norrellProdBound t s`. -/
theorem card_termIdx (t s : ℕ) : Fintype.card (TermIdx t s) = norrellProdBound t s := by
  classical
  unfold TermIdx norrellProdBound
  rw [Fintype.card_sum, Fintype.card_prod, ZMod.card, Fintype.card_fun, ZMod.card,
    Fintype.card_fin, ← pow_succ']
  congr 1
  rw [Fintype.card_sigma]
  simp only [Fintype.card_fun, ZMod.card, Fintype.card_coe]
  have hsub : ∑ x : CorrBase t s, 3 ^ x.1.1.card
      = ∑ p ∈ (Finset.univ : Finset (Finset (Fin t) × Finset (Fin s))).filter
          (fun p => 3 ≤ (t - p.1.card) + (s - p.2.card)), 3 ^ p.1.card := by
    refine Finset.sum_bij (fun x _ => x.1) ?_ ?_ ?_ ?_
    · intro x _; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, x.2⟩
    · intro x₁ _ x₂ _ h; exact Subtype.ext h
    · intro p hp; exact ⟨⟨p, (Finset.mem_filter.mp hp).2⟩, Finset.mem_univ _, rfl⟩
    · intro x _; rfl
  rw [hsub]
  rw [Finset.sum_filter, Fintype.sum_prod_type]
  have hmapsT : ∀ S ∈ (Finset.univ : Finset (Finset (Fin t))),
      S.card ∈ Finset.range (t + 1) := by
    intro S _; exact Finset.mem_range.mpr (Nat.lt_succ_of_le (by simpa using S.card_le_univ))
  have hmapsS : ∀ T ∈ (Finset.univ : Finset (Finset (Fin s))),
      T.card ∈ Finset.range (s + 1) := by
    intro T _; exact Finset.mem_range.mpr (Nat.lt_succ_of_le (by simpa using T.card_le_univ))
  rw [← Finset.sum_fiberwise_of_maps_to hmapsT]
  refine Finset.sum_congr rfl fun j _ => ?_
  trans ∑ S ∈ (Finset.univ : Finset (Finset (Fin t))).filter (fun S => S.card = j),
      ∑ l ∈ Finset.range (s + 1),
        if 3 ≤ (t - j) + (s - l) then s.choose l * 3 ^ j else 0
  · refine Finset.sum_congr rfl fun S hS => ?_
    have hj : S.card = j := (Finset.mem_filter.mp hS).2
    simp only [hj]
    rw [← Finset.sum_fiberwise_of_maps_to hmapsS]
    refine Finset.sum_congr rfl fun l _ => ?_
    have hfibS : (Finset.univ : Finset (Finset (Fin s))).filter (fun T => T.card = l)
        = (Finset.univ : Finset (Fin s)).powersetCard l := by
      ext T; simp [Finset.mem_powersetCard]
    rw [hfibS]
    trans ∑ _T ∈ (Finset.univ : Finset (Fin s)).powersetCard l,
        (if 3 ≤ (t - j) + (s - l) then 3 ^ j else 0)
    · refine Finset.sum_congr rfl fun T hT => by rw [(Finset.mem_powersetCard.mp hT).2]
    · rw [Finset.sum_const, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin,
        smul_eq_mul]
      split_ifs <;> simp
  · rw [Finset.sum_const]
    have hfibT : (Finset.univ : Finset (Finset (Fin t))).filter (fun S => S.card = j)
        = (Finset.univ : Finset (Fin t)).powersetCard j := by
      ext S; simp [Finset.mem_powersetCard]
    rw [hfibT, Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin,
      smul_eq_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    split_ifs <;> ring

/-- Single-qutrit factor map for each term `idx : TermIdx t s`, indexed via `coordEquiv`. -/
noncomputable def termFactorRaw (t s : ℕ) :
    TermIdx t s → ((Fin t × Fin 3) ⊕ Fin s) → (ZMod 3 → ℂ)
  | Sum.inl (w, u), Sum.inl (i, b) => if b = 2 then norP (u i + w) else norP (u i)
  | Sum.inl (w, _), Sum.inr _      => norP w
  | Sum.inr ⟨⟨(S, _), _⟩, u⟩, Sum.inl (i, _) =>
      if hi : i ∈ S then norP (u ⟨i, hi⟩) else norB
  | Sum.inr ⟨⟨(_, T), _⟩, _⟩, Sum.inr q =>
      if q ∈ T then norP 0 else norB

/-- Every single-qutrit factor in `termFactorRaw` satisfies `IsStabP 3`. -/
theorem termFactorRaw_isStabP (t s : ℕ) (idx : TermIdx t s)
    (c : (Fin t × Fin 3) ⊕ Fin s) :
    IsStabP 3 (fun v : Fin (3 ^ 1) => termFactorRaw t s idx c (digitsP 3 1 v 0)) := by
  rcases idx with ⟨w, u⟩ | ⟨⟨⟨S, T⟩, hU⟩, u⟩
  · rcases c with ⟨i, b⟩ | q
    · dsimp [termFactorRaw]; split_ifs <;> exact norP_isStabP _
    · exact norP_isStabP w
  · rcases c with ⟨i, b⟩ | q
    · dsimp [termFactorRaw]; split_ifs
      · exact norP_isStabP _
      · exact norB_isStabP
    · dsimp [termFactorRaw]; split_ifs
      · exact norP_isStabP 0
      · exact norB_isStabP

/-- The `3^(3*t+s)`-amplitude vector of term `idx : TermIdx t s`. -/
noncomputable def termVec (t s : ℕ) (idx : TermIdx t s) : Fin (3 ^ (3 * t + s)) → ℂ :=
  fun x => ∏ p : Fin (3 * t + s),
    termFactorRaw t s idx ((coordEquiv t s).symm p) (digitsP 3 (3 * t + s) x p)

/-- Every `termVec t s idx` is a pure product of single-qutrit stabilizer states. -/
theorem termVec_isProdStab3 (t s : ℕ) (idx : TermIdx t s) :
    IsProdStab3 (termVec t s idx) :=
  ⟨fun p => termFactorRaw t s idx ((coordEquiv t s).symm p),
    fun p => termFactorRaw_isStabP t s idx ((coordEquiv t s).symm p), rfl⟩

/-- The complex scalar coefficient of term `idx : TermIdx t s`. -/
noncomputable def termCoeff (t s : ℕ) : TermIdx t s → ℂ
  | Sum.inl _ => norScalar ^ (3 * t + s) * (1 / 3 : ℂ) ^ (t + 1)
  | Sum.inr ⟨⟨(S, T), _⟩, _⟩ =>
      norScalar ^ (3 * t + s)
        * (inclExclCoeff ((t - S.card) + (s - T.card)) : ℂ)
        * (1 / 3 : ℂ) ^ S.card

/-- Helper equating `Finset (Fin t ⊕ Fin s)` with pairs `(S, T)` of complements:
    `M = (Sᶜ).image inl ∪ (Tᶜ).image inr`. -/
def subsetOfComplPair {t s : ℕ} (p : Finset (Fin t) × Finset (Fin s)) :
    Finset (Fin t ⊕ Fin s) :=
  Finset.disjSum p.1ᶜ p.2ᶜ

theorem card_subsetOfComplPair {t s : ℕ} (p : Finset (Fin t) × Finset (Fin s)) :
    (subsetOfComplPair p).card = (t - p.1.card) + (s - p.2.card) := by
  simp [subsetOfComplPair, Finset.card_disjSum, Finset.card_compl, Fintype.card_fin]

theorem subsetOfComplPair_compl {t s : ℕ} (p : Finset (Fin t) × Finset (Fin s)) :
    (subsetOfComplPair p)ᶜ = Finset.disjSum p.1 p.2 := by
  ext a
  rcases a with i | q <;> simp [subsetOfComplPair]

def complPairEquiv (t s : ℕ) :
    Finset (Fin t) × Finset (Fin s) ≃ Finset (Fin t ⊕ Fin s) where
  toFun := subsetOfComplPair
  invFun M := (Mᶜ.toLeft, Mᶜ.toRight)
  left_inv p := by
    ext i <;> simp [subsetOfComplPair]
  right_inv M := by
    ext a
    rcases a with i | q <;> simp [subsetOfComplPair]

/-- **Core pointwise decomposition identity** for all `t, s : ℕ`:
    `norrellVec (3 * t + s) = ∑ j : TermIdx t s, termCoeff t s j • termVec t s j`. -/
theorem norrellVec_eq_sum (t s : ℕ) :
    norrellVec (3 * t + s) = ∑ j : TermIdx t s, termCoeff t s j • termVec t s j := by
  classical
  funext x
  let d : Fin (3 * t + s) → ZMod 3 := digitsP 3 (3 * t + s) x
  let dT : Fin t → Fin 3 → ZMod 3 := fun i b => d (coordEquiv t s (Sum.inl (i, b)))
  let dS : Fin s → ZMod 3 := fun q => d (coordEquiv t s (Sum.inr q))
  let X : Fin t ⊕ Fin s → ℂ := Sum.elim
    (fun i => norA (dT i 0) * norA (dT i 1) * norA (dT i 2))
    (fun q => norA (dS q))
  let Y : Fin t ⊕ Fin s → ℂ := Sum.elim
    (fun i => norB (dT i 0) * norB (dT i 1) * norB (dT i 2))
    (fun q => norB (dS q))
  -- LHS = norScalar^(3*t+s) * ∏ a, X a
  have hlhs : norrellVec (3 * t + s) x = norScalar ^ (3 * t + s) * ∏ a : Fin t ⊕ Fin s, X a := by
    unfold norrellVec
    simp only [norrellAmp1_eq_norScalar_mul_norA, Finset.prod_mul_distrib,
      Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    congr 1
    rw [prod_coordEquiv (fun p => norA (d p)), Fintype.prod_sum_type]
    rfl
  -- Outer sum = norScalar^(3*t+s) * ((1/3) ∑_w ∏_a (X a + ω^w Y a))
  have houter :
      ∑ p : ZMod 3 × (Fin t → ZMod 3),
          termCoeff t s (Sum.inl p) * termVec t s (Sum.inl p) x
        = norScalar ^ (3 * t + s)
            * ((1 / 3 : ℂ) * ∑ w : ZMod 3, ∏ a : Fin t ⊕ Fin s, (X a + omega3 ^ w.val * Y a)) := by
    rw [Fintype.sum_prod_type, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun w _ => ?_
    have htv : ∀ u : Fin t → ZMod 3,
        termVec t s (Sum.inl (w, u)) x
          = (∏ i : Fin t, norP (u i) (dT i 0) * norP (u i) (dT i 1) * norP (u i + w) (dT i 2))
            * (∏ q : Fin s, norP w (dS q)) := by
      intro u
      unfold termVec
      rw [prod_coordEquiv]
      simp [termFactorRaw, dT, dS, d]
    simp_rw [termCoeff, htv]
    calc ∑ u : Fin t → ZMod 3,
            norScalar ^ (3 * t + s) * (1 / 3 : ℂ) ^ (t + 1)
              * ((∏ i : Fin t, norP (u i) (dT i 0) * norP (u i) (dT i 1)
                    * norP (u i + w) (dT i 2))
                 * (∏ q : Fin s, norP w (dS q)))
        = norScalar ^ (3 * t + s) * (1 / 3 : ℂ)
            * (((1 / 3 : ℂ) ^ t
                * ∑ u : Fin t → ZMod 3,
                    ∏ i : Fin t, norP (u i) (dT i 0) * norP (u i) (dT i 1)
                      * norP (u i + w) (dT i 2))
               * (∏ q : Fin s, norP w (dS q))) := by
          rw [pow_succ', Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun u _ => by ring
      _ = norScalar ^ (3 * t + s) * ((1 / 3 : ℂ)
            * ((∏ i : Fin t, (1 / 3 : ℂ) * ∑ u : ZMod 3,
                  norP u (dT i 0) * norP u (dT i 1) * norP (u + w) (dT i 2))
               * (∏ q : Fin s, norP w (dS q)))) := by
          rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin,
            Fintype.prod_sum]
          ring
      _ = norScalar ^ (3 * t + s) * ((1 / 3 : ℂ)
            * ∏ a : Fin t ⊕ Fin s, (X a + omega3 ^ w.val * Y a)) := by
          rw [Fintype.prod_sum_type]
          congr 2; congr 1
          refine Finset.prod_congr rfl fun i _ => triple_phase_avg w (dT i 0) (dT i 1) (dT i 2)
  -- Correction sum
  have hcorr :
      ∑ b : CorrBase t s, ∑ u : b.1.1 → ZMod 3,
          termCoeff t s (Sum.inr ⟨b, u⟩) * termVec t s (Sum.inr ⟨b, u⟩) x
        = norScalar ^ (3 * t + s)
            * ∑ M ∈ (Finset.univ : Finset (Finset (Fin t ⊕ Fin s))).filter (fun M => 3 ≤ M.card),
                (inclExclCoeff M.card : ℂ) * ((∏ a ∈ Mᶜ, (X a + Y a)) * (∏ a ∈ M, Y a)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_bij (fun b _ => subsetOfComplPair b.1) ?_ ?_ ?_ ?_
    · intro b _
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rw [card_subsetOfComplPair]; exact b.2
    · intro b₁ _ b₂ _ heq
      exact Subtype.ext ((complPairEquiv t s).injective heq)
    · intro M hM
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hM
      have hcard : 3 ≤ (t - ((complPairEquiv t s).symm M).1.card)
          + (s - ((complPairEquiv t s).symm M).2.card) := by
        have hc := card_subsetOfComplPair ((complPairEquiv t s).symm M)
        rw [show subsetOfComplPair ((complPairEquiv t s).symm M) = M from
          (complPairEquiv t s).apply_symm_apply M] at hc
        omega
      exact ⟨⟨(complPairEquiv t s).symm M, hcard⟩, Finset.mem_univ _,
        (complPairEquiv t s).apply_symm_apply M⟩
    · intro b _
      rcases b with ⟨⟨S, T⟩, hp⟩
      rw [card_subsetOfComplPair, subsetOfComplPair_compl]
      have htv : ∀ u : S → ZMod 3,
          termVec t s (Sum.inr ⟨⟨(S, T), hp⟩, u⟩) x
            = (∏ i : S, norP (u i) (dT i.1 0) * norP (u i) (dT i.1 1) * norP (u i) (dT i.1 2))
              * (∏ i ∈ Sᶜ, Y (Sum.inl i))
              * (∏ q ∈ T, (X (Sum.inr q) + Y (Sum.inr q)))
              * (∏ q ∈ Tᶜ, Y (Sum.inr q)) := by
        intro u
        unfold termVec
        rw [prod_coordEquiv]
        simp only [Equiv.symm_apply_apply, termFactorRaw]
        have hleft :
            ∏ i : Fin t,
                (if hi : i ∈ S then norP (u ⟨i, hi⟩) else norB) (dT i 0)
                * (if hi : i ∈ S then norP (u ⟨i, hi⟩) else norB) (dT i 1)
                * (if hi : i ∈ S then norP (u ⟨i, hi⟩) else norB) (dT i 2)
              = (∏ i : S, norP (u i) (dT i.1 0) * norP (u i) (dT i.1 1) * norP (u i) (dT i.1 2))
                * (∏ i ∈ Sᶜ, Y (Sum.inl i)) := by
          rw [← Finset.prod_mul_prod_compl S]
          congr 1
          · rw [← Finset.prod_coe_sort S]
            refine Finset.prod_congr rfl fun i _ => ?_
            simp [i.2]
          · refine Finset.prod_congr rfl fun i hi => ?_
            simp [Finset.mem_compl.mp hi, Y]
        have hright :
            ∏ q : Fin s, (if q ∈ T then norP 0 else norB) (dS q)
              = (∏ q ∈ T, (X (Sum.inr q) + Y (Sum.inr q))) * (∏ q ∈ Tᶜ, Y (Sum.inr q)) := by
          rw [← Finset.prod_mul_prod_compl T]
          congr 1
          · refine Finset.prod_congr rfl fun q hq => ?_
            simp [hq, norP, X, Y]
          · refine Finset.prod_congr rfl fun q hq => ?_
            simp [Finset.mem_compl.mp hq, Y]
        change (∏ i : Fin t, _) * (∏ q : Fin s, _) = _
        rw [hleft, hright]
        ring
      have hsum_u :
          (1 / 3 : ℂ) ^ S.card
            * ∑ u : S → ZMod 3,
                ∏ i : S, norP (u i) (dT i.1 0) * norP (u i) (dT i.1 1) * norP (u i) (dT i.1 2)
            = ∏ i ∈ S, (X (Sum.inl i) + Y (Sum.inl i)) := by
        have hps : ∏ i : S, ∑ u : ZMod 3,
              norP u (dT i.1 0) * norP u (dT i.1 1) * norP u (dT i.1 2)
            = ∑ u : S → ZMod 3,
                ∏ i : S, norP (u i) (dT i.1 0) * norP (u i) (dT i.1 1) * norP (u i) (dT i.1 2) :=
          Fintype.prod_sum (fun (i : S) (u : ZMod 3) =>
            norP u (dT i.1 0) * norP u (dT i.1 1) * norP u (dT i.1 2))
        rw [← hps, ← Finset.prod_coe_sort S]
        have hpow : (1 / 3 : ℂ) ^ S.card = ∏ _i : S, (1 / 3 : ℂ) := by
          simp [Finset.prod_const]
        rw [hpow, ← Finset.prod_mul_distrib]
        refine Finset.prod_congr rfl fun i _ => ?_
        have ht := triple_phase_avg 0 (dT i.1 0) (dT i.1 1) (dT i.1 2)
        simp only [add_zero, ZMod.val_zero, pow_zero, one_mul] at ht
        exact ht
      have hdisj1 : ∏ a ∈ Finset.disjSum S T, (X a + Y a)
          = (∏ i ∈ S, (X (Sum.inl i) + Y (Sum.inl i)))
            * (∏ q ∈ T, (X (Sum.inr q) + Y (Sum.inr q))) :=
        Finset.prod_disjSum _ _ _
      have hdisj2 : ∏ a ∈ subsetOfComplPair (S, T), Y a
          = (∏ i ∈ Sᶜ, Y (Sum.inl i)) * (∏ q ∈ Tᶜ, Y (Sum.inr q)) :=
        Finset.prod_disjSum _ _ _
      simp_rw [termCoeff, htv]
      calc ∑ u : S → ZMod 3,
              norScalar ^ (3 * t + s) * (inclExclCoeff (t - S.card + (s - T.card)) : ℂ)
                * (1 / 3 : ℂ) ^ S.card
                * ((∏ i : S, norP (u i) (dT i.1 0) * norP (u i) (dT i.1 1)
                      * norP (u i) (dT i.1 2))
                   * (∏ i ∈ Sᶜ, Y (Sum.inl i))
                   * (∏ q ∈ T, (X (Sum.inr q) + Y (Sum.inr q)))
                   * (∏ q ∈ Tᶜ, Y (Sum.inr q)))
          = norScalar ^ (3 * t + s) * (inclExclCoeff (t - S.card + (s - T.card)) : ℂ)
              * (((1 / 3 : ℂ) ^ S.card
                  * ∑ u : S → ZMod 3,
                      ∏ i : S, norP (u i) (dT i.1 0) * norP (u i) (dT i.1 1)
                        * norP (u i) (dT i.1 2))
                 * (∏ i ∈ Sᶜ, Y (Sum.inl i))
                 * (∏ q ∈ T, (X (Sum.inr q) + Y (Sum.inr q)))
                 * (∏ q ∈ Tᶜ, Y (Sum.inr q))) := by
            rw [Finset.mul_sum, Finset.sum_mul, Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
            refine Finset.sum_congr rfl fun u _ => by ring
        _ = norScalar ^ (3 * t + s) * ((inclExclCoeff (t - S.card + (s - T.card)) : ℂ)
              * ((∏ a ∈ Finset.disjSum S T, (X a + Y a))
                 * (∏ a ∈ subsetOfComplPair (S, T), Y a))) := by
            rw [hsum_u, hdisj1, hdisj2]
            ring
  rw [Finset.sum_apply]
  simp only [Pi.smul_apply, smul_eq_mul]
  rw [Fintype.sum_sum_type, Fintype.sum_sigma, houter, hcorr, ← mul_add,
    ← universal_dedup_identity X Y, hlhs]

/-! ### 6. Main parametric theorems and closed form for `s = 0` -/

/-- Pure-triple closed form for all `t ≥ 3`:
    `2 * R(t, 0) = 2 * 4^t - (t + 9) * (t - 4) * 3^(t - 2)` over `ℤ`. -/
theorem norrellProdBound_pure_triple (t : ℕ) (ht : 3 ≤ t) :
    2 * (norrellProdBound t 0 : ℤ) =
      2 * (4 : ℤ) ^ t - ((t : ℤ) + 9) * ((t : ℤ) - 4) * (3 : ℤ) ^ (t - 2) := by
  have hsum : norrellProdBound t 0 =
      3 ^ (t + 1) + ∑ j ∈ Finset.range (t - 2), t.choose j * 3 ^ j := by
    unfold norrellProdBound
    simp only [Nat.zero_add, Finset.sum_range_one, Nat.sub_zero, add_zero,
      Nat.choose_zero_right, mul_one]
    congr 1
    rw [← Finset.sum_filter]
    have hflt : (Finset.range (t + 1)).filter (fun j => 3 ≤ t - j) = Finset.range (t - 2) := by
      ext j; simp only [Finset.mem_filter, Finset.mem_range]; omega
    rw [hflt]
  have hbinom : ∑ j ∈ Finset.range (t + 1), t.choose j * 3 ^ j = 4 ^ t := by
    have h := add_pow (3 : ℕ) 1 t
    simp only [one_pow, mul_one, Nat.cast_id, show (3 : ℕ) + 1 = 4 from rfl] at h
    rw [h]
    refine Finset.sum_congr rfl fun j _ => mul_comm _ _
  have hsplit : ∑ j ∈ Finset.range (t + 1), t.choose j * 3 ^ j =
      (∑ j ∈ Finset.range (t - 2), t.choose j * 3 ^ j)
      + t.choose (t - 2) * 3 ^ (t - 2)
      + t.choose (t - 1) * 3 ^ (t - 1)
      + t.choose t * 3 ^ t := by
    have ht1 : t + 1 = (t - 2) + 1 + 1 + 1 := by omega
    rw [ht1, Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ]
    simp only [show t - 2 + 1 = t - 1 by omega, show t - 2 + 1 + 1 = t by omega]
  have hc2 : 2 * t.choose (t - 2) = t * (t - 1) := by
    rw [Nat.choose_symm (by omega : 2 ≤ t), Nat.choose_two_right]
    exact Nat.mul_div_cancel' (Nat.even_mul_pred_self t).two_dvd
  have hc1 : t.choose (t - 1) = t := by
    rw [Nat.choose_symm (by omega : 1 ≤ t), Nat.choose_one_right]
  have hc0 : t.choose t = 1 := Nat.choose_self t
  have hp1 : (3 : ℤ) ^ (t - 1) = 3 * (3 : ℤ) ^ (t - 2) := by
    rw [← pow_succ', show t - 2 + 1 = t - 1 by omega]
  have hp0 : (3 : ℤ) ^ t = 9 * (3 : ℤ) ^ (t - 2) := by
    rw [show (9 : ℤ) = 3 ^ 2 by norm_num, ← pow_add, show 2 + (t - 2) = t by omega]
  have hpp : (3 : ℤ) ^ (t + 1) = 27 * (3 : ℤ) ^ (t - 2) := by
    rw [show (27 : ℤ) = 3 ^ 3 by norm_num, ← pow_add, show 3 + (t - 2) = t + 1 by omega]
  have hsplitZ : ((∑ j ∈ Finset.range (t - 2), t.choose j * 3 ^ j : ℕ) : ℤ)
      + (t.choose (t - 2) : ℤ) * (3 : ℤ) ^ (t - 2)
      + (t.choose (t - 1) : ℤ) * (3 : ℤ) ^ (t - 1)
      + (t.choose t : ℤ) * (3 : ℤ) ^ t = (4 : ℤ) ^ t := by
    exact_mod_cast (hsplit.symm.trans hbinom)
  have hc2Z : 2 * (t.choose (t - 2) : ℤ) = (t : ℤ) * ((t : ℤ) - 1) := by
    have hsub : ((t - 1 : ℕ) : ℤ) = (t : ℤ) - 1 := by omega
    rw [← hsub]
    exact_mod_cast hc2
  have hc1Z : (t.choose (t - 1) : ℤ) = (t : ℤ) := by exact_mod_cast hc1
  have hc0Z : (t.choose t : ℤ) = 1 := by exact_mod_cast hc0
  have hsumZ : (norrellProdBound t 0 : ℤ) =
      (3 : ℤ) ^ (t + 1) + ((∑ j ∈ Finset.range (t - 2), t.choose j * 3 ^ j : ℕ) : ℤ) := by
    exact_mod_cast hsum
  rw [hsumZ, hpp]
  rw [hc1Z, hc0Z, hp1, hp0] at hsplitZ
  linear_combination 2 * hsplitZ - (3 : ℤ) ^ (t - 2) * hc2Z

end NorrellProduct

/-- **General parametric product stabilizer-rank upper bound** for all `t, s : ℕ`:
    `χ_prod(|N⟩^{⊗(3t+s)}) ≤ R(t, s)`. -/
theorem norrell_prodStabRank_le (t s : ℕ) :
    Stabilizer.stabRank (IsProdStab3 (n := 3 * t + s)) (norrellVec (3 * t + s))
      ≤ NorrellProduct.norrellProdBound t s := by
  rw [← NorrellProduct.card_termIdx t s]
  exact prodStabRank_le_of_family
    (NorrellProduct.termVec t s) (NorrellProduct.termCoeff t s)
    (NorrellProduct.termVec_isProdStab3 t s) (NorrellProduct.norrellVec_eq_sum t s)

/-- **General parametric `stabRankP 3` upper bound** for all `t, s : ℕ`:
    `χ(|N⟩^{⊗(3t+s)}) ≤ R(t, s)`. -/
theorem norrell_stabRankP_le (t s : ℕ) :
    stabRankP 3 (norrellVec (3 * t + s)) ≤ NorrellProduct.norrellProdBound t s := by
  rw [← NorrellProduct.card_termIdx t s]
  exact stabRankP_le_of_prod_family
    (NorrellProduct.termVec t s) (NorrellProduct.termCoeff t s)
    (NorrellProduct.termVec_isProdStab3 t s) (NorrellProduct.norrellVec_eq_sum t s)

/-- **General parametric `IsStab` upper bound** for all `t, s : ℕ`. -/
theorem norrell_stabRank_le (t s : ℕ) :
    Stabilizer.stabRank (IsStab (n := 3 * t + s)) (norrellVec (3 * t + s))
      ≤ NorrellProduct.norrellProdBound t s := by
  rw [stabRank_eq_stabRankP]
  exact norrell_stabRankP_le t s

/-! ### 7. Concrete evaluated rank bounds (`m = 2, 5, 8, 10, 13, 15, 16, 18, 21`) -/

theorem norrellProdBound_0_2 : NorrellProduct.norrellProdBound 0 2 = 3 := by decide
theorem norrellProdBound_1_2 : NorrellProduct.norrellProdBound 1 2 = 10 := by decide
theorem norrellProdBound_2_2 : NorrellProduct.norrellProdBound 2 2 = 36 := by decide
theorem norrellProdBound_3_1 : NorrellProduct.norrellProdBound 3 1 = 92 := by decide
theorem norrellProdBound_4_1 : NorrellProduct.norrellProdBound 4 1 = 323 := by decide
theorem norrellProdBound_5_0 : NorrellProduct.norrellProdBound 5 0 = 835 := by decide
theorem norrellProdBound_5_1 : NorrellProduct.norrellProdBound 5 1 = 1211 := by decide
theorem norrellProdBound_6_0 : NorrellProduct.norrellProdBound 6 0 = 2881 := by decide
theorem norrellProdBound_7_0 : NorrellProduct.norrellProdBound 7 0 = 10552 := by decide

/-- `m = 5`: `χ_prod(|N⟩^⊗5) ≤ 10` (matches `stabrank` PR #171 / #194 via closed-form code). -/
theorem norrell_m5_prodStabRank_le_10 :
    Stabilizer.stabRank (IsProdStab3 (n := 5)) (norrellVec 5) ≤ 10 := by
  simpa [norrellProdBound_1_2] using norrell_prodStabRank_le 1 2

theorem norrell_m5_stabRankP_le_10_prod : stabRankP 3 (norrellVec 5) ≤ 10 := by
  simpa [norrellProdBound_1_2] using norrell_stabRankP_le 1 2

theorem norrell_m5_stabRank_le_10_prod :
    Stabilizer.stabRank (IsStab (n := 5)) (norrellVec 5) ≤ 10 := by
  simpa [norrellProdBound_1_2] using norrell_stabRank_le 1 2

/-- `m = 8`: `χ_prod(|N⟩^⊗8) ≤ 36` (first strict improvement over `stabrank`'s `m = 5, rank = 10`;
    matches Pullagurla 2026-12-04, `doi:10.5281/zenodo.24829791`, first Lean 4 formalization). -/
theorem norrell_m8_prodStabRank_le_36 :
    Stabilizer.stabRank (IsProdStab3 (n := 8)) (norrellVec 8) ≤ 36 := by
  simpa [norrellProdBound_2_2] using norrell_prodStabRank_le 2 2

theorem norrell_m8_stabRankP_le_36 : stabRankP 3 (norrellVec 8) ≤ 36 := by
  simpa [norrellProdBound_2_2] using norrell_stabRankP_le 2 2

theorem norrell_m8_stabRank_le_36 :
    Stabilizer.stabRank (IsStab (n := 8)) (norrellVec 8) ≤ 36 := by
  simpa [norrellProdBound_2_2] using norrell_stabRank_le 2 2

/-- `m = 10`: `χ_prod(|N⟩^⊗10) ≤ 92` (matches Pullagurla 2026-12-04). -/
theorem norrell_m10_stabRankP_le_92 : stabRankP 3 (norrellVec 10) ≤ 92 := by
  simpa [norrellProdBound_3_1] using norrell_stabRankP_le 3 1

/-- `m = 13`: `χ_prod(|N⟩^⊗13) ≤ 323`
    (first strict improvement over Pullagurla's `m = 8, rank = 36`). -/
theorem norrell_m13_prodStabRank_le_323 :
    Stabilizer.stabRank (IsProdStab3 (n := 13)) (norrellVec 13) ≤ 323 := by
  simpa [norrellProdBound_4_1] using norrell_prodStabRank_le 4 1

theorem norrell_m13_stabRankP_le_323 : stabRankP 3 (norrellVec 13) ≤ 323 := by
  simpa [norrellProdBound_4_1] using norrell_stabRankP_le 4 1

/-- `m = 15`: `χ(|N⟩^⊗15) ≤ 835`. -/
theorem norrell_m15_stabRankP_le_835 : stabRankP 3 (norrellVec 15) ≤ 835 := by
  simpa [norrellProdBound_5_0] using norrell_stabRankP_le 5 0

/-- `m = 16`: `χ(|N⟩^⊗16) ≤ 1211`. -/
theorem norrell_m16_stabRankP_le_1211 : stabRankP 3 (norrellVec 16) ≤ 1211 := by
  simpa [norrellProdBound_5_1] using norrell_stabRankP_le 5 1

/-- `m = 18`: `χ(|N⟩^⊗18) ≤ 2881`. -/
theorem norrell_m18_stabRankP_le_2881 : stabRankP 3 (norrellVec 18) ≤ 2881 := by
  simpa [norrellProdBound_6_0] using norrell_stabRankP_le 6 0

/-- `m = 21`: `χ_prod(|N⟩^⊗21) ≤ 10552` (unique global optimum of `R(t, s)`, `γ_N < 0.401549`). -/
theorem norrell_m21_prodStabRank_le_10552 :
    Stabilizer.stabRank (IsProdStab3 (n := 21)) (norrellVec 21) ≤ 10552 := by
  simpa [norrellProdBound_7_0] using norrell_prodStabRank_le 7 0

theorem norrell_m21_stabRankP_le_10552 : stabRankP 3 (norrellVec 21) ≤ 10552 := by
  simpa [norrellProdBound_7_0] using norrell_stabRankP_le 7 0

theorem norrell_m21_stabRank_le_10552 :
    Stabilizer.stabRank (IsStab (n := 21)) (norrellVec 21) ≤ 10552 := by
  simpa [norrellProdBound_7_0] using norrell_stabRank_le 7 0

/-! ### 8. Submultiplicativity and exact decimal exponent/base certificates -/

theorem norrellVec_tensor (n m : ℕ) :
    tensorP 3 (norrellVec n) (norrellVec m) = norrellVec (n + m) := by
  funext idx
  simp only [tensorP, norrellVec, Equiv.apply_symm_apply, splitLP, splitRP, Fin.prod_univ_add]

theorem norrell_stabRankP_add_le (n m : ℕ) :
    stabRankP 3 (norrellVec (n + m))
      ≤ stabRankP 3 (norrellVec n) * stabRankP 3 (norrellVec m) := by
  rw [← norrellVec_tensor]
  exact stabRankP_tensor_le (norrellVec n) (norrellVec m)

theorem norrell_m21_pow_le (k : ℕ) :
    stabRankP 3 (norrellVec (21 * k)) ≤ 10552 ^ k := by
  induction k with
  | zero =>
    simpa [Nat.mul_zero] using stabRankP_le_pow 3 0 (norrellVec 0)
  | succ k ih =>
    rw [Nat.mul_succ, pow_succ]
    exact le_trans (norrell_stabRankP_add_le (21 * k) 21)
      (Nat.mul_le_mul ih norrell_m21_stabRankP_le_10552)

private theorem log_ratio_lt_of_pow_lt {a b : ℕ} {m q p : ℕ}
    (ha : 0 < a) (hb : 1 < b) (hm : 0 < m) (hq : 0 < q)
    (hpow : a ^ q < b ^ p) :
    Real.log (a : ℝ) / ((m : ℝ) * Real.log (b : ℝ)) < (p : ℝ) / ((m * q : ℕ) : ℝ) := by
  have hlogb : 0 < Real.log (b : ℝ) := Real.log_pos (by exact_mod_cast hb)
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hqR : (0 : ℝ) < q := by exact_mod_cast hq
  have haq : (0 : ℝ) < (a : ℝ) ^ q := pow_pos (by exact_mod_cast ha) q
  have hltR : (a : ℝ) ^ q < (b : ℝ) ^ p := by exact_mod_cast hpow
  have hlog : Real.log ((a : ℝ) ^ q) < Real.log ((b : ℝ) ^ p) := Real.log_lt_log haq hltR
  rw [Real.log_pow, Real.log_pow] at hlog
  rw [div_lt_div_iff₀ (mul_pos hmR hlogb) (by exact_mod_cast Nat.mul_pos hm hq)]
  push_cast
  nlinarith

/-- Exact exponent bound at `m = 8`: `log₃(36) / 8 < 0.407733`. -/
theorem gamma_m8_lt :
    Real.log (36 : ℝ) / (8 * Real.log (3 : ℝ)) < 407733 / 1000000 := by
  have h2 : (2 : ℕ) ^ 1054 < (3 : ℕ) ^ 665 := by decide +kernel
  have h36 : (36 : ℕ) ^ 527 < (3 : ℕ) ^ 1719 := by
    calc (36 : ℕ) ^ 527 = (2 ^ 2 * 3 ^ 2) ^ 527 := by
            rw [show (36 : ℕ) = 2 ^ 2 * 3 ^ 2 by decide]
      _ = 2 ^ 1054 * 3 ^ 1054 := by rw [mul_pow, ← pow_mul, ← pow_mul]
      _ < 3 ^ 665 * 3 ^ 1054 := Nat.mul_lt_mul_of_pos_right h2 (by positivity)
      _ = 3 ^ 1719 := by rw [← pow_add]
  have h := log_ratio_lt_of_pow_lt (a := 36) (b := 3) (m := 8) (q := 527) (p := 1719)
    (by decide) (by decide) (by decide) (by decide) h36
  linarith [h, show ((1719 : ℝ) / ((8 * 527 : ℕ) : ℝ)) < 407733 / 1000000 by norm_num]

/-- Exact exponent bound at `m = 21`: `log₃(10552) / 21 < 0.401549`. -/
theorem gamma_m21_lt :
    Real.log (10552 : ℝ) / (21 * Real.log (3 : ℝ)) < 401549 / 1000000 := by
  have hpow : (10552 : ℕ) ^ 289 < (3 : ℕ) ^ 2437 := by decide +kernel
  have h := log_ratio_lt_of_pow_lt (a := 10552) (b := 3) (m := 21) (q := 289) (p := 2437)
    (by decide) (by decide) (by decide) (by decide) hpow
  linarith [h, show ((2437 : ℝ) / ((21 * 289 : ℕ) : ℝ)) < 401549 / 1000000 by norm_num]

/-- Exact base-2 exponent bound at `m = 21`: `log₂(10552) / 21 < 0.636440`. -/
theorem gamma2_m21_lt :
    Real.log (10552 : ℝ) / (21 * Real.log (2 : ℝ)) < 636440 / 1000000 := by
  have hpow : (10552 : ℕ) ^ 397 < (2 : ℕ) ^ 5306 := by decide +kernel
  have h := log_ratio_lt_of_pow_lt (a := 10552) (b := 2) (m := 21) (q := 397) (p := 5306)
    (by decide) (by decide) (by decide) (by decide) hpow
  linarith [h, show ((5306 : ℝ) / ((21 * 397 : ℕ) : ℝ)) < 636440 / 1000000 by norm_num]

/-- Exact base bound at `m = 21`: `10552 < 1.554488 ^ 21` (so `10552^(1/21) < 1.554488`). -/
theorem base_m21_lt : (10552 : ℝ) < (1554488 / 1000000 : ℝ) ^ 21 := by norm_num

/-- Strict ordering of exponents: `m = 8` beats `m = 5`, `m = 13` beats `m = 8`,
    and `m = 21` beats `m = 8` (and `m = 13` and `m = 5`). -/
theorem strict_beats_integer :
    (36 : ℕ) ^ 5 < 10 ^ 8 ∧
    (323 : ℕ) ^ 8 < 36 ^ 13 ∧
    (10552 : ℕ) ^ 13 < 323 ^ 21 ∧
    (10552 : ℕ) ^ 8 < 36 ^ 21 := by
  norm_num

/-! ### 9. Small base blocks (`m = 1, 2, 3, 10`) and all-`m` `limsup` exponent bounds -/

/-- `m = 1`: `χ_prod(|N⟩) ≤ 2` via `norA = norP 0 - norB`. -/
theorem norrell_m1_prodStabRank_le_2 :
    Stabilizer.stabRank (IsProdStab3 (n := 1)) (norrellVec 1) ≤ 2 := by
  let σ : Fin 2 → (Fin (3 ^ 1) → ℂ) :=
    ![fun idx => NorrellProduct.norP 0 (digitsP 3 1 idx 0),
      fun idx => NorrellProduct.norB (digitsP 3 1 idx 0)]
  let α : Fin 2 → ℂ := ![NorrellProduct.norScalar, -NorrellProduct.norScalar]
  have hσ : ∀ j : Fin 2, IsProdStab3 (σ j) := by
    intro j
    fin_cases j
    · refine ⟨fun _ => NorrellProduct.norP 0, fun _ => NorrellProduct.norP_isStabP 0, ?_⟩
      funext idx; simp [σ]
    · refine ⟨fun _ => NorrellProduct.norB, fun _ => NorrellProduct.norB_isStabP, ?_⟩
      funext idx; simp [σ]
  have heq : norrellVec 1 = ∑ j : Fin 2, α j • σ j := by
    funext idx
    simp only [norrellVec, Fin.prod_univ_one, NorrellProduct.norrellAmp1_eq_norScalar_mul_norA,
      Finset.sum_apply, Fin.sum_univ_two, Pi.smul_apply, smul_eq_mul, α, σ,
      Matrix.cons_val_zero, Matrix.cons_val_one, NorrellProduct.norP, ZMod.val_zero,
      pow_zero, one_mul]
    ring
  simpa using prodStabRank_le_of_family σ α hσ heq

/-- `m = 2`: `χ_prod(|N⟩^⊗2) ≤ 3` via `R(0, 2) = 3`. -/
theorem norrell_m2_prodStabRank_le_3 :
    Stabilizer.stabRank (IsProdStab3 (n := 2)) (norrellVec 2) ≤ 3 := by
  simpa [norrellProdBound_0_2] using norrell_prodStabRank_le 0 2

/-- `m = 3`: `χ_prod(|N⟩^⊗3) ≤ 4` via `norA^{⊗3} = Ψ₃(0) - norB^{⊗3}`. -/
theorem norrell_m3_prodStabRank_le_4 :
    Stabilizer.stabRank (IsProdStab3 (n := 3)) (norrellVec 3) ≤ 4 := by
  let σ : Option (ZMod 3) → (Fin (3 ^ 3) → ℂ)
    | some u => fun idx => ∏ i : Fin 3, NorrellProduct.norP u (digitsP 3 3 idx i)
    | none   => fun idx => ∏ i : Fin 3, NorrellProduct.norB (digitsP 3 3 idx i)
  let α : Option (ZMod 3) → ℂ
    | some _ => NorrellProduct.norScalar ^ 3 * (1 / 3 : ℂ)
    | none   => -NorrellProduct.norScalar ^ 3
  have hσ : ∀ j : Option (ZMod 3), IsProdStab3 (σ j) := by
    rintro (_ | u)
    · exact ⟨fun _ => NorrellProduct.norB, fun _ => NorrellProduct.norB_isStabP, rfl⟩
    · exact ⟨fun _ => NorrellProduct.norP u, fun _ => NorrellProduct.norP_isStabP u, rfl⟩
  have heq : norrellVec 3 = ∑ j : Option (ZMod 3), α j • σ j := by
    funext idx
    have havg := NorrellProduct.triple_phase_avg 0
      (digitsP 3 3 idx 0) (digitsP 3 3 idx 1) (digitsP 3 3 idx 2)
    simp only [add_zero, ZMod.val_zero, pow_zero, one_mul] at havg
    rw [Finset.sum_apply, Fintype.sum_option]
    simp only [norrellVec, NorrellProduct.norrellAmp1_eq_norScalar_mul_norA,
      Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin,
      Pi.smul_apply, smul_eq_mul, α, σ, Fin.prod_univ_three]
    rw [← Finset.mul_sum]
    linear_combination NorrellProduct.norScalar ^ 3 * havg.symm
  have hcard : Fintype.card (Option (ZMod 3)) = 4 := by decide
  simpa [hcard] using prodStabRank_le_of_family σ α hσ heq

/-- `m = 10`: `χ_prod(|N⟩^⊗10) ≤ 92` (matches Pullagurla 2026-12-04). -/
theorem norrell_m10_prodStabRank_le_92 :
    Stabilizer.stabRank (IsProdStab3 (n := 10)) (norrellVec 10) ≤ 92 := by
  simpa [norrellProdBound_3_1] using norrell_prodStabRank_le 3 1

/-- Computational-basis indicator on a single qutrit is `IsStabP 3`. -/
private theorem isStabP_indicator1 (d : ZMod 3) :
    IsStabP 3 (fun idx : Fin (3 ^ 1) =>
      if digitsP 3 1 idx 0 = d then (1 : ℂ) else 0) := by
  refine ⟨1, 0, ![d], Fin.elim0, fun i _ => Fin.elim0 i, Fin.elim0,
    one_ne_zero, Function.injective_of_subsingleton _, ?_⟩
  funext idx
  rw [stabVecP_zero, one_mul]
  have hiff : digitsP 3 1 idx = ![d] ↔ digitsP 3 1 idx 0 = d := by
    constructor
    · intro h; simpa using congrFun h 0
    · intro h; funext i; fin_cases i; exact h
  rw [if_congr hiff rfl rfl]

/-- Every computational basis vector is a pure product stabilizer state. -/
theorem isProdStab3_single (n : ℕ) (idx : Fin (3 ^ n)) :
    IsProdStab3 (Pi.single idx (1 : ℂ)) := by
  refine ⟨fun i v => if v = digitsP 3 n idx i then 1 else 0,
    fun i => isStabP_indicator1 (digitsP 3 n idx i), ?_⟩
  funext j
  rw [Pi.single_apply]
  by_cases hj : j = idx
  · subst hj; simp
  · rw [if_neg hj]
    have hne : digitsP 3 n j ≠ digitsP 3 n idx := fun h => hj ((digitsP 3 n).injective h)
    obtain ⟨i, hi⟩ := Function.ne_iff.mp hne
    symm
    exact Finset.prod_eq_zero (Finset.mem_univ i) (if_neg hi)

theorem decompCards_prodStab3_nonempty (n : ℕ) (ψ : Fin (3 ^ n) → ℂ) :
    (DecompCards (IsProdStab3 (n := n)) ψ).Nonempty := by
  classical
  refine ⟨_, (Finset.univ : Finset (Fin (3 ^ n))).image
      (fun idx => (Pi.single idx (1 : ℂ) : Fin (3 ^ n) → ℂ)), rfl, ?_, ?_⟩
  · intro σ hσ
    obtain ⟨idx, _, rfl⟩ := Finset.mem_image.mp hσ
    exact isProdStab3_single n idx
  · have hψ : ψ = ∑ idx : Fin (3 ^ n), ψ idx • (Pi.single idx (1 : ℂ) : Fin (3 ^ n) → ℂ) := by
      funext j; simp [Finset.sum_apply, Pi.single_apply]
    rw [hψ]
    exact Submodule.sum_mem _ fun idx _ =>
      Submodule.smul_mem _ _ (Submodule.subset_span (by simp))

/-- Ordinary stabilizer rank is always bounded above by product stabilizer rank. -/
theorem stabRankP_le_prodStabRank {n : ℕ} (ψ : Fin (3 ^ n) → ℂ) :
    stabRankP 3 ψ ≤ Stabilizer.stabRank (IsProdStab3 (n := n)) ψ := by
  obtain ⟨S, hS, hSprod, hSspan⟩ := Nat.sInf_mem (decompCards_prodStab3_nonempty n ψ)
  unfold stabRankP Stabilizer.stabRank
  rw [← hS]
  exact Stabilizer.stabRank_le_of_decomp (fun σ hσ => (hSprod σ hσ).toIsStabP) hSspan

/-- Tensor product of two pure product stabilizer states is a pure product stabilizer state. -/
theorem IsProdStab3.tensor {n m : ℕ} {ψ : Fin (3 ^ n) → ℂ} {φ : Fin (3 ^ m) → ℂ}
    (hψ : IsProdStab3 ψ) (hφ : IsProdStab3 φ) :
    IsProdStab3 (tensorP 3 ψ φ) := by
  obtain ⟨f, hf, rfl⟩ := hψ
  obtain ⟨g, hg, rfl⟩ := hφ
  refine ⟨Fin.append f g, ?_, ?_⟩
  · intro i
    refine Fin.addCases (fun a => ?_) (fun b => ?_) i
    · simpa [Fin.append_left] using hf a
    · simpa [Fin.append_right] using hg b
  · funext idx
    simp only [tensorP, Equiv.apply_symm_apply, splitLP, splitRP, Fin.prod_univ_add,
      Fin.append_left, Fin.append_right]

/-- Submultiplicativity of product stabilizer rank under tensor product. -/
theorem prodStabRank_tensor_le {n m : ℕ} (ψ : Fin (3 ^ n) → ℂ) (φ : Fin (3 ^ m) → ℂ) :
    Stabilizer.stabRank (IsProdStab3 (n := n + m)) (tensorP 3 ψ φ)
      ≤ Stabilizer.stabRank (IsProdStab3 (n := n)) ψ
        * Stabilizer.stabRank (IsProdStab3 (n := m)) φ := by
  classical
  obtain ⟨S, hS, hSprod, hSspan⟩ := Nat.sInf_mem (decompCards_prodStab3_nonempty n ψ)
  obtain ⟨T, hT, hTprod, hTspan⟩ := Nat.sInf_mem (decompCards_prodStab3_nonempty m φ)
  unfold Stabilizer.stabRank
  rw [← hS, ← hT]
  refine le_trans (Stabilizer.stabRank_le_of_decomp (S := tensorSetP 3 S T) ?_
    (tensorP_mem_span hSspan hTspan)) (tensorSetP_card_le S T)
  intro σ hσ
  simp only [tensorSetP, Finset.mem_image, Finset.mem_product] at hσ
  obtain ⟨⟨s, t⟩, ⟨hs, ht⟩, rfl⟩ := hσ
  exact (hSprod s hs).tensor (hTprod t ht)

theorem norrell_prodStabRank_add_le (n m : ℕ) :
    Stabilizer.stabRank (IsProdStab3 (n := n + m)) (norrellVec (n + m))
      ≤ Stabilizer.stabRank (IsProdStab3 (n := n)) (norrellVec n)
        * Stabilizer.stabRank (IsProdStab3 (n := m)) (norrellVec m) := by
  rw [← norrellVec_tensor]
  exact prodStabRank_tensor_le (norrellVec n) (norrellVec m)

theorem norrell_prodStabRank_m0_le :
    Stabilizer.stabRank (IsProdStab3 (n := 0)) (norrellVec 0) ≤ 1 := by
  classical
  refine le_trans (Stabilizer.stabRank_le_of_decomp
    (S := {Pi.single (0 : Fin (3 ^ 0)) (1 : ℂ)}) ?_ ?_) (by simp)
  · intro σ hσ; rw [Finset.mem_singleton.mp hσ]; exact isProdStab3_single 0 0
  · have h0 : norrellVec 0 = Pi.single (0 : Fin (3 ^ 0)) (1 : ℂ) := by
      funext i; fin_cases i; simp [norrellVec]
    rw [h0]; exact Submodule.subset_span (by simp)

theorem norrell_prodStabRank_le_two_pow (r : ℕ) :
    Stabilizer.stabRank (IsProdStab3 (n := r)) (norrellVec r) ≤ 2 ^ r := by
  induction r with
  | zero =>
    rw [pow_zero 2]
    exact norrell_prodStabRank_m0_le
  | succ r ih =>
    rw [pow_succ 2 r]
    exact le_trans (norrell_prodStabRank_add_le r 1)
      (Nat.mul_le_mul ih norrell_m1_prodStabRank_le_2)

theorem norrell_m21_prod_pow_le (k : ℕ) :
    Stabilizer.stabRank (IsProdStab3 (n := 21 * k)) (norrellVec (21 * k)) ≤ 10552 ^ k := by
  induction k with
  | zero =>
    rw [Nat.mul_zero, pow_zero 10552]
    exact norrell_prodStabRank_m0_le
  | succ k ih =>
    rw [Nat.mul_succ, pow_succ 10552 k]
    exact le_trans (norrell_prodStabRank_add_le (21 * k) 21)
      (Nat.mul_le_mul ih norrell_m21_prodStabRank_le_10552)

/-- **All-`m` explicit upper bound on product stabilizer rank** (not just multiples of `21`):
    for EVERY `m : ℕ`, `χ_prod(|N⟩^{⊗m}) ≤ 10552^(m / 21) * 2^20`. -/
theorem norrell_prodStabRank_le_all (m : ℕ) :
    Stabilizer.stabRank (IsProdStab3 (n := m)) (norrellVec m) ≤ 10552 ^ (m / 21) * 2 ^ 20 := by
  have hdiv : 21 * (m / 21) + m % 21 = m := Nat.div_add_mod m 21
  have hmod : m % 21 ≤ 20 := Nat.lt_succ_iff.mp (Nat.mod_lt m (by decide))
  calc Stabilizer.stabRank (IsProdStab3 (n := m)) (norrellVec m)
      = Stabilizer.stabRank (IsProdStab3 (n := 21 * (m / 21) + m % 21))
          (norrellVec (21 * (m / 21) + m % 21)) := by
        rw [hdiv]
    _ ≤ Stabilizer.stabRank (IsProdStab3 (n := 21 * (m / 21))) (norrellVec (21 * (m / 21)))
          * Stabilizer.stabRank (IsProdStab3 (n := m % 21)) (norrellVec (m % 21)) :=
        norrell_prodStabRank_add_le _ _
    _ ≤ 10552 ^ (m / 21) * 2 ^ (m % 21) :=
        Nat.mul_le_mul (norrell_m21_prod_pow_le _) (norrell_prodStabRank_le_two_pow _)
    _ ≤ 10552 ^ (m / 21) * 2 ^ 20 :=
        Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hmod)

/-- **All-`m` explicit upper bound on exact stabilizer rank**:
    for EVERY `m : ℕ`, `χ(|N⟩^{⊗m}) ≤ 10552^(m / 21) * 2^20`. -/
theorem norrell_stabRankP_le_all (m : ℕ) :
    stabRankP 3 (norrellVec m) ≤ 10552 ^ (m / 21) * 2 ^ 20 :=
  le_trans (stabRankP_le_prodStabRank (norrellVec m)) (norrell_prodStabRank_le_all m)

/-- Non-asymptotic per-copy log bound for EVERY `m ≥ 1` and base `b > 1`. -/
private theorem per_copy_log_le {b : ℕ} (hb : 1 < b) (f : ℕ → ℕ)
    (hf : ∀ m, f m ≤ 10552 ^ (m / 21) * 2 ^ 20) (m : ℕ) (hm : 1 ≤ m) :
    Real.log (f m : ℝ) / ((m : ℝ) * Real.log (b : ℝ))
      ≤ Real.log (10552 : ℝ) / (21 * Real.log (b : ℝ))
        + (20 * Real.log (2 : ℝ) / Real.log (b : ℝ)) / (m : ℝ) := by
  have hlogb : 0 < Real.log (b : ℝ) := Real.log_pos (by exact_mod_cast hb)
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hlog10552 : 0 ≤ Real.log (10552 : ℝ) := Real.log_nonneg (by norm_num)
  have hlog2 : 0 ≤ Real.log (2 : ℝ) := Real.log_nonneg (by norm_num)
  by_cases hf0 : f m = 0
  · rw [hf0, Nat.cast_zero, Real.log_zero, zero_div]
    positivity
  · have hfpos : (0 : ℝ) < (f m : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero hf0
    have hleR : (f m : ℝ) ≤ (10552 : ℝ) ^ (m / 21) * (2 : ℝ) ^ 20 := by
      exact_mod_cast hf m
    have hlog : Real.log (f m : ℝ) ≤ (m / 21 : ℕ) * Real.log 10552 + 20 * Real.log 2 := by
      calc Real.log (f m : ℝ)
          ≤ Real.log ((10552 : ℝ) ^ (m / 21) * (2 : ℝ) ^ 20) := Real.log_le_log hfpos hleR
        _ = Real.log ((10552 : ℝ) ^ (m / 21)) + Real.log ((2 : ℝ) ^ 20) :=
            Real.log_mul (by positivity) (by positivity)
        _ = (m / 21 : ℕ) * Real.log 10552 + 20 * Real.log 2 := by
            rw [Real.log_pow, Real.log_pow]; norm_num
    have hq : ((m / 21 : ℕ) : ℝ) * 21 ≤ (m : ℝ) := by
      exact_mod_cast Nat.div_mul_le_self m 21
    have hqlog : ((m / 21 : ℕ) : ℝ) * Real.log 10552 ≤ (m : ℝ) / 21 * Real.log 10552 := by
      nlinarith
    have hden : 0 < (m : ℝ) * Real.log (b : ℝ) := mul_pos hmR hlogb
    rw [div_le_iff₀ hden]
    have hsimp :
        (Real.log 10552 / (21 * Real.log (b : ℝ))
            + 20 * Real.log 2 / Real.log (b : ℝ) / (m : ℝ))
          * ((m : ℝ) * Real.log (b : ℝ))
        = (m : ℝ) / 21 * Real.log 10552 + 20 * Real.log 2 := by
      field_simp [hlogb.ne', hmR.ne']
    linarith

private theorem limsup_per_copy_le {b : ℕ} (hb : 1 < b) (f : ℕ → ℕ)
    (hf : ∀ m, f m ≤ 10552 ^ (m / 21) * 2 ^ 20) :
    Filter.limsup (fun m : ℕ => Real.log (f m : ℝ) / ((m : ℝ) * Real.log (b : ℝ))) Filter.atTop
      ≤ Real.log (10552 : ℝ) / (21 * Real.log (b : ℝ)) := by
  have hlogb : 0 < Real.log (b : ℝ) := Real.log_pos (by exact_mod_cast hb)
  have hnonneg : ∀ m : ℕ, 0 ≤ Real.log (f m : ℝ) / ((m : ℝ) * Real.log (b : ℝ)) := by
    intro m
    by_cases hm : m = 0
    · simp [hm]
    · exact div_nonneg (Real.log_natCast_nonneg (f m))
        (mul_nonneg (Nat.cast_nonneg m) hlogb.le)
  have hcobdd : Filter.IsCoboundedUnder (· ≤ ·) Filter.atTop
      (fun m : ℕ => Real.log (f m : ℝ) / ((m : ℝ) * Real.log (b : ℝ))) :=
    Filter.IsBoundedUnder.isCoboundedUnder_le
      ⟨0, Filter.eventually_map.mpr (Filter.Eventually.of_forall hnonneg)⟩
  refine le_of_forall_pos_le_add fun ε hε => ?_
  set K : ℝ := 20 * Real.log (2 : ℝ) / Real.log (b : ℝ)
  have hK : 0 ≤ K := div_nonneg (mul_nonneg (by norm_num) (Real.log_nonneg (by norm_num))) hlogb.le
  obtain ⟨N, hN⟩ := exists_nat_gt (K / ε)
  refine Filter.limsup_le_of_le hcobdd ?_
  rw [Filter.eventually_atTop]
  refine ⟨max N 1, fun m hm => ?_⟩
  have hm1 : 1 ≤ m := le_trans (le_max_right N 1) hm
  have hmN : (N : ℝ) ≤ (m : ℝ) := by exact_mod_cast le_trans (le_max_left N 1) hm
  have hmpos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm1
  have hdivε : K / (m : ℝ) ≤ ε := by
    rw [div_le_iff₀ hmpos]
    have hKlt : K < (N : ℝ) * ε := (div_lt_iff₀ hε).mp hN
    nlinarith
  exact le_trans (per_copy_log_le hb f hf m hm1) (by linarith)

/-- Per-copy asymptotic stabilizer-rank exponent `γ_N` (base `3`), matching Eq. (4) of
    Labib & Russo (`arXiv:2605.28586v1`): `γ_N = limsup_{m → ∞} log₃ χ(|N⟩^{⊗m}) / m`. -/
noncomputable def gammaNorrell : ℝ :=
  Filter.limsup
    (fun m : ℕ => Real.log (stabRankP 3 (norrellVec m) : ℝ) / ((m : ℝ) * Real.log (3 : ℝ)))
    Filter.atTop

/-- Per-copy asymptotic product stabilizer-rank exponent `γ_N^prod` (base `3`). -/
noncomputable def gammaNorrellProd : ℝ :=
  Filter.limsup
    (fun m : ℕ =>
      Real.log (Stabilizer.stabRank (IsProdStab3 (n := m)) (norrellVec m) : ℝ)
        / ((m : ℝ) * Real.log (3 : ℝ)))
    Filter.atTop

/-- Exact all-`m` base-3 asymptotic product exponent bound: `γ_N^prod ≤ log₃(10552) / 21`. -/
theorem gammaNorrellProd_le :
    gammaNorrellProd ≤ Real.log (10552 : ℝ) / (21 * Real.log (3 : ℝ)) :=
  limsup_per_copy_le (by decide) _ norrell_prodStabRank_le_all

/-- Numerical all-`m` base-3 asymptotic product exponent bound: `γ_N^prod < 0.401549`. -/
theorem gammaNorrellProd_lt : gammaNorrellProd < 401549 / 1000000 :=
  lt_of_le_of_lt gammaNorrellProd_le gamma_m21_lt

/-- Exact all-`m` base-3 asymptotic stabilizer-rank exponent bound: `γ_N ≤ log₃(10552) / 21`. -/
theorem gammaNorrell_le :
    gammaNorrell ≤ Real.log (10552 : ℝ) / (21 * Real.log (3 : ℝ)) :=
  limsup_per_copy_le (by decide) _ norrell_stabRankP_le_all

/-- **Headline all-`m` theorem:** `γ_N < 0.401549` (against `stabRankP 3` and `IsStab`). -/
theorem gammaNorrell_lt : gammaNorrell < 401549 / 1000000 :=
  lt_of_le_of_lt gammaNorrell_le gamma_m21_lt

/-- Ordering `γ_N ≤ γ_N^prod` across all `m`. -/
theorem gammaNorrell_le_gammaNorrellProd : gammaNorrell ≤ gammaNorrellProd := by
  have hlog3 : 0 < Real.log (3 : ℝ) := Real.log_pos (by norm_num)
  have hcobdd : Filter.IsCoboundedUnder (· ≤ ·) Filter.atTop
      (fun m : ℕ => Real.log (stabRankP 3 (norrellVec m) : ℝ) / ((m : ℝ) * Real.log (3 : ℝ))) :=
    Filter.IsBoundedUnder.isCoboundedUnder_le
      ⟨0, Filter.eventually_map.mpr (Filter.Eventually.of_forall fun m => by
        by_cases hm : m = 0
        · simp [hm]
        · exact div_nonneg (Real.log_natCast_nonneg _) (mul_nonneg (Nat.cast_nonneg _) hlog3.le))⟩
  have hbdd : Filter.IsBoundedUnder (· ≤ ·) Filter.atTop
      (fun m : ℕ =>
        Real.log (Stabilizer.stabRank (IsProdStab3 (n := m)) (norrellVec m) : ℝ)
          / ((m : ℝ) * Real.log (3 : ℝ))) := by
    refine ⟨Real.log 10552 / (21 * Real.log 3) + 20 * Real.log 2 / Real.log 3, ?_⟩
    rw [Filter.eventually_map, Filter.eventually_atTop]
    refine ⟨1, fun m hm => ?_⟩
    have h1 := per_copy_log_le (b := 3) (by decide) _ norrell_prodStabRank_le_all m hm
    have hK : 0 ≤ 20 * Real.log (2 : ℝ) / Real.log (3 : ℝ) :=
      div_nonneg (mul_nonneg (by norm_num) (Real.log_nonneg (by norm_num))) hlog3.le
    have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
    have hdiv : (20 * Real.log (2 : ℝ) / Real.log (3 : ℝ)) / (m : ℝ)
        ≤ 20 * Real.log (2 : ℝ) / Real.log (3 : ℝ) :=
      div_le_self hK hm1
    linarith
  refine Filter.limsup_le_limsup ?_ hcobdd hbdd
  refine Filter.Eventually.of_forall fun m => ?_
  by_cases hm : m = 0
  · simp [hm]
  · refine div_le_div_of_nonneg_right ?_ (mul_nonneg (Nat.cast_nonneg m) hlog3.le)
    by_cases h0 : stabRankP 3 (norrellVec m) = 0
    · rw [h0, Nat.cast_zero, Real.log_zero]
      exact Real.log_natCast_nonneg _
    · exact Real.log_le_log (by exact_mod_cast Nat.pos_of_ne_zero h0)
        (by exact_mod_cast stabRankP_le_prodStabRank (norrellVec m))

/-- Base-2 all-`m` asymptotic product exponent bound:
    `limsup log₂ χ_prod(|N⟩^{⊗m}) / m < 0.636440`. -/
theorem gammaNorrellProd_base2_lt :
    Filter.limsup
      (fun m : ℕ =>
        Real.log (Stabilizer.stabRank (IsProdStab3 (n := m)) (norrellVec m) : ℝ)
          / ((m : ℝ) * Real.log (2 : ℝ)))
      Filter.atTop < 636440 / 1000000 :=
  lt_of_le_of_lt (limsup_per_copy_le (by decide) _ norrell_prodStabRank_le_all) gamma2_m21_lt

end StabRank
