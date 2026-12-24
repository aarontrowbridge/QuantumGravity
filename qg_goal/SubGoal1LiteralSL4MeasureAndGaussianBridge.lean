import QGContinuumTargetHardened

set_option autoImplicit false

/-!
# Subgoal 1 Literal `SL(4, ℝ)/SO(4)` Reference Measure, Strict Positivity & Variance Brick

Standalone, zero-`sorry`, zero-warning Lean 4 companion file proving three literal bare-measure
foundations directly for `QGContinuumTarget` and `QGContinuumTargetHardened`:

1. **Goal 1 — Exact Global Cartan–Hadamard Exponential Chart `ℝ⁹ → UnimodularMetricSpace4D`:**
   - Concrete linear embedding `sym0Matrix : (Fin 9 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ` onto the
     9-dimensional space of symmetric traceless `4 × 4` real matrices, with proved symmetry,
     tracelessness, injectivity, linearity, and continuity.
   - Global exponential chart `expUnimodular4D : (Fin 9 → ℝ) → UnimodularMetricSpace4D` with
     `mat := NormedSpace.exp (sym0Matrix v)`, proving symmetry, positive definiteness,
     unimodularity (`det (exp H) = exp (Tr H) = 1` via the real-symmetric spectral theorem),
     `expUnimodular4D 0 = flatUnimodularMetric4D`, inverse identity
     `(expUnimodular4D v).mat⁻¹ = NormedSpace.exp (-(sym0Matrix v))`, continuity of both
     `mat` and `mat⁻¹`, and injectivity of `expUnimodular4D`.

2. **Goal 2 — Literal `MeasurableSpace`, Reference Probability Measure `μ_ref`, and Strict
   Positivity `0 < qgBarePartitionFunction`:**
   - Equips `UnimodularField4D L` with the literal Borel `MeasurableSpace` induced by the
     matrix-valued evaluation map `g ↦ (fun x => (g x).mat)`.
   - Constructs the compactly supported product probability measure `muCoord4D L` on
     `FieldCoord4D L := Site4D L → Fin 9 → ℝ` (uniform on `[-1, 1]` in each coordinate) and
     its pushforward `muRef4D L := Measure.map (expField4D L) (muCoord4D L)`.
   - Proves global Borel measurability of `qgBareAction4D`, continuity of
     `c ↦ qgBareAction4D L a κ_sq c_H (expField4D L c)`, automatic integrability of
     `exp (-qgBareAction4D)` from continuity on the compact box `[-1, 1]^{9 L⁴}`, and strict
     positivity `0 < qgBarePartitionFunction L a κ_sq c_H (muRef4D L)` for every `L` with
     `NeZero L` and all `a, κ_sq, c_H : ℝ` (literally discharging `hZ_pos` of
     `HardenedQGOSAxioms4DData`).

3. **Goal 3 — Strict Variance Positivity → Bare-Measure `dim H_QG ≥ 2` Brick:**
   - Proves that for any continuous observable `O : FieldCoord4D L → ℝ` taking two distinct
     values on `[-1, 1]^{9 L⁴}`, its canonical measurable lift `liftCoordObs L O` on
     `UnimodularField4D L` satisfies:
     - exact orthogonality to the constant vacuum: `⟨O - ⟨O⟩⟩ = 0`,
     - strict positive variance: `0 < ⟨(O - ⟨O⟩)²⟩`.
   - Also proves the direct version for any measurable `O_field : UnimodularField4D L → ℝ`
     whose pullback `O_field ∘ expField4D L` is continuous and non-constant on `[-1, 1]^{9 L⁴}`.
-/

namespace QGSubGoal1LiteralSL4MeasureAndGaussianBridge

open MeasureTheory Filter Topology BigOperators Matrix
open QGContinuumTarget

/-! ## Section 1: Exact Global Cartan–Hadamard Exponential Chart `ℝ⁹ → UnimodularMetricSpace4D` -/

/-- Concrete linear embedding of `ℝ⁹` onto the 9-dimensional Lie-algebra tangent space
    `sym₀(4, ℝ)` of symmetric traceless `4 × 4` real matrices:
    - coordinates `0, 1, 2` give the diagonal `(d₀, d₁, d₂, -(d₀ + d₁ + d₂))`,
    - coordinates `3, 4, 5, 6, 7, 8` give the symmetric off-diagonal entries
      `(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)`. -/
def sym0Matrix (v : Fin 9 → ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun i j =>
    match i.val, j.val with
    | 0, 0 => v 0
    | 1, 1 => v 1
    | 2, 2 => v 2
    | 3, 3 => -(v 0 + v 1 + v 2)
    | 0, 1 | 1, 0 => v 3
    | 0, 2 | 2, 0 => v 4
    | 0, 3 | 3, 0 => v 5
    | 1, 2 | 2, 1 => v 6
    | 1, 3 | 3, 1 => v 7
    | 2, 3 | 3, 2 => v 8
    | _, _ => 0

/-- `sym0Matrix v` is symmetric for every `v : Fin 9 → ℝ`. -/
theorem sym0Matrix_isSymm (v : Fin 9 → ℝ) : (sym0Matrix v).IsSymm := by
  ext i j
  fin_cases i <;> fin_cases j <;> rfl

/-- `sym0Matrix v` is traceless for every `v : Fin 9 → ℝ`. -/
theorem sym0Matrix_trace_eq_zero (v : Fin 9 → ℝ) : (sym0Matrix v).trace = 0 := by
  simp [Matrix.trace, Fin.sum_univ_four, sym0Matrix]

/-- `sym0Matrix : (Fin 9 → ℝ) → Matrix (Fin 4) (Fin 4) ℝ` is injective. -/
theorem sym0Matrix_injective : Function.Injective sym0Matrix := by
  intro u v huv
  have h : ∀ i j : Fin 4, sym0Matrix u i j = sym0Matrix v i j :=
    fun i j => congr_fun (congr_fun huv i) j
  ext k
  fin_cases k
  · exact h 0 0
  · exact h 1 1
  · exact h 2 2
  · exact h 0 1
  · exact h 0 2
  · exact h 0 3
  · exact h 1 2
  · exact h 1 3
  · exact h 2 3

/-- `sym0Matrix` maps `0` to `0`. -/
theorem sym0Matrix_zero : sym0Matrix 0 = 0 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [sym0Matrix]

/-- `sym0Matrix` is additive. -/
theorem sym0Matrix_add (u v : Fin 9 → ℝ) :
    sym0Matrix (u + v) = sym0Matrix u + sym0Matrix v := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [sym0Matrix]
  ring

/-- `sym0Matrix` is `ℝ`-homogeneous. -/
theorem sym0Matrix_smul (c : ℝ) (v : Fin 9 → ℝ) :
    sym0Matrix (c • v) = c • sym0Matrix v := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [sym0Matrix]
  ring

/-- Bundled `ℝ`-linear map `sym0MatrixLinear : (Fin 9 → ℝ) →ₗ[ℝ] Matrix (Fin 4) (Fin 4) ℝ`. -/
def sym0MatrixLinear : (Fin 9 → ℝ) →ₗ[ℝ] Matrix (Fin 4) (Fin 4) ℝ where
  toFun := sym0Matrix
  map_add' := sym0Matrix_add
  map_smul' := sym0Matrix_smul

/-- `sym0Matrix` is continuous. -/
theorem continuous_sym0Matrix : Continuous sym0Matrix := by
  refine continuous_matrix fun i j => ?_
  fin_cases i <;> fin_cases j <;> dsimp [sym0Matrix]
  · exact continuous_apply (0 : Fin 9)
  · exact continuous_apply (3 : Fin 9)
  · exact continuous_apply (4 : Fin 9)
  · exact continuous_apply (5 : Fin 9)
  · exact continuous_apply (3 : Fin 9)
  · exact continuous_apply (1 : Fin 9)
  · exact continuous_apply (6 : Fin 9)
  · exact continuous_apply (7 : Fin 9)
  · exact continuous_apply (4 : Fin 9)
  · exact continuous_apply (6 : Fin 9)
  · exact continuous_apply (2 : Fin 9)
  · exact continuous_apply (8 : Fin 9)
  · exact continuous_apply (5 : Fin 9)
  · exact continuous_apply (7 : Fin 9)
  · exact continuous_apply (8 : Fin 9)
  · exact (((continuous_apply (0 : Fin 9)).add (continuous_apply (1 : Fin 9))).add
      (continuous_apply (2 : Fin 9))).neg

section Matrix4ExpProps

open scoped Matrix.Norms.Frobenius

/-- `NormedSpace.exp` preserves real symmetry of `4 × 4` matrices. -/
theorem matrix4_exp_isSymm {H : Matrix (Fin 4) (Fin 4) ℝ} (hH : H.IsSymm) :
    (NormedSpace.exp H).IsSymm := by
  change (NormedSpace.exp H).transpose = NormedSpace.exp H
  rw [← Matrix.exp_transpose, hH.eq]

/-- `NormedSpace.exp H * NormedSpace.exp (-H) = 1`. -/
theorem matrix4_exp_mul_neg (H : Matrix (Fin 4) (Fin 4) ℝ) :
    NormedSpace.exp H * NormedSpace.exp (-H) = 1 := by
  have hcomm : Commute H (-H) := by
    change H * (-H) = (-H) * H
    simp
  exact (NormedSpace.exp_add_of_commute hcomm).symm.trans (by simp [NormedSpace.exp_zero])

/-- `NormedSpace.exp (-H) * NormedSpace.exp H = 1`. -/
theorem matrix4_neg_mul_exp (H : Matrix (Fin 4) (Fin 4) ℝ) :
    NormedSpace.exp (-H) * NormedSpace.exp H = 1 := by
  have hcomm : Commute (-H) H := by
    change (-H) * H = H * (-H)
    simp
  exact (NormedSpace.exp_add_of_commute hcomm).symm.trans (by simp [NormedSpace.exp_zero])

/-- Exact inverse of a `4 × 4` matrix exponential: `(exp H)⁻¹ = exp (-H)`. -/
theorem matrix4_exp_inv (H : Matrix (Fin 4) (Fin 4) ℝ) :
    (NormedSpace.exp H)⁻¹ = NormedSpace.exp (-H) :=
  Matrix.inv_eq_right_inv (matrix4_exp_mul_neg H)

/-- `NormedSpace.exp (r • H) * NormedSpace.exp (s • H) = NormedSpace.exp ((r + s) • H)`. -/
private lemma matrix4_exp_smul_mul (H : Matrix (Fin 4) (Fin 4) ℝ) (r s : ℝ) :
    NormedSpace.exp (r • H) * NormedSpace.exp (s • H) = NormedSpace.exp ((r + s) • H) := by
  have hcomm : Commute (r • H) (s • H) := by
    change (r • H) * (s • H) = (s • H) * (r • H)
    simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_comm]
  exact (NormedSpace.exp_add_of_commute hcomm).symm.trans (congrArg NormedSpace.exp (add_smul r s H).symm)

/-- For every real symmetric `4 × 4` matrix `H`, `exp H` is strictly positive definite. -/
theorem matrix4_exp_posDef {H : Matrix (Fin 4) (Fin 4) ℝ} (hH : H.IsSymm) :
    ∀ v : Fin 4 → ℝ, v ≠ 0 → 0 < dotProduct v ((NormedSpace.exp H).mulVec v) := by
  intro v hv
  let E : Matrix (Fin 4) (Fin 4) ℝ := NormedSpace.exp ((1 / 2 : ℝ) • H)
  let Em : Matrix (Fin 4) (Fin 4) ℝ := NormedSpace.exp (-(1 / 2 : ℝ) • H)
  have hE_symm : E.transpose = E := by
    change (NormedSpace.exp ((1 / 2 : ℝ) • H)).transpose = NormedSpace.exp ((1 / 2 : ℝ) • H)
    rw [← Matrix.exp_transpose, Matrix.transpose_smul, hH.eq]
  have hEE : E * E = NormedSpace.exp H := by
    simpa [E] using (matrix4_exp_smul_mul H (1 / 2) (1 / 2)).trans (by norm_num)
  have hEmE : Em * E = 1 := by
    simpa [Em, E] using (matrix4_exp_smul_mul H (-(1 / 2)) (1 / 2)).trans
      (by norm_num [NormedSpace.exp_zero])
  have hvec_eq : Matrix.vecMul v E = E.mulVec v := by
    funext i
    simp only [Matrix.vecMul, Matrix.mulVec, dotProduct]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hij : E j i = E i j := by
      have := congr_fun (congr_fun hE_symm i) j
      simpa [Matrix.transpose_apply] using this
    rw [hij, mul_comm]
  have hquad : dotProduct v ((NormedSpace.exp H).mulVec v) =
      dotProduct (E.mulVec v) (E.mulVec v) := by
    rw [← hEE, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, hvec_eq]
  rw [hquad]
  have hEv_ne : E.mulVec v ≠ 0 := by
    intro hzero
    apply hv
    have := congrArg Em.mulVec hzero
    simp only [Matrix.mulVec_mulVec, hEmE, Matrix.one_mulVec, Matrix.mulVec_zero] at this
    exact this
  have hex : ∃ i : Fin 4, E.mulVec v i ≠ 0 := by
    by_contra hall
    apply hEv_ne
    ext i
    by_contra hi
    exact hall ⟨i, hi⟩
  obtain ⟨i0, hi0⟩ := hex
  have hpos_i0 : 0 < E.mulVec v i0 * E.mulVec v i0 := mul_self_pos.mpr hi0
  have hnn : ∀ i : Fin 4, 0 ≤ E.mulVec v i * E.mulVec v i := fun i => mul_self_nonneg _
  exact lt_of_lt_of_le hpos_i0
    (Finset.single_le_sum (f := fun i : Fin 4 => E.mulVec v i * E.mulVec v i)
      (fun i _ => hnn i) (Finset.mem_univ i0))

/-- Coordinatewise identity between `NormedSpace.exp` on `Fin 4 → ℝ` and `Real.exp`. -/
private lemma exp_pi_real_apply (d : Fin 4 → ℝ) (i : Fin 4) :
    NormedSpace.exp d i = Real.exp (d i) := by
  have hsum : HasSum (fun n : ℕ => (n.factorial : ℝ)⁻¹ • d ^ n) (NormedSpace.exp d) := by
    simpa [NormedSpace.expSeries_apply_eq] using
      NormedSpace.expSeries_hasSum_exp (𝕂 := ℝ) d
  have hsum_i : HasSum (fun n : ℕ => (n.factorial : ℝ)⁻¹ * (d i) ^ n) (NormedSpace.exp d i) := by
    simpa [Pi.smul_apply, smul_eq_mul, Pi.pow_apply] using (Pi.hasSum.mp hsum i)
  have hreal_i : HasSum (fun n : ℕ => (n.factorial : ℝ)⁻¹ * (d i) ^ n) (Real.exp (d i)) := by
    rw [Real.exp_eq_exp_ℝ]
    simpa [div_eq_inv_mul] using NormedSpace.expSeries_div_hasSum_exp (d i)
  exact hsum_i.unique hreal_i

/-- Unitary matrix exponential identity for a real symmetric `4 × 4` matrix:
    if `H = U * diagonal d * U⁻¹` with `U : (Matrix (Fin 4) (Fin 4) ℝ)ˣ`, then
    `exp H = U * diagonal (fun i => Real.exp (d i)) * U⁻¹`. -/
private lemma matrix4_exp_eq_conj_diagonal (H : Matrix (Fin 4) (Fin 4) ℝ)
    (hH : H.IsHermitian) :
    ∃ (U : (Matrix (Fin 4) (Fin 4) ℝ)ˣ),
      H = (U : Matrix (Fin 4) (Fin 4) ℝ) * Matrix.diagonal hH.eigenvalues *
        (U⁻¹ : (Matrix (Fin 4) (Fin 4) ℝ)ˣ) ∧
      NormedSpace.exp H = (U : Matrix (Fin 4) (Fin 4) ℝ) *
        Matrix.diagonal (fun i => Real.exp (hH.eigenvalues i)) *
        (U⁻¹ : (Matrix (Fin 4) (Fin 4) ℝ)ˣ) := by
  let uM : Matrix (Fin 4) (Fin 4) ℝ := hH.eigenvectorUnitary.val
  have hmul_r : uM * uM.transpose = 1 := by
    have h := Unitary.coe_mul_star_self hH.eigenvectorUnitary
    simpa [uM, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h
  have hmul_l : uM.transpose * uM = 1 := by
    have h := Unitary.coe_star_mul_self hH.eigenvectorUnitary
    simpa [uM, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h
  let U : (Matrix (Fin 4) (Fin 4) ℝ)ˣ :=
    ⟨uM, uM.transpose, hmul_r, hmul_l⟩
  have hspec : H = (U : Matrix (Fin 4) (Fin 4) ℝ) * Matrix.diagonal hH.eigenvalues *
      (U⁻¹ : (Matrix (Fin 4) (Fin 4) ℝ)ˣ) := by
    have h := hH.spectral_theorem
    simpa [U, uM, Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose,
      Matrix.conjTranspose_eq_transpose_of_trivial, Function.comp_def] using h
  refine ⟨U, hspec, ?_⟩
  conv_lhs => rw [hspec]
  rw [Matrix.exp_units_conj U (Matrix.diagonal hH.eigenvalues), Matrix.exp_diagonal]
  have hdiag : NormedSpace.exp hH.eigenvalues = fun i => Real.exp (hH.eigenvalues i) := by
    ext i
    exact exp_pi_real_apply hH.eigenvalues i
  rw [hdiag]

/-- Exact determinant-trace identity for real symmetric `4 × 4` matrices:
    `det (exp H) = exp (Tr H)`. -/
theorem matrix4_det_exp_eq_exp_trace {H : Matrix (Fin 4) (Fin 4) ℝ} (hH : H.IsSymm) :
    (NormedSpace.exp H).det = Real.exp H.trace := by
  have hHerm : H.IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
    exact hH
  obtain ⟨U, hspec, hexp⟩ := matrix4_exp_eq_conj_diagonal H hHerm
  have hunit : IsUnit (U : Matrix (Fin 4) (Fin 4) ℝ) := U.isUnit
  have hinv_eq : (U : Matrix (Fin 4) (Fin 4) ℝ)⁻¹ =
      ((U⁻¹ : (Matrix (Fin 4) (Fin 4) ℝ)ˣ) : Matrix (Fin 4) (Fin 4) ℝ) :=
    Matrix.inv_eq_right_inv U.mul_inv
  have hdet_eq : (NormedSpace.exp H).det = ∏ i : Fin 4, Real.exp (hHerm.eigenvalues i) := by
    rw [hexp, ← hinv_eq, Matrix.det_conj hunit, Matrix.det_diagonal]
  have htr_eq : H.trace = ∑ i : Fin 4, hHerm.eigenvalues i := by
    conv_lhs => rw [hspec]
    rw [← hinv_eq, Matrix.trace_conj hunit, Matrix.trace_diagonal]
  rw [hdet_eq, htr_eq, Real.exp_sum]

/-- Real symmetric matrix exponential is injective:
    if `A, B` are real symmetric `4 × 4` matrices and `exp A = exp B`, then `A = B`. -/
theorem matrix4_exp_symm_injective {A B : Matrix (Fin 4) (Fin 4) ℝ}
    (hA : A.IsSymm) (hB : B.IsSymm) (heq : NormedSpace.exp A = NormedSpace.exp B) :
    A = B := by
  have hAh : A.IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]; exact hA
  have hBh : B.IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]; exact hB
  obtain ⟨UA, hspecA, hexpA⟩ := matrix4_exp_eq_conj_diagonal A hAh
  obtain ⟨UB, hspecB, hexpB⟩ := matrix4_exp_eq_conj_diagonal B hBh
  let uA : Matrix (Fin 4) (Fin 4) ℝ := UA
  let uAi : Matrix (Fin 4) (Fin 4) ℝ := (UA⁻¹ : (Matrix (Fin 4) (Fin 4) ℝ)ˣ)
  let uB : Matrix (Fin 4) (Fin 4) ℝ := UB
  let uBi : Matrix (Fin 4) (Fin 4) ℝ := (UB⁻¹ : (Matrix (Fin 4) (Fin 4) ℝ)ˣ)
  have huA_lr : uAi * uA = 1 := UA.inv_mul
  have huA_rl : uA * uAi = 1 := UA.mul_inv
  have huB_lr : uBi * uB = 1 := UB.inv_mul
  have huB_rl : uB * uBi = 1 := UB.mul_inv
  let Q : Matrix (Fin 4) (Fin 4) ℝ := uAi * uB
  have hcomm_exp : Matrix.diagonal (fun i => Real.exp (hAh.eigenvalues i)) * Q =
      Q * Matrix.diagonal (fun j => Real.exp (hBh.eigenvalues j)) := by
    have h1 : uAi * NormedSpace.exp A * uB = uAi * NormedSpace.exp B * uB := by rw [heq]
    rw [hexpA, hexpB] at h1
    have hL : uAi * (uA * Matrix.diagonal (fun i => Real.exp (hAh.eigenvalues i)) * uAi) * uB =
        Matrix.diagonal (fun i => Real.exp (hAh.eigenvalues i)) * Q := by
      calc uAi * (uA * Matrix.diagonal (fun i => Real.exp (hAh.eigenvalues i)) * uAi) * uB
          = (uAi * uA) * (Matrix.diagonal (fun i => Real.exp (hAh.eigenvalues i)) * (uAi * uB)) := by
              simp only [Matrix.mul_assoc]
        _ = Matrix.diagonal (fun i => Real.exp (hAh.eigenvalues i)) * Q := by
              rw [huA_lr, Matrix.one_mul]
    have hR : uAi * (uB * Matrix.diagonal (fun j => Real.exp (hBh.eigenvalues j)) * uBi) * uB =
        Q * Matrix.diagonal (fun j => Real.exp (hBh.eigenvalues j)) := by
      calc uAi * (uB * Matrix.diagonal (fun j => Real.exp (hBh.eigenvalues j)) * uBi) * uB
          = (uAi * uB) * (Matrix.diagonal (fun j => Real.exp (hBh.eigenvalues j)) * (uBi * uB)) := by
              simp only [Matrix.mul_assoc]
        _ = Q * Matrix.diagonal (fun j => Real.exp (hBh.eigenvalues j)) := by
              rw [huB_lr, Matrix.mul_one]
    exact hL.symm.trans (h1.trans hR)
  have hcomm : Matrix.diagonal hAh.eigenvalues * Q = Q * Matrix.diagonal hBh.eigenvalues := by
    ext i j
    have hij := congr_fun (congr_fun hcomm_exp i) j
    simp only [Matrix.diagonal_mul, Matrix.mul_diagonal] at hij ⊢
    by_cases hQ : Q i j = 0
    · simp [hQ]
    · have hij' : Real.exp (hAh.eigenvalues i) * Q i j = Real.exp (hBh.eigenvalues j) * Q i j := by
        simpa [mul_comm] using hij
      rw [Real.exp_injective (mul_right_cancel₀ hQ hij'), mul_comm]
  have hAB : uAi * A * uB = uAi * B * uB := by
    conv_lhs => rw [hspecA]
    conv_rhs => rw [hspecB]
    have hL : uAi * (uA * Matrix.diagonal hAh.eigenvalues * uAi) * uB =
        Matrix.diagonal hAh.eigenvalues * Q := by
      calc uAi * (uA * Matrix.diagonal hAh.eigenvalues * uAi) * uB
          = (uAi * uA) * (Matrix.diagonal hAh.eigenvalues * (uAi * uB)) := by
              simp only [Matrix.mul_assoc]
        _ = Matrix.diagonal hAh.eigenvalues * Q := by
              rw [huA_lr, Matrix.one_mul]
    have hR : uAi * (uB * Matrix.diagonal hBh.eigenvalues * uBi) * uB =
        Q * Matrix.diagonal hBh.eigenvalues := by
      calc uAi * (uB * Matrix.diagonal hBh.eigenvalues * uBi) * uB
          = (uAi * uB) * (Matrix.diagonal hBh.eigenvalues * (uBi * uB)) := by
              simp only [Matrix.mul_assoc]
        _ = Q * Matrix.diagonal hBh.eigenvalues := by
              rw [huB_lr, Matrix.mul_one]
    exact hL.trans (hcomm.trans hR.symm)
  calc A = (uA * uAi) * A * (uB * uBi) := by rw [huA_rl, huB_rl, Matrix.one_mul, Matrix.mul_one]
    _ = uA * (uAi * A * uB) * uBi := by simp only [Matrix.mul_assoc]
    _ = uA * (uAi * B * uB) * uBi := by rw [hAB]
    _ = (uA * uAi) * B * (uB * uBi) := by simp only [Matrix.mul_assoc]
    _ = B := by rw [huA_rl, huB_rl, Matrix.one_mul, Matrix.mul_one]

/-- Continuity of `NormedSpace.exp` on `Matrix (Fin 4) (Fin 4) ℝ`. -/
theorem continuous_matrix4_exp :
    Continuous (NormedSpace.exp : Matrix (Fin 4) (Fin 4) ℝ → Matrix (Fin 4) (Fin 4) ℝ) :=
  NormedSpace.exp_continuous

end Matrix4ExpProps

/-- **Exact Global Cartan–Hadamard Exponential Chart**
    `expUnimodular4D : (Fin 9 → ℝ) → UnimodularMetricSpace4D` mapping `v ↦ exp(sym0Matrix v)`. -/
noncomputable def expUnimodular4D (v : Fin 9 → ℝ) : UnimodularMetricSpace4D where
  mat := NormedSpace.exp (sym0Matrix v)
  isSymm := matrix4_exp_isSymm (sym0Matrix_isSymm v)
  posDef := matrix4_exp_posDef (sym0Matrix_isSymm v)
  unimodular := by
    rw [matrix4_det_exp_eq_exp_trace (sym0Matrix_isSymm v), sym0Matrix_trace_eq_zero, Real.exp_zero]

/-- Extensionality for `UnimodularMetricSpace4D` via the underlying `4 × 4` matrix. -/
private lemma unimodularMetric4D_ext {g₁ g₂ : UnimodularMetricSpace4D} (h : g₁.mat = g₂.mat) :
    g₁ = g₂ := by
  cases g₁; cases g₂; dsimp at h; subst h; rfl

/-- `expUnimodular4D 0 = flatUnimodularMetric4D`. -/
theorem expUnimodular4D_zero : expUnimodular4D 0 = flatUnimodularMetric4D :=
  unimodularMetric4D_ext (by simp [expUnimodular4D, flatUnimodularMetric4D, sym0Matrix_zero,
    NormedSpace.exp_zero])

/-- Explicit inverse formula: `(expUnimodular4D v).mat⁻¹ = exp (-(sym0Matrix v))`. -/
theorem expUnimodular4D_inv (v : Fin 9 → ℝ) :
    (expUnimodular4D v).mat⁻¹ = NormedSpace.exp (-(sym0Matrix v)) :=
  matrix4_exp_inv (sym0Matrix v)

/-- Continuity of `v ↦ (expUnimodular4D v).mat`. -/
theorem continuous_expUnimodular4D_mat :
    Continuous (fun v : Fin 9 → ℝ => (expUnimodular4D v).mat) :=
  continuous_matrix4_exp.comp continuous_sym0Matrix

/-- Continuity of `v ↦ (expUnimodular4D v).mat⁻¹` (no division-by-zero singularity!). -/
theorem continuous_expUnimodular4D_inv :
    Continuous (fun v : Fin 9 → ℝ => (expUnimodular4D v).mat⁻¹) := by
  have heq : (fun v : Fin 9 → ℝ => (expUnimodular4D v).mat⁻¹) =
      fun v => NormedSpace.exp (-(sym0Matrix v)) := by
    funext v
    exact expUnimodular4D_inv v
  rw [heq]
  exact continuous_matrix4_exp.comp continuous_sym0Matrix.neg

/-- `expUnimodular4D` is globally injective. -/
theorem expUnimodular4D_injective : Function.Injective expUnimodular4D := by
  intro u v huv
  have hmat : NormedSpace.exp (sym0Matrix u) = NormedSpace.exp (sym0Matrix v) :=
    congrArg UnimodularMetricSpace4D.mat huv
  exact sym0Matrix_injective
    (matrix4_exp_symm_injective (sym0Matrix_isSymm u) (sym0Matrix_isSymm v) hmat)

/-! ## Section 2: Literal `MeasurableSpace`, Reference Measure `μ_ref`, and `0 < Z` -/

private instance instSecondCountableMatrix4 : SecondCountableTopology (Matrix (Fin 4) (Fin 4) ℝ) :=
  inferInstanceAs (SecondCountableTopology (Fin 4 → Fin 4 → ℝ))

/-- Flat Euclidean coordinate space `ℝ^{9 L⁴}` for a periodic 4D lattice of side `L`. -/
abbrev FieldCoord4D (L : ℕ) := Site4D L → Fin 9 → ℝ

/-- Sitewise Cartan–Hadamard exponential chart `FieldCoord4D L → UnimodularField4D L`. -/
noncomputable def expField4D (L : ℕ) (c : FieldCoord4D L) : UnimodularField4D L :=
  fun x => expUnimodular4D (c x)

/-- Matrix evaluation map embedding `UnimodularField4D L` into `Site4D L → Matrix (Fin 4) (Fin 4) ℝ`. -/
def fieldMatEval4D (L : ℕ) (g : UnimodularField4D L) :
    Site4D L → Matrix (Fin 4) (Fin 4) ℝ :=
  fun x => (g x).mat

/-- `fieldMatEval4D L` is injective. -/
theorem fieldMatEval4D_injective (L : ℕ) : Function.Injective (fieldMatEval4D L) := by
  intro g₁ g₂ h
  funext x
  exact unimodularMetric4D_ext (congr_fun h x)

/-- `expField4D L` is globally injective. -/
theorem expField4D_injective (L : ℕ) : Function.Injective (expField4D L) := by
  intro c₁ c₂ h
  funext x
  exact expUnimodular4D_injective (congr_fun h x)

/-- Continuity of the composite embedding `c ↦ fieldMatEval4D L (expField4D L c)`. -/
theorem continuous_fieldMatEval_expField4D (L : ℕ) :
    Continuous (fun c : FieldCoord4D L => fieldMatEval4D L (expField4D L c)) :=
  continuous_pi fun x => continuous_expUnimodular4D_mat.comp (continuous_apply x)

/-- Literal Borel `MeasurableSpace` on `UnimodularField4D L` induced from matrix-valued fields
    `Site4D L → Matrix (Fin 4) (Fin 4) ℝ`. -/
@[instance_reducible]
def instMeasUnimodularField4D (L : ℕ) : MeasurableSpace (UnimodularField4D L) :=
  MeasurableSpace.comap (fieldMatEval4D L) inferInstance

/-- `expField4D L` is Borel measurable into `instMeasUnimodularField4D L`. -/
theorem measurable_expField4D (L : ℕ) [NeZero L] :
    @Measurable (FieldCoord4D L) (UnimodularField4D L) inferInstance
      (instMeasUnimodularField4D L) (expField4D L) := by
  change @Measurable _ _ inferInstance (MeasurableSpace.comap (fieldMatEval4D L) inferInstance) _
  rw [measurable_iff_comap_le, MeasurableSpace.comap_comp]
  exact (continuous_fieldMatEval_expField4D L).measurable.comap_le

/-- Normalized uniform probability measure `((2 : ENNReal)⁻¹) • volume.restrict [-1, 1]` on `ℝ`. -/
noncomputable def unitIntervalProbMeasure : Measure ℝ :=
  ((2 : ENNReal)⁻¹) • volume.restrict (Set.Icc (-1 : ℝ) 1)

/-- `unitIntervalProbMeasure` is a probability measure. -/
instance instIsProbabilityUnitInterval : IsProbabilityMeasure unitIntervalProbMeasure where
  measure_univ := by
    simp only [unitIntervalProbMeasure, smul_apply, smul_eq_mul,
      Measure.restrict_apply_univ, Real.volume_Icc]
    have h2 : ENNReal.ofReal (1 - (-1 : ℝ)) = 2 := by norm_num
    rw [h2]
    exact ENNReal.inv_mul_cancel (by norm_num) (by norm_num)

/-- Finite product probability measure on `FieldCoord4D L := Site4D L → Fin 9 → ℝ`
    supported on the compact hypercube `[-1, 1]^{9 L⁴}`. -/
noncomputable def muCoord4D (L : ℕ) [NeZero L] : Measure (FieldCoord4D L) :=
  Measure.pi fun _ : Site4D L =>
    Measure.pi fun _ : Fin 9 => unitIntervalProbMeasure

/-- `muCoord4D L` is a probability measure. -/
instance instIsProbabilityMuCoord4D (L : ℕ) [NeZero L] : IsProbabilityMeasure (muCoord4D L) := by
  dsimp [muCoord4D]
  infer_instance

/-- Compact coordinate support box `[-1, 1]^{9 L⁴} ⊆ FieldCoord4D L`. -/
def coordBox4D (L : ℕ) : Set (FieldCoord4D L) :=
  Set.univ.pi fun _ : Site4D L => Set.univ.pi fun _ : Fin 9 => Set.Icc (-1 : ℝ) 1

/-- `coordBox4D L` is compact. -/
theorem isCompact_coordBox4D (L : ℕ) : IsCompact (coordBox4D L) :=
  isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc

/-- `coordBox4D L` is nonempty (contains `0`). -/
theorem coordBox4D_nonempty (L : ℕ) : (coordBox4D L).Nonempty := by
  refine ⟨0, ?_⟩
  intro _ _ _ _
  exact ⟨by norm_num, by norm_num⟩

/-- `muCoord4D L` assigns probability `1` to `coordBox4D L`. -/
theorem muCoord4D_coordBox4D (L : ℕ) [NeZero L] : muCoord4D L (coordBox4D L) = 1 := by
  rw [muCoord4D, coordBox4D, Measure.pi_pi]
  refine Finset.prod_eq_one fun _ _ => ?_
  rw [Measure.pi_pi]
  refine Finset.prod_eq_one fun _ _ => ?_
  simp only [unitIntervalProbMeasure, smul_apply, smul_eq_mul,
    Measure.restrict_apply isClosed_Icc.measurableSet, Set.inter_self, Real.volume_Icc]
  have h2 : ENNReal.ofReal (1 - (-1 : ℝ)) = 2 := by norm_num
  rw [h2]
  exact ENNReal.inv_mul_cancel (by norm_num) (by norm_num)

/-- `muCoord4D L` assigns zero measure to the complement of `coordBox4D L`. -/
theorem muCoord4D_compl_coordBox4D (L : ℕ) [NeZero L] : muCoord4D L (coordBox4D L)ᶜ = 0 := by
  have hmeas : MeasurableSet (coordBox4D L) := (isCompact_coordBox4D L).isClosed.measurableSet
  rw [measure_compl hmeas (measure_ne_top _ _), measure_univ, muCoord4D_coordBox4D, tsub_self]

/-- Concrete pushforward reference probability measure `muRef4D L` on `UnimodularField4D L`. -/
noncomputable def muRef4D (L : ℕ) [NeZero L] :
    @Measure (UnimodularField4D L) (instMeasUnimodularField4D L) :=
  letI : MeasurableSpace (UnimodularField4D L) := instMeasUnimodularField4D L
  Measure.map (expField4D L) (muCoord4D L)

/-- `muRef4D L` is a probability measure. -/
theorem isProbabilityMeasure_muRef4D (L : ℕ) [NeZero L] :
    @IsProbabilityMeasure (UnimodularField4D L) (instMeasUnimodularField4D L) (muRef4D L) := by
  let _ : MeasurableSpace (UnimodularField4D L) := instMeasUnimodularField4D L
  refine ⟨?_⟩
  rw [muRef4D, Measure.map_apply (measurable_expField4D L) MeasurableSet.univ,
    Set.preimage_univ, measure_univ]

/-! ### Elementary continuity & measurability helpers for finite sums and `4 × 4` matrices -/

private lemma continuous_sum_finset {α ι : Type*} [TopologicalSpace α]
    (s : Finset ι) {f : ι → α → ℝ} (hf : ∀ i ∈ s, Continuous (f i)) :
    Continuous (fun a => ∑ i ∈ s, f i a) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact continuous_const
  | insert i s hi ih =>
    have h1 : Continuous (f i) := hf i (Finset.mem_insert_self i s)
    have h2 : Continuous (fun a => ∑ j ∈ s, f j a) :=
      ih fun j hj => hf j (Finset.mem_insert_of_mem hj)
    have heq : (fun a => ∑ j ∈ insert i s, f j a) = fun a => f i a + ∑ j ∈ s, f j a := by
      funext a
      exact Finset.sum_insert hi
    rw [heq]
    exact h1.add h2

private lemma measurable_sum_finset {α ι : Type*} [MeasurableSpace α]
    (s : Finset ι) {f : ι → α → ℝ} (hf : ∀ i ∈ s, Measurable (f i)) :
    Measurable (fun a => ∑ i ∈ s, f i a) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih =>
    have h1 : Measurable (f i) := hf i (Finset.mem_insert_self i s)
    have h2 : Measurable (fun a => ∑ j ∈ s, f j a) :=
      ih fun j hj => hf j (Finset.mem_insert_of_mem hj)
    have heq : (fun a => ∑ j ∈ insert i s, f j a) = fun a => f i a + ∑ j ∈ s, f j a := by
      funext a
      exact Finset.sum_insert hi
    rw [heq]
    exact h1.add h2

private lemma continuous_matrix4_mul {α : Type*} [TopologicalSpace α]
    {A B : α → Matrix (Fin 4) (Fin 4) ℝ} (hA : Continuous A) (hB : Continuous B) :
    Continuous (fun c => A c * B c) := by
  refine continuous_matrix fun i j => ?_
  have heq : (fun c => (A c * B c) i j) = fun c => ∑ k : Fin 4, A c i k * B c k j := by
    funext c; exact Matrix.mul_apply
  rw [heq]
  exact continuous_sum_finset Finset.univ fun k _ =>
    ((continuous_apply k).comp ((continuous_apply i).comp hA)).mul
      ((continuous_apply j).comp ((continuous_apply k).comp hB))

private lemma measurable_matrix4_mul {α : Type*} [MeasurableSpace α]
    {A B : α → Matrix (Fin 4) (Fin 4) ℝ} (hA : Measurable A) (hB : Measurable B) :
    Measurable (fun c => A c * B c) := by
  refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
  have heq : (fun c => (A c * B c) i j) = fun c => ∑ k : Fin 4, A c i k * B c k j := by
    funext c; exact Matrix.mul_apply
  rw [heq]
  exact measurable_sum_finset Finset.univ fun k _ =>
    ((measurable_pi_apply k).comp ((measurable_pi_apply i).comp hA)).mul
      ((measurable_pi_apply j).comp ((measurable_pi_apply k).comp hB))

/-- Global Borel measurability of `Matrix.inv` on `Matrix (Fin 4) (Fin 4) ℝ` via
    `M⁻¹ = (det M)⁻¹ • adjugate M`. -/
private lemma measurable_matrix4_inv :
    Measurable (fun M : Matrix (Fin 4) (Fin 4) ℝ => M⁻¹) := by
  have heq : (fun M : Matrix (Fin 4) (Fin 4) ℝ => M⁻¹) =
      fun M => (M.det)⁻¹ • M.adjugate := by
    funext M
    rw [Matrix.inv_def, Ring.inverse_eq_inv']
  rw [heq]
  have hdet : Measurable (fun M : Matrix (Fin 4) (Fin 4) ℝ => M.det) :=
    (continuous_id.matrix_det).measurable
  have hadj : Measurable (fun M : Matrix (Fin 4) (Fin 4) ℝ => M.adjugate) :=
    (continuous_id.matrix_adjugate).measurable
  refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
  exact hdet.inv.mul ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp hadj))

/-- Continuity of `QGSpectralClosures.frobSq4`. -/
private lemma continuous_frobSq4 : Continuous QGSpectralClosures.frobSq4 := by
  unfold QGSpectralClosures.frobSq4
  refine continuous_sum_finset Finset.univ fun i _ =>
    continuous_sum_finset Finset.univ fun j _ => ?_
  exact ((continuous_apply j).comp (continuous_apply i)).pow 2

/-- Measurability of `QGSpectralClosures.frobSq4`. -/
private lemma measurable_frobSq4 : Measurable QGSpectralClosures.frobSq4 :=
  continuous_frobSq4.measurable

/-- Continuity of `QGSpectralClosures.christoffel4` in `(ginv, dg)`. -/
private lemma continuous_christoffel4 {α : Type*} [TopologicalSpace α]
    {ginv : α → Matrix (Fin 4) (Fin 4) ℝ}
    {dg : α → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ}
    (hginv : Continuous ginv) (hdg : Continuous dg)
    (ρ μ ν : Fin 4) :
    Continuous (fun c => QGSpectralClosures.christoffel4 (ginv c) (dg c) ρ μ ν) := by
  unfold QGSpectralClosures.christoffel4
  simp only [Fin.sum_univ_four]
  have hterm : ∀ σ : Fin 4, Continuous (fun c =>
      ginv c ρ σ * (dg c μ σ ν + dg c ν μ σ - dg c σ μ ν)) := fun σ =>
    ((continuous_apply σ).comp ((continuous_apply ρ).comp hginv)).mul
      ((((continuous_apply ν).comp ((continuous_apply σ).comp ((continuous_apply μ).comp hdg))).add
        ((continuous_apply σ).comp ((continuous_apply μ).comp ((continuous_apply ν).comp hdg)))).sub
        ((continuous_apply ν).comp ((continuous_apply μ).comp ((continuous_apply σ).comp hdg))))
  exact continuous_const.mul ((((hterm 0).add (hterm 1)).add (hterm 2)).add (hterm 3))

/-- Continuity of `QGSpectralClosures.ehDensity4` along continuous `(ginv, dg)`. -/
private lemma continuous_ehDensity4 {α : Type*} [TopologicalSpace α]
    {ginv : α → Matrix (Fin 4) (Fin 4) ℝ}
    {dg : α → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ}
    (hginv : Continuous ginv) (hdg : Continuous dg) :
    Continuous (fun c => QGSpectralClosures.ehDensity4 (ginv c) (dg c)) := by
  unfold QGSpectralClosures.ehDensity4
  refine continuous_sum_finset Finset.univ fun μ _ =>
    continuous_sum_finset Finset.univ fun ν _ => ?_
  have hg : Continuous (fun c => ginv c μ ν) :=
    (continuous_apply ν).comp ((continuous_apply μ).comp hginv)
  refine hg.mul (continuous_sum_finset Finset.univ fun ρ _ =>
    continuous_sum_finset Finset.univ fun σ _ => ?_)
  have h1 := continuous_christoffel4 hginv hdg ρ μ σ
  have h2 := continuous_christoffel4 hginv hdg σ ν ρ
  have h3 := continuous_christoffel4 hginv hdg ρ μ ν
  have h4 := continuous_christoffel4 hginv hdg σ ρ σ
  exact (h1.mul h2).sub (h3.mul h4)

/-- Measurability of `QGSpectralClosures.christoffel4` along measurable `(ginv, dg)`. -/
private lemma measurable_christoffel4 {α : Type*} [MeasurableSpace α]
    {ginv : α → Matrix (Fin 4) (Fin 4) ℝ}
    {dg : α → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ}
    (hginv : Measurable ginv) (hdg : Measurable dg)
    (ρ μ ν : Fin 4) :
    Measurable (fun c => QGSpectralClosures.christoffel4 (ginv c) (dg c) ρ μ ν) := by
  unfold QGSpectralClosures.christoffel4
  simp only [Fin.sum_univ_four]
  have hterm : ∀ σ : Fin 4, Measurable (fun c =>
      ginv c ρ σ * (dg c μ σ ν + dg c ν μ σ - dg c σ μ ν)) := fun σ =>
    ((measurable_pi_apply σ).comp ((measurable_pi_apply ρ).comp hginv)).mul
      ((((measurable_pi_apply ν).comp ((measurable_pi_apply σ).comp ((measurable_pi_apply μ).comp hdg))).add
        ((measurable_pi_apply σ).comp ((measurable_pi_apply μ).comp ((measurable_pi_apply ν).comp hdg)))).sub
        ((measurable_pi_apply ν).comp ((measurable_pi_apply μ).comp ((measurable_pi_apply σ).comp hdg))))
  exact measurable_const.mul ((((hterm 0).add (hterm 1)).add (hterm 2)).add (hterm 3))

/-- Measurability of `QGSpectralClosures.ehDensity4` along measurable `(ginv, dg)`. -/
private lemma measurable_ehDensity4 {α : Type*} [MeasurableSpace α]
    {ginv : α → Matrix (Fin 4) (Fin 4) ℝ}
    {dg : α → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ}
    (hginv : Measurable ginv) (hdg : Measurable dg) :
    Measurable (fun c => QGSpectralClosures.ehDensity4 (ginv c) (dg c)) := by
  unfold QGSpectralClosures.ehDensity4
  refine measurable_sum_finset Finset.univ fun μ _ =>
    measurable_sum_finset Finset.univ fun ν _ => ?_
  have hg : Measurable (fun c => ginv c μ ν) :=
    (measurable_pi_apply ν).comp ((measurable_pi_apply μ).comp hginv)
  refine hg.mul (measurable_sum_finset Finset.univ fun ρ _ =>
    measurable_sum_finset Finset.univ fun σ _ => ?_)
  have h1 := measurable_christoffel4 hginv hdg ρ μ σ
  have h2 := measurable_christoffel4 hginv hdg σ ν ρ
  have h3 := measurable_christoffel4 hginv hdg ρ μ ν
  have h4 := measurable_christoffel4 hginv hdg σ ρ σ
  exact (h1.mul h2).sub (h3.mul h4)

private lemma continuous_frobSq4_comp {α : Type*} [TopologicalSpace α]
    {M : α → Matrix (Fin 4) (Fin 4) ℝ} (hM : Continuous M) :
    Continuous (fun c => QGSpectralClosures.frobSq4 (M c)) := by
  unfold QGSpectralClosures.frobSq4
  refine continuous_sum_finset (Finset.univ : Finset (Fin 4)) fun i _ =>
    continuous_sum_finset (Finset.univ : Finset (Fin 4)) fun j _ => ?_
  exact ((continuous_apply j).comp ((continuous_apply i).comp hM)).pow 2

private lemma measurable_frobSq4_comp {α : Type*} [MeasurableSpace α]
    {M : α → Matrix (Fin 4) (Fin 4) ℝ} (hM : Measurable M) :
    Measurable (fun c => QGSpectralClosures.frobSq4 (M c)) := by
  unfold QGSpectralClosures.frobSq4
  refine measurable_sum_finset (Finset.univ : Finset (Fin 4)) fun i _ =>
    measurable_sum_finset (Finset.univ : Finset (Fin 4)) fun j _ => ?_
  exact ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp hM)).pow_const 2

private lemma continuous_siteAction {α : Type*} [TopologicalSpace α]
    (c_H : ℝ)
    {ginv : α → Matrix (Fin 4) (Fin 4) ℝ}
    {dg : α → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ}
    (hginv : Continuous ginv) (hdg : Continuous dg) :
    Continuous (fun c =>
      (-QGSpectralClosures.ehDensity4 (ginv c) (dg c)) +
      c_H * ∑ μ : Fin 4, QGSpectralClosures.frobSq4 (ginv c * dg c μ)) := by
  have heh : Continuous (fun c => -QGSpectralClosures.ehDensity4 (ginv c) (dg c)) :=
    (continuous_ehDensity4 hginv hdg).neg
  have hfrob : ∀ μ : Fin 4, Continuous (fun c => QGSpectralClosures.frobSq4 (ginv c * dg c μ)) :=
    fun μ => continuous_frobSq4_comp (continuous_matrix4_mul hginv ((continuous_apply μ).comp hdg))
  have hsum : Continuous (fun c => ∑ μ : Fin 4, QGSpectralClosures.frobSq4 (ginv c * dg c μ)) := by
    have heq : (fun c => ∑ μ : Fin 4, QGSpectralClosures.frobSq4 (ginv c * dg c μ)) =
        fun c => QGSpectralClosures.frobSq4 (ginv c * dg c 0) +
          QGSpectralClosures.frobSq4 (ginv c * dg c 1) +
          QGSpectralClosures.frobSq4 (ginv c * dg c 2) +
          QGSpectralClosures.frobSq4 (ginv c * dg c 3) := by
      funext c; exact Fin.sum_univ_four _
    rw [heq]
    exact (((hfrob 0).add (hfrob 1)).add (hfrob 2)).add (hfrob 3)
  exact heh.add (continuous_const.mul hsum)

private lemma measurable_siteAction {α : Type*} [MeasurableSpace α]
    (c_H : ℝ)
    {ginv : α → Matrix (Fin 4) (Fin 4) ℝ}
    {dg : α → Fin 4 → Matrix (Fin 4) (Fin 4) ℝ}
    (hginv : Measurable ginv) (hdg : Measurable dg) :
    Measurable (fun c =>
      (-QGSpectralClosures.ehDensity4 (ginv c) (dg c)) +
      c_H * ∑ μ : Fin 4, QGSpectralClosures.frobSq4 (ginv c * dg c μ)) := by
  have heh : Measurable (fun c => -QGSpectralClosures.ehDensity4 (ginv c) (dg c)) :=
    (measurable_ehDensity4 hginv hdg).neg
  have hfrob : ∀ μ : Fin 4, Measurable (fun c => QGSpectralClosures.frobSq4 (ginv c * dg c μ)) :=
    fun μ => measurable_frobSq4_comp (measurable_matrix4_mul hginv ((measurable_pi_apply μ).comp hdg))
  have hsum : Measurable (fun c => ∑ μ : Fin 4, QGSpectralClosures.frobSq4 (ginv c * dg c μ)) := by
    have heq : (fun c => ∑ μ : Fin 4, QGSpectralClosures.frobSq4 (ginv c * dg c μ)) =
        fun c => QGSpectralClosures.frobSq4 (ginv c * dg c 0) +
          QGSpectralClosures.frobSq4 (ginv c * dg c 1) +
          QGSpectralClosures.frobSq4 (ginv c * dg c 2) +
          QGSpectralClosures.frobSq4 (ginv c * dg c 3) := by
      funext c; exact Fin.sum_univ_four _
    rw [heq]
    exact (((hfrob 0).add (hfrob 1)).add (hfrob 2)).add (hfrob 3)
  exact heh.add (measurable_const.mul hsum)

/-- Continuity of `c ↦ qgBareAction4D L a κ_sq c_H (expField4D L c)` on all of `FieldCoord4D L`
    (for every `L` with `NeZero L` and all `a, κ_sq, c_H : ℝ`, with no division-by-zero
    singularity since `(expUnimodular4D v).mat⁻¹ = exp (-sym0Matrix v)`). -/
theorem continuous_qgBareAction4D_expField4D (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ) :
    Continuous (fun c : FieldCoord4D L => qgBareAction4D L a κ_sq c_H (expField4D L c)) := by
  unfold qgBareAction4D
  refine continuous_const.mul (continuous_sum_finset (Finset.univ : Finset (Site4D L)) fun x _ => ?_)
  have hginv : Continuous (fun c : FieldCoord4D L => (expField4D L c x).mat⁻¹) :=
    continuous_expUnimodular4D_inv.comp (continuous_apply x)
  have hdg : Continuous (fun c : FieldCoord4D L => latticeMetricDeriv L a (expField4D L c) x) :=
    continuous_pi fun μ => by
      unfold latticeMetricDeriv
      exact ((continuous_expUnimodular4D_mat.comp (continuous_apply (shiftSite4D x μ))).sub
        (continuous_expUnimodular4D_mat.comp (continuous_apply x))).const_smul a⁻¹
  exact continuous_siteAction c_H hginv hdg

/-- Global Borel measurability of `qgBareAction4D L a κ_sq c_H` with respect to
    `instMeasUnimodularField4D L`. -/
theorem measurable_qgBareAction4D (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ) :
    @Measurable (UnimodularField4D L) ℝ (instMeasUnimodularField4D L) inferInstance
      (qgBareAction4D L a κ_sq c_H) := by
  let _ : MeasurableSpace (UnimodularField4D L) := instMeasUnimodularField4D L
  let actMat : (Site4D L → Matrix (Fin 4) (Fin 4) ℝ) → ℝ := fun M =>
    (a ^ 4 / κ_sq) * ∑ x : Site4D L,
      ((-QGSpectralClosures.ehDensity4 (M x)⁻¹
          (fun μ => a⁻¹ • (M (shiftSite4D x μ) - M x))) +
       c_H * ∑ μ : Fin 4,
         QGSpectralClosures.frobSq4 ((M x)⁻¹ * (a⁻¹ • (M (shiftSite4D x μ) - M x))))
  have hact_eq : qgBareAction4D L a κ_sq c_H = actMat ∘ fieldMatEval4D L := rfl
  rw [hact_eq]
  have hfield_meas : Measurable (fieldMatEval4D L) :=
    comap_measurable (fieldMatEval4D L)
  have hact_meas : Measurable actMat := by
    refine measurable_const.mul (measurable_sum_finset (Finset.univ : Finset (Site4D L)) fun x _ => ?_)
    have hginv : Measurable (fun M : Site4D L → Matrix (Fin 4) (Fin 4) ℝ => (M x)⁻¹) :=
      measurable_matrix4_inv.comp (measurable_pi_apply x)
    have hdg : Measurable (fun M : Site4D L → Matrix (Fin 4) (Fin 4) ℝ =>
        fun μ : Fin 4 => a⁻¹ • (M (shiftSite4D x μ) - M x)) :=
      measurable_pi_iff.mpr fun μ =>
        ((measurable_pi_apply (shiftSite4D x μ)).sub (measurable_pi_apply x)).const_smul a⁻¹
    exact measurable_siteAction c_H hginv hdg
  exact hact_meas.comp hfield_meas

/-- Any continuous function on `FieldCoord4D L` is integrable with respect to the compactly
    supported probability measure `muCoord4D L`. -/
theorem integrable_of_continuous_muCoord4D (L : ℕ) [NeZero L] {f : FieldCoord4D L → ℝ}
    (hf : Continuous f) : Integrable f (muCoord4D L) := by
  obtain ⟨M, hM⟩ := (isCompact_coordBox4D L).exists_bound_of_continuousOn hf.continuousOn
  refine Integrable.of_bound hf.aestronglyMeasurable M ?_
  have hae : ∀ᵐ c ∂(muCoord4D L), c ∈ coordBox4D L := by
    rw [ae_iff]
    exact muCoord4D_compl_coordBox4D L
  filter_upwards [hae] with c hc
  exact hM c hc

/-- Automatic integrability of the Boltzmann weight `c ↦ exp (-qgBareAction4D ... (expField4D c))`
    under `muCoord4D L`. -/
theorem integrable_boltzmann_coord (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ) :
    Integrable (fun c : FieldCoord4D L =>
      Real.exp (-(qgBareAction4D L a κ_sq c_H (expField4D L c)))) (muCoord4D L) :=
  integrable_of_continuous_muCoord4D L
    (Real.continuous_exp.comp (continuous_qgBareAction4D_expField4D L a κ_sq c_H).neg)

/-- Change-of-variables formula expressing `qgBarePartitionFunction` under `muRef4D L` as a
    literal Lebesgue integral over the flat coordinate space `FieldCoord4D L`. -/
theorem qgBarePartitionFunction_eq_coord_integral (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ) :
    @qgBarePartitionFunction L _ (instMeasUnimodularField4D L) a κ_sq c_H (muRef4D L) =
      ∫ c : FieldCoord4D L,
        Real.exp (-(qgBareAction4D L a κ_sq c_H (expField4D L c))) ∂(muCoord4D L) := by
  let _ : MeasurableSpace (UnimodularField4D L) := instMeasUnimodularField4D L
  unfold qgBarePartitionFunction muRef4D
  have hmeas_w : Measurable (fun g : UnimodularField4D L =>
      Real.exp (-(qgBareAction4D L a κ_sq c_H g))) :=
    Real.continuous_exp.measurable.comp (measurable_qgBareAction4D L a κ_sq c_H).neg
  exact integral_map (measurable_expField4D L).aemeasurable hmeas_w.aestronglyMeasurable

/-- **Goal 2 — Strict Positivity of the Bare 4D Unimodular Boltzmann Partition Function:**
    Literally discharges the `hZ_pos` field of `HardenedQGOSAxioms4DData` for every `L` with
    `NeZero L` and all `a, κ_sq, c_H : ℝ`. -/
theorem qgBarePartitionFunction_pos (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ) :
    0 < @qgBarePartitionFunction L _ (instMeasUnimodularField4D L) a κ_sq c_H (muRef4D L) := by
  rw [qgBarePartitionFunction_eq_coord_integral]
  let w : FieldCoord4D L → ℝ :=
    fun c => Real.exp (-(qgBareAction4D L a κ_sq c_H (expField4D L c)))
  have hw_cont : Continuous w :=
    Real.continuous_exp.comp (continuous_qgBareAction4D_expField4D L a κ_sq c_H).neg
  obtain ⟨c_min, _hc_min_mem, hc_min⟩ :=
    (isCompact_coordBox4D L).exists_isMinOn (coordBox4D_nonempty L) hw_cont.continuousOn
  have hm_pos : 0 < w c_min := Real.exp_pos _
  have hae : ∀ᵐ c ∂(muCoord4D L), w c_min ≤ w c := by
    have hmem : ∀ᵐ c ∂(muCoord4D L), c ∈ coordBox4D L := by
      rw [ae_iff]
      exact muCoord4D_compl_coordBox4D L
    filter_upwards [hmem] with c hc
    exact hc_min hc
  have hle : (∫ _ : FieldCoord4D L, w c_min ∂(muCoord4D L)) ≤ ∫ c, w c ∂(muCoord4D L) :=
    integral_mono_ae (integrable_const _) (integrable_boltzmann_coord L a κ_sq c_H) hae
  have hconst : (∫ _ : FieldCoord4D L, w c_min ∂(muCoord4D L)) = w c_min := by
    simp [integral_const]
  rw [hconst] at hle
  exact lt_of_lt_of_le hm_pos hle

/-- Specialization of `qgBarePartitionFunction_pos` to strictly positive physical parameters
    `0 < a`, `0 < κ_sq`, `0 < c_H`. -/
theorem qgBarePartitionFunction_pos_physical (L : ℕ) [NeZero L]
    (a κ_sq c_H : ℝ) (_ha : 0 < a) (_hκ : 0 < κ_sq) (_hcH : 0 < c_H) :
    0 < @qgBarePartitionFunction L _ (instMeasUnimodularField4D L) a κ_sq c_H (muRef4D L) :=
  qgBarePartitionFunction_pos L a κ_sq c_H

/-- Change-of-variables formula expressing `qgBareExpectation` under `muRef4D L` as a ratio
    of flat-coordinate integrals over `FieldCoord4D L`. -/
theorem qgBareExpectation_eq_coord_ratio (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    (O : UnimodularField4D L → ℝ)
    (hO : @Measurable (UnimodularField4D L) ℝ (instMeasUnimodularField4D L) inferInstance O) :
    @qgBareExpectation L _ (instMeasUnimodularField4D L) a κ_sq c_H (muRef4D L) O =
      (∫ c : FieldCoord4D L,
        O (expField4D L c) *
          Real.exp (-(qgBareAction4D L a κ_sq c_H (expField4D L c))) ∂(muCoord4D L)) /
        (∫ c : FieldCoord4D L,
          Real.exp (-(qgBareAction4D L a κ_sq c_H (expField4D L c))) ∂(muCoord4D L)) := by
  let _ : MeasurableSpace (UnimodularField4D L) := instMeasUnimodularField4D L
  unfold qgBareExpectation
  rw [qgBarePartitionFunction_eq_coord_integral]
  congr 1
  unfold muRef4D
  have hmeas_prod : Measurable (fun g : UnimodularField4D L =>
      O g * Real.exp (-(qgBareAction4D L a κ_sq c_H g))) :=
    hO.mul (Real.continuous_exp.measurable.comp (measurable_qgBareAction4D L a κ_sq c_H).neg)
  exact integral_map (measurable_expField4D L).aemeasurable hmeas_prod.aestronglyMeasurable

/-! ## Section 3: Strict Variance Positivity → Bare-Measure `dim H_QG ≥ 2` Brick -/

/-- Every open metric ball centered at a point `c₀ ∈ coordBox4D L` has strictly positive
    `muCoord4D L`-measure inside `coordBox4D L`. -/
theorem muCoord4D_inter_ball_pos (L : ℕ) [NeZero L] {c₀ : FieldCoord4D L}
    (hc₀ : c₀ ∈ coordBox4D L) {δ : ℝ} (hδ : 0 < δ) :
    0 < muCoord4D L (coordBox4D L ∩ Metric.ball c₀ δ) := by
  let subBox : FieldCoord4D L → ℝ → Set (FieldCoord4D L) := fun c r =>
    Set.univ.pi fun x : Site4D L =>
      Set.univ.pi fun i : Fin 9 =>
        Set.Ioo (max (-1) (c x i - r)) (min 1 (c x i + r))
  have hsub_subset : subBox c₀ (δ / 2) ⊆ coordBox4D L ∩ Metric.ball c₀ δ := by
    intro c hc
    refine ⟨?_, ?_⟩
    · intro x _ i _
      have hci := hc x (Set.mem_univ x) i (Set.mem_univ i)
      exact ⟨le_of_lt (lt_of_le_of_lt (le_max_left _ _) hci.1),
             le_of_lt (lt_of_lt_of_le hci.2 (min_le_left _ _))⟩
    · rw [Metric.mem_ball, dist_pi_lt_iff hδ]
      intro x
      rw [dist_pi_lt_iff hδ]
      intro i
      have hci := hc x (Set.mem_univ x) i (Set.mem_univ i)
      rw [Real.dist_eq, abs_lt]
      have hlo : c₀ x i - δ / 2 < c x i := lt_of_le_of_lt (le_max_right _ _) hci.1
      have hhi : c x i < c₀ x i + δ / 2 := lt_of_lt_of_le hci.2 (min_le_right _ _)
      constructor <;> linarith
  have hsub_pos : 0 < muCoord4D L (subBox c₀ (δ / 2)) := by
    dsimp [muCoord4D, subBox]
    rw [Measure.pi_pi]
    refine pos_iff_ne_zero.mpr (Finset.prod_ne_zero_iff.mpr fun x _ => ?_)
    rw [Measure.pi_pi]
    refine Finset.prod_ne_zero_iff.mpr fun i _ => ?_
    have hci := hc₀ x (Set.mem_univ x) i (Set.mem_univ i)
    have hlt : max (-1 : ℝ) (c₀ x i - δ / 2) < min 1 (c₀ x i + δ / 2) := by
      apply max_lt
      · exact lt_min (by norm_num) (by linarith [hci.1])
      · exact lt_min (by linarith [hci.2]) (by linarith)
    have hinter : Set.Ioo (max (-1 : ℝ) (c₀ x i - δ / 2)) (min 1 (c₀ x i + δ / 2)) ∩
        Set.Icc (-1 : ℝ) 1 =
        Set.Ioo (max (-1 : ℝ) (c₀ x i - δ / 2)) (min 1 (c₀ x i + δ / 2)) := by
      refine Set.inter_eq_left.mpr fun t ht => ?_
      exact ⟨le_of_lt (lt_of_le_of_lt (le_max_left _ _) ht.1),
             le_of_lt (lt_of_lt_of_le ht.2 (min_le_left _ _))⟩
    rw [unitIntervalProbMeasure, smul_apply, Measure.restrict_apply measurableSet_Ioo,
      hinter, Real.volume_Ioo]
    exact ne_of_gt (ENNReal.mul_pos (ENNReal.inv_ne_zero.mpr (by norm_num))
      (ne_of_gt (ENNReal.ofReal_pos.mpr (sub_pos.mpr hlt))))
  exact lt_of_lt_of_le hsub_pos (measure_mono hsub_subset)

/-- Auxiliary lemma: if a continuous nonnegative function `f : FieldCoord4D L → ℝ` is strictly
    positive at some point `c₀ ∈ coordBox4D L`, then `0 < ∫ c, f c ∂(muCoord4D L)`. -/
theorem integral_pos_of_continuous_nonneg_pos_at (L : ℕ) [NeZero L] {f : FieldCoord4D L → ℝ}
    (hf_cont : Continuous f) (hf_nn : ∀ c, 0 ≤ f c)
    {c₀ : FieldCoord4D L} (hc₀ : c₀ ∈ coordBox4D L) (hf_pos : 0 < f c₀) :
    0 < ∫ c : FieldCoord4D L, f c ∂(muCoord4D L) := by
  let ε : ℝ := f c₀ / 2
  have hε_pos : 0 < ε := half_pos hf_pos
  have hopen : IsOpen {c : FieldCoord4D L | ε < f c} :=
    isOpen_lt continuous_const hf_cont
  have hmem : c₀ ∈ {c : FieldCoord4D L | ε < f c} := by
    change f c₀ / 2 < f c₀
    linarith
  obtain ⟨δ, hδ_pos, hball⟩ := Metric.isOpen_iff.mp hopen c₀ hmem
  let U : Set (FieldCoord4D L) := coordBox4D L ∩ Metric.ball c₀ δ
  have hU_meas : MeasurableSet U :=
    (isCompact_coordBox4D L).isClosed.measurableSet.inter Metric.isOpen_ball.measurableSet
  have hU_pos : 0 < muCoord4D L U := muCoord4D_inter_ball_pos L hc₀ hδ_pos
  have hU_toReal_pos : 0 < (muCoord4D L U).toReal :=
    ENNReal.toReal_pos (ne_of_gt hU_pos) (measure_ne_top _ _)
  have hf_int : Integrable f (muCoord4D L) := integrable_of_continuous_muCoord4D L hf_cont
  have hstep1 : (∫ _ in U, ε ∂(muCoord4D L)) ≤ ∫ c in U, f c ∂(muCoord4D L) := by
    refine setIntegral_mono_on (integrable_const ε).integrableOn hf_int.integrableOn hU_meas ?_
    intro c hc
    exact le_of_lt (hball hc.2)
  have hstep2 : (∫ c in U, f c ∂(muCoord4D L)) ≤ ∫ c, f c ∂(muCoord4D L) :=
    setIntegral_le_integral hf_int (Filter.Eventually.of_forall hf_nn)
  have hconst_val : (∫ _ in U, ε ∂(muCoord4D L)) = (muCoord4D L U).toReal * ε := by
    simp [integral_const, Measure.real]
  rw [hconst_val] at hstep1
  exact lt_of_lt_of_le (mul_pos hU_toReal_pos hε_pos) (hstep1.trans hstep2)

/-- Canonical measurable lift of a coordinate observable `O : FieldCoord4D L → ℝ` to
    `UnimodularField4D L → ℝ`, equal to `O c` on the compact support image
    `expField4D L '' coordBox4D L` and `0` outside. -/
noncomputable def liftCoordObs (L : ℕ) (O : FieldCoord4D L → ℝ) :
    UnimodularField4D L → ℝ :=
  Set.indicator (expField4D L '' coordBox4D L)
    (fun g => O (Function.invFun (expField4D L) g))

/-- `liftCoordObs L O` recovers `O c` identically on `coordBox4D L`. -/
theorem liftCoordObs_expField4D (L : ℕ) (O : FieldCoord4D L → ℝ)
    {c : FieldCoord4D L} (hc : c ∈ coordBox4D L) :
    liftCoordObs L O (expField4D L c) = O c := by
  unfold liftCoordObs
  have hmem : expField4D L c ∈ expField4D L '' coordBox4D L := ⟨c, hc, rfl⟩
  rw [Set.indicator_of_mem hmem,
    Function.leftInverse_invFun (expField4D_injective L) c]

/-- Whenever `O : FieldCoord4D L → ℝ` is continuous, its lift `liftCoordObs L O` is Borel
    measurable with respect to `instMeasUnimodularField4D L`. -/
theorem measurable_liftCoordObs (L : ℕ) [NeZero L] {O : FieldCoord4D L → ℝ} (hO : Continuous O) :
    @Measurable (UnimodularField4D L) ℝ (instMeasUnimodularField4D L) inferInstance
      (liftCoordObs L O) := by
  classical
  let _ : MeasurableSpace (UnimodularField4D L) := instMeasUnimodularField4D L
  let φ : FieldCoord4D L → (Site4D L → Matrix (Fin 4) (Fin 4) ℝ) :=
    fun c => fieldMatEval4D L (expField4D L c)
  have hφ_cont : Continuous φ := continuous_fieldMatEval_expField4D L
  have hφ_inj : Function.Injective φ :=
    (fieldMatEval4D_injective L).comp (expField4D_injective L)
  let K : Set (FieldCoord4D L) := coordBox4D L
  let φK : Set (Site4D L → Matrix (Fin 4) (Fin 4) ℝ) := φ '' K
  have hK_compact : IsCompact K := isCompact_coordBox4D L
  have hφK_closed : IsClosed φK := (hK_compact.image hφ_cont).isClosed
  let O_mat : (Site4D L → Matrix (Fin 4) (Fin 4) ℝ) → ℝ :=
    Set.indicator φK (fun M => O (Function.invFun φ M))
  have hcomp_eq : liftCoordObs L O = O_mat ∘ fieldMatEval4D L := by
    funext g
    by_cases hg : g ∈ expField4D L '' K
    · obtain ⟨c, hc, rfl⟩ := hg
      change liftCoordObs L O (expField4D L c) = O_mat (φ c)
      rw [liftCoordObs_expField4D L O hc]
      have hmem : φ c ∈ φK := ⟨c, hc, rfl⟩
      dsimp only [O_mat]
      rw [Set.indicator_of_mem hmem, Function.leftInverse_invFun hφ_inj c]
    · have hnot : fieldMatEval4D L g ∉ φK := by
        rintro ⟨c, hc, hce⟩
        exact hg ⟨c, hc, fieldMatEval4D_injective L hce⟩
      dsimp only [liftCoordObs, O_mat, Function.comp_apply]
      rw [Set.indicator_of_notMem hg, Set.indicator_of_notMem hnot]
  rw [hcomp_eq]
  have hO_mat_meas : Measurable O_mat := by
    refine measurable_of_isClosed fun s hs => ?_
    let A : Set (FieldCoord4D L) := K ∩ O ⁻¹' s
    have hA_closed : IsClosed A := hK_compact.isClosed.inter (hs.preimage hO)
    have hA_compact : IsCompact A := hK_compact.of_isClosed_subset hA_closed Set.inter_subset_left
    have hφA_closed : IsClosed (φ '' A) := (hA_compact.image hφ_cont).isClosed
    have hpre : O_mat ⁻¹' s = (φ '' A) ∪ (if (0 : ℝ) ∈ s then φKᶜ else ∅) := by
      ext M
      by_cases hM : M ∈ φK
      · obtain ⟨c, hc, rfl⟩ := hM
        have hval : O_mat (φ c) = O c := by
          have hmem : φ c ∈ φK := ⟨c, hc, rfl⟩
          dsimp only [O_mat]
          rw [Set.indicator_of_mem hmem, Function.leftInverse_invFun hφ_inj c]
        have hnotc : ¬ φ c ∈ φKᶜ := not_not.mpr ⟨c, hc, rfl⟩
        simp only [Set.mem_preimage, hval, Set.mem_union]
        constructor
        · intro hcs
          exact Or.inl ⟨c, ⟨hc, hcs⟩, rfl⟩
        · rintro (⟨c', ⟨_, hc's⟩, hcc'⟩ | hrest)
          · exact (hφ_inj hcc') ▸ hc's
          · by_cases h0 : (0 : ℝ) ∈ s
            · simp only [h0, ite_true] at hrest
              exact False.elim (hnotc hrest)
            · simp only [h0, ite_false] at hrest
              exact False.elim hrest
      · have hval : O_mat M = 0 := Set.indicator_of_notMem hM _
        have hnotA : M ∉ φ '' A := fun ⟨c, ⟨hc, _⟩, hce⟩ => hM ⟨c, hc, hce⟩
        simp only [Set.mem_preimage, hval, Set.mem_union, hnotA, false_or]
        by_cases h0 : (0 : ℝ) ∈ s <;> simp [h0, hM]
    rw [hpre]
    refine hφA_closed.measurableSet.union ?_
    by_cases h0 : (0 : ℝ) ∈ s
    · simp only [h0, ite_true]
      exact hφK_closed.measurableSet.compl
    · simp only [h0, ite_false]
      exact MeasurableSet.empty
  exact hO_mat_meas.comp (comap_measurable (fieldMatEval4D L))

/-- **Goal 3a — Strict Variance Positivity & Vacuum Orthogonality for Coordinate Observables:**
    For any continuous `O : FieldCoord4D L → ℝ` taking two distinct values `O c₁ ≠ O c₂` at two
    points `c₁, c₂ ∈ coordBox4D L = [-1, 1]^{9 L⁴}`, the centered measurable lift
    `O_field - ⟨O_field⟩` is:
    1. strictly orthogonal to the constant vacuum `1`: `⟨O_field - ⟨O_field⟩⟩ = 0`, and
    2. has strictly positive bare variance: `0 < ⟨(O_field - ⟨O_field⟩)²⟩`,
    providing the literal bare-measure brick for `dim H_QG ≥ 2`. -/
theorem qgBareVariance_pos_of_distinct_on_box (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    {O : FieldCoord4D L → ℝ} (hO_cont : Continuous O)
    {c₁ c₂ : FieldCoord4D L} (hc₁ : c₁ ∈ coordBox4D L) (hc₂ : c₂ ∈ coordBox4D L)
    (hne : O c₁ ≠ O c₂) :
    let O_field := liftCoordObs L O
    let mean := @qgBareExpectation L _ (instMeasUnimodularField4D L) a κ_sq c_H
      (muRef4D L) O_field
    @qgBareExpectation L _ (instMeasUnimodularField4D L) a κ_sq c_H
      (muRef4D L) (fun g => O_field g - mean) = 0 ∧
    0 < @qgBareExpectation L _ (instMeasUnimodularField4D L) a κ_sq c_H
      (muRef4D L) (fun g => (O_field g - mean) ^ 2) := by
  intro O_field mean
  have hO_meas : @Measurable (UnimodularField4D L) ℝ (instMeasUnimodularField4D L) inferInstance
      O_field := measurable_liftCoordObs L hO_cont
  let w : FieldCoord4D L → ℝ :=
    fun c => Real.exp (-(qgBareAction4D L a κ_sq c_H (expField4D L c)))
  have hw_cont : Continuous w :=
    Real.continuous_exp.comp (continuous_qgBareAction4D_expField4D L a κ_sq c_H).neg
  have hZ_pos : 0 < ∫ c : FieldCoord4D L, w c ∂(muCoord4D L) := by
    rw [← qgBarePartitionFunction_eq_coord_integral]
    exact qgBarePartitionFunction_pos L a κ_sq c_H
  have hae_box : ∀ᵐ c ∂(muCoord4D L), c ∈ coordBox4D L := by
    rw [ae_iff]
    exact muCoord4D_compl_coordBox4D L
  have hmean_eq : mean = (∫ c, O c * w c ∂(muCoord4D L)) / ∫ c, w c ∂(muCoord4D L) := by
    dsimp only [mean, O_field]
    rw [qgBareExpectation_eq_coord_ratio L a κ_sq c_H (liftCoordObs L O) hO_meas]
    congr 1
    refine integral_congr_ae ?_
    filter_upwards [hae_box] with c hc
    rw [liftCoordObs_expField4D L O hc]
  constructor
  · rw [qgBareExpectation_eq_coord_ratio L a κ_sq c_H (fun g => O_field g - mean)
      (hO_meas.sub measurable_const)]
    have hnum_eq :
        (∫ c, (O_field (expField4D L c) - mean) * w c ∂(muCoord4D L)) =
        ∫ c, (O c * w c - mean * w c) ∂(muCoord4D L) := by
      refine integral_congr_ae ?_
      filter_upwards [hae_box] with c hc
      dsimp only [O_field]
      rw [liftCoordObs_expField4D L O hc, sub_mul]
    have hsub_int :
        (∫ c, (O c * w c - mean * w c) ∂(muCoord4D L)) =
        (∫ c, O c * w c ∂(muCoord4D L)) - mean * ∫ c, w c ∂(muCoord4D L) := by
      rw [integral_sub
        (f := fun c => O c * w c) (g := fun c => mean * w c)
        (integrable_of_continuous_muCoord4D L (hO_cont.mul hw_cont))
        ((integrable_of_continuous_muCoord4D L hw_cont).const_mul mean),
        integral_const_mul]
    change (∫ c, (O_field (expField4D L c) - mean) * w c ∂(muCoord4D L)) /
      (∫ c, w c ∂(muCoord4D L)) = 0
    rw [hnum_eq, hsub_int, hmean_eq, div_mul_cancel₀ _ (ne_of_gt hZ_pos), sub_self, zero_div]
  · rw [qgBareExpectation_eq_coord_ratio L a κ_sq c_H (fun g => (O_field g - mean) ^ 2)
      ((hO_meas.sub measurable_const).pow_const 2)]
    have hnum_eq :
        (∫ c, (O_field (expField4D L c) - mean) ^ 2 * w c ∂(muCoord4D L)) =
        ∫ c, (O c - mean) ^ 2 * w c ∂(muCoord4D L) := by
      refine integral_congr_ae ?_
      filter_upwards [hae_box] with c hc
      dsimp only [O_field]
      rw [liftCoordObs_expField4D L O hc]
    change 0 < (∫ c, (O_field (expField4D L c) - mean) ^ 2 * w c ∂(muCoord4D L)) /
      (∫ c, w c ∂(muCoord4D L))
    rw [hnum_eq]
    have hex : ∃ c₀ ∈ coordBox4D L, O c₀ ≠ mean := by
      by_cases h1 : O c₁ = mean
      · exact ⟨c₂, hc₂, fun h2 => hne (h1.trans h2.symm)⟩
      · exact ⟨c₁, hc₁, h1⟩
    obtain ⟨c₀, hc₀, hne0⟩ := hex
    have hvar_num_pos : 0 < ∫ c, (O c - mean) ^ 2 * w c ∂(muCoord4D L) :=
      integral_pos_of_continuous_nonneg_pos_at L
        (((hO_cont.sub continuous_const).pow 2).mul hw_cont)
        (fun c => mul_nonneg (sq_nonneg _) (Real.exp_nonneg _))
        hc₀
        (mul_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hne0)) (Real.exp_pos _))
    exact div_pos hvar_num_pos hZ_pos

/-- **Goal 3b — Strict Variance Positivity Directly for `UnimodularField4D L` Observables:**
    For any measurable observable `O_field : UnimodularField4D L → ℝ` whose pullback
    `O_field ∘ expField4D L` is continuous and takes two distinct values on `coordBox4D L`,
    the centered observable satisfies `⟨O_field - ⟨O_field⟩⟩ = 0` and
    `0 < ⟨(O_field - ⟨O_field⟩)²⟩`. -/
theorem qgBareVariance_pos_of_field_obs (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    {O_field : UnimodularField4D L → ℝ}
    (hO_meas : @Measurable (UnimodularField4D L) ℝ (instMeasUnimodularField4D L) inferInstance
      O_field)
    (hO_cont : Continuous (fun c : FieldCoord4D L => O_field (expField4D L c)))
    {c₁ c₂ : FieldCoord4D L} (hc₁ : c₁ ∈ coordBox4D L) (hc₂ : c₂ ∈ coordBox4D L)
    (hne : O_field (expField4D L c₁) ≠ O_field (expField4D L c₂)) :
    let mean := @qgBareExpectation L _ (instMeasUnimodularField4D L) a κ_sq c_H
      (muRef4D L) O_field
    @qgBareExpectation L _ (instMeasUnimodularField4D L) a κ_sq c_H
      (muRef4D L) (fun g => O_field g - mean) = 0 ∧
    0 < @qgBareExpectation L _ (instMeasUnimodularField4D L) a κ_sq c_H
      (muRef4D L) (fun g => (O_field g - mean) ^ 2) := by
  intro mean
  let w : FieldCoord4D L → ℝ :=
    fun c => Real.exp (-(qgBareAction4D L a κ_sq c_H (expField4D L c)))
  have hw_cont : Continuous w :=
    Real.continuous_exp.comp (continuous_qgBareAction4D_expField4D L a κ_sq c_H).neg
  have hZ_pos : 0 < ∫ c : FieldCoord4D L, w c ∂(muCoord4D L) := by
    rw [← qgBarePartitionFunction_eq_coord_integral]
    exact qgBarePartitionFunction_pos L a κ_sq c_H
  have hmean_eq : mean =
      (∫ c, O_field (expField4D L c) * w c ∂(muCoord4D L)) / ∫ c, w c ∂(muCoord4D L) :=
    qgBareExpectation_eq_coord_ratio L a κ_sq c_H O_field hO_meas
  constructor
  · rw [qgBareExpectation_eq_coord_ratio L a κ_sq c_H (fun g => O_field g - mean)
      (hO_meas.sub measurable_const)]
    have hnum_eq :
        (∫ c, (O_field (expField4D L c) - mean) * w c ∂(muCoord4D L)) =
        ∫ c, (O_field (expField4D L c) * w c - mean * w c) ∂(muCoord4D L) :=
      integral_congr_ae (Filter.Eventually.of_forall fun c => sub_mul _ _ _)
    have hsub_int :
        (∫ c, (O_field (expField4D L c) * w c - mean * w c) ∂(muCoord4D L)) =
        (∫ c, O_field (expField4D L c) * w c ∂(muCoord4D L)) - mean * ∫ c, w c ∂(muCoord4D L) := by
      rw [integral_sub
        (f := fun c => O_field (expField4D L c) * w c) (g := fun c => mean * w c)
        (integrable_of_continuous_muCoord4D L (hO_cont.mul hw_cont))
        ((integrable_of_continuous_muCoord4D L hw_cont).const_mul mean),
        integral_const_mul]
    change (∫ c, (O_field (expField4D L c) - mean) * w c ∂(muCoord4D L)) /
      (∫ c, w c ∂(muCoord4D L)) = 0
    rw [hnum_eq, hsub_int, hmean_eq, div_mul_cancel₀ _ (ne_of_gt hZ_pos), sub_self, zero_div]
  · rw [qgBareExpectation_eq_coord_ratio L a κ_sq c_H (fun g => (O_field g - mean) ^ 2)
      ((hO_meas.sub measurable_const).pow_const 2)]
    change 0 < (∫ c, (O_field (expField4D L c) - mean) ^ 2 * w c ∂(muCoord4D L)) /
      (∫ c, w c ∂(muCoord4D L))
    have hex : ∃ c₀ ∈ coordBox4D L, O_field (expField4D L c₀) ≠ mean := by
      by_cases h1 : O_field (expField4D L c₁) = mean
      · exact ⟨c₂, hc₂, fun h2 => hne (h1.trans h2.symm)⟩
      · exact ⟨c₁, hc₁, h1⟩
    obtain ⟨c₀, hc₀, hne0⟩ := hex
    have hvar_num_pos :
        0 < ∫ c, (O_field (expField4D L c) - mean) ^ 2 * w c ∂(muCoord4D L) :=
      integral_pos_of_continuous_nonneg_pos_at L
        (((hO_cont.sub continuous_const).pow 2).mul hw_cont)
        (fun c => mul_nonneg (sq_nonneg _) (Real.exp_nonneg _))
        hc₀
        (mul_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hne0)) (Real.exp_pos _))
    exact div_pos hvar_num_pos hZ_pos

end QGSubGoal1LiteralSL4MeasureAndGaussianBridge
