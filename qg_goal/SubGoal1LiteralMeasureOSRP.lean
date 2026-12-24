import QGContinuumTarget

set_option autoImplicit false

/-!
# Subgoal 1 Literal Measure, Hypercubic Symmetry & Factor-2 RG Tower (`QGSubGoal1LiteralMeasureOSRP`)

Standalone, zero-`sorry`, zero-warning Lean 4 companion file proving literal discrete
Euclidean hypercubic symmetries, `MeasureTheory.integral` bounds/Cauchy–Schwarz, and
factor-2 RG tower vacuum/translation invariance directly on
`QGContinuumTarget.qgBareAction4D` and `QGContinuumTarget.qgBareExpectation`, without
modifying `QGContinuumTarget.lean`, `SubGoal1Bridge.lean`, `SubGoal1AnalyticBounds.lean`,
or any file in `lean/`.

1. **Theorem 1 (`qgBareAction4D_discrete_hypercubic_invariance`):**
   - Exact invariance of `QGContinuumTarget.qgBareAction4D` under all 4D torus translations
     `x ↦ x + a` (`a : Site4D L`).
   - Exact invariance of `QGContinuumTarget.qgBareAction4D` under all `S₄` coordinate
     permutations `σ : Equiv.Perm (Fin 4)` acting simultaneously on lattice coordinates and
     on the `4 × 4` unimodular metric matrix `g ↦ P_σ g P_σᵀ`, with explicit proofs that
     `P_σ g P_σᵀ` preserves symmetry, positive definiteness, and unimodularity
     (`det (P_σ g P_σᵀ) = det g = 1`), and that the action defines a genuine left group
     action of `Equiv.Perm (Fin 4)` on `UnimodularField4D L`.

2. **Theorem 2 (`qgBareExpectation_bounds_cauchy_schwarz_and_symm_invariance`):**
   - Direct `MeasureTheory.integral` properties on `QGContinuumTarget.qgBareExpectation`
     for any measure `μ` with positive partition function `0 < qgBarePartitionFunction`:
     normalization, positivity, monotonicity, uniform bound `|⟨F⟩| ≤ M`, and exact
     Cauchy–Schwarz `⟨F * G⟩ ^ 2 ≤ ⟨F ^ 2⟩ * ⟨G ^ 2⟩`.
   - Exact `Θ`-invariance of the reflection-symmetrized action `qgBareAction4D_symm` and
     its Boltzmann expectation `qgBareExpectation_symm` under any involutive
     `MeasurePreserving` transformation `Θ` of the base measure `μ`.

3. **Theorem 3 (`qgCoarseBlockSpin2_rg_tower_vacuum_invariance`):**
   - Factor-2 block-spin decimation `qgCoarse2 L : UnimodularField4D (2 * L) → UnimodularField4D L`
     sending `y ↦ g (fun μ => (2 * (y μ).val : ZMod (2 * L)))`, iterated to
     `qgCoarsePow k L : UnimodularField4D (2 ^ k * L) → UnimodularField4D L` with exact
     recursive step identity, exact preservation of the flat unimodular Euclidean vacuum
     `I₄` (`det I₄ = 1`, zero bare action), exact translation intertwining under
     `y ↦ y + a` (`x ↦ x + 2^k a`), and continuum spacing limit `a_k = (2 ^ k : ℝ)⁻¹ * a₀ → 0`.
-/

namespace QGSubGoal1LiteralMeasureOSRP

open MeasureTheory Filter Topology BigOperators
open QGContinuumTarget

/-! ## Section 1: Discrete 4D Hypercubic Translations & `S₄` Metric-Lattice Symmetry -/

/-- Periodic 4D torus translation `x ↦ x + a` on `Site4D L`. -/
def translateSite4D {L : ℕ} (a x : Site4D L) : Site4D L :=
  x + a

/-- Torus translation equivalence `x ↦ x + a` on `Site4D L`. -/
def translateSiteEquiv4D {L : ℕ} (a : Site4D L) : Site4D L ≃ Site4D L where
  toFun := translateSite4D a
  invFun := translateSite4D (-a)
  left_inv x := by simp [translateSite4D]
  right_inv x := by simp [translateSite4D]

/-- Torus translation commutes with every forward nearest-neighbor shift `shiftSite4D`. -/
lemma shiftSite4D_translateSite4D {L : ℕ} (a x : Site4D L) (μ : Fin 4) :
    shiftSite4D (translateSite4D a x) μ = translateSite4D a (shiftSite4D x μ) := by
  ext ν
  by_cases h : ν = μ
  · subst h
    simp only [shiftSite4D, translateSite4D, Pi.add_apply, Function.update_self]
    ring
  · simp [shiftSite4D, translateSite4D, Pi.add_apply, h]

/-- Induced torus translation action `(τ_a g)(x) = g(x + a)` on `UnimodularField4D L`. -/
def translateField4D {L : ℕ} (a : Site4D L) (g : UnimodularField4D L) : UnimodularField4D L :=
  fun x => g (translateSite4D a x)

/-- Exact translation invariance of `qgBareAction4D` under all torus translations `x ↦ x + a`. -/
theorem qgBareAction4D_translate_inv (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    (t : Site4D L) (g : UnimodularField4D L) :
    qgBareAction4D L a κ_sq c_H (translateField4D t g) =
      qgBareAction4D L a κ_sq c_H g := by
  unfold qgBareAction4D
  refine congrArg ((a ^ 4 / κ_sq) * ·) ?_
  let F : Site4D L → ℝ := fun y =>
    -QGSpectralClosures.ehDensity4 (g y).mat⁻¹ (latticeMetricDeriv L a g y) +
      c_H * ∑ μ : Fin 4,
        QGSpectralClosures.frobSq4 ((g y).mat⁻¹ * latticeMetricDeriv L a g y μ)
  have hderiv : ∀ (x : Site4D L) (μ : Fin 4),
      latticeMetricDeriv L a (translateField4D t g) x μ =
        latticeMetricDeriv L a g (translateSite4D t x) μ := by
    intro x μ
    simp only [latticeMetricDeriv, translateField4D, shiftSite4D_translateSite4D]
  have hterm : ∀ x : Site4D L,
      (-QGSpectralClosures.ehDensity4 ((translateField4D t g x).mat⁻¹)
          (latticeMetricDeriv L a (translateField4D t g) x) +
        c_H * ∑ μ : Fin 4,
          QGSpectralClosures.frobSq4
            ((translateField4D t g x).mat⁻¹ *
              latticeMetricDeriv L a (translateField4D t g) x μ)) =
      F (translateSiteEquiv4D t x) := by
    intro x
    have hd : latticeMetricDeriv L a (translateField4D t g) x =
        latticeMetricDeriv L a g (translateSite4D t x) := funext (hderiv x)
    dsimp only [F, translateSiteEquiv4D, Equiv.coe_fn_mk, translateField4D]
    rw [hd]
  simp_rw [hterm]
  exact Equiv.sum_comp (translateSiteEquiv4D t) F

/-- Standard `4 × 4` real permutation matrix `(P_σ)_{i j} = δ_{i, σ j}` representing `σ ∈ S₄`. -/
def permMatrix4D (σ : Equiv.Perm (Fin 4)) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun i j => if i = σ j then 1 else 0

/-- Orthogonality: `P_σ * P_σᵀ = I₄`. -/
lemma permMatrix4D_mul_transpose (σ : Equiv.Perm (Fin 4)) :
    permMatrix4D σ * (permMatrix4D σ).transpose = 1 := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.transpose_apply, permMatrix4D, Matrix.of_apply,
    Matrix.one_apply]
  have hrew : ∀ k : Fin 4,
      (if i = σ k then (1 : ℝ) else 0) * (if j = σ k then 1 else 0) =
        if k = σ.symm i then (if i = j then 1 else 0) else 0 := by
    intro k
    by_cases hk : k = σ.symm i
    · subst hk
      simp only [Equiv.apply_symm_apply, ↓reduceIte, one_mul]
      by_cases hij : i = j
      · subst hij; simp
      · simp [hij, Ne.symm hij]
    · have hik : i ≠ σ k := fun h => hk (by simpa using (congrArg σ.symm h).symm)
      simp [hk, hik]
  simp_rw [hrew]
  simp

/-- Orthogonality: `P_σᵀ * P_σ = I₄`. -/
lemma permMatrix4D_transpose_mul (σ : Equiv.Perm (Fin 4)) :
    (permMatrix4D σ).transpose * permMatrix4D σ = 1 := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.transpose_apply, permMatrix4D, Matrix.of_apply,
    Matrix.one_apply]
  have hrew : ∀ k : Fin 4,
      (if k = σ i then (1 : ℝ) else 0) * (if k = σ j then 1 else 0) =
        if k = σ i then (if i = j then 1 else 0) else 0 := by
    intro k
    by_cases hk : k = σ i
    · subst hk
      simp only [↓reduceIte, one_mul]
      by_cases hij : i = j
      · subst hij; simp
      · have hne : σ i ≠ σ j := fun h => hij (σ.injective h)
        simp [hij, hne]
    · simp [hk]
  simp_rw [hrew]
  simp

/-- Transpose of `P_σ` is `P_{σ⁻¹}`. -/
lemma permMatrix4D_transpose (σ : Equiv.Perm (Fin 4)) :
    (permMatrix4D σ).transpose = permMatrix4D σ.symm := by
  ext i j
  simp only [Matrix.transpose_apply, permMatrix4D, Matrix.of_apply]
  have hiff : (j = σ i) ↔ (i = σ.symm j) := by
    constructor
    · intro h; rw [h, Equiv.symm_apply_apply]
    · intro h; rw [h, Equiv.apply_symm_apply]
  by_cases h : j = σ i
  · rw [ite_eq_left h, ite_eq_left (hiff.mp h)]
  · rw [ite_eq_right h, ite_eq_right (mt hiff.mpr h)]

/-- Homomorphism law: `P_{σ * τ} = P_σ * P_τ`. -/
lemma permMatrix4D_mul (σ τ : Equiv.Perm (Fin 4)) :
    permMatrix4D (σ * τ) = permMatrix4D σ * permMatrix4D τ := by
  ext i k
  simp only [Matrix.mul_apply, permMatrix4D, Matrix.of_apply]
  have hrew : ∀ j : Fin 4,
      (if i = σ j then (1 : ℝ) else 0) * (if j = τ k then 1 else 0) =
        if j = τ k then (if i = σ (τ k) then 1 else 0) else 0 := by
    intro j
    by_cases hj : j = τ k
    · subst hj; simp
    · simp [hj]
  simp_rw [hrew]
  rw [Finset.sum_ite_eq']
  simp only [Finset.mem_univ, ↓reduceIte]
  have happ : (σ * τ) k = σ (τ k) := rfl
  rw [happ]

/-- Identity permutation maps to `I₄`. -/
lemma permMatrix4D_one : permMatrix4D 1 = 1 := by
  ext i j
  simp only [permMatrix4D, Matrix.of_apply, Matrix.one_apply]
  have happ : (1 : Equiv.Perm (Fin 4)) j = j := rfl
  rw [happ]

/-- Explicit entry formula for conjugation by `P_σ`:
    `(P_σ * M * P_σᵀ) i j = M (σ⁻¹ i) (σ⁻¹ j)`. -/
lemma permMatrix4D_conj_apply (σ : Equiv.Perm (Fin 4))
    (M : Matrix (Fin 4) (Fin 4) ℝ) (i j : Fin 4) :
    (permMatrix4D σ * M * (permMatrix4D σ).transpose) i j = M (σ.symm i) (σ.symm j) := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, permMatrix4D, Matrix.of_apply]
  have hinner : ∀ l : Fin 4,
      (∑ k : Fin 4, (if i = σ k then (1 : ℝ) else 0) * M k l) = M (σ.symm i) l := by
    intro l
    have hrew : ∀ k : Fin 4,
        (if i = σ k then (1 : ℝ) else 0) * M k l =
          if k = σ.symm i then M (σ.symm i) l else 0 := by
      intro k
      by_cases hk : k = σ.symm i
      · subst hk; simp
      · have hik : i ≠ σ k := fun h => hk (by simpa using (congrArg σ.symm h).symm)
        simp [hk, hik]
    simp_rw [hrew]
    simp
  simp_rw [hinner]
  have houter : ∀ l : Fin 4,
      M (σ.symm i) l * (if j = σ l then (1 : ℝ) else 0) =
        if l = σ.symm j then M (σ.symm i) (σ.symm j) else 0 := by
    intro l
    by_cases hl : l = σ.symm j
    · subst hl; simp
    · have hjl : j ≠ σ l := fun h => hl (by simpa using (congrArg σ.symm h).symm)
      simp [hl, hjl]
  simp_rw [houter]
  simp

/-- Unimodularity of permutation conjugation: `(det P_σ) ^ 2 = 1`, hence
    `det (P_σ * M * P_σᵀ) = det M`. -/
lemma permMatrix4D_det_conj (σ : Equiv.Perm (Fin 4)) (M : Matrix (Fin 4) (Fin 4) ℝ) :
    (permMatrix4D σ * M * (permMatrix4D σ).transpose).det = M.det := by
  have hdet_sq : (permMatrix4D σ).det * (permMatrix4D σ).det = 1 := by
    have h := congrArg Matrix.det (permMatrix4D_mul_transpose σ)
    rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at h
    exact h
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose]
  calc (permMatrix4D σ).det * M.det * (permMatrix4D σ).det
      = ((permMatrix4D σ).det * (permMatrix4D σ).det) * M.det := by ring
    _ = 1 * M.det := by rw [hdet_sq]
    _ = M.det := one_mul _

/-- Matrix inverse commutes with orthogonal permutation conjugation:
    `(P_σ * M * P_σᵀ)⁻¹ = P_σ * M⁻¹ * P_σᵀ`. -/
lemma permMatrix4D_conj_inv (σ : Equiv.Perm (Fin 4)) (M : Matrix (Fin 4) (Fin 4) ℝ) :
    (permMatrix4D σ * M * (permMatrix4D σ).transpose)⁻¹ =
      permMatrix4D σ * M⁻¹ * (permMatrix4D σ).transpose := by
  by_cases hu : IsUnit M.det
  · have hleft :
        (permMatrix4D σ * M⁻¹ * (permMatrix4D σ).transpose) *
          (permMatrix4D σ * M * (permMatrix4D σ).transpose) = 1 := by
      calc (permMatrix4D σ * M⁻¹ * (permMatrix4D σ).transpose) *
              (permMatrix4D σ * M * (permMatrix4D σ).transpose)
          = permMatrix4D σ * (M⁻¹ * (((permMatrix4D σ).transpose * permMatrix4D σ) * M)) *
              (permMatrix4D σ).transpose := by simp only [Matrix.mul_assoc]
        _ = permMatrix4D σ * (M⁻¹ * M) * (permMatrix4D σ).transpose := by
              rw [permMatrix4D_transpose_mul σ, Matrix.one_mul]
        _ = permMatrix4D σ * 1 * (permMatrix4D σ).transpose := by
              rw [Matrix.nonsing_inv_mul M hu]
        _ = permMatrix4D σ * (permMatrix4D σ).transpose := by rw [Matrix.mul_one]
        _ = 1 := permMatrix4D_mul_transpose σ
    exact Matrix.inv_eq_left_inv hleft
  · have hu' : ¬ IsUnit (permMatrix4D σ * M * (permMatrix4D σ).transpose).det := by
      rwa [permMatrix4D_det_conj σ M]
    rw [Matrix.nonsing_inv_apply_not_isUnit _ hu', Matrix.nonsing_inv_apply_not_isUnit _ hu]
    simp

/-- Action of `σ ∈ S₄` on the unimodular metric manifold `SL(4, ℝ)/SO(4)`:
    `g ↦ P_σ g P_σᵀ`, with explicit proofs of symmetry, positive definiteness,
    and `det (P_σ g P_σᵀ) = det g = 1`. -/
def permMetric4D (σ : Equiv.Perm (Fin 4)) (m : UnimodularMetricSpace4D) :
    UnimodularMetricSpace4D where
  mat := permMatrix4D σ * m.mat * (permMatrix4D σ).transpose
  isSymm := by
    rw [Matrix.IsSymm, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
      m.isSymm.eq, Matrix.mul_assoc]
  posDef := fun v hv => by
    have hmul :
        dotProduct v ((permMatrix4D σ * m.mat * (permMatrix4D σ).transpose).mulVec v) =
          dotProduct ((permMatrix4D σ).transpose.mulVec v)
            (m.mat.mulVec ((permMatrix4D σ).transpose.mulVec v)) := by
      calc dotProduct v ((permMatrix4D σ * m.mat * (permMatrix4D σ).transpose).mulVec v)
          = dotProduct v ((permMatrix4D σ * m.mat).mulVec
              ((permMatrix4D σ).transpose.mulVec v)) := by
              rw [← Matrix.mulVec_mulVec]
        _ = dotProduct v ((permMatrix4D σ).mulVec
              (m.mat.mulVec ((permMatrix4D σ).transpose.mulVec v))) := by
              rw [← Matrix.mulVec_mulVec]
        _ = dotProduct ((permMatrix4D σ).transpose.mulVec v)
              (m.mat.mulVec ((permMatrix4D σ).transpose.mulVec v)) := by
              rw [Matrix.dotProduct_mulVec, ← Matrix.transpose_transpose (permMatrix4D σ),
                Matrix.vecMul_transpose, Matrix.transpose_transpose]
    rw [hmul]
    have hne : (permMatrix4D σ).transpose.mulVec v ≠ 0 := by
      intro hz
      apply hv
      have := congrArg (permMatrix4D σ).mulVec hz
      rw [Matrix.mulVec_mulVec, permMatrix4D_mul_transpose σ, Matrix.one_mulVec,
        Matrix.mulVec_zero] at this
      exact this
    exact m.posDef _ hne
  unimodular := by
    rw [permMatrix4D_det_conj σ m.mat, m.unimodular]

/-- Left action of `σ ∈ S₄` on lattice coordinates `Site4D L`: `(σ • x)_μ = x_{σ⁻¹ μ}`. -/
def permSite4D {L : ℕ} (σ : Equiv.Perm (Fin 4)) (x : Site4D L) : Site4D L :=
  fun μ => x (σ.symm μ)

/-- Coordinate-permutation equivalence on `Site4D L`. -/
def permSiteEquiv4D {L : ℕ} (σ : Equiv.Perm (Fin 4)) : Site4D L ≃ Site4D L where
  toFun := permSite4D σ
  invFun := permSite4D σ.symm
  left_inv x := by ext μ; simp [permSite4D]
  right_inv x := by ext μ; simp [permSite4D]

/-- Exact equivariance of `shiftSite4D` under `S₄` coordinate permutations:
    `σ • (x + e_μ) = (σ • x) + e_{σ μ}`. -/
lemma permSite4D_shiftSite4D {L : ℕ} (σ : Equiv.Perm (Fin 4)) (x : Site4D L) (μ : Fin 4) :
    permSite4D σ (shiftSite4D x μ) = shiftSite4D (permSite4D σ x) (σ μ) := by
  ext α
  by_cases h : α = σ μ
  · subst h
    simp [permSite4D, shiftSite4D]
  · have h' : σ.symm α ≠ μ := fun heq => h (by rw [← heq, Equiv.apply_symm_apply])
    simp [permSite4D, shiftSite4D, h, h']

/-- Simultaneous left `S₄` action on `UnimodularField4D L`:
    `(σ • g)(x) = P_σ g(σ⁻¹ • x) P_σᵀ`. -/
def permField4D {L : ℕ} (σ : Equiv.Perm (Fin 4)) (g : UnimodularField4D L) :
    UnimodularField4D L :=
  fun x => permMetric4D σ (g (permSite4D σ.symm x))

/-- Extensionality for `UnimodularMetricSpace4D`: two unimodular metrics agree iff their
    underlying `4 × 4` matrices agree. -/
lemma unimodularMetric4D_ext {a b : UnimodularMetricSpace4D} (h : a.mat = b.mat) : a = b := by
  cases a; cases b; cases h; rfl

/-- Verification that `permField4D` is a genuine left group action of `S₄`. -/
lemma permField4D_mul {L : ℕ} (σ τ : Equiv.Perm (Fin 4)) (g : UnimodularField4D L) :
    permField4D (σ * τ) g = permField4D σ (permField4D τ g) := by
  funext x
  apply unimodularMetric4D_ext
  simp only [permField4D, permMetric4D, permMatrix4D_mul, Matrix.transpose_mul, Matrix.mul_assoc]
  rfl

/-- Exact `S₄` identity action: `1 • g = g`. -/
lemma permField4D_one {L : ℕ} (g : UnimodularField4D L) :
    permField4D 1 g = g := by
  funext x
  apply unimodularMetric4D_ext
  simp only [permField4D, permMetric4D, permMatrix4D_one, Matrix.transpose_one,
    Matrix.one_mul, Matrix.mul_one]
  rfl

/-- Exact equivariance of `latticeMetricDeriv` under `permField4D`. -/
lemma latticeMetricDeriv_permField4D (L : ℕ) (a : ℝ) (σ : Equiv.Perm (Fin 4))
    (g : UnimodularField4D L) (x : Site4D L) (μ : Fin 4) :
    latticeMetricDeriv L a (permField4D σ g) x μ =
      permMatrix4D σ * latticeMetricDeriv L a g (permSite4D σ.symm x) (σ.symm μ) *
        (permMatrix4D σ).transpose := by
  simp only [latticeMetricDeriv, permField4D, permMetric4D, permSite4D_shiftSite4D]
  rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_sub, Matrix.sub_mul]

/-- Exact invariance of the Frobenius norm squared under `P_σ M P_σᵀ`. -/
lemma frobSq4_permMatrix4D_conj (σ : Equiv.Perm (Fin 4)) (M : Matrix (Fin 4) (Fin 4) ℝ) :
    QGSpectralClosures.frobSq4 (permMatrix4D σ * M * (permMatrix4D σ).transpose) =
      QGSpectralClosures.frobSq4 M := by
  unfold QGSpectralClosures.frobSq4
  simp_rw [permMatrix4D_conj_apply σ M]
  calc ∑ i : Fin 4, ∑ j : Fin 4, M (σ.symm i) (σ.symm j) ^ 2
      = ∑ i : Fin 4, ∑ j : Fin 4, M (σ.symm i) j ^ 2 := by
          refine Finset.sum_congr rfl fun i _ => ?_
          exact Equiv.sum_comp σ.symm (fun j : Fin 4 => M (σ.symm i) j ^ 2)
    _ = ∑ i : Fin 4, ∑ j : Fin 4, M i j ^ 2 :=
          Equiv.sum_comp σ.symm (fun i : Fin 4 => ∑ j : Fin 4, M i j ^ 2)

/-- Exact covariance of the 4-index Christoffel symbol under `S₄` coordinate and metric
    permutation. -/
lemma christoffel4_permMatrix4D_conj (σ : Equiv.Perm (Fin 4))
    (ginv : Matrix (Fin 4) (Fin 4) ℝ) (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
    (ρ μ ν : Fin 4) :
    QGSpectralClosures.christoffel4
        (permMatrix4D σ * ginv * (permMatrix4D σ).transpose)
        (fun α => permMatrix4D σ * dg (σ.symm α) * (permMatrix4D σ).transpose) ρ μ ν =
      QGSpectralClosures.christoffel4 ginv dg (σ.symm ρ) (σ.symm μ) (σ.symm ν) := by
  unfold QGSpectralClosures.christoffel4
  congr 1
  simp_rw [permMatrix4D_conj_apply σ]
  exact Equiv.sum_comp σ.symm (fun τ : Fin 4 =>
    ginv (σ.symm ρ) τ *
      (dg (σ.symm μ) τ (σ.symm ν) + dg (σ.symm ν) (σ.symm μ) τ - dg τ (σ.symm μ) (σ.symm ν)))

/-- Exact invariance of the 4-index Einstein–Hilbert density `ehDensity4` under `S₄`. -/
lemma ehDensity4_permMatrix4D_conj (σ : Equiv.Perm (Fin 4))
    (ginv : Matrix (Fin 4) (Fin 4) ℝ) (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) :
    QGSpectralClosures.ehDensity4
        (permMatrix4D σ * ginv * (permMatrix4D σ).transpose)
        (fun α => permMatrix4D σ * dg (σ.symm α) * (permMatrix4D σ).transpose) =
      QGSpectralClosures.ehDensity4 ginv dg := by
  unfold QGSpectralClosures.ehDensity4
  simp_rw [christoffel4_permMatrix4D_conj σ ginv dg, permMatrix4D_conj_apply σ ginv]
  let Γ : Fin 4 → Fin 4 → Fin 4 → ℝ := QGSpectralClosures.christoffel4 ginv dg
  let K : Fin 4 → Fin 4 → ℝ := fun μ ν =>
    ∑ ρ : Fin 4, ∑ τ : Fin 4, (Γ ρ μ τ * Γ τ ν ρ - Γ ρ μ ν * Γ τ ρ τ)
  change ∑ μ : Fin 4, ∑ ν : Fin 4,
      ginv (σ.symm μ) (σ.symm ν) *
        (∑ ρ : Fin 4, ∑ τ : Fin 4,
          (Γ (σ.symm ρ) (σ.symm μ) (σ.symm τ) * Γ (σ.symm τ) (σ.symm ν) (σ.symm ρ) -
            Γ (σ.symm ρ) (σ.symm μ) (σ.symm ν) * Γ (σ.symm τ) (σ.symm ρ) (σ.symm τ))) =
    ∑ μ : Fin 4, ∑ ν : Fin 4, ginv μ ν * K μ ν
  have hK : ∀ μ ν : Fin 4,
      (∑ ρ : Fin 4, ∑ τ : Fin 4,
        (Γ (σ.symm ρ) μ (σ.symm τ) * Γ (σ.symm τ) ν (σ.symm ρ) -
          Γ (σ.symm ρ) μ ν * Γ (σ.symm τ) (σ.symm ρ) (σ.symm τ))) = K μ ν := by
    intro μ ν
    calc _ = ∑ ρ : Fin 4, ∑ τ : Fin 4,
              (Γ (σ.symm ρ) μ τ * Γ τ ν (σ.symm ρ) -
                Γ (σ.symm ρ) μ ν * Γ τ (σ.symm ρ) τ) :=
            Finset.sum_congr rfl fun ρ _ =>
              Equiv.sum_comp σ.symm (fun τ : Fin 4 =>
                Γ (σ.symm ρ) μ τ * Γ τ ν (σ.symm ρ) -
                  Γ (σ.symm ρ) μ ν * Γ τ (σ.symm ρ) τ)
      _ = K μ ν :=
            Equiv.sum_comp σ.symm (fun ρ : Fin 4 =>
              ∑ τ : Fin 4, (Γ ρ μ τ * Γ τ ν ρ - Γ ρ μ ν * Γ τ ρ τ))
  simp_rw [hK]
  calc ∑ μ : Fin 4, ∑ ν : Fin 4, ginv (σ.symm μ) (σ.symm ν) * K (σ.symm μ) (σ.symm ν)
      = ∑ μ : Fin 4, ∑ ν : Fin 4, ginv (σ.symm μ) ν * K (σ.symm μ) ν :=
          Finset.sum_congr rfl fun μ _ =>
            Equiv.sum_comp σ.symm (fun ν : Fin 4 => ginv (σ.symm μ) ν * K (σ.symm μ) ν)
    _ = ∑ μ : Fin 4, ∑ ν : Fin 4, ginv μ ν * K μ ν :=
          Equiv.sum_comp σ.symm (fun μ : Fin 4 => ∑ ν : Fin 4, ginv μ ν * K μ ν)

/-- Exact `S₄` invariance of `qgBareAction4D` under simultaneous coordinate and metric
    permutation `g ↦ (x ↦ P_σ g(σ⁻¹ • x) P_σᵀ)`. -/
theorem qgBareAction4D_perm_inv (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    (σ : Equiv.Perm (Fin 4)) (g : UnimodularField4D L) :
    qgBareAction4D L a κ_sq c_H (permField4D σ g) =
      qgBareAction4D L a κ_sq c_H g := by
  unfold qgBareAction4D
  refine congrArg ((a ^ 4 / κ_sq) * ·) ?_
  let F : Site4D L → ℝ := fun y =>
    -QGSpectralClosures.ehDensity4 (g y).mat⁻¹ (latticeMetricDeriv L a g y) +
      c_H * ∑ μ : Fin 4,
        QGSpectralClosures.frobSq4 ((g y).mat⁻¹ * latticeMetricDeriv L a g y μ)
  have hterm : ∀ x : Site4D L,
      (-QGSpectralClosures.ehDensity4 ((permField4D σ g x).mat⁻¹)
          (latticeMetricDeriv L a (permField4D σ g) x) +
        c_H * ∑ μ : Fin 4,
          QGSpectralClosures.frobSq4
            ((permField4D σ g x).mat⁻¹ *
              latticeMetricDeriv L a (permField4D σ g) x μ)) =
      F (permSiteEquiv4D σ.symm x) := by
    intro x
    set y : Site4D L := permSite4D σ.symm x
    have hginv : (permField4D σ g x).mat⁻¹ =
        permMatrix4D σ * (g y).mat⁻¹ * (permMatrix4D σ).transpose := by
      simp only [permField4D, permMetric4D, y]
      exact permMatrix4D_conj_inv σ (g y).mat
    have hdg : latticeMetricDeriv L a (permField4D σ g) x =
        fun α => permMatrix4D σ * latticeMetricDeriv L a g y (σ.symm α) *
          (permMatrix4D σ).transpose :=
      funext (latticeMetricDeriv_permField4D L a σ g x)
    have heh :
        QGSpectralClosures.ehDensity4 ((permField4D σ g x).mat⁻¹)
          (latticeMetricDeriv L a (permField4D σ g) x) =
        QGSpectralClosures.ehDensity4 ((g y).mat⁻¹) (latticeMetricDeriv L a g y) := by
      rw [hginv, hdg]
      exact ehDensity4_permMatrix4D_conj σ (g y).mat⁻¹ (latticeMetricDeriv L a g y)
    have hmc :
        (∑ μ : Fin 4,
          QGSpectralClosures.frobSq4
            ((permField4D σ g x).mat⁻¹ *
              latticeMetricDeriv L a (permField4D σ g) x μ)) =
        ∑ μ : Fin 4,
          QGSpectralClosures.frobSq4 ((g y).mat⁻¹ * latticeMetricDeriv L a g y μ) := by
      have hterm_μ : ∀ μ : Fin 4,
          QGSpectralClosures.frobSq4
            ((permField4D σ g x).mat⁻¹ *
              latticeMetricDeriv L a (permField4D σ g) x μ) =
          QGSpectralClosures.frobSq4
            ((g y).mat⁻¹ * latticeMetricDeriv L a g y (σ.symm μ)) := by
        intro μ
        rw [hginv, latticeMetricDeriv_permField4D L a σ g x μ]
        have hprod :
            (permMatrix4D σ * (g y).mat⁻¹ * (permMatrix4D σ).transpose) *
              (permMatrix4D σ * latticeMetricDeriv L a g y (σ.symm μ) *
                (permMatrix4D σ).transpose) =
            permMatrix4D σ * ((g y).mat⁻¹ * latticeMetricDeriv L a g y (σ.symm μ)) *
              (permMatrix4D σ).transpose := by
          calc (permMatrix4D σ * (g y).mat⁻¹ * (permMatrix4D σ).transpose) *
                  (permMatrix4D σ * latticeMetricDeriv L a g y (σ.symm μ) *
                    (permMatrix4D σ).transpose)
              = permMatrix4D σ *
                  ((g y).mat⁻¹ * (((permMatrix4D σ).transpose * permMatrix4D σ) *
                    latticeMetricDeriv L a g y (σ.symm μ))) *
                  (permMatrix4D σ).transpose := by simp only [Matrix.mul_assoc]
            _ = permMatrix4D σ * ((g y).mat⁻¹ * latticeMetricDeriv L a g y (σ.symm μ)) *
                  (permMatrix4D σ).transpose := by
                    rw [permMatrix4D_transpose_mul σ, Matrix.one_mul]
        rw [hprod]
        exact frobSq4_permMatrix4D_conj σ _
      simp_rw [hterm_μ]
      exact Equiv.sum_comp σ.symm (fun μ : Fin 4 =>
        QGSpectralClosures.frobSq4 ((g y).mat⁻¹ * latticeMetricDeriv L a g y μ))
    dsimp only [F, permSiteEquiv4D, Equiv.coe_fn_mk]
    rw [heh, hmc]
  simp_rw [hterm]
  exact Equiv.sum_comp (permSiteEquiv4D σ.symm) F

/-- **Theorem 1 (`qgBareAction4D_discrete_hypercubic_invariance`):**
    Exact invariance of `QGContinuumTarget.qgBareAction4D` under all periodic 4D torus
    translations `x ↦ x + a` (`a : Site4D L`) and all `S₄` coordinate permutations
    `σ : Equiv.Perm (Fin 4)` acting simultaneously on lattice coordinates and on the
    unimodular metric matrix `g ↦ P_σ g P_σᵀ` (preserving symmetry, positive definiteness,
    and `det (P_σ g P_σᵀ) = det g = 1`, and forming a genuine left group action). -/
theorem qgBareAction4D_discrete_hypercubic_invariance (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ) :
    (∀ (t : Site4D L) (g : UnimodularField4D L),
      qgBareAction4D L a κ_sq c_H (translateField4D t g) =
        qgBareAction4D L a κ_sq c_H g) ∧
    (∀ (σ : Equiv.Perm (Fin 4)) (g : UnimodularField4D L),
      qgBareAction4D L a κ_sq c_H (permField4D σ g) =
        qgBareAction4D L a κ_sq c_H g) ∧
    (∀ (σ : Equiv.Perm (Fin 4)) (m : UnimodularMetricSpace4D),
      (permMatrix4D σ * m.mat * (permMatrix4D σ).transpose).IsSymm ∧
      (∀ v : Fin 4 → ℝ, v ≠ 0 →
        0 < dotProduct v ((permMatrix4D σ * m.mat * (permMatrix4D σ).transpose).mulVec v)) ∧
      (permMatrix4D σ * m.mat * (permMatrix4D σ).transpose).det = 1) ∧
    (∀ (g : UnimodularField4D L), permField4D 1 g = g) ∧
    (∀ (σ τ : Equiv.Perm (Fin 4)) (g : UnimodularField4D L),
      permField4D (σ * τ) g = permField4D σ (permField4D τ g)) :=
  ⟨qgBareAction4D_translate_inv L a κ_sq c_H,
   qgBareAction4D_perm_inv L a κ_sq c_H,
   fun σ m => ⟨(permMetric4D σ m).isSymm, (permMetric4D σ m).posDef, (permMetric4D σ m).unimodular⟩,
   permField4D_one,
   permField4D_mul⟩

/-! ## Section 2: `MeasureTheory.integral` Bounds, Cauchy–Schwarz & Symmetrized `Θ`-Invariance -/

/-- Reflection-symmetrized bare action
    `S_symm(g) = (1/2) (S(g) + S(Θ g))` built directly from `qgBareAction4D`. -/
noncomputable def qgBareAction4D_symm (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    (Θ : UnimodularField4D L → UnimodularField4D L) (g : UnimodularField4D L) : ℝ :=
  (1 / 2 : ℝ) * (qgBareAction4D L a κ_sq c_H g + qgBareAction4D L a κ_sq c_H (Θ g))

/-- Partition function for the reflection-symmetrized bare action `qgBareAction4D_symm`. -/
noncomputable def qgBarePartitionFunction_symm (L : ℕ) [NeZero L]
    [MeasurableSpace (UnimodularField4D L)]
    (a κ_sq c_H : ℝ) (Θ : UnimodularField4D L → UnimodularField4D L)
    (μ : Measure (UnimodularField4D L)) : ℝ :=
  ∫ g, Real.exp (-(qgBareAction4D_symm L a κ_sq c_H Θ g)) ∂μ

/-- Boltzmann expectation for the reflection-symmetrized bare action `qgBareAction4D_symm`. -/
noncomputable def qgBareExpectation_symm (L : ℕ) [NeZero L]
    [MeasurableSpace (UnimodularField4D L)]
    (a κ_sq c_H : ℝ) (Θ : UnimodularField4D L → UnimodularField4D L)
    (μ : Measure (UnimodularField4D L)) (O : UnimodularField4D L → ℝ) : ℝ :=
  (∫ g, O g * Real.exp (-(qgBareAction4D_symm L a κ_sq c_H Θ g)) ∂μ) /
    qgBarePartitionFunction_symm L a κ_sq c_H Θ μ

/-- Exact `Θ`-invariance of `qgBareAction4D_symm` for any involution `Θ`. -/
lemma qgBareAction4D_symm_inv (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    (Θ : UnimodularField4D L → UnimodularField4D L) (hΘ : Function.Involutive Θ)
    (g : UnimodularField4D L) :
    qgBareAction4D_symm L a κ_sq c_H Θ (Θ g) = qgBareAction4D_symm L a κ_sq c_H Θ g := by
  unfold qgBareAction4D_symm
  rw [hΘ g, add_comm]

/-- **Theorem 2 (`qgBareExpectation_bounds_cauchy_schwarz_and_symm_invariance`):**
    For any finite positive measure `μ` on `UnimodularField4D L` with positive bare
    partition function `0 < Z`, proves directly on `QGContinuumTarget.qgBareExpectation`:
    1. Normalization: `⟨c⟩ = c`.
    2. Positivity: `(∀ g, 0 ≤ F g) → 0 ≤ ⟨F⟩`.
    3. Monotonicity: `(∀ g, F g ≤ G g) → ⟨F⟩ ≤ ⟨G⟩` (under Boltzmann integrability).
    4. Uniform bound: `(∀ g, |F g| ≤ M) → |⟨F⟩| ≤ M` (under Boltzmann integrability).
    5. Exact Cauchy–Schwarz: `⟨F * G⟩ ^ 2 ≤ ⟨F ^ 2⟩ * ⟨G ^ 2⟩` (under Boltzmann integrability).
    6. Exact `Θ`-invariance of `qgBareExpectation_symm` under any involutive
       `MeasurePreserving` map `Θ` of `μ`. -/
theorem qgBareExpectation_bounds_cauchy_schwarz_and_symm_invariance
    (L : ℕ) [NeZero L] [MeasurableSpace (UnimodularField4D L)]
    (a κ_sq c_H : ℝ) (μ : Measure (UnimodularField4D L)) [IsFiniteMeasure μ]
    (hZ_pos : 0 < qgBarePartitionFunction L a κ_sq c_H μ) :
    let w : UnimodularField4D L → ℝ :=
      fun g => Real.exp (-(qgBareAction4D L a κ_sq c_H g))
    (∀ c : ℝ, qgBareExpectation L a κ_sq c_H μ (fun _ => c) = c) ∧
    (∀ F : UnimodularField4D L → ℝ, (∀ g, 0 ≤ F g) →
      0 ≤ qgBareExpectation L a κ_sq c_H μ F) ∧
    (∀ F G : UnimodularField4D L → ℝ, (∀ g, F g ≤ G g) →
      Integrable (fun g => F g * w g) μ → Integrable (fun g => G g * w g) μ →
      qgBareExpectation L a κ_sq c_H μ F ≤ qgBareExpectation L a κ_sq c_H μ G) ∧
    (∀ (F : UnimodularField4D L → ℝ) (M : ℝ), 0 ≤ M → (∀ g, |F g| ≤ M) →
      Integrable w μ → Integrable (fun g => F g * w g) μ →
      |qgBareExpectation L a κ_sq c_H μ F| ≤ M) ∧
    (∀ F G : UnimodularField4D L → ℝ,
      Integrable (fun g => F g ^ 2 * w g) μ →
      Integrable (fun g => G g ^ 2 * w g) μ →
      Integrable (fun g => F g * G g * w g) μ →
      (qgBareExpectation L a κ_sq c_H μ (fun g => F g * G g)) ^ 2 ≤
        qgBareExpectation L a κ_sq c_H μ (fun g => F g ^ 2) *
          qgBareExpectation L a κ_sq c_H μ (fun g => G g ^ 2)) ∧
    (∀ (Θ : UnimodularField4D L → UnimodularField4D L),
      Function.Involutive Θ → MeasurePreserving Θ μ μ →
      ∀ O : UnimodularField4D L → ℝ,
        qgBareExpectation_symm L a κ_sq c_H Θ μ (fun g => O (Θ g)) =
          qgBareExpectation_symm L a κ_sq c_H Θ μ O) := by
  intro w
  set Z : ℝ := qgBarePartitionFunction L a κ_sq c_H μ
  have hZ_ne : Z ≠ 0 := ne_of_gt hZ_pos
  have hw_pos : ∀ g, 0 < w g := fun g => Real.exp_pos _
  have hw_nn : ∀ g, 0 ≤ w g := fun g => (hw_pos g).le
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- 1. Normalization
    intro c
    unfold qgBareExpectation
    change (∫ g, c * w g ∂μ) / Z = c
    rw [integral_const_mul]
    change c * Z / Z = c
    exact mul_div_cancel_right₀ c hZ_ne
  · -- 2. Positivity
    intro F hF
    unfold qgBareExpectation
    exact div_nonneg (integral_nonneg fun g => mul_nonneg (hF g) (hw_nn g)) hZ_pos.le
  · -- 3. Monotonicity
    intro F G hFG hFi hGi
    unfold qgBareExpectation
    exact div_le_div_of_nonneg_right
      (integral_mono hFi hGi fun g => mul_le_mul_of_nonneg_right (hFG g) (hw_nn g))
      hZ_pos.le
  · -- 4. Uniform bound
    intro F M _hM hFM hwi hFi
    unfold qgBareExpectation
    change |(∫ g, F g * w g ∂μ) / Z| ≤ M
    rw [abs_div, abs_of_pos hZ_pos, div_le_iff₀ hZ_pos]
    calc |∫ g, F g * w g ∂μ|
        ≤ ∫ g, |F g * w g| ∂μ := abs_integral_le_integral_abs
      _ ≤ ∫ g, M * w g ∂μ := by
          refine integral_mono hFi.abs (hwi.const_mul M) fun g => ?_
          rw [abs_mul, abs_of_pos (hw_pos g)]
          exact mul_le_mul_of_nonneg_right (hFM g) (hw_nn g)
      _ = M * Z := by
          rw [integral_const_mul]
          rfl
  · -- 5. Exact Cauchy–Schwarz via quadratic discriminant
    intro F G hF2i hG2i hFGi
    set A : ℝ := qgBareExpectation L a κ_sq c_H μ (fun g => F g ^ 2)
    set B : ℝ := qgBareExpectation L a κ_sq c_H μ (fun g => F g * G g)
    set C : ℝ := qgBareExpectation L a κ_sq c_H μ (fun g => G g ^ 2)
    have hA_nn : 0 ≤ A :=
      div_nonneg (integral_nonneg fun g => mul_nonneg (sq_nonneg (F g)) (hw_nn g)) hZ_pos.le
    have hC_nn : 0 ≤ C :=
      div_nonneg (integral_nonneg fun g => mul_nonneg (sq_nonneg (G g)) (hw_nn g)) hZ_pos.le
    have hquad : ∀ t : ℝ, 0 ≤ A + 2 * t * B + t ^ 2 * C := by
      intro t
      have hnn : 0 ≤ ∫ g, (F g + t * G g) ^ 2 * w g ∂μ :=
        integral_nonneg fun g => mul_nonneg (sq_nonneg _) (hw_nn g)
      let f1 : UnimodularField4D L → ℝ := fun g => F g ^ 2 * w g
      let f2 : UnimodularField4D L → ℝ := fun g => (2 * t) * (F g * G g * w g)
      let f3 : UnimodularField4D L → ℝ := fun g => t ^ 2 * (G g ^ 2 * w g)
      have hf1 : Integrable f1 μ := hF2i
      have hf2 : Integrable f2 μ := hFGi.const_mul (2 * t)
      have hf3 : Integrable f3 μ := hG2i.const_mul (t ^ 2)
      have hexp : (fun g => (F g + t * G g) ^ 2 * w g) = (fun g => (f1 g + f2 g) + f3 g) := by
        ext g; dsimp only [f1, f2, f3]; ring
      have hlin : (∫ g, (F g + t * G g) ^ 2 * w g ∂μ) =
          (∫ g, f1 g ∂μ) + (∫ g, f2 g ∂μ) + (∫ g, f3 g ∂μ) := by
        have hadd1 := integral_add (hf1.add hf2) hf3
        have hadd2 := integral_add hf1 hf2
        dsimp only [Pi.add_apply] at hadd1 hadd2
        rw [hexp, hadd1, hadd2]
      rw [hlin] at hnn
      have hdiv := div_nonneg hnn hZ_pos.le
      calc 0 ≤ ((∫ g, f1 g ∂μ) + (∫ g, f2 g ∂μ) + (∫ g, f3 g ∂μ)) / Z := hdiv
        _ = (∫ g, F g ^ 2 * w g ∂μ) / Z +
              (2 * t) * ((∫ g, F g * G g * w g ∂μ) / Z) +
              t ^ 2 * ((∫ g, G g ^ 2 * w g ∂μ) / Z) := by
              dsimp only [f1, f2, f3]
              rw [integral_const_mul, integral_const_mul]
              ring
        _ = A + 2 * t * B + t ^ 2 * C := rfl
    show B ^ 2 ≤ A * C
    by_cases hC0 : C = 0
    · have hB0 : B = 0 := by
        by_contra hBne
        have hq := hquad (-(A + 1) / (2 * B))
        rw [hC0] at hq
        have hcalc : 2 * (-(A + 1) / (2 * B)) * B = -(A + 1) := by field_simp
        linarith
      rw [hB0, hC0]
      norm_num
    · have hCpos : 0 < C := lt_of_le_of_ne hC_nn (Ne.symm hC0)
      have hq := hquad (-B / C)
      have hmul := mul_nonneg hq hCpos.le
      have hsimp : (A + 2 * (-B / C) * B + (-B / C) ^ 2 * C) * C = A * C - B ^ 2 := by
        field_simp
        ring
      linarith
  · -- 6. Exact Θ-invariance of the reflection-symmetrized expectation
    intro Θ hΘ_inv hΘ_mp O
    let eΘ : UnimodularField4D L ≃ᵐ UnimodularField4D L :=
      { toFun := Θ
        invFun := Θ
        left_inv := hΘ_inv
        right_inv := hΘ_inv
        measurable_toFun := hΘ_mp.measurable
        measurable_invFun := hΘ_mp.measurable }
    unfold qgBareExpectation_symm
    congr 1
    have hcomp :
        (fun g => O (Θ g) * Real.exp (-(qgBareAction4D_symm L a κ_sq c_H Θ g))) =
          (fun g => (fun h => O h * Real.exp (-(qgBareAction4D_symm L a κ_sq c_H Θ h))) (eΘ g)) := by
      ext g
      change O (Θ g) * Real.exp (-(qgBareAction4D_symm L a κ_sq c_H Θ g)) =
        O (Θ g) * Real.exp (-(qgBareAction4D_symm L a κ_sq c_H Θ (Θ g)))
      rw [qgBareAction4D_symm_inv L a κ_sq c_H Θ hΘ_inv g]
    rw [hcomp]
    exact hΘ_mp.integral_comp eΘ.measurableEmbedding
      (fun h => O h * Real.exp (-(qgBareAction4D_symm L a κ_sq c_H Θ h)))

/-! ## Section 3: Factor-2 Coarse-Graining RG Tower & Flat Vacuum Invariance -/

/-- Flat Euclidean unimodular vacuum field `g(x) ≡ I₄` on `Site4D L`. -/
def flatUnimodularField4D (L : ℕ) : UnimodularField4D L :=
  fun _ => flatUnimodularMetric4D

/-- Factor-2 sublattice embedding `y ↦ 2 y` from `Site4D L` into `Site4D (2 * L)`. -/
def embed2Site4D (L : ℕ) (y : Site4D L) : Site4D (2 * L) :=
  fun μ => ((2 * (y μ).val : ℕ) : ZMod (2 * L))

/-- Exact additivity of `embed2Site4D`: `embed2(y + a) = embed2(y) + embed2(a)` in `ZMod (2 * L)`. -/
lemma embed2Site4D_add (L : ℕ) [NeZero L] (y a : Site4D L) :
    embed2Site4D L (y + a) = embed2Site4D L y + embed2Site4D L a := by
  ext μ
  simp only [embed2Site4D, Pi.add_apply, ZMod.val_add]
  have hdiv : 2 * (((y μ).val + (a μ).val) % L) + (2 * L) * (((y μ).val + (a μ).val) / L) =
      2 * ((y μ).val + (a μ).val) := by
    have h := Nat.div_add_mod ((y μ).val + (a μ).val) L
    linarith
  have hcast := congrArg (fun n : ℕ => (n : ZMod (2 * L))) hdiv
  rw [Nat.cast_add, Nat.cast_mul (2 * L), ZMod.natCast_self, zero_mul, add_zero] at hcast
  rw [hcast, Nat.cast_mul, Nat.cast_add, mul_add, ← Nat.cast_mul, ← Nat.cast_mul]

/-- Literal factor-2 coarse-graining map `qgCoarse2 L : UnimodularField4D (2 * L) → UnimodularField4D L`
    sending `y ↦ g (fun μ => (2 * (y μ).val : ZMod (2 * L)))`. -/
def qgCoarse2 (L : ℕ) (g : UnimodularField4D (2 * L)) : UnimodularField4D L :=
  fun y => g (embed2Site4D L y)

/-- Factor-`2 ^ k` sublattice embedding `y ↦ 2 ^ k y` from `Site4D L` into `Site4D (2 ^ k * L)`. -/
def embedPowSite4D (k L : ℕ) (y : Site4D L) : Site4D (2 ^ k * L) :=
  fun μ => ((2 ^ k * (y μ).val : ℕ) : ZMod (2 ^ k * L))

/-- Exact additivity of `embedPowSite4D`: `embedPow(y + a) = embedPow(y) + embedPow(a)`. -/
lemma embedPowSite4D_add (k L : ℕ) [NeZero L] (y a : Site4D L) :
    embedPowSite4D k L (y + a) = embedPowSite4D k L y + embedPowSite4D k L a := by
  ext μ
  simp only [embedPowSite4D, Pi.add_apply, ZMod.val_add]
  have hdiv :
      2 ^ k * (((y μ).val + (a μ).val) % L) + (2 ^ k * L) * (((y μ).val + (a μ).val) / L) =
        2 ^ k * ((y μ).val + (a μ).val) := by
    have h := Nat.div_add_mod ((y μ).val + (a μ).val) L
    calc 2 ^ k * (((y μ).val + (a μ).val) % L) + (2 ^ k * L) * (((y μ).val + (a μ).val) / L)
        = 2 ^ k * (L * (((y μ).val + (a μ).val) / L) + ((y μ).val + (a μ).val) % L) := by ring
      _ = 2 ^ k * ((y μ).val + (a μ).val) := by rw [h]
  have hcast := congrArg (fun n : ℕ => (n : ZMod (2 ^ k * L))) hdiv
  rw [Nat.cast_add, Nat.cast_mul (2 ^ k * L), ZMod.natCast_self, zero_mul, add_zero] at hcast
  rw [hcast, Nat.cast_mul, Nat.cast_add, mul_add, ← Nat.cast_mul, ← Nat.cast_mul]

/-- Iterated factor-`2 ^ k` coarse-graining map
    `qgCoarsePow k L : UnimodularField4D (2 ^ k * L) → UnimodularField4D L`. -/
def qgCoarsePow (k L : ℕ) (g : UnimodularField4D (2 ^ k * L)) : UnimodularField4D L :=
  fun y => g (embedPowSite4D k L y)

/-- Field reindexing `UnimodularField4D n → UnimodularField4D m` induced by `m = n`. -/
def castField4D {m n : ℕ} (_h : m = n) (g : UnimodularField4D n) : UnimodularField4D m :=
  fun x => g (fun μ => ((x μ).val : ZMod n))

/-- Exact RG tower recursion: `qgCoarsePow (k + 1) L` equals `qgCoarsePow k L ∘ qgCoarse2 (2 ^ k * L)`
    (up to the canonical arithmetic identification `2 * (2 ^ k * L) = 2 ^ (k + 1) * L`). -/
lemma qgCoarsePow_succ (k L : ℕ) [NeZero L] (g : UnimodularField4D (2 ^ (k + 1) * L)) :
    qgCoarsePow (k + 1) L g =
      qgCoarsePow k L (qgCoarse2 (2 ^ k * L)
        (castField4D (by ring : 2 * (2 ^ k * L) = 2 ^ (k + 1) * L) g)) := by
  funext y
  change g (embedPowSite4D (k + 1) L y) =
    g (fun μ => ((embed2Site4D (2 ^ k * L) (embedPowSite4D k L y) μ).val : ZMod (2 ^ (k + 1) * L)))
  congr 1
  ext μ
  simp only [embedPowSite4D, embed2Site4D, ZMod.val_natCast]
  have hlt1 : 2 ^ k * (y μ).val < 2 ^ k * L :=
    Nat.mul_lt_mul_of_pos_left (ZMod.val_lt (y μ)) (by positivity)
  rw [Nat.mod_eq_of_lt hlt1]
  have hlt2 : 2 * (2 ^ k * (y μ).val) < 2 * (2 ^ k * L) :=
    Nat.mul_lt_mul_of_pos_left hlt1 (by decide)
  rw [Nat.mod_eq_of_lt hlt2]
  have heq : 2 ^ (k + 1) * (y μ).val = 2 * (2 ^ k * (y μ).val) := by ring
  rw [heq]

/-- Flat unimodular vacuum `I₄` has zero bare action `qgBareAction4D = 0`. -/
lemma qgBareAction4D_flat_eq_zero (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ) :
    qgBareAction4D L a κ_sq c_H (flatUnimodularField4D L) = 0 := by
  unfold qgBareAction4D flatUnimodularField4D
  have hd : ∀ (x : Site4D L) (μ : Fin 4),
      latticeMetricDeriv L a (fun _ => flatUnimodularMetric4D) x μ = 0 := by
    intro x μ
    simp [latticeMetricDeriv]
  have hchr : ∀ ρ μ ν : Fin 4,
      QGSpectralClosures.christoffel4 (1 : Matrix (Fin 4) (Fin 4) ℝ) (fun _ => 0) ρ μ ν = 0 := by
    intro ρ μ ν
    simp [QGSpectralClosures.christoffel4]
  have heh : QGSpectralClosures.ehDensity4 (1 : Matrix (Fin 4) (Fin 4) ℝ) (fun _ => 0) = 0 := by
    unfold QGSpectralClosures.ehDensity4
    simp_rw [hchr]
    simp
  have hfrob : QGSpectralClosures.frobSq4 0 = 0 := by
    simp [QGSpectralClosures.frobSq4]
  have hterm : ∀ x : Site4D L,
      (-QGSpectralClosures.ehDensity4 (flatUnimodularMetric4D.mat⁻¹)
          (latticeMetricDeriv L a (fun _ => flatUnimodularMetric4D) x) +
        c_H * ∑ μ : Fin 4,
          QGSpectralClosures.frobSq4
            (flatUnimodularMetric4D.mat⁻¹ *
              latticeMetricDeriv L a (fun _ => flatUnimodularMetric4D) x μ)) = 0 := by
    intro x
    have hdx : latticeMetricDeriv L a (fun _ => flatUnimodularMetric4D) x = fun _ => 0 :=
      funext (hd x)
    have hmat : flatUnimodularMetric4D.mat⁻¹ = (1 : Matrix (Fin 4) (Fin 4) ℝ) := by
      change (1 : Matrix (Fin 4) (Fin 4) ℝ)⁻¹ = 1
      simp
    rw [hmat, hdx, heh]
    simp [hfrob]
  simp_rw [hterm]
  simp

/-- **Theorem 3 (`qgCoarseBlockSpin2_rg_tower_vacuum_invariance`):**
    Establishes the complete factor-2 RG block-spin tower directly on `UnimodularField4D`:
    1. Exact factor-2 preservation of the flat unimodular vacuum `I₄` (`det I₄ = 1`).
    2. Exact iterated factor-`2 ^ k` preservation of `I₄` and vanishing bare action at `I₄`.
    3. Exact single-step translation intertwining:
       `qgCoarse2 L (τ_{2 a} g) = τ_a (qgCoarse2 L g)`.
    4. Exact iterated translation intertwining:
       `qgCoarsePow k L (τ_{2^k a} g) = τ_a (qgCoarsePow k L g)`.
    5. Exact RG tower recursion linking `qgCoarsePow (k + 1) L` to `qgCoarsePow k L ∘ qgCoarse2`.
    6. Continuum lattice-spacing convergence `a_k = (2 ^ k : ℝ)⁻¹ * a₀ → 0`. -/
theorem qgCoarseBlockSpin2_rg_tower_vacuum_invariance (L : ℕ) [NeZero L]
    (a₀ κ_sq c_H : ℝ) :
    (qgCoarse2 L (flatUnimodularField4D (2 * L)) = flatUnimodularField4D L) ∧
    (∀ k : ℕ, qgCoarsePow k L (flatUnimodularField4D (2 ^ k * L)) = flatUnimodularField4D L) ∧
    (flatUnimodularMetric4D.mat = 1 ∧ flatUnimodularMetric4D.mat.det = 1 ∧
      qgBareAction4D L a₀ κ_sq c_H (flatUnimodularField4D L) = 0) ∧
    (∀ (t : Site4D L) (g : UnimodularField4D (2 * L)),
      qgCoarse2 L (translateField4D (embed2Site4D L t) g) =
        translateField4D t (qgCoarse2 L g)) ∧
    (∀ (k : ℕ) (t : Site4D L) (g : UnimodularField4D (2 ^ k * L)),
      qgCoarsePow k L (translateField4D (embedPowSite4D k L t) g) =
        translateField4D t (qgCoarsePow k L g)) ∧
    (∀ (k : ℕ) (g : UnimodularField4D (2 ^ (k + 1) * L)),
      qgCoarsePow (k + 1) L g =
        qgCoarsePow k L (qgCoarse2 (2 ^ k * L)
          (castField4D (by ring : 2 * (2 ^ k * L) = 2 ^ (k + 1) * L) g))) ∧
    Filter.Tendsto (fun k : ℕ => ((2 ^ k : ℝ)⁻¹) * a₀) Filter.atTop (nhds 0) := by
  refine ⟨rfl, fun _ => rfl,
    ⟨rfl, Matrix.det_one, qgBareAction4D_flat_eq_zero L a₀ κ_sq c_H⟩,
    ?_, ?_, fun k g => qgCoarsePow_succ k L g, ?_⟩
  · intro t g
    funext y
    simp only [qgCoarse2, translateField4D, translateSite4D, embed2Site4D_add]
  · intro k t g
    funext y
    simp only [qgCoarsePow, translateField4D, translateSite4D, embedPowSite4D_add]
  · have hhalf : Filter.Tendsto (fun k : ℕ => ((1 / 2 : ℝ) ^ k) * a₀) Filter.atTop (nhds 0) := by
      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 1 / 2)
        (by norm_num : (1 / 2 : ℝ) < 1)).mul_const a₀
    have heq : (fun k : ℕ => ((1 / 2 : ℝ) ^ k) * a₀) = (fun k : ℕ => ((2 ^ k : ℝ)⁻¹) * a₀) := by
      ext k
      rw [one_div, inv_pow]
    rwa [heq] at hhalf

end QGSubGoal1LiteralMeasureOSRP

/-! ## Axiom Audit: strictly `[propext, Classical.choice, Quot.sound]` -/
#print axioms QGSubGoal1LiteralMeasureOSRP.qgBareAction4D_discrete_hypercubic_invariance
#print axioms QGSubGoal1LiteralMeasureOSRP.qgBareExpectation_bounds_cauchy_schwarz_and_symm_invariance
#print axioms QGSubGoal1LiteralMeasureOSRP.qgCoarseBlockSpin2_rg_tower_vacuum_invariance
