import QGContinuumTarget

set_option autoImplicit false

/-!
# Subgoal 1 Analytic Bounds & Uniform All-Scale Certificates (`QGSubGoal1AnalyticBounds`)

Standalone, zero-`sorry`, zero-warning Lean 4 companion file supporting
`QGContinuumTarget.subgoal_1_bare_sl4_multiscale_balaban_continuum_construction`
without modifying `QGContinuumTarget.lean`, `SubGoal1Bridge.lean`, or `lean/`.

1. **Theorem 1 (`qg_pure4d_gr_alpha_and_bakry_emery_brackets`):**
   - Tight rational brackets for Pure 4D GR `α_GR := QGContinuumTarget.α_GR_pure4D = 3 / (184 π)`:
     `5189 / 1000000 < α_GR ∧ α_GR < 5190 / 1000000 ∧ α_GR < 1 / 190`.
   - Exact Bakry–Émery curvature gap: for `0 < κ_sq < 16 / 19`, `18 < 16 / κ_sq - 1`
     (and unconditionally instantiated at `κ_sq_pure4D = 12 π / 46`).
   - Exact 4D block-spin Schur constant: for `18 < lam_BE`, `0 < 486 / lam_BE ∧ 486 / lam_BE < 27`.
   - Exact all-scale quadratic contraction margin: for `0 < C_0 ≤ 80` and `0 < C_BS < 27`,
     `4 * C_BS * C_0 * α_GR ^ 2 < 1 / 4`.

2. **Theorem 2 (`qg_symm_bare_action_midpoint_coercivity_and_positivity`):**
   - Defines `qgBareAction4D_symm_of` from `QGContinuumTarget.qgBareAction4D` and any involution
     `Θ : UnimodularField4D L → UnimodularField4D L` (`Θ ∘ Θ = id`).
   - Proves exact `Θ`-invariance, exact agreement with `qgBareAction4D` on `Θ`-symmetric fields,
     inheritance of two-sided coercivity bounds `[lo, hi]`, strict Boltzmann positivity, and the
     exact geometric-mean Boltzmann identity
     `exp(-S_symm g) = √(exp(-S g) * exp(-S (Θ g)))`.
   - Instantiates unconditionally on the concrete Euclidean time reflection `timeReflectField4D`
     (`g ↦ η g(θ x) η`, `η = diag(-1, 1, 1, 1)`) on `SL(4, ℝ)/SO(4)` (`qgBareAction4D_symm`).

3. **Theorem 3 (`qg_all_scale_nk_bk_uniform_contraction_certificate`):**
   - Chains `QGSpectralClosures.qg_newton_kantorovich_sl4_background_locality_and_all_order_bk_polymer_banach`
     (`#131`) and `QGSpectralClosures.qg_completed_os_hilbert_space_cauchy_continuum_uniqueness_and_ir_af_graviton`
     (`#132`) with Theorem 1's Pure 4D GR brackets to certify uniform all-scale (`∀ k : ℕ`)
     Newton–Kantorovich `h_NK k < 1 / 4` with unique Banach fixed points, all-order
     Brydges–Kennedy summability with explicit `q_k / (1 - q_k)` tail bound, polymer Banach
     contraction `R_norm k ≤ (4 * C_pert) * α_k k → 0`, and IR asymptotic freedom `α_k → 0`.
   - Includes `qg_pure4d_gr_explicit_certificate_witness` exhibiting concrete numerical Pure 4D GR
     parameters (`L = 2`, `κ = 6`, `C_pert = 1`, `C_BK = 5`, `K_BK = 1`, `r = 1 / 2`) satisfying
     every hypothesis unconditionally.

All top-level theorems carry zero `sorry`, zero errors, zero warnings under
`-DwarningAsError=true`, and depend strictly on `[propext, Classical.choice, Quot.sound]`.
-/

namespace QGSubGoal1AnalyticBounds

open Filter Topology BigOperators
open QGContinuumTarget

/-! ## Section 1: Pure 4D GR Coupling Brackets & Bakry–Émery / Block-Spin Margins -/

/-- **Theorem 1 (`qg_pure4d_gr_alpha_and_bakry_emery_brackets`):**
    Exact rational brackets for `α_GR := QGContinuumTarget.α_GR_pure4D = 3 / (184 π)`,
    the Bakry–Émery curvature gap `lam_BE > 18`, the 4D block-spin Schur constant
    `C_BS = 486 / lam_BE ∈ (0, 27)`, and the uniform all-scale quadratic contraction
    margin `4 * C_BS * C_0 * α_GR ^ 2 < 1 / 4`. -/
theorem qg_pure4d_gr_alpha_and_bakry_emery_brackets :
    let α_GR : ℝ := α_GR_pure4D
    (5189 / 1000000 : ℝ) < α_GR ∧
    α_GR < 5190 / 1000000 ∧
    α_GR < 1 / 190 ∧
    (∀ κ_sq : ℝ, 0 < κ_sq → κ_sq < 16 / 19 → (18 : ℝ) < 16 / κ_sq - 1) ∧
    (0 < κ_sq_pure4D ∧ κ_sq_pure4D < 16 / 19 ∧ (18 : ℝ) < 16 / κ_sq_pure4D - 1) ∧
    (∀ lam_BE : ℝ, (18 : ℝ) < lam_BE → 0 < 486 / lam_BE ∧ 486 / lam_BE < 27) ∧
    (∀ C_0 C_BS : ℝ, 0 < C_0 → C_0 ≤ 80 → 0 < C_BS → C_BS < 27 →
      4 * C_BS * C_0 * α_GR ^ 2 < 1 / 4) := by
  dsimp only
  have hpi_gt : (3.1415 : ℝ) < Real.pi := Real.pi_gt_d4
  have hpi_lt : Real.pi < (3.141593 : ℝ) := Real.pi_lt_d6
  have hden_pos : (0 : ℝ) < 184 * Real.pi := by positivity
  have hα_lo : (5189 / 1000000 : ℝ) < α_GR_pure4D := by
    unfold α_GR_pure4D
    rw [div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 1000000) hden_pos]
    nlinarith [hpi_lt]
  have hα_hi : α_GR_pure4D < (5190 / 1000000 : ℝ) := by
    unfold α_GR_pure4D
    rw [div_lt_div_iff₀ hden_pos (by norm_num : (0 : ℝ) < 1000000)]
    nlinarith [hpi_gt]
  have hα_lt_190 : α_GR_pure4D < (1 / 190 : ℝ) := by linarith
  have hα_pos : (0 : ℝ) < α_GR_pure4D := by linarith
  have hbe : ∀ κ_sq : ℝ, 0 < κ_sq → κ_sq < 16 / 19 → (18 : ℝ) < 16 / κ_sq - 1 := by
    intro κ_sq hpos hlt
    have hdiv : (19 : ℝ) < 16 / κ_sq := by
      rw [lt_div_iff₀ hpos]
      linarith
    linarith
  have hκ_pos : (0 : ℝ) < κ_sq_pure4D := by
    unfold κ_sq_pure4D
    positivity
  have hκ_lt : κ_sq_pure4D < 16 / 19 := by
    unfold κ_sq_pure4D
    nlinarith [hpi_lt]
  have hschur : ∀ lam_BE : ℝ, (18 : ℝ) < lam_BE → 0 < 486 / lam_BE ∧ 486 / lam_BE < 27 := by
    intro lam_BE hlam
    have hlam_pos : (0 : ℝ) < lam_BE := by linarith
    refine ⟨div_pos (by norm_num) hlam_pos, ?_⟩
    rw [div_lt_iff₀ hlam_pos]
    linarith
  have hmargin : ∀ C_0 C_BS : ℝ, 0 < C_0 → C_0 ≤ 80 → 0 < C_BS → C_BS < 27 →
      4 * C_BS * C_0 * α_GR_pure4D ^ 2 < 1 / 4 := by
    intro C_0 C_BS hC0_pos hC0_le hCBS_pos hCBS_lt
    have hprod_lt : 4 * C_BS * C_0 < 4 * 27 * 80 := by
      nlinarith
    have hα_sq_lt : α_GR_pure4D ^ 2 < (1 / 190 : ℝ) ^ 2 := by
      nlinarith [hα_pos, hα_lt_190]
    have hprod_pos : 0 < 4 * C_BS * C_0 := by positivity
    have hα_sq_pos : 0 < α_GR_pure4D ^ 2 := by positivity
    have h1 : 4 * C_BS * C_0 * α_GR_pure4D ^ 2 < (4 * 27 * 80) * (1 / 190 : ℝ) ^ 2 := by
      nlinarith
    norm_num at h1 ⊢
    linarith
  exact ⟨hα_lo, hα_hi, hα_lt_190, hbe, ⟨hκ_pos, hκ_lt, hbe κ_sq_pure4D hκ_pos hκ_lt⟩,
    hschur, hmargin⟩

/-! ## Section 2: Symmetrized Bare Action Midpoint Coercivity & Boltzmann Positivity -/

/-- Symmetrization of `QGContinuumTarget.qgBareAction4D` with respect to any map
    `Θ : UnimodularField4D L → UnimodularField4D L`. -/
noncomputable def qgBareAction4D_symm_of (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    (Θ : UnimodularField4D L → UnimodularField4D L) (g : UnimodularField4D L) : ℝ :=
  (1 / 2 : ℝ) * (qgBareAction4D L a κ_sq c_H g + qgBareAction4D L a κ_sq c_H (Θ g))

/-- Euclidean time reflection on `Site4D L` across `x₀ = -1/2`. -/
def timeReflectSite4D {L : ℕ} (x : Site4D L) : Site4D L :=
  Function.update x 0 (-(x 0) - 1)

/-- Euclidean time-parity matrix `η = diag(-1, 1, 1, 1) ∈ O(4)`. -/
def timeReflectDiag4D : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.diagonal (fun i : Fin 4 => if i = 0 then (-1 : ℝ) else 1)

lemma timeReflectSite4D_invol {L : ℕ} (x : Site4D L) :
    timeReflectSite4D (timeReflectSite4D x) = x := by
  ext i
  unfold timeReflectSite4D
  by_cases hi : i = 0
  · subst hi
    simp only [Function.update_self]
    ring
  · simp [Function.update_of_ne hi]

lemma timeReflectDiag4D_sq :
    timeReflectDiag4D * timeReflectDiag4D = (1 : Matrix (Fin 4) (Fin 4) ℝ) := by
  unfold timeReflectDiag4D
  rw [Matrix.diagonal_mul_diagonal]
  convert Matrix.diagonal_one using 2
  ext i
  by_cases hi : i = 0 <;> simp [hi]

lemma timeReflectDiag4D_transpose :
    timeReflectDiag4D.transpose = timeReflectDiag4D :=
  Matrix.diagonal_transpose _

lemma timeReflectDiag4D_det : timeReflectDiag4D.det = -1 := by
  unfold timeReflectDiag4D
  rw [Matrix.det_diagonal, Fin.prod_univ_four]
  norm_num

/-- Euclidean time-parity action `g ↦ η g η` on `UnimodularMetricSpace4D = SL(4, ℝ)/SO(4)`. -/
noncomputable def timeReflectMetric4D (g : UnimodularMetricSpace4D) : UnimodularMetricSpace4D where
  mat := timeReflectDiag4D * g.mat * timeReflectDiag4D
  isSymm := by
    rw [Matrix.IsSymm, Matrix.transpose_mul, Matrix.transpose_mul,
      timeReflectDiag4D_transpose, g.isSymm.eq, Matrix.mul_assoc]
  posDef := by
    intro v hv
    have hηv_ne : timeReflectDiag4D.mulVec v ≠ 0 := by
      intro h0
      apply hv
      have h1 : timeReflectDiag4D.mulVec (timeReflectDiag4D.mulVec v) = 0 := by
        rw [h0, Matrix.mulVec_zero]
      rw [Matrix.mulVec_mulVec, timeReflectDiag4D_sq, Matrix.one_mulVec] at h1
      exact h1
    have hquad :
        dotProduct v ((timeReflectDiag4D * g.mat * timeReflectDiag4D).mulVec v) =
          dotProduct (timeReflectDiag4D.mulVec v) (g.mat.mulVec (timeReflectDiag4D.mulVec v)) := by
      rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
        ← Matrix.mulVec_transpose, timeReflectDiag4D_transpose, ← Matrix.mulVec_mulVec]
    rw [hquad]
    exact g.posDef _ hηv_ne
  unimodular := by
    rw [Matrix.det_mul, Matrix.det_mul, timeReflectDiag4D_det, g.unimodular]
    ring

lemma timeReflectMetric4D_invol (g : UnimodularMetricSpace4D) :
    timeReflectMetric4D (timeReflectMetric4D g) = g := by
  cases g with
  | mk mat hsymm hpos hdet =>
    simp only [timeReflectMetric4D]
    have hmat :
        timeReflectDiag4D * (timeReflectDiag4D * mat * timeReflectDiag4D) * timeReflectDiag4D =
          mat := by
      calc timeReflectDiag4D * (timeReflectDiag4D * mat * timeReflectDiag4D) * timeReflectDiag4D
          = (timeReflectDiag4D * timeReflectDiag4D) * mat *
              (timeReflectDiag4D * timeReflectDiag4D) := by simp [Matrix.mul_assoc]
        _ = 1 * mat * 1 := by rw [timeReflectDiag4D_sq]
        _ = mat := by simp
    simp [hmat]

/-- Concrete Euclidean time reflection `(Θ g)(x) = η g(θ x) η` on `UnimodularField4D L`,
    matching `SubGoal1Bridge.timeReflectField4D`. -/
noncomputable def timeReflectField4D {L : ℕ} (g : UnimodularField4D L) : UnimodularField4D L :=
  fun x => timeReflectMetric4D (g (timeReflectSite4D x))

lemma timeReflectField4D_invol {L : ℕ} (g : UnimodularField4D L) :
    timeReflectField4D (timeReflectField4D g) = g := by
  funext x
  simp [timeReflectField4D, timeReflectSite4D_invol, timeReflectMetric4D_invol]

/-- Concrete time-reflection-symmetrized bare 4D unimodular lattice action on `SL(4, ℝ)/SO(4)`,
    matching `SubGoal1Bridge.qgBareAction4D_symm`. -/
noncomputable def qgBareAction4D_symm (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    (g : UnimodularField4D L) : ℝ :=
  qgBareAction4D_symm_of L a κ_sq c_H timeReflectField4D g

/-- **Theorem 2 (`qg_symm_bare_action_midpoint_coercivity_and_positivity`):**
    For any involution `Θ` (`∀ g, Θ (Θ g) = g`) on `UnimodularField4D L`:
    1. Exact `Θ`-invariance of `qgBareAction4D_symm_of`.
    2. Exact agreement with `qgBareAction4D` on `Θ`-symmetric fields (`Θ g = g`).
    3. Exact inheritance of two-sided coercivity bounds `lo ≤ S ≤ hi`.
    4. Strict Boltzmann positivity `0 < exp(-S_symm g)`.
    5. Exact geometric-mean Boltzmann identity `exp(-S_symm g) = √(exp(-S g) * exp(-S (Θ g)))`. -/
theorem qg_symm_bare_action_midpoint_coercivity_and_positivity
    (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    (Θ : UnimodularField4D L → UnimodularField4D L)
    (hΘ_invol : ∀ g : UnimodularField4D L, Θ (Θ g) = g)
    (g : UnimodularField4D L) :
    qgBareAction4D_symm_of L a κ_sq c_H Θ (Θ g) =
      qgBareAction4D_symm_of L a κ_sq c_H Θ g ∧
    (Θ g = g →
      qgBareAction4D_symm_of L a κ_sq c_H Θ g = qgBareAction4D L a κ_sq c_H g) ∧
    (∀ lo hi : ℝ,
      lo ≤ qgBareAction4D L a κ_sq c_H g →
      qgBareAction4D L a κ_sq c_H g ≤ hi →
      lo ≤ qgBareAction4D L a κ_sq c_H (Θ g) →
      qgBareAction4D L a κ_sq c_H (Θ g) ≤ hi →
      lo ≤ qgBareAction4D_symm_of L a κ_sq c_H Θ g ∧
      qgBareAction4D_symm_of L a κ_sq c_H Θ g ≤ hi) ∧
    0 < Real.exp (-(qgBareAction4D_symm_of L a κ_sq c_H Θ g)) ∧
    Real.exp (-(qgBareAction4D_symm_of L a κ_sq c_H Θ g)) =
      Real.sqrt
        (Real.exp (-(qgBareAction4D L a κ_sq c_H g)) *
         Real.exp (-(qgBareAction4D L a κ_sq c_H (Θ g)))) := by
  refine ⟨?_, ?_, ?_, Real.exp_pos _, ?_⟩
  · unfold qgBareAction4D_symm_of
    rw [hΘ_invol g, add_comm]
  · intro hfix
    unfold qgBareAction4D_symm_of
    rw [hfix]
    ring
  · intro lo hi hlo1 hhi1 hlo2 hhi2
    unfold qgBareAction4D_symm_of
    constructor <;> linarith
  · unfold qgBareAction4D_symm_of
    rw [← Real.exp_add]
    have hsq :
        Real.exp (-(qgBareAction4D L a κ_sq c_H g) + -(qgBareAction4D L a κ_sq c_H (Θ g))) =
          (Real.exp (-((1 / 2 : ℝ) *
            (qgBareAction4D L a κ_sq c_H g + qgBareAction4D L a κ_sq c_H (Θ g))))) ^ 2 := by
      rw [← Real.exp_natCast_mul]
      congr 1
      push_cast
      ring
    rw [hsq, Real.sqrt_sq (Real.exp_pos _).le]

/-- Concrete instantiation of Theorem 2 on `SL(4, ℝ)/SO(4)` Euclidean time reflection
    `timeReflectField4D` and `qgBareAction4D_symm`. -/
theorem qg_time_reflect_symm_bare_action_coercivity_and_positivity
    (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ) (g : UnimodularField4D L) :
    qgBareAction4D_symm L a κ_sq c_H (timeReflectField4D g) =
      qgBareAction4D_symm L a κ_sq c_H g ∧
    (timeReflectField4D g = g →
      qgBareAction4D_symm L a κ_sq c_H g = qgBareAction4D L a κ_sq c_H g) ∧
    (∀ lo hi : ℝ,
      lo ≤ qgBareAction4D L a κ_sq c_H g →
      qgBareAction4D L a κ_sq c_H g ≤ hi →
      lo ≤ qgBareAction4D L a κ_sq c_H (timeReflectField4D g) →
      qgBareAction4D L a κ_sq c_H (timeReflectField4D g) ≤ hi →
      lo ≤ qgBareAction4D_symm L a κ_sq c_H g ∧
      qgBareAction4D_symm L a κ_sq c_H g ≤ hi) ∧
    0 < Real.exp (-(qgBareAction4D_symm L a κ_sq c_H g)) ∧
    Real.exp (-(qgBareAction4D_symm L a κ_sq c_H g)) =
      Real.sqrt
        (Real.exp (-(qgBareAction4D L a κ_sq c_H g)) *
         Real.exp (-(qgBareAction4D L a κ_sq c_H (timeReflectField4D g)))) :=
  qg_symm_bare_action_midpoint_coercivity_and_positivity
    L a κ_sq c_H timeReflectField4D timeReflectField4D_invol g

/-! ## Section 3: Uniform All-Scale Newton–Kantorovich & BK Polymer Contraction Certificate -/

/-- **Theorem 3 (`qg_all_scale_nk_bk_uniform_contraction_certificate`):**
    Chains Theorems `#131`
    (`qg_newton_kantorovich_sl4_background_locality_and_all_order_bk_polymer_banach`)
    and `#132`
    (`qg_completed_os_hilbert_space_cauchy_continuum_uniqueness_and_ir_af_graviton`)
    with Theorem 1's Pure 4D GR brackets to certify uniformly for **all** RG scales `k : ℕ`:
    1. Running coupling `α_k k := α_GR_pure4D * r ^ k` satisfies `α_k 0 = α_GR_pure4D`,
       `0 < α_k k ≤ α_GR_pure4D`, and IR asymptotic freedom `α_k → 0` (from `#132` Part B.2).
    2. Uniform all-scale Newton–Kantorovich parameter bound `h_NK k = B_NK * K_NK * η_NK k < 1 / 4`
       AND existence/uniqueness/geometric convergence of the block-spin background minimizer
       `x_star` on `Metric.closedBall x0 (2 * η_NK k)` in any complete real Banach space `E`
       (from `#131` Part A.2 + Theorem 1).
    3. Uniform all-scale polymer Banach contraction `R_norm k ≤ (4 * C_pert) * α_k k ≤
       (4 * C_pert) * α_GR_pure4D`, `exp 1 * K_BK * R_norm k < 1`, all-order Brydges–Kennedy
       `Summable` with explicit `q_k / (1 - q_k)` bound, and `R_norm → 0` (from `#131` Parts B.2
       & B.4). -/
theorem qg_all_scale_nk_bk_uniform_contraction_certificate.{u}
    (L : ℕ) (κ C_pert C_BK K_BK C_0 C_BS B_NK K_NK r : ℝ)
    (η_NK R_norm : ℕ → ℝ)
    (hL : 2 ≤ L)
    (hκ : (4 * Real.log (L : ℝ) + Real.log 4) / ((L : ℝ) - 1) ≤ κ)
    (hC_pert : 0 < C_pert) (hC_BK : 0 ≤ C_BK) (hK_BK : 0 ≤ K_BK)
    (hC0_pos : 0 < C_0) (hC0_le : C_0 ≤ 80)
    (hCBS_pos : 0 < C_BS) (hCBS_lt : C_BS < 27)
    (hB_NK : 0 < B_NK) (hK_NK : 0 < K_NK)
    (hr_lo : 1 / 2 ≤ r) (hr_hi : r < 1)
    (hη_pos : ∀ k : ℕ, 0 < η_NK k)
    (hη_le : ∀ k : ℕ, B_NK * K_NK * η_NK k ≤ 4 * C_BS * C_0 * (α_GR_pure4D * r ^ k) ^ 2)
    (hBK_stab : 32 * C_BK * C_pert * α_GR_pure4D ≤ 1)
    (hBK_rad : Real.exp 1 * K_BK * (4 * C_pert) * α_GR_pure4D < 1)
    (hR_nn : ∀ k : ℕ, 0 ≤ R_norm k)
    (hR_init : R_norm 0 ≤ (4 * C_pert) * α_GR_pure4D)
    (hR_ind : ∀ k : ℕ,
      R_norm (k + 1) ≤
        ((L : ℝ) ^ 4 * Real.exp (-(κ * ((L : ℝ) - 1)))) * R_norm k +
        C_BK * (R_norm k) ^ 2 + C_pert * (α_GR_pure4D * r ^ (k + 1))) :
    let α_k : ℕ → ℝ := fun k => α_GR_pure4D * r ^ k
    let C_star : ℝ := 4 * C_pert
    -- 1. IR asymptotic freedom at Pure 4D GR (via #132 Part B.2)
    (α_k 0 = α_GR_pure4D ∧
     (∀ k : ℕ, 0 < α_k k ∧ α_k k ≤ α_GR_pure4D) ∧
     Filter.Tendsto α_k Filter.atTop (nhds 0)) ∧
    -- 2. Uniform all-scale Newton–Kantorovich h_NK < 1/4 & Banach fixed point (via #131 Part A.2)
    ((∀ k : ℕ, B_NK * K_NK * η_NK k < 1 / 4) ∧
     (∀ (k : ℕ) (E : Type u) [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]
        (T : E → E) (x0 : E),
        dist (T x0) x0 ≤ η_NK k →
        (∀ x ∈ Metric.closedBall x0 (2 * η_NK k), ∀ y ∈ Metric.closedBall x0 (2 * η_NK k),
          dist (T x) (T y) ≤ (2 * (B_NK * K_NK * η_NK k)) * dist x y) →
        ∃ x_star : E,
          x_star ∈ Metric.closedBall x0 (2 * η_NK k) ∧
          T x_star = x_star ∧
          (∀ y ∈ Metric.closedBall x0 (2 * η_NK k), T y = y → y = x_star) ∧
          Filter.Tendsto (fun n : ℕ => T^[n] x0) Filter.atTop (nhds x_star) ∧
          dist x_star x0 ≤ η_NK k / (1 - 2 * (B_NK * K_NK * η_NK k)) ∧
          η_NK k / (1 - 2 * (B_NK * K_NK * η_NK k)) < 2 * η_NK k)) ∧
    -- 3. Uniform all-scale polymer Banach contraction & all-order BK summability (via #131 Part B)
    ((∀ k : ℕ, R_norm k ≤ C_star * α_k k) ∧
     (∀ k : ℕ, R_norm k ≤ C_star * α_GR_pure4D) ∧
     (∀ k : ℕ, Real.exp 1 * K_BK * R_norm k < 1) ∧
     (∀ k : ℕ,
        let q_k : ℝ := Real.exp 1 * K_BK * R_norm k
        Summable (fun n : ℕ =>
          (((n + 1 : ℕ) : ℝ) ^ (n + 1) / ((n + 1).factorial : ℝ)) *
            (K_BK * R_norm k) ^ (n + 1)) ∧
        (∑' n : ℕ,
          (((n + 1 : ℕ) : ℝ) ^ (n + 1) / ((n + 1).factorial : ℝ)) *
            (K_BK * R_norm k) ^ (n + 1)) ≤ q_k / (1 - q_k)) ∧
     Filter.Tendsto R_norm Filter.atTop (nhds 0)) := by
  dsimp only
  have hbrackets := qg_pure4d_gr_alpha_and_bakry_emery_brackets
  have hmargin : 4 * C_BS * C_0 * α_GR_pure4D ^ 2 < 1 / 4 :=
    hbrackets.2.2.2.2.2.2 C_0 C_BS hC0_pos hC0_le hCBS_pos hCBS_lt
  have hr_pos : 0 < r := by linarith
  -- Chain #132 Part B.2 for IR asymptotic freedom α_k → 0
  have h132_af :=
    QGSpectralClosures.qg_completed_os_hilbert_space_cauchy_continuum_uniqueness_and_ir_af_graviton.{0, 0}.2.2
      r hr_pos hr_hi
  -- Chain #131 Part B.4 flow bounds for α_k ≤ 2 * α (k + 1)
  have h131_flow :=
    QGSpectralClosures.qg_newton_kantorovich_sl4_background_locality_and_all_order_bk_polymer_banach.{u}.2.2.2.2.2.2.1
      r hr_lo hr_hi
  -- Chain #131 Part A.2 for Banach-space Newton–Kantorovich contraction
  have h131_nk :=
    QGSpectralClosures.qg_newton_kantorovich_sl4_background_locality_and_all_order_bk_polymer_banach.{u}.1.2.1
  -- Chain #131 Part B.2 for explicit BK tail bound q_k / (1 - q_k)
  have h131_bk_sum :=
    QGSpectralClosures.qg_newton_kantorovich_sl4_background_locality_and_all_order_bk_polymer_banach.{u}.2.2.1
  -- Chain #131 Part B.4 for all-scale polymer Banach contraction
  have h131_poly :=
    QGSpectralClosures.qg_newton_kantorovich_sl4_background_locality_and_all_order_bk_polymer_banach.{u}.2.2.2.2.2.2.2
  have hα_flow_bounds : ∀ k : ℕ,
      0 ≤ α_GR_pure4D * r ^ k ∧
      α_GR_pure4D * r ^ k ≤ α_GR_pure4D ∧
      α_GR_pure4D * r ^ k ≤ 2 * (α_GR_pure4D * r ^ (k + 1)) := by
    simpa [α_GR_pure4D] using h131_flow.1
  have hα_tendsto : Filter.Tendsto (fun k : ℕ => α_GR_pure4D * r ^ k) Filter.atTop (nhds 0) := by
    simpa [α_GR_pure4D] using h131_flow.2
  have hNK_lt : ∀ k : ℕ, B_NK * K_NK * η_NK k < 1 / 4 := by
    intro k
    have hαk_pos : 0 < α_GR_pure4D * r ^ k := (h132_af.2.1 k).1
    have hαk_le : α_GR_pure4D * r ^ k ≤ α_GR_pure4D := (h132_af.2.1 k).2
    have hsq_le : (α_GR_pure4D * r ^ k) ^ 2 ≤ α_GR_pure4D ^ 2 := by
      nlinarith
    have hcoeff_nn : 0 ≤ 4 * C_BS * C_0 := by positivity
    calc B_NK * K_NK * η_NK k
        ≤ 4 * C_BS * C_0 * (α_GR_pure4D * r ^ k) ^ 2 := hη_le k
      _ ≤ 4 * C_BS * C_0 * α_GR_pure4D ^ 2 := mul_le_mul_of_nonneg_left hsq_le hcoeff_nn
      _ < 1 / 4 := hmargin
  have hR_init' : R_norm 0 ≤ (4 * C_pert) * (α_GR_pure4D * r ^ 0) := by
    simpa using hR_init
  obtain ⟨hR_le_flow, hR_le_GR, hR_rad, _hR_summ, hR_tendsto⟩ :=
    h131_poly L κ C_pert C_BK K_BK (fun k => α_GR_pure4D * r ^ k) R_norm
      hL hκ hC_pert hC_BK hK_BK hBK_stab hBK_rad
      hα_flow_bounds hα_tendsto hR_nn hR_init' hR_ind
  refine ⟨?_, ⟨hNK_lt, ?_⟩, hR_le_flow, hR_le_GR, hR_rad, ?_, hR_tendsto⟩
  · exact ⟨by simp [α_GR_pure4D],
      fun k => by simpa [α_GR_pure4D] using h132_af.2.1 k,
      by simpa [α_GR_pure4D] using h132_af.2.2⟩
  · intro k E _ _ _ T x0 hstep hlip
    have hres := h131_nk E T x0 B_NK K_NK (η_NK k)
      hB_NK hK_NK (hη_pos k) (hNK_lt k) hstep hlip
    obtain ⟨x_star, hx_mem, hx_fix, hx_uniq, hx_tendsto, _hx_rate, hx_dist, hx_lt⟩ := hres.2.2.2
    exact ⟨x_star, hx_mem, hx_fix, hx_uniq, hx_tendsto, hx_dist, hx_lt⟩
  · intro k
    exact h131_bk_sum K_BK (R_norm k) hK_BK (hR_nn k) (hR_rad k)

/-- Explicit non-vacuous numerical Pure 4D GR witness instantiating Theorem 3 with
    `L = 2`, `κ = 6`, `C_pert = 1`, `C_BK = 5`, `K_BK = 1`, `C_0 = 80`, `C_BS = 26`,
    `B_NK = 1`, `K_NK = 1`, `r = 1 / 2`, `R_norm k = α_GR_pure4D * (1/2)^k`. -/
theorem qg_pure4d_gr_explicit_certificate_witness :
    let α_k : ℕ → ℝ := fun k => α_GR_pure4D * (1 / 2 : ℝ) ^ k
    let R_norm : ℕ → ℝ := fun k => α_k k
    (∀ k : ℕ, 0 < α_k k ∧ α_k k ≤ α_GR_pure4D) ∧
    Filter.Tendsto α_k Filter.atTop (nhds 0) ∧
    (∀ k : ℕ, (1 : ℝ) * 1 * (4 * 26 * 80 * (α_k k) ^ 2) < 1 / 4) ∧
    (∀ k : ℕ, Real.exp 1 * 1 * R_norm k < 1) ∧
    (∀ k : ℕ,
      let q_k : ℝ := Real.exp 1 * 1 * R_norm k
      Summable (fun n : ℕ =>
        (((n + 1 : ℕ) : ℝ) ^ (n + 1) / ((n + 1).factorial : ℝ)) * (1 * R_norm k) ^ (n + 1)) ∧
      (∑' n : ℕ,
        (((n + 1 : ℕ) : ℝ) ^ (n + 1) / ((n + 1).factorial : ℝ)) * (1 * R_norm k) ^ (n + 1)) ≤
        q_k / (1 - q_k)) ∧
    Filter.Tendsto R_norm Filter.atTop (nhds 0) := by
  dsimp only
  have hbrackets := qg_pure4d_gr_alpha_and_bakry_emery_brackets
  have hα_pos : 0 < α_GR_pure4D := by linarith [hbrackets.1]
  have hα_lt_190 : α_GR_pure4D < 1 / 190 := hbrackets.2.2.1
  have hlog2_lt : Real.log 2 < 1 := by
    have := Real.log_two_lt_d9
    linarith
  have hκ : (4 * Real.log ((2 : ℕ) : ℝ) + Real.log 4) / (((2 : ℕ) : ℝ) - 1) ≤ (6 : ℝ) := by
    have hlog4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
      have : (4 : ℝ) = (2 : ℝ) ^ (2 : ℕ) := by norm_num
      rw [this, Real.log_pow]
      norm_num
    rw [hlog4]
    norm_num
    linarith
  have hBK_stab : 32 * (5 : ℝ) * 1 * α_GR_pure4D ≤ 1 := by linarith
  have hBK_rad : Real.exp 1 * (1 : ℝ) * (4 * 1) * α_GR_pure4D < 1 := by
    have he_lt : Real.exp 1 < 3 := by
      have := Real.exp_one_lt_d9
      linarith
    have h1 : Real.exp 1 * 4 * α_GR_pure4D < 3 * 4 * (1 / 190 : ℝ) := by
      nlinarith [he_lt, hα_pos, hα_lt_190]
    norm_num at h1 ⊢
    linarith
  have hR_ind : ∀ k : ℕ,
      α_GR_pure4D * (1 / 2 : ℝ) ^ (k + 1) ≤
        (((2 : ℕ) : ℝ) ^ 4 * Real.exp (-((6 : ℝ) * (((2 : ℕ) : ℝ) - 1)))) *
          (α_GR_pure4D * (1 / 2 : ℝ) ^ k) +
        5 * (α_GR_pure4D * (1 / 2 : ℝ) ^ k) ^ 2 +
        1 * (α_GR_pure4D * (1 / 2 : ℝ) ^ (k + 1)) := by
    intro k
    have hterm1_nn :
        0 ≤ ((2 : ℕ) : ℝ) ^ 4 * Real.exp (-((6 : ℝ) * (((2 : ℕ) : ℝ) - 1))) *
          (α_GR_pure4D * (1 / 2 : ℝ) ^ k) := by positivity
    have hterm2_nn : 0 ≤ 5 * (α_GR_pure4D * (1 / 2 : ℝ) ^ k) ^ 2 := by positivity
    linarith
  have hcert :=
    qg_all_scale_nk_bk_uniform_contraction_certificate.{0}
      2 6 1 5 1 80 26 1 1 (1 / 2)
      (fun k => 4 * 26 * 80 * (α_GR_pure4D * (1 / 2 : ℝ) ^ k) ^ 2)
      (fun k => α_GR_pure4D * (1 / 2 : ℝ) ^ k)
      (by norm_num) hκ (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (fun k => by positivity)
      (fun k => by simp)
      hBK_stab hBK_rad
      (fun k => by positivity)
      (by simp; linarith)
      hR_ind
  exact ⟨hcert.1.2.1, hcert.1.2.2, hcert.2.1.1, hcert.2.2.2.2.1, hcert.2.2.2.2.2.1,
    hcert.2.2.2.2.2.2⟩

end QGSubGoal1AnalyticBounds
