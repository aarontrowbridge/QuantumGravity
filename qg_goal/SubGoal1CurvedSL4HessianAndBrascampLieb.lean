import QGContinuumTargetHardened

set_option autoImplicit false

/-!
# SubGoal 1: Curved `SL(4,ℝ)/SO(4)` Hessian Coercivity, Schur Block-Spin Preservation, Non-Gaussian Quartic Cumulant & Brascamp–Lieb Variance Bounds

Standalone zero-`sorry` analytic brick file supporting `QGContinuumTargetHardened`
(`hardened_subgoal_1_bare_sl4_balaban_continuum`), containing four constructive theorems
verified with `-DwarningAsError=true` and strictly standard Lean axioms
`[propext, Classical.choice, Quot.sound]`:

1. **Bare `qgBareAction4D` Maurer–Cartan Coercivity on `UnimodularMetricSpace4D`:**
   - Unconditional literal finite-difference coercivity bound for the `qgBareAction4D`
     integrand and full finite lattice sum over `Site4D L` (requiring no hidden
     tangent-space trace assumption on finite differences).
   - Sharp tangent-space Maurer–Cartan coercivity directly chaining
     `QGSpectralClosures` Theorem `#123`
     (`exact_unimodular_eh_two_sided_coercivity_and_preconditioned_helffer_sjostrand`)
     into the literal `qgBareAction4D` integrand form, plus the exact Frobenius
     comparison `K_MC ≤ (1/4) * tr(g) * (tr(g⁻¹))² * ∑ μ, frobSq4 (g⁻¹ * dg μ)`.
   - Exact flat-metric vacuum evaluation `qgBareAction4D L a κ_sq c_H flat = 0`.
2. **Exact Block-Spin Schur-Complement Convexity Preservation (Zero Loss):**
   - For any finite index types `ι_c, ι_f`, any symmetric block quadratic form `Q` on
     `(ι_c → ℝ) × (ι_f → ℝ)` with `Q (x, y) (x, y) ≥ λ_0 * (‖x‖² + ‖y‖²)` (`λ_0 > 0`),
     proves existence and uniqueness of the optimal fluctuation minimizer `y*(x)`,
     the exact Pythagorean decomposition
     `Q (x, y) (x, y) = Q (x, y*(x)) (x, y*(x)) + Q (0, y - y*(x)) (0, y - y*(x))`,
     strict optimality for `y ≠ y*(x)`, full zero-loss convexity retention
     `λ_0 * ‖x‖² ≤ Q (x, y*(x)) (x, y*(x))`, and linearity/coercivity of the reduced
     Schur-complement coarse quadratic form `Q_schur`.
3. **Exact Non-Gaussian Quartic Cumulant Theorem (`S_4^conn ≠ 0` on Literal `MeasureTheory.integral`):**
   - For the literal Boltzmann weight `exp(-a x² - ε x⁴)` on `ℝ`:
     * **Exact Gaussian null control (`ε = 0, a > 0`):** `κ_4(a, 0) = 0` (Wick's theorem holds).
     * **Exact interacting non-Gaussianity (all `a : ℝ`, including double-well `a ≤ 0`, and
       all `ε > 0`):** `κ_4(a, ε) := E[X⁴] - 3 (E[X²])² < 0`, hence `κ_4(a, ε) ≠ 0`,
       proved via the exact 2nd-moment-matched Gaussian sign-crossing identity
       `(x² - r₁)(x² - r₂) * (p_μ(x) - p_ν(x)) ≤ 0`.
4. **Exact Brascamp–Lieb / Spectral-Gap Variance Bound Brick:**
   - **Continuous 1D Brascamp–Lieb & Poincaré inequality** on literal `MeasureTheory.integral`
     for `dμ(x) = Z⁻¹ e^{-V(x)} dx` with `V'' ≥ λ_0 > 0`, proving the exact
     Bochner–Helffer–Sjöstrand identity, `Var_μ(f) ≤ E_μ[(f')² / V''] ≤ (1/λ_0) E_μ[(f')²]`,
     non-negativity, and strict positivity for continuous non-constant `f`.
   - **Exact 1D Gaussian sharpness instantiation** (`V(x) = (λ_0 / 2) x²`, `f(x) = x`),
     achieving exact equality `Var_μ(id) = 1 / λ_0 = (1 / λ_0) * E_μ[(1)²]`.
   - **Finite-dimensional vector / discrete spectral-gap variance bound** with
     `Var_w(f) ≤ (1/λ_0) E_w[‖∇f‖²]` and exact equivalence `0 < Var_w(f) ↔ ∃ x y, f x ≠ f y`.
-/

namespace SubGoal1CurvedSL4HessianAndBrascampLieb

open QGContinuumTarget QGSpectralClosures MeasureTheory Filter Topology BigOperators

/-! ## Section 1: Bare `qgBareAction4D` Maurer–Cartan Coercivity on `UnimodularMetricSpace4D` -/

/-- Non-negativity of the `4 × 4` Frobenius norm squared. -/
lemma frobSq4_nonneg (M : Matrix (Fin 4) (Fin 4) ℝ) : 0 ≤ frobSq4 M := by
  unfold frobSq4
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg (M i j)

/-- Submultiplicativity of `frobSq4`: `‖A B‖_F² ≤ ‖A‖_F² · ‖B‖_F²`. -/
lemma frobSq4_mul_le (A B : Matrix (Fin 4) (Fin 4) ℝ) :
    frobSq4 (A * B) ≤ frobSq4 A * frobSq4 B := by
  unfold frobSq4
  have hpoint : ∀ i j : Fin 4,
      ((A * B) i j) ^ 2 ≤ (∑ k : Fin 4, (A i k) ^ 2) * (∑ k : Fin 4, (B k j) ^ 2) := by
    intro i j
    rw [Matrix.mul_apply]
    exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k => A i k) (fun k => B k j)
  calc ∑ i : Fin 4, ∑ j : Fin 4, ((A * B) i j) ^ 2
      ≤ ∑ i : Fin 4, ∑ j : Fin 4,
          (∑ k : Fin 4, (A i k) ^ 2) * (∑ k : Fin 4, (B k j) ^ 2) :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpoint i j
    _ = (∑ i : Fin 4, ∑ k : Fin 4, (A i k) ^ 2) *
        (∑ j : Fin 4, ∑ k : Fin 4, (B k j) ^ 2) := by
        simp_rw [← Finset.mul_sum]
        rw [← Finset.sum_mul]
    _ = (∑ i : Fin 4, ∑ k : Fin 4, (A i k) ^ 2) *
        (∑ k : Fin 4, ∑ j : Fin 4, (B k j) ^ 2) := by
        rw [Finset.sum_comm (f := fun j k => (B k j) ^ 2)]

/-- `frobSq4` of a symmetric matrix equals the trace of its square. -/
lemma frobSq4_eq_trace_mul_self_of_isSymm {M : Matrix (Fin 4) (Fin 4) ℝ} (hM : M.IsSymm) :
    frobSq4 M = Matrix.trace (M * M) := by
  unfold frobSq4 Matrix.trace Matrix.diag
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Matrix.mul_apply]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [hM.apply j i]
  ring

/-- Right inverse identity `g.mat * g.mat⁻¹ = 1` for `g ∈ UnimodularMetricSpace4D`. -/
lemma unimodular_mul_inv (g : UnimodularMetricSpace4D) : g.mat * g.mat⁻¹ = 1 :=
  Matrix.mul_nonsing_inv g.mat (isUnit_iff_ne_zero.mpr (by rw [g.unimodular]; norm_num))

/-- Left inverse identity `g.mat⁻¹ * g.mat = 1` for `g ∈ UnimodularMetricSpace4D`. -/
lemma unimodular_inv_mul (g : UnimodularMetricSpace4D) : g.mat⁻¹ * g.mat = 1 :=
  Matrix.nonsing_inv_mul g.mat (isUnit_iff_ne_zero.mpr (by rw [g.unimodular]; norm_num))

/-- The inverse of a symmetric unimodular metric is symmetric. -/
lemma unimodular_inv_isSymm (g : UnimodularMetricSpace4D) : g.mat⁻¹.IsSymm := by
  rw [Matrix.IsSymm, Matrix.transpose_nonsing_inv, g.isSymm.eq]

/-- Forward lattice metric derivative `latticeMetricDeriv L a g x μ` is always symmetric. -/
lemma latticeMetricDeriv_isSymm (L : ℕ) (a : ℝ) (g : UnimodularField4D L)
    (x : Site4D L) (μ : Fin 4) : (latticeMetricDeriv L a g x μ).IsSymm := by
  unfold latticeMetricDeriv Matrix.IsSymm
  rw [Matrix.transpose_smul, Matrix.transpose_sub,
    (g (shiftSite4D x μ)).isSymm.eq, (g x).isSymm.eq]

/-- Exact Frobenius-norm comparison for `christoffel4`: holds for ANY symmetric `g, ginv`
    with `g * ginv = 1` and symmetric `dg` (no trace-zero assumption needed). -/
lemma christoffel4_sq_sum_le
    (g ginv : Matrix (Fin 4) (Fin 4) ℝ) (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
    (hg_inv : g * ginv = 1) (hdg : ∀ α : Fin 4, (dg α).IsSymm) :
    (∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (christoffel4 ginv dg ρ μ ν) ^ 2) ≤
      (3 / 4 : ℝ) * (2 + frobSq4 ginv * frobSq4 g) *
        (∑ μ : Fin 4, frobSq4 (ginv * dg μ)) := by
  set B : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ := fun μ => ginv * dg μ
  set S : ℝ := ∑ μ : Fin 4, frobSq4 (B μ)
  have hS_nn : 0 ≤ S := Finset.sum_nonneg fun μ _ => frobSq4_nonneg (B μ)
  have hginv_nn : 0 ≤ frobSq4 ginv := frobSq4_nonneg ginv
  have hdg_eq : ∀ μ : Fin 4, dg μ = g * B μ := by
    intro μ
    dsimp only [B]
    rw [← Matrix.mul_assoc, hg_inv, Matrix.one_mul]
  have hΓ_rw : ∀ ρ μ ν : Fin 4,
      christoffel4 ginv dg ρ μ ν =
        (1 / 2 : ℝ) * (B μ ρ ν + B ν ρ μ - ∑ σ : Fin 4, ginv ρ σ * dg σ μ ν) := by
    intro ρ μ ν
    unfold christoffel4
    congr 1
    simp_rw [mul_sub, mul_add, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    have h1 : (∑ σ : Fin 4, ginv ρ σ * dg μ σ ν) = B μ ρ ν := by
      rw [show B μ = ginv * dg μ from rfl, Matrix.mul_apply]
    have h2 : (∑ σ : Fin 4, ginv ρ σ * dg ν μ σ) = B ν ρ μ := by
      rw [show B ν = ginv * dg ν from rfl, Matrix.mul_apply]
      refine Finset.sum_congr rfl fun σ _ => ?_
      rw [(hdg ν).apply μ σ]
    rw [h1, h2]
  have hpt : ∀ ρ μ ν : Fin 4,
      (christoffel4 ginv dg ρ μ ν) ^ 2 ≤
        (3 / 4 : ℝ) * ((B μ ρ ν) ^ 2 + (B ν ρ μ) ^ 2 +
          (∑ σ : Fin 4, ginv ρ σ * dg σ μ ν) ^ 2) := by
    intro ρ μ ν
    rw [hΓ_rw ρ μ ν]
    set a := B μ ρ ν
    set b := B ν ρ μ
    set c := ∑ σ : Fin 4, ginv ρ σ * dg σ μ ν
    nlinarith [sq_nonneg (a - b), sq_nonneg (a + c), sq_nonneg (b + c)]
  have hsum1 : (∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (B μ ρ ν) ^ 2) = S := by
    rw [Finset.sum_comm]
    rfl
  have hsum2 : (∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (B ν ρ μ) ^ 2) = S := by
    calc ∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (B ν ρ μ) ^ 2
        = ∑ ρ : Fin 4, ∑ ν : Fin 4, ∑ μ : Fin 4, (B ν ρ μ) ^ 2 :=
          Finset.sum_congr rfl fun _ _ => Finset.sum_comm
      _ = ∑ ν : Fin 4, ∑ ρ : Fin 4, ∑ μ : Fin 4, (B ν ρ μ) ^ 2 := Finset.sum_comm
      _ = S := rfl
  have hsum3 :
      (∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (∑ σ : Fin 4, ginv ρ σ * dg σ μ ν) ^ 2) ≤
        frobSq4 ginv * frobSq4 g * S := by
    have hcs : ∀ ρ μ ν : Fin 4,
        (∑ σ : Fin 4, ginv ρ σ * dg σ μ ν) ^ 2 ≤
          (∑ σ : Fin 4, (ginv ρ σ) ^ 2) * (∑ σ : Fin 4, (dg σ μ ν) ^ 2) :=
      fun ρ μ ν =>
        Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun σ => ginv ρ σ) (fun σ => dg σ μ ν)
    have hdg_le : (∑ σ : Fin 4, frobSq4 (dg σ)) ≤ frobSq4 g * S := by
      calc ∑ σ : Fin 4, frobSq4 (dg σ)
          = ∑ σ : Fin 4, frobSq4 (g * B σ) :=
            Finset.sum_congr rfl fun σ _ => by rw [hdg_eq σ]
        _ ≤ ∑ σ : Fin 4, frobSq4 g * frobSq4 (B σ) :=
            Finset.sum_le_sum fun σ _ => frobSq4_mul_le g (B σ)
        _ = frobSq4 g * S := by rw [← Finset.mul_sum]
    calc ∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (∑ σ : Fin 4, ginv ρ σ * dg σ μ ν) ^ 2
        ≤ ∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4,
            (∑ σ : Fin 4, (ginv ρ σ) ^ 2) * (∑ σ : Fin 4, (dg σ μ ν) ^ 2) :=
          Finset.sum_le_sum fun ρ _ => Finset.sum_le_sum fun μ _ =>
            Finset.sum_le_sum fun ν _ => hcs ρ μ ν
      _ = (∑ ρ : Fin 4, ∑ σ : Fin 4, (ginv ρ σ) ^ 2) *
          (∑ μ : Fin 4, ∑ ν : Fin 4, ∑ σ : Fin 4, (dg σ μ ν) ^ 2) := by
          simp_rw [← Finset.mul_sum]
          rw [← Finset.sum_mul]
      _ = frobSq4 ginv * (∑ σ : Fin 4, frobSq4 (dg σ)) := by
          congr 1
          calc ∑ μ : Fin 4, ∑ ν : Fin 4, ∑ σ : Fin 4, (dg σ μ ν) ^ 2
              = ∑ μ : Fin 4, ∑ σ : Fin 4, ∑ ν : Fin 4, (dg σ μ ν) ^ 2 :=
                Finset.sum_congr rfl fun _ _ => Finset.sum_comm
            _ = ∑ σ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (dg σ μ ν) ^ 2 := Finset.sum_comm
            _ = ∑ σ : Fin 4, frobSq4 (dg σ) := rfl
      _ ≤ frobSq4 ginv * (frobSq4 g * S) := mul_le_mul_of_nonneg_left hdg_le hginv_nn
      _ = frobSq4 ginv * frobSq4 g * S := by ring
  calc ∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (christoffel4 ginv dg ρ μ ν) ^ 2
      ≤ ∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4,
          (3 / 4 : ℝ) * ((B μ ρ ν) ^ 2 + (B ν ρ μ) ^ 2 +
            (∑ σ : Fin 4, ginv ρ σ * dg σ μ ν) ^ 2) :=
        Finset.sum_le_sum fun ρ _ => Finset.sum_le_sum fun μ _ =>
          Finset.sum_le_sum fun ν _ => hpt ρ μ ν
    _ = (3 / 4 : ℝ) * ((∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (B μ ρ ν) ^ 2) +
          (∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (B ν ρ μ) ^ 2) +
          (∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (∑ σ : Fin 4, ginv ρ σ * dg σ μ ν) ^ 2)) := by
        simp_rw [← Finset.mul_sum, Finset.sum_add_distrib]
    _ ≤ (3 / 4 : ℝ) * (S + S + frobSq4 ginv * frobSq4 g * S) := by
        rw [hsum1, hsum2]
        nlinarith [hsum3]
    _ = (3 / 4 : ℝ) * (2 + frobSq4 ginv * frobSq4 g) * S := by ring

/-- Fast generic `4 × 4` Cauchy–Schwarz lemma (avoids unfolding heavy matrix expressions). -/
lemma sum_4x4_mul_sq_le (A B : Fin 4 → Fin 4 → ℝ) :
    (∑ i : Fin 4, ∑ j : Fin 4, A i j * B i j) ^ 2 ≤
      (∑ i : Fin 4, ∑ j : Fin 4, (A i j) ^ 2) * (∑ i : Fin 4, ∑ j : Fin 4, (B i j) ^ 2) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 4 × Fin 4))
    (fun p => A p.1 p.2) (fun p => B p.1 p.2)
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type, Fintype.sum_prod_type] at hcs
  exact hcs

/-- Unconditional majorization of the 4-index Einstein–Hilbert density `ehDensity4` in terms of
    the Maurer–Cartan kinetic energy `∑ μ, frobSq4 (ginv * dg μ)` (without needing
    `tr(ginv * dg μ) = 0`). -/
theorem ehDensity4_abs_le_mc_general
    (g ginv : Matrix (Fin 4) (Fin 4) ℝ) (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
    (hg_inv : g * ginv = 1) (hdg : ∀ α : Fin 4, (dg α).IsSymm) :
    |ehDensity4 ginv dg| ≤
      (9 / 4 : ℝ) * Real.sqrt (frobSq4 ginv) * (2 + frobSq4 ginv * frobSq4 g) *
        (∑ μ : Fin 4, frobSq4 (ginv * dg μ)) := by
  set Γ : Fin 4 → Fin 4 → Fin 4 → ℝ := christoffel4 ginv dg
  set Γsq : ℝ := ∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (Γ ρ μ ν) ^ 2
  have hΓsq_nn : 0 ≤ Γsq :=
    Finset.sum_nonneg fun ρ _ => Finset.sum_nonneg fun μ _ =>
      Finset.sum_nonneg fun ν _ => sq_nonneg (Γ ρ μ ν)
  set G : ℝ := frobSq4 ginv
  have hG_nn : 0 ≤ G := frobSq4_nonneg ginv
  -- Split ehDensity4 into T1 (Γ Γ) and T2 (Γ trace(Γ))
  set T1 : ℝ := ∑ μ : Fin 4, ∑ ν : Fin 4,
    ginv μ ν * (∑ ρ : Fin 4, ∑ σ : Fin 4, Γ ρ μ σ * Γ σ ν ρ)
  set T2 : ℝ := ∑ μ : Fin 4, ∑ ν : Fin 4,
    ginv μ ν * (∑ ρ : Fin 4, ∑ σ : Fin 4, Γ ρ μ ν * Γ σ ρ σ)
  have heh_split : ehDensity4 ginv dg = T1 - T2 := by
    unfold ehDensity4
    dsimp only [T1, T2, Γ]
    simp_rw [Finset.sum_sub_distrib, mul_sub, Finset.sum_sub_distrib]
  -- Bound |T1| ≤ √G * Γsq
  have hT1_sq : T1 ^ 2 ≤ (Real.sqrt G * Γsq) ^ 2 := by
    have h1 : T1 ^ 2 ≤ G * ∑ μ : Fin 4, ∑ ν : Fin 4,
        (∑ ρ : Fin 4, ∑ σ : Fin 4, Γ ρ μ σ * Γ σ ν ρ) ^ 2 :=
      sum_4x4_mul_sq_le (fun μ ν => ginv μ ν)
        (fun μ ν => ∑ ρ : Fin 4, ∑ σ : Fin 4, Γ ρ μ σ * Γ σ ν ρ)
    have hinner : ∀ μ ν : Fin 4,
        (∑ ρ : Fin 4, ∑ σ : Fin 4, Γ ρ μ σ * Γ σ ν ρ) ^ 2 ≤
          (∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ ρ μ σ) ^ 2) *
          (∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ σ ν ρ) ^ 2) :=
      fun μ ν => sum_4x4_mul_sq_le (fun ρ σ => Γ ρ μ σ) (fun ρ σ => Γ σ ν ρ)
    have hsum_eq1 : (∑ μ : Fin 4, ∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ ρ μ σ) ^ 2) = Γsq := by
      rw [Finset.sum_comm]
    have hsum_eq2 : (∑ ν : Fin 4, ∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ σ ν ρ) ^ 2) = Γsq := by
      calc ∑ ν : Fin 4, ∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ σ ν ρ) ^ 2
          = ∑ ν : Fin 4, ∑ σ : Fin 4, ∑ ρ : Fin 4, (Γ σ ν ρ) ^ 2 :=
            Finset.sum_congr rfl fun _ _ => Finset.sum_comm
        _ = ∑ σ : Fin 4, ∑ ν : Fin 4, ∑ ρ : Fin 4, (Γ σ ν ρ) ^ 2 := Finset.sum_comm
        _ = Γsq := rfl
    have h2 : (∑ μ : Fin 4, ∑ ν : Fin 4,
        (∑ ρ : Fin 4, ∑ σ : Fin 4, Γ ρ μ σ * Γ σ ν ρ) ^ 2) ≤ Γsq ^ 2 := by
      calc ∑ μ : Fin 4, ∑ ν : Fin 4, (∑ ρ : Fin 4, ∑ σ : Fin 4, Γ ρ μ σ * Γ σ ν ρ) ^ 2
          ≤ ∑ μ : Fin 4, ∑ ν : Fin 4,
              (∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ ρ μ σ) ^ 2) *
              (∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ σ ν ρ) ^ 2) :=
            Finset.sum_le_sum fun μ _ => Finset.sum_le_sum fun ν _ => hinner μ ν
        _ = (∑ μ : Fin 4, ∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ ρ μ σ) ^ 2) *
            (∑ ν : Fin 4, ∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ σ ν ρ) ^ 2) := by
            simp_rw [← Finset.mul_sum]
            rw [← Finset.sum_mul]
        _ = Γsq ^ 2 := by rw [hsum_eq1, hsum_eq2]; ring
    calc T1 ^ 2
        ≤ G * Γsq ^ 2 := le_trans h1 (mul_le_mul_of_nonneg_left h2 hG_nn)
      _ = (Real.sqrt G * Γsq) ^ 2 := by rw [mul_pow, Real.sq_sqrt hG_nn]
  have hT1_abs : |T1| ≤ Real.sqrt G * Γsq := by
    have hrhs_nn : 0 ≤ Real.sqrt G * Γsq := mul_nonneg (Real.sqrt_nonneg G) hΓsq_nn
    nlinarith [sq_abs T1, abs_nonneg T1, hT1_sq]
  -- Bound |T2| ≤ 2 * √G * Γsq
  set V : Fin 4 → ℝ := fun ρ => ∑ σ : Fin 4, Γ σ ρ σ
  have hV_sq : (∑ ρ : Fin 4, (V ρ) ^ 2) ≤ 4 * Γsq := by
    have hV_pt : ∀ ρ : Fin 4, (V ρ) ^ 2 ≤ 4 * ∑ σ : Fin 4, (Γ σ ρ σ) ^ 2 := by
      intro ρ
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin 4))
        (fun _ => (1 : ℝ)) (fun σ => Γ σ ρ σ)
      have hcard : (∑ _σ : Fin 4, (1 : ℝ) ^ 2) = 4 := by norm_num
      simpa only [V, one_mul, hcard] using hcs
    have hdiag_le : (∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ σ ρ σ) ^ 2) ≤ Γsq := by
      calc ∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ σ ρ σ) ^ 2
          = ∑ σ : Fin 4, ∑ ρ : Fin 4, (Γ σ ρ σ) ^ 2 := Finset.sum_comm
        _ ≤ ∑ σ : Fin 4, ∑ ρ : Fin 4, ∑ ν : Fin 4, (Γ σ ρ ν) ^ 2 :=
            Finset.sum_le_sum fun σ _ => Finset.sum_le_sum fun ρ _ =>
              Finset.single_le_sum (f := fun ν => (Γ σ ρ ν) ^ 2)
                (fun ν _ => sq_nonneg _) (Finset.mem_univ σ)
        _ = Γsq := rfl
    calc ∑ ρ : Fin 4, (V ρ) ^ 2
        ≤ ∑ ρ : Fin 4, 4 * ∑ σ : Fin 4, (Γ σ ρ σ) ^ 2 :=
          Finset.sum_le_sum fun ρ _ => hV_pt ρ
      _ = 4 * ∑ ρ : Fin 4, ∑ σ : Fin 4, (Γ σ ρ σ) ^ 2 := by rw [← Finset.mul_sum]
      _ ≤ 4 * Γsq := mul_le_mul_of_nonneg_left hdiag_le (by norm_num)
  have hT2_sq : T2 ^ 2 ≤ (2 * Real.sqrt G * Γsq) ^ 2 := by
    have hT2_rw : T2 = ∑ μ : Fin 4, ∑ ν : Fin 4,
        ginv μ ν * (∑ ρ : Fin 4, Γ ρ μ ν * V ρ) := by
      refine Finset.sum_congr rfl fun μ _ => Finset.sum_congr rfl fun ν _ => ?_
      refine congrArg (ginv μ ν * ·) (Finset.sum_congr rfl fun ρ _ => ?_)
      exact (Finset.mul_sum Finset.univ (fun σ => Γ σ ρ σ) (Γ ρ μ ν)).symm
    have h1 : T2 ^ 2 ≤ G * ∑ μ : Fin 4, ∑ ν : Fin 4, (∑ ρ : Fin 4, Γ ρ μ ν * V ρ) ^ 2 := by
      rw [hT2_rw]
      exact sum_4x4_mul_sq_le (fun μ ν => ginv μ ν) (fun μ ν => ∑ ρ : Fin 4, Γ ρ μ ν * V ρ)
    have h2 : (∑ μ : Fin 4, ∑ ν : Fin 4, (∑ ρ : Fin 4, Γ ρ μ ν * V ρ) ^ 2) ≤ 4 * Γsq ^ 2 := by
      have hcs_ρ : ∀ μ ν : Fin 4,
          (∑ ρ : Fin 4, Γ ρ μ ν * V ρ) ^ 2 ≤
            (∑ ρ : Fin 4, (Γ ρ μ ν) ^ 2) * (∑ ρ : Fin 4, (V ρ) ^ 2) :=
        fun μ ν => Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun ρ => Γ ρ μ ν) V
      have hsum_Γ : (∑ μ : Fin 4, ∑ ν : Fin 4, ∑ ρ : Fin 4, (Γ ρ μ ν) ^ 2) = Γsq := by
        calc ∑ μ : Fin 4, ∑ ν : Fin 4, ∑ ρ : Fin 4, (Γ ρ μ ν) ^ 2
            = ∑ μ : Fin 4, ∑ ρ : Fin 4, ∑ ν : Fin 4, (Γ ρ μ ν) ^ 2 :=
              Finset.sum_congr rfl fun _ _ => Finset.sum_comm
          _ = ∑ ρ : Fin 4, ∑ μ : Fin 4, ∑ ν : Fin 4, (Γ ρ μ ν) ^ 2 := Finset.sum_comm
          _ = Γsq := rfl
      calc ∑ μ : Fin 4, ∑ ν : Fin 4, (∑ ρ : Fin 4, Γ ρ μ ν * V ρ) ^ 2
          ≤ ∑ μ : Fin 4, ∑ ν : Fin 4,
              (∑ ρ : Fin 4, (Γ ρ μ ν) ^ 2) * (∑ ρ : Fin 4, (V ρ) ^ 2) :=
            Finset.sum_le_sum fun μ _ => Finset.sum_le_sum fun ν _ => hcs_ρ μ ν
        _ = (∑ μ : Fin 4, ∑ ν : Fin 4, ∑ ρ : Fin 4, (Γ ρ μ ν) ^ 2) *
            (∑ ρ : Fin 4, (V ρ) ^ 2) := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun μ _ => ?_
            rw [Finset.sum_mul]
        _ = Γsq * (∑ ρ : Fin 4, (V ρ) ^ 2) := by rw [hsum_Γ]
        _ ≤ Γsq * (4 * Γsq) := mul_le_mul_of_nonneg_left hV_sq hΓsq_nn
        _ = 4 * Γsq ^ 2 := by ring
    calc T2 ^ 2
        ≤ G * (4 * Γsq ^ 2) := le_trans h1 (mul_le_mul_of_nonneg_left h2 hG_nn)
      _ = (2 * Real.sqrt G * Γsq) ^ 2 := by rw [mul_pow, mul_pow, Real.sq_sqrt hG_nn]; ring
  have hT2_abs : |T2| ≤ 2 * Real.sqrt G * Γsq := by
    have hrhs_nn : 0 ≤ 2 * Real.sqrt G * Γsq := by positivity
    nlinarith [sq_abs T2, abs_nonneg T2, hT2_sq]
  have hΓ_bound := christoffel4_sq_sum_le g ginv dg hg_inv hdg
  calc |ehDensity4 ginv dg|
      = |T1 - T2| := by rw [heh_split]
    _ ≤ |T1| + |T2| := abs_sub T1 T2
    _ ≤ 3 * Real.sqrt G * Γsq := by linarith [hT1_abs, hT2_abs]
    _ ≤ 3 * Real.sqrt G *
          ((3 / 4 : ℝ) * (2 + G * frobSq4 g) * (∑ μ : Fin 4, frobSq4 (ginv * dg μ))) :=
        mul_le_mul_of_nonneg_left hΓ_bound (by positivity)
    _ = (9 / 4 : ℝ) * Real.sqrt G * (2 + G * frobSq4 g) *
          (∑ μ : Fin 4, frobSq4 (ginv * dg μ)) := by ring

/-- **Theorem 1a (Literal `qgBareAction4D` Maurer–Cartan Coercivity & Non-Negativity):**
    For the literal unexpanded `qgBareAction4D` integrand and full periodic 4D lattice sum
    over `Site4D L` (with zero hidden tangent-space trace assumptions on finite differences),
    if the metric and inverse metric lie in the Frobenius ball `frobSq4 ≤ R` (`0 ≤ R`), then
    with explicit threshold `c_eh R := (9 / 4) * √R * (2 + R²)`:
    1. **Pointwise coercivity:**
       `(c_H - c_eh R) * ∑ μ, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ)` lower-bounds
       the literal `qgBareAction4D` integrand at every site `x : Site4D L`.
    2. **Pointwise non-negativity** whenever `c_eh R ≤ c_H`.
    3. **Full lattice sum coercivity & non-negativity** for `qgBareAction4D L a κ_sq c_H g`
       whenever `0 ≤ a`, `0 < κ_sq`, and `c_eh R ≤ c_H`. -/
theorem qgBareAction4D_pointwise_and_sum_coercivity
    (L : ℕ) [NeZero L] (a κ_sq c_H R : ℝ) (g : UnimodularField4D L)
    (ha_nn : 0 ≤ a) (hκ_pos : 0 < κ_sq) (hR_nn : 0 ≤ R)
    (hball : ∀ x : Site4D L, frobSq4 (g x).mat ≤ R ∧ frobSq4 (g x).mat⁻¹ ≤ R) :
    let c_eh : ℝ := (9 / 4 : ℝ) * Real.sqrt R * (2 + R ^ 2)
    (∀ x : Site4D L,
      (c_H - c_eh) * (∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ)) ≤
        (-ehDensity4 (g x).mat⁻¹ (latticeMetricDeriv L a g x)) +
          c_H * (∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ))) ∧
    (c_eh ≤ c_H →
      ∀ x : Site4D L,
        0 ≤ (-ehDensity4 (g x).mat⁻¹ (latticeMetricDeriv L a g x)) +
          c_H * (∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ))) ∧
    ((a ^ 4 / κ_sq) * (c_H - c_eh) *
        (∑ x : Site4D L, ∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ)) ≤
      qgBareAction4D L a κ_sq c_H g) ∧
    (c_eh ≤ c_H → 0 ≤ qgBareAction4D L a κ_sq c_H g) := by
  intro c_eh
  have hpt : ∀ x : Site4D L,
      (c_H - c_eh) * (∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ)) ≤
        (-ehDensity4 (g x).mat⁻¹ (latticeMetricDeriv L a g x)) +
          c_H * (∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ)) := by
    intro x
    set S_x : ℝ := ∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ)
    have hS_nn : 0 ≤ S_x := Finset.sum_nonneg fun μ _ => frobSq4_nonneg _
    have hmaj := ehDensity4_abs_le_mc_general (g x).mat (g x).mat⁻¹
      (latticeMetricDeriv L a g x) (unimodular_mul_inv (g x)) (latticeMetricDeriv_isSymm L a g x)
    have ⟨hgR, hginvR⟩ := hball x
    have hsqrt_le : Real.sqrt (frobSq4 (g x).mat⁻¹) ≤ Real.sqrt R := Real.sqrt_le_sqrt hginvR
    have hprod_le : frobSq4 (g x).mat⁻¹ * frobSq4 (g x).mat ≤ R ^ 2 := by
      rw [sq]
      exact mul_le_mul hginvR hgR (frobSq4_nonneg _) hR_nn
    have hcoeff_le :
        (9 / 4 : ℝ) * Real.sqrt (frobSq4 (g x).mat⁻¹) *
            (2 + frobSq4 (g x).mat⁻¹ * frobSq4 (g x).mat) ≤ c_eh := by
      dsimp only [c_eh]
      have h1 : (9 / 4 : ℝ) * Real.sqrt (frobSq4 (g x).mat⁻¹) ≤ (9 / 4 : ℝ) * Real.sqrt R :=
        mul_le_mul_of_nonneg_left hsqrt_le (by norm_num)
      have h2 : 2 + frobSq4 (g x).mat⁻¹ * frobSq4 (g x).mat ≤ 2 + R ^ 2 := by linarith
      have hpos_prod : 0 ≤ frobSq4 (g x).mat⁻¹ * frobSq4 (g x).mat :=
        mul_nonneg (frobSq4_nonneg (g x).mat⁻¹) (frobSq4_nonneg (g x).mat)
      exact mul_le_mul h1 h2 (by linarith [hpos_prod]) (by positivity)
    have hEH_le : ehDensity4 (g x).mat⁻¹ (latticeMetricDeriv L a g x) ≤ c_eh * S_x :=
      le_trans (le_abs_self _) (le_trans hmaj (mul_le_mul_of_nonneg_right hcoeff_le hS_nn))
    linarith
  have hpt_nn : c_eh ≤ c_H → ∀ x : Site4D L,
      0 ≤ (-ehDensity4 (g x).mat⁻¹ (latticeMetricDeriv L a g x)) +
        c_H * (∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ)) := by
    intro hcH x
    have hS_nn : 0 ≤ ∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ) :=
      Finset.sum_nonneg fun μ _ => frobSq4_nonneg _
    exact le_trans (mul_nonneg (sub_nonneg.mpr hcH) hS_nn) (hpt x)
  have hfac_nn : 0 ≤ a ^ 4 / κ_sq := div_nonneg (pow_nonneg ha_nn 4) hκ_pos.le
  have hsum : (a ^ 4 / κ_sq) * (c_H - c_eh) *
      (∑ x : Site4D L, ∑ μ : Fin 4, frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ)) ≤
        qgBareAction4D L a κ_sq c_H g := by
    unfold qgBareAction4D
    rw [mul_assoc, Finset.mul_sum]
    exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun x _ => hpt x) hfac_nn
  have hsum_nn : c_eh ≤ c_H → 0 ≤ qgBareAction4D L a κ_sq c_H g := by
    intro hcH
    have hS_tot_nn : 0 ≤ ∑ x : Site4D L, ∑ μ : Fin 4,
        frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ) :=
      Finset.sum_nonneg fun x _ => Finset.sum_nonneg fun μ _ => frobSq4_nonneg _
    exact le_trans (mul_nonneg (mul_nonneg hfac_nn (sub_nonneg.mpr hcH)) hS_tot_nn) hsum
  exact ⟨hpt, hpt_nn, hsum, hsum_nn⟩

/-- **Theorem 1b (Sharp Unimodular Tangent-Space Coercivity Chaining `QGSpectralClosures` `#123`):**
    For any unimodular metric `g ∈ UnimodularMetricSpace4D`, symmetric square root `einv` of
    `g.mat⁻¹`, and symmetric unimodular tangent derivatives `dg` (`∀ μ, tr(g.mat⁻¹ * dg μ) = 0`):
    1. Directly inherits the **sharp `#123` two-sided bound** `-K_MC ≤ -ehDensity4 g.mat⁻¹ dg ≤ 2 K_MC`
       and Herglotz–Maurer–Cartan stabilized coercivity for all `δ_UV > 0`.
    2. Proves the exact Frobenius comparison
       `K_MC ≤ (1 / 4) * tr(g.mat) * (tr(g.mat⁻¹))² * ∑ μ, frobSq4 (g.mat⁻¹ * dg μ)`.
    3. Chains directly into the literal `qgBareAction4D` integrand structure with sharp constant
       `c_sharp := (1 / 4) * tr(g.mat) * (tr(g.mat⁻¹))²`. -/
theorem qgBareAction4D_sharp_unimodular_mc_coercivity
    (g : UnimodularMetricSpace4D) (einv : Matrix (Fin 4) (Fin 4) ℝ)
    (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ)
    (heinv : einv.IsSymm) (hginv_eq : einv * einv = g.mat⁻¹)
    (hdg : ∀ α : Fin 4, (dg α).IsSymm)
    (htr : ∀ μ : Fin 4, Matrix.trace (g.mat⁻¹ * dg μ) = 0) :
    let T : Fin 4 → Fin 4 → Fin 4 → ℝ := fun a b c =>
      ∑ m : Fin 4, ∑ i : Fin 4, ∑ j : Fin 4,
        einv m a * einv i b * einv j c * dg m i j
    let K_MC : ℝ := (1 / 4 : ℝ) * ∑ a : Fin 4, ∑ b : Fin 4, ∑ c : Fin 4, (T a b c) ^ 2
    let c_sharp : ℝ := (1 / 4 : ℝ) * Matrix.trace g.mat * (Matrix.trace g.mat⁻¹) ^ 2
    (-K_MC ≤ -ehDensity4 g.mat⁻¹ dg ∧ -ehDensity4 g.mat⁻¹ dg ≤ 2 * K_MC) ∧
    (∀ δ_UV : ℝ, 0 < δ_UV →
      δ_UV * K_MC ≤ -ehDensity4 g.mat⁻¹ dg + (1 + δ_UV) * K_MC ∧
      -ehDensity4 g.mat⁻¹ dg + (1 + δ_UV) * K_MC ≤ (3 + δ_UV) * K_MC) ∧
    (K_MC ≤ c_sharp * ∑ μ : Fin 4, frobSq4 (g.mat⁻¹ * dg μ)) ∧
    (∀ c_H : ℝ,
      (c_H - c_sharp) * (∑ μ : Fin 4, frobSq4 (g.mat⁻¹ * dg μ)) ≤
        -ehDensity4 g.mat⁻¹ dg + c_H * (∑ μ : Fin 4, frobSq4 (g.mat⁻¹ * dg μ))) ∧
    (∀ c_H : ℝ, c_sharp ≤ c_H →
      0 ≤ -ehDensity4 g.mat⁻¹ dg + c_H * (∑ μ : Fin 4, frobSq4 (g.mat⁻¹ * dg μ))) := by
  intro T K_MC c_sharp
  -- Chain QGSpectralClosures Theorem #123 directly
  have h123 := exact_unimodular_eh_two_sided_coercivity_and_preconditioned_helffer_sjostrand.1
    g.mat⁻¹ einv dg heinv hginv_eq hdg htr
  dsimp only at h123
  obtain ⟨_hid, htwo, hstab⟩ := h123
  -- Prove K_MC ≤ (1/4) * tr(g) * (tr(g⁻¹))² * ∑ μ, frobSq4 (g⁻¹ * dg μ)
  have hfrob_einv : frobSq4 einv = Matrix.trace g.mat⁻¹ := by
    rw [frobSq4_eq_trace_mul_self_of_isSymm heinv, hginv_eq]
  have hfrob_geinv' : frobSq4 (g.mat * einv) = Matrix.trace g.mat := by
    have hsum : frobSq4 (g.mat * einv) =
        Matrix.trace ((g.mat * einv).transpose * (g.mat * einv)) := by
      unfold frobSq4 Matrix.trace Matrix.diag
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Matrix.mul_apply]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [Matrix.transpose_apply]
      ring
    rw [hsum, Matrix.transpose_mul, heinv.eq, g.isSymm.eq]
    rw [Matrix.mul_assoc, ← Matrix.mul_assoc g.mat g.mat einv]
    rw [Matrix.trace_mul_comm einv (g.mat * g.mat * einv)]
    rw [Matrix.mul_assoc, hginv_eq, Matrix.mul_assoc, unimodular_mul_inv g, Matrix.mul_one]
  set M : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ := fun m => einv * dg m * einv
  have hT_rw : ∀ a b c : Fin 4, T a b c = ∑ m : Fin 4, einv m a * M m b c := by
    intro a b c
    dsimp only [T, M]
    refine Finset.sum_congr rfl fun m _ => ?_
    have hMbc : (einv * dg m * einv) b c =
        ∑ i : Fin 4, ∑ j : Fin 4, einv i b * einv j c * dg m i j := by
      rw [Matrix.mul_apply]
      simp_rw [Matrix.mul_apply, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      rw [heinv.apply b i]
      ring
    rw [hMbc, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hM_frob : ∀ m : Fin 4,
      frobSq4 (M m) ≤
        Matrix.trace g.mat * Matrix.trace g.mat⁻¹ * frobSq4 (g.mat⁻¹ * dg m) := by
    intro m
    have hM_fac : M m = (g.mat * einv) * (g.mat⁻¹ * dg m) * einv := by
      dsimp only [M]
      have h1 : (g.mat * einv) * (g.mat⁻¹ * dg m) = einv * dg m := by
        have hcomm_e : einv * g.mat⁻¹ = g.mat⁻¹ * einv := by
          rw [← hginv_eq, Matrix.mul_assoc]
        calc (g.mat * einv) * (g.mat⁻¹ * dg m)
            = g.mat * ((einv * g.mat⁻¹) * dg m) := by simp only [Matrix.mul_assoc]
          _ = (g.mat * g.mat⁻¹) * (einv * dg m) := by
              rw [hcomm_e]; simp only [Matrix.mul_assoc]
          _ = einv * dg m := by rw [unimodular_mul_inv g, Matrix.one_mul]
      rw [h1]
    rw [hM_fac]
    calc frobSq4 ((g.mat * einv) * (g.mat⁻¹ * dg m) * einv)
        ≤ frobSq4 ((g.mat * einv) * (g.mat⁻¹ * dg m)) * frobSq4 einv :=
          frobSq4_mul_le _ _
      _ ≤ (frobSq4 (g.mat * einv) * frobSq4 (g.mat⁻¹ * dg m)) * frobSq4 einv :=
          mul_le_mul_of_nonneg_right (frobSq4_mul_le _ _) (frobSq4_nonneg einv)
      _ = Matrix.trace g.mat * Matrix.trace g.mat⁻¹ * frobSq4 (g.mat⁻¹ * dg m) := by
          rw [hfrob_geinv', hfrob_einv]; ring
  have hK_le : K_MC ≤ c_sharp * ∑ μ : Fin 4, frobSq4 (g.mat⁻¹ * dg μ) := by
    have hcs_T : ∀ a b c : Fin 4,
        (T a b c) ^ 2 ≤ (∑ m : Fin 4, (einv m a) ^ 2) * (∑ m : Fin 4, (M m b c) ^ 2) := by
      intro a b c
      rw [hT_rw a b c]
      exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun m => einv m a) (fun m => M m b c)
    have hsum_T : (∑ a : Fin 4, ∑ b : Fin 4, ∑ c : Fin 4, (T a b c) ^ 2) ≤
        frobSq4 einv * ∑ m : Fin 4, frobSq4 (M m) := by
      calc ∑ a : Fin 4, ∑ b : Fin 4, ∑ c : Fin 4, (T a b c) ^ 2
          ≤ ∑ a : Fin 4, ∑ b : Fin 4, ∑ c : Fin 4,
              (∑ m : Fin 4, (einv m a) ^ 2) * (∑ m : Fin 4, (M m b c) ^ 2) :=
            Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun b _ =>
              Finset.sum_le_sum fun c _ => hcs_T a b c
        _ = (∑ a : Fin 4, ∑ m : Fin 4, (einv m a) ^ 2) *
            (∑ b : Fin 4, ∑ c : Fin 4, ∑ m : Fin 4, (M m b c) ^ 2) := by
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun b _ => ?_
            rw [Finset.mul_sum]
        _ = frobSq4 einv * ∑ m : Fin 4, frobSq4 (M m) := by
            have hA : (∑ a : Fin 4, ∑ m : Fin 4, (einv m a) ^ 2) = frobSq4 einv := by
              rw [Finset.sum_comm]; rfl
            have hB : (∑ b : Fin 4, ∑ c : Fin 4, ∑ m : Fin 4, (M m b c) ^ 2) =
                ∑ m : Fin 4, frobSq4 (M m) := by
              trans ∑ b : Fin 4, ∑ m : Fin 4, ∑ c : Fin 4, (M m b c) ^ 2
              · exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm
              · rw [Finset.sum_comm]; rfl
            rw [hA, hB]
    have htr_inv_nn : 0 ≤ Matrix.trace g.mat⁻¹ := by
      rw [← hfrob_einv]; exact frobSq4_nonneg einv
    have hK_step1 : K_MC ≤ (1 / 4 : ℝ) * (frobSq4 einv * ∑ m : Fin 4, frobSq4 (M m)) :=
      mul_le_mul_of_nonneg_left hsum_T (by norm_num)
    have hM_sum_le : (∑ m : Fin 4, frobSq4 (M m)) ≤
        Matrix.trace g.mat * Matrix.trace g.mat⁻¹ * ∑ m : Fin 4, frobSq4 (g.mat⁻¹ * dg m) := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun m _ => hM_frob m
    have hK_step2 : Matrix.trace g.mat⁻¹ * (∑ m : Fin 4, frobSq4 (M m)) ≤
        Matrix.trace g.mat⁻¹ *
          (Matrix.trace g.mat * Matrix.trace g.mat⁻¹ *
            ∑ m : Fin 4, frobSq4 (g.mat⁻¹ * dg m)) :=
      mul_le_mul_of_nonneg_left hM_sum_le htr_inv_nn
    rw [hfrob_einv] at hK_step1
    have hfinal : K_MC ≤ (1 / 4 : ℝ) * (Matrix.trace g.mat⁻¹ *
        (Matrix.trace g.mat * Matrix.trace g.mat⁻¹ *
          ∑ m : Fin 4, frobSq4 (g.mat⁻¹ * dg m))) := by
      linarith [hK_step1, hK_step2]
    dsimp only [c_sharp]
    linarith [hfinal]
  refine ⟨htwo, hstab, hK_le, ?_, ?_⟩
  · intro c_H
    have hlo : -K_MC ≤ -ehDensity4 g.mat⁻¹ dg := htwo.1
    linarith [hlo, hK_le]
  · intro c_H hcH
    have hlo : -K_MC ≤ -ehDensity4 g.mat⁻¹ dg := htwo.1
    have hS_nn : 0 ≤ ∑ μ : Fin 4, frobSq4 (g.mat⁻¹ * dg μ) :=
      Finset.sum_nonneg fun μ _ => frobSq4_nonneg _
    linarith [hlo, hK_le, mul_nonneg (sub_nonneg.mpr hcH) hS_nn]

/-- Exact vacuum check: `qgBareAction4D` vanishes identically on the flat Euclidean metric. -/
theorem qgBareAction4D_flat_eq_zero (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ) :
    qgBareAction4D L a κ_sq c_H (fun _ => flatUnimodularMetric4D) = 0 := by
  have hderiv : ∀ x μ, latticeMetricDeriv L a (fun _ => flatUnimodularMetric4D) x μ = 0 := by
    intro x μ
    unfold latticeMetricDeriv
    simp [flatUnimodularMetric4D]
  have hchr : ∀ x ρ μ ν,
      christoffel4 flatUnimodularMetric4D.mat⁻¹
        (latticeMetricDeriv L a (fun _ => flatUnimodularMetric4D) x) ρ μ ν = 0 := by
    intro x ρ μ ν
    unfold christoffel4
    simp [hderiv]
  have heh : ∀ x,
      ehDensity4 flatUnimodularMetric4D.mat⁻¹
        (latticeMetricDeriv L a (fun _ => flatUnimodularMetric4D) x) = 0 := by
    intro x
    unfold ehDensity4
    simp [hchr]
  have hfrob : ∀ x μ,
      frobSq4 (flatUnimodularMetric4D.mat⁻¹ *
        latticeMetricDeriv L a (fun _ => flatUnimodularMetric4D) x μ) = 0 := by
    intro x μ
    simp [hderiv, frobSq4]
  unfold qgBareAction4D
  simp [heh, hfrob]

/-! ## Section 2: Exact Block-Spin Schur-Complement Convexity Preservation (Zero Loss) -/

/-- Squared Euclidean norm `∑ i, (v i)²` on a finite-dimensional real coordinate space. -/
def vecNormSq {ι : Type*} [Fintype ι] (v : ι → ℝ) : ℝ :=
  ∑ i : ι, (v i) ^ 2

lemma vecNormSq_nonneg {ι : Type*} [Fintype ι] (v : ι → ℝ) : 0 ≤ vecNormSq v :=
  Finset.sum_nonneg fun i _ => sq_nonneg (v i)

lemma vecNormSq_eq_zero_iff {ι : Type*} [Fintype ι] (v : ι → ℝ) :
    vecNormSq v = 0 ↔ v = 0 := by
  constructor
  · intro h
    funext i
    have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (v j))).mp h
    exact sq_eq_zero_iff.mp (hall i (Finset.mem_univ i))
  · intro h
    subst h
    simp [vecNormSq]

lemma vecNormSq_pos_iff {ι : Type*} [Fintype ι] (v : ι → ℝ) :
    0 < vecNormSq v ↔ v ≠ 0 := by
  rw [lt_iff_le_and_ne]
  exact ⟨fun ⟨_, hne⟩ hv => hne ((vecNormSq_eq_zero_iff v).mpr hv).symm,
    fun hne => ⟨vecNormSq_nonneg v, fun h0 => hne ((vecNormSq_eq_zero_iff v).mp h0.symm)⟩⟩

/-- **Theorem 2 (Exact Block-Spin Schur-Complement Convexity Preservation — Zero Loss):**
    For any finite coarse/fluctuation index sets `ι_c, ι_f` and any symmetric bilinear form `Q`
    on `(ι_c → ℝ) × (ι_f → ℝ)` with coercivity floor `λ_0 > 0`:
    `∀ x y, λ_0 * (vecNormSq x + vecNormSq y) ≤ Q (x, y) (x, y)`:
    1. **Exact Pythagorean / strict minimum identity** for any stationary `y*(x)`:
       `Q (x, y) (x, y) = Q (x, y*(x)) (x, y*(x)) + Q (0, y - y*(x)) (0, y - y*(x))`.
    2. **Zero-loss convexity retention:**
       `λ_0 * vecNormSq x ≤ Q (x, y*(x)) (x, y*(x))` (retains the FULL `λ_0` floor!).
    3. **Strict quantitative minimality:**
       `Q (x, y*(x)) (x, y*(x)) + λ_0 * vecNormSq (y - y*(x)) ≤ Q (x, y) (x, y)` and
       `y ≠ y*(x) → Q (x, y*(x)) (x, y*(x)) < Q (x, y) (x, y)`.
    4. **Uniqueness of the optimal fluctuation minimizer `y*(x)`.**
    5. **Existence & uniqueness:** `∀ x, ∃! y_star, ∀ z, Q (x, y_star) (0, z) = 0`. -/
theorem block_spin_schur_complement_zero_loss_convexity
    {ι_c ι_f : Type*} [Fintype ι_c] [Fintype ι_f] [DecidableEq ι_f]
    (Q : ((ι_c → ℝ) × (ι_f → ℝ)) →ₗ[ℝ] ((ι_c → ℝ) × (ι_f → ℝ)) →ₗ[ℝ] ℝ)
    (lam_0 : ℝ) (hlam_pos : 0 < lam_0)
    (hSymm : ∀ u v, Q u v = Q v u)
    (hCoerc : ∀ (x : ι_c → ℝ) (y : ι_f → ℝ),
      lam_0 * (vecNormSq x + vecNormSq y) ≤ Q (x, y) (x, y)) :
    (∀ (x : ι_c → ℝ) (y_star y : ι_f → ℝ),
      (∀ z : ι_f → ℝ, Q (x, y_star) (0, z) = 0) →
      Q (x, y) (x, y) = Q (x, y_star) (x, y_star) + Q (0, y - y_star) (0, y - y_star)) ∧
    (∀ (x : ι_c → ℝ) (y_star : ι_f → ℝ),
      (∀ z : ι_f → ℝ, Q (x, y_star) (0, z) = 0) →
      lam_0 * vecNormSq x ≤ Q (x, y_star) (x, y_star)) ∧
    (∀ (x : ι_c → ℝ) (y_star y : ι_f → ℝ),
      (∀ z : ι_f → ℝ, Q (x, y_star) (0, z) = 0) →
      Q (x, y_star) (x, y_star) + lam_0 * vecNormSq (y - y_star) ≤ Q (x, y) (x, y) ∧
      (y ≠ y_star → Q (x, y_star) (x, y_star) < Q (x, y) (x, y))) ∧
    (∀ (x : ι_c → ℝ) (y₁ y₂ : ι_f → ℝ),
      (∀ z : ι_f → ℝ, Q (x, y₁) (0, z) = 0) →
      (∀ z : ι_f → ℝ, Q (x, y₂) (0, z) = 0) →
      y₁ = y₂) ∧
    (∀ x : ι_c → ℝ, ∃! y_star : ι_f → ℝ, ∀ z : ι_f → ℝ, Q (x, y_star) (0, z) = 0) := by
  have hPyth : ∀ (x : ι_c → ℝ) (y_star y : ι_f → ℝ),
      (∀ z : ι_f → ℝ, Q (x, y_star) (0, z) = 0) →
      Q (x, y) (x, y) = Q (x, y_star) (x, y_star) + Q (0, y - y_star) (0, y - y_star) := by
    intro x y_star y hstat
    have hsplit : (x, y) = (x, y_star) + (0, y - y_star) := by
      ext i <;> simp
    rw [hsplit, map_add Q, LinearMap.add_apply, map_add, map_add]
    rw [hstat (y - y_star), hSymm (0, y - y_star) (x, y_star), hstat (y - y_star)]
    ring
  have hZeroLoss : ∀ (x : ι_c → ℝ) (y_star : ι_f → ℝ),
      (∀ z : ι_f → ℝ, Q (x, y_star) (0, z) = 0) →
      lam_0 * vecNormSq x ≤ Q (x, y_star) (x, y_star) := by
    intro x y_star _hstat
    have h1 := hCoerc x y_star
    have h2 : 0 ≤ lam_0 * vecNormSq y_star := mul_nonneg hlam_pos.le (vecNormSq_nonneg y_star)
    linarith
  have hStrict : ∀ (x : ι_c → ℝ) (y_star y : ι_f → ℝ),
      (∀ z : ι_f → ℝ, Q (x, y_star) (0, z) = 0) →
      Q (x, y_star) (x, y_star) + lam_0 * vecNormSq (y - y_star) ≤ Q (x, y) (x, y) ∧
      (y ≠ y_star → Q (x, y_star) (x, y_star) < Q (x, y) (x, y)) := by
    intro x y_star y hstat
    have hp := hPyth x y_star y hstat
    have hc : lam_0 * vecNormSq (y - y_star) ≤ Q (0, y - y_star) (0, y - y_star) := by
      simpa [vecNormSq] using hCoerc 0 (y - y_star)
    refine ⟨by linarith, fun hne => ?_⟩
    have hsub_ne : y - y_star ≠ 0 := sub_ne_zero.mpr hne
    have hpos : 0 < lam_0 * vecNormSq (y - y_star) :=
      mul_pos hlam_pos ((vecNormSq_pos_iff (y - y_star)).mpr hsub_ne)
    linarith
  have hUniq : ∀ (x : ι_c → ℝ) (y₁ y₂ : ι_f → ℝ),
      (∀ z : ι_f → ℝ, Q (x, y₁) (0, z) = 0) →
      (∀ z : ι_f → ℝ, Q (x, y₂) (0, z) = 0) →
      y₁ = y₂ := by
    intro x y₁ y₂ h1 h2
    have hdiff_eq : (0, y₁ - y₂) = (x, y₁) - (x, y₂) := by
      ext i <;> simp
    have hQ0 : Q (0, y₁ - y₂) (0, y₁ - y₂) = 0 := by
      rw [hdiff_eq, map_sub Q, LinearMap.sub_apply]
      rw [← hdiff_eq, h1 (y₁ - y₂), h2 (y₁ - y₂)]
      ring
    have hc : lam_0 * vecNormSq (y₁ - y₂) ≤ 0 := by
      have h0c := hCoerc 0 (y₁ - y₂)
      have hzn : vecNormSq (0 : ι_c → ℝ) = 0 := by simp [vecNormSq]
      rw [hzn, zero_add, hQ0] at h0c
      exact h0c
    have h0 : vecNormSq (y₁ - y₂) = 0 :=
      le_antisymm (nonpos_of_mul_nonpos_right hc hlam_pos) (vecNormSq_nonneg _)
    exact sub_eq_zero.mp ((vecNormSq_eq_zero_iff (y₁ - y₂)).mp h0)
  have hExistUniq : ∀ x : ι_c → ℝ,
      ∃! y_star : ι_f → ℝ, ∀ z : ι_f → ℝ, Q (x, y_star) (0, z) = 0 := by
    -- Linear operator L : (ι_f → ℝ) →ₗ[ℝ] (ι_f → ℝ), (L y) j = Q (0, y) (0, e_j)
    let L : (ι_f → ℝ) →ₗ[ℝ] (ι_f → ℝ) :=
      { toFun := fun y j => Q (0, y) (0, Pi.single j 1)
        map_add' := fun y₁ y₂ => by
          ext j
          have : ((0 : ι_c → ℝ), y₁ + y₂) = (0, y₁) + (0, y₂) := by ext i <;> simp
          rw [this, map_add, LinearMap.add_apply]; rfl
        map_smul' := fun c y => by
          ext j
          have : ((0 : ι_c → ℝ), c • y) = c • (0, y) := by ext i <;> simp
          rw [this, map_smul, LinearMap.smul_apply]; rfl }
    have hL_eval : ∀ y z : ι_f → ℝ, Q (0, y) (0, z) = ∑ j : ι_f, z j * L y j := by
      intro y z
      have hz : ((0 : ι_c → ℝ), z) = ∑ j : ι_f, z j • ((0 : ι_c → ℝ), Pi.single j 1) := by
        apply Prod.ext
        · simp [Prod.fst_sum]
        · funext i
          simp [Prod.snd_sum, Finset.sum_apply, Pi.single_apply]
      rw [hz, map_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [map_smul, smul_eq_mul]
      rfl
    have hL_inj : Function.Injective L := by
      rw [injective_iff_map_eq_zero]
      intro y hy
      have hQ0 : Q (0, y) (0, y) = 0 := by rw [hL_eval y y, hy]; simp
      have hc : lam_0 * vecNormSq y ≤ 0 := by
        have h0c := hCoerc 0 y
        have hzn : vecNormSq (0 : ι_c → ℝ) = 0 := by simp [vecNormSq]
        rw [hzn, zero_add, hQ0] at h0c
        exact h0c
      exact (vecNormSq_eq_zero_iff y).mp
        (le_antisymm (nonpos_of_mul_nonpos_right hc hlam_pos) (vecNormSq_nonneg y))
    have hL_surj : Function.Surjective L :=
      LinearMap.injective_iff_surjective.mp hL_inj
    intro x
    obtain ⟨y_star, hy_star⟩ := hL_surj (fun j => -Q (x, 0) (0, Pi.single j 1))
    have hstat : ∀ z : ι_f → ℝ, Q (x, y_star) (0, z) = 0 := by
      intro z
      have hxsplit : (x, y_star) = (x, 0) + (0, y_star) := by ext i <;> simp
      have hz : ((0 : ι_c → ℝ), z) = ∑ j : ι_f, z j • ((0 : ι_c → ℝ), Pi.single j 1) := by
        apply Prod.ext
        · simp [Prod.fst_sum]
        · funext i
          simp [Prod.snd_sum, Finset.sum_apply, Pi.single_apply]
      rw [hxsplit, map_add Q, LinearMap.add_apply, hL_eval y_star z, hy_star]
      conv_lhs => rw [hz, map_sum]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_eq_zero fun j _ => ?_
      rw [map_smul, smul_eq_mul]
      dsimp only
      ring
    exact ⟨y_star, hstat, fun y' hy' => hUniq x y' y_star hy' hstat⟩
  exact ⟨hPyth, hZeroLoss, hStrict, hUniq, hExistUniq⟩

/-- **Corollary 2b (Reduced Schur-Complement Coarse Form is Symmetric, Bilinear & `λ_0`-Coercive):**
    The Schur-complement map `x ↦ y*(x)` is linear, and the effective coarse Hessian
    `Q_schur x x' := Q (x, y*(x)) (x', y*(x'))` is a symmetric bilinear form on `ι_c → ℝ`
    preserving the FULL `λ_0` convexity floor (`λ_0 * vecNormSq x ≤ Q_schur x x`). -/
theorem schur_complement_coarse_form_coercive
    {ι_c ι_f : Type*} [Fintype ι_c] [Fintype ι_f] [DecidableEq ι_f]
    (Q : ((ι_c → ℝ) × (ι_f → ℝ)) →ₗ[ℝ] ((ι_c → ℝ) × (ι_f → ℝ)) →ₗ[ℝ] ℝ)
    (lam_0 : ℝ) (hlam_pos : 0 < lam_0)
    (hSymm : ∀ u v, Q u v = Q v u)
    (hCoerc : ∀ (x : ι_c → ℝ) (y : ι_f → ℝ),
      lam_0 * (vecNormSq x + vecNormSq y) ≤ Q (x, y) (x, y)) :
    ∃ (y_opt : (ι_c → ℝ) →ₗ[ℝ] (ι_f → ℝ))
      (Q_schur : (ι_c → ℝ) →ₗ[ℝ] (ι_c → ℝ) →ₗ[ℝ] ℝ),
      (∀ x z, Q (x, y_opt x) (0, z) = 0) ∧
      (∀ x x', Q_schur x x' = Q (x, y_opt x) (x', y_opt x')) ∧
      (∀ x x', Q_schur x x' = Q_schur x' x) ∧
      (∀ x, lam_0 * vecNormSq x ≤ Q_schur x x) := by
  obtain ⟨_hPyth, hZeroLoss, _hStrict, hUniq, hExistUniq⟩ :=
    block_spin_schur_complement_zero_loss_convexity Q lam_0 hlam_pos hSymm hCoerc
  let yf : (ι_c → ℝ) → (ι_f → ℝ) := fun x => (hExistUniq x).choose
  have hyf : ∀ x z, Q (x, yf x) (0, z) = 0 := fun x => (hExistUniq x).choose_spec.1
  let y_opt : (ι_c → ℝ) →ₗ[ℝ] (ι_f → ℝ) :=
    { toFun := yf
      map_add' := fun x₁ x₂ => hUniq (x₁ + x₂) (yf (x₁ + x₂)) (yf x₁ + yf x₂) (hyf (x₁ + x₂))
        (fun z => by
          have : (x₁ + x₂, yf x₁ + yf x₂) = (x₁, yf x₁) + (x₂, yf x₂) := by ext i <;> simp
          rw [this, map_add, LinearMap.add_apply, hyf x₁ z, hyf x₂ z, add_zero])
      map_smul' := fun c x => hUniq (c • x) (yf (c • x)) (c • yf x) (hyf (c • x))
        (fun z => by
          have : (c • x, c • yf x) = c • (x, yf x) := by ext i <;> simp
          rw [this, map_smul, LinearMap.smul_apply, hyf x z, smul_zero]) }
  let embed : (ι_c → ℝ) →ₗ[ℝ] ((ι_c → ℝ) × (ι_f → ℝ)) := LinearMap.id.prod y_opt
  let Q_schur : (ι_c → ℝ) →ₗ[ℝ] (ι_c → ℝ) →ₗ[ℝ] ℝ :=
    { toFun := fun x => (Q (embed x)).comp embed
      map_add' := fun x₁ x₂ => by
        ext x'
        change Q (embed (x₁ + x₂)) (embed x') = Q (embed x₁) (embed x') + Q (embed x₂) (embed x')
        rw [map_add embed, map_add Q, LinearMap.add_apply]
      map_smul' := fun c x => by
        ext x'
        change Q (embed (c • x)) (embed x') = c • Q (embed x) (embed x')
        rw [map_smul embed, map_smul Q, LinearMap.smul_apply] }
  exact ⟨y_opt, Q_schur, hyf, fun _ _ => rfl,
    fun x x' => hSymm (embed x) (embed x'),
    fun x => hZeroLoss x (y_opt x) (hyf x)⟩

/-! ## Section 3: Exact Non-Gaussian Quartic Cumulant Theorem (`S_4^conn ≠ 0` on Literal `∫`) -/

/-- Unnormalized 1D quartic Boltzmann weight `w_{a,ε}(x) = exp(-a x² - ε x⁴)`. -/
noncomputable def quarticWeight (a ε x : ℝ) : ℝ :=
  Real.exp (-a * x ^ 2 - ε * x ^ 4)

/-- Literal `MeasureTheory.integral` partition function `Z_{a,ε} = ∫ x : ℝ, exp(-a x² - ε x⁴)`. -/
noncomputable def quarticPartition (a ε : ℝ) : ℝ :=
  ∫ x : ℝ, quarticWeight a ε x

/-- Literal `MeasureTheory.integral` Boltzmann expectation `E_{a,ε}[f]`. -/
noncomputable def quarticExpect (a ε : ℝ) (f : ℝ → ℝ) : ℝ :=
  (∫ x : ℝ, f x * quarticWeight a ε x) / quarticPartition a ε

/-- Connected 4-point cumulant `κ_4(a, ε) := E_{a,ε}[x⁴] - 3 * (E_{a,ε}[x²])²`. -/
noncomputable def quarticCumulant4 (a ε : ℝ) : ℝ :=
  quarticExpect a ε (fun x => x ^ 4) - 3 * (quarticExpect a ε (fun x => x ^ 2)) ^ 2

lemma quarticWeight_pos (a ε x : ℝ) : 0 < quarticWeight a ε x := Real.exp_pos _

lemma quarticWeight_continuous (a ε : ℝ) : Continuous (quarticWeight a ε) :=
  Real.continuous_exp.comp
    ((continuous_const.mul (continuous_pow 2)).sub (continuous_const.mul (continuous_pow 4)))

/-- For any `a : ℝ`, `ε > 0`, and `b : ℝ`, `exp(-a x² - ε x⁴) ≤ exp(C) * exp(-b x²)` everywhere. -/
lemma quarticWeight_le_gaussian_dom (a ε b : ℝ) (hε : 0 < ε) :
    ∃ C : ℝ, ∀ x : ℝ, quarticWeight a ε x ≤ C * Real.exp (-b * x ^ 2) := by
  refine ⟨Real.exp ((b - a) ^ 2 / (4 * ε)), fun x => ?_⟩
  unfold quarticWeight
  rw [← Real.exp_add]
  apply Real.exp_le_exp.mpr
  have hsq : 0 ≤ (2 * ε * x ^ 2 - (b - a)) ^ 2 := sq_nonneg _
  have hdiv : 0 ≤ (2 * ε * x ^ 2 - (b - a)) ^ 2 / (4 * ε) := div_nonneg hsq (by positivity)
  have hid : (b - a) ^ 2 / (4 * ε) + -b * x ^ 2 - (-a * x ^ 2 - ε * x ^ 4) =
      (2 * ε * x ^ 2 - (b - a)) ^ 2 / (4 * ε) := by
    field_simp [hε.ne']
    ring
  linarith

/-- Any polynomial moment `x^k * exp(-c * x²)` (`c > 0`, `k : ℕ`) is integrable on `ℝ`. -/
lemma integrable_pow_mul_exp_neg_sq (c : ℝ) (hc : 0 < c) (k : ℕ) :
    Integrable (fun x : ℝ => x ^ k * Real.exp (-c * x ^ 2)) := by
  -- Use |x|^k ≤ k! * exp(|x|) ≤ k! * exp(1/(2c)) * exp((c/2) * x²)
  have hcont : Continuous (fun x : ℝ => x ^ k * Real.exp (-c * x ^ 2)) :=
    (continuous_pow k).mul (Real.continuous_exp.comp (continuous_const.mul (continuous_pow 2)))
  have hdom : Integrable (fun x : ℝ =>
      (k.factorial : ℝ) * Real.exp (1 / (2 * c)) * Real.exp (-(c / 2) * x ^ 2)) :=
    (integrable_exp_neg_mul_sq (by linarith : 0 < c / 2)).const_mul _
  refine hdom.mono' hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_mul, abs_pow, abs_of_pos (Real.exp_pos _)]
  have hpow : |x| ^ k ≤ (k.factorial : ℝ) * Real.exp |x| := by
    have h1 : |x| ^ k / (k.factorial : ℝ) ≤ Real.exp |x| :=
      Real.pow_div_factorial_le_exp |x| (abs_nonneg x) k
    have hfac : (0 : ℝ) < (k.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos k
    exact (div_le_iff₀ hfac).mp h1 |>.trans_eq (mul_comm _ _)
  have hexp_dom : Real.exp |x| ≤ Real.exp (1 / (2 * c)) * Real.exp ((c / 2) * x ^ 2) := by
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have hsq : 0 ≤ (c * |x| - 1) ^ 2 := sq_nonneg _
    have hdiv : 0 ≤ (c * |x| - 1) ^ 2 / (2 * c) := div_nonneg hsq (by positivity)
    have hax : |x| ^ 2 = x ^ 2 := sq_abs x
    have hid : 1 / (2 * c) + c / 2 * x ^ 2 - |x| = (c * |x| - 1) ^ 2 / (2 * c) := by
      rw [← hax]; field_simp [hc.ne']; ring
    linarith
  calc |x| ^ k * Real.exp (-c * x ^ 2)
      ≤ ((k.factorial : ℝ) * Real.exp |x|) * Real.exp (-c * x ^ 2) :=
        mul_le_mul_of_nonneg_right hpow (Real.exp_pos _).le
    _ ≤ ((k.factorial : ℝ) * (Real.exp (1 / (2 * c)) * Real.exp ((c / 2) * x ^ 2))) *
          Real.exp (-c * x ^ 2) :=
        mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hexp_dom (Nat.cast_nonneg _)) (Real.exp_pos _).le
    _ = (k.factorial : ℝ) * Real.exp (1 / (2 * c)) *
          (Real.exp ((c / 2) * x ^ 2) * Real.exp (-c * x ^ 2)) := by ring
    _ = (k.factorial : ℝ) * Real.exp (1 / (2 * c)) * Real.exp (-(c / 2) * x ^ 2) := by
        rw [← Real.exp_add]; ring_nf

/-- Any polynomial moment `x^k * exp(-a x² - ε x⁴)` is integrable on `ℝ` for ALL `a : ℝ`, `ε > 0`. -/
lemma integrable_pow_mul_quarticWeight (a ε : ℝ) (hε : 0 < ε) (k : ℕ) :
    Integrable (fun x : ℝ => x ^ k * quarticWeight a ε x) := by
  obtain ⟨C, hC⟩ := quarticWeight_le_gaussian_dom a ε 1 hε
  have hcont : Continuous (fun x : ℝ => x ^ k * quarticWeight a ε x) :=
    (continuous_pow k).mul (quarticWeight_continuous a ε)
  have hdom : Integrable (fun x : ℝ => C * (|x| ^ k * Real.exp (-1 * x ^ 2))) :=
    (((integrable_pow_mul_exp_neg_sq 1 zero_lt_one k).norm).const_mul C).congr
      (Filter.Eventually.of_forall fun x => by
        simp [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)])
  refine hdom.mono' hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_mul, abs_pow, abs_of_pos (quarticWeight_pos a ε x)]
  calc |x| ^ k * quarticWeight a ε x
      ≤ |x| ^ k * (C * Real.exp (-1 * x ^ 2)) :=
        mul_le_mul_of_nonneg_left (hC x) (pow_nonneg (abs_nonneg x) k)
    _ = C * (|x| ^ k * Real.exp (-1 * x ^ 2)) := by ring

lemma quarticWeight_integrable (a ε : ℝ) (hε : 0 < ε) : Integrable (quarticWeight a ε) := by
  simpa using integrable_pow_mul_quarticWeight a ε hε 0

lemma quarticPartition_pos_of_pos (a ε : ℝ) (hε : 0 < ε) : 0 < quarticPartition a ε := by
  unfold quarticPartition
  exact integral_pos_of_integrable_nonneg_ne_zero (quarticWeight_continuous a ε)
    (quarticWeight_integrable a ε hε) (fun x => (quarticWeight_pos a ε x).le)
    (ne_of_gt (quarticWeight_pos a ε 0))

/-- Exact Gaussian integration-by-parts recursion:
    `∫ x^(k+2) exp(-a x²) = ((k + 1) / (2 a)) * ∫ x^k exp(-a x²)` for all `a > 0`. -/
lemma gaussian_moment_recurrence (a : ℝ) (ha : 0 < a) (k : ℕ) :
    (∫ x : ℝ, x ^ (k + 2) * Real.exp (-a * x ^ 2)) =
      ((k + 1 : ℝ) / (2 * a)) * ∫ x : ℝ, x ^ k * Real.exp (-a * x ^ 2) := by
  set f : ℝ → ℝ := fun x => x ^ (k + 1) * Real.exp (-a * x ^ 2)
  set f' : ℝ → ℝ := fun x =>
    ((k + 1 : ℝ) * x ^ k - 2 * a * x ^ (k + 2)) * Real.exp (-a * x ^ 2)
  have hderiv : ∀ x : ℝ, HasDerivAt f (f' x) x := by
    intro x
    have h1 : HasDerivAt (fun t : ℝ => t ^ (k + 1)) ((k + 1 : ℝ) * x ^ k) x := by
      simpa using hasDerivAt_pow (k + 1) x
    have h2 : HasDerivAt (fun t : ℝ => Real.exp (-a * t ^ 2))
        (Real.exp (-a * x ^ 2) * (-2 * a * x)) x := by
      have hp : HasDerivAt (fun t : ℝ => -a * t ^ 2) (-2 * a * x) x := by
        simpa [mul_assoc, mul_comm, mul_left_comm] using (hasDerivAt_pow 2 x).const_mul (-a)
      exact hp.exp
    convert h1.mul h2 using 1
    dsimp only [f']
    ring
  have hint_k : Integrable (fun x : ℝ => x ^ k * Real.exp (-a * x ^ 2)) :=
    integrable_pow_mul_exp_neg_sq a ha k
  have hint_k2 : Integrable (fun x : ℝ => x ^ (k + 2) * Real.exp (-a * x ^ 2)) :=
    integrable_pow_mul_exp_neg_sq a ha (k + 2)
  have hint_f' : Integrable f' := by
    have heq : f' = fun x =>
        (k + 1 : ℝ) * (x ^ k * Real.exp (-a * x ^ 2)) -
        (2 * a) * (x ^ (k + 2) * Real.exp (-a * x ^ 2)) := by
      ext x; dsimp only [f']; ring
    rw [heq]
    exact (hint_k.const_mul (k + 1 : ℝ)).sub (hint_k2.const_mul (2 * a))
  have htend_top : Tendsto f atTop (nhds 0) := by
    have hdom : Tendsto (fun x : ℝ =>
        ((k + 1).factorial : ℝ) * Real.exp (1 / (2 * a)) * Real.exp (-(a / 2) * x ^ 2))
        atTop (nhds 0) := by
      have h1 : Tendsto (fun x : ℝ => -(a / 2) * x ^ 2) atTop atBot := by
        have hx2 : Tendsto (fun x : ℝ => x ^ 2) atTop atTop :=
          Filter.tendsto_pow_atTop (by norm_num : 2 ≠ 0)
        exact Tendsto.const_mul_atTop_of_neg (by linarith : -(a / 2) < 0) hx2
      simpa using (Real.tendsto_exp_atBot.comp h1).const_mul
        (((k + 1).factorial : ℝ) * Real.exp (1 / (2 * a)))
    refine squeeze_zero_norm' (Filter.Eventually.of_forall fun x => ?_) hdom
    rw [Real.norm_eq_abs, abs_mul, abs_pow, abs_of_pos (Real.exp_pos _)]
    have hpow : |x| ^ (k + 1) ≤ ((k + 1).factorial : ℝ) * Real.exp |x| := by
      have h1 : |x| ^ (k + 1) / ((k + 1).factorial : ℝ) ≤ Real.exp |x| :=
        Real.pow_div_factorial_le_exp |x| (abs_nonneg x) (k + 1)
      have hfac : (0 : ℝ) < ((k + 1).factorial : ℝ) := by exact_mod_cast Nat.factorial_pos (k + 1)
      exact (div_le_iff₀ hfac).mp h1 |>.trans_eq (mul_comm _ _)
    have hexp_dom : Real.exp |x| ≤ Real.exp (1 / (2 * a)) * Real.exp ((a / 2) * x ^ 2) := by
      rw [← Real.exp_add]
      apply Real.exp_le_exp.mpr
      have hdiv : 0 ≤ (a * |x| - 1) ^ 2 / (2 * a) := div_nonneg (sq_nonneg _) (by positivity)
      have hid : 1 / (2 * a) + a / 2 * x ^ 2 - |x| = (a * |x| - 1) ^ 2 / (2 * a) := by
        rw [← sq_abs x]; field_simp [ha.ne']; ring
      linarith
    calc |x| ^ (k + 1) * Real.exp (-a * x ^ 2)
        ≤ (((k + 1).factorial : ℝ) * (Real.exp (1 / (2 * a)) * Real.exp ((a / 2) * x ^ 2))) *
            Real.exp (-a * x ^ 2) :=
          mul_le_mul_of_nonneg_right
            (le_trans hpow (mul_le_mul_of_nonneg_left hexp_dom (Nat.cast_nonneg _)))
            (Real.exp_pos _).le
      _ = ((k + 1).factorial : ℝ) * Real.exp (1 / (2 * a)) *
            (Real.exp ((a / 2) * x ^ 2) * Real.exp (-a * x ^ 2)) := by ring
      _ = ((k + 1).factorial : ℝ) * Real.exp (1 / (2 * a)) * Real.exp (-(a / 2) * x ^ 2) := by
          rw [← Real.exp_add]; ring_nf
  have htend_bot : Tendsto f atBot (nhds 0) := by
    have hcomp : Tendsto (fun x : ℝ => f (-x)) atTop (nhds 0) := by
      have heq : (fun x : ℝ => f (-x)) = fun x : ℝ => (-1 : ℝ) ^ (k + 1) * f x := by
        ext x; dsimp only [f]; rw [neg_eq_neg_one_mul, mul_pow]; ring
      rw [heq]
      simpa using htend_top.const_mul ((-1 : ℝ) ^ (k + 1))
    simpa only [Function.comp_def, neg_neg] using hcomp.comp tendsto_neg_atBot_atTop
  have hzero : (∫ x : ℝ, f' x) = 0 := by
    have h := integral_of_hasDerivAt_of_tendsto hderiv hint_f' htend_bot htend_top
    simpa using h
  have hsplit : (∫ x : ℝ, f' x) =
      (k + 1 : ℝ) * (∫ x : ℝ, x ^ k * Real.exp (-a * x ^ 2)) -
      (2 * a) * (∫ x : ℝ, x ^ (k + 2) * Real.exp (-a * x ^ 2)) := by
    have heq : f' = fun x =>
        (k + 1 : ℝ) * (x ^ k * Real.exp (-a * x ^ 2)) -
        (2 * a) * (x ^ (k + 2) * Real.exp (-a * x ^ 2)) := by
      ext x; dsimp only [f']; ring
    rw [heq, integral_sub (hint_k.const_mul (k + 1 : ℝ)) (hint_k2.const_mul (2 * a)),
      integral_const_mul, integral_const_mul]
  have h2a_ne : (2 * a : ℝ) ≠ 0 := by linarith
  have hmul : (2 * a) * (∫ x : ℝ, x ^ (k + 2) * Real.exp (-a * x ^ 2)) =
      (k + 1 : ℝ) * (∫ x : ℝ, x ^ k * Real.exp (-a * x ^ 2)) := by
    rw [hsplit] at hzero; linarith
  calc (∫ x : ℝ, x ^ (k + 2) * Real.exp (-a * x ^ 2))
      = ((2 * a) * (∫ x : ℝ, x ^ (k + 2) * Real.exp (-a * x ^ 2))) / (2 * a) := by
        rw [mul_div_cancel_left₀ _ h2a_ne]
    _ = ((k + 1 : ℝ) * (∫ x : ℝ, x ^ k * Real.exp (-a * x ^ 2))) / (2 * a) := by rw [hmul]
    _ = ((k + 1 : ℝ) / (2 * a)) * ∫ x : ℝ, x ^ k * Real.exp (-a * x ^ 2) := by ring

/-- **Theorem 3a (Exact Gaussian Null Control on Literal `MeasureTheory.integral`):**
    For `ε = 0` and every `a > 0`, the connected 4-point cumulant vanishes identically:
    `E[x²] = 1 / (2 a)`, `E[x⁴] = 3 / (4 a²)`, and `κ_4(a, 0) = 0` (Wick's theorem holds). -/
theorem gaussian_quartic_cumulant_eq_zero (a : ℝ) (ha : 0 < a) :
    0 < quarticPartition a 0 ∧
    quarticExpect a 0 (fun x => x ^ 2) = 1 / (2 * a) ∧
    quarticExpect a 0 (fun x => x ^ 4) = 3 / (4 * a ^ 2) ∧
    quarticCumulant4 a 0 = 0 := by
  have hw_eq : quarticWeight a 0 = fun x : ℝ => Real.exp (-a * x ^ 2) := by
    ext x; unfold quarticWeight; simp
  have hZ_pos : 0 < quarticPartition a 0 := by
    unfold quarticPartition
    rw [hw_eq, integral_gaussian a]
    exact Real.sqrt_pos.mpr (div_pos Real.pi_pos ha)
  have hZ_ne : quarticPartition a 0 ≠ 0 := hZ_pos.ne'
  have h2 : quarticExpect a 0 (fun x => x ^ 2) = 1 / (2 * a) := by
    unfold quarticExpect quarticPartition
    rw [hw_eq]
    have hrec := gaussian_moment_recurrence a ha 0
    simp only [pow_zero, one_mul, Nat.cast_zero, zero_add] at hrec
    rw [hrec, mul_div_cancel_right₀]
    rw [← hw_eq]; exact hZ_ne
  have h4 : quarticExpect a 0 (fun x => x ^ 4) = 3 / (4 * a ^ 2) := by
    unfold quarticExpect quarticPartition
    rw [hw_eq]
    have hrec2 := gaussian_moment_recurrence a ha 2
    have hrec0 := gaussian_moment_recurrence a ha 0
    simp only [pow_zero, one_mul, Nat.cast_zero, zero_add] at hrec0
    have h4eq : (∫ x : ℝ, x ^ 4 * Real.exp (-a * x ^ 2)) =
        (3 / (4 * a ^ 2)) * ∫ x : ℝ, Real.exp (-a * x ^ 2) := by
      have : ((2 : ℕ) + 1 : ℝ) / (2 * a) * (1 / (2 * a)) = 3 / (4 * a ^ 2) := by
        field_simp [ha.ne']; ring
      rw [show (4 : ℕ) = 2 + 2 from rfl, hrec2, hrec0, ← mul_assoc, this]
    rw [h4eq, mul_div_cancel_right₀]
    rw [← hw_eq]; exact hZ_ne
  have hκ : quarticCumulant4 a 0 = 0 := by
    unfold quarticCumulant4
    rw [h4, h2]
    field_simp [ha.ne']
    ring
  exact ⟨hZ_pos, h2, h4, hκ⟩

/-- **Theorem 3b (Exact Non-Gaussian Quartic Cumulant Theorem — `S_4^conn ≠ 0` on Literal `∫`):**
    For **EVERY** quadratic parameter `a : ℝ` (including the double-well regime `a ≤ 0`!) and
    **EVERY** quartic coupling `ε > 0`, the literal Boltzmann expectation
    `E_{a,ε}[f] = (∫ x : ℝ, f x * exp(-a x² - ε x⁴)) / (∫ x : ℝ, exp(-a x² - ε x⁴))`
    satisfies `κ_4(a, ε) := E_{a,ε}[x⁴] - 3 * (E_{a,ε}[x²])² < 0`, hence **`κ_4(a, ε) ≠ 0`**,
    unconditionally breaking Wick's theorem!

    *Proof:* Match a Gaussian density `p_ν(x) = Z_G⁻¹ exp(-α x²)` to the exact 2nd moment
    `E_ν[x²] = E_μ[x²]` (`α := 1 / (2 E_μ[x²]) > 0`). Then `κ_4(a, ε) = ∫ x⁴ (p_μ - p_ν) dx`.
    Since `log(p_μ(x) / p_ν(x)) = q(x²) := c + (α - a) x² - ε x⁴` is strictly concave in `u = x²`:
    - `q` cannot satisfy `q ≤ 0` everywhere (otherwise `p_μ ≤ p_ν` and `∫ (p_μ - p_ν) = 0` force
      `p_μ ≡ p_ν`, contradicting `ε > 0`).
    - Thus `q(u) = -ε (u - r₁)(u - r₂)` has two distinct real roots `r₁ < r₂`, and pointwise
      `(x² - r₁)(x² - r₂) * (p_μ(x) - p_ν(x)) = -ε⁻¹ * p_ν(x) * q(x²) * (exp(q(x²)) - 1) ≤ 0`
      with strict inequality away from `x² ∈ {r₁, r₂}`.
    - Integrating over `ℝ` and using `∫ (p_μ - p_ν) = 0` and `∫ x² (p_μ - p_ν) = 0` yields
      `κ_4(a, ε) = ∫ (x² - r₁)(x² - r₂)(p_μ - p_ν) dx < 0`. -/
theorem quartic_nongaussian_cumulant_neg_and_ne_zero (a ε : ℝ) (hε : 0 < ε) :
    0 < quarticPartition a ε ∧
    0 < quarticExpect a ε (fun x => x ^ 2) ∧
    quarticCumulant4 a ε < 0 ∧
    quarticCumulant4 a ε ≠ 0 := by
  have hZ_pos : 0 < quarticPartition a ε := quarticPartition_pos_of_pos a ε hε
  have hZ_ne : quarticPartition a ε ≠ 0 := hZ_pos.ne'
  have hint_0 : Integrable (quarticWeight a ε) := quarticWeight_integrable a ε hε
  have hint_2 : Integrable (fun x : ℝ => x ^ 2 * quarticWeight a ε x) :=
    integrable_pow_mul_quarticWeight a ε hε 2
  have hint_4 : Integrable (fun x : ℝ => x ^ 4 * quarticWeight a ε x) :=
    integrable_pow_mul_quarticWeight a ε hε 4
  have hm2_pos : 0 < quarticExpect a ε (fun x => x ^ 2) := by
    unfold quarticExpect
    apply div_pos _ hZ_pos
    exact integral_pos_of_integrable_nonneg_ne_zero
      ((continuous_pow 2).mul (quarticWeight_continuous a ε)) hint_2
      (fun x => mul_nonneg (sq_nonneg x) (quarticWeight_pos a ε x).le)
      (ne_of_gt (mul_pos (by norm_num : (0 : ℝ) < (1 : ℝ) ^ 2) (quarticWeight_pos a ε 1)))
  set m2 : ℝ := quarticExpect a ε (fun x => x ^ 2)
  set α : ℝ := 1 / (2 * m2)
  have hα_pos : 0 < α := by positivity
  obtain ⟨hZG_pos, hG2, hG4, _hGκ⟩ := gaussian_quartic_cumulant_eq_zero α hα_pos
  have hZG_ne : quarticPartition α 0 ≠ 0 := hZG_pos.ne'
  have hG2_eq : quarticExpect α 0 (fun x => x ^ 2) = m2 := by
    rw [hG2]; dsimp only [α]; field_simp [hm2_pos.ne']
  have hG4_eq : quarticExpect α 0 (fun x => x ^ 4) = 3 * m2 ^ 2 := by
    rw [hG4]; dsimp only [α]; field_simp [hm2_pos.ne']; ring
  -- Normalized densities pμ, pν
  set pμ : ℝ → ℝ := fun x => quarticWeight a ε x / quarticPartition a ε
  set pν : ℝ → ℝ := fun x => quarticWeight α 0 x / quarticPartition α 0
  have hpμ_cont : Continuous pμ := (quarticWeight_continuous a ε).div_const _
  have hpν_cont : Continuous pν := (quarticWeight_continuous α 0).div_const _
  have hpν_pos : ∀ x : ℝ, 0 < pν x := fun x => div_pos (quarticWeight_pos α 0 x) hZG_pos
  have hpμ_int0 : Integrable pμ := hint_0.div_const _
  have hpμ_int2 : Integrable (fun x : ℝ => x ^ 2 * pμ x) := by
    simpa [pμ, mul_div_assoc] using hint_2.div_const (quarticPartition a ε)
  have hpμ_int4 : Integrable (fun x : ℝ => x ^ 4 * pμ x) := by
    simpa [pμ, mul_div_assoc] using hint_4.div_const (quarticPartition a ε)
  have hwα : quarticWeight α 0 = fun x : ℝ => Real.exp (-α * x ^ 2) := by
    ext x; unfold quarticWeight; simp
  have hpν_int0 : Integrable pν := by
    change Integrable (fun x => quarticWeight α 0 x / quarticPartition α 0)
    rw [hwα]; exact (integrable_exp_neg_mul_sq hα_pos).div_const _
  have hpν_int2 : Integrable (fun x : ℝ => x ^ 2 * pν x) := by
    change Integrable (fun x => x ^ 2 * (quarticWeight α 0 x / quarticPartition α 0))
    rw [hwα]; simpa [mul_div_assoc] using
      (integrable_pow_mul_exp_neg_sq α hα_pos 2).div_const (quarticPartition α 0)
  have hpν_int4 : Integrable (fun x : ℝ => x ^ 4 * pν x) := by
    change Integrable (fun x => x ^ 4 * (quarticWeight α 0 x / quarticPartition α 0))
    rw [hwα]; simpa [mul_div_assoc] using
      (integrable_pow_mul_exp_neg_sq α hα_pos 4).div_const (quarticPartition α 0)
  have hdiff_0 : (∫ x : ℝ, (pμ x - pν x)) = 0 := by
    rw [integral_sub hpμ_int0 hpν_int0]
    have h1 : (∫ x : ℝ, pμ x) = 1 := by
      dsimp only [pμ]; rw [integral_div]; exact div_self hZ_ne
    have h2 : (∫ x : ℝ, pν x) = 1 := by
      dsimp only [pν]; rw [integral_div]; exact div_self hZG_ne
    rw [h1, h2, sub_self]
  have hdiff_2 : (∫ x : ℝ, x ^ 2 * (pμ x - pν x)) = 0 := by
    have heq : (fun x : ℝ => x ^ 2 * (pμ x - pν x)) =
        fun x : ℝ => x ^ 2 * pμ x - x ^ 2 * pν x := by ext x; ring
    rw [heq, integral_sub hpμ_int2 hpν_int2]
    have h1 : (∫ x : ℝ, x ^ 2 * pμ x) = m2 := by
      dsimp only [pμ, m2, quarticExpect]
      rw [← integral_div]; congr 1; ext x; ring
    have h2 : (∫ x : ℝ, x ^ 2 * pν x) = m2 := by
      rw [← hG2_eq]; dsimp only [pν, quarticExpect]
      rw [← integral_div]; congr 1; ext x; ring
    rw [h1, h2, sub_self]
  have hdiff_4 : (∫ x : ℝ, x ^ 4 * (pμ x - pν x)) = quarticCumulant4 a ε := by
    have heq : (fun x : ℝ => x ^ 4 * (pμ x - pν x)) =
        fun x : ℝ => x ^ 4 * pμ x - x ^ 4 * pν x := by ext x; ring
    rw [heq, integral_sub hpμ_int4 hpν_int4]
    have h1 : (∫ x : ℝ, x ^ 4 * pμ x) = quarticExpect a ε (fun x => x ^ 4) := by
      dsimp only [pμ, quarticExpect]
      rw [← integral_div]; congr 1; ext x; ring
    have h2 : (∫ x : ℝ, x ^ 4 * pν x) = 3 * m2 ^ 2 := by
      rw [← hG4_eq]; dsimp only [pν, quarticExpect]
      rw [← integral_div]; congr 1; ext x; ring
    rw [h1, h2]; rfl
  -- Log-likelihood ratio q(u) = c + b*u - ε*u² with u = x²
  set c : ℝ := Real.log (quarticPartition α 0 / quarticPartition a ε)
  set b : ℝ := α - a
  set q : ℝ → ℝ := fun u => c + b * u - ε * u ^ 2
  have hratio : ∀ x : ℝ, pμ x - pν x = pν x * (Real.exp (q (x ^ 2)) - 1) := by
    intro x
    have hc_exp : Real.exp c = quarticPartition α 0 / quarticPartition a ε :=
      Real.exp_log (div_pos hZG_pos hZ_pos)
    have hmul : pν x * Real.exp (q (x ^ 2)) = pμ x := by
      dsimp only [pν, pμ, q, quarticWeight]
      rw [show c + b * x ^ 2 - ε * (x ^ 2) ^ 2 = c + ((α - a) * x ^ 2 - ε * x ^ 4) by ring,
        Real.exp_add, hc_exp]
      have hexp : Real.exp (-α * x ^ 2 - 0 * x ^ 4) * Real.exp ((α - a) * x ^ 2 - ε * x ^ 4) =
          Real.exp (-a * x ^ 2 - ε * x ^ 4) := by
        rw [← Real.exp_add]; congr 1; ring
      calc Real.exp (-α * x ^ 2 - 0 * x ^ 4) / quarticPartition α 0 *
            (quarticPartition α 0 / quarticPartition a ε *
              Real.exp ((α - a) * x ^ 2 - ε * x ^ 4))
          = (Real.exp (-α * x ^ 2 - 0 * x ^ 4) * Real.exp ((α - a) * x ^ 2 - ε * x ^ 4)) /
            quarticPartition a ε := by field_simp [hZG_ne, hZ_ne]
        _ = Real.exp (-a * x ^ 2 - ε * x ^ 4) / quarticPartition a ε := by rw [hexp]
    linarith
  -- Discriminant Δ = b² + 4 ε c must be strictly positive
  have hΔ_pos : 0 < b ^ 2 + 4 * ε * c := by
    by_contra hle
    push Not at hle
    have hq_nonpos : ∀ x : ℝ, q (x ^ 2) ≤ 0 := by
      intro x
      dsimp only [q]
      have hsq : 0 ≤ (2 * ε * x ^ 2 - b) ^ 2 := sq_nonneg _
      have hid : 4 * ε * (c + b * x ^ 2 - ε * (x ^ 2) ^ 2) =
          (b ^ 2 + 4 * ε * c) - (2 * ε * x ^ 2 - b) ^ 2 := by ring
      nlinarith
    have hneg_nn : ∀ x : ℝ, 0 ≤ pν x - pμ x := by
      intro x
      have h1 : pμ x - pν x ≤ 0 := by
        rw [hratio x]
        exact mul_nonpos_of_nonneg_of_nonpos (hpν_pos x).le
          (sub_nonpos.mpr (Real.exp_le_one_iff.mpr (hq_nonpos x)))
      linarith
    have hq_strict_exists : ∃ x0 : ℝ, q (x0 ^ 2) < 0 := by
      set u0 : ℝ := max 1 (|b| / ε + |c| / ε + 1)
      have hu0_ge1 : 1 ≤ u0 := le_max_left _ _
      refine ⟨Real.sqrt u0, ?_⟩
      rw [Real.sq_sqrt (by linarith : 0 ≤ u0)]
      dsimp only [q]
      have hge : |b| / ε + |c| / ε + 1 ≤ u0 := le_max_right _ _
      have hmul : |b| + |c| + ε ≤ ε * u0 := by
        have h := mul_le_mul_of_nonneg_left hge hε.le
        have hsimp : ε * (|b| / ε + |c| / ε + 1) = |b| + |c| + ε := by field_simp [hε.ne']
        linarith
      have hbu : b * u0 ≤ |b| * u0 := mul_le_mul_of_nonneg_right (le_abs_self b) (by linarith)
      have hmul_u0 : |b| * u0 + |c| * u0 + ε * u0 ≤ ε * u0 ^ 2 := by
        have h := mul_le_mul_of_nonneg_right hmul (by linarith : 0 ≤ u0)
        linarith
      have hc_le : c ≤ |c| * u0 := by nlinarith [le_abs_self c, abs_nonneg c, hu0_ge1]
      linarith [hbu, hmul_u0, hc_le, mul_pos hε (by linarith : 0 < u0)]
    obtain ⟨x0, hx0⟩ := hq_strict_exists
    have hpos_x0 : 0 < pν x0 - pμ x0 := by
      have : pμ x0 - pν x0 < 0 := by
        rw [hratio x0]
        exact mul_neg_of_pos_of_neg (hpν_pos x0) (sub_neg.mpr (Real.exp_lt_one_iff.mpr hx0))
      linarith
    have hint_pos : 0 < ∫ x : ℝ, (pν x - pμ x) :=
      integral_pos_of_integrable_nonneg_ne_zero (hpν_cont.sub hpμ_cont) (hpν_int0.sub hpμ_int0)
        hneg_nn hpos_x0.ne'
    have hint_zero : (∫ x : ℝ, (pν x - pμ x)) = 0 := by
      have heq : (fun x : ℝ => pν x - pμ x) = fun x : ℝ => -(pμ x - pν x) := by ext x; ring
      rw [heq, integral_neg, hdiff_0, neg_zero]
    linarith
  -- Factor q(u) = -ε (u - r₁)(u - r₂) with two distinct real roots r₁ < r₂
  set sΔ : ℝ := Real.sqrt (b ^ 2 + 4 * ε * c)
  have hsΔ_pos : 0 < sΔ := Real.sqrt_pos.mpr hΔ_pos
  have hsΔ_sq : sΔ ^ 2 = b ^ 2 + 4 * ε * c := Real.sq_sqrt hΔ_pos.le
  set r₁ : ℝ := (b - sΔ) / (2 * ε)
  set r₂ : ℝ := (b + sΔ) / (2 * ε)
  have hfac : ∀ u : ℝ, q u = -ε * (u - r₁) * (u - r₂) := by
    intro u
    dsimp only [q, r₁, r₂]
    field_simp [hε.ne']
    nlinarith [hsΔ_sq]
  -- Pointwise non-positivity: (x² - r₁)(x² - r₂) * (pμ x - pν x) ≤ 0
  set g_int : ℝ → ℝ := fun x => -((x ^ 2 - r₁) * (x ^ 2 - r₂) * (pμ x - pν x))
  have hg_eq : ∀ x : ℝ,
      g_int x = ε⁻¹ * pν x * (q (x ^ 2) * (Real.exp (q (x ^ 2)) - 1)) := by
    intro x
    dsimp only [g_int]
    rw [hratio x, hfac (x ^ 2)]
    field_simp [hε.ne']
  have h_texp_nn : ∀ t : ℝ, 0 ≤ t * (Real.exp t - 1) := by
    intro t
    by_cases ht : 0 ≤ t
    · exact mul_nonneg ht (sub_nonneg.mpr (Real.one_le_exp ht))
    · push Not at ht
      exact mul_nonneg_of_nonpos_of_nonpos ht.le (sub_nonpos.mpr (Real.exp_le_one_iff.mpr ht.le))
  have h_texp_pos : ∀ t : ℝ, t ≠ 0 → 0 < t * (Real.exp t - 1) := by
    intro t ht
    rcases lt_or_gt_of_ne ht with hlt | hgt
    · exact mul_pos_of_neg_of_neg hlt (sub_neg.mpr (Real.exp_lt_one_iff.mpr hlt))
    · exact mul_pos hgt (sub_pos.mpr (Real.one_lt_exp_iff.mpr hgt))
  have hg_nn : ∀ x : ℝ, 0 ≤ g_int x := by
    intro x
    rw [hg_eq x]
    exact mul_nonneg (mul_nonneg (inv_nonneg.mpr hε.le) (hpν_pos x).le) (h_texp_nn _)
  -- Pick x* strictly beyond both roots so q(x*²) < 0
  set ustar : ℝ := max 0 (max r₁ r₂ + 1)
  have hustar_nn : 0 ≤ ustar := le_max_left _ _
  have hustar_gt1 : r₁ < ustar := by
    linarith [le_max_left r₁ r₂, le_max_right 0 (max r₁ r₂ + 1)]
  have hustar_gt2 : r₂ < ustar := by
    linarith [le_max_right r₁ r₂, le_max_right 0 (max r₁ r₂ + 1)]
  have hg_xstar_pos : 0 < g_int (Real.sqrt ustar) := by
    rw [hg_eq (Real.sqrt ustar), Real.sq_sqrt hustar_nn]
    have hq_neg : q ustar < 0 := by
      rw [hfac ustar]
      have h1 : 0 < ustar - r₁ := by linarith
      have h2 : 0 < ustar - r₂ := by linarith
      have h12 : 0 < (ustar - r₁) * (ustar - r₂) := mul_pos h1 h2
      nlinarith [mul_pos hε h12]
    exact mul_pos (mul_pos (inv_pos.mpr hε) (hpν_pos _)) (h_texp_pos _ hq_neg.ne)
  have hg_cont : Continuous g_int :=
    (((continuous_pow 2).sub continuous_const).mul
      ((continuous_pow 2).sub continuous_const) |>.mul (hpμ_cont.sub hpν_cont)).neg
  have hg_expand : ∀ x : ℝ,
      g_int x = -(x ^ 4 * (pμ x - pν x) - (r₁ + r₂) * (x ^ 2 * (pμ x - pν x)) +
        (r₁ * r₂) * (pμ x - pν x)) := by
    intro x; dsimp only [g_int]; ring
  have hint_d4 : Integrable (fun x : ℝ => x ^ 4 * (pμ x - pν x)) := by
    have : (fun x : ℝ => x ^ 4 * (pμ x - pν x)) = fun x => x ^ 4 * pμ x - x ^ 4 * pν x := by
      ext x; ring
    rw [this]; exact hpμ_int4.sub hpν_int4
  have hint_d2 : Integrable (fun x : ℝ => x ^ 2 * (pμ x - pν x)) := by
    have : (fun x : ℝ => x ^ 2 * (pμ x - pν x)) = fun x => x ^ 2 * pμ x - x ^ 2 * pν x := by
      ext x; ring
    rw [this]; exact hpμ_int2.sub hpν_int2
  have hint_d0 : Integrable (fun x : ℝ => pμ x - pν x) := hpμ_int0.sub hpν_int0
  have hg_int : Integrable g_int := by
    have : g_int = fun x => -(x ^ 4 * (pμ x - pν x) - (r₁ + r₂) * (x ^ 2 * (pμ x - pν x)) +
        (r₁ * r₂) * (pμ x - pν x)) := funext hg_expand
    rw [this]
    exact ((hint_d4.sub (hint_d2.const_mul (r₁ + r₂))).add (hint_d0.const_mul (r₁ * r₂))).neg
  have hg_int_pos : 0 < ∫ x : ℝ, g_int x :=
    integral_pos_of_integrable_nonneg_ne_zero hg_cont hg_int hg_nn hg_xstar_pos.ne'
  have hg_int_val : (∫ x : ℝ, g_int x) = -quarticCumulant4 a ε := by
    have hge : g_int = fun x => -((x ^ 4 * (pμ x - pν x) - (r₁ + r₂) * (x ^ 2 * (pμ x - pν x))) +
        (r₁ * r₂) * (pμ x - pν x)) := funext hg_expand
    rw [hge, integral_neg]
    have h12_int : Integrable (fun x : ℝ =>
        x ^ 4 * (pμ x - pν x) - (r₁ + r₂) * (x ^ 2 * (pμ x - pν x))) :=
      hint_d4.sub (hint_d2.const_mul (r₁ + r₂))
    have h3_int : Integrable (fun x : ℝ => (r₁ * r₂) * (pμ x - pν x)) :=
      hint_d0.const_mul (r₁ * r₂)
    rw [integral_add h12_int h3_int,
      integral_sub hint_d4 (hint_d2.const_mul (r₁ + r₂)),
      integral_const_mul, integral_const_mul, hdiff_4, hdiff_2, hdiff_0]
    ring
  have hκ_neg : quarticCumulant4 a ε < 0 := by linarith
  exact ⟨hZ_pos, hm2_pos, hκ_neg, hκ_neg.ne⟩

/-! ## Section 4: Exact Brascamp–Lieb / Spectral-Gap Variance Bound Brick -/

/-- **Theorem 4a (Exact Continuous 1D Brascamp–Lieb & Spectral-Gap Variance Bound on Literal `∫`):**
    For a strictly log-concave probability measure `dμ(x) = Z⁻¹ e^{-V(x)} dx` on `ℝ` with
    `0 < λ_0 ≤ V''(x)` everywhere, observable `f` with derivative `f'`, and exact
    Helffer–Sjöstrand potential `h` solving `h' - V' h = -(f - m)` and `h'' - V' h' - V'' h = -f'`:
    1. **Exact variance identity:** `Var_μ(f) = E_μ[f' · h]`.
    2. **Exact Bochner–Helffer–Sjöstrand identity:** `E_μ[V'' · h² + (h')²] = E_μ[f' · h]`.
    3. **Exact Brascamp–Lieb ceiling:** `Var_μ(f) ≤ E_μ[(f')² / V'']`.
    4. **Exact spectral-gap Poincaré ceiling:** `Var_μ(f) ≤ (1 / λ_0) · E_μ[(f')²]`.
    5. **Non-negativity** `0 ≤ Var_μ(f)` and **strict positivity** `0 < Var_μ(f)` whenever
       `f` is continuous and non-constant (`∃ x₁ x₂, f x₁ ≠ f x₂`). -/
theorem brascamp_lieb_1d_integral_variance_bound
    (V V' V'' f f' h h' h'' : ℝ → ℝ) (lam_0 : ℝ) (hlam_pos : 0 < lam_0)
    (hV_deriv : ∀ x, HasDerivAt V (V' x) x)
    (hV_hess_lb : ∀ x, lam_0 ≤ V'' x)
    (hf_deriv : ∀ x, HasDerivAt f (f' x) x)
    (hh_deriv : ∀ x, HasDerivAt h (h' x) x)
    (hh'_deriv : ∀ x, HasDerivAt h' (h'' x) x)
    (hZ_pos : 0 < ∫ x : ℝ, Real.exp (-V x))
    (hHS1 : ∀ x, h' x - V' x * h x =
      -(f x - (∫ t : ℝ, f t * Real.exp (-V t)) / (∫ t : ℝ, Real.exp (-V t))))
    (hHS2 : ∀ x, h'' x - V' x * h' x - V'' x * h x = -f' x)
    -- Integrability hypotheses
    (hint_var : Integrable (fun x =>
      (f x - (∫ t : ℝ, f t * Real.exp (-V t)) / (∫ t : ℝ, Real.exp (-V t))) ^ 2 *
        Real.exp (-V x)))
    (hint_fh : Integrable (fun x => f' x * h x * Real.exp (-V x)))
    (hint_Vhh : Integrable (fun x => V'' x * (h x) ^ 2 * Real.exp (-V x)))
    (hint_h'sq : Integrable (fun x => (h' x) ^ 2 * Real.exp (-V x)))
    (hint_f'sq : Integrable (fun x => (f' x) ^ 2 * Real.exp (-V x)))
    (hint_BL : Integrable (fun x => ((f' x) ^ 2 / V'' x) * Real.exp (-V x)))
    -- Vanishing boundary terms for integration by parts
    (htend_var_bot : Tendsto (fun x =>
      (f x - (∫ t : ℝ, f t * Real.exp (-V t)) / (∫ t : ℝ, Real.exp (-V t))) *
        h x * Real.exp (-V x)) atBot (nhds 0))
    (htend_var_top : Tendsto (fun x =>
      (f x - (∫ t : ℝ, f t * Real.exp (-V t)) / (∫ t : ℝ, Real.exp (-V t))) *
        h x * Real.exp (-V x)) atTop (nhds 0))
    (htend_hs_bot : Tendsto (fun x => h x * h' x * Real.exp (-V x)) atBot (nhds 0))
    (htend_hs_top : Tendsto (fun x => h x * h' x * Real.exp (-V x)) atTop (nhds 0)) :
    let Z : ℝ := ∫ x : ℝ, Real.exp (-V x)
    let m : ℝ := (∫ x : ℝ, f x * Real.exp (-V x)) / Z
    let varF : ℝ := (∫ x : ℝ, (f x - m) ^ 2 * Real.exp (-V x)) / Z
    (varF = (∫ x : ℝ, f' x * h x * Real.exp (-V x)) / Z) ∧
    ((∫ x : ℝ, (V'' x * (h x) ^ 2 + (h' x) ^ 2) * Real.exp (-V x)) / Z =
      (∫ x : ℝ, f' x * h x * Real.exp (-V x)) / Z) ∧
    (varF ≤ (∫ x : ℝ, ((f' x) ^ 2 / V'' x) * Real.exp (-V x)) / Z) ∧
    (varF ≤ (1 / lam_0) * ((∫ x : ℝ, (f' x) ^ 2 * Real.exp (-V x)) / Z)) ∧
    (0 ≤ varF) ∧
    (Continuous f → (∃ x₁ x₂ : ℝ, f x₁ ≠ f x₂) → 0 < varF) := by
  intro Z m varF
  have hZ_ne : Z ≠ 0 := hZ_pos.ne'
  have hexp_deriv : ∀ x : ℝ, HasDerivAt (fun t => Real.exp (-V t))
      (-V' x * Real.exp (-V x)) x := fun x => by
    have hd := (hV_deriv x).neg.exp
    change HasDerivAt (fun t => Real.exp (-V t)) (Real.exp (-V x) * -V' x) x at hd
    have heq : Real.exp (-V x) * -V' x = -V' x * Real.exp (-V x) := by ring
    rwa [heq] at hd
  -- 1. Variance identity via IBP on (f - m) * h * exp(-V)
  have hvar_ibp : (∫ x : ℝ, (f x - m) ^ 2 * Real.exp (-V x)) =
      ∫ x : ℝ, f' x * h x * Real.exp (-V x) := by
    have hderiv : ∀ x : ℝ, HasDerivAt (fun t => (f t - m) * h t * Real.exp (-V t))
        ((f' x * h x - (f x - m) ^ 2) * Real.exp (-V x)) x := by
      intro x
      have hd1 : HasDerivAt (fun t => f t - m) (f' x) x := (hf_deriv x).sub_const m
      have hd12 : HasDerivAt (fun t => (f t - m) * h t)
          (f' x * h x + (f x - m) * h' x) x := hd1.mul (hh_deriv x)
      have h1 : h' x - V' x * h x = -(f x - m) := hHS1 x
      have hd_all := hd12.mul (hexp_deriv x)
      have hval : (f' x * h x + (f x - m) * h' x) * Real.exp (-V x) +
          (f x - m) * h x * (-V' x * Real.exp (-V x)) =
          (f' x * h x - (f x - m) ^ 2) * Real.exp (-V x) := by
        calc (f' x * h x + (f x - m) * h' x) * Real.exp (-V x) +
              (f x - m) * h x * (-V' x * Real.exp (-V x))
            = (f' x * h x + (f x - m) * (h' x - V' x * h x)) * Real.exp (-V x) := by ring
          _ = (f' x * h x - (f x - m) ^ 2) * Real.exp (-V x) := by rw [h1]; ring
      rwa [hval] at hd_all
    have hint_d : Integrable (fun x => (f' x * h x - (f x - m) ^ 2) * Real.exp (-V x)) := by
      have heq : (fun x => (f' x * h x - (f x - m) ^ 2) * Real.exp (-V x)) =
          fun x => f' x * h x * Real.exp (-V x) - (f x - m) ^ 2 * Real.exp (-V x) := by
        ext x; ring
      rw [heq]; exact hint_fh.sub hint_var
    have h0 := integral_of_hasDerivAt_of_tendsto hderiv hint_d htend_var_bot htend_var_top
    have heq : (fun x => (f' x * h x - (f x - m) ^ 2) * Real.exp (-V x)) =
        fun x => f' x * h x * Real.exp (-V x) - (f x - m) ^ 2 * Real.exp (-V x) := by
      ext x; ring
    rw [heq, integral_sub hint_fh hint_var] at h0
    linarith
  have hvar_eq : varF = (∫ x : ℝ, f' x * h x * Real.exp (-V x)) / Z := by
    dsimp only [varF]; rw [hvar_ibp]
  -- 2. Bochner–Helffer–Sjöstrand identity via IBP on h * h' * exp(-V)
  have hhs_ibp : (∫ x : ℝ, (V'' x * (h x) ^ 2 + (h' x) ^ 2) * Real.exp (-V x)) =
      ∫ x : ℝ, f' x * h x * Real.exp (-V x) := by
    have hderiv : ∀ x : ℝ, HasDerivAt (fun t => h t * h' t * Real.exp (-V t))
        ((V'' x * (h x) ^ 2 + (h' x) ^ 2 - f' x * h x) * Real.exp (-V x)) x := by
      intro x
      have hd12 : HasDerivAt (fun t => h t * h' t) (h' x * h' x + h x * h'' x) x :=
        (hh_deriv x).mul (hh'_deriv x)
      have h2' : h'' x - V' x * h' x = V'' x * h x - f' x := by linarith [hHS2 x]
      have hd_all := hd12.mul (hexp_deriv x)
      have hval : (h' x * h' x + h x * h'' x) * Real.exp (-V x) +
          h x * h' x * (-V' x * Real.exp (-V x)) =
          (V'' x * (h x) ^ 2 + (h' x) ^ 2 - f' x * h x) * Real.exp (-V x) := by
        calc (h' x * h' x + h x * h'' x) * Real.exp (-V x) +
              h x * h' x * (-V' x * Real.exp (-V x))
            = (h' x * h' x + h x * (h'' x - V' x * h' x)) * Real.exp (-V x) := by ring
          _ = (V'' x * (h x) ^ 2 + (h' x) ^ 2 - f' x * h x) * Real.exp (-V x) := by
              rw [h2']; ring
      rwa [hval] at hd_all
    have hint_sum : Integrable (fun x => (V'' x * (h x) ^ 2 + (h' x) ^ 2) * Real.exp (-V x)) := by
      have heq : (fun x => (V'' x * (h x) ^ 2 + (h' x) ^ 2) * Real.exp (-V x)) =
          fun x => V'' x * (h x) ^ 2 * Real.exp (-V x) + (h' x) ^ 2 * Real.exp (-V x) := by
        ext x; ring
      rw [heq]; exact hint_Vhh.add hint_h'sq
    have hint_d : Integrable (fun x =>
        (V'' x * (h x) ^ 2 + (h' x) ^ 2 - f' x * h x) * Real.exp (-V x)) := by
      have heq : (fun x => (V'' x * (h x) ^ 2 + (h' x) ^ 2 - f' x * h x) * Real.exp (-V x)) =
          fun x => (V'' x * (h x) ^ 2 + (h' x) ^ 2) * Real.exp (-V x) -
            f' x * h x * Real.exp (-V x) := by ext x; ring
      rw [heq]; exact hint_sum.sub hint_fh
    have h0 := integral_of_hasDerivAt_of_tendsto hderiv hint_d htend_hs_bot htend_hs_top
    have heq : (fun x => (V'' x * (h x) ^ 2 + (h' x) ^ 2 - f' x * h x) * Real.exp (-V x)) =
        fun x => (V'' x * (h x) ^ 2 + (h' x) ^ 2) * Real.exp (-V x) -
          f' x * h x * Real.exp (-V x) := by ext x; ring
    rw [heq, integral_sub hint_sum hint_fh] at h0
    linarith
  have hhs_eq : (∫ x : ℝ, (V'' x * (h x) ^ 2 + (h' x) ^ 2) * Real.exp (-V x)) / Z =
      (∫ x : ℝ, f' x * h x * Real.exp (-V x)) / Z := by
    rw [hhs_ibp]
  -- 3. Brascamp–Lieb ceiling: completion of squares for every t > 0 gives
  --    2 * f' * h - V'' * h² ≤ (f')² / V'' pointwise (no √ needed!)
  have hBL_pt : ∀ x : ℝ,
      (2 * (f' x * h x) - V'' x * (h x) ^ 2) * Real.exp (-V x) ≤
        ((f' x) ^ 2 / V'' x) * Real.exp (-V x) := by
    intro x
    have hVx_pos : 0 < V'' x := lt_of_lt_of_le hlam_pos (hV_hess_lb x)
    apply mul_le_mul_of_nonneg_right _ (Real.exp_pos _).le
    have hsq : 0 ≤ (V'' x * h x - f' x) ^ 2 / V'' x := div_nonneg (sq_nonneg _) hVx_pos.le
    have hid : (f' x) ^ 2 / V'' x - (2 * (f' x * h x) - V'' x * (h x) ^ 2) =
        (V'' x * h x - f' x) ^ 2 / V'' x := by
      field_simp [hVx_pos.ne']; ring
    linarith
  have hBL_int : (∫ x : ℝ, (2 * (f' x * h x) - V'' x * (h x) ^ 2) * Real.exp (-V x)) ≤
      ∫ x : ℝ, ((f' x) ^ 2 / V'' x) * Real.exp (-V x) := by
    have hint_lhs : Integrable (fun x =>
        (2 * (f' x * h x) - V'' x * (h x) ^ 2) * Real.exp (-V x)) := by
      have heq : (fun x => (2 * (f' x * h x) - V'' x * (h x) ^ 2) * Real.exp (-V x)) =
          fun x => 2 * (f' x * h x * Real.exp (-V x)) -
            V'' x * (h x) ^ 2 * Real.exp (-V x) := by ext x; ring
      rw [heq]; exact (hint_fh.const_mul 2).sub hint_Vhh
    exact integral_mono hint_lhs hint_BL hBL_pt
  have hVhh_le_fh : (∫ x : ℝ, V'' x * (h x) ^ 2 * Real.exp (-V x)) ≤
      ∫ x : ℝ, f' x * h x * Real.exp (-V x) := by
    have hsum_eq : (∫ x : ℝ, (V'' x * (h x) ^ 2 + (h' x) ^ 2) * Real.exp (-V x)) =
        (∫ x : ℝ, V'' x * (h x) ^ 2 * Real.exp (-V x)) +
        (∫ x : ℝ, (h' x) ^ 2 * Real.exp (-V x)) := by
      have heq : (fun x => (V'' x * (h x) ^ 2 + (h' x) ^ 2) * Real.exp (-V x)) =
          fun x => V'' x * (h x) ^ 2 * Real.exp (-V x) + (h' x) ^ 2 * Real.exp (-V x) := by
        ext x; ring
      rw [heq, integral_add hint_Vhh hint_h'sq]
    have hnn : 0 ≤ ∫ x : ℝ, (h' x) ^ 2 * Real.exp (-V x) :=
      integral_nonneg fun x => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le
    linarith [hhs_ibp, hsum_eq, hnn]
  have hBL : varF ≤ (∫ x : ℝ, ((f' x) ^ 2 / V'' x) * Real.exp (-V x)) / Z := by
    have heq : (∫ x : ℝ, (2 * (f' x * h x) - V'' x * (h x) ^ 2) * Real.exp (-V x)) =
        2 * (∫ x : ℝ, f' x * h x * Real.exp (-V x)) -
        (∫ x : ℝ, V'' x * (h x) ^ 2 * Real.exp (-V x)) := by
      have hsub : (fun x => (2 * (f' x * h x) - V'' x * (h x) ^ 2) * Real.exp (-V x)) =
          fun x => 2 * (f' x * h x * Real.exp (-V x)) -
            V'' x * (h x) ^ 2 * Real.exp (-V x) := by ext x; ring
      rw [hsub, integral_sub (hint_fh.const_mul 2) hint_Vhh, integral_const_mul]
    rw [heq] at hBL_int
    have hvar_le : (∫ x : ℝ, (f x - m) ^ 2 * Real.exp (-V x)) ≤
        ∫ x : ℝ, ((f' x) ^ 2 / V'' x) * Real.exp (-V x) := by
      linarith [hvar_ibp, hVhh_le_fh, hBL_int]
    exact div_le_div_of_nonneg_right hvar_le hZ_pos.le
  -- 4. Spectral-gap Poincaré ceiling: (f')² / V'' ≤ (1 / λ_0) * (f')²
  have hPoinc : varF ≤ (1 / lam_0) * ((∫ x : ℝ, (f' x) ^ 2 * Real.exp (-V x)) / Z) := by
    have hmono : (∫ x : ℝ, ((f' x) ^ 2 / V'' x) * Real.exp (-V x)) ≤
        ∫ x : ℝ, (1 / lam_0) * ((f' x) ^ 2 * Real.exp (-V x)) :=
      integral_mono hint_BL (hint_f'sq.const_mul (1 / lam_0)) fun x => by
        have h1 : (f' x) ^ 2 / V'' x ≤ (f' x) ^ 2 / lam_0 :=
          div_le_div_of_nonneg_left (sq_nonneg _) hlam_pos (hV_hess_lb x)
        calc ((f' x) ^ 2 / V'' x) * Real.exp (-V x)
            ≤ ((f' x) ^ 2 / lam_0) * Real.exp (-V x) :=
              mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le
          _ = (1 / lam_0) * ((f' x) ^ 2 * Real.exp (-V x)) := by ring
    rw [integral_const_mul] at hmono
    calc varF
        ≤ (∫ x : ℝ, ((f' x) ^ 2 / V'' x) * Real.exp (-V x)) / Z := hBL
      _ ≤ ((1 / lam_0) * ∫ x : ℝ, (f' x) ^ 2 * Real.exp (-V x)) / Z :=
          div_le_div_of_nonneg_right hmono hZ_pos.le
      _ = (1 / lam_0) * ((∫ x : ℝ, (f' x) ^ 2 * Real.exp (-V x)) / Z) := by ring
  -- 5. Non-negativity and strict positivity for continuous non-constant f
  have hvar_nn : 0 ≤ varF :=
    div_nonneg (integral_nonneg fun x => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le) hZ_pos.le
  have hvar_pos : Continuous f → (∃ x₁ x₂ : ℝ, f x₁ ≠ f x₂) → 0 < varF := by
    intro hf_cont ⟨x₁, x₂, hne⟩
    have hex : ∃ x0 : ℝ, f x0 - m ≠ 0 := by
      by_cases h1 : f x₁ = m
      · exact ⟨x₂, fun h2 => hne (h1.trans (sub_eq_zero.mp h2).symm)⟩
      · exact ⟨x₁, sub_ne_zero.mpr h1⟩
    obtain ⟨x0, hx0⟩ := hex
    have hV_cont : Continuous V := continuous_iff_continuousAt.mpr fun x => (hV_deriv x).continuousAt
    have hg_cont : Continuous (fun x => (f x - m) ^ 2 * Real.exp (-V x)) :=
      ((hf_cont.sub continuous_const).pow 2).mul (Real.continuous_exp.comp hV_cont.neg)
    have hpos_num : 0 < ∫ x : ℝ, (f x - m) ^ 2 * Real.exp (-V x) :=
      integral_pos_of_integrable_nonneg_ne_zero hg_cont hint_var
        (fun x => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le)
        (ne_of_gt (mul_pos (sq_pos_of_ne_zero hx0) (Real.exp_pos _)))
    exact div_pos hpos_num hZ_pos
  exact ⟨hvar_eq, hhs_eq, hBL, hPoinc, hvar_nn, hvar_pos⟩

/-- **Theorem 4b (Exact 1D Gaussian Sharpness Instantiation of Theorem 4a):**
    For `V(x) = (λ_0 / 2) x²` (`λ_0 > 0`) and `f(x) = x`, Theorem 4a's hypotheses hold with
    `h(x) = 1 / λ_0` and achieve **exact equality** `Var_μ(id) = 1 / λ_0 = (1 / λ_0) * E_μ[(1)²]`,
    with `0 < Var_μ(id)`. -/
theorem brascamp_lieb_1d_gaussian_sharp (lam_0 : ℝ) (hlam_pos : 0 < lam_0) :
    let V : ℝ → ℝ := fun x => (lam_0 / 2) * x ^ 2
    let Z : ℝ := ∫ x : ℝ, Real.exp (-V x)
    let m : ℝ := (∫ x : ℝ, x * Real.exp (-V x)) / Z
    let varId : ℝ := (∫ x : ℝ, (x - m) ^ 2 * Real.exp (-V x)) / Z
    0 < Z ∧ m = 0 ∧ varId = 1 / lam_0 ∧ 0 < varId ∧
      varId = (1 / lam_0) * ((∫ x : ℝ, (1 : ℝ) ^ 2 * Real.exp (-V x)) / Z) := by
  intro V Z m varId
  have hV_eq : (fun x => Real.exp (-V x)) = fun x => Real.exp (-(lam_0 / 2) * x ^ 2) := by
    ext x; dsimp only [V]; ring_nf
  have hZ_pos : 0 < Z := by
    dsimp only [Z]; rw [hV_eq, integral_gaussian (lam_0 / 2)]
    exact Real.sqrt_pos.mpr (div_pos Real.pi_pos (by linarith))
  have hm_zero : m = 0 := by
    dsimp only [m]
    have hodd : (∫ x : ℝ, x * Real.exp (-V x)) = 0 := by
      have heq : (fun x : ℝ => (-x) * Real.exp (-V (-x))) =
          fun x : ℝ => -(x * Real.exp (-V x)) := by
        ext x; dsimp only [V]; ring
      have h := integral_neg_eq_self (fun x : ℝ => x * Real.exp (-V x)) volume
      rw [heq, integral_neg] at h
      linarith
    rw [hodd, zero_div]
  have hvar_eq : varId = 1 / lam_0 := by
    dsimp only [varId]
    rw [hm_zero]
    have hsimp : (fun x : ℝ => (x - 0) ^ 2 * Real.exp (-V x)) =
        fun x : ℝ => x ^ 2 * Real.exp (-(lam_0 / 2) * x ^ 2) := by
      ext x; dsimp only [V]; ring_nf
    rw [hsimp]
    have hrec := gaussian_moment_recurrence (lam_0 / 2) (by linarith) 0
    simp only [pow_zero, one_mul, Nat.cast_zero, zero_add] at hrec
    have hcoef : (1 : ℝ) / (2 * (lam_0 / 2)) = 1 / lam_0 := by field_simp [hlam_pos.ne']
    rw [hrec, hcoef]
    have hZ_rw : Z = ∫ x : ℝ, Real.exp (-(lam_0 / 2) * x ^ 2) := by dsimp only [Z]; rw [hV_eq]
    rw [← hZ_rw, mul_div_cancel_right₀ _ hZ_pos.ne']
  have hsharp : varId = (1 / lam_0) * ((∫ x : ℝ, (1 : ℝ) ^ 2 * Real.exp (-V x)) / Z) := by
    rw [hvar_eq]
    simp only [one_pow, one_mul]
    change 1 / lam_0 = 1 / lam_0 * (Z / Z)
    rw [div_self hZ_pos.ne', mul_one]
  exact ⟨hZ_pos, hm_zero, hvar_eq, by rw [hvar_eq]; positivity, hsharp⟩

/-- **Theorem 4c (Finite-Dimensional Vector Brascamp–Lieb & Strict Positivity Equivalence):**
    For any finite probability space `(Ω, w)` (`0 < w x`, `∑ w x = 1`), any finite coordinate
    type `ι`, any observable `f : Ω → ℝ`, gradient `grad_f : Ω → (ι → ℝ)`, and vector
    Helffer–Sjöstrand pair satisfying `Var_w(f) = E_w[⟨grad_f, h⟩]` and
    `λ_0 * E_w[‖h‖²] ≤ E_w[⟨grad_f, h⟩]` (`λ_0 > 0`):
    1. Exact variance ceiling: `Var_w(f) ≤ (1 / λ_0) * E_w[‖grad_f‖²]`.
    2. Non-negativity: `0 ≤ Var_w(f)`.
    3. Exact strict positivity iff non-constant: `0 < Var_w(f) ↔ ∃ x y : Ω, f x ≠ f y`. -/
theorem finite_vector_brascamp_lieb_and_strict_positivity
    {Ω ι : Type*} [Fintype Ω] [Fintype ι]
    (w : Ω → ℝ) (hw_pos : ∀ x : Ω, 0 < w x) (hw_sum : ∑ x : Ω, w x = 1)
    (f : Ω → ℝ) (grad_f h : Ω → (ι → ℝ)) (lam_0 : ℝ) (hlam_pos : 0 < lam_0)
    (hvar_id :
      let m := ∑ x : Ω, w x * f x
      (∑ x : Ω, w x * (f x - m) ^ 2) =
        ∑ x : Ω, w x * ∑ i : ι, grad_f x i * h x i)
    (hspec :
      lam_0 * (∑ x : Ω, w x * ∑ i : ι, (h x i) ^ 2) ≤
        ∑ x : Ω, w x * ∑ i : ι, grad_f x i * h x i) :
    let m := ∑ x : Ω, w x * f x
    let varF := ∑ x : Ω, w x * (f x - m) ^ 2
    (varF ≤ (1 / lam_0) * ∑ x : Ω, w x * ∑ i : ι, (grad_f x i) ^ 2) ∧
    (0 ≤ varF) ∧
    (0 < varF ↔ ∃ x y : Ω, f x ≠ f y) := by
  intro m varF
  have hvar_nn : 0 ≤ varF :=
    Finset.sum_nonneg fun x _ => mul_nonneg (hw_pos x).le (sq_nonneg _)
  have hbound : varF ≤ (1 / lam_0) * ∑ x : Ω, w x * ∑ i : ι, (grad_f x i) ^ 2 := by
    set G : ℝ := ∑ x : Ω, w x * ∑ i : ι, (grad_f x i) ^ 2
    have hpt : ∀ x : Ω, ∀ i : ι,
        2 * (grad_f x i * h x i) - lam_0 * (h x i) ^ 2 ≤ (1 / lam_0) * (grad_f x i) ^ 2 := by
      intro x i
      have hsq : 0 ≤ (lam_0 * h x i - grad_f x i) ^ 2 / lam_0 :=
        div_nonneg (sq_nonneg _) hlam_pos.le
      have hid : (1 / lam_0) * (grad_f x i) ^ 2 -
          (2 * (grad_f x i * h x i) - lam_0 * (h x i) ^ 2) =
          (lam_0 * h x i - grad_f x i) ^ 2 / lam_0 := by
        field_simp [hlam_pos.ne']; ring
      linarith
    have hsum :
        2 * (∑ x : Ω, w x * ∑ i : ι, grad_f x i * h x i) -
          lam_0 * (∑ x : Ω, w x * ∑ i : ι, (h x i) ^ 2) ≤ (1 / lam_0) * G := by
      calc 2 * (∑ x : Ω, w x * ∑ i : ι, grad_f x i * h x i) -
              lam_0 * (∑ x : Ω, w x * ∑ i : ι, (h x i) ^ 2)
          = ∑ x : Ω, w x * ∑ i : ι, (2 * (grad_f x i * h x i) - lam_0 * (h x i) ^ 2) := by
            simp_rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun i _ => by ring
        _ ≤ ∑ x : Ω, w x * ∑ i : ι, (1 / lam_0) * (grad_f x i) ^ 2 :=
            Finset.sum_le_sum fun x _ =>
              mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hpt x i) (hw_pos x).le
        _ = (1 / lam_0) * G := by
            dsimp only [G]
            simp_rw [← Finset.mul_sum]
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun x _ => by ring
    dsimp only [varF, m] at hvar_id ⊢
    linarith [hvar_id, hspec, hsum]
  have hpos_iff : 0 < varF ↔ ∃ x y : Ω, f x ≠ f y := by
    constructor
    · intro hpos
      by_contra hall
      push Not at hall
      have hvar0 : varF = 0 := by
        dsimp only [varF]
        refine Finset.sum_eq_zero fun x _ => ?_
        have hmx : m = f x := by
          dsimp only [m]
          calc ∑ y : Ω, w y * f y
              = ∑ y : Ω, w y * f x := Finset.sum_congr rfl fun y _ => by rw [hall y x]
            _ = (∑ y : Ω, w y) * f x := by rw [← Finset.sum_mul]
            _ = f x := by rw [hw_sum, one_mul]
        rw [hmx, sub_self, zero_pow (by norm_num : 2 ≠ 0), mul_zero]
      linarith
    · rintro ⟨x₁, x₂, hne⟩
      have hex : ∃ x0 : Ω, f x0 - m ≠ 0 := by
        by_cases h1 : f x₁ = m
        · exact ⟨x₂, fun h2 => hne (h1.trans (sub_eq_zero.mp h2).symm)⟩
        · exact ⟨x₁, sub_ne_zero.mpr h1⟩
      obtain ⟨x0, hx0⟩ := hex
      have hpos_x0 : 0 < w x0 * (f x0 - m) ^ 2 := mul_pos (hw_pos x0) (sq_pos_of_ne_zero hx0)
      have hle : w x0 * (f x0 - m) ^ 2 ≤ varF :=
        Finset.single_le_sum (f := fun x => w x * (f x - m) ^ 2)
          (fun x _ => mul_nonneg (hw_pos x).le (sq_nonneg _)) (Finset.mem_univ x0)
      exact lt_of_lt_of_le hpos_x0 hle
  exact ⟨hbound, hvar_nn, hpos_iff⟩

end SubGoal1CurvedSL4HessianAndBrascampLieb

/-! ## Axiom Audit: All Top-Level Theorems Strictly `[propext, Classical.choice, Quot.sound]` -/
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.qgBareAction4D_pointwise_and_sum_coercivity
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.qgBareAction4D_sharp_unimodular_mc_coercivity
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.qgBareAction4D_flat_eq_zero
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.block_spin_schur_complement_zero_loss_convexity
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.schur_complement_coarse_form_coercive
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.gaussian_quartic_cumulant_eq_zero
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.quartic_nongaussian_cumulant_neg_and_ne_zero
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.brascamp_lieb_1d_integral_variance_bound
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.brascamp_lieb_1d_gaussian_sharp
#print axioms SubGoal1CurvedSL4HessianAndBrascampLieb.finite_vector_brascamp_lieb_and_strict_positivity
