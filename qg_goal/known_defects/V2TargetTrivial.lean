import Mathlib
set_option autoImplicit false
open BigOperators
namespace QGSpectralClosures
noncomputable def christoffel4 (ginv : Matrix (Fin 4) (Fin 4) ℝ)
    (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) (ρ μ ν : Fin 4) : ℝ :=
  (1 / 2 : ℝ) * ∑ σ : Fin 4, ginv ρ σ * (dg μ σ ν + dg ν μ σ - dg σ μ ν)

noncomputable def ehDensity4 (ginv : Matrix (Fin 4) (Fin 4) ℝ)
    (dg : Fin 4 → Matrix (Fin 4) (Fin 4) ℝ) : ℝ :=
  ∑ μ : Fin 4, ∑ ν : Fin 4,
    ginv μ ν * (∑ ρ : Fin 4, ∑ σ : Fin 4,
      (christoffel4 ginv dg ρ μ σ * christoffel4 ginv dg σ ν ρ -
       christoffel4 ginv dg ρ μ ν * christoffel4 ginv dg σ ρ σ))

def frobSq4 (M : Matrix (Fin 4) (Fin 4) ℝ) : ℝ :=
  ∑ i : Fin 4, ∑ j : Fin 4, (M i j) ^ 2
end QGSpectralClosures
namespace QGContinuumTarget
open MeasureTheory Filter Topology BigOperators
/-! ## Section 1: Bare 4D Unimodular Lattice Configuration Space on `SL(4, ℝ)/SO(4)` -/

/-- Pure 4D GR dimensionless coupling `α_GR = 3 / (184 π) < 1 / 190`. -/
noncomputable def α_GR_pure4D : ℝ := 3 / (184 * Real.pi)

/-- Pure 4D GR bare Einstein–Hilbert coupling `κ² = 12 π / 46`. -/
noncomputable def κ_sq_pure4D : ℝ := 12 * Real.pi / 46

/-- Periodic 4D hypercubic lattice site `(ℤ / L ℤ)⁴`. -/
abbrev Site4D (L : ℕ) := Fin 4 → ZMod L

/-- Oriented nearest-neighbor link `(x, μ)` on the 4D hypercubic lattice. -/
abbrev Link4D (L : ℕ) := Site4D L × Fin 4

/-- Forward nearest-neighbor shift `x ↦ x + e_μ` on `Site4D L`. -/
def shiftSite4D {L : ℕ} (x : Site4D L) (μ : Fin 4) : Site4D L :=
  Function.update x μ (x μ + 1)

/-- The 9-dimensional Cartan–Hadamard symmetric space `P₁(4) ≅ SL(4, ℝ)/SO(4)` realized
    explicitly as symmetric positive-definite `4 × 4` real unimodular metrics (`det g = 1`). -/
structure UnimodularMetricSpace4D where
  mat : Matrix (Fin 4) (Fin 4) ℝ
  isSymm : mat.IsSymm
  posDef : ∀ v : Fin 4 → ℝ, v ≠ 0 → 0 < dotProduct v (mat.mulVec v)
  unimodular : mat.det = 1

/-- Flat Euclidean metric `δ_{μν} ∈ SL(4, ℝ)/SO(4)`. -/
def flatUnimodularMetric4D : UnimodularMetricSpace4D where
  mat := 1
  isSymm := Matrix.isSymm_one
  posDef := fun v hv => by
    rw [Matrix.one_mulVec]
    have hex : ∃ i : Fin 4, v i ≠ 0 := by
      by_contra hall
      apply hv
      ext i
      by_contra hi
      exact hall ⟨i, hi⟩
    obtain ⟨i0, hi0⟩ := hex
    have hpos_i0 : 0 < v i0 * v i0 := mul_self_pos.mpr hi0
    have hnn : ∀ i : Fin 4, 0 ≤ v i * v i := fun i => mul_self_nonneg (v i)
    have hle : v i0 * v i0 ≤ ∑ i : Fin 4, v i * v i :=
      Finset.single_le_sum (f := fun i : Fin 4 => v i * v i)
        (fun i _ => hnn i) (Finset.mem_univ i0)
    exact lt_of_lt_of_le hpos_i0 hle
  unimodular := Matrix.det_one

/-- Lattice field configuration assigning a unimodular metric `g(x) ∈ SL(4, ℝ)/SO(4)` to
    each site `x ∈ Site4D L`. -/
abbrev UnimodularField4D (L : ℕ) := Site4D L → UnimodularMetricSpace4D

/-- Forward lattice metric derivative `∂_μ^a g(x) = a⁻¹ (g(x + e_μ) - g(x))` along link `(x, μ)`. -/
noncomputable def latticeMetricDeriv (L : ℕ) (a : ℝ) (g : UnimodularField4D L)
    (x : Site4D L) (μ : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
  a⁻¹ • ((g (shiftSite4D x μ)).mat - (g x).mat)

/-- **Literal unexpanded UV-stabilized 4D unimodular lattice action `qgBareAction4D`:**
    combines the exact unimodular 4-index Euclidean Einstein–Hilbert density
    `-ehDensity4 (g⁻¹) (∂ g)` (from `QGSpectralClosures` `#123`) with the
    Herglotz–Maurer–Cartan UV stabilizer `c_H ∑_μ ‖g⁻¹ ∂_μ g‖_F²` over the periodic
    4D lattice `Site4D L`. -/
noncomputable def qgBareAction4D (L : ℕ) [NeZero L] (a κ_sq c_H : ℝ)
    (g : UnimodularField4D L) : ℝ :=
  (a ^ 4 / κ_sq) * ∑ x : Site4D L,
    ((-QGSpectralClosures.ehDensity4 (g x).mat⁻¹ (latticeMetricDeriv L a g x)) +
     c_H * ∑ μ : Fin 4,
       QGSpectralClosures.frobSq4 ((g x).mat⁻¹ * latticeMetricDeriv L a g x μ))

/-- Literal `MeasureTheory.integral` Boltzmann partition function on `UnimodularField4D L`. -/
noncomputable def qgBarePartitionFunction (L : ℕ) [NeZero L]
    [MeasurableSpace (UnimodularField4D L)]
    (a κ_sq c_H : ℝ) (μ_ref : Measure (UnimodularField4D L)) : ℝ :=
  ∫ g, Real.exp (-(qgBareAction4D L a κ_sq c_H g)) ∂μ_ref

/-- Literal `MeasureTheory.integral` Boltzmann expectation `⟨O⟩_{L,a}` for any observable
    `O : UnimodularField4D L → ℝ` under the bare 4D unimodular lattice action `qgBareAction4D`. -/
noncomputable def qgBareExpectation (L : ℕ) [NeZero L]
    [MeasurableSpace (UnimodularField4D L)]
    (a κ_sq c_H : ℝ) (μ_ref : Measure (UnimodularField4D L))
    (O : UnimodularField4D L → ℝ) : ℝ :=
  (∫ g, O g * Real.exp (-(qgBareAction4D L a κ_sq c_H g)) ∂μ_ref) /
    qgBarePartitionFunction L a κ_sq c_H μ_ref

/-! ## Section 2: Continuum Osterwalder–Schrader Axioms `QGOSAxioms4D` on `SchwartzMap` -/

/-- Actual Mathlib real-valued Schwartz test functions on Euclidean spacetime `ℝ⁴`. -/
abbrev Schwartz4D := SchwartzMap (Fin 4 → ℝ) ℝ

/-- Support condition for a positive Euclidean-time Schwartz test function (`x₀ > 0`). -/
def isPositiveTimeTest (f : Schwartz4D) : Prop :=
  ∀ x : Fin 4 → ℝ, x 0 ≤ 0 → f x = 0

/-- Exact Euclidean `SO(4) ⋉ ℝ⁴` transformation predicate between two Schwartz test functions:
    `g(x) = f(R x + b)` with `Rᵀ R = 1` and `det R = 1`. -/
def isSO4Transform (R : Matrix (Fin 4) (Fin 4) ℝ) (b : Fin 4 → ℝ)
    (f g : Schwartz4D) : Prop :=
  R.transpose * R = 1 ∧ R.det = 1 ∧ ∀ x : Fin 4 → ℝ, g x = f (R.mulVec x + b)

/-- A finite `deg`-tuple of positive-time Schwartz test functions (`deg = 0` is the vacuum sector). -/
structure PositiveTimeTuple4D where
  deg : ℕ
  tests : Fin deg → Schwartz4D
  posTime : ∀ i : Fin deg, isPositiveTimeTest (tests i)

/-- The concrete positive-time Borchers test-function algebra `BorchersPos4D` over actual
    Mathlib `SchwartzMap (Fin 4 → ℝ) ℝ` (living in `Type 0` with canonical real vector-space
    structure from `Finsupp`). -/
abbrev BorchersPos4D := PositiveTimeTuple4D →₀ ℝ

/-- The `0`-point vacuum tuple in `PositiveTimeTuple4D`. -/
def vacTuple4D : PositiveTimeTuple4D :=
  ⟨0, Fin.elim0, fun i => Fin.elim0 i⟩

/-- Canonical vacuum basis element `Ω_vec ∈ BorchersPos4D`. -/
noncomputable def borchersVacuum4D : BorchersPos4D :=
  Finsupp.single vacTuple4D 1

/-- **Full Multiscale-to-Continuum Osterwalder–Schrader Axioms for 4D Unimodular Quantum Gravity
    (`QGOSAxioms4D`):** formulated directly on actual Mathlib `SchwartzMap (Fin 4 → ℝ) ℝ` and
    `BorchersPos4D`, carrying:
    - Multiscale renormalized lattice Schwinger sequence `S_lat` at `a k = L_block^(-k) * ℓ0`
      obeying geometric `O(a_k²)` Cauchy control,
    - Uniform lattice OS `E0'` factorial growth on actual Mathlib `SchwartzMap.seminorm`,
    - `O(a_k²)` lattice `SO(4) ⋉ ℝ⁴` rotational & translational restoration,
    - OS reflection positivity and self-adjoint Euclidean time-translation semigroup on
      `BorchersPos4D` with `0 < B_OS Ω_vec Ω_vec`,
    - Ghost-free positive Herglotz–Nevanlinna cone (`0 < η_h < 2`),
    - Exact IR asymptotic freedom (`α_run 0 = α_GR = 3 / (184 π)`, `α_run k → 0`). -/
structure QGOSAxioms4DData where
  L_block : ℕ
  hL_block : 2 ≤ L_block
  ℓ0 : ℝ
  hℓ0 : 0 < ℓ0
  S_lat : ℕ → (n : ℕ) → (Fin n → Schwartz4D) → ℝ
  C_step : (n : ℕ) → (Fin n → Schwartz4D) → ℝ
  hC_step_nn : ∀ (n : ℕ) (f : Fin n → Schwartz4D), 0 ≤ C_step n f
  hCauchyStep : ∀ (k n : ℕ) (f : Fin n → Schwartz4D),
    |S_lat (k + 1) n f - S_lat k n f| ≤
      C_step n f * (((L_block : ℝ) ^ (-(k : ℤ))) * ℓ0) ^ 2
  σ0 : ℝ
  C0 : ℝ
  α_OS : ℝ
  p_schwartz : ℕ
  q_schwartz : ℕ
  hσ0 : 0 ≤ σ0
  hC0 : 0 ≤ C0
  hOS_E0_lat : ∀ (k n : ℕ) (f : Fin n → Schwartz4D),
    |S_lat k n f| ≤
      σ0 * C0 ^ n * (n.factorial : ℝ) ^ α_OS *
        ∏ i : Fin n, (1 + SchwartzMap.seminorm ℝ p_schwartz q_schwartz (f i))
  hOS_SO4_lat : ∀ (n : ℕ) (R : Matrix (Fin 4) (Fin 4) ℝ) (b : Fin 4 → ℝ)
    (f g : Fin n → Schwartz4D),
    (∀ i : Fin n, isSO4Transform R b (f i) (g i)) →
    ∃ C_rot : ℝ, 0 ≤ C_rot ∧
      ∀ k : ℕ, |S_lat k n g - S_lat k n f| ≤
        C_rot * (((L_block : ℝ) ^ (-(k : ℤ))) * ℓ0) ^ 2
  B_OS : BorchersPos4D → BorchersPos4D → ℝ
  hB_symm : ∀ x y : BorchersPos4D, B_OS x y = B_OS y x
  hB_add : ∀ x y z : BorchersPos4D, B_OS (x + y) z = B_OS x z + B_OS y z
  hB_smul : ∀ (c : ℝ) (x y : BorchersPos4D), B_OS (c • x) y = c * B_OS x y
  hB_RP : ∀ x : BorchersPos4D, 0 ≤ B_OS x x
  hB_vac_pos : 0 < B_OS borchersVacuum4D borchersVacuum4D
  T_euclid : ℕ → BorchersPos4D →ₗ[ℝ] BorchersPos4D
  hT_zero : T_euclid 0 = LinearMap.id
  hT_semi : ∀ m n : ℕ, T_euclid (m + n) = (T_euclid m).comp (T_euclid n)
  hT_symm : ∀ (n : ℕ) (x y : BorchersPos4D), B_OS (T_euclid n x) y = B_OS x (T_euclid n y)
  hT_vac : T_euclid 1 borchersVacuum4D = borchersVacuum4D
  hT_contr : ∀ x : BorchersPos4D, B_OS (T_euclid 1 x) (T_euclid 1 x) ≤ B_OS x x
  η_h : ℝ
  hη_pos : 0 < η_h
  hη_lt_2 : η_h < 2
  α_run : ℕ → ℝ
  hα_init : α_run 0 = α_GR_pure4D
  hα_bounds : ∀ k : ℕ, 0 < α_run k ∧ α_run k ≤ α_GR_pure4D
  hα_IR_AF : Filter.Tendsto α_run Filter.atTop (nhds 0)

/-- Propositional wrapper for the continuum Osterwalder–Schrader axioms `QGOSAxioms4DData`
    so `subgoal_1`, `subgoal_2`, and the final target theorem all live cleanly in `Prop`. -/
def QGOSAxioms4D : Prop := Nonempty QGOSAxioms4DData


end QGContinuumTarget
namespace QGContinuumTargetHardened
open QGContinuumTarget MeasureTheory Filter Topology BigOperators
/-- Hardened multiscale-to-continuum Osterwalder–Schrader axioms for 4D unimodular quantum
    gravity, extending `QGOSAxioms4DData` with:
    - Exact coupling of `S_lat` to bare `qgBareExpectation` with `L_k → ∞`, `c_H > 0`, and
      strictly positive Boltzmann partition functions `Z_k > 0`;
    - A non-trivial graviton excitation `x_grav` orthogonal to `borchersVacuum4D` (`dim H ≥ 2`);
    - Non-vanishing connected 4-point graviton Schwinger function (`S_4^conn ≠ 0`). -/
structure HardenedQGOSAxioms4DData extends QGOSAxioms4DData where
  /-- Sequence of periodic 4D hypercubic lattice side lengths `L_k → ∞`. -/
  L_k : ℕ → ℕ
  /-- Each lattice side length is nonzero. -/
  hL_k_neZero : ∀ k : ℕ, NeZero (L_k k)
  /-- Infinite-volume limit `L_k → ∞`. -/
  hL_k_tendsto : Filter.Tendsto L_k Filter.atTop Filter.atTop
  /-- Herglotz–Maurer–Cartan UV stabilizer coefficient `c_H > 0`. -/
  c_H : ℝ
  hc_H_pos : 0 < c_H
  /-- Measurable structure on each lattice configuration space `UnimodularField4D (L_k k)`. -/
  instMeas : ∀ k : ℕ, MeasurableSpace (UnimodularField4D (L_k k))
  /-- Reference measure on each lattice configuration space `UnimodularField4D (L_k k)`. -/
  μ_ref : ∀ k : ℕ, @Measure (UnimodularField4D (L_k k)) (instMeas k)
  /-- Smeared metric observable at RG scale `k` and `n`-point test tuple `f`. -/
  obs : (k n : ℕ) → (Fin n → Schwartz4D) → UnimodularField4D (L_k k) → ℝ
  /-- Strict positivity of every bare Boltzmann partition function (blocks vacuous `x / 0 = 0`). -/
  hZ_pos : ∀ k : ℕ,
    0 < @qgBarePartitionFunction (L_k k) (hL_k_neZero k) (instMeas k)
      (((L_block : ℝ) ^ (-(k : ℤ))) * ℓ0) κ_sq_pure4D c_H (μ_ref k)
  /-- Exact identity tying every lattice Schwinger value `S_lat k n f` to the bare
      Boltzmann expectation `qgBareExpectation`. -/
  hS_lat_eq_bare : ∀ (k n : ℕ) (f : Fin n → Schwartz4D),
    S_lat k n f =
      @qgBareExpectation (L_k k) (hL_k_neZero k) (instMeas k)
        (((L_block : ℝ) ^ (-(k : ℤ))) * ℓ0) κ_sq_pure4D c_H (μ_ref k) (obs k n f)
  /-- Non-trivial Hilbert space condition (`dim H_QG ≥ 2`): existence of a positive-norm
      Borchers element orthogonal to the vacuum `borchersVacuum4D`. -/
  h_dim_ge_2 : ∃ x_grav : BorchersPos4D,
    B_OS borchersVacuum4D x_grav = 0 ∧ 0 < B_OS x_grav x_grav
  /-- Non-Gaussian interacting graviton condition (`S_4^conn ≠ 0`): some 4-tuple of Schwartz
      test functions has a nonzero continuum limit for its connected 4-point function. -/
  h_interacting_S4_conn : ∃ (f : Fin 4 → Schwartz4D) (c_conn : ℝ),
    Filter.Tendsto
      (fun k : ℕ =>
        S_lat k 4 f -
          (S_lat k 2 ![f 0, f 1] * S_lat k 2 ![f 2, f 3] +
           S_lat k 2 ![f 0, f 2] * S_lat k 2 ![f 1, f 3] +
           S_lat k 2 ![f 0, f 3] * S_lat k 2 ![f 1, f 2]))
      Filter.atTop (nhds c_conn) ∧
    c_conn ≠ 0

/-- Propositional wrapper for `HardenedQGOSAxioms4DData`. -/
def HardenedQGOSAxioms4D : Prop := Nonempty HardenedQGOSAxioms4DData


/-- A one-point tuple whose only test function is zero. -/
noncomputable def oneTuple : PositiveTimeTuple4D := ⟨1, fun _ => 0, fun _ _ _ => rfl⟩

lemma one_ne_vac : vacTuple4D ≠ oneTuple := fun h => by
  have := congrArg PositiveTimeTuple4D.deg h
  simp [vacTuple4D, oneTuple] at this

/-- The constant "observable": 1 for four points, 0 otherwise. No gravity anywhere. -/
noncomputable def cst (n : ℕ) : ℝ := if n = 4 then 1 else 0

noncomputable def dir (L : ℕ) : @Measure (UnimodularField4D L) ⊤ :=
  @Measure.dirac _ ⊤ (fun _ => flatUnimodularMetric4D)

lemma Z_dir (L : ℕ) [NeZero L] (a κ c : ℝ) :
    @qgBarePartitionFunction L _ ⊤ a κ c (dir L) =
      Real.exp (-(qgBareAction4D L a κ c (fun _ => flatUnimodularMetric4D))) := by
  let _ : MeasurableSpace (UnimodularField4D L) := ⊤
  have : MeasurableSingletonClass (UnimodularField4D L) := ⟨fun _ => trivial⟩
  unfold qgBarePartitionFunction dir
  exact integral_dirac _ _

lemma E_dir (L : ℕ) [NeZero L] (a κ c r : ℝ) :
    @qgBareExpectation L _ ⊤ a κ c (dir L) (fun _ => r) = r := by
  let _ : MeasurableSpace (UnimodularField4D L) := ⊤
  have : MeasurableSingletonClass (UnimodularField4D L) := ⟨fun _ => trivial⟩
  have hZ := Z_dir L a κ c
  unfold qgBareExpectation
  rw [hZ]
  have : (∫ g, r * Real.exp (-(qgBareAction4D L a κ c g)) ∂(dir L)) =
      r * Real.exp (-(qgBareAction4D L a κ c (fun _ => flatUnimodularMetric4D))) := by
    unfold dir
    exact integral_dirac _ _
  rw [this]
  exact mul_div_cancel_right₀ _ (Real.exp_pos _).ne'

/-- The hardened v2 target of `subgoal_1` holds with constant observables. -/
theorem hardened_v2_data_trivial : HardenedQGOSAxioms4D := by
  classical
  have hα : 0 < α_GR_pure4D := by unfold α_GR_pure4D; positivity
  refine ⟨{
    L_block := 2, hL_block := le_refl 2, ℓ0 := 1, hℓ0 := one_pos
    S_lat := fun _ n _ => cst n
    C_step := fun _ _ => 0, hC_step_nn := fun _ _ => le_refl 0
    hCauchyStep := fun k n f => by simp
    σ0 := 1, C0 := 1, α_OS := 0, p_schwartz := 0, q_schwartz := 0
    hσ0 := zero_le_one, hC0 := zero_le_one
    hOS_E0_lat := fun k n f => ?_
    hOS_SO4_lat := fun n R b f g _ => ⟨0, le_refl 0, fun k => by simp⟩
    B_OS := fun x y => x vacTuple4D * y vacTuple4D + x oneTuple * y oneTuple
    hB_symm := fun x y => by ring
    hB_add := fun x y z => by simp only [Finsupp.coe_add, Pi.add_apply]; ring
    hB_smul := fun c x y => by simp only [Finsupp.coe_smul, Pi.smul_apply, smul_eq_mul]; ring
    hB_RP := fun x => add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)
    hB_vac_pos := by simp [borchersVacuum4D, one_ne_vac]
    T_euclid := fun _ => LinearMap.id
    hT_zero := rfl, hT_semi := fun _ _ => rfl, hT_symm := fun _ _ _ => rfl
    hT_vac := rfl, hT_contr := fun _ => le_refl _
    η_h := 1, hη_pos := one_pos, hη_lt_2 := one_lt_two
    α_run := fun k => α_GR_pure4D * (1 / 2 : ℝ) ^ k
    hα_init := by simp
    hα_bounds := fun k => ⟨by positivity,
      mul_le_of_le_one_right hα.le (pow_le_one₀ (by norm_num) (by norm_num))⟩
    hα_IR_AF := by
      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1 / 2 : ℝ))
        (by norm_num) (by norm_num)).const_mul α_GR_pure4D
    L_k := fun k => k + 1, hL_k_neZero := fun k => ⟨Nat.succ_ne_zero k⟩
    hL_k_tendsto := tendsto_add_atTop_nat 1
    c_H := 1, hc_H_pos := one_pos
    instMeas := fun _ => ⊤, μ_ref := fun k => dir (k + 1)
    obs := fun _ n _ _ => cst n
    hZ_pos := fun k => ?_
    hS_lat_eq_bare := fun k n f => ?_
    h_dim_ge_2 := ⟨Finsupp.single oneTuple 1, by
      simp [borchersVacuum4D, one_ne_vac, one_ne_vac.symm], by
      simp [one_ne_vac.symm]⟩
    h_interacting_S4_conn := ⟨fun _ => 0, 1, by simp [cst], one_ne_zero⟩ }⟩
  · have h1 : ∀ i : Fin n, (1 : ℝ) ≤ 1 + SchwartzMap.seminorm ℝ 0 0 (f i) := fun i =>
      le_add_of_nonneg_right (apply_nonneg _ _)
    have h2 : (1 : ℝ) ≤ ∏ i : Fin n, (1 + SchwartzMap.seminorm ℝ 0 0 (f i)) :=
      Finset.one_le_prod₀ (fun i _ => h1 i)
    have h3 : |cst n| ≤ 1 := by unfold cst; split <;> simp
    simpa using h3.trans h2
  · have : NeZero (k + 1) := ⟨Nat.succ_ne_zero k⟩
    rw [Z_dir]; exact Real.exp_pos _
  · have : NeZero (k + 1) := ⟨Nat.succ_ne_zero k⟩
    exact (E_dir (k + 1) _ _ _ _).symm

#print axioms hardened_v2_data_trivial

end QGContinuumTargetHardened
