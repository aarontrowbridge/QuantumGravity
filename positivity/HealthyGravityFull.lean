import Mathlib

/-!
# General-Measure Health Criterion for Matter-Dressed Gravity

This file upgrades `HealthyGravity.lean` from finite positive measures (`[IsFiniteMeasure σ]`)
and finitely many complex poles to **arbitrary** positive measures `σ : Measure ℝ`
(including **infinite total weight** `σ Set.univ = ⊤`, as in a 2D UV CFT with marginal
spectral density `dσ(μ) = (c / μ) dμ` in squared mass `μ = m²`)
satisfying only:
* positivity of support: `∀ᵐ μ ∂σ, 0 < μ`, and
* the Stieltjes/Herglotz convergence condition: `Integrable (fun μ : ℝ => 1 / (1 + μ)) σ`.

We define the spin-2 inverse-propagator dressing with local Weyl² counterterm `c_Weyl ≥ 0`:
* `F2 K c_Weyl σ p = K - c_Weyl * p - ∫ μ, p / (p + μ) ∂σ` (Euclidean momentum `p ≥ 0`),
* `F2c K c_Weyl σ s = K + c_Weyl * s + ∫ μ, s / (μ - s) ∂σ` (complex plane `s = -p`),
and the spin-0 Starobinsky (`+R²`) sign-flipped counterpart:
* `F0 K0 c_R σ0 p = K0 + c_R * p + ∫ μ, p / (p + μ) ∂σ0`,
* `F0c K0 c_R σ0 s = K0 - c_R * s - ∫ μ, s / (μ - s) ∂σ0`.

## Main results

1. `integrable_inv_one_add_of_isFiniteMeasure`: any finite positive measure automatically
   satisfies the Herglotz convergence condition, recovering the finite-measure setting as a corollary.
2. `integrable_ratio_general`, `integrable_complex_ratio_general`: integrability of the
   Euclidean kernel `p / (p + μ)` for all `p ≥ 0` and complex kernel `s / (μ - s)` for all
   `s.im ≠ 0` under only `hpos` and `hint`.
3. `tendsto_lintegral_ratio`, `tendsto_integral_ratio_of_infinite`,
   `tendsto_integral_ratio_of_finite`: monotone convergence of the spectral integral to
   `σ Set.univ` in `ℝ≥0∞` (diverging to `+∞` when `σ Set.univ = ⊤`, converging to
   `(σ Set.univ).toReal` when `σ Set.univ < ⊤`).
4. `healthy2_iff_general`: for `K > 0`, `c_Weyl ≥ 0`,
   `(∀ p, 0 ≤ p → 0 < F2 K c_Weyl σ p) ↔ c_Weyl = 0 ∧ σ Set.univ ≤ ENNReal.ofReal K`.
5. `strictAntiOn_F2`, `exists_unique_ghost_pole_of_unhealthy`, `infinite_weight_always_ghost`,
   `weyl_sq_always_ghost`: strict monotonicity on `[0, ∞)` and existence/uniqueness of the
   Euclidean ghost pole `p_* > 0` whenever `c_Weyl > 0` or `ENNReal.ofReal K < σ Set.univ`.
6. `exact_closure_equivalence_general`, `no_healthy_uniform_approx_of_infinite_weight`,
   `truncation_eventually_ghost`: general closure equivalence and impossibility of healthy
   uniform finite approximations when `σ Set.univ = ⊤`.
7. `no_complex_zero_general`: Herglotz complex zero-freeness `F2c K c_Weyl σ s ≠ 0` for all
   `s.im ≠ 0` and arbitrary (possibly infinite-weight) `σ`.
8. `spin0_unconditionally_healthy`: unconditional absence of both Euclidean (`p ≥ 0`) and
   complex (`s.im ≠ 0`) zeros for `F0` / `F0c`, even when `c_R > 0` and `σ0 Set.univ = ⊤`.
9. `two_dim_cft_measure_example`: concrete 2D UV CFT witness (marginal `dσ(μ) = (c / μ) dμ`
   on `[1, ∞)` in squared mass `μ = m²`) with `σ Set.univ = ⊤`, satisfying `hpos` and `hint`,
   hence forcing a unique spin-2 Euclidean ghost pole and no complex zeros.
10. **True 4D UV CFT subtracted regime (`Section 7`):** in 4D, `ρ₂(μ) ~ c μ²` in squared mass
    `μ = m²` gives constant density `dσ(μ) = c dμ`, which violates `hint`
    (`four_dim_cft_violates_hint`). Subtracting the logarithmic UV divergence yields
    `F4d K a M2 p = K + a * p * Real.log (p / M2)` and its analytic continuation
    `F4dc K a M2 s = K - a * s * Complex.log (-s / M2)`, exhibiting a sharp phase transition
    at `M2 = e * K / a`:
    * `F4d_strictly_pos_of_small_M2` and `F4dc_exists_complex_zero_of_small_M2`: for
      `M2 < e * K / a`, `F4d > 0` on `(0, ∞)` (no real Euclidean zeros), while `F4dc` develops
      a complex-conjugate Lee–Wick ghost pair `s, conj s` with `s.im > 0`.
    * `F4d_two_real_tachyons_of_large_M2`, `F4d_exact_two_real_zeros`, and
      `F4dc_no_complex_zero_of_large_M2`: for `e * K / a < M2`, `F4d` has **exact** two distinct
      real Euclidean tachyon-ghost poles `0 < p₁ < M2 / e < p₂ < M2`, and `F4dc` has NO complex
      zeros off the real axis.
-/

open MeasureTheory Filter Topology

namespace HealthyGravityFull

/-! ### Definitions -/

/-- Spin-2 inverse-propagator dressing at squared Euclidean momentum `p ≥ 0`,
with Newton constant `K = 1 / G`, local Weyl² coupling `c_Weyl ≥ 0`, and spectral measure `σ`. -/
noncomputable def F2 (K c_Weyl : ℝ) (σ : Measure ℝ) (p : ℝ) : ℝ :=
  K - c_Weyl * p - ∫ μ, p / (p + μ) ∂σ

/-- Analytic continuation of `F2` to `ℂ \ [0, ∞)` with `s = -p`. -/
noncomputable def F2c (K c_Weyl : ℝ) (σ : Measure ℝ) (s : ℂ) : ℂ :=
  (K : ℂ) + (c_Weyl : ℂ) * s + ∫ μ, (s / ((μ : ℂ) - s)) ∂σ

/-- Spin-0 Starobinsky (`+R²`) sign-flipped dressing at squared Euclidean momentum `p ≥ 0`. -/
noncomputable def F0 (K0 c_R : ℝ) (σ0 : Measure ℝ) (p : ℝ) : ℝ :=
  K0 + c_R * p + ∫ μ, p / (p + μ) ∂σ0

/-- Analytic continuation of `F0` to `ℂ \ [0, ∞)` with `s = -p`. -/
noncomputable def F0c (K0 c_R : ℝ) (σ0 : Measure ℝ) (s : ℂ) : ℂ :=
  (K0 : ℂ) - (c_R : ℂ) * s - ∫ μ, (s / ((μ : ℂ) - s)) ∂σ0

/-! ### Section 1: Finite-measure recovery and general integrability -/

lemma ratio_bounds {p μ : ℝ} (hp : 0 ≤ p) (hμ : 0 < μ) :
    0 ≤ p / (p + μ) ∧ p / (p + μ) < 1 :=
  ⟨by positivity, by rw [div_lt_one (by positivity)]; linarith⟩

lemma ratio_le_max_mul_inv_one_add {p μ : ℝ} (hp : 0 ≤ p) (hμ : 0 < μ) :
    p / (p + μ) ≤ max p 1 * (1 / (1 + μ)) := by
  have h1 : 0 < 1 + μ := by linarith
  have h2 : 0 < p + μ := by linarith
  rw [mul_one_div, div_le_div_iff₀ h2 h1]
  rcases le_total p 1 with hp1 | hp1
  · rw [max_eq_right hp1]
    nlinarith
  · rw [max_eq_left hp1]
    nlinarith

lemma ratio_mono_in_p {p q μ : ℝ} (hp : 0 ≤ p) (hpq : p ≤ q) (hμ : 0 < μ) :
    p / (p + μ) ≤ q / (q + μ) := by
  have h1 : 0 < p + μ := by linarith
  have h2 : 0 < q + μ := by linarith
  rw [div_le_div_iff₀ h1 h2]
  nlinarith

lemma ratio_strictMono_in_p {p q μ : ℝ} (hp : 0 ≤ p) (hpq : p < q) (hμ : 0 < μ) :
    p / (p + μ) < q / (q + μ) := by
  have h1 : 0 < p + μ := by linarith
  have h2 : 0 < q + μ := by linarith
  rw [div_lt_div_iff₀ h1 h2]
  nlinarith

lemma aestronglyMeasurable_ratio (σ : Measure ℝ) (p : ℝ) :
    AEStronglyMeasurable (fun μ : ℝ => p / (p + μ)) σ :=
  (measurable_const.div (measurable_const.add measurable_id)).aestronglyMeasurable

lemma aestronglyMeasurable_complex_ratio (σ : Measure ℝ) (s : ℂ) :
    AEStronglyMeasurable (fun μ : ℝ => s / ((μ : ℂ) - s)) σ :=
  (measurable_const.div
    (Complex.continuous_ofReal.measurable.sub measurable_const)).aestronglyMeasurable

/-- Any finite positive measure automatically satisfies the Herglotz convergence condition. -/
lemma integrable_inv_one_add_of_isFiniteMeasure {σ : Measure ℝ} [IsFiniteMeasure σ]
    (hpos : ∀ᵐ μ ∂σ, 0 < μ) :
    Integrable (fun μ : ℝ => 1 / (1 + μ)) σ := by
  refine Integrable.of_bound
    (measurable_const.div (measurable_const.add measurable_id)).aestronglyMeasurable 1 ?_
  filter_upwards [hpos] with μ hμ
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  rw [div_le_one (by linarith)]
  linarith

/-- Under `hpos` and `hint`, the Euclidean kernel `p / (p + μ)` is integrable for every `p ≥ 0`. -/
lemma integrable_ratio_general {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) {p : ℝ} (hp : 0 ≤ p) :
    Integrable (fun μ : ℝ => p / (p + μ)) σ := by
  refine Integrable.mono' (hint.const_mul (max p 1)) (aestronglyMeasurable_ratio σ p) ?_
  filter_upwards [hpos] with μ hμ
  rw [Real.norm_eq_abs, abs_of_nonneg (ratio_bounds hp hμ).1]
  exact ratio_le_max_mul_inv_one_add hp hμ

lemma norm_sub_ge_abs_im (μ : ℝ) (s : ℂ) : |s.im| ≤ ‖(μ : ℂ) - s‖ := by
  have h1 : |((μ : ℂ) - s).im| ≤ ‖(μ : ℂ) - s‖ := Complex.abs_im_le_norm ((μ : ℂ) - s)
  simpa [Complex.sub_im, Complex.ofReal_im, abs_neg] using h1

lemma complex_sub_ne_zero_of_im_ne_zero (μ : ℝ) {s : ℂ} (hs : s.im ≠ 0) :
    (μ : ℂ) - s ≠ 0 := by
  intro h0
  have := congrArg Complex.im h0
  simp only [Complex.sub_im, Complex.ofReal_im, zero_sub, Complex.zero_im, neg_eq_zero] at this
  exact hs this

lemma norm_complex_ratio_le {μ : ℝ} (hμ : 0 < μ) {s : ℂ} (hs : s.im ≠ 0) :
    ‖s / ((μ : ℂ) - s)‖ ≤ (‖s‖ * ((1 + ‖s‖) / |s.im| + 1)) * (1 / (1 + μ)) := by
  have him : 0 < |s.im| := abs_pos.mpr hs
  have hsub : |s.im| ≤ ‖(μ : ℂ) - s‖ := norm_sub_ge_abs_im μ s
  have hnorm_pos : 0 < ‖(μ : ℂ) - s‖ := lt_of_lt_of_le him hsub
  have h1μ : 0 < 1 + μ := by linarith
  have htri : μ ≤ ‖(μ : ℂ) - s‖ + ‖s‖ := by
    have hnormμ : ‖(μ : ℂ)‖ = μ := by
      rw [Complex.norm_real, Real.norm_eq_abs, abs_of_pos hμ]
    calc μ = ‖(μ : ℂ)‖ := hnormμ.symm
      _ = ‖((μ : ℂ) - s) + s‖ := by ring_nf
      _ ≤ ‖(μ : ℂ) - s‖ + ‖s‖ := norm_add_le _ _
  have h1le : 1 ≤ ‖(μ : ℂ) - s‖ / |s.im| := (one_le_div him).mpr hsub
  have hdenom : 1 + μ ≤ ((1 + ‖s‖) / |s.im| + 1) * ‖(μ : ℂ) - s‖ := by
    have hnonneg : 0 ≤ 1 + ‖s‖ := by positivity
    calc 1 + μ
        ≤ 1 + (‖(μ : ℂ) - s‖ + ‖s‖) := by linarith
      _ = (1 + ‖s‖) * 1 + ‖(μ : ℂ) - s‖ := by ring
      _ ≤ (1 + ‖s‖) * (‖(μ : ℂ) - s‖ / |s.im|) + ‖(μ : ℂ) - s‖ := by
          gcongr
      _ = ((1 + ‖s‖) / |s.im| + 1) * ‖(μ : ℂ) - s‖ := by ring
  rw [norm_div, mul_one_div, div_le_div_iff₀ hnorm_pos h1μ]
  calc ‖s‖ * (1 + μ)
      ≤ ‖s‖ * (((1 + ‖s‖) / |s.im| + 1) * ‖(μ : ℂ) - s‖) :=
        mul_le_mul_of_nonneg_left hdenom (norm_nonneg s)
    _ = ‖s‖ * ((1 + ‖s‖) / |s.im| + 1) * ‖(μ : ℂ) - s‖ := by ring

/-- Under `hpos` and `hint`, the complex kernel `s / (μ - s)` is integrable for every `s.im ≠ 0`. -/
lemma integrable_complex_ratio_general {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) {s : ℂ} (hs : s.im ≠ 0) :
    Integrable (fun μ : ℝ => s / ((μ : ℂ) - s)) σ := by
  refine Integrable.mono'
    (hint.const_mul (‖s‖ * ((1 + ‖s‖) / |s.im| + 1)))
    (aestronglyMeasurable_complex_ratio σ s) ?_
  filter_upwards [hpos] with μ hμ
  exact norm_complex_ratio_le hμ hs

/-- On the negative real axis `s = -p` (`p ≥ 0`), `F2c` agrees with `F2`. -/
lemma F2c_neg_ofReal (K c_Weyl : ℝ) (σ : Measure ℝ) (p : ℝ) :
    F2c K c_Weyl σ (-(p : ℂ)) = (F2 K c_Weyl σ p : ℂ) := by
  unfold F2c F2
  have hfun : (fun μ : ℝ => (-(p : ℂ)) / ((μ : ℂ) - (-(p : ℂ)))) =
      fun μ : ℝ => (RCLike.ofReal (-(p / (p + μ))) : ℂ) := by
    funext μ
    change (-(p : ℂ)) / ((μ : ℂ) - (-(p : ℂ))) = ((-(p / (p + μ)) : ℝ) : ℂ)
    push_cast
    rw [sub_neg_eq_add, add_comm (μ : ℂ) (p : ℂ), neg_div]
  rw [hfun, integral_ofReal, integral_neg]
  change (K : ℂ) + (c_Weyl : ℂ) * -(p : ℂ) + ((-(∫ μ, p / (p + μ) ∂σ) : ℝ) : ℂ) = _
  push_cast
  ring

/-- On the negative real axis `s = -p` (`p ≥ 0`), `F0c` agrees with `F0`. -/
lemma F0c_neg_ofReal (K0 c_R : ℝ) (σ0 : Measure ℝ) (p : ℝ) :
    F0c K0 c_R σ0 (-(p : ℂ)) = (F0 K0 c_R σ0 p : ℂ) := by
  unfold F0c F0
  have hfun : (fun μ : ℝ => (-(p : ℂ)) / ((μ : ℂ) - (-(p : ℂ)))) =
      fun μ : ℝ => (RCLike.ofReal (-(p / (p + μ))) : ℂ) := by
    funext μ
    change (-(p : ℂ)) / ((μ : ℂ) - (-(p : ℂ))) = ((-(p / (p + μ)) : ℝ) : ℂ)
    push_cast
    rw [sub_neg_eq_add, add_comm (μ : ℂ) (p : ℂ), neg_div]
  rw [hfun, integral_ofReal, integral_neg]
  change (K0 : ℂ) - (c_R : ℂ) * -(p : ℂ) - ((-(∫ μ, p / (p + μ) ∂σ0) : ℝ) : ℂ) = _
  push_cast
  ring

/-! ### Section 2: Monotone convergence of the spectral integral (finite or infinite weight) -/

/-- Exact relation between the Bochner spectral integral and the `ℝ≥0∞` Lebesgue integral. -/
lemma ofReal_integral_ratio_eq_lintegral {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) {p : ℝ} (hp : 0 ≤ p) :
    ENNReal.ofReal (∫ μ, p / (p + μ) ∂σ) = ∫⁻ μ, ENNReal.ofReal (p / (p + μ)) ∂σ :=
  ofReal_integral_eq_lintegral_ofReal
    (integrable_ratio_general hpos hint hp)
    (hpos.mono fun _ hμ => (ratio_bounds hp hμ).1)

/-- Monotone convergence in `ℝ≥0∞`: as `p → +∞`, the spectral integral exhausts `σ Set.univ`
whether `σ Set.univ` is finite or `⊤`. -/
theorem tendsto_lintegral_ratio {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ) :
    Tendsto (fun p : ℝ => ∫⁻ μ, ENNReal.ofReal (p / (p + μ)) ∂σ) atTop (𝓝 (σ Set.univ)) := by
  let g : ℝ → ENNReal := fun p => ∫⁻ μ, ENNReal.ofReal (p / (p + μ)) ∂σ
  -- Step 1: Convergence along `n : ℕ` via monotone convergence theorem.
  let f : ℕ → ℝ → ENNReal :=
    fun n μ => if 0 < μ then ENNReal.ofReal ((n : ℝ) / ((n : ℝ) + μ)) else 1
  have hf_meas : ∀ n : ℕ, Measurable (f n) := fun n =>
    Measurable.ite (measurableSet_lt measurable_const measurable_id)
      (ENNReal.measurable_ofReal.comp
        (measurable_const.div (measurable_const.add measurable_id)))
      measurable_const
  have hf_mono : Monotone f := by
    intro m n hmn μ
    dsimp [f]
    split_ifs with hμ
    · exact ENNReal.ofReal_le_ofReal
        (ratio_mono_in_p (Nat.cast_nonneg m) (Nat.cast_le.mpr hmn) hμ)
    · exact le_rfl
  have hf_tendsto : ∀ μ : ℝ, Tendsto (fun n : ℕ => f n μ) atTop (𝓝 (1 : ENNReal)) := by
    intro μ
    dsimp [f]
    split_ifs with hμ
    · have h1 : Tendsto (fun n : ℕ => (1 : ℝ) - μ / ((n : ℝ) + μ)) atTop (𝓝 (1 - 0)) :=
        tendsto_const_nhds.sub
          ((tendsto_atTop_add_const_right _ μ tendsto_natCast_atTop_atTop).const_div_atTop μ)
      rw [sub_zero] at h1
      have h2 : Tendsto (fun n : ℕ => (n : ℝ) / ((n : ℝ) + μ)) atTop (𝓝 (1 : ℝ)) := by
        refine h1.congr' ?_
        refine Eventually.of_forall fun n => ?_
        have hden : (n : ℝ) + μ ≠ 0 := by positivity
        field_simp
        ring
      have h3 : Tendsto (fun n : ℕ => ENNReal.ofReal ((n : ℝ) / ((n : ℝ) + μ)))
          atTop (𝓝 (ENNReal.ofReal 1)) :=
        (ENNReal.continuous_ofReal.tendsto 1).comp h2
      simpa [ENNReal.ofReal_one] using h3
    · exact tendsto_const_nhds
  have hnat : Tendsto (fun n : ℕ => g (n : ℝ)) atTop (𝓝 (σ Set.univ)) := by
    have h1 := lintegral_tendsto_of_tendsto_of_monotone (μ := σ)
      (fun n => (hf_meas n).aemeasurable)
      (Eventually.of_forall fun μ => fun m n hmn => hf_mono hmn μ)
      (Eventually.of_forall hf_tendsto)
    simp only [lintegral_one] at h1
    refine h1.congr fun n => ?_
    refine lintegral_congr_ae ?_
    filter_upwards [hpos] with μ hμ
    simp [f, hμ]
  -- Step 2: Squeeze `g (⌊p⌋₊) ≤ g p ≤ σ Set.univ` for `p ≥ 0`.
  have ht_floor : Tendsto (fun p : ℝ => ⌊p⌋₊) atTop atTop := by
    rw [tendsto_atTop_atTop]
    intro n
    exact ⟨(n : ℝ), fun p hp => Nat.le_floor hp⟩
  have hfloor : Tendsto (fun p : ℝ => g (⌊p⌋₊ : ℝ)) atTop (𝓝 (σ Set.univ)) :=
    hnat.comp ht_floor
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hfloor tendsto_const_nhds ?_ ?_
  · filter_upwards [eventually_ge_atTop (0 : ℝ)] with p hp
    refine lintegral_mono_ae ?_
    filter_upwards [hpos] with μ hμ
    exact ENNReal.ofReal_le_ofReal
      (ratio_mono_in_p (Nat.cast_nonneg _) (Nat.floor_le hp) hμ)
  · filter_upwards [eventually_ge_atTop (0 : ℝ)] with p hp
    calc g p ≤ ∫⁻ _μ, (1 : ENNReal) ∂σ := by
          refine lintegral_mono_ae ?_
          filter_upwards [hpos] with μ hμ
          rw [← ENNReal.ofReal_one]
          exact ENNReal.ofReal_le_ofReal (ratio_bounds hp hμ).2.le
      _ = σ Set.univ := lintegral_one

/-- When `σ Set.univ = ⊤`, the Euclidean spectral integral diverges to `+∞`. -/
theorem tendsto_integral_ratio_of_infinite {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) (hinf : σ Set.univ = ⊤) :
    Tendsto (fun p : ℝ => ∫ μ, p / (p + μ) ∂σ) atTop atTop := by
  have hlin : Tendsto (fun p : ℝ => ∫⁻ μ, ENNReal.ofReal (p / (p + μ)) ∂σ) atTop (𝓝 ⊤) := by
    simpa [hinf] using tendsto_lintegral_ratio hpos
  rw [tendsto_atTop]
  intro M
  have hgt : ∀ᶠ p in atTop, ENNReal.ofReal M < ∫⁻ μ, ENNReal.ofReal (p / (p + μ)) ∂σ :=
    hlin.eventually (Ioi_mem_nhds ENNReal.ofReal_lt_top)
  filter_upwards [eventually_ge_atTop (0 : ℝ), hgt] with p hp hlt
  rw [← ofReal_integral_ratio_eq_lintegral hpos hint hp] at hlt
  by_contra hnot
  exact not_lt_of_ge (ENNReal.ofReal_le_ofReal (le_of_not_ge hnot)) hlt

/-- When `σ Set.univ < ⊤`, the Euclidean spectral integral converges to `(σ Set.univ).toReal`. -/
theorem tendsto_integral_ratio_of_finite {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) (hfin : σ Set.univ < ⊤) :
    Tendsto (fun p : ℝ => ∫ μ, p / (p + μ) ∂σ) atTop (𝓝 (σ Set.univ).toReal) := by
  have h1 : Tendsto (fun p : ℝ => (∫⁻ μ, ENNReal.ofReal (p / (p + μ)) ∂σ).toReal)
      atTop (𝓝 (σ Set.univ).toReal) :=
    (ENNReal.tendsto_toReal hfin.ne).comp (tendsto_lintegral_ratio hpos)
  refine h1.congr' ?_
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with p hp
  rw [← ofReal_integral_ratio_eq_lintegral hpos hint hp]
  exact ENNReal.toReal_ofReal (integral_nonneg_of_ae (hpos.mono fun _ hμ => (ratio_bounds hp hμ).1))

/-! ### Section 3: Continuity, strict monotonicity, main spin-2 criterion, and ghost poles -/

lemma continuousOn_spectral_integral {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) :
    ContinuousOn (fun p : ℝ => ∫ μ, p / (p + μ) ∂σ) (Set.Ici 0) := by
  intro p₀ hp₀
  have hp₀' : 0 ≤ p₀ := hp₀
  refine continuousWithinAt_of_dominated
    (bound := fun μ => max (p₀ + 1) 1 * (1 / (1 + μ))) ?_ ?_ (hint.const_mul _) ?_
  · exact Eventually.of_forall fun p => aestronglyMeasurable_ratio σ p
  · have hmem : Set.Ico 0 (p₀ + 1) ∈ 𝓝[Set.Ici 0] p₀ := by
      rw [mem_nhdsWithin]
      refine ⟨Set.Iio (p₀ + 1), isOpen_Iio, show p₀ < p₀ + 1 by linarith, ?_⟩
      intro p ⟨hp1, hp2⟩
      exact ⟨hp2, hp1⟩
    filter_upwards [hmem] with p ⟨hp_lo, hp_hi⟩
    filter_upwards [hpos] with μ hμ
    rw [Real.norm_eq_abs, abs_of_nonneg (ratio_bounds hp_lo hμ).1]
    calc p / (p + μ)
        ≤ max p 1 * (1 / (1 + μ)) := ratio_le_max_mul_inv_one_add hp_lo hμ
      _ ≤ max (p₀ + 1) 1 * (1 / (1 + μ)) := by gcongr
  · filter_upwards [hpos] with μ hμ
    have hden : p₀ + μ ≠ 0 := by linarith
    have hcont : ContinuousAt (fun p : ℝ => p / (p + μ)) p₀ :=
      continuousAt_id.div (continuousAt_id.add continuousAt_const) hden
    exact hcont.continuousWithinAt

lemma continuousOn_F2 (K c_Weyl : ℝ) {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) :
    ContinuousOn (F2 K c_Weyl σ) (Set.Ici 0) := by
  unfold F2
  exact (continuousOn_const.sub (continuousOn_const.mul continuousOn_id)).sub
    (continuousOn_spectral_integral hpos hint)

lemma F2_zero (K c_Weyl : ℝ) (σ : Measure ℝ) : F2 K c_Weyl σ 0 = K := by
  simp [F2]

/-- `F2 K c_Weyl σ` is strictly decreasing on `[0, ∞)` whenever `c_Weyl > 0` or `σ ≠ 0`.
In particular, any Euclidean ghost pole `p_* > 0` is unique. -/
theorem strictAntiOn_F2 {K c_Weyl : ℝ} (hc : 0 ≤ c_Weyl) {σ : Measure ℝ}
    (hpos : ∀ᵐ μ ∂σ, 0 < μ) (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ)
    (hnt : 0 < c_Weyl ∨ σ ≠ 0) :
    StrictAntiOn (F2 K c_Weyl σ) (Set.Ici 0) := by
  intro p hp q hq hpq
  have hp0 : 0 ≤ p := hp
  have hq0 : 0 ≤ q := hq
  have hi_p : Integrable (fun μ => p / (p + μ)) σ := integrable_ratio_general hpos hint hp0
  have hi_q : Integrable (fun μ => q / (q + μ)) σ := integrable_ratio_general hpos hint hq0
  have hle_int : ∫ μ, p / (p + μ) ∂σ ≤ ∫ μ, q / (q + μ) ∂σ :=
    integral_mono_ae hi_p hi_q (hpos.mono fun _ hμ => ratio_mono_in_p hp0 hpq.le hμ)
  unfold F2
  rcases hnt with hc_pos | hσ_ne
  · have : c_Weyl * p < c_Weyl * q := mul_lt_mul_of_pos_left hpq hc_pos
    linarith
  · have hlt_int : ∫ μ, p / (p + μ) ∂σ < ∫ μ, q / (q + μ) ∂σ := by
      have hdiff_pos : 0 < ∫ μ, (q / (q + μ) - p / (p + μ)) ∂σ := by
        have hdiff_int : Integrable (fun μ => q / (q + μ) - p / (p + μ)) σ := hi_q.sub hi_p
        have hdiff_nn : 0 ≤ᵐ[σ] fun μ => q / (q + μ) - p / (p + μ) :=
          hpos.mono fun _ hμ => sub_nonneg.mpr (ratio_mono_in_p hp0 hpq.le hμ)
        rw [integral_pos_iff_support_of_nonneg_ae hdiff_nn hdiff_int]
        have hsupp : σ (Function.support fun μ => q / (q + μ) - p / (p + μ)) = σ Set.univ :=
          measure_congr (hpos.mono fun μ hμ => by
            simp only [Function.mem_support, Set.mem_univ, iff_true]
            exact (sub_pos.mpr (ratio_strictMono_in_p hp0 hpq hμ)).ne')
        rw [hsupp]
        exact Measure.measure_univ_pos.mpr hσ_ne
      rw [integral_sub hi_q hi_p] at hdiff_pos
      linarith
    have : c_Weyl * p ≤ c_Weyl * q := mul_le_mul_of_nonneg_left hpq.le hc
    linarith

/-- **Main General-Measure Spin-2 Health Criterion** (no `[IsFiniteMeasure σ]` assumption):
for `K > 0` and `c_Weyl ≥ 0`, `F2 K c_Weyl σ p > 0` for all `p ≥ 0` if and only if
`c_Weyl = 0` AND `σ Set.univ ≤ ENNReal.ofReal K`. -/
theorem healthy2_iff_general {K c_Weyl : ℝ} (hK : 0 < K) (hc : 0 ≤ c_Weyl)
    {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) :
    (∀ p, 0 ≤ p → 0 < F2 K c_Weyl σ p) ↔ c_Weyl = 0 ∧ σ Set.univ ≤ ENNReal.ofReal K := by
  constructor
  · intro h
    have hc0 : c_Weyl = 0 := by
      rcases eq_or_lt_of_le hc with h0 | hpos_c
      · exact h0.symm
      · exfalso
        have hp : 0 ≤ K / c_Weyl := div_nonneg hK.le hc
        have hF := h (K / c_Weyl) hp
        have hint_nn : 0 ≤ ∫ μ, (K / c_Weyl) / (K / c_Weyl + μ) ∂σ :=
          integral_nonneg_of_ae (hpos.mono fun _ hμ => (ratio_bounds hp hμ).1)
        unfold F2 at hF
        have hmul : c_Weyl * (K / c_Weyl) = K := mul_div_cancel₀ K hpos_c.ne'
        linarith
    refine ⟨hc0, ?_⟩
    refine le_of_tendsto (tendsto_lintegral_ratio hpos) ?_
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with p hp
    have hF := h p hp
    unfold F2 at hF
    rw [hc0, zero_mul, sub_zero] at hF
    rw [← ofReal_integral_ratio_eq_lintegral hpos hint hp]
    exact ENNReal.ofReal_le_ofReal (by linarith)
  · rintro ⟨hc0, hσK⟩ p hp
    unfold F2
    rw [hc0, zero_mul, sub_zero]
    rcases eq_or_ne σ 0 with rfl | hσ_ne
    · simpa using hK
    · have : IsFiniteMeasure σ := ⟨lt_of_le_of_lt hσK ENNReal.ofReal_lt_top⟩
      have hi_ratio : Integrable (fun μ => p / (p + μ)) σ := integrable_ratio_general hpos hint hp
      have hlt : ∫ μ, p / (p + μ) ∂σ < ∫ _μ, (1 : ℝ) ∂σ := by
        have hdiff_pos : 0 < ∫ μ, (1 - p / (p + μ)) ∂σ := by
          have hi : Integrable (fun μ => 1 - p / (p + μ)) σ := (integrable_const _).sub hi_ratio
          have hn : 0 ≤ᵐ[σ] fun μ => 1 - p / (p + μ) :=
            hpos.mono fun _ hμ => sub_nonneg.mpr (ratio_bounds hp hμ).2.le
          rw [integral_pos_iff_support_of_nonneg_ae hn hi]
          have hsupp : σ (Function.support fun μ => 1 - p / (p + μ)) = σ Set.univ :=
            measure_congr (hpos.mono fun μ hμ => by
              simp only [Function.mem_support, Set.mem_univ, iff_true]
              exact (sub_pos.mpr (ratio_bounds hp hμ).2).ne')
          rw [hsupp]
          exact Measure.measure_univ_pos.mpr hσ_ne
        rw [integral_sub (integrable_const _) hi_ratio] at hdiff_pos
        linarith
      have hreal : (σ Set.univ).toReal ≤ K := by
        calc (σ Set.univ).toReal
            ≤ (ENNReal.ofReal K).toReal := ENNReal.toReal_mono ENNReal.ofReal_ne_top hσK
          _ = K := ENNReal.toReal_ofReal hK.le
      simp only [integral_const, smul_eq_mul, mul_one, Measure.real_def] at hlt
      linarith

/-- Whenever the health criterion fails (`c_Weyl > 0` or `σ Set.univ > ENNReal.ofReal K`),
`F2 K c_Weyl σ` has a **unique** Euclidean ghost pole `p_* > 0`. -/
theorem exists_unique_ghost_pole_of_unhealthy {K c_Weyl : ℝ} (hK : 0 < K) (hc : 0 ≤ c_Weyl)
    {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ)
    (hunhealthy : 0 < c_Weyl ∨ ENNReal.ofReal K < σ Set.univ) :
    ∃! p : ℝ, 0 < p ∧ F2 K c_Weyl σ p = 0 := by
  have hneg_exists : ∃ p₁ : ℝ, 0 < p₁ ∧ F2 K c_Weyl σ p₁ < 0 := by
    rcases hunhealthy with hc_pos | hσ_gt
    · refine ⟨(K + 1) / c_Weyl, by positivity, ?_⟩
      have hp₁ : 0 ≤ (K + 1) / c_Weyl := by positivity
      have hint_nn : 0 ≤ ∫ μ, ((K + 1) / c_Weyl) / ((K + 1) / c_Weyl + μ) ∂σ :=
        integral_nonneg_of_ae (hpos.mono fun _ hμ => (ratio_bounds hp₁ hμ).1)
      unfold F2
      have hmul : c_Weyl * ((K + 1) / c_Weyl) = K + 1 := mul_div_cancel₀ (K + 1) hc_pos.ne'
      linarith
    · have hgt : ∀ᶠ p in atTop, ENNReal.ofReal K < ∫⁻ μ, ENNReal.ofReal (p / (p + μ)) ∂σ :=
        (tendsto_lintegral_ratio hpos).eventually (Ioi_mem_nhds hσ_gt)
      obtain ⟨p₁, hp₁_pos, hp₁_gt⟩ := ((eventually_gt_atTop (0 : ℝ)).and hgt).exists
      refine ⟨p₁, hp₁_pos, ?_⟩
      rw [← ofReal_integral_ratio_eq_lintegral hpos hint hp₁_pos.le] at hp₁_gt
      have hK_lt : K < ∫ μ, p₁ / (p₁ + μ) ∂σ := by
        by_contra hnot
        exact not_lt_of_ge (ENNReal.ofReal_le_ofReal (le_of_not_gt hnot)) hp₁_gt
      unfold F2
      have : 0 ≤ c_Weyl * p₁ := mul_nonneg hc hp₁_pos.le
      linarith
  obtain ⟨p₁, hp₁_pos, hp₁_neg⟩ := hneg_exists
  have hcont_neg : ContinuousOn (fun p => -F2 K c_Weyl σ p) (Set.Icc 0 p₁) :=
    ((continuousOn_F2 K c_Weyl hpos hint).mono fun _ (hx : _ ∈ Set.Icc 0 p₁) => hx.1).neg
  have h0_mem : (0 : ℝ) ∈ Set.Icc (-F2 K c_Weyl σ 0) (-F2 K c_Weyl σ p₁) := by
    rw [F2_zero]
    exact ⟨by linarith, by linarith⟩
  obtain ⟨p, hp_mem, hp_eq⟩ := intermediate_value_Icc hp₁_pos.le hcont_neg h0_mem
  have hp_zero : F2 K c_Weyl σ p = 0 := neg_eq_zero.mp hp_eq
  have hp_pos : 0 < p := by
    rcases eq_or_lt_of_le hp_mem.1 with rfl | hlt
    · rw [F2_zero] at hp_zero
      exact absurd hp_zero hK.ne'
    · exact hlt
  have hnt : 0 < c_Weyl ∨ σ ≠ 0 := by
    rcases hunhealthy with hc_pos | hσ_gt
    · exact Or.inl hc_pos
    · refine Or.inr fun h0 => ?_
      rw [h0] at hσ_gt
      simp at hσ_gt
  have hanti : StrictAntiOn (F2 K c_Weyl σ) (Set.Ici 0) :=
    strictAntiOn_F2 hc hpos hint hnt
  refine ⟨p, ⟨hp_pos, hp_zero⟩, ?_⟩
  rintro q ⟨hq_pos, hq_zero⟩
  exact hanti.injOn hq_pos.le hp_pos.le (hq_zero.trans hp_zero.symm)

/-- **Corollary:** Infinite total spectral weight (`σ Set.univ = ⊤`) always produces a unique
Euclidean ghost pole `p_* > 0`, even at `c_Weyl = 0`. -/
theorem infinite_weight_always_ghost {K c_Weyl : ℝ} (hK : 0 < K) (hc : 0 ≤ c_Weyl)
    {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) (hinf : σ Set.univ = ⊤) :
    ∃! p : ℝ, 0 < p ∧ F2 K c_Weyl σ p = 0 :=
  exists_unique_ghost_pole_of_unhealthy hK hc hpos hint
    (Or.inr (by rw [hinf]; exact ENNReal.ofReal_lt_top))

/-- **Corollary:** Any nonzero local Weyl² coupling (`c_Weyl > 0`) always produces a unique
Euclidean ghost pole `p_* > 0`. -/
theorem weyl_sq_always_ghost {K c_Weyl : ℝ} (hK : 0 < K) (hc : 0 < c_Weyl)
    {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) :
    ∃! p : ℝ, 0 < p ∧ F2 K c_Weyl σ p = 0 :=
  exists_unique_ghost_pole_of_unhealthy hK hc.le hpos hint (Or.inl hc)

/-- **General Closure Equivalence:** Two arbitrary (finite or infinite) positive spectral
measures with the same total weight `τ Set.univ = σ Set.univ` have identical health status. -/
theorem exact_closure_equivalence_general {K c_Weyl : ℝ} (hK : 0 < K) (hc : 0 ≤ c_Weyl)
    {σ τ : Measure ℝ}
    (hpos_σ : ∀ᵐ μ ∂σ, 0 < μ) (hint_σ : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ)
    (hpos_τ : ∀ᵐ μ ∂τ, 0 < μ) (hint_τ : Integrable (fun μ : ℝ => 1 / (1 + μ)) τ)
    (h_eq : τ Set.univ = σ Set.univ) :
    (∀ p, 0 ≤ p → 0 < F2 K c_Weyl τ p) ↔ (∀ p, 0 ≤ p → 0 < F2 K c_Weyl σ p) := by
  rw [healthy2_iff_general hK hc hpos_τ hint_τ, healthy2_iff_general hK hc hpos_σ hint_σ, h_eq]

/-- If `σ Set.univ = ⊤`, no healthy positive closure `τ` can approximate `F2 K c_Weyl σ`
uniformly on `[0, ∞)` within any finite tolerance `M`. -/
theorem no_healthy_uniform_approx_of_infinite_weight {K c_Weyl : ℝ} (hc : 0 ≤ c_Weyl)
    {σ τ : Measure ℝ}
    (hpos_σ : ∀ᵐ μ ∂σ, 0 < μ) (hint_σ : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ)
    (hinf : σ Set.univ = ⊤)
    (hhealthy_τ : ∀ p, 0 ≤ p → 0 < F2 K 0 τ p) (M : ℝ) :
    ¬ (∀ p, 0 ≤ p → |F2 K 0 τ p - F2 K c_Weyl σ p| ≤ M) := by
  intro hunif
  have hdiv := tendsto_integral_ratio_of_infinite hpos_σ hint_σ hinf
  obtain ⟨p, hp0, hpbig⟩ :=
    ((eventually_ge_atTop (0 : ℝ)).and (hdiv.eventually_gt_atTop (K + M))).exists
  have hτ_pos := hhealthy_τ p hp0
  have hbd := (abs_le.mp (hunif p hp0)).2
  have hc_nn : 0 ≤ c_Weyl * p := mul_nonneg hc hp0
  unfold F2 at hbd hτ_pos
  linarith

/-- Any sequence of spectral truncations `σ_n` whose total weights diverge to `⊤`
eventually develops a unique Euclidean ghost pole `p_*(n) > 0`. -/
theorem truncation_eventually_ghost {K c_Weyl : ℝ} (hK : 0 < K) (hc : 0 ≤ c_Weyl)
    {σ_seq : ℕ → Measure ℝ}
    (hpos : ∀ n, ∀ᵐ μ ∂(σ_seq n), 0 < μ)
    (hint : ∀ n, Integrable (fun μ : ℝ => 1 / (1 + μ)) (σ_seq n))
    (hdiv : Tendsto (fun n => σ_seq n Set.univ) atTop (𝓝 ⊤)) :
    ∀ᶠ n in atTop, ∃! p : ℝ, 0 < p ∧ F2 K c_Weyl (σ_seq n) p = 0 := by
  filter_upwards [hdiv.eventually (Ioi_mem_nhds ENNReal.ofReal_lt_top)] with n hn
  exact exists_unique_ghost_pole_of_unhealthy hK hc (hpos n) (hint n) (Or.inr hn)

/-! ### Section 4: General-measure Herglotz complex zero-freeness -/

lemma complex_ratio_im (μ : ℝ) (s : ℂ) :
    (s / ((μ : ℂ) - s)).im = s.im * (μ / Complex.normSq ((μ : ℂ) - s)) := by
  rw [Complex.div_im]
  simp only [Complex.sub_re, Complex.ofReal_re, Complex.sub_im, Complex.ofReal_im]
  ring

lemma integrable_im_kernel {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) {s : ℂ} (hs : s.im ≠ 0) :
    Integrable (fun μ : ℝ => μ / Complex.normSq ((μ : ℂ) - s)) σ := by
  have him : Integrable (fun μ : ℝ => (s / ((μ : ℂ) - s)).im) σ :=
    Complex.imCLM.integrable_comp (integrable_complex_ratio_general hpos hint hs)
  have hdiv : Integrable (fun μ : ℝ => (s / ((μ : ℂ) - s)).im / s.im) σ :=
    him.div_const s.im
  refine hdiv.congr (Eventually.of_forall fun μ => ?_)
  dsimp only
  rw [complex_ratio_im, mul_div_cancel_left₀ _ hs]

/-- Exact Herglotz imaginary-part identity for `F2c` with an arbitrary positive measure `σ`. -/
lemma F2c_im (K c_Weyl : ℝ) {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) {s : ℂ} (hs : s.im ≠ 0) :
    (F2c K c_Weyl σ s).im = s.im * (c_Weyl + ∫ μ, μ / Complex.normSq ((μ : ℂ) - s) ∂σ) := by
  unfold F2c
  have hint_c := integrable_complex_ratio_general hpos hint hs
  have him_int : (∫ μ, s / ((μ : ℂ) - s) ∂σ).im =
      ∫ μ, (s / ((μ : ℂ) - s)).im ∂σ :=
    (Complex.imCLM.integral_comp_comm hint_c).symm
  simp only [Complex.add_im, Complex.ofReal_im, Complex.im_ofReal_mul, zero_add]
  rw [him_int]
  have hfun : (fun μ : ℝ => (s / ((μ : ℂ) - s)).im) =
      fun μ : ℝ => s.im * (μ / Complex.normSq ((μ : ℂ) - s)) := by
    funext μ
    exact complex_ratio_im μ s
  rw [hfun, integral_const_mul]
  ring

lemma integral_im_kernel_nonneg {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ) (s : ℂ) :
    0 ≤ ∫ μ, μ / Complex.normSq ((μ : ℂ) - s) ∂σ :=
  integral_nonneg_of_ae (hpos.mono fun _ hμ =>
    div_nonneg hμ.le (Complex.normSq_nonneg _))

lemma integral_im_kernel_pos {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ) (hσ_ne : σ ≠ 0)
    {s : ℂ} (hs : s.im ≠ 0) :
    0 < ∫ μ, μ / Complex.normSq ((μ : ℂ) - s) ∂σ := by
  have hi := integrable_im_kernel hpos hint hs
  have hnn : 0 ≤ᵐ[σ] fun μ : ℝ => μ / Complex.normSq ((μ : ℂ) - s) :=
    hpos.mono fun _ hμ => div_nonneg hμ.le (Complex.normSq_nonneg _)
  rw [integral_pos_iff_support_of_nonneg_ae hnn hi]
  have hsupp : σ (Function.support fun μ => μ / Complex.normSq ((μ : ℂ) - s)) = σ Set.univ :=
    measure_congr (hpos.mono fun μ hμ => by
      have hns : 0 < Complex.normSq ((μ : ℂ) - s) :=
        Complex.normSq_pos.mpr (complex_sub_ne_zero_of_im_ne_zero μ hs)
      simp only [Function.mem_support, Set.mem_univ, iff_true]
      exact (div_pos hμ hns).ne')
  rw [hsupp]
  exact Measure.measure_univ_pos.mpr hσ_ne

/-- **General-Measure Herglotz Complex Zero-Freeness:**
for `K > 0`, `c_Weyl ≥ 0`, and ANY positive measure `σ` satisfying `hpos` and `hint`
(even with `σ Set.univ = ⊤`), `F2c K c_Weyl σ` has NO zeros off the real axis. -/
theorem no_complex_zero_general {K c_Weyl : ℝ} (hK : 0 < K) (hc : 0 ≤ c_Weyl)
    {σ : Measure ℝ} (hpos : ∀ᵐ μ ∂σ, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ)
    {s : ℂ} (hs : s.im ≠ 0) :
    F2c K c_Weyl σ s ≠ 0 := by
  intro h0
  rcases eq_or_lt_of_le hc with hc0 | hc_pos
  · rcases eq_or_ne σ 0 with rfl | hσ_ne
    · have : (K : ℂ) = 0 := by simpa [F2c, ← hc0] using h0
      exact hK.ne' (by exact_mod_cast this)
    · have him := F2c_im K c_Weyl hpos hint hs
      have hpos_int := integral_im_kernel_pos hpos hint hσ_ne hs
      have hsum_pos : 0 < c_Weyl + ∫ μ, μ / Complex.normSq ((μ : ℂ) - s) ∂σ := by linarith
      have hne : (F2c K c_Weyl σ s).im ≠ 0 := by
        rw [him]
        exact mul_ne_zero hs hsum_pos.ne'
      exact hne (by simp [h0])
  · have him := F2c_im K c_Weyl hpos hint hs
    have hnn_int := integral_im_kernel_nonneg hpos s
    have hsum_pos : 0 < c_Weyl + ∫ μ, μ / Complex.normSq ((μ : ℂ) - s) ∂σ := by linarith
    have hne : (F2c K c_Weyl σ s).im ≠ 0 := by
      rw [him]
      exact mul_ne_zero hs hsum_pos.ne'
    exact hne (by simp [h0])

/-! ### Section 5: Spin-0 Starobinsky `+R²` contrast -/

lemma F0c_im (K0 c_R : ℝ) {σ0 : Measure ℝ} (hpos : ∀ᵐ μ ∂σ0, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ0) {s : ℂ} (hs : s.im ≠ 0) :
    (F0c K0 c_R σ0 s).im = -(s.im * (c_R + ∫ μ, μ / Complex.normSq ((μ : ℂ) - s) ∂σ0)) := by
  unfold F0c
  have hint_c := integrable_complex_ratio_general hpos hint hs
  have him_int : (∫ μ, s / ((μ : ℂ) - s) ∂σ0).im =
      ∫ μ, (s / ((μ : ℂ) - s)).im ∂σ0 :=
    (Complex.imCLM.integral_comp_comm hint_c).symm
  simp only [Complex.sub_im, Complex.ofReal_im, Complex.im_ofReal_mul, zero_sub]
  rw [him_int]
  have hfun : (fun μ : ℝ => (s / ((μ : ℂ) - s)).im) =
      fun μ : ℝ => s.im * (μ / Complex.normSq ((μ : ℂ) - s)) := by
    funext μ
    exact complex_ratio_im μ s
  rw [hfun, integral_const_mul]
  ring

/-- **Spin-0 Starobinsky `+R²` Unconditional Health:**
for `K0 > 0`, `c_R ≥ 0`, and ANY positive measure `σ0` satisfying `hpos` and `hint`
(even with `c_R > 0` AND `σ0 Set.univ = ⊤`), `F0` is strictly positive on `[0, ∞)` and
`F0c` has no zeros off the real axis. -/
theorem spin0_unconditionally_healthy {K0 c_R : ℝ} (hK0 : 0 < K0) (hcR : 0 ≤ c_R)
    {σ0 : Measure ℝ} (hpos : ∀ᵐ μ ∂σ0, 0 < μ)
    (hint : Integrable (fun μ : ℝ => 1 / (1 + μ)) σ0) :
    (∀ p, 0 ≤ p → 0 < F0 K0 c_R σ0 p) ∧
    (∀ s : ℂ, s.im ≠ 0 → F0c K0 c_R σ0 s ≠ 0) := by
  constructor
  · intro p hp
    unfold F0
    have h1 : 0 ≤ c_R * p := mul_nonneg hcR hp
    have h2 : 0 ≤ ∫ μ, p / (p + μ) ∂σ0 :=
      integral_nonneg_of_ae (hpos.mono fun _ hμ => (ratio_bounds hp hμ).1)
    linarith
  · intro s hs h0
    rcases eq_or_lt_of_le hcR with hc0 | hc_pos
    · rcases eq_or_ne σ0 0 with rfl | hσ_ne
      · have : (K0 : ℂ) = 0 := by simpa [F0c, ← hc0] using h0
        exact hK0.ne' (by exact_mod_cast this)
      · have him := F0c_im K0 c_R hpos hint hs
        have hpos_int := integral_im_kernel_pos hpos hint hσ_ne hs
        have hsum_pos : 0 < c_R + ∫ μ, μ / Complex.normSq ((μ : ℂ) - s) ∂σ0 := by linarith
        have hne : (F0c K0 c_R σ0 s).im ≠ 0 := by
          rw [him]
          exact neg_ne_zero.mpr (mul_ne_zero hs hsum_pos.ne')
        exact hne (by simp [h0])
    · have him := F0c_im K0 c_R hpos hint hs
      have hnn_int := integral_im_kernel_nonneg hpos s
      have hsum_pos : 0 < c_R + ∫ μ, μ / Complex.normSq ((μ : ℂ) - s) ∂σ0 := by linarith
      have hne : (F0c K0 c_R σ0 s).im ≠ 0 := by
        rw [him]
        exact neg_ne_zero.mpr (mul_ne_zero hs hsum_pos.ne')
      exact hne (by simp [h0])

/-! ### Section 6: Concrete 2D UV CFT infinite-weight witness (marginal `dσ = (c / μ) dμ`) -/

/-- The 2D UV CFT marginal spin-2 spectral measure `dσ(μ) = (c / μ) dμ` supported on `[1, ∞)`
in the squared-mass variable `μ = m²`. -/
noncomputable def twoDimCftMeasure (c : ℝ) : Measure ℝ :=
  (volume.restrict (Set.Ici (1 : ℝ))).withDensity (fun μ => ENNReal.ofReal (c / μ))

lemma twoDimCftMeasure_pos (c : ℝ) : ∀ᵐ μ ∂(twoDimCftMeasure c), 0 < μ := by
  have h1 : ∀ᵐ μ ∂(volume.restrict (Set.Ici (1 : ℝ))), 0 < μ := by
    filter_upwards [ae_restrict_mem measurableSet_Ici] with μ hμ
    linarith [Set.mem_Ici.mp hμ]
  exact withDensity_absolutelyContinuous _ _ h1

lemma twoDimCftMeasure_integrable_inv_one_add {c : ℝ} (hc : 0 < c) :
    Integrable (fun μ : ℝ => 1 / (1 + μ)) (twoDimCftMeasure c) := by
  have hmeas_f : Measurable (fun μ : ℝ => 1 / (1 + μ)) :=
    measurable_const.div (measurable_const.add measurable_id)
  have hmeas_g : Measurable (fun μ : ℝ => ENNReal.ofReal (c / μ)) :=
    ENNReal.measurable_ofReal.comp (measurable_const.div measurable_id)
  refine ⟨hmeas_f.aestronglyMeasurable, ?_⟩
  rw [HasFiniteIntegral, twoDimCftMeasure,
    lintegral_withDensity_eq_lintegral_mul _ hmeas_g hmeas_f.eNorm]
  have hrpow : IntegrableOn (fun μ : ℝ => c * μ ^ (-2 : ℝ)) (Set.Ioi 1) volume :=
    (integrableOn_Ioi_rpow_of_lt (by norm_num : (-2 : ℝ) < -1) (by norm_num : (0 : ℝ) < 1)).const_mul c
  have hlt : ∫⁻ μ in Set.Ici (1 : ℝ), ENNReal.ofReal (c * μ ^ (-2 : ℝ)) < ⊤ := by
    rw [Measure.restrict_congr_set Ioi_ae_eq_Ici.symm]
    have hfin := hrpow.2
    rw [HasFiniteIntegral] at hfin
    refine lt_of_le_of_lt (lintegral_mono_ae ?_) hfin
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with μ hμ
    have hμ0 : 0 < μ := lt_trans zero_lt_one hμ
    have hnn : 0 ≤ c * μ ^ (-2 : ℝ) := mul_nonneg hc.le (Real.rpow_nonneg hμ0.le _)
    rw [Real.eNorm_eq_ofReal hnn]
  refine lt_of_le_of_lt (lintegral_mono_ae ?_) hlt
  filter_upwards [ae_restrict_mem measurableSet_Ici] with μ hμ
  have hμ1 : 1 ≤ μ := hμ
  have hμ0 : 0 < μ := by linarith
  have h1μ : 0 < 1 + μ := by linarith
  have hinv_nn : 0 ≤ 1 / (1 + μ) := by positivity
  dsimp only [Pi.mul_apply]
  rw [Real.eNorm_eq_ofReal hinv_nn, ← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have hrpow_eq : μ ^ (-2 : ℝ) = (μ ^ 2)⁻¹ := by
    rw [show (-2 : ℝ) = -((2 : ℕ) : ℝ) by norm_num, Real.rpow_neg hμ0.le, Real.rpow_natCast]
  rw [hrpow_eq, div_mul_div_comm, mul_one, ← div_eq_mul_inv,
    div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith

lemma twoDimCftMeasure_univ_eq_top {c : ℝ} (hc : 0 < c) : twoDimCftMeasure c Set.univ = ⊤ := by
  rw [twoDimCftMeasure, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    Measure.restrict_congr_set Ioi_ae_eq_Ici.symm]
  by_contra hne
  have hfin : ∫⁻ μ in Set.Ioi (1 : ℝ), ENNReal.ofReal (c / μ) < ⊤ := lt_top_iff_ne_top.mpr hne
  have hint_c : IntegrableOn (fun μ : ℝ => c / μ) (Set.Ioi (1 : ℝ)) volume := by
    refine ⟨(measurable_const.div measurable_id).aestronglyMeasurable, ?_⟩
    rw [HasFiniteIntegral]
    refine lt_of_le_of_lt (lintegral_mono_ae ?_) hfin
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with μ hμ
    have hμ0 : 0 < μ := lt_trans zero_lt_one hμ
    rw [Real.eNorm_eq_ofReal (by positivity)]
  have hint_rpow : IntegrableOn (fun μ : ℝ => μ ^ (-1 : ℝ)) (Set.Ioi (1 : ℝ)) volume := by
    refine (hint_c.const_mul c⁻¹).congr ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with μ _
    rw [Real.rpow_neg_one, ← mul_div_assoc, inv_mul_cancel₀ hc.ne', one_div]
  have hnot := (integrableOn_Ioi_rpow_iff (by norm_num : (0 : ℝ) < 1)).mp hint_rpow
  norm_num at hnot

/-- **Concrete 2D UV CFT Infinite-Weight Witness (marginal `dσ = (c / μ) dμ`):**
the measure `dσ(μ) = (c / μ) dμ` on `[1, ∞)` (`c > 0`, squared mass `μ = m²`) satisfies
positivity and the Stieltjes/Herglotz convergence condition `hint`, has infinite total weight
`σ Set.univ = ⊤`, and therefore forces a unique Euclidean ghost pole `p_* > 0` in
`F2 K 0 (twoDimCftMeasure c)` (while still having no complex poles off the real axis, and being
unconditionally healthy in the spin-0 `+R²` channel `F0` / `F0c`). -/
theorem two_dim_cft_measure_example {K c : ℝ} (hK : 0 < K) (hc : 0 < c) :
    (∀ᵐ μ ∂(twoDimCftMeasure c), 0 < μ) ∧
    Integrable (fun μ : ℝ => 1 / (1 + μ)) (twoDimCftMeasure c) ∧
    twoDimCftMeasure c Set.univ = ⊤ ∧
    (∃! p : ℝ, 0 < p ∧ F2 K 0 (twoDimCftMeasure c) p = 0) ∧
    (∀ s : ℂ, s.im ≠ 0 → F2c K 0 (twoDimCftMeasure c) s ≠ 0) := by
  have hpos := twoDimCftMeasure_pos c
  have hint := twoDimCftMeasure_integrable_inv_one_add hc
  have hinf := twoDimCftMeasure_univ_eq_top hc
  exact ⟨hpos, hint, hinf,
    infinite_weight_always_ghost hK le_rfl hpos hint hinf,
    fun s hs => no_complex_zero_general hK le_rfl hpos hint hs⟩

/-! ### Section 7: True 4D UV CFT subtracted case (`dσ = c dμ`, `F4d`, and `F4dc`) -/

/-- The true 4D UV CFT spin-2 spectral measure `dσ_4D(μ) = c dμ` supported on `[1, ∞)`
in the squared-mass variable `μ = m²` (arising from `ρ₂(μ) ~ c μ²`). -/
noncomputable def fourDimCftMeasure (c : ℝ) : Measure ℝ :=
  (volume.restrict (Set.Ici (1 : ℝ))).withDensity (fun _ => ENNReal.ofReal c)

/-- A true 4D UV CFT (`dσ(μ) = c dμ`, `c > 0`) violates the unsubtracted Stieltjes/Herglotz
convergence condition `hint : Integrable (fun μ => 1 / (1 + μ)) σ`. -/
theorem four_dim_cft_violates_hint {c : ℝ} (hc : 0 < c) :
    ¬ Integrable (fun μ : ℝ => 1 / (1 + μ)) (fourDimCftMeasure c) := by
  intro hint
  have hmeas_f : Measurable (fun μ : ℝ => 1 / (1 + μ)) :=
    measurable_const.div (measurable_const.add measurable_id)
  have hfin : ∫⁻ μ in Set.Ioi (1 : ℝ), ENNReal.ofReal (c / (1 + μ)) < ⊤ := by
    have h1 := hint.2
    rw [HasFiniteIntegral, fourDimCftMeasure,
      lintegral_withDensity_eq_lintegral_mul _ measurable_const hmeas_f.eNorm,
      Measure.restrict_congr_set Ioi_ae_eq_Ici.symm] at h1
    refine lt_of_le_of_lt (lintegral_mono_ae ?_) h1
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with μ hμ
    have hμ0 : 0 < μ := lt_trans zero_lt_one hμ
    have h1μ : 0 < 1 + μ := by linarith
    dsimp only [Pi.mul_apply]
    rw [Real.eNorm_eq_ofReal (by positivity), ← ENNReal.ofReal_mul hc.le, mul_one_div]
  have hint_rpow : IntegrableOn (fun μ : ℝ => μ ^ (-1 : ℝ)) (Set.Ioi (1 : ℝ)) volume := by
    refine ⟨(measurable_id.pow_const (-1 : ℝ)).aestronglyMeasurable, ?_⟩
    rw [HasFiniteIntegral]
    have hlt_scaled : ENNReal.ofReal (2 / c) *
        ∫⁻ μ in Set.Ioi (1 : ℝ), ENNReal.ofReal (c / (1 + μ)) < ⊤ :=
      ENNReal.mul_lt_top ENNReal.ofReal_lt_top hfin
    have hmeas_g : Measurable (fun μ : ℝ => ENNReal.ofReal (c / (1 + μ))) :=
      ENNReal.measurable_ofReal.comp (measurable_const.div (measurable_const.add measurable_id))
    rw [← lintegral_const_mul _ hmeas_g] at hlt_scaled
    refine lt_of_le_of_lt (lintegral_mono_ae ?_) hlt_scaled
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with μ hμ
    have hμ1 : 1 < μ := hμ
    have hμ0 : 0 < μ := lt_trans zero_lt_one hμ1
    have h1μ : 0 < 1 + μ := by linarith
    rw [Real.rpow_neg_one, Real.eNorm_eq_ofReal (by positivity),
      ← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [div_mul_div_comm, ← one_div, div_le_div_iff₀ hμ0 (by positivity)]
    nlinarith
  have hnot := (integrableOn_Ioi_rpow_iff (by norm_num : (0 : ℝ) < 1)).mp hint_rpow
  norm_num at hnot

/-- Subtracted 4D UV CFT spin-2 inverse-propagator dressing at squared Euclidean momentum `p > 0`:
`F4d K a M2 p = K + a * p * log (p / M2)` (`K > 0, a > 0, M2 > 0`). -/
noncomputable def F4d (K a M2 p : ℝ) : ℝ :=
  K + a * p * Real.log (p / M2)

/-- Analytic continuation of `F4d` to `ℂ \ [0, ∞)` via `s = -p`:
`F4dc K a M2 s = K - a * s * log (-s / M2)`. -/
noncomputable def F4dc (K a M2 : ℝ) (s : ℂ) : ℂ :=
  (K : ℂ) - (a : ℂ) * s * Complex.log (-s / (M2 : ℂ))

/-- On the negative real axis `s = -p` (`p > 0`), `F4dc` agrees with `F4d`. -/
lemma F4dc_neg_ofReal {K a M2 p : ℝ} (hM2 : 0 < M2) (hp : 0 < p) :
    F4dc K a M2 (-(p : ℂ)) = (F4d K a M2 p : ℂ) := by
  unfold F4dc F4d
  have harg : -(-(p : ℂ)) / (M2 : ℂ) = ((p / M2 : ℝ) : ℂ) := by
    push_cast
    ring
  rw [harg, ← Complex.ofReal_log (div_nonneg hp.le hM2.le)]
  push_cast
  ring

/-- Schwarz reflection symmetry of `F4dc` off the real axis. -/
lemma F4dc_conj {K a M2 : ℝ} (hM2 : 0 < M2) {s : ℂ} (hs : s.im ≠ 0) :
    F4dc K a M2 (starRingEnd ℂ s) = starRingEnd ℂ (F4dc K a M2 s) := by
  unfold F4dc
  have hne_pi : (-s / (M2 : ℂ)).arg ≠ Real.pi := by
    rw [ne_eq, Complex.arg_eq_pi_iff]
    intro ⟨_, him⟩
    have him' : (-s / (M2 : ℂ)).im = -s.im / M2 := by
      rw [Complex.div_ofReal_im, Complex.neg_im]
    rw [him', div_eq_zero_iff] at him
    exact him.elim (neg_ne_zero.mpr hs) hM2.ne'
  have hdiv : -(starRingEnd ℂ s) / (M2 : ℂ) = starRingEnd ℂ (-s / (M2 : ℂ)) := by
    rw [map_div₀, map_neg, Complex.conj_ofReal]
  rw [hdiv, Complex.log_conj _ hne_pi]
  simp only [map_sub, map_mul, Complex.conj_ofReal]

lemma mul_log_ge_neg_exp_neg_one {x : ℝ} (hx : 0 < x) :
    -(Real.exp 1)⁻¹ ≤ x * Real.log x := by
  have he : 0 < Real.exp 1 := Real.exp_pos 1
  have hu : 0 < (Real.exp 1 * x)⁻¹ := inv_pos.mpr (mul_pos he hx)
  have hlog : Real.log ((Real.exp 1 * x)⁻¹) ≤ (Real.exp 1 * x)⁻¹ - 1 :=
    Real.log_le_sub_one_of_pos hu
  rw [Real.log_inv, Real.log_mul he.ne' hx.ne', Real.log_exp] at hlog
  have h1 : -Real.log x ≤ (Real.exp 1 * x)⁻¹ := by linarith
  have h2 := mul_le_mul_of_nonneg_left h1 hx.le
  have h3 : x * (Real.exp 1 * x)⁻¹ = (Real.exp 1)⁻¹ := by
    field_simp [he.ne', hx.ne']
  linarith

lemma F4d_at_min (K a M2 : ℝ) (hM2 : 0 < M2) :
    F4d K a M2 (M2 / Real.exp 1) = K - a * M2 / Real.exp 1 := by
  unfold F4d
  have he : 0 < Real.exp 1 := Real.exp_pos 1
  have hdiv : (M2 / Real.exp 1) / M2 = (Real.exp 1)⁻¹ := by
    field_simp [hM2.ne', he.ne']
  rw [hdiv, Real.log_inv, Real.log_exp]
  ring

lemma F4d_at_M2 (K a M2 : ℝ) (hM2 : 0 < M2) :
    F4d K a M2 M2 = K := by
  unfold F4d
  rw [div_self hM2.ne', Real.log_one, mul_zero, add_zero]

lemma F4d_at_zero (K a M2 : ℝ) : F4d K a M2 0 = K := by
  simp [F4d]

lemma continuous_F4d (K a M2 : ℝ) : Continuous (F4d K a M2) := by
  by_cases hM : M2 = 0
  · have hfun : F4d K a M2 = fun _ => K := by
      funext p
      simp [F4d, hM]
    rw [hfun]
    exact continuous_const
  · have hfun : F4d K a M2 = fun p => K + a * (p * Real.log p) - a * Real.log M2 * p := by
      funext p
      unfold F4d
      by_cases hp : p = 0
      · simp [hp]
      · rw [Real.log_div hp hM]
        ring
    rw [hfun]
    exact (continuous_const.add (continuous_const.mul Real.continuous_mul_log)).sub
      (continuous_const.mul continuous_id)

lemma hasDerivAt_F4d (K a M2 : ℝ) {p : ℝ} (hM2 : 0 < M2) (hp : 0 < p) :
    HasDerivAt (F4d K a M2) (a * (Real.log (p / M2) + 1)) p := by
  have h1 : HasDerivAt (fun x : ℝ => a * x) a p := by
    simpa using (hasDerivAt_id p).const_mul a
  have h2 : HasDerivAt (fun x : ℝ => Real.log (x / M2)) (p⁻¹) p := by
    have hdiv : HasDerivAt (fun x : ℝ => x / M2) (1 / M2) p := (hasDerivAt_id p).div_const M2
    have hlog := hdiv.log (div_pos hp hM2).ne'
    convert hlog using 1
    field_simp [hp.ne', hM2.ne']
  have h3 := (h1.mul h2).const_add K
  have hfun : (fun x : ℝ => K + ((fun x => a * x) * fun x => Real.log (x / M2)) x) = F4d K a M2 := by
    funext x
    simp [F4d]
  rw [hfun] at h3
  convert h3 using 1
  field_simp [hp.ne']

/-- **4D UV CFT Lemma 1 (No Real Euclidean Poles for Small `M2`):**
when `M2 < e * K / a`, `F4d K a M2 p > 0` for every `p > 0`. -/
theorem F4d_strictly_pos_of_small_M2 {K a M2 : ℝ} (ha : 0 < a) (hM2 : 0 < M2)
    (hsmall : M2 < Real.exp 1 * K / a) :
    ∀ p, 0 < p → 0 < F4d K a M2 p := by
  intro p hp
  have he : 0 < Real.exp 1 := Real.exp_pos 1
  have hmin := mul_log_ge_neg_exp_neg_one (div_pos hp hM2)
  have hscaled : a * M2 * (-(Real.exp 1)⁻¹) ≤ a * M2 * ((p / M2) * Real.log (p / M2)) :=
    mul_le_mul_of_nonneg_left hmin (mul_pos ha hM2).le
  have hmul : a * M2 * ((p / M2) * Real.log (p / M2)) = a * p * Real.log (p / M2) := by
    field_simp [hM2.ne']
  have hlt : a * M2 / Real.exp 1 < K := by
    have h1 : a * M2 < Real.exp 1 * K := (lt_div_iff₀' ha).mp hsmall
    rw [div_lt_iff₀ he]
    linarith
  unfold F4d
  rw [← hmul]
  have hneg : a * M2 * (-(Real.exp 1)⁻¹) = -(a * M2 / Real.exp 1) := by
    rw [div_eq_mul_inv]
    ring
  linarith

/-- **4D UV CFT Theorem 2 (Two Distinct Real Euclidean Tachyon-Ghost Poles for Large `M2`):**
when `e * K / a < M2`, there exist two distinct real Euclidean zeros
`0 < p₁ < M2 / e < p₂ < M2` of `F4d K a M2`. -/
theorem F4d_two_real_tachyons_of_large_M2 {K a M2 : ℝ} (hK : 0 < K) (ha : 0 < a) (hM2 : 0 < M2)
    (hlarge : Real.exp 1 * K / a < M2) :
    ∃ p₁ p₂ : ℝ, 0 < p₁ ∧ p₁ < M2 / Real.exp 1 ∧ M2 / Real.exp 1 < p₂ ∧ p₂ < M2 ∧
      F4d K a M2 p₁ = 0 ∧ F4d K a M2 p₂ = 0 := by
  have he : 0 < Real.exp 1 := Real.exp_pos 1
  have h1lt_e : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr zero_lt_one
  have hmin_pos : 0 < M2 / Real.exp 1 := div_pos hM2 he
  have hmin_lt_M2 : M2 / Real.exp 1 < M2 := (div_lt_iff₀ he).mpr (by nlinarith)
  have hmin_neg : F4d K a M2 (M2 / Real.exp 1) < 0 := by
    rw [F4d_at_min K a M2 hM2]
    have h1 : Real.exp 1 * K < a * M2 := (div_lt_iff₀' ha).mp hlarge
    have h2 : K < a * M2 / Real.exp 1 := (lt_div_iff₀ he).mpr (by linarith)
    linarith
  have hcont := continuous_F4d K a M2
  -- First zero `p₁ ∈ (0, M2 / e)` via IVT on `-F4d` over `[0, M2 / e]`.
  have h0_mem₁ : (0 : ℝ) ∈ Set.Icc (-F4d K a M2 0) (-F4d K a M2 (M2 / Real.exp 1)) := by
    rw [F4d_at_zero]
    exact ⟨by linarith, by linarith⟩
  obtain ⟨p₁, hp₁_mem, hp₁_eq⟩ :=
    intermediate_value_Icc hmin_pos.le hcont.neg.continuousOn h0_mem₁
  have hp₁_zero : F4d K a M2 p₁ = 0 := neg_eq_zero.mp hp₁_eq
  have hp₁_pos : 0 < p₁ := lt_of_le_of_ne hp₁_mem.1 fun h => by
    rw [← h, F4d_at_zero] at hp₁_zero
    exact hK.ne' hp₁_zero
  have hp₁_lt : p₁ < M2 / Real.exp 1 := lt_of_le_of_ne hp₁_mem.2 fun h => by
    rw [h] at hp₁_zero
    exact hmin_neg.ne hp₁_zero
  -- Second zero `p₂ ∈ (M2 / e, M2)` via IVT on `F4d` over `[M2 / e, M2]`.
  have h0_mem₂ : (0 : ℝ) ∈ Set.Icc (F4d K a M2 (M2 / Real.exp 1)) (F4d K a M2 M2) := by
    rw [F4d_at_M2 K a M2 hM2]
    exact ⟨by linarith, by linarith⟩
  obtain ⟨p₂, hp₂_mem, hp₂_zero⟩ :=
    intermediate_value_Icc hmin_lt_M2.le hcont.continuousOn h0_mem₂
  have hp₂_gt : M2 / Real.exp 1 < p₂ := lt_of_le_of_ne hp₂_mem.1 fun h => by
    rw [← h] at hp₂_zero
    exact hmin_neg.ne hp₂_zero
  have hp₂_lt : p₂ < M2 := lt_of_le_of_ne hp₂_mem.2 fun h => by
    rw [h, F4d_at_M2 K a M2 hM2] at hp₂_zero
    exact hK.ne' hp₂_zero
  exact ⟨p₁, p₂, hp₁_pos, hp₁_lt, hp₂_gt, hp₂_lt, hp₁_zero, hp₂_zero⟩

/-- **Exact Two Real Zeros:** When `e * K / a < M2`, the two Euclidean poles `p₁ < M2 / e < p₂`
are the **exact** zeros of `F4d K a M2` on `(0, ∞)`. -/
theorem F4d_exact_two_real_zeros {K a M2 : ℝ} (hK : 0 < K) (ha : 0 < a) (hM2 : 0 < M2)
    (hlarge : Real.exp 1 * K / a < M2) :
    ∃ p₁ p₂ : ℝ, 0 < p₁ ∧ p₁ < M2 / Real.exp 1 ∧ M2 / Real.exp 1 < p₂ ∧ p₂ < M2 ∧
      (∀ p : ℝ, 0 < p → (F4d K a M2 p = 0 ↔ p = p₁ ∨ p = p₂)) := by
  obtain ⟨p₁, p₂, hp₁_pos, hp₁_lt, hp₂_gt, hp₂_lt, hp₁_zero, hp₂_zero⟩ :=
    F4d_two_real_tachyons_of_large_M2 hK ha hM2 hlarge
  have he : 0 < Real.exp 1 := Real.exp_pos 1
  have hcont := continuous_F4d K a M2
  have hanti : StrictAntiOn (F4d K a M2) (Set.Icc 0 (M2 / Real.exp 1)) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc 0 (M2 / Real.exp 1)) hcont.continuousOn ?_
    intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_F4d K a M2 hM2 hx.1).deriv]
    have hlt : x / M2 < Real.exp (-1) := by
      rw [Real.exp_neg, div_lt_iff₀ hM2, ← div_eq_inv_mul]
      exact hx.2
    have hlog : Real.log (x / M2) < -1 := by
      simpa [Real.log_exp] using Real.log_lt_log (div_pos hx.1 hM2) hlt
    nlinarith
  have hmono : StrictMonoOn (F4d K a M2) (Set.Ici (M2 / Real.exp 1)) := by
    refine strictMonoOn_of_deriv_pos (convex_Ici (M2 / Real.exp 1)) hcont.continuousOn ?_
    intro x hx
    rw [interior_Ici] at hx
    have hx_pos : 0 < x := lt_trans (div_pos hM2 he) hx
    rw [(hasDerivAt_F4d K a M2 hM2 hx_pos).deriv]
    have hgt : Real.exp (-1) < x / M2 := by
      rw [Real.exp_neg, lt_div_iff₀ hM2, ← div_eq_inv_mul]
      exact hx
    have hlog : -1 < Real.log (x / M2) := by
      simpa [Real.log_exp] using Real.log_lt_log (Real.exp_pos _) hgt
    nlinarith
  refine ⟨p₁, p₂, hp₁_pos, hp₁_lt, hp₂_gt, hp₂_lt, fun p hp => ?_⟩
  constructor
  · intro hp0
    rcases le_or_gt p (M2 / Real.exp 1) with hle | hgt
    · left
      exact hanti.injOn ⟨hp.le, hle⟩ ⟨hp₁_pos.le, hp₁_lt.le⟩ (hp0.trans hp₁_zero.symm)
    · right
      exact hmono.injOn hgt.le hp₂_gt.le (hp0.trans hp₂_zero.symm)
  · rintro (rfl | rfl)
    · exact hp₁_zero
    · exact hp₂_zero

/-- **4D UV CFT Theorem 3 (Complex-Conjugate Lee–Wick Ghost Pair for Small `M2`):**
when `0 < M2 < e * K / a`, `F4dc K a M2` has an explicit complex zero `s` in the upper half-plane
(`0 < s.im`), together with its complex conjugate `starRingEnd ℂ s` in the lower half-plane. -/
theorem F4dc_exists_complex_zero_of_small_M2 {K a M2 : ℝ} (hK : 0 < K) (ha : 0 < a) (hM2 : 0 < M2)
    (hsmall : M2 < Real.exp 1 * K / a) :
    ∃ s : ℂ, 0 < s.im ∧ F4dc K a M2 s = 0 ∧ F4dc K a M2 (starRingEnd ℂ s) = 0 := by
  have he : 0 < Real.exp 1 := Real.exp_pos 1
  set α : ℝ := K / (a * M2)
  have hα_pos : 0 < α := by positivity
  have hα_gt : Real.exp (-1) < α := by
    rw [Real.exp_neg]
    have h1 : a * M2 < Real.exp 1 * K := (lt_div_iff₀' ha).mp hsmall
    rw [inv_eq_one_div, div_lt_div_iff₀ he (mul_pos ha hM2)]
    linarith
  have hlogα : 0 < Real.log α + 1 := by
    have h1 := Real.log_lt_log (Real.exp_pos (-1)) hα_gt
    rw [Real.log_exp] at h1
    linarith
  -- Define `r(θ) = α * sin θ / θ` continuously extended to `r(0) = α`.
  let r : ℝ → ℝ := fun θ => if θ = 0 then α else α * (Real.sin θ / θ)
  have hr_cont : Continuous r := by
    rw [continuous_iff_continuousAt]
    intro θ₀
    by_cases hθ : θ₀ = 0
    · subst hθ
      have hslope : Tendsto (fun t : ℝ => Real.sin t / t) (𝓝[≠] 0) (𝓝 1) := by
        have hderiv := hasDerivAt_iff_tendsto_slope_zero.mp (Real.hasDerivAt_sin 0)
        simp only [zero_add, Real.sin_zero, sub_zero, Real.cos_zero, smul_eq_mul,
          inv_mul_eq_div] at hderiv
        exact hderiv
      have hlim : Tendsto (fun t : ℝ => α * (Real.sin t / t)) (𝓝[≠] 0) (𝓝 (α * 1)) :=
        hslope.const_mul α
      rw [mul_one] at hlim
      have hlim_r : Tendsto r (𝓝[≠] 0) (𝓝 (r 0)) := by
        have heq : r =ᶠ[𝓝[≠] 0] fun t : ℝ => α * (Real.sin t / t) := by
          filter_upwards [self_mem_nhdsWithin] with t ht
          have ht' : t ≠ 0 := ht
          simp [r, ht']
        simpa [r] using hlim.congr' heq.symm
      exact continuousAt_iff_punctured_nhds.mpr hlim_r
    · have hcont_at : ContinuousAt (fun t : ℝ => α * (Real.sin t / t)) θ₀ :=
        continuousAt_const.mul (Real.continuous_sin.continuousAt.div continuousAt_id hθ)
      have heq : r =ᶠ[𝓝 θ₀] fun t : ℝ => α * (Real.sin t / t) := by
        filter_upwards [isOpen_ne.mem_nhds hθ] with t ht
        simp [r, ht]
      exact hcont_at.congr heq.symm
  let g : ℝ → ℝ := fun θ => r θ * Real.log (r θ) + α * Real.cos θ
  have hg_cont : Continuous g :=
    (Real.continuous_mul_log.comp hr_cont).add (continuous_const.mul Real.continuous_cos)
  have hg0 : 0 < g 0 := by
    simp only [g, r, ↓reduceIte, Real.cos_zero, mul_one]
    nlinarith
  have hgpi : g Real.pi < 0 := by
    simp only [g, r, Real.pi_ne_zero, ↓reduceIte, Real.sin_pi, zero_div, mul_zero,
      Real.log_zero, Real.cos_pi]
    linarith
  have h0_mem : (0 : ℝ) ∈ Set.Icc (-g 0) (-g Real.pi) := ⟨by linarith, by linarith⟩
  obtain ⟨θ, hθ_mem, hθ_eq⟩ :=
    intermediate_value_Icc Real.pi_pos.le hg_cont.neg.continuousOn h0_mem
  have hgθ : g θ = 0 := neg_eq_zero.mp hθ_eq
  have hθ_pos : 0 < θ := lt_of_le_of_ne hθ_mem.1 fun h => by
    rw [← h] at hgθ
    exact hg0.ne' hgθ
  have hθ_lt : θ < Real.pi := lt_of_le_of_ne hθ_mem.2 fun h => by
    rw [h] at hgθ
    exact hgpi.ne hgθ
  have hsin_pos : 0 < Real.sin θ := Real.sin_pos_of_pos_of_lt_pi hθ_pos hθ_lt
  have hrθ_eq : r θ = α * (Real.sin θ / θ) := by simp [r, hθ_pos.ne']
  have hrθ_pos : 0 < r θ := by rw [hrθ_eq]; positivity
  -- Construct the explicit upper-half-plane zero `s = -M2 * r(θ) * exp(-i θ)`.
  let s : ℂ := -((M2 : ℂ) * (r θ : ℂ) * Complex.exp (-(θ : ℂ) * Complex.I))
  have hexp_eq : Complex.exp (-(θ : ℂ) * Complex.I) =
      (Real.cos θ : ℂ) - (Real.sin θ : ℂ) * Complex.I := by
    rw [show -(θ : ℂ) * Complex.I = ((-θ : ℝ) : ℂ) * Complex.I by push_cast; ring]
    rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin,
      Real.cos_neg, Real.sin_neg]
    push_cast
    ring
  have hs_im : s.im = M2 * r θ * Real.sin θ := by
    simp only [s, hexp_eq, Complex.neg_im, Complex.mul_im, Complex.mul_re, Complex.ofReal_re,
      Complex.ofReal_im, Complex.sub_re, Complex.sub_im, Complex.I_re, Complex.I_im]
    ring
  have hs_im_pos : 0 < s.im := by
    rw [hs_im]
    positivity
  have hlog : Complex.log (-s / (M2 : ℂ)) = (Real.log (r θ) : ℂ) - (θ : ℂ) * Complex.I := by
    have harg : -s / (M2 : ℂ) = Complex.exp ((Real.log (r θ) : ℂ) - (θ : ℂ) * Complex.I) := by
      have h1 : -s / (M2 : ℂ) = (r θ : ℂ) * Complex.exp (-(θ : ℂ) * Complex.I) := by
        simp only [s, neg_neg]
        field_simp [Complex.ofReal_ne_zero.mpr hM2.ne']
      rw [h1, sub_eq_add_neg, Complex.exp_add, ← Complex.ofReal_exp, Real.exp_log hrθ_pos]
      congr 1
      ring_nf
    rw [harg, Complex.log_exp]
    · simp only [Complex.sub_im, Complex.ofReal_re, Complex.ofReal_im, Complex.mul_im,
        Complex.I_re, Complex.I_im, mul_zero, mul_one, add_zero, zero_sub]
      linarith
    · simp only [Complex.sub_im, Complex.ofReal_re, Complex.ofReal_im, Complex.mul_im,
        Complex.I_re, Complex.I_im, mul_zero, mul_one, add_zero, zero_sub]
      linarith
  have hK_eq : K = a * M2 * α := by
    dsimp only [α]
    field_simp [ha.ne', hM2.ne']
  have hmul_log : a * M2 * (r θ * Real.log (r θ)) = -K * Real.cos θ := by
    have h1 : r θ * Real.log (r θ) = -(α * Real.cos θ) := by
      dsimp only [g] at hgθ
      linarith
    rw [h1, hK_eq]
    ring
  have hmul_θ : a * M2 * (r θ * θ) = K * Real.sin θ := by
    have h1 : r θ * θ = α * Real.sin θ := by
      rw [hrθ_eq]
      field_simp [hθ_pos.ne']
    rw [h1, hK_eq]
    ring
  have hF0 : F4dc K a M2 s = 0 := by
    unfold F4dc
    rw [hlog]
    have hneg_s : -((a : ℂ) * s) = (a * M2 * r θ : ℂ) * Complex.exp (-(θ : ℂ) * Complex.I) := by
      simp only [s]
      ring
    have hrew : (K : ℂ) - (a : ℂ) * s * ((Real.log (r θ) : ℂ) - (θ : ℂ) * Complex.I) =
        (K : ℂ) + (a * M2 * r θ : ℂ) * ((Real.cos θ : ℂ) - (Real.sin θ : ℂ) * Complex.I) *
          ((Real.log (r θ) : ℂ) - (θ : ℂ) * Complex.I) := by
      rw [← hexp_eq, ← hneg_s]
      ring
    rw [hrew]
    apply Complex.ext
    · simp only [Complex.add_re, Complex.mul_re, Complex.sub_re, Complex.ofReal_re,
        Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.zero_re, Complex.mul_im,
        Complex.sub_im]
      calc _ = K + (a * M2 * (r θ * Real.log (r θ))) * Real.cos θ -
                (a * M2 * (r θ * θ)) * Real.sin θ := by ring
        _ = K + (-K * Real.cos θ) * Real.cos θ - (K * Real.sin θ) * Real.sin θ := by
              rw [hmul_log, hmul_θ]
        _ = K * (1 - (Real.cos θ ^ 2 + Real.sin θ ^ 2)) := by ring
        _ = 0 := by rw [Real.cos_sq_add_sin_sq]; ring
    · simp only [Complex.add_im, Complex.mul_im, Complex.sub_im, Complex.ofReal_re,
        Complex.ofReal_im, Complex.I_re, Complex.I_im, Complex.zero_im, Complex.mul_re,
        Complex.sub_re]
      calc _ = -(a * M2 * (r θ * Real.log (r θ))) * Real.sin θ -
                (a * M2 * (r θ * θ)) * Real.cos θ := by ring
        _ = -(-K * Real.cos θ) * Real.sin θ - (K * Real.sin θ) * Real.cos θ := by
              rw [hmul_log, hmul_θ]
        _ = 0 := by ring
  refine ⟨s, hs_im_pos, hF0, ?_⟩
  rw [F4dc_conj hM2 hs_im_pos.ne', hF0, map_zero]

lemma mul_cos_lt_sin_of_Ioo {θ : ℝ} (h0 : 0 < θ) (hpi : θ < Real.pi / 2) :
    θ * Real.cos θ < Real.sin θ := by
  let φ : ℝ → ℝ := fun t => Real.sin t - t * Real.cos t
  have hcont : Continuous φ :=
    Real.continuous_sin.sub (continuous_id.mul Real.continuous_cos)
  have hmono : StrictMonoOn φ (Set.Icc 0 (Real.pi / 2)) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc 0 (Real.pi / 2)) hcont.continuousOn ?_
    intro t ht
    rw [interior_Icc] at ht
    have hderiv : HasDerivAt φ (t * Real.sin t) t := by
      have h1 := Real.hasDerivAt_sin t
      have h2 := (hasDerivAt_id t).mul (Real.hasDerivAt_cos t)
      have h12 := h1.sub h2
      have hfun : Real.sin - id * Real.cos = φ := by funext x; rfl
      rw [hfun] at h12
      convert h12 using 1
      simp only [id_eq]
      ring
    rw [hderiv.deriv]
    exact mul_pos ht.1 (Real.sin_pos_of_pos_of_lt_pi ht.1 (by linarith [ht.2, Real.pi_pos]))
  have hlt := hmono ⟨le_rfl, (div_pos Real.pi_pos two_pos).le⟩ ⟨h0.le, hpi.le⟩ h0
  simp only [φ, Real.sin_zero, zero_mul, sub_zero] at hlt
  linarith

/-- **4D UV CFT No Complex Zeros for Large `M2`:**
when `e * K / a ≤ M2`, `F4dc K a M2` has NO zeros off the real axis (`s.im ≠ 0`).
Together with `F4dc_exists_complex_zero_of_small_M2`, `F4d_strictly_pos_of_small_M2`, and
`F4d_exact_two_real_zeros`, this establishes the exact phase transition at `M2 = e * K / a`. -/
theorem F4dc_no_complex_zero_of_large_M2 {K a M2 : ℝ} (hK : 0 < K) (ha : 0 < a) (hM2 : 0 < M2)
    (hlarge : Real.exp 1 * K / a ≤ M2) {s : ℂ} (hs : s.im ≠ 0) :
    F4dc K a M2 s ≠ 0 := by
  -- By Schwarz reflection `F4dc_conj`, reduce to the case `s.im < 0` (so `(-s / M2).im > 0`).
  suffices hneg : ∀ w : ℂ, w.im < 0 → F4dc K a M2 w ≠ 0 by
    rcases lt_or_gt_of_ne hs with hlt | hgt
    · exact hneg s hlt
    · intro h0
      have hconj : F4dc K a M2 (starRingEnd ℂ s) = 0 := by
        rw [F4dc_conj hM2 hs, h0, map_zero]
      exact hneg (starRingEnd ℂ s) (by simpa using hgt) hconj
  intro w hw h0
  have he : 0 < Real.exp 1 := Real.exp_pos 1
  set α : ℝ := K / (a * M2)
  have hα_pos : 0 < α := by positivity
  have hα_le : α ≤ Real.exp (-1) := by
    rw [Real.exp_neg]
    have h1 : Real.exp 1 * K ≤ a * M2 := (div_le_iff₀' ha).mp hlarge
    rw [inv_eq_one_div, div_le_div_iff₀ (mul_pos ha hM2) he]
    linarith
  have hlogα : Real.log α ≤ -1 := by
    have h1 := Real.log_le_log hα_pos hα_le
    rwa [Real.log_exp] at h1
  let z : ℂ := -w / (M2 : ℂ)
  have hz_im : 0 < z.im := by
    have h1 : z.im = -w.im / M2 := by
      simp only [z, Complex.div_ofReal_im, Complex.neg_im]
    rw [h1]
    exact div_pos (neg_pos.mpr hw) hM2
  have hz_ne : z ≠ 0 := by
    intro h
    rw [h, Complex.zero_im] at hz_im
    exact lt_irrefl 0 hz_im
  set r : ℝ := ‖z‖
  set θ : ℝ := z.arg
  have hr_pos : 0 < r := norm_pos_iff.mpr hz_ne
  have hpolar : z = (r : ℂ) * Complex.exp ((θ : ℂ) * Complex.I) :=
    (Complex.norm_mul_exp_arg_mul_I z).symm
  have hsin_pos : 0 < Real.sin θ := by
    have him_polar : z.im = r * Real.sin θ := by
      have h1 := congrArg Complex.im hpolar
      rw [Complex.mul_im, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin] at h1
      simp only [Complex.ofReal_re, Complex.ofReal_im, Complex.add_re, Complex.add_im,
        Complex.mul_re, Complex.mul_im, Complex.I_re, Complex.I_im, mul_zero, mul_one,
        add_zero, zero_mul, zero_add] at h1
      exact h1
    nlinarith
  have hθ_pos : 0 < θ := by
    by_contra hle
    have hle' : θ ≤ 0 := le_of_not_gt hle
    have hneg : 0 ≤ -θ := neg_nonneg.mpr hle'
    have hle_pi : -θ ≤ Real.pi := by linarith [Complex.neg_pi_lt_arg z]
    have hsin_nn : 0 ≤ Real.sin (-θ) := Real.sin_nonneg_of_nonneg_of_le_pi hneg hle_pi
    rw [Real.sin_neg] at hsin_nn
    linarith
  have hθ_lt : θ < Real.pi := by
    refine lt_of_le_of_ne (Complex.arg_le_pi z) ?_
    rw [ne_eq, Complex.arg_eq_pi_iff]
    rintro ⟨_, him⟩
    linarith
  have hlogz : Complex.log z = (Real.log r : ℂ) + (θ : ℂ) * Complex.I := by
    rw [Complex.log]
  have hF0 : (K : ℂ) + (a * M2 : ℂ) * z * Complex.log z = 0 := by
    have hrew : (K : ℂ) + (a * M2 : ℂ) * z * Complex.log z = F4dc K a M2 w := by
      unfold F4dc
      dsimp only [z]
      have hM2c : (M2 : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hM2.ne'
      field_simp [hM2c]
      ring
    rw [hrew, h0]
  have hrot : (K : ℂ) * Complex.exp (-(θ : ℂ) * Complex.I) +
      (a * M2 : ℂ) * (r : ℂ) * ((Real.log r : ℂ) + (θ : ℂ) * Complex.I) = 0 := by
    have hmul := congrArg (· * Complex.exp (-(θ : ℂ) * Complex.I)) hF0
    simp only [zero_mul] at hmul
    rw [hlogz, hpolar] at hmul
    have hexp_cancel : Complex.exp ((θ : ℂ) * Complex.I) * Complex.exp (-(θ : ℂ) * Complex.I) = 1 := by
      rw [← Complex.exp_add]
      simp
    have hrew : ((K : ℂ) + (a * M2 : ℂ) * ((r : ℂ) * Complex.exp ((θ : ℂ) * Complex.I)) *
          ((Real.log r : ℂ) + (θ : ℂ) * Complex.I)) * Complex.exp (-(θ : ℂ) * Complex.I) =
        (K : ℂ) * Complex.exp (-(θ : ℂ) * Complex.I) +
          (a * M2 : ℂ) * (r : ℂ) * ((Real.log r : ℂ) + (θ : ℂ) * Complex.I) := by
      calc _ = (K : ℂ) * Complex.exp (-(θ : ℂ) * Complex.I) +
            (a * M2 : ℂ) * (r : ℂ) * ((Real.log r : ℂ) + (θ : ℂ) * Complex.I) *
              (Complex.exp ((θ : ℂ) * Complex.I) * Complex.exp (-(θ : ℂ) * Complex.I)) := by ring
        _ = _ := by rw [hexp_cancel, mul_one]
    rwa [hrew] at hmul
  have hexp_neg : Complex.exp (-(θ : ℂ) * Complex.I) =
      (Real.cos θ : ℂ) - (Real.sin θ : ℂ) * Complex.I := by
    rw [show -(θ : ℂ) * Complex.I = ((-θ : ℝ) : ℂ) * Complex.I by push_cast; ring]
    rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin,
      Real.cos_neg, Real.sin_neg]
    push_cast
    ring
  rw [hexp_neg] at hrot
  have hre := congrArg Complex.re hrot
  have him := congrArg Complex.im hrot
  simp only [Complex.add_re, Complex.mul_re, Complex.sub_re, Complex.ofReal_re, Complex.ofReal_im,
    Complex.I_re, Complex.I_im, Complex.zero_re, Complex.mul_im, Complex.sub_im,
    Complex.add_im, Complex.zero_im] at hre him
  have hre' : K * Real.cos θ + a * M2 * r * Real.log r = 0 := by linarith
  have him' : -K * Real.sin θ + a * M2 * r * θ = 0 := by linarith
  set u : ℝ := Real.sin θ / θ
  have hu_pos : 0 < u := div_pos hsin_pos hθ_pos
  have hu_lt_one : u < 1 := (div_lt_one hθ_pos).mpr (Real.sin_lt hθ_pos)
  have hr_eq : r = α * u := by
    have h1 : a * M2 * r * θ = K * Real.sin θ := by linarith
    dsimp only [α, u]
    have haM : a * M2 ≠ 0 := (mul_pos ha hM2).ne'
    have h2 : r * θ = (K / (a * M2)) * Real.sin θ := by
      field_simp [haM]
      linarith
    field_simp [hθ_pos.ne'] at h2 ⊢
    linarith
  have hbal : u * Real.log (α * u) + Real.cos θ = 0 := by
    have haM : a * M2 ≠ 0 := (mul_pos ha hM2).ne'
    have h1 : a * M2 * α = K := by dsimp only [α]; field_simp [haM]
    have h2 : a * M2 * α * (u * Real.log (α * u) + Real.cos θ) = 0 := by
      calc a * M2 * α * (u * Real.log (α * u) + Real.cos θ)
          = (a * M2 * α) * Real.cos θ + a * M2 * (α * u) * Real.log (α * u) := by ring
        _ = K * Real.cos θ + a * M2 * r * Real.log r := by rw [h1, ← hr_eq]
        _ = 0 := hre'
    exact (mul_eq_zero.mp h2).resolve_left (by positivity)
  rw [Real.log_mul hα_pos.ne' hu_pos.ne'] at hbal
  have hineq : 0 ≤ u * (Real.log u - 1) + Real.cos θ := by
    have h1 : u * Real.log α ≤ u * (-1) := mul_le_mul_of_nonneg_left hlogα hu_pos.le
    linarith
  rcases lt_or_ge θ (Real.pi / 2) with hlt_half | hge_half
  · have hlogu : Real.log u ≤ u - 1 := Real.log_le_sub_one_of_pos hu_pos
    have hcos_lt_u : Real.cos θ < u := by
      dsimp only [u]
      rw [lt_div_iff₀ hθ_pos, mul_comm]
      exact mul_cos_lt_sin_of_Ioo hθ_pos hlt_half
    have h1 : u * (Real.log u - 1) ≤ u * (u - 2) := by nlinarith
    have h2 : u * (u - 2) + Real.cos θ < 0 := by nlinarith
    linarith
  · have hcos_nonpos : Real.cos θ ≤ 0 :=
      Real.cos_nonpos_of_pi_div_two_le_of_le hge_half (by linarith [hθ_lt, Real.pi_pos])
    have hlogu_neg : Real.log u < 0 := Real.log_neg hu_pos hu_lt_one
    nlinarith

end HealthyGravityFull

#print axioms HealthyGravityFull.integrable_inv_one_add_of_isFiniteMeasure
#print axioms HealthyGravityFull.integrable_ratio_general
#print axioms HealthyGravityFull.integrable_complex_ratio_general
#print axioms HealthyGravityFull.tendsto_lintegral_ratio
#print axioms HealthyGravityFull.tendsto_integral_ratio_of_infinite
#print axioms HealthyGravityFull.tendsto_integral_ratio_of_finite
#print axioms HealthyGravityFull.strictAntiOn_F2
#print axioms HealthyGravityFull.healthy2_iff_general
#print axioms HealthyGravityFull.exists_unique_ghost_pole_of_unhealthy
#print axioms HealthyGravityFull.infinite_weight_always_ghost
#print axioms HealthyGravityFull.weyl_sq_always_ghost
#print axioms HealthyGravityFull.exact_closure_equivalence_general
#print axioms HealthyGravityFull.no_healthy_uniform_approx_of_infinite_weight
#print axioms HealthyGravityFull.truncation_eventually_ghost
#print axioms HealthyGravityFull.no_complex_zero_general
#print axioms HealthyGravityFull.spin0_unconditionally_healthy
#print axioms HealthyGravityFull.two_dim_cft_measure_example
#print axioms HealthyGravityFull.four_dim_cft_violates_hint
#print axioms HealthyGravityFull.F4dc_neg_ofReal
#print axioms HealthyGravityFull.F4d_strictly_pos_of_small_M2
#print axioms HealthyGravityFull.F4d_two_real_tachyons_of_large_M2
#print axioms HealthyGravityFull.F4d_exact_two_real_zeros
#print axioms HealthyGravityFull.F4dc_exists_complex_zero_of_small_M2
#print axioms HealthyGravityFull.F4dc_no_complex_zero_of_large_M2
