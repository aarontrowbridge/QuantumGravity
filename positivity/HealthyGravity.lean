import Mathlib

/-!
# When is gravity dressed by matter healthy?

At leading order in many matter fields the spin-two exchange at squared Euclidean momentum `p` is
`1 / (p * F p)` with `F p = K - ∫ p / (p + μ) dσ(μ)`. Here `K = 1 / G` and `σ ≥ 0` is the spin-two
spectral measure of `⟨TT⟩` divided by `μ ^ 2`, with `μ` the squared mass.

* `healthy_iff`: `F > 0` at every `p ≥ 0` iff the total weight `σ(ℝ)` is at most `K`.
* `no_complex_zero`: a finite closure with positive weights has no complex zeros.
* `closure_healthy_iff`: a finite closure with the same total weight is healthy iff the exact theory is.
* `derivative_sick`: the first derivative truncation `K - c p` with `c > 0` always vanishes somewhere.
-/

open MeasureTheory Filter Topology

namespace HealthyGravity

noncomputable def F (K : ℝ) (σ : Measure ℝ) (p : ℝ) : ℝ := K - ∫ μ, p / (p + μ) ∂σ

variable {σ : Measure ℝ} [IsFiniteMeasure σ]

lemma ratio_bd {p μ : ℝ} (hp : 0 ≤ p) (hμ : 0 < μ) : 0 ≤ p / (p + μ) ∧ p / (p + μ) < 1 :=
  ⟨by positivity, by rw [div_lt_one (by positivity)]; linarith⟩

omit [IsFiniteMeasure σ] in
lemma meas (p : ℝ) : AEStronglyMeasurable (fun μ : ℝ => p / (p + μ)) σ :=
  (measurable_const.div (measurable_const.add measurable_id)).aestronglyMeasurable

lemma integrable_ratio (hσ : ∀ᵐ μ ∂σ, 0 < μ) {p : ℝ} (hp : 0 ≤ p) :
    Integrable (fun μ => p / (p + μ)) σ :=
  Integrable.of_bound (meas p) 1 (hσ.mono fun μ hμ => by
    rw [Real.norm_eq_abs, abs_of_nonneg (ratio_bd hp hμ).1]; exact (ratio_bd hp hμ).2.le)

/-- At large momentum the dressing exhausts the whole weight. -/
lemma tendsto_weight (hσ : ∀ᵐ μ ∂σ, 0 < μ) :
    Tendsto (fun p : ℝ => ∫ μ, p / (p + μ) ∂σ) atTop (𝓝 (σ.real Set.univ)) := by
  have h : Tendsto (fun p : ℝ => ∫ μ, p / (p + μ) ∂σ) atTop (𝓝 (∫ _μ, (1 : ℝ) ∂σ)) := by
    refine tendsto_integral_filter_of_dominated_convergence (fun _ => 1)
      (Eventually.of_forall fun p => meas p) ?_ (integrable_const _) ?_
    · filter_upwards [eventually_ge_atTop 0] with p hp
      exact hσ.mono fun μ hμ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (ratio_bd hp hμ).1]; exact (ratio_bd hp hμ).2.le
    · refine Eventually.of_forall fun μ => ?_
      have h1 : Tendsto (fun p : ℝ => 1 - μ / (p + μ)) atTop (𝓝 (1 - 0)) :=
        tendsto_const_nhds.sub ((tendsto_atTop_add_const_right _ μ tendsto_id).const_div_atTop μ)
      rw [sub_zero] at h1
      refine h1.congr' ?_
      filter_upwards [eventually_gt_atTop (-μ)] with p hp
      have : p + μ ≠ 0 := by linarith
      field_simp; ring
  simpa using h

/-- **Criterion.** No zero at spacelike momentum iff the spectral weight is at most `K = 1 / G`. -/
theorem healthy_iff (hσ : ∀ᵐ μ ∂σ, 0 < μ) {K : ℝ} (hK : 0 < K) :
    (∀ p, 0 ≤ p → 0 < F K σ p) ↔ σ.real Set.univ ≤ K := by
  constructor
  · intro h
    refine le_of_tendsto (tendsto_weight hσ) ?_
    filter_upwards [eventually_ge_atTop 0] with p hp
    have := h p hp; unfold F at this; linarith
  · intro h p hp
    unfold F
    rcases eq_or_ne σ 0 with h0 | h0
    · simp [h0, hK]
    have hlt : ∫ μ, p / (p + μ) ∂σ < ∫ _μ, (1 : ℝ) ∂σ := by
      have hpos : 0 < ∫ μ, (1 - p / (p + μ)) ∂σ := by
        have hi : Integrable (fun μ => 1 - p / (p + μ)) σ :=
          (integrable_const _).sub (integrable_ratio hσ hp)
        have hn : 0 ≤ᵐ[σ] fun μ => 1 - p / (p + μ) :=
          hσ.mono fun μ hμ => sub_nonneg.mpr (ratio_bd hp hμ).2.le
        rw [integral_pos_iff_support_of_nonneg_ae hn hi]
        have : σ (Function.support fun μ => 1 - p / (p + μ)) = σ Set.univ :=
          measure_congr (hσ.mono fun μ hμ => by
            have := (ratio_bd hp hμ).2
            simp only [eq_iff_iff, Set.mem_univ, iff_true]
            exact (sub_pos.mpr this).ne')
        rw [this]; exact Measure.measure_univ_pos.mpr h0
      have e : ∫ μ, (1 - p / (p + μ)) ∂σ = ∫ _μ, (1 : ℝ) ∂σ - ∫ μ, p / (p + μ) ∂σ :=
        integral_sub (integrable_const _) (integrable_ratio hσ hp)
      linarith
    simp only [integral_const, smul_eq_mul, mul_one] at hlt
    linarith

/-- Complex form of `F` for finitely many positive modes, `s = -p`. -/
noncomputable def Fc {n : ℕ} (K : ℝ) (w m : Fin n → ℝ) (s : ℂ) : ℂ := K + ∑ k, w k * (s / (m k - s))

theorem no_complex_zero {n : ℕ} {K : ℝ} (hK : 0 < K) {w m : Fin n → ℝ} (hw : ∀ k, 0 ≤ w k)
    (hm : ∀ k, 0 < m k) {s : ℂ} (hs : s.im ≠ 0) : Fc K w m s ≠ 0 := by
  intro h
  have him : ∀ k, ((w k : ℂ) * (s / (m k - s))).im = s.im * (w k * m k / Complex.normSq (m k - s)) := by
    intro k
    rw [Complex.im_ofReal_mul, Complex.div_im]
    simp only [Complex.sub_re, Complex.ofReal_re, Complex.sub_im, Complex.ofReal_im]
    ring
  have h1 : s.im * ∑ k, w k * m k / Complex.normSq (m k - s) = 0 := by
    have := congrArg Complex.im h
    simp only [Fc, Complex.add_im, Complex.ofReal_im, zero_add, Complex.im_sum, him,
      Complex.zero_im] at this
    rwa [← Finset.mul_sum] at this
  have hns : ∀ k, 0 < Complex.normSq (m k - s) := fun k =>
    Complex.normSq_pos.mpr fun h0 => hs (by simpa using congrArg Complex.im h0)
  have h2 := (Finset.sum_eq_zero_iff_of_nonneg fun k _ =>
    div_nonneg (mul_nonneg (hw k) (hm k).le) (hns k).le).mp ((mul_eq_zero.mp h1).resolve_left hs)
  have h3 : ∀ k, w k = 0 := fun k => by
    have := h2 k (Finset.mem_univ k)
    rcases div_eq_zero_iff.mp this with h | h
    · exact (mul_eq_zero.mp h).resolve_right (hm k).ne'
    · exact absurd h (hns k).ne'
  have : (K : ℂ) = 0 := by simpa [Fc, h3] using h
  exact hK.ne' (by exact_mod_cast this)

/-- A closure `τ` with the same total weight is healthy iff the exact theory is. -/
theorem closure_healthy_iff {τ : Measure ℝ} [IsFiniteMeasure τ] (hσ : ∀ᵐ μ ∂σ, 0 < μ)
    (hτ : ∀ᵐ μ ∂τ, 0 < μ) (h : τ.real Set.univ = σ.real Set.univ) {K : ℝ} (hK : 0 < K) :
    (∀ p, 0 ≤ p → 0 < F K τ p) ↔ (∀ p, 0 ≤ p → 0 < F K σ p) := by
  rw [healthy_iff hτ hK, healthy_iff hσ hK, h]

theorem derivative_sick {K c : ℝ} (hK : 0 < K) (hc : 0 < c) : ∃ p > 0, K - c * p = 0 :=
  ⟨K / c, by positivity, by field_simp; ring⟩

end HealthyGravity
#print axioms HealthyGravity.healthy_iff
#print axioms HealthyGravity.no_complex_zero
#print axioms HealthyGravity.closure_healthy_iff
