import Mathlib
/-!
# Newton's pole as a positive sum over all levels

`c t n = ∏_{k=1}^{n} (1 + t/k)`. The weight of level `n+1` in the closed-superstring amplitude at momentum
transfer `t` is `(c t n/(n+1))²`. The partial sums telescope; for `-1 < t < 0` they converge to `1/(-t)`.
No finite collection of levels gives the pole. That these are the residues of the amplitude is not formalised.
-/
open Finset Filter Topology
namespace NewtonPole

noncomputable def c (t : ℝ) (n : ℕ) : ℝ := ∏ k ∈ range n, (1 + t / (k + 1))
noncomputable def term (t : ℝ) (n : ℕ) : ℝ := (2 * (n + 1) + t) * (c t n / (n + 1)) ^ 2

theorem partial_sum {t : ℝ} (ht : t ≠ 0) (N : ℕ) :
    ∑ n ∈ range N, term t n = (1 - c t N ^ 2) / (-t) := by
  induction N with
  | zero => simp [c]
  | succ N ih =>
    rw [sum_range_succ, ih]
    have h : c t (N + 1) = c t N * (1 + t / (N + 1)) := by simp [c, prod_range_succ]
    have hN : (N : ℝ) + 1 ≠ 0 := by positivity
    rw [h, term]; field_simp; ring

theorem c_pos {t : ℝ} (h1 : -1 < t) (n : ℕ) : 0 < c t n := by
  refine prod_pos fun k _ => ?_
  have hk : (0 : ℝ) < (k : ℝ) + 1 := by positivity
  have : 1 + t / ((k : ℝ) + 1) = ((k : ℝ) + 1 + t) / (k + 1) := by field_simp
  rw [this]; apply div_pos _ hk
  have : (0 : ℝ) ≤ k := by positivity
  linarith

theorem term_pos {t : ℝ} (h1 : -1 < t) (n : ℕ) : 0 < term t n := by
  have := c_pos h1 n
  have hn : (0 : ℝ) ≤ n := by positivity
  unfold term; apply mul_pos (by linarith); positivity

theorem c_le_exp (t : ℝ) (h1 : -1 < t) (n : ℕ) :
    c t n ≤ Real.exp (t * ∑ k ∈ range n, (1 : ℝ) / (k + 1)) := by
  rw [mul_sum, Real.exp_sum]
  refine Finset.prod_le_prod₀ (fun k _ => ?_) fun k _ => ?_
  · have hk : (0 : ℝ) < (k : ℝ) + 1 := by positivity
    have h0 : (0 : ℝ) ≤ k := by positivity
    have : 1 + t / ((k : ℝ) + 1) = ((k : ℝ) + 1 + t) / (k + 1) := by field_simp
    rw [this]; exact div_nonneg (by linarith) hk.le
  · have := Real.add_one_le_exp (t * (1 / ((k : ℝ) + 1)))
    calc 1 + t / ((k : ℝ) + 1) = t * (1 / ((k : ℝ) + 1)) + 1 := by ring
      _ ≤ _ := this

theorem c_tendsto {t : ℝ} (h1 : -1 < t) (h0 : t < 0) : Tendsto (c t) atTop (𝓝 0) := by
  have hH : Tendsto (fun n : ℕ => ∑ k ∈ range n, (1 : ℝ) / (k + 1)) atTop atTop :=
    Real.tendsto_sum_range_one_div_nat_succ_atTop
  have hE : Tendsto (fun n : ℕ => Real.exp (t * ∑ k ∈ range n, (1 : ℝ) / (k + 1))) atTop (𝓝 0) :=
    Real.tendsto_exp_atBot.comp (hH.const_mul_atTop_of_neg h0)
  exact squeeze_zero (fun n => (c_pos h1 n).le) (c_le_exp t h1) hE

/-- Newton's pole is the sum of the positive contributions of all levels. -/
theorem newton_pole {t : ℝ} (h1 : -1 < t) (h0 : t < 0) : HasSum (term t) (1 / (-t)) := by
  rw [hasSum_iff_tendsto_nat_of_nonneg (fun n => (term_pos h1 n).le)]
  have h2 : Tendsto (fun N => (1 - c t N ^ 2) / (-t)) atTop (𝓝 ((1 - 0 ^ 2) / (-t))) :=
    ((tendsto_const_nhds.sub ((c_tendsto h1 h0).pow 2)).div_const _)
  simpa [partial_sum h0.ne] using h2

/-- A finite closure (finitely many exchanged states, weights continuous in `t` at 0) has no Newton pole. -/
theorem finite_closure_no_pole (g : ℝ → ℝ) (hg : ContinuousAt g 0) {G : ℝ} (hG : 0 < G) :
    ¬ ∀ t ∈ Set.Ioo (-1 : ℝ) 0, g t = G / (-t) := by
  intro h
  have hlim : Tendsto g (𝓝[<] 0) (𝓝 (g 0)) := hg.tendsto.mono_left nhdsWithin_le_nhds
  have hinf : Tendsto (fun t : ℝ => G / (-t)) (𝓝[<] 0) atTop := by
    have h1 : Tendsto (fun t : ℝ => -t) (𝓝[<] 0) (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
      · have : Tendsto (fun t : ℝ => -t) (𝓝 0) (𝓝 0) := by simpa using (continuous_neg.tendsto (0 : ℝ))
        exact this.mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with t ht; simpa using ht
    simpa [div_eq_mul_inv] using (tendsto_inv_nhdsGT_zero.comp h1).const_mul_atTop hG
  have heq : (fun t : ℝ => G / (-t)) =ᶠ[𝓝[<] 0] g := by
    filter_upwards [Ioo_mem_nhdsLT (show (-1 : ℝ) < 0 by norm_num)] with t ht using (h t ht).symm
  exact not_tendsto_nhds_of_tendsto_atTop (hinf.congr' heq) _ hlim

#print axioms newton_pole
#print axioms finite_closure_no_pole
end NewtonPole
