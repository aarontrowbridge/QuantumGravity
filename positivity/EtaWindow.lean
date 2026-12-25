import Mathlib
set_option autoImplicit false

/-!
# The window `0 < η < 2` from positivity alone

`A p = G / p + ∑ ρ k / (p + μ k)` is the spin-two exchange between conserved sources at squared
Euclidean momentum `p > 0`: a massless pole of weight `G > 0` and masses `μ k > 0` of weight `ρ k ≥ 0`.
`η p = 2 * p * (p * A p)' / (p * A p)` is the running of the measured Newton coupling `p * A p`.
-/

namespace EtaWindow

variable {n : ℕ}

/-- Measured Newton coupling `p * A p`. -/
noncomputable def Geff (G : ℝ) (ρ μ : Fin n → ℝ) (p : ℝ) : ℝ := G + ∑ k, ρ k * (p / (p + μ k))

/-- Its logarithmic slope, times two. -/
noncomputable def eta (G : ℝ) (ρ μ : Fin n → ℝ) (p : ℝ) : ℝ :=
  2 * p * deriv (Geff G ρ μ) p / Geff G ρ μ p

theorem hasDerivAt_Geff {G p : ℝ} {ρ μ : Fin n → ℝ} (hp : 0 < p) (hμ : ∀ k, 0 < μ k) :
    HasDerivAt (Geff G ρ μ) (∑ k, ρ k * (μ k / (p + μ k) ^ 2)) p := by
  have h : ∀ k ∈ Finset.univ, HasDerivAt (fun x => ρ k * (x / (x + μ k)))
      (ρ k * (μ k / (p + μ k) ^ 2)) p := by
    intro k _
    have hne : p + μ k ≠ 0 := by have := hμ k; positivity
    have h1 : HasDerivAt (fun x : ℝ => x / (x + μ k)) ((1 * (p + μ k) - p * 1) / (p + μ k) ^ 2) p :=
      (hasDerivAt_id' p).fun_div ((hasDerivAt_id' p).add_const (μ k)) hne
    have h3 := h1.const_mul (ρ k)
    have e : (1 * (p + μ k) - p * 1) = μ k := by ring
    rwa [e] at h3
  have h2 := (HasDerivAt.fun_sum h).const_add G
  exact h2

/-- **Window.** With a graviton (`G > 0`) and at least one massive contribution, `0 < η p < 2`
at every momentum. -/
theorem eta_window {G p : ℝ} {ρ μ : Fin n → ℝ} (hG : 0 < G) (hp : 0 < p) (hμ : ∀ k, 0 < μ k)
    (hρ : ∀ k, 0 ≤ ρ k) (hne : ∃ k, 0 < ρ k) :
    0 < eta G ρ μ p ∧ eta G ρ μ p < 2 := by
  have hden : 0 < Geff G ρ μ p := by
    unfold Geff
    have : 0 ≤ ∑ k, ρ k * (p / (p + μ k)) := Finset.sum_nonneg fun k _ => by
      have := hμ k; have := hρ k; positivity
    linarith
  have hd := (hasDerivAt_Geff (G := G) (ρ := ρ) hp hμ).deriv
  unfold eta
  rw [hd]
  constructor
  · have : 0 < ∑ k, ρ k * (μ k / (p + μ k) ^ 2) := by
      obtain ⟨j, hj⟩ := hne
      refine Finset.sum_pos' (fun k _ => ?_) ⟨j, Finset.mem_univ j, ?_⟩
      · have := hμ k; have := hρ k; positivity
      · have := hμ j; positivity
    positivity
  · rw [div_lt_iff₀ hden]
    have key : p * ∑ k, ρ k * (μ k / (p + μ k) ^ 2) ≤ ∑ k, ρ k * (p / (p + μ k)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun k _ => ?_
      have hm := hμ k
      have hs : 0 < p + μ k := by positivity
      have e : ρ k * (p / (p + μ k)) - p * (ρ k * (μ k / (p + μ k) ^ 2))
          = ρ k * (p / (p + μ k)) ^ 2 := by field_simp; ring
      have : 0 ≤ ρ k * (p / (p + μ k)) ^ 2 := mul_nonneg (hρ k) (sq_nonneg _)
      linarith
    unfold Geff
    linarith

/-- **Constrained-spring identity.** The dressed inverse exchange equals that of a massless field with
kinetic coefficient `K - ∑ w` tied by springs to finitely many healthy oscillators. -/
theorem spring_identity {K p : ℝ} {w μ : Fin n → ℝ} (hp : 0 < p) (hμ : ∀ k, 0 < μ k) :
    p * (K - ∑ k, w k * (p / (p + μ k)))
      = (K - ∑ k, w k) * p + ∑ k, (w k * μ k - w k * μ k ^ 2 / (p + μ k)) := by
  rw [mul_sub, sub_mul, Finset.mul_sum, Finset.sum_mul, sub_add, ← Finset.sum_sub_distrib]
  congr 1
  · ring
  · refine Finset.sum_congr rfl fun k _ => ?_
    have : p + μ k ≠ 0 := by have := hμ k; positivity
    field_simp; ring

/-- No bounce at zero spatial curvature: at `H = 0` the `f(R)` constraint is
`3 f' k / a² = ρ + (R f' - f)/2 + f' σ² / 2`; for `k ≤ 0` every term vanishes. -/
theorem no_bounce {fp k a ρ E s : ℝ} (hfp : 0 < fp) (ha : 0 < a) (hk : k ≤ 0) (hρ : 0 ≤ ρ)
    (hE : 0 ≤ E) (hs : 0 ≤ s) (hc : 3 * fp * (k / a ^ 2) = ρ + E / 2 + fp * s / 2) :
    ρ = 0 ∧ E = 0 ∧ s = 0 ∧ k = 0 := by
  have h1 : k / a ^ 2 ≤ 0 := div_nonpos_of_nonpos_of_nonneg hk (by positivity)
  have h2 : 3 * fp * (k / a ^ 2) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) h1
  have h3 : 0 ≤ fp * s := by positivity
  have h4 : fp * s = 0 := by linarith
  have h5 : 3 * fp * (k / a ^ 2) = 0 := by linarith
  refine ⟨by linarith, by linarith, ?_, ?_⟩
  · rcases mul_eq_zero.mp h4 with h | h
    · linarith
    · exact h
  · have : k / a ^ 2 = 0 := by
      rcases mul_eq_zero.mp h5 with h | h
      · linarith
      · exact h
    rcases div_eq_zero_iff.mp this with h | h
    · exact h
    · exact absurd h (by positivity)

/-- Convexity gives the sign used in `no_bounce`: `R f'(R) - f(R) ≥ -f(0) ≥ 0`. -/
theorem legendre_nonneg {f : ℝ → ℝ} {R fp : ℝ} (hconv : f R + fp * (0 - R) ≤ f 0) (h0 : f 0 ≤ 0) :
    0 ≤ R * fp - f R := by nlinarith

end EtaWindow
#print axioms EtaWindow.eta_window
#print axioms EtaWindow.spring_identity
#print axioms EtaWindow.no_bounce
