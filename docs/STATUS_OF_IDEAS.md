# Where each idea stands

This project explored many ideas about positivity and gravity. This page says for each of them what came out. The names and numbers are those used in the scripts and Lean files. **Where a script, figure or comment says something else, this page counts.** "The manuscript" below is a longer working text that is not part of this repository.

The assessment was made on 25 December 2026 from the text, the code and the Lean statements, mainly with AI systems. No outside expert has checked it.

| Status | Meaning |
|---|---|
| holds | Correct as stated, sometimes well known |
| holds in part | Something correct remains. The text says what |
| not supported | The argument or the computation does not show it |
| set aside | Explored; does not hold, or is not claimed |
| not checked | Not covered by the audits. Do not rely on it |

## The central ideas

| Idea | Status | Why |
|---|---|---|
| "The entire logical chain is machine-checked across 127 Lean 4 proofs" | **set aside** | The Lean statements are mostly arithmetic, general inequalities, or conditional statements with the physics as a hypothesis. See [WHAT_IS_PROVED.md](WHAT_IS_PROVED.md) |
| Unified Master Theorem #115 | **set aside** as a result on gravity | It takes the window 0 < η < 2, the contraction condition and the convergence bounds as hypotheses on variables that are not connected to each other or to an action |
| Positive spectral closures have no ghosts; finite derivative truncations do | **holds** | Correct for a propagator with a positive spectral representation. Known in substance. That the graviton propagator has one is an assumption: it depends on gauge and scheme. The physical version concerns responses of matter or scattering amplitudes |
| Gravity–impurity duality as an exact isomorphism | **holds in part** | In Lean it is only 0 < η < 2 ⇔ 0 < 1−η/2 < 1. What remains is an analogy that is exact for weak gravity: at linear order a body couples to the graviton as to a positive bath |
| Isomorphism between dynamical mean-field theory and the renormalization group of gravity | **set aside** | No map between the two problems is constructed |
| Statements about computational complexity | **set aside** | Not part of what is claimed here. They were not reviewed |
| Spacetime must have 3+1 dimensions | **set aside** | The argument assumes that gravitons, stable orbits and the irrelevance of one term are selection rules. The first two are known consistency conditions, not a derivation |
| Lorentzian signature is selected | **set aside** | The Lean statement is a tautology: for p+q = 4, p = 1 exactly when p = 1, q = 3 and (−1)^p = −1 |
| Born rule and many-worlds statements | **not supported** | The Lean theorem assumes the rule for rational weights and extends it by continuity. The interpretation needs its own postulate |

## Memory beside a black hole (added 26 December 2026)

These entries refer to the paper in [`throat/`](../throat/). They were not part of the assessment of 25 December.

| Idea | Status | Why |
|---|---|---|
| The memory of a particle beside a cold hole follows the length of the throat, not the time | **holds in part** | The cost of erasing it is derived. That the memory itself follows the length is exact in a solvable limit and seen in simulations up to small corrections |
| A fluctuating throat removes the frozen phase | **holds in part** | Proved for a fixed random clock, and with back-reaction for coupling below 3/2 and weak tunnelling. Open otherwise. It needs a massless scalar and a cavity |
| The effect appears in the SYK model | **not supported** | At the sizes that could be computed the test does not decide it where a classical hole freezes the particle |
| The entropy constant follows from detailed balance | **not supported** | The argument gives the growth with the area, which is known, and leaves the constant open |

## Ultraviolet gravity

| Idea | Status | Why |
|---|---|---|
| 0 < η < 2 as a prediction; "sixfold equivalence" | **holds in part** | The code computes η = 2X/(1+X), which lies between 0 and 2 for every X > 0. What remains is power counting: with a positive spectral density and power-law scaling, the dispersion integral converges only for η < 2. The six criteria are mostly this one statement |
| η = 21/115 without parameters | **set aside** | The arithmetic is right. It combines a gauge-dependent one-loop number with a fixed-point value from another scheme |
| Ultraviolet fixed point from the spectral flow | **holds in part** | The equations are a one-loop model of a scalar spectral function with chosen or calibrated strengths. They are a toy model and not the published graviton flow. The numerical certificates show that the toy equations have a solution and say nothing about the truncation error |
| Lattice fixed point β = 0.3121 | **set aside** | The simulated field is a unit vector with five components, so the model is an O(5) magnet on a sphere. Its mean-field exponents are expected in four dimensions. It is not lattice gravity and not the SL(4,ℝ)/SO(4) model |
| The Standard Model needs one dark U(1) boson ("Herglotz cliff", "rescue") | **set aside** | It comes from one suppression factor applied to the graviton term only. The repository's own Einstein–Hilbert solver (`track57`) finds a fixed point for the Standard Model without the boson with all four regulators. The manuscript did not report this |
| Gauge dichotomy for leptogenesis | **set aside** | It rests on the same sign argument |
| "Four schemes agree" | **not supported** | The four schemes are one equation with two numbers changed |
| Landau pole cured, g_Y* = 0.476; Higgs mass 129.4 GeV | **holds in part** | The strength was calibrated to give this coupling. Both mechanisms are published work of others and sensitive to inputs. The measured Higgs mass is 125.2 GeV |
| Agreement of the spectral dimension with lattice gravity | **not supported** | Two different formulas are used for the same η, neither is derived, and the comparison was chosen after the data were known |
| Bootstrap and positivity bounds satisfied | **not supported** as evidence | Moments of a positive density satisfy them automatically, and positivity was put in |
| Split Ward identity restored over 50 e-folds | **not supported** as evidence | The identity is defined by an algebraic relation and given a linear flow that keeps it. The small residual tests the integrator |
| f(R) on the four-sphere up to order 50 | **not checked** | |

## Constructive theory

| Idea | Status | Why |
|---|---|---|
| A constructive theory of quantum gravity in four dimensions | **set aside** | The model is a sigma model on SL(4,ℝ)/SO(4) with an added kinetic term. It is not invariant under changes of coordinates. No continuum limit is constructed. What remains is mathematics of this lattice model: convexity, curvature formulas, bounds on the action, a positive partition function on a finite lattice |
| Reflection positivity (Osterwalder–Schrader) of the gravity model | **not supported** | Lean shows positivity for kernels that are assumed to have a positive form. It is not shown that the lattice action has it |
| "Infrared freedom removes the hard part of the problem" | **set aside** | The interactions are irrelevant in four dimensions. By power counting the coupling at fixed distance goes to zero with the lattice spacing, so the expected continuum limit is a free theory |
| Pure gravity is weaker than electromagnetism, α = 3/(184π) | **holds in part** | Correct arithmetic on a one-loop fixed-point value in one truncation. Not a universal number |
| "Unconditional" bounds (#118, #123, #127, #129) | **holds in part** | #123 is a correct and complete inequality for the Einstein–Hilbert density. #118 consists of general facts. #129 assumes the two identities that carry the proof. #127 assumes that the lattice model obeys the recursion |
| One open step left (`qg_goal/`) | **set aside** | The open statement holds for constant observables, so proving it would show nothing. See [qg_goal/README.md](../qg_goal/README.md) |
| Numerical checks of the constructive part: loop cancellations, 40-scale flow, reflection eigenvalues | **not checked** | |

## Tests of classical gravity

| Idea | Status | Why |
|---|---|---|
| "Cutoff-free" bounds that exclude classical gravity | **holds in part** | The Cauchy–Schwarz step is correct and mostly known. The displayed formula lacks a factor k and has the wrong prefactor (1/24 is right). For uniform spheres far apart the coefficient is 27/(2π⁴), not 2/(3π⁴), which belongs to a Gaussian blob. The bound assumes Newton's law down to the size of the probe. Present data are about 20 orders of magnitude too weak to decide |
| Test with a 0.84 μm osmium sphere in about 3 hours | **not supported** as stated | With a real sphere the radius is about 0.46 μm. The test needs a superposition of a mass 10⁷ to 10⁸ times the present record for 10 s. At the quoted pressure gas collisions would destroy it; about 10⁻¹⁶ Pa is needed |
| Memory time of gravity at most 5.96 ms | **holds in part** | Holds only if the response has a single pole and does not depend on distance. The data are for a kilogram source at laboratory distance |

## Black holes

| Idea | Status | Why |
|---|---|---|
| Regular black holes follow from positivity ("Kerr–Herglotz") | **set aside** | The metrics are chosen, not derived. The static one is the known Hayward metric (gr-qc/0506126), which the manuscript does not cite at the definition. The rotating one follows the approach of Held, Gold and Eichhorn (arXiv:1904.07133). It solves no known field equations. Regularity and thermodynamics of these chosen metrics are correct algebra |
| Linear, ghost-free propagators cannot remove the 1/r singularity | **holds** | Simple and correct. Positive and negative Yukawa weights should be treated as separate cases |
| Mass inflation is tamed | **set aside** | The benchmark uses the wrong dependence of the Hayward metric on the mass. The taming is an assumed formula G(K), and the curvature still grows without limit |
| "Einstein–Herglotz" nonlinear equations | **not supported** | The equations are not derived from an action |
| Gravitational-wave echoes | **set aside** | They assume a reflecting surface. A regular black hole with a horizon has none |
| Unitary Page curve | **holds in part** | Unitarity is put in, through a minimum of two entropies and through random unitary circuits. If evaporation is unitary, the turnover is at 4/7 of the entropy for a pure black body. Page's calculation with real emission gives about 60% of the entropy and 54% of the lifetime (arXiv:1301.4995) |
| Cold remnants solve the information paradox and the firewall argument | **set aside** | The paradox appears at the Page time, when the hole is still large. The remnant then solves nothing. The number of remnant states depends on a constant that the first law does not fix |
| Logarithmic correction 31/15 | **holds in part** | The coefficient is Sen's published result (arXiv:1205.0971). Fixing the core size from it is an assumption, and the manuscript uses two incompatible sizes, 1.113 and 0.574 Planck lengths |
| Microscopic count of horizon states | **set aside** | The entropy A/4G is an input |
| Limit on quantum chaos at the horizon | **not checked** | The Lean statement is only the maximum of a temperature formula |
| Entropy floor of de Sitter space | **holds in part** | An R² term adds a constant to the entropy. Its value was put in |

## Cosmology

| Idea | Status | Why |
|---|---|---|
| Ω_Λ = 0.6893 without a fit | **set aside** | One of 160 combinations of volume, prefactor and fixed-point value. Of these, 15 have no solution and the others range from 0.07 to 0.996; for the preferred matter content and causal volumes the range is 0.55 to 0.996. The observed value was in the code when the choice was made. The fluctuating mode does not exist if det g = 1, as the manuscript itself says. The order of magnitude Λ ~ H₀² is Sorkin's idea |
| Vacuum energy drops out in unimodular gravity | **holds** | Known. The value of Λ is then a constant of integration and is not predicted |
| Dark energy from a memory kernel, Δχ² = −9.5 to −17.6 | **holds in part** | A model with two fitted parameters. In a compressed fit to public data it does as well as the usual two-parameter form, not better. It does not follow from unimodular gravity, where conserved matter requires constant Λ |
| Inflation: n_s = 0.9742, r = 0.0068 | **holds in part** | The parameter ε was fitted to the measured n_s, so the agreement means nothing. Given this known family of models, r = 0.007 ± 0.002 follows, or 0.004 to 0.005 without the galaxy data. ε was not computed from a fixed point |
| Dark photon of 3.44 meV as dark matter | **set aside** as a prediction | It is a published formula (arXiv:1504.02102) applied to the fitted r. As a conditional estimate: m ≈ 3.4 meV × (0.0068/r)², if such a particle exists and is all of the dark matter |
| BREAD can detect it at 830.5 GHz | **set aside** | The manuscript sets the mixing with light to zero, and the experiment detects only this mixing |
| "Cosmic meV triangle" | **set aside** | Two of the three scales are the same number by the Friedmann equation |
| Remnants as dark matter | **not checked** | |
| The Big Bang was a bounce | **set aside** | In the first version the bounce is assumed. In the second it depends on the sign of one scheme-dependent term. Later unrefereed work in this project points the other way: healthy positive closures have no bounce in a flat homogeneous universe |
| Universal limit 0.0725 on anisotropy | **set aside** | With the density derived in the same manuscript the limit is 7.3, which gives no protection |
| Explanation of the low entropy of the early universe (Weyl curvature) | **not supported** | The Lean theorem contains elementary inequalities and does not state the hypothesis. The numerical part was not checked |
| Trans-Planckian corrections and non-Gaussianity are negligible | **not checked** | The Lean statement is elementary algebra for a chosen dispersion relation |

## Data and forecasts

| Idea | Status | Why |
|---|---|---|
| Five "decisive" experimental gates; significances such as 6.0σ, 6.5σ, 9.7σ | **set aside** as evidence | They are distances between two chosen points divided by assumed errors. No theory error is included. Most of the inflation figures come from n_s, which was fitted |
| CMB-S4 as a coming test | **set aside** | Its funding agencies ended support in 2025 |
| Agreement with black-hole images "by more than 90 decades" | **holds in part** | This means that no observable effect is predicted |
| Forecasts for neutrinos, ringdown and space-based gravitational waves | **not checked** | |

## In short

Positivity of spectral weights is a **necessary condition** on a consistent theory of gravity. It is not a theory of quantum gravity, and it does not select dimensions, matter content or numbers.
