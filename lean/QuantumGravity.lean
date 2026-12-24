module

public import QuantumGravity.QGSpectralClosures

/-!
# Causal Spectral Closures for Quantum Gravity (Lean 4 / Mathlib)

Root module re-exporting all 127 machine-checked theorems under `QGSpectralClosures`:
- 28 foundational Herglotz–Nevanlinna, pseudomode, Banach contraction, complexity-duality,
  and Osterwalder–Schrader reflection-positivity / infinite-dimensional Gaussian measure
  theorems imported and re-exported with zero proof duplication from
  [`CausalSpectralClosures`](https://github.com/aarontrowbridge/CausalSpectralClosures).
- 99 quantum-gravity-specific theorems verified in `QuantumGravity.QGSpectralClosures`,
  culminating in the Grand Unified Master Theorem `#115`
  (`quantum_gravity_unified_spectral_closure_master_theorem`) and flagship extensions `#116`–`#127`
  (Everettian envariance & Born rule, `D = 3 + 1` Herglotz–Stelle pinch, unconditional
  `Matrix.exp` Mayer/MGF `infinitePi` discharge, infinite-scale Banach hyperbolic RG,
  infinite-dimensional all-`n` graviton vertex Banach space `B_R`, BKAR `C²`-Lipschitz
  discharge & exact mSWI invariant-subspace restoration, global `SL(4, ℝ)/SO(4)` geodesic
  convexity, uniform Bakry–Émery spectral gap & block-spin Hessian bound, exact affine
  Faddeev–Popov log-barrier convexity, 4D Helffer–Sjöstrand dominance & Ricci trichotomy,
  exact unimodular 4-index Einstein–Hilbert global frame identity, sharp two-sided
  coercivity `-K_MC ≤ -ehDensity4 ≤ 2 K_MC`, Herglotz–Maurer–Cartan stabilized coercivity,
  unconditional block-diagonal preconditioned Helffer–Sjöstrand exponential decay,
  localized rough-link calm-distance Combes–Thomas decay & annealed percolation decoupling `#124`,
  4D Lebesgue Herglotz–Hölder off-shell momentum supremum, infinite-tower mSWI Gronwall
  uniqueness, normal geodesic FP barrier, Popoviciu concavity & De Donder cancellation `#125`,
  Herbst LSI sub-Gaussian concentration, 4D `ℤ⁴` Peierls percolation discharge, volume-independent
  4D block-spin bound & all-direction Gribov-collar suppression `#126`, and multiscale `SL(4, ℝ)`
  block-spin Schur-complement convexity preservation, Balaban–Gawędzki–Kupiainen quadratic
  inductive ball & IR asymptotic-freedom closure at `α_GR = 3/(184π)` and `m_k² = 16` `#127`).
-/
