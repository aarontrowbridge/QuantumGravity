module

public import QuantumGravity.QGSpectralClosures

/-!
# Causal Spectral Closures for Quantum Gravity (Lean 4 / Mathlib)

Root module re-exporting all 122 machine-checked theorems under `QGSpectralClosures`:
- 28 foundational Herglotz–Nevanlinna, pseudomode, Banach contraction, complexity-duality,
  and Osterwalder–Schrader reflection-positivity / infinite-dimensional Gaussian measure
  theorems imported and re-exported with zero proof duplication from
  [`CausalSpectralClosures`](https://github.com/aarontrowbridge/CausalSpectralClosures).
- 94 quantum-gravity-specific theorems verified in `QuantumGravity.QGSpectralClosures`,
  culminating in the Grand Unified Master Theorem `#115`
  (`quantum_gravity_unified_spectral_closure_master_theorem`) and flagship extensions `#116`–`#122`
  (Everettian envariance & Born rule, `D = 3 + 1` Herglotz–Stelle pinch, unconditional
  `Matrix.exp` Mayer/MGF `infinitePi` discharge, infinite-scale Banach hyperbolic RG,
  infinite-dimensional all-`n` graviton vertex Banach space `B_R`, BKAR `C²`-Lipschitz
  discharge & exact mSWI invariant-subspace restoration, global `SL(4, ℝ)/SO(4)` geodesic
  convexity, uniform Bakry–Émery spectral gap & block-spin Hessian bound, and exact affine
  Faddeev–Popov log-barrier convexity, 4D Helffer–Sjöstrand dominance & Ricci trichotomy).
-/
