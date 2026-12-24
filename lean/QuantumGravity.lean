module

public import QuantumGravity.QGSpectralClosures

/-!
# Causal Spectral Closures for Quantum Gravity (Lean 4 / Mathlib)

Root module re-exporting all 115 machine-checked theorems under `QGSpectralClosures`:
- 28 foundational Herglotz–Nevanlinna, pseudomode, Banach contraction, complexity-duality,
  and Osterwalder–Schrader reflection-positivity / infinite-dimensional Gaussian measure
  theorems imported and re-exported with zero proof duplication from
  [`CausalSpectralClosures`](https://github.com/aarontrowbridge/CausalSpectralClosures).
- 87 quantum-gravity-specific theorems verified in `QuantumGravity.QGSpectralClosures`,
  culminating in the Grand Unified Master Theorem `#115`
  (`quantum_gravity_unified_spectral_closure_master_theorem`).
-/
