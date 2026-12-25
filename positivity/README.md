# Files behind the short paper

| File | Content |
|---|---|
| `HealthyGravity.lean` | criterion for finite measures and `c ≥ 0`: no zero at spacelike momentum exactly when `c = 0` and the total weight is at most `K`; closures; no complex zeros for finitely many modes |
| `HealthyGravityFull.lean` | the same for general spectral measures; the pure logarithm (complex pair, or two real zeros) |
| `EtaWindow.lean` | the bounds 0 < η < 2 for finitely many modes; the identity behind the oscillator form |
| `NewtonPole.lean` | the superstring sum over levels with its truncation error; a finite sum has no massless pole |
| `count_defect.py` | random spectra: tests Theorems 1 and 2 numerically |
| `fig_health.py` | draws Figure 1 |

Each Lean file is self-contained: `lake env lean -DautoImplicit=false <file>` inside `lean/`. No `sorry`, standard axioms only. What is **not** formalised is listed at the end of the paper.
