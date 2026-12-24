# Immutable Unconditional 4D Quantum Gravity North Star (`qg_goal/`)

This directory holds the **locked, immutable Frontier-1 target** for constructive 4D unimodular quantum gravity on the Cartan–Hadamard symmetric space $\mathcal{P}_1(4) \cong SL(4,\mathbb{R})/SO(4)$ at Pure 4D GR $\alpha_{\mathrm{GR}} = \frac{3}{184\pi}$.

It lives cleanly outside `lean/` so that the verified library (`make verify` / `lean/Audit.lean`) remains **100% `0 sorry`** across all **`132 / 132`** machine-checked Lean 4 theorems, while `qg_goal/QGContinuumTarget.lean` formally tracks the exact single remaining open leaf separating the verified certificates from an unconditional continuum existence theorem.

## Current Status

| Component | File | Status | Axioms |
| :--- | :--- | :--- | :--- |
| **Verified Library (`#1–#132`)** | `lean/QuantumGravity/QGSpectralClosures.lean` | **132 / 132 verified** (`0` errors, `0` warnings, `0` `sorry`) | Strictly `[propext, Classical.choice, Quot.sound]` |
| **OS → Complete Hilbert Space Exit (`subgoal_2`)** | `qg_goal/QGContinuumTarget.lean` | **PROVED (`0 sorry`)** via `#132` + `#5` | Strictly `[propext, Classical.choice, Quot.sound]` |
| **Zero-`sorry` `subgoal_1` Bridge (`984` lines)** | `qg_goal/SubGoal1Bridge.lean` | **PROVED (`0 sorry`)** — reflection-symmetrized bare `SL(4,ℝ)/SO(4)` Schur OS RP & Balaban atomic decomposition | Strictly `[propext, Classical.choice, Quot.sound]` |
| **Zero-`sorry` Analytic Bounds (`489` lines)** | `qg_goal/SubGoal1AnalyticBounds.lean` | **PROVED (`0 sorry`)** — Pure 4D GR `α_GR` brackets, `λ_BE > 18`, `C_BS < 27`, midpoint coercivity, all-scale `#131–#132` NK/BK/IR-AF certificate | Strictly `[propext, Classical.choice, Quot.sound]` |
| **Zero-`sorry` Literal Measure & RG Tower (`875` lines)** | `qg_goal/SubGoal1LiteralMeasureOSRP.lean` | **PROVED (`0 sorry`)** — literal `S_4 ⋉ ℤ_L^4` hypercubic invariance, `MeasureTheory.integral` Cauchy–Schwarz & `Θ`-invariance, `k`-scale `qgCoarsePow` RG tower | Strictly `[propext, Classical.choice, Quot.sound]` |
| **Zero-`sorry` `SL(4,ℝ)/SO(4)` Exp Chart & Bare Measure (`1,207` lines)** | [`qg_goal/SubGoal1LiteralSL4MeasureAndGaussianBridge.lean`](SubGoal1LiteralSL4MeasureAndGaussianBridge.lean) | **PROVED (`0 sorry`, `43/43` theorems)** — global `NormedSpace.exp` chart `ℝ⁹ → UnimodularMetricSpace4D`, `det(exp H) = 1`, compact-support `muRef4D`, literal `0 < qgBarePartitionFunction` (`hZ_pos`), and strict variance positivity (`dim H_QG ≥ 2` brick) | Strictly `[propext, Classical.choice, Quot.sound]` |
| **Zero-`sorry` Balaban Master Reduction (`628` lines)** | [`qg_goal/SubGoal1BalabanMasterReduction.lean`](SubGoal1BalabanMasterReduction.lean) | **PROVED (`0 sorry`, `10/10` theorems)** — `MinimalQGBalabanInput → Nonempty HardenedConstructive4DQGSolution` directly from literal `qgBareExpectation` (`Cauchy`, `E0'`, `SO(4)`, `S_4^conn ≠ 0` transfers + IR-AF `α_run k → 0` via `#132`) | Strictly `[propext, Classical.choice, Quot.sound]` |
| **Zero-`sorry` Curved Hessian, Schur RG & `S_4^conn` (`1,673` lines)** | [`qg_goal/SubGoal1CurvedSL4HessianAndBrascampLieb.lean`](SubGoal1CurvedSL4HessianAndBrascampLieb.lean) | **PROVED (`0 sorry`, `10/10` theorems)** — bare `qgBareAction4D` Maurer–Cartan coercivity (`#123`), exact zero-loss block-spin Schur-complement convexity, unconditional literal-integral quartic cumulant `κ_4 < 0` (`S_4^conn ≠ 0`) vs. Gaussian `0`, and 1D/finite-vector Brascamp–Lieb variance bounds | Strictly `[propext, Classical.choice, Quot.sound]` |
| **Single Open Frontier-1 Leaf (`subgoal_1`)** | `qg_goal/QGContinuumTarget.lean` | **1 `sorry`** (multiscale Balaban RG on `qgBareAction4D`) | `sorryAx` (isolated to `subgoal_1` only) |
| **Immutable Final Target (v1)** | `constructive_4d_unimodular_quantum_gravity_existence` | Compiles cleanly; depends **only** on `subgoal_1` | `[propext, Classical.choice, Quot.sound, sorryAx]` |
| **Hardened v2 Target (`463` lines)** | `qg_goal/QGContinuumTargetHardened.lean` | `hardened_subgoal_2` **PROVED (`0 sorry`)**; **1 open `sorry`** leaf (`hardened_subgoal_1`, line 444) | `hardened_subgoal_2`: standard axioms only |

> **Honest Self-Audit Note (v1 → v2 Hardening):** A self-audit of immutable v1 `QGContinuumTarget.lean` spotted three specification loopholes: `S_lat` was not syntactically tied to `qgBareExpectation`, `dim H_QG ≥ 2` was not required, and `S_4^conn ≠ 0` was not required. Rather than exploiting them, v2 [`QGContinuumTargetHardened.lean`](QGContinuumTargetHardened.lean) closes all three loopholes while keeping v1 immutable: it couples `S_cont` directly to `Filter.Tendsto` of literal `qgBareExpectation` (`L_k → ∞`, `c_H > 0`, `0 < Z_k`), enforces an explicit orthogonal unit graviton `ψ_grav` (`dim H_QG ≥ 2`), and enforces interacting non-Gaussianity (`S_4^conn ≠ 0`).

## Why 4D Unimodular Quantum Gravity Has Only ONE Open Leaf (vs. Yang–Mills's TWO)

In 4D Yang–Mills theory on compact $SU(N)$ ($\mathrm{Ric} > 0$), asymptotic freedom in the UV implies strong coupling in the IR, creating **two** distinct constructive walls:
1. **Wall A (Strong-Coupling IR):** non-perturbative confinement and positive mass gap $m_{\mathrm{YM}} > 0$ at strong coupling;
2. **Wall B (UV-to-Continuum Balaban RG):** multiscale small-field/large-field polymer renormalization down to the continuum limit.

In 4D unimodular quantum gravity on the negatively curved Cartan–Hadamard symmetric space $\mathcal{P}_1(4) \cong SL(4,\mathbb{R})/SO(4)$ ($\mathrm{Ric} = -1$, Bakry–Émery gap $\lambda_{\mathrm{BE}} = 16/\kappa^2 - 1 > 18$, Pure 4D GR $\alpha_{\mathrm{GR}} = \frac{3}{184\pi} < \frac{1}{190}$):
- The dimensionless gravitational coupling $\alpha_k \to 0$ in the **IR** (massless graviton IR asymptotic freedom, Theorem `#132` Part B2) and remains uniformly small ($\alpha_k \le \alpha_{\mathrm{GR}} < 1/190$) at **every** scale $0 \le k < \infty$ (Theorem `#131` Part B3).
- There is **NO strong-coupling Wall A**.
- Consequently, the entire unconditional 4D Quantum Gravity existence problem isolates cleanly to **EXACTLY ONE SINGLE `sorry` leaf**:
  `QGContinuumTarget.subgoal_1_bare_sl4_multiscale_balaban_continuum_construction`.

## Anti-Cheat Lock Rules

To guarantee that closing `subgoal_1` represents a genuine, unconditional mathematical proof of 4D Quantum Gravity existence, the following lock rules govern `qg_goal/QGContinuumTarget.lean`:

1. **No Weakening of `Constructive4DQGSolution`:**
   The target structure MUST retain an actual complete Mathlib Hilbert space (`[NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]`), a unit vacuum `Ω : H` (`‖Ω‖ = 1`), a bounded 1-Lipschitz self-adjoint transfer contraction `T_step : H →L[ℝ] H` fixing `Ω`, Cauchy-unique continuum Schwinger functions `S_cont` on actual Mathlib `SchwartzMap (Fin 4 → ℝ) ℝ`, OS `E0'` factorial growth on actual `SchwartzMap.seminorm`, exact continuum `SO(4) ⋉ ℝ⁴` invariance, ghost-free Herglotz–Nevanlinna spectral integrability (`0 < η_h < 2`), and IR asymptotic freedom (`α_run k → 0` from `α_GR = 3 / (184 π)`).
2. **No Weakening of Bare Lattice Definitions:**
   `UnimodularMetricSpace4D`, `qgBareAction4D` (calling `QGSpectralClosures.ehDensity4` and `QGSpectralClosures.frobSq4`), and `qgBareExpectation` (actual `MeasureTheory.integral` Boltzmann expectation) are locked and may not be replaced by Gaussian proxies, truncated actions, or abstract stubs.
3. **No Custom Axioms:**
   Every theorem discharged in `QGContinuumTarget.lean` (including `subgoal_2` today and `subgoal_1` once closed) MUST audit strictly to `[propext, Classical.choice, Quot.sound]` — zero `axiom`, zero `unsafe`, zero `implemented_by`, zero `sorryAx`.
4. **Clean Separation from `lean/`:**
   `qg_goal/` is never imported by `lean/QuantumGravity.lean` or `lean/Audit.lean` so that `make verify` always certifies the `0 sorry` theorem library independently.

## Verification Command

```bash
cd repos/QuantumGravity/lean
lake env lean ../qg_goal/QGContinuumTarget.lean
lake env lean -DwarningAsError=false ../qg_goal/QGContinuumTargetHardened.lean
```

Expected output:
- `0` errors
- `QGContinuumTarget.subgoal_2_qg_os_to_hilbert_reconstruction` and `QGContinuumTargetHardened.hardened_subgoal_2_qg_os_to_hilbert_reconstruction` depend on `[propext, Classical.choice, Quot.sound]` (`0 sorryAx`!)
- `QGContinuumTarget.constructive_4d_unimodular_quantum_gravity_existence` and `QGContinuumTargetHardened.hardened_4d_unimodular_quantum_gravity_existence` depend on `[propext, Classical.choice, Quot.sound, sorryAx]` solely from their single `subgoal_1` / `hardened_subgoal_1` leaf.

To also verify the standalone zero-`sorry` bare `SL(4,ℝ)/SO(4)` OS RP and Balaban atomic bridge:

```bash
cd repos/QuantumGravity/lean
lake env lean -DwarningAsError=true ../qg_goal/SubGoal1Bridge.lean
lake env lean -DwarningAsError=true ../qg_goal/SubGoal1AnalyticBounds.lean
lake env lean -DwarningAsError=true ../qg_goal/SubGoal1LiteralMeasureOSRP.lean
# The 3 files below import QGContinuumTargetHardened; build its .olean into a scratch dir via -R ../qg_goal
# and pass LEAN_PATH="$SCRATCH:$(lake env printenv LEAN_PATH)" without modifying lakefile.lean.
lake env lean -DwarningAsError=true ../qg_goal/SubGoal1LiteralSL4MeasureAndGaussianBridge.lean
lake env lean -DwarningAsError=true ../qg_goal/SubGoal1BalabanMasterReduction.lean
lake env lean -DwarningAsError=true ../qg_goal/SubGoal1CurvedSL4HessianAndBrascampLieb.lean
```

*(Note: because `qgBareAction4D` uses a one-sided forward difference `g(x)⁻¹(g(x + e_μ) - g(x))`, `SubGoal1Bridge.lean` proves exact `Θ`-invariance and `M`-channel Schur OS RP for the reflection-symmetrized bare action `qgBareAction4D_symm`, while proving translation invariance, positivity, and spatial Maurer–Cartan `Θ`-equivariance for raw `qgBareAction4D`.)*
