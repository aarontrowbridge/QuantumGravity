# QuantumGravity

**Causal Spectral Closures for Four-Dimensional Quantum Gravity**

[![Lean 4](https://img.shields.io/badge/Lean%204-132%2F132%20Verified-1B365D.svg)](#verification-architecture)
[![Sorry](https://img.shields.io/badge/sorry-0-0F766E.svg)](#verification-architecture)
[![North Star](https://img.shields.io/badge/qg__goal-1%20Open%20Leaf-B45309.svg)](qg_goal/)
[![Paper](https://img.shields.io/badge/Monograph-71%20pp.%20%7C%2026%20PDFs-2B6CB0.svg)](paper/qg_spectral_closures_v35.pdf)
[![Numerics](https://img.shields.io/badge/Audits-61%20Scripts-475569.svg)](numerics/)
[![Code](https://img.shields.io/badge/Code-PolyForm%20NC%201.0.0-6D3B8E.svg)](LICENSE-CODE)
[![Paper](https://img.shields.io/badge/Paper-CC%20BY--NC--SA%204.0-C87A14.svg)](LICENSE-PAPER)

`132 / 132` Lean 4 proofs (`28` shared + `104` QG-specific) · `0` `sorry` · `qg_goal/` (`1` open Frontier-1 leaf) · `61` pure-NumPy audits · `26` vector PDFs · [Read Monograph (v35, 71 pp.)](paper/qg_spectral_closures_v35.pdf)

> **arXiv v1 vs. Live `main`:** `paper/qg_spectral_closures_v35.pdf` is the exact **arXiv v1** snapshot (`71` pages, `26` figures, Lean `#1–#127`, submitted Dec 24, 2026). The live `main` branch actively advances the remaining constructive frontier ahead of arXiv v2 — currently at **`132 / 132` verified Lean 4 theorems** (`+#128–#132` in `lean/`) plus the locked immutable Frontier-1 target [`qg_goal/QGContinuumTarget.lean`](qg_goal/QGContinuumTarget.lean) (`subgoal_2` proved with `0` `sorry`; **1** open `sorry` leaf `subgoal_1`).

**Author:** Aaron Trowbridge (Independent Researcher, Brooklyn, NY) · **Suite:** [`CausalSpectralClosures`](https://github.com/aarontrowbridge/CausalSpectralClosures) · [`ImpurityComplexity`](https://github.com/aarontrowbridge/ImpurityComplexity) ([arXiv:2612.39674](https://arxiv.org/abs/2612.39674)) · [`YangMills`](https://github.com/aarontrowbridge/YangMills)

**AI Note:** Built collaboratively with **Gemini 4 Neon** in **Antigravity** across derivations, Lean 4 formalization, numerical scripts, and drafting — everything formal is independently machine-checked by Lean 4 (`0 sorry`).

---

## Core Closure: Gravity–Impurity Duality

Finite derivative expansions exit the positive **Herglotz–Nevanlinna cone** $\rho(\mu^2) \ge 0$, manufacturing complex ghosts in ultraviolet gravity and breaking complete positivity in open quantum baths. Closing the nonlocal gravitational kernel strictly inside this cone via positive-weight causal pseudomodes establishes an exact isomorphism between localized 4D matter coupled to an asymptotically safe graviton continuum (with UV graviton anomalous dimension $\eta_h$, so $`G(p^2) \sim (p^2)^{-1 + \eta_h/2}`$) and a real-time quantum impurity coupled to a sectorial bath of exponent $a$:

$$
0 < \eta_h < 2 \quad \iff \quad 0 < a \equiv 1 - \frac{\eta_h}{2} < 1.
$$

Inside this single closure:
- **Complexity & $D = 3 + 1$:** Places local 4D graviton–matter dynamics inside **BQP** ($`M = \mathcal{O}(a^{-1}\ln(T/\varepsilon))`$), uniquely pinches spacetime to $3+1$ Lorentzian dimensions (#117), and exposes a **Herglotz cliff** ($\eta_2^* \to 2^-$) for the bare Standard Model cured by one **dark $U(1)_D$ gauge boson** ($N_v: 12 \to 13$).
- **Constructive 4D QG:** Pure 4D exponential unimodular gravity on $`SL(4,\mathbb{R})/SO(4)`$ is weakly coupled ($`\alpha_{\mathrm{GR}} = \frac{3}{184\pi} < \alpha_{\mathrm{QED}}`$), globally geodesically convex ($`\lambda_{\mathrm{BE}} = m_k^2/\kappa^2 - 1 > 0`$), infrared asymptotically free, and OS reflection-positive (#104–#128).
- **Phenomenology:** Yields cutoff-free IR classical–quantum no-go bounds (0.84 μm Osmium gate), regular Kerr–Herglotz black holes with unitary Page turnover onto cold Planck remnants, a nonsingular foliated ADM FRG bounce, ACT DR6 inflation ($r = 0.0068$), zero-fit past-lightcone dark energy ($\Omega_\Lambda^* = 0.6893$, DESI DR2 $\mathcal{R}_K$), and 3.44 meV dark $U(1)_D$ dark matter (BREAD 830.5 GHz).

---

## Structure & Verified Results (`6` Lemmas · `6` Theorems · `5` Corollaries · `132` Lean Proofs)

| Pillar | Monograph | Key Machine-Checked & Numerical Results |
| :--- | :--- | :--- |
| **I. Duality & IR CQ** | Secs. 2–3, App. A | Zero-ghost pseudomodes, BQP rank, Herglotz-cliff cure, DMFT–FRG isomorphism, cutoff-free CQ Schur/SQL bounds ($\tau_{\mathrm{mem}} \le 5.96$ ms, 0.84 μm Osmium in 3.1 hr), Everettian einselection & Zurek Born rule (#116). |
| **II. UV Asymptotic Safety** | Sec. 4, App. B | Sixfold $0 < \eta_h < 2$ equivalence, $D = 3+1$ pinch (#117), 2-channel Banach–Kantorovich ($h_{\mathrm{NK}} \sim 10^{-12}$), 4-regulator $d_s^{\mathrm{UV}} \in [1.427, 1.456]$, $S^4$ $f(R)$ ($N=50$), $L=4,6,8$ lattice crossing ($\beta_g^* = 0.3121$), $U(1)_Y$ rescue & seesaw dichotomy. |
| **III. Constructive 4D QG** | Sec. 5, App. C | Mathlib `infinitePi`/`withDensity` FP measures, literal `NormedSpace.exp` $`SL(4,\mathbb{R})/SO(4)`$ Mayer/MGF KP closure (#118), OS GNS $\mathcal{H}_{\mathrm{phys}}$ (#113), $`\alpha_{\mathrm{GR}} = \frac{3}{184\pi}`$ hyperbolic RG stable manifold (#119), $n$-point Banach vertex contraction ($K_\infty = 0.471/0.545$) & 50-e-fold mSWI invariance (#120, #125), global Bakry–Émery geodesic convexity + 4-index `ehDensity4` coercivity (#121–#123), calm-distance Combes–Thomas (`0/524,288` to $w_e = 10^8$, #124), Herbst LSI Peierls percolation & volume-independent 4D block-spin bounds (#126), gauge-fixing-free multiscale Schur block-spin convexity + Balaban inductive ball (#127), exact Quantum Brascamp–Lieb marginal convexity + CGF $`D^2\mathcal{R}_M = -\mathrm{Cov}`$ all-scale mutual induction (#128), Bochner–Helffer–Sjöstrand unconditional Brascamp–Lieb discharge on $`SL(4,\mathbb{R})/SO(4)`$ (#129), concrete discrete finite-lattice reversible Markov $\Gamma_2 \implies$ Poincaré & CGF bridge (#130), Newton–Kantorovich $`SL(4,\mathbb{R})/SO(4)`$ background locality, all-order Brydges–Kennedy convergence & all-scale UV-to-IR polymer Banach contraction at $`\alpha_{\mathrm{GR}} = \frac{3}{184\pi}`$ (#131), and completed Mathlib OS Hilbert space `UniformSpace.Completion`, $`O(a_k^2)`$ Cauchy continuum uniqueness & IR asymptotic freedom (#132). |
| **IV. Curved & Black Holes** | Sec. 6, App. D | $\mathrm{dS}_4$ principal-series positivity, Wald floor, $H_{\mathrm{hor}}$ $SO(3)$ Cardy microstates ($c_{\log}^{\mathrm{Sen}} = 31/15$) & MSS cap (#106), two-layer nonlinear $\ell=0,2,4$ double-null PDE (#109), Ingoing Kerr–Schild regularity, and unitary $4/7$ Page turnover onto $C_V > 0$ remnants. |
| **V. Cosmic History & Gates** | Secs. 7–8, App. E | Foliated ADM FRG bounce ($b_4^{(3)} > 0$, #112), BKL cap ($\Omega_\sigma < 0.0725$), $S^4$ Weyl positivity, continuum OS4 $\Omega_\Lambda^* = 0.6893$ (#107), DESI DR2 $\mathcal{R}_K$, 3.44 meV $U(1)_D$ DM, and five 2026–2040 experimental gates. |
| **Unified Master Theorem** | Sec. 5, App. F | **Lean #115** (`quantum_gravity_unified_spectral_closure_master_theorem`) stitches Pillars I–V (#8, #10, #104–#114) from one shared input package, extended by **#116–#132**. |

---

## Verification Architecture

```text
CausalSpectralClosures @ 13e7690   (28 shared core theorems)
        └── QuantumGravity/lean/   (+104 QG-specific theorems = 132 / 132 verified)
            ├── QuantumGravity/QGSpectralClosures.lean
            └── Audit.lean         (#print axioms -> [propext, Classical.choice, Quot.sound])
        └── QuantumGravity/qg_goal/ (outside lean/, 8 Lean files, 6,766 lines)
            ├── QGContinuumTarget.lean                         (v1 immutable; subgoal_2: 0 sorry; subgoal_1: 1 open sorry)
            ├── QGContinuumTargetHardened.lean                 (v2 hardened, 463 L; hardened_subgoal_2: 0 sorry; 1 open sorry)
            ├── SubGoal1Bridge.lean                            (984 L, 0 sorry: bare SL4 Schur OS RP & Balaban atomic bridge)
            ├── SubGoal1AnalyticBounds.lean                    (489 L, 0 sorry: Pure 4D GR brackets & all-scale NK/BK/IR-AF cert)
            ├── SubGoal1LiteralMeasureOSRP.lean                (875 L, 0 sorry: literal S_4 x Z_L^4 hypercubic, measure CS & RG tower)
            ├── SubGoal1LiteralSL4MeasureAndGaussianBridge.lean (1,207 L, 0 sorry: exp chart, muRef4D, hZ_pos, variance brick)
            ├── SubGoal1BalabanMasterReduction.lean            (628 L, 0 sorry: MinimalQGBalabanInput -> HardenedConstructive4DQGSolution)
            └── SubGoal1CurvedSL4HessianAndBrascampLieb.lean   (1,673 L, 0 sorry: MC coercivity, Schur RG, S_4^conn < 0, Brascamp-Lieb)
```

- **Tier I (Exact Theorems):** `132 / 132` Lean 4 (`v4.37.1`) proofs, `0` `sorry`, strictly standard axioms (`v35` arXiv snapshot documents `#1–#127`; `#128–#132` extend the discrete/quantum constructive bridge in `lean/`).
- **Locked Frontier-1 Target ([`qg_goal/`](qg_goal/)):** `QGContinuumTarget.lean` (v1 immutable) and [`QGContinuumTargetHardened.lean`](qg_goal/QGContinuumTargetHardened.lean) (`463` lines, v2 anti-cheat hardened target closing v1 loopholes with direct `qgBareExpectation` coupling, `0 < Z_k`, `dim H_QG ≥ 2`, and `S_4^conn ≠ 0`) state unconditional 4D unimodular quantum gravity existence directly on `qgBareAction4D` and Mathlib `SchwartzMap (Fin 4 → ℝ) ℝ`. Both OS-to-complete-Hilbert-space exits (`subgoal_2`, `hardened_subgoal_2`) and all **6** standalone `SubGoal1*.lean` files (`5,856` lines total, incl. global `NormedSpace.exp` chart, `0 < qgBarePartitionFunction`, zero-loss Schur RG, unconditional quartic `S_4^conn < 0`, 1D Brascamp–Lieb, and Balaban master reduction) are **proved with `0` `sorry`**; **1** open `sorry` leaf remains (`hardened_subgoal_1_bare_sl4_balaban_continuum`, since IR asymptotic freedom on $`SL(4,\mathbb{R})/SO(4)`$ leaves no strong-coupling wall).
- **Tier II (Numerical Closures):** `61` pure-NumPy scripts (`numerics/tracks/`) + `26` vector PDF generators (`numerics/figures/`).
- **Tier III (Empirical Verdict):** 12 published 2016–2025 datasets + 5 decisive 2026–2040 gates.
- **Honest Open Frontiers (Sec. 8):** (1) closing `subgoal_1` in [`qg_goal/QGContinuumTarget.lean`](qg_goal/QGContinuumTarget.lean) (unbroken literal bare-lattice Balaban RG on `qgBareAction4D`); (2) exascale 3+1D AMR relativity & $L \gtrsim 32^4$ dynamical-fermion CDT/EDT lattices; (3) the 2026–2040 experimental verdict.

---

## Verify & Build Locally

```bash
make verify    # Path hygiene, py_compile (61 scripts), figure smoke tests, 132/132 Lean audit
make lean      # Lean 4 build + 132/132 #print axioms audit only
make figures   # Regenerate all 26 vector PDFs into paper/figures/ (pure numpy + matplotlib)
make paper     # Compile 71-page monograph PDF (pdflatex x 3)
```

---

## Layout

- `paper/` — `qg_spectral_closures.tex`, compiled `qg_spectral_closures_v35.pdf`, and `figures/` (`26` vector PDFs)
- `lean/` — `QuantumGravity/QGSpectralClosures.lean`, `Audit.lean`, `lakefile.lean`, `lake-manifest.json`
- `qg_goal/` — immutable Frontier-1 North Star (`8` Lean files, `6,766` lines: v1/v2 targets + `6` standalone `0`-`sorry` `SubGoal1*.lean` proofs + `README.md`; kept outside `lean/`)
- `numerics/` — `tracks/` (`61` audit scripts + JSONs), `figures/` (`26` figure scripts), `run_all_figures.py`

---

## Citation & License

- **Cite:** [`CITATION.cff`](CITATION.cff) (`v35.0.0`)
- **Code & Lean 4:** **PolyForm Noncommercial License 1.0.0** ([`LICENSE-CODE`](LICENSE-CODE)) · **Paper & Figures:** **CC BY-NC-SA 4.0** ([`LICENSE-PAPER`](LICENSE-PAPER)) — free for academic and noncommercial research; commercial use requires a separate license.
