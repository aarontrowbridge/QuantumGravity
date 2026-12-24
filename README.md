# Causal Spectral Closures for Quantum Gravity

[![Lean 4](https://img.shields.io/badge/Lean%204-98%2F98%20Verified-1B365D.svg)](#lean-4-verification-architecture)
[![Sorry Count](https://img.shields.io/badge/sorry-0-0F766E.svg)](#lean-4-verification-architecture)
[![Figures](https://img.shields.io/badge/Vector%20Figures-18%20PDFs-2B6CB0.svg)](paper/figures/)
[![Numerics](https://img.shields.io/badge/Numerical%20Tracks-45%20Scripts%20(1%E2%80%9346)-475569.svg)](numerics/)
[![Code License](https://img.shields.io/badge/Code-PolyForm%20NC%201.0.0-6D3B8E.svg)](LICENSE-CODE)
[![Paper License](https://img.shields.io/badge/Paper-CC%20BY--NC--SA%204.0-C87A14.svg)](LICENSE-PAPER)

> **Manuscript:** [paper/qg_spectral_closures_v24.pdf](paper/qg_spectral_closures_v24.pdf) (50 pages, 18 vector master figures)
> **Author:** Aaron Trowbridge — Independent Researcher, Brooklyn, NY (December 2026)

---

## Overview: One Cone, Two Fields, One Closure

Finite derivative expansions fail identically in **open quantum impurity dynamics** and **four-dimensional quantum gravity** for a single structural reason: they exit the positive **Herglotz–Nevanlinna cone**. In open quantum baths, truncating a non-Markovian memory kernel to finite moments breaks complete positivity (CPTP), producing negative density-matrix eigenvalues. In quantum gravity, the exact same polynomial maneuver in $\square^n$ breaks classical–quantum memory consistency in the infrared and manufactures complex Lee–Wick or tachyonic Ostrogradsky ghosts in the ultraviolet, collapsing Osterwalder–Schrader (OS) reflection positivity.

**Causal Spectral Closure Principle.** *Every causal, unitary, observer-limited gravitational environment—infrared classical noise, ultraviolet graviton self-energy, curved de Sitter or black-hole horizon baths, and unimodular cosmological memory—belongs to the positive Herglotz–Nevanlinna / Källén–Lehmann cone $\rho(\mu^2) \ge 0$. Closing the nonlocal kernel strictly inside this cone via finite-rank positive-weight causal pseudomodes ($w_k > 0$, $\mu_k > 0$) guarantees strictly Hermitian dilations with zero complex ghosts at every rank $M$, admits convergent continuum limits ($M \to \infty$), and establishes an exact **Gravity–Impurity Duality**.*

### Gravity–Impurity Duality

Under this closure, localized four-dimensional matter interacting with an asymptotically safe graviton continuum of UV anomalous dimension $\eta_h$ maps onto a real-time quantum impurity coupled to a sectorial bath of exponent $a$:

$$
0 < \eta_h < 2 \;\iff\; 0 < a \equiv 1 - \frac{\eta_h}{2} < 1
$$

This isomorphism places local 4D graviton–matter dynamics inside **BQP** with polylogarithmic pseudomode compression $M(a, T, \varepsilon) = \mathcal{O}(a^{-1} \ln(T/\varepsilon))$, equates the self-consistent DMFT loop to the 4D Lorentzian spectral-FRG Wetterich equation under the same Banach contraction bound, and exposes a sharp **Herglotz cliff** as $\eta_2^* \to 2^-$ ($a \to 0^+$): the bare Standard Model is driven directly into this cliff, destroying both UV unitarity and BQP compressibility at once—while adding a single **dark $U(1)_D$ gauge boson** ($N_v: 12 \to 13$) simultaneously cures UV unitarity, restores BQP simulability, preserves constructive QFT convergence, maintains Sen's black-hole logarithmic entropy, keeps the Big Bang bounce BKL-free, and supplies $100\%$ of dark matter at $m_{A'} = 3.44\,\mathrm{meV}$.

---

## Mathematical Architecture: 6 Lemmas, 6 Theorems, and 5 Corollaries

Every formal claim in the paper is organized into six Lemmas, six Theorems, and five Corollaries across Sections 2–7, with all 98 underlying clauses verified in Lean 4 without `sorry`:

| Section | Result | Core Statement |
| :--- | :--- | :--- |
| **Sec. 2: Gravity–Impurity Duality** | **Lemma 1** | Zero-ghost pseudomode positivity ($\mathrm{Im}\,D_M(z) \neq 0$ on $\mathbb{C}\setminus\mathbb{R}$) and CPTP contractivity vs. quadratic-truncation ghosts and negative-residue blowup. |
| | **Theorem 1** | Gravity–Impurity Duality ($0 < \eta_h < 2 \iff 0 < a \equiv 1 - \eta_h/2 < 1$), Herglotz-cliff complexity divergence cured by dark $U(1)_D$, and DMFT–FRG Banach isomorphism. |
| | **Corollary 1** | Early-FTQC simulability of local 4D graviton–matter dynamics (52–154 logical qubits) and the unitary remnant Page curve (29–79 logical qubits). |
| **Sec. 3: Infrared CQ Gravity** | **Lemma 2** | $M$-independent arbitrary-rank causal Schur complement ($D(\omega)\Gamma(\omega) \ge \frac{1}{4}\lvert\chi(\omega)\rvert^2$) and assumption-free Kraus–Bhattacharyya non-Gaussian visibility bound. |
| | **Theorem 2** | Cutoff-free Fourier Cauchy–Schwarz elimination of arbitrary $D_0(\mathbf{k}) > 0$, self-dual SQL scaling ($m_* \propto \zeta^{3/5}\rho^{-4/5}t^{-9/5}$), Fuchs 2024 lock-in bound ($\tau_{\mathrm{mem}} \le 5.96\,\mathrm{ms}$), and $0.84\,\mu\mathrm{m}$ Osmium falsification blueprint. |
| **Sec. 4: Ultraviolet Asymptotic Safety** | **Lemma 3** | Sixfold equivalence of $0 < \eta_h < 2$, exact massless spin-2 residue $Z_0 = 1 - \eta_2^*/4 \in (1/2, 1)$, attractive continuum Yukawa force, and zero-parameter Pure GR vertex ($\eta_2^{\mathrm{pure}} = 21/115$). |
| | **Theorem 3** | Ghost-free 4D UV fixed point with 2-loop Goroff–Sagnotti $C^3$ irrelevance, 4-graviton finite-$t$ bootstrap & 4D CDT $d_s: 4 \to 2$ match, $U(1)_Y$ Landau-pole cure, and unconditional dark $U(1)_D$ rescue ($4N_v > N_s + 2N_f$). |
| | **Corollary 2** | Seesaw leptogenesis gauge dichotomy: UV unitarity forces either minimal $2\,N_R$ ($m_{\nu_1} = 0$) or gauged $U(1)_{B-L}$ ($3\,N_R$). |
| **Sec. 5: Constructive 4D Quantum Gravity** | **Lemma 4** | Constructive OS reflection-positivity uniqueness (Herglotz vs. Stelle & IDG failure), $M = \infty$ continuum Banach contraction, Rivasseau LVE non-triviality, and exponential unimodular coercivity ($\det e^{\kappa h} = 1$ on contractible $SL(4,\mathbb{R})/SO(4)$). |
| | **Theorem 4** | Constructive Pure 4D GR ($N_v = 0$, $\alpha_{\mathrm{GR}} = \frac{3}{184\pi} < \alpha_{\mathrm{QED}}$) via 4D phase-cell BPHZ/KP convergence, Harish–Chandra $\mathcal{P}_1(4)$ reflection positivity, Gribov convexity, CAT(0) Karcher averaging, and a uniform-in-$J$ Varadhan continuum equivalence bridge. |
| **Sec. 6: Curved Spacetimes & Regular Black Holes** | **Lemma 5** | $\mathrm{dS}_4$ principal-series positivity, covariant Wald horizon entropy floor, unimodular cosmological-constant decoupling, and linear/exponential-sum singularity no-go theorems. |
| | **Theorem 5** | Dynamical Ori mass-inflation taming (exponential $\to v^2$, or zero at $\kappa_- = 0$), global Ingoing Kerr–Schild ring regularity, and zero-parameter Sen–Cardy logarithmic microstate matching ($c_{\log}^{\mathrm{Sen}} = 31/15 > 0$). |
| | **Corollary 3** | Unitary Page turnover ($4/7$), Python's Lunch collapse at the $C_V > 0$ cold remnant, and Schwinger pair-production suppression ($\Gamma_{\mathrm{pair}} < 10^{-50}$, eliminating the infinite-species paradox). |
| **Sec. 7: Complete Cosmic History** | **Lemma 6** | Isotropic BKL no-go, BGV-evading symmetric Herglotz bounce, and universal BKL Weyl shear ceiling ($\Omega_\sigma^{\mathrm{Herg}}(0) < 0.0725$). |
| | **Corollary 4** | Penrose's Weyl Curvature Hypothesis from Herglotz positivity on $S^4$ and the 122-decade thermodynamic entropy arrow. |
| | **Theorem 6** | Self-consistent Unimodular $(\Lambda, V_4)$ fixed point ($\Omega_{\Lambda,0} \approx 0.685$), perturbation-safe 2025 DESI DR2 dark energy (18-point RSD + Planck ISW), Sorkin low-pass CMB damping cure, and reheating-calibrated 2025 ACT DR6 Starobinsky inflation ($n_s = 0.9742$, $r = 0.0068$). |
| | **Corollary 5** | Built-in two-component dark matter: $3.44\,\mathrm{meV}$ gravitationally produced dark $U(1)_D$ vector bosons (probed by BREAD at $0.83\,\mathrm{THz}$) plus cold Planck-scale remnants. |

---

## Lean 4 Verification Architecture

The formal proof suite verifies all **98 / 98** underlying theorems in Lean 4 with **zero `sorry`** and depends exclusively on the three standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`).

To keep the shared Herglotz–Nevanlinna spectral infrastructure modular across both quantum impurity dynamics and quantum gravity, `QuantumGravity/lean/` imports the standalone [`CausalSpectralClosures`](https://github.com/aarontrowbridge/CausalSpectralClosures) core library:

```text
CausalSpectralClosures (shared core library)
└── 26 core theorems: positive Herglotz cone, finite-rank pseudomodes,
    causal Schur complements, Banach cone contraction, OS/Gram positivity
            │
            ▼  (imported by QuantumGravity/lean/)
QuantumGravity/lean/
├── QuantumGravity.lean                   # Root module re-exporting QGSpectralClosures
├── QuantumGravity/QGSpectralClosures.lean # Re-exports 26 core + proves 72 QG-specific theorems
└── Audit.lean                            # Runs #print axioms on all 98 / 98 theorems
            │
            ▼
    Total: 98 / 98 machine-checked Lean 4 theorems (0 sorry)
```

---

## Repository Layout

```text
QuantumGravity/
├── README.md
├── LICENSE                       # Dual noncommercial license summary
├── LICENSE-CODE                  # PolyForm Noncommercial License 1.0.0
├── LICENSE-PAPER                 # CC BY-NC-SA 4.0
├── CITATION.cff                  # Citation metadata
├── pyproject.toml                # Python package & dependency metadata
├── Makefile                      # Reproducible build & verification targets
├── paper/
│   ├── qg_spectral_closures.tex      # Main manuscript LaTeX source
│   ├── qg_spectral_closures_v24.pdf  # Compiled 50-page manuscript PDF
│   └── figures/                      # All 18 publication vector master PDFs
├── numerics/
│   ├── README.md                     # Complete index of all 45 tracks & 18 figure scripts
│   ├── qg_pub_style.py               # Unified Nature/PRX vector figure typography & palette
│   ├── run_all_figures.py            # Portable driver regenerating paper/figures/*.pdf
│   ├── tracks/                       # 45 numerical audit scripts (track1..track46) + cached JSONs
│   └── figures/                      # 18 master figure scripts (make_fig01..make_fig18)
└── lean/                         # Lean 4 proof workspace importing CausalSpectralClosures
    ├── lean-toolchain                # leanprover/lean4:v4.37.1
    ├── lakefile.lean                 # Lake package requiring CausalSpectralClosures
    ├── lake-manifest.json            # Pinned manifest (CausalSpectralClosures + Mathlib v4.37.1)
    ├── QuantumGravity.lean           # Root module
    ├── QuantumGravity/
    │   └── QGSpectralClosures.lean   # 26 re-exported core + 72 QG-specific theorems (98 total)
    └── Audit.lean                    # Automated #print axioms verification for all 98/98 theorems
```

---

## Quickstart

### Prerequisites
- **Python 3.10+** with `numpy` and `matplotlib` (`pip install -e .` or `pip install numpy matplotlib`)
- **LaTeX** (`pdflatex` with TeX Live) for compiling the manuscript
- **Lean 4 / Lake** (via [elan](https://github.com/leanprover/elan)) for verifying the formal proofs

### Reproducible Build & Verification Targets

```bash
# Verify all 98 Lean 4 proofs (0 sorry)
make lean

# Regenerate all 18 publication vector PDFs into paper/figures/
make figures

# Regenerate a subset of figures (e.g., Figs. 1, 16, 17, 18)
python3 numerics/run_all_figures.py --only 1 16 17 18

# Compile the 50-page manuscript PDF (3 pdflatex passes)
make paper

# Run full automated verification (path hygiene, py_compile, figure smoke tests, Lean build)
make verify

# Remove auxiliary LaTeX files, Python caches, and preview PNGs
make clean
```

---

## Epistemic Scope and Open Frontiers

Section 8 of the manuscript separates every result into three epistemic tiers: **Tier I** (unconditional machine-checked mathematics: 98/98 Lean 4 proofs), **Tier II** (self-consistent 4D numerical closures, multi-loop FRG, Monte Carlo on $SL(4,\mathbb{R})/SO(4)$, 50-digit Kerr integration, perturbation-level cosmology), and **Tier III** (confrontations with 12 published 2016–2025 datasets and five 2026–2040 experimental gates).

Five genuine open frontiers are explicitly delimited in Section 8:
1. **Concrete Mathlib distribution-measure instantiation:** assembling the 98 verified analytic/geometric/measure-theoretic bounds onto a concrete Lebesgue–Bochner measure on $\mathcal{S}'(\mathbb{R}^4, \mathrm{Sym}_0(4))$.
2. **Non-supersymmetric discrete microstate basis:** an explicit Lorentzian lattice enumeration of all $e^{A/(4G_{\mathrm{N}})}$ microstates of a macroscopic 4D Schwarzschild black hole beyond Sen–Cardy logarithmic matching.
3. **Nonlinear 3+1D non-spherical inner-horizon stability:** full 3+1D numerical relativity of the inner-extremal ($\kappa_- = 0$) horizon beyond spherical Ori dynamics.
4. **Spin-0 UV completion of the bounce NEC phase:** deriving the localized effective $\dot{H} > 0$ bounce window from a complete non-perturbative spin-0 unimodular action.
5. **Exact $\mathcal{O}(1)$ selection of the unimodular 4-volume boundary:** tightening the $\sim 10\%$ geometric boundary normalization around $\Omega_{\Lambda,0} = 0.685$ (0.563–0.723 across causal-diamond and particle-horizon boundaries).

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@article{Trowbridge2026QG,
  author  = {Trowbridge, Aaron},
  title   = {Causal Spectral Closures for Quantum Gravity},
  year    = {2026},
  month   = dec,
  url     = {https://github.com/aarontrowbridge/QuantumGravity}
}
```

---

## Licensing

This repository is dual-licensed for noncommercial research:
- **Code, Lean 4 proofs, and numerical scripts:** [PolyForm Noncommercial License 1.0.0](LICENSE-CODE) (`Copyright (c) 2026 Aaron Trowbridge`).
- **Manuscript and figures (`paper/`):** [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](LICENSE-PAPER).

See [LICENSE](LICENSE) for full details. Academic and noncommercial research use is freely permitted with attribution; please contact Aaron Trowbridge for commercial licensing inquiries.
