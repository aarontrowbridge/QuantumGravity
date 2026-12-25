# Numerical Audits & Publication Figure Generators

> **Exploratory scripts.** Titles and comments are working titles and sometimes say more than the results support. What each result is worth is stated in [`docs/STATUS_OF_IDEAS.md`](../docs/STATUS_OF_IDEAS.md).

This directory contains all **61 numerical audit scripts** (`tracks/track1`–`track62`, omitting unused index `track3`), **27 cached high-precision JSON result bundles** (`tracks/track36_results.json`–`track62_results.json`), the unified Nature/PRX plotting style module (`qg_pub_style.py`), and all **26 publication figure generators** (**4 main-body conceptual schematics** `figures/make_main_fig01.py`–`make_main_fig04.py` + **22 quantitative appendix master figures** `figures/make_fig01.py`–`make_fig22.py`).

All scripts use portable `pathlib.Path(__file__).resolve()` paths (pure `numpy` + `matplotlib`, zero `scipy`) and can be executed from **any working directory**.

## Running Scripts

```bash
# Regenerate all 26 vector PDFs (4 main-body + 22 appendix) into paper/figures/
python3 numerics/run_all_figures.py

# Regenerate only the 4 main-body conceptual figures
python3 numerics/run_all_figures.py --main

# Regenerate specific appendix figures (e.g., Figs. 1, 19, 20, 21, 22)
python3 numerics/run_all_figures.py --only 1 19 20 21 22

# Run any individual figure generator directly
python3 numerics/figures/make_fig22.py

# Run any individual numerical audit track
python3 numerics/tracks/track52_nonperturbative_4d_lattice_hmc.py
```

- Vector PDFs are written to `paper/figures/fig_mainXX_*.pdf` and `paper/figures/figXX_*.pdf`.
- Diagnostic preview PNGs are written to `numerics/preview/` (gitignored; created automatically).
- Cached JSON outputs for Tracks 36–62 are written to and read from `numerics/tracks/trackXX_results.json`.

---

## Main-Body Conceptual Figure Generators (`numerics/figures/`)

| Script | Output PDF (`paper/figures/`) | Topic |
| :--- | :--- | :--- |
| `make_main_fig01.py` | `fig_main01_herglotz_cone_gravity_impurity_duality.pdf` | Complex $z$-plane Herglotz cone vs. derivative truncations & Gravity–Impurity spin-2 cliff |
| `make_main_fig02.py` | `fig_main02_master_theorem_115_architecture.pdf` | Proof DAG & three-tier epistemic roadmap to Grand Unified Master Theorem #115 |
| `make_main_fig03.py` | `fig_main03_kerr_herglotz_bh_two_layer_defense.pdf` | Classical GR vs. Kerr–Herglotz regular BH interior, two-layer defense & unitary Page turnover |
| `make_main_fig04.py` | `fig_main04_cosmic_history_and_2026_2040_gates.pdf` | 60-decade unified cosmic history & five 2026–2040 falsifiable experimental gates |

---

## Appendix Quantitative Figure Generators (`numerics/figures/`)

| Script | Output PDF (`paper/figures/`) | Topic |
| :--- | :--- | :--- |
| `make_fig01.py` | `fig01_ir_cq_master.pdf` | Infrared cutoff-free CQ gravity bounds & $0.84\,\mu\mathrm{m}$ Osmium falsification blueprint |
| `make_fig02.py` | `fig02_uv_herglotz_landscape.pdf` | 4D Herglotz spectral-FRG fixed point & Standard Model + dark $U(1)_D$ matter landscape |
| `make_fig03.py` | `fig03_uv_multiloop_gauge.pdf` | Multi-loop Cutkosky Dalitz cuts ($L \le 4$), Goroff–Sagnotti $C^3$, gauge stability & mSTI |
| `make_fig04.py` | `fig04_uv_bootstrap_sm_cdt.pdf` | 4-graviton UV positivity bootstrap, 4-scheme FRG audit, SM + $U(1)_D$ RG & 4D CDT |
| `make_fig05.py` | `fig05_constructive_os_lve.pdf` | Constructive continuum limit, OS reflection positivity, LVE resummation & non-triviality |
| `make_fig06.py` | `fig06_constructive_bkar_unimodular.pdf` | Multi-scale BKAR disk, exponential unimodular gravity, Kotecký–Preiss & OS4 cluster decay |
| `make_fig07.py` | `fig07_constructive_ir_largenv_fp.pdf` | Constructive IR–UV duality, large-$N_v$ contraction & phase-cell Faddeev–Popov ghost audit |
| `make_fig08.py` | `fig08_curved_ds4_master.pdf` | Curved $\mathrm{dS}_4$ principal-series positivity, quasinormal modes & inhomogeneous backreaction |
| `make_fig09.py` | `fig09_curved_bh_page_unimodular.pdf` | Regular black-hole singularity resolution, covariant Wald thermodynamics & Page curve |
| `make_fig10.py` | `fig10_empirical_cmb_gw_shortrange.pdf` | Empirical confrontation: 2025 ACT DR6 CMB, gravitational waves & Eöt-Wash short-range bounds |
| `make_fig11.py` | `fig11_empirical_master_map.pdf` | Asymptotically safe $\mathrm{dS}_4$ horizon entropy floor & 46-decade empirical landscape map |
| `make_fig12.py` | `fig12_levelb_bphz_microstates.pdf` | Level-B 4D phase-cell BPHZ Zimmermann-forest subtraction & Sen–Cardy BH microstates |
| `make_fig13.py` | `fig13_lambda_origin_desi_dr2.pdf` | Origin of $\Lambda_{\mathrm{obs}} \sim 10^{-122}\,M_{\mathrm{Pl}}^2$ via Unimodular Herglotz CKN & DESI DR2 |
| `make_fig14.py` | `fig14_qg_complexity_impurity_bridge.pdf` | Gravity–Impurity BQP complexity cliff, Python's Lunch collapse & early-FTQC blueprint |
| `make_fig15.py` | `fig15_pure_gr_levelc_bridge.pdf` | Pure 4D GR ($N_v = 0$) constructive Level-(C) breakthrough on $SL(4,\mathbb{R})/SO(4)$ |
| `make_fig16.py` | `fig16_bh_dynamics_kerr_unitarity.pdf` | Ori mass inflation taming, 50-digit Kerr–Herglotz ring regularity, echoes & unitary S-matrix |
| `make_fig17.py` | `fig17_de_microscopic_perturbations_omega.pdf` | Microscopic Bianchi dark energy, 18-point RSD / Planck ISW perturbations & $\Omega_\Lambda$ fixed point |
| `make_fig18.py` | `fig18_bigbang_inflation_dm_weyl.pdf` | Nonsingular BKL-free bounce, ACT DR6 reheating, trans-Planckian WKB, $U(1)_D$ DM & Weyl hypothesis |
| `make_fig19.py` | `fig19_frontiers_dm_bounce_bh_edt.pdf` | Frontier audits: $\mathbb{Z}_2$ kinetic mixing, Gauss–Codazzi bounce & $\ell \ge 2$ BH, zero-scale $\mathcal{R}_K$ & Laiho 4D EDT |
| `make_fig20.py` | `fig20_forthcoming_experiments_2026_2040.pdf` | Forthcoming 2026–2040 experimental Fisher forecasts & discovery pipeline across all 5 gates |
| `make_fig21.py` | `fig21_frontier_horizon_bh_bounce_unimodular.pdf` | Frontier closures: Lorentzian $H_{\mathrm{hor}}$ chaos/Page, nonlinear $\ell=0,2,4$ BH PDE, ADM FRG bounce & continuum OS4 $V_4$ |
| `make_fig22.py` | `fig22_nonperturbative_4d_as_lattice_bphz_measure.pdf` | Non-perturbative 4D lattice HMC OS positivity, $S^4$ $f(R)$ ($n \le 50$), $L=4,6,8$ lattice scaling & 40-scale Polchinski/BPHZ |

---

## Numerical Track Scripts (`numerics/tracks/`)

| Track | Script | Scope |
| :---: | :--- | :--- |
| 1 | `track1_cutoff_free_cq.py` | 3D Fourier Cauchy–Schwarz cutoff-free classical–quantum gravity bounds |
| 2 | `track2_scale_invariant_frg.py` | Scale-invariant 4D Herglotz spectral-FRG integrating-factor fixed-point solver |
| 4 | `track4_ds_qnm_and_inflation.py` | Curved $\mathrm{dS}_4$ quasinormal modes and Starobinsky-like inflation benchmarks |
| 5 | `track5_spin2_sm_herglotz_landscape.py` | Spin-2 graviton anomalous dimension landscape across SM, $U(1)_D$, $SU(5)$, $SO(10)$ |
| 6 | `track6_ds4_kl_and_collider.py` | $\mathrm{dS}_4$ Källén–Lehmann principal series and collider dark-sector reach |
| 7 | `track7_cq_experimental_blueprint.py` | Sub-micron Osmium CQ falsification blueprint & Fuchs 2024 lock-in analysis |
| 8 | `track8_york_dewitt_starobinsky_act2025.py` | York–DeWitt conformal factor and 2025 ACT DR6 Starobinsky confrontation |
| 9 | `track9_ds4_entropy_and_master_data.py` | $\mathrm{dS}_4$ horizon entropy floor and 46-decade master empirical synthesis |
| 10 | `track10_bayesian_cmb_and_eotwash.py` | Bayesian CMB likelihoods and Eöt-Wash 2020 short-range Yukawa constraints |
| 11 | `track11_regular_bh_and_singularity_nogo.py` | Regular black-hole cores and linear/exponential-sum singularity no-go audits |
| 12 | `track12_kappa_sensitivity_and_msti.py` | Regulator sensitivity ($\kappa$) and modified Slavnov–Taylor identity (mSTI) restoration |
| 13 | `track13_parameter_free_vertex_and_gauge.py` | Zero-parameter 't Hooft–Veltman + Reuter spin-2 vertex and gauge stability ($\alpha \in [0, 4]$) |
| 14 | `track14_dynamical_ds4_backreaction.py` | Dynamical $\mathrm{dS}_4$ backreaction and Herglotz memory relaxation |
| 15 | `track15_pbh_remnants_and_et_reach.py` | Primordial black-hole cold remnants and Einstein Telescope SGWB reach |
| 16 | `track16_two_loop_goroff_sagnotti_and_msti.py` | Two-loop Goroff–Sagnotti $C^3$ sunset, recursive Dalitz cuts ($L \le 4$) & optical-theorem mSTI |
| 17 | `track17_inhomogeneous_ds4_and_sgwb.py` | Inhomogeneous $\mathrm{dS}_4$ perturbations, IR graviton loop resummation & SGWB |
| 18 | `track18_efthedron_positivity_and_schemes.py` | 4-graviton EFThedron Hankel positivity bounds & 4-scheme FRG robustness audit |
| 19 | `track19_covariant_wald_nonlocal_action.py` | Covariant diffeomorphism-invariant Wald entropy & singularity-resolution trichotomy |
| 20 | `track20_covariant_regular_bh_action.py` | Exact covariant variational regular black hole, cold remnant & logarithmic entropy |
| 21 | `track21_finite_t_crossing_bootstrap.py` | Finite-$t$ smeared positivity & crossing-symmetric 4-graviton bootstrap island |
| 22 | `track22_sm_unification_and_cdt.py` | 2-loop SM + dark $U(1)_D$ RG unification ($M_H$) & 4D CDT spectral dimension |
| 23 | `track23_page_curve_and_unimodular_cc.py` | Unitary cold-remnant Page curve & unimodular cosmological-constant stability |
| 24 | `track24_constructive_os_banach_continuum.py` | Lanford–Kantorovich Banach fixed-point certificate & OS reflection positivity |
| 25 | `track25_constructive_lve_and_continuum_banach.py` | Infinite-dimensional continuum Banach contraction & Rivasseau LVE non-triviality |
| 26 | `track26_multiscale_bkar_cluster_expansion.py` | Multi-scale Herglotz slice decomposition, BKAR tree expansion & OS4 cluster decay |
| 27 | `track27_exponential_unimodular_herglotz_kp.py` | Exponential unimodular gravity ($\det e^{\kappa h} = 1$) & Kotecký–Preiss convergence |
| 28 | `track28_large_nv_ir_freedom_rg_contraction.py` | Large-$N_v$ Gawedzki–Kupiainen weak-coupling limit & RG contraction |
| 29 | `track29_phase_cell_bphz_fp_ghost.py` | 4D phase-cell localization & exponential-unimodular Faddeev–Popov ghost bounds |
| 30 | `track30_bphz_forest_fp_shooting.py` | Level-B 4D phase-cell BPHZ Zimmermann-forest subtraction & FP shooting |
| 31 | `track31_sen_cardy_bh_microstates.py` | Microscopic 4D black-hole logarithmic entropy (Sen 1-loop + Carlip Cardy) |
| 32 | `track32_unimodular_lambda_desi_dr2.py` | Unimodular Herglotz CKN origin of $\Lambda_{\mathrm{obs}}$ & 2025 DESI DR2 confrontation |
| 33 | `track33_qg_bqp_complexity_cliff.py` | Gravity–Impurity BQP complexity cliff, Python's Lunch & early-FTQC resource compilation |
| 34 | `track34_pure_gr_levelc_sdiff_os.py` | Pure 4D GR ($N_v = 0$) Level-(C) $SL(4,\mathbb{R})/SO(4)$ Monte Carlo & Gribov convexity |
| 35 | `track35_sobolev_varadhan_continuum_bridge.py` | Continuum-limit Sobolev $H^s$ tightness, CAT(0) Karcher averaging & Varadhan bridge |
| 36 | `track36_bh_mass_inflation_ori.py` | Inner-horizon Ori mass inflation ODEs & Herglotz core stabilization (+ `track36_results.json`) |
| 37 | `track37_kerr_herglotz_eht_echoes.py` | 50-digit covariant Kerr–Herglotz ring regularity, EHT shadows & GW echoes (+ `track37_results.json`) |
| 38 | `track38_bh_unitary_smatrix_islands.py` | Explicit 10-/12-qubit unitary BH evaporation S-matrix & pair-production suppression (+ `track38_results.json`) |
| 39 | `track39_de_microscopic_bianchi_kernel.py` | Microscopic Unimodular Bianchi-exchange dark-energy kernel $Q(z)$ (+ `track39_results.json`) |
| 40 | `track40_de_perturbations_cmb_fs8.py` | Linear perturbation cosmology: 18-point RSD $f\sigma_8(z)$, Sorkin CMB & Planck ISW (+ `track40_results.json`) |
| 41 | `track41_unimodular_omega_lambda_fixedpoint.py` | Self-consistent Unimodular $(\Lambda, V_4)$ Banach fixed point for $\Omega_{\Lambda,0}$ (+ `track41_results.json`) |
| 42 | `track42_bigbang_bkl_bgv_herglotz.py` | Nonsingular Herglotz bounce, BGV evasion & BKL shear ceiling (+ `track42_results.json`) |
| 43 | `track43_uv_to_starobinsky_reheating.py` | UV fixed point $\to$ Starobinsky plateau attractor & Boltzmann reheating (+ `track43_results.json`) |
| 44 | `track44_transplanckian_bogoliubov_fnl.py` | Trans-Planckian Herglotz dispersion, exact Bogoliubov $\lvert\beta_k\rvert^2$ & $f_{\mathrm{NL}}$ (+ `track44_results.json`) |
| 45 | `track45_dark_matter_u1d_remnants_relic.py` | Built-in dark matter relic abundance ($3.44\,\mathrm{meV}$ dark $U(1)_D$ + cold remnants) (+ `track45_results.json`) |
| 46 | `track46_weyl_curvature_hypothesis_entropy.py` | Penrose's Weyl Curvature Hypothesis on $S^4$ & 122-decade entropy arrow (+ `track46_results.json`) |
| 47 | `track47_dark_u1d_kinetic_mixing_mev_triangle.py` | 2-loop AS $\mathbb{Z}_2$ kinetic mixing ($\varepsilon_{\mathrm{mix}}^* = 0$), Cosmic $\mathrm{meV}$ Triangle, SIDM & PBH scope (+ `track47_results.json`) |
| 48 | `track48_spin0_bounce_and_nonspherical_bh.py` | Covariant Born–Infeld/Gauss–Codazzi bounce & non-spherical $\ell \ge 2$ 1+1D BH PDE stability (+ `track48_results.json`) |
| 49 | `track49_bh_microstate_enum_v4_selection_edt.py` | Discrete horizon microstate DP, unimodular MaxEnt $V_4$ & Syracuse 4D EDT confrontation (+ `track49_results.json`) |
| 50 | `track50_forthcoming_experiments_forecasts.py` | Full 2026–2040 experimental Fisher-forecast & discovery pipeline across all 5 gates (+ `track50_results.json`) |
| 51 | `track51_noncircular_rlambda_desi_cmb.py` | Zero-extra-scale covariant Kretschmann ratio $\mathcal{R}_K(x)$ DESI DR2, RSD/ISW & Sorkin cure (+ `track51_results.json`) |
| 52 | `track52_nonperturbative_4d_lattice_hmc.py` | Non-perturbative 4D lattice HMC on $SL(4,\mathbb{R})/SO(4)$ ($L=4,6$): Herglotz OS RP vs. Stelle ghost & $C_{\mathrm{tot}}^{\mathrm{NP}}$ (+ `track52_results.json`) |
| 53 | `track53_lorentzian_horizon_hamiltonian.py` | Explicit Lorentzian stretched-horizon Hamiltonian $H_{\mathrm{hor}}$: $SO(3)$ Cardy microstates, spectral form factor & MSS chaos cap (+ `track53_results.json`) |
| 54 | `track54_nonlinear_nonspherical_bh_pde.py` | Nonlinear coupled multi-mode ($\ell=0,2,4$) double-null BH interior PDE & two-layer defense (+ `track54_results.json`) |
| 55 | `track55_frg_derivation_bounce_action.py` | Foliated 4D ADM Wetterich FRG derivation of the Born–Infeld/Gauss–Codazzi bounce action (+ `track55_results.json`) |
| 56 | `track56_unimodular_volume_variance_and_boundary.py` | Continuum OS4 cluster volume variance & zero-fit $\Omega_\Lambda^*(\mathrm{PLC})$ fixed point (+ `track56_results.json`) |
| 57 | `track57_nonperturbative_4d_asymptotic_safety.py` | Non-perturbative 4D AS audit: coupled 2-channel Banach–Kantorovich, 4-regulator stability, $S^4$ $f(R)$ ($N=50$) & $L=4,6,8$ lattice crossing (+ `track57_results.json`) |
| 58 | `track58_constructive_bphz_overlapping_and_interacting_measure.py` | Constructive 3-loop $K_4$ overlapping Zimmermann forests (28.7 orders), analytic $C_{\mathrm{tot}}^{(1)} < 30$ & 40-scale Polchinski flow (+ `track58_results.json`) |
| 59 | `track59_all_n_vertex_banach_lipschitz_and_mswi_flow.py` | Coupled all-$n$ graviton vertex hierarchy ($N_{\max} = 4$–$8$, $N = 10, 12$ plateau), Banach-space Fréchet Hessian Lipschitz contraction ($K < 1$, $0/1{,}000$ stress violations) & 50-e-fold bimetric mSWI invariant-manifold IR restoration (+ `track59_results.json`) |
| 60 | `track60_sl4_bakry_emery_geodesic_convexity_and_hessian_audit.py` | Global $SL(4,\mathbb{R})/SO(4)$ geodesic convexity, Cartan–Einstein $\mathrm{Ric} = -g$, uniform Bakry–Émery gap ($\lambda_{\mathrm{BE}} = m_k^2/\kappa^2 - 1 > 0$), and 4D $L = 4$ ($2{,}304$-DOF) lattice Poincaré ($0/6{,}174$ violations), block-spin Hessian ($0/252$ violations) & Helffer–Sjöstrand decay stiffening audit (+ `track60_results.json`) |
| 61 | `track61_frontier1_abc_closure_audit.py` | Non-perturbative 4D audit of bare-EH harmonic-slice no-go vs. UV-AS Herglotz stabilization, geodesic FP pullback near $\partial\Omega_G$ (normal $+\lambda_1^{-2}$ vs. tangential $-0.185/\lambda_1$), calm-distance rough-link Combes–Thomas decay (`0/524,288` violations up to $w_e = 10^8$), & off-shell 4D Herglotz–Hölder / all-$n$ mSWI contraction (+ `track61_results.json`) |
| 62 | `track62_multiscale_schur_block_spin_induction.py` | Gauge-fixing-free 4D $4^4 \to 2^4$ block-spin Schur-complement convexity (`0` neg. evals / 15 configs, `9/9` HMC ensembles), nested $4^4 \to 2^4 \to 1^4$ UV-stabilized coercivity, & 40-scale Balaban inductive-ball IR closure (+ `track62_results.json`) |
