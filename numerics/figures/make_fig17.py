#!/usr/bin/env python3
"""Master Figure 17: Microscopic Herglotz Dark Energy, Linear Perturbations,
Stochastic Lambda Low-Pass Cure, & Unimodular Omega_Lambda Fixed Point
(Theorem 5(ii)-(iv), Lean #91-#93).

  (a) Microscopic Herglotz Dark Energy vs. DESI DR2 & Bare-Log UV Wall
      (Thm. 5(iii), Lean #91-#92):
      Effective equation of state w_eff(z) across z in [0, 2.33] for the
      UV-regulated causal 1-pseudomode Herglotz kernel (Pantheon+ Delta chi^2 = -9.32,
      DESY5 -17.08, Union3 -12.11, rho_Lambda > 0 to z = 1000) crossing w = -1
      smoothly at z_peak ~ 0.45-0.63 without ghosts, with shaded DESI DR2 CPL
      1-sigma band and clean callout for the bare log-RVM UV wall (nu_H < 8.0e-5).
  (b) Full Linear-Perturbation Audit: 18 RSD f*sigma_8(z) Datasets & ISW
      Discriminator (Thm. 5(iv), Lean #92):
      Main plot: f*sigma_8(z) vs. z in [0, 2.0] with all 18 published RSD error bars
      vs. LCDM (chi^2 = 12.03, S_8 = 0.833), Conserved Herglotz (chi^2 = 11.52),
      and Hybrid eps_Q = 0.30 (chi^2 = 11.79, S_8 = 0.809).
      Inset: Low-ell ISW fractional shift Delta C_ell^ISW (%) vs. matter-coupling
      fraction eps_Q in [0, 1] with Planck +/-15% pass band (eps_Q in [0, 0.35]
      passes at -4% to +8%, while pure eps_Q = 1 fails at +34-45%).
  (c) Herglotz Causal Low-Pass Cure of Sorkin's Everpresent-Lambda CMB Problem
      (Thm. 5(ii), Lean #92):
      Log-scale delta rho_Lambda / rho_tot(z) across 1 + z in [1, 10^10]
      (today through CMB z_* = 1092 to BBN z = 10^9): raw Sorkin Everpresent-Lambda
      staying O(0.6) everywhere (1,038 sigma Planck l_A violation) vs. Herglotz
      causal-memory low-pass filter (H_IR / H_0 = 1.0, 1.5, 2.0) plunging to
      1.1-4.6e-9 at CMB (2.4e8x suppression) and ~10^-32 at BBN while preserving
      the late-time O(H_0^2) floor today.
  (d) Self-Consistent Unimodular (Lambda, V_4) O(1) Fixed Point for Omega_Lambda
      (Thm. 5(ii), Lean #93):
      Cobweb / fixed-point curves Phi(Omega_Lambda) = C / sqrt(v_4(Omega_Lambda))
      vs. Omega_Lambda in [0.05, 0.98] against y = Omega_Lambda and observed
      Planck+DESI band Omega_{Lambda,0} = 0.685 +/- 0.007:
      Particle-horizon full-Planck Phi_HT^PH crossing at Omega_Lambda^* = 0.723
      (+5.5%), reduced-Planck past-lightcone & causal-diamond Banach contractions
      crossing at [0.563, 0.606] (|Phi'| < 1), and Sorkin past-lightcone crossing
      at 0.787.

Exact numerical data loaded from track39_results.json, track40_results.json,
track41_results.json (with exact background/perturbation/quadrature solvers from
track39, track40, track41 — pure numpy, zero scipy).
"""

from __future__ import annotations

import json
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NUMERICS_DIR = REPO_ROOT / "numerics"
TRACKS_DIR = NUMERICS_DIR / "tracks"
FIGURES_OUT = REPO_ROOT / "paper" / "figures"
for _p in (str(NUMERICS_DIR), str(TRACKS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qg_pub_style import (
    PALETTE,
    apply_pub_style,
    panel_label,
    style_axes,
    clean_tag,
    save_master_fig,
)
from track32_unimodular_lambda_desi_dr2 import DESI_DR2_DATASETS
from track39_de_microscopic_bianchi_kernel import solve_pseudomode_self_consistent
import track40_de_perturbations_cmb_fs8 as t40
import track41_unimodular_omega_lambda_fixedpoint as t41


def main() -> None:
    apply_pub_style()

    with open(TRACKS_DIR / "track39_results.json") as f:
        d39 = json.load(f)
    with open(TRACKS_DIR / "track40_results.json") as f:
        d40 = json.load(f)
    with open(TRACKS_DIR / "track41_results.json") as f:
        d41 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6))
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.090, top=0.920, wspace=0.33, hspace=0.43)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): Microscopic Herglotz DE vs. DESI DR2 & Bare-Log UV Wall
    # =========================================================================
    uv_fits = d39["model_b_causal_1pseudomode_memory"]["uv_regulated_Htr_1p6_from_z1000"]
    z_plot = np.linspace(0.0, 2.33, 400)
    f_cpl = z_plot / (1.0 + z_plot)

    # Shaded DESI DR2 + CMB + DESY5 CPL 1-sigma error band (exact correlated error propagation)
    ds_d5 = DESI_DR2_DATASETS["DESY5"]
    w_cpl_mean = ds_d5["w0"] + ds_d5["wa"] * f_cpl
    w_cpl_sig = np.sqrt(
        ds_d5["sig_w0"] ** 2
        + (f_cpl * ds_d5["sig_wa"]) ** 2
        + 2.0 * ds_d5["rho"] * ds_d5["sig_w0"] * ds_d5["sig_wa"] * f_cpl
    )

    ax_a.fill_between(
        z_plot, w_cpl_mean - w_cpl_sig, w_cpl_mean + w_cpl_sig,
        color=PALETTE["ice"], edgecolor=PALETTE["sky"], lw=0.45, alpha=0.85, zorder=1,
        label=r"DESI DR2 + DESY5 CPL ($1\sigma$)",
    )
    ax_a.plot(z_plot, w_cpl_mean, color=PALETTE["sky"], ls=":", lw=1.0, alpha=0.80, zorder=2)
    ax_a.axhline(-1.0, color=PALETTE["slate"], ls="--", lw=1.05, zorder=2)

    curve_specs = [
        ("Pantheon+", PALETTE["navy"],  "-",  r"Pantheon+ ($\Delta\chi^2 = -9.32$)"),
        ("DESY5",     PALETTE["teal"],  "-",  r"DESY5 ($\Delta\chi^2 = -17.08$)"),
        ("Union3",    PALETTE["amber"], "-.", r"Union3 ($\Delta\chi^2 = -12.11$)"),
    ]
    z_peaks = []
    for ds_name, col, ls, lbl in curve_specs:
        fit = uv_fits[ds_name]
        sol = solve_pseudomode_self_consistent(
            gamma_over_H0=fit["gamma_over_H0"],
            nu_M=fit["nu_M"],
            z_in=1000.0,
            H_tr_over_H0=1.6,
            equilibrium_ic=False,
            n_pts=2400,
            n_iter=12,
        )
        w_interp = np.interp(z_plot, sol["z"], sol["w_eff"])
        ax_a.plot(z_plot, w_interp, color=col, ls=ls, lw=1.75, zorder=5, label=lbl)
        zp = fit["z_peak"]
        z_peaks.append(zp)
        ax_a.scatter([zp], [-1.0], color=col, ec="white", s=26, zorder=7, lw=0.55)

    # Annotate smooth ghost-free crossing window in completely open lower-left space
    ax_a.annotate(
        "Ghost-free crossing\n" + r"$z_{\mathrm{peak}} \approx 0.45$–$0.63$",
        xy=(0.53, -1.018), xytext=(0.08, -1.29),
        fontsize=5.15, color=PALETTE["teal"], fontweight="semibold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=7,
    )

    # Bare log-RVM UV wall callout box in lower-left open region
    nu_wall = d40["bare_log_uv_wall"]["nu_H_max_cmb_3sig"]
    ax_a.text(
        0.04, 0.05,
        r"Bare log-RVM BBN/CMB UV wall:" + "\n"
        + rf"$\nu_H < {nu_wall*1e5:.1f}\times 10^{{-5}}$ (CMB $3\sigma$)" + "\n"
        + r"Herglotz UV-reg.: $\rho_\Lambda > 0$ to $z=1000$",
        transform=ax_a.transAxes, fontsize=4.9, color=PALETTE["crimson"],
        fontweight="semibold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["rose"], edgecolor=PALETTE["crimson"],
                  lw=0.55, alpha=0.88),
        zorder=7,
    )

    ax_a.text(2.29, -1.03, r"$\Lambda$CDM ($w=-1$)", fontsize=5.0, color=PALETTE["slate"],
              ha="right", va="top")
    clean_tag(ax_a, 0.97, 0.96, r"Thm. 5(iii) · Lean #91–#92",
              color=PALETTE["navy"], ha="right", va="top", fontsize=5.35, bold=True)

    ax_a.set_xlim(0.0, 2.33)
    ax_a.set_ylim(-1.72, -0.58)
    ax_a.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_a.set_xlabel(r"Redshift $z$")
    ax_a.set_ylabel(r"Effective equation of state $w_{\mathrm{eff}}(z)$")
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.89), fontsize=4.75,
                handlelength=1.35, borderpad=0.18, labelspacing=0.14)
    style_axes(ax_a, minor_x=True, minor_y=True)
    panel_label(ax_a, "a", "Microscopic Herglotz DE vs. DESI DR2", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (b): 18 RSD f*sigma_8(z) Datasets & ISW Discriminator Inset
    # =========================================================================
    # Compute exact continuous growth curves matching track40_results.json
    _, _, bg_lcdm = t40.fit_cmb_anchored_params("lcdm", {})
    gr_lcdm = t40.solve_growth_and_isw(bg_lcdm, lcdm_ref=None)

    _, _, bg_cons = t40.fit_cmb_anchored_params("uhe_conserved", {"delta0": 0.248, "delta1": -0.890})
    gr_cons = t40.solve_growth_and_isw(bg_cons, lcdm_ref=gr_lcdm)

    _, _, bg_hyb = t40.fit_cmb_anchored_params("uhe_hybrid", {"delta0": 0.248, "delta1": -0.890, "eps_Q": 0.30})
    gr_hyb = t40.solve_growth_and_isw(bg_hyb, lcdm_ref=gr_lcdm)

    z_rsd_grid = np.linspace(0.0, 2.0, 300)
    N_rsd_grid = -np.log(1.0 + z_rsd_grid)

    def interp_fs8(bg, gr):
        return np.interp(N_rsd_grid, bg["N"], gr["fs8_vel"])

    fs8_lcdm = interp_fs8(bg_lcdm, gr_lcdm)
    fs8_cons = interp_fs8(bg_cons, gr_cons)
    fs8_hyb = interp_fs8(bg_hyb, gr_hyb)

    # Plot all 18 published RSD points from track40_results.json
    rsd_pts = d40["rsd_dataset"]
    z_pts = np.array([pt["z"] for pt in rsd_pts], dtype=float)
    y_pts = np.array([pt["fs8"] for pt in rsd_pts], dtype=float)
    e_pts = np.array([pt["sig"] for pt in rsd_pts], dtype=float)

    ax_b.errorbar(
        z_pts, y_pts, yerr=e_pts, fmt="o", ms=2.8, color=PALETTE["sky"],
        ecolor=PALETTE["slate"], elinewidth=0.70, capsize=1.6, capthick=0.65,
        alpha=0.88, zorder=4, label="18 RSD datasets (BOSS/eBOSS/DESI)",
    )

    m_lcdm = d40["models"]["LCDM"]
    m_cons = d40["models"]["UHE-D5 (Conserved)"]
    m_hyb = d40["models"]["UHE-D5 (Hybrid 0.30)"]

    ax_b.plot(
        z_rsd_grid, fs8_lcdm, color=PALETTE["slate"], ls="--", lw=1.45, zorder=5,
        label=rf"$\Lambda$CDM ($\chi^2={m_lcdm['chi2_rsd']:.2f},\,S_8={m_lcdm['S8_0']:.3f}$)",
    )
    ax_b.plot(
        z_rsd_grid, fs8_cons, color=PALETTE["navy"], ls="-", lw=1.75, zorder=6,
        label=rf"Conserved Herglotz ($\chi^2={m_cons['chi2_rsd']:.2f}$)",
    )
    ax_b.plot(
        z_rsd_grid, fs8_hyb, color=PALETTE["teal"], ls="-", lw=1.80, zorder=6,
        label=rf"Hybrid $\epsilon_Q=0.30$ ($\chi^2={m_hyb['chi2_rsd']:.2f},\,S_8={m_hyb['S8_0']:.3f}$)",
    )

    clean_tag(ax_b, 0.03, 0.96, r"Thm. 5(iv) · Lean #92",
              color=PALETTE["navy"], ha="left", va="top", fontsize=5.35, bold=True)

    ax_b.set_xlim(-0.04, 2.04)
    ax_b.set_ylim(-0.02, 0.75)
    ax_b.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_b.set_yticks([0.0, 0.15, 0.30, 0.45, 0.60, 0.75])
    ax_b.set_xlabel(r"Redshift $z$")
    ax_b.set_ylabel(r"Growth rate $f\sigma_8(z)$")
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=4.60,
                handlelength=1.30, borderpad=0.18, labelspacing=0.13)
    style_axes(ax_b, minor_x=True, minor_y=True)
    panel_label(ax_b, "b", r"18 RSD $f\sigma_8(z)$ Audit & ISW Discriminator", x=-0.18, y=1.06)

    # Clean inset in open lower-center/right area strictly below f*sigma_8 curves
    eps_scan = np.linspace(0.0, 1.0, 11)
    isw_d5 = []
    isw_pp = []
    for eq in eps_scan:
        _, _, bg1 = t40.fit_cmb_anchored_params("uhe_hybrid", {"delta0": 0.248, "delta1": -0.890, "eps_Q": float(eq)})
        gr1 = t40.solve_growth_and_isw(bg1, lcdm_ref=gr_lcdm)
        r1 = np.mean([gr1["C_ell_isw"][e] / gr_lcdm["C_ell_isw"][e] for e in gr1["C_ell_isw"]])
        isw_d5.append(100.0 * (r1 - 1.0))

        _, _, bg2 = t40.fit_cmb_anchored_params("uhe_hybrid", {"delta0": 0.162, "delta1": -0.620, "eps_Q": float(eq)})
        gr2 = t40.solve_growth_and_isw(bg2, lcdm_ref=gr_lcdm)
        r2 = np.mean([gr2["C_ell_isw"][e] / gr_lcdm["C_ell_isw"][e] for e in gr2["C_ell_isw"]])
        isw_pp.append(100.0 * (r2 - 1.0))

    ax_bin = ax_b.inset_axes([0.36, 0.135, 0.51, 0.325])
    ax_bin.axhspan(-15.0, 15.0, color=PALETTE["mint"], alpha=0.55, zorder=0)
    ax_bin.axhline(15.0, color=PALETTE["sage"], ls="--", lw=0.75, zorder=1)
    ax_bin.axhline(-15.0, color=PALETTE["sage"], ls="--", lw=0.75, zorder=1)
    ax_bin.axhline(0.0, color=PALETTE["slate"], ls=":", lw=0.6, zorder=1)
    ax_bin.axvline(0.35, color=PALETTE["teal"], ls=":", lw=0.75, zorder=2)

    ax_bin.plot(eps_scan, isw_d5, color=PALETTE["crimson"], lw=1.35, marker="o", ms=2.0,
                markevery=2, label="DESY5", zorder=5)
    ax_bin.plot(eps_scan, isw_pp, color=PALETTE["navy"], lw=1.25, ls="--", marker="s", ms=1.8,
                markevery=2, label="Pantheon+", zorder=5)

    ax_bin.text(0.04, -13.0, r"Planck $\pm 15\%$ pass", fontsize=4.3, color=PALETTE["sage"],
                fontweight="bold", ha="left", va="bottom")
    ax_bin.text(0.95, 48.0, r"$+45\%$ fail", fontsize=4.35, color=PALETTE["crimson"],
                fontweight="bold", ha="right", va="bottom")

    ax_bin.set_xlim(-0.02, 1.03)
    ax_bin.set_ylim(-18.0, 62.0)
    ax_bin.set_xticks([0.0, 0.35, 0.7, 1.0])
    ax_bin.set_xticklabels(["0", "0.35", "0.7", "1"])
    ax_bin.set_yticks([-15, 0, 15, 30, 45])
    ax_bin.tick_params(labelsize=4.65, length=1.8, pad=0.8)
    ax_bin.set_xlabel(r"Coupling fraction $\epsilon_Q$", fontsize=4.85, labelpad=0.6)
    ax_bin.set_ylabel(r"$\Delta C_\ell^{\mathrm{ISW}}$ (%)", fontsize=4.85, labelpad=0.5)
    ax_bin.set_title("Low-$\\ell$ ISW discriminator", fontsize=4.95, pad=1.4, fontweight="semibold")
    ax_bin.legend(loc="upper left", fontsize=4.2, handlelength=1.0, borderpad=0.12, labelspacing=0.10)
    ax_bin.set_facecolor("white")
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, alpha=0.28, lw=0.35)

    # =========================================================================
    # Panel (c): Herglotz Causal Low-Pass Cure of Sorkin Everpresent-Lambda
    # =========================================================================
    st40 = d40["stochastic_lambda_damping"]
    alpha_S = st40["alpha_S"]
    Om0_c = bg_lcdm["Om0"]
    Or0_c = bg_lcdm["Or0"]
    Ol0_c = bg_lcdm["Ol0"]
    z_star = bg_lcdm["z_star"]

    # Exact Hubble-sphere 4-volume V_4(N) integrated from 1 + z = 10^10 to 1 + z = 1
    N_st = np.linspace(-math.log(1.0e10), 0.0, 4000)
    a_st = np.exp(N_st)
    opz_st = 1.0 / a_st
    E_st = np.sqrt(Or0_c * (opz_st ** 4) + Om0_c * (opz_st ** 3) + Ol0_c)
    dN_st = float(N_st[1] - N_st[0])

    V4_st = np.zeros_like(N_st)
    V4_st[0] = (math.pi / 6.0) / (E_st[0] ** 4)
    integ_V4 = (4.0 * math.pi / 3.0) / (E_st ** 4)
    V4_st[1:] = V4_st[0] + np.cumsum(0.5 * (integ_V4[:-1] + integ_V4[1:]) * dN_st)

    raw_frac = alpha_S / (3.0 * (E_st ** 2) * np.sqrt(V4_st))

    # Epoch shading & guides
    ax_c.axvline(1.0 + z_star, color=PALETTE["slate"], ls=":", lw=0.90, alpha=0.80, zorder=1)
    ax_c.axvline(1.0e9, color=PALETTE["slate"], ls=":", lw=0.90, alpha=0.80, zorder=1)
    ax_c.text((1.0 + z_star) * 1.8, 1.0e-18, f"CMB\n$z_*={z_star:.0f}$",
              fontsize=5.0, color=PALETTE["slate"], fontweight="semibold", ha="left", va="center")
    ax_c.text(1.0e9 * 0.72, 1.5e-12, "BBN\n$z=10^9$",
              fontsize=5.0, color=PALETTE["slate"], fontweight="semibold", ha="right", va="bottom")

    # Planck l_A tolerance marker at CMB
    planck_tol = 2.0 * st40["planck_lA_rel_precision"]  # delta rho / rho_tot ~ 6e-4
    ax_c.hlines(planck_tol, (1.0 + z_star) * 0.22, (1.0 + z_star) * 4.5,
                colors=PALETTE["sage"], lw=1.4, zorder=4)
    ax_c.text((1.0 + z_star) * 5.2, planck_tol, r"Planck $l_A$ limit",
              fontsize=4.85, color=PALETTE["sage"], fontweight="semibold", ha="left", va="center")

    # Raw Sorkin curve
    ax_c.loglog(
        opz_st, raw_frac, color=PALETTE["crimson"], lw=1.85, zorder=5,
        label=r"Raw Sorkin Everpresent-$\Lambda$ ($\mathcal{O}(0.6)$)",
    )

    # Herglotz causal-memory low-pass filtered curves
    h_specs = [
        (2.0, PALETTE["amber"], "--", r"Herglotz $H_{\mathrm{IR}} = 2.0\,H_0$"),
        (1.5, PALETTE["navy"],  "-",  r"Herglotz $H_{\mathrm{IR}} = 1.5\,H_0$"),
        (1.0, PALETTE["teal"],  "-.", r"Herglotz $H_{\mathrm{IR}} = 1.0\,H_0$"),
    ]
    for x_ir, col, ls, lbl in h_specs:
        F_H = 1.0 / (1.0 + (E_st / x_ir) ** 2)
        ax_c.loglog(opz_st, F_H * raw_frac, color=col, ls=ls, lw=1.65, zorder=6, label=lbl)

    # Exact JSON highlights at CMB and BBN
    raw_cmb = st40["raw_sorkin"]["frac_cmb_analytic"]
    herg15_cmb = st40["herglotz_filtered"]["H_IR=1.5H0"]["herg_frac_cmb_analytic"]
    sig_viol = st40["raw_sorkin"]["planck_lA_sigma_violation"]
    supp_15 = st40["herglotz_filtered"]["H_IR=1.5H0"]["suppression_factor_cmb"]

    ax_c.scatter([1.0 + z_star], [raw_cmb], color=PALETTE["crimson"], ec="white", s=26, zorder=8, lw=0.5)
    ax_c.scatter([1.0 + z_star], [herg15_cmb], color=PALETTE["navy"], ec="white", s=26, zorder=8, lw=0.5)

    ax_c.annotate(
        rf"${sig_viol:.0f}\sigma$ CMB exclusion",
        xy=(1.0 + z_star, raw_cmb), xytext=(4.5e4, 2.5e1),
        fontsize=5.2, color=PALETTE["crimson"], fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=7,
    )
    ax_c.annotate(
        rf"${supp_15/1e8:.1f}\times 10^8\times$ damped" + "\n" + r"($1.1$–$4.6\times 10^{-9}$)",
        xy=(1.0 + z_star, herg15_cmb), xytext=(4.5e4, 1.5e-11),
        fontsize=5.1, color=PALETTE["navy"], fontweight="semibold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=7,
    )
    ax_c.annotate(
        r"Late-time $\mathcal{O}(H_0^2)$" + "\nfloor preserved",
        xy=(1.3, 0.25), xytext=(2.8, 1.2e-11),
        fontsize=4.9, color=PALETTE["teal"], fontweight="semibold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.84),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.70, shrinkA=2, shrinkB=3),
        zorder=7,
    )

    clean_tag(ax_c, 0.03, 0.04, r"Thm. 5(ii) · Lean #92",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=5.35, bold=True, bg=True)

    ax_c.set_xlim(1.0, 1.2e10)
    ax_c.set_ylim(1.0e-35, 3.0e2)
    ax_c.xaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_c.yaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax_c.xaxis.set_minor_formatter(NullFormatter())
    ax_c.yaxis.set_minor_formatter(NullFormatter())
    ax_c.set_xlabel(r"Expansion factor $1 + z$")
    ax_c.set_ylabel(r"Stochastic $\delta\rho_\Lambda / \rho_{\mathrm{tot}}(z)$")
    ax_c.legend(loc="lower left", bbox_to_anchor=(0.01, 0.13), fontsize=4.75,
                handlelength=1.35, borderpad=0.18, labelspacing=0.14)
    style_axes(ax_c)
    panel_label(ax_c, "c", r"Herglotz Low-Pass Cure of Everpresent-$\Lambda$", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (d): Self-Consistent Unimodular (Lambda, V_4) O(1) Fixed Point
    # =========================================================================
    om_grid = np.linspace(0.05, 0.98, 95)
    v4_ph = np.zeros_like(om_grid)
    v4_plc = np.zeros_like(om_grid)
    v4_cdah = np.zeros_like(om_grid)

    for i, om_v in enumerate(om_grid):
        res_v = t41.compute_v4_all(float(om_v), t41.OMEGA_R, n_gl=48)
        v4_ph[i] = res_v["PH"]
        v4_plc[i] = res_v["PLC"]
        v4_cdah[i] = res_v["CD_AH"]

    phi_ph_ht = t41.C_HT_FULL / np.sqrt(v4_ph)
    phi_plc_red = t41.C_HT_RED / np.sqrt(v4_plc)
    phi_cdah_red = t41.C_HT_RED / np.sqrt(v4_cdah)
    phi_plc_sorkin = t41.C_SORKIN / np.sqrt(v4_plc)

    om_obs = d41["inputs"]["Omega_Lambda_obs"]
    om_err = d41["inputs"]["Omega_Lambda_err"]

    # Observed Planck+DESI band (both vertical and horizontal)
    ax_d.axvspan(om_obs - 2.0 * om_err, om_obs + 2.0 * om_err, color=PALETTE["mint"], alpha=0.65, zorder=0)
    ax_d.axhspan(om_obs - 2.0 * om_err, om_obs + 2.0 * om_err, color=PALETTE["mint"], alpha=0.45, zorder=0)
    ax_d.axvline(om_obs, color=PALETTE["sage"], ls=":", lw=0.85, zorder=1)
    ax_d.axhline(om_obs, color=PALETTE["sage"], ls=":", lw=0.85, zorder=1)

    # Diagonal y = Omega_Lambda
    ax_d.plot([0.05, 0.98], [0.05, 0.98], color=PALETTE["slate"], ls="--", lw=1.15, zorder=2,
              label=r"Fixed-point line $y = \Omega_\Lambda$")

    # Shaded Banach contraction corridor between reduced-Planck PLC and CD_AH
    ax_d.fill_between(om_grid, phi_plc_red, phi_cdah_red, color=PALETTE["teal"], alpha=0.14, zorder=2)

    ax_d.plot(
        om_grid, phi_ph_ht, color=PALETTE["navy"], lw=1.90, zorder=5,
        label=r"$\Phi_{\mathrm{HT}}^{\mathrm{PH}}$ ($4\pi/3$, $\Omega_\Lambda^* = 0.723$)",
    )
    ax_d.plot(
        om_grid, phi_plc_sorkin, color=PALETTE["amber"], lw=1.60, ls="--", zorder=5,
        label=r"$\Phi_{\mathrm{Sorkin}}^{\mathrm{PLC}}$ ($1/3$, $\Omega_\Lambda^* = 0.787$)",
    )
    ax_d.plot(
        om_grid, phi_cdah_red, color=PALETTE["teal"], lw=1.65, ls="-.", zorder=5,
        label=r"$\Phi_{\mathrm{red}}^{\mathrm{CD}}$ (Banach, $0.606$)",
    )
    ax_d.plot(
        om_grid, phi_plc_red, color=PALETTE["sky"], lw=1.60, ls="-", zorder=5,
        label=r"$\Phi_{\mathrm{red}}^{\mathrm{PLC}}$ (Banach, $0.563$)",
    )

    # Subtle cobweb staircase on Banach contraction Phi_red^PLC starting from x0 = 0.15
    x_cb = 0.15
    cb_x = [x_cb]
    cb_y = [0.15]
    for _ in range(5):
        y_cb = float(np.interp(x_cb, om_grid, phi_plc_red))
        cb_x.extend([x_cb, y_cb])
        cb_y.extend([y_cb, y_cb])
        x_cb = y_cb
    ax_d.plot(cb_x, cb_y, color=PALETTE["sky"], lw=0.75, alpha=0.65, zorder=4)

    # Fixed-point markers from exact track41_results.json
    fp_ph = d41["covariant_4volumes"]["PH"]["fixed_point_HT_full_4pi_over_3"]["Omega_Lambda_star"]
    fp_sork = d41["covariant_4volumes"]["PLC"]["fixed_point_Sorkin_1_over_3"]["Omega_Lambda_star"]
    fp_cd = d41["covariant_4volumes"]["CD_AH"]["fixed_point_HT_reduced_1_over_6"]["Omega_Lambda_star"]
    fp_plc = d41["covariant_4volumes"]["PLC"]["fixed_point_HT_reduced_1_over_6"]["Omega_Lambda_star"]

    ax_d.scatter([om_obs], [om_obs], color=PALETTE["sage"], ec=PALETTE["ink"], s=64, marker="*", zorder=9, lw=0.5)
    ax_d.scatter([fp_ph], [fp_ph], color=PALETTE["navy"], ec="white", s=30, zorder=8, lw=0.55)
    ax_d.scatter([fp_sork], [fp_sork], color=PALETTE["amber"], ec="white", s=28, zorder=8, lw=0.55)
    ax_d.scatter([fp_cd], [fp_cd], color=PALETTE["teal"], ec="white", s=26, zorder=8, lw=0.55)
    ax_d.scatter([fp_plc], [fp_plc], color=PALETTE["sky"], ec="white", s=26, zorder=8, lw=0.55)

    # Crisp non-overlapping callouts
    ax_d.annotate(
        r"Obs. $0.685 \pm 0.007$",
        xy=(om_obs, om_obs), xytext=(0.43, 0.20),
        fontsize=5.1, color=PALETTE["sage"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84),
        arrowprops=dict(arrowstyle="->", color=PALETTE["sage"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax_d.annotate(
        r"$0.723$ ($+5.5\%$)",
        xy=(fp_ph, fp_ph), xytext=(0.78, 0.34),
        fontsize=5.05, color=PALETTE["navy"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.84),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax_d.text(
        0.13, 0.44, "Banach\ncobweb\n" + r"$|\Phi'|<1$",
        fontsize=4.85, color=PALETTE["sky"], fontweight="semibold", ha="left", va="center",
    )

    clean_tag(ax_d, 0.03, 0.04, r"$\mathcal{O}(1)$ bracket $[0.56, 0.79]$ · Thm. 5(ii) · Lean #93",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=5.0, bold=True, bg=True)

    ax_d.set_xlim(0.05, 0.98)
    ax_d.set_ylim(0.0, 1.48)
    ax_d.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax_d.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2])
    ax_d.set_xlabel(r"Trial dark-energy fraction $\Omega_\Lambda$")
    ax_d.set_ylabel(r"Self-consistent map $\Phi(\Omega_\Lambda) = C / \sqrt{v_4(\Omega_\Lambda)}$")
    ax_d.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=4.65,
                handlelength=1.35, borderpad=0.18, labelspacing=0.14)
    style_axes(ax_d, minor_x=True, minor_y=True)
    panel_label(ax_d, "d", r"Unimodular $(\Lambda, V_4)$ $\mathcal{O}(1)$ Fixed Point", x=-0.18, y=1.06)

    save_master_fig(fig, "fig17_de_microscopic_perturbations_omega")


if __name__ == "__main__":
    main()
