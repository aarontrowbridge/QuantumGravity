#!/usr/bin/env python3
"""Master Figure 20: Forthcoming Experimental Confrontation Roadmap (2026-2040):
Gate 1 (Osmium 5-sigma CQ Falsification) & Gate 4 (BREAD 3.44 meV Haloscope),
Gate 2 (SO / LiteBIRD / CMB-S4 Inflation & JUNO+DESI+Euclid Neutrinos),
Gate 3 (DESI DR3 & Euclid/Roman Dynamical DE + S_8/ISW Coupling Split), and
Gate 5 (Strong-Field GW Ringdown/SGWB & Early-FTQC Physical-Qubit Roadmap)
(Track 50).

Exact numerical data loaded from track50_results.json (pure numpy + matplotlib; NO scipy).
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
from matplotlib.patches import Ellipse, FancyBboxPatch
from matplotlib.ticker import LogLocator, NullFormatter

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NUMERICS_DIR = REPO_ROOT / "numerics"
TRACKS_DIR = NUMERICS_DIR / "tracks"
SCRIPT_DIR = str(TRACKS_DIR)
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
import track50_forthcoming_experiments_forecasts as t50


def add_fisher_ellipse(
    ax,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    color: str,
    label: str | None = None,
    alpha_fill: float = 0.22,
    lw_1: float = 1.25,
    lw_2: float = 0.85,
    zorder: int = 4,
) -> None:
    """Draw exact 2-dof 1-sigma (Delta chi2 = 2.30) and 2-sigma (6.17) Fisher ellipses."""
    for dchi2, ls, lw, af, lbl in [
        (6.17, "--", lw_2, alpha_fill * 0.45, None),
        (2.30, "-", lw_1, alpha_fill, label),
    ]:
        scale = math.sqrt(dchi2)
        e_fill = Ellipse(
            (cx, cy), width=2.0 * sx * scale, height=2.0 * sy * scale,
            facecolor=color, edgecolor="none", alpha=af, zorder=zorder,
        )
        e_edge = Ellipse(
            (cx, cy), width=2.0 * sx * scale, height=2.0 * sy * scale,
            facecolor="none", edgecolor=color, lw=lw, ls=ls, zorder=zorder + 1,
            label=lbl,
        )
        ax.add_patch(e_fill)
        ax.add_patch(e_edge)


def compute_osmium_tobs_hr(R_um: np.ndarray, P_Pa: float, T_K: float = 0.01,
                           t_s: float = 10.0, zeta: float = 0.10, f_NM: float = 0.5) -> np.ndarray:
    """Exact non-Markovian 5-sigma CQ falsification observation time [hr] (Track 50 Gate 1)."""
    rho_os = 22590.0
    m_he = 4.0026 * t50.AMU_KG
    epstein_pref = (16.0 * math.pi / 3.0) * (1.0 + math.pi / 8.0) * math.sqrt(8.0 / math.pi)
    R = R_um * 1.0e-6
    m = (4.0 * math.pi / 3.0) * rho_os * (R ** 3)
    g_surf = (4.0 * math.pi / 3.0) * t50.G_N * rho_os * R
    sa_cq = (2.0 / (3.0 * (math.pi ** 4))) * t_s * (g_surf ** 2)
    sa_sql = zeta * t50.HBAR / (m * (t_s ** 2))
    sa_gas = epstein_pref * (R ** 2) * P_Pa * math.sqrt(m_he * t50.K_B * T_K) / (m ** 2)
    sa_bb = (16.0 * (math.pi ** 3) / 45.0) * (R ** 2) * ((t50.K_B * T_K) ** 5) / (
        (m ** 2) * (t50.HBAR ** 3) * (t50.C_LIGHT ** 4)
    )
    sa_tot = sa_sql + sa_gas + sa_bb
    t_obs_s = 2.0 * t_s * ((5.0 * sa_tot) / (f_NM * sa_cq)) ** 2
    return t_obs_s / 3600.0


def main() -> None:
    apply_pub_style()

    with open(os.path.join(SCRIPT_DIR, "track50_results.json")) as f:
        d50 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.85))
    fig.subplots_adjust(left=0.100, right=0.978, bottom=0.085, top=0.922, wspace=0.33, hspace=0.44)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): Gate 1 (Osmium 5-sigma CQ) & Gate 4 (BREAD 3.44 meV Haloscope)
    # =========================================================================
    g1 = d50["gate1_tabletop_cq"]
    g4 = d50["gate4_dark_u1d"]
    R_star = g1["benchmark_Rstar_t10s_10dB"]["R_star_um"]  # 0.8360 um
    hl14 = g1["headline_scenarios"]["Rstar_0p836um_P1e-14Pa_T10mK_NonMarkov"]
    hl16 = g1["headline_scenarios"]["Rstar_0p836um_P1e-16Pa_T10mK_NonMarkov"]

    R_grid = np.linspace(0.40, 2.50, 300)
    pressures = [
        (1.0e-14, PALETTE["crimson"], "-", r"$P = 10^{-14}\,$Pa (He, $10\,$mK)"),
        (1.0e-15, PALETTE["amber"], "--", r"$P = 10^{-15}\,$Pa"),
        (1.0e-16, PALETTE["teal"], "-", r"$P = 10^{-16}\,$Pa (SQL-dom.)"),
    ]

    ax_a.axhspan(1.0e-6, 24.0, color=PALETTE["mint"], alpha=0.30, zorder=0)
    ax_a.axhline(1.0, color=PALETTE["slate"], ls=":", lw=0.75, alpha=0.65, zorder=1)
    ax_a.axhline(24.0, color=PALETTE["slate"], ls="--", lw=0.80, alpha=0.75, zorder=1)
    ax_a.axvline(R_star, color=PALETTE["navy"], ls=":", lw=0.95, alpha=0.80, zorder=2)

    for P_val, col, ls, lbl in pressures:
        tobs_hr = compute_osmium_tobs_hr(R_grid, P_val)
        ax_a.semilogy(R_grid, tobs_hr, color=col, lw=1.80, ls=ls, zorder=5, label=lbl)

    # Mark exact crossover stars at R_* = 0.84 um
    ax_a.scatter([R_star], [hl14["T_obs_5sig_hr"]], color=PALETTE["amber"], ec=PALETTE["ink"],
                 s=76, marker="*", zorder=9, lw=0.55)
    ax_a.scatter([R_star], [hl16["T_obs_5sig_hr"]], color=PALETTE["teal"], ec="white",
                 s=30, marker="o", zorder=8, lw=0.55)

    ax_a.annotate(
        rf"$R_* = {R_star:.2f}\,\mu\mathrm{{m}}$:" + "\n"
        + rf"$3.1\,$hr ($10^{{-14}}\,$Pa)" + "\n" + rf"$0.57\,$hr ($10^{{-16}}\,$Pa)",
        xy=(R_star, hl14["T_obs_5sig_hr"]), xytext=(0.45, 0.015),
        fontsize=4.55, color=PALETTE["navy"], fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["navy"],
                  lw=0.45, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=8,
    )
    ax_a.text(1.22, 34.0, "1 day", fontsize=4.35, color=PALETTE["slate"], fontweight="semibold",
              ha="right", va="bottom")
    ax_a.text(2.46, 1.45, "1 hr", fontsize=4.35, color=PALETTE["slate"], fontweight="semibold",
              ha="right", va="bottom")

    clean_tag(ax_a, 0.025, 0.032, r"Gate 1 + Gate 4 · $t=10\,$s, $10\,$dB sq.",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=4.65, bold=True, bg=True)

    ax_a.set_xlim(0.38, 2.52)
    ax_a.set_ylim(2.0e-6, 2.5e6)
    ax_a.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax_a.yaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel(r"Osmium microsphere radius $R$ [$\mu\mathrm{m}$]")
    ax_a.set_ylabel(r"$5\sigma$ non-Markovian $T_{\mathrm{obs}}$ [hr]")
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.008, 0.105), fontsize=4.15,
                handlelength=1.18, borderpad=0.14, labelspacing=0.09)
    style_axes(ax_a, minor_x=True)
    panel_label(ax_a, "a", r"Gate 1 (Osmium $5\sigma$ CQ) & Gate 4 (BREAD)", x=-0.18, y=1.06)

    # Inset in open upper-right quadrant: BREAD 5-sigma eps_mix reach across [2.05, 6.89] meV
    bf = g4["bread_forecasts"]
    m_pts = np.array([
        bf["1sig_low_2p05meV"]["m_Aprime_meV"],
        bf["central_3p44meV"]["m_Aprime_meV"],
        bf["1sig_high_6p89meV"]["m_Aprime_meV"],
    ], dtype=float)
    eps_sp = np.array([
        bf["1sig_low_2p05meV"]["eps_mix_5sig_quantum_single_photon_dc1e-4Hz_eta0p5"],
        bf["central_3p44meV"]["eps_mix_5sig_quantum_single_photon_dc1e-4Hz_eta0p5"],
        bf["1sig_high_6p89meV"]["eps_mix_5sig_quantum_single_photon_dc1e-4Hz_eta0p5"],
    ], dtype=float)
    eps_20k = np.array([
        bf["1sig_low_2p05meV"]["eps_mix_5sig_Tsys20K_eta0p5"],
        bf["central_3p44meV"]["eps_mix_5sig_Tsys20K_eta0p5"],
        bf["1sig_high_6p89meV"]["eps_mix_5sig_Tsys20K_eta0p5"],
    ], dtype=float)
    eps_stel = bf["central_3p44meV"]["stellar_cooling_bound_eps_mix"]

    inset_bg_a = FancyBboxPatch(
        (0.415, 0.545), 0.568, 0.438,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_a.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_a.add_patch(inset_bg_a)

    ax_ain = ax_a.inset_axes([0.525, 0.635, 0.435, 0.278])
    ax_ain.set_zorder(9)
    ax_ain.axvspan(m_pts[0], m_pts[2], color=PALETTE["ice"], alpha=0.75, zorder=0)
    ax_ain.axhspan(eps_stel, 1.0e-11, color=PALETTE["rose"], alpha=0.78, zorder=1)
    ax_ain.axhline(eps_stel, color=PALETTE["crimson"], lw=0.90, ls="-", zorder=2)
    ax_ain.axvline(m_pts[1], color=PALETTE["navy"], lw=0.80, ls=":", zorder=2)

    ax_ain.semilogy(m_pts, eps_20k, "s--", color=PALETTE["amber"], lw=1.25, ms=2.6, zorder=5,
                    label=r"$20\,$K ($5.6\times 10^{-14}$)")
    ax_ain.semilogy(m_pts, eps_sp, "o-", color=PALETTE["teal"], lw=1.35, ms=2.8, zorder=6,
                    label=r"1-ph. ($2.6\times 10^{-16}$)")
    ax_ain.text(6.95, 1.6e-12, "Stellar excl.", fontsize=3.80, color=PALETTE["crimson"],
                fontweight="bold", ha="right", va="bottom")
    ax_ain.text(3.25, 2.8e-15, r"$3.44$" + "\n" + "meV", fontsize=3.75, color=PALETTE["navy"],
                fontweight="bold", ha="right", va="center", linespacing=1.05)

    ax_ain.set_xlim(1.75, 7.25)
    ax_ain.set_ylim(5.0e-17, 6.0e-12)
    ax_ain.set_xticks([2, 3.44, 5, 6.9])
    ax_ain.set_xticklabels(["2", "3.4", "5", "6.9"])
    ax_ain.set_yticks([1e-16, 1e-14, 1e-12])
    ax_ain.yaxis.set_minor_formatter(NullFormatter())
    ax_ain.tick_params(labelsize=4.10, length=1.4, pad=0.45)
    ax_ain.set_xlabel(r"$m_{A'}$ [meV] (ACT $1\sigma$ band)", fontsize=4.20, labelpad=0.3)
    ax_ain.set_ylabel(r"$5\sigma$ $\varepsilon_{\mathrm{mix}}$", fontsize=4.20, labelpad=0.25)
    ax_ain.set_title(r"BREAD $3.44\,$meV haloscope", fontsize=4.30, pad=1.4,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_ain.legend(loc="center right", bbox_to_anchor=(0.99, 0.41), fontsize=3.45, handlelength=0.90,
                  borderpad=0.06, labelspacing=0.04, frameon=True, framealpha=0.92)
    ax_ain.set_facecolor("white")
    ax_ain.spines["top"].set_visible(False)
    ax_ain.spines["right"].set_visible(False)
    ax_ain.grid(True, alpha=0.25, lw=0.35)

    # =========================================================================
    # Panel (b): Gate 2 (SO / LiteBIRD / CMB-S4 Inflation & Neutrino Dichotomy)
    # =========================================================================
    g2 = d50["gate2_primordial_neutrinos"]
    fid_uvas = g2["fiducial_models"]["UV_AS_Starobinsky_target"]
    fid_r2 = g2["fiducial_models"]["Pure_R2_Starobinsky_reheating"]
    exps = g2["cmb_experiments"]

    ns_u, r_u = fid_uvas["n_s"], fid_uvas["r"]
    ns_0, r_0 = fid_r2["n_s"], fid_r2["r"]

    # Connecting slow-roll trajectory from Pure R^2 to UV-AS
    eps_path = np.linspace(0.0, 0.022, 60)
    ns_path = [t50.exact_uvas_slow_roll(float(e), 53.9635)[0] for e in eps_path]
    r_path = [t50.exact_uvas_slow_roll(float(e), 53.9635)[1] for e in eps_path]
    ax_b.plot(ns_path, r_path, color=PALETTE["slate"], lw=1.05, ls=":", alpha=0.80, zorder=2)

    # Fisher 1-sigma & 2-sigma ellipses centered on UV-AS Starobinsky
    add_fisher_ellipse(
        ax_b, ns_u, r_u, exps["SO"]["sigma_ns"], exps["SO"]["sigma_r"],
        PALETTE["sky"], label=rf"SO ($6.0\sigma$ vs. $R^2$)", alpha_fill=0.16, lw_1=1.20, lw_2=0.75, zorder=3,
    )
    add_fisher_ellipse(
        ax_b, ns_u, r_u, exps["LiteBIRD"]["sigma_ns"], exps["LiteBIRD"]["sigma_r"],
        PALETTE["amber"], label=rf"LiteBIRD ($6.5\sigma$)", alpha_fill=0.20, lw_1=1.25, lw_2=0.80, zorder=4,
    )
    add_fisher_ellipse(
        ax_b, ns_u, r_u, exps["CMB_S4"]["sigma_ns"], exps["CMB_S4"]["sigma_r"],
        PALETTE["teal"], label=rf"CMB-S4 ($9.7\sigma$)", alpha_fill=0.28, lw_1=1.35, lw_2=0.85, zorder=5,
    )

    ax_b.scatter([ns_u], [r_u], color=PALETTE["amber"], ec=PALETTE["ink"],
                 s=84, marker="*", zorder=9, lw=0.55)
    ax_b.scatter([ns_0], [r_0], color=PALETTE["crimson"], ec="white",
                 s=42, marker="D", zorder=8, lw=0.60)

    ax_b.annotate(
        r"Pure $R^2$ ($\epsilon=0$)" + "\n" + r"$(0.9624,\ 0.0040)$",
        xy=(ns_0, r_0), xytext=(0.9585, 0.0012),
        fontsize=4.50, color=PALETTE["crimson"], fontweight="bold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax_b.annotate(
        r"UV-AS Starobinsky" + "\n" + r"$(0.9742,\ 0.0068)$",
        xy=(ns_u, r_u), xytext=(0.9802, 0.0013),
        fontsize=4.50, color=PALETTE["navy"], fontweight="bold", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=PALETTE["navy"],
                  lw=0.40, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=8,
    )

    clean_tag(ax_b, 0.985, 0.975, r"Gate 2 · $1\sigma, 2\sigma$ Fisher",
              color=PALETTE["navy"], ha="right", va="top", fontsize=4.85, bold=True, bg=True)

    ax_b.set_xlim(0.9575, 0.9815)
    ax_b.set_ylim(0.0, 0.0172)
    ax_b.set_xticks([0.960, 0.965, 0.970, 0.975, 0.980])
    ax_b.set_yticks([0.0, 0.004, 0.008, 0.012, 0.016])
    ax_b.set_xlabel(r"Scalar spectral index $n_s$")
    ax_b.set_ylabel(r"Tensor-to-scalar ratio $r$")
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.995, 0.900), fontsize=4.15,
                handlelength=1.18, borderpad=0.14, labelspacing=0.09)
    style_axes(ax_b, minor_x=True, minor_y=True)
    panel_label(ax_b, "b", r"Gate 2 (CMB Inflation & Seesaw Neutrinos)", x=-0.18, y=1.06)

    # Inset in open upper-left quadrant: JUNO + DESI DR3 + Euclid sum(m_nu) test
    nu = g2["neutrino_seesaw_dichotomy"]
    mnu_2nr = nu["Option_A_minimal_2NR_NO_min_meV"]          # 58.88 meV
    mnu_io = nu["Inverted_Ordering_min_meV"]                 # 99.49 meV
    mnu_3nr = nu["Option_B_3NR_BL_m1_30meV_meV"]             # 119.75 meV
    sig_s4 = nu["forecasts"]["DESI_DR3_Euclid_CMBS4_15meV"]["sigma_sum_mnu_meV"]  # 15 meV
    sep_juno = nu["forecasts"]["DESI_DR3_Euclid_CMBS4_15meV"]["separation_sigma_OptionA_vs_IO_plus_JUNO"]  # 4.42

    inset_bg_b = FancyBboxPatch(
        (0.014, 0.500), 0.545, 0.485,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_b.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_b.add_patch(inset_bg_b)

    ax_bin = ax_b.inset_axes([0.140, 0.600, 0.398, 0.305])
    ax_bin.set_zorder(9)
    ax_bin.axvspan(mnu_io, 155.0, color=PALETTE["rose"], alpha=0.60, zorder=0)
    ax_bin.axvline(mnu_io, color=PALETTE["crimson"], ls="--", lw=0.85, zorder=2)

    y_nu = np.array([2, 1, 0])
    v_nu = [mnu_2nr, mnu_io, mnu_3nr]
    c_nu = [PALETTE["teal"], PALETTE["crimson"], PALETTE["plum"]]
    lbl_nu = [r"$2N_R$ (NO)", r"IO min", r"$3N_R$+$B$-$L$"]

    ax_bin.barh(y_nu, v_nu, left=0.0, height=0.50, color=c_nu, alpha=0.80,
                edgecolor="white", lw=0.4, zorder=4)
    ax_bin.errorbar([mnu_2nr], [2], xerr=[sig_s4], fmt="o", color=PALETTE["ink"],
                    ms=2.8, lw=0.95, capsize=2.0, zorder=7)
    ax_bin.text(mnu_2nr + sig_s4 + 2.5, 2.0, r"$58.9\pm 15$", fontsize=3.80, color=PALETTE["teal"],
                fontweight="bold", ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=8)
    ax_bin.text(mnu_io + 3.0, 1.0, rf"$\geq 99.5$ ({sep_juno:.1f}$\sigma$)", fontsize=3.85,
                color=PALETTE["crimson"], fontweight="bold", ha="left", va="center")
    ax_bin.text(mnu_3nr + 3.0, 0.0, r"$119.8$", fontsize=3.85, color=PALETTE["plum"],
                fontweight="semibold", ha="left", va="center")

    ax_bin.set_xlim(0.0, 168.0)
    ax_bin.set_ylim(-0.6, 2.6)
    ax_bin.set_yticks(y_nu)
    ax_bin.set_yticklabels(lbl_nu, fontsize=4.05)
    ax_bin.set_xticks([0, 50, 100, 150])
    ax_bin.tick_params(labelsize=4.10, length=1.4, pad=0.45)
    ax_bin.set_xlabel(r"$\sum m_\nu$ [meV] (JUNO+DESI+Euclid)", fontsize=4.15, labelpad=0.3)
    ax_bin.set_title(r"Seesaw dichotomy ($4.4\sigma$ vs. IO)", fontsize=4.30, pad=1.5,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_bin.set_facecolor("white")
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, axis="x", alpha=0.25, lw=0.35)

    # =========================================================================
    # Panel (c): Gate 3 (DESI DR3 & Euclid/Roman Dynamical DE + S_8/ISW Split)
    # =========================================================================
    g3 = d50["gate3_dynamical_de_growth"]
    uv_g3 = g3["uv_regulated_1pseudomode_z1000"]

    epochs_c = ["DESI DR2", "DESI DR3", "Euclid + Roman"]
    x_pos = np.arange(len(epochs_c))
    width = 0.24

    ds_specs = [
        ("Pantheon+", PALETTE["sky"], -width),
        ("DESY5", PALETTE["teal"], 0.0),
        ("Union3", PALETTE["amber"], +width),
    ]

    ax_c.axhline(5.0, color=PALETTE["crimson"], ls="--", lw=0.95, zorder=2)
    ax_c.axhspan(5.0, 12.6, color=PALETTE["mint"], alpha=0.24, zorder=0)

    for ds_name, col, dx in ds_specs:
        d_s = uv_g3[ds_name]
        vals = [
            d_s["DESI_DR2_baseline"]["sigma_2dof"],
            d_s["DESI_DR3_1p6x"]["sigma_2dof"],
            d_s["Euclid_Roman_LSST_rho_m0p85"]["sigma_2dof"],
        ]
        ax_c.bar(x_pos + dx, vals, width=width * 0.90, bottom=0.0, color=col,
                 edgecolor="white", lw=0.55, zorder=5, label=ds_name)
        for bx, bv in zip(x_pos + dx, vals):
            kw_t = dict(fontsize=4.35, color=PALETTE["ink"], fontweight="semibold",
                        ha="center", va="bottom", zorder=7)
            if 4.4 <= bv <= 5.2:
                kw_t["bbox"] = dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92)
                kw_t["zorder"] = 9
            ax_c.text(bx, bv + 0.14, f"{bv:.1f}", **kw_t)

    ax_c.text(-0.46, 5.20, r"$5\sigma$ discovery", fontsize=4.55, color=PALETTE["crimson"],
              fontweight="bold", ha="left", va="bottom")

    clean_tag(ax_c, 0.985, 0.980, r"Gate 3 · $2$-dof vs. $\Lambda$CDM",
              color=PALETTE["navy"], ha="right", va="top", fontsize=4.70, bold=True, bg=True)

    ax_c.set_xlim(-0.52, 2.50)
    ax_c.set_ylim(0.0, 12.2)
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(epochs_c, fontsize=7.6)
    ax_c.set_yticks([0, 2, 4, 6, 8, 10])
    ax_c.set_ylabel(r"$\Lambda$CDM rejection significance [$\sigma$]")
    ax_c.legend(loc="upper right", bbox_to_anchor=(0.995, 0.908), fontsize=4.15,
                handlelength=1.10, borderpad=0.14, labelspacing=0.08)
    style_axes(ax_c, minor_y=True)
    panel_label(ax_c, "c", r"Gate 3 (Dynamical DE Forecast & $S_8$/ISW Split)", x=-0.18, y=1.06)

    # Inset in open upper-left region: Joint S_8 vs Delta C_ell^ISW 1-sigma/2-sigma Fisher ellipses
    sep = g3["conserved_vs_hybrid_coupling_separation"]
    s8_c, isw_c = sep["DESY5_cons_S8"], sep["DESY5_cons_ISW_pct"]
    s8_h, isw_h = sep["DESY5_hyb0p30_S8"], sep["DESY5_hyb0p30_ISW_pct"]
    sig_s8 = sep["sigma_S8_Euclid_LSST"]
    sig_isw = sep["sigma_ISW_CMBS4_SO_x_Euclid"] * 100.0  # 5.0%
    sep_sig = sep["DESY5_joint_S8_ISW_sigma"]             # 8.93 sigma

    inset_bg_c = FancyBboxPatch(
        (0.015, 0.545), 0.560, 0.440,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_c.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_c.add_patch(inset_bg_c)

    ax_cin = ax_c.inset_axes([0.125, 0.635, 0.430, 0.278])
    ax_cin.set_zorder(9)
    add_fisher_ellipse(ax_cin, s8_c, isw_c, sig_s8, sig_isw, PALETTE["navy"],
                       alpha_fill=0.26, lw_1=1.15, lw_2=0.70, zorder=4)
    add_fisher_ellipse(ax_cin, s8_h, isw_h, sig_s8, sig_isw, PALETTE["teal"],
                       alpha_fill=0.26, lw_1=1.15, lw_2=0.70, zorder=4)
    ax_cin.scatter([s8_c], [isw_c], color=PALETTE["navy"], ec="white", s=22, zorder=7, lw=0.45)
    ax_cin.scatter([s8_h], [isw_h], color=PALETTE["teal"], ec="white", s=22, zorder=7, lw=0.45)
    ax_cin.annotate(
        "", xy=(s8_h, isw_h), xytext=(s8_c, isw_c),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["crimson"], lw=0.95, shrinkA=3, shrinkB=3),
        zorder=8,
    )
    ax_cin.text(0.5 * (s8_c + s8_h) + 0.002, 0.5 * (isw_c + isw_h) + 4.5,
                rf"$\mathbf{{{sep_sig:.1f}\sigma}}$", fontsize=4.60, color=PALETTE["crimson"],
                fontweight="bold", ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=9)
    ax_cin.text(s8_c - 0.004, isw_c - 14.0, r"$\epsilon_Q=0$", fontsize=3.90, color=PALETTE["navy"],
                fontweight="bold", ha="center", va="top")
    ax_cin.text(s8_h + 0.004, isw_h + 13.8, r"$\epsilon_Q=0.30$", fontsize=3.90, color=PALETTE["teal"],
                fontweight="bold", ha="center", va="bottom")

    ax_cin.set_xlim(0.792, 0.861)
    ax_cin.set_ylim(-29.0, 32.0)
    ax_cin.set_xticks([0.80, 0.82, 0.84, 0.86])
    ax_cin.set_yticks([-20, 0, 20])
    ax_cin.tick_params(labelsize=4.05, length=1.4, pad=0.45)
    ax_cin.set_xlabel(r"$S_8$ (Euclid + LSST)", fontsize=4.20, labelpad=0.3)
    ax_cin.set_ylabel(r"$\Delta C_\ell^{\mathrm{ISW}}$ [%]", fontsize=4.20, labelpad=0.25)
    ax_cin.set_title(r"Coupling split (Euclid+SO: $8.9\sigma$)", fontsize=4.30, pad=1.5,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_cin.set_facecolor("white")
    ax_cin.spines["top"].set_visible(False)
    ax_cin.spines["right"].set_visible(False)
    ax_cin.grid(True, alpha=0.25, lw=0.35)

    # =========================================================================
    # Panel (d): Gate 5 (GW Ringdown/SGWB & Early-FTQC Physical-Qubit Roadmap)
    # =========================================================================
    g5 = d50["gate5_gw_and_ftqc"]
    rd = g5["ringdown_spectroscopy"]["detectors"]
    bbo = g5["sgwb_3yr_forecasts"]["BBO_DECIGO_inflationary_tensor_SGWB"]
    ftqc = g5["early_ftqc_roadmap"]

    det_keys = ["LVK_O5", "ET", "CE", "LISA"]
    det_lbls = ["LVK O5", "ET", "CE", "LISA"]
    xd = np.arange(len(det_keys))
    wd = 0.34
    bottom_log = 5.0e-4

    val_a07 = [rd[k]["by_spin"]["a_0p7"]["ell_eff_over_M_90CL"] for k in det_keys]
    val_a998 = [rd[k]["by_spin"]["a_0p998"]["ell_eff_over_M_90CL"] for k in det_keys]

    ax_d.bar(xd - 0.5 * wd, np.array(val_a07) - bottom_log, width=wd * 0.90, bottom=bottom_log,
             color=PALETTE["navy"], edgecolor="white", lw=0.55, zorder=5,
             label=r"Moderate spin $a/M = 0.7$")
    ax_d.bar(xd + 0.5 * wd, np.array(val_a998) - bottom_log, width=wd * 0.90, bottom=bottom_log,
             color=PALETTE["teal"], edgecolor="white", lw=0.55, zorder=5,
             label=r"Near-extremal $a/M = 0.998$ ($23\times$ gain!)")

    for xi, v07, v99 in zip(xd, val_a07, val_a998):
        ax_d.text(xi - 0.5 * wd, v07 * 1.15, f"{v07:.3f}" if v07 < 0.1 else f"{v07:.2f}",
                  fontsize=4.20, color=PALETTE["navy"], fontweight="semibold", ha="center", va="bottom")
        ax_d.text(xi + 0.5 * wd, v99 * 1.18, f"{v99:.4f}" if v99 < 0.005 else f"{v99:.3f}",
                  fontsize=4.15, color=PALETTE["teal"], fontweight="bold", ha="center", va="bottom")

    # Spin gain arrow on LVK O5
    ax_d.annotate(
        r"$23\times$", xy=(0 + 0.5 * wd, val_a998[0] * 1.65), xytext=(0 + 0.5 * wd, val_a07[0] * 0.95),
        fontsize=4.65, color=PALETTE["amber"], fontweight="bold", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.85),
        zorder=8,
    )

    # BBO 26.6 sigma UV-AS inflationary SGWB callout pill in open lower-left/middle-left area
    bbo_snr = bbo["SNR_BBO_3yr_UVAS"]
    bbo_sep = bbo["SNR_BBO_3yr_UVAS_vs_PureR2_separation"]
    ax_d.text(
        0.022, 0.968,
        rf"BBO SGWB: $\mathbf{{{bbo_snr:.1f}\sigma}}$ UV-AS" + "\n"
        + rf"(${bbo_sep:.1f}\sigma$ vs. Pure $R^2$)",
        transform=ax_d.transAxes, fontsize=4.35, color=PALETTE["navy"], fontweight="semibold",
        ha="left", va="top", linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PALETTE["ice"], edgecolor=PALETTE["sky"],
                  lw=0.50, alpha=0.94),
        zorder=8,
    )

    ax_d.set_yscale("log")
    ax_d.set_xlim(-0.55, 3.55)
    ax_d.set_ylim(bottom_log, 22.0)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(det_lbls, fontsize=7.6)
    ax_d.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_d.yaxis.set_minor_formatter(NullFormatter())
    ax_d.set_ylabel(r"90% CL core bound $\ell_{\mathrm{eff}} / M$")
    ax_d.legend(loc="lower left", bbox_to_anchor=(0.008, 0.010), fontsize=4.10,
                handlelength=1.15, borderpad=0.14, labelspacing=0.09)
    style_axes(ax_d)
    panel_label(ax_d, "d", r"Gate 5 (GW Ringdown/SGWB & Early-FTQC)", x=-0.18, y=1.06)

    # Inset in open upper-right region: Early-FTQC physical-qubit budget at p = 10^-4
    ftqc_by_tag = {row["tag"]: row for row in ftqc}
    ftqc_order = [
        ("sen_rem", "Sen 6q"),
        ("pure_gr_m8", "GR M=8"),
        ("as_rem", "AS 22q"),
        ("smu1_m18", "SM M=18"),
        ("smu1_exact", "SM M=33"),
    ]
    ftqc_5 = [ftqc_by_tag[tag] for tag, _ in ftqc_order]
    ftqc_labels = [lbl for _, lbl in ftqc_order]
    ftqc_q = np.array([row["p_1e-4"]["N_phys_total"] for row in ftqc_5], dtype=float)
    ftqc_t_str = [
        f"{row['p_1e-4']['runtime_superconducting_s']:.1f} s"
        if row["p_1e-4"]["runtime_superconducting_s"] < 60.0
        else f"{row['p_1e-4']['runtime_superconducting_min']:.1f} m"
        for row in ftqc_5
    ]
    ftqc_cols = [PALETTE["teal"], PALETTE["sky"], PALETTE["navy"], PALETTE["amber"], PALETTE["plum"]]

    inset_bg_d = FancyBboxPatch(
        (0.355, 0.555), 0.628, 0.432,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_d.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_d.add_patch(inset_bg_d)

    ax_din = ax_d.inset_axes([0.500, 0.640, 0.460, 0.275])
    ax_din.set_zorder(9)
    y_q = np.arange(len(ftqc_5))
    left_log = 2.0e3
    ax_din.barh(y_q, ftqc_q - left_log, left=left_log, height=0.62, color=ftqc_cols,
                edgecolor="white", lw=0.40, zorder=4)
    for yp, qq, ts in zip(y_q, ftqc_q, ftqc_t_str):
        ax_din.text(qq * 1.15, yp, f"{qq/1e3:.1f}k ({ts})", fontsize=3.75, color=PALETTE["ink"],
                    fontweight="semibold", ha="left", va="center")

    ax_din.set_xscale("log")
    ax_din.set_xlim(left_log, 1.3e6)
    ax_din.set_yticks(y_q)
    ax_din.set_yticklabels(ftqc_labels, fontsize=3.95)
    ax_din.set_xticks([1e4, 1e5])
    ax_din.xaxis.set_minor_formatter(NullFormatter())
    ax_din.tick_params(labelsize=4.05, length=1.4, pad=0.45)
    ax_din.set_xlabel(r"Physical qubits ($p=10^{-4}$)", fontsize=4.20, labelpad=0.3)
    ax_din.set_title(r"Early-FTQC ($9.5\mathrm{k}$–$83\mathrm{k}$ vs. $10^{12}$ lat.)",
                     fontsize=4.20, pad=1.5, fontweight="semibold", color=PALETTE["navy"])
    ax_din.set_facecolor("white")
    ax_din.spines["top"].set_visible(False)
    ax_din.spines["right"].set_visible(False)
    ax_din.grid(True, axis="x", alpha=0.25, lw=0.35)

    save_master_fig(fig, "fig20_forthcoming_experiments_2026_2040")


if __name__ == "__main__":
    main()
