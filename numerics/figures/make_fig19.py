#!/usr/bin/env python3
"""Master Figure 19: Dark U(1)_D Kinetic-Mixing Fixed Point & Cosmic meV Triangle,
Covariant Spin-0 Bounce Stabilization & Non-Spherical ell=2,3,4 BH Decay,
Zero-Extra-Scale Covariant R_K Dark Energy Cure, and Unified 4D Lattice QG
(CDT vs. Laiho 4D EDT & Discrete Microstates) (Tracks 47, 48, 49, 51; Lean #99-#102).

Exact numerical data loaded from track47_results.json, track48_results.json,
track49_results.json, and track51_results.json (pure numpy + matplotlib; NO scipy).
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
from matplotlib.patches import FancyBboxPatch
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
import track47_dark_u1d_kinetic_mixing_mev_triangle as t47
import track48_spin0_bounce_and_nonspherical_bh as t48
import track51_noncircular_rlambda_desi_cmb as t51


def main() -> None:
    apply_pub_style()

    with open(os.path.join(SCRIPT_DIR, "track47_results.json")) as f:
        d47 = json.load(f)
    with open(os.path.join(SCRIPT_DIR, "track48_results.json")) as f:
        d48 = json.load(f)
    with open(os.path.join(SCRIPT_DIR, "track49_results.json")) as f:
        d49 = json.load(f)
    with open(os.path.join(SCRIPT_DIR, "track51_results.json")) as f:
        d51 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.85))
    fig.subplots_adjust(left=0.100, right=0.978, bottom=0.085, top=0.922, wspace=0.33, hspace=0.44)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): Dark U(1)_D Kinetic-Mixing Fixed Point & Cosmic meV Triangle
    #            (Track 47, Lean #99)
    # =========================================================================
    p1_47 = d47["part1_kinetic_mixing_rg"]
    p2_47 = d47["part2_cosmic_mev_triangle"]
    sectors_47 = p1_47["dark_matter_sector_rg"]

    sector_specs = [
        ("Pure_Stueckelberg", 0.0, 0.0, 0.0, PALETTE["navy"], "-",
         r"Stueckelberg ($\theta_\varepsilon = -f_g$, $0.749$)"),
        ("Dark_Higgs_PhiD", 1.0 / 3.0, 4.0, sectors_47["Dark_Higgs_PhiD"]["gD_star_2L"],
         PALETTE["amber"], "--", r"Dark Higgs $\Phi_D$ ($\theta_\varepsilon = -2f_g$, $0.571$)"),
        ("Dark_Dirac_chiD", 4.0 / 3.0, 4.0, sectors_47["Dark_Dirac_chiD"]["gD_star_2L"],
         PALETTE["teal"], "-", r"Dark Dirac $\chi_D$ SIDM ($\theta_\varepsilon = -2f_g$, $0.562$)"),
    ]

    log_MPl = math.log10(t47.M_PL_GEV)
    log_MZ = math.log10(t47.M_Z_GEV)

    # Shaded IR-attractive basin toward exact Z_2 fixed point eps_mix^* = 0
    ax_a.axhspan(-0.04, 0.06, color=PALETTE["mint"], alpha=0.65, zorder=0)
    ax_a.axhline(0.0, color=PALETTE["sage"], lw=1.55, ls="-", zorder=3)
    ax_a.axvline(log_MPl, color=PALETTE["slate"], ls=":", lw=0.95, alpha=0.80, zorder=2)

    for cname, bD, bD2, gD_pl, col, ls, lbl in sector_specs:
        ts_dn, y_dn = t47.integrate_eps_uv_to_ir(
            b_D=bD, b_D2=bD2, gD_pl=gD_pl, eps_pl=1e-12, fg_mix_ratio=0.0, n_steps=1800,
        )
        log_mu_dn = np.log10(t47.M_T_GEV) + ts_dn / np.log(10.0)
        ratio_dn = y_dn[:, 6] / y_dn[0, 6]
        lw_use = 1.95 if cname != "Dark_Higgs_PhiD" else 1.75
        ax_a.plot(log_mu_dn, ratio_dn, color=col, lw=lw_use, ls=ls, zorder=5, label=lbl)
        # Mark IR endpoint at M_Z
        ax_a.scatter([log_mu_dn[-1]], [ratio_dn[-1]], color=col, ec="white", s=24, zorder=7, lw=0.5)

    # Mark common UV normalization point at M_Pl
    ax_a.scatter([log_MPl], [1.0], color=PALETTE["ink"], ec="white", s=26, zorder=8, lw=0.5)

    # Clean IR-flow arrows illustrating attraction toward eps_mix^* = 0
    ax_a.annotate(
        "", xy=(2.5, 0.45), xytext=(5.6, 0.62),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.85, ls="-"),
        zorder=6,
    )
    ax_a.text(
        2.15, 0.018,
        r"Exact $\mathbb{Z}_2$ fixed point $\varepsilon_{\mathrm{mix}}^* = 0$ (IR-attractive, $\theta_\varepsilon < 0$)",
        fontsize=4.55, color=PALETTE["teal"], fontweight="bold", ha="left", va="bottom",
        zorder=7,
    )
    ax_a.text(
        log_MPl - 0.35, 1.07, r"$M_{\mathrm{Pl}}$",
        fontsize=4.9, color=PALETTE["slate"], fontweight="bold", ha="right", va="bottom",
    )

    clean_tag(ax_a, 0.025, 0.56, r"Sec. 7 · Lean #99",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=5.00, bold=True, bg=True)

    ax_a.set_xlim(1.5, 19.7)
    ax_a.set_ylim(-0.05, 1.26)
    ax_a.set_xticks([2, 6, 10, 14, 18])
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_a.set_xlabel(r"Renormalization scale $\log_{10}(\mu / \mathrm{GeV})$")
    ax_a.set_ylabel(r"Mixing ratio $\varepsilon_{\mathrm{mix}}(\mu) / \varepsilon_{\mathrm{mix}}(M_{\mathrm{Pl}})$")
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.008, 1.005), fontsize=4.35,
                handlelength=1.30, borderpad=0.15, labelspacing=0.10)
    style_axes(ax_a, minor_x=True, minor_y=True)
    panel_label(ax_a, "a", r"Dark $U(1)_D$ RG Fixed Point & Cosmic $\mathrm{meV}$ Triangle", x=-0.18, y=1.06)

    # Inset in open lower-right area: Cosmic meV Triangle inside ACT DR6 1-sigma mass band
    ir_mev = p2_47["ir_scales_meV"]
    m_lo, m_hi = ir_mev["m_Aprime_ACT_1sigma_band_meV"]  # [2.051, 6.893] meV
    e_de = ir_mev["E_DE_Planck2018_meV"]                # 2.240 meV
    m_ap = ir_mev["m_Aprime_ACT_central_meV"]           # 3.435 meV
    e_gm = ir_mev["E_GM_full_meV"]                      # 4.190 meV

    inset_bg_a = FancyBboxPatch(
        (0.325, 0.112), 0.655, 0.398,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_a.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_a.add_patch(inset_bg_a)

    ax_ain = ax_a.inset_axes([0.525, 0.194, 0.435, 0.236])
    ax_ain.set_zorder(9)
    ax_ain.axvspan(m_lo, m_hi, color=PALETTE["ice"], alpha=0.95, zorder=1)
    ax_ain.axvline(m_lo, color=PALETTE["sky"], ls="--", lw=0.70, zorder=2)
    ax_ain.axvline(m_hi, color=PALETTE["sky"], ls="--", lw=0.70, zorder=2)

    y_tri = np.array([2, 1, 0])
    v_tri = [e_de, m_ap, e_gm]
    c_tri = [PALETTE["crimson"], PALETTE["navy"], PALETTE["teal"]]
    lbl_tri = [r"$E_{\mathrm{DE}}$", r"$m_{A'}$", r"$\sqrt{H_0 M_{\mathrm{Pl}}}$"]
    txt_tri = [f"{e_de:.2f}", "3.44", f"{e_gm:.2f}"]

    ax_ain.barh(y_tri, v_tri, left=0.0, height=0.52, color=c_tri, alpha=0.82,
                edgecolor="white", lw=0.4, zorder=4)
    ax_ain.scatter(v_tri, y_tri, color=c_tri, ec="white", s=22, zorder=6, lw=0.5)
    for yp, vv, tt, cc in zip(y_tri, v_tri, txt_tri, c_tri):
        ax_ain.text(vv + 0.22, yp, f"{tt} meV", fontsize=4.10, color=cc,
                    fontweight="bold", ha="left", va="center", zorder=7)

    ax_ain.set_xlim(0.0, 7.6)
    ax_ain.set_ylim(-0.6, 2.65)
    ax_ain.set_yticks(y_tri)
    ax_ain.set_yticklabels(lbl_tri, fontsize=4.35)
    ax_ain.set_xticks([0, 2, 4, 6])
    ax_ain.tick_params(labelsize=4.30, length=1.5, pad=0.55)
    ax_ain.set_xlabel(r"Scale [meV] (ACT $1\sigma$: $2.05$–$6.89$)", fontsize=4.35, labelpad=0.35)
    ax_ain.set_title(r"Cosmic $\mathrm{meV}$ Triangle", fontsize=4.55, pad=1.6,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_ain.set_facecolor("white")
    ax_ain.spines["top"].set_visible(False)
    ax_ain.spines["right"].set_visible(False)
    ax_ain.grid(True, axis="x", alpha=0.25, lw=0.35)

    # =========================================================================
    # Panel (b): Covariant Spin-0 Bounce Stabilization & Non-Spherical BH Decay
    #            (Track 48, Lean #100)
    # =========================================================================
    pa48 = d48["part_a_spin0_unimodular_bounce"]
    pb48 = d48["part_b_nonspherical_3p1d_bh_stability"]
    q_ir_ratio = pa48["perturbation_params"]["q_IR_over_Mstar"]

    k_arr = np.array([m["k_over_Mstar"] for m in pa48["modes_minimal_CM"]], dtype=float)
    amp_cm = np.array([m["amp_zeta_wkb_bounce_window"] for m in pa48["modes_minimal_CM"]], dtype=float)
    amp_h0 = np.array([m["amp_zeta_wkb_bounce_window"] for m in pa48["modes_herglotz_xi0"]], dtype=float)
    amp_h1 = np.array([m["amp_zeta_wkb_bounce_window"] for m in pa48["modes_herglotz_xi15"]], dtype=float)

    ax_b.axhspan(0.5, 2.0, color=PALETTE["mint"], alpha=0.40, zorder=0)
    ax_b.axvline(q_ir_ratio, color=PALETTE["slate"], ls=":", lw=0.90, alpha=0.80, zorder=2)

    ax_b.loglog(k_arr, amp_cm, "o-", color=PALETTE["crimson"], lw=1.85, ms=3.4, mfc=PALETTE["crimson"],
                mec="white", mew=0.45, zorder=5,
                label=r"Local CM ($c_{\mathrm{H}}=0$): UV blowup")
    ax_b.loglog(k_arr, amp_h0, "s-", color=PALETTE["teal"], lw=1.85, ms=3.4, mfc=PALETTE["teal"],
                mec="white", mew=0.45, zorder=6,
                label=r"Gauss–Codazzi Herglotz ($\xi_R=0$)")
    ax_b.loglog(k_arr, amp_h1, "^--", color=PALETTE["navy"], lw=1.55, ms=3.4, mfc=PALETTE["navy"],
                mec="white", mew=0.45, zorder=7,
                label=r"Herglotz + IR GC ($\xi_R=1.5$, $\omega_s^2>0$)")

    ax_b.annotate(
        r"Local CM blowup:" + "\n" + rf"${amp_cm[-1]/1e5:.2f}\times 10^5$",
        xy=(k_arr[-1], amp_cm[-1]), xytext=(11.5, 1.2e5),
        fontsize=4.70, color=PALETTE["crimson"], fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["crimson"],
                  lw=0.42, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=8,
    )
    ax_b.annotate(
        rf"Capped at ${amp_h1[-1]:.2f}$",
        xy=(k_arr[-1], amp_h1[-1]), xytext=(17.0, 9.5),
        fontsize=4.75, color=PALETTE["teal"], fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.42, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=8,
    )
    ax_b.text(
        q_ir_ratio * 1.15, 0.36, r"$q_{\mathrm{IR}}/M_*$",
        fontsize=4.55, color=PALETTE["slate"], fontweight="semibold", ha="left", va="bottom",
    )

    clean_tag(ax_b, 0.985, 0.032, r"Secs. 6–7 · Lean #100",
              color=PALETTE["navy"], ha="right", va="bottom", fontsize=5.00, bold=True, bg=True)

    ax_b.set_xlim(0.038, 72.0)
    ax_b.set_ylim(0.28, 2.2e6)
    ax_b.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_b.yaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.set_xlabel(r"Comoving wavenumber $k / (a_{\min} M_*)$")
    ax_b.set_ylabel(r"Bounce amp. $\max_{|t|\leq t_B}|\zeta_k(t)/\zeta_k(-t_B)|$")
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.008, 1.002), fontsize=4.20,
                handlelength=1.20, borderpad=0.14, labelspacing=0.09)
    style_axes(ax_b)
    panel_label(ax_b, "b", r"Spin-0 Bounce Stabilization & $\ell=2,3,4$ BH Decay", x=-0.18, y=1.06)

    # Inset in open middle-left region: Non-spherical ell=2,3,4 Weyl decay vs Hayward blowup
    M0_bh = pb48["benchmark"]["M0_MPl"]
    ell_bh = pb48["benchmark"]["ell_SM_lPl"]
    tmap_hay = t48.InteriorTortoiseMap("hayward", M0_bh, ell_bh, rstar_min=-100.0, rstar_max=1100.0)
    tmap_ie = t48.InteriorTortoiseMap("inner_extremal", M0_bh, ell_bh, rstar_min=-100.0, rstar_max=2.0e4)
    dh = t48.direct_price_tail_infall(tmap_hay, u_fixed=0.0, v_min=20.0, v_max=2000.0)
    di = t48.direct_price_tail_infall(tmap_ie, u_fixed=0.0, v_min=20.0, v_max=2000.0, v_asym_max=2.0e4)
    v_g = di["v_grid"]
    ln10 = math.log(10.0)

    inset_bg_b = FancyBboxPatch(
        (0.015, 0.245), 0.560, 0.510,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_b.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_b.add_patch(inset_bg_b)

    ax_bin = ax_b.inset_axes([0.115, 0.345, 0.440, 0.335])
    ax_bin.set_zorder(9)
    mask_h = v_g <= 150.0
    ax_bin.semilogx(v_g[mask_h], dh["modes"][2]["ln_obs_bw1"][mask_h] / ln10,
                    color=PALETTE["crimson"], lw=1.35, label=r"Hayward ($10^{31}$ @ $v=110$)")
    for lm, col, ls in [(2, PALETTE["teal"], "-"), (3, PALETTE["navy"], "--"), (4, PALETTE["plum"], ":")]:
        ax_bin.semilogx(v_g, di["modes"][lm]["ln_tidal_x32"] / ln10,
                        color=col, lw=1.25, ls=ls,
                        label=rf"IE $\ell={lm}$ ($v^{{-{2*lm+3.25:.2f}}}$)")
    ax_bin.axhline(0.0, color=PALETTE["slate"], lw=0.55, ls=":", alpha=0.65)
    ax_bin.text(0.03, 0.06, "1+1D PDE\nbounded!", transform=ax_bin.transAxes,
                fontsize=3.90, color=PALETTE["teal"], fontweight="bold", ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.09", facecolor=PALETTE["mint"], edgecolor="none", alpha=0.92))
    ax_bin.set_xlim(20.0, 2000.0)
    ax_bin.set_ylim(-40.0, 36.0)
    ax_bin.set_xticks([20, 200, 2000])
    ax_bin.set_xticklabels(["20", "200", "2000"])
    ax_bin.set_yticks([-30, 0, 30])
    ax_bin.xaxis.set_minor_formatter(NullFormatter())
    ax_bin.tick_params(labelsize=4.20, length=1.4, pad=0.5)
    ax_bin.set_xlabel(r"Advanced time $v / t_{\mathrm{Pl}}$", fontsize=4.35, labelpad=0.3)
    ax_bin.set_ylabel(r"$\log_{10}|\delta\Psi|$", fontsize=4.35, labelpad=0.3)
    ax_bin.set_title(r"Non-spherical BH interior ($\ell=2,3,4$)", fontsize=4.40, pad=1.5,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_bin.legend(loc="upper right", fontsize=3.45, handlelength=0.85,
                  borderpad=0.07, labelspacing=0.05, frameon=True, framealpha=0.92)
    ax_bin.set_facecolor("white")
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, alpha=0.25, lw=0.35)

    # =========================================================================
    # Panel (c): Zero-Extra-Scale Covariant R_K Dark Energy Cure (Track 51, Lean #102)
    # =========================================================================
    p1_51 = d51["part1_covariant_bounds_desi_bg"]
    Om0 = p1_51["Omega_m0"]
    Or0 = p1_51["Omega_r0"]
    Ol0 = p1_51["Omega_L0"]
    lam0 = p1_51["Lambda0_over_H02"]

    opz_grid = np.geomspace(1.0, 1.0e10, 800)
    E2_grid = Or0 * (opz_grid ** 4) + Om0 * (opz_grid ** 3) + Ol0
    u_grid = -(2.0 * Or0 * (opz_grid ** 4) + 1.5 * Om0 * (opz_grid ** 3)) / E2_grid
    sqrt_K24 = E2_grid * t51.kretschmann_factor(u_grid)
    RK_grid = lam0 / (lam0 + sqrt_K24)
    RK_ub = lam0 / (lam0 + E2_grid / math.sqrt(2.0))
    R_abs = np.abs(6.0 * E2_grid * (2.0 + u_grid))
    RR_grid = lam0 / (lam0 + R_abs)

    # Shaded late-time DESI turn-on window (1+z in [1, 3.3])
    ax_c.axvspan(1.0, 3.33, color=PALETTE["mint"], alpha=0.45, zorder=0)
    ax_c.axhline(1.0, color=PALETTE["crimson"], ls=":", lw=0.95, alpha=0.75, zorder=2)

    ax_c.loglog(opz_grid, RR_grid, color=PALETTE["crimson"], lw=1.70, ls="--", zorder=4,
                label=r"Failed Ricci $\mathcal{R}_R(z) = \Lambda_0/(\Lambda_0+|R|)$")
    ax_c.loglog(opz_grid, RK_ub, color=PALETTE["sky"], lw=1.10, ls=":", alpha=0.85, zorder=5,
                label=r"Lean #102 cap $\Lambda_0/(\Lambda_0+H^2/\sqrt{2})$")
    ax_c.loglog(opz_grid, RK_grid, color=PALETTE["teal"], lw=2.05, zorder=6,
                label=r"Covariant $\mathcal{R}_K(z) = \Lambda_0/(\Lambda_0+\sqrt{K/24})$")

    # Mark exact DESI (z=0.5), CMB (z_*), and BBN (z=10^9) points from JSON
    ep_map = {e["label"]: e for e in p1_51["cosmic_epochs"]}
    ep_desi = ep_map["DESI transition (z=0.5)"]
    ep_cmb = ep_map["CMB recombination (z_*)"]
    ep_bbn = ep_map["BBN (z=10^9)"]

    ax_c.scatter([1.0 + ep_desi["z"], 1.0 + ep_cmb["z"], 1.0 + ep_bbn["z"]],
                 [ep_desi["R_K"], ep_cmb["R_K"], ep_bbn["R_K"]],
                 color=PALETTE["teal"], ec="white", s=30, zorder=8, lw=0.55)
    ax_c.scatter([1.0 + ep_bbn["z"]], [ep_bbn["R_Ricci_scalar"]],
                 color=PALETTE["crimson"], ec="white", s=26, zorder=8, lw=0.55)

    # Clean non-overlapping callouts
    ax_c.annotate(
        r"Auto turn-on ($z\approx 0.5$):" + "\n" + rf"$\mathcal{{R}}_K = {ep_desi['R_K']:.2f}$",
        xy=(1.5, ep_desi["R_K"]), xytext=(22.0, 2.5e-3),
        fontsize=4.55, color=PALETTE["teal"], fontweight="bold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.40, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax_c.annotate(
        r"CMB ($z_*=1092$):" + "\n" + rf"$\mathcal{{R}}_K = {ep_cmb['R_K']/1e-9:.2f}\times 10^{{-9}}$",
        xy=(1.0 + ep_cmb["z"], ep_cmb["R_K"]), xytext=(6.5e4, 3.0e-8),
        fontsize=4.55, color=PALETTE["navy"], fontweight="semibold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.70, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax_c.annotate(
        r"BBN ($z=10^9$):" + "\n" + rf"$\mathcal{{R}}_K = {ep_bbn['R_K']/1e-32:.2f}\times 10^{{-32}}$",
        xy=(1.0e9, ep_bbn["R_K"]), xytext=(1.2e6, 2.5e-33),
        fontsize=4.55, color=PALETTE["teal"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.40, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.70, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax_c.annotate(
        r"$\mathcal{R}_R$ fails by $9.9\times 10^4\times$" + "\n" + r"($\mathcal{R}_R=1$ in pure rad.)",
        xy=(1.0e9, ep_bbn["R_Ricci_scalar"]), xytext=(1.2e7, 2.5e-18),
        fontsize=4.40, color=PALETTE["crimson"], fontweight="semibold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.70, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax_c.text(2.4, 3.8, r"Pure rad. ($w=1/3$): $\mathcal{R}_R = 1$",
              fontsize=4.35, color=PALETTE["crimson"], fontweight="semibold", ha="left", va="bottom")

    # Editorial results card in completely open lower-left region!
    p2_51 = d51["part2_desi_dr2_fits_minOmL_0p05"]
    dc_pp = p2_51["Pantheon+"]["delta_chi2_vs_lcdm_dist"]
    dc_d5 = p2_51["DESY5"]["delta_chi2_vs_lcdm_dist"]
    dc_u3 = p2_51["Union3"]["delta_chi2_vs_lcdm_dist"]
    rsd_chi2 = d51["part3_perturbation_5gate_audit"]["RK-D5 (epsQ=0.00)"]["chi2_rsd"]

    card_c = (
        r"$\mathbf{Zero\ extra\ scale\ } H_{\mathrm{IR}}$ (only $\Lambda_0$)" + "\n"
        + rf"DESI DR2 $\Delta\chi^2$: ${dc_pp:.2f}$ (P+), ${dc_d5:.2f}$ (D5), ${dc_u3:.2f}$ (U3)" + "\n"
        + rf"18-pt RSD $\chi^2 = {rsd_chi2:.2f}$ · CMB + BBN pass (5/5)"
    )
    ax_c.text(
        0.025, 0.035, card_c,
        transform=ax_c.transAxes, fontsize=4.30, color=PALETTE["ink"],
        ha="left", va="bottom", linespacing=1.26,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=PALETTE["navy"],
                  lw=0.58, alpha=0.95),
        zorder=9,
    )

    clean_tag(ax_c, 0.025, 0.255, r"Sec. 7 · Lean #102",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=5.00, bold=True, bg=True)

    ax_c.set_xlim(0.85, 1.4e10)
    ax_c.set_ylim(1.0e-36, 4.0e3)
    ax_c.xaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_c.yaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax_c.xaxis.set_minor_formatter(NullFormatter())
    ax_c.yaxis.set_minor_formatter(NullFormatter())
    ax_c.set_xlabel(r"Cosmological redshift $1 + z$")
    ax_c.set_ylabel(r"Covariant switching ratio $\mathcal{R}(z)$")
    ax_c.legend(loc="upper right", bbox_to_anchor=(0.995, 1.005), fontsize=4.15,
                handlelength=1.18, borderpad=0.14, labelspacing=0.09)
    style_axes(ax_c)
    panel_label(ax_c, "c", r"Zero-Extra-Scale Covariant $\mathcal{R}_K$ Dark Energy Cure", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (d): Unified 4D Lattice QG: CDT vs. Laiho 4D EDT & Discrete Microstates
    #            (Track 49, Lean #101)
    # =========================================================================
    pc49 = d49["part_c_laiho_4d_edt_confrontation"]
    bm_cdt = pc49["benchmarks"]["CDT_AJL_2005"]
    bm_edt = pc49["benchmarks"]["EDT_Laiho_2011_2017"]
    models_49 = {m["name"]: m for m in pc49["models"]}

    eta_grid = np.linspace(0.0, 2.0, 300)
    ds_grid = 8.0 / (4.0 + eta_grid)

    # Shaded 4D CDT & Laiho 4D EDT bands
    ax_d.axhspan(bm_cdt["d_s_UV"] - bm_cdt["d_s_UV_err"],
                 bm_cdt["d_s_UV"] + bm_cdt["d_s_UV_err"],
                 color=PALETTE["ice"], alpha=0.82, zorder=0)
    ax_d.axhline(bm_cdt["d_s_UV"], color=PALETTE["sky"], ls="--", lw=0.85, alpha=0.85, zorder=1)

    ax_d.axhspan(bm_edt["d_s_UV"] - bm_edt["d_s_UV_err"],
                 bm_edt["d_s_UV"] + bm_edt["d_s_UV_err"],
                 color=PALETTE["mint"], alpha=0.68, zorder=1)
    ax_d.axhline(bm_edt["d_s_UV"], color=PALETTE["teal"], ls=":", lw=0.95, alpha=0.90, zorder=2)

    # Main bijective Herglotz curve
    ax_d.plot(eta_grid, ds_grid, color=PALETTE["navy"], lw=2.05, zorder=5,
              label=r"Herglotz $d_s^{\mathrm{UV}}(\eta_2^*) = 8/(4+\eta_2^*)$")

    # Key benchmark markers from JSON
    m_gr = models_49["Pure 4D GR (zero-param 21/115)"]
    m_bs = models_49["Laiho EDT Holographic Point"]
    m_sm = models_49["SM + Dark U(1)_D (norm bench)"]
    m_su5 = models_49["Minimal SU(5) GUT"]

    ax_d.scatter([m_gr["eta_2_star"]], [m_gr["d_s_UV_exact"]],
                 color=PALETTE["sky"], ec=PALETTE["ink"], s=42, marker="o", zorder=7, lw=0.6)
    ax_d.scatter([m_bs["eta_2_star"]], [m_bs["d_s_UV_exact"]],
                 color=PALETTE["amber"], ec=PALETTE["ink"], s=88, marker="*", zorder=9, lw=0.55)
    ax_d.scatter([m_sm["eta_2_star"]], [m_sm["d_s_UV_exact"]],
                 color=PALETTE["teal"], ec="white", s=44, marker="s", zorder=8, lw=0.6)
    ax_d.scatter([m_su5["eta_2_star"]], [m_su5["d_s_UV_exact"]],
                 color=PALETTE["plum"], ec="white", s=34, marker="D", zorder=7, lw=0.55)

    # Band labels in clean left margins
    ax_d.text(0.03, 2.025, r"4D CDT ($1.80 \pm 0.25$)",
              fontsize=4.55, color=PALETTE["sky"], fontweight="bold", ha="left", va="top")
    ax_d.text(0.03, 1.355, r"Laiho 4D EDT ($1.48 \pm 0.14 \approx 3/2$)",
              fontsize=4.55, color=PALETTE["teal"], fontweight="bold", ha="left", va="bottom")

    # Point annotations with crisp arrows and zero collision
    ax_d.annotate(
        r"Pure GR ($21/115$)" + "\n" + r"$d_s=1.91$ ($+0.45\sigma$ CDT)",
        xy=(m_gr["eta_2_star"], m_gr["d_s_UV_exact"]), xytext=(0.40, 1.94),
        fontsize=4.45, color=PALETTE["sky"], fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.86),
        arrowprops=dict(arrowstyle="->", color=PALETTE["sky"], lw=0.68, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax_d.annotate(
        r"Banks–Shomer $\star$" + "\n" + r"$\eta_2^*=4/3,\ d_s=3/2$",
        xy=(m_bs["eta_2_star"], m_bs["d_s_UV_exact"]), xytext=(0.78, 1.24),
        fontsize=4.45, color=PALETTE["amber"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=PALETTE["amber"],
                  lw=0.40, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.70, shrinkA=2, shrinkB=4),
        zorder=8,
    )
    ax_d.annotate(
        r"SM+$U(1)_D$: $1.476$" + "\n" + r"(norm. bench; $-0.03\sigma$)",
        xy=(m_sm["eta_2_star"], m_sm["d_s_UV_exact"]), xytext=(1.60, 1.24),
        fontsize=4.45, color=PALETTE["teal"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.40, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.70, shrinkA=2, shrinkB=4),
        zorder=8,
    )
    ax_d.text(
        m_su5["eta_2_star"] + 0.04, m_su5["d_s_UV_exact"] + 0.025,
        r"$SU(5)$", fontsize=4.25, color=PALETTE["plum"], fontweight="bold", ha="left", va="bottom",
    )

    clean_tag(ax_d, 0.025, 0.035, r"Secs. 4, 6–7 · Lean #101",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=5.00, bold=True, bg=True)

    ax_d.set_xlim(-0.04, 2.04)
    ax_d.set_ylim(1.14, 2.12)
    ax_d.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_d.set_yticks([1.2, 1.4, 1.6, 1.8, 2.0])
    ax_d.set_xlabel(r"UV graviton anomalous dimension $\eta_2^*$")
    ax_d.set_ylabel(r"UV spectral dimension $d_s^{\mathrm{UV}}$")
    style_axes(ax_d, minor_x=True, minor_y=True)
    panel_label(ax_d, "d", r"Unified 4D Lattice QG (CDT vs. EDT) & Microstates", x=-0.18, y=1.06)

    # Inset in completely open upper-right region: Discrete BH microstate relative error
    pa49_ch = d49["part_a_discrete_bh_microstates"]["bh_microstate_models"]["UV SM + Dark U(1)_D"]["channels"]

    inset_bg_d = FancyBboxPatch(
        (0.455, 0.495), 0.528, 0.488,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_d.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_d.add_patch(inset_bg_d)

    ax_din = ax_d.inset_axes([0.555, 0.595, 0.405, 0.312])
    ax_din.set_zorder(9)

    ax_din.axhline(1.0e-3, color=PALETTE["crimson"], ls="--", lw=0.80, zorder=3)
    ax_din.axhspan(1.0e-13, 1.0e-3, color=PALETTE["mint"], alpha=0.32, zorder=0)

    for deff, col, mk in [("2", PALETTE["navy"], "o"), ("6", PALETTE["teal"], "s"), ("12", PALETTE["amber"], "^")]:
        pts = pa49_ch[deff]["sample_points"]
        s_vals = np.array([p["S_Wald"] for p in pts], dtype=float)
        # Floor numerical exact-zero at 1e-13 for log plot clarity
        e_vals = np.array([max(p["rel_err"], 1.0e-13) for p in pts], dtype=float)
        ax_din.semilogy(s_vals, e_vals, marker=mk, ms=2.6, lw=1.15, color=col,
                        label=rf"$d_{{\mathrm{{eff}}}}={deff}$", zorder=5)

    ax_din.text(98.0, 1.7e-3, r"$10^{-3}$ bound", fontsize=3.85, color=PALETTE["crimson"],
                fontweight="bold", ha="right", va="bottom")
    ax_din.set_xlim(8.0, 104.0)
    ax_din.set_ylim(2.0e-13, 1.8e-2)
    ax_din.set_xticks([10, 40, 70, 100])
    ax_din.set_yticks([1e-12, 1e-8, 1e-4])
    ax_din.yaxis.set_minor_formatter(NullFormatter())
    ax_din.tick_params(labelsize=4.15, length=1.4, pad=0.45)
    ax_din.set_xlabel(r"Wald entropy $S_{\mathrm{Wald}}$ [nats]", fontsize=4.30, labelpad=0.3)
    ax_din.set_ylabel(r"$|\ln\Omega - S|/S$", fontsize=4.25, labelpad=0.3)
    ax_din.set_title("Discrete BH microstate err.", fontsize=4.35, pad=1.5,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_din.legend(loc="lower left", fontsize=3.65, handlelength=0.95,
                  borderpad=0.07, labelspacing=0.05, frameon=True, framealpha=0.92)
    ax_din.set_facecolor("white")
    ax_din.spines["top"].set_visible(False)
    ax_din.spines["right"].set_visible(False)
    ax_din.grid(True, alpha=0.25, lw=0.35)

    save_master_fig(fig, "fig19_frontiers_dm_bounce_bh_edt")


if __name__ == "__main__":
    main()
