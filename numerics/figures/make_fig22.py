#!/usr/bin/env python3
"""Master Figure 22: Non-Perturbative 4D Lattice HMC OS Positivity & C_tot^NP,
All-Orders S^4 f(R) (n <= 50) & 4-Regulator Stability, Multi-Volume 4D Lattice
Scaling (U_4 & xi_L/L Crossing), and Zimmermann Overlapping Forests (28.7 Orders)
& 40-Scale Polchinski Flow (Tracks 52, 57, 58; Lean #104, #108, #110, #111, #113, #114).

Exact numerical data loaded from track52_results.json, track57_results.json,
and track58_results.json (pure numpy + matplotlib; NO scipy).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullFormatter

REPO_ROOT = Path(__file__).resolve().parents[2]
NUMERICS_DIR = REPO_ROOT / "numerics"
TRACKS_DIR = NUMERICS_DIR / "tracks"
SCRIPT_DIR = TRACKS_DIR
OUT_DIR = REPO_ROOT / "paper" / "figures"
PREVIEW_DIR = NUMERICS_DIR / "preview"

for _p in (str(NUMERICS_DIR), str(TRACKS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qg_pub_style import (
    PALETTE,
    apply_pub_style,
    panel_label,
    style_axes,
    clean_tag,
)


def main() -> None:
    apply_pub_style()

    with (SCRIPT_DIR / "track52_results.json").open() as f:
        d52 = json.load(f)
    with (SCRIPT_DIR / "track57_results.json").open() as f:
        d57 = json.load(f)
    with (SCRIPT_DIR / "track58_results.json").open() as f:
        d58 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.85))
    fig.subplots_adjust(left=0.100, right=0.978, bottom=0.085, top=0.922, wspace=0.33, hspace=0.44)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): 4D Lattice HMC OS Positivity vs. Stelle Ghost & C_tot^NP
    #            (Track 52 · Lean #104, #108, #111)
    # =========================================================================
    ens52 = d52["ensembles"]
    gr4 = ens52["pure_gr_L4_k0905"]
    gr6 = ens52["pure_gr_L6_k0905"]
    sm4 = ens52["sm_u1d_L4_k0905"]
    sm6 = ens52["sm_u1d_L6_k0905"]
    st4 = ens52["stelle_plus_L4_k0905"]
    st6 = ens52["stelle_plus_L6_k0905"]

    x_grp = np.array([0.0, 1.0, 2.0])
    w_bar = 0.29

    vals_L4 = np.array([
        gr4["os_reflection_positivity"]["site_os_min_eig"],
        sm4["os_reflection_positivity"]["site_os_min_eig"],
        st4["os_reflection_positivity"]["site_os_min_eig"],
    ])
    errs_L4 = np.array([
        gr4["os_reflection_positivity"]["site_os_min_eig_se"],
        sm4["os_reflection_positivity"]["site_os_min_eig_se"],
        st4["os_reflection_positivity"]["site_os_min_eig_se"],
    ])
    vals_L6 = np.array([
        gr6["os_reflection_positivity"]["site_os_min_eig"],
        sm6["os_reflection_positivity"]["site_os_min_eig"],
        st6["os_reflection_positivity"]["site_os_min_eig"],
    ])
    errs_L6 = np.array([
        gr6["os_reflection_positivity"]["site_os_min_eig_se"],
        sm6["os_reflection_positivity"]["site_os_min_eig_se"],
        st6["os_reflection_positivity"]["site_os_min_eig_se"],
    ])

    sig_gr4 = gr4["os_reflection_positivity"]["site_os_sigma_from_zero"]
    sig_gr4_loc = gr4["os_reflection_positivity"]["loc_site_os_sigma_from_zero"]
    sig_gr6_loc = gr6["os_reflection_positivity"]["loc_site_os_sigma_from_zero"]
    sig_sm4 = sm4["os_reflection_positivity"]["site_os_sigma_from_zero"]
    sig_sm4_loc = sm4["os_reflection_positivity"]["loc_site_os_sigma_from_zero"]
    sig_st4 = st4["os_reflection_positivity"]["site_os_sigma_from_zero"]
    sig_st6 = st6["os_reflection_positivity"]["site_os_sigma_from_zero"]

    # Background OS positivity vs. ghost violation bands
    ax_a.axhspan(0.0, 0.056, color=PALETTE["mint"], alpha=0.38, zorder=0)
    ax_a.axhspan(-0.085, 0.0, color=PALETTE["rose"], alpha=0.45, zorder=0)
    ax_a.axhline(0.0, color=PALETTE["ink"], lw=0.85, ls="-", zorder=3)

    colors_L4 = [PALETTE["teal"], PALETTE["teal"], "#D95F5F"]
    colors_L6 = [PALETTE["navy"], PALETTE["navy"], PALETTE["crimson"]]

    # Draw bars individually so Herglotz vs. Stelle get distinct semantic colors
    for i in range(3):
        ax_a.bar(
            x_grp[i] - w_bar / 2.0, vals_L4[i], width=w_bar * 0.90,
            color=colors_L4[i], edgecolor=PALETTE["ink"], linewidth=0.55, alpha=0.92, zorder=4,
            label=(r"Herglotz $L=4$ ($256$ sites)" if i == 0 else (r"Stelle $+C^2$ $L=4$" if i == 2 else None)),
        )
        ax_a.bar(
            x_grp[i] + w_bar / 2.0, vals_L6[i], width=w_bar * 0.90,
            color=colors_L6[i], edgecolor=PALETTE["ink"], linewidth=0.55, alpha=0.92, zorder=4,
            hatch="//",
            label=(r"Herglotz $L=6$ ($1296$ sites)" if i == 0 else (r"Stelle $+C^2$ $L=6$" if i == 2 else None)),
        )

    ax_a.errorbar(
        x_grp - w_bar / 2.0, vals_L4, yerr=errs_L4,
        fmt="none", ecolor=PALETTE["ink"], elinewidth=0.95, capsize=2.4, capthick=0.80, zorder=6,
    )
    ax_a.errorbar(
        x_grp + w_bar / 2.0, vals_L6, yerr=errs_L6,
        fmt="none", ecolor=PALETTE["ink"], elinewidth=0.95, capsize=2.4, capthick=0.80, zorder=6,
    )

    # Direct sigma callouts cleanly above/below error caps
    ax_a.text(
        x_grp[0] - w_bar / 2.0, vals_L4[0] + errs_L4[0] + 0.0020,
        rf"$+{sig_gr4:.1f}\sigma$" + "\n" + rf"(loc $+{sig_gr4_loc:.1f}\sigma$)",
        fontsize=3.85, color=PALETTE["teal"], fontweight="bold", ha="center", va="bottom",
        linespacing=1.08, zorder=7,
    )
    ax_a.text(
        x_grp[0] + w_bar / 2.0 + 0.03, vals_L6[0] + errs_L6[0] + 0.0018,
        rf"link $>0$" + "\n" + rf"loc $+{sig_gr6_loc:.1f}\sigma$",
        fontsize=3.65, color=PALETTE["navy"], fontweight="semibold", ha="center", va="bottom",
        linespacing=1.08, zorder=7,
    )
    ax_a.text(
        x_grp[1] - w_bar / 2.0, vals_L4[1] + errs_L4[1] + 0.0020,
        rf"$+{sig_sm4:.1f}\sigma$" + "\n" + rf"(loc $+{sig_sm4_loc:.1f}\sigma$)",
        fontsize=3.85, color=PALETTE["teal"], fontweight="bold", ha="center", va="bottom",
        linespacing=1.08, zorder=7,
    )
    ax_a.text(
        x_grp[1] + w_bar / 2.0 + 0.03, vals_L6[1] + errs_L6[1] + 0.0018,
        r"$>0$" + "\n" + r"(all 3 OS)",
        fontsize=3.65, color=PALETTE["navy"], fontweight="semibold", ha="center", va="bottom",
        linespacing=1.08, zorder=7,
    )
    ax_a.text(
        x_grp[2] - w_bar / 2.0 - 0.02, vals_L4[2] - errs_L4[2] - 0.0022,
        rf"${sig_st4:.1f}\sigma$" + "\n" + r"ghost",
        fontsize=4.00, color=PALETTE["crimson"], fontweight="bold", ha="center", va="top",
        linespacing=1.06, zorder=7,
    )
    ax_a.text(
        x_grp[2] + w_bar / 2.0 + 0.01, vals_L6[2] - errs_L6[2] - 0.0020,
        rf"${sig_st6:.1f}\sigma$" + "\n" + r"ghost!",
        fontsize=4.10, color=PALETTE["crimson"], fontweight="bold", ha="center", va="top",
        linespacing=1.06, zorder=7,
    )

    # Crisp CAT(0) Karcher RG callout card in open upper-right above Stelle bars
    q_mc = gr6["cat0_karcher_rg"]["q_RG_NP_MC_excess"]
    q_drv = gr6["cat0_karcher_rg"]["q_RG_NP_higher_deriv"]
    ax_a.text(
        0.985, 0.968,
        r"$\mathbf{CAT(0)\ Karcher\ RG}$ ($6^4\!\to\!3^4$)" + "\n"
        + rf"$q_{{\mathrm{{RG}}}}^{{\mathrm{{MC}}}} = {q_mc:.3f}$, $q_{{\mathrm{{RG}}}}^{{\mathrm{{deriv}}}} = {q_drv:.3f} < 1$" + "\n"
        + r"0 Jacobian / 1-Lip. violations",
        transform=ax_a.transAxes, fontsize=3.95, color=PALETTE["navy"],
        ha="right", va="top", linespacing=1.20,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["navy"],
                  lw=0.48, alpha=0.95),
        zorder=8,
    )

    # White-card inset in wide-open lower-left quadrant: C_tot^NP (L=6) vs. Lean #77 threshold 30
    ctot_gr6 = gr6["nontriviality_and_ctot"]["C_tot_NP"]
    ctot_gr6_se = gr6["nontriviality_and_ctot"]["C_tot_NP_se"]
    ng_gr6 = gr6["nontriviality_and_ctot"]["U4_grad_sigma_nonzero"]
    ctot_sm6 = sm6["nontriviality_and_ctot"]["C_tot_NP"]
    ctot_sm6_se = sm6["nontriviality_and_ctot"]["C_tot_NP_se"]
    ng_sm6 = sm6["nontriviality_and_ctot"]["U4_grad_sigma_nonzero"]

    inset_bg_a = FancyBboxPatch(
        (0.020, 0.045), 0.560, 0.420,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_a.transAxes, facecolor="white", edgecolor="#CBD5E1",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_a.add_patch(inset_bg_a)

    ax_ain = ax_a.inset_axes([0.165, 0.155, 0.395, 0.232])
    ax_ain.set_zorder(9)
    y_pos = np.array([1.0, 0.0])
    c_vals = np.array([ctot_gr6, ctot_sm6])
    c_errs = np.array([ctot_gr6_se, ctot_sm6_se])
    ax_ain.barh(
        y_pos, c_vals, xerr=c_errs, height=0.52,
        color=[PALETTE["navy"], PALETTE["teal"]], edgecolor=PALETTE["ink"], linewidth=0.45,
        alpha=0.92, error_kw=dict(ecolor=PALETTE["ink"], lw=0.75, capsize=1.5), zorder=4,
    )
    ax_ain.axvline(30.0, color=PALETTE["crimson"], ls="--", lw=1.00, zorder=5)
    ax_ain.axvspan(30.0, 38.5, color=PALETTE["rose"], alpha=0.48, zorder=1)
    ax_ain.text(ctot_gr6 + 0.7, 1.0, rf"${ctot_gr6:.2f}$ ({ng_gr6:.0f}$\sigma$)",
                fontsize=3.35, color=PALETTE["navy"], fontweight="bold", ha="left", va="center", zorder=6)
    ax_ain.text(ctot_sm6 + 0.7, 0.0, rf"${ctot_sm6:.2f}$ ({ng_sm6:.0f}$\sigma$)",
                fontsize=3.35, color=PALETTE["teal"], fontweight="bold", ha="left", va="center", zorder=6)
    ax_ain.text(30.7, 1.40, r"$30$", fontsize=3.60, color=PALETTE["crimson"], fontweight="bold",
                ha="left", va="top", zorder=6)
    ax_ain.set_xlim(0.0, 38.0)
    ax_ain.set_ylim(-0.55, 1.55)
    ax_ain.set_yticks([1.0, 0.0])
    ax_ain.set_yticklabels(["Pure GR", r"SM+$U(1)_D$"], fontsize=3.75)
    ax_ain.set_xticks([0, 10, 20, 30])
    ax_ain.tick_params(labelsize=3.85, length=1.3, pad=0.45)
    ax_ain.set_xlabel(r"$C_{\mathrm{tot}}^{\mathrm{NP}}$ ($L=6$, non-Gaussianity)", fontsize=3.95, labelpad=0.25)
    ax_ain.set_title(r"Lean #77 bound: $C_{\mathrm{tot}}^{\mathrm{NP}} < 30$", fontsize=4.05, pad=1.4,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_ain.set_facecolor("white")
    ax_ain.spines["top"].set_visible(False)
    ax_ain.spines["right"].set_visible(False)
    ax_ain.grid(True, axis="x", alpha=0.25, lw=0.35)

    clean_tag(ax_a, 0.985, 0.020, r"Sec. 5 · Lean #104, #108, #111",
              color=PALETTE["navy"], ha="right", va="bottom", fontsize=4.50, bold=True, bg=True)

    ax_a.set_xlim(-0.52, 2.52)
    ax_a.set_ylim(-0.083, 0.056)
    ax_a.set_xticks(x_grp)
    ax_a.set_xticklabels([r"Herglotz" + "\n" + r"Pure 4D GR",
                          r"Herglotz" + "\n" + r"SM+$U(1)_D$",
                          r"Stelle $+C^2$" + "\n" + r"(Ghost)"], fontsize=6.9)
    ax_a.set_yticks([-0.06, -0.04, -0.02, 0.00, 0.02, 0.04])
    ax_a.set_ylabel(r"Min. OS eigenvalue $\lambda_{\min}(C_{\mathrm{OS}}^{\mathrm{site}})$")
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.992, 0.725), fontsize=3.65,
                handlelength=1.10, borderpad=0.14, labelspacing=0.08, ncol=1, framealpha=0.95)
    style_axes(ax_a, minor_y=True)
    panel_label(ax_a, "a", r"4D Lattice HMC OS Positivity vs. Stelle & $C_{\mathrm{tot}}^{\mathrm{NP}}$", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (b): All-Orders S^4 f(R) (n <= 50) & 4-Regulator Stability
    #            (Track 57 · Lean #114)
    # =========================================================================
    fR = d57["part3_all_orders_curvature_operator_irrelevance"]["s4_fR_tower_n0_50"]
    can = fR["canonical_standard"]
    pgr = fR["herglotz_pure_gr_standard"]
    smu = fR["herglotz_sm_u1d_standard"]
    ess = fR["herglotz_sm_u1d_essential"]

    def extract_fR_curve(entry: dict) -> tuple[np.ndarray, np.ndarray]:
        rel = [r["re"] for r in entry["relevant_eigenvalues"]]
        ns = list(range(len(rel)))
        ths = list(rel)
        for k_str in sorted(entry["theta_sample_n"].keys(), key=int):
            ns.append(int(k_str))
            ths.append(entry["theta_sample_n"][k_str]["theta_exact"])
        return np.array(ns, dtype=float), np.array(ths, dtype=float)

    n_can, th_can = extract_fR_curve(can)
    n_pgr, th_pgr = extract_fR_curve(pgr)
    n_smu, th_smu = extract_fR_curve(smu)
    n_ess, th_ess = extract_fR_curve(ess)

    # Relevant vs. irrelevant background shading
    ax_b.axhspan(0.0, 26.0, color=PALETTE["mint"], alpha=0.45, zorder=0)
    ax_b.axhline(0.0, color=PALETTE["ink"], lw=0.85, ls="--", zorder=2)

    ax_b.plot(n_can, th_can, "o--", color=PALETTE["slate"], lw=1.45, ms=2.8,
              mec="white", mew=0.35, zorder=4,
              label=rf"Canonical ($\eta_2=0$, slope ${can['asymptotic_slope']:.2f}$)")
    ax_b.plot(n_pgr, th_pgr, "s-.", color=PALETTE["navy"], lw=1.65, ms=2.8,
              mec="white", mew=0.35, zorder=5,
              label=rf"Herglotz GR ($\eta_2^*={pgr['eta2_herg']:.4f}$, slope ${pgr['asymptotic_slope']:.2f}$)")
    ax_b.plot(n_smu, th_smu, "D-", color=PALETTE["teal"], lw=2.05, ms=3.0,
              mec="white", mew=0.40, zorder=6,
              label=rf"Herglotz SM+$U(1)_D$ ($\eta_2^*={smu['eta2_herg']:.4f}$, slope ${smu['asymptotic_slope']:.2f}$)")

    # Highlight Essential scheme d_rel = 2 relevant points (n=0,1)
    ax_b.scatter(n_ess[:2], th_ess[:2], marker="*", color=PALETTE["amber"], ec=PALETTE["ink"],
                 s=50, lw=0.45, zorder=8, label=r"Essential scheme ($d_{\mathrm{rel}}=2$)")

    # Crisp finite UV critical surface annotation
    ax_b.annotate(
        r"Finite UV critical surface: $d_{\mathrm{rel}} = 3$ (off-shell) / $2$ (Essential)",
        xy=(1.5, 3.6), xytext=(28.0, 14.5),
        fontsize=4.05, color=PALETTE["sage"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["sage"],
                  lw=0.42, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["sage"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=8,
    )

    # Exact asymptotic slope & Banach-Kantorovich card in open lower-center below curves
    h_gr = d57["part1_coupled_2channel_banach_kantorovich"]["pure_4d_gr"]["ranks"]["128"]["h_NK"]
    h_sm = d57["part1_coupled_2channel_banach_kantorovich"]["sm_plus_dark_u1d"]["ranks"]["128"]["h_NK"]
    rhoQ_gr = d57["part1_coupled_2channel_banach_kantorovich"]["pure_4d_gr"]["ranks"]["128"]["continuum_2x2_Q"]["spectral_radius_Q"]
    rhoQ_sm = d57["part1_coupled_2channel_banach_kantorovich"]["sm_plus_dark_u1d"]["ranks"]["128"]["continuum_2x2_Q"]["spectral_radius_Q"]

    ax_b.text(
        0.840, 0.025,
        r"$\mathbf{Banach\text{--}Kantorovich}$ ($M\!=\!128$, slope $-(2\!+\!\frac{1}{2}\eta_2^*)$):" + "\n"
        + rf"$h_{{\mathrm{{NK}}}} = {h_gr*1e12:.1f}\!\times\!10^{{-12}}$ (GR), ${h_sm*1e10:.1f}\!\times\!10^{{-10}}$ (SM) $\ll \frac{{1}}{{2}}$; "
        + rf"$\rho(Q)={rhoQ_gr:.2f}/{rhoQ_sm:.2f}<1$",
        transform=ax_b.transAxes, fontsize=3.45, color=PALETTE["ink"],
        ha="right", va="bottom", linespacing=1.20,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=PALETTE["navy"],
                  lw=0.48, alpha=0.95),
        zorder=8,
    )

    # White-card inset in wide-open lower-left triangle: 4-Regulator d_s^fluct stability
    reg4 = d57["part2_regulator_gauge_bimetric_essential"]["four_regulator_families"]
    reg_keys = ["litim", "callan_symanzik", "exponential", "rational"]
    reg_lbls = ["Litim", "CS-PV", "Exp", "Rat"]
    ds_gr = np.array([reg4["pure_4d_gr"][k]["d_s_UV"] for k in reg_keys])
    ds_sm = np.array([reg4["sm_plus_dark_u1d"][k]["d_s_UV"] for k in reg_keys])
    spread_sm = (np.max(ds_sm) - np.min(ds_sm)) / np.min(ds_sm) * 100.0

    inset_bg_b = FancyBboxPatch(
        (0.018, 0.145), 0.440, 0.370,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_b.transAxes, facecolor="white", edgecolor="#CBD5E1",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_b.add_patch(inset_bg_b)

    ax_bin = ax_b.inset_axes([0.108, 0.232, 0.332, 0.222])
    ax_bin.set_zorder(9)
    xr = np.arange(4)
    ax_bin.axhline(2.0, color=PALETTE["amber"], ls=":", lw=0.85, zorder=2)
    ax_bin.axhspan(np.min(ds_sm), np.max(ds_sm), color=PALETTE["mint"], alpha=0.55, zorder=1)
    ax_bin.plot(xr, ds_gr, "s-", color=PALETTE["navy"], lw=1.25, ms=3.0, mec="white", mew=0.35,
                zorder=5, label=r"Pure GR ($3.72$–$3.88$)")
    ax_bin.plot(xr, ds_sm, "D-", color=PALETTE["teal"], lw=1.35, ms=3.1, mec="white", mew=0.35,
                zorder=6, label=rf"SM+$U(1)_D$ ($2.22$–$2.29$, {spread_sm:.1f}%)")
    ax_bin.set_xlim(-0.35, 3.35)
    ax_bin.set_ylim(1.75, 4.35)
    ax_bin.set_xticks(xr)
    ax_bin.set_xticklabels(reg_lbls, fontsize=3.70)
    ax_bin.set_yticks([2.0, 3.0, 4.0])
    ax_bin.tick_params(labelsize=3.75, length=1.3, pad=0.45)
    ax_bin.set_ylabel(r"$d_s^{\mathrm{fluct}}$", fontsize=4.00, labelpad=0.25)
    ax_bin.set_title(r"4-Reg. $d_s^{\mathrm{fluct}}=8/(2{+}\eta_2^*)$", fontsize=3.80, pad=1.3,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_bin.legend(loc="center left", bbox_to_anchor=(0.01, 0.52), fontsize=3.05,
                  handlelength=0.80, borderpad=0.05, labelspacing=0.04, framealpha=0.92)
    ax_bin.set_facecolor("white")
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, alpha=0.25, lw=0.35)

    clean_tag(ax_b, 0.020, 0.025, r"Sec. 4 · Lean #114",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=4.55, bold=True, bg=True)

    ax_b.set_xlim(-1.5, 52.0)
    ax_b.set_ylim(-164.0, 26.0)
    ax_b.set_xticks([0, 10, 20, 30, 40, 50])
    ax_b.set_yticks([0, -40, -80, -120, -160])
    ax_b.set_xlabel(r"Curvature order $n$ in $S^4$ $f(R)$ ($n \leq 50$)")
    ax_b.set_ylabel(r"Critical exponent $\mathrm{Re}\,\theta_n$")
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.992, 0.855), fontsize=3.60,
                handlelength=1.10, borderpad=0.14, labelspacing=0.08, framealpha=0.96)
    style_axes(ax_b, minor_x=True, minor_y=True)
    panel_label(ax_b, "b", r"All-Orders $S^4$ $f(R)$ ($n\leq 50$) & 4-Regulator Stability", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (c): Multi-Volume 4D Lattice Scaling: U_4 & xi_L/L Crossing
    #            (Track 57 · Lean #114)
    # =========================================================================
    lat57 = d57["part4_4d_lattice_finite_size_scaling"]
    vols = lat57["volumes"]
    cr57 = lat57["crossings"]
    fss57 = lat57["finite_size_scaling"]

    beta_star = cr57["consensus_beta_g_star"]          # 0.3121
    beta_std = cr57["crossing_std"]                    # 0.0029
    beta_xi = cr57["xiL_crossing_beta_g_star"]         # 0.3149
    xiL_c_mean = np.mean([cr57["xiL_L4_L6"]["xiL_c"],
                          cr57["xiL_L6_L8"]["xiL_c"],
                          cr57["xiL_L4_L8"]["xiL_c"]])
    u4_b_mean = np.mean([cr57["U4_L4_L6"]["beta_c"],
                         cr57["U4_L6_L8"]["beta_c"],
                         cr57["U4_L4_L8"]["beta_c"]])
    theta1_lat = fss57["theta1_lat_from_xiL"]          # 1.758

    # Shaded consensus crossing band
    ax_c.axvspan(beta_star - beta_std, beta_star + beta_std, color=PALETTE["sand"], alpha=0.58, zorder=0)
    ax_c.axvline(beta_star, color=PALETTE["amber"], ls="--", lw=1.00, zorder=2)

    vol_styles = {
        "4": (PALETTE["sky"], "o-", r"$L=4$ ($4^4=256$)"),
        "6": (PALETTE["navy"], "s-.", r"$L=6$ ($6^4=1296$)"),
        "8": (PALETTE["teal"], "D-", r"$L=8$ ($8^4=4096$)"),
    }

    sorted_vols: dict[str, dict[str, np.ndarray]] = {}
    for L_str in ("4", "6", "8"):
        rows = sorted(vols[L_str], key=lambda r: r["beta_g"])
        b_arr = np.array([r["beta_g"] for r in rows], dtype=float)
        xi_arr = np.array([r["xi_over_L"] for r in rows], dtype=float)
        xi_err = np.array([r["xi_over_L_err"] for r in rows], dtype=float)
        u4_arr = np.array([r["U4"] for r in rows], dtype=float)
        u4_err = np.array([r["U4_err"] for r in rows], dtype=float)
        sorted_vols[L_str] = dict(b=b_arr, xi=xi_arr, xi_e=xi_err, u4=u4_arr, u4_e=u4_err)

        col, fmt, lbl = vol_styles[L_str]
        ax_c.errorbar(
            b_arr, xi_arr, yerr=xi_err, fmt=fmt, color=col,
            lw=1.70 if L_str == "8" else 1.45, ms=3.4, mec="white", mew=0.40,
            elinewidth=0.80, capsize=1.8, capthick=0.70, zorder=5 if L_str != "8" else 6,
            label=lbl,
        )

    # Mark razor-sharp 3-volume xi_L/L crossing
    ax_c.scatter([beta_xi], [xiL_c_mean], marker="*", color=PALETTE["amber"], ec=PALETTE["ink"],
                 s=85, lw=0.55, zorder=9)

    # Consensus & crossing callout card in open lower-right
    ax_c.annotate(
        rf"$\mathbf{{3\text{{-}}vol.\ crossing}}$:" + "\n"
        + rf"$\beta_g^* = {beta_star:.4f} \pm {beta_std:.4f}$" + "\n"
        + rf"$\xi_L/L$: ${cr57['xiL_L4_L6']['beta_c']:.4f},\,{cr57['xiL_L6_L8']['beta_c']:.4f},\,{cr57['xiL_L4_L8']['beta_c']:.4f}$" + "\n"
        + rf"$\theta_1^{{\mathrm{{lat}}}} = {theta1_lat:.3f}$",
        xy=(beta_xi, xiL_c_mean), xytext=(0.3350, 0.365),
        fontsize=3.90, color=PALETTE["ink"], ha="center", va="center", linespacing=1.20,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["amber"],
                  lw=0.52, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.85, shrinkA=3, shrinkB=5),
        zorder=8,
    )

    # White-card inset in wide-open upper-left quadrant: Binder cumulant U_4(L, beta_g)
    inset_bg_c = FancyBboxPatch(
        (0.018, 0.495), 0.532, 0.488,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_c.transAxes, facecolor="white", edgecolor="#CBD5E1",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_c.add_patch(inset_bg_c)

    ax_cin = ax_c.inset_axes([0.128, 0.592, 0.402, 0.312])
    ax_cin.set_zorder(9)
    ax_cin.axvspan(beta_star - beta_std, beta_star + beta_std, color=PALETTE["sand"], alpha=0.55, zorder=0)
    ax_cin.axvline(u4_b_mean, color=PALETTE["amber"], ls=":", lw=0.80, zorder=2)
    for L_str in ("4", "6", "8"):
        sv = sorted_vols[L_str]
        col, fmt, _ = vol_styles[L_str]
        ax_cin.errorbar(
            sv["b"], sv["u4"], yerr=sv["u4_e"], fmt=fmt, color=col,
            lw=1.15, ms=2.4, mec="white", mew=0.25, elinewidth=0.60, capsize=1.2, zorder=5,
        )
    ax_cin.text(
        0.97, 0.08,
        rf"$U_4$ cross: ${cr57['U4_L4_L6']['beta_c']:.4f}$" + "\n"
        + rf"${cr57['U4_L6_L8']['beta_c']:.4f},\,{cr57['U4_L4_L8']['beta_c']:.4f}$",
        transform=ax_cin.transAxes, fontsize=3.40, color=PALETTE["navy"], fontweight="semibold",
        ha="right", va="bottom", linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=7,
    )
    ax_cin.set_xlim(0.292, 0.348)
    ax_cin.set_ylim(0.51, 0.68)
    ax_cin.set_xticks([0.30, 0.32, 0.34])
    ax_cin.set_yticks([0.55, 0.60, 0.65])
    ax_cin.tick_params(labelsize=3.85, length=1.3, pad=0.45)
    ax_cin.set_xlabel(r"Coupling $\beta_g$", fontsize=3.95, labelpad=0.25)
    ax_cin.set_ylabel(r"Binder $U_4$", fontsize=3.95, labelpad=0.25)
    ax_cin.set_title(r"Binder cumulant $U_4(L, \beta_g)$", fontsize=4.05, pad=1.4,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_cin.set_facecolor("white")
    ax_cin.spines["top"].set_visible(False)
    ax_cin.spines["right"].set_visible(False)
    ax_cin.grid(True, alpha=0.25, lw=0.35)

    clean_tag(ax_c, 0.022, 0.025, r"Sec. 4 · Lean #114",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=4.80, bold=True, bg=True)

    ax_c.set_xlim(0.292, 0.348)
    ax_c.set_ylim(0.02, 1.40)
    ax_c.set_xticks([0.30, 0.31, 0.32, 0.33, 0.34])
    ax_c.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax_c.set_xlabel(r"Maurer–Cartan lattice coupling $\beta_g$")
    ax_c.set_ylabel(r"Correlation ratio $\xi_L(\beta_g) / L$")
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.992, 0.025), fontsize=3.85,
                handlelength=1.18, borderpad=0.14, labelspacing=0.08, framealpha=0.95)
    style_axes(ax_c, minor_x=True, minor_y=True)
    panel_label(ax_c, "c", r"4D Lattice Scaling: $U_4$ & $\xi_L/L$ Crossing ($L=4,6,8$)", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (d): Zimmermann Overlapping Forests (28.7 Orders) & 40-Scale Polchinski
    #            (Track 58 · Lean #110, #113)
    # =========================================================================
    p3_58 = d58["part3_polchinski_counterterm_flow_and_volume"]
    tr58 = p3_58["trajectories"]
    j_arr = np.array(tr58["j"], dtype=float)
    R_irr = np.array(tr58["R_irr"], dtype=float)
    D_sdiff = np.array(tr58["Delta_SDiff"], dtype=float)
    q_ban = p3_58["q_banach_theory"]

    ax_d.semilogy(j_arr, D_sdiff, "s--", color=PALETTE["navy"], lw=1.60, ms=2.4, markevery=4,
                  mec="white", mew=0.30, zorder=5,
                  label=r"$\mathrm{SDiff}(M_4)$ Ward $|\Delta_{\mathrm{SDiff}}^{(j)}|$")
    ax_d.semilogy(j_arr, R_irr, "o-", color=PALETTE["teal"], lw=2.00, ms=2.6, markevery=4,
                  mec="white", mew=0.35, zorder=6,
                  label=r"Irrelevant residual $\|R_j^{\mathrm{irr}}\|$")
    # Strict Banach shooting contraction envelope (plotted cleanly where it stays clear)
    ban_env = R_irr[0] * (q_ban ** j_arr)
    ax_d.semilogy(j_arr, ban_env, ":", color=PALETTE["amber"], lw=1.15, zorder=4,
                  label=rf"Banach bound $R_0 q^j$ ($q={q_ban:.3f}$)")

    # Highlight J=40 endpoint values
    ax_d.scatter([40.0, 40.0], [R_irr[-1], D_sdiff[-1]],
                 color=[PALETTE["teal"], PALETTE["navy"]], ec="white", s=26, lw=0.45, zorder=8)
    r40_m = R_irr[-1] * 1e23
    d40_m = D_sdiff[-1] * 1e22
    ax_d.annotate(
        r"$j=40$ octaves:" + "\n"
        + rf"$\|R_{{40}}^{{\mathrm{{irr}}}}\| = {r40_m:.1f}\!\times\!10^{{-23}}$" + "\n"
        + rf"$|\Delta_{{\mathrm{{SDiff}}}}^{{(40)}}| = {d40_m:.1f}\!\times\!10^{{-22}}$",
        xy=(40.0, D_sdiff[-1]), xytext=(29.0, 6.0e-24),
        fontsize=3.75, color=PALETTE["navy"], fontweight="bold", ha="center", va="center",
        linespacing=1.16,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.42, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=8,
    )

    # Analytic C_tot^(1) & Interacting withDensity S_4^c pill in wide-open lower-left
    ctot_an = d58["part1_analytic_ctot"]["bounds"]["C_tot_analytic_linear"]
    s4c_ref = d58["part4_interacting_withDensity_measure"]["continuum_N4096_reference"]["S4_conn_ref"]
    Z_ref = d58["part4_interacting_withDensity_measure"]["continuum_N4096_reference"]["Z_ref"]
    ax_d.text(
        0.022, 0.135,
        r"$\mathbf{Analytic\ MC\ bound}$: $C_{\mathrm{tot}}^{(1)} = " + rf"{ctot_an:.2f} < 30$" + "\n"
        + r"$\mathbf{Interacting\ withDensity}$ ($N\!\to\!\infty$):" + "\n"
        + rf"$S_4^c = {s4c_ref:.4f} < 0$, $Z = {Z_ref:.3f}$, OS RP $> 0$",
        transform=ax_d.transAxes, fontsize=3.80, color=PALETTE["ink"],
        ha="left", va="bottom", linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PALETTE["ice"], edgecolor=PALETTE["sky"],
                  lw=0.48, alpha=0.96),
        zorder=8,
    )

    # White-card inset in wide-open upper-right: Zimmermann Overlapping Forests (4 topologies)
    p2_58 = d58["part2_zimmermann_overlapping_bphz"]
    topo_keys = [
        ("sunset_2loop", "2L Sun.\n(8)"),
        ("vertex_triangle_bubble_2loop", "Tri-Bub\n(8)"),
        ("ladder_3loop", "3L Lad.\n(24)"),
        ("mercedes_k4_3loop", r"3L $K_4$" + "\n(46)"),
    ]
    x_tp = np.arange(4, dtype=float)
    log_unsub = np.array([math.log10(abs(p2_58[k]["scale_series"][-1]["unsubtracted"])) for k, _ in topo_keys])
    log_bphz = np.array([math.log10(abs(p2_58[k]["scale_series"][-1]["bphz_renormalized"])) for k, _ in topo_keys])
    canc_ord = np.array([p2_58[k]["convergence"]["cancellation_orders_at_J12"] for k, _ in topo_keys])

    inset_bg_d = FancyBboxPatch(
        (0.475, 0.540), 0.512, 0.445,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_d.transAxes, facecolor="white", edgecolor="#CBD5E1",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_d.add_patch(inset_bg_d)

    ax_din = ax_d.inset_axes([0.574, 0.642, 0.396, 0.275])
    ax_din.set_zorder(9)
    ax_din.axhline(0.0, color=PALETTE["grid"], lw=0.55, ls=":", zorder=1)
    for i in range(4):
        ax_din.annotate(
            "", xy=(x_tp[i], log_bphz[i] + 1.2), xytext=(x_tp[i], log_unsub[i] - 1.2),
            arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=0.90, shrinkA=1, shrinkB=1),
            zorder=4,
        )
        lbl_col = PALETTE["crimson"] if i == 3 else PALETTE["ink"]
        lbl_wt = "bold" if i == 3 else "semibold"
        ax_din.text(
            x_tp[i], log_unsub[i] + 1.45,
            rf"{canc_ord[i]:.1f}",
            fontsize=3.70 if i == 3 else 3.45, color=lbl_col, fontweight=lbl_wt,
            ha="center", va="bottom", zorder=7,
        )
    ax_din.scatter(x_tp, log_unsub, marker="o", color=PALETTE["crimson"], ec="white",
                   s=19, lw=0.35, zorder=6, label="Unsub.")
    ax_din.scatter(x_tp, log_bphz, marker="D", color=PALETTE["teal"], ec="white",
                   s=18, lw=0.35, zorder=6, label="BPHZ")
    ax_din.set_xlim(-0.55, 3.55)
    ax_din.set_ylim(-19.5, 22.5)
    ax_din.set_xticks(x_tp)
    ax_din.set_xticklabels([lbl for _, lbl in topo_keys], fontsize=3.35)
    ax_din.set_yticks([-10, 0, 10, 20])
    ax_din.tick_params(labelsize=3.75, length=1.3, pad=0.45)
    ax_din.set_ylabel(r"$\log_{10}|\mathcal{A}|$", fontsize=3.90, labelpad=0.25)
    ax_din.set_title(r"Zimmermann forests ($\Delta$ orders, $J=12$)", fontsize=3.85, pad=1.3,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_din.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=3.10,
                  handletextpad=0.15, borderpad=0.05, labelspacing=0.04, ncol=2,
                  columnspacing=0.35, framealpha=0.92)
    ax_din.set_facecolor("white")
    ax_din.spines["top"].set_visible(False)
    ax_din.spines["right"].set_visible(False)
    ax_din.grid(True, axis="y", alpha=0.25, lw=0.35)

    clean_tag(ax_d, 0.022, 0.025, r"Sec. 5 · Lean #110, #113, #118–#120",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=4.65, bold=True, bg=True)

    ax_d.set_xlim(-1.2, 42.0)
    ax_d.set_ylim(1.0e-26, 2.0e5)
    ax_d.set_xticks([0, 10, 20, 30, 40])
    ax_d.set_yticks([1e-24, 1e-18, 1e-12, 1e-6, 1e0])
    ax_d.yaxis.set_minor_formatter(NullFormatter())
    ax_d.set_xlabel(r"Polchinski / GN scale octave $j$")
    ax_d.set_ylabel(r"Flow residual $\|R_j^{\mathrm{irr}}\|,\ |\Delta_{\mathrm{SDiff}}^{(j)}|$")
    ax_d.legend(loc="lower left", bbox_to_anchor=(0.015, 0.355), fontsize=3.65,
                handlelength=1.18, borderpad=0.14, labelspacing=0.08, framealpha=0.95)
    style_axes(ax_d, minor_x=True)
    panel_label(ax_d, "d", r"Zimmermann Forests (28.7 Ord.) & 40-Scale Polchinski", x=-0.18, y=1.06)

    # Save portable vector PDF and 260-DPI PNG preview
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig22_nonperturbative_4d_as_lattice_bphz_measure"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=260, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED: {pdf_path}")
    print(f"PREVIEW: {png_path}")


if __name__ == "__main__":
    main()
