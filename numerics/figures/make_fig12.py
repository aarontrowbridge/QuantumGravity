"""Master Figure 12: Level-B Constructive 4D Phase-Cell BPHZ Zimmermann Forests,
Large-Field SL(4,R)/SO(4) Faddeev–Popov Determinant Convexity, Coupled RG Shooting,
and Microscopic Sen/Cardy Black-Hole Logarithmic Entropy (Theorems 4.5 & 5.4).

Exact numerical calculations imported directly from:
  - track30_bphz_forest_fp_shooting.py (Panels a, b, c)
  - track31_sen_cardy_bh_microstates.py (Panel d)
"""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
from track30_bphz_forest_fp_shooting import compute_all_track30, S_bphz_series
from track31_sen_cardy_bh_microstates import compute_all_track31


def main():
    apply_pub_style()
    t30 = compute_all_track30()
    t31 = compute_all_track31()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.09, top=0.93, wspace=0.42, hspace=0.40)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): 4D Phase-Cell Zimmermann-Forest BPHZ Convergence (Thm. 3(iii))
    # =========================================================================
    g_crit = t30["G_BPHZ_CRIT"]  # 1 / (2 e) = 0.18394
    g_grid = np.linspace(0.0025, g_crit - 0.0022, 260)
    S_exact = S_bphz_series(g_grid, V_max=80)
    S_maj = (2.0 * np.e * g_grid) / (1.0 - 2.0 * np.e * g_grid)

    ax_a.axvspan(0.0, g_crit, color=PALETTE["mint"], alpha=0.45, zorder=0)
    ax_a.axvspan(g_crit, 0.225, color=PALETTE["rose"], alpha=0.55, zorder=0)
    ax_a.axvline(g_crit, color=PALETTE["crimson"], ls="--", lw=1.25, zorder=3)

    ax_a.semilogy(g_grid, S_maj, color=PALETTE["slate"], ls="--", lw=1.15, alpha=0.85,
                  label=r"Majorant $\frac{2e\,g_{\mathrm{eff}}}{1 - 2e\,g_{\mathrm{eff}}}$")
    ax_a.semilogy(g_grid, S_exact, color=PALETTE["navy"], lw=1.9,
                  label=r"$S_{\mathrm{BPHZ}} = \sum \frac{V^{V-2}}{V!}(2g_{\mathrm{eff}})^V$")

    fp_map = {fp["name"]: fp for fp in t30["fp_results"]}
    fp_su5 = fp_map["SU(5) GUT"]
    fp_gr = fp_map["Pure 4D GR"]
    fp_sm = fp_map["SM + Dark U(1)_D"]

    ax_a.scatter([fp_su5["g_eff"]], [fp_su5["S_bphz"]], color=PALETTE["amber"],
                 ec=PALETTE["ink"], s=42, marker="s", lw=0.6, zorder=7)
    ax_a.scatter([fp_gr["g_eff"]], [fp_gr["S_bphz"]], color=PALETTE["navy"],
                 ec="white", s=46, marker="o", lw=0.7, zorder=8)
    ax_a.scatter([fp_sm["g_eff"]], [fp_sm["S_bphz"]], color=PALETTE["teal"],
                 ec=PALETTE["ink"], s=82, marker="*", lw=0.55, zorder=9)

    ax_a.annotate(
        rf"$SU(5)$ ({fp_su5['g_eff']:.4f})",
        xy=(fp_su5["g_eff"], fp_su5["S_bphz"]), xytext=(0.052, 0.024),
        fontsize=6.3, color=PALETTE["amber"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax_a.annotate(
        rf"Pure GR ({fp_gr['g_eff']:.4f})",
        xy=(fp_gr["g_eff"], fp_gr["S_bphz"]), xytext=(0.010, 0.65),
        fontsize=6.3, color=PALETTE["navy"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax_a.annotate(
        rf"SM+$U(1)_D$" + "\n" + rf"({fp_sm['g_eff']:.4f})",
        xy=(fp_sm["g_eff"], fp_sm["S_bphz"]), xytext=(0.116, 0.044),
        ha="center", fontsize=6.3, color=PALETTE["teal"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.8, shrinkA=2, shrinkB=4),
    )

    ax_a.text(g_crit - 0.004, 1.35, r"$\frac{1}{2e}=0.184$",
              ha="right", va="center", fontsize=6.4, color=PALETTE["crimson"], fontweight="semibold")
    clean_tag(ax_a, 0.03, 0.94, r"Gap sum $\sum_{\Delta j \geq 1} 2^{-\Delta j} = 1$",
              color=PALETTE["slate"], ha="left", va="top", fontsize=6.1, bg=True)

    ax_a.set_xlim(0.0, 0.215)
    ax_a.set_ylim(1.4e-2, 2.5e1)
    ax_a.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax_a.set_xlabel(r"Effective multi-scale coupling $g_{\mathrm{eff}}$")
    ax_a.set_ylabel(r"BPHZ forest sum $S_{\mathrm{BPHZ}}(g_{\mathrm{eff}})$")
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.85), fontsize=5.95,
                handlelength=1.4, borderpad=0.25)
    style_axes(ax_a, minor_x=True)
    panel_label(ax_a, "a", r"4D BPHZ Forest Disk (Thm. 3(iii))", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (b): SL(4,R)/SO(4) FP Determinant & Gribov Convexity (Thm. 4.5(ii))
    # =========================================================================
    ks = t30["kappa_scan"]

    ax_b.axhspan(-2.1, 0.0, color=PALETTE["rose"], alpha=0.58, zorder=0)
    ax_b.axhline(0.0, color=PALETTE["ink"], lw=0.95, zorder=2)

    # Exponential unimodular 5-95% band + median + T^4 L=4 lattice + exact upper/lower bounds
    ax_b.fill_between(ks, t30["exp_det_p05"], t30["exp_det_p95"],
                      color=PALETTE["teal"], alpha=0.16, zorder=1)
    ax_b.plot(ks, t30["exp_ub_med"], color=PALETTE["slate"], ls=":", lw=1.25, zorder=4,
              label=r"Bound $e^{\pm C_{\mathrm{FP}}\kappa\|h\|}$ (med.)")
    ax_b.plot(ks, np.exp(-ks * t30["op_norms_med"]), color=PALETTE["slate"], ls=":", lw=1.15, zorder=4)
    ax_b.plot(ks, t30["exp_det_med"], color=PALETTE["navy"], lw=1.9, zorder=5,
              label=r"Exp. $e^{\kappa h}$: med. (5–95%)")
    ax_b.plot(ks, t30["t4_exp_permode_det"], color=PALETTE["teal"], ls="--", lw=1.4, zorder=6,
              label=r"$T^4$ ($4^4$) per-mode $\det^{1/255}$")

    # Linear split Gribov sign collapse (5-95% band + minimum plunging < 0)
    ax_b.fill_between(ks, t30["lin_det_p05"], t30["lin_det_p95"],
                      color=PALETTE["crimson"], alpha=0.12, zorder=1)
    ax_b.plot(ks, t30["lin_det_min"], color=PALETTE["crimson"], ls="-.", lw=1.5, zorder=5,
              label=r"Linear $I+\kappa h$: min $\det$ ($10^4$)")

    # Mark linear-split T^4 first zero-crossing at kappa = 1.15
    ax_b.scatter([1.15], [0.0], color=PALETTE["crimson"], ec="white", s=34, zorder=7, lw=0.6)
    ax_b.annotate(
        r"$T^4$ Gribov zero ($\kappa = 1.15$)",
        xy=(1.15, 0.0), xytext=(0.12, -0.82),
        fontsize=6.05, color=PALETTE["crimson"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8, shrinkA=2, shrinkB=3),
    )

    clean_tag(ax_b, 0.03, 0.56,
              r"$\Omega$ convex: 100%" + "\n(2,000/2,000 pairs)\nExp. sign flips: 0%",
              color=PALETTE["teal"], ha="left", va="center", fontsize=6.0, bold=True, bg=True)
    clean_tag(ax_b, 0.03, 0.05, r"Linear sign collapse ($\det \leq 0$)",
              color=PALETTE["crimson"], ha="left", va="bottom", fontsize=6.0, bold=True)

    ax_b.set_xlim(0.05, 1.82)
    ax_b.set_ylim(-2.05, 7.1)
    ax_b.set_xlabel(r"Gravitational amplitude $\kappa$")
    ax_b.set_ylabel(r"Normalized FP $\det(M_{\mathrm{FP}}[h]/M_{\mathrm{FP}}[0])$")
    ax_b.legend(loc="upper left", fontsize=5.8, handlelength=1.45, borderpad=0.25)
    style_axes(ax_b, minor_x=True, minor_y=True)
    panel_label(ax_b, "b", r"FP Determinant & Gribov Convexity (Thm. 3(ii))", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (c): Coupled Relevant-Shooting + Irrelevant-Contraction RG Flow
    # =========================================================================
    Nv = t30["Nv_arr"]
    nv_crit = t30["Nv_crit_bphz_int"]  # 3

    ax_c.set_xscale("symlog", linthresh=2.0, linscale=0.65)
    ax_c.axhspan(0.15, 1.0, color=PALETTE["mint"], alpha=0.40, zorder=0)
    ax_c.axhline(1.0, color=PALETTE["teal"], ls="--", lw=1.2, zorder=2)
    ax_c.axhline(0.25, color=PALETTE["slate"], ls=":", lw=1.1, zorder=2)

    ax_c.plot(Nv, t30["q_rg_bare"], color=PALETTE["navy"], lw=1.9, zorder=5,
              label=r"Bare $q_{\mathrm{RG}}(N_v) = L_{\mathrm{irr}} + \varepsilon_{\mathrm{mix}}$")
    ax_c.plot(Nv, t30["q_rel_bare"], color=PALETTE["amber"], ls="--", lw=1.4, zorder=4,
              label=r"Shooting $M^{-2} + \varepsilon_{\mathrm{mix}}$")
    ax_c.plot(Nv, t30["q_rg_dressed"], color=PALETTE["teal"], lw=1.85, zorder=5,
              label=r"Dressed $q_{\mathrm{RG}}^{\mathrm{eff}}(N_v) \leq 0.30$")

    # Highlight benchmarks: N_v,crit = 3, SM+U(1)_D (N_v = 13), Pure GR dressed (N_v = 0)
    ax_c.scatter([nv_crit], [t30["q_rg_bare"][nv_crit]], color=PALETTE["crimson"],
                 ec="white", s=44, marker="D", lw=0.65, zorder=7)
    ax_c.scatter([13], [t30["q_rg_bare"][13]], color=PALETTE["plum"],
                 ec=PALETTE["ink"], s=74, marker="*", lw=0.55, zorder=8)
    ax_c.scatter([0], [t30["q_rg_dressed"][0]], color=PALETTE["teal"],
                 ec="white", s=42, marker="o", lw=0.65, zorder=7)

    ax_c.annotate(
        rf"$N_{{v,\mathrm{{crit}}}}^{{\mathrm{{BPHZ}}}} = {nv_crit}$" + "\n" + rf"($q_{{\mathrm{{RG}}}} = {t30['q_rg_bare'][nv_crit]:.3f}$)",
        xy=(nv_crit, t30["q_rg_bare"][nv_crit]), xytext=(0.08, 0.67),
        fontsize=6.15, color=PALETTE["crimson"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax_c.annotate(
        rf"SM+$U(1)_D$ ($N_v=13$)" + "\n" + rf"$q_{{\mathrm{{RG}}}} = {t30['q_rg_bare'][13]:.3f} < 1$",
        xy=(13.0, t30["q_rg_bare"][13]), xytext=(26.0, 0.78),
        fontsize=6.15, color=PALETTE["plum"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["plum"], lw=0.8, shrinkA=2, shrinkB=4),
    )
    ax_c.text(200.0, 1.03, r"Contraction $q_{\mathrm{RG}} < 1$",
              ha="right", va="bottom", fontsize=6.1, color=PALETTE["teal"], fontweight="semibold")
    ax_c.text(200.0, 0.225, r"Floor $M^{-2} = 0.25$",
              ha="right", va="top", fontsize=6.0, color=PALETTE["slate"])

    ax_c.set_xlim(-0.15, 230.0)
    ax_c.set_ylim(0.15, 1.50)
    ax_c.set_xticks([0, 1, 2, 3, 13, 50, 200])
    ax_c.set_xticklabels(["0", "1", "2", "3", "13", "50", "200"])
    ax_c.set_xlabel(r"Gauge bosons $N_v$ ($M = 2,\; c_{\mathrm{mix}} = 0.15$)")
    ax_c.set_ylabel(r"Coupled RG contraction $q_{\mathrm{RG}}(N_v)$")
    ax_c.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=5.8,
                handlelength=1.45, borderpad=0.24)
    style_axes(ax_c, minor_y=True)
    panel_label(ax_c, "c", r"Coupled Shooting–Contraction (Thm. 3(iv))", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (d): Microscopic 4D BH Logarithmic Entropy c_log (Thm. 4(iv))
    # =========================================================================
    rows_sen = t31["remnant_rows"]
    bar_labels = [
        "Pure 4D GR\n(Sen 1-loop)",
        "SM IR\n(+$\\gamma$)",
        "SM + Dark\n$U(1)_D$ (IR)",
        "UV SM +\n$U(1)_D$",
        "LQG\n(fixed $\\gamma$)",
        "LQG\n(Kaul–Maj.)",
    ]
    bar_vals = [
        rows_sen[0]["c_sen"],
        rows_sen[1]["c_sen"],
        rows_sen[2]["c_sen"],
        rows_sen[3]["c_sen"],
        -0.5,
        -1.5,
    ]
    bar_cols = [
        PALETTE["navy"],
        PALETTE["sky"],
        PALETTE["teal"],
        PALETTE["amber"],
        PALETTE["crimson"],
        PALETTE["crimson"],
    ]
    bar_alphas = [0.88, 0.86, 0.88, 0.86, 0.62, 0.88]
    y_idx = np.arange(len(bar_labels))

    ax_d.axvspan(0.0, 5.65, color=PALETTE["mint"], alpha=0.35, zorder=0)
    ax_d.axvspan(-2.3, 0.0, color=PALETTE["rose"], alpha=0.45, zorder=0)
    ax_d.axvline(0.0, color=PALETTE["ink"], lw=0.95, zorder=3)

    for i, (val, col, alp) in enumerate(zip(bar_vals, bar_cols, bar_alphas)):
        ax_d.barh(i, val, color=col, alpha=alp, edgecolor=PALETTE["ink"],
                  linewidth=0.55, height=0.56, zorder=4)

    # Overlay microcanonical SO(3)-subtracted c_log^micro on IR Sen bars (all > 0!)
    for i in range(3):
        c_mic = rows_sen[i]["c_micro"]
        ax_d.scatter([c_mic], [i], color="white", ec=PALETTE["ink"], s=28,
                     marker="D", lw=0.85, zorder=7)

    # Crisp direct value & zero-parameter remnant annotations
    for i in range(4):
        r = rows_sen[i]
        txt = rf"$+{r['c_sen']:.2f}$ ($\ell={r['ell_sen']:.2f}\,\ell_{{\mathrm{{Pl}}}},\,\dim\mathcal{{H}}\approx {r['dim_H_rem']:.0f}$)"
        ax_d.text(r["c_sen"] + 0.09, i, txt, va="center", ha="left",
                  fontsize=5.65, color=bar_cols[i], fontweight="semibold")

    ax_d.text(-0.58, 4, r"$-0.50$", va="center", ha="right",
              fontsize=6.1, color=PALETTE["crimson"], fontweight="semibold")
    ax_d.text(-1.58, 5, r"$-1.50$", va="center", ha="right",
              fontsize=6.1, color=PALETTE["crimson"], fontweight="semibold")

    clean_tag(ax_d, 0.98, 0.97, r"Herglotz $\frac{2\pi\ell^2}{G_N} > 0$",
              color=PALETTE["teal"], ha="right", va="top", fontsize=6.05, bold=True)
    clean_tag(ax_d, 0.03, 0.97, r"LQG $< 0$",
              color=PALETTE["crimson"], ha="left", va="top", fontsize=6.05, bold=True)

    leg_d = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=PALETTE["ink"], markersize=4.6,
               label=r"$SO(3)$ micro. $c_{\log}-\frac{3}{2}$"),
    ]
    ax_d.legend(handles=leg_d, loc="lower right", fontsize=5.8,
                framealpha=0.92, borderpad=0.22, handletextpad=0.3)

    ax_d.set_xlim(-2.25, 5.55)
    ax_d.set_ylim(-1.12, 5.65)
    ax_d.set_yticks(y_idx)
    ax_d.set_yticklabels(bar_labels, fontsize=6.1)
    ax_d.invert_yaxis()
    ax_d.set_xlabel(r"Logarithmic BH entropy coeff. $c_{\log}$")
    ax_d.grid(True, axis="x", which="major", alpha=0.5)
    ax_d.grid(False, axis="y")
    style_axes(ax_d, minor_x=True)
    panel_label(ax_d, "d", r"4D BH Microstates & $c_{\log}$ (Thm. 4(iv))", x=-0.26, y=1.06)

    save_master_fig(fig, "fig12_levelb_bphz_microstates")


if __name__ == "__main__":
    main()
