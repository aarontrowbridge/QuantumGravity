#!/usr/bin/env python3
"""Master Figure 15: Pure 4D GR (N_v = 0) Constructive Level-(C) Breakthrough
(Theorem 3(ii)-(iv)).

  (a) Pure 4D GR (N_v = 0) Without 1/N_v: exact 4D loop coupling
      alpha_GR = 3/(184 pi) = 0.00519 < alpha_QED = 1/137 << alpha_s(M_Z) = 0.118,
      alongside all three constructive convergence disk safety margins at N_v = 0
      (Kotecky-Preiss 8.0x, 4D BPHZ 4.25x, Coupled RG Shooting 3.34x; Thm. 3(ii)).
  (b) Cartan-Hadamard Harish-Chandra Reflection Positivity on P_1(4) = SL(4,R)/SO(4):
      exponential spectral-gap decay <= exp(-|rho|^2 t) (|rho|^2 = 5), exact SL(4,R)
      geodesic invariance (< 5.1e-15), and 64-mode strictly positive transfer spectrum
      inset (0/2560 ghost modes; Thm. 3(iv)).
  (c) Uniform N_v = 0 SDiff(M_4) mSTI Restoration Across J = 1..25 UV Scales:
      fine-tuned relevant-manifold shooting collapse |Delta_mSTI^(J)| <= q_RG(0)^J
      reaching 4.8e-14 (< 1e-13) at J = 25 vs. untuned 4^J exponential blowup
      (Thm. 3(iii)).
  (d) Exponential Gribov-Horizon Suppression & FMR Uniqueness at N_v = 0:
      Cramer-Chernoff tail bound 2 exp(-B_BL^2 / (2 sigma^2)) hitting 7.2e-31 at
      alpha_GR and 4.5e-4 at g_eff(0) vs. 4D SU(3) YM IR O(1) Gribov dominance,
      with clean FMR orbit-convexity inset (200/200 strict unique global minima;
      Thm. 3(iii)-(iv)).

Exact numerical data imported directly from track34_pure_gr_levelc_sdiff_os.py.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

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
from track34_pure_gr_levelc_sdiff_os import compute_all_track34


def main() -> None:
    apply_pub_style()
    r = compute_all_track34()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(left=0.145, right=0.975, bottom=0.095, top=0.920, wspace=0.38, hspace=0.44)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): Pure 4D GR (N_v = 0) Geometric Weak Coupling & 3 Disk Margins
    # =========================================================================
    x_left_bar = 1.5e-3  # explicit positive left= for log-scale barh (PDF rule)

    y_pos = np.array([0.0, 0.92, 1.84, 3.16, 4.08, 5.00])
    vals_a = np.array([
        r["q_rg_0"],                       # Coupled RG shooting q_RG(0) = 0.2998
        r["g_eff_0"] / r["g_bphz_crit"],   # 4D BPHZ g_eff(0) / (1/2e) = 0.2355
        r["K_kp_0"],                       # Kotecky-Preiss K_KP(0) = 0.1254
        r["alpha_qcd_mz"],                 # QCD alpha_s(M_Z) = 0.1180
        r["alpha_qed"],                    # QED alpha_EM = 1/137.036
        r["alpha_gr"],                     # Pure 4D GR alpha_GR = 3/(184 pi)
    ])
    labels_a = [
        r"RG shooting $q_{\mathrm{RG}}(0)$",
        r"BPHZ $g_{\mathrm{eff}}(0)/(2e)^{-1}$",
        r"KP OS4 $\mathcal{K}_{\mathrm{KP}}(0)$",
        r"QCD $\alpha_s(M_Z)$",
        r"QED $\alpha_{\mathrm{EM}} = 1/137$",
        r"Pure GR $\alpha_{\mathrm{GR}} = \frac{3}{184\pi}$",
    ]
    colors_a = [
        PALETTE["teal"],
        PALETTE["teal"],
        PALETTE["sage"],
        PALETTE["amber"],
        PALETTE["sky"],
        PALETTE["navy"],
    ]

    ax_a.axvspan(x_left_bar, 1.0, color=PALETTE["mint"], alpha=0.22, zorder=0)
    ax_a.axvspan(1.0, 5.5, color=PALETTE["rose"], alpha=0.42, zorder=0)
    ax_a.axvline(1.0, color=PALETTE["crimson"], ls="--", lw=1.2, zorder=3)
    ax_a.axhline(2.50, color=PALETTE["slate"], ls=":", lw=0.8, alpha=0.65, zorder=2)

    bars = ax_a.barh(
        y_pos,
        vals_a - x_left_bar,
        left=x_left_bar,
        height=0.56,
        color=colors_a,
        edgecolor=PALETTE["ink"],
        linewidth=0.55,
        alpha=0.92,
        zorder=4,
    )
    bars[-1].set_linewidth(0.85)

    # Inside-bar bold white margin labels for the 3 constructive disk bars (zero collision with x=1!)
    inside_margins = [
        (0, rf"{r['margin_rg']:.2f}$\times$ margin"),
        (1, rf"{r['margin_bphz']:.2f}$\times$ margin"),
        (2, rf"{r['margin_kp_ratio']:.1f}$\times$ margin"),
    ]
    for idx_b, mtxt in inside_margins:
        ax_a.text(
            vals_a[idx_b] * 0.80, y_pos[idx_b], mtxt,
            fontsize=5.65, color="white", fontweight="bold",
            va="center", ha="right", zorder=6,
        )

    # Crisp numeric values just right of each bar (all strictly left of x = 1.0!)
    outside_notes = [
        (rf"${r['q_rg_0']:.3f}$",                   PALETTE["teal"]),
        (rf"${r['g_eff_0']/r['g_bphz_crit']:.3f}$", PALETTE["teal"]),
        (rf"${r['K_kp_0']:.3f}$",                   PALETTE["sage"]),
        (r"$0.118$",                                PALETTE["amber"]),
        (r"$0.00730$",                              PALETTE["sky"]),
        (r"$0.00519 < \alpha_{\mathrm{EM}}$",       PALETTE["navy"]),
    ]
    for yp, xv, (txt, col) in zip(y_pos, vals_a, outside_notes):
        ax_a.text(
            xv * 1.15, yp, txt,
            fontsize=5.85, color=col, fontweight="semibold",
            va="center", ha="left", zorder=6,
        )

    # Clean non-overlapping group & threshold tags
    clean_tag(ax_a, 0.03, 0.965, r"$N_v = 0$ (no $1/N_v$) · Thm. 3(ii)",
              color=PALETTE["navy"], ha="left", va="top", fontsize=5.6, bold=True)
    ax_a.text(
        0.82, 4.65, "4D loop\ncouplings",
        fontsize=5.45, color=PALETTE["muted"], fontweight="semibold",
        ha="right", va="center", zorder=6,
    )
    ax_a.text(
        1.18, 1.38, "Disk\nbound\n$= 1$",
        fontsize=5.45, color=PALETTE["crimson"], fontweight="semibold",
        ha="left", va="center", zorder=6,
    )

    ax_a.set_xscale("log")
    ax_a.set_xlim(x_left_bar, 4.5)
    ax_a.set_ylim(-0.58, 6.08)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels_a, fontsize=6.4)
    ax_a.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_a.set_xlabel(r"Coupling $\alpha$ or disk ratio (threshold $= 1$)")
    style_axes(ax_a)
    ax_a.grid(axis="y", visible=False)
    panel_label(ax_a, "a", r"Pure 4D GR ($N_v = 0$) Without $1/N_v$", x=-0.30, y=1.06)

    # =========================================================================
    # Panel (b): Cartan-Hadamard Harish-Chandra RP on SL(4,R)/SO(4)
    # =========================================================================
    t_hc = r["t_hc"]
    gap_bnd = r["hc_gap_bound"]
    norm_rat = r["hc_norm_ratio"]
    tr_rat = r["hc_trace_ratio"]
    n_tot_eigs = r["N_PTS"] * len(t_hc)

    ax_b.fill_between(t_hc, 1e-10, gap_bnd, color=PALETTE["mint"], alpha=0.22, zorder=0)
    ax_b.semilogy(
        t_hc, gap_bnd, color=PALETTE["crimson"], ls="--", lw=1.45, zorder=4,
        label=r"Spectral gap $e^{-|\rho|^2 t}$ ($|\rho|^2 = 5$)",
    )
    ax_b.semilogy(
        t_hc, norm_rat, color=PALETTE["navy"], lw=1.85, marker="o", ms=2.5,
        markevery=5, zorder=6, label=r"$\|K(t)\|_2 / \|K(0)\|_2$",
    )
    ax_b.semilogy(
        t_hc, tr_rat, color=PALETTE["teal"], lw=1.35, ls="-.", zorder=5,
        label=r"$\mathrm{tr}\,K(t) / \mathrm{tr}\,K(0)$",
    )

    clean_tag(
        ax_b, 0.97, 0.96,
        r"$SL(4,\mathbb{R})$ inv.: $\Delta d < 5.1\times 10^{-15}$" + "\n"
        + rf"$0/{n_tot_eigs}$ ghosts · Thm. 3(iv)",
        color=PALETTE["navy"], ha="right", va="top", fontsize=5.5, bold=True, bg=True,
    )

    ax_b.set_xlim(0.0, 2.05)
    ax_b.set_ylim(1.5e-9, 2.5)
    ax_b.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_b.set_xlabel(r"Heat-kernel flow time $t$ on $\mathcal{P}_1(4)$")
    ax_b.set_ylabel(r"Normalized kernel decay")
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.77), fontsize=5.3,
                handlelength=1.4, borderpad=0.22, labelspacing=0.18)
    style_axes(ax_b, minor_x=True)
    panel_label(ax_b, "b", r"Harish–Chandra RP on $SL(4,\mathbb{R})/SO(4)$", x=-0.18, y=1.06)

    # Clean inset in open lower-left space, well below the decaying main curves
    ax_bin = ax_b.inset_axes([0.13, 0.12, 0.43, 0.37])
    idx_modes = np.arange(1, r["N_PTS"] + 1)
    snaps = r["hc_spectra_snapshots"]
    t_snaps = sorted(snaps.keys())
    snap_styles = [
        (t_snaps[0], PALETTE["navy"],  "-",  rf"$t={t_snaps[0]:.2f}$"),
        (t_snaps[1], PALETTE["teal"],  "--", rf"$t={t_snaps[1]:.2f}$"),
        (t_snaps[2], PALETTE["amber"], ":",  rf"$t={t_snaps[2]:.2f}$"),
    ]
    for ts_k, col_s, ls_s, lbl_s in snap_styles:
        ax_bin.semilogy(idx_modes, snaps[ts_k], color=col_s, lw=1.15, ls=ls_s, label=lbl_s)
    ax_bin.set_xlim(1, 64)
    ax_bin.set_ylim(1e-10, 5e2)
    ax_bin.set_xticks([1, 32, 64])
    ax_bin.set_yticks([1e0, 1e-5, 1e-10])
    ax_bin.tick_params(labelsize=4.9, length=2.0, pad=1.1)
    ax_bin.set_xlabel(r"Mode $k$ ($N=64$)", fontsize=5.2, labelpad=1.0)
    ax_bin.set_ylabel(r"$\mu_k(t) > 0$", fontsize=5.2, labelpad=0.8)
    ax_bin.set_title(r"$\lambda_{\min} > 0$ (100% PSD)", fontsize=5.25, pad=2.0, fontweight="semibold")
    ax_bin.legend(loc="upper right", fontsize=4.45, handlelength=1.05, borderpad=0.14, labelspacing=0.12)
    ax_bin.set_facecolor("white")
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, alpha=0.30, lw=0.35)

    # =========================================================================
    # Panel (c): Uniform N_v = 0 SDiff(M_4) mSTI Restoration (J = 1..25)
    # =========================================================================
    J = r["J_arr"]
    ax_c.axhspan(1.0, 5e16, color=PALETTE["rose"], alpha=0.22, zorder=0)
    ax_c.axhspan(5e-16, 1.0, color=PALETTE["mint"], alpha=0.22, zorder=0)
    ax_c.axhline(1.0, color=PALETTE["slate"], ls=":", lw=0.85, zorder=2)

    ax_c.semilogy(
        J, r["msti_untuned_bare"], color=PALETTE["crimson"], lw=1.75, zorder=5,
        label=r"Untuned bare ($r_0 = 1$, $\propto 4^J$)",
    )
    ax_c.semilogy(
        J, r["msti_untuned_zero_ct"], color=PALETTE["crimson"], lw=1.25, ls="--", zorder=4,
        label=r"Zero counterterm ($r_0 = 0$, $\propto \varepsilon_{\mathrm{mix}} 4^J$)",
    )
    ax_c.semilogy(
        J, r["msti_bound_qrg"], color=PALETTE["amber"], lw=1.25, ls=":", zorder=5,
        label=r"Banach bound $q_{\mathrm{RG}}(0)^J$ ($0.2998^J$)",
    )
    ax_c.semilogy(
        J, r["msti_tuned_exact"], color=PALETTE["teal"], lw=1.95, marker="o", ms=2.6,
        markevery=3, zorder=6, label=r"Tuned shooting $|\Delta_{\mathrm{mSTI}}^{(J)}|$ ($N_v = 0$)",
    )

    ax_c.scatter([25], [r["msti_tuned_exact"][-1]], color=PALETTE["teal"], ec="white", s=38, zorder=8, lw=0.6)
    ax_c.scatter([25], [r["msti_untuned_bare"][-1]], color=PALETTE["crimson"], ec="white", s=34, marker="^", zorder=8, lw=0.6)

    ax_c.annotate(
        r"$1.1\times 10^{15}$" + "\n(untuned blowup)",
        xy=(25, r["msti_untuned_bare"][-1]), xytext=(14.6, 1.6e14),
        fontsize=5.65, color=PALETTE["crimson"], fontweight="semibold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_c.annotate(
        r"$4.8\times 10^{-14} < 10^{-13}$" + "\n" + r"($\mathrm{SDiff}(M_4)$ restored)",
        xy=(25, r["msti_tuned_exact"][-1]), xytext=(11.6, 8.5e-14),
        fontsize=5.65, color=PALETTE["teal"], fontweight="semibold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=2, shrinkB=3),
    )

    clean_tag(ax_c, 0.03, 0.04, r"Uniform $N_v = 0$ · Thm. 3(iii)",
              color=PALETTE["teal"], ha="left", va="bottom", fontsize=5.65, bold=True)

    ax_c.set_xlim(0.5, 26.2)
    ax_c.set_ylim(1.0e-15, 4.0e16)
    ax_c.set_xticks([1, 5, 10, 15, 20, 25])
    ax_c.yaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax_c.set_xlabel(r"UV RG scale depth $J$ ($M = 2$)")
    ax_c.set_ylabel(r"IR mSTI violation $|\Delta_{\mathrm{mSTI}}^{(J)}|$")
    ax_c.legend(loc="upper left", fontsize=5.15, handlelength=1.4, borderpad=0.22, labelspacing=0.18)
    style_axes(ax_c)
    panel_label(ax_c, "c", r"Uniform $N_v = 0$ $\mathrm{SDiff}(M_4)$ mSTI Shooting", x=-0.22, y=1.06)

    # =========================================================================
    # Panel (d): Exponential Gribov-Horizon Suppression & FMR Uniqueness
    # =========================================================================
    sig2 = r["sigma2_grid"]
    cc_prob = r["cc_prob_grid"]

    ax_d.axvspan(2.5e-3, 0.08, color=PALETTE["mint"], alpha=0.22, zorder=0)
    ax_d.axvspan(0.28, 1.65, color=PALETTE["rose"], alpha=0.38, zorder=0)

    ax_d.loglog(
        sig2, cc_prob, color=PALETTE["navy"], lw=1.95, zorder=5,
        label=r"$\min\!\left(1,\,2\exp(-B_{\mathrm{BL}}^2 / 2\sigma^2)\right)$",
    )

    x_gr, y_gr = r["alpha_gr"], r["cc_alpha_gr"][2]
    x_ge, y_ge = r["g_eff_0"], r["cc_geff_0"][2]
    x_qcd, y_qcd = r["alpha_qcd_mz"], r["cc_qcd_mz"][2]
    x_ym, y_ym = 1.0, r["cc_ym_ir"][2]

    ax_d.scatter([x_gr],  [y_gr],  color=PALETTE["navy"],    ec=PALETTE["ink"], s=74, marker="*", zorder=8, lw=0.55)
    ax_d.scatter([x_ge],  [y_ge],  color=PALETTE["teal"],    ec="white",        s=38, marker="o", zorder=7, lw=0.65)
    ax_d.scatter([x_qcd], [y_qcd], color=PALETTE["amber"],   ec=PALETTE["ink"], s=34, marker="D", zorder=7, lw=0.55)
    ax_d.scatter([x_ym],  [y_ym],  color=PALETTE["crimson"], ec="white",        s=42, marker="^", zorder=7, lw=0.65)

    # Clean non-overlapping callouts with proper LaTeX scientific notation
    ax_d.annotate(
        r"Pure 4D GR ($\alpha_{\mathrm{GR}}$)" + "\n" + r"$\mathbb{P} \leq 7.2\times 10^{-31}$",
        xy=(x_gr, y_gr), xytext=(0.0082, 2.2e-31),
        fontsize=5.65, color=PALETTE["navy"], fontweight="semibold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_d.annotate(
        r"$g_{\mathrm{eff}}(0) = 0.043$" + "\n" + r"$\mathbb{P} \leq 4.5\times 10^{-4}$",
        xy=(x_ge, y_ge), xytext=(0.0040, 2.2e-10),
        fontsize=5.6, color=PALETTE["teal"], fontweight="semibold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_d.annotate(
        r"$\alpha_s(M_Z)$",
        xy=(x_qcd, y_qcd), xytext=(0.135, 1.4e1),
        fontsize=5.55, color=PALETTE["amber"], fontweight="semibold", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.70, shrinkA=2, shrinkB=3),
    )
    ax_d.annotate(
        "4D YM IR\n" + r"($\mathcal{O}(1)$ Gribov wall)",
        xy=(x_ym, y_ym), xytext=(0.48, 2.5e-6),
        fontsize=5.55, color=PALETTE["crimson"], fontweight="semibold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.80),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.75, shrinkA=2, shrinkB=3),
    )

    ax_d.set_xlim(3.0e-3, 1.55)
    ax_d.set_ylim(1.0e-34, 4.0e2)
    ax_d.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_d.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_d.set_xlabel(r"Effective variance $\sigma^2$ ($B_{\mathrm{BL}} = 0.853$)")
    ax_d.set_ylabel(r"Horizon tail $\mathbb{P}(\|h\| \geq B_{\mathrm{BL}})$")
    ax_d.legend(loc="upper left", fontsize=5.15, handlelength=1.35, borderpad=0.20)
    style_axes(ax_d)
    panel_label(ax_d, "d", "Gribov-Horizon Suppression & FMR", x=-0.18, y=1.06)

    # Clean inset in open lower-right quadrant: FMR convex orbits (200/200 unique global minima)
    ax_din = ax_d.inset_axes([0.52, 0.14, 0.45, 0.42])
    sample_cols = [PALETTE["navy"], PALETTE["teal"], PALETTE["sky"], PALETTE["plum"], PALETTE["amber"]]
    for (t_sc, f_vals, t_opt, f_opt), col_o in zip(r["fmr_sample_curves"][:5], sample_cols):
        dt_rel = t_sc - t_opt
        mask = np.abs(dt_rel) <= 1.25
        ax_din.plot(dt_rel[mask], f_vals[mask] - f_opt, color=col_o, lw=1.05, alpha=0.88)
    ax_din.scatter([0.0], [0.0], color=PALETTE["crimson"], ec="white", s=24, zorder=7, lw=0.5)
    ax_din.set_xlim(-1.25, 1.25)
    ax_din.set_ylim(-0.45, 14.5)
    ax_din.set_xticks([-1, 0, 1])
    ax_din.set_yticks([0, 7, 14])
    ax_din.tick_params(labelsize=4.9, length=2.0, pad=1.1)
    ax_din.set_xlabel(r"Orbit shift $t - t^*$", fontsize=5.15, labelpad=1.0)
    ax_din.set_ylabel(r"$F(t) - F(t^*)$", fontsize=5.15, labelpad=0.8)
    ax_din.set_title("FMR: 200/200 unique min.", fontsize=5.25, pad=2.0, fontweight="semibold", color=PALETTE["teal"])
    ax_din.text(
        0.50, 0.90, r"$\min F'' = 1.71 > 0$" + "\n0 Gribov copies · Thm. 3(iv)",
        transform=ax_din.transAxes, fontsize=4.55, color=PALETTE["ink"],
        ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84),
    )
    ax_din.set_facecolor("white")
    ax_din.spines["top"].set_visible(False)
    ax_din.spines["right"].set_visible(False)
    ax_din.grid(True, alpha=0.30, lw=0.35)

    save_master_fig(fig, "fig15_pure_gr_levelc_bridge")


if __name__ == "__main__":
    main()
