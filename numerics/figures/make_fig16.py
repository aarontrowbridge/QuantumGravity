#!/usr/bin/env python3
"""Master Figure 16: Black-Hole Dynamical Interiors, Kerr-Herglotz Regularity,
Exact Unitary Evaporation S-Matrix, & Remnant Pair-Production Resolution
(Theorems 4(iii)-(iv) & 6(iv), Lean #88-#90).

  (a) Inner-Horizon Mass Inflation & Herglotz Stabilization (Thm. 4(iii), Lean #88):
      Log-scale Kretschmann scalar K(v)/M_Pl^4 vs. ingoing time v/t_Pl in [20, 120]
      comparing Static-cutoff Hayward (kappa_- = 0.797, blowup to 10^41),
      Covariant 4D AS G_eff(K) (gamma = 1, K ~ v^2, 37 orders milder at v = 120),
      Quadratic UV running (gamma = 2, K ~ v), and Universal Inner-Extremal
      Herglotz core (kappa_- = 0, strictly bounded K <= 2.18 M_Pl^4).
  (b) Covariant Kerr-Herglotz Ring Regularity & High-Spin Amplification
      (Thm. 4(iii), Lean #89):
      50-digit ring approach |K(eps)| vs. ring distance eps in [10^-3, 1]
      (Classical Kerr eps^-6 -> 10^21, naive r-only G(r) ~ r^2 eps^-2 -> 5e8,
      Covariant Kerr-Herglotz Sigma^{3/2} bounded at 24/l^4 = 15.6, Strong-UV
      Sigma^2 isotropic K -> 0) with inset showing high-spin QNM sensitivity
      amplification c_f(a)/c_f(0) -> 311x and |c_lambda(a)/c_lambda(0)| -> 3,104x.
  (c) Exact Gravity-Impurity Unitary Evaporation S-Matrix & Page Curve
      (Thm. 6(iv), Lean #90):
      Exact von Neumann entropy S_rad(k) across emitted quanta k for N_BH = 10, 12
      and N_rem = 2, 3 (||U^dag U - I||_2 < 10^-14), matching exact analytical Page
      turnover (S_Page = (4/7) S_0) and terminating on the M_0-independent remnant
      floor S_rem <= N_rem ln 2, with Stelle ghost unitarity blowup 6.9e9 at t = 10.
  (d) Resolution of Remnant Pair-Production Paradox & Cold-Remnant C_V > 0
      (Thm. 4(iv), Lean #90):
      log10(Gamma_pair / Gamma_Pl) vs. E_eff / M_Pl^2 in [0.005, 0.05] for
      Pure GR (dim=97), SM IR (73), SM+U(1)_D (55), and UV SM+U(1)_D (15),
      all plunging below 10^-50 at E = 10^-2 M_Pl^2 vs. infinite-species ceiling,
      with inset showing horizon specific heat C_V(M) > 0 on M in (M_crit, 1.299 M_crit).

Exact numerical data loaded from track36_results.json, track37_results.json,
track38_results.json (with exact Ori ODE curves from track36_bh_mass_inflation_ori.py).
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
from track36_bh_mass_inflation_ori import (
    integrate_ori_hayward,
    integrate_ori_dynamical_G,
    integrate_ori_inner_extremal,
)


def C_V_from_rplus(rp: float, ell: float) -> float:
    """Exact Hayward-Herglotz horizon specific heat C_V(r_+) = dM / dT_H."""
    r2 = rp * rp
    l2 = ell * ell
    num = 2.0 * math.pi * (rp ** 6) * (r2 - 3.0 * l2)
    den = ((r2 - l2) ** 2) * (9.0 * l2 - r2)
    return num / den


def main() -> None:
    apply_pub_style()

    with open(TRACKS_DIR / "track36_results.json") as f:
        d36 = json.load(f)
    with open(TRACKS_DIR / "track37_results.json") as f:
        d37 = json.load(f)
    with open(TRACKS_DIR / "track38_results.json") as f:
        d38 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6))
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.090, top=0.920, wspace=0.33, hspace=0.43)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): Inner-Horizon Mass Inflation & Herglotz Stabilization
    # =========================================================================
    bm36 = d36["benchmark"]
    M0 = bm36["M0_MPl"]
    ell = bm36["ell_SM_lPl"]
    p_tail = int(bm36["Price_tail_p"])
    v0 = bm36["v0_tPl"]
    K_UV = bm36["K_UV_MPl4"]

    ori_hay = integrate_ori_hayward(M0, ell, p=p_tail, v0=v0, v_end=125.0, n_steps=6000)
    ori_g1 = integrate_ori_dynamical_G(M0, ell, K_UV=K_UV, gamma=1.0, p=p_tail, v0=v0, v_end=125.0)
    ori_g2 = integrate_ori_dynamical_G(M0, ell, K_UV=K_UV, gamma=2.0, p=p_tail, v0=v0, v_end=125.0)
    ori_ie = integrate_ori_inner_extremal(M0, ell, p=p_tail, v0=v0, v_end=125.0, n_steps=6000)

    # Extract smooth log10(K) curves on v in [20, 120]
    v_hay = ori_hay["v"]
    m_hay = v_hay <= 120.0
    K_hay_log10 = ori_hay["log10_K"][m_hay]
    K_hay = 10.0 ** K_hay_log10

    v_g1 = ori_g1["v"]
    m_g1 = v_g1 <= 120.0
    v_g2 = ori_g2["v"]
    m_g2 = v_g2 <= 120.0
    v_ie = ori_ie["v"]
    m_ie = v_ie <= 120.0

    # Shaded UV-safe sub-Planckian band K <= K_UV
    ax_a.axhspan(3.0e-4, K_UV, color=PALETTE["mint"], alpha=0.30, zorder=0)
    ax_a.axhline(K_UV, color=PALETTE["slate"], ls=":", lw=0.85, alpha=0.8, zorder=1)

    ax_a.semilogy(
        v_hay[m_hay], K_hay, color=PALETTE["crimson"], lw=1.85, zorder=5,
        label=r"Static Hayward ($\kappa_- = 0.797$, $e^{2\kappa_- v}$)",
    )
    ax_a.semilogy(
        v_g1[m_g1], ori_g1["K"][m_g1], color=PALETTE["amber"], lw=1.75, ls="--", zorder=5,
        label=r"4D AS $G_{\mathrm{eff}}(K)$ ($\gamma = 1$, $K \propto v^2$)",
    )
    ax_a.semilogy(
        v_g2[m_g2], ori_g2["K"][m_g2], color=PALETTE["sky"], lw=1.55, ls="-.", zorder=4,
        label=r"Quadratic UV ($\gamma = 2$, $K \propto v$)",
    )
    ax_a.semilogy(
        v_ie[m_ie], ori_ie["K"][m_ie], color=PALETTE["teal"], lw=2.05, zorder=6,
        label=r"Inner-extremal ($\kappa_- = 0$, $K \leq 2.18$)",
    )

    # Exact JSON endpoint markers at v = 120
    K_stat_120 = 10.0 ** d36["model_a_static_hayward"]["log10_K_at_v120"]
    K_g1_120 = d36["model_c_dynamical_G_K"]["gamma1_4D_AS"]["K_at_v120"]
    K_ie_max = d36["model_b2_universal_inner_extremal"]["K_max_MPl4"]

    ax_a.scatter([120.0], [K_stat_120], color=PALETTE["crimson"], ec="white", s=26, zorder=8, lw=0.5)
    ax_a.scatter([120.0], [K_g1_120], color=PALETTE["amber"], ec="white", s=24, zorder=8, lw=0.5)
    ax_a.scatter([120.0], [K_ie_max], color=PALETTE["teal"], ec="white", s=26, zorder=8, lw=0.5)

    # Double-headed suppression span at v = 117
    ax_a.annotate(
        "", xy=(117.0, K_g1_120 * 18.0), xytext=(117.0, K_stat_120 * 0.08),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["ink"], lw=0.85),
        zorder=7,
    )
    ax_a.text(
        114.2, 1e22, r"$-37.3$" + "\ndecades\nat $v=120$",
        fontsize=5.55, color=PALETTE["ink"], fontweight="semibold",
        ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.84),
        zorder=7,
    )

    ax_a.text(
        22.5, K_UV * 12.0, r"$K_{\mathrm{UV}} = 24/\ell^4 = 15.6$",
        fontsize=5.2, color=PALETTE["slate"], ha="left", va="bottom",
    )
    ax_a.annotate(
        r"$K \leq 2.18\,M_{\mathrm{Pl}}^4$ ($\forall v$)",
        xy=(88.0, K_ie_max), xytext=(54.0, 2.5e-2),
        fontsize=5.4, color=PALETTE["teal"], fontweight="semibold",
        ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=2, shrinkB=2),
        zorder=7,
    )

    clean_tag(ax_a, 0.03, 0.96, r"Thm. 4(iii) · Lean #88",
              color=PALETTE["navy"], ha="left", va="top", fontsize=5.6, bold=True)

    ax_a.set_xlim(20.0, 124.0)
    ax_a.set_ylim(3.0e-4, 3.0e44)
    ax_a.set_yticks([1e0, 1e10, 1e20, 1e30, 1e40])
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel(r"Ingoing null time $v / t_{\mathrm{Pl}}$")
    ax_a.set_ylabel(r"Kretschmann scalar $K(v) / M_{\mathrm{Pl}}^4$")
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), fontsize=5.1,
                handlelength=1.4, borderpad=0.22, labelspacing=0.18)
    style_axes(ax_a, minor_x=True)
    panel_label(ax_a, "a", "Inner-Horizon Mass Inflation & Stabilization", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (b): Covariant Kerr-Herglotz Ring Regularity & High-Spin Inset
    # =========================================================================
    pa37 = d37["part_a_ring_singularity_theorem"]
    eps = np.array(pa37["eps_list"], dtype=float)
    rm = pa37["ring_models"]

    K_kerr = np.abs(np.array(rm["classical_kerr"]["K_equator_vs_eps"], dtype=float))
    K_naive = np.abs(np.array(rm["naive_r2"]["K_equator_vs_eps"], dtype=float))
    K_cov_as = np.abs(np.array(rm["cov_kerr_herglotz_AS"]["K_equator_vs_eps"], dtype=float))
    K_cov_s2 = np.abs(np.array(rm["cov_kerr_herglotz_sig2"]["K_equator_vs_eps"], dtype=float))

    ax_b.axhline(K_UV, color=PALETTE["navy"], ls=":", lw=0.85, alpha=0.70, zorder=1)
    ax_b.loglog(
        eps, K_kerr, color=PALETTE["crimson"], lw=1.75, marker="^", ms=3.5, zorder=5,
        label=r"Classical Kerr ($\epsilon^{-6} \to 10^{21}$)",
    )
    ax_b.loglog(
        eps, K_naive, color=PALETTE["amber"], lw=1.60, ls="--", marker="s", ms=3.2, zorder=5,
        label=r"Naive $G(r) \propto r^2$ ($\epsilon^{-2} \to 5\times 10^8$)",
    )
    ax_b.loglog(
        eps, K_cov_as, color=PALETTE["navy"], lw=1.90, marker="o", ms=3.5, zorder=6,
        label=r"Cov. Kerr–Herglotz $\Sigma^{3/2}$ ($\leq 15.6$)",
    )
    ax_b.loglog(
        eps, K_cov_s2, color=PALETTE["teal"], lw=1.65, ls="-.", marker="D", ms=3.0, zorder=5,
        label=r"Strong-UV $\Sigma^2$ ($K \to 0$ isotropic)",
    )

    ax_b.text(
        1.25e-3, 1.35e2, r"$24/\ell^4 = 15.6$",
        fontsize=5.35, color=PALETTE["navy"], fontweight="semibold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.80),
    )

    clean_tag(ax_b, 0.03, 0.27, r"50-digit check" + "\n" + r"Thm. 4(iii) · Lean #89",
              color=PALETTE["navy"], ha="left", va="center", fontsize=5.15, bold=True, bg=True)

    ax_b.set_xlim(7.5e-4, 1.35)
    ax_b.set_ylim(1.0e-10, 5.0e23)
    ax_b.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_b.set_yticks([1e-10, 1e-5, 1e0, 1e5, 1e10, 1e15, 1e20])
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.set_xlabel(r"Ring distance $\epsilon = \sqrt{r^2 + a^2\cos^2\theta}$")
    ax_b.set_ylabel(r"Kretschmann magnitude $|K(\epsilon)|$")
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=4.75,
                handlelength=1.35, borderpad=0.18, labelspacing=0.14)
    style_axes(ax_b)
    panel_label(ax_b, "b", "Kerr–Herglotz Ring Regularity & Spin Boost", x=-0.18, y=1.06)

    # Clean inset in open upper-right quadrant: High-spin QNM sensitivity boost
    qnm_tbl = d37["part_c_eht_shadows_and_high_spin_qnms"]["qnm_and_shadow_spin_table"]
    a_arr = np.array([row["a_over_M"] for row in qnm_tbl], dtype=float)
    cf_arr = np.array([row["c_f_Omega_shift_coeff"] for row in qnm_tbl], dtype=float)
    cl_arr = np.abs(np.array([row["c_lam_Lyapunov_shift_coeff"] for row in qnm_tbl], dtype=float))
    cf_amp = cf_arr / cf_arr[0]
    cl_amp = cl_arr / cl_arr[0]

    # Subtle opaque white backing patch so inset tick/axis labels never collide with main curves
    from matplotlib.patches import FancyBboxPatch
    inset_bg = FancyBboxPatch(
        (0.41, 0.48), 0.585, 0.515,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        transform=ax_b.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_b.add_patch(inset_bg)

    ax_bin = ax_b.inset_axes([0.52, 0.58, 0.45, 0.36])
    ax_bin.set_zorder(9)
    ax_bin.semilogy(a_arr, cl_amp, color=PALETTE["crimson"], lw=1.35, marker="s", ms=2.2,
                    label=r"$|c_\lambda(a)/c_\lambda(0)|$")
    ax_bin.semilogy(a_arr, cf_amp, color=PALETTE["navy"], lw=1.35, marker="o", ms=2.2,
                    label=r"$c_f(a)/c_f(0)$")
    ax_bin.annotate(
        r"$3{,}104\times$", xy=(a_arr[-1], cl_amp[-1]), xytext=(0.56, 1.8e3),
        fontsize=4.9, color=PALETTE["crimson"], fontweight="bold", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.65, shrinkA=1, shrinkB=2),
    )
    ax_bin.annotate(
        r"$311\times$", xy=(a_arr[-1], cf_amp[-1]), xytext=(0.64, 1.1e2),
        fontsize=4.9, color=PALETTE["navy"], fontweight="bold", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.65, shrinkA=1, shrinkB=2),
    )
    ax_bin.set_xlim(-0.03, 1.05)
    ax_bin.set_ylim(0.7, 9.0e3)
    ax_bin.set_xticks([0.0, 0.5, 1.0])
    ax_bin.set_yticks([1e0, 1e1, 1e2, 1e3])
    ax_bin.yaxis.set_minor_formatter(NullFormatter())
    ax_bin.tick_params(labelsize=4.75, length=1.8, pad=0.9)
    ax_bin.set_xlabel(r"Spin $a/M$", fontsize=4.95, labelpad=0.6)
    ax_bin.set_ylabel("Boost factor", fontsize=4.95, labelpad=0.6)
    ax_bin.set_title("High-spin QNM boost", fontsize=5.05, pad=1.5, fontweight="semibold")
    ax_bin.legend(loc="upper left", fontsize=4.25, handlelength=1.0, borderpad=0.12, labelspacing=0.10)
    ax_bin.set_facecolor("white")
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, alpha=0.30, lw=0.35)

    # =========================================================================
    # Panel (c): Exact Gravity-Impurity Unitary Evaporation S-Matrix & Page Curve
    # =========================================================================
    circ = d38["part1_unitary_evaporation_circuits"]
    stelle = d38["part1_herglotz_pseudomode_dilation"]["Stelle_Ghost_Contrast"]
    stelle_t10 = stelle["unitarity_violation_fro"]["t_10"]

    c_specs = [
        ("N12_rem2", PALETTE["navy"],  "-",  "o", r"$N_{\mathrm{BH}}=12,\,N_{\mathrm{rem}}=2$"),
        ("N12_rem3", PALETTE["plum"],  "-",  "s", r"$N_{\mathrm{BH}}=12,\,N_{\mathrm{rem}}=3$"),
        ("N10_rem2", PALETTE["teal"],  "--", "^", r"$N_{\mathrm{BH}}=10,\,N_{\mathrm{rem}}=2$"),
        ("N10_rem3", PALETTE["amber"], "--", "D", r"$N_{\mathrm{BH}}=10,\,N_{\mathrm{rem}}=3$"),
    ]

    # Exact analytical Page curves as faint dotted reference underneath
    for key in ("N12_rem2", "N10_rem2"):
        cd = circ[key]
        ax_c.plot(cd["steps"], cd["S_page_exact"], color=PALETTE["slate"], ls=":", lw=1.05, alpha=0.75, zorder=2)

    for key, col, ls, mk, lbl in c_specs:
        cd = circ[key]
        st = np.array(cd["steps"], dtype=float)
        sm = np.array(cd["S_rad_mean"], dtype=float)
        sd = np.array(cd["S_rad_std"], dtype=float)
        ax_c.plot(st, sm, color=col, ls=ls, lw=1.65, marker=mk, ms=2.8, zorder=5, label=lbl)
        ax_c.fill_between(st, sm - sd, sm + sd, color=col, alpha=0.14, zorder=3)

    # Remnant entropy ceilings N_rem * ln 2
    s_rem2 = 2.0 * math.log(2.0)
    s_rem3 = 3.0 * math.log(2.0)
    ax_c.axhline(s_rem2, color=PALETTE["teal"], ls=":", lw=0.95, alpha=0.80, zorder=2)
    ax_c.axhline(s_rem3, color=PALETTE["plum"], ls=":", lw=0.95, alpha=0.80, zorder=2)

    ax_c.text(13.15, s_rem2 - 0.14, r"$2\ln 2$ floor", fontsize=5.15, color=PALETTE["teal"],
              fontweight="semibold", ha="right", va="top")
    ax_c.text(13.15, s_rem3 + 0.11, r"$3\ln 2$ floor", fontsize=5.15, color=PALETTE["plum"],
              fontweight="semibold", ha="right", va="bottom")

    # Mark exact Page turnover
    ax_c.annotate(
        r"Exact Page turnover" + "\n" + r"($S_{\mathrm{Page}} = (4/7)\,S_0$)",
        xy=(6.0, circ["N12_rem2"]["S_peak_mean"]), xytext=(0.45, 3.85),
        fontsize=5.2, color=PALETTE["navy"], fontweight="semibold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=7,
    )

    # Clean callout for exact unitarity + Stelle ghost blowup
    ax_c.text(
        0.54, 0.05,
        r"$\|U^\dagger U - I\|_2 < 10^{-14}$" + "\n"
        + rf"Stelle ghost ($t=10$): ${stelle_t10/1e9:.1f}\times 10^9$",
        transform=ax_c.transAxes, fontsize=5.05, color=PALETTE["crimson"],
        fontweight="semibold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["rose"], edgecolor=PALETTE["crimson"],
                  lw=0.55, alpha=0.90),
        zorder=7,
    )

    clean_tag(ax_c, 0.97, 0.96, r"Thm. 6(iv) · Lean #90",
              color=PALETTE["navy"], ha="right", va="top", fontsize=5.45, bold=True)

    ax_c.set_xlim(-0.2, 13.4)
    ax_c.set_ylim(-0.12, 4.55)
    ax_c.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax_c.set_xlabel(r"Emitted Hawking quanta $k$ (quenched at $N_{\mathrm{BH}} - N_{\mathrm{rem}}$)")
    ax_c.set_ylabel(r"Radiation entropy $S_{\mathrm{rad}}(k)$ (nats)")
    ax_c.legend(loc="upper right", bbox_to_anchor=(0.99, 0.89), fontsize=4.85,
                handlelength=1.35, borderpad=0.20, labelspacing=0.16)
    style_axes(ax_c, minor_x=True, minor_y=True)
    panel_label(ax_c, "c", "Exact Unitary Evaporation S-Matrix & Page Curve", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (d): Remnant Pair-Production Paradox Resolution & Cold-Remnant C_V > 0
    # =========================================================================
    p2_mods = d38["part2_macroscopic_page_and_pair_production"]["models"]
    E_grid = np.linspace(0.005, 0.050, 300)

    p2_specs = [
        ("Pure_4D_GR",     PALETTE["navy"],  "-",  r"Pure GR ($\dim = 97$)"),
        ("SM_IR_photon",   PALETTE["sky"],   "-.", r"SM IR ($\dim = 73$)"),
        ("SM_plus_U1D_IR", PALETTE["teal"],  "-",  r"SM+$U(1)_D$ ($\dim = 55$)"),
        ("UV_SM_plus_U1D", PALETTE["amber"], "--", r"UV SM+$U(1)_D$ ($\dim = 15$)"),
    ]

    # Classic infinite-species remnant instability ceiling at top
    ax_d.axhspan(0.0, 22.0, color=PALETTE["rose"], alpha=0.65, zorder=0)
    ax_d.axhline(0.0, color=PALETTE["crimson"], ls="-", lw=1.05, zorder=3)
    ax_d.text(
        0.0275, 10.5,
        r"Classic trapping remnants: $\dim\mathcal{H}_{\mathrm{rem}}=\infty \Rightarrow \Gamma_{\mathrm{pair}}=\infty$",
        fontsize=5.0, color=PALETTE["crimson"], fontweight="bold", ha="center", va="center", zorder=6,
    )

    for mkey, col, ls, lbl in p2_specs:
        mv = p2_mods[mkey]
        log10_g = (mv["S_rem"] - math.pi * (mv["M_crit"] ** 2) / E_grid) / math.log(10.0)
        ax_d.plot(E_grid, log10_g, color=col, ls=ls, lw=1.70, zorder=5, label=lbl)

    # Benchmark guides at E = 0.01 and Gamma = 10^-50
    ax_d.axvline(0.010, color=PALETTE["slate"], ls=":", lw=0.85, alpha=0.75, zorder=2)
    ax_d.axhline(-50.0, color=PALETTE["slate"], ls=":", lw=0.85, alpha=0.75, zorder=2)
    ax_d.scatter([0.010], [-50.02], color=PALETTE["amber"], ec=PALETTE["ink"], s=22, zorder=7, lw=0.5)
    ax_d.annotate(
        r"$< 10^{-50}$ at $E=10^{-2}$",
        xy=(0.010, -50.02), xytext=(0.022, -40.0),
        fontsize=5.0, color=PALETTE["ink"], fontweight="semibold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=0.65, shrinkA=2, shrinkB=3),
        zorder=7,
    )

    clean_tag(ax_d, 0.03, 0.04, r"Thm. 4(iv) · Lean #90",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=5.35, bold=True, bg=True)

    ax_d.set_xlim(0.005, 0.0505)
    ax_d.set_ylim(-168.0, 22.0)
    ax_d.set_xticks([0.005, 0.01, 0.02, 0.03, 0.04, 0.05])
    ax_d.set_xticklabels(["0.005", "0.01", "0.02", "0.03", "0.04", "0.05"])
    ax_d.set_yticks([0, -50, -100, -150])
    ax_d.set_xlabel(r"Background field $E_{\mathrm{eff}} / M_{\mathrm{Pl}}^2$")
    ax_d.set_ylabel(r"$\log_{10}(\Gamma_{\mathrm{pair}} / \Gamma_{\mathrm{Pl}})$")
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=4.65,
                handlelength=1.25, borderpad=0.16, labelspacing=0.13)
    style_axes(ax_d, minor_y=True)
    panel_label(ax_d, "d", r"Pair-Production Resolution & Cold $C_V > 0$", x=-0.18, y=1.06)

    # Clean inset in open lower-right quadrant: Cold-remnant specific heat C_V(M) > 0
    m_sm = d38["part3_microstates_laplace_and_specific_heat"]["SM_plus_U1D_IR"]
    ell_s = m_sm["ell_Sen"]
    M_crit_s = m_sm["M_crit"]
    M_turn_ratio = m_sm["M_turn_over_M_crit"]  # 3 sqrt(3) / 4 = 1.299038...

    r_c = math.sqrt(3.0) * ell_s
    r_t = 3.0 * ell_s
    r1 = np.linspace(r_c * 1.0005, r_t * 0.985, 300)
    M1 = 0.5 * (r1 ** 3) / (r1 ** 2 - ell_s ** 2)
    CV1 = np.array([C_V_from_rplus(float(r), ell_s) for r in r1])

    r2 = np.linspace(r_t * 1.015, 6.0 * ell_s, 300)
    M2 = 0.5 * (r2 ** 3) / (r2 ** 2 - ell_s ** 2)
    CV2 = np.array([C_V_from_rplus(float(r), ell_s) for r in r2])

    ax_din = ax_d.inset_axes([0.46, 0.13, 0.51, 0.43])
    ax_din.axvspan(1.0, M_turn_ratio, color=PALETTE["mint"], alpha=0.45, zorder=0)
    ax_din.axvspan(M_turn_ratio, 2.2, color=PALETTE["rose"], alpha=0.22, zorder=0)
    ax_din.axhline(0.0, color=PALETTE["slate"], lw=0.65, zorder=1)
    ax_din.axvline(M_turn_ratio, color=PALETTE["plum"], ls="--", lw=0.95, zorder=3)

    ax_din.plot(M1 / M_crit_s, CV1, color=PALETTE["teal"], lw=1.45, zorder=5)
    ax_din.plot(M2 / M_crit_s, CV2, color=PALETTE["crimson"], lw=1.45, zorder=5)

    ax_din.text(1.04, 118.0, r"$C_V > 0$" + "\nstable", fontsize=4.65, color=PALETTE["teal"],
                fontweight="bold", ha="left", va="top")
    ax_din.text(1.78, -28.0, r"$C_V < 0$ (unstable)", fontsize=4.55, color=PALETTE["crimson"],
                fontweight="semibold", ha="center", va="center")
    ax_din.text(M_turn_ratio + 0.04, 118.0, r"$M_{\mathrm{turn}}/M_{\mathrm{crit}} = 1.299$",
                fontsize=4.55, color=PALETTE["plum"], fontweight="semibold", ha="left", va="top")

    ax_din.set_xlim(1.0, 2.2)
    ax_din.set_ylim(-145.0, 145.0)
    ax_din.set_xticks([1.0, 1.3, 1.6, 2.0])
    ax_din.set_yticks([-100, 0, 100])
    ax_din.tick_params(labelsize=4.85, length=2.0, pad=1.0)
    ax_din.set_xlabel(r"Mass ratio $M / M_{\mathrm{crit}}$", fontsize=5.05, labelpad=0.9)
    ax_din.set_ylabel(r"$C_V(M)$", fontsize=5.05, labelpad=0.6)
    ax_din.set_title(r"Davies turning point ($C_V$ flip)", fontsize=5.15, pad=1.8, fontweight="semibold")
    ax_din.set_facecolor("white")
    ax_din.spines["top"].set_visible(False)
    ax_din.spines["right"].set_visible(False)
    ax_din.grid(True, alpha=0.28, lw=0.35)

    save_master_fig(fig, "fig16_bh_dynamics_kerr_unitarity")


if __name__ == "__main__":
    main()
