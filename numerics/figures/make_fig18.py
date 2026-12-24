#!/usr/bin/env python3
"""Master Figure 18: Nonsingular Big Bang Bounce & BKL Taming, Reheating-Calibrated
ACT DR6 Inflation & Trans-Planckian WKB Window, Built-In Dark Matter & Leptogenesis
Dichotomy, and Penrose's Weyl Curvature Hypothesis on S^4
(Tracks 42-46, Lean #94-#98).

Exact numerical data loaded from track42_results.json, track43_results.json,
track44_results.json, track45_results.json, track46_results.json (pure numpy + matplotlib).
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
import track42_bigbang_bkl_bgv_herglotz as t42
import track45_dark_matter_u1d_remnants_relic as t45
import track46_weyl_curvature_hypothesis_entropy as t46


def exact_as_starobinsky_ns_r(eps: float, N_efolds: float) -> tuple[float, float]:
    """Exact slow-roll (n_s, r) for f(R) = R + alpha_0 R^{2 - eps} (Track 43)."""
    p = (2.0 - eps) / (1.0 - eps)
    delta = eps / (1.0 - eps)

    def eps_V(x: float) -> float:
        return (1.0 / 3.0) * (delta + p * x / (1.0 - x)) ** 2

    def eta_V(x: float) -> float:
        t = delta + p * x / (1.0 - x)
        return (2.0 / 3.0) * (t * t - p * x / ((1.0 - x) ** 2))

    target = math.sqrt(3.0) - delta
    x_end = target / (p + target)

    def N_of_x(x: float) -> float:
        if abs(delta) < 1e-10:
            return 0.75 * (1.0 / x - 1.0 / x_end + math.log(x / x_end))
        if delta + 2.0 * x <= 0.0:
            return float("inf")
        return (1.5 / delta) * (
            math.log(x_end / x)
            - (1.0 + 0.5 * delta) * math.log((delta + 2.0 * x_end) / (delta + 2.0 * x))
        )

    x_lo = max(1e-12, -0.5 * delta + 1e-12) if delta < 0 else 1e-12
    x_hi = x_end
    for _ in range(85):
        x_mid = 0.5 * (x_lo + x_hi)
        if N_of_x(x_mid) > N_efolds:
            x_lo = x_mid
        else:
            x_hi = x_mid
    x_star = 0.5 * (x_lo + x_hi)
    eV = eps_V(x_star)
    hV = eta_V(x_star)
    return 1.0 - 6.0 * eV + 2.0 * hV, 16.0 * eV


def main() -> None:
    apply_pub_style()

    with open(TRACKS_DIR / "track42_results.json") as f:
        d42 = json.load(f)
    with open(TRACKS_DIR / "track43_results.json") as f:
        d43 = json.load(f)
    with open(TRACKS_DIR / "track44_results.json") as f:
        d44 = json.load(f)
    with open(TRACKS_DIR / "track45_results.json") as f:
        d45 = json.load(f)
    with open(TRACKS_DIR / "track46_results.json") as f:
        d46 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.85))
    fig.subplots_adjust(left=0.100, right=0.978, bottom=0.085, top=0.922, wspace=0.33, hspace=0.44)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): Nonsingular Big Bang Bounce & BKL Shear Taming (Track 42)
    # =========================================================================
    cfg_sm = t42.BENCHMARKS["SM_plus_U1D"]
    sa = t42.run_scenario_a(cfg_sm)
    a_sa = np.array([r["a"] for r in sa["rows"]], dtype=float)
    om_as = np.array([r["Omega_sigma"] for r in sa["rows"]], dtype=float)
    om_gr = np.array([r["Omega_sigma_GR"] for r in sa["rows"]], dtype=float)

    b42_sm = d42["benchmarks"]["SM_plus_U1D"]
    sc_json = b42_sm["scenario_c_unimodular_herglotz_bounce"]
    om_ceil = sc_json["Omega_sigma_herg_global_ceiling"]             # 0.07245
    om_bnc_herg = sc_json["demo_bounce_herg"]["Omega_sigma_bounce"]  # 0.04587

    # Exact Herglotz bounce shear trajectory on a/a_min in [1, 10]
    a_bnc = np.geomspace(1.0, 10.0, 200)
    om_herg_curve = om_bnc_herg / (om_bnc_herg + (1.0 - om_bnc_herg) * (a_bnc ** 2))

    # Background regime shading
    ax_a.axvspan(9.0e-4, 1.0, color=PALETTE["rose"], alpha=0.20, zorder=0)
    ax_a.fill_between([1.0, 10.5], 0.0, om_ceil, color=PALETTE["mint"], alpha=0.78, zorder=1)
    ax_a.axvline(1.0, color=PALETTE["teal"], ls=":", lw=1.05, zorder=2)
    ax_a.hlines(om_ceil, 1.0, 10.5, colors=PALETTE["teal"], linestyles="--", lw=1.05, zorder=3)
    ax_a.axhline(0.5, color=PALETTE["slate"], ls=":", lw=0.75, alpha=0.65, zorder=1)

    # Main curves
    ax_a.semilogx(
        a_sa, om_as, color=PALETTE["crimson"], lw=1.85, zorder=5,
        label=r"Isotropic $G_{\mathrm{eff}}(K)$ no-go ($1-\Omega_\sigma \propto a^8$)",
    )
    ax_a.semilogx(
        a_sa, om_gr, color=PALETTE["slate"], lw=1.55, ls="--", zorder=5,
        label=r"Classical GR ($1-\Omega_\sigma \propto a^2$)",
    )
    ax_a.semilogx(
        a_bnc, om_herg_curve, color=PALETTE["teal"], lw=2.05, zorder=6,
        label=r"Herglotz bounce + Weyl ($\Omega_\sigma < 0.0725$)",
    )
    ax_a.scatter([1.0], [om_bnc_herg], color=PALETTE["teal"], ec="white", s=34, zorder=8, lw=0.6)
    ax_a.scatter([1.0e-3], [1.0], color=PALETTE["crimson"], ec="white", s=26, zorder=8, lw=0.5)

    # Direct annotations in completely open spaces
    ax_a.annotate(
        r"BKL runaway ($\Omega_\sigma \to 1$)" + "\n" + r"$K \to 2.1\times 10^{33}\,M_{\mathrm{Pl}}^4$",
        xy=(2.4e-3, 1.0), xytext=(1.5e-3, 0.82),
        fontsize=4.9, color=PALETTE["crimson"], fontweight="semibold", ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=7,
    )
    ax_a.annotate(
        r"Universal cap ($\forall\,\Sigma_0 \geq 0$):" + "\n"
        + r"$\Omega_\sigma^{\mathrm{Herg}}(0) < \frac{4-\eta_2^*}{8\pi\eta_2^*} = 0.0725$",
        xy=(4.2, om_ceil), xytext=(0.72, 0.36),
        fontsize=4.9, color=PALETTE["teal"], fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.45, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=2, shrinkB=3),
        zorder=7,
    )
    ax_a.text(
        1.14, 0.115, r"$a = a_{\min}$ bounce",
        fontsize=4.75, color=PALETTE["teal"], fontweight="semibold", ha="left", va="bottom",
    )
    ax_a.text(
        9.4, 0.525, r"BKL threshold $\Omega_\sigma = 0.5$",
        fontsize=4.60, color=PALETTE["slate"], ha="right", va="bottom",
    )

    clean_tag(ax_a, 0.98, 0.72, r"Track 42 · Lean #94",
              color=PALETTE["navy"], ha="right", va="top", fontsize=5.15, bold=True, bg=True)

    ax_a.set_xlim(9.0e-4, 10.5)
    ax_a.set_ylim(-0.04, 1.16)
    ax_a.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_a.xaxis.set_minor_formatter(NullFormatter())
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_a.set_xlabel(r"Normalized scale factor $a / a_{\min}$")
    ax_a.set_ylabel(r"Anisotropic shear fraction $\Omega_\sigma$")
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.995, 1.005), fontsize=4.50,
                handlelength=1.25, borderpad=0.16, labelspacing=0.12)
    style_axes(ax_a, minor_y=True)
    panel_label(ax_a, "a", "Nonsingular Bounce & BKL Shear Taming", x=-0.18, y=1.06)

    # Inset in completely open lower-left region (ZERO curves behind it!)
    tau_in = np.linspace(-5.0, 5.0, 300)
    a_in = (1.0 + tau_in ** 2) ** 0.25
    K_norm_in = 0.5 * (tau_in ** 4 - 2.0 * tau_in ** 2 + 2.0) / ((1.0 + tau_in ** 2) ** 4)

    inset_bg_a = FancyBboxPatch(
        (0.018, 0.035), 0.450, 0.485,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_a.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_a.add_patch(inset_bg_a)

    ax_ain = ax_a.inset_axes([0.095, 0.145, 0.355, 0.305])
    ax_ain.set_zorder(9)
    ax_ain.plot(tau_in, a_in, color=PALETTE["navy"], lw=1.35, label=r"$a(t)/a_{\min}$")
    ax_ain.plot(tau_in, K_norm_in, color=PALETTE["amber"], lw=1.30, ls="--", label=r"$K(t)/K(0) \leq 1$")
    ax_ain.axvline(0.0, color=PALETTE["teal"], ls=":", lw=0.75, alpha=0.8)
    ax_ain.set_xlim(-5.0, 5.0)
    ax_ain.set_ylim(-0.08, 3.35)
    ax_ain.set_xticks([-4, 0, 4])
    ax_ain.set_yticks([0, 1, 2, 3])
    ax_ain.tick_params(labelsize=4.45, length=1.6, pad=0.65)
    ax_ain.set_xlabel(r"Bounce time $t / t_B$", fontsize=4.65, labelpad=0.45)
    ax_ain.set_title(r"$K \leq 1023\,M_{\mathrm{Pl}}^4$, $\int H\,dt = 0$",
                     fontsize=4.55, pad=1.8, fontweight="semibold", color=PALETTE["navy"])
    ax_ain.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=4.05,
                  handlelength=1.0, borderpad=0.10, labelspacing=0.08, frameon=True, framealpha=0.90)
    ax_ain.set_facecolor("white")
    ax_ain.spines["top"].set_visible(False)
    ax_ain.spines["right"].set_visible(False)
    ax_ain.grid(True, alpha=0.25, lw=0.35)

    # =========================================================================
    # Panel (b): Reheating-Calibrated ACT DR6 Inflation & WKB Inset (Tracks 43-44)
    # =========================================================================
    ns_grid = np.linspace(0.9535, 0.9870, 260)
    r_grid = np.linspace(0.0, 0.047, 240)
    NS, RR = np.meshgrid(ns_grid, r_grid)

    # Exact 2025 P-ACT-LB-BK18 joint 68% (Delta chi2 = 2.30) & 95% (6.17) CL contours
    dchi2_act = ((NS - 0.9743) / 0.0034) ** 2 + (RR / (0.038 / 1.96)) ** 2
    ax_b.contourf(NS, RR, dchi2_act, levels=[0.0, 2.30, 6.17],
                  colors=[PALETTE["sky"], PALETTE["ice"]], alpha=0.36, zorder=1)
    ax_b.contour(NS, RR, dchi2_act, levels=[2.30, 6.17],
                 colors=[PALETTE["sky"], PALETTE["sky"]], linewidths=[1.05, 0.72],
                 linestyles=["-", "--"], zorder=2)

    # LiteBIRD / CMB-S4 5-sigma band (r >= 0.005) & BK18 upper limit (r < 0.038)
    ax_b.axhspan(0.005, 0.038, color=PALETTE["mint"], alpha=0.22, zorder=0)
    ax_b.axhline(0.005, color=PALETTE["teal"], ls=":", lw=1.05, zorder=2)
    ax_b.axhline(0.038, color=PALETTE["crimson"], ls="--", lw=0.95, alpha=0.82, zorder=2)

    # Pure R^2 Starobinsky (eps = 0) line across N_* in [48, 60]
    N_pure = np.linspace(48.0, 60.0, 60)
    ns_p0, r_p0 = zip(*[exact_as_starobinsky_ns_r(0.0, float(nn)) for nn in N_pure])
    ax_b.plot(ns_p0, r_p0, color=PALETTE["crimson"], lw=1.45, ls="--", zorder=4,
              label=r"Pure $R^2$ ($\epsilon = 0$, $N_* \in [48, 60]$)")

    # Connecting eps trajectory at N_* = 54 from eps = 0 to eps = 0.022
    eps_conn = np.linspace(0.0, 0.022, 80)
    ns_ec, r_ec = zip(*[exact_as_starobinsky_ns_r(float(ee), 54.0) for ee in eps_conn])
    ax_b.plot(ns_ec, r_ec, color=PALETTE["slate"], lw=0.95, ls=":", alpha=0.75, zorder=3)

    # Exact JSON benchmarks & full 35-point SM + U(1)_D reheating scan (eps = +0.0168)
    bm43 = d43["part2_reheating_calibration"]["benchmarks"]
    scan43 = d43["part2_reheating_calibration"]["scan_grid"]
    ns_scan = np.array([pt["n_s"] for pt in scan43], dtype=float)
    r_scan = np.array([pt["r"] for pt in scan43], dtype=float)
    order_s = np.argsort(ns_scan)

    ax_b.plot(
        ns_scan[order_s], r_scan[order_s], color=PALETTE["teal"], lw=4.2, alpha=0.35,
        solid_capstyle="round", zorder=5,
    )
    ax_b.plot(
        ns_scan[order_s], r_scan[order_s], color=PALETTE["navy"], lw=1.85, zorder=6,
        label=r"UV-AS ($\epsilon=+0.0168$, SM+$U(1)_D$)",
    )

    # Exact Pure R^2 Boltzmann reheating point (N_* = 51.2, n_s = 0.9624, -3.49 sigma)
    pt_r2 = bm43["Pure_R2_SM_Higgs_Boltz_k005"]
    ax_b.scatter([pt_r2["n_s"]], [pt_r2["r"]], color=PALETTE["crimson"], ec="white",
                 s=40, zorder=8, lw=0.65)

    # Exact UV-AS bullseye (N_dec = 12, w = 1/6: n_s = 0.9742, r = 0.00678, -0.04 sigma)
    pt_bull = bm43["UVAS_SM_U1D_Ndec12_w16_k005"]
    ax_b.scatter([pt_bull["n_s"]], [pt_bull["r"]], color=PALETTE["amber"], ec=PALETTE["ink"],
                 s=84, marker="*", zorder=9, lw=0.55,
                 label=r"Bullseye ($N_{\mathrm{dec}}=12,\,w=1/6$, $-0.04\sigma$)")

    # Clean non-overlapping annotations
    ax_b.annotate(
        r"Pure $R^2$ Boltz." + "\n" + r"$n_s=0.9624$ ($-3.49\sigma$)",
        xy=(pt_r2["n_s"], pt_r2["r"]), xytext=(0.9548, 0.0085),
        fontsize=4.75, color=PALETTE["crimson"], fontweight="bold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=8,
    )
    ax_b.annotate(
        r"UV-AS scan: $n_s \in [0.9725, 0.9753]$" + "\n"
        + r"$r \in [0.0065, 0.0072]$ ($6.5$–$7.2\sigma$ S4)",
        xy=(pt_bull["n_s"], pt_bull["r"]), xytext=(0.9858, 0.0175),
        fontsize=4.65, color=PALETTE["navy"], fontweight="semibold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=PALETTE["navy"],
                  lw=0.45, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.75, shrinkA=2, shrinkB=4),
        zorder=8,
    )

    ax_b.text(
        0.9858, 0.0392, "BK18 95% CL ($r < 0.038$)", fontsize=4.65, color=PALETTE["crimson"],
        fontweight="semibold", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.84),
        zorder=7,
    )
    ax_b.text(0.9858, 0.0055, r"LiteBIRD/S4 $5\sigma$", fontsize=4.60, color=PALETTE["teal"],
              fontweight="bold", ha="right", va="bottom")
    ax_b.text(
        0.9746, 0.0315, "P-ACT-LB-BK18\n" + r"$1\sigma,\,2\sigma$",
        fontsize=4.65, color=PALETTE["sky"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78),
        zorder=7,
    )

    clean_tag(ax_b, 0.985, 0.028, r"Tracks 43–44 · Lean #95–#96",
              color=PALETTE["navy"], ha="right", va="bottom", fontsize=4.95, bold=True, bg=True)

    ax_b.set_xlim(0.9540, 0.9866)
    ax_b.set_ylim(0.0, 0.0455)
    ax_b.set_xticks([0.955, 0.965, 0.975, 0.985])
    ax_b.set_yticks([0.0, 0.01, 0.02, 0.03, 0.04])
    ax_b.set_xlabel(r"Scalar spectral index $n_s$")
    ax_b.set_ylabel(r"Tensor-to-scalar ratio $r$")
    # Place legend in open middle-left gap cleanly between inset and Pure R^2 label!
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.008, 0.495), fontsize=4.25,
                handlelength=1.15, borderpad=0.15, labelspacing=0.11)
    style_axes(ax_b, minor_x=True, minor_y=True)
    panel_label(ax_b, "b", "ACT DR6 Reheating & Trans-Planckian WKB", x=-0.18, y=1.06)

    # Inset in upper-left quadrant: Trans-Planckian WKB Adiabaticity (Track 44)
    y_wkb = np.geomspace(0.1, 1.0e3, 300)

    def wkb_adiab(y: np.ndarray, eta2: float) -> np.ndarray:
        return 0.5 * eta2 * y / ((1.0 + y * y) ** (1.0 - 0.25 * eta2))

    inset_bg_b = FancyBboxPatch(
        (0.014, 0.515), 0.515, 0.475,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_b.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_b.add_patch(inset_bg_b)

    ax_bin = ax_b.inset_axes([0.115, 0.615, 0.395, 0.305])
    ax_bin.set_zorder(9)
    ax_bin.loglog(y_wkb, wkb_adiab(y_wkb, 2.4), color=PALETTE["crimson"], lw=1.15, ls=":",
                  label=r"$\eta_2^*=2.4$ (div.)")
    ax_bin.loglog(y_wkb, wkb_adiab(y_wkb, 2.0), color=PALETTE["amber"], lw=1.20, ls="--",
                  label=r"$\eta_2^*=2.0$ (fail)")
    ax_bin.loglog(y_wkb, wkb_adiab(y_wkb, 1.8573), color=PALETTE["teal"], lw=1.40,
                  label=r"$1.86$ (SM+$U(1)_D$)")
    ax_bin.loglog(y_wkb, wkb_adiab(y_wkb, 0.143), color=PALETTE["navy"], lw=1.25, ls="-.",
                  label=r"$0.14$ (YD)")

    # Place exact imprint pill cleanly in the wide open gap between teal (~0.5) and navy (~1e-3) on the right!
    ax_bin.text(
        0.97, 0.44,
        r"$\Delta P_\zeta/P_\zeta = 1.49\times 10^{-10}$" + "\n" + r"$|\beta_k|^2 = 5.6\times 10^{-21}$",
        transform=ax_bin.transAxes, fontsize=3.95, color=PALETTE["teal"], fontweight="bold",
        ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88),
    )

    ax_bin.set_xlim(0.1, 1.0e3)
    ax_bin.set_ylim(4.0e-5, 2.5e1)
    ax_bin.set_xticks([1e-1, 1e1, 1e3])
    ax_bin.set_yticks([1e-4, 1e-2, 1e0])
    ax_bin.xaxis.set_minor_formatter(NullFormatter())
    ax_bin.yaxis.set_minor_formatter(NullFormatter())
    ax_bin.tick_params(labelsize=4.40, length=1.6, pad=0.6)
    ax_bin.set_xlabel(r"$k_{\mathrm{phys}} / M_*$", fontsize=4.60, labelpad=0.35)
    ax_bin.set_ylabel(r"$|\Omega'/\Omega^2| / (H/M_*)$", fontsize=4.35, labelpad=0.35)
    ax_bin.set_title(r"WKB decay iff $0 < \eta_2^* < 2$", fontsize=4.55, pad=1.8, fontweight="semibold")
    ax_bin.legend(loc="lower left", fontsize=3.65, handlelength=0.88,
                  borderpad=0.08, labelspacing=0.05, frameon=True, framealpha=0.90)
    ax_bin.set_facecolor("white")
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, alpha=0.25, lw=0.35)

    # =========================================================================
    # Panel (c): Built-In Dark Matter & Leptogenesis Dichotomy (Track 45)
    # =========================================================================
    p1_45 = d45["part1_dark_u1d_vector_dm"]
    p2_45 = d45["part2_cold_planckian_bh_remnants"]

    M0_min = p2_45["M0_min_ACT_inflation_gram"]                                 # 1.30 g
    M0_bbn = p2_45["M0_BBN_cutoff_4MeV_gram"]                                   # 4.83e8 g
    M0_emd_hi = p2_45["remnant_benchmarks"]["AS_BR_SM_U1D_1p641"]["M0_eMD_max_100pct_DM_gram"]  # 1.17e6 g
    Mc_hi = p2_45["M_crit_BR_SM_U1D_MPl"]                                       # 1.641 M_Pl
    Mc_lo = p2_45["M_crit_Sen_SM_U1D_MPl"]                                      # 0.745 M_Pl

    M0_grid = np.geomspace(1.0, 2.0e9, 400)
    beta_crit = t45.pbh_beta_crit_emd(M0_grid)
    beta_rem_hi = t45.pbh_beta_rem_rd(M0_grid, Mc_hi)
    beta_rem_lo = t45.pbh_beta_rem_rd(M0_grid, Mc_lo)

    # Shaded cosmological windows
    ax_c.axvspan(M0_min, M0_emd_hi, color=PALETTE["mint"], alpha=0.42, zorder=0)
    ax_c.axvspan(M0_emd_hi, M0_bbn, color=PALETTE["sand"], alpha=0.45, zorder=0)
    ax_c.axvspan(M0_bbn, 2.2e9, color=PALETTE["rose"], alpha=0.65, zorder=0)
    ax_c.axvspan(0.8, M0_min, color=PALETTE["slate"], alpha=0.14, zorder=0)

    ax_c.axvline(M0_min, color=PALETTE["slate"], ls=":", lw=0.85, zorder=2)
    ax_c.axvline(M0_emd_hi, color=PALETTE["amber"], ls="--", lw=0.95, zorder=3)
    ax_c.axvline(M0_bbn, color=PALETTE["crimson"], ls="-.", lw=0.95, zorder=3)

    m_rd = (M0_grid >= M0_min) & (M0_grid <= M0_emd_hi)
    m_emd = (M0_grid >= M0_emd_hi) & (M0_grid <= M0_bbn)

    ax_c.fill_between(M0_grid[m_rd], beta_rem_hi[m_rd], beta_rem_lo[m_rd],
                      color=PALETTE["teal"], alpha=0.35, zorder=4)
    ax_c.loglog(M0_grid[m_rd], beta_rem_hi[m_rd], color=PALETTE["teal"], lw=1.80, zorder=5,
                label=r"$\beta_{\mathrm{rem}}(M_0)$ ($100\%$ DM, $M_{\mathrm{crit}} \in [0.75,1.64]\,M_{\mathrm{Pl}}$)")
    ax_c.loglog(M0_grid[m_rd], beta_rem_lo[m_rd], color=PALETTE["teal"], lw=1.05, alpha=0.75, zorder=5)
    ax_c.loglog(M0_grid[m_emd], beta_rem_hi[m_emd], color=PALETTE["teal"], lw=1.15, ls=":", alpha=0.70, zorder=4)

    ax_c.loglog(M0_grid, beta_crit, color=PALETTE["navy"], lw=1.75, ls="--", zorder=6,
                label=r"eMD threshold $\beta_{\mathrm{crit}}(M_0) \propto M_0^{-1}$")

    # Crossing star: ET 18-23 Hz SGWB peak
    beta_cross = float(t45.pbh_beta_crit_emd(M0_emd_hi))
    ax_c.scatter([M0_emd_hi], [beta_cross], color=PALETTE["amber"], ec=PALETTE["ink"],
                 s=64, marker="*", zorder=9, lw=0.55)
    ax_c.annotate(
        r"ET $18$–$23\,$Hz SGWB" + "\n" + r"$M_{0,\mathrm{eMD}} = 1.17\times 10^6\,$g",
        xy=(M0_emd_hi, beta_cross), xytext=(3.8e3, 1.8e-8),
        fontsize=4.80, color=PALETTE["amber"], fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["amber"],
                  lw=0.45, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=8,
    )

    ax_c.text(
        4.0e2, 3.5e-12,
        "6-decade $100\\%$ cold-remnant\nDM RD window ($1.3$–$1.2\\times 10^6\\,$g)",
        fontsize=4.70, color=PALETTE["teal"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
        zorder=7,
    )
    ax_c.text(
        1.9e7, 2.0e-11,
        "eMD dilution\n" + r"$f_{\mathrm{rem}} \leq \left(\frac{M_{0,\mathrm{eMD}}}{M_0}\right)^{5/2}$",
        fontsize=4.55, color=PALETTE["ink"], fontweight="semibold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.80),
        zorder=7,
    )
    ax_c.text(
        M0_bbn * 0.68, 3.5e-6, "BBN\n" + r"$4.8\times 10^8\,$g",
        fontsize=4.55, color=PALETTE["crimson"], fontweight="bold", ha="right", va="top",
    )

    # Clean compact editorial summary card in open lower-right area
    m_Ap = p1_45["m_Aprime_central_meV"]
    m_Ap_lo, m_Ap_hi = p1_45["m_Aprime_1sigma_band_meV"]
    f_GHz = p1_45["frequency_central_GHz"]

    card_text = (
        rf"Dark $U(1)_D$ DM (GMR): $m_{{A'}} = {m_Ap:.2f}\,$meV"
        + rf" ($1\sigma$: ${m_Ap_lo:.2f}$–${m_Ap_hi:.2f}$)" + "\n"
        + rf"  $\nu = {f_GHz:.1f}\,$GHz (BREAD band) · $\Delta N_{{\mathrm{{eff}}}} = 0$" + "\n"
        + r"Seesaw Leptogenesis Dichotomy ($m = 4N_v-N_s-2N_f$):" + "\n"
        + r"  $\times$ SM+$U(1)_D$+$3N_R$: $m=0$ ($W=304>250$, cliff!)" + "\n"
        + r"  $\checkmark$ SM+$U(1)_D$+$2N_R$: $m=+1$ ($m_{\nu_1}=0$)" + "\n"
        + r"  $\checkmark$ +$U(1)_{B-L}$+$3N_R$: $m=+2/+4$ (rescued $\forall\alpha$)"
    )
    ax_c.text(
        0.975, 0.032, card_text,
        transform=ax_c.transAxes, fontsize=4.35, color=PALETTE["ink"],
        ha="right", va="bottom", linespacing=1.24,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=PALETTE["navy"],
                  lw=0.60, alpha=0.95),
        zorder=9,
    )

    clean_tag(ax_c, 0.025, 0.035, r"Track 45 · Lean #97",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=5.15, bold=True, bg=True)

    ax_c.set_xlim(0.85, 2.0e9)
    ax_c.set_ylim(4.0e-23, 8.0e-4)
    ax_c.xaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_c.yaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax_c.xaxis.set_minor_formatter(NullFormatter())
    ax_c.yaxis.set_minor_formatter(NullFormatter())
    ax_c.set_xlabel(r"Initial PBH mass $M_0$ (g)")
    ax_c.set_ylabel(r"Collapse fraction $\beta(M_0)$")
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.008, 0.995), fontsize=4.45,
                handlelength=1.25, borderpad=0.16, labelspacing=0.12)
    style_axes(ax_c)
    panel_label(ax_c, "c", r"Built-In DM ($U(1)_D$ + Remnants) & Leptogenesis", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (d): Penrose's Weyl Curvature Hypothesis on S^4 & Entropy Arrow (Track 46)
    # =========================================================================
    sp_sm = t46.compute_s4_spectrum(t46.BENCHMARKS["SM_plus_U1D"], t46.BENCHMARKS["SM_plus_U1D"]["M_star"])
    sp_gr = t46.compute_s4_spectrum(t46.BENCHMARKS["Pure_4D_GR"], t46.BENCHMARKS["Pure_4D_GR"]["M_star"])

    ells = sp_sm["arrays"]["ells"]
    SE_herg_sm = sp_sm["arrays"]["SE_herg"]
    SE_herg_gr = sp_gr["arrays"]["SE_herg"]
    SE_gr = sp_sm["arrays"]["SE_gr"]
    SE_stelle = sp_sm["arrays"]["SE_stelle_bad"]

    # Positive (Weyl-stabilized) vs. Negative (catastrophic runaway) shading
    ax_d.axhspan(0.0, 4.0e6, color=PALETTE["mint"], alpha=0.35, zorder=0)
    ax_d.axhspan(-8.0e6, 0.0, color=PALETTE["rose"], alpha=0.38, zorder=0)
    ax_d.axhline(0.0, color=PALETTE["ink"], ls="-", lw=0.85, zorder=2)

    ax_d.plot(
        ells, SE_herg_gr, color=PALETTE["navy"], lw=1.60, ls="-.", zorder=5,
        label=r"Herglotz Pure GR ($49/49 > 0$)",
    )
    ax_d.plot(
        ells, SE_herg_sm, color=PALETTE["teal"], lw=2.05, zorder=6,
        label=r"Herglotz SM+$U(1)_D$ ($49/49 > 0$, $\mathcal{K}>\lambda$)",
    )
    ax_d.plot(
        ells, SE_gr, color=PALETTE["slate"], lw=1.35, ls="--", zorder=4,
        label=r"Classical GR ($49/49 > 0$, $\propto \ell^2$)",
    )
    ax_d.plot(
        ells, SE_stelle, color=PALETTE["crimson"], lw=1.85, zorder=6,
        label=r"Stelle wrong-sign $C^2$ ($49/49 < 0$, runaway!)",
    )

    ax_d.scatter([2, 50], [SE_herg_sm[0], SE_herg_sm[-1]], color=PALETTE["teal"],
                 ec="white", s=24, zorder=8, lw=0.5)
    ax_d.scatter([2, 50], [SE_stelle[0], SE_stelle[-1]], color=PALETTE["crimson"],
                 ec="white", s=24, zorder=8, lw=0.5)

    # Place positive-action callout cleanly in open corridor between Classical GR and y = 0!
    ax_d.annotate(
        r"$P[C] = e^{-2S_E}$ locked to $C = 0$",
        xy=(38.0, SE_herg_sm[36]), xytext=(36.0, 14.5),
        fontsize=4.70, color=PALETTE["teal"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.40, alpha=0.90),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.72, shrinkA=2, shrinkB=3),
        zorder=7,
    )
    # Place negative-runaway callout cleanly in open rose triangle ABOVE the plunging Stelle curve!
    ax_d.annotate(
        r"Weyl runaway:" + "\n" + r"$-1.67\times 10^6$",
        xy=(50.0, SE_stelle[-1]), xytext=(39.5, -1.6e2),
        fontsize=4.70, color=PALETTE["crimson"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["crimson"],
                  lw=0.40, alpha=0.90),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=7,
    )

    clean_tag(ax_d, 0.985, 0.975, r"$S^4$ ($H_{\mathrm{UV}} = M_*$) · Track 46 · Lean #98",
              color=PALETTE["navy"], ha="right", va="top", fontsize=4.85, bold=True, bg=True)

    ax_d.set_yscale("symlog", linthresh=5.0, linscale=0.55)
    ax_d.set_xlim(1.0, 52.0)
    ax_d.set_ylim(-6.5e6, 2.5e6)
    ax_d.set_xticks([2, 10, 20, 30, 40, 50])
    ax_d.set_yticks([-1e6, -1e4, -1e2, 0, 1e2, 1e4, 1e6])
    ax_d.yaxis.set_minor_formatter(NullFormatter())
    ax_d.set_xlabel(r"$S^4$ spin-2 harmonic multipole $\ell$")
    ax_d.set_ylabel(r"Euclidean spin-2 action $S_E(\ell)$")
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.008, 0.995), fontsize=4.30,
                handlelength=1.18, borderpad=0.14, labelspacing=0.11)
    style_axes(ax_d, minor_x=True)
    panel_label(ax_d, "d", r"Penrose Weyl Hypothesis ($S^4$) & Entropy Arrow", x=-0.18, y=1.06)

    # Inset in open lower-left region: Monotonic 122-decade Cosmic Entropy Arrow
    eh46 = d46["gravitational_entropy_hierarchy"]
    S_min_log = math.log10(eh46["S_dS_min_SM_U1D_nats"])               # 0.238
    S_inf_log = eh46["inflation_ACT2025"]["log10_S_inf"]                # 11.986
    S_cmb_log = eh46["intermediate_epochs_reference"]["log10_CMB"]      # 89.491
    S_smbh_log = eh46["intermediate_epochs_reference"]["log10_SMBH"]    # 104.477
    S_now_log = eh46["present_Hubble_Penrose_2p6e122"]["log10_S_nats"]  # 122.414

    inset_bg_d = FancyBboxPatch(
        (0.012, 0.024), 0.528, 0.375,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_d.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_d.add_patch(inset_bg_d)

    ax_din = ax_d.inset_axes([0.130, 0.112, 0.392, 0.228])
    ax_din.set_zorder(9)
    y_pos = np.arange(5)
    vals = [S_min_log, S_inf_log, S_cmb_log, S_smbh_log, S_now_log]
    cols = [PALETTE["teal"], PALETTE["sky"], PALETTE["amber"], PALETTE["plum"], PALETTE["navy"]]
    lbls = [r"UV $\mathrm{dS}_4$", "Inflation", "CMB", "SMBH", "Today"]

    ax_din.barh(y_pos, vals, height=0.64, color=cols, edgecolor="white", lw=0.4, zorder=4)
    val_tags = [
        r"$1.73$",
        r"$9.7\times 10^{11}$",
        r"$3.1\times 10^{89}$",
        r"$3\times 10^{104}$",
        r"$2.6\times 10^{122}$",
    ]
    for yp, vv, vt in zip(y_pos, vals, val_tags):
        ax_din.text(vv + 3.5, yp, vt, fontsize=3.95, color=PALETTE["ink"],
                    fontweight="semibold", ha="left", va="center")

    ax_din.set_xlim(0.0, 188.0)
    ax_din.set_yticks(y_pos)
    ax_din.set_yticklabels(lbls, fontsize=4.25)
    ax_din.set_xticks([0, 50, 100, 150])
    ax_din.tick_params(labelsize=4.25, length=1.5, pad=0.55)
    ax_din.set_xlabel(r"$\log_{10}(S / \mathrm{nats})$", fontsize=4.45, labelpad=0.35)
    ax_din.set_title("122-decade monotonic entropy arrow", fontsize=4.50, pad=1.5,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_din.set_facecolor("white")
    ax_din.spines["top"].set_visible(False)
    ax_din.spines["right"].set_visible(False)
    ax_din.grid(True, axis="x", alpha=0.25, lw=0.35)

    save_master_fig(fig, "fig18_bigbang_inflation_dm_weyl")


if __name__ == "__main__":
    main()
