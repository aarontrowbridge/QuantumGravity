"""Master Figure 9: Curved Black-Hole Singularity Resolution, Covariant Thermodynamics,
Unitary Finite-Remnant Page Curve, and 122-Decade Unimodular dS_4 Stability.

Exact numerical calculations from:
  - track11_regular_bh_and_singularity_nogo.py (Panel a)
  - track20_covariant_regular_bh_action.py      (Panel b)
  - track23_page_curve_and_unimodular_cc.py     (Panels c, d)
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


def compute_panel_a():
    """Linear ghost-free singularity no-go vs. non-linear regular dS core (track11)."""
    gamma_br = 4.5
    g_pure = np.sqrt(0.8697)   # Pure 4D GR UV fixed point: g_* = 0.933
    g_smdp = np.sqrt(3.3095)   # SM + Dark U(1)_D UV fixed point: g_* = 1.819

    def br_f(r, M, g_star):
        omega = 1.0 / g_star
        return 1.0 - (2.0 * M * r**2) / (r**3 + omega * (r + gamma_br * M))

    r_plot = np.linspace(0.01, 9.5, 500)
    M_demo = 3.0
    Z0_demo = 0.645
    f_schw = 1.0 - 2.0 * M_demo / r_plot
    f_lin_herg = 1.0 - (2.0 * M_demo / r_plot) * (Z0_demo + (1.0 - Z0_demo) * np.exp(-r_plot))
    f_br_pure = br_f(r_plot, M_demo, g_pure)
    f_br_smdp = br_f(r_plot, M_demo, g_smdp)
    return r_plot, f_schw, f_lin_herg, f_br_pure, f_br_smdp, g_pure, g_smdp


def compute_panel_b():
    """Universal covariant variational regular BH T_H(r_+) and First-Law Delta S_cov (track20)."""
    # Exact dimensionless variable x = r_+ / l >= sqrt(3):
    #   l * T_H(x) = (x^2 - 3) / (4 pi x^3), global max 1/(18 pi) at x = 3
    #   Delta S_cov / (2 pi l^2 / G_N) = ln(x^2 - 1) - 1 / (2 (x^2 - 1))
    x = np.geomspace(np.sqrt(3.0) * 1.00001, 25.0, 1200)
    l_TH = (x**2 - 3.0) / (4.0 * np.pi * x**3)
    l_TH_gr = 1.0 / (4.0 * np.pi * x)
    dS_norm = np.log(x**2 - 1.0) - 0.5 / (x**2 - 1.0)
    dS_asymp = np.log(x**2)  # ln(A_+ / (4 pi l^2))
    return x, l_TH, l_TH_gr, dS_norm, dS_asymp


def compute_panel_c():
    """Exact RK4 evaporation & unitary finite-remnant Page curve (track23)."""
    L_SM = np.sqrt(4.5 / (2.0 * 1.815))
    R_CRIT = np.sqrt(3.0) * L_SM

    def M_of_r(r):
        return 0.5 * (r**3) / (r**2 - L_SM**2)

    def T_of_r(r):
        return (r**2 - 3.0 * L_SM**2) / (4.0 * np.pi * (r**3))

    def S_cov_of_r(r):
        return np.pi * (
            r**2
            + 2.0 * (L_SM**2) * np.log((r**2 - L_SM**2) / (L_SM**2))
            - (L_SM**4) / (r**2 - L_SM**2)
        )

    S_rem_exact = np.pi * (L_SM**2) * (2.5 + 2.0 * np.log(2.0))

    r0 = 20.0
    r = r0
    t = 0.0
    S_h = 0.0
    t_list, Scov_list, Shawk_list = [t], [S_cov_of_r(r)], [S_h]

    def rhs(rv):
        if rv <= R_CRIT * (1.0 + 1e-6):
            return 0.0, 0.0
        T = T_of_r(rv)
        dr_dt = -(np.pi**2 / 30.0) * (((rv**2 - L_SM**2) ** 2) / (rv**3)) * (T**3)
        dSh_dt = (4.0 * np.pi**3 / 45.0) * (rv**2) * (T**3)
        return dr_dt, dSh_dt

    M0 = M_of_r(r0)
    t_evap_gr = 5120.0 * np.pi * (M0**3)
    t_final = 2.55 * t_evap_gr

    while t < t_final:
        dr1, dS1 = rhs(r)
        if abs(dr1) < 1e-18:
            dt = max(0.02 * t_evap_gr, (t_final - t) / 20.0)
            t = min(t + dt, t_final)
            t_list.append(t)
            Scov_list.append(S_cov_of_r(r))
            Shawk_list.append(S_h)
            continue
        dt = min(0.015 * max(r - R_CRIT, 1e-4) / abs(dr1), 0.008 * t_evap_gr, t_final - t)
        dt = max(dt, 1e-6)
        dr2, dS2 = rhs(max(r + 0.5 * dt * dr1, R_CRIT * 1.000001))
        dr3, dS3 = rhs(max(r + 0.5 * dt * dr2, R_CRIT * 1.000001))
        dr4, dS4 = rhs(max(r + dt * dr3, R_CRIT * 1.000001))
        r = max(r + (dt / 6.0) * (dr1 + 2.0 * dr2 + 2.0 * dr3 + dr4), R_CRIT * 1.000001)
        S_h += (dt / 6.0) * (dS1 + 2.0 * dS2 + 2.0 * dS3 + dS4)
        t += dt
        t_list.append(t)
        Scov_list.append(S_cov_of_r(r))
        Shawk_list.append(S_h)

    tau_ev = np.array(t_list) / t_evap_gr
    Scov_ev = np.array(Scov_list)
    Shawk_ev = np.array(Shawk_list)
    S_page_ev = np.minimum(Shawk_ev, Scov_ev)

    idx_page = int(np.argmin(np.abs(Shawk_ev - Scov_ev)))
    tau_page = tau_ev[idx_page]
    S_page_peak = S_page_ev[idx_page]

    tau_gr = np.linspace(0.0, 0.9999, 400)
    S0_init = Scov_ev[0]
    S_gr_bh = S0_init * ((1.0 - tau_gr) ** (2.0 / 3.0))

    return tau_ev, Scov_ev, Shawk_ev, S_page_ev, tau_gr, S_gr_bh, tau_page, S_page_peak, S_rem_exact, S0_init


def compute_panel_d():
    """122-decade dS_4 vacuum stability & Unimodular Herglotz decoupling (track23)."""
    H_122 = np.geomspace(1e-62, 1e1, 600)
    G_STAR_SM = 1.815
    Z0_SM = 0.5356
    S_wald_122 = np.pi / (H_122**2) + np.pi / G_STAR_SM
    D_ir_as_122 = Z0_SM * (H_122**2 / (1.0 + (H_122**2) / G_STAR_SM)) / np.pi
    D_ir_gr_122 = (H_122**2) / np.pi

    H_today = 1.18e-61
    H_inf = 1.80e-6
    H_pl = 1.0
    S_today = np.pi / (H_today**2) + np.pi / G_STAR_SM
    S_inf = np.pi / (H_inf**2) + np.pi / G_STAR_SM
    S_floor = np.pi / G_STAR_SM
    return H_122, S_wald_122, D_ir_as_122, D_ir_gr_122, (H_today, S_today), (H_inf, S_inf), (H_pl, S_floor)


def main():
    apply_pub_style()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(left=0.095, right=0.925, bottom=0.09, top=0.93, wspace=0.36, hspace=0.38)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): Linear Singularity No-Go vs. Non-Linear Regular dS Core
    # =========================================================================
    r_plot, f_schw, f_lin_herg, f_br_pure, f_br_smdp, g_pure, g_smdp = compute_panel_a()
    ax_a.axhline(0.0, color=PALETTE["muted"], lw=0.7, ls="-", alpha=0.55)
    ax_a.plot(r_plot, f_schw, color=PALETTE["slate"], ls=":", lw=1.3, label="Schwarzschild GR")
    ax_a.plot(r_plot, f_lin_herg, color=PALETTE["crimson"], ls="-.", lw=1.55,
              label=r"Linear Herglotz ($Z_0>0, \rho\geq 0$)")
    ax_a.plot(r_plot, f_br_pure, color=PALETTE["navy"], lw=1.85,
              label=rf"Non-linear AS (Pure GR, $g_*={g_pure:.2f}$)")
    ax_a.plot(r_plot, f_br_smdp, color=PALETTE["teal"], ls="--", lw=1.65,
              label=rf"Non-linear AS (SM+$U(1)_D$, $g_*={g_smdp:.2f}$)")
    ax_a.scatter([0.0], [1.0], color=PALETTE["amber"], ec=PALETTE["ink"], s=58, zorder=8, marker="*", lw=0.6)

    ax_a.annotate(
        r"Regular dS core ($K(0) < \infty$)",
        xy=(0.12, 1.0), xytext=(2.1, 1.38),
        fontsize=6.9, color=PALETTE["navy"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.85, shrinkA=2, shrinkB=3),
    )
    ax_a.annotate(
        r"Linear no-go: $|\Phi_{\mathrm{KL}}| \geq Z_0 G_N M/r$" + "\n(Thm. 4(iii))",
        xy=(1.02, -3.55), xytext=(2.35, -2.15),
        fontsize=6.7, color=PALETTE["crimson"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.85, shrinkA=2, shrinkB=3),
    )

    ax_a.set_xlim(0.0, 9.5)
    ax_a.set_ylim(-5.2, 2.05)
    ax_a.set_xlabel(r"Radial coordinate $r / \ell_{\mathrm{Pl}}$ ($M = 3\,M_{\mathrm{Pl}}$)")
    ax_a.set_ylabel(r"Metric function $f(r)$")
    ax_a.legend(loc="lower right", fontsize=6.4, handlelength=1.6, borderpad=0.3)
    style_axes(ax_a, minor_x=True, minor_y=True)
    panel_label(ax_a, "a", "Singularity No-Go vs. Regular Core", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (b): Exact Covariant BH T_H(r_+) Cap & First-Law Log Entropy Shift
    # =========================================================================
    x, l_TH, l_TH_gr, dS_norm, dS_asymp = compute_panel_b()
    x_crit = np.sqrt(3.0)
    T_cap = 1.0 / (18.0 * np.pi)

    ax_b.set_xscale("log")
    ax_b.axvline(x_crit, color=PALETTE["muted"], ls=":", lw=1.0, alpha=0.8)
    ax_b.axhline(T_cap, color=PALETTE["navy"], ls=":", lw=0.9, alpha=0.55)
    ax_b.plot(x, l_TH_gr, color=PALETTE["slate"], ls=":", lw=1.2, label=r"Classical GR: $(4\pi r_+)^{-1}$")
    l1, = ax_b.plot(x, l_TH, color=PALETTE["navy"], lw=1.9, label=r"Covariant $\ell\,T_H(r_+)$")
    ax_b.scatter([3.0], [T_cap], color=PALETTE["navy"], ec="white", s=34, zorder=7, lw=0.7)
    ax_b.scatter([x_crit], [0.0], color=PALETTE["crimson"], ec="white", s=30, zorder=7, lw=0.7)

    ax_b.annotate(
        r"Cap $(18\pi\ell)^{-1}$",
        xy=(3.0, T_cap), xytext=(3.9, 0.0245),
        fontsize=6.8, color=PALETTE["navy"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax_b.annotate(
        r"$r_{\mathrm{crit}} = \sqrt{3}\,\ell$" + "\n" + r"($T_H = 0$)",
        xy=(x_crit, 0.0005), xytext=(2.75, 0.0018),
        fontsize=6.6, color=PALETTE["crimson"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8, shrinkA=2, shrinkB=3),
    )

    ax_b.set_xlim(1.45, 25.0)
    ax_b.set_ylim(-0.001, 0.032)
    ax_b.set_xticks([2, 3, 5, 10, 20])
    ax_b.set_xticklabels(["2", "3", "5", "10", "20"])
    ax_b.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_b.set_xlabel(r"Horizon radius $r_+ / \ell$")
    ax_b.set_ylabel(r"Hawking temperature $\ell\,T_H(r_+)$", color=PALETTE["navy"])
    ax_b.tick_params(axis="y", colors=PALETTE["navy"])
    style_axes(ax_b)
    ax_b.spines["left"].set_color(PALETTE["navy"])

    # Right twin axis: Exact First-Law logarithmic entropy shift Delta S_cov / (2 pi l^2 / G_N)
    ax_br = ax_b.twinx()
    ax_br.grid(False)
    ax_br.spines["top"].set_visible(False)
    ax_br.spines["left"].set_visible(False)
    ax_br.spines["right"].set_visible(True)
    ax_br.spines["right"].set_color(PALETTE["teal"])
    ax_br.spines["right"].set_linewidth(0.75)

    l2, = ax_br.plot(x, dS_norm, color=PALETTE["teal"], lw=1.8, label=r"First-Law $\Delta S_{\mathrm{cov}}$")
    l3, = ax_br.plot(x, dS_asymp, color=PALETTE["teal"], ls="--", lw=1.1, alpha=0.65,
                     label=r"Asymptote $\ln(A_+/4\pi\ell^2)$")
    ax_br.set_ylim(-0.25, 7.6)
    ax_br.set_ylabel(r"$\Delta S_{\mathrm{cov}} / (2\pi\ell^2 G_N^{-1})$", color=PALETTE["teal"], labelpad=3.5)
    ax_br.tick_params(axis="y", colors=PALETTE["teal"], labelsize=7.5)

    clean_tag(ax_b, 0.97, 0.44, r"$\Delta S_{\mathrm{cov}} \sim \ln(A_+/4\pi\ell^2)$" + "\n(Thm. 4(iii))",
              color=PALETTE["teal"], ha="right", va="center", fontsize=6.5, bold=True)
    clean_tag(ax_b, 0.97, 0.95, r"GR $(4\pi r_+)^{-1}$", color=PALETTE["slate"], ha="right", va="top", fontsize=6.4)
    panel_label(ax_b, "b", r"Covariant $T_H$ Cap & Log Entropy", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (c): Unitary Finite-Remnant Page Curve
    # =========================================================================
    (
        tau_ev, Scov_ev, Shawk_ev, S_page_ev,
        tau_gr, S_gr_bh, tau_page, S_page_peak, S_rem_exact, S0_init
    ) = compute_panel_c()

    ax_c.plot(tau_ev, Shawk_ev, color=PALETTE["slate"], ls="--", lw=1.3, label=r"Hawking $S_{\mathrm{Hawking}}(t)$")
    ax_c.plot(tau_ev, Scov_ev, color=PALETTE["sky"], ls=":", lw=1.5, label=r"Covariant $S_{\mathrm{cov}}(r_+)$")
    ax_c.plot(tau_gr, S_gr_bh, color=PALETTE["muted"], ls="-.", lw=1.0, alpha=0.75, label=r"Classical GR $S_{\mathrm{BH}} \to 0$")
    ax_c.plot(tau_ev, S_page_ev, color=PALETTE["crimson"], lw=2.1, label=r"Page curve $\min(S_{\mathrm{Hawking}}, S_{\mathrm{cov}})$")
    ax_c.axhline(S_rem_exact, color=PALETTE["teal"], ls="--", lw=1.15, alpha=0.85)
    ax_c.scatter([tau_page], [S_page_peak], color=PALETTE["crimson"], ec="white", s=40, zorder=7, lw=0.7)

    ax_c.annotate(
        rf"$t_{{\mathrm{{Page}}}} = {tau_page:.2f}\,t_{{\mathrm{{evap}}}}$",
        xy=(tau_page, S_page_peak), xytext=(0.98, 820.0),
        fontsize=6.9, color=PALETTE["crimson"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.85, shrinkA=2, shrinkB=3),
    )
    ax_c.annotate(
        rf"$S_{{\mathrm{{rem}}}} = {S_rem_exact:.1f}\,\mathrm{{nats}}$ ($\sim e^{{15}}$ states)" + "\n(Thm. 4(iv))",
        xy=(1.85, S_rem_exact + 15.0), xytext=(1.85, 310.0),
        fontsize=6.5, color=PALETTE["teal"], fontweight="semibold", ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.85, shrinkA=2, shrinkB=3),
    )

    ax_c.set_xlim(0.0, 2.55)
    ax_c.set_ylim(0.0, S0_init * 1.48)
    ax_c.set_xlabel(r"Normalized time $t / t_{\mathrm{evap}}^{\mathrm{GR}}$")
    ax_c.set_ylabel(r"Entropy $S$ (nats)")
    ax_c.legend(loc="upper right", bbox_to_anchor=(0.99, 0.89), fontsize=6.25, handlelength=1.55, borderpad=0.28)
    style_axes(ax_c, minor_x=True, minor_y=True)
    panel_label(ax_c, "c", "Unitary Finite-Remnant Page Curve", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (d): Unimodular Herglotz Decoupling & 122-Decade dS_4 Stability
    # =========================================================================
    H_122, S_wald_122, D_ir_as_122, D_ir_gr_122, ep_today, ep_inf, ep_pl = compute_panel_d()

    ax_d.loglog(H_122, S_wald_122, color=PALETTE["navy"], lw=1.9, label=r"$S_{\mathrm{Wald}}(H) = \pi/(G_N H^2) + \pi/g_*$")
    ax_d.loglog(H_122, D_ir_as_122, color=PALETTE["teal"], lw=1.8, label=r"$D_{\mathrm{IR}}^{\mathrm{AS}}(H) < Z_0 g_*/\pi$")
    ax_d.loglog(H_122, D_ir_gr_122, color=PALETTE["crimson"], ls=":", lw=1.2, label=r"GR $D_{\mathrm{IR}}^{\mathrm{GR}} = G_N H^2/\pi$")

    epochs = [
        (ep_today, r"$\Lambda_{\mathrm{obs}} \approx 10^{-122} M_{\mathrm{Pl}}^4$", (1e-47, 1e108), "left"),
        (ep_inf,   r"ACT Inflation", (1e-28, 1e35), "center"),
        (ep_pl,    r"Floor $\pi/g_*$", (1e-12, 1e-65), "center"),
    ]
    for (h_e, s_e), lbl, xy_t, ha_t in epochs:
        ax_d.scatter([h_e], [s_e], color=PALETTE["amber"], ec=PALETTE["ink"], s=58, zorder=7, marker="*", lw=0.6)
        ax_d.annotate(
            lbl, xy=(h_e, s_e), xytext=xy_t,
            fontsize=6.6, color=PALETTE["ink"], fontweight="semibold", ha=ha_t,
            arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=0.75, shrinkA=2, shrinkB=3),
        )

    clean_tag(
        ax_d, 0.97, 0.95,
        r"Unimodular $\mathcal{P}_{\mathrm{TL}}$ decouples" + "\n" + r"$\mathcal{O}(M_{\mathrm{Pl}}^4)$ loops (Thm. 4(ii))",
        color=PALETTE["navy"], ha="right", va="top", fontsize=6.6, bold=True, bg=True,
    )

    ax_d.set_xlim(1e-62, 1e1)
    ax_d.set_ylim(1e-125, 1e130)
    ax_d.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_d.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_d.set_xlabel(r"Hubble curvature $H / M_{\mathrm{Pl}}$ (122 decades in $\Lambda$)")
    ax_d.set_ylabel(r"$S_{\mathrm{Wald}}$ (nats) & $D_{\mathrm{IR}}$")
    ax_d.legend(loc="lower left", fontsize=6.2, handlelength=1.5, borderpad=0.3)
    style_axes(ax_d)
    panel_label(ax_d, "d", r"Unimodular $\mathrm{dS}_4$ Stability", x=-0.16, y=1.06)

    save_master_fig(fig, "fig09_curved_bh_page_unimodular")


if __name__ == "__main__":
    main()
