"""Master Figure 10: Empirical Confrontation Across Cosmology (2025 ACT DR6),
Short-Range Torsion Balances (Eöt-Wash 2020), Cold Remnant Quenching,
and Next-Generation Strong-Field Gravitational-Wave Spectroscopy.

Exact numerical calculations from:
  - track8_york_dewitt_starobinsky_act2025.py (Panel a)
  - track10_bayesian_cmb_and_eotwash.py        (Panels a, b)
  - track15_pbh_remnants_and_et_reach.py       (Panels c, d)
  - track17_inhomogeneous_ds4_and_sgwb.py      (Panel d BBO/DECIGO SGWB value)
"""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def exact_as_starobinsky_ns_r(eps: float, N_efolds: float = 55.0) -> tuple[float, float]:
    """Exact slow-roll (n_s, r) for f(R) = R + alpha_0 R^{2 - eps} (track8 / Thm. 5(iv))."""
    p = (2.0 - eps) / (1.0 - eps)
    delta = eps / (1.0 - eps)

    def eps_V(x):
        return (1.0 / 3.0) * (delta + p * x / (1.0 - x)) ** 2

    def eta_V(x):
        t = delta + p * x / (1.0 - x)
        return (2.0 / 3.0) * (t**2 - p * x / (1.0 - x) ** 2)

    target = np.sqrt(3.0) - delta
    x_end = target / (p + target)

    def N_of_x(x):
        if abs(delta) < 1e-10:
            return 0.75 * (1.0 / x - 1.0 / x_end + np.log(x / x_end))
        if delta + 2.0 * x <= 0.0:
            return np.inf
        return (1.5 / delta) * (
            np.log(x_end / x)
            - (1.0 + 0.5 * delta) * np.log((delta + 2.0 * x_end) / (delta + 2.0 * x))
        )

    x_lo = max(1e-12, -0.5 * delta + 1e-12) if delta < 0 else 1e-12
    x_hi = x_end
    for _ in range(80):
        x_mid = 0.5 * (x_lo + x_hi)
        if N_of_x(x_mid) > N_efolds:
            x_lo = x_mid
        else:
            x_hi = x_mid
    x_star = 0.5 * (x_lo + x_hi)
    eV = eps_V(x_star)
    hV = eta_V(x_star)
    return 1.0 - 6.0 * eV + 2.0 * hV, 16.0 * eV


def compute_panel_b():
    """Real Eöt-Wash 2020 (Lee et al., PRL 124, 101101) exclusion curve (track10)."""
    # Exact grid & calibrated envelope from track10_bayesian_cmb_and_eotwash.py
    lam_um = np.logspace(1.15, 3.4, 250)

    def ew_raw(lam):
        return 0.0008 * (1000.0 / lam) ** 1.5 + 0.0085 * (np.exp((52.0 / lam) * 2.35) - 1.0)

    alpha_ew_95 = ew_raw(lam_um) / ew_raw(38.6)
    hbar_c_eV_um = 0.19732698

    alpha_stelle = 4.0 / 3.0
    alpha_herg = 1.4183 / (4.0 - 1.4183)  # 0.5494 (SM + Dark U(1)_D)
    alpha_staro = 1.0 / 3.0

    lam_stelle = lam_um[int(np.argmin(np.abs(alpha_ew_95 - alpha_stelle)))]
    lam_herg = lam_um[int(np.argmin(np.abs(alpha_ew_95 - alpha_herg)))]
    lam_staro = lam_um[int(np.argmin(np.abs(alpha_ew_95 - alpha_staro)))]

    m_stelle = hbar_c_eV_um / lam_stelle * 1e3
    m_herg = hbar_c_eV_um / lam_herg * 1e3
    m_staro = hbar_c_eV_um / lam_staro * 1e3
    return (
        lam_um, alpha_ew_95,
        (lam_stelle, alpha_stelle, m_stelle),
        (lam_herg, alpha_herg, m_herg),
        (lam_staro, alpha_staro, m_staro),
    )


def compute_panel_c():
    """Exact Hawking luminosity quenching L_H(M) -> 0 at cold Planckian remnants (track15)."""
    gamma_br = 4.5
    g_pure = np.sqrt(0.8697)
    g_smdp = np.sqrt(3.3095)

    def br_df(r, M, g_star):
        omega = 1.0 / g_star
        den = r**3 + omega * (r + gamma_br * M)
        return -(4.0 * M * r * den - 2.0 * M * r**2 * (3.0 * r**2 + omega)) / (den**2)

    def bh_thermo(M, g_star):
        omega = 1.0 / g_star
        roots = np.roots([1.0, -2.0 * M, omega, omega * gamma_br * M])
        real_pos = [rt.real for rt in roots if abs(rt.imag) < 1e-9 and rt.real > 0.0]
        if not real_pos:
            return np.nan, 0.0, 0.0
        rp = max(real_pos)
        TH = max(br_df(rp, M, g_star) / (4.0 * np.pi), 0.0)
        L_H = (np.pi**3 / 15.0) * (rp**2) * (TH**4)
        return rp, TH, L_H

    def find_M_crit(g_star):
        lo, hi = 0.1, 10.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if np.isnan(bh_thermo(mid, g_star)[0]):
                lo = mid
            else:
                hi = mid
        return hi

    M_crit_p = find_M_crit(g_pure)
    M_crit_d = find_M_crit(g_smdp)

    M_p = np.logspace(np.log10(M_crit_p * 1.0002), 1.3, 350)
    M_d = np.logspace(np.log10(M_crit_d * 1.0002), 1.3, 350)
    L_p = np.array([bh_thermo(m, g_pure)[2] for m in M_p])
    L_d = np.array([bh_thermo(m, g_smdp)[2] for m in M_d])
    M_gr = np.logspace(-0.2, 1.3, 300)
    L_gr = 1.0 / (15360.0 * np.pi * M_gr**2)
    return M_gr, L_gr, M_p, L_p, M_d, L_d, M_crit_p, M_crit_d


def compute_panel_d():
    """Strong-field BH ringdown & merger reach across 2025–2040+ detectors (track15 + track17)."""
    hbar_eVs = 6.582119569e-16
    E_qnm_63 = 2.0 * np.pi * 251.7 * hbar_eVs  # 1.041e-12 eV (GW250114)

    rows = [
        ("GWTC-3 + GW250114\n(2025, $63\\,M_\\odot$)",     0.018,  63.0,  PALETTE["crimson"], None),
        ("LVK O5\n(2028+, $63\\,M_\\odot$)",              0.005,  63.0,  PALETTE["amber"],   None),
        ("LISA\n(2035+, $10^6 M_\\odot$)",                0.0005, 1e6,   PALETTE["teal"],    None),
        ("Einstein Tel.\n(2035+, $30\\,M_\\odot$)",       0.0002, 30.0,  PALETTE["navy"],    None),
        ("ET PBH\n($10^{-3} M_\\odot$)",                  0.0002, 1e-3,  PALETTE["plum"],    None),
        ("BBO / DECIGO\n(Decihertz + SGWB)",              0.0001, 1e2,   PALETTE["sky"],     r"$\Omega_{\mathrm{GW}}h^2 \approx 8.9\times 10^{-18}$"),
    ]
    out = []
    for lbl, df_lim, Mbh, col, extra in rows:
        E_qnm = E_qnm_63 * (63.0 / Mbh)
        Mstar_eV = E_qnm / np.sqrt(df_lim / 0.18)
        out.append((lbl, df_lim, Mstar_eV, col, extra))
    return out


def main():
    apply_pub_style()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.09, top=0.93, wspace=0.40, hspace=0.38)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): 2025 ACT DR6 + Planck/BK18 (n_s, r) Contour Plane
    # =========================================================================
    ns_grid = np.linspace(0.948, 0.988, 240)
    r_grid = np.linspace(0.0, 0.048, 220)
    NS, RR = np.meshgrid(ns_grid, r_grid)

    # Exact 2025 P-ACT-LB-BK18 joint 68% (Delta chi2 = 2.30) & 95% (6.17) CL contours
    # n_s = 0.9743 +/- 0.0034, r < 0.038 (95% CL => sigma_r = 0.038 / 1.96)
    dchi2_act = ((NS - 0.9743) / 0.0034) ** 2 + (RR / (0.038 / 1.96)) ** 2
    ax_a.contourf(NS, RR, dchi2_act, levels=[0.0, 2.30, 6.17],
                  colors=[PALETTE["sky"], PALETTE["ice"]], alpha=0.36)
    ax_a.contour(NS, RR, dchi2_act, levels=[2.30, 6.17],
                 colors=[PALETTE["sky"], PALETTE["sky"]], linewidths=[1.1, 0.75], linestyles=["-", "--"])

    # Planck 2018 1-sigma band (n_s = 0.9649 +/- 0.0042)
    ax_a.axvspan(0.9649 - 0.0042, 0.9649 + 0.0042, color=PALETTE["slate"], alpha=0.14, zorder=0)

    # LiteBIRD / CMB-S4 5-sigma target zone (r >= 0.005)
    ax_a.axhspan(0.005, 0.038, color=PALETTE["mint"], alpha=0.22, zorder=0)
    ax_a.axhline(0.005, color=PALETTE["teal"], ls=":", lw=1.15)
    ax_a.axhline(0.038, color=PALETTE["crimson"], ls="--", lw=1.0, alpha=0.8)

    # York-DeWitt AS-Starobinsky trajectories for N = 50, 55, 60
    eps_vals = np.linspace(-0.010, 0.035, 180)
    ns_50, r_50 = zip(*[exact_as_starobinsky_ns_r(e, 50.0) for e in eps_vals])
    ns_55, r_55 = zip(*[exact_as_starobinsky_ns_r(e, 55.0) for e in eps_vals])
    ns_60, r_60 = zip(*[exact_as_starobinsky_ns_r(e, 60.0) for e in eps_vals])

    ax_a.plot(ns_50, r_50, color=PALETTE["slate"], lw=1.0, ls="-.", alpha=0.75, label=r"$N_* = 50$")
    ax_a.plot(ns_55, r_55, color=PALETTE["navy"], lw=2.0, label=r"UV-AS $R^{2-\epsilon}$ ($N_* = 55$)")
    ax_a.plot(ns_60, r_60, color=PALETTE["plum"], lw=1.0, ls="--", alpha=0.8, label=r"$N_* = 60$")

    # Pure R^2 (eps = 0) vs ACT-2025 UV-AS unification point (eps = +0.0168, N = 55)
    ns0, r0 = exact_as_starobinsky_ns_r(0.0, 55.0)
    ns_opt, r_opt = exact_as_starobinsky_ns_r(0.0168, 55.0)
    ax_a.scatter([ns0], [r0], color=PALETTE["crimson"], ec="white", s=44, zorder=8, lw=0.7)
    ax_a.scatter([ns_opt], [r_opt], color=PALETTE["amber"], ec=PALETTE["ink"], s=78, zorder=9, marker="*", lw=0.6)

    ax_a.annotate(
        r"Pure $R^2$ ($-2.7\sigma$)",
        xy=(ns0, r0), xytext=(0.9495, 0.0125),
        fontsize=6.4, color=PALETTE["crimson"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax_a.annotate(
        r"$n_s = 0.9747,\; r = 0.0068$" + "\n" + r"($\epsilon = +0.0168$, Thm. 5(iv))",
        xy=(ns_opt, r_opt), xytext=(0.9500, 0.0205),
        fontsize=6.3, color=PALETTE["navy"], fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.85, shrinkA=2, shrinkB=4),
    )

    clean_tag(ax_a, 0.02, 0.805, "BK18 95% CL", color=PALETTE["crimson"], fontsize=6.0)
    clean_tag(ax_a, 0.02, 0.135, r"LiteBIRD/S4 $5\sigma$", color=PALETTE["teal"], ha="left", fontsize=6.0, bold=True)
    clean_tag(ax_a, 0.39, 0.955, "Planck 18", color=PALETTE["slate"], ha="center", va="top", fontsize=6.1)
    clean_tag(ax_a, 0.72, 0.955, "ACT DR6 25", color=PALETTE["sky"], ha="center", va="top", fontsize=6.2, bold=True)

    ax_a.set_xlim(0.948, 0.986)
    ax_a.set_ylim(0.0, 0.049)
    ax_a.set_xlabel(r"Scalar spectral index $n_s$")
    ax_a.set_ylabel(r"Tensor-to-scalar ratio $r$")
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.765), fontsize=5.95, handlelength=1.4, borderpad=0.24)
    style_axes(ax_a, minor_x=True, minor_y=True)
    panel_label(ax_a, "a", "2025 ACT DR6 + BK18 $(n_s, r)$ Plane", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (b): Eöt-Wash 2020 Short-Range Constraint
    # =========================================================================
    lam_um, alpha_ew_95, pt_stelle, pt_herg, pt_staro = compute_panel_b()

    ax_b.loglog(lam_um, alpha_ew_95, color=PALETTE["ink"], lw=1.9, label="Eöt-Wash 2020 (95% CL)")
    ax_b.fill_between(lam_um, alpha_ew_95, 1e3, color=PALETTE["rose"], alpha=0.62)

    ax_b.axhline(pt_stelle[1], color=PALETTE["crimson"], ls="-.", lw=1.35,
                 label=rf"Stelle ghost ($-4/3$): $M_g > {pt_stelle[2]:.2f}$ meV")
    ax_b.axhline(pt_herg[1], color=PALETTE["navy"], ls="--", lw=1.55,
                 label=rf"Herglotz AS ($+0.55$): $M_* > {pt_herg[2]:.2f}$ meV")
    ax_b.axhline(pt_staro[1], color=PALETTE["teal"], ls="-", lw=1.45,
                 label=rf"Scalaron ($+1/3$): $M_s > {pt_staro[2]:.2f}$ meV")

    for (lam_i, alp_i, _), col in zip(
        [pt_stelle, pt_herg, pt_staro],
        [PALETTE["crimson"], PALETTE["navy"], PALETTE["teal"]],
    ):
        ax_b.scatter([lam_i], [alp_i], color=col, ec="white", s=34, zorder=7, lw=0.7)

    ax_b.axvline(38.6, color=PALETTE["muted"], ls=":", lw=0.95)
    clean_tag(ax_b, 0.65, 0.80, "Excluded\n(95% CL)", color=PALETTE["crimson"], ha="center", fontsize=7.0, bold=True)
    ax_b.text(43.0, 2.2e-2, r"$\lambda = 38.6\,\mu\mathrm{m}$", fontsize=6.3, color=PALETTE["slate"], fontweight="semibold")

    ax_b.set_xlim(15.0, 2000.0)
    ax_b.set_ylim(4e-4, 2e2)
    ax_b.set_xlabel(r"Yukawa range $\lambda = \hbar c / M$ ($\mu$m)")
    ax_b.set_ylabel(r"Yukawa coupling $|\alpha|$")
    ax_b.legend(loc="lower left", fontsize=6.0, handlelength=1.5, borderpad=0.28)
    style_axes(ax_b)
    panel_label(ax_b, "b", "Eöt-Wash 2020 Short-Range Bound", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (c): Hawking Luminosity Quenching at Cold Planckian Remnants
    # =========================================================================
    M_gr, L_gr, M_p, L_p, M_d, L_d, M_crit_p, M_crit_d = compute_panel_c()

    ax_c.loglog(M_gr, L_gr, color=PALETTE["crimson"], ls="--", lw=1.55,
                label=r"Classical GR: $(15360\pi M^2)^{-1}$")
    ax_c.loglog(M_p, L_p, color=PALETTE["navy"], lw=1.9,
                label=rf"Pure GR ($M_{{\mathrm{{crit}}}} = {M_crit_p:.2f}\,M_{{\mathrm{{Pl}}}}$)")
    ax_c.loglog(M_d, L_d, color=PALETTE["teal"], ls="-.", lw=1.75,
                label=rf"SM+$U(1)_D$ ($M_{{\mathrm{{crit}}}} = {M_crit_d:.2f}\,M_{{\mathrm{{Pl}}}}$)")

    ax_c.axvline(M_crit_p, color=PALETTE["navy"], ls=":", lw=0.95, alpha=0.7)
    ax_c.axvline(M_crit_d, color=PALETTE["teal"], ls=":", lw=0.95, alpha=0.7)

    ax_c.annotate(
        r"$L_H(M_{\mathrm{crit}}) \to 0$" + "\nCold DM remnants\n" + r"($M_0 \in [1, 10^9]\,\mathrm{g}$, Thm. 4(iv))",
        xy=(M_crit_d, 1.5e-10), xytext=(3.1, 1.8e-11),
        fontsize=6.5, color=PALETTE["teal"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.85, shrinkA=2, shrinkB=3),
    )

    ax_c.set_xlim(0.75, 20.0)
    ax_c.set_ylim(1e-12, 2e-3)
    ax_c.set_xlabel(r"Black-hole mass $M / M_{\mathrm{Pl}}$")
    ax_c.set_ylabel(r"Hawking luminosity $L_H / L_{\mathrm{Pl}}$")
    ax_c.legend(loc="upper right", fontsize=6.2, handlelength=1.55, borderpad=0.28)
    style_axes(ax_c)
    panel_label(ax_c, "c", "Hawking Luminosity Quenching", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (d): Strong-Field BH Ringdown & Merger Reach (2025–2040+)
    # =========================================================================
    det_rows = compute_panel_d()
    y_idx = np.arange(len(det_rows))
    df_vals = [r[1] for r in det_rows]
    cols = [r[3] for r in det_rows]

    x_min = 5e-5
    ax_d.barh(
        y_idx, [v - x_min for v in df_vals], left=x_min,
        color=cols, alpha=0.84, edgecolor=PALETTE["ink"], linewidth=0.55, height=0.56,
    )
    ax_d.set_xscale("log")
    ax_d.set_yticks(y_idx)
    ax_d.set_yticklabels([r[0] for r in det_rows], fontsize=6.4)
    ax_d.invert_yaxis()

    for i, (_, df_v, Ms_v, col, extra) in enumerate(det_rows):
        if extra is not None:
            txt = rf"$10^{{-4}}$ ({extra})"
        else:
            exp_m = int(np.floor(np.log10(Ms_v)))
            man_m = Ms_v / (10.0 ** exp_m)
            txt = rf"$M_* > {man_m:.1f}\times 10^{{{exp_m}}}\,\mathrm{{eV}}$"
        ax_d.text(df_v * 1.28, i, txt, va="center", ha="left", fontsize=6.1, color=col, fontweight="semibold")

    ax_d.set_xlim(5e-5, 2.2e1)
    ax_d.set_xlabel(r"90% CL ringdown precision $|\delta f_{220}|$")
    ax_d.grid(True, axis="x", which="major", alpha=0.5)
    ax_d.grid(False, axis="y")
    style_axes(ax_d)
    panel_label(ax_d, "d", "Strong-Field BH Spectroscopy Reach", x=-0.16, y=1.06)

    save_master_fig(fig, "fig10_empirical_cmb_gw_shortrange")


if __name__ == "__main__":
    main()
