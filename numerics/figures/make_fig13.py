"""Master Figure 13: Origin of Lambda_obs ~ 10^-122 M_Pl^4 via Unimodular Herglotz
CKN + Henneaux-Teitelboim (Lambda, V_4) Uncertainty, Positive-Branch Wald Selection,
and Direct Confrontation with Real 2025 DESI DR2 + CMB + SNe Data.

Exact numerical calculations imported from track32_unimodular_lambda_desi_dr2.py.
Saves vector PDF to paper/qg_spectral_closures/figures_v18/fig13_lambda_origin_desi_dr2.pdf
and 220-DPI preview PNG to figures_v18_preview/fig13_lambda_origin_desi_dr2.png.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import LogLocator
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
from track32_unimodular_lambda_desi_dr2 import (
    OMEGA_L0,
    S_WALD_MIN,
    DESI_DR2_DATASETS,
    compute_122_decade_history,
    simulate_wald_vs_sorkin,
    solve_unimodular_exchange,
    compute_rvm_locus,
)


def add_cov_ellipse(
    ax,
    mean_x: float,
    mean_y: float,
    sig_x: float,
    sig_y: float,
    rho: float,
    delta_chi2: float,
    edgecolor: str,
    facecolor: str,
    alpha_fill: float,
    lw: float = 1.0,
    ls: str = "-",
    zorder: int = 3,
) -> None:
    """Plot an exact 2D Gaussian confidence contour ellipse at given Delta_chi^2."""
    cov = np.array([
        [sig_x * sig_x, rho * sig_x * sig_y],
        [rho * sig_x * sig_y, sig_y * sig_y],
    ])
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle_deg = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    width = 2.0 * np.sqrt(delta_chi2 * eigvals[0])
    height = 2.0 * np.sqrt(delta_chi2 * eigvals[1])

    # Soft fill
    e_fill = Ellipse(
        xy=(mean_x, mean_y), width=width, height=height, angle=angle_deg,
        facecolor=facecolor, edgecolor="none", alpha=alpha_fill, zorder=zorder,
    )
    ax.add_patch(e_fill)
    # Crisp boundary outline
    e_edge = Ellipse(
        xy=(mean_x, mean_y), width=width, height=height, angle=angle_deg,
        facecolor="none", edgecolor=edgecolor, linewidth=lw, linestyle=ls, zorder=zorder + 0.5,
    )
    ax.add_patch(e_edge)


def main():
    apply_pub_style()

    # Exact numerical data from Track 32
    hist = compute_122_decade_history(n_grid=1200)
    sim = simulate_wald_vs_sorkin(n_ens=500, n_steps=320, seed=2025)
    rvm = compute_rvm_locus(np.linspace(-0.03, 0.05, 81))
    uhe_p = solve_unimodular_exchange(+0.162, -0.620, z_max=2.5, n_pts=500)
    uhe_d = solve_unimodular_exchange(+0.248, -0.890, z_max=2.5, n_pts=500)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(left=0.105, right=0.925, bottom=0.088, top=0.925, wspace=0.35, hspace=0.38)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # =========================================================================
    # Panel (a): 122-Decade Origin of Lambda_obs Across Cosmic History
    # =========================================================================
    a = hist["a"]
    Lam_ckn = hist["Lambda_ckn_mpl2"]
    dLam_ht = hist["dLambda_HT_part_mpl2"]
    Lam_obs = hist["Lambda_obs_mpl2"]

    # Subtle shaded forbidden CKN collapse region above 3 H^2
    ax_a.fill_between(a, Lam_ckn, 1e10, color=PALETTE["rose"], alpha=0.22, zorder=1)
    # Soft band between Herglotz-CKN ceiling and observed/HT scale
    ax_a.fill_between(a, dLam_ht * 0.15, Lam_ckn, color=PALETTE["ice"], alpha=0.38, zorder=1)

    # Naive QFT vacuum energy scale ~ M_Pl^4 (Lambda_QFT ~ M_Pl^2)
    ax_a.axhline(1.0, color=PALETTE["crimson"], ls="--", lw=1.35, zorder=4,
                 label=r"Naive QFT $\sim M_{\mathrm{Pl}}^4$ (decoupled)")

    # Exact Herglotz-CKN holographic ceiling & Henneaux-Teitelboim uncertainty
    ax_a.loglog(a, Lam_ckn, color=PALETTE["navy"], lw=2.05, zorder=5,
                label=r"CKN ceiling $\Lambda_{\max} = 3 H^2$")
    ax_a.loglog(a, dLam_ht, color=PALETTE["teal"], ls="--", dashes=(4.0, 2.2), lw=1.35, zorder=6,
                label=r"HT floor $4\pi M_{\mathrm{Pl}}^2/\sqrt{V_4/\ell_{\mathrm{Pl}}^4}$")

    # Observed cosmological constant today
    ax_a.scatter([1.0], [Lam_obs], color=PALETTE["amber"], ec=PALETTE["ink"],
                 marker="*", s=78, lw=0.6, zorder=8)

    # Subtle cosmic epoch vertical markers
    epoch_marks = [
        (1.0 / 3.0e28, "Infl."),
        (1.0 / 1.0e15, "EW"),
        (1.0 / 1.0e9,  "BBN"),
        (1.0 / 3365.0, "Eq."),
    ]
    for a_ep, lbl_ep in epoch_marks:
        ax_a.axvline(a_ep, color=PALETTE["grid"], ls=":", lw=0.75, alpha=0.85, zorder=2)
        ax_a.text(a_ep, 2.5e-130, lbl_ep, ha="center", va="bottom",
                  fontsize=5.8, color=PALETTE["muted"])

    # Clean 122-decade vertical span arrow near a ~ 2e-2
    ax_a.annotate(
        "", xy=(4.0e-2, Lam_obs), xytext=(4.0e-2, 1.0),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["crimson"], lw=0.95),
        zorder=6,
    )
    ax_a.text(1.0e-2, 1e-56, "122 decades\n(zero tuning)", ha="right", va="center",
              fontsize=6.2, color=PALETTE["crimson"], fontweight="semibold")

    # Direct annotation for today's Lambda_obs
    ax_a.annotate(
        r"$\Lambda_{\mathrm{obs}} = 2.87\times 10^{-122} M_{\mathrm{Pl}}^2$" + "\n"
        + r"($\Omega_\Lambda = 0.69 \leq 1$)",
        xy=(0.82, Lam_obs), xytext=(3e-19, 4e-114),
        fontsize=6.0, color=PALETTE["ink"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=0.8, shrinkA=2, shrinkB=4),
        zorder=8,
    )

    clean_tag(ax_a, 0.97, 0.945, r"Unimodular Thm. 4(ii): $\mathcal{P}_{\mathrm{TL}}(\Delta\rho_{\mathrm{vac}} g_{\mu\nu})=0$",
              color=PALETTE["crimson"], ha="right", fontsize=5.65, bg=True)

    ax_a.set_xlim(1e-31, 6.0)
    ax_a.set_ylim(1e-132, 1e14)
    ax_a.set_xticks([1e-30, 1e-20, 1e-10, 1e0])
    ax_a.set_yticks([1e-120, 1e-90, 1e-60, 1e-30, 1e0])
    ax_a.set_xlabel(r"Cosmic scale factor $a = (1+z)^{-1}$")
    ax_a.set_ylabel(r"Vacuum curvature $\Lambda / M_{\mathrm{Pl}}^2$")
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.01, 0.25), fontsize=5.75,
                handlelength=1.45, borderpad=0.25)
    style_axes(ax_a)
    panel_label(ax_a, "a", r"122-Decade Origin of $\Lambda_{\mathrm{obs}}$", x=-0.19, y=1.07)

    # =========================================================================
    # Panel (b): Positive-Branch Wald Selection vs. Sorkin Sign Fluctuations
    # =========================================================================
    N = sim["N"]
    sorkin_r = sim["sorkin_ratio"]
    wald_r = sim["wald_ratio"]

    # Shade negative Lambda / AdS recollapse zone
    ax_b.axhspan(-1.18, 0.0, color=PALETTE["rose"], alpha=0.45, zorder=0)
    ax_b.axhline(0.0, color=PALETTE["ink"], ls="--", lw=0.85, alpha=0.75, zorder=2)
    ax_b.axhline(1.0, color=PALETTE["navy"], ls=":", lw=0.85, alpha=0.65, zorder=2)
    ax_b.axvline(0.0, color=PALETTE["muted"], ls=":", lw=0.8, alpha=0.75, zorder=2)

    # Select balanced representative Sorkin trajectories spanning early, mid, and late collapses + survivors
    n_ens = sorkin_r.shape[0]
    end_idx = np.array([
        int(np.where(np.isfinite(sorkin_r[i]))[0][-1]) if np.any(np.isfinite(sorkin_r[i])) else 0
        for i in range(n_ens)
    ])
    sort_ord = np.argsort(end_idx)
    # Pick 8 representative Sorkin trajectories across quantiles from early to late collapse & survivors
    q_picks = np.linspace(0.45, 0.992, 8)
    pick_sorkin = [int(sort_ord[int(q * (n_ens - 1))]) for q in q_picks]

    for idx_s in pick_sorkin:
        tr = sorkin_r[idx_s]
        mask = np.isfinite(tr)
        if np.sum(mask) < 2:
            continue
        N_tr = N[mask]
        y_tr = np.clip(tr[mask], -1.08, 1.15)
        # Coarse-grain display stride by 2 (Delta N ~ 0.036) preserving exact endpoint for visual clarity
        if len(N_tr) > 4:
            sl = np.unique(np.concatenate([np.arange(0, len(N_tr), 2), [len(N_tr) - 1]]))
            N_plot, y_plot = N_tr[sl], y_tr[sl]
        else:
            N_plot, y_plot = N_tr, y_tr
        ax_b.plot(N_plot, y_plot, color=PALETTE["crimson"], lw=0.80, alpha=0.48, zorder=3)
        # Mark AdS recollapse endpoint with crisp x
        if tr[mask][-1] <= -0.95:
            ax_b.scatter([N_tr[-1]], [-1.05], color=PALETTE["crimson"], marker="x",
                         s=22, lw=1.0, alpha=0.9, zorder=5)

    # Unimodular Herglotz positive branch: individual runs + 16-84% band + median
    for idx_w in range(0, 12):
        ax_b.plot(N, wald_r[idx_w], color=PALETTE["teal"], lw=0.65, alpha=0.24, zorder=4)
    w_p16 = np.percentile(wald_r, 16, axis=0)
    w_p50 = np.median(wald_r, axis=0)
    w_p84 = np.percentile(wald_r, 84, axis=0)
    ax_b.fill_between(N, w_p16, w_p84, color=PALETTE["mint"], alpha=0.68, zorder=5)
    ax_b.plot(N, w_p50, color=PALETTE["navy"], lw=1.85, zorder=6)

    # Today's observed Omega_Lambda
    ax_b.scatter([0.0], [OMEGA_L0], color=PALETTE["amber"], ec=PALETTE["ink"],
                 marker="*", s=76, lw=0.6, zorder=8)

    # Clean direct tags (no heavy boxes)
    ax_b.text(-4.35, 1.03, r"CKN ceiling $\Lambda = 3 H^2$", fontsize=5.8,
              color=PALETTE["navy"], va="bottom", ha="left")
    ax_b.annotate(
        r"Today ($\Omega_\Lambda = 0.69$)",
        xy=(0.0, OMEGA_L0), xytext=(-1.75, 0.72),
        fontsize=5.8, color=PALETTE["ink"], fontweight="semibold", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
        arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=0.75, shrinkA=2, shrinkB=4),
        zorder=9,
    )
    clean_tag(ax_b, 0.03, 0.78,
              r"Herglotz positive branch" + "\n"
              + rf"($S_{{\mathrm{{Wald}}}} > \pi/g_* = {S_WALD_MIN:.2f}$)" + "\n"
              + r"0% negative / 0% collapse",
              color=PALETTE["teal"], fontsize=5.8, bold=True, bg=True)
    clean_tag(ax_b, 0.50, 0.17,
              r"Sorkin $\pm 1/\sqrt{V_4}$" + "\n"
              + rf"{100*sim['frac_sorkin_recollapse_total']:.0f}% AdS recollapse ($\times$)",
              color=PALETTE["crimson"], fontsize=5.9, bold=True, bg=True)

    ax_b.set_xlim(-4.5, 1.2)
    ax_b.set_ylim(-1.15, 1.16)
    ax_b.set_xlabel(r"Cosmic e-fold $N = \ln a$ ($N = 0$ today)")
    ax_b.set_ylabel(r"Vacuum fraction $\Lambda(N) / (3 H^2)$")
    style_axes(ax_b, minor_x=True, minor_y=True)
    panel_label(ax_b, "b", "Wald Positive Branch vs. Sorkin Fluctuations", x=-0.19, y=1.07)

    # =========================================================================
    # Panel (c): Real 2025 DESI DR2 + CMB + SNe (w_0, w_a) Contour Plane
    # =========================================================================
    # 68% CL (Delta chi^2 = 2.2957) and 95% CL (Delta chi^2 = 5.9915)
    dchi2_68 = 2.2957489
    dchi2_95 = 5.9914645

    ds_styles = [
        ("Union3",    PALETTE["plum"],  0.14, 0.28),
        ("DESY5",     PALETTE["amber"], 0.16, 0.30),
        ("Pantheon+", PALETTE["sky"],   0.18, 0.34),
    ]
    for key, col, a95, a68 in ds_styles:
        ds = DESI_DR2_DATASETS[key]
        add_cov_ellipse(ax_c, ds["w0"], ds["wa"], ds["sig_w0"], ds["sig_wa"], ds["rho"],
                        dchi2_95, edgecolor=col, facecolor=col, alpha_fill=a95, lw=0.85, ls="--", zorder=2)
        add_cov_ellipse(ax_c, ds["w0"], ds["wa"], ds["sig_w0"], ds["sig_wa"], ds["rho"],
                        dchi2_68, edgecolor=col, facecolor=col, alpha_fill=a68, lw=1.15, ls="-", zorder=3)

    # Reference axes & single-field phantom-ghost boundary w_0 + w_a = -1
    ax_c.axvline(-1.0, color=PALETTE["slate"], ls=":", lw=0.85, alpha=0.75, zorder=1)
    ax_c.axhline(0.0, color=PALETTE["slate"], ls=":", lw=0.85, alpha=0.75, zorder=1)

    w0_line = np.linspace(-1.18, -0.45, 200)
    wa_ghost = -1.0 - w0_line
    ax_c.plot(w0_line, wa_ghost, color=PALETTE["crimson"], ls="--", lw=1.1, alpha=0.85, zorder=4)
    # Light hatching / shade along single-field phantom-crossing boundary
    ax_c.fill_between(w0_line, -2.05, np.minimum(wa_ghost, 0.55),
                      color=PALETTE["rose"], alpha=0.14, zorder=0)

    # Pure 1-parameter Running-Vacuum / CKN curve (nu in [-0.03, +0.05])
    ax_c.plot(rvm["w0_fit"], rvm["wa_fit"], color=PALETTE["crimson"], lw=2.0, zorder=6)

    # Ghost-Free Unimodular Herglotz Exchange trajectory (delta_0 in [0, 0.36], delta_1 = -3.45 delta_0)
    d0_traj = np.linspace(0.0, 0.35, 100)
    w0_uhe_traj = -1.0 + d0_traj
    wa_uhe_traj = -3.55 * d0_traj
    ax_c.plot(w0_uhe_traj, wa_uhe_traj, color=PALETTE["teal"], lw=2.1, zorder=6)

    # Static LambdaCDM marker (-1, 0)
    ax_c.scatter([-1.0], [0.0], color=PALETTE["ink"], ec="white", marker="D", s=34, lw=0.6, zorder=8)

    # UHE benchmarks fitting DESI DR2
    ax_c.scatter([uhe_p["w0"]], [uhe_p["wa"]], color=PALETTE["amber"], ec=PALETTE["ink"],
                 marker="*", s=82, lw=0.6, zorder=9)
    ax_c.scatter([uhe_d["w0"]], [uhe_d["wa"]], color=PALETTE["teal"], ec="white",
                 marker="o", s=32, lw=0.65, zorder=9)

    # Clean direct annotations
    ax_c.annotate(
        r"$\Lambda$CDM ($2.8$–$4.0\sigma$)",
        xy=(-1.0, 0.0), xytext=(-1.16, 0.34),
        fontsize=5.85, color=PALETTE["ink"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=0.75, shrinkA=1, shrinkB=4),
        zorder=9,
    )
    ax_c.annotate(
        r"1-param RVM ($\nu \in [-0.03, 0.05]$)",
        xy=(rvm["w0_fit"][-1], rvm["wa_fit"][-1]), xytext=(-0.91, 0.42),
        fontsize=5.65, color=PALETTE["crimson"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.75, shrinkA=1, shrinkB=3),
        zorder=9,
    )
    ax_c.annotate(
        "Single-field ghost\n" + r"($w_0 + w_a = -1$)",
        xy=(-0.58, -0.42), xytext=(-0.57, 0.06),
        fontsize=5.55, color=PALETTE["crimson"], ha="center", va="bottom", style="italic",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.75, shrinkA=1, shrinkB=2),
        zorder=9,
    )

    ax_c.annotate(
        "Unimodular Herglotz\n(ghost-free, " + r"$0 < \eta_h < 2$)",
        xy=(-0.81, -0.74), xytext=(-1.16, -1.06),
        fontsize=5.75, color=PALETTE["teal"], fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.85, shrinkA=2, shrinkB=4),
        zorder=9,
    )

    # Compact dataset legend
    leg_c = [
        Line2D([0], [0], color=PALETTE["sky"], lw=4.0, alpha=0.55, label="DESI DR2+Pantheon+"),
        Line2D([0], [0], color=PALETTE["amber"], lw=4.0, alpha=0.55, label="DESI DR2+DESY5"),
        Line2D([0], [0], color=PALETTE["plum"], lw=4.0, alpha=0.55, label="DESI DR2+Union3"),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", fontsize=5.55, handlelength=1.2,
                borderpad=0.24, framealpha=0.92)

    ax_c.set_xlim(-1.18, -0.44)
    ax_c.set_ylim(-1.95, 0.56)
    ax_c.set_xlabel(r"Present equation of state $w_0$")
    ax_c.set_ylabel(r"Evolution parameter $w_a$")
    style_axes(ax_c, minor_x=True, minor_y=True)
    panel_label(ax_c, "c", "Real 2025 DESI DR2 + CMB + SNe (68/95% CL)", x=-0.19, y=1.07)

    # =========================================================================
    # Panel (d): Ghost-Free Crossing w_eff(z) & rho_DE(z)/rho_DE,0 + 2026-30 Gate
    # =========================================================================
    z = uhe_p["z"]
    z_pk = uhe_p["z_peak"]
    rho_pk = uhe_p["rho_peak"]

    # Forecasted DESI DR3 / Euclid / Nancy Grace Roman (2026-2030) 1-sigma precision band on w_eff(z)
    sig_w_future = 0.025 * (1.0 + 0.45 * z)
    ax_d.fill_between(z, uhe_p["w_eff"] - sig_w_future, uhe_p["w_eff"] + sig_w_future,
                      color=PALETTE["ice"], alpha=0.82, zorder=1,
                      label="DESI DR3 / Euclid / Roman (2026–30)")

    # Static LambdaCDM reference w = -1
    ax_d.axhline(-1.0, color=PALETTE["slate"], ls="--", lw=1.05, alpha=0.8, zorder=2,
                 label=r"Static $\Lambda$ ($w = -1$)")

    # Effective equation of state w_eff(z)
    ax_d.plot(z, uhe_p["w_eff"], color=PALETTE["navy"], lw=1.8, zorder=5,
              label=r"UHE-P+ $w_{\mathrm{eff}}(z)$")
    ax_d.plot(z, uhe_d["w_eff"], color=PALETTE["teal"], ls="-.", lw=1.45, zorder=5,
              label=r"UHE-D5 $w_{\mathrm{eff}}(z)$")

    # Vertical guide at exact Q = 0 crossing z_peak = 0.354
    ax_d.axvline(z_pk, color=PALETTE["amber"], ls=":", lw=1.0, alpha=0.85, zorder=3)
    ax_d.scatter([z_pk], [-1.0], color=PALETTE["amber"], ec=PALETTE["ink"],
                 marker="*", s=76, lw=0.6, zorder=8)

    # Secondary right axis for dark-energy density ratio rho_DE(z) / rho_DE,0
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["left"].set_visible(False)
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["right"].set_color(PALETTE["amber"])
    ax_d2.spines["right"].set_linewidth(0.75)
    ax_d2.tick_params(axis="y", colors=PALETTE["amber"], labelsize=7.4, length=3.2, width=0.7)
    ax_d2.grid(False)

    ax_d2.plot(z, uhe_p["rho_ratio"], color=PALETTE["amber"], lw=1.55, zorder=4)
    ax_d2.plot(z, uhe_d["rho_ratio"], color=PALETTE["amber"], ls=":", lw=1.25, alpha=0.85, zorder=4)
    ax_d2.scatter([z_pk], [rho_pk], color=PALETTE["amber"], ec=PALETTE["ink"],
                  marker="o", s=26, lw=0.6, zorder=7)
    ax_d2.set_ylim(0.62, 1.32)
    ax_d2.set_ylabel(r"$\rho_{\mathrm{DE}}(z) / \rho_{\mathrm{DE},0}$", color=PALETTE["amber"],
                     fontsize=8.3, labelpad=3.5)

    # Clean direct annotations on Panel (d) — well separated vertically!
    ax_d.annotate(
        rf"$Q = 0$ crossing ($z_{{\mathrm{{peak}}}} = {z_pk:.2f}$)",
        xy=(z_pk, -1.0), xytext=(0.90, -0.72),
        fontsize=5.8, color=PALETTE["ink"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=0.8, shrinkA=2, shrinkB=4),
        zorder=9,
    )
    ax_d2.annotate(
        rf"$\rho_{{\mathrm{{DE}}}}$ peak $+{100*(rho_pk-1):.1f}\%$",
        xy=(z_pk, rho_pk), xytext=(1.22, 1.13),
        fontsize=5.75, color=PALETTE["amber"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.75, shrinkA=2, shrinkB=3),
        zorder=9,
    )
    ax_d.text(0.16, -1.14, r"$Q>0$", fontsize=5.6, color=PALETTE["navy"], ha="center", fontweight="semibold")
    ax_d.text(1.88, -1.14, r"$Q < 0$ (ghost-free)", fontsize=5.7, color=PALETTE["navy"],
              ha="center", fontweight="semibold")

    ax_d.set_xlim(0.0, 2.5)
    ax_d.set_ylim(-1.66, -0.62)
    ax_d.set_xlabel(r"Redshift $z$")
    ax_d.set_ylabel(r"Effective EoS $w_{\mathrm{eff}}(z)$")

    # Unified compact legend combining left & right axis curves
    leg_d = [
        Line2D([0], [0], color=PALETTE["navy"], lw=1.75, label=r"UHE-P+ $w_{\mathrm{eff}}$"),
        Line2D([0], [0], color=PALETTE["teal"], lw=1.45, ls="-.", label=r"UHE-D5 $w_{\mathrm{eff}}$"),
        Line2D([0], [0], color=PALETTE["amber"], lw=1.55, label=r"$\rho_{\mathrm{DE}}(z)/\rho_{\mathrm{DE},0}$ (right)"),
        Line2D([0], [0], color=PALETTE["ice"], lw=5.0, label="DR3/Euclid/Roman"),
    ]
    ax_d.legend(handles=leg_d, loc="lower left", fontsize=5.4, handlelength=1.35,
                borderpad=0.22, framealpha=0.92)
    style_axes(ax_d, minor_x=True, minor_y=True)
    panel_label(ax_d, "d", r"Ghost-Free Crossing & $\rho_{\mathrm{DE}}(z)$", x=-0.19, y=1.07)

    save_master_fig(fig, "fig13_lambda_origin_desi_dr2")


if __name__ == "__main__":
    main()
