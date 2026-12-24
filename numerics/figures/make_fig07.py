#!/usr/bin/env python3
"""Master Figure 7: Constructive IR-UV Duality, Large-N_v Contraction,
4D Phase-Cell Localization, and Uniform Faddeev-Popov Ellipticity (Thm. 3(iv)).

Exact numerical calculations from:
  - track28_large_nv_ir_freedom_rg_contraction.py (panels a, b)
  - track29_phase_cell_bphz_fp_ghost.py (panels c, d)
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

trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# =============================================================================
# 1. Exact Track 28 Calculations (Large-N_v GK Limit & 40-Scale IR-UV Duality)
# =============================================================================
V_KP = np.arange(1, 100, dtype=np.float64)
LOG_FACT = np.array(
    [np.sum(np.log(np.arange(1, int(v) + 1, dtype=np.float64))) for v in V_KP]
)
CAYLEY_COEFF = np.exp((V_KP - 2.0) * np.log(V_KP) - LOG_FACT)


def U_cayley(x: float) -> float:
    return float(np.sum(CAYLEY_COEFF * (x ** V_KP)))


def kotecky_preiss_ratio(g_eff: float) -> float:
    a_max = np.log(1.0 / (np.e * g_eff)) - 1e-6
    if a_max <= 1e-4:
        return np.inf
    a_grid = np.linspace(1e-3, a_max, 600)
    vals = np.array([U_cayley(g_eff * np.exp(a0)) / a0 for a0 in a_grid])
    idx = int(np.argmin(vals))
    lo = a_grid[max(0, idx - 2)]
    hi = a_grid[min(len(a_grid) - 1, idx + 2)]
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(45):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if U_cayley(g_eff * np.exp(c)) / c < U_cayley(g_eff * np.exp(d)) / d:
            hi = d
        else:
            lo = c
    a_opt = 0.5 * (lo + hi)
    return U_cayley(g_eff * np.exp(a_opt)) / a_opt


def compute_track28():
    G2_PURE_GR = 0.9354
    G_STAR_0 = float(np.sqrt(G2_PURE_GR))
    ETA_SC_0 = 0.17553
    X_SC_0 = ETA_SC_0 / (2.0 - ETA_SC_0)

    M_RG = 2.0
    M_INV2 = M_RG ** (-2)
    C_NL = 1.0
    C_GN = 3.0
    TOWER_FAC = 4.0 / 3.0
    POL_FAC = 2.0

    Nv_arr = np.arange(0, 201, dtype=np.float64)
    scale_denom = 1.0 + (4.0 / 21.0) * Nv_arr

    g_star_arr = G_STAR_0 / scale_denom
    X_nv = X_SC_0 / scale_denom
    eta2_arr = (2.0 * X_nv) / (1.0 + X_nv)
    Z0_arr = 1.0 - 0.25 * eta2_arr
    g_eff_arr = (
        (g_star_arr ** 2 * Z0_arr ** 2)
        / (16.0 * np.pi ** 2)
        * POL_FAC
        * C_GN
        * TOWER_FAC
    )
    K_kp_arr = np.array([kotecky_preiss_ratio(float(ge)) for ge in g_eff_arr])
    L_irr_arr = M_INV2 + C_NL * g_star_arr
    Nv_crit_int = int(Nv_arr[np.where(L_irr_arr < 1.0)[0][0]])
    assert Nv_crit_int == 2

    # 40-scale IR-to-UV RG trajectory
    j_int = np.arange(-20, 21, dtype=np.float64)
    j_fine = np.linspace(-20.0, 20.0, 1200)
    k_ratio_int = 2.0 ** j_int
    k_ratio_fine = 2.0 ** j_fine

    g_gr_int = G_STAR_0 * (k_ratio_int ** 2) / (1.0 + k_ratio_int ** 2)
    g_gr_fine = G_STAR_0 * (k_ratio_fine ** 2) / (1.0 + k_ratio_fine ** 2)

    G_STAR_50 = float(g_star_arr[50])
    g_nv50_int = G_STAR_50 * (k_ratio_int ** 2) / (1.0 + k_ratio_int ** 2)
    g_nv50_fine = G_STAR_50 * (k_ratio_fine ** 2) / (1.0 + k_ratio_fine ** 2)

    B0_SU3 = 11.0 / (4.0 * np.pi)
    J_POLE_QCD = -6.0
    LAMBDA_QCD_RATIO = 2.0 ** J_POLE_QCD

    j_ym_fine = np.linspace(J_POLE_QCD + 0.035, 20.0, 900)
    k_ym_fine = 2.0 ** j_ym_fine
    alpha_s_fine = 1.0 / (B0_SU3 * np.log((k_ym_fine / LAMBDA_QCD_RATIO) ** 2))

    j_ym_int = j_int[j_int > J_POLE_QCD]
    k_ym_int = 2.0 ** j_ym_int
    alpha_s_int = 1.0 / (B0_SU3 * np.log((k_ym_int / LAMBDA_QCD_RATIO) ** 2))

    return dict(
        Nv_arr=Nv_arr,
        g_star_arr=g_star_arr,
        eta2_arr=eta2_arr,
        K_kp_arr=K_kp_arr,
        L_irr_arr=L_irr_arr,
        M_INV2=M_INV2,
        Nv_crit_int=Nv_crit_int,
        j_int=j_int,
        j_fine=j_fine,
        g_gr_int=g_gr_int,
        g_gr_fine=g_gr_fine,
        g_nv50_int=g_nv50_int,
        g_nv50_fine=g_nv50_fine,
        J_POLE_QCD=J_POLE_QCD,
        j_ym_fine=j_ym_fine,
        alpha_s_fine=alpha_s_fine,
        j_ym_int=j_ym_int,
        alpha_s_int=alpha_s_int,
    )


# =============================================================================
# 2. Exact Track 29 Calculations (4D Phase-Cell Localization & FP Ellipticity)
# =============================================================================
T_GRID = np.linspace(0.0, 8.0, 401)
COSH_T = np.cosh(T_GRID)


def bessel_k1(z):
    z_arr = np.asarray(z, dtype=np.float64)
    arg = z_arr[..., None] * COSH_T
    return trapz_fn(np.exp(-arg) * COSH_T, T_GRID, axis=-1)


def compute_track29():
    ETA2 = 0.1755
    M_SCALE = 2.0
    J_SCALES = [0, 1, 2, 3, 4]
    X_GRID = np.linspace(0.1, 8.0, 160)
    gl_x, gl_w = np.polynomial.legendre.leggauss(96)

    slice_profiles = {}
    for j in J_SCALES:
        a_mu2 = M_SCALE ** (2 * j)
        b_mu2 = M_SCALE ** (2 * (j + 1))
        mid = 0.5 * (a_mu2 + b_mu2)
        half = 0.5 * (b_mu2 - a_mu2)

        mu2 = mid + half * gl_x
        w_mu2 = half * gl_w
        mu = np.sqrt(mu2)
        spec_density = mu ** (-2.0 + ETA2)
        W_j = float(np.sum(w_mu2 * spec_density))

        r_vals = X_GRID / (M_SCALE ** j)
        K1_mat = bessel_k1(r_vals[:, None] * mu[None, :])
        integrand = (
            spec_density[None, :]
            * (mu[None, :] * K1_mat)
            / (4.0 * np.pi ** 2 * r_vals[:, None])
        )
        C_j = np.sum(w_mu2[None, :] * integrand, axis=1)
        slice_profiles[j] = (r_vals ** 2) * C_j / W_j

    ref_profile = slice_profiles[0]
    max_collapse_err = max(
        float(np.max(np.abs(slice_profiles[j] - ref_profile) / ref_profile))
        for j in J_SCALES[1:]
    )
    C0_exact = float(np.max(ref_profile * np.exp(X_GRID)))
    exp_envelope = C0_exact * np.exp(-X_GRID)

    c_grid = np.linspace(0.8, 3.0, 221)
    c_cell_4d = lambda c: ((1.0 + np.exp(-c)) / (1.0 - np.exp(-c))) ** 4
    c_cell_vals = c_cell_4d(c_grid)
    c_cell_at_1 = float(c_cell_4d(1.0))
    c_cell_at_2 = float(c_cell_4d(2.0))

    # Ensemble of N = 10,000 random traceless symmetric 4x4 metrics
    rng = np.random.default_rng(20261224)
    N_ENSEMBLE = 10000
    A = rng.normal(0.0, 1.0 / np.sqrt(4.0), size=(N_ENSEMBLE, 4, 4))
    H_ens = 0.5 * (A + np.swapaxes(A, 1, 2))
    tr = np.trace(H_ens, axis1=1, axis2=2) / 4.0
    H_ens -= tr[:, None, None] * np.eye(4)[None, :, :]

    evals_H = np.linalg.eigvalsh(H_ens)
    op_norms = np.max(np.abs(evals_H), axis=1)
    kappa_scan = np.linspace(0.05, 1.80, 36)

    exp_min_emp, exp_med_emp, exp_bnd_min, exp_zero_frac = [], [], [], []
    lin_p05_emp, lin_med_emp, lin_p95_emp, lin_zero_frac = [], [], [], []
    for kap in kappa_scan:
        lam_min_ginv = np.exp(-kap * evals_H[:, 3])
        thm_bnd = np.exp(-kap * op_norms)
        exp_min_emp.append(float(np.min(lam_min_ginv)))
        exp_med_emp.append(float(np.median(lam_min_ginv)))
        exp_bnd_min.append(float(np.min(thm_bnd)))
        exp_zero_frac.append(float(np.mean(lam_min_ginv <= 0.0)))

        lam_min_lin = 1.0 + kap * evals_H[:, 0]
        lin_p05_emp.append(float(np.percentile(lam_min_lin, 5)))
        lin_med_emp.append(float(np.median(lam_min_lin)))
        lin_p95_emp.append(float(np.percentile(lam_min_lin, 95)))
        lin_zero_frac.append(float(np.mean(lam_min_lin <= 0.0)))

    ric_norm_ratio = np.maximum(0.5 * kappa_scan, 0.5 * (kappa_scan ** 2))
    bl_gap_ratio = np.exp(-kappa_scan) - ric_norm_ratio

    kap_fine = np.linspace(0.0, 1.5, 15001)
    bl_fine = np.exp(-kap_fine) - np.maximum(0.5 * kap_fine, 0.5 * (kap_fine ** 2))
    kappa_bl_crit = float(kap_fine[np.argmin(np.abs(bl_fine))])

    return dict(
        X_GRID=X_GRID,
        slice_profiles=slice_profiles,
        exp_envelope=exp_envelope,
        C0_exact=C0_exact,
        max_collapse_err=max_collapse_err,
        ETA2=ETA2,
        c_grid=c_grid,
        c_cell_vals=c_cell_vals,
        c_cell_at_1=c_cell_at_1,
        c_cell_at_2=c_cell_at_2,
        kappa_scan=kappa_scan,
        exp_min_emp=np.array(exp_min_emp),
        exp_med_emp=np.array(exp_med_emp),
        exp_bnd_min=np.array(exp_bnd_min),
        exp_zero_frac=np.array(exp_zero_frac),
        lin_p05_emp=np.array(lin_p05_emp),
        lin_med_emp=np.array(lin_med_emp),
        lin_p95_emp=np.array(lin_p95_emp),
        lin_zero_frac=np.array(lin_zero_frac),
        bl_gap_ratio=bl_gap_ratio,
        kappa_bl_crit=kappa_bl_crit,
    )


def main() -> None:
    apply_pub_style()
    t28 = compute_track28()
    t29 = compute_track29()

    print(
        f"Audit Fig 7: L_irr(2)={t28['L_irr_arr'][2]:.4f}, "
        f"L_irr(50)={t28['L_irr_arr'][50]:.4f}, "
        f"collapse_err={t29['max_collapse_err']:.2e}, "
        f"kappa_BL={t29['kappa_bl_crit']:.3f}, "
        f"lin_loss(1.8)={t29['lin_zero_frac'][-1]*100:.1f}%"
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(7.2, 5.4),
        gridspec_kw=dict(hspace=0.38, wspace=0.30),
    )
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): 40-Scale IR-UV Duality (Herglotz Gravity vs. 4D SU(3) YM)
    # =========================================================================
    ax_a.set_yscale("log")
    ax_a.axvspan(-20.8, t28["J_POLE_QCD"], color=PALETTE["rose"], alpha=0.65, zorder=0)
    ax_a.axvline(t28["J_POLE_QCD"], color=PALETTE["crimson"], ls=":", lw=1.1, zorder=1)
    ax_a.axvline(0.0, color=PALETTE["muted"], ls="--", lw=0.9, alpha=0.75, zorder=1)

    ax_a.plot(
        t28["j_ym_fine"], t28["alpha_s_fine"], "--", color=PALETTE["crimson"], lw=1.6,
        label=r"4D $SU(3)$ YM $\alpha_s$", zorder=4,
    )
    ax_a.plot(
        t28["j_ym_int"][::3], t28["alpha_s_int"][::3], "^", color=PALETTE["crimson"],
        ms=3.3, mec="white", mew=0.4, ls="None", zorder=5,
    )

    ax_a.plot(
        t28["j_fine"], t28["g_gr_fine"], "-", color=PALETTE["navy"], lw=1.75,
        label=r"Herglotz GR ($N_v{=}0$)", zorder=4,
    )
    ax_a.plot(
        t28["j_int"][::4], t28["g_gr_int"][::4], "o", color=PALETTE["navy"],
        ms=3.2, mec="white", mew=0.4, ls="None", zorder=5,
    )

    ax_a.plot(
        t28["j_fine"], t28["g_nv50_fine"], "-", color=PALETTE["teal"], lw=1.65,
        label=r"Herglotz ($N_v{=}50$)", zorder=4,
    )
    ax_a.plot(
        t28["j_int"][::4], t28["g_nv50_int"][::4], "s", color=PALETTE["teal"],
        ms=3.0, mec="white", mew=0.4, ls="None", zorder=5,
    )

    clean_tag(
        ax_a, 0.17, 0.93, "YM IR pole\n" r"($k \leq \Lambda_{\mathrm{QCD}}$)",
        color=PALETTE["crimson"], ha="center", va="top", fontsize=6.6, bold=True,
    )
    ax_a.text(
        1.0, 3.0, r"$k = M_*$",
        color=PALETTE["muted"], ha="left", va="bottom", fontsize=6.7,
    )
    ax_a.annotate(
        r"$g_j \propto 2^{2j} \to 0$" "\n" r"IR sum $< \frac{4}{3}g_*$",
        xy=(-9.5, t28["g_gr_int"][10]), xytext=(1.5, 1.5e-6),
        fontsize=6.6, color=PALETTE["navy"], ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.85,
                        connectionstyle="arc3,rad=-0.14"),
        zorder=6,
    )

    ax_a.set_xlim(-20.8, 20.8)
    ax_a.set_ylim(2e-14, 55.0)
    ax_a.set_xticks([-20, -10, -6, 0, 10, 20])
    ax_a.set_yticks([1e-12, 1e-8, 1e-4, 1e0])
    ax_a.set_xlabel(r"RG scale $j = \log_2(k/M_*)$")
    ax_a.set_ylabel(r"Coupling $g(k_j),\; \alpha_s(k_j)$")
    ax_a.legend(loc="lower right", fontsize=6.5, framealpha=0.92, handlelength=1.5)
    style_axes(ax_a)
    panel_label(ax_a, "a", "40-Scale IR–UV Duality (Thm. 3(iv))", x=-0.16, y=1.05)

    # =========================================================================
    # Panel (b): Large-N_v Gawedzki-Kupiainen Contraction
    # =========================================================================
    ax_b.set_xscale("symlog", linthresh=2.0, linscale=0.65)
    ax_b.set_yscale("log")
    ax_b.axhspan(3e-5, 1.0, color=PALETTE["mint"], alpha=0.60, zorder=0)
    ax_b.axhline(1.0, color=PALETTE["teal"], ls="--", lw=1.15, zorder=2)
    ax_b.axhline(t28["M_INV2"], color=PALETTE["slate"], ls=":", lw=1.0, zorder=2)

    ax_b.plot(
        t28["Nv_arr"], t28["L_irr_arr"], "-", color=PALETTE["crimson"], lw=1.75,
        label=r"$L_{\mathrm{irr}}(N_v)$", zorder=5,
    )
    ax_b.plot(
        t28["Nv_arr"], t28["g_star_arr"], "-", color=PALETTE["navy"], lw=1.65,
        label=r"$g_*(N_v)$", zorder=4,
    )
    ax_b.plot(
        t28["Nv_arr"], t28["eta2_arr"], "--", color=PALETTE["amber"], lw=1.5,
        label=r"$\eta_2^*(N_v)$", zorder=4,
    )
    ax_b.plot(
        t28["Nv_arr"], t28["K_kp_arr"], "-.", color=PALETTE["teal"], lw=1.6,
        label=r"$\mathcal{K}_{\mathrm{KP}}(N_v)$", zorder=5,
    )

    ax_b.axvline(2.0, color=PALETTE["crimson"], ls=":", lw=0.85, alpha=0.65, zorder=1)
    ax_b.plot(
        [2.0], [t28["L_irr_arr"][2]], "D", color=PALETTE["crimson"], ms=4.3,
        mec="white", mew=0.5, zorder=7,
    )
    ax_b.plot(
        [50.0], [t28["L_irr_arr"][50]], "o", color=PALETTE["navy"], ms=4.5,
        mec="white", mew=0.5, zorder=7,
    )

    ax_b.text(
        15.5, 0.92, r"$\mathcal{K}_{\mathrm{KP}},\, L_{\mathrm{irr}} < 1$",
        color=PALETTE["teal"], ha="left", va="top", fontsize=6.2, fontweight="semibold",
    )
    ax_b.text(
        212.0, 0.195, r"Floor $M^{-2}=0.25$",
        color=PALETTE["slate"], ha="right", va="top", fontsize=6.3,
    )
    ax_b.annotate(
        r"$N_{v,\mathrm{crit}} = 2$" "\n" r"($L_{\mathrm{irr}}=0.95$)",
        xy=(2.0, t28["L_irr_arr"][2]), xytext=(3.8, 2.55),
        fontsize=6.4, color=PALETTE["crimson"], ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.85,
                        connectionstyle="arc3,rad=-0.16"),
        zorder=8,
    )
    ax_b.annotate(
        r"$N_v = 50$" "\n" r"$L_{\mathrm{irr}} = 0.34$",
        xy=(50.0, t28["L_irr_arr"][50]), xytext=(90.0, 2.45),
        fontsize=6.4, color=PALETTE["navy"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.85,
                        connectionstyle="arc3,rad=-0.10"),
        zorder=8,
    )

    ax_b.set_xlim(-0.15, 225.0)
    ax_b.set_ylim(3.5e-5, 5.2)
    ax_b.set_xticks([0, 1, 2, 5, 13, 50, 200])
    ax_b.set_xticklabels(["0", "1", "2", "5", "13", "50", "200"])
    ax_b.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    ax_b.set_xlabel(r"Gauge bosons $N_v$ ($N_s = N_f = 0$)")
    ax_b.set_ylabel(r"Contraction & coupling norms")
    ax_b.legend(loc="lower left", fontsize=6.5, framealpha=0.92, ncol=2,
                columnspacing=0.8, handlelength=1.4)
    style_axes(ax_b)
    panel_label(ax_b, "b", r"Large-$N_v$ GK Contraction", x=-0.16, y=1.05)

    # =========================================================================
    # Panel (c): 4D Euclidean Phase-Cell Localization of OS-Positive Slices
    # =========================================================================
    ax_c.semilogy(
        t29["X_GRID"], t29["exp_envelope"], "--", color=PALETTE["teal"], lw=1.45,
        label=rf"$C_0 e^{{-M^j r}}$ ($C_0={t29['C0_exact']:.3f}$)", zorder=5,
    )
    ax_c.semilogy(
        t29["X_GRID"], t29["slice_profiles"][0], "-", color=PALETTE["navy"], lw=1.75,
        label=r"$j=0$", zorder=4,
    )
    marker_specs = [
        (1, "o", PALETTE["sky"],     3, 18, r"$j=1$"),
        (2, "s", PALETTE["amber"],   7, 18, r"$j=2$"),
        (3, "^", PALETTE["plum"],   11, 18, r"$j=3$"),
        (4, "D", PALETTE["crimson"], 15, 18, r"$j=4$"),
    ]
    for j, mk, col, start, step, lbl in marker_specs:
        idx_sub = np.arange(start, len(t29["X_GRID"]), step)
        ax_c.semilogy(
            t29["X_GRID"][idx_sub], t29["slice_profiles"][j][idx_sub],
            marker=mk, ls="None", color=col, ms=3.5, mec="white", mew=0.4,
            label=lbl, zorder=6,
        )

    clean_tag(
        ax_c, 0.04, 0.40,
        "Universal collapse:\n" r"rel. diff $= 5.4\times 10^{-16}$",
        color=PALETTE["ink"], ha="left", va="center", fontsize=6.5, bg=True,
    )

    ax_c.set_xlim(0.0, 8.2)
    ax_c.set_ylim(2.0e-6, 1.4e-1)
    ax_c.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax_c.set_xlabel(r"Rescaled separation $M^j r$")
    ax_c.set_ylabel(r"$r^2 C_j^{\mathrm{OS}}(r) / W_j$")
    ax_c.legend(loc="lower left", fontsize=6.3, framealpha=0.92, ncol=2,
                columnspacing=0.7, handlelength=1.35)
    style_axes(ax_c, minor_x=True)
    panel_label(ax_c, "c", "4D Phase-Cell Localization", x=-0.16, y=1.05)

    # Compact editorial inset for scale-independent C_{cell,4}(c)
    ax_c_ins = ax_c.inset_axes([0.52, 0.54, 0.45, 0.42])
    ax_c_ins.semilogy(t29["c_grid"], t29["c_cell_vals"], "-", color=PALETTE["navy"], lw=1.45)
    ax_c_ins.semilogy([1.0], [t29["c_cell_at_1"]], "o", color=PALETTE["crimson"],
                      ms=3.8, mec="white", mew=0.45, zorder=5)
    ax_c_ins.semilogy([2.0], [t29["c_cell_at_2"]], "s", color=PALETTE["teal"],
                      ms=3.8, mec="white", mew=0.45, zorder=5)
    ax_c_ins.annotate(
        rf"$c{{=}}1$: {t29['c_cell_at_1']:.1f}",
        xy=(1.0, t29["c_cell_at_1"]), xytext=(1.38, 28.0),
        fontsize=5.8, color=PALETTE["crimson"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.65),
    )
    ax_c_ins.annotate(
        rf"$c{{=}}2$: {t29['c_cell_at_2']:.2f}",
        xy=(2.0, t29["c_cell_at_2"]), xytext=(2.05, 7.6),
        fontsize=5.8, color=PALETTE["teal"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.65),
    )
    ax_c_ins.set_xlim(0.75, 3.05)
    ax_c_ins.set_ylim(1.1, 80.0)
    ax_c_ins.set_xticks([1, 2, 3])
    ax_c_ins.set_yticks([2, 10, 50])
    ax_c_ins.set_yticklabels(["2", "10", "50"])
    ax_c_ins.set_xlabel(r"Decay $c$", fontsize=6.1, labelpad=1.2)
    ax_c_ins.set_ylabel(r"$C_{\mathrm{cell},4}$", fontsize=6.1, labelpad=1.2)
    ax_c_ins.tick_params(labelsize=5.8, length=2.2, pad=1.5)
    style_axes(ax_c_ins)

    # =========================================================================
    # Panel (d): Uniform Faddeev-Popov Ellipticity & Bochner-Lichnerowicz Window
    # =========================================================================
    ax_d.axhspan(-1.85, 0.0, color=PALETTE["rose"], alpha=0.55, zorder=0)
    ax_d.axvspan(0.05, t29["kappa_bl_crit"], color=PALETTE["mint"], alpha=0.50, zorder=0)
    ax_d.axhline(0.0, color=PALETTE["ink"], lw=0.95, zorder=2)
    ax_d.axvline(t29["kappa_bl_crit"], color=PALETTE["teal"], ls=":", lw=1.05, zorder=2)

    ax_d.fill_between(
        t29["kappa_scan"], t29["lin_p05_emp"], t29["lin_p95_emp"],
        color=PALETTE["crimson"], alpha=0.14, zorder=1,
    )
    ax_d.plot(
        t29["kappa_scan"], t29["lin_med_emp"], "--", color=PALETTE["crimson"], lw=1.65,
        label=r"Linear $I+\kappa h$ (95.2% loss)", zorder=4,
    )
    ax_d.plot(
        t29["kappa_scan"], t29["exp_med_emp"], "-", color=PALETTE["navy"], lw=1.75,
        label=r"Exp. $e^{\kappa h}$ med. (0% loss)", zorder=5,
    )
    ax_d.plot(
        t29["kappa_scan"], t29["exp_min_emp"], "o-", color=PALETTE["sky"], lw=1.15,
        ms=2.6, markevery=4, mec="white", mew=0.3,
        label=r"Exp. min ($N{=}10^4$)", zorder=6,
    )
    ax_d.plot(
        t29["kappa_scan"], t29["exp_bnd_min"], ":", color=PALETTE["teal"], lw=1.5,
        label=r"Bound $e^{-\kappa \|h\|_{\mathrm{op}}}$", zorder=6,
    )

    mask_bl = t29["bl_gap_ratio"] >= 0.0
    ax_d.plot(
        t29["kappa_scan"][mask_bl], t29["bl_gap_ratio"][mask_bl], "-.",
        color=PALETTE["amber"], lw=1.65,
        label=r"BL gap ($\kappa < 0.853$)", zorder=5,
    )

    clean_tag(
        ax_d, 0.04, 0.95, "BL Gribov-free\n" r"($\kappa < 0.853$)",
        color=PALETTE["teal"], ha="left", va="top", fontsize=6.4, bold=True,
    )
    clean_tag(
        ax_d, 0.04, 0.44, r"Gribov-singular ($\lambda_{\min} \leq 0$)",
        color=PALETTE["crimson"], ha="left", va="top", fontsize=6.3,
    )

    ax_d.set_xlim(0.05, 1.82)
    ax_d.set_ylim(-1.75, 1.85)
    ax_d.set_xticks([0.2, 0.6, 1.0, 1.4, 1.8])
    ax_d.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax_d.set_xlabel(r"Field amplitude $\kappa$")
    ax_d.set_ylabel(r"Ellipticity $\lambda_{\min}$ / FP gap")
    ax_d.legend(loc="upper right", fontsize=5.95, framealpha=0.93, handlelength=1.35,
                labelspacing=0.20, borderpad=0.3)
    style_axes(ax_d, minor_x=True, minor_y=True)
    panel_label(ax_d, "d", r"FP Ellipticity on $SL(4,\mathbb{R})/SO(4)$", x=-0.16, y=1.05)

    save_master_fig(fig, "fig07_constructive_ir_largenv_fp")


if __name__ == "__main__":
    main()
