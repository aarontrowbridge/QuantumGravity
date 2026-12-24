#!/usr/bin/env python3
"""Master Figure 21: Lorentzian Horizon Hamiltonian H_hor (Chaos, SFF & Unitary Page Curve),
Nonlinear Coupled Multi-Mode (ell=0,2,4) BH Inner-Horizon Collapse & Two-Layer Defense,
Foliated 4D ADM Wetterich FRG Bounce vs. Track 48 Born-Infeld, and Continuum OS4 Volume
Variance & Zero-Fit Omega_Lambda^*(PLC) (Tracks 53-56; Lean #106, #107, #109, #112).

Exact numerical data loaded from track53_results.json, track54_results.json,
track55_results.json, and track56_results.json (pure numpy + matplotlib; NO scipy).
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
from matplotlib.ticker import LogLocator, NullFormatter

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
import track55_frg_derivation_bounce_action as t55


def compute_evap_race_curves(
    kappa_eff: float,
    r_eff: float,
    K_UV: float,
    K_bg_eff: float = 2.0,
    dm0: float = 1.0e-3,
    v0: float = 20.0,
    v_end: float = 1.6084954386379741e7,
) -> dict[str, np.ndarray]:
    """Exact pure-numpy RK4 solution of the Track 54 evaporation-timescale cross-flow ODE."""
    v_grid = np.geomspace(v0, v_end, 360)
    ln10 = math.log(10.0)

    # Fixed-G_N exponential blowup: dm(v) = dm0 * exp(kappa_eff * (v - v0))
    ln_dm_fixed = math.log(dm0) + kappa_eff * (v_grid - v0)
    log10_K_fixed = np.empty_like(v_grid)
    for i, ldm in enumerate(ln_dm_fixed):
        if ldm < 50.0:
            val = K_bg_eff + 48.0 * ((math.exp(ldm) / (r_eff ** 3)) ** 2)
            log10_K_fixed[i] = math.log10(val)
        else:
            log10_K_fixed[i] = (math.log(48.0) + 2.0 * ldm - 6.0 * math.log(r_eff)) / ln10

    out: dict[str, np.ndarray] = {"v_grid": v_grid, "log10_K_fixed": log10_K_fixed}
    for gamma in (1.0, 2.0):
        def u_from_chi(chi: float) -> float:
            u = max(chi ** (1.0 / (gamma + 1.0)), 1e-12)
            for _ in range(25):
                ug = u ** gamma
                f = u * (1.0 + ug) - chi
                if abs(f) <= 1e-14 * max(chi, 1e-30):
                    break
                u = max(u - f / (1.0 + (gamma + 1.0) * ug), 1e-15)
            return u

        chi0 = math.sqrt(48.0 / K_UV) * (dm0 / (r_eff ** 3))
        n_rk = 1200
        s_arr = np.linspace(math.log(v0), math.log(v_end), n_rk + 1)
        ds = s_arr[1] - s_arr[0]
        v_rk = np.exp(s_arr)
        lchi = math.log(chi0)
        K_rk = np.empty(n_rk + 1, dtype=np.float64)
        u0 = u_from_chi(chi0)
        K_rk[0] = K_bg_eff + K_UV * (u0 ** 2)

        def dlchi_ds(v_val: float, lchi_val: float) -> float:
            u_v = u_from_chi(math.exp(lchi_val))
            return v_val * kappa_eff / (1.0 + (u_v ** gamma))

        for i in range(n_rk):
            vi = float(v_rk[i])
            vm = math.exp(s_arr[i] + 0.5 * ds)
            vn = float(v_rk[i + 1])
            k1 = dlchi_ds(vi, lchi)
            k2 = dlchi_ds(vm, lchi + 0.5 * ds * k1)
            k3 = dlchi_ds(vm, lchi + 0.5 * ds * k2)
            k4 = dlchi_ds(vn, lchi + ds * k3)
            lchi += (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            ui = u_from_chi(math.exp(lchi))
            K_rk[i + 1] = K_bg_eff + K_UV * (ui ** 2)

        out[f"log10_K_g{int(gamma)}"] = np.interp(np.log(v_grid), np.log(v_rk), np.log10(K_rk))
    return out


def main() -> None:
    apply_pub_style()

    with (SCRIPT_DIR / "track53_results.json").open() as f:
        d53 = json.load(f)
    with (SCRIPT_DIR / "track54_results.json").open() as f:
        d54 = json.load(f)
    with (SCRIPT_DIR / "track55_results.json").open() as f:
        d55 = json.load(f)
    with (SCRIPT_DIR / "track56_results.json").open() as f:
        d56 = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.85))
    fig.subplots_adjust(left=0.100, right=0.978, bottom=0.085, top=0.922, wspace=0.33, hspace=0.44)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): Lorentzian Horizon Hamiltonian H_hor: Chaos, SFF & Unitary Page Curve
    #            (Track 53, Lean #106)
    # =========================================================================
    p4_53 = d53["part4_direct_unitary_page_curve"]
    pc_rem = p4_53["causal_herglotz_remnant_page_curve"]
    pc_evap = p4_53["causal_herglotz_complete_evap_page_curve"]
    sff = d53["part3_quantum_chaos_eth_sff_otoc"]["spectral_form_factor_N14"]

    t_pc = np.array(pc_rem["times"], dtype=float)
    s_rem = np.array(pc_rem["S_rad"], dtype=float)
    s_evap = np.array(pc_evap["S_rad"], dtype=float)
    s_hawk = np.array(pc_rem["S_hawking_naive"], dtype=float)
    s_floor = pc_rem["S_rem_floor_exact"]  # ln 2

    # Reference remnant floor at ln 2
    ax_a.axhspan(s_floor - 0.08, s_floor + 0.08, color=PALETTE["sand"], alpha=0.55, zorder=0)
    ax_a.axhline(s_floor, color=PALETTE["amber"], ls=":", lw=1.05, zorder=2)

    ax_a.plot(t_pc, s_hawk, color=PALETTE["crimson"], lw=1.55, ls="--", zorder=4,
              label=r"Naive Hawking (no turnover)")
    ax_a.plot(t_pc, s_rem, color=PALETTE["teal"], lw=2.05, ls="-", zorder=6,
              label=r"Unitary $e^{-i H_{\mathrm{tot}} t}$ (remnant)")
    ax_a.plot(t_pc, s_evap, color=PALETTE["navy"], lw=1.50, ls="-.", zorder=5,
              label=r"Unitary $e^{-i H_{\mathrm{tot}} t}$ (complete evap.)")

    # Mark exact Page peak & late-time remnant value
    t_pk = pc_rem["page_peak_time"]
    s_pk = pc_rem["S_rad_peak"]
    s_fin = pc_rem["S_rad_final"]
    ax_a.scatter([t_pk, t_pc[-1]], [s_pk, s_fin], color=PALETTE["teal"], ec="white",
                 s=26, zorder=8, lw=0.55)

    ax_a.annotate(
        rf"Page turnover:" + "\n" + rf"${s_pk:.2f} \to {s_fin:.2f} \to \ln 2$",
        xy=(t_pk, s_pk), xytext=(24.5, 1.48),
        fontsize=4.35, color=PALETTE["teal"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.42, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=2, shrinkB=4),
        zorder=8,
    )
    ax_a.text(
        118.5, s_floor - 0.10, r"$\ln 2$ remnant floor",
        fontsize=4.25, color=PALETTE["amber"], fontweight="bold", ha="right", va="top",
    )

    # Exact UV MSS chaos ceiling card in clean lower-right area
    ax_a.text(
        0.985, 0.030,
        r"UV MSS ceiling: $\lambda_L \leq 2\pi T_H \leq \frac{1}{9\ell_{\mathrm{Sen}}}$",
        transform=ax_a.transAxes, fontsize=4.25, color=PALETTE["navy"], fontweight="semibold",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PALETTE["ice"], edgecolor=PALETTE["sky"],
                  lw=0.45, alpha=0.95),
        zorder=8,
    )
    clean_tag(ax_a, 0.055, 0.030, r"Track 53 · Lean #106",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=4.85, bold=True, bg=True)

    ax_a.set_xlim(-2.0, 122.0)
    ax_a.set_ylim(0.0, 4.55)
    ax_a.set_xticks([0, 30, 60, 90, 120])
    ax_a.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])
    ax_a.set_xlabel(r"Evaporation time $t$")
    ax_a.set_ylabel(r"Radiation entropy $S_{\mathrm{rad}}(t)$ [nats]")
    leg_a = ax_a.legend(loc="upper left", bbox_to_anchor=(0.008, 0.995), fontsize=4.10,
                        handlelength=1.18, borderpad=0.15, labelspacing=0.09, framealpha=0.96)
    leg_a.set_zorder(10)
    style_axes(ax_a, minor_x=True, minor_y=True)
    panel_label(ax_a, "a", r"Lorentzian $H_{\mathrm{hor}}$: Chaos, SFF & Page Curve", x=-0.18, y=1.06)

    # Inset in open upper-right quadrant: Deterministic bosonic Fock SFF (N=14, dim=1340)
    t_sff = np.array(sff["t_grid"], dtype=float)
    g_ch = np.array(sff["g_chaos_smooth"], dtype=float)
    g_int = np.array(sff["g_integrable_smooth"], dtype=float)
    g_plat = sff["g_plateau_exact"]
    t_dip = sff["t_dip"]
    g_dip = sff["g_dip_smoothed"]
    ramp_ratio = sff["plateau_to_dip_ratio"]

    inset_bg_a = FancyBboxPatch(
        (0.395, 0.465), 0.590, 0.518,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_a.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_a.add_patch(inset_bg_a)

    ax_ain = ax_a.inset_axes([0.505, 0.562, 0.455, 0.342])
    ax_ain.set_zorder(9)
    ax_ain.axhline(g_plat, color=PALETTE["amber"], ls=":", lw=0.75, zorder=2)
    ax_ain.loglog(t_sff, g_int, color=PALETTE["slate"], lw=1.00, ls="--", zorder=4,
                  label="Integrable")
    ax_ain.loglog(t_sff, g_ch, color=PALETTE["teal"], lw=1.35, ls="-", zorder=6,
                  label=r"Chaotic $H_{\mathrm{hor}}$")

    # Ramp gain arrow from dip to plateau, with label cleanly above plateau
    ax_ain.annotate(
        "", xy=(t_dip * 2.0, g_plat), xytext=(t_dip * 2.0, g_dip),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["crimson"], lw=0.80, shrinkA=1, shrinkB=1),
        zorder=7,
    )
    ax_ain.annotate(
        rf"${ramp_ratio:.1f}\times$ ramp",
        xy=(t_dip * 2.0, g_plat * 1.15), xytext=(65.0, 0.018),
        fontsize=3.85, color=PALETTE["crimson"], fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.60, shrinkA=1, shrinkB=2),
        zorder=8,
    )
    ax_ain.text(0.97, 0.95, r"$\langle r\rangle$: $0.544$ GOE" + "\n" + r"$\to 0.613$ GUE",
                transform=ax_ain.transAxes, fontsize=3.65, color=PALETTE["navy"],
                fontweight="semibold", ha="right", va="top", linespacing=1.12,
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88),
                zorder=8)

    ax_ain.set_xlim(0.15, 6500.0)
    ax_ain.set_ylim(2.2e-5, 2.5)
    ax_ain.set_xticks([1, 100, 10000])
    ax_ain.set_xticklabels([r"$10^0$", r"$10^2$", r"$10^4$"])
    ax_ain.set_yticks([1e-4, 1e-2, 1e0])
    ax_ain.xaxis.set_minor_formatter(NullFormatter())
    ax_ain.yaxis.set_minor_formatter(NullFormatter())
    ax_ain.tick_params(labelsize=4.05, length=1.4, pad=0.45)
    ax_ain.set_xlabel(r"Time $t$ (dip–ramp–plateau)", fontsize=4.15, labelpad=0.25)
    ax_ain.set_ylabel(r"SFF $g(t)$", fontsize=4.15, labelpad=0.25)
    ax_ain.set_title(r"Fock SFF ($N=14$, $\dim=1340$)", fontsize=4.25, pad=1.4,
                     fontweight="semibold", color=PALETTE["navy"])
    ax_ain.legend(loc="lower left", fontsize=3.45, handlelength=0.85,
                  borderpad=0.06, labelspacing=0.05, frameon=True, framealpha=0.92)
    ax_ain.set_facecolor("white")
    ax_ain.spines["top"].set_visible(False)
    ax_ain.spines["right"].set_visible(False)
    ax_ain.grid(True, alpha=0.25, lw=0.35)

    # =========================================================================
    # Panel (b): Nonlinear Multi-Mode (ell=0,2,4) BH Inner-Horizon Collapse &
    #            Two-Layer Defense (Track 54, Lean #109)
    # =========================================================================
    sw54 = d54["head_to_head_amplitude_sweep"]
    pd54 = d54["critical_amplitude_phase_diagram"]
    A2_keys = ["0.001", "0.010", "0.050", "0.150", "0.300"]
    A2_vals = np.array([float(k) for k in A2_keys], dtype=float)

    lK_hay = np.array([sw54[k]["A_hayward_fixed_GN"]["log10_K_max"] for k in A2_keys], dtype=float)
    lK_ie = np.array([sw54[k]["B_ie_fixed_GN"]["log10_K_max"] for k in A2_keys], dtype=float)
    lK_g1 = np.array([sw54[k]["C1_two_layer_gamma1"]["log10_K_max"] for k in A2_keys], dtype=float)
    lK_g2 = np.array([sw54[k]["C2_two_layer_gamma2"]["log10_K_max"] for k in A2_keys], dtype=float)
    A2_sing = pd54["A2_crit_sing"]  # 0.2992

    K_g1_030 = sw54["0.300"]["C1_two_layer_gamma1"]["K_max"]  # 1456.7
    K_g2_030 = sw54["0.300"]["C2_two_layer_gamma2"]["K_max"]  # 669.8
    om_bkl_g1 = sw54["0.300"]["C1_two_layer_gamma1"]["Omega_BKL_max"]  # 0.0786
    om_bkl_g2 = sw54["0.300"]["C2_two_layer_gamma2"]["Omega_BKL_max"]  # 0.0873

    # Shaded safe Planck-bounded band at bottom + Hayward blowup danger band at top
    ax_b.axhspan(-4.0, 5.0, color=PALETTE["mint"], alpha=0.32, zorder=0)
    ax_b.axvspan(A2_sing, 0.58, color=PALETTE["rose"], alpha=0.52, zorder=0)
    ax_b.axvline(A2_sing, color=PALETTE["crimson"], ls="--", lw=0.95, zorder=2)

    ax_b.semilogx(A2_vals, lK_hay, "o-", color=PALETTE["crimson"], lw=1.85, ms=3.5,
                  mec="white", mew=0.45, zorder=5,
                  label=r"Static Hayward (fixed $G_N$): $10^{63}$–$10^{81}$")
    ax_b.semilogx(A2_vals, lK_ie, "^--", color=PALETTE["amber"], lw=1.65, ms=3.8,
                  mec="white", mew=0.45, zorder=6,
                  label=r"Fixed-$G_N$ IE: $r\to 0$ above $\mathcal{A}_2^{\mathrm{crit}}$")
    ax_b.semilogx(A2_vals, lK_g1, "s-", color=PALETTE["teal"], lw=1.95, ms=3.5,
                  mec="white", mew=0.45, zorder=7,
                  label=r"Two-Layer Herglotz ($\gamma=1$)")
    ax_b.semilogx(A2_vals, lK_g2, "D-.", color=PALETTE["navy"], lw=1.45, ms=2.9,
                  mec="white", mew=0.40, zorder=8,
                  label=r"Two-Layer Herglotz ($\gamma=2$)")

    # Explicit singularity marker & upward blowup arrow on fixed-G_N IE at A2=0.30
    ax_b.scatter([0.30], [lK_ie[-1]], marker="X", color=PALETTE["crimson"], ec="white",
                 s=56, lw=0.55, zorder=10)
    ax_b.annotate(
        "", xy=(0.30, 31.0), xytext=(0.30, lK_ie[-1] + 1.5),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.15, ls="-"),
        zorder=9,
    )
    ax_b.text(
        0.275, 31.0, r"$r\to 0$ sing." + "\n" + rf"$\mathcal{{A}}_2^{{\mathrm{{crit}}}}={A2_sing:.4f}$",
        fontsize=4.20, color=PALETTE["crimson"], fontweight="bold", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.11", facecolor="white", edgecolor=PALETTE["crimson"],
                  lw=0.38, alpha=0.94),
        zorder=9,
    )
    ax_b.annotate(
        rf"$K_{{\max}}={K_g1_030:.0f}\,/\,{K_g2_030:.0f}\,M_{{\mathrm{{Pl}}}}^4$" + "\n"
        + rf"$\max\,\Omega_{{\mathrm{{BKL}}}}={om_bkl_g1:.3f}\,/\,{om_bkl_g2:.3f}\ll 1$",
        xy=(0.30, lK_g1[-1]), xytext=(0.088, 12.5),
        fontsize=4.20, color=PALETTE["teal"], fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.42, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=9,
    )

    clean_tag(ax_b, 0.022, 0.975, r"Track 54 · Lean #109",
              color=PALETTE["navy"], ha="left", va="top", fontsize=4.85, bold=True, bg=True)

    ax_b.set_xlim(7.5e-4, 0.56)
    ax_b.set_ylim(-4.0, 106.0)
    ax_b.set_xticks([1e-3, 1e-2, 1e-1, 0.3])
    ax_b.set_xticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$0.1$", r"$0.3$"])
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel(r"Nonlinear quadrupole amplitude $\mathcal{A}_2$")
    ax_b.set_ylabel(r"Peak Kretschmann $\log_{10}(K_{\max} / M_{\mathrm{Pl}}^4)$")
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.008, 0.905), fontsize=3.95,
                handlelength=1.15, borderpad=0.13, labelspacing=0.08, ncol=1)
    style_axes(ax_b, minor_y=True)
    panel_label(ax_b, "b", r"Nonlinear ($\ell=0,2,4$) BH Collapse & Two-Layer", x=-0.18, y=1.06)

    # Inset in wide open middle band: Evaporation-timescale race K(v) up to v_evap = 1.61e7
    race_ie = d54["secondary_evaporation_race"]["perturbed_ie_dm_5e-3"]
    race_hay = d54["secondary_evaporation_race"]["hayward"]
    K_UV_SM = d54["benchmarks"]["K_UV_MPl4"]
    v_evap = d54["benchmarks"]["v_evap_tPl"]
    ev_ie = compute_evap_race_curves(race_ie["kappa_eff"], race_ie["r_eff"], K_UV_SM, v_end=v_evap)
    ev_hay = compute_evap_race_curves(race_hay["kappa_eff"], race_hay["r_eff"], K_UV_SM, v_end=v_evap)

    inset_bg_b = FancyBboxPatch(
        (0.018, 0.205), 0.595, 0.378,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=ax_b.transAxes, facecolor="white", edgecolor="#E2E8F0",
        linewidth=0.55, alpha=0.96, zorder=8,
    )
    ax_b.add_patch(inset_bg_b)

    ax_bin = ax_b.inset_axes([0.125, 0.292, 0.468, 0.228])
    ax_bin.set_zorder(9)
    vg = ev_ie["v_grid"]
    ax_bin.semilogx(vg, np.minimum(ev_hay["log10_K_fixed"], 85.0), color=PALETTE["crimson"],
                    lw=1.15, ls="-", zorder=4, label=r"Fixed $G_N$ ($e^{2\kappa_- v}$)")
    ax_bin.semilogx(vg, np.minimum(ev_ie["log10_K_fixed"], 85.0), color=PALETTE["amber"],
                    lw=1.10, ls="--", zorder=4)
    ax_bin.semilogx(vg, ev_ie["log10_K_g1"], color=PALETTE["teal"], lw=1.40, ls="-", zorder=6,
                    label=r"$\gamma=1$ ($K\propto v^2$)")
    ax_bin.semilogx(vg, ev_ie["log10_K_g2"], color=PALETTE["navy"], lw=1.25, ls="-.", zorder=6,
                    label=r"$\gamma=2$ ($K\propto v$)")
    ax_bin.axvline(v_evap, color=PALETTE["slate"], ls=":", lw=0.80, zorder=2)
    ax_bin.text(v_evap * 0.65, 22.0, r"$v_{\mathrm{evap}}$", fontsize=3.75, color=PALETTE["slate"],
                fontweight="bold", ha="right", va="center")

    ax_bin.set_xlim(20.0, 3.0e7)
    ax_bin.set_ylim(-1.0, 56.0)
    ax_bin.set_xticks([1e2, 1e4, 1e6])
    ax_bin.set_yticks([0, 25, 50])
    ax_bin.xaxis.set_minor_formatter(NullFormatter())
    ax_bin.tick_params(labelsize=4.00, length=1.35, pad=0.45)
    ax_bin.set_xlabel(r"Advanced time $v / t_{\mathrm{Pl}}$", fontsize=4.10, labelpad=0.25)
    ax_bin.set_ylabel(r"$\log_{10} K$", fontsize=4.10, labelpad=0.25)
    ax_bin.set_title(r"Evaporation race ($v \leq v_{\mathrm{evap}}=1.6\times 10^7$)",
                     fontsize=4.05, pad=1.4, fontweight="semibold", color=PALETTE["navy"])
    ax_bin.legend(loc="upper center", bbox_to_anchor=(0.60, 0.99), fontsize=3.35,
                  handlelength=0.85, borderpad=0.06, labelspacing=0.04, frameon=True, framealpha=0.94)
    ax_bin.set_facecolor("white")
    ax_bin.spines["top"].set_visible(False)
    ax_bin.spines["right"].set_visible(False)
    ax_bin.grid(True, alpha=0.25, lw=0.35)

    # =========================================================================
    # Panel (c): Foliated 4D ADM Wetterich FRG Bounce vs. Track 48 Born-Infeld
    #            (Track 55, Lean #112)
    # =========================================================================
    bm_gr = d55["benchmarks"]["Pure_4D_GR"]
    bm_sm = d55["benchmarks"]["SM_plus_U1D"]

    # Exact spectral Chebyshev bounce curves (pure numpy, ~1.5s)
    cfg_gr = t55.BENCHMARKS["Pure_4D_GR"]
    cfg_sm = t55.BENCHMARKS["SM_plus_U1D"]
    sol_gr = t55.solve_wetterich_chebyshev(cfg_gr, c_inf=bm_gr["b4_heat_kernel"]["c_inf_star_chi4"], N=96, L=2.0)
    bn_gr = t55.analyze_frg_legendre_bounce(cfg_gr, sol_gr)
    sol_sm = t55.solve_wetterich_chebyshev(cfg_sm, c_inf=bm_sm["b4_heat_kernel"]["c_inf_star_chi4"], N=96, L=2.0)
    bn_sm = t55.analyze_frg_legendre_bounce(cfg_sm, sol_sm)

    sol0_sm = t55.solve_wetterich_chebyshev(cfg_sm, c_inf=0.0, N=80, L=2.0)
    xg0 = np.linspace(0.0, 15.0, 1500)
    u0g, up0g, _ = t55.eval_solution(sol0_sm, xg0)
    p0g = np.maximum(-up0g, 0.0)
    r0g = (sol0_sm["u_dyn_0"] - u0g) / sol0_sm["u_dyn_0"]
    h2_0g = (p0g / np.max(p0g)) ** 2

    r_ref = np.linspace(0.0, 1.0, 400)
    h2_bi = 4.0 * r_ref * (1.0 - r_ref)

    rms_sm = bm_sm["frg_bounce_cinf_star"]["RMS_H2_vs_BI"] * 100.0
    rms_gr = bm_gr["frg_bounce_cinf_star"]["RMS_H2_vs_BI"] * 100.0
    cH_sm = bm_sm["b4_heat_kernel"]["c_H_star"]
    cH_gr = bm_gr["b4_heat_kernel"]["c_H_star"]
    rho_gr = bm_gr["frg_bounce_cinf_star"]["rho_crit_FRG_MPred4"]
    rho_sm = bm_sm["frg_bounce_cinf_star"]["rho_crit_FRG_MPred4"]

    # Highlight bounce point (r=1, H=0) and loitering mismatch
    ax_c.plot(r0g, h2_0g, color=PALETTE["slate"], lw=1.45, ls=":", zorder=3,
              label=r"$c_\infty=0$ loitering ($H^2\propto (1-r)^3$)")
    ax_c.plot(bn_gr["_arrays"]["r_g"], bn_gr["_arrays"]["H_over_Hmax_sq"],
              color=PALETTE["navy"], lw=1.75, ls="-.", zorder=4,
              label=rf"Pure 4D GR FRG ({rms_gr:.2f}% RMS)")
    ax_c.plot(bn_sm["_arrays"]["r_g"], bn_sm["_arrays"]["H_over_Hmax_sq"],
              color=PALETTE["teal"], lw=2.20, ls="-", zorder=6,
              label=rf"SM+Dark $U(1)_D$ FRG ({rms_sm:.2f}% RMS)")
    ax_c.plot(r_ref, h2_bi, color=PALETTE["crimson"], lw=1.65, ls="--", zorder=7,
              label=r"Track 48 Born–Infeld $4r(1-r)$")

    # Mark exact bounce point r = 1, H = 0
    ax_c.scatter([1.0], [0.0], color=PALETTE["amber"], ec=PALETTE["ink"], s=58, marker="*",
                 zorder=9, lw=0.55)
    ax_c.annotate(
        r"Exact bounce" + "\n" + r"$H=0,\ \dot{H}>0$",
        xy=(1.0, 0.015), xytext=(0.82, 0.22),
        fontsize=4.35, color=PALETTE["amber"], fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=PALETTE["amber"],
                  lw=0.40, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.72, shrinkA=2, shrinkB=4),
        zorder=8,
    )

    # Point to c_inf=0 emergent loitering branch from open central-right crescent
    ax_c.annotate(
        r"Emergent loitering" + "\n" + r"($c_\infty=0$: $48.8\%$ RMS)",
        xy=(0.515, 0.435), xytext=(0.695, 0.565),
        fontsize=4.15, color=PALETTE["slate"], fontweight="semibold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#CBD5E1",
                  lw=0.38, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=0.70, shrinkA=2, shrinkB=3),
        zorder=8,
    )

    # Clean editorial results card in the wide-open lower-left interior below the curves
    card_c = (
        r"$\mathbf{Zero\ free\ params}$ (exact 4D $b_4^{(3)}$)" + "\n"
        + rf"$c_{{\mathrm{{H}}}}^* > 0$: ${cH_sm:.4f}$ (SM+$U(1)_D$), ${cH_gr:.4f}$ (GR)" + "\n"
        + rf"$\rho_{{\mathrm{{crit}}}}^{{\mathrm{{FRG}}}} \sim ({rho_gr:.2f}$–${rho_sm:.2f})\,M_P^4$"
    )
    ax_c.text(
        0.335, 0.215, card_c,
        transform=ax_c.transAxes, fontsize=4.05, color=PALETTE["ink"],
        ha="center", va="center", linespacing=1.24,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["navy"],
                  lw=0.52, alpha=0.95),
        zorder=8,
    )

    clean_tag(ax_c, 0.025, 0.032, r"Track 55 · Lean #112",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=4.90, bold=True, bg=True)

    ax_c.set_xlim(0.0, 1.03)
    ax_c.set_ylim(-0.02, 1.32)
    ax_c.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel(r"Energy density ratio $\rho / \rho_{\mathrm{crit}}^{\mathrm{FRG}}$")
    ax_c.set_ylabel(r"Normalized Hubble squared $(H / H_{\max})^2$")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, 1.005), ncol=2, fontsize=4.00,
                handlelength=1.15, columnspacing=0.75, borderpad=0.14, labelspacing=0.09)
    style_axes(ax_c, minor_x=True, minor_y=True)
    panel_label(ax_c, "c", r"4D ADM Wetterich FRG Bounce vs. Born–Infeld", x=-0.18, y=1.06)

    # =========================================================================
    # Panel (d): Continuum OS4 Volume Variance & Zero-Fit Omega_Lambda^*(PLC)
    #            (Track 56, Lean #107)
    # =========================================================================
    p2_56 = d56["part2_first_principles_kappa_and_causality"]
    kc_rows = p2_56["kappa_sensitivity_curve"]
    uv_56 = p2_56["uv_fixed_point_predictions"]
    obs_ol = d56["inputs"]["Omega_Lambda_obs"]       # 0.685
    obs_err = d56["inputs"]["Omega_Lambda_err"]      # 0.007

    k_all = np.array([r["kappa_cell"] for r in kc_rows], dtype=float)
    plc_arr = np.array([np.nan if r["PLC"] is None else r["PLC"] for r in kc_rows], dtype=float)
    cdah_arr = np.array([np.nan if r["CD_AH"] is None else r["CD_AH"] for r in kc_rows], dtype=float)
    ph_arr = np.array([np.nan if r["PH"] is None else r["PH"] for r in kc_rows], dtype=float)

    # Extract exact zero-fit UV points
    sm_zp = uv_56["SM_U1D_Track13_zp"]["regulators"]
    k_sm_york = sm_zp["York_conformal_64pi_over_3"]["kappa_cell"]         # 296.04
    ol_sm_york = sm_zp["York_conformal_64pi_over_3"]["predictions"]["PLC"]["Omega_Lambda_star"]  # 0.6893
    sig_sm_york = sm_zp["York_conformal_64pi_over_3"]["predictions"]["PLC"]["sigma_from_obs"]    # +0.62
    k_sm_eh = sm_zp["EH_canonical_16pi"]["kappa_cell"]                    # 222.03
    ol_sm_eh = sm_zp["EH_canonical_16pi"]["predictions"]["PLC"]["Omega_Lambda_star"]             # 0.7355
    k_sm_harm = sm_zp["Harmonic_trace_32pi"]["kappa_cell"]                # 444.06
    ol_sm_harm = sm_zp["Harmonic_trace_32pi"]["predictions"]["PLC"]["Omega_Lambda_star"]         # 0.6219

    gr_reu = uv_56["Pure_GR_Reuter"]["regulators"]
    gr_t13 = uv_56["Pure_GR_Track13_zp"]["regulators"]
    k_gr_lo = gr_reu["York_conformal_64pi_over_3"]["kappa_cell"]          # 52.72
    ol_gr_hi = gr_reu["York_conformal_64pi_over_3"]["predictions"]["PLC"]["Omega_Lambda_star"]   # 0.9174
    k_gr_hi = gr_t13["Harmonic_trace_32pi"]["kappa_cell"]                 # 90.40
    ol_gr_lo = gr_t13["Harmonic_trace_32pi"]["predictions"]["PLC"]["Omega_Lambda_star"]          # 0.8612

    # Shaded regions: Planck band, SM+U(1)_D conformal-regulator bracket, acausal PH exclusion
    ax_d.axhspan(obs_ol - 2.0 * obs_err, obs_ol + 2.0 * obs_err, color=PALETTE["mint"], alpha=0.72, zorder=0)
    ax_d.axhline(obs_ol, color=PALETTE["sage"], ls="--", lw=1.00, zorder=2)

    ax_d.axvspan(k_sm_eh, k_sm_harm, color=PALETTE["ice"], alpha=0.78, zorder=0)
    ax_d.axvline(k_sm_eh, color=PALETTE["sky"], ls=":", lw=0.70, alpha=0.80, zorder=1)
    ax_d.axvline(k_sm_harm, color=PALETTE["sky"], ls=":", lw=0.70, alpha=0.80, zorder=1)

    ax_d.axhspan(0.0, 0.24, color=PALETTE["rose"], alpha=0.52, zorder=0)

    # Plot main boundary curves
    m_plc = ~np.isnan(plc_arr)
    m_cd = ~np.isnan(cdah_arr)
    ax_d.semilogx(k_all[m_plc], plc_arr[m_plc], color=PALETTE["teal"], lw=2.10, ls="-", zorder=5,
                  label=r"Causal $\mathrm{PLC}$ (unique max $J^-$)")
    ax_d.semilogx(k_all[m_cd], cdah_arr[m_cd], color=PALETTE["navy"], lw=1.50, ls="--", zorder=4,
                  label=r"Causal $\mathrm{CD}_{\mathrm{AH}}$ (non-trapped)")
    ax_d.semilogx(k_all, ph_arr, color=PALETTE["crimson"], lw=1.70, ls="-.", zorder=4,
                  label=r"Acausal $\mathrm{PH}$ ($>64\sigma$ excl.)")

    # Plot zero-fit UV predictions on PLC
    ax_d.scatter([k_sm_eh, k_sm_harm], [ol_sm_eh, ol_sm_harm], color=PALETTE["sky"], ec="white",
                 s=26, marker="o", zorder=7, lw=0.55)
    ax_d.scatter([k_sm_york], [ol_sm_york], color=PALETTE["amber"], ec=PALETTE["ink"],
                 s=92, marker="*", zorder=10, lw=0.55)
    ax_d.scatter([k_gr_lo, k_gr_hi], [ol_gr_hi, ol_gr_lo], color=PALETTE["plum"], ec="white",
                 s=34, marker="D", zorder=8, lw=0.55)
    # Connect Pure GR band cleanly
    ax_d.plot([k_gr_lo, k_gr_hi], [ol_gr_hi, ol_gr_lo], color=PALETTE["plum"], lw=2.6, alpha=0.45, zorder=6)

    # Crisp non-overlapping annotations
    ax_d.text(10.8, obs_ol - 0.025, r"Planck: $0.685 \pm 0.007$",
              fontsize=4.30, color=PALETTE["sage"], fontweight="bold", ha="left", va="top",
              bbox=dict(boxstyle="round,pad=0.07", facecolor="white", edgecolor="none", alpha=0.88),
              zorder=6)

    ax_d.annotate(
        r"Pure 4D GR: $0.86$–$0.92$" + "\n" + r"(over-predicts $+25$–$33\sigma$)",
        xy=(k_gr_lo, ol_gr_hi), xytext=(11.0, 0.855),
        fontsize=4.20, color=PALETTE["plum"], fontweight="bold", ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=PALETTE["plum"],
                  lw=0.38, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=PALETTE["plum"], lw=0.70, shrinkA=2, shrinkB=4),
        zorder=8,
    )

    ax_d.annotate(
        r"SM+Dark $U(1)_D$ York $\mathrm{PLC}$:" + "\n"
        + rf"$\mathbf{{{ol_sm_york:.4f}}}$ ($\mathbf{{+{sig_sm_york:.2f}\sigma}}$)" + "\n"
        + rf"Reg. bracket: $[{ol_sm_harm:.3f},\ {ol_sm_eh:.3f}]$",
        xy=(k_sm_york, ol_sm_york), xytext=(110.0, 0.45),
        fontsize=4.25, color=PALETTE["teal"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=PALETTE["teal"],
                  lw=0.45, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.78, shrinkA=2, shrinkB=5),
        zorder=9,
    )

    ax_d.text(
        980.0, 0.165,
        r"Acausal $\mathrm{PH}$: $0.08$–$0.23$" + "\n" + r"($>64\sigma$ ruled out; $99.6\%$ outside $J^-$)",
        fontsize=4.10, color=PALETTE["crimson"], fontweight="bold", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=PALETTE["crimson"],
                  lw=0.35, alpha=0.92),
        zorder=7,
    )

    clean_tag(ax_d, 0.025, 0.032, r"Track 56 · Lean #107",
              color=PALETTE["navy"], ha="left", va="bottom", fontsize=4.90, bold=True, bg=True)

    ax_d.set_xlim(9.5, 1080.0)
    ax_d.set_ylim(0.0, 1.07)
    ax_d.set_xticks([10, 30, 100, 300, 1000])
    ax_d.set_xticklabels(["10", "30", "100", "300", "1000"])
    ax_d.xaxis.set_minor_formatter(NullFormatter())
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_xlabel(r"Continuum OS4 volume variance $\kappa_{\mathrm{cell}}$")
    ax_d.set_ylabel(r"Zero-fit dark energy fraction $\Omega_\Lambda^*$")
    ax_d.legend(loc="upper right", bbox_to_anchor=(0.995, 1.005), fontsize=4.05,
                handlelength=1.18, borderpad=0.14, labelspacing=0.09)
    style_axes(ax_d, minor_y=True)
    panel_label(ax_d, "d", r"Continuum OS4 Variance & Zero-Fit $\Omega_\Lambda^*(\mathrm{PLC})$", x=-0.18, y=1.06)

    # Save portable vector PDF and high-DPI PNG preview
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig21_frontier_horizon_bh_bounce_unimodular"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=260, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED: {pdf_path}")
    print(f"PREVIEW: {png_path}")


if __name__ == "__main__":
    main()
