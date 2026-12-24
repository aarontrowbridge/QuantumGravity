"""Master Figure 1 (fig01_ir_cq_master): Infrared Cutoff-Free Classical-Quantum Gravity Bounds.

2x2 Nature / PRX editorial layout combining exact calculations from:
  - track1_cutoff_free_cq.py (panels a, b)
  - track7_cq_experimental_blueprint.py + Fuchs et al. (2024) real-data memory bound (panels c, d)

Theorem citations follow the 14 Architectural Master Theorems:
  - Thm. 1: Non-Markovian, Cutoff-Free, and Non-Gaussian CQ Tradeoffs
  - Thm. 1: Self-Dual SQL Crossover Scaling and Lock-In Memory Attenuation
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
from qg_pub_style import PALETTE, apply_pub_style, panel_label, style_axes, clean_tag, save_master_fig

# Physical constants (exact CODATA values matching track1 & track7)
G_N = 6.67430e-11         # m^3 kg^-1 s^-2
HBAR = 1.054571817e-34    # J s
R_LPF = 0.023             # LISA Pathfinder probe radius (m)


def compute_cutoff_free_I(m_int: float, R_s: float, Delta_x: float, R_probe: float) -> float:
    """Exact 3D Fourier overlap integral I(0) eliminating D_0(k) (Thm. 1(iii))."""
    R_eff = np.sqrt(R_probe**2 + R_s**2)
    u = np.linspace(1e-6, 12.0, 20000)
    du = u[1] - u[0]
    k = u / R_eff
    a = 0.5 * k * Delta_x
    n = np.floor(a / np.pi)
    r = a - n * np.pi
    ang_avg = (2.0 * n + (1.0 - np.cos(r))) / a
    integrand = (4.0 * G_N * m_int / np.pi) * k * np.exp(-0.5 * u**2) * ang_avg
    return float(np.sum(integrand) * (du / R_eff))


def crossover_R_m_Sa(rho: float, t: np.ndarray | float, sq_dB: float = 0.0):
    """Exact self-dual SQL crossover R_*, m_*, sqrt(S_a) (Thm. 1(i))."""
    zeta = 10.0**(-sq_dB / 10.0)
    R_star = ((81.0 * np.pi / 128.0) * zeta * HBAR / (G_N**2 * rho**3 * t**3))**(1.0 / 5.0)
    m_star = (4.0 * np.pi / 3.0) * rho * R_star**3
    g_surf = G_N * m_star / R_star**2
    Sa_sqrt = np.sqrt((2.0 / (3.0 * np.pi**4)) * t * g_surf**2)
    return R_star, m_star, Sa_sqrt


def main() -> None:
    apply_pub_style()

    fig, axes = plt.subplots(
        2, 2, figsize=(7.2, 5.3),
        gridspec_kw={"wspace": 0.34, "hspace": 0.42},
    )
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # -------------------------------------------------------------------------
    # Panel (a): Cutoff-free universal CQ lower bound vs. probe geometry
    # -------------------------------------------------------------------------
    masses = np.logspace(-20, -4, 180)
    rho_gold = 19300.0
    radii = (3.0 * masses / (4.0 * np.pi * rho_gold))**(1.0 / 3.0)

    Sa_self_1s = np.array([
        compute_cutoff_free_I(m, r, 10.0 * r, r) / np.sqrt(24.0)
        for m, r in zip(masses, radii)
    ])
    Sa_maglev_1s = np.array([
        compute_cutoff_free_I(m, r, 2.5e-4, 5.0e-4) / np.sqrt(24.0)
        for m, r in zip(masses, radii)
    ])
    Sa_lpf_1s = np.array([
        compute_cutoff_free_I(m, r, 1.0e-3, R_LPF) / np.sqrt(24.0)
        for m, r in zip(masses, radii)
    ])

    ax_a.loglog(masses, Sa_self_1s, color=PALETTE["teal"], lw=1.8,
                label=r"Self-dual ($R_p = R_s$, $\Delta x \gg R_s$)")
    ax_a.loglog(masses, Sa_maglev_1s, color=PALETTE["crimson"], ls="--", lw=1.55,
                label=r"$0.5\,\mathrm{mm}$ mag-lev ($\Delta x = 250\,\mu\mathrm{m}$)")
    ax_a.loglog(masses, Sa_lpf_1s, color=PALETTE["navy"], ls="-.", lw=1.55,
                label=r"LISA Pathfinder ($R_p = 2.3\,\mathrm{cm}$)")

    # Reference noise floors
    ax_a.axhline(1.7e-15, color=PALETTE["navy"], ls=":", lw=1.0, alpha=0.8)
    ax_a.text(2.2e-20, 9.5e-16, r"LPF ($1.7\times 10^{-15}$)",
              fontsize=6.4, color=PALETTE["navy"], va="top")
    ax_a.axhline(1.0e-13, color=PALETTE["crimson"], ls=":", lw=1.0, alpha=0.8)
    ax_a.text(2.2e-20, 1.8e-13, r"Cryo mag-lev ($10^{-13}$)",
              fontsize=6.4, color=PALETTE["crimson"], va="bottom")

    ax_a.axvline(1.0e-14, color=PALETTE["muted"], ls=":", lw=0.9, alpha=0.75)
    ax_a.text(1.7e-14, 2.2e-16, r"BMV", fontsize=6.6, color=PALETTE["slate"], va="center")

    ax_a.set_xlim(1e-20, 1e-4)
    ax_a.set_ylim(1e-20, 3e-9)
    ax_a.set_xticks([1e-20, 1e-16, 1e-12, 1e-8, 1e-4])
    ax_a.set_xlabel(r"Superposition mass $m$ [kg] (Au, $t=1\,\mathrm{s}$)")
    ax_a.set_ylabel(r"Lower bound $S_a^{1/2}(0)$ [$\mathrm{m\,s^{-2}\,Hz^{-1/2}}$]")
    panel_label(ax_a, "a", "Cutoff-free CQ bound (Thm. 1)", x=-0.19, y=1.06)
    style_axes(ax_a)
    ax_a.legend(loc="lower right", fontsize=6.4, handlelength=1.6, borderpad=0.3)

    # -------------------------------------------------------------------------
    # Panel (b): Self-dual CQ floor vs. Quantum SQL crossover (t = 1 s)
    # -------------------------------------------------------------------------
    Sa_SQL_1s = np.sqrt(HBAR / (masses * 1.0**2))
    R_cross, m_cross, Sa_cross = crossover_R_m_Sa(rho_gold, 1.0, 0.0)
    R_cross_um = R_cross * 1e6

    ax_b.loglog(masses, Sa_self_1s, color=PALETTE["teal"], lw=1.8,
                label=r"Self-dual CQ floor $S_{a,\mathrm{CQ}}^{1/2}$")
    ax_b.loglog(masses, Sa_SQL_1s, color=PALETTE["plum"], ls="--", lw=1.65,
                label=r"Quantum SQL $\sqrt{\hbar/(m t^2)}$")
    ax_b.fill_between(
        masses, Sa_SQL_1s, Sa_self_1s,
        where=(Sa_self_1s > Sa_SQL_1s),
        color=PALETTE["mint"], alpha=0.85,
        label=r"Super-SQL falsifiable regime",
    )
    ax_b.scatter([m_cross], [Sa_cross], color=PALETTE["crimson"], edgecolor="white",
                 linewidth=0.8, s=42, zorder=6)
    ax_b.annotate(
        r"$m_* = 1.58\times 10^{-11}\,\mathrm{kg}$" + "\n" + rf"($R_* = {R_cross_um:.2f}\,\mu\mathrm{{m}}$)",
        xy=(m_cross, Sa_cross),
        xytext=(5.0e-12, 2.2e-16),
        ha="center",
        fontsize=6.7, color=PALETTE["crimson"], fontweight="semibold",
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["crimson"], lw=0.9, mutation_scale=8),
    )
    clean_tag(ax_b, 0.04, 0.09,
              r"$\Gamma_{\mathrm{dec}} S_a(0) \geq \frac{2}{3\pi^4}\,g_{\mathrm{surf}}^2$",
              color=PALETTE["teal"], fontsize=6.7, va="bottom", bold=False, bg=False)

    ax_b.set_xlim(1e-20, 1e-4)
    ax_b.set_ylim(1e-18, 1e-6)
    ax_b.set_xticks([1e-20, 1e-16, 1e-12, 1e-8, 1e-4])
    ax_b.set_xlabel(r"Test-sphere mass $m$ [kg] (Au, $t=1\,\mathrm{s}$)")
    ax_b.set_ylabel(r"Acceleration ASD [$\mathrm{m\,s^{-2}\,Hz^{-1/2}}$]")
    panel_label(ax_b, "b", "Self-dual CQ vs. SQL (Thm. 1)", x=-0.19, y=1.06)
    style_axes(ax_b)
    ax_b.legend(loc="upper right", fontsize=6.4, handlelength=1.6, borderpad=0.3)

    # -------------------------------------------------------------------------
    # Panel (c): Self-dual crossover mass scaling m_* ~ zeta^{3/5} rho^{-4/5} t^{-9/5}
    # -------------------------------------------------------------------------
    materials = {
        "Silica":  2200.0,
        "Diamond": 3515.0,
        "Gold":   19300.0,
        "Osmium": 22590.0,
    }
    t_grid = np.logspace(-1.0, 2.0, 200)

    curve_specs = [
        ("Silica",  0.0, PALETTE["slate"], "--", 1.35, r"Silica ($\mathrm{SiO_2}$), SQL"),
        ("Diamond", 0.0, PALETTE["teal"],  "-.", 1.45, r"Diamond, SQL"),
        ("Gold",    0.0, PALETTE["amber"], "-",  1.50, r"Gold, SQL"),
        ("Osmium",  0.0, PALETTE["navy"],  "-",  1.60, r"Osmium, SQL"),
        ("Osmium", 10.0, PALETTE["plum"],  "-",  1.90, r"Osmium, $10\,\mathrm{dB}$ squeezed"),
    ]
    for mat, sq, col, ls, lw, lab in curve_specs:
        _, m_arr, _ = crossover_R_m_Sa(materials[mat], t_grid, sq)
        ax_c.loglog(t_grid, m_arr, color=col, ls=ls, lw=lw, label=lab)

    # Subtle levitated optomechanics target window
    ax_c.axhspan(1e-14, 1e-11, color=PALETTE["mint"], alpha=0.55, zorder=0)
    clean_tag(ax_c, 0.03, 0.34, "Levitated optomechanics\nwindow",
              color=PALETTE["sage"], fontsize=6.5, bold=False, bg=False)

    # Benchmark Osmium sweet spot (t = 10 s, 10 dB)
    R_os10, m_os10, Sa_os10 = crossover_R_m_Sa(materials["Osmium"], 10.0, 10.0)
    ax_c.scatter([10.0], [m_os10], color=PALETTE["plum"], edgecolor="white",
                 linewidth=0.7, s=68, marker="*", zorder=7)
    ax_c.annotate(
        r"Os ($10\,\mathrm{s}$, $10\,\mathrm{dB}$):" + "\n"
        + r"$R_* = 0.84\,\mu\mathrm{m}$, $m_* = 5.5\times 10^{-14}\,\mathrm{kg}$",
        xy=(10.0, m_os10),
        xytext=(0.18, 4.8e-16),
        fontsize=6.5, color=PALETTE["plum"], fontweight="semibold",
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["plum"], lw=0.95, mutation_scale=8),
    )

    ax_c.set_xlim(0.1, 100.0)
    ax_c.set_ylim(1e-16, 1e-8)
    ax_c.set_xlabel(r"Coherence / interrogation time $t$ [s]")
    ax_c.set_ylabel(r"Crossover mass $m_*$ [kg]")
    panel_label(ax_c, "c", r"Scaling $m_* \propto \zeta^{3/5}\rho^{-4/5}t^{-9/5}$ (Thm. 1)", x=-0.19, y=1.06)
    style_axes(ax_c)
    ax_c.legend(loc="upper right", fontsize=6.1, handlelength=1.5, borderpad=0.28)

    # -------------------------------------------------------------------------
    # Panel (d): Pointwise-in-frequency lock-in sensitivity + Fuchs 2024 bound
    # -------------------------------------------------------------------------
    f_grid = np.logspace(-4.0, 2.0, 300)
    omega_grid = 2.0 * np.pi * f_grid

    # Exact memory cutoffs:
    #   Fuchs et al. (2024): f_high = 26.7 Hz => tau_mem <= 1 / (2 pi * 26.7) = 5.961 ms
    #   Westphal et al. (2021): f_high = 12.7 mHz => tau_mem <= 1 / (2 pi * 0.0127) = 12.53 s
    f_fuchs = 26.7
    tau_fuchs = 1.0 / (2.0 * np.pi * f_fuchs)    # 5.961e-3 s
    f_westphal = 12.7e-3
    tau_westphal = 1.0 / (2.0 * np.pi * f_westphal)  # 12.53 s

    tau_specs = [
        (0.0,          PALETTE["navy"],    "-",  1.75, r"Markovian ($\tau_{\mathrm{mem}} = 0$)"),
        (tau_fuchs,    PALETTE["teal"],    "--", 1.75, r"Fuchs 2024 ($\tau_{\mathrm{mem}} \leq 5.96\,\mathrm{ms}$)"),
        (1.0,          PALETTE["amber"],   ":",  1.50, r"$\tau_{\mathrm{mem}} = 1\,\mathrm{s}$"),
        (tau_westphal, PALETTE["crimson"], "-.", 1.55, r"Westphal 2021 ($\tau_{\mathrm{mem}} \leq 12.5\,\mathrm{s}$)"),
    ]
    for tau_m, col, ls, lw, lab in tau_specs:
        Sa_f = Sa_os10 / np.sqrt(1.0 + (omega_grid * tau_m)**2)
        ax_d.loglog(f_grid, Sa_f, color=col, ls=ls, lw=lw, label=lab)

    # Shaded certified bands
    ax_d.axvspan(1e-4, f_westphal, color=PALETTE["ice"], alpha=0.75, zorder=0)
    ax_d.axvspan(f_westphal, f_fuchs, color=PALETTE["mint"], alpha=0.35, zorder=0)
    ax_d.axvline(f_westphal, color=PALETTE["sky"], ls=":", lw=0.95)
    ax_d.axvline(f_fuchs, color=PALETTE["teal"], ls="--", lw=1.05)

    # Direct clean labels for the two real-data lock-in benchmarks
    ax_d.text(f_westphal * 0.72, 4.2e-12, "Westphal 2021\n12.7 mHz",
              fontsize=6.2, color=PALETTE["sky"], ha="right", va="top")
    ax_d.text(f_fuchs * 0.75, 4.2e-12, "Fuchs 2024\n26.7 Hz",
              fontsize=6.3, color=PALETTE["teal"], ha="right", va="top", fontweight="semibold")

    # Crisp callout of 2,102x tightening & <0.12% sub-Hz attenuation in open lower-right band
    clean_tag(ax_d, 0.96, 0.42,
              r"$2{,}102\times$ tighter $\tau_{\mathrm{mem}}$" + "\n" + r"$<0.12\%$ loss ($f \leq 0.9\,\mathrm{Hz}$)",
              color=PALETTE["teal"], ha="right", va="center", fontsize=6.1, bold=True, bg=True)

    ax_d.set_xlim(1e-4, 1e2)
    ax_d.set_ylim(2e-14, 6e-12)
    ax_d.set_xticks([1e-4, 1e-2, 1e0, 1e2])
    ax_d.set_xlabel(r"Lock-in frequency $f = \omega/(2\pi)$ [Hz]")
    ax_d.set_ylabel(r"CQ floor $\sqrt{S_a(f)}$ [$\mathrm{m\,s^{-2}\,Hz^{-1/2}}$]")
    panel_label(ax_d, "d", "Pointwise-in-$\\omega$ lock-in floor (Thm. 1)", x=-0.20, y=1.07)
    style_axes(ax_d)
    ax_d.legend(loc="lower left", fontsize=6.0, handlelength=1.6, borderpad=0.28)

    print(f"[Fig 01] Crossover t=1s Au: m_*={m_cross:.3e} kg, R_*={R_cross_um:.2f} um")
    print(f"[Fig 01] Osmium 10s 10dB: R_*={R_os10*1e6:.3f} um, m_*={m_os10:.3e} kg, sqrt(S_a)={Sa_os10:.3e}")
    print(f"[Fig 01] Fuchs 2024: tau_mem<={tau_fuchs*1e3:.3f} ms vs Westphal {tau_westphal:.2f} s ({tau_westphal/tau_fuchs:.0f}x)")

    save_master_fig(fig, "fig01_ir_cq_master")


if __name__ == "__main__":
    main()
