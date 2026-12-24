"""Master Figure 11: Asymptotically Safe dS_4 Horizon Entropy Floor and
46-Decade Multi-Messenger Empirical Synthesis & 2026–2040 Falsification Map.

Exact numerical calculations and published datasets from:
  - track9_ds4_entropy_and_master_data.py (Panels a, b)
  - track22_sm_unification_and_cdt.py     (4D CDT lattice benchmark)
  - qg_spectral_closures.tex Table 2      (All 10 real 2016–2025 datasets + gates)
"""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def compute_panel_a():
    """Asymptotically Safe Gibbons–Hawking entropy S_dS(H) & Planckian floor (track9)."""
    H_over_Mpl = np.logspace(-6.0, 2.0, 400)
    S_GR = np.pi / (H_over_Mpl**2)
    g_pure = np.sqrt(0.8697)    # Pure 4D GR: g_* = 0.933 -> floor 3.37 nats
    g_smdp = np.sqrt(3.3095)    # SM + Dark U(1)_D: g_* = 1.819 -> floor 1.73 nats
    S_AS_pure = np.pi / (H_over_Mpl**2) + np.pi / g_pure
    S_AS_smdp = np.pi / (H_over_Mpl**2) + np.pi / g_smdp

    H_inf_ratio = 2.2e13 / 1.2209e19  # 1.80e-6 (ACT-2025 Starobinsky inflation)
    S_inf = np.pi / (H_inf_ratio**2)
    return H_over_Mpl, S_GR, S_AS_pure, S_AS_smdp, g_pure, g_smdp, H_inf_ratio, S_inf


def compute_panel_b():
    """All 10 real 2016–2025 datasets, 4D CDT lattice, and 2026–2040 falsification gates."""
    hbar_eVs = 6.582119569e-16
    c_ms = 2.99792458e8
    hbar_c_eVm = hbar_eVs * c_ms  # 1.9732698e-7 eV*m

    # Each entry: (y_label, E_val_eV, kind, color, summary_text)
    # kind in {"real", "gate", "both"}
    rows = [
        ("LISA Pathfinder (2016/18)",     2 * np.pi * 1e-3 * hbar_eVs,     "real", PALETTE["navy"],
         r"$S_a^{1/2} = 1.7\times 10^{-15}\,\mathrm{m\,s^{-2}/\sqrt{Hz}}$"),
        ("Westphal et al. (2021)",        2 * np.pi * 12.7e-3 * hbar_eVs,  "real", PALETTE["navy"],
         r"$\tau_{\mathrm{mem}} \leq 12.5\,\mathrm{s}$ (90 mg Au)"),
        ("Fuchs et al. (2024)",           2 * np.pi * 26.7 * hbar_eVs,     "real", PALETTE["sky"],
         r"$\tau_{\mathrm{mem}} \leq 5.96\,\mathrm{ms}$ ($2{,}102\times$ tighter)"),
        ("GWTC-3 + GW250114 (2025)",      2 * np.pi * 251.7 * hbar_eVs,    "both", PALETTE["amber"],
         r"$|\delta f_{220}| < 1.8\% \;\to$ LISA / ET / BBO"),
        ("Overstreet et al. (2022)",      hbar_c_eVm / 0.25,               "real", PALETTE["sky"],
         r"Rb grav. Aharonov–Bohm ($\Delta x = 25\,\mathrm{cm}$)"),
        ("Eöt-Wash (Lee 2020)",           hbar_c_eVm / 38.6e-6,            "real", PALETTE["teal"],
         r"$\lambda < 38.6\,\mu\mathrm{m}$; $M_* > 4.01\,\mathrm{meV}$"),
        ("Osmium SQL CQ Gate",            hbar_c_eVm / 0.836e-6,           "gate", PALETTE["plum"],
         r"$0.84\,\mu\mathrm{m}$ Os falsifies all CQ (2026–35)"),
        ("LHC + NA64 / FASER / LDMX",     1.3e13,                          "both", PALETTE["crimson"],
         r"$M_H \approx 129\,\mathrm{GeV}$; dark $U(1)_D$ gate"),
        ("Planck 18 + ACT DR6 (2025)",    2.2e22,                          "both", PALETTE["teal"],
         r"$n_s = 0.9747, r = 0.0068$ (LiteBIRD / S4)"),
        ("4D CDT Lattice + Planck UV",    1.2209e28,                       "real", PALETTE["ink"],
         r"$d_s: 4 \to 2$ (CDT); $0 < \eta_2^* < 2$"),
    ]
    return rows


def main():
    apply_pub_style()

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.4, 3.35),
        gridspec_kw={"width_ratios": [1.0, 1.48]},
    )
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.87, wspace=0.46)

    # =========================================================================
    # Panel (a): RG-Improved / Covariant dS_4 Entropy & Planckian Floor
    # =========================================================================
    H_ratio, S_GR, S_AS_pure, S_AS_smdp, g_pure, g_smdp, H_inf, S_inf = compute_panel_a()

    ax_a.loglog(H_ratio, S_GR, color=PALETTE["crimson"], ls="--", lw=1.45,
                label=r"Classical GR: $\pi(M_{\mathrm{Pl}}/H)^2$")
    ax_a.loglog(H_ratio, S_AS_pure, color=PALETTE["navy"], lw=1.85,
                label=rf"Pure GR ($S_{{\min}} = {np.pi/g_pure:.2f}$)")
    ax_a.loglog(H_ratio, S_AS_smdp, color=PALETTE["teal"], ls="-.", lw=1.7,
                label=rf"SM+$U(1)_D$ ($S_{{\min}} = {np.pi/g_smdp:.2f}$)")

    ax_a.axhline(np.pi / g_pure, color=PALETTE["navy"], ls=":", lw=0.8, alpha=0.5)
    ax_a.axvline(H_inf, color=PALETTE["plum"], ls=":", lw=0.95, alpha=0.7)
    ax_a.scatter([H_inf], [S_inf], color=PALETTE["amber"], ec=PALETTE["ink"], s=65, zorder=8, marker="*", lw=0.6)

    ax_a.annotate(
        "ACT-25 inflation\n" + r"($S_{\mathrm{dS}} \approx 10^{12}$)",
        xy=(H_inf, S_inf), xytext=(1.2e-4, 1.5e9),
        fontsize=6.4, color=PALETTE["plum"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["plum"], lw=0.8, shrinkA=2, shrinkB=4),
    )
    ax_a.annotate(
        r"Universal floor" + "\n" + r"$S_{\mathrm{dS}}^{\min} = \pi/g_*$" + "\n(Thm. 4(ii))",
        xy=(14.0, np.pi / g_pure), xytext=(0.45, 2.5e3),
        fontsize=6.4, color=PALETTE["navy"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.8, shrinkA=2, shrinkB=3),
    )

    ax_a.set_xlim(1e-6, 1e2)
    ax_a.set_ylim(2e-2, 1e14)
    ax_a.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_a.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax_a.set_xlabel(r"Hubble ratio $H / M_{\mathrm{Pl}}$")
    ax_a.set_ylabel(r"de Sitter entropy $S_{\mathrm{dS}}(H)$ (nats)")
    ax_a.legend(loc="lower left", fontsize=6.0, handlelength=1.5, borderpad=0.28)
    style_axes(ax_a)
    panel_label(ax_a, "a", r"$\mathrm{dS}_4$ Entropy & Planckian Floor", x=-0.18, y=1.07)

    # =========================================================================
    # Panel (b): 46-Decade Multi-Messenger Synthesis & Falsification Map
    # =========================================================================
    rows = compute_panel_b()
    n_rows = len(rows)
    y_pos = np.arange(n_rows)

    # Whisper-light vertical energy-regime bands across 46 decades
    ax_b.axvspan(1e-19, 1e-8, color=PALETTE["ice"], alpha=0.42, zorder=0)
    ax_b.axvspan(1e-8, 1e3, color=PALETTE["mint"], alpha=0.32, zorder=0)
    ax_b.axvspan(1e8, 1e17, color=PALETTE["sand"], alpha=0.38, zorder=0)
    ax_b.axvspan(1e19, 1e30, color=PALETTE["ice"], alpha=0.42, zorder=0)

    # Subtle regime headers at top
    regime_headers = [
        (1e-14, "IR / GW", PALETTE["navy"]),
        (1e-3,  "Tabletop", PALETTE["teal"]),
        (1e13,  "Collider", PALETTE["amber"]),
        (1e25,  "Inflation / UV", PALETTE["ink"]),
    ]
    for e_hdr, txt_hdr, col_hdr in regime_headers:
        ax_b.text(e_hdr, n_rows - 0.15, txt_hdr, ha="center", va="bottom",
                  fontsize=5.8, color=col_hdr, alpha=0.8, fontweight="semibold")

    for i, (name, E_val, kind, col, summary) in enumerate(rows):
        # Clean hairline stem from left axis to energy point
        stem_alpha = 0.22 if E_val > 1e4 else 0.34
        ax_b.plot([1e-19, E_val], [i, i], color=col, lw=0.85, alpha=stem_alpha, zorder=2)

        if kind == "real":
            ax_b.scatter([E_val], [i], color=col, ec="white", s=34, zorder=6, marker="o", lw=0.65)
        elif kind == "gate":
            ax_b.scatter([E_val], [i], color=PALETTE["amber"], ec=PALETTE["ink"], s=68, zorder=7, marker="*", lw=0.55)
        else:  # "both": real dataset + 2026-2040 falsification gate
            ax_b.scatter([E_val], [i], color=col, ec="white", s=34, zorder=6, marker="o", lw=0.65)
            # Place gold star with clean visual gap to the right of the real-data marker
            e_star = E_val * 70.0
            ax_b.scatter([e_star], [i], color=PALETTE["amber"], ec=PALETTE["ink"], s=54, zorder=7, marker="*", lw=0.5)

        # Direct annotation placed cleanly on open side
        if E_val < 1e4:
            x_txt = E_val * (2800.0 if kind == "both" else 22.0)
            ax_b.text(x_txt, i, summary, va="center", ha="left", fontsize=5.95, color=col, fontweight="semibold")
        else:
            x_txt = E_val / 20.0
            ax_b.text(
                x_txt, i, summary, va="center", ha="right", fontsize=5.95, color=col, fontweight="semibold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.86),
                zorder=8,
            )

    ax_b.set_xscale("log")
    ax_b.set_xlim(1e-19, 1e30)
    ax_b.set_ylim(-0.65, n_rows + 0.35)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([r[0] for r in rows], fontsize=6.25)
    ax_b.xaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax_b.set_xlabel(r"Characteristic energy scale $E$ (eV) — 46 decades")
    ax_b.grid(True, axis="x", which="major", alpha=0.45)
    ax_b.grid(False, axis="y")
    style_axes(ax_b)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["navy"],
               markeredgecolor="white", markersize=5.2, label="Real 2016–25 / CDT"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=PALETTE["amber"],
               markeredgecolor=PALETTE["ink"], markeredgewidth=0.5, markersize=7.0, label="2026–40 gate"),
    ]
    ax_b.legend(handles=legend_handles, loc="lower right", fontsize=5.8,
                framealpha=0.92, borderpad=0.25, handletextpad=0.3)
    panel_label(ax_b, "b", "46-Decade Empirical & Falsification Map", x=-0.38, y=1.07)

    save_master_fig(fig, "fig11_empirical_master_map")


if __name__ == "__main__":
    main()
