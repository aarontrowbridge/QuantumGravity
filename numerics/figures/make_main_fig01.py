#!/usr/bin/env python3
"""Main Figure 1: Complex z-Plane (Causal Herglotz Cone vs. Derivative Truncations)
and Gravity-Impurity Duality & The Spin-2 Matter-Antiscreening Cliff.

Pure numpy + matplotlib conceptual vector schematic (NO scipy, NO hardcoded paths).
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
NUMERICS_DIR = REPO_ROOT / "numerics"
TRACKS_DIR = NUMERICS_DIR / "tracks"
SCRIPT_DIR = TRACKS_DIR
OUT_DIR = REPO_ROOT / "paper" / "figures"
PREVIEW_DIR = NUMERICS_DIR / "preview"

for _p in (str(NUMERICS_DIR), str(TRACKS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qg_pub_style import PALETTE, apply_pub_style


def draw_panel_a(ax) -> None:
    """Panel (a): Complex z-Plane — Causal Herglotz Cone vs. Derivative Truncations."""
    ax.set_xlim(-2.45, 3.35)
    ax.set_ylim(-1.82, 1.98)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(False)

    # Crisp background card defining the complex plane
    card = FancyBboxPatch(
        (-2.40, -1.76), 5.70, 3.66,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor="#FAFCFF",
        edgecolor="#CBD5E1",
        linewidth=0.75,
        zorder=0,
    )
    ax.add_patch(card)

    # Subtle analyticity wash in the right half-plane, clipped cleanly to card corners
    right_wash = Rectangle(
        (0.0, -1.80), 3.36, 3.74,
        facecolor=PALETTE["mint"],
        edgecolor="none",
        alpha=0.28,
        zorder=1,
    )
    ax.add_patch(right_wash)
    right_wash.set_clip_path(card)

    # Coordinate axes through origin (0, 0)
    re_axis = FancyArrowPatch(
        (-2.22, 0.0), (3.16, 0.0),
        arrowstyle="-|>,head_length=4.5,head_width=2.5",
        color=PALETTE["slate"],
        linewidth=0.95,
        zorder=2,
    )
    im_axis = FancyArrowPatch(
        (0.0, -1.62), (0.0, 1.78),
        arrowstyle="-|>,head_length=4.5,head_width=2.5",
        color=PALETTE["slate"],
        linewidth=0.95,
        zorder=2,
    )
    ax.add_patch(re_axis)
    ax.add_patch(im_axis)

    ax.text(3.18, -0.17, r"$\mathrm{Re}\,z$", fontsize=7.5, color=PALETTE["ink"],
            ha="right", va="top", fontweight="semibold", zorder=5)
    ax.text(0.11, 1.74, r"$\mathrm{Im}\,z$", fontsize=7.5, color=PALETTE["ink"],
            ha="left", va="center", fontweight="semibold", zorder=5)
    ax.text(-0.10, -0.13, r"$0$", fontsize=7.1, color=PALETTE["muted"],
            ha="right", va="top", zorder=5)

    # ------------------------------------------------------------------
    # RIGHT SIDE: Causal Herglotz-Nevanlinna Branch Cut & Pseudomode Poles
    # ------------------------------------------------------------------
    ax.plot([0.0, 2.88], [0.0, 0.0], color=PALETTE["mint"], linewidth=10.5,
            solid_capstyle="round", alpha=0.95, zorder=3)
    ax.plot([0.0, 2.84], [0.0, 0.0], color=PALETTE["teal"], linewidth=3.3,
            solid_capstyle="round", zorder=4)
    ax.scatter([0.0], [0.0], s=26, facecolor="white", edgecolor=PALETTE["teal"],
               linewidth=1.35, zorder=6)

    # Interlacing real-axis pseudomode poles with positive spectral weights
    pole_xs = np.array([0.38, 0.78, 1.22, 1.68, 2.16, 2.62])
    pole_ws = np.array([0.27, 0.37, 0.33, 0.24, 0.17, 0.11])
    for px, pw in zip(pole_xs, pole_ws):
        ax.plot([px, px], [0.0, pw], color=PALETTE["teal"], linewidth=1.2,
                alpha=0.85, zorder=5)
    ax.scatter(pole_xs, np.zeros_like(pole_xs), s=22, facecolor="white",
               edgecolor=PALETTE["teal"], linewidth=1.15, zorder=6)
    ax.text(1.50, 0.43, r"$\rho(\mu) \geq 0,\; w_j > 0$",
            fontsize=6.55, color=PALETTE["teal"], ha="center", va="bottom",
            fontweight="semibold", zorder=6)

    # Upper-right Herglotz Cone formula card
    herg_box = FancyBboxPatch(
        (0.46, 0.74), 2.72, 1.02,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="white",
        edgecolor=PALETTE["teal"],
        linewidth=0.95,
        alpha=0.96,
        zorder=7,
    )
    ax.add_patch(herg_box)
    ax.text(1.82, 1.61, "Closed Convex Herglotz–Nevanlinna Cone",
            fontsize=6.45, fontweight="bold", color=PALETTE["teal"],
            ha="center", va="top", zorder=8)
    ax.text(1.82, 1.24,
            r"$\Sigma(z) = c_0 + \int_0^\infty \frac{\rho(\mu)}{\mu - z}\,d\mu\;\;(\rho \geq 0)$",
            fontsize=6.85, color=PALETTE["ink"], ha="center", va="center", zorder=8)
    ax.text(1.82, 0.87,
            r"$\mathrm{Im}\,D_M(z) \neq 0$ for $\mathrm{Im}\,z \neq 0$",
            fontsize=6.3, color=PALETTE["navy"], ha="center", va="center", zorder=8)

    # Lower-right callout to real-axis pseudomode poles (Lean #6)
    ax.text(1.68, -0.78,
            "Real-axis pseudomode poles\n(interlacing positive residues · Lean #10)",
            fontsize=6.15, color=PALETTE["teal"], ha="center", va="center",
            linespacing=1.24, zorder=8)
    pole_ptr = FancyArrowPatch(
        (1.56, -0.55), (1.25, -0.11),
        arrowstyle="-|>,head_length=4.0,head_width=2.2",
        color=PALETTE["teal"], linewidth=0.90,
        connectionstyle="arc3,rad=-0.14", zorder=8,
    )
    ax.add_patch(pole_ptr)

    # Lower-right teal OS reflection positivity badge
    os_badge = FancyBboxPatch(
        (0.18, -1.62), 3.00, 0.41,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor=PALETTE["mint"],
        edgecolor=PALETTE["teal"],
        linewidth=0.85,
        zorder=7,
    )
    ax.add_patch(os_badge)
    ax.text(1.68, -1.415, "Zero complex ghosts  ·  OS Reflection Positive",
            fontsize=6.3, fontweight="bold", color=PALETTE["teal"],
            ha="center", va="center", zorder=8)

    # ------------------------------------------------------------------
    # LEFT SIDE: Finite Derivative Truncations (Stelle & Complex Ghosts)
    # ------------------------------------------------------------------
    trunc_box = FancyBboxPatch(
        (-2.28, 1.15), 2.10, 0.61,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor=PALETTE["rose"],
        edgecolor=PALETTE["crimson"],
        linewidth=0.90,
        zorder=7,
    )
    ax.add_patch(trunc_box)
    ax.text(-1.23, 1.56, "Finite Derivative Truncation",
            fontsize=6.4, fontweight="bold", color=PALETTE["crimson"],
            ha="center", va="center", zorder=8)
    ax.text(-1.23, 1.31, "(leaves Herglotz cone)",
            fontsize=6.1, style="italic", color=PALETTE["crimson"],
            ha="center", va="center", zorder=8)

    # Ghost poles: Stelle negative-real pole + complex-conjugate pair
    stelle_pt = (-1.62, 0.0)
    cg_up = (-0.70, 0.64)
    cg_dn = (-0.70, -0.64)

    # Conjugate-pair dashed connector
    ax.plot([cg_up[0], cg_dn[0]], [cg_up[1], cg_dn[1]],
            color=PALETTE["crimson"], linestyle="--", linewidth=0.75,
            alpha=0.55, zorder=4)

    for gx, gy in (stelle_pt, cg_up, cg_dn):
        halo = Circle((gx, gy), radius=0.18, facecolor=PALETTE["rose"],
                      edgecolor=PALETTE["crimson"], linewidth=0.60,
                      alpha=0.78, zorder=4)
        ax.add_patch(halo)
        ax.plot(gx, gy, marker="x", markersize=5.8, markeredgewidth=1.65,
                color=PALETTE["crimson"], zorder=6)

    # Clean vector pointers using FancyArrowPatch (consistent small heads)
    ptr_up = FancyArrowPatch(
        (-0.98, 1.11), (cg_up[0] - 0.09, cg_up[1] + 0.19),
        arrowstyle="-|>,head_length=3.8,head_width=2.1",
        color=PALETTE["crimson"], linewidth=0.85,
        connectionstyle="arc3,rad=-0.12", zorder=8,
    )
    ax.add_patch(ptr_up)

    ax.text(-1.66, 0.56, "Stelle ghost\npole",
            fontsize=6.05, fontweight="semibold", color=PALETTE["crimson"],
            ha="center", va="center", linespacing=1.18, zorder=8)
    ptr_st = FancyArrowPatch(
        (-1.64, 0.37), (stelle_pt[0], 0.21),
        arrowstyle="-|>,head_length=3.8,head_width=2.1",
        color=PALETTE["crimson"], linewidth=0.85, zorder=8,
    )
    ax.add_patch(ptr_st)

    ax.text(-1.66, -0.58, "Negative\nresidues",
            fontsize=5.95, color=PALETTE["crimson"],
            ha="center", va="center", linespacing=1.16, zorder=8)
    ptr_neg = FancyArrowPatch(
        (-1.64, -0.39), (stelle_pt[0], -0.21),
        arrowstyle="-|>,head_length=3.6,head_width=2.0",
        color=PALETTE["crimson"], linewidth=0.80, zorder=8,
    )
    ax.add_patch(ptr_neg)

    # Lower-left crimson warning badge
    cp_badge = FancyBboxPatch(
        (-2.28, -1.62), 2.12, 0.54,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor=PALETTE["rose"],
        edgecolor=PALETTE["crimson"],
        linewidth=0.80,
        zorder=7,
    )
    ax.add_patch(cp_badge)
    ax.text(-1.22, -1.24, "Complex ghosts · Negative residues",
            fontsize=5.65, fontweight="bold", color=PALETTE["crimson"],
            ha="center", va="center", zorder=8)
    ax.text(-1.22, -1.47, "Non-Markovian CP violation",
            fontsize=5.95, color=PALETTE["ink"], ha="center", va="center", zorder=8)

    ptr_dn = FancyArrowPatch(
        (cg_dn[0] - 0.12, cg_dn[1] - 0.16), (-0.98, -1.03),
        arrowstyle="-|>,head_length=3.8,head_width=2.1",
        color=PALETTE["crimson"], linewidth=0.85,
        connectionstyle="arc3,rad=-0.12", zorder=8,
    )
    ax.add_patch(ptr_dn)


def draw_panel_b(ax) -> None:
    """Panel (b): Gravity-Impurity Duality & The Spin-2 Matter-Antiscreening Cliff."""
    x_min, x_max = 0.0, 2.82
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.grid(False)

    # Style bottom mirror spine: Sub-Ohmic impurity exponent a = 1 - eta_2 / 2
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(PALETTE["navy"])
    ax.spines["bottom"].set_linewidth(1.05)

    eta_ticks = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    a_labels = ["1.00", "0.75", "0.50", "0.25", "0.00", "−0.25"]
    ax.set_xticks(eta_ticks)
    ax.set_xticklabels(a_labels, fontsize=7.1, color=PALETTE["navy"])
    ax.tick_params(axis="x", colors=PALETTE["navy"], length=3.5, width=0.85, pad=2.5)
    ax.set_xlabel(r"Sub-Ohmic impurity exponent  $a = 1 - \eta_2 / 2$",
                  fontsize=7.65, color=PALETTE["navy"], fontweight="semibold", labelpad=4.0)

    # Top mirror axis: Graviton anomalous dimension eta_2
    ax_top = ax.twiny()
    ax_top.set_xlim(x_min, x_max)
    ax_top.set_xticks(eta_ticks)
    ax_top.set_xticklabels([f"{t:.1f}" for t in eta_ticks], fontsize=7.1, color=PALETTE["teal"])
    ax_top.tick_params(axis="x", colors=PALETTE["teal"], length=3.5, width=0.85, pad=2.5)
    ax_top.spines["left"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.spines["top"].set_visible(True)
    ax_top.spines["top"].set_color(PALETTE["teal"])
    ax_top.spines["top"].set_linewidth(1.05)
    ax_top.grid(False)
    ax_top.set_xlabel(r"Graviton anomalous dimension  $\eta_2$",
                      fontsize=7.65, color=PALETTE["teal"], fontweight="semibold", labelpad=4.5)

    # Shaded Open Unitarity & BQP Window: 0 < eta_2 < 2
    ax.axvspan(0.0, 2.0, facecolor=PALETTE["mint"], alpha=0.68, zorder=0)

    # Shaded Forbidden Zone: eta_2 >= 2
    ax.axvspan(2.0, x_max, facecolor=PALETTE["rose"], alpha=0.84, zorder=0)
    hatch_rect = Rectangle(
        (2.0, 0.0), x_max - 2.0, 1.0,
        facecolor="none", edgecolor="#DFA6A6", hatch="///",
        linewidth=0.0, alpha=0.45, zorder=1,
    )
    ax.add_patch(hatch_rect)

    # Vertical Crimson Cliff Wall at eta_2 = 2 (a = 0)
    ax.axvline(2.0, color=PALETTE["crimson"], linewidth=2.3, zorder=5)

    # ------------------------------------------------------------------
    # Top Window Title & Central Duality Card (inside 0 < eta_2 < 2)
    # ------------------------------------------------------------------
    ax.text(1.00, 0.915,
            "Open Unitarity & BQP Window   " + r"$(0 < \eta_2 < 2 \;\Leftrightarrow\; 0 < a < 1)$",
            fontsize=6.35, fontweight="bold", color=PALETTE["teal"],
            ha="center", va="center", zorder=6)

    duality_box = FancyBboxPatch(
        (0.08, 0.625), 1.83, 0.215,
        boxstyle="round,pad=0.02,rounding_size=0.045",
        facecolor="white",
        edgecolor=PALETTE["teal"],
        linewidth=0.90,
        alpha=0.97,
        zorder=6,
    )
    ax.add_patch(duality_box)
    ax.text(0.995, 0.772,
            "Ghost-free 4D QG   " + r"$\longleftrightarrow$" + "   Polylog BQP rank",
            fontsize=6.45, fontweight="bold", color=PALETTE["navy"],
            ha="center", va="center", zorder=7)
    ax.text(0.995, 0.680,
            r"$M = \mathcal{O}\!\left((1 - \eta_2/2)^{-1}\log(T/\varepsilon)\right)$",
            fontsize=6.75, color=PALETTE["teal"], ha="center", va="center", zorder=7)

    # ------------------------------------------------------------------
    # Forbidden Cliff Callout (upper-right rose zone)
    # ------------------------------------------------------------------
    cliff_box = FancyBboxPatch(
        (2.065, 0.625), 0.705, 0.325,
        boxstyle="round,pad=0.015,rounding_size=0.04",
        facecolor="white",
        edgecolor=PALETTE["crimson"],
        linewidth=0.85,
        alpha=0.95,
        zorder=6,
    )
    ax.add_patch(cliff_box)
    ax.text(2.418, 0.885, "Matter-Antiscreening",
            fontsize=5.85, fontweight="bold", color=PALETTE["crimson"],
            ha="center", va="center", zorder=7)
    ax.text(2.418, 0.805, r"Cliff ($\eta_2 = 2,\, a = 0$)",
            fontsize=5.85, fontweight="bold", color=PALETTE["crimson"],
            ha="center", va="center", zorder=7)
    ax.text(2.418, 0.695, "UV divergence &\nBQP blowup",
            fontsize=5.65, color=PALETTE["ink"], ha="center", va="center",
            linespacing=1.18, zorder=7)

    # ------------------------------------------------------------------
    # Physical Theory Track along y = 0.325
    # ------------------------------------------------------------------
    y_track = 0.325
    ax.plot([0.04, 2.74], [y_track, y_track], color=PALETTE["slate"],
            linewidth=0.95, alpha=0.55, zorder=3)

    # 1. Pure 4D GR: eta_2^* = 21/115 ~ 0.1826
    eta_gr = 21.0 / 115.0
    ax.scatter([eta_gr], [y_track], s=42, facecolor=PALETTE["navy"],
               edgecolor="white", linewidth=1.0, zorder=7)
    ax.plot([eta_gr, 0.44], [y_track - 0.03, 0.195], color=PALETTE["navy"],
            linewidth=0.80, zorder=5)
    ax.text(0.46, 0.150, "Pure 4D GR", fontsize=6.4, fontweight="bold",
            color=PALETTE["navy"], ha="center", va="center", zorder=7)
    ax.text(0.46, 0.070, r"$\eta_2^* = \frac{21}{115} \approx 0.18$",
            fontsize=6.3, color=PALETTE["ink"], ha="center", va="center", zorder=7)

    # 2. Rescued SM + Dark U(1)_D interval: [1.42, 1.86]
    ax.plot([1.42, 1.86], [y_track, y_track], color=PALETTE["teal"],
            linewidth=5.2, solid_capstyle="round", zorder=6)
    ax.scatter([1.42, 1.86], [y_track, y_track], s=26, facecolor="white",
               edgecolor=PALETTE["teal"], linewidth=1.2, zorder=7)
    ax.plot([1.64, 1.45], [y_track - 0.035, 0.198], color=PALETTE["teal"],
            linewidth=0.85, zorder=5)
    ax.text(1.42, 0.152, r"SM + Dark $U(1)_D$",
            fontsize=6.4, fontweight="bold", color=PALETTE["teal"],
            ha="center", va="center", zorder=7)
    ax.text(1.42, 0.070, r"$\eta_2^* \approx 1.42$" + "–" + r"$1.86 \in (0, 2)$",
            fontsize=6.15, color=PALETTE["ink"], ha="center", va="center", zorder=7)

    # 3. Bare SM (unstable): eta_2 > 2
    eta_sm = 2.42
    ax.scatter([eta_sm], [y_track], s=46, marker="X", facecolor=PALETTE["crimson"],
               edgecolor="white", linewidth=0.55, zorder=7)
    ax.text(2.42, 0.168, "Bare SM", fontsize=6.35, fontweight="bold",
            color=PALETTE["crimson"], ha="center", va="center", zorder=7)
    ax.text(2.42, 0.075, "falls off cliff\n" + r"($\eta_2 > 2$)",
            fontsize=5.8, color=PALETTE["ink"], ha="center", va="center",
            linespacing=1.16, zorder=7)

    # 4. Curved Teal Rescue Arrow pulling Bare SM back across the cliff into (0, 2)
    rescue_arrow = FancyArrowPatch(
        (eta_sm - 0.04, y_track + 0.045),
        (1.66, y_track + 0.050),
        connectionstyle="arc3,rad=0.47",
        arrowstyle="-|>,head_length=5.0,head_width=2.9",
        color=PALETTE["teal"],
        linewidth=1.85,
        zorder=8,
    )
    ax.add_patch(rescue_arrow)
    ax.text(2.02, 0.525, r"Dark $U(1)_D$ rescue",
            fontsize=6.1, fontweight="bold", color=PALETTE["teal"],
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                      edgecolor=PALETTE["teal"], linewidth=0.65, alpha=0.96),
            zorder=9)


def main() -> None:
    apply_pub_style()

    fig = plt.figure(figsize=(7.6, 3.45))
    ax_a = fig.add_axes([0.015, 0.048, 0.485, 0.840])
    ax_b = fig.add_axes([0.535, 0.140, 0.452, 0.635])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)

    # Perfectly horizontally aligned figure-level panel headers
    hdr_y = 0.935
    fig.text(0.015, hdr_y, "(a)", fontsize=9.6, fontweight="bold",
             color=PALETTE["ink"], va="bottom", ha="left")
    fig.text(0.049, hdr_y,
             r"Complex $z$-Plane: Causal Herglotz Cone vs. Derivative Truncations",
             fontsize=8.15, fontweight="semibold", color=PALETTE["ink"],
             va="bottom", ha="left")

    fig.text(0.530, hdr_y, "(b)", fontsize=9.6, fontweight="bold",
             color=PALETTE["ink"], va="bottom", ha="left")
    fig.text(0.566, hdr_y,
             "Gravity–Impurity Duality & Spin-2 Matter-Antiscreening Cliff",
             fontsize=8.15, fontweight="semibold", color=PALETTE["ink"],
             va="bottom", ha="left")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig_main01_herglotz_cone_gravity_impurity_duality"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=260, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED: {pdf_path}")
    print(f"PREVIEW: {png_path}")


if __name__ == "__main__":
    main()
