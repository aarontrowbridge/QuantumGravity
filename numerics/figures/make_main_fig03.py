#!/usr/bin/env python3
"""Main Explanatory Figure 3: Classical GR vs. Regular Kerr-Herglotz Black Hole Interior,
Two-Layer Nonlinear Defense, and Direct Unitary Page Turnover.

Pure numpy + matplotlib conceptual vector schematic using the unified Nature / PRX
editorial palette from qg_pub_style.py (ZERO scipy, ZERO hardcoded absolute paths).
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Arc,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
)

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


def add_rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = "white",
    edgecolor: str = "#CBD5E1",
    lw: float = 0.75,
    rounding: float = 1.6,
    alpha: float = 1.0,
    zorder: int = 2,
    ls: str = "-",
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def add_arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str,
    lw: float = 0.95,
    ls: str = "-",
    rad: float = 0.0,
    mutation_scale: float = 8.0,
    zorder: int = 6,
) -> FancyArrowPatch:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=mutation_scale,
        zorder=zorder,
        shrinkA=0.0,
        shrinkB=0.0,
    )
    ax.add_patch(arr)
    return arr


def draw_starburst(
    ax,
    cx: float,
    cy: float,
    rx_outer: float,
    ry_outer: float,
    rx_inner: float,
    ry_inner: float,
    n_points: int = 12,
    facecolor: str = "#B03030",
    edgecolor: str = "#7F1D1D",
    lw: float = 0.65,
    zorder: int = 7,
) -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, 2 * n_points, endpoint=False) + 0.15
    xs = []
    ys = []
    for i, ang in enumerate(angles):
        rx = rx_outer if i % 2 == 0 else rx_inner
        ry = ry_outer if i % 2 == 0 else ry_inner
        xs.append(cx + rx * np.cos(ang))
        ys.append(cy + ry * np.sin(ang))
    poly = Polygon(
        np.column_stack([xs, ys]),
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(poly)


def draw_zigzag_singularity(
    ax,
    x_center: float,
    y_bot: float,
    y_top: float,
    amp: float = 1.6,
    n_teeth: int = 8,
    color: str = "#B03030",
    lw: float = 1.45,
    zorder: int = 7,
) -> None:
    ys = np.linspace(y_bot, y_top, 2 * n_teeth + 1)
    xs = np.empty_like(ys)
    xs[0::2] = x_center - amp
    xs[1::2] = x_center + amp
    ax.plot(xs, ys, color=color, lw=lw, solid_joinstyle="miter", zorder=zorder)


def draw_wavy_arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    amp: float = 0.85,
    n_waves: float = 3.0,
    color: str = "#B03030",
    lw: float = 0.90,
    zorder: int = 6,
) -> None:
    t = np.linspace(0.0, 1.0, 120)
    dx = x1 - x0
    dy = y1 - y0
    L = np.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    env = np.sin(np.pi * t) ** 0.7
    wave = amp * env * np.sin(2.0 * np.pi * n_waves * t)
    xs = x0 + dx * t + nx * wave
    ys = y0 + dy * t + ny * wave
    ax.plot(xs[:-6], ys[:-6], color=color, lw=lw, zorder=zorder)
    add_arrow(
        ax,
        (float(xs[-8]), float(ys[-8])),
        (x1, y1),
        color=color,
        lw=lw,
        mutation_scale=7.0,
        zorder=zorder,
    )


def draw_panel_a(ax) -> None:
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    # Aspect ratio factor (height_in / width_in ~ 0.84) for true geometric circles
    ar_a = 0.84

    # Panel title
    ax.text(
        0.0, 103.0, "(a)",
        fontsize=9.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="bottom",
    )
    ax.text(
        7.5, 103.0, "Classical GR vs. Regular Kerr–Herglotz Interior",
        fontsize=8.6, fontweight="semibold", color=PALETTE["ink"], ha="left", va="bottom",
    )

    x_rp = 21.0
    x_rm = 50.0

    # =========================================================================
    # TOP STRIP: CLASSICAL GR BLACK HOLE (y in [53.5, 98.5])
    # =========================================================================
    add_rounded_box(
        ax, 0.8, 53.5, 98.4, 45.0,
        facecolor="#FFF9F9", edgecolor="#E6B8B8", lw=0.82, rounding=2.2, zorder=1
    )
    add_rounded_box(
        ax, 2.5, 91.2, 30.8, 5.4,
        facecolor=PALETTE["crimson"], edgecolor="none", lw=0.0, rounding=1.3, zorder=4
    )
    ax.text(
        17.9, 93.9, "CLASSICAL GR BLACK HOLE",
        fontsize=5.5, fontweight="bold", color="white", ha="center", va="center", zorder=5
    )

    # Radial spine along y = 76.6
    y_top_axis = 76.6
    ax.plot([4.5, 81.0], [y_top_axis, y_top_axis], color="#CBD5E1", lw=1.1, zorder=2)
    add_arrow(ax, (6.0, y_top_axis), (18.5, y_top_axis), color=PALETTE["slate"], lw=0.95, mutation_scale=7.5, zorder=5)
    add_arrow(ax, (23.5, y_top_axis), (44.0, y_top_axis), color=PALETTE["slate"], lw=0.95, mutation_scale=7.5, zorder=5)
    add_arrow(ax, (56.2, y_top_axis), (78.0, y_top_axis), color=PALETTE["crimson"], lw=1.05, mutation_scale=7.5, zorder=5)

    # Exterior label
    ax.text(10.5, 80.6, "Exterior\n" + r"$r \gg r_+$", fontsize=5.3, color=PALETTE["muted"],
            ha="center", va="bottom", linespacing=1.12, zorder=5)

    # Outer horizon r_+ (x = 21.0)
    ax.plot([x_rp, x_rp], [69.6, 83.6], color=PALETTE["slate"], lw=1.35, ls="--", zorder=4)
    ax.text(x_rp, 84.8, r"Outer $r_+$", fontsize=5.95, fontweight="bold",
            color=PALETTE["ink"], ha="center", va="bottom", zorder=5)

    # Hawking radiation wavy arrow escaping r_+ -> Hawking information loss pill
    draw_wavy_arrow(ax, x_rp + 1.4, 82.8, 37.5, 91.0, amp=0.85, n_waves=2.5,
                    color=PALETTE["crimson"], lw=0.88, zorder=6)
    add_rounded_box(
        ax, 38.2, 88.2, 34.5, 7.6,
        facecolor=PALETTE["rose"], edgecolor=PALETTE["crimson"], lw=0.65, rounding=1.4, zorder=5
    )
    ax.text(
        55.45, 92.0, "Hawking information loss",
        fontsize=5.8, fontweight="bold", color=PALETTE["crimson"], ha="center", va="center", zorder=6
    )

    # Inner Cauchy horizon r_- (x = 50.0) with crimson jagged explosion
    ax.plot([x_rm, x_rm], [70.0, 82.6], color=PALETTE["crimson"], lw=1.15, ls=":", zorder=4)
    draw_starburst(
        ax, x_rm, y_top_axis,
        rx_outer=4.8, ry_outer=4.8 / ar_a, rx_inner=2.1, ry_inner=2.1 / ar_a,
        n_points=11, facecolor="#FDECEC", edgecolor=PALETTE["crimson"], lw=0.85, zorder=6
    )
    draw_starburst(
        ax, x_rm, y_top_axis,
        rx_outer=2.3, ry_outer=2.3 / ar_a, rx_inner=1.0, ry_inner=1.0 / ar_a,
        n_points=9, facecolor=PALETTE["crimson"], edgecolor="#7F1D1D", lw=0.50, zorder=7
    )
    ax.text(x_rm, 84.2, r"Cauchy $r_-$", fontsize=5.9, fontweight="bold",
            color=PALETTE["crimson"], ha="center", va="bottom", zorder=6)

    # Mass inflation badge below r_-
    add_rounded_box(
        ax, 3.2, 55.5, 51.0, 11.2,
        facecolor="white", edgecolor=PALETTE["crimson"], lw=0.68, rounding=1.4, zorder=5
    )
    ax.text(
        28.7, 61.1,
        "Exponential mass inflation\n" + r"$m_{\mathrm{int}},\,K \propto e^{2\kappa_- v}$",
        fontsize=5.65, fontweight="semibold", color=PALETTE["crimson"],
        ha="center", va="center", linespacing=1.22, zorder=6
    )
    add_arrow(ax, (43.2, 66.7), (x_rm - 2.3, y_top_axis - 4.7), color=PALETTE["crimson"],
              lw=0.82, mutation_scale=6.5, zorder=7)

    # Crimson zigzag singularity wall at x = 82.0
    x_sing = 82.0
    draw_zigzag_singularity(ax, x_sing, 71.0, 85.4, amp=1.9, n_teeth=6, color=PALETTE["crimson"], lw=1.45, zorder=6)
    ax.text(90.8, 80.8, r"$K \to \infty$", fontsize=6.5, fontweight="bold",
            color=PALETTE["crimson"], ha="center", va="center", zorder=6)
    ax.text(90.8, 74.4, r"$r \to 0$", fontsize=5.7, color=PALETTE["crimson"],
            ha="center", va="center", zorder=6)

    # Singularity badge below-right
    add_rounded_box(
        ax, 57.0, 55.5, 40.0, 11.2,
        facecolor=PALETTE["rose"], edgecolor=PALETTE["crimson"], lw=0.68, rounding=1.4, zorder=5
    )
    ax.text(
        77.0, 61.1,
        "Spacelike / ring singularity\n" + r"Geodesic incompleteness ($K \to \infty$)",
        fontsize=5.55, fontweight="semibold", color=PALETTE["crimson"],
        ha="center", va="center", linespacing=1.22, zorder=6
    )
    add_arrow(ax, (x_sing, 66.7), (x_sing, 70.6), color=PALETTE["crimson"],
              lw=0.82, mutation_scale=6.5, zorder=7)

    # =========================================================================
    # SUBTLE DIVIDER BETWEEN CLASSICAL GR & REGULAR KERR-HERGLOTZ
    # =========================================================================
    ax.plot([2.5, 44.5], [50.4, 50.4], color="#CBD5E1", lw=0.65, ls="--", zorder=2)
    ax.plot([55.5, 97.5], [50.4, 50.4], color="#CBD5E1", lw=0.65, ls="--", zorder=2)
    ax.text(50.0, 50.4, "vs.", fontsize=6.0, style="italic", fontweight="bold",
            color=PALETTE["muted"], ha="center", va="center", zorder=3)

    # =========================================================================
    # BOTTOM STRIP: REGULAR KERR-HERGLOTZ BH (y in [1.5, 47.5])
    # =========================================================================
    add_rounded_box(
        ax, 0.8, 1.5, 98.4, 46.0,
        facecolor="#F6FBF9", edgecolor="#99D5C9", lw=0.85, rounding=2.2, zorder=1
    )
    add_rounded_box(
        ax, 2.5, 40.3, 35.0, 5.4,
        facecolor=PALETTE["teal"], edgecolor="none", lw=0.0, rounding=1.3, zorder=4
    )
    ax.text(
        20.0, 43.0, "REGULAR KERR–HERGLOTZ BH",
        fontsize=5.35, fontweight="bold", color="white", ha="center", va="center", zorder=5
    )

    # Radial spine at y = 24.8
    y_bot_axis = 24.8
    ax.plot([4.5, 89.0], [y_bot_axis, y_bot_axis], color="#B7DDD5", lw=1.2, zorder=2)
    add_arrow(ax, (5.5, y_bot_axis), (18.2, y_bot_axis), color=PALETTE["teal"], lw=0.95, mutation_scale=7.5, zorder=5)
    add_arrow(ax, (24.0, y_bot_axis), (42.8, y_bot_axis), color=PALETTE["teal"], lw=0.95, mutation_scale=7.5, zorder=5)
    add_arrow(ax, (54.0, y_bot_axis), (67.4, y_bot_axis), color=PALETTE["teal"], lw=0.95, mutation_scale=7.5, zorder=5)
    add_arrow(ax, (78.4, y_bot_axis), (86.4, y_bot_axis), color=PALETTE["amber"], lw=1.05, mutation_scale=7.5, zorder=5)

    # Exterior label
    ax.text(10.5, 28.4, "Exterior\n" + r"$r \gg r_+$", fontsize=5.3, color=PALETTE["muted"],
            ha="center", va="bottom", linespacing=1.12, zorder=5)

    # Outer stretched horizon r_+ (x = 21.0)
    add_rounded_box(
        ax, x_rp - 1.4, 17.8, 2.8, 14.0,
        facecolor=PALETTE["mint"], edgecolor=PALETTE["teal"], lw=0.95, rounding=0.9, zorder=4
    )
    ax.plot([x_rp, x_rp], [18.3, 31.3], color=PALETTE["teal"], lw=0.9, ls="--", zorder=5)
    ax.text(x_rp, 33.1, r"Stretched $r_+$", fontsize=5.9, fontweight="bold",
            color=PALETTE["teal"], ha="center", va="bottom", zorder=5)

    # Teal badge below stretched horizon r_+
    add_rounded_box(
        ax, 2.5, 3.6, 46.8, 11.4,
        facecolor="white", edgecolor=PALETTE["teal"], lw=0.70, rounding=1.4, zorder=5
    )
    ax.text(
        25.9, 9.3,
        r"Hermitian $H_{\mathrm{hor}}$ · GOE$\to$GUE" + "\n" + r"$\lambda_L \leq 1/(9\ell_{\mathrm{Sen}})$ (unitary)",
        fontsize=5.55, fontweight="semibold", color=PALETTE["teal"],
        ha="center", va="center", linespacing=1.22, zorder=6
    )
    add_arrow(ax, (x_rp, 15.0), (x_rp, 17.6), color=PALETTE["teal"],
              lw=0.80, mutation_scale=6.5, zorder=7)

    # Inner horizon r_- (x = 50.0) shielded by two distinct concentric arcs
    ax.plot([x_rm, x_rm], [17.8, 31.6], color=PALETTE["navy"], lw=1.15, ls=":", zorder=4)
    # Layer 1 inner arc (navy) + Layer 2 outer arc (teal), cleanly spaced!
    arc_inner = Arc((x_rm + 0.4, y_bot_axis), 6.2, 11.2, angle=0, theta1=108, theta2=252,
                    color=PALETTE["navy"], lw=1.30, zorder=6)
    arc_outer = Arc((x_rm + 0.4, y_bot_axis), 10.6, 15.2, angle=0, theta1=114, theta2=246,
                    color=PALETTE["teal"], lw=1.35, zorder=6)
    ax.add_patch(arc_inner)
    ax.add_patch(arc_outer)
    ax.text(x_rm, 32.8, r"Inner $r_-$", fontsize=5.75, fontweight="bold",
            color=PALETTE["navy"], ha="center", va="bottom", zorder=5)

    # Shield badge centered squarely over x_rm = 50.0!
    add_rounded_box(
        ax, 39.2, 39.2, 23.0, 6.5,
        facecolor=PALETTE["ice"], edgecolor=PALETTE["navy"], lw=0.68, rounding=1.3, zorder=5
    )
    ax.text(
        50.7, 42.45, "Two-Layer Defense",
        fontsize=5.40, fontweight="bold", color=PALETTE["navy"], ha="center", va="center", zorder=6
    )
    add_arrow(ax, (x_rm, 39.2), (x_rm, 36.2), color=PALETTE["navy"],
              lw=0.78, mutation_scale=6.0, zorder=7)

    # Smooth finite core r_min > 0 at (73.0, y_bot_axis) — exact geometric circle!
    x_core = 73.0
    r_core_out = 4.9
    r_core_in = 2.85
    ax.add_patch(Ellipse((x_core, y_bot_axis), 2.0 * r_core_out, 2.0 * r_core_out / ar_a,
                         facecolor=PALETTE["mint"], edgecolor=PALETTE["teal"], lw=1.15, zorder=5))
    ax.add_patch(Ellipse((x_core, y_bot_axis), 2.0 * r_core_in, 2.0 * r_core_in / ar_a,
                         facecolor="#B2E6DA", edgecolor=PALETTE["teal"], lw=0.70, zorder=6))
    ax.text(x_core, y_bot_axis, r"$r_{\min}$" + "\n" + r"$>0$", fontsize=5.0, fontweight="bold",
            color=PALETTE["teal"], ha="center", va="center", linespacing=0.95, zorder=7)

    # Finite core badge below-right
    add_rounded_box(
        ax, 51.0, 3.6, 46.5, 11.4,
        facecolor="white", edgecolor=PALETTE["teal"], lw=0.70, rounding=1.4, zorder=5
    )
    ax.text(
        74.25, 9.3,
        r"Smooth finite core ($r_{\min} > 0$)" + "\n" + r"$\Omega_{\mathrm{BKL}} \leq 0.087 \ll 1$ (no chaos)",
        fontsize=5.55, fontweight="semibold", color=PALETTE["teal"],
        ha="center", va="center", linespacing=1.22, zorder=6
    )
    add_arrow(ax, (x_core, 15.0), (x_core, y_bot_axis - r_core_out / ar_a - 0.3), color=PALETTE["teal"],
              lw=0.80, mutation_scale=6.5, zorder=7)

    # Cold Planck remnant at (91.5, y_bot_axis) — exact geometric circle!
    x_rem = 91.5
    r_rem_out = 4.1
    r_rem_in = 2.0
    ax.add_patch(Ellipse((x_rem, y_bot_axis), 2.0 * r_rem_out, 2.0 * r_rem_out / ar_a,
                         facecolor=PALETTE["sand"], edgecolor=PALETTE["amber"], lw=1.20, zorder=6))
    ax.add_patch(Ellipse((x_rem, y_bot_axis), 2.0 * r_rem_in, 2.0 * r_rem_in / ar_a,
                         facecolor="#E8B86B", edgecolor=PALETTE["amber"], lw=0.65, zorder=7))
    ax.text(x_rem, y_bot_axis, r"$\ln 2$", fontsize=4.9, fontweight="bold",
            color=PALETTE["ink"], ha="center", va="center", zorder=8)

    # Amber Cold Planck Remnant badge at upper-right
    add_rounded_box(
        ax, 64.5, 34.4, 33.1, 11.3,
        facecolor=PALETTE["sand"], edgecolor=PALETTE["amber"], lw=0.72, rounding=1.4, zorder=5
    )
    ax.text(
        81.05, 40.05,
        "Cold Planck remnant\n" + r"$C_V > 0,\ \Gamma_{\mathrm{pair}} < 10^{-50}$",
        fontsize=5.45, fontweight="bold", color="#8A510A",
        ha="center", va="center", linespacing=1.22, zorder=6
    )
    add_arrow(ax, (x_rem, 34.4), (x_rem, y_bot_axis + r_rem_out / ar_a + 0.3), color=PALETTE["amber"],
              lw=0.82, mutation_scale=6.5, zorder=7)


def draw_panel_b(ax) -> None:
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    # Panel (b) aspect ratio factor (height_in / width_in ~ 0.907)
    ar_b = 0.907

    ax.text(
        0.0, 103.0, "(b)",
        fontsize=9.4, fontweight="bold", color=PALETTE["ink"], ha="left", va="bottom",
    )
    ax.text(
        8.2, 103.0, "Two-Layer Nonlinear Defense & Page Turnover",
        fontsize=8.6, fontweight="semibold", color=PALETTE["ink"], ha="left", va="bottom",
    )

    # =========================================================================
    # STAGE 1: LAYER 1 (Subcritical A_2 < 0.05)  y in [74.0, 98.5]
    # =========================================================================
    add_rounded_box(
        ax, 1.0, 74.0, 98.0, 24.5,
        facecolor=PALETTE["ice"], edgecolor=PALETTE["navy"], lw=0.88, rounding=2.0, zorder=2
    )
    # Clean inset left accent stripe (zero overlap with outer rounded corner!)
    add_rounded_box(
        ax, 2.4, 76.2, 1.6, 20.1,
        facecolor=PALETTE["navy"], edgecolor="none", lw=0.0, rounding=0.75, zorder=4
    )
    r_b = 3.9
    ax.add_patch(Ellipse((10.0, 86.25), 2.0 * r_b, 2.0 * r_b / ar_b,
                         facecolor=PALETTE["navy"], edgecolor="white", lw=0.85, zorder=5))
    ax.text(10.0, 86.25, "1", fontsize=7.6, fontweight="bold", color="white",
            ha="center", va="center", zorder=6)

    ax.text(
        16.2, 94.6,
        r"Layer 1 · Subcritical ($\mathcal{A}_2 < 0.05$)",
        fontsize=6.6, fontweight="bold", color=PALETTE["navy"], ha="left", va="top", zorder=5
    )
    ax.text(
        16.2, 87.2,
        r"Inner-extremal core ($\kappa_- = 0$) shuts off" + "\n"
        + "classical exponential mass-inflation blowup.",
        fontsize=5.85, color=PALETTE["ink"], ha="left", va="top", linespacing=1.28, zorder=5
    )
    # Right micro-pill balancing Stage 1
    add_rounded_box(
        ax, 76.2, 83.2, 20.6, 12.6,
        facecolor="white", edgecolor=PALETTE["navy"], lw=0.62, rounding=1.3, zorder=5
    )
    ax.text(
        86.5, 89.5,
        r"$\kappa_- = 0$" + "\n" + r"$e^{2\kappa_- v} \to 1$",
        fontsize=5.65, fontweight="bold", color=PALETTE["navy"],
        ha="center", va="center", linespacing=1.22, zorder=6
    )

    # Connector arrow 1 -> 2
    add_arrow(ax, (10.0, 73.6), (10.0, 66.2), color=PALETTE["crimson"], lw=1.15, mutation_scale=8.5, zorder=6)
    add_rounded_box(
        ax, 14.5, 67.3, 84.5, 5.4,
        facecolor=PALETTE["rose"], edgecolor=PALETTE["crimson"], lw=0.58, rounding=1.1, zorder=4
    )
    ax.text(
        56.75, 70.0,
        r"Supercritical $\mathcal{A}_2 = 0.30$: fixed-$G_N$ IE breaks to $r \to 0$ singularity!",
        fontsize=5.45, fontweight="bold", color=PALETTE["crimson"], ha="center", va="center", zorder=5
    )

    # =========================================================================
    # STAGE 2: LAYER 2 (Supercritical A_2 = 0.30)  y in [36.5, 65.8]
    # =========================================================================
    add_rounded_box(
        ax, 1.0, 36.5, 98.0, 29.3,
        facecolor=PALETTE["mint"], edgecolor=PALETTE["teal"], lw=0.90, rounding=2.0, zorder=2
    )
    add_rounded_box(
        ax, 2.4, 38.7, 1.6, 24.9,
        facecolor=PALETTE["teal"], edgecolor="none", lw=0.0, rounding=0.75, zorder=4
    )
    ax.add_patch(Ellipse((10.0, 51.15), 2.0 * r_b, 2.0 * r_b / ar_b,
                         facecolor=PALETTE["teal"], edgecolor="white", lw=0.85, zorder=5))
    ax.text(10.0, 51.15, "2", fontsize=7.6, fontweight="bold", color="white",
            ha="center", va="center", zorder=6)

    ax.text(
        16.2, 62.6,
        r"Layer 2 · Covariant $G_{\mathrm{eff}}(K)$ ($\mathcal{A}_2 = 0.30$)",
        fontsize=6.6, fontweight="bold", color=PALETTE["teal"], ha="left", va="top", zorder=5
    )
    ax.text(
        16.2, 55.4,
        r"• $G_{\mathrm{eff}}(K)/G_N$ runs down to $0.02\text{–}0.09$" + "\n"
        + r"• Caps $K_{\max} \leq 1{,}457\,M_{\mathrm{Pl}}^4$ & tames $K \propto v^2, v$" + "\n"
        + r"• Suppresses BKL chaos ($\Omega_{\mathrm{BKL}} \leq 0.087 \ll 1$)",
        fontsize=5.80, color=PALETTE["ink"], ha="left", va="top", linespacing=1.34, zorder=5
    )

    # Connector arrow 2 -> 3
    add_arrow(ax, (10.0, 36.1), (10.0, 29.8), color=PALETTE["teal"], lw=1.15, mutation_scale=8.5, zorder=6)
    ax.text(
        14.8, 33.0,
        "Smooth finite core evolves unitarily (Track 53 · Lean #106)",
        fontsize=5.45, fontweight="semibold", color=PALETTE["teal"], ha="left", va="center", zorder=5
    )

    # =========================================================================
    # STAGE 3: UNITARY EVAPORATION & MINI PAGE CURVE  y in [1.5, 29.5]
    # =========================================================================
    add_rounded_box(
        ax, 1.0, 1.5, 98.0, 28.0,
        facecolor="white", edgecolor=PALETTE["navy"], lw=0.88, rounding=2.0, zorder=2
    )
    add_rounded_box(
        ax, 2.4, 3.7, 1.6, 23.6,
        facecolor=PALETTE["amber"], edgecolor="none", lw=0.0, rounding=0.75, zorder=4
    )
    ax.add_patch(Ellipse((10.0, 15.5), 2.0 * r_b, 2.0 * r_b / ar_b,
                         facecolor=PALETTE["amber"], edgecolor="white", lw=0.85, zorder=5))
    ax.text(10.0, 15.5, "3", fontsize=7.6, fontweight="bold", color="white",
            ha="center", va="center", zorder=6)

    ax.text(
        16.0, 26.5,
        "Unitary Evaporation",
        fontsize=6.6, fontweight="bold", color=PALETTE["ink"], ha="left", va="top", zorder=5
    )
    ax.text(
        16.0, 19.7,
        r"Direct $e^{-i H_{\mathrm{tot}} t}$ Page" + "\n"
        + "curve turns over cleanly\n"
        + r"to $\ln 2$ remnant floor.",
        fontsize=5.75, color=PALETTE["ink"], ha="left", va="top", linespacing=1.30, zorder=5
    )

    # Embedded clean miniature Page curve on right side of Stage 3 box
    add_rounded_box(
        ax, 55.8, 3.6, 41.2, 24.0,
        facecolor="#FAFCFE", edgecolor="#CBD5E1", lw=0.60, rounding=1.3, zorder=4
    )
    mx0, mx1 = 63.0, 94.6
    my0, my1 = 7.4, 24.6
    add_arrow(ax, (mx0, my0), (mx1 + 0.6, my0), color=PALETTE["ink"], lw=0.68, mutation_scale=5.2, zorder=6)
    add_arrow(ax, (mx0, my0), (mx0, my1 + 0.8), color=PALETTE["ink"], lw=0.68, mutation_scale=5.2, zorder=6)
    ax.text(mx0 - 1.4, (my0 + my1) * 0.52, r"$S_{\mathrm{rad}}$", fontsize=5.25,
            color=PALETTE["ink"], ha="right", va="center", rotation=90, zorder=6)
    ax.text((mx0 + mx1) * 0.52, my0 - 1.2, r"Time $t$", fontsize=5.1,
            color=PALETTE["ink"], ha="center", va="top", zorder=6)

    u = np.linspace(0.0, 1.0, 140)
    y_hawk = my0 + (my1 - my0) * (0.94 * (1.0 - np.exp(-2.6 * u)))
    y_floor = my0 + (my1 - my0) * 0.25
    s_u = 0.25 * (1.0 - np.exp(-7.0 * u)) + 0.52 * np.exp(-((u - 0.34) / 0.20) ** 2) * (1.0 - np.exp(-9.0 * u))
    s_u = s_u - s_u[0]
    y_unit = my0 + (my1 - my0) * s_u

    xs_mini = mx0 + (mx1 - mx0) * u
    ax.plot([mx0, mx1], [y_floor, y_floor], color=PALETTE["amber"], lw=0.88, ls=":", zorder=5)
    ax.plot(xs_mini, y_hawk, color=PALETTE["crimson"], lw=1.18, ls="--", zorder=6)
    ax.plot(xs_mini, y_unit, color=PALETTE["teal"], lw=1.55, ls="-", zorder=7)

    # Crisp non-overlapping direct labels inside mini plot
    ax.text(mx1 - 0.4, y_hawk[-1] + 0.35, "Hawking", fontsize=4.65, fontweight="bold",
            color=PALETTE["crimson"], ha="right", va="bottom", zorder=8)
    ax.text(mx0 + (mx1 - mx0) * 0.67, my0 + (my1 - my0) * 0.43, "Unitary", fontsize=4.80,
            fontweight="bold", color=PALETTE["teal"], ha="center", va="bottom", zorder=8)
    ax.text(mx1 - 0.4, y_floor - 0.6, r"$\ln 2$", fontsize=4.9, fontweight="bold",
            color="#9A5B0B", ha="right", va="top", zorder=8)


def main() -> None:
    apply_pub_style()

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(7.6, 3.65),
        gridspec_kw={"width_ratios": [1.08, 1.00], "wspace": 0.08},
    )
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.025, top=0.905)

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig_main03_kerr_herglotz_bh_two_layer_defense"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, format="png", dpi=260, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"SAVED: {pdf_path}")
    print(f"PREVIEW: {png_path}")


if __name__ == "__main__":
    main()
