#!/usr/bin/env python3
"""Main Explanatory Figure 4: 60-Decade Unified Cosmic History and Five 2026-2040
Falsifiable Experimental Gates.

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
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Rectangle,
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
    rounding: float = 1.4,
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


def add_top_rounded_header(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    rounding: float = 1.3,
    zorder: int = 5,
) -> None:
    """Draw a flush card header with rounded top corners and crisp flat bottom corners."""
    add_rounded_box(
        ax, x, y, w, h,
        facecolor=facecolor, edgecolor="none", lw=0.0, rounding=rounding, zorder=zorder
    )
    ax.add_patch(
        Rectangle(
            (x, y), w, min(rounding + 0.15, h * 0.5),
            facecolor=facecolor, edgecolor="none", lw=0.0, zorder=zorder
        )
    )


def add_arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str,
    lw: float = 0.90,
    ls: str = "-",
    rad: float = 0.0,
    mutation_scale: float = 7.5,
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


def trumpet_half_height(x: np.ndarray) -> np.ndarray:
    """Smooth cosmic scale-factor profile a(t):
    contracting throat -> finite nonsingular FRG bounce at x=14 -> rapid inflation
    flare (x=14..34) -> gentle radiation/matter expansion -> late-time acceleration.
    """
    x_bounce = 14.0
    pre = np.where(x < x_bounce, 2.05 + 0.055 * np.maximum(x_bounce - x, 0.0) ** 1.75, 0.0)
    t0 = 0.5 * (1.0 + np.tanh((x_bounce - 22.0) / 4.2))
    infl = np.where(
        x >= x_bounce,
        2.05 + 4.95 * (0.5 * (1.0 + np.tanh((x - 22.0) / 4.2)) - t0) / (1.0 - t0),
        0.0,
    )
    post_exp = np.where(
        x > 30.0,
        0.038 * (x - 30.0) + 0.00058 * np.maximum(x - 62.0, 0.0) ** 2,
        0.0,
    )
    return np.where(x < x_bounce, pre, infl + post_exp)


def main() -> None:
    apply_pub_style()

    fig, ax = plt.subplots(figsize=(7.6, 4.10))
    fig.subplots_adjust(left=0.012, right=0.988, bottom=0.015, top=0.978)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    # =========================================================================
    # SECTION (a) HEADER: 60-DECADE UNIFIED COSMIC HISTORY
    # =========================================================================
    ax.text(
        1.0, 99.0, "(a)",
        fontsize=9.0, fontweight="bold", color=PALETTE["ink"], ha="left", va="top"
    )
    ax.text(
        5.1, 99.0, "Unified Cosmic History Across 60+ Orders of Magnitude",
        fontsize=8.4, fontweight="semibold", color=PALETTE["ink"], ha="left", va="top"
    )
    ax.text(
        99.0, 98.8,
        r"$10^{-35}\,\mathrm{m}$ (Planck bounce) $\longrightarrow 10^{26}\,\mathrm{m}$ (Hubble horizon)",
        fontsize=5.8, color=PALETTE["muted"], ha="right", va="top"
    )

    # =========================================================================
    # TOP-HALF COSMIC TRUMPET (centered vertically at y_c = 56.6)
    # =========================================================================
    y_c = 56.6
    x_grid = np.linspace(3.5, 95.5, 500)
    hh = trumpet_half_height(x_grid)
    y_up = y_c + hh
    y_dn = y_c - hh

    # Epoch-colored interior fills of the cosmic trumpet
    epoch_bands = [
        (3.5, 14.0, "#EFE9F5", 0.90),       # Contracting pre-bounce
        (14.0, 34.0, PALETTE["ice"], 0.95), # Starobinsky-Herglotz Inflation
        (34.0, 56.0, "#F9F3E6", 0.92),      # Radiation / BBN -> CMB
        (56.0, 76.0, "#EEF5F8", 0.90),      # Matter domination & structure
        (76.0, 95.5, PALETTE["mint"], 0.85),# Dark energy acceleration & Today
    ]
    for xa, xb, col, alp in epoch_bands:
        m = (x_grid >= xa - 0.15) & (x_grid <= xb + 0.15)
        ax.fill_between(x_grid[m], y_dn[m], y_up[m], color=col, alpha=alp, zorder=2)

    # Subtle quantum tensor ripples cleanly framing the inflation label (top & bottom bands only)
    for r_y_frac in (-0.56, 0.56):
        xr = np.linspace(17.2, 32.5, 90)
        hr = trumpet_half_height(xr)
        yr = y_c + r_y_frac * hr + 0.32 * np.sin(2.0 * np.pi * (xr - 17.2) / 3.8)
        ax.plot(xr, yr, color=PALETTE["sky"], lw=0.60, alpha=0.55, zorder=3)

    # Crisp Past Lightcone J^-(p_0) emanating leftward from observer p_0 = (95.5, y_c)
    x_plc = np.linspace(56.0, 95.5, 120)
    plc_env = 0.52 * trumpet_half_height(x_plc) * ((95.5 - x_plc) / (95.5 - 56.0)) ** 0.78
    ax.fill_between(
        x_plc, y_c - plc_env, y_c + plc_env,
        color=PALETTE["teal"], alpha=0.14, zorder=3
    )
    ax.plot(x_plc, y_c + plc_env, color=PALETTE["teal"], lw=0.82, ls="--", alpha=0.85, zorder=4)
    ax.plot(x_plc, y_c - plc_env, color=PALETTE["teal"], lw=0.82, ls="--", alpha=0.85, zorder=4)
    ax.text(
        76.2, y_c, r"Past lightcone $J^-(p_0)$",
        fontsize=5.35, fontweight="bold", color=PALETTE["teal"],
        ha="center", va="center", zorder=6
    )

    # Tiny astrophysical BH + GW ripple glyph cleanly tucked in open lower-right pocket
    bh_x, bh_y = 89.3, y_c - 5.1
    for rad_gw, alp_gw in ((2.5, 0.35), (1.7, 0.58)):
        ax.add_patch(
            Ellipse((bh_x, bh_y), rad_gw * 1.45, rad_gw * 1.35,
                    facecolor="none", edgecolor=PALETTE["navy"], lw=0.55, ls=":", alpha=alp_gw, zorder=5)
        )
    ax.add_patch(
        Ellipse((bh_x, bh_y), 1.30, 1.30, facecolor=PALETTE["navy"],
                edgecolor="white", lw=0.45, zorder=6)
    )
    ax.text(bh_x, bh_y - 2.1, "BH GWs", fontsize=4.35, fontweight="bold",
            color=PALETTE["navy"], ha="center", va="top", zorder=6)

    # Smooth outer trumpet boundaries
    ax.plot(x_grid, y_up, color=PALETTE["navy"], lw=1.25, zorder=5)
    ax.plot(x_grid, y_dn, color=PALETTE["navy"], lw=1.25, zorder=5)

    # Cross-section ellipses for 3D editorial clarity
    h_left = float(trumpet_half_height(np.array([3.5]))[0])
    ax.add_patch(Ellipse((3.5, y_c), 1.4, 2.0 * h_left, facecolor="#E3D9EE",
                         edgecolor=PALETTE["plum"], lw=0.80, alpha=0.78, zorder=5))
    ax.text(1.7, y_c, r"$a(t)$", fontsize=5.2, style="italic", fontweight="semibold",
            color=PALETTE["muted"], ha="center", va="center", zorder=6)

    h_bnc = float(trumpet_half_height(np.array([14.0]))[0])
    ax.add_patch(Ellipse((14.0, y_c), 1.5, 2.0 * h_bnc, facecolor=PALETTE["sand"],
                         edgecolor=PALETTE["amber"], lw=1.35, zorder=6))

    h_inf = float(trumpet_half_height(np.array([34.0]))[0])
    ax.add_patch(Ellipse((34.0, y_c), 1.6, 2.0 * h_inf, facecolor="none",
                         edgecolor=PALETTE["sky"], lw=0.80, ls="--", alpha=0.85, zorder=5))

    h_cmb = float(trumpet_half_height(np.array([56.0]))[0])
    ax.add_patch(Ellipse((56.0, y_c), 2.1, 2.0 * h_cmb, facecolor=PALETTE["sand"],
                         edgecolor=PALETTE["amber"], lw=1.05, alpha=0.72, zorder=5))

    h_now = float(trumpet_half_height(np.array([95.5]))[0])
    ax.add_patch(Ellipse((95.5, y_c), 2.5, 2.0 * h_now, facecolor="#D5EFE6",
                         edgecolor=PALETTE["teal"], lw=1.20, zorder=5))
    ax.scatter([95.5], [y_c], s=20, color=PALETTE["teal"], edgecolor="white", lw=0.6, zorder=8)
    ax.text(97.2, y_c, r"$p_0$", fontsize=5.8, fontweight="bold",
            color=PALETTE["teal"], ha="left", va="center", zorder=8)

    # Crisp interior epoch labels (zero overlaps with dashed lines or ripples!)
    ax.text(8.4, y_c, "Contract.\nthroat", fontsize=4.8, color=PALETTE["plum"],
            fontweight="semibold", ha="center", va="center", linespacing=1.08, zorder=6)
    ax.text(14.0, y_c - h_bnc - 1.5, "Bounce", fontsize=5.2, fontweight="bold",
            color=PALETTE["amber"], ha="center", va="top", zorder=6)
    ax.text(25.0, y_c, "Starobinsky–Herglotz\nInflation", fontsize=5.0, fontweight="bold",
            color=PALETTE["navy"], ha="center", va="center", linespacing=1.10, zorder=6)
    ax.text(44.8, y_c, "BBN &\nRadiation", fontsize=5.0, fontweight="semibold",
            color="#8A510A", ha="center", va="center", linespacing=1.12, zorder=6)
    ax.text(56.0, y_c, "CMB", fontsize=5.0, fontweight="bold",
            color="#8A510A", ha="center", va="center", zorder=7)
    # Cleanly tucked in wide open upper pocket above the past lightcone!
    ax.text(71.5, y_c + 5.7, "Structure & Dark Halo", fontsize=4.9, fontweight="semibold",
            color=PALETTE["slate"], ha="center", va="center", zorder=6)
    ax.text(95.5, y_c + h_now + 1.0, r"$z = 0$", fontsize=5.4, fontweight="bold",
            color=PALETTE["teal"], ha="center", va="bottom", zorder=6)

    # =========================================================================
    # FOUR MILESTONE CARDS ABOVE THE COSMIC TRUMPET (y in [74.0, 95.0])
    # =========================================================================
    card_y = 74.0
    card_h = 20.8
    card_w = 23.1
    card_xs = [1.0, 25.9, 50.8, 75.7]

    milestones = [
        {
            "x": card_xs[0],
            "anchor_x": 14.0,
            "color": PALETTE["amber"],
            "fill": "#FFFBF2",
            "title": "1. Foliated ADM FRG Bounce",
            "tag": "Track 55 · Lean #112",
            "body": (
                r"$b_4^{(3)} > 0 \Rightarrow c_{\mathrm{H}}^* > 0$" + "\n"
                + r"$\rho_{\mathrm{crit}}^{\mathrm{FRG}} \sim (0.6\text{–}3.5)\,M_P^4$" + "\n"
                + r"Weyl-flat $S^4$ ($2.17\%$ RMS vs. BI)"
            ),
        },
        {
            "x": card_xs[1],
            "anchor_x": 29.5,
            "color": PALETTE["sky"],
            "fill": "#F5F9FE",
            "title": "2. Starobinsky–Herglotz Infl.",
            "tag": "ACT DR6",
            "body": (
                r"$r = 0.0068$ tensor floor" + "\n"
                + r"UV-finite decoh. ($0 < \eta_2 < 2$)" + "\n"
                + r"Suppressed non-Gauss. $f_{\mathrm{NL}}$"
            ),
        },
        {
            "x": card_xs[2],
            "anchor_x": 55.5,
            "color": PALETTE["slate"],
            "fill": "#F8FAFC",
            "title": "3. BBN & CMB Era",
            "tag": "Track 51 · Lean #102",
            "body": (
                r"Zero-scale covariant $\mathcal{R}_K$" + "\n"
                + "Kretschmann floor " + r"$\Rightarrow$" + "\n"
                + "exact std.-cosmology decoupling"
            ),
        },
        {
            "x": card_xs[3],
            "anchor_x": 88.5,
            "color": PALETTE["teal"],
            "fill": "#F3FBF8",
            "title": r"4. Today ($z\!=\!0$): $J^-\!(p_0)$ & Halo",
            "tag": "Tracks 49, 56 · Lean #107",
            "body": (
                r"OS4 var. $\Rightarrow \Omega_\Lambda^* = 0.6893\ (+0.62\sigma)$" + "\n"
                + r"Dynamical DESI DR2 $(w_0, w_a)$" + "\n"
                + r"$3.44\,\mathrm{meV}$ Dark $U(1)_D$ halo"
            ),
        },
    ]

    for m in milestones:
        cx = m["x"]
        add_rounded_box(
            ax, cx, card_y, card_w, card_h,
            facecolor=m["fill"], edgecolor=m["color"], lw=0.80, rounding=1.4, zorder=4
        )
        # Flush flat-bottom header strip
        add_top_rounded_header(
            ax, cx, card_y + card_h - 4.5, card_w, 4.5,
            facecolor=m["color"], rounding=1.35, zorder=5
        )
        # Re-stroke outer border crisply over top header corners
        add_rounded_box(
            ax, cx, card_y, card_w, card_h,
            facecolor="none", edgecolor=m["color"], lw=0.80, rounding=1.4, zorder=6
        )
        ax.text(
            cx + card_w * 0.5, card_y + card_h - 2.25,
            m["title"],
            fontsize=5.3, fontweight="bold", color="white",
            ha="center", va="center", zorder=7
        )
        ax.text(
            cx + card_w * 0.5, card_y + card_h - 6.6,
            m["tag"],
            fontsize=4.85, fontweight="bold", color=m["color"],
            ha="center", va="center", zorder=7
        )
        ax.text(
            cx + card_w * 0.5, card_y + 6.7,
            m["body"],
            fontsize=5.05, color=PALETTE["ink"],
            ha="center", va="center", linespacing=1.30, zorder=7
        )

        # Razor-straight vertical downward pointer to exact epoch on cosmic trumpet!
        ax_targ = m["anchor_x"]
        y_targ = y_c + float(trumpet_half_height(np.array([ax_targ]))[0]) + 0.45
        add_arrow(
            ax, (ax_targ, card_y - 0.1), (ax_targ, y_targ),
            color=m["color"], lw=0.88, mutation_scale=6.5, zorder=5
        )

    # =========================================================================
    # SECTION (b) HEADER & FIVE 2026-2040 FALSIFIABLE EXPERIMENTAL GATES
    # =========================================================================
    # Clean horizontal rule on right side starting tightly after section (b) title
    ax.plot([39.2, 99.0], [37.4, 37.4], color="#CBD5E1", lw=0.65, ls="-", zorder=2)
    # Tight crisp white pill solely around "(b) Five 2026-2040 Falsifiable Experimental Gates"
    add_rounded_box(
        ax, 0.7, 35.2, 35.8, 4.4,
        facecolor="white", edgecolor="none", lw=0.0, rounding=0.7, alpha=0.96, zorder=6
    )
    ax.text(
        1.0, 37.4, "(b)",
        fontsize=9.0, fontweight="bold", color=PALETTE["ink"], ha="left", va="center", zorder=7
    )
    ax.text(
        5.1, 37.4, "Five 2026–2040 Falsifiable Experimental Gates",
        fontsize=8.3, fontweight="semibold", color=PALETTE["ink"], ha="left", va="center", zorder=7
    )

    # Five evenly spaced gate cards across bottom (y in [1.4, 32.4])
    gate_y = 1.4
    gate_h = 31.0
    gate_w = 18.4
    gate_gap = 1.5
    gate_xs = [1.0 + i * (gate_w + gate_gap) for i in range(5)]

    gates = [
        {
            "num": "Gate 1 · 2026–35",
            "sub": r"Lab CQ ($z\!=\!0$)",
            "color": PALETTE["crimson"],
            "fill": "#FFF9F9",
            "lines": [
                r"$0.84\,\mu\mathrm{m}$ Osmium ($3.1\,\mathrm{hr}$)",
                r"$10^{-14}\,\mathrm{Pa}$ · QGEM–MAQRO",
                "Tests classical-gravity",
                "no-go theorem",
            ],
        },
        {
            "num": "Gate 2 · 2026–32",
            "sub": "Dark Energy",
            "color": PALETTE["teal"],
            "fill": "#F3FBF8",
            "lines": [
                "DESI Full · Euclid",
                "Rubin · Roman",
                r"Zero-scale $\mathcal{R}_K$ $(w_0,w_a)$",
                r"& $S_8$–ISW ($5.5$–$8.5\sigma$)",
            ],
        },
        {
            "num": "Gate 3 · 2027–35",
            "sub": "CMB Tensors",
            "color": PALETTE["sky"],
            "fill": "#F5F9FE",
            "lines": [
                "Simons Obs. · LiteBIRD",
                "CMB-S4",
                r"Tests $r = 0.0068$",
                "Starobinsky–Herglotz floor",
            ],
        },
        {
            "num": "Gate 4 · 2026–35",
            "sub": r"Dark $U(1)_D$",
            "color": PALETTE["amber"],
            "fill": "#FFFBF2",
            "lines": [
                "BREAD · MADMAX",
                "DarkSide-20k · SHiP",
                r"$3.44\,\mathrm{meV}$ dark-photon",
                "sector demanded by cliff",
            ],
        },
        {
            "num": "Gate 5 · 2030s–40s",
            "sub": "Strong-Field GWs",
            "color": PALETTE["navy"],
            "fill": "#F4F6FA",
            "lines": [
                "LISA · Einstein Tel.",
                "Cosmic Explorer",
                "Kerr–Herglotz ringdown",
                "& echo ceilings",
            ],
        },
    ]

    for i, g in enumerate(gates):
        gx = gate_xs[i]
        add_rounded_box(
            ax, gx, gate_y, gate_w, gate_h,
            facecolor=g["fill"], edgecolor=g["color"], lw=0.82, rounding=1.4, zorder=4
        )
        add_top_rounded_header(
            ax, gx, gate_y + gate_h - 8.4, gate_w, 8.4,
            facecolor=g["color"], rounding=1.35, zorder=5
        )
        add_rounded_box(
            ax, gx, gate_y, gate_w, gate_h,
            facecolor="none", edgecolor=g["color"], lw=0.82, rounding=1.4, zorder=6
        )
        ax.text(
            gx + gate_w * 0.5, gate_y + gate_h - 2.5,
            g["num"],
            fontsize=5.0, fontweight="bold", color="white",
            ha="center", va="center", zorder=7
        )
        ax.text(
            gx + gate_w * 0.5, gate_y + gate_h - 6.1,
            g["sub"],
            fontsize=5.75, fontweight="bold", color="white",
            ha="center", va="center", zorder=7
        )

        # Uniform typography: experiments above hairline (bold ink), physics below (accent color)
        y_line_positions = [19.4, 15.0, 9.6, 5.0]
        for j, txt in enumerate(g["lines"]):
            is_exp = j < 2
            ax.text(
                gx + gate_w * 0.5, gate_y + y_line_positions[j],
                txt,
                fontsize=4.90 if is_exp else 4.85,
                fontweight="semibold" if is_exp else "normal",
                color=PALETTE["ink"] if is_exp else g["color"],
                ha="center", va="center", zorder=7,
            )
        ax.plot(
            [gx + 2.0, gx + gate_w - 2.0],
            [gate_y + 12.3, gate_y + 12.3],
            color="#CBD5E1", lw=0.58, zorder=6
        )

    # =========================================================================
    # ULTRA-CLEAN UPWARD CONNECTOR CALLOUTS (4 straight vertical + 1 clean bus!)
    # =========================================================================
    top_gate_y = gate_y + gate_h + 0.15

    # Gate 1 tests today's IR tabletop gravity (Sec. 3), so no upward cosmic-epoch arrow needed!

    # Gate 2 (x=37.6 inside Gate 2 [20.9, 39.3]) -> clean teal bus at y=42.6 to Late-Time DE (x=81.0)
    y_de_dn = y_c - float(trumpet_half_height(np.array([81.0]))[0]) - 0.45
    ax.plot([37.6, 37.6, 81.0], [top_gate_y, 42.6, 42.6],
            color=PALETTE["teal"], lw=0.92, ls="--", zorder=3)
    add_arrow(
        ax, (81.0, 42.6), (81.0, y_de_dn),
        color=PALETTE["teal"], lw=0.92, ls="--", mutation_scale=6.5, zorder=4
    )

    # Gate 3 (x=56.0 inside Gate 3 [40.8, 59.2]) -> straight up to CMB surface (x=56.0)!
    # Crisp white halo bridge where Gate 3 vertical stem crosses Gate 2 teal bus at y=42.6
    y_cmb_dn = y_c - float(trumpet_half_height(np.array([56.0]))[0]) - 0.45
    ax.plot([56.0, 56.0], [41.2, 44.0], color="white", lw=3.0, zorder=3.5)
    add_arrow(
        ax, (56.0, top_gate_y), (56.0, y_cmb_dn),
        color=PALETTE["sky"], lw=0.92, ls="--", mutation_scale=6.5, zorder=4
    )

    # Gate 4 (x=71.5 inside Gate 4 [60.7, 79.1]) -> straight up to Structure & Dark Halo (x=71.5)!
    y_dm_dn = y_c - float(trumpet_half_height(np.array([71.5]))[0]) - 0.45
    ax.plot([71.5, 71.5], [41.2, 44.0], color="white", lw=3.0, zorder=3.5)
    add_arrow(
        ax, (71.5, top_gate_y), (71.5, y_dm_dn),
        color=PALETTE["amber"], lw=0.92, ls="--", mutation_scale=6.5, zorder=4
    )

    # Gate 5 (x=89.3 inside Gate 5 [80.6, 99.0]) -> straight up to Late-Time BH GWs (x=89.3)!
    y_gw_dn = y_c - float(trumpet_half_height(np.array([89.3]))[0]) - 0.45
    add_arrow(
        ax, (89.3, top_gate_y), (89.3, y_gw_dn),
        color=PALETTE["navy"], lw=0.92, ls="--", mutation_scale=6.5, zorder=4
    )

    # Save portable vector PDF and 260-DPI PNG preview
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig_main04_cosmic_history_and_2026_2040_gates"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, format="png", dpi=260, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"SAVED: {pdf_path}")
    print(f"PREVIEW: {png_path}")


if __name__ == "__main__":
    main()
