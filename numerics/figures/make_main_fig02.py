#!/usr/bin/env python3
"""Main Figure 2: Architectural Proof DAG & Epistemic Roadmap to
Grand Unified Master Theorem #115 (quantum_gravity_unified_spectral_closure_master_theorem).

Pure numpy + matplotlib conceptual vector schematic (NO scipy, NO hardcoded paths).
"""

from __future__ import annotations

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon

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


def add_shadow_box(
    ax, x: float, y: float, w: float, h: float,
    facecolor: str, edgecolor: str, lw: float = 0.95,
    rounding: float = 1.15, shadow: bool = True, zorder: int = 3,
) -> None:
    """Draw a crisp rounded editorial box with an optional whisper-soft shadow."""
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.32, y - 0.42), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            facecolor="#CBD5E1", edgecolor="none", alpha=0.38,
            zorder=zorder - 1,
        )
        ax.add_patch(sh)
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)


def draw_pillar_card(
    ax,
    x: float, y: float, w: float, h: float,
    roman: str,
    title_lines: list[str],
    badge_lines: list[str],
    bullets: list[list[str]],
    accent: str,
    header_fill: str,
) -> None:
    """Draw one clean architectural Pillar card with header, provenance pill, and bullets."""
    # Main card shell
    add_shadow_box(ax, x, y, w, h, facecolor="white", edgecolor="#CBD5E1",
                   lw=0.85, rounding=1.15, shadow=True, zorder=3)

    # Top header tint band
    hdr_h = 11.2
    hdr_y = y + h - hdr_h
    hdr = FancyBboxPatch(
        (x + 0.12, hdr_y), w - 0.24, hdr_h - 0.12,
        boxstyle="round,pad=0.0,rounding_size=1.0",
        facecolor=header_fill, edgecolor="none", zorder=4,
    )
    ax.add_patch(hdr)
    # Square off bottom of header tint slightly with a thin divider line
    ax.plot([x + 0.25, x + w - 0.25], [hdr_y, hdr_y],
            color="#CBD5E1", linewidth=0.55, zorder=5)

    # Colored top accent cap bar
    cap = Rectangle(
        (x + 1.1, y + h - 1.35), w - 2.2, 1.35,
        facecolor=accent, edgecolor="none", zorder=5,
    )
    ax.add_patch(cap)

    cx = x + 0.5 * w
    # Pillar numeral + title
    ax.text(cx, y + h - 3.3, f"PILLAR {roman}",
            fontsize=5.6, fontweight="bold", color=accent,
            ha="center", va="center", zorder=6)

    if len(title_lines) == 1:
        ax.text(cx, hdr_y + 3.85, title_lines[0],
                fontsize=6.55, fontweight="bold", color=PALETTE["ink"],
                ha="center", va="center", zorder=6)
    else:
        ax.text(cx, hdr_y + 5.25, title_lines[0],
                fontsize=6.4, fontweight="bold", color=PALETTE["ink"],
                ha="center", va="center", zorder=6)
        ax.text(cx, hdr_y + 2.25, title_lines[1],
                fontsize=6.4, fontweight="bold", color=PALETTE["ink"],
                ha="center", va="center", zorder=6)

    # Provenance badge pill right below header
    b_h = 3.9 if len(badge_lines) == 1 else 6.3
    b_y = hdr_y - 1.15 - b_h
    badge = FancyBboxPatch(
        (x + 0.55, b_y), w - 1.10, b_h,
        boxstyle="round,pad=0.0,rounding_size=0.65",
        facecolor=PALETTE["mint"] if accent == PALETTE["teal"] else PALETTE["ice"],
        edgecolor=accent, linewidth=0.55, zorder=5,
    )
    ax.add_patch(badge)
    if len(badge_lines) == 1:
        fs_b = 5.0 if len(badge_lines[0]) > 24 else 5.35
        ax.text(cx, b_y + 0.5 * b_h, badge_lines[0],
                fontsize=fs_b, fontweight="semibold", color=accent,
                ha="center", va="center", zorder=6)
    else:
        ax.text(cx, b_y + b_h * 0.69, badge_lines[0],
                fontsize=5.25, fontweight="semibold", color=accent,
                ha="center", va="center", zorder=6)
        fs_b2 = 4.55 if len(badge_lines[1]) > 42 else 5.15
        ax.text(cx, b_y + b_h * 0.28, badge_lines[1],
                fontsize=fs_b2, fontweight="semibold", color=PALETTE["teal"],
                ha="center", va="center", zorder=6)

    # Bullet items distributed evenly in remaining vertical space
    body_top = b_y - 2.0
    body_bot = y + 1.8
    total_lines = sum(len(item) for item in bullets)
    n_gaps = max(len(bullets) - 1, 1)
    avail = body_top - body_bot
    line_step = min(3.15, (avail - n_gaps * 1.45) / max(total_lines, 1))
    # Compute total block height to center vertically in card body
    block_h = total_lines * line_step + (len(bullets) - 1) * 1.65
    cur_y = body_top - 0.5 * max(0.0, avail - block_h) - 0.45 * line_step

    tx = x + 1.95
    bx = x + 1.15
    for idx, lines in enumerate(bullets):
        # Small crisp dot bullet
        ax.plot(bx, cur_y, marker="o", markersize=2.2,
                color=accent, markeredgecolor="none", zorder=6)
        for li, text in enumerate(lines):
            ax.text(tx, cur_y - li * line_step, text,
                    fontsize=5.65, color=PALETTE["ink"],
                    ha="left", va="center", zorder=6)
        cur_y -= len(lines) * line_step + 1.65


def main() -> None:
    apply_pub_style()

    fig = plt.figure(figsize=(7.6, 4.35))
    ax = fig.add_axes([0.008, 0.010, 0.984, 0.980])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    # ==================================================================
    # 1. TOP BANNER: Shared Physical Input Package
    # ==================================================================
    top_x, top_y, top_w, top_h = 8.5, 86.2, 83.0, 11.8
    add_shadow_box(
        ax, top_x, top_y, top_w, top_h,
        facecolor=PALETTE["navy"], edgecolor=PALETTE["navy"],
        lw=1.0, rounding=1.35, shadow=True, zorder=4,
    )
    ax.text(50.0, top_y + 7.9, "Unified Physical Input Package",
            fontsize=8.8, fontweight="bold", color="white",
            ha="center", va="center", zorder=6)
    ax.text(
        50.0, top_y + 3.3,
        r"Causal Herglotz Kernel ($0 < \eta_2, \eta_0 < 2$)"
        r"   $\cdot$   Unimodular $\mathrm{SL}(4,\mathbb{R})/\mathrm{SO}(4)$"
        r"   $\cdot$   SM + Dark $U(1)_D$",
        fontsize=6.85, color="#E6EFFA",
        ha="center", va="center", zorder=6,
    )

    # ==================================================================
    # 2. MIDDLE ROW: 5 Connected Pillar Cards
    # ==================================================================
    card_y = 32.0
    card_h = 47.4
    # Pillar III gets extra width for its 6 Lean theorems & constructive chain
    specs = [
        dict(
            x=0.8, w=17.4, roman="I",
            title=["Unitarity &", "Duality"],
            badge=["Lean #8, #10, #68, #116"],
            accent=PALETTE["teal"], header_fill=PALETTE["mint"],
            bullets=[
                ["Zero complex ghosts", "(closed Herglotz cone)"],
                ["Sub-Ohmic BQP duality", r"($a = 1 - \eta_2/2$)"],
                [r"Dark $U(1)_D$ cliff rescue", r"($\eta_2^* \in (0, 2)$)"],
                ["Everettian einselection", "& Zurek Born rule"],
            ],
        ),
        dict(
            x=19.6, w=17.6, roman="II",
            title=["Non-Perturbative", "4D AS"],
            badge=["Track 57 · Lean #114, #117"],
            accent=PALETTE["navy"], header_fill=PALETTE["ice"],
            bullets=[
                ["Coupled 2-channel FP", r"($h_{\mathrm{NK}} \sim 10^{-12}$)"],
                [r"All-$n \geq 3$ irrelevance", r"($\theta_{n,m} < -2$)"],
                ["4-regulator & Essential", "RG invariance"],
                [r"$D=3+1$ Herglotz–Stelle", "pinch & Lorentzian (1,3)"],
            ],
        ),
        dict(
            x=38.6, w=22.8, roman="III",
            title=["Constructive 4D", "Measure & OS GNS"],
            badge=["Tracks 52, 58", "Lean #104–#105, #108, #110–#111, #113, #118–#119"],
            accent=PALETTE["teal"], header_fill=PALETTE["mint"],
            bullets=[
                ["Mathlib infinitePi + Matrix.exp", "+ FP withDensity measure"],
                [r"4-index christoffel4 ($9/4$),", r"$C_{\mathrm{tot}} < 30$"],
                [r"8-matching $\mathbb{Z}^4$ polymer bridge"],
                [r"Double-limit commutativity &", r"OS pre-Hilbert $\mathcal{H}_{\mathrm{phys}}$"],
            ],
        ),
        dict(
            x=62.8, w=17.6, roman="IV",
            title=["Black Holes"],
            badge=["Tracks 53, 54 · Lean #106, #109"],
            accent=PALETTE["navy"], header_fill=PALETTE["ice"],
            bullets=[
                [r"Hermitian $H_{\mathrm{hor}}$", "(GOE/GUE, UV MSS cap)"],
                ["Two-Layer nonlinear", r"($\ell=0,2,4$) defense"],
                ["Unitary Page curve", "& stable remnant"],
            ],
        ),
        dict(
            x=81.8, w=17.4, roman="V",
            title=["Bounce &", "Dark Energy"],
            badge=["Tracks 55, 56 · Lean #112, #107"],
            accent=PALETTE["navy"], header_fill=PALETTE["ice"],
            bullets=[
                ["4D ADM FRG bounce", r"($b_4^{(3)} > 0$)"],
                ["Continuum OS4", "past-lightcone variance"],
                ["Zero-fit dark energy", r"$\Omega_\Lambda^* = 0.6893$"],
            ],
        ),
    ]

    centers = []
    for sp in specs:
        draw_pillar_card(
            ax,
            x=sp["x"], y=card_y, w=sp["w"], h=card_h,
            roman=sp["roman"],
            title_lines=sp["title"],
            badge_lines=sp["badge"],
            bullets=sp["bullets"],
            accent=sp["accent"],
            header_fill=sp["header_fill"],
        )
        centers.append(sp["x"] + 0.5 * sp["w"])

    # Subtle vector progression chevrons between adjacent pillars
    mid_card_y = card_y + 0.5 * card_h
    for i in range(len(specs) - 1):
        gx = 0.5 * (specs[i]["x"] + specs[i]["w"] + specs[i + 1]["x"])
        tri = Polygon(
            [(gx - 0.32, mid_card_y + 1.05),
             (gx + 0.40, mid_card_y),
             (gx - 0.32, mid_card_y - 1.05)],
            closed=True, facecolor=PALETTE["muted"], edgecolor="none",
            alpha=0.55, zorder=6,
        )
        ax.add_patch(tri)

    # ==================================================================
    # 3. TOP BUS: Input Package -> 5 Pillars
    # ==================================================================
    bus_top_y = 82.9
    ax.plot([50.0, 50.0], [top_y, bus_top_y], color=PALETTE["navy"],
            linewidth=1.25, zorder=2)
    ax.plot([centers[0], centers[-1]], [bus_top_y, bus_top_y],
            color=PALETTE["navy"], linewidth=1.25, zorder=2)
    for cx in centers:
        arr = FancyArrowPatch(
            (cx, bus_top_y), (cx, card_y + card_h + 0.15),
            arrowstyle="-|>,head_length=4.0,head_width=2.3",
            color=PALETTE["navy"], linewidth=1.15, zorder=5,
        )
        ax.add_patch(arr)

    # ==================================================================
    # 4. LOWER CONVERGENCE BUS: 5 Pillars -> Master Theorem #115
    # ==================================================================
    mt_x, mt_y, mt_w, mt_h = 5.0, 12.2, 90.0, 12.8
    bus_bot_y = 28.5
    for cx in centers:
        ax.plot([cx, cx], [card_y, bus_bot_y], color=PALETTE["teal"],
                linewidth=1.20, zorder=2)
    ax.plot([centers[0], centers[-1]], [bus_bot_y, bus_bot_y],
            color=PALETTE["teal"], linewidth=1.25, zorder=2)
    merge_arr = FancyArrowPatch(
        (50.0, bus_bot_y), (50.0, mt_y + mt_h + 0.15),
        arrowstyle="-|>,head_length=4.8,head_width=2.8",
        color=PALETTE["teal"], linewidth=1.55, zorder=5,
    )
    ax.add_patch(merge_arr)

    # ==================================================================
    # 5. LOWER CONVERGENCE BANNER: Grand Unified Master Theorem #115
    # ==================================================================
    add_shadow_box(
        ax, mt_x, mt_y, mt_w, mt_h,
        facecolor=PALETTE["teal"], edgecolor=PALETTE["teal"],
        lw=1.0, rounding=1.35, shadow=True, zorder=4,
    )
    ax.text(50.0, mt_y + 9.65, "Grand Unified Master Theorem #115",
            fontsize=8.65, fontweight="bold", color="white",
            ha="center", va="center", zorder=6)
    ax.text(50.0, mt_y + 5.95,
            "quantum_gravity_unified_spectral_closure_master_theorem",
            fontsize=6.55, family="monospace", color="#DDF5EE",
            ha="center", va="center", zorder=6)
    ax.text(
        50.0, mt_y + 2.35,
        "Directly composes 13 core pillar theorems (#8, #10, #104–#114; #77 via #110)"
        "  ·  119/119 verified (+#116–#119)  ·  0 sorry  ·  standard axioms",
        fontsize=5.75, color="white", ha="center", va="center", zorder=6,
    )

    # ==================================================================
    # 6. BOTTOM STRIP: Color-Coded Epistemic Legend & Remaining Frontiers
    # ==================================================================
    leg_y, leg_h = 1.2, 8.6

    # Pill 1: Teal — Machine-Checked in Lean 4
    p1_x, p1_w = 0.8, 25.0
    add_shadow_box(ax, p1_x, leg_y, p1_w, leg_h,
                   facecolor=PALETTE["mint"], edgecolor=PALETTE["teal"],
                   lw=0.85, rounding=1.1, shadow=False, zorder=4)
    ax.plot(p1_x + 2.0, leg_y + 5.8, marker="o", markersize=4.5,
            color=PALETTE["teal"], zorder=6)
    ax.text(p1_x + 3.7, leg_y + 5.8, "Machine-Checked in Lean 4",
            fontsize=6.25, fontweight="bold", color=PALETTE["teal"],
            ha="left", va="center", zorder=6)
    ax.text(p1_x + 3.7, leg_y + 2.4, "119/119 theorems  ·  zero sorry",
            fontsize=5.85, color=PALETTE["ink"], ha="left", va="center", zorder=6)

    # Pill 2: Navy — Non-Perturbative Numerical Audits
    p2_x, p2_w = 27.2, 27.6
    add_shadow_box(ax, p2_x, leg_y, p2_w, leg_h,
                   facecolor=PALETTE["ice"], edgecolor=PALETTE["navy"],
                   lw=0.85, rounding=1.1, shadow=False, zorder=4)
    ax.plot(p2_x + 2.0, leg_y + 5.8, marker="o", markersize=4.5,
            color=PALETTE["navy"], zorder=6)
    ax.text(p2_x + 3.7, leg_y + 5.8, "Non-Perturbative Numerical Audits",
            fontsize=6.25, fontweight="bold", color=PALETTE["navy"],
            ha="left", va="center", zorder=6)
    ax.text(p2_x + 3.7, leg_y + 2.4, "57 tracks  ·  22 appendix figures",
            fontsize=5.85, color=PALETTE["ink"], ha="left", va="center", zorder=6)

    # Pill 3: Amber — Honest Remaining Frontiers
    p3_x, p3_w = 56.2, 43.0
    add_shadow_box(ax, p3_x, leg_y, p3_w, leg_h,
                   facecolor=PALETTE["sand"], edgecolor=PALETTE["amber"],
                   lw=0.85, rounding=1.1, shadow=False, zorder=4)
    ax.plot(p3_x + 1.9, leg_y + 6.45, marker="o", markersize=4.5,
            color=PALETTE["amber"], zorder=6)
    ax.text(p3_x + 3.5, leg_y + 6.45, "Honest Remaining Frontiers",
            fontsize=6.25, fontweight="bold", color=PALETTE["amber"],
            ha="left", va="center", zorder=6)
    ax.text(p3_x + 3.5, leg_y + 3.75,
            "Clay-monograph bare-action continuum wiring  ·  2026–2040 experiment",
            fontsize=5.35, color=PALETTE["ink"], ha="left", va="center", zorder=6)
    ax.text(p3_x + 3.5, leg_y + 1.50,
            "Exascale 3+1D AMR / dynamical-fermion lattice",
            fontsize=5.35, color=PALETTE["ink"], ha="left", va="center", zorder=6)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig_main02_master_theorem_115_architecture"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=260, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED: {pdf_path}")
    print(f"PREVIEW: {png_path}")


if __name__ == "__main__":
    main()
