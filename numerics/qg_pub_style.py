"""Unified Nature / PRX editorial matplotlib style for Causal Spectral Closures Master Figures.

All 26 publication figures (4 main-body conceptual schematics + 22 appendix master figures)
import this module to guarantee identical typography,
colorblind-safe editorial palette, open axes, line weights, panel labels,
and crisp vector PDF output (with matching 220 DPI PNG previews for visual audit).
"""

from __future__ import annotations

import os
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# ---------------------------------------------------------------------------
# Colorblind-safe Nature / PRX editorial palette
# ---------------------------------------------------------------------------
PALETTE = {
    "navy":      "#1B365D",   # Primary theory / Herglotz AS (Pure GR or main curve)
    "teal":      "#0F766E",   # Rescued / SM + Dark U(1)_D / positive verified regime
    "crimson":   "#B03030",   # Excluded / Ghost / Stelle / Linear-split / Failure
    "amber":     "#C87A14",   # SU(5) / Secondary benchmark / Highlight / Threshold
    "plum":      "#6D3B8E",   # SO(10) / IDG / Tertiary comparison
    "slate":     "#475569",   # Neutral / Classical GR / Baseline / Reference
    "sky":       "#2B6CB0",   # Experimental data / Lattice / Blue accent
    "sage":      "#2E7D5B",   # Safe / Convergence disk shading
    "sand":      "#F4E8D1",   # Soft warm fill
    "ice":       "#EBF2FA",   # Soft cool fill
    "rose":      "#FDECEC",   # Soft danger fill
    "mint":      "#E7F6F0",   # Soft safe fill
    "grid":      "#CBD5E1",   # Subtle hairline grid
    "ink":       "#1E293B",   # Dark charcoal text (softer than harsh pure black)
    "muted":     "#64748B",   # Secondary annotations
}

NUMERICS_DIR = Path(__file__).resolve().parent
REPO_ROOT = NUMERICS_DIR.parent
TRACKS_DIR = NUMERICS_DIR / "tracks"
FIGURES_OUT = REPO_ROOT / "paper" / "figures"
PREVIEW_OUT = NUMERICS_DIR / "preview"

OUT_DIR = str(FIGURES_OUT)
PREVIEW_DIR = str(PREVIEW_OUT)


def apply_pub_style() -> None:
    """Configure matplotlib globally for Modern Nature / PRX Editorial vector PDFs."""
    mpl.rcParams.update({
        # Typography: STIX math matches LaTeX Computer Modern / Times seamlessly
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Computer Modern Roman"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "semibold",
        "axes.titlepad": 7.0,
        "axes.labelsize": 8.8,
        "axes.labelpad": 4.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "legend.title_fontsize": 7.5,

        # Open Nature/PRX axes (no top or right spines)
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": PALETTE["ink"],
        "axes.linewidth": 0.75,
        "axes.labelcolor": PALETTE["ink"],
        "text.color": PALETTE["ink"],

        # Clean ticks
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,

        # Subtle hairline grid
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.45,
        "grid.alpha": 0.55,
        "grid.linestyle": "-",
        "axes.axisbelow": True,

        # Clean frameless or whisper-light legends
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.90,
        "legend.borderpad": 0.35,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.28,

        # Crisp lines & markers
        "lines.linewidth": 1.65,
        "lines.markersize": 4.5,
        "patch.linewidth": 0.75,

        # Vector PDF embedding
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def panel_label(ax, label: str, title: str = "", x: float = -0.13, y: float = 1.07) -> None:
    """Place a crisp bold Nature-style panel tag (a), (b), ... and optional left-aligned title."""
    ax.text(
        x, y, f"({label})",
        transform=ax.transAxes,
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["ink"],
        va="bottom",
        ha="left",
    )
    if title:
        ax.set_title(title, loc="left", pad=6.5, fontsize=9.0, fontweight="semibold", color=PALETTE["ink"])


def style_axes(ax, minor_x: bool = False, minor_y: bool = False) -> None:
    """Apply consistent polish to an axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if minor_x and ax.get_xscale() == "linear":
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if minor_y and ax.get_yscale() == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def clean_tag(ax, x: float, y: float, text: str, color: str | None = None,
              ha: str = "left", va: str = "center", fontsize: float = 7.3,
              bold: bool = False, bg: bool = False) -> None:
    """Minimal editorial direct annotation (no heavy boxed clutter)."""
    c = color or PALETTE["ink"]
    kw = dict(
        transform=ax.transAxes,
        fontsize=fontsize,
        color=c,
        ha=ha,
        va=va,
        fontweight="semibold" if bold else "normal",
        linespacing=1.22,
    )
    if bg:
        kw["bbox"] = dict(
            boxstyle="round,pad=0.26",
            facecolor="white",
            edgecolor="none",
            alpha=0.86,
        )
    ax.text(x, y, text, **kw)


def save_master_fig(fig, stem: str) -> tuple[str, str]:
    """Save vector PDF into paper/figures/ and 220-DPI PNG preview into numerics/preview/."""
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(PREVIEW_DIR, f"{stem}.png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED: {pdf_path}")
    return pdf_path, png_path
