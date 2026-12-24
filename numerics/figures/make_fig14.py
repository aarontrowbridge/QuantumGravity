"""Master Figure 14: Computational Complexity & Matter-as-Impurity Bridge
for 4D Herglotz Quantum Gravity (Theorem 7.1).

  (a) Herglotz-Cliff Complexity Phase Transition: exact positive-weight causal
      pole-quadrature rank M(eta_2*, eps) diverging hyperbolically as eta_2* -> 2^-
      (Bare SM cliff), cured into BQP by Dark U(1)_D and SU(5) (Thms. 7.1(i)-(ii)).
  (b) Real-Time CPTP Stability (Herglotz ||e^{L_M t}|| <= 1) vs. Stelle Ghost Blowup
      (exp(+gamma t)), with clean inset showing exact DMFT-FRG Banach contraction
      reaching 10^{-14} in 8 iterations for SM + Dark U(1)_D (Thm. 7.1(i),(iii)).
  (c) Python's Lunch Decoding Barrier (~2^{300} at t_Page = 0.60 t_evap) vs. Forward
      BQP Evaporation Circuit (O(S_0^{3/2})) along the Unitary Regular-BH Page Curve,
      collapsing smoothly to O(1) at the 22-qubit cold remnant floor (Thm. 6(iv)).
  (d) Near-Term Early-FTQC Resource Blueprint (logical qubits vs. Toffoli count):
      4D Herglotz Graviton-Matter, Sen 6-qubit Remnant, and AS 22-qubit Cold-Remnant
      Page Curve inside Early-FTQC reach vs. Bare SM cliff & brute-force 4D lattice QG.

Exact numerical data imported directly from track33_qg_bqp_complexity_cliff.py.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
from matplotlib.patches import Rectangle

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
from track33_qg_bqp_complexity_cliff import run_all


def main() -> None:
    apply_pub_style()
    res = run_all()

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(left=0.092, right=0.955, bottom=0.095, top=0.925, wspace=0.40, hspace=0.42)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): Herglotz-Cliff Complexity Phase Transition
    # =========================================================================
    eta_sw = res["eta_sweep"]
    M6 = res["M_eps6"]
    M4 = res["M_eps4"]
    b6 = res["bench_eps6"]

    # Regime shading: BQP Herglotz window vs. Bare SM cliff / non-Herglotz wall
    ax_a.axvspan(0.0, 1.94, color=PALETTE["mint"], alpha=0.20, zorder=0)
    ax_a.axvspan(1.94, 2.08, color=PALETTE["rose"], alpha=0.58, zorder=0)
    ax_a.axvline(2.0, color=PALETTE["crimson"], ls="--", lw=1.25, zorder=2)

    # Exact numerical quadrature curves + hyperbolic scaling fit
    ax_a.semilogy(eta_sw, M6, color=PALETTE["navy"], lw=1.95, zorder=5,
                  label=r"Causal pole quad. ($\varepsilon = 10^{-6}$)")
    ax_a.semilogy(eta_sw, M4, color=PALETTE["teal"], lw=1.35, ls="--", zorder=4,
                  label=r"Causal pole quad. ($\varepsilon = 10^{-4}$)")
    eta_asymp = np.linspace(1.15, 1.985, 160)
    M_asymp = res["fit_c0"] + res["fit_c1"] / (1.0 - 0.5 * eta_asymp)
    ax_a.semilogy(eta_asymp, M_asymp, color=PALETTE["slate"], lw=1.0, ls=":", alpha=0.85, zorder=3,
                  label=r"$\propto (1 - \eta_2^*/2)^{-1}\ln(T/\varepsilon)$")

    # Benchmark markers on primary eps = 1e-6 curve
    pt_gr = b6["Pure GR"]
    pt_sm = b6["SM+U(1)_D bench"]
    pt_su5 = b6["SU(5) GUT"]
    pt_zp = b6["SM+U(1)_D zero-p"]
    pt_cl = b6["Bare SM cliff"]

    ax_a.scatter([pt_gr["eta"]], [pt_gr["M"]], color=PALETTE["navy"], ec="white", s=38, zorder=7, lw=0.7)
    ax_a.scatter([pt_sm["eta"]], [pt_sm["M"]], color=PALETTE["teal"], ec="white", s=40, zorder=7, lw=0.7)
    ax_a.scatter([pt_su5["eta"]], [pt_su5["M"]], color=PALETTE["amber"], ec=PALETTE["ink"], s=38, marker="D", zorder=7, lw=0.55)
    ax_a.scatter([pt_zp["eta"]], [pt_zp["M"]], color=PALETTE["teal"], ec=PALETTE["ink"], s=66, marker="*", zorder=8, lw=0.55)
    ax_a.scatter([pt_cl["eta"]], [pt_cl["M"]], color=PALETTE["crimson"], ec="white", s=44, marker="^", zorder=8, lw=0.65)

    # Clean non-overlapping callouts
    ax_a.annotate(
        rf"Pure GR ($M={pt_gr['M']}$)",
        xy=(pt_gr["eta"], pt_gr["M"]), xytext=(0.14, 52.0),
        fontsize=6.05, color=PALETTE["navy"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_a.annotate(
        rf"SM+$U(1)_D$ ($M={pt_sm['M']}$)",
        xy=(pt_sm["eta"], pt_sm["M"]), xytext=(0.56, 102.0),
        fontsize=6.05, color=PALETTE["teal"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_a.annotate(
        rf"$SU(5)$ ($M={pt_su5['M']}$)",
        xy=(pt_su5["eta"], pt_su5["M"]), xytext=(0.94, 17.5),
        fontsize=5.95, color=PALETTE["amber"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_a.annotate(
        rf"Zero-param ($M={pt_zp['M']}$)",
        xy=(pt_zp["eta"], pt_zp["M"]), xytext=(0.94, 240.0),
        fontsize=5.95, color=PALETTE["teal"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.75, shrinkA=2, shrinkB=3),
    )
    ax_a.annotate(
        "Bare SM cliff\n" + r"($\eta_2^* \to 2^-$, $M \to \infty$)",
        xy=(pt_cl["eta"], pt_cl["M"]), xytext=(1.12, 680.0),
        fontsize=5.95, color=PALETTE["crimson"], fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8, shrinkA=2, shrinkB=3),
    )

    clean_tag(
        ax_a, 0.03, 0.035,
        r"$\mathrm{BQP}$ window ($0 < \eta_2^* < 2$) · Thm. 6(i)–(ii)",
        color=PALETTE["teal"], fontsize=5.8, bold=True, va="bottom",
    )

    ax_a.set_xlim(0.0, 2.08)
    ax_a.set_ylim(5.2, 1550.0)
    ax_a.set_xlabel(r"Graviton anomalous dimension $\eta_2^*$")
    ax_a.set_ylabel(r"Pseudomode rank $M(\eta_2^*, \varepsilon)$")
    ax_a.legend(loc="upper left", fontsize=5.55, handlelength=1.45, borderpad=0.24)
    style_axes(ax_a, minor_x=True)
    panel_label(ax_a, "a", "Herglotz-Cliff Complexity Transition", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (b): Real-Time CPTP Stability vs. Stelle Blowup + DMFT-FRG Inset
    # =========================================================================
    rt = res["rt"]
    t_rt = rt["t"]

    ax_b.axhspan(0.0008, 1.0, color=PALETTE["mint"], alpha=0.35, zorder=0)
    ax_b.axhline(1.0, color=PALETTE["slate"], ls=":", lw=0.85, zorder=1)

    ax_b.semilogy(t_rt, rt["norm_U_stelle"], color=PALETTE["crimson"], lw=1.85, zorder=5,
                  label=r"Stelle ghost $\|U_{\mathrm{Stelle}}(t)\|_2 \sim e^{+\gamma t}$")
    ax_b.semilogy(t_rt, rt["norm_L_stelle"], color=PALETTE["crimson"], lw=1.25, ls="--", zorder=4,
                  label=r"Stelle $-\gamma\mathcal{D}$ ($\lambda_{\min}(\rho) < 0$)")
    ax_b.semilogy(t_rt, rt["norm_L_herg_state"], color=PALETTE["navy"], lw=1.85, zorder=6,
                  label=r"Herglotz $\mathrm{CPTP}$ $\|\rho(t)\|_1 \equiv 1$")
    ax_b.semilogy(t_rt, rt["norm_psi_herg_eff"], color=PALETTE["teal"], lw=1.45, ls="-.", zorder=5,
                  label=r"Causal semigroup $\|e^{-iH_{\mathrm{eff}}t}\psi_0\|_2 \leq 1$")

    ax_b.set_xlim(0.0, 18.0)
    ax_b.set_ylim(0.001, 3.0e6)
    ax_b.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_b.set_xlabel(r"Real evolution time $t$ (in $\omega_0^{-1}$)")
    ax_b.set_ylabel(r"Propagator / state norm")
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.015), fontsize=5.15,
                handlelength=1.35, borderpad=0.20, labelspacing=0.18)
    style_axes(ax_b, minor_x=True)
    panel_label(ax_b, "b", r"CPTP Stability & DMFT–FRG Contraction", x=-0.16, y=1.06)

    # Clean inset in upper-left open quadrant with breathing room from main y-axis
    ax_in = ax_b.inset_axes([0.17, 0.51, 0.45, 0.44])
    b_dat = res["banach"]
    n_it = b_dat["n"]
    ax_in.semilogy(n_it[:16], b_dat["Pure GR"]["errs"][:16], color=PALETTE["navy"], lw=1.15, ls="-.",
                   marker="^", ms=2.2, label=rf"Pure GR ($q_\infty={b_dat['Pure GR']['q_inf']:.3f}$)")
    ax_in.semilogy(n_it[:12], b_dat["SU(5)"]["errs"][:12], color=PALETTE["amber"], lw=1.15, ls="--",
                   marker="s", ms=2.2, label=rf"$SU(5)$ ($q_\infty={b_dat['SU(5)']['q_inf']:.3f}$)")
    ax_in.semilogy(n_it[:10], b_dat["SM + U(1)_D"]["errs"][:10], color=PALETTE["teal"], lw=1.40,
                   marker="o", ms=2.4, label=rf"SM+$U(1)_D$ ($q_\infty={b_dat['SM + U(1)_D']['q_inf']:.3f}$)")
    ax_in.axhline(1e-14, color=PALETTE["crimson"], ls=":", lw=0.8)
    ax_in.scatter([8], [b_dat["SM + U(1)_D"]["errs"][8]], color=PALETTE["teal"], ec=PALETTE["ink"], s=18, zorder=8, lw=0.5)
    ax_in.text(8.4, 6e-13, "8 it.", fontsize=5.1, color=PALETTE["teal"], fontweight="semibold")
    ax_in.text(14.0, 6e-13, "14", fontsize=5.0, color=PALETTE["navy"], fontweight="semibold", ha="center")
    ax_in.set_xlim(0, 15.2)
    ax_in.set_ylim(5e-17, 6e0)
    ax_in.set_xticks([0, 5, 10, 15])
    ax_in.set_yticks([1e0, 1e-7, 1e-14])
    ax_in.tick_params(labelsize=5.2, length=2.0, pad=1.4)
    ax_in.set_xlabel(r"Iteration $n$", fontsize=5.6, labelpad=1.2)
    ax_in.set_ylabel(r"$d(T^n x_0, x_*)$", fontsize=5.5, labelpad=1.0)
    ax_in.set_title("DMFT–FRG Banach (Thm. 6(iii))", fontsize=5.6, pad=2.2, fontweight="semibold")
    ax_in.legend(loc="upper right", fontsize=4.55, handlelength=1.05, borderpad=0.16, labelspacing=0.14)
    ax_in.set_facecolor("white")
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.grid(True, alpha=0.32, lw=0.35)

    # =========================================================================
    # Panel (c): Python's Lunch Decoding Barrier vs. Forward BQP Page Curve
    # =========================================================================
    pg = res["page"]
    tau = pg["tau"]
    log2_dec = pg["log2_C_decode"]
    log2_fwd = pg["log2_C_fwd"]
    S_page = pg["S_page"]
    tau_p = pg["tau_page"]

    # Highlight Python's Lunch exponential decoding barrier
    ax_c.fill_between(tau, log2_fwd, np.maximum(log2_dec, log2_fwd),
                      where=(log2_dec >= log2_fwd), color=PALETTE["rose"], alpha=0.58, zorder=1)
    l_dec, = ax_c.plot(tau, log2_dec, color=PALETTE["crimson"], lw=1.95, zorder=5,
                       label=r"Python's Lunch $\log_2\mathcal{C}_{\mathrm{dec}}$")
    l_fwd, = ax_c.plot(tau, log2_fwd, color=PALETTE["teal"], lw=1.65, zorder=6,
                       label=r"Forward $\mathrm{BQP}$ $\log_2\mathcal{C}_{\mathrm{fwd}}$")

    ax_c.axvline(tau_p, color=PALETTE["slate"], ls=":", lw=0.95, zorder=2)

    # Secondary right axis: exact Unitary Regular-BH Page Curve S_Page(t) (nats)
    ax_cr = ax_c.twinx()
    l_pg, = ax_cr.plot(tau, S_page, color=PALETTE["navy"], lw=1.4, ls="--", zorder=4,
                       label=r"Page curve $S_{\mathrm{Page}}$ (right)")
    ax_cr.axhline(pg["S_rem_AS"], color=PALETTE["navy"], ls=":", lw=0.85, alpha=0.65)
    ax_cr.set_ylim(0.0, 1180.0)
    ax_cr.set_ylabel(r"Page entropy $S_{\mathrm{Page}}$ (nats)", color=PALETTE["navy"], fontsize=8.0)
    ax_cr.tick_params(axis="y", colors=PALETTE["navy"], labelsize=7.2)
    ax_cr.spines["top"].set_visible(False)
    ax_cr.spines["right"].set_visible(True)
    ax_cr.spines["right"].set_color(PALETTE["navy"])
    ax_cr.spines["right"].set_linewidth(0.7)
    ax_cr.grid(False)

    idx_pk = int(np.argmax(log2_dec))
    ax_c.scatter([tau[idx_pk]], [log2_dec[idx_pk]], color=PALETTE["crimson"], ec="white", s=40, zorder=8, lw=0.7)
    ax_c.annotate(
        rf"Peak $\mathcal{{C}}_{{\mathrm{{dec}}}} \approx 2^{{{log2_dec[idx_pk]:.0f}}}$" + "\n" + rf"($t_{{\mathrm{{Page}}}} = {tau_p:.2f}\,t_{{\mathrm{{evap}}}}$)",
        xy=(tau[idx_pk], log2_dec[idx_pk]), xytext=(0.82, 332.0),
        fontsize=5.95, color=PALETTE["crimson"], fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.8, shrinkA=2, shrinkB=3),
    )

    ax_c.annotate(
        "22-qubit cold remnant\n" + r"($S_{\mathrm{rem}} = 15.1$ nats," + "\n" + r"$\mathcal{C}_{\mathrm{dec}}\to\mathcal{O}(1)$)",
        xy=(1.32, 3.0), xytext=(0.98, 128.0),
        fontsize=5.8, color=PALETTE["teal"], fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84),
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.8, shrinkA=2, shrinkB=3),
    )

    clean_tag(ax_c, 0.98, 0.955, "Thm. 6(iv)", color=PALETTE["muted"], ha="right", va="top", fontsize=5.8)

    ax_c.set_xlim(0.0, 1.50)
    ax_c.set_ylim(0.0, 420.0)
    ax_c.set_xlabel(r"Evaporation time $t / t_{\mathrm{evap}}^{\mathrm{GR}}$ ($M_0 = 10\,M_{\mathrm{Pl}}$)")
    ax_c.set_ylabel(r"Complexity exponent $\log_2\mathcal{C}(t)$ (bits)")
    lines_c = [l_dec, l_fwd, l_pg]
    ax_c.legend(lines_c, [l.get_label() for l in lines_c], loc="upper left",
                fontsize=5.3, handlelength=1.35, borderpad=0.22, labelspacing=0.22)
    style_axes(ax_c, minor_x=True, minor_y=True)
    panel_label(ax_c, "c", "Python's Lunch & 22-Qubit Remnant", x=-0.16, y=1.06)

    # =========================================================================
    # Panel (d): Near-Term Early-FTQC Simulation Blueprint
    # =========================================================================
    ftqc_by_tag = {row["tag"]: row for row in res["ftqc"]}

    # Early-FTQC Reach box (10^1..10^3 logical qubits, 10^4..10^8 Toffolis)
    rect_ftqc = Rectangle(
        (10.0, 1e4), 1e3 - 10.0, 1e8 - 1e4,
        facecolor=PALETTE["mint"], edgecolor=PALETTE["teal"],
        linestyle="--", linewidth=1.1, alpha=0.40, zorder=0,
    )
    ax_d.add_patch(rect_ftqc)
    ax_d.axvspan(1e7, 8e9, color=PALETTE["rose"], alpha=0.45, zorder=0)

    # Clean non-overlapping zone tags
    clean_tag(
        ax_d, 0.03, 0.955,
        "Early-FTQC Reach (dashed box)\n" + r"($\leq 10^3$ qubits, $\leq 10^8$ Toffolis)",
        color=PALETTE["teal"], fontsize=5.7, bold=True, va="top",
    )
    clean_tag(ax_d, 0.96, 0.12, "4D Lattice\nBarrier\n" + r"($>10^8$ qubits)",
              color=PALETTE["crimson"], ha="right", fontsize=5.8, bold=True, va="bottom")

    # Subtle connecting chain across Herglotz anomaly parameter eta_2*
    chain_tags = ["pure_gr_m8", "smu1_m18", "smu1_zp_exact", "bare_sm_cliff"]
    ax_d.loglog(
        [ftqc_by_tag[t]["N_log"] for t in chain_tags],
        [ftqc_by_tag[t]["N_Toffoli"] for t in chain_tags],
        color=PALETTE["slate"], ls=":", lw=0.95, alpha=0.75, zorder=2,
    )

    # Explicit non-overlapping coordinates (xytext) with clean zero-crossing leader lines
    pts = [
        ("sen_rem",       PALETTE["sky"],     "s", 40, "Sen 6-qubit remnant",              (5.5e2, 4.2e4),  "left"),
        ("as_rem",        PALETTE["teal"],    "*", 82, "AS 22-qubit remnant Page",         (2.4e3, 8.5e5),  "left"),
        ("pure_gr_m8",    PALETTE["navy"],    "o", 38, "Pure GR\n($M=8$)",                 (5.5,   4.5e8),  "left"),
        ("smu1_m18",      PALETTE["teal"],    "D", 38, r"SM+$U(1)_D$ ($M=18$)",            (7.5,   2.4e10), "left"),
        ("smu1_zp_exact", PALETTE["amber"],   "o", 40, "Zero-param ($M=102$)",             (4.5e3, 2.2e7),  "left"),
        ("bare_sm_cliff", PALETTE["crimson"], "^", 46, "Bare SM cliff ($M=546$)",          (1.6e4, 1.3e9),  "left"),
        ("lattice_4d",    PALETTE["crimson"], "X", 64, "Brute-force 4D\nlattice ($64^4$)", (4.0e7, 6.5e12), "right"),
    ]

    for tag, col, mk, sz, lbl, (tx, ty), ha in pts:
        row = ftqc_by_tag[tag]
        x_p, y_p = float(row["N_log"]), float(row["N_Toffoli"])
        ec = PALETTE["ink"] if mk in ("*", "D") else "white"
        ax_d.scatter([x_p], [y_p], color=col, ec=ec, s=sz, marker=mk, zorder=7, lw=0.6)
        ax_d.annotate(
            lbl,
            xy=(x_p, y_p), xytext=(tx, ty),
            fontsize=5.65, color=col, fontweight="semibold", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.62, alpha=0.72, shrinkA=1, shrinkB=3),
            zorder=8,
        )

    # Curved arrow illustrating Dark U(1)_D pulling Bare SM cliff back into Early-FTQC reach
    x_cl, y_cl = ftqc_by_tag["bare_sm_cliff"]["N_log"], ftqc_by_tag["bare_sm_cliff"]["N_Toffoli"]
    x_sm, y_sm = ftqc_by_tag["smu1_m18"]["N_log"], ftqc_by_tag["smu1_m18"]["N_Toffoli"]
    ax_d.annotate(
        r"$+U(1)_D$",
        xy=(x_sm * 1.6, y_sm * 1.9), xytext=(x_cl * 1.4, y_cl * 12.0),
        fontsize=5.75, color=PALETTE["teal"], fontweight="semibold", ha="center",
        arrowprops=dict(
            arrowstyle="->", color=PALETTE["teal"], lw=1.05,
            connectionstyle="arc3,rad=0.24", shrinkA=2, shrinkB=4,
        ),
        zorder=9,
    )

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(4.0, 6.0e9)
    ax_d.set_ylim(1.0e4, 1.0e14)
    ax_d.xaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_d.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_d.set_xlabel(r"Logical qubits $N_{\mathrm{log}}$")
    ax_d.set_ylabel(r"Toffoli gate count $N_{\mathrm{Toffoli}}$")
    style_axes(ax_d)
    panel_label(ax_d, "d", "Near-Term Early-FTQC Blueprint", x=-0.16, y=1.06)

    save_master_fig(fig, "fig14_qg_complexity_impurity_bridge")


if __name__ == "__main__":
    main()
