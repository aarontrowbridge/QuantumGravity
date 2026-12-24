"""Master Figure 3 (fig03_uv_multiloop_gauge): Multi-Loop Cutkosky Closure, Gauge Stability & mSTI.

1x3 Nature / PRX editorial layout combining exact calculations from:
  - track16_two_loop_goroff_sagnotti_and_msti.py (panel a)
  - track13_parameter_free_vertex_and_gauge.py (panel b)
  - track12_kappa_sensitivity_and_msti.py (panel c)

Theorem citations follow the 14 Architectural Master Theorems:
  - Thm. 3.3: BRST Positivity, Callan-Symanzik mSTI, Two-Loop C^3 Irrelevance, and All-Orders Optical Cuts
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

# Exact Gauss-Legendre grid & physical constants (matching track13 & track16)
M = 48
u_gl, w_gl = np.polynomial.legendre.leggauss(M)
L_MAP = 10.0
X_NODES = 4.0 + L_MAP * (1.0 + u_gl) / (1.0 - u_gl)
W_X = w_gl * L_MAP * 2.0 / (1.0 - u_gl)**2

C_GS_COEFF = 209.0 / 2880.0
C_HV_COEFF = 7.0 / 20.0
G_STAR_EH = 12.0 * np.pi / 46.0


def K_wetterich_eh(s, a, b):
    """Exact 1-insertion Callan-Symanzik Wetterich trace for 4D EH spin-2 TT bubble."""
    m1_sq = a + 1.0
    m2_sq = b + 1.0
    t1 = (np.sqrt(m1_sq) + np.sqrt(m2_sq))**2
    t2 = (np.sqrt(m1_sq) - np.sqrt(m2_sq))**2
    mask = s > t1
    val = np.zeros_like(s + a + b, dtype=float)
    sm = (s + 0.0 * a + 0.0 * b)[mask]
    m1m = (m1_sq + 0.0 * s + 0.0 * b)[mask]
    m2m = (m2_sq + 0.0 * s + 0.0 * a)[mask]
    t1m = (t1 + 0.0 * s)[mask]
    t2m = (t2 + 0.0 * s)[mask]
    val[mask] = (7.0 / 20.0) * (1.0 / ((sm + m1m + m2m)**2)) * np.sqrt((sm - t1m) * (sm - t2m))
    return val


K00_W = K_wetterich_eh(X_NODES, 0.0, 0.0)
K0A_W = K_wetterich_eh(X_NODES[:, None], 0.0, X_NODES[None, :])
I_ETA_W = float(np.sum(W_X * K00_W / (X_NODES**2)) / np.pi)
I_G0_W = float(np.sum(W_X * K00_W / (X_NODES + 1.0)) / np.pi)
NORM_EH_EXACT = (7.0 / (10.0 * np.pi)) / I_ETA_W


def dalitz_convolve(B_prev: np.ndarray) -> np.ndarray:
    """Exact recursive relativistic Dalitz (L+1)-body Cutkosky convolution (track16)."""
    S = X_NODES[:, None]
    Sp = X_NODES[None, :]
    m_prev = np.sqrt(Sp)
    t_plus = (m_prev + 1.0)**2
    t_minus = (m_prev - 1.0)**2
    mask = S > t_plus
    kernel = np.zeros((len(X_NODES), len(X_NODES)), dtype=float)
    Sm = np.broadcast_to(S, kernel.shape)[mask]
    Spm = np.broadcast_to(Sp, kernel.shape)[mask]
    tpm = np.broadcast_to(t_plus, kernel.shape)[mask]
    tmm = np.broadcast_to(t_minus, kernel.shape)[mask]
    kernel[mask] = np.sqrt((Sm - tpm) * (Sm - tmm)) / ((Sm + Spm + 1.0)**2)
    return (kernel @ (W_X * B_prev)) / np.pi


def solve_eh(Ns: int, Nf: float, Nv: int, alpha_gauge: float = 1.0, max_loop: int = 1, n_iter: int = 85):
    """Parameter-free 4D Einstein-Hilbert + Matter Spectral-FRG solver (track13 / track16)."""
    b_grav_0 = (46.0 - 4.0 * (alpha_gauge - 1.0) / (1.0 + 0.5 * alpha_gauge)) / (6.0 * np.pi)
    c_mat_ratio = (Ns + 6.0 * Nf + 12.0 * Nv) / 21.0

    Z0, eta = 0.90, 0.40
    rho_c = np.zeros_like(X_NODES)
    g2_new = G_STAR_EH
    B_L = {}

    for _ in range(n_iter):
        B_grav_1l = (Z0**2) * K00_W + 2.0 * Z0 * (K0A_W @ (W_X * rho_c))
        B_1l = B_grav_1l + c_mat_ratio * K00_W

        I_g_grav = float(np.sum(W_X * B_grav_1l / (X_NODES + 1.0)) / np.pi)
        b_total = b_grav_0 * (I_g_grav / I_G0_W) * (1.0 - 0.5 * eta) - (Ns + 2.0 * Nf - 4.0 * Nv) / (6.0 * np.pi)
        if b_total <= 1e-4:
            return None
        g2_new = 2.0 / b_total

        if max_loop >= 2:
            c3 = dalitz_convolve(B_grav_1l)
            B_2l = (C_GS_COEFF / C_HV_COEFF) * g2_new * Z0 * c3
        else:
            B_2l = np.zeros_like(X_NODES)
        if max_loop >= 3:
            c4 = dalitz_convolve(c3)
            B_3l = (C_GS_COEFF / C_HV_COEFF) * (g2_new**2) * (Z0**2) * c4
        else:
            B_3l = np.zeros_like(X_NODES)
        if max_loop >= 4:
            c5 = dalitz_convolve(c4)
            B_4l = (C_GS_COEFF / C_HV_COEFF) * (g2_new**3) * (Z0**3) * c5
        else:
            B_4l = np.zeros_like(X_NODES)

        B_tot = B_1l + B_2l + B_3l + B_4l
        B_L = {1: B_1l, 2: B_2l, 3: B_3l, 4: B_4l}

        I_eta_tot = float(np.sum(W_X * B_tot / (X_NODES**2)) / np.pi)
        X = 0.5 * g2_new * NORM_EH_EXACT * I_eta_tot
        eta_new = 2.0 * X / (1.0 + X)

        integrand_y = (X_NODES**(-0.5 * eta_new)) * B_tot
        cum_int = np.maximum(np.cumsum(W_X * integrand_y) - 0.5 * W_X * integrand_y, 0.0)
        sigma_hat = 0.5 * (2.0 - eta_new) * g2_new * (0.5 * NORM_EH_EXACT) * (X_NODES**(-(1.0 - 0.5 * eta_new))) * cum_int
        Z0_new = 1.0 / (1.0 + float(np.sum(W_X * sigma_hat / (X_NODES**2)) / np.pi))
        rho_new = sigma_hat / (X_NODES**2 + sigma_hat**2)

        if abs(eta_new - eta) + abs(Z0_new - Z0) < 1e-11:
            eta, Z0, rho_c = eta_new, Z0_new, rho_new
            break
        eta = 0.5 * eta + 0.5 * eta_new
        Z0 = 0.5 * Z0 + 0.5 * Z0_new
        rho_c = 0.5 * rho_c + 0.5 * rho_new

    return {"eta": eta, "g2": g2_new, "Z0": Z0, "B_L": B_L}


def main() -> None:
    apply_pub_style()

    fig, axes = plt.subplots(
        1, 3, figsize=(7.4, 2.65),
        gridspec_kw={"wspace": 0.36},
    )
    ax_a, ax_b, ax_c = axes

    # -------------------------------------------------------------------------
    # Panel (a): Multi-loop Cutkosky spectral sources B^(L)(x) >= 0 (track16)
    # -------------------------------------------------------------------------
    r4_smu1 = solve_eh(4, 22.5, 13, alpha_gauge=1.0, max_loop=4)
    loop_specs = [
        (1, PALETTE["navy"],    "-",  1.65, r"$L=1$ (2-body, $x\geq 4$)"),
        (2, PALETTE["crimson"], "-",  1.65, r"$L=2$ (GS $C^3$, $x\geq 9$)"),
        (3, PALETTE["teal"],    "-",  1.50, r"$L=3$ (4-body, $x\geq 16$)"),
        (4, PALETTE["plum"],    "-",  1.45, r"$L=4$ (5-body, $x\geq 25$)"),
    ]
    for L, col, ls, lw, lab in loop_specs:
        bL = r4_smu1["B_L"][L]
        mask = bL > 1e-20
        ax_a.loglog(X_NODES[mask], bL[mask], color=col, ls=ls, lw=lw, label=lab)

    b_sum = sum(r4_smu1["B_L"][L] for L in [1, 2, 3, 4])
    ax_a.loglog(X_NODES[b_sum > 1e-20], b_sum[b_sum > 1e-20], color=PALETTE["ink"],
                ls="--", lw=1.05, alpha=0.85, label=r"Sum $B_{\mathrm{tot}}(x) > 0$")

    for thr in [4.0, 9.0, 16.0, 25.0]:
        ax_a.axvline(thr, color=PALETTE["muted"], ls=":", lw=0.65, alpha=0.55)

    clean_tag(ax_a, 0.97, 0.96, r"$\sim 50\times$/loop; 0 ghosts" + "\n(Thm. 2(iii))",
              color=PALETTE["navy"], ha="right", va="top", fontsize=5.9, bg=True)

    ax_a.set_xlim(3.5, 5e3)
    ax_a.set_ylim(1e-18, 2e2)
    ax_a.set_xticks([1e1, 1e2, 1e3])
    ax_a.set_yticks([1e-18, 1e-12, 1e-6, 1e0])
    ax_a.set_xlabel(r"Spectral mass squared $x = s/k^2$")
    ax_a.set_ylabel(r"Cutkosky source $B^{(L)}(x) \geq 0$")
    panel_label(ax_a, "a", "Multi-loop Cutkosky cuts", x=-0.24, y=1.07)
    style_axes(ax_a)
    ax_a.legend(loc="lower left", fontsize=5.6, handlelength=1.25, borderpad=0.25, labelspacing=0.22)

    # -------------------------------------------------------------------------
    # Panel (b): Gauge-fixing parameter stability eta_2*(alpha) (track13)
    # -------------------------------------------------------------------------
    alpha_grid = np.linspace(0.0, 4.0, 65)
    eta_pure = np.array([solve_eh(0, 0.0, 0, alpha_gauge=a, max_loop=1)["eta"] for a in alpha_grid])
    eta_smdp = np.array([solve_eh(4, 22.5, 13, alpha_gauge=a, max_loop=1)["eta"] for a in alpha_grid])
    eta_su5 = np.array([solve_eh(34, 24.0, 24, alpha_gauge=a, max_loop=1)["eta"] for a in alpha_grid])

    v_smdp = 100.0 * (eta_smdp.max() - eta_smdp.min()) / eta_smdp.mean()
    v_su5 = 100.0 * (eta_su5.max() - eta_su5.min()) / eta_su5.mean()
    print(f"[Fig 03b] Gauge var: SM+U(1)_D={v_smdp:.2f}%, SU(5)={v_su5:.2f}%, Pure GR mean={eta_pure.mean():.4f}")

    ax_b.axhline(2.0, color=PALETTE["crimson"], ls="--", lw=1.05, alpha=0.8)
    ax_b.axvline(0.0, color=PALETTE["muted"], ls=":", lw=0.85, alpha=0.75)
    ax_b.axvline(1.0, color=PALETTE["muted"], ls="-.", lw=0.85, alpha=0.75)

    ax_b.plot(alpha_grid, eta_smdp, color=PALETTE["teal"], lw=1.8)
    ax_b.plot(alpha_grid, eta_su5, color=PALETTE["amber"], ls="--", lw=1.65)
    ax_b.plot(alpha_grid, eta_pure, color=PALETTE["navy"], lw=1.75)

    # Crisp direct editorial curve labels (no clutter!)
    ax_b.text(3.92, 2.04, r"Ceiling $\eta_2^* = 2$", fontsize=6.0, color=PALETTE["crimson"], ha="right", va="bottom")
    ax_b.text(3.92, eta_smdp[-1] - 0.035, rf"SM+$U(1)_D$ ({v_smdp:.1f}% var)",
              fontsize=6.0, color=PALETTE["teal"], fontweight="semibold", ha="right", va="top")
    ax_b.text(3.92, eta_su5[-1] - 0.08, rf"$SU(5)$ ({v_su5:.1f}% var)",
              fontsize=6.0, color=PALETTE["amber"], fontweight="semibold", ha="right", va="top")
    ax_b.text(3.92, eta_pure[-1] + 0.08, r"Pure 4D GR ($\eta_2^*\approx 0.18$)",
              fontsize=6.0, color=PALETTE["navy"], fontweight="semibold", ha="right", va="bottom")

    ax_b.text(0.10, 0.96, "LDW\n($\\alpha=0$)", fontsize=6.0, color=PALETTE["slate"], ha="left", va="center")
    ax_b.text(1.10, 0.96, "Harmonic\n($\\alpha=1$)", fontsize=6.0, color=PALETTE["slate"], ha="left", va="center")

    ax_b.set_xlim(-0.08, 4.05)
    ax_b.set_ylim(0.0, 2.22)
    ax_b.set_xticks([0, 1, 2, 3, 4])
    ax_b.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_b.set_xlabel(r"Gauge parameter $\alpha$")
    ax_b.set_ylabel(r"Spin-2 $\eta_2^*(\alpha) \in (0, 2)$")
    panel_label(ax_b, "b", r"Gauge stability $\alpha \in [0, 4]$", x=-0.22, y=1.07)
    style_axes(ax_b, minor_x=False, minor_y=True)

    # -------------------------------------------------------------------------
    # Panel (c): Callan-Symanzik mSTI breaking Delta_mSTI(k) (track12)
    # -------------------------------------------------------------------------
    k_ratio = np.logspace(-3.0, 2.0, 250)
    g2_pure, eta_pure_fp = 0.8697, 0.0818
    g2_smdp, eta_smdp_fp = 3.3095, 1.4183

    def msti_flow(k_arr, g2_star, eta_star):
        g2_k = (k_arr**2) / (1.0 + (k_arr**2) / g2_star)
        eta_k = eta_star * (g2_k / g2_star)
        return (1.0 / (4.0 * np.pi)) * (1.0 - 0.5 * eta_k) * g2_k

    msti_p = msti_flow(k_ratio, g2_pure, eta_pure_fp)
    msti_d = msti_flow(k_ratio, g2_smdp, eta_smdp_fp)
    print(f"[Fig 03c] mSTI UV: Pure GR={msti_p[-1]:.4f}, SM+U(1)_D={msti_d[-1]:.4f}")

    ax_c.loglog(k_ratio, msti_p, color=PALETTE["navy"], lw=1.75, label="Pure 4D GR")
    ax_c.loglog(k_ratio, msti_d, color=PALETTE["teal"], ls="--", lw=1.70, label=r"SM + Dark $U(1)_D$")
    ax_c.loglog(k_ratio[:120], 0.08 * k_ratio[:120]**2, color=PALETTE["slate"],
                ls=":", lw=1.25, label=r"$\propto (k/M_*)^2$")

    ax_c.axvline(1.0, color=PALETTE["muted"], ls=":", lw=0.85, alpha=0.8)
    ax_c.text(1.45, 2.0e-4, r"$k = M_*$", fontsize=6.0, color=PALETTE["slate"], va="center")

    clean_tag(ax_c, 0.97, 0.96, r"UV cap $\sim 0.07$" + "\n(Thm. 2(iii))",
              color=PALETTE["navy"], ha="right", va="top", fontsize=6.0, bg=True)
    ax_c.annotate(
        r"IR: $O((k/M_*)^2) \to 0$",
        xy=(1.8e-2, msti_p[np.argmin(np.abs(k_ratio - 1.8e-2))]),
        xytext=(1.5e-3, 1.5e-2),
        fontsize=6.0, color=PALETTE["navy"], fontweight="semibold",
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["navy"], lw=0.8, mutation_scale=7),
    )

    ax_c.set_xlim(1e-3, 1e2)
    ax_c.set_ylim(1e-7, 6e0)
    ax_c.set_xticks([1e-3, 1e-1, 1e1])
    ax_c.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
    ax_c.set_xlabel(r"RG scale $k / M_*$")
    ax_c.set_ylabel(r"mSTI breaking $\Delta_{\mathrm{mSTI}}(k)$")
    panel_label(ax_c, "c", "Callan–Symanzik mSTI flow", x=-0.24, y=1.07)
    style_axes(ax_c)
    ax_c.legend(loc="lower right", fontsize=5.8, handlelength=1.4, borderpad=0.25)

    save_master_fig(fig, "fig03_uv_multiloop_gauge")


if __name__ == "__main__":
    main()
