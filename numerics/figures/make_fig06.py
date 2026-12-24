#!/usr/bin/env python3
"""Master Figure 6: Multi-Scale BKAR Disk, Exponential Unimodular Gravity, Kotecký-Preiss Limit, and OS4 Cluster Decay.

2x2 Nature / PRX Editorial layout (figsize=(7.2, 5.4)):
  (a) Multi-scale Herglotz OS slices & Gallavotti-Nicolò BKAR convergence disk g_eff < 1/e (Track 26)
  (b) Exponential unimodular g = e^{kappa h} Maurer-Cartan suppression vs. linear-split collapse (Track 27)
  (c) Exact Kotecký-Preiss convergence curve K_KP(g_eff) < 1 for all 3 UV fixed points (Track 27)
  (d) Infinite-volume OS4 exponential cluster decay vs. Euclidean separation d (Track 27)
"""

from __future__ import annotations

import os
import sys
import math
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
from qg_pub_style import (
    PALETTE,
    apply_pub_style,
    panel_label,
    style_axes,
    clean_tag,
    save_master_fig,
)

apply_pub_style()

# =============================================================================
# Panel (a) Data: Exact BKAR Spanning-Tree Disk & Physical 4D UV Fixed Points
# (Exact calculations from Track 26)
# =============================================================================
M_SLICE = 2.0
G_CRIT = 1.0 / np.e
g_grid = np.linspace(0.002, 0.365, 300)


def S_bkar_exact(g_arr, V_max: int = 50):
    out = np.zeros_like(g_arr)
    for V in range(1, V_max + 1):
        log_c = (V - 2) * math.log(V) - math.lgamma(V + 1)
        out += np.exp(log_c) * (g_arr ** V)
    return out


def S_feynman_div(g_arr, V_max: int):
    out = np.zeros_like(g_arr)
    for V in range(1, V_max + 1):
        log_4v = math.lgamma(4 * V + 1) - 2 * V * math.log(2.0) - math.lgamma(2 * V + 1) - math.lgamma(V + 1)
        out += np.exp(log_4v) * (g_arr ** V)
    return out


S_bkar_vals = S_bkar_exact(g_grid, V_max=50)
S_bkar_maj = (np.e * g_grid) / (1.0 - np.e * g_grid)
S_feyn_6 = S_feynman_div(g_grid, 6)
S_feyn_10 = S_feynman_div(g_grid, 10)

# Exact fixed-point solver from Track 26
u_gl, w_gl = np.polynomial.legendre.leggauss(48)
x_nd = 4.0 + 10.0 * (1.0 + u_gl) / (1.0 - u_gl)
w_nd = w_gl * 20.0 / (1.0 - u_gl) ** 2


def K_w(s, a, b):
    m1, m2 = a + 1.0, b + 1.0
    t1, t2 = (np.sqrt(m1) + np.sqrt(m2)) ** 2, (np.sqrt(m1) - np.sqrt(m2)) ** 2
    mask = s > t1
    v = np.zeros_like(s + a + b, dtype=float)
    sm = (s + 0.0 * a + 0.0 * b)[mask]
    m1m = (m1 + 0.0 * s + 0.0 * b)[mask]
    m2m = (m2 + 0.0 * s + 0.0 * a)[mask]
    v[mask] = (7.0 / 20.0) * np.sqrt((sm - (t1 + 0.0 * s)[mask]) * (sm - (t2 + 0.0 * s)[mask])) / (
        (sm + m1m + m2m) ** 2
    )
    return v


K00_n = K_w(x_nd, 0.0, 0.0)
K0a_n = K_w(x_nd[:, None], 0.0, x_nd[None, :])
I_eta_n = float(np.sum(w_nd * K00_n / x_nd ** 2) / np.pi)
I_g0_n = float(np.sum(w_nd * K00_n / (x_nd + 1.0)) / np.pi)
norm_n = (7.0 / (10.0 * np.pi)) / I_eta_n


def get_exact_fp(Ns, Nf, Nv):
    b0 = 46.0 / (6.0 * np.pi)
    c_m = (Ns + 6.0 * Nf + 12.0 * Nv) / 21.0
    Z0, eta = 0.9, 0.4
    rhoc = np.zeros_like(x_nd)
    g2 = 0.82
    for _ in range(120):
        Bg = (Z0 ** 2) * K00_n + 2.0 * Z0 * (K0a_n @ (w_nd * rhoc))
        Bt = Bg + c_m * K00_n
        Ig = float(np.sum(w_nd * Bg / (x_nd + 1.0)) / np.pi)
        bt = b0 * (Ig / I_g0_n) * (1.0 - 0.5 * eta) - (Ns + 2.0 * Nf - 4.0 * Nv) / (6.0 * np.pi)
        g2 = 2.0 / bt
        Ie = float(np.sum(w_nd * Bt / x_nd ** 2) / np.pi)
        X = 0.5 * g2 * norm_n * Ie
        eta_n = 2.0 * X / (1.0 + X)
        iy = (x_nd ** (-0.5 * eta_n)) * Bt
        ci = np.maximum(np.cumsum(w_nd * iy) - 0.5 * w_nd * iy, 0.0)
        sh = 0.5 * (2.0 - eta_n) * g2 * (0.5 * norm_n) * (x_nd ** (-(1.0 - 0.5 * eta_n))) * ci
        Z0_n = 1.0 / (1.0 + float(np.sum(w_nd * sh / x_nd ** 2) / np.pi))
        rn = sh / (x_nd ** 2 + sh ** 2)
        if abs(eta_n - eta) + abs(Z0_n - Z0) < 1e-12:
            return eta_n, g2, Z0_n
        eta, Z0, rhoc = 0.5 * (eta + eta_n), 0.5 * (Z0 + Z0_n), 0.5 * (rhoc + rn)
    return eta, g2, Z0


def physical_bkar_coupling(g2_star, Z0, eps0=0.25):
    loop_4d = (g2_star * (Z0 ** 2)) / (16.0 * np.pi ** 2)
    C_gn = (1.0 + M_SLICE ** (-1.0)) / (1.0 - M_SLICE ** (-1.0))
    return loop_4d * C_gn * (1.0 / (1.0 - eps0)) * 2.0


FP_DEFS = [
    ("Pure GR", 0, 0.0, 0, PALETTE["navy"], "o"),
    (r"$SU(5)$", 34, 24.0, 24, PALETTE["amber"], "s"),
    (r"SM+$U(1)_D$", 4, 22.5, 13, PALETTE["teal"], "*"),
]

fp_bkar = []
for lbl, Ns, Nf, Nv, col, mk in FP_DEFS:
    e_v, g2_v, z0_v = get_exact_fp(Ns, Nf, Nv)
    geff = physical_bkar_coupling(g2_v, z0_v)
    sbkar = float(S_bkar_exact(np.array([geff]))[0])
    fp_bkar.append((lbl, geff, sbkar, col, mk))

# =============================================================================
# Panel (b) Data: Exponential Unimodular SL(4,R)/SO(4) vs. Linear Split
# (Exact calculations from Track 27, identical RNG seed)
# =============================================================================
rng = np.random.default_rng(20261223)


def sample_sym0_4x4(n_samples: int, sigma: float = 1.0):
    A = rng.normal(0.0, sigma / np.sqrt(4.0), size=(n_samples, 4, 4))
    H = 0.5 * (A + np.swapaxes(A, 1, 2))
    tr = np.trace(H, axis1=1, axis2=2) / 4.0
    H -= tr[:, None, None] * np.eye(4)[None, :, :]
    return H


H_mc = sample_sym0_4x4(1, sigma=1.0)[0]
dH_mc = sample_sym0_4x4(1, sigma=1.0)[0]
H_mc = H_mc / np.linalg.norm(H_mc, 2) * 0.85
dH_mc = dH_mc / np.linalg.norm(dH_mc, 2)

m_vals = np.arange(0, 15)
n_vals = m_vals + 2
norm_exp_mc = np.empty(len(m_vals))
norm_exp_bound = np.empty(len(m_vals))
norm_lin_split = np.empty(len(m_vals))
ad_term = dH_mc.copy()
pow_term = dH_mc.copy()
fact = 1.0
for idx, m in enumerate(m_vals):
    fact *= (m + 1)
    if m > 0:
        ad_term = H_mc @ ad_term - ad_term @ H_mc
        pow_term = (-H_mc) @ pow_term
    norm_exp_mc[idx] = np.linalg.norm(ad_term, 2) / fact
    norm_exp_bound[idx] = ((2.0 * 0.85) ** m) / fact
    norm_lin_split[idx] = np.linalg.norm(pow_term, 2)

suppression_n14 = float(norm_lin_split[12] / norm_exp_mc[12])

N_mc = 40000
H_batch = sample_sym0_4x4(N_mc, sigma=1.0)
kappa_scan = np.linspace(0.05, 1.80, 36)
lin_singular_frac = np.empty_like(kappa_scan)
for i, kap in enumerate(kappa_scan):
    G_lin = np.eye(4)[None, :, :] + kap * H_batch
    eigs_lin = np.linalg.eigvalsh(G_lin)
    lin_singular_frac[i] = float(np.mean(np.min(eigs_lin, axis=1) <= 0.0))

sing_k1 = float(lin_singular_frac[np.argmin(np.abs(kappa_scan - 1.0))] * 100.0)
sing_k18 = float(lin_singular_frac[-1] * 100.0)

# =============================================================================
# Panels (c) & (d) Data: Exact Kotecký-Preiss & OS4 Cluster Decay (Track 27)
# =============================================================================
V_kp = np.arange(1, 80, dtype=np.float64)
log_cayley = (V_kp - 2.0) * np.log(V_kp) - np.array([math.lgamma(int(v) + 1) for v in V_kp])
cayley_coeff = np.exp(log_cayley)


def U_cayley(x: float) -> float:
    return float(np.sum(cayley_coeff * (x ** V_kp)))


def kotecky_preiss_ratio(g_eff: float) -> float:
    a_max = np.log(1.0 / (np.e * g_eff)) - 1e-6
    if a_max <= 1e-4:
        return float(np.inf)
    a_grid = np.linspace(max(1e-3, 0.05 * a_max), a_max, 300)
    vals = np.array([U_cayley(g_eff * np.exp(a0)) / a0 for a0 in a_grid])
    return float(np.min(vals))


g_kp_scan = np.linspace(0.002, 0.25, 400)
kp_vals = np.array([kotecky_preiss_ratio(float(g)) for g in g_kp_scan])
finite_mask = np.isfinite(kp_vals)
g_kp_crit = float(g_kp_scan[finite_mask][np.argmin(np.abs(kp_vals[finite_mask] - 1.0))])

fp_kp = []
for lbl, geff, _, col, mk in fp_bkar:
    k_val = kotecky_preiss_ratio(geff)
    fp_kp.append((lbl, geff, k_val, col, mk))

d_sep = np.linspace(0.0, 12.0, 200)
os4_free = np.exp(-d_sep)
os4_curves = [(lbl, k_val, np.exp(-d_sep) / (1.0 - k_val), col) for lbl, _, k_val, col, _ in fp_kp]

print(
    f"Fig 6 check: suppression(n=14)={suppression_n14:.2e} | lin sing={sing_k1:.1f}%--{sing_k18:.1f}% | "
    f"g_KP_crit={g_kp_crit:.4f} | K_KP={[round(x[2], 3) for x in fp_kp]}"
)

# =============================================================================
# Build 2x2 Master Figure 6
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
fig.subplots_adjust(left=0.095, right=0.985, top=0.93, bottom=0.095, wspace=0.33, hspace=0.44)
ax1, ax2, ax3, ax4 = axes.ravel()

# --- Panel (a): Multi-Scale BKAR Convergence Disk ---
ax1.axvspan(0.0, G_CRIT, color=PALETTE["sage"], alpha=0.12)
ax1.axvline(G_CRIT, color=PALETTE["sage"], ls="--", lw=1.25)

ax1.semilogy(g_grid, S_bkar_vals, color=PALETTE["navy"], lw=1.9, label="BKAR trees")
ax1.semilogy(g_grid, S_bkar_maj, color=PALETTE["sage"], ls=":", lw=1.35, label=r"$eg/(1-eg)$")
ax1.semilogy(g_grid, S_feyn_6, color=PALETTE["amber"], ls="-.", lw=1.35, label=r"Feynman ($V\leq 6$)")
ax1.semilogy(g_grid, S_feyn_10, color=PALETTE["crimson"], ls="--", lw=1.25, label=r"Feynman ($V\leq 10$)")

for lbl, geff, sbkar, col, mk in fp_bkar:
    ms = 7.0 if mk == "*" else 4.8
    ax1.semilogy(
        geff, sbkar, marker=mk, color=col, markersize=ms,
        markeredgecolor="white", markeredgewidth=0.45,
        linestyle="None", label=rf"{lbl} ({geff:.3f})", zorder=7,
    )

ax1.set_xlim(0.0, 0.405)
ax1.set_ylim(1e-3, 1e6)
ax1.set_xlabel(r"Effective coupling $g_{\mathrm{eff}}$ (with $C_{\mathrm{GN}}$)")
ax1.set_ylabel("Expansion sum magnitude")
panel_label(ax1, "a", "Multi-scale BKAR disk", x=-0.16, y=1.06)
style_axes(ax1, minor_x=True)

ax1.legend(loc="upper left", fontsize=5.9, ncol=2, columnspacing=0.55, handlelength=1.35, handletextpad=0.3, borderpad=0.24)
clean_tag(
    ax1, 0.88, 0.06,
    r"$g_{\mathrm{eff}} < 1/e = 0.368$" + "\nOS slices (Thm. 3(iii))",
    color=PALETTE["sage"], ha="right", va="bottom", fontsize=6.2, bold=True, bg=True,
)

# --- Panel (b): Exponential Unimodular g = e^{kappa h} vs. Linear Split ---
ax2.semilogy(n_vals, norm_lin_split, "s--", color=PALETTE["crimson"], lw=1.55, ms=3.5,
             label=r"Linear $g=I+\kappa h$")
ax2.semilogy(n_vals, norm_exp_bound, ":", color=PALETTE["sage"], lw=1.45,
             label=r"Bound $(2\kappa\|h\|)^{n-2}/(n-1)!$")
ax2.semilogy(n_vals, norm_exp_mc, "o-", color=PALETTE["navy"], lw=1.75, ms=3.7,
             label=r"Unimodular $g=e^{\kappa h}$")

ax2.set_xlim(1.6, 16.4)
ax2.set_ylim(1e-10, 4e2)
ax2.set_xticks([2, 6, 10, 14])
ax2.set_xlabel(r"Graviton vertex order $n$")
ax2.set_ylabel(r"Vertex norm $\|V_n\|_{\mathrm{op}}$")
panel_label(ax2, "b", r"Unimodular $g = e^{\kappa h}$ tower", x=-0.16, y=1.06)
style_axes(ax2)

ax2.legend(loc="upper right", fontsize=5.9, borderpad=0.24, handlelength=1.35, framealpha=0.95)
clean_tag(
    ax2, 0.97, 0.49,
    rf"$n=14$: ${suppression_n14/1e7:.1f}\times 10^7\times$" + "\nsuppression (Thm. 3(ii))",
    color=PALETTE["navy"], ha="right", va="center", fontsize=6.1, bold=True, bg=True,
)

# Crisp inset placed in completely empty lower-left quadrant (zero curve overlap!)
ax2_ins = ax2.inset_axes([0.15, 0.12, 0.34, 0.28])
ax2_ins.patch.set_facecolor("white")
ax2_ins.patch.set_alpha(0.96)
ax2_ins.plot(kappa_scan, lin_singular_frac * 100.0, "-", color=PALETTE["crimson"], lw=1.45)
ax2_ins.plot(kappa_scan, np.zeros_like(kappa_scan), "-", color=PALETTE["navy"], lw=1.55)
ax2_ins.set_xlim(0.05, 1.80)
ax2_ins.set_ylim(-6, 108)
ax2_ins.set_xticks([0.5, 1.0, 1.5])
ax2_ins.set_yticks([0, 50, 100])
ax2_ins.set_xlabel(r"$\kappa$", fontsize=6.0, labelpad=0.4)
ax2_ins.set_ylabel(r"$\det g \leq 0$ (%)", fontsize=5.8, labelpad=0.4)
ax2_ins.tick_params(labelsize=5.6, length=2.0, pad=1.1)
style_axes(ax2_ins)
ax2_ins.grid(True, alpha=0.35)
ax2_ins.text(0.05, 0.92, "Linear\n(42–95%)", transform=ax2_ins.transAxes,
             fontsize=5.3, color=PALETTE["crimson"], ha="left", va="top", fontweight="semibold")
ax2_ins.text(0.95, 0.14, r"$e^{\kappa h}$: 0%", transform=ax2_ins.transAxes,
             fontsize=5.4, color=PALETTE["navy"], ha="right", va="bottom", fontweight="semibold")

# --- Panel (c): Exact Kotecký-Preiss Convergence Curve ---
ax3.axvspan(0.0, g_kp_crit, color=PALETTE["sage"], alpha=0.12)
ax3.axvline(g_kp_crit, color=PALETTE["sage"], ls="--", lw=1.2)
ax3.axhline(1.0, color=PALETTE["slate"], ls=":", lw=1.05)

mask_kp = kp_vals < 4.5
ax3.plot(g_kp_scan[mask_kp], kp_vals[mask_kp], color=PALETTE["navy"], lw=1.9,
         label=r"$\mathcal{K}_{\mathrm{KP}}(g_{\mathrm{eff}})$")

for lbl, geff, kval, col, mk in fp_kp:
    ms = 7.2 if mk == "*" else 5.0
    ax3.plot(
        geff, kval, marker=mk, color=col, markersize=ms,
        markeredgecolor="white", markeredgewidth=0.45,
        linestyle="None", label=rf"{lbl} ({kval:.3f})", zorder=7,
    )

ax3.set_xlim(0.0, 0.245)
ax3.set_ylim(0.0, 2.0)
ax3.set_xlabel(r"Effective coupling $g_{\mathrm{eff}}$")
ax3.set_ylabel(r"Kotecký–Preiss ratio $\mathcal{K}_{\mathrm{KP}}$")
panel_label(ax3, "c", "Kotecký–Preiss convergence", x=-0.16, y=1.06)
style_axes(ax3, minor_x=True, minor_y=True)

ax3.legend(loc="upper left", fontsize=6.3, borderpad=0.26, handlelength=1.45)
clean_tag(
    ax3, 0.89, 0.06,
    rf"$g_{{\mathrm{{KP}}}} = {g_kp_crit:.3f}$" + "\n" + r"$\mathcal{K}_{\mathrm{KP}} < 1 \Rightarrow V\to\infty$" + "\n(Thm. 3(iii))",
    color=PALETTE["sage"], ha="right", va="bottom", fontsize=6.1, bold=True, bg=True,
)

# --- Panel (d): Infinite-Volume OS4 Exponential Cluster Decay ---
ax4.semilogy(d_sep, os4_free, color=PALETTE["slate"], ls=":", lw=1.15, label=r"Free $e^{-M_* d}$")
ls_map = [("-", 1.75), ("-.", 1.5), ("--", 1.75)]
for (lbl, kval, curve, col), (ls, lw) in zip(os4_curves, ls_map):
    ax4.semilogy(d_sep, curve, color=col, ls=ls, lw=lw, label=rf"{lbl} ($\mathcal{{K}}={kval:.3f}$)")

ax4.set_xlim(0.0, 12.0)
ax4.set_ylim(3e-6, 4.0)
ax4.set_xlabel(r"Euclidean separation $d = M_* |x - y|$")
ax4.set_ylabel(r"Cluster bound $\sum \mathcal{K}_{\mathrm{KP}}^n e^{-M_* d}$")
panel_label(ax4, "d", "OS4 exponential cluster decay", x=-0.16, y=1.06)
style_axes(ax4, minor_x=True)

ax4.legend(loc="upper right", fontsize=6.2, borderpad=0.26, handlelength=1.55)
clean_tag(
    ax4, 0.05, 0.08,
    r"$|S_2^{\mathrm{conn}}(d)| \leq \frac{e^{-M_* d}}{1 - \mathcal{K}_{\mathrm{KP}}}$" + "\n" + r"Infinite-volume OS4 (Thm. 3(iii))",
    color=PALETTE["ink"], ha="left", va="bottom", fontsize=6.3, bg=True,
)

save_master_fig(fig, "fig06_constructive_bkar_unimodular")
