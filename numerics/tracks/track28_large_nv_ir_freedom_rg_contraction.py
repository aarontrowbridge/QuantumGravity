#!/usr/bin/env python3
"""
Track 28: Large-N_v Gawedzki-Kupiainen Weak-Coupling Herglotz Limit,
          Infinite-Dimensional Irrelevant-Operator RG Contraction, and
          40-Scale IR-to-UV RG Trajectory (4D Herglotz Gravity vs. 4D Yang-Mills)
=================================================================================
Numerically computes and verifies three constructive-QFT results for
"Causal Spectral Closures for Quantum Gravity":
  1. Panel (a) -- Large-N_v Gawedzki-Kupiainen Weak-Coupling Herglotz Limit (N_v = 0..200):
     - Exact Theorem 3.8 / Track 13-14 4D spin-2 fixed-point scaling with N_v gauge bosons
       (N_s = N_f = 0 pure gauge-coupled gravity):
         g_*(N_v)     = g_*(0) / (1 + (4/21) N_v),   g_*(0) = sqrt(0.9354) = 0.96716
         eta_2*(N_v)  = 2 X(N_v) / (1 + X(N_v)) in (0, 2),  X(N_v) = X(0) / (1 + (4/21) N_v)
                        with eta_2*(0) = 0.17553 (self-consistent Track 13/26 pure-GR value;
                        1-loop parameter-free 21/115 = 0.18261).
     - Exact Track 26 BKAR multi-scale effective coupling:
         g_eff(N_v) = (g_*(N_v)^2 * Z_0(N_v)^2) / (16 pi^2) * 2 * C_GN * (4/3),
         C_GN = 3.0, Z_0(N_v) = 1 - eta_2*(N_v)/4, giving g_eff(0) = 0.043320.
     - Exact Track 27 Cayley-tree Kotecky-Preiss ratio:
         K_KP(N_v) = min_{a_0 > 0} U(g_eff(N_v) * exp(a_0)) / a_0,
         giving K_KP(0) = 0.125375 < 1 and K_KP(N_v) = O(1 / N_v^2) -> 0.
     - Infinite-dimensional irrelevant-operator one-step RG contraction constant (M = 2):
         L_irr(N_v) = M^{-2} + C_NL * g_*(N_v) = 0.25 + 1.0 * g_*(N_v),
         crossing strictly below 1 at N_{v,crit} = 2 and approaching 0.25 as N_v -> infty.
  2. Panel (b) -- Exact 40-Scale IR-to-UV RG Trajectory (j = -20..+20, k_j = 2^j M_*):
     - 4D Herglotz Gravity (Pure GR N_v = 0 & Large-N_v = 50):
         g(k) = g_* (k/M_*)^2 / (1 + (k/M_*)^2),
         exponentially free in the IR (g_j <= g_* 2^{2j} -> 0, total IR sum <= (4/3) g_*;
         Theorem 3.36) and smoothly approaching g_* inside K_KP < 1 in the UV.
     - 4D SU(3) Yang-Mills comparison:
         alpha_s(k) = 1 / (b_0 ln(k^2 / Lambda_QCD^2)), b_0 = 11 / (4 pi),
         asymptotically free in the UV but blowing up to +infty at the IR confinement
         Landau pole k -> Lambda_QCD.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NUMERICS_DIR = REPO_ROOT / "numerics"
TRACKS_DIR = NUMERICS_DIR / "tracks"
PREVIEW_DIR = NUMERICS_DIR / "preview"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = str(PREVIEW_DIR)
FIG_DIR = str(PREVIEW_DIR)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# =============================================================================
# 1. Exact Cayley-Tree Kotecky-Preiss Solver (matching Track 27, numpy only)
# =============================================================================
V_KP = np.arange(1, 100, dtype=np.float64)
LOG_FACT = np.array([np.sum(np.log(np.arange(1, int(v) + 1, dtype=np.float64))) for v in V_KP])
CAYLEY_COEFF = np.exp((V_KP - 2.0) * np.log(V_KP) - LOG_FACT)


def U_cayley(x):
    """Exact Cayley-tree generating function sum_{V=1}^infty (V^{V-2}/V!) x^V for x <= 1/e."""
    return float(np.sum(CAYLEY_COEFF * (x ** V_KP)))


def kotecky_preiss_ratio(g_eff):
    """
    Exact Kotecky-Preiss ratio:
      K_KP(g_eff) = min_{a_0 > 0, g_eff * exp(a_0) <= 1/e} U(g_eff * exp(a_0)) / a_0
    Optimized via coarse grid + golden-section refinement (numpy only).
    """
    a_max = np.log(1.0 / (np.e * g_eff)) - 1e-6
    if a_max <= 1e-4:
        return np.inf, np.nan
    a_grid = np.linspace(1e-3, a_max, 600)
    vals = np.array([U_cayley(g_eff * np.exp(a0)) / a0 for a0 in a_grid])
    idx = int(np.argmin(vals))
    lo = a_grid[max(0, idx - 2)]
    hi = a_grid[min(len(a_grid) - 1, idx + 2)]
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(45):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if U_cayley(g_eff * np.exp(c)) / c < U_cayley(g_eff * np.exp(d)) / d:
            hi = d
        else:
            lo = c
    a_opt = 0.5 * (lo + hi)
    return U_cayley(g_eff * np.exp(a_opt)) / a_opt, a_opt


# =============================================================================
# 2. Panel (a): Large-N_v Gawedzki-Kupiainen Weak-Coupling Herglotz Limit
# =============================================================================
G2_PURE_GR = 0.9354                    # Track 13/26 self-consistent pure 4D GR g_*^2(0)
G_STAR_0 = float(np.sqrt(G2_PURE_GR))  # 0.96716079...
ETA_1LOOP_0 = 21.0 / 115.0             # 0.18260870... (Theorem 3.8 / 't Hooft-Veltman + Reuter)
ETA_SC_0 = 0.17553                     # Track 13/26 self-consistent pure 4D GR eta_2^*(0)
X_SC_0 = ETA_SC_0 / (2.0 - ETA_SC_0)   # Self-consistent dressing parameter at N_v = 0

M_RG = 2.0                             # Geometric scale ratio M = 2
M_INV2 = M_RG ** (-2)                  # 0.25
C_NL = 1.0                             # One-step nonlinear RG constant
C_GN = 3.0                             # Track 26 Gallavotti-Nicolo factor (1 + 2^-1)/(1 - 2^-1)
TOWER_FAC = 4.0 / 3.0                  # Track 26 small-field vertex tower 1/(1 - eps_0), eps_0 = 0.25
POL_FAC = 2.0                          # 2 physical helicity-+/-2 graviton polarizations

Nv_arr = np.arange(0, 201, dtype=np.float64)
scale_denom = 1.0 + (4.0 / 21.0) * Nv_arr

g_star_arr = G_STAR_0 / scale_denom
# Self-consistent anomalous dimension strictly inside open Herglotz window (0, 2):
# eta_2*(N_v) = 2 X(N_v) / (1 + X(N_v)), matching eta_2*(0) = 0.17553 and ~ (21/115)/(1 + (4/21) N_v)
X_nv = X_SC_0 / scale_denom
eta2_arr = (2.0 * X_nv) / (1.0 + X_nv)
Z0_arr = 1.0 - 0.25 * eta2_arr

# Exact Track 26 physical_bkar_coupling formula:
g_eff_arr = (g_star_arr ** 2 * Z0_arr ** 2) / (16.0 * np.pi ** 2) * POL_FAC * C_GN * TOWER_FAC

# Exact Track 27 Cayley-tree Kotecky-Preiss ratio across all N_v = 0..200:
K_kp_arr = np.zeros_like(Nv_arr)
a_opt_arr = np.zeros_like(Nv_arr)
for i, ge in enumerate(g_eff_arr):
    K_kp_arr[i], a_opt_arr[i] = kotecky_preiss_ratio(float(ge))

# Infinite-dimensional irrelevant-operator one-step RG contraction constant:
L_irr_arr = M_INV2 + C_NL * g_star_arr

# Exact critical N_v where L_irr crosses below 1:
Nv_crit_cont = (21.0 / 4.0) * (C_NL * G_STAR_0 / (1.0 - M_INV2) - 1.0)
Nv_crit_int = int(Nv_arr[np.where(L_irr_arr < 1.0)[0][0]])

# Verify core assertions:
assert abs(g_eff_arr[0] - 0.04332) < 1e-5, f"Expected g_eff(0) ~ 0.04332, got {g_eff_arr[0]}"
assert abs(K_kp_arr[0] - 0.1254) < 1e-4, f"Expected K_KP(0) ~ 0.1254, got {K_kp_arr[0]}"
assert Nv_crit_int == 2, f"Expected N_v,crit = 2, got {Nv_crit_int}"
assert np.all((eta2_arr > 0.0) & (eta2_arr < 2.0)), "eta_2* exited open Herglotz window (0, 2)!"
assert np.all(K_kp_arr < 1.0), "K_KP exceeded 1!"

# =============================================================================
# 3. Panel (b): Exact 40-Scale IR-to-UV RG Trajectory (j = -20..+20, k_j = 2^j M_*)
# =============================================================================
j_int = np.arange(-20, 21, dtype=np.float64)
j_fine = np.linspace(-20.0, 20.0, 1200)
k_ratio_int = 2.0 ** j_int
k_ratio_fine = 2.0 ** j_fine

# 4D Herglotz Gravity running coupling: g(k) = g_* (k/M_*)^2 / (1 + (k/M_*)^2)
g_gr_int = G_STAR_0 * (k_ratio_int ** 2) / (1.0 + k_ratio_int ** 2)
g_gr_fine = G_STAR_0 * (k_ratio_fine ** 2) / (1.0 + k_ratio_fine ** 2)

G_STAR_50 = float(g_star_arr[50])
g_nv50_int = G_STAR_50 * (k_ratio_int ** 2) / (1.0 + k_ratio_int ** 2)
g_nv50_fine = G_STAR_50 * (k_ratio_fine ** 2) / (1.0 + k_ratio_fine ** 2)

# Exact Theorem 3.36 IR asymptotic-freedom geometric sum verification (j <= 0):
ir_mask = j_int <= 0.0
ir_sum_gr_exact = float(np.sum(g_gr_int[ir_mask]))
ir_sum_gr_bound = (4.0 / 3.0) * G_STAR_0
ir_sum_nv50_exact = float(np.sum(g_nv50_int[ir_mask]))
ir_sum_nv50_bound = (4.0 / 3.0) * G_STAR_50

# Also verify exact geometric series sum_{n=0}^{infty} g_* 2^{-2n} == (4/3) g_*
n_geo = np.arange(0, 200, dtype=np.float64)
assert abs(np.sum(G_STAR_0 * (2.0 ** (-2.0 * n_geo))) - ir_sum_gr_bound) < 1e-12
assert ir_sum_gr_exact < ir_sum_gr_bound
assert ir_sum_nv50_exact < ir_sum_nv50_bound

# 4D SU(3) Yang-Mills running coupling: alpha_s(k) = 1 / (b_0 * ln(k^2 / Lambda_QCD^2))
# Place IR confinement / Landau pole at Lambda_QCD = 2^{-6} M_* (j_pole = -6),
# giving physical alpha_s(M_*) = 0.137 and UV alpha_s(2^{20} M_*) = 0.0317.
B0_SU3 = 11.0 / (4.0 * np.pi)
J_POLE_QCD = -6.0
LAMBDA_QCD_RATIO = 2.0 ** J_POLE_QCD

j_ym_fine = np.linspace(J_POLE_QCD + 0.035, 20.0, 900)
k_ym_fine = 2.0 ** j_ym_fine
alpha_s_fine = 1.0 / (B0_SU3 * np.log((k_ym_fine / LAMBDA_QCD_RATIO) ** 2))

j_ym_int = j_int[j_int > J_POLE_QCD]
k_ym_int = 2.0 ** j_ym_int
alpha_s_int = 1.0 / (B0_SU3 * np.log((k_ym_int / LAMBDA_QCD_RATIO) ** 2))

# =============================================================================
# 4. Print Comprehensive Audit Summary
# =============================================================================
print("=" * 102)
print("TRACK 28: LARGE-N_v GAWEDZKI-KUPIAINEN WEAK-COUPLING HERGLOTZ LIMIT & 40-SCALE IR-TO-UV RG")
print("=" * 102)
print(f"[1] Large-N_v Weak-Coupling Herglotz Limit (N_v = 0..200, N_s = N_f = 0, M = 2, C_NL = 1.0):")
print(f"    Pure 4D GR baseline: g_*(0) = sqrt(0.9354) = {G_STAR_0:.5f}, "
      f"eta_2*(0) = {ETA_SC_0:.5f} (1-loop 21/115 = {ETA_1LOOP_0:.5f})")
print(f"    Irrelevant-operator contraction threshold L_irr(N_v) < 1:")
print(f"      Continuous crossing: N_v = {Nv_crit_cont:.4f}  =>  Exact integer threshold: N_{{v,crit}} = {Nv_crit_int}")
print(f"      Asymptotic floor:    lim_{{N_v->inf}} L_irr(N_v) = M^{{-2}} = {M_INV2:.4f}")
print("-" * 102)
print(f"  {'N_v':>4s} | {'g_*(N_v)':>9s} | {'eta_2*(N_v)':>11s} | {'Z_0(N_v)':>8s} | "
      f"{'g_eff(N_v)':>11s} | {'K_KP(N_v)':>11s} | {'L_irr(N_v)':>10s} | Status")
print("-" * 102)
for nv_i in [0, 1, 2, 13, 50, 200]:
    status = "CONTRACTION + KP!" if L_irr_arr[nv_i] < 1.0 else "KP < 1 (L_irr > 1)"
    print(f"  {nv_i:4d} | {g_star_arr[nv_i]:9.5f} | {eta2_arr[nv_i]:11.5f} | {Z0_arr[nv_i]:8.5f} | "
          f"{g_eff_arr[nv_i]:11.5e} | {K_kp_arr[nv_i]:11.5e} | {L_irr_arr[nv_i]:10.5f} | {status}")
print("-" * 102)
print(f"[2] Exact 40-Scale IR-to-UV RG Trajectory (j = -20..+20, k_j = 2^j M_*):")
print(f"    4D Herglotz GR (N_v = 0):")
print(f"      IR j=-20: g = {g_gr_int[0]:.3e} | j=0: g = {g_gr_int[20]:.5f} | UV j=+20: g = {g_gr_int[-1]:.5f}")
print(f"      Total IR sum (j <= 0): exact = {ir_sum_gr_exact:.5f} < Thm 3.36 bound (4/3)g_* = {ir_sum_gr_bound:.5f}")
print(f"    4D Herglotz Large-N_v (N_v = 50):")
print(f"      IR j=-20: g = {g_nv50_int[0]:.3e} | j=0: g = {g_nv50_int[20]:.5f} | UV j=+20: g = {g_nv50_int[-1]:.5f}")
print(f"      Total IR sum (j <= 0): exact = {ir_sum_nv50_exact:.5f} < Thm 3.36 bound (4/3)g_* = {ir_sum_nv50_bound:.5f}")
print(f"    4D SU(3) Yang-Mills (b_0 = 11/(4 pi) = {B0_SU3:.5f}, Lambda_QCD = 2^{{{int(J_POLE_QCD)}}} M_*):")
print(f"      IR j=-5:  alpha_s = {alpha_s_int[0]:.4f} (diverges to +inf as j -> {int(J_POLE_QCD)}^+!)")
print(f"      j=0:      alpha_s = {alpha_s_int[j_ym_int == 0][0]:.4f} | UV j=+20: alpha_s = {alpha_s_int[-1]:.4f}")
print("=" * 102)

# =============================================================================
# 5. Publication-Grade 2-Panel Figure (ZERO overlapping text/labels/curves!)
# =============================================================================
plt.rcParams.update({
    "font.size": 9.2,
    "axes.titlesize": 10.1,
    "axes.labelsize": 9.2,
    "legend.fontsize": 6.9,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.15), dpi=220)

# -----------------------------------------------------------------------------
# Panel (a): Large-N_v Gawedzki-Kupiainen Weak-Coupling Herglotz Limit
# -----------------------------------------------------------------------------
ax1.set_xscale("symlog", linthresh=2.0, linscale=0.65)
ax1.set_yscale("log")

# Contraction & Kotecky-Preiss region (< 1)
ax1.axhspan(3e-5, 1.0, color="#2ecc71", alpha=0.075, zorder=0)
ax1.axhline(1.0, color="#1e8449", ls="--", lw=1.6, zorder=2)
ax1.axhline(M_INV2, color="#5d6d7e", ls=":", lw=1.35, zorder=2)

# Plot all 4 exact curves
ax1.plot(Nv_arr, L_irr_arr, "-", color="#c0392b", lw=2.4, zorder=5,
         label=r"Irrelevant RG contraction $L_{\mathrm{irr}}(N_v) = M^{-2} + C_{\mathrm{NL}} g_*(N_v)$")
ax1.plot(Nv_arr, g_star_arr, "-", color="#1f4e79", lw=2.3, zorder=5,
         label=r"UV coupling $g_*(N_v) = g_*(0)/(1 + \frac{4}{21} N_v) = \mathcal{O}(1/N_v)$")
ax1.plot(Nv_arr, eta2_arr, "--", color="#d35400", lw=2.1, zorder=4,
         label=r"Anomalous dim. $\eta_2^*(N_v) \in (0, 2)$ (open Herglotz window)")
ax1.plot(Nv_arr, K_kp_arr, "-.", color="#1e8449", lw=2.3, zorder=5,
         label="Kotecký\u2013Preiss ratio " r"$\mathcal{K}_{\mathrm{KP}}(N_v) = \min_{a_0} U(g_{\mathrm{eff}} e^{a_0})/a_0$")

# Vertical reference guides for N_v = 0, N_{v,crit} = 2, and SM+Dark U(1)_D (N_v = 13)
ax1.axvline(Nv_crit_int, color="#c0392b", ls=":", lw=1.15, alpha=0.72, zorder=1)
ax1.axvline(13.0, color="#6c3483", ls=":", lw=1.15, alpha=0.72, zorder=1)

# Highlight benchmark points at N_v = 0 (Pure 4D GR), N_v = 2 (contraction crossing), N_v = 13 (SM+U(1)_D)
for nv_mark, mk, col_m, ms in [(0, "o", "#1f4e79", 6.2), (2, "D", "#c0392b", 6.0), (13, "*", "#6c3483", 9.5)]:
    ax1.plot(nv_mark, L_irr_arr[nv_mark], marker=mk, color=col_m, markersize=ms,
             markeredgecolor="black", markeredgewidth=0.65, linestyle="None", zorder=7)
    ax1.plot(nv_mark, g_star_arr[nv_mark], marker=mk, color=col_m, markersize=ms * 0.85,
             markeredgecolor="black", markeredgewidth=0.55, linestyle="None", zorder=7)
    ax1.plot(nv_mark, K_kp_arr[nv_mark], marker=mk, color=col_m, markersize=ms * 0.85,
             markeredgecolor="black", markeredgewidth=0.55, linestyle="None", zorder=7)

# Clean non-overlapping annotations in Panel (a)
ax1.text(205.0, 1.16, r"Contraction & KP threshold ($L_{\mathrm{irr}} < 1,\; \mathcal{K}_{\mathrm{KP}} < 1$)",
         ha="right", va="bottom", fontsize=7.0, color="#145a32", fontweight="bold")
ax1.text(205.0, 0.215, r"Asymptotic floor $M^{-2} = 0.25$ ($M = 2$)",
         ha="right", va="top", fontsize=6.9, color="#4a5568")

ax1.annotate(
    r"Pure 4D GR ($N_v = 0$)" "\n" r"$g_* = 0.967,\; \mathcal{K}_{\mathrm{KP}} = 0.125$",
    xy=(0.0, L_irr_arr[0]), xytext=(0.30, 2.55),
    ha="left", va="center", fontsize=6.6, color="#1f4e79",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef5fb", edgecolor="#1f4e79", alpha=0.95),
    arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.0, connectionstyle="arc3,rad=0.14"),
    zorder=8,
)

ax1.annotate(
    r"$N_{v,\mathrm{crit}} = 2$" "\n" r"$L_{\mathrm{irr}} = 0.950 < 1$",
    xy=(2.0, L_irr_arr[2]), xytext=(4.5, 2.30),
    ha="left", va="center", fontsize=6.6, color="#922b21",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#fdedec", edgecolor="#c0392b", alpha=0.95),
    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0, connectionstyle="arc3,rad=-0.15"),
    zorder=8,
)

ax1.annotate(
    r"SM + Dark $U(1)_D$ ($N_v = 13$)" "\n" r"$L_{\mathrm{irr}} = 0.528,\; \mathcal{K}_{\mathrm{KP}} = 0.0104$",
    xy=(13.0, L_irr_arr[13]), xytext=(26.0, 0.61),
    ha="left", va="center", fontsize=6.55, color="#512e5f",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5eef8", edgecolor="#6c3483", alpha=0.95),
    arrowprops=dict(arrowstyle="->", color="#6c3483", lw=1.0, connectionstyle="arc3,rad=-0.10"),
    zorder=8,
)

ax1.set_xlim(-0.12, 225.0)
ax1.set_ylim(3.5e-5, 4.6)
ax1.set_xticks([0, 1, 2, 5, 13, 50, 200])
ax1.set_xticklabels(["0", "1", "2", "5", "13", "50", "200"])
ax1.set_xlabel(r"Number of gauge bosons $N_v$ (pure gauge-coupled gravity, $N_s = N_f = 0$)")
ax1.set_ylabel(r"Fixed-point coupling, anomalous dim. & contraction norms")
ax1.set_title("(a) Large-$N_v$ Gawędzki\u2013Kupiainen Weak-Coupling Herglotz Limit")
ax1.grid(True, which="major", alpha=0.25)
leg1 = ax1.legend(loc="lower left", fontsize=6.55, framealpha=0.96)
leg1.set_zorder(10)

# -----------------------------------------------------------------------------
# Panel (b): Exact 40-Scale IR-to-UV RG Trajectory: Herglotz Gravity vs. 4D Yang-Mills
# -----------------------------------------------------------------------------
ax2.set_yscale("log")

# Shaded IR confinement / Landau-pole wall for 4D SU(3) Yang-Mills
ax2.axvspan(-20.8, J_POLE_QCD, color="#e74c3c", alpha=0.085, zorder=1)
ax2.axvline(J_POLE_QCD, color="#c0392b", ls=":", lw=1.5, zorder=2)
ax2.axvline(0.0, color="#7f8c8d", ls="--", lw=1.1, alpha=0.75, zorder=2)

# Plot 4D SU(3) Yang-Mills running coupling (Clay IR blowup!)
ax2.plot(j_ym_fine, alpha_s_fine, "--", color="#c0392b", lw=2.3, zorder=5,
         label="4D $SU(3)$ Yang\u2013Mills " r"$\alpha_s(k) = [b_0 \ln(k^2/\Lambda_{\mathrm{QCD}}^2)]^{-1}$ (IR blowup!)")
ax2.plot(j_ym_int[::2], alpha_s_int[::2], "^", color="#c0392b", markersize=4.6,
         markeredgecolor="black", markeredgewidth=0.45, linestyle="None", zorder=6)

# Plot 4D Herglotz Gravity: Pure GR (N_v = 0) and Large-N_v (N_v = 50)
ax2.plot(j_fine, g_gr_fine, "-", color="#1f4e79", lw=2.4, zorder=5,
         label=r"4D Herglotz GR ($N_v = 0$): $g(k) = \frac{g_* (k/M_*)^2}{1+(k/M_*)^2}$ ($g_* = 0.967$, $\mathcal{K}_{\mathrm{KP}} = 0.125$)")
ax2.plot(j_int[::2], g_gr_int[::2], "o", color="#1f4e79", markersize=4.4,
         markeredgecolor="black", markeredgewidth=0.45, linestyle="None", zorder=6)

ax2.plot(j_fine, g_nv50_fine, "-", color="#1e8449", lw=2.3, zorder=5,
         label=r"4D Herglotz Large-$N_v$ ($N_v = 50$): $g_* = 0.092$, $L_{\mathrm{irr}} = 0.342 < 1$")
ax2.plot(j_int[::2], g_nv50_int[::2], "s", color="#1e8449", markersize=4.2,
         markeredgecolor="black", markeredgewidth=0.45, linestyle="None", zorder=6)

# Clean zone labels & annotations in Panel (b)
ax2.text(-13.4, 15.0, "4D Yang\u2013Mills\nIR Confinement /\nLandau Pole\n" r"($k \leq \Lambda_{\mathrm{QCD}}$)",
         ha="center", va="top", fontsize=6.9, color="#922b21", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.28", facecolor="#fdedec", edgecolor="#c0392b", alpha=0.93),
         zorder=8)

ax2.text(0.55, 11.0, r"$k = M_*$" "\n" r"IR $\leftarrow \;\; \rightarrow$ UV",
         ha="left", va="top", fontsize=6.9, color="#4a5568")

ax2.annotate(
    "Exact IR asymptotic freedom (Thm. 4.4):\n"
    r"$g_j \leq g_* 2^{2j} \to 0,\;\;\Sigma_{j=0}^{\infty}\, g_* 2^{-2j} = \frac{4}{3} g_*$",
    xy=(-12.0, g_gr_int[8]), xytext=(-20.0, 2.2e-2),
    ha="left", va="center", fontsize=6.55, color="#1f4e79",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef5fb", edgecolor="#1f4e79", alpha=0.96),
    arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.05, connectionstyle="arc3,rad=0.14"),
    zorder=8,
)

# Upside-Down Duality callout box in the wide-open lower-right quadrant
ax2.text(
    0.975, 0.045,
    "Upside-Down Constructive Duality (40 Scales):\n"
    "• 4D Yang\u2013Mills: UV-free ($\\alpha_s \\sim 1/\\ln k$),\n"
    "  Clay-hard IR blowup at $k \\to \\Lambda_{\\mathrm{QCD}}$\n"
    "• 4D Herglotz Gravity: exponentially free in IR\n"
    f"  (IR sum: {ir_sum_gr_exact:.2f} GR / {ir_sum_nv50_exact:.3f} $N_v{{=}}50$ $< \\frac{{4}}{{3}} g_*$)\n"
    "• Smooth UV fixed point inside $\\mathcal{K}_{\\mathrm{KP}} < 1$\n"
    "  and GK contraction $L_{\\mathrm{irr}} < 1$ for $N_v \\geq 2$",
    transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.55,
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#fef9e7", edgecolor="#b7950b", alpha=0.96),
    zorder=8,
)

ax2.set_xlim(-20.8, 20.8)
ax2.set_ylim(2e-14, 35.0)
ax2.set_xticks([-20, -15, -10, -6, 0, 5, 10, 15, 20])
ax2.set_xlabel(r"Geometric RG scale index $j = \log_2(k / M_*)$ ($40$ octaves: $k_j = 2^j M_*$)")
ax2.set_ylabel(r"Dimensionless running coupling $g(k_j)$ or $\alpha_s(k_j)$")
ax2.set_title("(b) 40-Scale IR-to-UV RG Trajectory: 4D Herglotz Gravity vs. 4D Yang\u2013Mills")
ax2.grid(True, which="major", alpha=0.25)
leg2 = ax2.legend(loc="center right", bbox_to_anchor=(0.985, 0.54), fontsize=6.3, framealpha=0.96)
leg2.set_zorder(10)

plt.tight_layout(w_pad=2.0)
out_path = os.path.join(OUT_DIR, "large_nv_ir_freedom_rg_contraction.png")
fig_path = os.path.join(FIG_DIR, "large_nv_ir_freedom_rg_contraction.png")
plt.savefig(out_path, dpi=220)
plt.savefig(fig_path, dpi=220)
plt.close()
print(f"Saved figure to {out_path} and {fig_path}")
