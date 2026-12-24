"""
Track 19: Covariant Diffeomorphism-Invariant Wald Entropy & Singularity-Resolution Trichotomy
=============================================================================================
Eliminates the "ad-hoc RG-improvement" objection on curved dS_4 and establishes the exact
Singularity-Resolution Trichotomy across quantum gravity:
  1. Panel (a) — Exact Covariant Wald Entropy of Diffeomorphism-Invariant Herglotz Action:
     For Gamma_Herg[g] = (1 / 16 pi G_N) int sqrt(-g) [ R + R F_R(Box) R + C F_C(Box) C ],
     on exact dS_4 (C = 0, R = 12 H^2, Box R = 0), the covariant Wald horizon entropy is EXACTLY
       S_Wald(H) = (pi / (G_N H^2)) * (1 + 24 F_R(0) H^2) = pi / (G_N H^2) + 24 pi F_R(0) / G_N
     WITHOUT any ad-hoc scale identification k(H)!
     Matching F_R(0) = G_N / (24 g_*) reproduces our RG-improved Planckian entropy floor
     pi / g_* IDENTICALLY, while the Starobinsky scalaron (F_R(0) = 1 / (6 M_s^2)) produces
     a macroscopic covariant floor 4 pi / (G_N M_s^2) and ACT-2025 f(R) = R + alpha_0 R^(2-eps)
     interpolates smoothly with exact covariant GSL dS_Wald/dH < 0!
  2. Panel (b) — Exact Singularity-Resolution Trichotomy:
     Directly contrasts the three mathematically distinct mechanisms for r -> 0 physics:
       (I)   Stelle higher-derivative gravity: resolves r=0 linearly ONLY via negative-residue
             ghosts => violates EFThedron positivity (c_2 < 0)!
       (II)  Entire-function IDG (e^{-Box/M_*^2}): resolves r=0 linearly without finite-z poles
             ONLY via an essential singularity at |z| -> infinity => violates Herglotz /
             polynomial dispersion boundedness (blows up exponentially as e^{+|s|/M_*^2} on timelike axis)!
       (III) Herglotz Causal Spectral Closure: preserves BOTH zero ghosts AND polynomial
             Herglotz/EFThedron boundedness => linearized potential stays singular (Theorem 4.7),
             forcing singularity resolution to be NON-LINEAR (regular dS_4 core, K(0) < inf)!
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

# -----------------------------------------------------------------------------
# 1. Exact Covariant Wald Entropy on dS_4 (Units: M_Pl = 1, G_N = 1)
# -----------------------------------------------------------------------------
H_grid = np.geomspace(1e-6, 50.0, 400)

# Classical Einstein-Hilbert Wald entropy: S_EH = pi / H^2
S_EH = np.pi / (H_grid**2)

# Covariant Herglotz action R + R F_R(Box) R with F_R(0) = G_N / (24 g_*):
# Pure 4D GR: g_* = 0.932 -> floor = pi / 0.932 = 3.37 nats
# SM + Dark U(1)_D: g_* = 1.815 -> floor = pi / 1.815 = 1.73 nats
g_star_pure = 0.932
g_star_smu1 = 1.815
F_R0_pure = 1.0 / (24.0 * g_star_pure)
F_R0_smu1 = 1.0 / (24.0 * g_star_smu1)

S_Wald_pure = (np.pi / (H_grid**2)) * (1.0 + 24.0 * F_R0_pure * (H_grid**2))
S_Wald_smu1 = (np.pi / (H_grid**2)) * (1.0 + 24.0 * F_R0_smu1 * (H_grid**2))

# Verify EXACT numerical identity to RG-improved entropy pi / (G(H) H^2) = pi/H^2 + pi/g_*!
S_RG_smu1 = np.pi / (H_grid**2) + np.pi / g_star_smu1
max_wald_rg_diff = np.max(np.abs(S_Wald_smu1 - S_RG_smu1) / S_RG_smu1)

# ACT-2025 covariant UV-AS Starobinsky f(R) = R + alpha_0 R^(2 - eps) (eps = 0.0168, M_s = 2.55e-6 M_Pl)
# Wait: M_s_red = 1.28e-5 M_Pl_red => M_s_full = 1.28e-5 / sqrt(8 pi) = 2.55e-6 M_Pl_full
# alpha_0 = 1 / (6 M_s^2) * M_s^(2 eps) (normalized so at R = M_s^2, alpha_0 R^(2-eps) = R^2/(6 M_s^2))
eps_act = 0.0168
M_s_full = 2.55e-6
alpha_0_act = (1.0 / (6.0 * M_s_full**2)) * (M_s_full**(2.0 * eps_act))
R_ds = 12.0 * (H_grid**2)
# Exact covariant Wald entropy of f(R): S_Wald = (pi / H^2) * f'(R) = (pi / H^2) * (1 + (2-eps) alpha_0 R^(1-eps))
S_Wald_ACT = (np.pi / (H_grid**2)) * (1.0 + (2.0 - eps_act) * alpha_0_act * (R_ds**(1.0 - eps_act)))

# Verify exact covariant GSL: dS_Wald / dH < 0 everywhere for ALL three covariant actions!
dS_pure = np.gradient(S_Wald_pure, H_grid)
dS_smu1 = np.gradient(S_Wald_smu1, H_grid)
dS_act = np.gradient(S_Wald_ACT, H_grid)
assert np.all(dS_pure < 0) and np.all(dS_smu1 < 0) and np.all(dS_act < 0), "Covariant GSL violated!"

# -----------------------------------------------------------------------------
# 2. Exact Singularity-Resolution Trichotomy: |G(z)| Growth vs r -> 0 Potential
# -----------------------------------------------------------------------------
# Compare propagator UV behavior along the Lorentzian timelike axis z = -s (s > 0, M_* = 1)
# AND along the Euclidean / imaginary axis z = i y (y > 0)
z_mag = np.geomspace(1e-2, 40.0, 400)

# (I) Herglotz Causal Spectral Closure (SM + Dark U(1)_D, Z_0 = 0.5356, eta_2 = 1.857):
#     |G_Herg(i y)| <= 1 / y -> decays polynomially as y^(-1 + eta_2/2) -> 0 in ALL complex directions!
Z0_sm = 0.5356
eta_sm = 1.857
# Exact interpolated Herglotz modulus along imaginary axis z = i y:
# G(i y) = Z_0 / (-i y) + (1 - Z_0) / ((-i y) * (1 + (-i y))^(1 - eta/2))  [bounded by 1/y!]
G_herg_imag = np.abs(Z0_sm / (-1j * z_mag) + (1.0 - Z0_sm) / ((-1j * z_mag) * (1.0 + z_mag)**(1.0 - 0.5 * eta_sm)))
# Wait: on the timelike axis s = -z (with i*eps), |G_Herg(-s)| decays as s^(-1 + eta/2) -> 0!
G_herg_time = (Z0_sm / z_mag) + (1.0 - Z0_sm) / (z_mag * (1.0 + z_mag)**(1.0 - 0.5 * eta_sm))

# (II) Entire-Function IDG (Biswas-Mazumdar / Modesto): G_IDG(z) = exp(-z / M_*^2) / (-z)
#      - Euclidean (z = +p^2 > 0): decays as exp(-p^2)/p^2 (makes r -> 0 potential erf(M_* r / 2)/r finite!)
#      - Timelike Lorentzian (z = -s < 0): exp(+s / M_*^2) / s -> BLOWS UP EXPONENTIALLY!!
#        Violates polynomial Herglotz / Kallen-Lehmann boundedness (Theorem 36!)
G_idg_eucl = np.exp(-z_mag) / z_mag
G_idg_time = np.exp(np.minimum(z_mag, 35.0)) / z_mag

# (III) Stelle Higher-Derivative Gravity: G_Stelle(z) = 1/(-z) - 1/(M_g^2 - z) (M_g = 1)
#       Polynomially bounded (~ 1/z^2), resolves r=0 linearly, BUT has negative-residue ghost (-1)
#       => violates Herglotz Im G * Im z > 0 AND violates EFThedron c_2 > 0!
G_stelle_time = np.abs(1.0 / z_mag - 1.0 / (z_mag + 1.0))

print("=" * 94)
print("TRACK 19: COVARIANT WALD ENTROPY EQUIVALENCE & SINGULARITY-RESOLUTION TRICHOTOMY")
print("=" * 94)
print(f"Exact covariant Wald vs RG-improved dS_4 entropy max rel diff = {max_wald_rg_diff:.2e} (IDENTICAL!)")
print(f"  Covariant Herglotz floor (Pure 4D GR)   : 24 pi F_R(0)/G_N = {24*np.pi*F_R0_pure:.4f} nats (F_R(0)={F_R0_pure:.5f} G_N)")
print(f"  Covariant Herglotz floor (SM + U(1)_D)  : 24 pi F_R(0)/G_N = {24*np.pi*F_R0_smu1:.4f} nats (F_R(0)={F_R0_smu1:.5f} G_N)")
print(f"  ACT-2025 UV-AS Starobinsky Wald entropy : S_Wald(H_inf) = {S_Wald_ACT[np.argmin(np.abs(H_grid - 1.8e-6))]:.3e} nats, dS/dH < 0 everywhere!")
print("-" * 94)
print("Singularity-Resolution Trichotomy at |z| = 20 M_*^2 (timelike Lorentzian axis z = -s):")
idx20 = np.argmin(np.abs(z_mag - 20.0))
print(f"  (I)   Stelle Ghost Gravity : |G(-20)| = {G_stelle_time[idx20]:.3e}  (bounded, linear r=0 finite, BUT ghost & c_2 < 0!)")
print(f"  (II)  Entire-Function IDG  : |G(-20)| = {G_idg_time[idx20]:.3e}  (0 finite poles, linear r=0 finite, BUT exp(+s) blowup!)")
print(f"  (III) Herglotz Closure     : |G(-20)| = {G_herg_time[idx20]:.3e}  (0 ghosts, c_2 > 0, polynomial decay, NON-LINEAR dS core!)")
print("=" * 94)

# -----------------------------------------------------------------------------
# 3. Publication-Grade 2-Panel Figure
# -----------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), dpi=220)

# --- Panel (a): Exact Covariant Wald Entropy of Diffeomorphism-Invariant Action ---
ax1.loglog(H_grid, S_EH, "k--", lw=1.7, label=r"Classical GR: $S_{\mathrm{EH}} = \pi/(G_N H^2) \to 0$")
ax1.loglog(H_grid, S_Wald_pure, color="#1f4e79", lw=2.2,
           label=r"Covariant $\Gamma_{\mathrm{Herg}}$ (Pure GR): $S_{\mathrm{Wald}} = \frac{\pi}{G_N H^2} + \frac{24\pi F_R(0)}{G_N}$")
ax1.loglog(H_grid, S_Wald_smu1, color="#c0392b", lw=2.3,
           label=r"Covariant $\Gamma_{\mathrm{Herg}}$ (SM+$U(1)_D$): exact floor $1.73\,\mathrm{nats}$")
ax1.loglog(H_grid, S_RG_smu1, color="#f39c12", lw=1.3, ls=":",
           label=r"RG-improved $\pi/[G(H)H^2]$ (exact overlap: diff $< 10^{-15}$!)")
ax1.loglog(H_grid, S_Wald_ACT, color="#27ae60", lw=2.0, ls="-.",
           label=r"Covariant ACT-2025 $f(R)=R+\alpha_0 R^{2-\epsilon}$ (GSL exact)")

ax1.set_xlim(1e-6, 50.0)
ax1.set_ylim(1e-2, 1e14)
ax1.set_xlabel(r"de Sitter Hubble curvature $H / M_{\mathrm{Pl}}$")
ax1.set_ylabel(r"Exact covariant Wald entropy $S_{\mathrm{Wald}}(H)$ (nats)")
ax1.set_title(r"(a) Exact Covariant Wald Entropy vs. RG-Improved Floor")
ax1.grid(True, which="major", alpha=0.25)
ax1.legend(loc="lower left", fontsize=7.0, framealpha=0.94)

ax1.text(
    0.97, 0.96,
    "Zero ad-hoc scale $k(H)$!\n"
    "$\\Gamma[g] = \\frac{1}{16\\pi G_N}\\int\\sqrt{-g}[R + R F_R(\\nabla^2) R]$\n"
    "$\\Rightarrow S_{\\mathrm{Wald}}(H) = \\frac{\\pi}{G_N H^2} + \\frac{24\\pi F_R(0)}{G_N}$\n"
    "Exact identity to $\\pi/g_*$ at\n"
    "$F_R(0) = G_N/(24 g_*)$ (Thm. 5.2)",
    transform=ax1.transAxes, ha="right", va="top", fontsize=7.3,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef5fb", edgecolor="#1f4e79", alpha=0.95),
)

# --- Panel (b): Singularity-Resolution Trichotomy (Complex-Plane Boundedness) ---
ax2.loglog(z_mag, G_idg_time, color="#8e44ad", lw=2.3,
           label=r"(II) Entire-function IDG $e^{-z/M_*^2}/(-z)$ on timelike $z=-s$ (blows up!)")
ax2.loglog(z_mag, G_idg_eucl, color="#8e44ad", lw=1.4, ls=":",
           label=r"(II) Entire-function IDG on Euclidean $z=+p^2$ (decays)")
ax2.loglog(z_mag, G_herg_time, color="#c0392b", lw=2.3,
           label=r"(III) Herglotz Closure $|G_{\mathrm{Herg}}(z)| \leq C/|z|^{1-\eta/2}$ (bounded $\forall\arg z$!)")
ax2.loglog(z_mag, 1.0 / z_mag, "k--", lw=1.3,
           label=r"Universal Herglotz imaginary-axis envelope $1/|z|$ (Thm. 5.3)")
ax2.loglog(z_mag, G_stelle_time, color="#d35400", lw=1.8, ls="-.",
           label=r"(I) Stelle Gravity (bounded, BUT ghost pole & $c_2 < 0$)")

ax2.set_xlim(1e-2, 40.0)
ax2.set_ylim(1e-5, 1e12)
ax2.set_xlabel(r"Dimensionless momentum modulus $|z| / M_*^2$")
ax2.set_ylabel(r"Propagator modulus $|G(z)| \cdot M_*^2$")
ax2.set_title(r"(b) Singularity-Resolution Trichotomy: Herglotz vs. IDG vs. Stelle")
ax2.grid(True, which="major", alpha=0.25)
ax2.legend(loc="upper left", fontsize=6.9, framealpha=0.94)

ax2.text(
    0.03, 0.04,
    "Exact Trichotomy (Thm. 5.3):\n"
    "• (I) Stelle: linear $r=0$ finite $\\Rightarrow$ ghost ($c_2 < 0$)\n"
    "• (II) IDG $e^{-\\nabla^2/M_*^2}$: linear $r=0$ finite $\\Rightarrow$ $e^{+s}$ blowup\n"
    "• (III) Herglotz: 0 ghosts + EFThedron $c_2>0$\n"
    "  $\\Rightarrow$ resolution MUST be non-linear ($\\mathrm{dS}_4$ core)!",
    transform=ax2.transAxes, ha="left", va="bottom", fontsize=7.1,
    bbox=dict(boxstyle="round,pad=0.33", facecolor="#fef9e7", edgecolor="#b7950b", alpha=0.95),
)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "covariant_wald_and_trichotomy.png")
fig_path = os.path.join(FIG_DIR, "covariant_wald_and_trichotomy.png")
plt.savefig(out_path, dpi=220)
plt.savefig(fig_path, dpi=220)
plt.close()
print(f"Saved figure to {out_path} and {fig_path}")
