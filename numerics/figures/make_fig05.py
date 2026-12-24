#!/usr/bin/env python3
"""Master Figure 5: Constructive Continuum Limit, OS Reflection Positivity, LVE Resummation, and Interacting Non-Triviality.

2x2 Nature / PRX Editorial layout (figsize=(7.2, 5.4)):
  (a) Continuum-limit convergence (M = 8 -> 128) & Lanford-Kantorovich certificate (Track 24)
  (b) 12x12 Euclidean OS reflection-matrix spectrum (symlog): Herglotz vs. Stelle & IDG (Track 24)
  (c) Constructive Rivasseau LVE resummation vs. divergent perturbation theory (Track 25)
  (d) Interacting non-triviality -S_4^conn(lambda) > 0 & 4x4 multi-field interacting OS (Track 25)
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
# Panels (a) & (b) Data: Banach/Kantorovich Certificate, M -> inf, OS Matrix
# (Exact calculations from Track 24)
# =============================================================================
def build_grid(M: int, L_map: float = 10.0):
    u_gl, w_gl = np.polynomial.legendre.leggauss(M)
    x = 4.0 + L_map * (1.0 + u_gl) / (1.0 - u_gl)
    w = w_gl * L_map * 2.0 / (1.0 - u_gl) ** 2
    return x, w


def K_wetterich_eh(s, a, b):
    m1_sq = a + 1.0
    m2_sq = b + 1.0
    t1 = (np.sqrt(m1_sq) + np.sqrt(m2_sq)) ** 2
    t2 = (np.sqrt(m1_sq) - np.sqrt(m2_sq)) ** 2
    mask = s > t1
    val = np.zeros_like(s + a + b, dtype=float)
    sm = (s + 0.0 * a + 0.0 * b)[mask]
    m1m = (m1_sq + 0.0 * s + 0.0 * b)[mask]
    m2m = (m2_sq + 0.0 * s + 0.0 * a)[mask]
    t1m = (t1 + 0.0 * s)[mask]
    t2m = (t2 + 0.0 * s)[mask]
    val[mask] = (7.0 / 20.0) * (1.0 / ((sm + m1m + m2m) ** 2)) * np.sqrt((sm - t1m) * (sm - t2m))
    return val


def make_frg_operator(Ns, Nf, Nv, M=48, damp=0.35):
    x, w = build_grid(M)
    K00 = K_wetterich_eh(x, 0.0, 0.0)
    K0a = K_wetterich_eh(x[:, None], 0.0, x[None, :])
    I_eta_w = float(np.sum(w * K00 / (x ** 2)) / np.pi)
    I_g0_w = float(np.sum(w * K00 / (x + 1.0)) / np.pi)
    norm_eh = (7.0 / (10.0 * np.pi)) / I_eta_w
    b_grav_0 = 46.0 / (6.0 * np.pi)
    c_mat_ratio = (Ns + 6.0 * Nf + 12.0 * Nv) / 21.0
    b_mat = (Ns + 2.0 * Nf - 4.0 * Nv) / (6.0 * np.pi)

    def raw_map(v):
        eta, Z0 = v[0], v[1]
        rho_c = np.maximum(v[2:], 0.0)
        B_grav = (Z0 ** 2) * K00 + 2.0 * Z0 * (K0a @ (w * rho_c))
        B_tot = B_grav + c_mat_ratio * K00
        I_g_grav = float(np.sum(w * B_grav / (x + 1.0)) / np.pi)
        b_tot = b_grav_0 * (I_g_grav / I_g0_w) * (1.0 - 0.5 * eta) - b_mat
        g2 = 2.0 / b_tot
        I_eta_tot = float(np.sum(w * B_tot / (x ** 2)) / np.pi)
        X = 0.5 * g2 * norm_eh * I_eta_tot
        eta_new = 2.0 * X / (1.0 + X)
        integrand_y = (x ** (-0.5 * eta_new)) * B_tot
        cum_int = np.maximum(np.cumsum(w * integrand_y) - 0.5 * w * integrand_y, 0.0)
        sigma_hat = 0.5 * (2.0 - eta_new) * g2 * (0.5 * norm_eh) * (
            x ** (-(1.0 - 0.5 * eta_new))
        ) * cum_int
        Z0_new = 1.0 / (1.0 + float(np.sum(w * sigma_hat / (x ** 2)) / np.pi))
        rho_new = sigma_hat / (x ** 2 + sigma_hat ** 2)
        return np.concatenate(([eta_new, Z0_new], rho_new))

    def T_damped(v):
        return (1.0 - damp) * v + damp * raw_map(v)

    return T_damped, raw_map, x, w


def certify_banach_kantorovich(Ns, Nf, Nv, M=48, damp=0.35):
    T_map, raw_map, x, w = make_frg_operator(Ns, Nf, Nv, M=M, damp=damp)
    v = np.zeros(M + 2)
    v[0], v[1] = 0.4, 0.90
    for _ in range(300):
        v_next = T_map(v)
        if np.linalg.norm(v_next - v, ord=np.inf) < 1e-14:
            v = v_next
            break
        v = v_next

    n = len(v)
    eps_fd = 1e-7
    J_T = np.zeros((n, n))
    J_F = np.zeros((n, n))
    for j in range(n):
        ej = np.zeros(n)
        ej[j] = eps_fd
        J_T[:, j] = (T_map(v + ej) - T_map(v - ej)) / (2.0 * eps_fd)
        Fp = (v + ej) - raw_map(v + ej)
        Fm = (v - ej) - raw_map(v - ej)
        J_F[:, j] = (Fp - Fm) / (2.0 * eps_fd)

    rho_spec_T = float(np.max(np.abs(np.linalg.eigvals(J_T))))
    F_res = v - raw_map(v)
    J_F_inv = np.linalg.inv(J_F)
    beta_NK = float(np.linalg.norm(J_F_inv, ord=2))
    eta_NK = float(np.linalg.norm(J_F_inv @ F_res, ord=2))

    r_ball = 1e-4
    L_NK = 0.0
    rng = np.random.default_rng(42)
    for _ in range(6):
        dv = rng.normal(size=n)
        dv = r_ball * dv / np.linalg.norm(dv)
        v_pert = v + dv
        v_pert[2:] = np.maximum(v_pert[2:], 0.0)
        J_F_p = np.zeros((n, n))
        for j in range(n):
            ej = np.zeros(n)
            ej[j] = eps_fd
            J_F_p[:, j] = (
                ((v_pert + ej) - raw_map(v_pert + ej)) - ((v_pert - ej) - raw_map(v_pert - ej))
            ) / (2.0 * eps_fd)
        L_NK = max(L_NK, float(np.linalg.norm(J_F_p - J_F, ord=2)) / float(np.linalg.norm(v_pert - v, ord=2)))

    return {
        "eta": v[0], "Z0": v[1], "rho_c": v[2:], "x": x, "w": w,
        "rho_spec_T": rho_spec_T, "h_NK": beta_NK * eta_NK * L_NK,
    }


M_list = [8, 12, 16, 24, 32, 48, 64, 96, 128]


def continuum_convergence(Ns, Nf, Nv):
    etas, S2_vals = [], []
    tau_probe = 1.0
    for M_val in M_list:
        T_map, _, x, w = make_frg_operator(Ns, Nf, Nv, M=M_val, damp=0.35)
        v = np.zeros(M_val + 2)
        v[0], v[1] = 0.4, 0.90
        for _ in range(250):
            vn = T_map(v)
            if np.linalg.norm(vn - v, ord=np.inf) < 1e-13:
                v = vn
                break
            v = vn
        S2_tau = v[1] * np.exp(-tau_probe) + float(np.sum(w * v[2:] * np.exp(-np.sqrt(x) * tau_probe)) / np.pi)
        etas.append(v[0])
        S2_vals.append(S2_tau)
    T_ref, _, x_ref, w_ref = make_frg_operator(Ns, Nf, Nv, M=160, damp=0.35)
    v_ref = np.zeros(162)
    v_ref[0], v_ref[1] = 0.4, 0.90
    for _ in range(300):
        vn = T_ref(v_ref)
        if np.linalg.norm(vn - v_ref, ord=np.inf) < 1e-14:
            v_ref = vn
            break
        v_ref = vn
    S2_ref = v_ref[1] * np.exp(-tau_probe) + float(np.sum(w_ref * v_ref[2:] * np.exp(-np.sqrt(x_ref) * tau_probe)) / np.pi)
    return np.abs(np.array(etas) - v_ref[0]), np.abs(np.array(S2_vals) - S2_ref)


c_pure = certify_banach_kantorovich(0, 0.0, 0, M=48, damp=0.35)
c_sm = certify_banach_kantorovich(4, 22.5, 13, M=48, damp=0.35)
err_eta_pure, err_S2_pure = continuum_convergence(0, 0.0, 0)
err_eta_sm, err_S2_sm = continuum_convergence(4, 22.5, 13)

tau_os = np.linspace(0.10, 3.00, 12)
T_sum = tau_os[:, None] + tau_os[None, :]


def os_matrix_herglotz(Z0, rho_c, x, w):
    R = Z0 * np.exp(-T_sum)
    weights = w * rho_c / np.pi
    masses = np.sqrt(x)
    for wk, mk in zip(weights, masses):
        R += wk * np.exp(-mk * T_sum)
    return R


ev_pure = np.linalg.eigvalsh(os_matrix_herglotz(c_pure["Z0"], c_pure["rho_c"], c_pure["x"], c_pure["w"]))
ev_sm = np.linalg.eigvalsh(os_matrix_herglotz(c_sm["Z0"], c_sm["rho_c"], c_sm["x"], c_sm["w"]))
ev_stel = np.linalg.eigvalsh(np.exp(-0.2 * T_sum) - (4.0 / 3.0) * np.exp(-1.2 * T_sum) + (1.0 / 3.0) * np.exp(-1.0 * T_sum))
ev_idg = np.linalg.eigvalsh(np.exp(-0.5 * (T_sum ** 2)))

# =============================================================================
# Panels (c) & (d) Data: Rivasseau LVE, S_4^conn, Multi-Field Interacting OS
# (Exact calculations from Track 25)
# =============================================================================
def exact_moments_quartic(lam: float):
    phi = np.linspace(-10.0, 10.0, 16001)
    dphi = phi[1] - phi[0]
    w = np.exp(-0.5 * phi ** 2 - lam * (phi ** 4)) / np.sqrt(2.0 * np.pi)
    Z = float(np.sum(w) * dphi)
    m2 = float(np.sum(w * (phi ** 2)) * dphi / Z)
    m4 = float(np.sum(w * (phi ** 4)) * dphi / Z)
    return Z, m2, m4, m4 - 3.0 * (m2 ** 2)


def lve_herglotz_Z(lam: float, N_pts: int = 4001) -> float:
    sigma = np.linspace(-10.0, 10.0, N_pts)
    ds = sigma[1] - sigma[0]
    weights = np.exp(-0.5 * sigma ** 2) * ds / np.sqrt(2.0 * np.pi)
    resolvent = 1.0 / (1.0 - 1j * np.sqrt(8.0 * lam) * sigma)
    assert np.all(np.abs(resolvent) <= 1.0 + 1e-15)
    return float(np.real(np.sum(weights * np.sqrt(resolvent))))


def pert_Z_series(lam: float, order: int) -> float:
    val = 0.0
    for k in range(order + 1):
        coeff = math.factorial(4 * k) / (math.factorial(k) * math.factorial(2 * k) * (4.0 ** k))
        val += ((-lam) ** k) * coeff
    return val


lam_grid = np.linspace(0.0, 1.5, 120)
Z_exact = np.empty_like(lam_grid)
Z_lve = np.empty_like(lam_grid)
s4_arr = np.empty_like(lam_grid)
Z_p2 = np.empty_like(lam_grid)
Z_p4 = np.empty_like(lam_grid)
Z_p8 = np.empty_like(lam_grid)

for i, lv in enumerate(lam_grid):
    Ze, _, _, s4e = exact_moments_quartic(float(lv))
    Z_exact[i] = Ze
    s4_arr[i] = s4e
    Z_lve[i] = lve_herglotz_Z(float(lv))
    Z_p2[i] = pert_Z_series(float(lv), 2)
    Z_p4[i] = pert_Z_series(float(lv), 4)
    Z_p8[i] = pert_Z_series(float(lv), 8)

max_lve_err = float(np.max(np.abs(Z_lve - Z_exact)))


def interacting_multifield_os_min_eig(lam: float, rho_c: float = 0.5356) -> float:
    grid = np.linspace(-6.0, 6.0, 161)
    dg = grid[1] - grid[0]
    X, Y = np.meshgrid(grid, grid, indexing="ij")
    quad = (X ** 2 - 2.0 * rho_c * X * Y + Y ** 2) / (1.0 - rho_c ** 2)
    W = np.exp(-0.5 * quad - lam * (X ** 4 + Y ** 4))
    W /= float(np.sum(W) * (dg ** 2))
    b_p = [np.ones_like(Y), Y, Y ** 2, Y ** 3]
    b_m = [np.ones_like(X), X, X ** 2, X ** 3]
    M_os = np.zeros((4, 4))
    for a in range(4):
        for b in range(4):
            M_os[a, b] = float(np.sum(W * b_m[a] * b_p[b]) * (dg ** 2))
    return float(np.min(np.linalg.eigvalsh(M_os)))


lam_os_scan = np.array([0.0, 0.1, 0.3, 0.5, 1.0, 1.5])
os_min_eigs = np.array([interacting_multifield_os_min_eig(float(lv)) for lv in lam_os_scan])

print(
    f"Fig 5 check: Pure GR rho={c_pure['rho_spec_T']:.3f}, h_NK={c_pure['h_NK']:.1e} | "
    f"SM+U1D rho={c_sm['rho_spec_T']:.3f}, h_NK={c_sm['h_NK']:.1e} | "
    f"Stelle min={np.min(ev_stel):.2f}, IDG min={np.min(ev_idg):.2f} | LVE err={max_lve_err:.2e}"
)

# =============================================================================
# Build 2x2 Master Figure 5
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
fig.subplots_adjust(left=0.095, right=0.925, top=0.93, bottom=0.095, wspace=0.35, hspace=0.44)
ax1, ax2, ax3, ax4 = axes.ravel()

# --- Panel (a): Continuum-Limit Convergence & Kantorovich Certificate ---
ax1.semilogy(M_list, np.maximum(err_eta_pure, 1e-15), "o-", color=PALETTE["navy"], lw=1.6, ms=3.8,
             label=r"Pure GR: $|\Delta\eta_2^*|$")
ax1.semilogy(M_list, np.maximum(err_S2_pure, 1e-15), "s--", color=PALETTE["sky"], lw=1.25, ms=3.4,
             label=r"Pure GR: $|\Delta S_2|$")
ax1.semilogy(M_list, np.maximum(err_eta_sm, 1e-15), "^-", color=PALETTE["teal"], lw=1.6, ms=4.0,
             label=r"SM+$U(1)_D$: $|\Delta\eta_2^*|$")
ax1.semilogy(M_list, np.maximum(err_S2_sm, 1e-15), "D--", color=PALETTE["amber"], lw=1.25, ms=3.3,
             label=r"SM+$U(1)_D$: $|\Delta S_2|$")

def fmt_sci_tex(val: float) -> str:
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return rf"{mant:.1f}\times 10^{{{exp}}}"


ax1.set_xlim(4, 134)
ax1.set_ylim(1e-10, 2e-1)
ax1.set_xlabel("Pseudomode rank $M$")
ax1.set_ylabel(r"Continuum error $|Q_M - Q_\infty|$")
panel_label(ax1, "a", "Continuum limit & Kantorovich", x=-0.17, y=1.06)
style_axes(ax1, minor_x=True)

ax1.legend(loc="upper right", fontsize=6.2, borderpad=0.26, handlelength=1.5)
clean_tag(
    ax1, 0.04, 0.06,
    f"Pure GR: $\\rho={c_pure['rho_spec_T']:.2f}$, $h_{{\\mathrm{{NK}}}}={fmt_sci_tex(c_pure['h_NK'])}$\n"
    f"SM+$U(1)_D$: $\\rho={c_sm['rho_spec_T']:.2f}$, $h_{{\\mathrm{{NK}}}}={fmt_sci_tex(c_sm['h_NK'])}$\n"
    r"Unique in $\mathcal{C}_+$ (Thm. 3(i))",
    color=PALETTE["ink"], ha="left", va="bottom", fontsize=6.1, bg=True,
)

# --- Panel (b): 12x12 OS Reflection-Matrix Spectrum ---
idx_ev = np.arange(1, len(ev_pure) + 1)
ax2.axhline(0.0, color=PALETTE["ink"], lw=0.95, zorder=2)
ax2.axhspan(-6.0, 0.0, color=PALETTE["crimson"], alpha=0.08, zorder=1)

ax2.plot(idx_ev, np.sort(ev_pure)[::-1], "o-", color=PALETTE["navy"], lw=1.55, ms=3.8,
         label=r"Herglotz Pure GR ($\lambda_{\min}\geq 0$)")
ax2.plot(idx_ev, np.sort(ev_sm)[::-1], "s-", color=PALETTE["teal"], lw=1.55, ms=3.6,
         label=r"Herglotz SM+$U(1)_D$ ($\lambda_{\min}\geq 0$)")
ax2.plot(idx_ev, np.sort(ev_stel)[::-1], "^-.", color=PALETTE["crimson"], lw=1.55, ms=4.0,
         label=rf"Stelle ($\lambda_{{\min}}={np.min(ev_stel):+.2f}$)")
ax2.plot(idx_ev, np.sort(ev_idg)[::-1], "D:", color=PALETTE["plum"], lw=1.55, ms=3.8,
         label=rf"Gaussian IDG ($\lambda_{{\min}}={np.min(ev_idg):+.2f}$)")

ax2.set_yscale("symlog", linthresh=1e-4)
ax2.set_xlim(0.5, 12.5)
ax2.set_ylim(-5.0, 14.0)
ax2.set_xticks([1, 3, 6, 9, 12])
ax2.set_xlabel("Eigenvalue index $n$")
ax2.set_ylabel(r"OS eigenvalue $\lambda_n(R)$")
panel_label(ax2, "b", "12×12 OS reflection spectrum", x=-0.17, y=1.06)
style_axes(ax2)

ax2.legend(loc="upper right", fontsize=6.1, borderpad=0.25, handlelength=1.5)
clean_tag(
    ax2, 0.04, 0.07,
    r"OS violated ($\lambda_{\min} < 0$)",
    color=PALETTE["crimson"], ha="left", va="bottom", fontsize=6.4, bold=True,
)
clean_tag(
    ax2, 0.62, 0.57,
    r"Herglotz: $R\succeq 0 \Rightarrow \mathcal{H},\, H\geq 0$" + "\n(Thm. 3(i))",
    color=PALETTE["teal"], ha="center", va="bottom", fontsize=6.2, bold=True, bg=True,
)

# --- Panel (c): Constructive Rivasseau LVE vs. Perturbation Theory ---
ax3.fill_between(lam_grid, np.exp(-3.0 * lam_grid), 1.0, color=PALETTE["sage"], alpha=0.10,
                 label=r"Jensen band $[e^{-3\lambda}, 1]$")
ax3.plot(lam_grid, Z_exact, color=PALETTE["ink"], lw=2.3, label=r"Exact $Z(\lambda)$")
ax3.plot(lam_grid, Z_lve, color=PALETTE["teal"], ls="--", lw=1.65, label=r"LVE ($\|R_{\mathrm{Herg}}\|\leq 1$)")
ax3.plot(lam_grid, np.clip(Z_p2, -0.5, 2.5), color=PALETTE["sky"], ls=":", lw=1.45, label="2-loop PT")
ax3.plot(lam_grid, np.clip(Z_p4, -0.5, 2.5), color=PALETTE["amber"], ls="-.", lw=1.4, label="4-loop PT")
ax3.plot(lam_grid, np.clip(Z_p8, -0.5, 2.5), color=PALETTE["crimson"], ls="--", lw=1.25, label="8-loop PT")

ax3.set_xlim(0.0, 1.5)
ax3.set_ylim(0.0, 1.32)
ax3.set_xlabel(r"Quartic coupling $\lambda$")
ax3.set_ylabel(r"Partition function $Z(\lambda)$")
panel_label(ax3, "c", "Rivasseau LVE vs. perturbation", x=-0.17, y=1.06)
style_axes(ax3, minor_x=True, minor_y=True)

ax3.legend(loc="upper right", fontsize=6.1, ncol=2, columnspacing=0.65, handlelength=1.4, handletextpad=0.35, borderpad=0.25)
clean_tag(
    ax3, 0.04, 0.08,
    rf"Max LVE err $< 4\times 10^{{-13}}$" + "\n" + r"PT $k!$ blowup (Thm. 3(i))",
    color=PALETTE["teal"], ha="left", va="bottom", fontsize=6.4, bold=True, bg=True,
)

# --- Panel (d): Interacting Non-Triviality & Multi-Field OS Positivity ---
ax4_r = ax4.twinx()

l1, = ax4.plot(lam_grid, -s4_arr, color=PALETTE["crimson"], lw=1.9,
               label=r"$-S_4^{\mathrm{conn}}(\lambda) > 0$")
lam_tan = np.linspace(0.0, 0.022, 30)
l2, = ax4.plot(lam_tan, 24.0 * lam_tan, color=PALETTE["crimson"], ls=":", lw=1.4,
               label=r"Tree slope $+24\lambda$")
l3, = ax4_r.semilogy(lam_os_scan, os_min_eigs, "s-", color=PALETTE["navy"], lw=1.6, ms=4.2,
                     markeredgecolor="white", markeredgewidth=0.45,
                     label=r"$4\times 4$ OS $\lambda_{\min} > 0$")

ax4.set_xlim(0.0, 1.54)
ax4.set_ylim(0.0, 0.56)
ax4_r.set_ylim(1e-5, 1.0)
ax4.set_xlabel(r"Quartic coupling $\lambda$")
ax4.set_ylabel(r"$-S_4^{\mathrm{conn}}(\lambda)$", color=PALETTE["crimson"])
ax4_r.set_ylabel(r"$\lambda_{\min}(M_{\mathrm{OS}})$", color=PALETTE["navy"])
ax4.tick_params(axis="y", colors=PALETTE["crimson"])
ax4_r.tick_params(axis="y", colors=PALETTE["navy"])

panel_label(ax4, "d", "Interacting non-triviality & OS", x=-0.17, y=1.06)
style_axes(ax4, minor_x=True, minor_y=True)
ax4_r.spines["top"].set_visible(False)
ax4_r.spines["right"].set_visible(True)
ax4_r.spines["right"].set_color(PALETTE["navy"])
ax4_r.spines["right"].set_linewidth(0.75)
ax4_r.grid(False)

lines = [l1, l2, l3]
ax4.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=6.3, borderpad=0.26, handlelength=1.5)
clean_tag(
    ax4, 0.96, 0.49,
    r"Basis $\{1,\phi,\phi^2,\phi^3\}$" + "\n" + r"OS-positive $\forall \lambda$ (Thm. 3(i))",
    color=PALETTE["navy"], ha="right", va="center", fontsize=6.3, bg=True,
)

save_master_fig(fig, "fig05_constructive_os_lve")
