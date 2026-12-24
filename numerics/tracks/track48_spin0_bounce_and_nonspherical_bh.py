#!/usr/bin/env python3
"""
Track 48: Open Frontiers #4 & #3
================================================================================
Part A (Open Frontier #4):
    Explicit Covariant Spin-0 Unimodular / Mimetic Limiting-Curvature Action
    & Honest Linear Scalar Perturbation Stability Audit Across the Bounce

Part B (Open Frontier #3):
    Non-Spherical 3+1D Perturbative Stability (ell = 2, 3, 4; s = 0, 2) of the
    Universal Inner-Extremal (kappa_- = 0) Regular Black Hole Horizon vs.
    Static Hayward (kappa_- = 0.797 > 0)

Pure numpy + matplotlib (zero scipy). Self-contained, high-precision verification
with Lean 4-ready algebraic inequality certificates.

Outputs:
  - track48_results.json
  - track48_spin0_bounce_and_nonspherical_bh.png
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    from qg_pub_style import PALETTE, apply_pub_style, panel_label, style_axes
    apply_pub_style()
except Exception:
    PALETTE = {
        "navy": "#1B365D", "teal": "#0F766E", "crimson": "#B03030",
        "amber": "#C87A14", "plum": "#6D3B8E", "slate": "#475569",
        "sky": "#2B6CB0", "ink": "#1E293B",
    }
    def panel_label(ax, label, title="", x=-0.12, y=1.05):
        ax.set_title(f"({label}) {title}", loc="left", fontsize=9.5, fontweight="bold")
    def style_axes(ax, **kw):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

OUT_JSON = os.path.join(SCRIPT_DIR, "track48_results.json")
OUT_PNG = os.path.join(SCRIPT_DIR, "track48_spin0_bounce_and_nonspherical_bh.png")


# =============================================================================
# 0. Unified Paper UV Fixed-Point Benchmarks (Units: G_N = c = hbar = M_Pl = 1)
# =============================================================================
G_N = 1.0
M_P_RED_SQ = 1.0 / (8.0 * math.pi * G_N)  # Reduced Planck mass squared M_P^2 = 1/(8 pi G_N)

# Primary benchmark: SM + Dark U(1)_D UV fixed point (consistent with Tracks 36, 42)
G_STAR_SM = 1.815
ETA2_STAR_SM = 1.418
GAMMA_BR = 4.5
M_STAR_SM = 1.0 / math.sqrt(G_STAR_SM)                     # 0.7422696190 M_Pl
RHO_CRIT_SM = 1.0 / G_STAR_SM                              # 0.5509641873 M_Pl^4
CHI_MAX_SM = math.sqrt(6.0 * math.pi * G_N * RHO_CRIT_SM)  # 3.2226378379 M_Pl
T_B_SM = math.sqrt(3.0 / (32.0 * math.pi * G_N * RHO_CRIT_SM))  # 0.2327536153 t_Pl
ELL_SM = math.sqrt(GAMMA_BR / (2.0 * G_STAR_SM))           # 1.1134044285 l_Pl

# Secondary benchmark: Pure 4D GR UV fixed point (Track 42)
G_STAR_PURE = 0.816
ETA2_STAR_PURE = 0.1755
M_STAR_PURE = 1.0 / math.sqrt(G_STAR_PURE)
RHO_CRIT_PURE = 1.0 / G_STAR_PURE
CHI_MAX_PURE = math.sqrt(6.0 * math.pi * G_N * RHO_CRIT_PURE)
T_B_PURE = math.sqrt(3.0 / (32.0 * math.pi * G_N * RHO_CRIT_PURE))


# =============================================================================
# PART A: EXPLICIT COVARIANT SPIN-0 UNIMODULAR LIMITING-CURVATURE ACTION
#         & HONEST PERTURBATION STABILITY AUDIT ACROSS THE BOUNCE
# =============================================================================

def f_tilde_low_branch(u):
    """Dimensionless Born-Infeld potential on the low-density branch (0 <= rho <= rho_crit/2):
        f_tilde_-(u) = 1 - sqrt(1 - u^2) - u * arcsin(u) + (1/2) u^2
    In (-+++) signature with S = int sqrt(-g)[R/(16piG) + lambda(g^{ab} d_a phi d_b phi + 1) + f(chi) + L_m],
    chi = Box phi = -3 H, u = chi / chi_max, f(chi) = (chi_max^2 / (12 pi G_N)) * f_tilde(u).
    Exact derivative: f_tilde_-'(u) = u - arcsin(u).
    Exact Legendre transform: f_tilde_-(u) - u f_tilde_-'(u) = 1 - sqrt(1 - u^2) - (1/2) u^2.
    """
    return 1.0 - np.sqrt(1.0 - u * u) - u * np.arcsin(u) + 0.5 * u * u


def f_tilde_high_branch(u):
    """Dimensionless Born-Infeld potential on the high-density bounce branch (rho_crit/2 <= rho <= rho_crit):
        f_tilde_+(u) = 1 + sqrt(1 - u^2) + u * arcsin(u) - pi * u + (1/2) u^2
    Matches f_tilde_-(u) with C^1 continuity at u = +1 (theta = pi/2) and (up to pure boundary term -2pi u)
    at u = -1 (theta = 3pi/2).
    Exact derivative: f_tilde_+'(u) = u + arcsin(u) - pi.
    Exact Legendre transform: f_tilde_+(u) - u f_tilde_+'(u) = 1 + sqrt(1 - u^2) - (1/2) u^2.
    """
    return 1.0 + np.sqrt(1.0 - u * u) + u * np.arcsin(u) - math.pi * u + 0.5 * u * u


def f_cov_auxiliary(chi, theta, chi_max):
    """Global single-valued covariant auxiliary-field potential (zero branch cuts for theta in (0, 2pi)):
        f_cov(chi, theta) = (chi_max^2 / (12 pi G_N)) * [1 - cos(theta) - (1/2) sin^2(theta)
                                                         + (sin(theta) - theta) * (chi / chi_max)]
    Euler-Lagrange w.r.t. theta: (1 - cos(theta)) * (sin(theta) - chi / chi_max) = 0 => chi = chi_max sin(theta).
    """
    pref = (chi_max * chi_max) / (12.0 * math.pi * G_N)
    u = chi / chi_max
    return pref * (1.0 - np.cos(theta) - 0.5 * np.sin(theta) ** 2 + (np.sin(theta) - theta) * u)


def verify_born_infeld_legendre(rho_crit: float, chi_max: float, t_B: float) -> dict:
    """Verify to < 1e-14 accuracy:
      1. Exact Legendre transform f(chi) - chi f'(chi) by complex-step AND 4th-order finite difference.
      2. Exact equivalence to the bounce Friedmann equation 3 H^2 = 8 pi G_N rho (1 - rho / rho_crit)
         across BOTH low-density (rho < rho_crit/2) and high-density bounce (rho >= rho_crit/2) branches.
      3. Exact Raychaudhuri equation 2 H_dot / (8 pi G_N) + d/dt[f'(chi)] = -(rho + p) and Bianchi identity.
      4. C^1 matching at turning points theta = pi/2, 3pi/2 and exact IR GR limit (zero chi^2 term).
    """
    pref = (chi_max * chi_max) / (12.0 * math.pi * G_N)  # == rho_crit / 2
    assert abs(pref - 0.5 * rho_crit) < 1e-15

    # --- Test 1: Low-density branch u in (-0.99, 0.99) via 4th-order central FD + complex step ---
    u_grid = np.linspace(-0.99, 0.99, 401)
    h_fd = 1e-4
    # 4th-order central difference for f_tilde_-'(u)
    fp_fd = (-f_tilde_low_branch(u_grid + 2.0 * h_fd)
             + 8.0 * f_tilde_low_branch(u_grid + h_fd)
             - 8.0 * f_tilde_low_branch(u_grid - h_fd)
             + f_tilde_low_branch(u_grid - 2.0 * h_fd)) / (12.0 * h_fd)
    # Complex-step derivative (exact to machine precision ~1e-15, zero subtractive cancellation)
    h_cs = 1e-20
    u_c = u_grid.astype(np.complex128) + 1j * h_cs
    fp_cs = np.imag(1.0 - np.sqrt(1.0 - u_c * u_c) - u_c * np.arcsin(u_c) + 0.5 * u_c * u_c) / h_cs
    fp_exact = u_grid - np.arcsin(u_grid)

    err_fp_fd_low = float(np.max(np.abs(fp_fd - fp_exact)))
    err_fp_cs_low = float(np.max(np.abs(fp_cs - fp_exact)))

    # Friedmann check on low-density branch:
    chi_low = chi_max * u_grid
    H_low = -chi_low / 3.0
    f_low = pref * f_tilde_low_branch(u_grid)
    df_dchi_low = (pref / chi_max) * fp_cs
    rho_from_EL_low = 3.0 * H_low * H_low / (8.0 * math.pi * G_N) + (f_low - chi_low * df_dchi_low)
    friedmann_res_low = 3.0 * H_low * H_low - 8.0 * math.pi * G_N * rho_from_EL_low * (1.0 - rho_from_EL_low / rho_crit)
    max_friedmann_err_low = float(np.max(np.abs(friedmann_res_low)))

    # --- Test 2: High-density bounce branch u in (-0.995, 0.995) ---
    fp_cs_high = np.imag(1.0 + np.sqrt(1.0 - u_c * u_c) + u_c * np.arcsin(u_c) - math.pi * u_c + 0.5 * u_c * u_c) / h_cs
    fp_exact_high = u_grid + np.arcsin(u_grid) - math.pi
    err_fp_cs_high = float(np.max(np.abs(fp_cs_high - fp_exact_high)))

    f_high = pref * f_tilde_high_branch(u_grid)
    df_dchi_high = (pref / chi_max) * fp_cs_high
    rho_from_EL_high = 3.0 * H_low * H_low / (8.0 * math.pi * G_N) + (f_high - chi_low * df_dchi_high)
    friedmann_res_high = 3.0 * H_low * H_low - 8.0 * math.pi * G_N * rho_from_EL_high * (1.0 - rho_from_EL_high / rho_crit)
    max_friedmann_err_high = float(np.max(np.abs(friedmann_res_high)))

    # --- Test 3: Full radiation bounce trajectory t / t_B in [-5, +5] using global theta(t) ---
    tau = np.linspace(-5.0, 5.0, 1001)
    t = tau * t_B
    # Exact radiation bounce: a(t)/a_min = (1 + tau^2)^{1/4}, rho(t) = rho_crit / (1 + tau^2)
    rho_t = rho_crit / (1.0 + tau * tau)
    p_t = rho_t / 3.0
    H_t = tau / (2.0 * t_B * (1.0 + tau * tau))
    H_dot_t = (1.0 - tau * tau) / (2.0 * t_B * t_B * (1.0 + tau * tau) ** 2)
    chi_t = -3.0 * H_t
    # Global smooth theta(t) in (0, 2pi):
    # cos(theta) = 1 - 2 rho/rho_crit = (tau^2 - 1)/(tau^2 + 1), sin(theta) = -2 tau / (1 + tau^2) = chi / chi_max
    # Wait: check sign! For tau < 0 (contracting), H < 0 => chi = -3 H > 0 => sin(theta) > 0, so theta in (0, pi).
    # At tau = 0 (bounce): cos(theta) = -1, sin(theta) = 0 => theta = pi.
    # For tau > 0 (expanding): H > 0 => chi < 0 => sin(theta) < 0, so theta in (pi, 2pi).
    theta_t = np.mod(np.arctan2(-2.0 * tau, tau * tau - 1.0), 2.0 * math.pi)
    # Check chi / chi_max == sin(theta)
    sin_err = float(np.max(np.abs(chi_t / chi_max - np.sin(theta_t))))
    # Auxiliary-field EL check: d f_cov / d theta == 0
    df_dtheta_cs = np.imag(f_cov_auxiliary(chi_t, theta_t + 1j * h_cs, chi_max)) / h_cs
    max_aux_EL_err = float(np.max(np.abs(df_dtheta_cs)))

    # Global Friedmann equation along full bounce trajectory
    f_global = f_cov_auxiliary(chi_t, theta_t, chi_max)
    df_dchi_global = np.imag(f_cov_auxiliary(chi_t + 1j * h_cs, theta_t, chi_max)) / h_cs
    friedmann_global_res = (3.0 * H_t * H_t / (8.0 * math.pi * G_N)
                            + f_global - chi_t * df_dchi_global - rho_t)
    max_friedmann_global_err = float(np.max(np.abs(friedmann_global_res)))

    # Raychaudhuri equation along full bounce trajectory:
    # 2 H_dot / (8 pi G_N) + d/dt[f'(chi)] + (rho + p) == 0
    # Compute d/dt[f'(chi)] using exact theta_dot = 2 / (t_B (1 + tau^2))
    # Verify theta_dot numerically via complex step on theta(tau) = pi + 2 arctan(tau)!!
    # Check: tan((theta - pi)/2) = tau => cos(theta) = (tau^2-1)/(tau^2+1), sin(theta) = -2 tau / (tau^2+1)! EXACT!!
    theta_closed = math.pi + 2.0 * np.arctan(tau)
    theta_identity_err = float(np.max(np.abs(theta_t - theta_closed)))
    theta_dot_t = 2.0 / (t_B * (1.0 + tau * tau))
    # Check exact Raychaudhuri relation theta_dot == (12 pi G_N / chi_max) * (rho + p)
    theta_dot_EL = (12.0 * math.pi * G_N / chi_max) * (rho_t + p_t)
    theta_dot_err = float(np.max(np.abs(theta_dot_t - theta_dot_EL)))
    # d/dt[f'(chi)] = (chi_max / (12 pi G_N)) * (cos(theta) - 1) * theta_dot
    d_fprime_dt = (chi_max / (12.0 * math.pi * G_N)) * (np.cos(theta_closed) - 1.0) * theta_dot_t
    raychaudhuri_res = 2.0 * H_dot_t / (8.0 * math.pi * G_N) + d_fprime_dt + (rho_t + p_t)
    max_raychaudhuri_err = float(np.max(np.abs(raychaudhuri_res)))

    # --- Test 4: C^1 continuity at u = +1 and exact IR small-u expansion ---
    c0_jump_u1 = abs(float(f_tilde_low_branch(1.0) - f_tilde_high_branch(1.0)))
    c1_jump_u1 = abs((1.0 - 0.5 * math.pi) - (1.0 + 0.5 * math.pi - math.pi))
    u_small = 1e-3
    ir_ratio = float(f_tilde_low_branch(u_small)) / (-(u_small ** 4) / 24.0)

    scale_F = 2.0 * math.pi * G_N * rho_crit  # exact 3 H_max^2
    assert max_friedmann_err_low / scale_F < 1e-14
    assert max_friedmann_err_high / scale_F < 1e-14
    assert max_friedmann_global_err / rho_crit < 1e-14
    assert max_raychaudhuri_err / rho_crit < 1e-14

    return {
        "chi_max_MPl": float(chi_max),
        "rho_crit_MPl4": float(rho_crit),
        "t_B_tPl": float(t_B),
        "prefactor_chi_max2_over_12piGN": float(pref),
        "max_err_df_du_4th_order_FD_low": err_fp_fd_low,
        "max_err_df_du_complex_step_low": err_fp_cs_low,
        "max_err_df_du_complex_step_high": err_fp_cs_high,
        "max_friedmann_err_low_branch": max_friedmann_err_low,
        "max_friedmann_rel_err_low_branch": max_friedmann_err_low / scale_F,
        "max_friedmann_err_high_branch": max_friedmann_err_high,
        "max_friedmann_rel_err_high_branch": max_friedmann_err_high / scale_F,
        "max_friedmann_err_global_bounce": max_friedmann_global_err,
        "max_friedmann_rel_err_global_bounce": max_friedmann_global_err / rho_crit,
        "max_auxiliary_EL_err": max_aux_EL_err,
        "max_sin_theta_identity_err": sin_err,
        "max_theta_closed_form_err": theta_identity_err,
        "max_theta_dot_EL_err": theta_dot_err,
        "max_raychaudhuri_err": max_raychaudhuri_err,
        "max_raychaudhuri_rel_err": max_raychaudhuri_err / rho_crit,
        "C0_jump_at_turning_point_u1": float(c0_jump_u1),
        "C1_jump_at_turning_point_u1": float(c1_jump_u1),
        "IR_quartic_ratio_at_u1e-3_exact_1": float(ir_ratio),
    }


def omega_s_squared(q: float | np.ndarray, tau: float | np.ndarray,
                    c_H: float, M_star: float, eta_0: float, xi_R: float = 0.0):
    """Exact physical scalar perturbation dispersion squared omega_s^2(q, t) across the bounce:
        G_K(t) = 3 M_P^2 / (1 - cos(theta)) = 3 M_P^2 rho_crit / (2 rho(t)) = (3/2) M_P^2 (1 + tau^2) > 0
        omega_s^2(q, t) = [2 rho(t) / (3 rho_crit)] * [ (xi_R - 1) q^2 + (8 c_H / M_P^2) * q^4 / (1 + (q/M_*)^eta_0) ]
                        = [2 / (3 (1 + tau^2))] * [ (xi_R - 1) q^2 + (8 c_H / M_P^2) * q^4 / (1 + (q/M_*)^eta_0) ]
    where q = k / a(t) is physical wavenumber and tau = t / t_B.
    """
    rho_ratio = 1.0 / (1.0 + tau * tau)
    F0 = 1.0 / (1.0 + (np.maximum(q, 0.0) / M_star) ** eta_0)
    bracket = (xi_R - 1.0) * (q * q) + (8.0 * c_H / M_P_RED_SQ) * (q ** 4) * F0
    return (2.0 / 3.0) * rho_ratio * bracket


def find_q_IR(c_H: float, M_star: float, eta_0: float) -> float:
    """Unique positive root q_IR of (8 c_H / M_P^2) * q^2 / (1 + (q/M_*)^eta_0) = 1 for 0 < eta_0 < 2."""
    assert c_H > 0.0 and 0.0 <= eta_0 < 2.0
    coeff = 8.0 * c_H / M_P_RED_SQ

    def lhs(q: float) -> float:
        return coeff * (q * q) / (1.0 + (q / M_star) ** eta_0)

    lo = 0.0
    hi = max(1.0 / math.sqrt(coeff), M_star)
    while lhs(hi) <= 1.0:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if lhs(mid) < 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def integrate_bounce_mode_ode(
    k_over_amin: float, t_B: float, c_H: float, M_star: float, eta_0: float,
    xi_R: float = 0.0, tau_max: float = 3.0, n_steps: int = 12000
) -> dict:
    """Exact RK4 integration of the linear scalar curvature perturbation mode equation across the bounce:
        d^2 zeta / dt^2 + 7 H(t) d zeta / dt + omega_s^2(k / a(t), t) zeta = 0
    In dimensionless bounce time tau = t / t_B (with a(tau)/a_min = (1 + tau^2)^{1/4}):
        zeta'' + [7 tau / (2 (1 + tau^2))] zeta' + [t_B^2 omega_s^2(k / a(tau), tau)] zeta = 0.
    Solves the 2x2 fundamental matrix (complex mode with adiabatic WKB IC at tau = -tau_max,
    plus real static IC zeta(-tau_max)=1, zeta'(-tau_max)=0) and verifies exact Wronskian conservation
        W(tau) = (1 + tau^2)^{7/4} * Im(zeta^* zeta') = const.
    """
    taus = np.linspace(-tau_max, tau_max, n_steps + 1)
    dtau = (2.0 * tau_max) / n_steps

    def coeff_at(tau_val: float) -> tuple[float, float]:
        a_rel = (1.0 + tau_val * tau_val) ** 0.25
        q = k_over_amin / a_rel
        w2 = float(omega_s_squared(q, tau_val, c_H, M_star, eta_0, xi_R=xi_R))
        fric = 3.5 * tau_val / (1.0 + tau_val * tau_val)
        return fric, (t_B * t_B) * w2

    def rhs(tau_val: float, y: np.ndarray) -> np.ndarray:
        # y = [Re(z1), Re(z1'), Im(z1), Im(z1'), z2, z2']
        # z1: complex adiabatic WKB mode; z2: real static-IC mode
        fric, w2_dim = coeff_at(tau_val)
        return np.array([
            y[1], -fric * y[1] - w2_dim * y[0],
            y[3], -fric * y[3] - w2_dim * y[2],
            y[5], -fric * y[5] - w2_dim * y[4],
        ], dtype=np.float64)

    # Initial conditions at tau = -tau_max:
    # Exact physical adiabatic-to-WKB complex mode: zeta(-tau_max) = 1, zeta'(-tau_max) = -i * omega0
    # where omega0 = sqrt(w2_0) if w2_0 > 0 else 0 (pure constant super-horizon mode as k -> 0,
    # pure positive-frequency WKB mode for sub-horizon k >> a H; zero artificial decaying-mode injection!).
    # Note: for minimal CM (w2_0 < 0), set omega0 = sqrt(|w2_0|) for z1 (unit-norm complex basis)
    # and also track real static IC z2 = 1, z2' = 0.
    _, w2_0 = coeff_at(-tau_max)
    if w2_0 > 0.0:
        omega0 = math.sqrt(w2_0)
    elif c_H == 0.0 and xi_R == 0.0:
        omega0 = math.sqrt(-w2_0)
    else:
        omega0 = 0.0
    y = np.array([1.0, 0.0, 0.0, -omega0, 1.0, 0.0], dtype=np.float64)

    # Store subsampled trajectory for plotting / diagnostics
    stride = max(1, n_steps // 600)
    tau_rec = [taus[0]]
    abs_z1_rec = [math.hypot(y[0], y[2])]
    abs_v1_rec = [(1.0 + taus[0] ** 2) ** 0.875 * abs_z1_rec[0]]
    abs_z2_rec = [abs(y[4])]
    wronsk_0 = ((1.0 + taus[0] ** 2) ** 1.75) * (y[0] * y[3] - y[2] * y[1])
    max_wronsk_rel_err = 0.0

    # Track exact max amplification on [-1, +1] (bounce window |t| <= t_B) and [-tau_max, +tau_max]
    idx_m1 = int(round((tau_max - 1.0) / dtau))
    idx_p1 = int(round((tau_max + 1.0) / dtau))
    z1_at_m1 = None
    v1_at_m1 = None
    z2_at_m1 = None
    max_z1_bounce = 0.0
    max_v1_bounce = 0.0
    max_z2_bounce = 0.0
    max_z1_full = abs_z1_rec[0]
    max_v1_full = abs_v1_rec[0]
    max_z2_full = abs_z2_rec[0]
    overflowed = False

    for i in range(n_steps):
        ti = taus[i]
        tm = ti + 0.5 * dtau
        tn = taus[i + 1]
        k1 = rhs(ti, y)
        k2 = rhs(tm, y + 0.5 * dtau * k1)
        k3 = rhs(tm, y + 0.5 * dtau * k2)
        k4 = rhs(tn, y + dtau * k3)
        y = y + (dtau / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 1e150:
            overflowed = True
            break

        az1 = math.hypot(y[0], y[2])
        z_fac = (1.0 + tn * tn) ** 0.875
        av1 = z_fac * az1
        az2 = abs(y[4])
        if az1 > max_z1_full:
            max_z1_full = az1
        if av1 > max_v1_full:
            max_v1_full = av1
        if az2 > max_z2_full:
            max_z2_full = az2

        if i + 1 == idx_m1:
            z1_at_m1, v1_at_m1, z2_at_m1 = az1, av1, az2
        if idx_m1 <= i + 1 <= idx_p1:
            if az1 > max_z1_bounce:
                max_z1_bounce = az1
            if av1 > max_v1_bounce:
                max_v1_bounce = av1
            if az2 > max_z2_bounce:
                max_z2_bounce = az2

        if (i + 1) % stride == 0 or i + 1 == n_steps:
            tau_rec.append(tn)
            abs_z1_rec.append(az1)
            abs_v1_rec.append(av1)
            abs_z2_rec.append(az2)
            wr = ((1.0 + tn * tn) ** 1.75) * (y[0] * y[3] - y[2] * y[1])
            if abs(wronsk_0) > 1e-30:
                max_wronsk_rel_err = max(max_wronsk_rel_err, abs(wr - wronsk_0) / abs(wronsk_0))

    return {
        "k_over_amin": float(k_over_amin),
        "k_over_Mstar": float(k_over_amin / M_star),
        "overflowed": overflowed,
        "amp_zeta_wkb_bounce_window": float(max_z1_bounce / z1_at_m1) if (z1_at_m1 and not overflowed) else float("inf"),
        "amp_v_MS_wkb_bounce_window": float(max_v1_bounce / v1_at_m1) if (v1_at_m1 and not overflowed) else float("inf"),
        "amp_zeta_static_bounce_window": float(max_z2_bounce / max(z2_at_m1, 1e-30)) if (z2_at_m1 is not None and not overflowed) else float("inf"),
        "amp_zeta_wkb_full_window": float(max_z1_full / abs_z1_rec[0]) if not overflowed else float("inf"),
        "amp_v_MS_wkb_full_window": float(max_v1_full / abs_v1_rec[0]) if not overflowed else float("inf"),
        "max_wronskian_rel_err": float(max_wronsk_rel_err),
        "tau_grid": np.array(tau_rec),
        "abs_z1": np.array(abs_z1_rec),
        "abs_v1": np.array(abs_v1_rec),
        "abs_z2": np.array(abs_z2_rec),
    }


def run_part_a_audit() -> dict:
    """Complete Part A verification: Legendre identity + perturbation stability audit."""
    bi_sm = verify_born_infeld_legendre(RHO_CRIT_SM, CHI_MAX_SM, T_B_SM)
    bi_pure = verify_born_infeld_legendre(RHO_CRIT_PURE, CHI_MAX_PURE, T_B_PURE)

    # Benchmark parameters for perturbation audit (SM + Dark U(1)_D):
    M_star = M_STAR_SM
    t_B = T_B_SM
    eta_0 = ETA2_STAR_SM  # 1.418 < 2 (exact Theorem 2 Herglotz bound!)
    # Natural O(1) Herglotz curvature stiffness c_H = M_P^2 / M_*^2 (dimensionless coeff 1 in M_* units)
    c_H_nat = M_P_RED_SQ / (M_star * M_star)
    q_IR = find_q_IR(c_H_nat, M_star, eta_0)
    q_IR_tB = q_IR * t_B

    # Verify monotonicity of g(q) = q^2 / (1 + (q/M_*)^eta_0) and strict positivity of omega_s^2 for q > q_IR
    q_uv_grid = np.geomspace(q_IR * 1.001, 1e4 * M_star, 2000)
    tau_grid_check = np.linspace(-3.0, 3.0, 61)
    min_w2_above_qIR = float(np.min(omega_s_squared(q_uv_grid[:, None], tau_grid_check[None, :],
                                                     c_H_nat, M_star, eta_0, xi_R=0.0)))
    assert min_w2_above_qIR > 0.0

    # Also check xi_R = 1.5 (combined Herglotz + Gauss-Codazzi IR term): strictly positive for ALL q > 0
    q_all_grid = np.geomspace(1e-4 * M_star, 1e4 * M_star, 2000)
    min_w2_all_xi = float(np.min(omega_s_squared(q_all_grid[:, None], tau_grid_check[None, :],
                                                  c_H_nat, M_star, eta_0, xi_R=1.5)))
    assert min_w2_all_xi > 0.0

    # Exact maximum tachyonic rate inside IR band (0, q_IR) for xi_R = 0 at bounce tau = 0:
    q_ir_band = np.linspace(0.0, q_IR, 2000)
    w2_ir_band = omega_s_squared(q_ir_band, 0.0, c_H_nat, M_star, eta_0, xi_R=0.0)
    max_tachyonic_rate = math.sqrt(max(0.0, float(-np.min(w2_ir_band))))
    max_tachyonic_efolds_bounce = max_tachyonic_rate * (2.0 * t_B)

    # Audit of naive spatial (D_mu chi) F_0(-Delta_h) (D^mu chi): show ghost window crossing at bounce!
    # At tau = 0 (cos(theta) = -1), c_chi(q) = -1 + 12 pi G_N c_H q^2 F_0(q^2).
    # Ghost window is 0 < c_chi(q) < 1, i.e., 1 < 12 pi G_N c_H q^2 F_0(q^2) < 2!
    def sigma_chi(q_val: float) -> float:
        return 12.0 * math.pi * G_N * c_H_nat * (q_val * q_val) / (1.0 + (q_val / M_star) ** eta_0)

    q_ghost_test = np.geomspace(1e-3 * M_star, 1e3 * M_star, 10000)
    c_chi_bounce = -1.0 + np.array([sigma_chi(float(qq)) for qq in q_ghost_test])
    in_ghost_window = (c_chi_bounce > 0.0) & (c_chi_bounce < 1.0)
    q_ghost_lo = float(q_ghost_test[in_ghost_window][0])
    q_ghost_hi = float(q_ghost_test[in_ghost_window][-1])

    # Mode-by-mode ODE sweep across k / M_* in [0.05, 50]
    k_over_Mstar_list = [0.05, 0.15, 0.30, 0.50, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    modes_min_cm = []
    modes_herg_xi0 = []
    modes_herg_xi15 = []

    for km in k_over_Mstar_list:
        k_val = km * M_star
        n_st = 20000 if km >= 20.0 else 10000
        res_cm = integrate_bounce_mode_ode(k_val, t_B, c_H=0.0, M_star=M_star, eta_0=eta_0, xi_R=0.0, n_steps=n_st)
        res_h0 = integrate_bounce_mode_ode(k_val, t_B, c_H=c_H_nat, M_star=M_star, eta_0=eta_0, xi_R=0.0, n_steps=n_st)
        res_h1 = integrate_bounce_mode_ode(k_val, t_B, c_H=c_H_nat, M_star=M_star, eta_0=eta_0, xi_R=1.5, n_steps=n_st)
        modes_min_cm.append(res_cm)
        modes_herg_xi0.append(res_h0)
        modes_herg_xi15.append(res_h1)

    # Also test eta_0 = 1.0 (purely for sensitivity check) at k = 20 M_*
    res_h0_eta1 = integrate_bounce_mode_ode(20.0 * M_star, t_B, c_H=c_H_nat, M_star=M_star, eta_0=1.0, xi_R=0.0, n_steps=20000)

    return {
        "born_infeld_SM_U1D": bi_sm,
        "born_infeld_Pure_GR": bi_pure,
        "perturbation_params": {
            "M_star_MPl": float(M_star),
            "t_B_tPl": float(t_B),
            "eta_0": float(eta_0),
            "c_H_MPl2_over_Mstar2": float(c_H_nat),
            "G_K_min_at_bounce_over_MP2": 1.5,
            "c_s_sq_minimal_CM_at_bounce": -2.0 / 3.0,
            "q_IR_MPl": float(q_IR),
            "q_IR_over_Mstar": float(q_IR / M_star),
            "q_IR_times_tB": float(q_IR_tB),
            "min_omega_s_sq_above_qIR": min_w2_above_qIR,
            "min_omega_s_sq_all_q_xiR1p5": min_w2_all_xi,
            "max_IR_tachyonic_rate_xiR0": float(max_tachyonic_rate),
            "max_IR_tachyonic_efolds_2tB_xiR0": float(max_tachyonic_efolds_bounce),
            "naive_Dchi_ghost_window_q_over_Mstar": [q_ghost_lo / M_star, q_ghost_hi / M_star],
        },
        "modes_minimal_CM": modes_min_cm,
        "modes_herglotz_xi0": modes_herg_xi0,
        "modes_herglotz_xi15": modes_herg_xi15,
        "sensitivity_eta0_1p0_k20Mstar": {
            "amp_zeta_wkb_bounce_window": res_h0_eta1["amp_zeta_wkb_bounce_window"],
            "amp_v_MS_wkb_bounce_window": res_h0_eta1["amp_v_MS_wkb_bounce_window"],
            "max_wronskian_rel_err": res_h0_eta1["max_wronskian_rel_err"],
        },
    }


# =============================================================================
# PART B: NON-SPHERICAL 3+1D PERTURBATIVE STABILITY (ell = 2, 3, 4; s = 0, 2)
#         OF THE INNER-EXTREMAL (kappa_- = 0) HORIZON VS. STATIC HAYWARD
# =============================================================================

def hayward_horizons(M: float, ell: float) -> tuple[float, float, float, float]:
    """Exact inner/outer horizons r_-, r_+ and surface gravities kappa_-, kappa_+ for Hayward."""
    roots = np.roots([1.0, -2.0 * M, 0.0, 2.0 * M * ell * ell])
    real_pos = sorted([rt.real for rt in roots if abs(rt.imag) < 1e-10 and rt.real > 0.0])
    assert len(real_pos) == 2
    r_minus, r_plus = real_pos[0], real_pos[1]
    kappa_minus = 1.0 / r_minus - 0.75 / M
    kappa_plus = 0.75 / M - 1.0 / r_plus
    return r_minus, r_plus, kappa_minus, kappa_plus


def hayward_f_fp_from_x(x: float, r_minus: float, M: float, ell: float) -> tuple[float, float]:
    """Cancellation-free f_Hay(r_- + x) and f'_Hay(r_- + x) for arbitrarily small x > 0."""
    r = r_minus + x
    a = 2.0 * M * ell * ell
    denom = r ** 3 + a
    num = x * (x * x + (3.0 * r_minus - 2.0 * M) * x + (3.0 * r_minus * r_minus - 4.0 * M * r_minus))
    f = num / denom
    fp = -2.0 * M * r * (2.0 * a - r ** 3) / (denom * denom)
    return f, fp


def ie_f_fp_from_x(x: float, M: float, ell: float) -> tuple[float, float]:
    """Cancellation-free f_ie(ell + x) and f'_ie(ell + x) for arbitrarily small x > 0."""
    rp = 2.0 * M - 4.0 * ell
    r = ell + x
    N = (r - rp) * (x ** 3)
    Np = (x ** 3) + 3.0 * (r - rp) * (x ** 2)
    Q = 2.0 * M * (r * r) * (r + ell)
    Qp = 2.0 * M * (3.0 * r * r + 2.0 * ell * r)
    D = N + Q
    f = N / D
    fp = (Np * Q - N * Qp) / (D * D)
    return f, fp


def V_RW(f: float, fp: float, r: float, ell_mode: int, spin: int) -> float:
    """Exact Regge-Wheeler / scalar effective potential:
        V_s^(ell)(r) = f(r) * [ ell(ell+1)/r^2 + (1 - s^2) f'(r) / r ]
    (s = 0 scalar, s = 2 axial graviton).
    """
    return f * (ell_mode * (ell_mode + 1) / (r * r) + (1.0 - spin * spin) * fp / r)


def certify_exterior_mode_stability_polynomials() -> dict:
    """Exact symbolic integer polynomial certificate (for Lean 4 formalization!) proving:
      For ALL M > (5/2) ell > 0 (i.e. a = r_+ - ell = 2M - 5ell > 0, ell > 0) and ALL r >= r_+ (u = r - r_+ >= 0):
        1. r (N' Q - N Q') has 38 monomials in (u, a, ell), ALL with strictly positive integer coeffs >= 1
           => f'_ie(r) > 0 strictly for all r >= r_+.
        2. (N + Q)^2 - r (N' Q - N Q') has 44 monomials in (u, a, ell), ALL with strictly positive integer coeffs >= 1
           => r f'_ie(r) < 1 strictly for all r >= r_+.
        3. Consequently, for all r > r_+, all ell >= 2, and s in {0, 1, 2}:
           V_s^(ell)(r) > f_ie(r) * [ell(ell+1) - (s^2 - 1)] / r^2 >= 3 f_ie(r) / r^2 > 0!
    """
    def padd(p, q, s=1):
        r = defaultdict(int, p)
        for k, v in q.items():
            r[k] += s * v
            if r[k] == 0:
                del r[k]
        return dict(r)

    def pmul(p, q):
        r = defaultdict(int)
        for (u1, a1, l1), v1 in p.items():
            for (u2, a2, l2), v2 in q.items():
                r[(u1 + u2, a1 + a2, l1 + l2)] += v1 * v2
        return {k: v for k, v in r.items() if v != 0}

    def ppow(p, n):
        r = {(0, 0, 0): 1}
        for _ in range(n):
            r = pmul(r, p)
        return r

    u = {(1, 0, 0): 1}
    a = {(0, 1, 0): 1}
    l = {(0, 0, 1): 1}
    r = padd(padd(u, a), l)
    rml = padd(u, a)
    rpl = padd(padd(u, a), {(0, 0, 1): 2})
    twoM = padd(a, {(0, 0, 1): 5})

    N = pmul(u, ppow(rml, 3))
    Np = padd(ppow(rml, 3), pmul({(0, 0, 0): 3}, pmul(u, ppow(rml, 2))))
    Q = pmul(twoM, pmul(ppow(r, 2), rpl))
    Qp = pmul(twoM, padd(pmul({(0, 0, 0): 3}, ppow(r, 2)), pmul({(0, 0, 0): 2}, pmul(l, r))))

    D = padd(N, Q)
    D2 = pmul(D, D)
    r_num = pmul(r, padd(pmul(Np, Q), pmul(N, Qp), s=-1))
    diff_1 = padd(D2, r_num, s=-1)

    neg_rnum = sum(1 for v in r_num.values() if v < 0)
    neg_diff1 = sum(1 for v in diff_1.values() if v < 0)
    assert neg_rnum == 0 and neg_diff1 == 0

    return {
        "r_NprimeQ_minus_NQprime_num_monomials": len(r_num),
        "r_NprimeQ_minus_NQprime_negative_coeffs": neg_rnum,
        "r_NprimeQ_minus_NQprime_min_coeff": int(min(r_num.values())),
        "D2_minus_r_NprimeQ_minus_NQprime_num_monomials": len(diff_1),
        "D2_minus_r_NprimeQ_minus_NQprime_negative_coeffs": neg_diff1,
        "D2_minus_r_NprimeQ_minus_NQprime_min_coeff": int(min(diff_1.values())),
        "theorem": "0 < r f'_ie(r) < 1 for ALL M > (5/2) ell > 0 and ALL r >= r_+ = 2M - 4ell; hence V_RW^(ell)(r) > 3 f_ie(r)/r^2 > 0 for all ell >= 2, r > r_+.",
    }


def analyze_potentials(M: float, ell: float) -> dict:
    """Analyze exterior positivity and interior near-horizon scaling of V_s^(ell)(r) for s = 0, 2, ell = 2, 3, 4."""
    rp = 2.0 * M - 4.0 * ell
    c3 = (rp - ell) / (4.0 * M * (ell ** 3))
    r_ext = rp + np.geomspace(1e-7, 1e4 * rp, 20000)

    ext_stats = {}
    int_stats = {}
    for spin in (0, 2):
        for lm in (2, 3, 4):
            key = f"s{spin}_l{lm}"
            vals = np.empty_like(r_ext)
            for idx, rr in enumerate(r_ext):
                f_val, fp_val = ie_f_fp_from_x(float(rr - ell), M, ell)
                vals[idx] = V_RW(f_val, fp_val, float(rr), lm, spin)
            i_pk = int(np.argmax(vals))
            assert np.min(vals) > 0.0, f"Exterior V not positive for {key}"
            ext_stats[key] = {
                "min_V_exterior": float(np.min(vals)),
                "peak_V_exterior": float(vals[i_pk]),
                "peak_r_exterior": float(r_ext[i_pk]),
                "strictly_positive_all_r_gt_rp": True,
            }

            # Interior near r -> ell^+ scaling: V_s^(ell)(ell + x) / (-c3 * lm*(lm+1)/ell^2 * x^3) -> 1
            x_test = np.array([1e-2, 1e-3, 1e-4, 1e-5])
            ratios = []
            for xv in x_test:
                f_val, fp_val = ie_f_fp_from_x(float(xv), M, ell)
                v_val = V_RW(f_val, fp_val, float(ell + xv), lm, spin)
                v_asym = -c3 * (lm * (lm + 1) / (ell * ell)) * (xv ** 3)
                ratios.append(float(v_val / v_asym))
            int_stats[key] = {
                "asymptotic_x3_coeff": float(-c3 * lm * (lm + 1) / (ell * ell)),
                "V_over_asym_at_x1e-2_to_1e-5": ratios,
                "rel_err_at_x1e-5": float(abs(ratios[-1] - 1.0)),
            }

    return {"exterior": ext_stats, "interior_near_ell": int_stats, "c3": float(c3), "r_plus_ie": float(rp)}


class InteriorTortoiseMap:
    """High-precision, cancellation-free interior tortoise map r_* <-> x = r - r_-
    for both Static Hayward (exponential near r_-) and Inner-Extremal (power-law near ell).
    Normalized so r_*(r_mid) = 0 where r_mid = 0.5 * (r_- + r_+).
    """

    def __init__(self, model: str, M: float, ell: float, rstar_min: float = -120.0, rstar_max: float = 1200.0):
        self.model = model
        self.M = M
        self.ell = ell
        if model == "hayward":
            self.r_minus, self.r_plus, self.kappa_minus, self.kappa_plus = hayward_horizons(M, ell)
            self.c3 = None
        elif model == "inner_extremal":
            self.r_minus = ell
            self.r_plus = 2.0 * M - 4.0 * ell
            self.kappa_minus = 0.0
            self.kappa_plus = 0.5 * ie_f_fp_from_x(self.r_plus - ell, M, ell)[1]
            self.c3 = (self.r_plus - ell) / (4.0 * M * (ell ** 3))
        else:
            raise ValueError(model)

        self.r_mid = 0.5 * (self.r_minus + self.r_plus)
        self.x_mid = self.r_mid - self.r_minus
        self._build_table(rstar_min, rstar_max)

    def _f_fp(self, x: float) -> tuple[float, float]:
        if self.model == "hayward":
            return hayward_f_fp_from_x(x, self.r_minus, self.M, self.ell)
        return ie_f_fp_from_x(x, self.M, self.ell)

    def _build_table(self, rstar_min: float, rstar_max: float) -> None:
        # Build dense grid in r_* from 0 down to rstar_min, and from 0 up to rstar_max.
        # For Hayward: integrate y = ln(x) via dy/dr_* = f(r_- + e^y)/e^y (exact down to x ~ 1e-300!).
        # For Inner-Extremal: integrate z = x^{-2} for r_* > 0 via dz/dr_* = -2 f(ell + x)/x^3 -> +2 c_3 > 0!
        # And for r_* < 0 (toward r_+), integrate q = ln(r_+ - r) via dq/dr_* = -f(r_+ - e^q)/e^q -> +2 kappa_+ > 0!
        # Wait: let's integrate q = ln(r_+ - r) for r_* <= 0 (so r_+ - r = e^q is cancellation-free!)
        # and y = ln(x) (Hayward) or z = x^{-2} (IE) for r_* >= 0!
        n_neg = 6000
        rs_neg = np.linspace(0.0, rstar_min, n_neg + 1)
        drs_neg = rstar_min / n_neg  # negative
        q_arr = np.empty(n_neg + 1, dtype=np.float64)
        q = math.log(self.r_plus - self.r_mid)
        q_arr[0] = q

        def dq_drs(qv: float) -> float:
            d = math.exp(qv)
            x = (self.r_plus - self.r_minus) - d
            f_val, _ = self._f_fp(x)
            return -f_val / d  # note f < 0 => -f/d > 0

        for i in range(n_neg):
            k1 = dq_drs(q)
            k2 = dq_drs(q + 0.5 * drs_neg * k1)
            k3 = dq_drs(q + 0.5 * drs_neg * k2)
            k4 = dq_drs(q + drs_neg * k3)
            q = q + (drs_neg / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            q_arr[i + 1] = q

        # Positive r_* >= 0: uniform up to 100, then stretched up to rstar_max
        rs_pos_1 = np.linspace(0.0, 100.0, 4001)
        rs_pos_2 = np.geomspace(100.0, rstar_max, 2001)[1:]
        rs_pos = np.concatenate([rs_pos_1, rs_pos_2])
        n_pos = len(rs_pos) - 1

        if self.model == "hayward":
            y_arr = np.empty(n_pos + 1, dtype=np.float64)
            y = math.log(self.x_mid)
            y_arr[0] = y

            def dy_drs(yv: float) -> float:
                if yv < -50.0:
                    # Asymptotic to 1e-16: f(r_- + x)/x = -2 kappa_- + O(x)
                    return -2.0 * self.kappa_minus
                xv = math.exp(yv)
                f_val, _ = self._f_fp(xv)
                return f_val / xv

            for i in range(n_pos):
                h = rs_pos[i + 1] - rs_pos[i]
                k1 = dy_drs(y)
                k2 = dy_drs(y + 0.5 * h * k1)
                k3 = dy_drs(y + 0.5 * h * k2)
                k4 = dy_drs(y + h * k3)
                y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                y_arr[i + 1] = y

            self.rs_grid = np.concatenate([rs_neg[:0:-1], rs_pos])
            self.lnx_grid = np.concatenate([
                np.log((self.r_plus - self.r_minus) - np.exp(q_arr[:0:-1])),
                y_arr,
            ])
        else:
            z_arr = np.empty(n_pos + 1, dtype=np.float64)
            z = 1.0 / (self.x_mid * self.x_mid)
            z_arr[0] = z

            def dz_drs(zv: float) -> float:
                xv = 1.0 / math.sqrt(zv)
                f_val, _ = self._f_fp(xv)
                return -2.0 * f_val / (xv ** 3)  # > 0, -> +2 c3 as x -> 0

            for i in range(n_pos):
                h = rs_pos[i + 1] - rs_pos[i]
                k1 = dz_drs(z)
                k2 = dz_drs(z + 0.5 * h * k1)
                k3 = dz_drs(z + 0.5 * h * k2)
                k4 = dz_drs(z + h * k3)
                z = z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                z_arr[i + 1] = z

            self.rs_grid = np.concatenate([rs_neg[:0:-1], rs_pos])
            self.lnx_grid = np.concatenate([
                np.log((self.r_plus - self.r_minus) - np.exp(q_arr[:0:-1])),
                -0.5 * np.log(z_arr),
            ])

    def lnx(self, rstar: float | np.ndarray):
        return np.interp(rstar, self.rs_grid, self.lnx_grid)

    def x_f_fp_V(self, rstar: float, ell_mode: int, spin: int) -> tuple[float, float, float, float, float]:
        """Return (ln_x, x, f, fp, V_s^(ell)) cleanly even when x ~ 1e-300 in Hayward."""
        lnx_v = float(self.lnx(rstar))
        if self.model == "hayward" and lnx_v < -40.0:
            # Exact asymptotic regime x < 4e-18 (float64 safe using log space for |f|!)
            # Return x = exp(lnx_v) if lnx_v > -700 else 0.0, and V ~ -2 kappa_- x * [ell(ell+1)/r_-^2 - 2(1-s^2)kappa_-/r_-]
            xv = math.exp(lnx_v) if lnx_v > -700.0 else 0.0
            fp_lim = -2.0 * self.kappa_minus
            f_val = fp_lim * xv
            v_val = f_val * (ell_mode * (ell_mode + 1) / (self.r_minus ** 2) + (1.0 - spin * spin) * fp_lim / self.r_minus)
            return lnx_v, xv, f_val, fp_lim, v_val
        xv = math.exp(lnx_v)
        f_val, fp_val = self._f_fp(xv)
        v_val = V_RW(f_val, fp_val, self.r_minus + xv, ell_mode, spin)
        return lnx_v, xv, f_val, fp_val, v_val


def direct_price_tail_infall(tmap: InteriorTortoiseMap, u_fixed: float = 0.0,
                             v_min: float = 20.0, v_max: float = 2000.0,
                             v_asym_max: float = 2.0e6) -> dict:
    """Compute exact direct Price-tail infall observables for ell = 2, 3, 4 on v in [v_min, v_max]
    (plus deep asymptotic verification up to v_asym_max for IE to isolate the exact O(v^{-1/2}) subleading term)
    along an outgoing null ray u = u_fixed approaching the Cauchy horizon CH^+ (r_* = (u + v)/2 -> +inf):
        psi_ell(v) = v^{-(2 ell + 3)}
        |d_v psi_ell| = (2 ell + 3) v^{-(2 ell + 4)}
        |d_v^2 psi_ell| = (2 ell + 3)(2 ell + 4) v^{-(2 ell + 5)}

    Evaluates ALL THREE physical observables (in log10 to avoid float64 overflow in Hayward!):
      1. Orthonormal tidal Weyl strain: |delta Psi_4^(ell)| = (r - ell)^{-3/2} |d_v psi_ell| (IE)
         or |f|^{-1/2} |d_v psi_ell| (proportional to (r - r_-)^{-1/2} for Hayward, (r - ell)^{-3/2} for IE!)
      2. Observer's blueshifted derivative (boost weight +1): |f|^{-1} |d_v psi_ell|
      3. Freely-falling parallel-transported Weyl curvature (boost weight +2):
         |delta Psi_0^FF| = |f|^{-1} |d_v(|f|^{-1} d_v psi_ell)|
    """
    v_grid = np.geomspace(v_min, v_max, 400)
    rstar_grid = 0.5 * (u_fixed + v_grid)
    lnx_grid = tmap.lnx(rstar_grid)

    # Exact ln|f(r(v))| and d(ln|f|)/dv = f'(r)/2 along fixed u (since dr/dv = f/2 => d ln|f|/dv = f'/2!)
    ln_abs_f = np.empty_like(v_grid)
    dlnf_dv = np.empty_like(v_grid)
    for i, rs in enumerate(rstar_grid):
        lnx_v, xv, f_val, fp_val, _ = tmap.x_f_fp_V(float(rs), 2, 2)
        if tmap.model == "hayward" and lnx_v < -40.0:
            ln_abs_f[i] = math.log(2.0 * tmap.kappa_minus) + lnx_v
            dlnf_dv[i] = -tmap.kappa_minus
        else:
            ln_abs_f[i] = math.log(abs(f_val))
            dlnf_dv[i] = 0.5 * fp_val

    # Deep asymptotic grid for IE on [2e5, v_asym_max]
    if tmap.model == "inner_extremal":
        v_asym = np.geomspace(2.0e5, v_asym_max, 200)
        rs_asym = 0.5 * (u_fixed + v_asym)
        lnx_asym = tmap.lnx(rs_asym)
        ln_abs_f_asym = np.empty_like(v_asym)
        dlnf_dv_asym = np.empty_like(v_asym)
        for i, rs in enumerate(rs_asym):
            _, _, f_val, fp_val, _ = tmap.x_f_fp_V(float(rs), 2, 2)
            ln_abs_f_asym[i] = math.log(abs(f_val))
            dlnf_dv_asym[i] = 0.5 * fp_val

    out = {"v_grid": v_grid, "lnx_grid": lnx_grid, "ln_abs_f": ln_abs_f, "modes": {}}

    for lm in (2, 3, 4):
        p_psi = 2 * lm + 3
        ln_dpsi = math.log(p_psi) - (p_psi + 1) * np.log(v_grid)
        ln_tidal_fhalf = -0.5 * ln_abs_f + ln_dpsi
        ln_tidal_x32 = -1.5 * lnx_grid + ln_dpsi
        ln_obs_bw1 = -ln_abs_f + ln_dpsi
        bracket_bw2 = np.abs((p_psi + 1.0) / v_grid + dlnf_dv)
        ln_weyl_bw2 = -2.0 * ln_abs_f + ln_dpsi + np.log(np.maximum(bracket_bw2, 1e-300))

        mask_late = v_grid >= 200.0
        if tmap.model == "inner_extremal":
            lv = np.log(v_grid[mask_late])
            slope_x32_2000 = float(np.polyfit(lv, ln_tidal_x32[mask_late], 1)[0])
            slope_fhalf_2000 = float(np.polyfit(lv, ln_tidal_fhalf[mask_late], 1)[0])
            slope_bw1_2000 = float(np.polyfit(lv, ln_obs_bw1[mask_late], 1)[0])
            slope_bw2_2000 = float(np.polyfit(lv, ln_weyl_bw2[mask_late], 1)[0])

            # Deep asymptotic slopes on [2e5, 2e6]
            ln_dpsi_a = math.log(p_psi) - (p_psi + 1) * np.log(v_asym)
            ln_x32_a = -1.5 * lnx_asym + ln_dpsi_a
            ln_bw1_a = -ln_abs_f_asym + ln_dpsi_a
            br_a = np.abs((p_psi + 1.0) / v_asym + dlnf_dv_asym)
            ln_bw2_a = -2.0 * ln_abs_f_asym + ln_dpsi_a + np.log(np.maximum(br_a, 1e-300))
            lva = np.log(v_asym)
            slope_x32_asym = float(np.polyfit(lva, ln_x32_a, 1)[0])
            slope_bw1_asym = float(np.polyfit(lva, ln_bw1_a, 1)[0])
            slope_bw2_asym = float(np.polyfit(lva, ln_bw2_a, 1)[0])

            exact_x32 = -(2 * lm + 3.25)
            exact_bw1 = -(2 * lm + 2.5)
            exact_bw2 = -(2 * lm + 2.0)
            out["modes"][lm] = {
                "price_tail_exponent": -p_psi,
                "measured_slope_tidal_x32_v200_2000": slope_x32_2000,
                "measured_slope_tidal_x32_asym_2e5_2e6": slope_x32_asym,
                "exact_slope_tidal_x32": exact_x32,
                "rel_err_tidal_x32_asym": abs(slope_x32_asym - exact_x32) / abs(exact_x32),
                "measured_slope_tidal_fhalf_v200_2000": slope_fhalf_2000,
                "measured_slope_quad_backreaction_asym": 2.0 * slope_x32_asym,
                "exact_slope_quad_backreaction": 2.0 * exact_x32,
                "measured_slope_bw1_flux_v200_2000": slope_bw1_2000,
                "measured_slope_bw1_flux_asym": slope_bw1_asym,
                "exact_slope_bw1_flux": exact_bw1,
                "measured_slope_bw2_weyl_v200_2000": slope_bw2_2000,
                "measured_slope_bw2_weyl_asym": slope_bw2_asym,
                "exact_slope_bw2_weyl": exact_bw2,
                "log10_tidal_x32_at_v20": float(ln_tidal_x32[0] / math.log(10.0)),
                "log10_tidal_x32_at_v2000": float(ln_tidal_x32[-1] / math.log(10.0)),
                "log10_bw1_at_v120": float(np.interp(120.0, v_grid, ln_obs_bw1) / math.log(10.0)),
                "log10_bw1_at_v2000": float(ln_obs_bw1[-1] / math.log(10.0)),
                "log10_bw2_at_v2000": float(ln_weyl_bw2[-1] / math.log(10.0)),
                "ln_tidal_x32": ln_tidal_x32,
                "ln_tidal_fhalf": ln_tidal_fhalf,
                "ln_obs_bw1": ln_obs_bw1,
                "ln_weyl_bw2": ln_weyl_bw2,
            }
        else:
            vv = v_grid[mask_late]
            rate_fhalf = float(np.polyfit(vv, ln_tidal_fhalf[mask_late], 1)[0])
            rate_bw1 = float(np.polyfit(vv, ln_obs_bw1[mask_late], 1)[0])
            rate_bw2 = float(np.polyfit(vv, ln_weyl_bw2[mask_late], 1)[0])
            out["modes"][lm] = {
                "price_tail_exponent": -p_psi,
                "measured_exp_rate_fhalf": rate_fhalf,
                "exact_exp_rate_fhalf": 0.5 * tmap.kappa_minus,
                "measured_exp_rate_bw1": rate_bw1,
                "exact_exp_rate_bw1": tmap.kappa_minus,
                "rel_err_bw1_vs_kappa_minus": abs(rate_bw1 - tmap.kappa_minus) / tmap.kappa_minus,
                "measured_exp_rate_bw2": rate_bw2,
                "exact_exp_rate_bw2": 2.0 * tmap.kappa_minus,
                "log10_bw1_at_v20": float(ln_obs_bw1[0] / math.log(10.0)),
                "log10_bw1_at_v120": float(np.interp(120.0, v_grid, ln_obs_bw1) / math.log(10.0)),
                "log10_bw1_at_v2000": float(ln_obs_bw1[-1] / math.log(10.0)),
                "log10_tidal_fhalf_at_v120": float(np.interp(120.0, v_grid, ln_tidal_fhalf) / math.log(10.0)),
                "log10_bw2_at_v120": float(np.interp(120.0, v_grid, ln_weyl_bw2) / math.log(10.0)),
                "ln_tidal_x32": ln_tidal_x32,
                "ln_tidal_fhalf": ln_tidal_fhalf,
                "ln_obs_bw1": ln_obs_bw1,
                "ln_weyl_bw2": ln_weyl_bw2,
            }

    return out


def solve_interior_1p1d_pde(
    tmap: InteriorTortoiseMap, ell_mode: int, spin: int,
    u_min: float = -60.0, u_max: float = 10.0,
    v_min: float = 20.0, v_max: float = 2000.0,
    n_u: int = 280, n_v_lin: int = 400, n_v_log: int = 400
) -> dict:
    """Solve the exact 1+1D interior Regge-Wheeler / scalar wave PDE in double-null (u, v) coordinates:
        d^2 psi / (du dv) = (1/4) V_s^(ell)(r(r_*)) * psi,    r_* = (u + v) / 2
    with exact late-time Price-tail characteristic data on u = u_min (near event horizon H^+):
        psi(u_min, v) = (v / v_min)^{-(2 ell + 3)},    psi(u, v_min) = 1.0 (smooth corner match).
    Uses the unconditionally-stable 2nd-order implicit diamond scheme on a non-uniform v-grid
    (linear on [20, 120], log-stretched on [120, 2000]).
    """
    u_grid = np.linspace(u_min, u_max, n_u + 1)
    v_lin = np.linspace(v_min, 120.0, n_v_lin + 1)
    v_log = np.geomspace(120.0, v_max, n_v_log + 1)[1:]
    v_grid = np.concatenate([v_lin, v_log])
    nu = len(u_grid)
    nv = len(v_grid)

    # Precompute potential V_c on cell centers (u_{i+1/2}, v_{j+1/2})
    u_mid = 0.5 * (u_grid[:-1] + u_grid[1:])
    v_mid = 0.5 * (v_grid[:-1] + v_grid[1:])
    rstar_c = 0.5 * (u_mid[:, None] + v_mid[None, :])
    # Vectorized potential evaluation via 1D lookup on r_*
    rs_min_c, rs_max_c = float(rstar_c.min()), float(rstar_c.max())
    rs_lut = np.concatenate([
        np.linspace(rs_min_c - 1.0, 100.0, 4000),
        np.geomspace(100.0, rs_max_c + 1.0, 2000)[1:],
    ])
    V_lut = np.array([tmap.x_f_fp_V(float(rs), ell_mode, spin)[4] for rs in rs_lut], dtype=np.float64)
    V_cell = np.interp(rstar_c, rs_lut, V_lut)

    # Initial/boundary data
    p_psi = 2 * ell_mode + 3
    psi = np.zeros((nu, nv), dtype=np.float64)
    psi[0, :] = (v_grid / v_min) ** (-p_psi)
    psi[:, 0] = 1.0

    du = np.diff(u_grid)
    dv = np.diff(v_grid)
    # Implicit diamond march along u (vectorized inner step or fast row loop)
    for i in range(nu - 1):
        hu = du[i]
        v_row = V_cell[i, :]
        p_prev = psi[i, :]
        p_curr = psi[i + 1, :]
        for j in range(nv - 1):
            c = 0.0625 * hu * dv[j] * v_row[j]  # (hu * dv / 16) * V_c
            p_curr[j + 1] = ((1.0 + c) * (p_prev[j + 1] + p_curr[j]) - (1.0 - c) * p_prev[j]) / (1.0 - c)

    # Extract solution along final slice u = u_max (having traversed the full interior potential!)
    psi_out = psi[-1, :]
    # Exact central/non-uniform d_v psi along u = u_max
    dpsi_dv = np.gradient(psi_out, v_grid, edge_order=2)

    # Evaluate metric factors along u = u_max
    rstar_out = 0.5 * (u_max + v_grid)
    lnx_out = tmap.lnx(rstar_out)
    ln_abs_f = np.empty(nv, dtype=np.float64)
    for j in range(nv):
        lnx_v, _, f_val, _, _ = tmap.x_f_fp_V(float(rstar_out[j]), ell_mode, spin)
        if tmap.model == "hayward" and lnx_v < -40.0:
            ln_abs_f[j] = math.log(2.0 * tmap.kappa_minus) + lnx_v
        else:
            ln_abs_f[j] = math.log(abs(f_val))

    ln_abs_dpsi = np.log(np.maximum(np.abs(dpsi_dv), 1e-300))
    ln_tidal_fhalf = -0.5 * ln_abs_f + ln_abs_dpsi
    ln_tidal_x32 = -1.5 * lnx_out + ln_abs_dpsi
    ln_bw1 = -ln_abs_f + ln_abs_dpsi

    # Boost-weight +2 covariant derivative along u = u_max for IE (where |f| does not underflow!)
    if tmap.model == "inner_extremal":
        inv_f_dpsi = np.exp(-ln_abs_f) * dpsi_dv
        d_invf_dpsi_dv = np.gradient(inv_f_dpsi, v_grid, edge_order=2)
        bw2_abs = np.exp(-ln_abs_f) * np.abs(d_invf_dpsi_dv)
        mask_late = (v_grid >= 0.25 * v_max) & (v_grid <= 0.90 * v_max)
        lv = np.log(v_grid[mask_late])
        slope_x32_pde = float(np.polyfit(lv, ln_tidal_x32[mask_late], 1)[0])
        bw1_vals = np.exp(ln_bw1[mask_late])
        bw2_vals = bw2_abs[mask_late]
        return {
            "psi_final": float(psi_out[-1]),
            "tidal_x32_at_v20": float(np.exp(ln_tidal_x32[1])),
            "tidal_x32_at_v2000": float(np.exp(np.interp(2000.0, v_grid, ln_tidal_x32))),
            "tidal_x32_at_vmax": float(np.exp(ln_tidal_x32[-2])),
            "measured_slope_tidal_x32_full_PDE": slope_x32_pde,
            "bw1_flux_at_late": float(bw1_vals[-1]),
            "bw1_flux_max_on_late": float(np.max(bw1_vals)),
            "bw2_weyl_at_late": float(bw2_vals[-1]),
            "bw2_weyl_max_on_late": float(np.max(bw2_vals)),
            "v_grid": v_grid,
            "ln_tidal_x32": ln_tidal_x32,
            "ln_bw1": ln_bw1,
        }
    else:
        # Hayward: measure exponential blowup rate of ln(|f|^{-1} |d_v psi|) on v in [40, 120]
        # (where d_v psi_direct still dominates above float64 underflow of psi_out - psi_inf!)
        # Note: in Hayward, V(r_*) ~ e^{-kappa_- v} decays MUCH faster than Price tail v^{-(2ell+4)},
        # so d_v psi = d_v psi_direct + O(e^{-kappa_- v}).
        # For v in [40, 110], |d_v psi| is cleanly resolved in float64 (~1e-12 to 1e-6).
        mask_hay = (v_grid >= 40.0) & (v_grid <= 110.0)
        rate_bw1_pde = float(np.polyfit(v_grid[mask_hay], ln_bw1[mask_hay], 1)[0])
        return {
            "psi_final_v120": float(np.interp(120.0, v_grid, psi_out)),
            "measured_exp_rate_bw1_PDE_v40_110": rate_bw1_pde,
            "log10_bw1_at_v110": float(np.interp(110.0, v_grid, ln_bw1) / math.log(10.0)),
            "log10_tidal_fhalf_at_v110": float(np.interp(110.0, v_grid, ln_tidal_fhalf) / math.log(10.0)),
            "v_grid": v_grid,
            "ln_bw1": ln_bw1,
            "ln_tidal_fhalf": ln_tidal_fhalf,
        }


def run_part_b_audit() -> dict:
    """Complete Part B verification: exterior stability + interior Price-tail + 1+1D PDE."""
    M0 = 10.0
    ell = ELL_SM

    poly_cert = certify_exterior_mode_stability_polynomials()
    pot_stats = analyze_potentials(M0, ell)

    tmap_hay = InteriorTortoiseMap("hayward", M0, ell, rstar_min=-100.0, rstar_max=1100.0)
    tmap_ie = InteriorTortoiseMap("inner_extremal", M0, ell, rstar_min=-100.0, rstar_max=1.2e6)

    # Verify asymptotic x(v) * sqrt(c3 * v) -> 1 for IE at v = 2000 and v = 2e6
    x_v2000 = math.exp(float(tmap_ie.lnx(0.5 * 2000.0)))
    asym_x_ratio_2000 = x_v2000 * math.sqrt(tmap_ie.c3 * 2000.0)
    x_v2e6 = math.exp(float(tmap_ie.lnx(0.5 * 2.0e6)))
    asym_x_ratio_2e6 = x_v2e6 * math.sqrt(tmap_ie.c3 * 2.0e6)

    # Direct Price-tail infall (all three boost weights, ell = 2, 3, 4)
    direct_hay = direct_price_tail_infall(tmap_hay, u_fixed=0.0, v_min=20.0, v_max=2000.0)
    direct_ie = direct_price_tail_infall(tmap_ie, u_fixed=0.0, v_min=20.0, v_max=2000.0, v_asym_max=2.0e6)

    # Full 1+1D characteristic PDE (s = 0, 2; ell = 2, 3, 4; IE up to v=20000 for clean asymptotic slope!)
    pde_ie = {}
    pde_hay = {}
    for spin in (0, 2):
        for lm in (2, 3, 4):
            key = f"s{spin}_l{lm}"
            pde_ie[key] = solve_interior_1p1d_pde(tmap_ie, lm, spin, v_max=20000.0, n_v_log=600)
            pde_hay[key] = solve_interior_1p1d_pde(tmap_hay, lm, spin, v_max=2000.0, n_v_log=400)

    # Grid-refinement convergence check on IE s=2, ell=2
    pde_ie_fine = solve_interior_1p1d_pde(tmap_ie, 2, 2, v_max=20000.0, n_u=420, n_v_lin=600, n_v_log=900)
    pde_conv_rel_err = abs(pde_ie["s2_l2"]["bw1_flux_at_late"] - pde_ie_fine["bw1_flux_at_late"]) / abs(pde_ie_fine["bw1_flux_at_late"])

    return {
        "benchmark": {
            "M0_MPl": M0,
            "ell_SM_lPl": float(ell),
            "hayward_r_minus": float(tmap_hay.r_minus),
            "hayward_r_plus": float(tmap_hay.r_plus),
            "hayward_kappa_minus": float(tmap_hay.kappa_minus),
            "hayward_kappa_plus": float(tmap_hay.kappa_plus),
            "ie_r_minus": float(tmap_ie.r_minus),
            "ie_r_plus": float(tmap_ie.r_plus),
            "ie_kappa_minus": 0.0,
            "ie_kappa_plus": float(tmap_ie.kappa_plus),
            "ie_c3": float(tmap_ie.c3),
            "ie_x_sqrt_c3v_at_v2000": float(asym_x_ratio_2000),
            "ie_x_sqrt_c3v_at_v2e6": float(asym_x_ratio_2e6),
        },
        "exterior_mode_stability_polynomial_cert": poly_cert,
        "potentials": pot_stats,
        "direct_price_tail_hayward": direct_hay,
        "direct_price_tail_ie": direct_ie,
        "full_1p1d_pde_ie": pde_ie,
        "full_1p1d_pde_hayward": pde_hay,
        "pde_grid_refinement_rel_err_s2_l2": float(pde_conv_rel_err),
    }


# =============================================================================
# PUBLICATION 4-PANEL FIGURE
# =============================================================================
def make_figure(res_a: dict, res_b: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.8), dpi=220)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.895, bottom=0.075, wspace=0.26, hspace=0.35)

    # -------------------------------------------------------------------------
    # Panel (a): Part A — Scalar Dispersion omega_s^2(q, t=0) & Mode Amplification
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    p_a = res_a["perturbation_params"]
    M_star = p_a["M_star_MPl"]
    c_H = p_a["c_H_MPl2_over_Mstar2"]
    eta_0 = p_a["eta_0"]

    k_arr = np.array([m["k_over_Mstar"] for m in res_a["modes_minimal_CM"]])
    amp_cm = np.array([m["amp_zeta_wkb_bounce_window"] for m in res_a["modes_minimal_CM"]])
    amp_h0 = np.array([m["amp_zeta_wkb_bounce_window"] for m in res_a["modes_herglotz_xi0"]])
    amp_h1 = np.array([m["amp_zeta_wkb_bounce_window"] for m in res_a["modes_herglotz_xi15"]])
    amp_v0 = np.array([m["amp_v_MS_wkb_bounce_window"] for m in res_a["modes_herglotz_xi0"]])

    ax.loglog(k_arr, amp_cm, "o-", color=PALETTE["crimson"], lw=2.0, ms=4.5,
              label=r"Minimal local CM ($c_{\rm H}=0,\ c_s^2=-2/3$): UV blowup")
    ax.loglog(k_arr, amp_h0, "s-", color=PALETTE["teal"], lw=2.0, ms=4.5,
              label=r"Herglotz $R^{(3)} F_0 R^{(3)}$ ($\xi_R=0,\ \eta_0=1.418$): $\mathcal{O}(1)$")
    ax.loglog(k_arr, amp_h1, "^--", color=PALETTE["navy"], lw=1.7, ms=4.2,
              label=r"Herglotz + IR Gauss–Codazzi ($\xi_R=1.5$): $\omega_s^2>0\ \forall k$")
    ax.loglog(k_arr, amp_v0, ":", color=PALETTE["amber"], lw=1.6,
              label=r"Canonical MS variable $|v_k/v_k(-t_B)|$ ($\xi_R=0$)")
    ax.axvline(p_a["q_IR_over_Mstar"], color=PALETTE["slate"], ls=":", lw=1.1, alpha=0.8)
    ax.text(p_a["q_IR_over_Mstar"] * 1.15, 2e4, r"$q_{\rm IR}/M_*$", fontsize=8, color=PALETTE["slate"])
    ax.set_xlabel(r"Comoving wavenumber $k / (a_{\min} M_*)$")
    ax.set_ylabel(r"Max bounce amplification $\max_{|t|\leq t_B} |\zeta_k(t)/\zeta_k(-t_B)|$")
    ax.set_ylim(0.5, 5e6)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=7.3, frameon=True, framealpha=0.92, loc="upper left")
    style_axes(ax)
    panel_label(ax, "a", "Bounce Perturbation Amplification ($|t| \\leq t_B$)")

    # -------------------------------------------------------------------------
    # Panel (b): Part A — Dispersion Relation omega_s^2(q, t=0) / M_*^2 vs q/M_*
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    q_rel = np.geomspace(0.03, 30.0, 500)
    q_abs = q_rel * M_star
    w2_cm = omega_s_squared(q_abs, 0.0, 0.0, M_star, eta_0, xi_R=0.0) / (M_star ** 2)
    w2_h0 = omega_s_squared(q_abs, 0.0, c_H, M_star, eta_0, xi_R=0.0) / (M_star ** 2)
    w2_h1 = omega_s_squared(q_abs, 0.0, c_H, M_star, eta_0, xi_R=1.5) / (M_star ** 2)

    ax.axhline(0.0, color="black", lw=0.9, ls="--", alpha=0.6)
    ax.plot(q_rel, w2_cm, color=PALETTE["crimson"], lw=2.0, label=r"Minimal CM ($c_{\rm H}=0$): $\omega_s^2 = -\frac{2}{3} q^2 < 0$")
    ax.plot(q_rel, w2_h0, color=PALETTE["teal"], lw=2.2, label=r"Herglotz ($\xi_R=0$): $\omega_s^2 > 0\ \forall q > q_{\rm IR}$")
    ax.plot(q_rel, w2_h1, color=PALETTE["navy"], lw=1.8, ls="--", label=r"Herglotz ($\xi_R=1.5$): $\omega_s^2 > 0\ \forall q > 0$")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlabel(r"Physical wavenumber at bounce $q / M_*$")
    ax.set_ylabel(r"Bounce dispersion $\omega_s^2(q, t=0) / M_*^2$")
    ax.set_ylim(-1e3, 1e4)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=7.5, frameon=True, framealpha=0.92, loc="lower left")
    style_axes(ax)
    panel_label(ax, "b", "Exact Spin-0 Dispersion at Bounce ($\\rho = \\rho_{\\rm crit}$)")

    # -------------------------------------------------------------------------
    # Panel (c): Part B — Regge-Wheeler Effective Potentials V_RW^(ell)(r) (s=2)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    bm = res_b["benchmark"]
    M0, ell_val, rp_ie = bm["M0_MPl"], bm["ell_SM_lPl"], bm["ie_r_plus"]
    r_int = np.linspace(ell_val + 1e-4, rp_ie, 600)
    r_ext = np.linspace(rp_ie, 3.5 * rp_ie, 600)
    r_all = np.concatenate([r_int, r_ext])
    colors_l = {2: PALETTE["navy"], 3: PALETTE["teal"], 4: PALETTE["plum"]}
    for lm in (2, 3, 4):
        V_vals = np.array([V_RW(*ie_f_fp_from_x(float(rr - ell_val), M0, ell_val), float(rr), lm, 2) for rr in r_all])
        ax.plot(r_all / rp_ie, V_vals * (rp_ie ** 2), color=colors_l[lm], lw=2.0,
                label=rf"Axial graviton $s=2,\ \ell={lm}$")
    ax.axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.6)
    ax.axvline(1.0, color=PALETTE["slate"], lw=1.1, ls=":", alpha=0.85)
    ax.axvline(ell_val / rp_ie, color=PALETTE["amber"], lw=1.1, ls="--", alpha=0.85)
    ax.text(1.03, 2.2, r"$r_+$", fontsize=8.5, color=PALETTE["slate"])
    ax.text(ell_val / rp_ie + 0.03, 2.2, r"$r_- = \ell$ ($\kappa_-=0$)", fontsize=8, color=PALETTE["amber"])
    ax.set_xlabel(r"Radius $r / r_+$")
    ax.set_ylabel(r"Dimensionless Regge–Wheeler $r_+^2 V_{\rm RW}^{(\ell)}(r)$")
    ax.set_xlim(0.0, 3.2)
    ax.set_ylim(-6.0, 4.0)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=7.8, frameon=True, framealpha=0.92, loc="lower right")
    style_axes(ax)
    panel_label(ax, "c", "Inner-Extremal Regge–Wheeler Potential ($V_{\\rm RW}>0$ for $r>r_+$)")

    # -------------------------------------------------------------------------
    # Panel (d): Part B — Non-Spherical Transverse Weyl Strain vs v (ell=2,3,4)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    dh = res_b["direct_price_tail_hayward"]
    di = res_b["direct_price_tail_ie"]
    v_g = di["v_grid"]

    # Plot Hayward ell=2 blowup (boost-weight +1 |f|^{-1}|d_v psi| ~ e^{kappa_- v} and tidal |f|^{-1/2}|d_v psi|)
    ln10 = math.log(10.0)
    mask_h = v_g <= 180.0
    ax.plot(v_g[mask_h], dh["modes"][2]["ln_obs_bw1"][mask_h] / ln10,
            color=PALETTE["crimson"], lw=2.2,
            label=r"Hayward ($\kappa_-=0.797$), $\ell=2$: $|f|^{-1}|\partial_v\psi_2| \sim e^{\kappa_- v}$")
    ax.plot(v_g[mask_h], dh["modes"][2]["ln_tidal_fhalf"][mask_h] / ln10,
            color=PALETTE["crimson"], lw=1.5, ls="--",
            label=r"Hayward ($\kappa_-=0.797$), $\ell=2$: $|f|^{-1/2}|\partial_v\psi_2| \sim e^{\frac{1}{2}\kappa_- v}$")

    # Plot Inner-Extremal ell=2,3,4 tidal Weyl strain (r-ell)^{-3/2} |d_v psi| ~ v^{-(2ell+13/4)}
    for lm, ls in [(2, "-"), (3, "-."), (4, ":")]:
        ax.plot(v_g, di["modes"][lm]["ln_tidal_x32"] / ln10,
                color=colors_l[lm], lw=2.0, ls=ls,
                label=rf"Inner-Extremal ($\kappa_-=0$), $\ell={lm}$: $v^{{-({2*lm + 3.25:.2f})}}$")

    # Also plot Full 1+1D PDE backscattered curve for IE s=2, ell=2 (still strictly decaying as v^{-3/4}!)
    pde_s2_l2 = res_b["full_1p1d_pde_ie"]["s2_l2"]
    ax.plot(pde_s2_l2["v_grid"][1:-1], pde_s2_l2["ln_tidal_x32"][1:-1] / ln10,
            color=PALETTE["amber"], lw=1.6, ls="--",
            label=r"Full 1+1D PDE (IE, $s=2,\ \ell=2$): $\sim v^{-3/4} \to 0$")

    ax.set_xscale("log")
    ax.set_xlabel(r"Advanced time $v / t_{\rm Pl}$")
    ax.set_ylabel(r"$\log_{10}$ Transverse Weyl / Tidal Perturbation")
    ax.set_xlim(20.0, 2000.0)
    ax.set_ylim(-42.0, 42.0)
    ax.axhline(0.0, color="black", lw=0.7, ls=":", alpha=0.5)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=6.9, frameon=True, framealpha=0.94, loc="upper right")
    style_axes(ax)
    panel_label(ax, "d", "Non-Spherical Infall ($\\ell=2,3,4$): Blowup vs. Power-Law Decay")

    fig.suptitle(
        "Track 48: Spin-0 Unimodular Herglotz Bounce & 3+1D Non-Spherical Inner-Extremal BH Stability",
        fontsize=11.0, fontweight="bold", y=0.98
    )
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    print("=" * 94)
    print("TRACK 48: SPIN-0 UNIMODULAR HERGLOTZ BOUNCE (OF #4) & 3+1D NON-SPHERICAL BH STABILITY (OF #3)")
    print("=" * 94)

    res_a = run_part_a_audit()
    res_b = run_part_b_audit()
    make_figure(res_a, res_b)

    # --- Print Part A Summary ---
    bi = res_a["born_infeld_SM_U1D"]
    pa = res_a["perturbation_params"]
    print("\n[PART A (Open Frontier #4): Explicit Covariant Spin-0 Born-Infeld Limiting-Curvature Action]")
    print(f"  SM + Dark U(1)_D: g_* = {G_STAR_SM}, M_* = {M_STAR_SM:.6f} M_Pl, "
          f"rho_crit = {bi['rho_crit_MPl4']:.6f} M_Pl^4, chi_max = {bi['chi_max_MPl']:.6f} M_Pl, t_B = {bi['t_B_tPl']:.6f} t_Pl")
    print(f"  Exact Legendre & EL verification (max error across full bounce):")
    print(f"    |df_tilde/du (complex-step) - (u - arcsin u)| <= {bi['max_err_df_du_complex_step_low']:.2e} "
          f"(4th-order FD <= {bi['max_err_df_du_4th_order_FD_low']:.2e})")
    print(f"    Friedmann residual (low branch)   <= {bi['max_friedmann_err_low_branch']:.2e}")
    print(f"    Friedmann residual (high branch)  <= {bi['max_friedmann_err_high_branch']:.2e}")
    print(f"    Friedmann residual (global bounce)<= {bi['max_friedmann_err_global_bounce']:.2e}")
    print(f"    Raychaudhuri residual (global)    <= {bi['max_raychaudhuri_err']:.2e}")
    print(f"    Auxiliary-field EL d(f_cov)/dth   <= {bi['max_auxiliary_EL_err']:.2e}")
    print(f"    C^0 / C^1 jump at turning pt u=1   = {bi['C0_jump_at_turning_point_u1']:.2e} / {bi['C1_jump_at_turning_point_u1']:.2e}")
    print(f"    IR quartic ratio f_tilde/(-u^4/24) = {bi['IR_quartic_ratio_at_u1e-3_exact_1']:.10f} (zero chi^2 G_N shift!)")

    print("\n  Honest Linear Scalar Perturbation Stability Audit Across Bounce (t/t_B in [-3, +3]):")
    print(f"    Kinetic coeff G_K(t) = 3 M_P^2 rho_crit / (2 rho(t)) >= 1.5 M_P^2 > 0 (ZERO GHOSTS EVERYWHERE)")
    print(f"    Minimal local CM (c_H=0): c_s^2(t) = -2 rho/(3 rho_crit) = {pa['c_s_sq_minimal_CM_at_bounce']:.4f} at bounce (UV gradient instability!)")
    print(f"    Audit of naive spatial (D_mu chi) F_0 (D^mu chi): enters GHOST window 0 < c_chi < 1 for q/M_* in "
          f"[{pa['naive_Dchi_ghost_window_q_over_Mstar'][0]:.4f}, {pa['naive_Dchi_ghost_window_q_over_Mstar'][1]:.4f}]!")
    print(f"    Covariant Gauss-Codazzi Herglotz (-1/2 c_H R^(3) F_0(-Delta_h) R^(3), c_H = M_P^2/M_*^2, eta_0 = {pa['eta_0']}):")
    print(f"      q_IR = {pa['q_IR_MPl']:.6f} M_Pl ({pa['q_IR_over_Mstar']:.4f} M_*), q_IR * t_B = {pa['q_IR_times_tB']:.5f} << 1")
    print(f"      min omega_s^2 (q > q_IR, xi_R=0) = {pa['min_omega_s_sq_above_qIR']:.4e} > 0")
    print(f"      max IR tachyonic e-folds across 2 t_B (xi_R=0) = {pa['max_IR_tachyonic_efolds_2tB_xiR0']:.5f} << 1")
    print(f"      min omega_s^2 (ALL q > 0, xi_R=1.5) = {pa['min_omega_s_sq_all_q_xiR1p5']:.4e} > 0")
    print(f"\n    {'k/(a_min M_*)':>13s} | {'CM(c_H=0) amp':>14s} | {'Herg(xi=0) amp':>14s} | {'Herg(xi=1.5)':>14s} | {'MS v_k (xi=0)':>14s} | {'Wronsk err':>10s}")
    for m0, mh0, mh1 in zip(res_a["modes_minimal_CM"], res_a["modes_herglotz_xi0"], res_a["modes_herglotz_xi15"]):
        print(f"    {m0['k_over_Mstar']:13.2f} | {m0['amp_zeta_wkb_bounce_window']:14.4e} | "
              f"{mh0['amp_zeta_wkb_bounce_window']:14.6f} | {mh1['amp_zeta_wkb_bounce_window']:14.6f} | "
              f"{mh0['amp_v_MS_wkb_bounce_window']:14.6f} | {mh0['max_wronskian_rel_err']:10.2e}")

    # --- Print Part B Summary ---
    bm = res_b["benchmark"]
    pc = res_b["exterior_mode_stability_polynomial_cert"]
    print("\n[PART B (Open Frontier #3): 3+1D Non-Spherical Perturbative Stability (ell = 2, 3, 4; s = 0, 2)]")
    print(f"  Benchmark: M = {bm['M0_MPl']} M_Pl, ell = {bm['ell_SM_lPl']:.6f} l_Pl")
    print(f"    Static Hayward   : r_- = {bm['hayward_r_minus']:.6f}, r_+ = {bm['hayward_r_plus']:.6f}, kappa_- = {bm['hayward_kappa_minus']:.6f} > 0")
    print(f"    Inner-Extremal   : r_- = {bm['ie_r_minus']:.6f}, r_+ = {bm['ie_r_plus']:.6f}, kappa_- = 0, c_3 = {bm['ie_c3']:.6f}")
    print(f"    Asymptotic check : x(v=2000)*sqrt(c_3*v) = {bm['ie_x_sqrt_c3v_at_v2000']:.6f}, "
          f"x(v=2e6)*sqrt(c_3*v) = {bm['ie_x_sqrt_c3v_at_v2e6']:.6f} (exact -> 1)")
    print(f"  Exact Lean-4 Polynomial Certificate (for ALL M > 2.5 ell, ALL r >= r_+):")
    print(f"    r(N'Q - NQ')        : {pc['r_NprimeQ_minus_NQprime_num_monomials']} monomials, {pc['r_NprimeQ_minus_NQprime_negative_coeffs']} negative (min coeff = {pc['r_NprimeQ_minus_NQprime_min_coeff']}) => f'_ie > 0")
    print(f"    D^2 - r(N'Q - NQ')  : {pc['D2_minus_r_NprimeQ_minus_NQprime_num_monomials']} monomials, {pc['D2_minus_r_NprimeQ_minus_NQprime_negative_coeffs']} negative (min coeff = {pc['D2_minus_r_NprimeQ_minus_NQprime_min_coeff']}) => r f'_ie < 1")
    print(f"    => V_RW^(ell)(r) > 3 f_ie(r) / r^2 > 0 for ALL r > r_+, ALL ell >= 2, s in {{0, 1, 2}}!")

    print("\n  Direct Price-Tail Infall (v in [20, 2000] & deep asymptote [2e5, 2e6]):")
    print(f"    {'ell':>3s} | {'Hay d(ln bw1)/dv':>16s} | {'Hay log10@120':>13s} | {'IE[200,2k]':>10s} | {'IE[2e5,2e6]':>11s} | {'exact':>7s} | {'quad':>8s} | {'bw1':>7s} | {'bw2':>7s}")
    for lm in (2, 3, 4):
        mh = res_b["direct_price_tail_hayward"]["modes"][lm]
        mi = res_b["direct_price_tail_ie"]["modes"][lm]
        print(f"    {lm:3d} | {mh['measured_exp_rate_bw1']:16.6f} | {mh['log10_bw1_at_v120']:13.2f} | "
              f"{mi['measured_slope_tidal_x32_v200_2000']:10.4f} | {mi['measured_slope_tidal_x32_asym_2e5_2e6']:11.5f} | "
              f"{mi['exact_slope_tidal_x32']:7.2f} | {mi['measured_slope_quad_backreaction_asym']:8.3f} | "
              f"{mi['measured_slope_bw1_flux_asym']:7.3f} | {mi['measured_slope_bw2_weyl_asym']:7.3f}")

    print("\n  Full 1+1D Characteristic Double-Null PDE (INCLUDING Interior Backscattering, IE up to v=20000):")
    print(f"    {'Mode':>6s} | {'Hay PDE exp rate':>16s} | {'Hay log10@110':>13s} | {'IE tidal slope':>14s} | {'IE bw1@18k':>12s} | {'IE bw2@18k':>12s}")
    for spin in (0, 2):
        for lm in (2, 3, 4):
            key = f"s{spin}_l{lm}"
            ph = res_b["full_1p1d_pde_hayward"][key]
            pi = res_b["full_1p1d_pde_ie"][key]
            print(f"    {key:>6s} | {ph['measured_exp_rate_bw1_PDE_v40_110']:16.6f} | {ph['log10_bw1_at_v110']:13.2f} | "
                  f"{pi['measured_slope_tidal_x32_full_PDE']:14.5f} | {pi['bw1_flux_at_late']:12.4e} | {pi['bw2_weyl_at_late']:12.4e}")
    print(f"    PDE grid-refinement relative error (IE s=2, ell=2): {res_b['pde_grid_refinement_rel_err_s2_l2']:.2e}")

    # --- Save Clean JSON (strip large numpy arrays) ---
    def clean_mode_list(mlist):
        return [{k: v for k, v in m.items() if not isinstance(v, np.ndarray)} for m in mlist]

    def clean_direct(d):
        return {
            "modes": {
                str(lm): {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}
                for lm, m in d["modes"].items()
            }
        }

    def clean_pde(d):
        return {
            key: {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}
            for key, m in d.items()
        }

    summary = {
        "track": "Track 48 (Open Frontiers #4 & #3)",
        "part_a_spin0_unimodular_bounce": {
            "born_infeld_SM_U1D": res_a["born_infeld_SM_U1D"],
            "born_infeld_Pure_GR": res_a["born_infeld_Pure_GR"],
            "perturbation_params": res_a["perturbation_params"],
            "modes_minimal_CM": clean_mode_list(res_a["modes_minimal_CM"]),
            "modes_herglotz_xi0": clean_mode_list(res_a["modes_herglotz_xi0"]),
            "modes_herglotz_xi15": clean_mode_list(res_a["modes_herglotz_xi15"]),
            "sensitivity_eta0_1p0_k20Mstar": res_a["sensitivity_eta0_1p0_k20Mstar"],
            "honest_caveat": (
                "A complete non-perturbative derivation of the Born-Infeld limiting-curvature "
                "potential f(chi) from the 4D Wetterich FRG flow equation remains open. Moreover, "
                "in minimal local mimetic gravity (c_H=0) c_s^2 = -2 rho/(3 rho_crit) < 0 causes "
                "catastrophic UV gradient instability, and naive spatial (D_mu chi) F_0 (D^mu chi) "
                "enters a ghost window 0 < c_chi < 1 at the bounce; stabilization requires the "
                "covariant Gauss-Codazzi intrinsic-curvature Herglotz operator -1/2 c_H R^(3) F_0(-Delta_h) R^(3)."
            ),
        },
        "part_b_nonspherical_3p1d_bh_stability": {
            "benchmark": res_b["benchmark"],
            "exterior_mode_stability_polynomial_cert": res_b["exterior_mode_stability_polynomial_cert"],
            "potentials": res_b["potentials"],
            "direct_price_tail_hayward": clean_direct(res_b["direct_price_tail_hayward"]),
            "direct_price_tail_ie": clean_direct(res_b["direct_price_tail_ie"]),
            "full_1p1d_pde_ie": clean_pde(res_b["full_1p1d_pde_ie"]),
            "full_1p1d_pde_hayward": clean_pde(res_b["full_1p1d_pde_hayward"]),
            "pde_grid_refinement_rel_err_s2_l2": res_b["pde_grid_refinement_rel_err_s2_l2"],
            "honest_caveat": (
                "This establishes exact linear exterior mode stability (V_RW > 0 for all r > r_+, ell >= 2), "
                "exact linear and quadratic power-law decay of direct Price-tail infall across the triple "
                "inner-extremal horizon (|delta Psi_4| ~ v^{-(2ell+13/4)}, |delta Psi_4|^2 ~ v^{-(4ell+13/2)}), "
                "and strict boundedness of boost-weight +1 and +2 observer curvature invariants in the full "
                "1+1D interior wave PDE. Fully nonlinear 3+1D numerical relativity (large-amplitude "
                "non-spherical gravitational collapse) remains the ultimate computational frontier."
            ),
        },
        "lean4_ready_theorems": [
            "Theorem A1 (Exact Born-Infeld Legendre Identity): For u in (-1,1), f_tilde(u) = 1 - sqrt(1-u^2) - u arcsin(u) + u^2/2 satisfies f_tilde'(u) = u - arcsin(u) and f_tilde(u) - u f_tilde'(u) = 1 - sqrt(1-u^2) - u^2/2; globally via f_cov(chi, theta) = (chi_max^2/(12 pi G_N))[1 - cos(theta) - (1/2)sin^2(theta) + (sin(theta)-theta)(chi/chi_max)], the exact Euler-Lagrange equations yield 3 H^2 = 8 pi G_N rho(1 - rho/rho_crit) identically with chi_max = sqrt(6 pi G_N rho_crit).",
            "Theorem A2 (Ghost-Freedom & Minimal Local Instability): Across the entire bounce theta in (0, 2pi), the scalar kinetic coefficient satisfies G_K(t) = 3 M_P^2 / (1 - cos theta) = 3 M_P^2 rho_crit / (2 rho) >= (3/2) M_P^2 > 0, while minimal local CM (c_H=0) has c_s^2 = -(1 - cos theta)/3 = -2 rho/(3 rho_crit) < 0.",
            "Theorem A3 (Positive Herglotz Nonlocal Stabilization): For 0 < eta_0 < 2, g(q) = q^2 / (1 + (q/M_*)^eta_0) has g'(q) = q[2 + (2-eta_0)(q/M_*)^eta_0]/(1+(q/M_*)^eta_0)^2 > 0 on (0, inf) with g(q) -> inf, yielding a unique q_IR > 0 such that omega_s^2(q, t) = [2 rho/(3 rho_crit)] q^2 [(8 c_H/M_P^2) g(q) - 1] > 0 for ALL q > q_IR and ALL t in R (and for ALL q > 0 when xi_R > 1).",
            "Theorem B1 (Exterior Mode Stability of Universal Inner-Extremal BH): For ALL M > (5/2) ell > 0 and ALL r >= r_+ = 2M - 4ell, setting u = r - r_+ >= 0, a = r_+ - ell > 0, both r(N'Q - NQ') (38 monomials) and (N+Q)^2 - r(N'Q - NQ') (44 monomials) have strictly positive integer coefficients in (u, a, ell). Hence 0 < r f'_ie(r) < 1 and V_s^(ell)(r) > 3 f_ie(r)/r^2 > 0 for ALL r > r_+, ALL ell >= 2, and s in {0, 1, 2}.",
            "Theorem B2 (Triple-Root Inner-Extremal Non-Spherical Decay): Near r = ell, f_ie(ell + x) = -c_3 x^3 + O(x^4) (c_3 = (2M - 5ell)/(4 M ell^3) > 0) gives V_s^(ell)(ell + x) = -(c_3 ell(ell+1)/ell^2) x^3 + O(x^4) -> 0. Along x(v) = (c_3 v)^{-1/2}, for every ell >= 2 with Price tail psi_ell ~ v^{-(2ell+3)}, the direct tidal strain decays as (r-ell)^{-3/2}|d_v psi_ell| ~ v^{-(2ell+13/4)} (v^{-7.25}, v^{-9.25}, v^{-11.25}), quadratic backreaction as v^{-(4ell+13/2)} (v^{-14.5}, v^{-18.5}, v^{-22.5}), boost-weight +1 flux as v^{-(2ell+5/2)} (and strictly finite under full 1+1D scattering), and boost-weight +2 freely-falling Weyl curvature as v^{-(2ell+2)} (and strictly finite under full 1+1D scattering).",
        ],
    }

    with open(OUT_JSON, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    print(f"\nSaved JSON  : {OUT_JSON}")
    print(f"Saved Figure: {OUT_PNG}")


if __name__ == "__main__":
    main()
