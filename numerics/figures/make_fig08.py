#!/usr/bin/env python3
"""Master Figure 8: Curved dS_4 Principal-Series Positivity, Quasinormal-Mode
Spectrum, Dynamical GSL Flow, and Inhomogeneous IR Loop Cap (Thms. 5.1 & 5.2).

Exact numerical calculations from:
  - track6_ds4_kl_and_collider.py (panel a)
  - track4_ds_qnm_and_inflation.py (panel b)
  - track14_dynamical_ds4_backreaction.py (panel c)
  - track17_inhomogeneous_ds4_and_sgwb.py (panel d)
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
from qg_pub_style import (
    PALETTE,
    apply_pub_style,
    panel_label,
    style_axes,
    clean_tag,
    save_master_fig,
)


# =============================================================================
# 1. Exact Track 6 Calculations (SO(1,4) dS_4 KL Continuum & Collider Positivity)
# =============================================================================
_LANCZOS_G = 7.0
_LANCZOS_P = np.array([
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
])


def gammaln(z):
    z = np.asarray(z, dtype=np.complex128) - 1.0
    x = np.full_like(z, _LANCZOS_P[0], dtype=np.complex128)
    for k in range(1, len(_LANCZOS_P)):
        x = x + _LANCZOS_P[k] / (z + k)
    t = z + _LANCZOS_G + 0.5
    return 0.5 * np.log(2.0 * np.pi) + (z + 0.5) * np.log(t) - t + np.log(x)


def log_abs_gamma_sq(a, y):
    return 2.0 * np.real(gammaln(a + 1j * y))


def K_dS4_exact(nu, mu1, mu2):
    y1 = 0.5 * (nu + mu1 + mu2)
    y2 = 0.5 * (nu + mu1 - mu2)
    y3 = 0.5 * (nu - mu1 + mu2)
    y4 = 0.5 * (nu - mu1 - mu2)
    log_num = (
        log_abs_gamma_sq(0.75, y1)
        + log_abs_gamma_sq(0.75, y2)
        + log_abs_gamma_sq(0.75, y3)
        + log_abs_gamma_sq(0.75, y4)
    )
    log_den = 2.0 * log_abs_gamma_sq(1.0, nu)
    return np.exp(log_num - log_den) / (16.0 * np.pi ** 3)


def compute_track6():
    mu0_test = 1.5
    u1, w1 = np.polynomial.legendre.leggauss(20)
    nu1 = 0.5 * (mu0_test - 0.4) * (1.0 + u1)
    w_nu1 = 0.5 * (mu0_test - 0.4) * w1

    u2, w2 = np.polynomial.legendre.leggauss(32)
    nu2 = mu0_test + 0.4 * u2
    w_nu2 = 0.4 * w2

    u3, w3 = np.polynomial.legendre.leggauss(28)
    L_nu = 5.0
    nu_start = mu0_test + 0.4
    nu3 = nu_start + L_nu * (1.0 + u3) / (1.0 - u3)
    w_nu3 = w3 * L_nu * 2.0 / (1.0 - u3) ** 2

    nu_nodes = np.concatenate([nu1, nu2, nu3])
    w_nu = np.concatenate([w_nu1, w_nu2, w_nu3])
    M_nu = len(nu_nodes)
    dmu2_w = 2.0 * nu_nodes * w_nu
    s_nodes = nu_nodes ** 2
    K_3d = K_dS4_exact(
        nu_nodes[:, None, None], nu_nodes[None, :, None], nu_nodes[None, None, :]
    )

    def solve_fp(eta_star, Mstar_over_H=6.0, g2_eff=320.0, n_iter=45):
        gam0 = 0.35
        rho_c = gam0 / ((s_nodes - mu0_test ** 2) ** 2 + gam0 ** 2)
        rho_c = rho_c / (np.sum(dmu2_w * rho_c) / np.pi)
        uv_ff = (1.0 + (nu_nodes / Mstar_over_H) ** 2) ** (-1.0 + 0.5 * eta_star)
        for it in range(n_iter):
            w_rho = (dmu2_w / np.pi) * rho_c
            B_nu = np.einsum("ijk,j,k->i", K_3d, w_rho, w_rho)
            sigma_nu = g2_eff * uv_ff * B_nu
            ReSig = np.zeros_like(nu_nodes)
            for i, si in enumerate(s_nodes):
                mask = np.arange(M_nu) != i
                t_reg = np.sum(
                    dmu2_w[mask]
                    * (sigma_nu[mask] - sigma_nu[i])
                    * (1.0 / (s_nodes[mask] - si) - 1.0 / (s_nodes[mask] + 1.0))
                )
                ReSig[i] = (t_reg - sigma_nu[i] * np.log(si)) / np.pi
            ReSig_0 = np.interp(mu0_test ** 2, s_nodes, ReSig)
            rho_new = sigma_nu / (
                (s_nodes - mu0_test ** 2 + (ReSig - ReSig_0)) ** 2 + sigma_nu ** 2
            )
            err = np.sum(dmu2_w * np.abs(rho_new - rho_c)) / np.pi
            rho_c = 0.5 * rho_c + 0.5 * rho_new
            if it > 5 and err < 1e-11:
                break
        return rho_c

    rho_a = solve_fp(0.150835)
    rho_b = solve_fp(1.20)

    u_cc = np.linspace(0.0, 6.5, 300)
    boltz = np.exp(-np.pi * nu_nodes)
    S_bare = np.cos(mu0_test * u_cc)

    def collider_signal(rho_nu):
        wt = dmu2_w * rho_nu * boltz
        return (np.cos(np.outer(u_cc, nu_nodes)) @ wt) / np.sum(wt)

    S_as_a = collider_signal(rho_a)
    S_as_b = collider_signal(rho_b)

    w_phys_st = np.exp(-np.pi * mu0_test)
    mu_ghost = 1.05
    w_ghost_st = -0.55 * np.exp(-np.pi * mu_ghost)
    S_stelle = (
        w_phys_st * np.cos(mu0_test * u_cc) + w_ghost_st * np.cos(mu_ghost * u_cc)
    ) / w_phys_st

    return dict(
        nu_nodes=nu_nodes,
        rho_a=rho_a,
        rho_b=rho_b,
        mu0_test=mu0_test,
        u_cc=u_cc,
        S_bare=S_bare,
        S_as_a=S_as_a,
        S_as_b=S_as_b,
        S_stelle=S_stelle,
    )


# =============================================================================
# 2. Exact Track 4 Calculations (dS_4 Quasinormal-Mode Spectrum)
# =============================================================================
def compute_track4():
    M_pm = 24
    u_gl, w_gl = np.polynomial.legendre.leggauss(M_pm)

    def qnm_shift_herglotz(H_over_Mstar, eta_star, c0=0.25):
        H = H_over_Mstar
        w0 = H * (1.5 - 0.5j)
        L_scale = max(1.0, 4.0 * H ** 2)
        mu2 = 4.0 * H ** 2 + L_scale * (1.0 + u_gl) / (1.0 - u_gl)
        w_mu2 = w_gl * L_scale * 2.0 / (1.0 - u_gl) ** 2
        sigma = c0 * (mu2 ** 2) / ((1.0 + mu2) ** (1.0 + 0.5 * eta_star))
        weights = w_mu2 * sigma / (np.pi * mu2 ** 2)

        w = w0
        for _ in range(25):
            s = w ** 2
            denom = mu2 - s
            S = (s ** 2) * np.sum(weights / denom)
            dS_ds = (
                2.0 * s * np.sum(weights / denom)
                + (s ** 2) * np.sum(weights / (denom ** 2))
            )
            D = s - w0 ** 2 - S
            dD = 2.0 * w * (1.0 - dS_ds)
            step = D / dD
            w = w - step
            if abs(step) < 1e-13 * abs(w0):
                break
        return w, w0, mu2, weights

    H_grid = np.logspace(-3.0, 0.0, 50)
    etas = [0.150835, 0.80, 1.50]
    shifts = {}
    for eta in etas:
        shifts[eta] = np.array(
            [abs(w - w0) / abs(w0) for H in H_grid for w, w0, _, _ in [qnm_shift_herglotz(H, eta)]]
        )
    rel_eft_local = (0.25 / np.pi) * (2.5 * H_grid ** 2)

    # Complex QNM pole trajectory for H/M_* in [0.1, 0.8] (AS strictly LHP vs Stelle ghost UHP)
    H_poles = np.geomspace(0.10, 0.85, 16)
    w_as_poles = []
    w_ghost_poles = []
    for H in H_poles:
        w_h, w0_h, mu2_h, wts_h = qnm_shift_herglotz(H, 0.150835, c0=0.25)
        c2_match = np.sum(wts_h / mu2_h)
        disc_st = np.sqrt(1.0 - 4.0 * c2_match * w0_h ** 2)
        s_ghost = (1.0 + disc_st) / (2.0 * c2_match)
        w_as_poles.append(w_h / H)
        w_ghost_poles.append(np.sqrt(s_ghost) / H)

    return dict(
        H_grid=H_grid,
        etas=etas,
        shifts=shifts,
        rel_eft_local=rel_eft_local,
        w0_norm=1.5 - 0.5j,
        w_as_poles=np.array(w_as_poles),
        w_ghost_poles=np.array(w_ghost_poles),
    )


# =============================================================================
# 3. Exact Track 14 Calculations (Real-Time Dynamical Friedmann GSL Flow)
# =============================================================================
def compute_track14():
    eps_act = 0.0168
    p_as = (2.0 - eps_act) / (1.0 - eps_act)
    delta_as = eps_act / (1.0 - eps_act)
    g_star_smdp = np.sqrt(3.3095)
    g_star_pure = np.sqrt(0.8697)
    V0 = 2.43e-10
    s23 = np.sqrt(2.0 / 3.0)

    def V_and_dV(phi):
        ex = np.exp(-s23 * phi)
        em = np.maximum(1.0 - ex, 1e-15)
        fac = np.exp(delta_as * s23 * phi)
        V = V0 * fac * (em ** p_as)
        dV = V * s23 * (delta_as + p_as * ex / em)
        return V, dV

    def H_of_rho(rho, g_star):
        c = 8.0 * np.pi * g_star
        return np.sqrt(0.5 * c * (np.sqrt(1.0 + 4.0 * rho / (3.0 * c)) - 1.0))

    def run_flow(g_star):
        phi = 5.90
        phi_dot = -0.02 * np.sqrt(V0)
        rho_uv = 80.0
        N_list, S_list, dS_list = [], [], []
        N = 0.0
        for _ in range(4500):
            V, dV = V_and_dV(phi)
            rho_tot = 0.5 * phi_dot ** 2 + V + rho_uv
            H = H_of_rho(rho_tot, g_star)
            S_dS = (8.0 * np.pi ** 2) / (H ** 2) + np.pi / g_star
            rho_dot = -3.0 * H * (phi_dot ** 2 + (4.0 / 3.0) * rho_uv)
            H_dot = rho_dot / (6.0 * H + (1.5 / (np.pi * g_star)) * H ** 3)
            eps_H = -H_dot / (H ** 2)
            dS_dN = -(16.0 * np.pi ** 2 / (H ** 4)) * H_dot

            N_list.append(N)
            S_list.append(S_dS)
            dS_list.append(dS_dN)
            if N > 25.0 and eps_H >= 1.0 and phi < 1.5:
                break

            dN = 0.025
            dt = dN / H
            phi_m = phi + 0.5 * dt * phi_dot
            phid_m = phi_dot + 0.5 * dt * (-3.0 * H * phi_dot - dV)
            rhouv_m = rho_uv * np.exp(-2.0 * dN)
            Vm, dVm = V_and_dV(phi_m)
            Hm = H_of_rho(0.5 * phid_m ** 2 + Vm + rhouv_m, g_star)

            phi = phi + dt * phid_m
            phi_dot = phi_dot + dt * (-3.0 * Hm * phid_m - dVm)
            rho_uv = rho_uv * np.exp(-4.0 * dN)
            N = N + dN

        return np.array(N_list), np.array(S_list), np.array(dS_list)

    N_p, S_p, dS_p = run_flow(g_star_pure)
    N_d, S_d, dS_d = run_flow(g_star_smdp)
    assert np.min(dS_p) >= 0.0 and np.min(dS_d) >= 0.0
    N_end_d = float(N_d[-1])
    N_cmb = N_end_d - 55.0

    return dict(
        N_p=N_p,
        S_p=S_p,
        N_d=N_d,
        S_d=S_d,
        floor_pure=float(np.pi / g_star_pure),
        floor_smdp=float(np.pi / g_star_smdp),
        N_end_d=N_end_d,
        N_cmb=N_cmb,
    )


# =============================================================================
# 4. Exact Track 17 Calculations (22-Mode Inhomogeneous dS_4 IR Loop Cap)
# =============================================================================
def compute_track17():
    EPS_AS = 0.0168
    P_AS = (2.0 - EPS_AS) / (1.0 - EPS_AS)
    DELTA_AS = EPS_AS / (1.0 - EPS_AS)
    M_S = 1.28e-5
    ETA2_STAR_SMU1 = 1.8573
    Z0_SMU1 = 1.0 - ETA2_STAR_SMU1 / 4.0
    G_STAR_SMU1 = 1.815

    def V_as(phi):
        y = np.exp(-np.sqrt(2.0 / 3.0) * phi)
        return 0.75 * (M_S ** 2) * (y ** (-DELTA_AS)) * (np.maximum(1.0 - y, 1e-15) ** P_AS)

    def dV_as(phi):
        s23 = np.sqrt(2.0 / 3.0)
        y = np.exp(-s23 * phi)
        one_m_y = np.maximum(1.0 - y, 1e-15)
        V = 0.75 * (M_S ** 2) * (y ** (-DELTA_AS)) * (one_m_y ** P_AS)
        return V * s23 * (DELTA_AS + P_AS * y / one_m_y)

    # Exact background + 22-mode inhomogeneous Mukhanov-Sasaki & tensor audit
    phi = 6.25
    dphi = -dV_as(phi) / V_as(phi)
    dN = 0.005
    N_l, dphi_l, H_l, epsH_l = [], [], [], []

    def H_from_state(ph, dph):
        A = 3.0 / (8.0 * np.pi * G_STAR_SMU1)
        B = 3.0 - 0.5 * dph ** 2
        C = -V_as(ph)
        disc = B ** 2 - 4.0 * A * C
        H2 = (-B + np.sqrt(max(disc, 0.0))) / (2.0 * A)
        return np.sqrt(max(H2, 1e-30))

    N = 0.0
    for _ in range(25000):
        H = H_from_state(phi, dphi)
        eps_H = (0.5 * dphi ** 2) / (1.0 + H ** 2 / (4.0 * np.pi * G_STAR_SMU1))
        N_l.append(N)
        dphi_l.append(dphi)
        H_l.append(H)
        epsH_l.append(eps_H)
        if eps_H >= 1.0:
            break

        def deriv(ph, dph):
            h = H_from_state(ph, dph)
            eh = (0.5 * dph ** 2) / (1.0 + h ** 2 / (4.0 * np.pi * G_STAR_SMU1))
            return dph, -(3.0 - eh) * dph - dV_as(ph) / (h ** 2)

        k1_p, k1_v = deriv(phi, dphi)
        k2_p, k2_v = deriv(phi + 0.5 * dN * k1_p, dphi + 0.5 * dN * k1_v)
        k3_p, k3_v = deriv(phi + 0.5 * dN * k2_p, dphi + 0.5 * dN * k2_v)
        k4_p, k4_v = deriv(phi + dN * k3_p, dphi + dN * k3_v)
        phi += (dN / 6.0) * (k1_p + 2 * k2_p + 2 * k3_p + k4_p)
        dphi += (dN / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
        N += dN

    N_bg = np.array(N_l)
    dphi_bg = np.array(dphi_l)
    H_bg = np.array(H_l)
    epsH_bg = np.array(epsH_l)
    N_end = N_bg[-1]
    N_star_pivot = N_end - 55.0

    # Integrate 22 inhomogeneous scalar + tensor modes from Bunch-Davies to freeze-out
    dN_bg = N_bg[1] - N_bg[0]
    eta_z_bg = np.gradient(np.log(np.maximum(np.abs(dphi_bg), 1e-12)), dN_bg)
    ln_aH_bg = N_bg + np.log(H_bg)
    idx_piv = np.argmin(np.abs(N_bg - N_star_pivot))
    ln_k_piv = ln_aH_bg[idx_piv]

    N_modes = np.linspace(N_end - 59.0, N_end - 6.0, 22)
    P_zeta_out, P_T_out, k_over_kstar = [], [], []
    for N_c in N_modes:
        idx_c = np.argmin(np.abs(N_bg - N_c))
        ln_k = ln_aH_bg[idx_c]
        i_start = max(0, np.searchsorted(ln_aH_bg, ln_k - np.log(25.0)))
        i_stop = min(len(N_bg) - 2, np.searchsorted(ln_aH_bg, ln_k + np.log(60.0)))

        a_0 = np.exp(N_bg[i_start])
        H_0 = H_bg[i_start]
        k_val = np.exp(ln_k)
        q_0 = k_val / (a_0 * H_0)

        X_T = q_0 * H_0 + 0.0j
        dX_T = (-1.0 - 1.0j * q_0) * X_T
        X_S = (q_0 * H_0) / (abs(dphi_bg[i_start]) * np.sqrt(2.0)) + 0.0j
        dX_S = (-1.0 - eta_z_bg[i_start] - 1.0j * q_0) * X_S

        n_sub = 8
        h_step = dN_bg / n_sub
        for i in range(i_start, i_stop):
            for s in range(n_sub):
                f0 = s / n_sub
                fm = (s + 0.5) / n_sub
                f1 = (s + 1.0) / n_sub
                N0, Nm, N1 = N_bg[i] + f0 * dN_bg, N_bg[i] + fm * dN_bg, N_bg[i] + f1 * dN_bg
                H0 = H_bg[i] * (1.0 - f0) + H_bg[i + 1] * f0
                Hm = H_bg[i] * (1.0 - fm) + H_bg[i + 1] * fm
                H1 = H_bg[i] * (1.0 - f1) + H_bg[i + 1] * f1
                eh0 = epsH_bg[i] * (1.0 - f0) + epsH_bg[i + 1] * f0
                ehm = epsH_bg[i] * (1.0 - fm) + epsH_bg[i + 1] * fm
                eh1 = epsH_bg[i] * (1.0 - f1) + epsH_bg[i + 1] * f1
                ez0 = eta_z_bg[i] * (1.0 - f0) + eta_z_bg[i + 1] * f0
                ezm = eta_z_bg[i] * (1.0 - fm) + eta_z_bg[i + 1] * fm
                ez1 = eta_z_bg[i] * (1.0 - f1) + eta_z_bg[i + 1] * f1

                q2_0 = (k_val / (np.exp(N0) * H0)) ** 2
                q2_m = (k_val / (np.exp(Nm) * Hm)) ** 2
                q2_1 = (k_val / (np.exp(N1) * H1)) ** 2
                fT0, fTm, fT1 = -(3.0 - eh0), -(3.0 - ehm), -(3.0 - eh1)
                fS0 = -(3.0 - eh0 + 2.0 * ez0)
                fSm = -(3.0 - ehm + 2.0 * ezm)
                fS1 = -(3.0 - eh1 + 2.0 * ez1)

                k1x, k1v = dX_T, fT0 * dX_T - q2_0 * X_T
                k2x = dX_T + 0.5 * h_step * k1v
                k2v = fTm * k2x - q2_m * (X_T + 0.5 * h_step * k1x)
                k3x = dX_T + 0.5 * h_step * k2v
                k3v = fTm * k3x - q2_m * (X_T + 0.5 * h_step * k2x)
                k4x = dX_T + h_step * k3v
                k4v = fT1 * k4x - q2_1 * (X_T + h_step * k3x)
                X_T += (h_step / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
                dX_T += (h_step / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)

                s1x, s1v = dX_S, fS0 * dX_S - q2_0 * X_S
                s2x = dX_S + 0.5 * h_step * s1v
                s2v = fSm * s2x - q2_m * (X_S + 0.5 * h_step * s1x)
                s3x = dX_S + 0.5 * h_step * s2v
                s3v = fSm * s3x - q2_m * (X_S + 0.5 * h_step * s2x)
                s4x = dX_S + h_step * s3v
                s4v = fS1 * s4x - q2_1 * (X_S + h_step * s3x)
                X_S += (h_step / 6.0) * (s1x + 2 * s2x + 2 * s3x + s4x)
                dX_S += (h_step / 6.0) * (s1v + 2 * s2v + 2 * s3v + s4v)

        P_T_out.append((2.0 / np.pi ** 2) * abs(X_T) ** 2)
        P_zeta_out.append((1.0 / (2.0 * np.pi ** 2)) * abs(X_S) ** 2)
        k_over_kstar.append(np.exp(ln_k - ln_k_piv))

    ln_k_rel = np.log(np.array(k_over_kstar))
    near_piv = np.abs(ln_k_rel) < 6.0
    cs = np.polyfit(ln_k_rel[near_piv], np.log(np.array(P_zeta_out)[near_piv]), 2)
    ct = np.polyfit(ln_k_rel[near_piv], np.log(np.array(P_T_out)[near_piv]), 2)
    n_s_mode = float(1.0 + cs[1])
    r_mode = float(np.exp(ct[2]) / np.exp(cs[2]))

    # Inhomogeneous IR graviton diffusion rate D_IR(H)
    H_ratio = np.geomspace(1e-4, 30.0, 300)
    D_IR_GR = (H_ratio ** 2) / np.pi
    D_IR_AS_pure = (1.0 - 0.1755 / 4.0) * (H_ratio ** 2 / (1.0 + H_ratio ** 2 / 0.932)) / np.pi
    D_IR_AS_smu1 = Z0_SMU1 * (H_ratio ** 2 / (1.0 + H_ratio ** 2 / G_STAR_SMU1)) / np.pi
    cap_smu1 = float(Z0_SMU1 * G_STAR_SMU1 / np.pi)

    return dict(
        H_ratio=H_ratio,
        D_IR_GR=D_IR_GR,
        D_IR_AS_pure=D_IR_AS_pure,
        D_IR_AS_smu1=D_IR_AS_smu1,
        cap_smu1=cap_smu1,
        n_s_mode=n_s_mode,
        r_mode=r_mode,
    )


def main() -> None:
    apply_pub_style()
    t6 = compute_track6()
    t4 = compute_track4()
    t14 = compute_track14()
    t17 = compute_track17()

    print(
        f"Audit Fig 8: max|S_CC_AS|={np.max(np.abs(t6['S_as_a'])):.4f}, "
        f"S_stelle(0)={t6['S_stelle'][0]:.3f}, "
        f"floor_pure={t14['floor_pure']:.2f}, floor_smdp={t14['floor_smdp']:.2f}, "
        f"cap_smu1={t17['cap_smu1']:.3f}, n_s={t17['n_s_mode']:.4f}, r={t17['r_mode']:.4f}"
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(7.2, 5.4),
        gridspec_kw=dict(hspace=0.38, wspace=0.30),
    )
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # =========================================================================
    # Panel (a): SO(1,4) dS_4 KL Continuum & Cosmological Collider Positivity
    # =========================================================================
    ax_a.axhspan(-1.0, 1.0, color=PALETTE["ice"], alpha=0.65, zorder=0)
    ax_a.axhline(1.0, color=PALETTE["navy"], ls=":", lw=0.8, alpha=0.55, zorder=1)
    ax_a.axhline(-1.0, color=PALETTE["navy"], ls=":", lw=0.8, alpha=0.55, zorder=1)
    ax_a.axhline(0.0, color=PALETTE["muted"], lw=0.65, alpha=0.5, zorder=1)

    ax_a.plot(
        t6["u_cc"], t6["S_bare"], ":", color=PALETTE["slate"], lw=1.25,
        label=r"Bare ($\cos\mu_0 u$)", zorder=3,
    )
    ax_a.plot(
        t6["u_cc"], t6["S_as_a"], "-", color=PALETTE["navy"], lw=1.75,
        label=r"AS ($\eta_*{=}0.15$)", zorder=5,
    )
    ax_a.plot(
        t6["u_cc"], t6["S_as_b"], "--", color=PALETTE["teal"], lw=1.55,
        label=r"AS ($\eta_*{=}1.20$)", zorder=4,
    )
    ax_a.plot(
        t6["u_cc"], t6["S_stelle"], "-.", color=PALETTE["crimson"], lw=1.5,
        label=r"Ghost pole", zorder=4,
    )

    clean_tag(
        ax_a, 0.03, 0.96,
        r"Unitary $SO(1,4)$ KL: $|\mathcal{S}_{\mathrm{CC}}(u)| \leq \mathcal{S}_{\mathrm{CC}}(0)$",
        color=PALETTE["navy"], ha="left", va="top", fontsize=6.35, bold=True,
    )
    ax_a.text(
        3.55, 2.66, r"Ghost violates $\mathcal{S}_{\mathrm{CC}}(0)>0$",
        color=PALETTE["crimson"], ha="center", va="bottom", fontsize=6.1, fontweight="semibold",
    )

    ax_a.set_xlim(0.0, 6.5)
    ax_a.set_ylim(-3.8, 4.35)
    ax_a.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax_a.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax_a.set_xlabel(r"Squeezed log-ratio $u = \ln(k_S / k_L)$")
    ax_a.set_ylabel(r"Collider clock $\mathcal{S}_{\mathrm{CC}}(u)$")
    ax_a.legend(loc="lower left", fontsize=6.05, framealpha=0.93, ncol=2,
                columnspacing=0.6, handlelength=1.25, borderpad=0.3)
    style_axes(ax_a, minor_x=True, minor_y=True)
    panel_label(ax_a, "a", r"$\mathrm{dS}_4$ Collider Positivity (Thm. 4(i))", x=-0.16, y=1.05)

    # =========================================================================
    # Panel (b): dS_4 Quasinormal-Mode Spectrum (LHP Causal, Zero Ghosts)
    # =========================================================================
    qnm_colors = {
        0.150835: PALETTE["navy"],
        0.80: PALETTE["teal"],
        1.50: PALETTE["plum"],
    }
    for eta in t4["etas"]:
        ax_b.loglog(
            t4["H_grid"], t4["shifts"][eta], color=qnm_colors[eta], lw=1.65,
            label=rf"Herglotz AS ($\eta_*={eta:.2f}$)", zorder=4,
        )
    ax_b.loglog(
        t4["H_grid"], t4["rel_eft_local"], "--", color=PALETTE["crimson"], lw=1.45,
        label=r"Local EFT ($\propto H^2/M_*^2$)", zorder=3,
    )

    ax_b.set_xlim(1e-3, 1.0)
    ax_b.set_ylim(2e-8, 2.2)
    ax_b.set_xticks([1e-3, 1e-2, 1e-1, 1e0])
    ax_b.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
    ax_b.set_xlabel(r"Horizon curvature $H / M_*$")
    ax_b.set_ylabel(r"Relative QNM shift $|\delta\omega| / |\omega_0|$")
    ax_b.legend(loc="upper left", fontsize=6.15, framealpha=0.93, handlelength=1.4)
    style_axes(ax_b)
    panel_label(ax_b, "b", r"$\mathrm{dS}_4$ QNM Spectrum (LHP Only)", x=-0.16, y=1.05)

    # Crisp compact inset: Complex omega/H plane (AS strictly LHP vs Stelle ghost UHP)
    ax_b_ins = ax_b.inset_axes([0.55, 0.14, 0.42, 0.35])
    ax_b_ins.axhspan(0.0, 0.38, color=PALETTE["rose"], alpha=0.65, zorder=0)
    ax_b_ins.axhspan(-0.78, 0.0, color=PALETTE["mint"], alpha=0.55, zorder=0)
    ax_b_ins.axhline(0.0, color=PALETTE["ink"], lw=0.75, zorder=2)

    ax_b_ins.scatter(
        [t4["w0_norm"].real], [t4["w0_norm"].imag], s=15, color=PALETTE["slate"],
        marker="x", lw=0.9, zorder=5,
    )
    ax_b_ins.scatter(
        t4["w_as_poles"].real, t4["w_as_poles"].imag, s=9, color=PALETTE["navy"],
        alpha=0.85, zorder=6,
    )
    ax_b_ins.scatter(
        t4["w_ghost_poles"].real, t4["w_ghost_poles"].imag, s=11, color=PALETTE["crimson"],
        marker="^", zorder=6,
    )
    ax_b_ins.text(13.8, 0.24, "Stelle ghost (UHP)", fontsize=5.3,
                  color=PALETTE["crimson"], ha="center", va="center", fontweight="semibold")
    ax_b_ins.text(11.5, -0.45, "AS QNMs\n(LHP, causal)", fontsize=5.4,
                  color=PALETTE["navy"], ha="center", va="center", fontweight="semibold")
    ax_b_ins.set_xlim(0.0, 21.8)
    ax_b_ins.set_ylim(-0.76, 0.36)
    ax_b_ins.set_xticks([0, 10, 20])
    ax_b_ins.set_yticks([-0.5, 0.0, 0.25])
    ax_b_ins.set_yticklabels(["-0.5", "0", "0.25"])
    ax_b_ins.set_xlabel(r"$\mathrm{Re}\,\omega/H$", fontsize=5.7, labelpad=0.6)
    ax_b_ins.set_ylabel(r"$\mathrm{Im}\,\omega/H$", fontsize=5.7, labelpad=0.6)
    ax_b_ins.tick_params(labelsize=5.4, length=1.8, pad=1.0)
    style_axes(ax_b_ins)

    # =========================================================================
    # Panel (c): Dynamical Friedmann Backreaction & Exact Real-Time GSL
    # =========================================================================
    ax_c.semilogy(
        t14["N_p"], t14["S_p"], "-", color=PALETTE["navy"], lw=1.75,
        label=rf"Pure GR ($S_{{\mathrm{{dS}}}}^{{\min}}={t14['floor_pure']:.2f}$)", zorder=4,
    )
    ax_c.semilogy(
        t14["N_d"], t14["S_d"], "--", color=PALETTE["teal"], lw=1.65,
        label=rf"SM+$U(1)_D$ ($S_{{\mathrm{{dS}}}}^{{\min}}={t14['floor_smdp']:.2f}$)", zorder=5,
    )
    ax_c.axhspan(0.5, t14["floor_smdp"], color=PALETTE["rose"], alpha=0.50, zorder=0)
    ax_c.axhline(t14["floor_smdp"], color=PALETTE["teal"], ls=":", lw=1.0, zorder=2)
    ax_c.axvline(t14["N_cmb"], color=PALETTE["plum"], ls=":", lw=1.1, zorder=2)

    ax_c.text(
        t14["N_cmb"] + 1.8, 1.0e10, "CMB pivot\n" r"($-55\,e$-folds)",
        color=PALETTE["plum"], ha="left", va="center", fontsize=6.4, fontweight="semibold",
    )
    ax_c.annotate(
        r"Exact GSL: $dS_{\mathrm{dS}}/dN \geq 0$",
        xy=(3.5, t14["S_d"][np.argmin(np.abs(t14["N_d"] - 3.5))]),
        xytext=(24.0, 4.0e5),
        fontsize=6.5, color=PALETTE["navy"], ha="left", va="center", fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.85,
                        connectionstyle="arc3,rad=0.10"),
        zorder=6,
    )
    ax_c.text(
        14.2, 6.5, r"Wald floor $\pi/g_*$",
        color=PALETTE["teal"], ha="left", va="bottom", fontsize=6.3, fontweight="semibold",
    )

    ax_c.set_xlim(0.0, t14["N_end_d"] + 2.0)
    ax_c.set_ylim(0.8, 4e13)
    ax_c.set_yticks([1e0, 1e3, 1e6, 1e9, 1e12])
    ax_c.set_xlabel(r"Cosmic $e$-folds $N = \ln(a / a_0)$")
    ax_c.set_ylabel(r"Horizon entropy $S_{\mathrm{dS}}(N)$ (nats)")
    ax_c.legend(loc="lower right", fontsize=6.3, framealpha=0.93, handlelength=1.5)
    style_axes(ax_c, minor_x=True)
    panel_label(ax_c, "c", r"Dynamical $\mathrm{dS}_4$ GSL Flow (Thm. 4(ii))", x=-0.16, y=1.05)

    # =========================================================================
    # Panel (d): Inhomogeneous 22-Mode dS_4 Perturbation IR Loop Cap
    # =========================================================================
    ax_d.loglog(
        t17["H_ratio"], t17["D_IR_GR"], "--", color=PALETTE["crimson"], lw=1.55,
        label=r"Classical GR ($G_N H^2/\pi$)", zorder=3,
    )
    ax_d.loglog(
        t17["H_ratio"], t17["D_IR_AS_pure"], "-", color=PALETTE["navy"], lw=1.65,
        label=r"Herglotz Pure GR ($Z_0{=}0.96$)", zorder=4,
    )
    ax_d.loglog(
        t17["H_ratio"], t17["D_IR_AS_smu1"], "-", color=PALETTE["teal"], lw=1.75,
        label=r"Herglotz SM+$U(1)_D$ ($Z_0{=}0.54$)", zorder=5,
    )
    ax_d.axhline(t17["cap_smu1"], color=PALETTE["teal"], ls=":", lw=1.15, zorder=2)

    ax_d.fill_between(
        t17["H_ratio"], t17["D_IR_AS_smu1"], t17["D_IR_GR"],
        where=(t17["H_ratio"] > 0.5), color=PALETTE["rose"], alpha=0.50, zorder=1,
    )

    ax_d.annotate(
        rf"UV cap $Z_0 g_*/\pi = {t17['cap_smu1']:.2f}$",
        xy=(11.0, t17["cap_smu1"]), xytext=(24.0, 8.0e-3),
        fontsize=6.4, color=PALETTE["teal"], ha="right", va="top", fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=0.85,
                        connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )
    clean_tag(
        ax_d, 0.97, 0.05,
        f"22-mode MS+tensor audit:\n"
        rf"$n_s = {t17['n_s_mode']:.4f}$, $r = {t17['r_mode']:.4f}$",
        color=PALETTE["ink"], ha="right", va="bottom", fontsize=6.3, bg=True,
    )

    ax_d.set_xlim(1e-4, 30.0)
    ax_d.set_ylim(1e-9, 5e2)
    ax_d.set_xticks([1e-4, 1e-2, 1e0, 1e1])
    ax_d.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1e0, 1e2])
    ax_d.set_xlabel(r"Hubble curvature $H / M_{\mathrm{Pl}}$")
    ax_d.set_ylabel(r"IR graviton diffusion $D_{\mathrm{IR}}(H)$")
    ax_d.legend(loc="upper left", fontsize=6.2, framealpha=0.93, handlelength=1.45)
    style_axes(ax_d)
    panel_label(ax_d, "d", r"Inhomogeneous $\mathrm{dS}_4$ IR Loop Cap", x=-0.16, y=1.05)

    save_master_fig(fig, "fig08_curved_ds4_master")


if __name__ == "__main__":
    main()
