#!/usr/bin/env python3
"""
Track 43: Trans-Planckian UV Fixed Point -> Starobinsky Plateau Attractor
          & Exact Scalaron Perturbative Reheating Calibration
=========================================================================
Paper: Causal Spectral Closures / Herglotz Asymptotic Safety (qg_spectral_closures_v22.pdf)

Exact Paper Conventions (matched to Track 8, Track 10, Track 14, Track 17):
  - Reduced Planck mass: M_Pl = (8 pi G_N)^{-1/2} = 2.43536e18 GeV (units M_Pl = 1 in ODEs)
  - UV-AS Starobinsky f(R) = R + alpha_0 R^{2 - eps}, with ACT-DR6 2025 best-fit eps = +0.0168:
        V(phi) = (3/4) M_Pl^2 M_phi^2 * exp(delta * sqrt(2/3) * phi/M_Pl)
                 * |1 - exp(-sqrt(2/3) * phi/M_Pl)|^p
    where p = (2 - eps)/(1 - eps) = 2.01708686, delta = eps/(1 - eps) = 0.01708686.
    (Note: in the IR reheating minimum phi << M_Pl, RG running freezes to eps_IR -> 0,
     giving exact quadratic oscillations V(phi) = (1/2) M_phi^2 phi^2 with scalaron mass M_phi.)
  - RG-improved Friedmann equation:
        3 H^2 + (3 / (8 pi g_*)) H^4 = (1/2) phi_dot^2 + V(phi) [+ rho_UV]
    with:
        g_* = 1.815  (SM + Dark U(1)_D UV fixed point)
        g_* = 0.816  (Pure 4D GR UV fixed point)

Part 1: Trans-Planckian Attractor Basin (H_in ~ 0.1-1.0 M_Pl -> H_inf ~ 2e13 GeV)
  - 25-point (5x5) Planckian initial condition grid:
      phi_in / M_Pl in [4.5, 10.0],  phi_dot_in / M_Pl^2 in [-0.5, +0.5]
  - Tested under BOTH:
      (A) Pure scalaron vacuum (rho_UV = 0): exact coupled Friedmann + KG
      (B) Trans-Planckian UV fixed-point bath (H_in = 1.0 M_Pl, UV conformal radiation rho_UV ~ a^-4)
      (C) High-kinetic Planckian basin (H_in = 0.1-1.0 M_Pl via |phi_dot_in| up to 3.0 M_Pl^2)
    comparing g_* = 1.815 (SM + U(1)_D), g_* = 0.816 (Pure GR), and Classical GR (g_* -> inf).
  - Measures exact attractor success fraction (N_inf >= 60 and clean exit eps_H = 1),
    settling time Delta N_settle, kinetic-to-potential collapse K/V, and real-time GSL dS_dS/dN >= 0.

Part 2: Exact Scalaron Perturbative Reheating & Pivot N_* Calibration
  - Exact scalaron perturbative decay rate:
        Gamma_phi = N_dec * M_phi^3 / (192 pi M_Pl^2)
    verified by BOTH analytical reheating formula AND exact 2-fluid Boltzmann ODE integration
    (rho_phi' + 3 H rho_phi = -Gamma_phi rho_phi, rho_r' + 4 H rho_r = +Gamma_phi rho_phi).
  - Scans N_dec in [4, 24] (SM Higgs N_dec = 4 through SM + Dark U(1)_D non-conformal channels)
    and w_reh in [0, 1/3].
  - Self-consistent fixed-point calibration of (M_phi, N_*, N_reh, T_reh, n_s, r, alpha_s)
    anchored to Planck A_s = 2.10e-9 at k_* = 0.05 Mpc^-1 (and also reporting k_* = 0.002 Mpc^-1),
    confronted against 2025 P-ACT-LB-BK18 (n_s = 0.9743 +/- 0.0034, r < 0.038)
    and LiteBIRD / CMB-S4 (sigma_r = 0.001).
"""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NUMERICS_DIR = REPO_ROOT / "numerics"
TRACKS_DIR = NUMERICS_DIR / "tracks"
PREVIEW_DIR = NUMERICS_DIR / "preview"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
for _p in (str(NUMERICS_DIR), str(TRACKS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
OUT_DIR = str(TRACKS_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# Physical Constants & Exact Paper Parameters
# -----------------------------------------------------------------------------
M_PL_GEV = 2.43536e18          # Reduced Planck mass M_Pl = (8 pi G_N)^{-1/2} in GeV
M_PL_FULL_GEV = 1.22091e19     # Full Planck mass G_N^{-1/2} in GeV
A_S_PLANCK = 2.10e-9           # Planck 2018 scalar amplitude A_s at k_* = 0.05 Mpc^-1
T0_GEV = 2.3486e-13            # CMB temperature today T_0 = 2.7255 K in GeV
MPC_INV_TO_GEV = 6.3941e-39    # 1 Mpc^-1 in GeV (hbar c / Mpc)
K_STAR_005_GEV = 0.05 * MPC_INV_TO_GEV
K_STAR_0002_GEV = 0.002 * MPC_INV_TO_GEV
G_STAR_S0 = 3.9091             # Present entropy DOF (photons + 3 neutrinos)
G_STAR_SM = 106.75             # SM relativistic DOF at reheating
G_STAR_SM_U1D = 108.75         # SM + Dark U(1)_D (2 helicities) relativistic DOF

# Exact ACT-DR6 2025 UV-AS Starobinsky deformation (Track 8, 10, 14, 17)
EPS_AS = 0.0168
P_AS = (2.0 - EPS_AS) / (1.0 - EPS_AS)
DELTA_AS = EPS_AS / (1.0 - EPS_AS)
S23 = math.sqrt(2.0 / 3.0)

# UV Fixed-Point Newton coupling values
G_STAR_UV_SMU1D = 1.815        # SM + Dark U(1)_D
G_STAR_UV_PUREGR = 0.816       # Pure 4D GR

# 2025 Observational Benchmarks
NS_ACT, NS_ACT_SIG = 0.9743, 0.0034
AS_ACT, AS_ACT_SIG = 0.0062, 0.0052
R_BK18_95 = 0.038
SIGMA_R_NEXTGEN = 0.001        # LiteBIRD / CMB-S4


# -----------------------------------------------------------------------------
# Exact Analytical Slow-Roll Functions for f(R) = R + alpha R^{2 - eps}
# -----------------------------------------------------------------------------
def exact_slow_roll_state(eps, N_efolds, A_s=A_S_PLANCK):
    """
    Exact slow-roll observables (n_s, r, alpha_s, phi_*, phi_end, M_phi, V_*, V_end, H_*)
    for UV-AS Starobinsky f(R) = R + alpha R^{2 - eps} calibrated to exact A_s.
    """
    p = (2.0 - eps) / (1.0 - eps)
    delta = eps / (1.0 - eps)

    def sr_at_x(x):
        u = p * x / (1.0 - x)
        t = delta + u
        eps_V = (1.0 / 3.0) * t * t
        eta_V = (2.0 / 3.0) * (t * t - p * x / ((1.0 - x) ** 2))
        n_s = 1.0 - 6.0 * eps_V + 2.0 * eta_V
        r = 16.0 * eps_V
        return n_s, r, eps_V, eta_V

    target = math.sqrt(3.0) - delta
    x_end = target / (p + target)

    def N_of_x(x):
        if abs(delta) < 1e-12:
            return 0.75 * (1.0 / x - 1.0 / x_end + math.log(x / x_end))
        if delta + 2.0 * x <= 0.0:
            return float("inf")
        return (1.5 / delta) * (
            math.log(x_end / x)
            - (1.0 + 0.5 * delta) * math.log((delta + 2.0 * x_end) / (delta + 2.0 * x))
        )

    def find_x(N_val):
        x_lo = max(1e-13, -0.5 * delta + 1e-13) if delta < 0 else 1e-13
        x_hi = x_end
        for _ in range(90):
            x_mid = 0.5 * (x_lo + x_hi)
            if N_of_x(x_mid) > N_val:
                x_lo = x_mid
            else:
                x_hi = x_mid
        return 0.5 * (x_lo + x_hi)

    x_star = find_x(N_efolds)
    n_s, r, eps_V, eta_V = sr_at_x(x_star)

    # Exact running alpha_s = dn_s / d ln k = -dn_s / dN
    dN = 1e-4
    ns_p, _, _, _ = sr_at_x(find_x(N_efolds + dN))
    ns_m, _, _, _ = sr_at_x(find_x(N_efolds - dN))
    alpha_s = -(ns_p - ns_m) / (2.0 * dN)

    # Exact amplitude calibration: A_s = V_* / (24 pi^2 M_Pl^4 eps_V)
    V_star_mpl4 = 24.0 * (math.pi ** 2) * eps_V * A_s
    H_star_mpl = math.sqrt(V_star_mpl4 / 3.0)

    # Shape factor f(x) = x^{-delta} (1 - x)^p
    f_star = (x_star ** (-delta)) * ((1.0 - x_star) ** p)
    f_end = (x_end ** (-delta)) * ((1.0 - x_end) ** p)

    # V(phi) = (3/4) M_phi^2 f(x)  =>  M_phi^2 = (4/3) V_* / f_*
    M_phi_mpl = math.sqrt((4.0 / 3.0) * V_star_mpl4 / f_star)
    V_end_mpl4 = 0.75 * (M_phi_mpl ** 2) * f_end
    # At exact end of inflation eps_H = 1 => K_end = (1/2) V_end => rho_end = (3/2) V_end
    rho_end_mpl4 = 1.5 * V_end_mpl4

    phi_star = -math.log(x_star) / S23
    phi_end = -math.log(x_end) / S23

    return {
        "eps": eps,
        "N_star": N_efolds,
        "n_s": n_s,
        "r": r,
        "alpha_s": alpha_s,
        "eps_V": eps_V,
        "eta_V": eta_V,
        "phi_star_MPl": phi_star,
        "phi_end_MPl": phi_end,
        "M_phi_MPl": M_phi_mpl,
        "M_phi_GeV": M_phi_mpl * M_PL_GEV,
        "H_star_MPl": H_star_mpl,
        "H_star_GeV": H_star_mpl * M_PL_GEV,
        "V_star_MPl4": V_star_mpl4,
        "V_star_quarter_GeV": (V_star_mpl4 ** 0.25) * M_PL_GEV,
        "V_end_MPl4": V_end_mpl4,
        "rho_end_MPl4": rho_end_mpl4,
        "rho_end_quarter_GeV": (rho_end_mpl4 ** 0.25) * M_PL_GEV,
    }


# Calibrate reference M_phi at N_* = 55 for BOTH ACT-DR6 (eps = +0.0168) and Pure R^2 (eps = 0)
REF_AS_55 = exact_slow_roll_state(EPS_AS, 55.0)
REF_PURE_55 = exact_slow_roll_state(0.0, 55.0)
M_PHI_REF = REF_AS_55["M_phi_MPl"]  # Exact M_Pl units calibrated to A_s = 2.10e-9!


# -----------------------------------------------------------------------------
# PART 1: Trans-Planckian UV Fixed Point -> Starobinsky Attractor Basin
# -----------------------------------------------------------------------------
def V_and_dV_as(phi, M_phi=M_PHI_REF, eps=EPS_AS):
    """
    Exact Einstein-frame UV-AS Starobinsky potential V(phi) and V'(phi) in M_Pl = 1 units.
    Smoothly handles phi < 0 (exponential wall) using |1 - e^{-sqrt(2/3)phi}|^p.
    """
    p = (2.0 - eps) / (1.0 - eps)
    delta = eps / (1.0 - eps)
    arg = -S23 * phi
    # Cap exponent to prevent overflow if a wild trajectory hits the deep negative wall
    if arg > 350.0:
        arg = 350.0
    ex = math.exp(arg)
    diff = 1.0 - ex
    adiff = abs(diff)
    if adiff < 1e-15:
        return 0.0, 0.0
    fac = math.exp(delta * S23 * phi)
    V = 0.75 * (M_phi ** 2) * fac * (adiff ** p)
    # Exact derivative: d/dphi [fac * |1 - ex|^p] = V * sqrt(2/3) * (delta + p * ex / (1 - ex))
    dV = V * S23 * (delta + p * ex / diff)
    return V, dV


def H_rg(rho, g_star):
    """Exact positive root H > 0 of 3 H^2 + (3/(8 pi g_*)) H^4 = rho."""
    if rho <= 0.0:
        return 1e-30
    if g_star is None or math.isinf(g_star):
        return math.sqrt(rho / 3.0)
    c = 8.0 * math.pi * g_star
    # Numerically stable form for both rho << c and rho >> c:
    # H^2 = (c/2) * (sqrt(1 + 4 rho / (3 c)) - 1) = (2 rho / 3) / (sqrt(1 + 4 rho / (3 c)) + 1)
    q = 4.0 * rho / (3.0 * c)
    H2 = (2.0 * rho / 3.0) / (math.sqrt(1.0 + q) + 1.0)
    return math.sqrt(max(H2, 1e-60))


def eps_H_rg(phidot, rho_uv, H, g_star):
    """Exact RG-improved slow-roll parameter eps_H = -H_dot / H^2."""
    denom = 1.0 if (g_star is None or math.isinf(g_star)) else (1.0 + (H * H) / (4.0 * math.pi * g_star))
    return (0.5 * phidot * phidot + (2.0 / 3.0) * rho_uv) / (H * H * denom)


def integrate_trajectory(phi_in, phidot_in, g_star, rho_uv_in=0.0, N_max=400.0, record_trace=False):
    """
    Integrate exact coupled RG-improved Friedmann + Klein-Gordon ODEs in e-fold time N:
        dphi/dN     = phidot / H
        dphidot/dN  = -3 phidot - V'(phi) / H
        rho_UV(N)   = rho_UV_in * exp(-4 N)
    using adaptive 4th-order Runge-Kutta (RK4).
    Tracks:
      - Attractor settling (K/V < 0.01 and eps_H < 0.05 on slow-roll plateau phi > 1.5)
      - Total slow-roll inflationary e-folds N_inf (from onset of eps_H < 1 to clean exit eps_H = 1)
      - Exact real-time GSL min(dS_dS/dN) >= 0
      - Kinetic-to-potential collapse factor (K/V)_in / (K/V)_attractor
    """
    phi = float(phi_in)
    phidot = float(phidot_in)
    rho_uv = float(rho_uv_in)
    N = 0.0

    V0, _ = V_and_dV_as(phi)
    K0 = 0.5 * phidot * phidot
    H0 = H_rg(K0 + V0 + rho_uv, g_star)
    KV_in = K0 / max(V0, 1e-30)

    settled = False
    N_settle = None
    KV_at_settle = None
    N_inf_start = None
    N_inf_end = None
    in_inflation = False
    clean_exit = False
    min_dS_dN = float("inf")
    phi_at_settle = None
    phi_min_reached = phi
    bounced_wall = False

    trace = {"N": [], "phi": [], "phidot": [], "H": [], "eps_H": [], "KV": [], "S_dS": []} if record_trace else None

    def rhs(p_val, pd_val, r_uv):
        V, dV = V_and_dV_as(p_val)
        H = H_rg(0.5 * pd_val * pd_val + V + r_uv, g_star)
        return pd_val / H, -3.0 * pd_val - dV / H

    steps = 0
    max_steps = 120000
    while N < N_max and steps < max_steps:
        V, dV = V_and_dV_as(phi)
        K = 0.5 * phidot * phidot
        rho = K + V + rho_uv
        H = H_rg(rho, g_star)
        eH = eps_H_rg(phidot, rho_uv, H, g_star)
        KV = K / max(V, 1e-30)
        # Exact real-time Gibbons-Hawking + RG floor entropy: S_dS = 8 pi^2 / H^2 + pi / g_*
        dS_dN = (16.0 * (math.pi ** 2) / (H * H)) * eH
        if dS_dN < min_dS_dN:
            min_dS_dN = dS_dN

        if phi < phi_min_reached:
            phi_min_reached = phi
        if phi < 0.0:
            bounced_wall = True

        if record_trace and (steps % 4 == 0 or N < 8.0):
            S_dS = (8.0 * math.pi ** 2) / (H * H) + (0.0 if (g_star is None or math.isinf(g_star)) else math.pi / g_star)
            trace["N"].append(N)
            trace["phi"].append(phi)
            trace["phidot"].append(phidot)
            trace["H"].append(H)
            trace["eps_H"].append(eH)
            trace["KV"].append(KV)
            trace["S_dS"].append(S_dS)

        # Detect slow-roll attractor settling on the plateau
        if (not settled) and (phi > 1.5) and (eH < 0.05) and (KV < 0.01):
            # Also verify velocity matches slow-roll attractor within 5%: |phidot + V'/(3H)| / |V'/(3H)| < 0.05
            pd_sr = -dV / (3.0 * H)
            if abs(pd_sr) > 0.0 and abs(phidot - pd_sr) / abs(pd_sr) < 0.05:
                settled = True
                N_settle = N
                KV_at_settle = KV
                phi_at_settle = phi

        # Track inflationary epoch (eps_H < 1)
        if (not in_inflation) and (eH < 1.0) and (phi > 1.0):
            in_inflation = True
            N_inf_start = N

        # Detect clean graceful exit (eps_H crosses 1.0 from below on descent)
        if in_inflation and (eH >= 1.0) and (phi < 1.5) and (N - N_inf_start > 1.0):
            N_inf_end = N
            clean_exit = True
            break

        # Early termination if trajectory failed to inflate and fell into oscillatory minimum
        if (not in_inflation) and (N > 15.0) and (abs(phi) < 1.0) and (K + V < 1e-8):
            break
        if N > 25.0 and (not in_inflation) and (abs(phi) < 2.0):
            break

        # Adaptive step size in N
        rate_phi = abs(phidot / H)
        rate_pd = abs(-3.0 * phidot - dV / H) / (abs(phidot) + 1e-9)
        dN = min(0.02, 0.025 / max(rate_phi, 1.0), 0.04 / max(rate_pd, 1.0))
        dN = max(dN, 1e-6)

        # Exact RK4 step (with exact exponential decay of rho_uv at sub-stages)
        r0 = rho_uv
        rm = rho_uv * math.exp(-2.0 * dN)
        r1 = rho_uv * math.exp(-4.0 * dN)

        k1_p, k1_v = rhs(phi, phidot, r0)
        k2_p, k2_v = rhs(phi + 0.5 * dN * k1_p, phidot + 0.5 * dN * k1_v, rm)
        k3_p, k3_v = rhs(phi + 0.5 * dN * k2_p, phidot + 0.5 * dN * k2_v, rm)
        k4_p, k4_v = rhs(phi + dN * k3_p, phidot + dN * k3_v, r1)

        phi += (dN / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        phidot += (dN / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        rho_uv = r1
        N += dN
        steps += 1

    N_inf = (N_inf_end - N_inf_start) if (clean_exit and N_inf_start is not None) else 0.0
    # If still inflating cleanly at N_max (very high phi_in -> N_inf > 400 e-folds), mark as huge inflation!
    still_inflating_at_cap = (in_inflation and not clean_exit and N >= N_max - 1e-3 and phi > 1.5)
    if still_inflating_at_cap:
        N_inf = N - N_inf_start
        # Compute analytical remaining e-folds from current phi to phi_end
        ex_now = math.exp(-S23 * phi)
        target = math.sqrt(3.0) - DELTA_AS
        x_end = target / (P_AS + target)
        N_rem = (1.5 / DELTA_AS) * (
            math.log(x_end / ex_now)
            - (1.0 + 0.5 * DELTA_AS) * math.log((DELTA_AS + 2.0 * x_end) / (DELTA_AS + 2.0 * ex_now))
        )
        N_inf += N_rem
        clean_exit = True

    success_60 = bool(settled and clean_exit and (N_inf >= 60.0))
    KV_collapse = (KV_in / KV_at_settle) if (settled and KV_at_settle and KV_at_settle > 0.0 and KV_in > 0.0) else 0.0

    return {
        "phi_in": phi_in,
        "phidot_in": phidot_in,
        "H_in": H0,
        "KV_in": KV_in,
        "settled": settled,
        "N_settle": N_settle,
        "phi_at_settle": phi_at_settle,
        "KV_at_settle": KV_at_settle,
        "KV_collapse_factor": KV_collapse,
        "N_inf": N_inf,
        "clean_exit": clean_exit,
        "success_60": success_60,
        "bounced_wall": bounced_wall,
        "min_dS_dN": min_dS_dN,
        "trace": trace,
    }


def run_attractor_study():
    phi_grid = np.linspace(4.5, 10.0, 5)
    phidot_grid = np.linspace(-0.5, 0.5, 5)

    # 1A: Pure scalaron vacuum (rho_UV = 0), 25-point grid for SM+U(1)_D (g_*=1.815) and Pure GR (g_*=0.816)
    results_1A = {}
    for label, g_val in [("SM_U1D", G_STAR_UV_SMU1D), ("Pure_GR", G_STAR_UV_PUREGR), ("Classical_GR", float("inf"))]:
        runs = []
        for phi0 in phi_grid:
            for pd0 in phidot_grid:
                r = integrate_trajectory(phi0, pd0, g_val, rho_uv_in=0.0, N_max=500.0)
                r.pop("trace", None)
                runs.append(r)
        n_succ = sum(1 for r in runs if r["success_60"])
        n_pos_succ = sum(1 for r in runs if r["phidot_in"] >= 0.0 and r["success_60"])
        n_pos_tot = sum(1 for r in runs if r["phidot_in"] >= 0.0)
        settle_times = [r["N_settle"] for r in runs if r["settled"] and r["phidot_in"] != 0.0]
        collapses = [r["KV_collapse_factor"] for r in runs if r["KV_collapse_factor"] > 0.0]
        results_1A[label] = {
            "g_star": None if math.isinf(g_val) else g_val,
            "n_total": len(runs),
            "n_success_60": n_succ,
            "success_fraction": n_succ / len(runs),
            "nonneg_phidot_success_fraction": n_pos_succ / n_pos_tot,
            "mean_N_settle_kinetic": float(np.mean(settle_times)) if settle_times else None,
            "max_N_settle_kinetic": float(np.max(settle_times)) if settle_times else None,
            "median_KV_collapse": float(np.median(collapses)) if collapses else None,
            "max_KV_collapse": float(np.max(collapses)) if collapses else None,
            "min_dS_dN_global": float(min(r["min_dS_dN"] for r in runs)),
            "runs": runs,
        }

    # 1B: Trans-Planckian UV Fixed-Point Bath (H_in = 1.0 M_Pl -> rho_UV(0) dominates at t=0!)
    #     Tests the exact 25-point grid (phi_in in [4.5, 10.0], phidot_in in [-0.5, +0.5])
    #     starting right at the Planckian UV fixed point H_in = 1.0 M_Pl!
    results_1B = {}
    H_target = 1.0
    for label, g_val in [("SM_U1D", G_STAR_UV_SMU1D), ("Pure_GR", G_STAR_UV_PUREGR), ("Classical_GR", float("inf"))]:
        rho_target = 3.0 * (H_target ** 2) * (
            1.0 if math.isinf(g_val) else (1.0 + (H_target ** 2) / (8.0 * math.pi * g_val))
        )
        runs = []
        for phi0 in phi_grid:
            for pd0 in phidot_grid:
                V0, _ = V_and_dV_as(phi0)
                rho_uv0 = max(rho_target - 0.5 * pd0 * pd0 - V0, 0.0)
                r = integrate_trajectory(phi0, pd0, g_val, rho_uv_in=rho_uv0, N_max=500.0)
                r.pop("trace", None)
                runs.append(r)
        n_succ = sum(1 for r in runs if r["success_60"])
        n_ge58_succ = sum(1 for r in runs if r["phi_in"] >= 5.8 and r["success_60"])
        n_ge58_tot = sum(1 for r in runs if r["phi_in"] >= 5.8)
        settle_times = [r["N_settle"] for r in runs if r["settled"]]
        collapses = [r["KV_collapse_factor"] for r in runs if r["KV_collapse_factor"] > 0.0]
        results_1B[label] = {
            "g_star": None if math.isinf(g_val) else g_val,
            "H_in_MPl": H_target,
            "rho_total_in_MPl4": rho_target,
            "n_total": len(runs),
            "n_success_60": n_succ,
            "success_fraction": n_succ / len(runs),
            "plateau_phi_ge_5p8_success_fraction": n_ge58_succ / n_ge58_tot,
            "mean_N_settle": float(np.mean(settle_times)) if settle_times else None,
            "min_N_settle": float(np.min(settle_times)) if settle_times else None,
            "max_N_settle": float(np.max(settle_times)) if settle_times else None,
            "median_KV_collapse": float(np.median(collapses)) if collapses else None,
            "max_KV_collapse": float(np.max(collapses)) if collapses else None,
            "min_dS_dN_global": float(min(r["min_dS_dN"] for r in runs)),
            "runs": runs,
        }

    # 1C: Direct head-to-head RG-improved H^4 vs Classical GR kinetic damping comparison
    #     (i) Planckian H_in ~ 1.2 M_Pl (phidot_in = +3.0)
    #     (ii) Deeply Trans-Planckian rho_kin = 200 M_Pl^4 (phidot_in = +20.0, where H^4/(8 pi g_*) dominates!)
    head_to_head = {}
    for regime_name, pd_test in [("H_in_1p2_MPl", 3.0), ("Deep_TransPlanck_phidot20", 20.0)]:
        head_to_head[regime_name] = {}
        for label, g_val in [("SM_U1D", G_STAR_UV_SMU1D), ("Pure_GR", G_STAR_UV_PUREGR), ("Classical_GR", float("inf"))]:
            r = integrate_trajectory(6.0, pd_test, g_val, rho_uv_in=0.0, N_max=400.0, record_trace=False)
            H0 = r["H_in"]
            eH0 = eps_H_rg(pd_test, 0.0, H0, g_val)
            head_to_head[regime_name][label] = {
                "H_in": H0,
                "eps_H_in": eH0,
                "N_settle": r["N_settle"],
                "phi_at_settle": r["phi_at_settle"],
                "KV_in": r["KV_in"],
                "KV_at_settle": r["KV_at_settle"],
                "KV_collapse_factor": r["KV_collapse_factor"],
                "N_inf": r["N_inf"],
                "min_dS_dN": r["min_dS_dN"],
            }

    # Record a few representative traces for plotting
    traces_plot = {}
    rho_uv_sm = 3.0 * (1.0 + 1.0 / (8.0 * math.pi * G_STAR_UV_SMU1D))
    for name, (p0, pd0, ruv) in [
        ("UV_bath_phi5p88_neg", (5.875, -0.5, rho_uv_sm - 0.125)),
        ("UV_bath_phi5p88_pos", (5.875, +0.5, rho_uv_sm - 0.125)),
        ("UV_bath_phi7p25_neg", (7.25, -0.5, rho_uv_sm - 0.125)),
        ("UV_bath_phi10p0_neg", (10.0, -0.5, rho_uv_sm - 0.125)),
        ("Pure_kin_phi5p88_pos", (5.875, +0.5, 0.0)),
        ("Pure_kin_phi5p88_zero", (5.875, 0.0, 0.0)),
    ]:
        traces_plot[name] = integrate_trajectory(p0, pd0, G_STAR_UV_SMU1D, rho_uv_in=ruv, N_max=250.0, record_trace=True)

    return phi_grid, phidot_grid, results_1A, results_1B, head_to_head, traces_plot


# -----------------------------------------------------------------------------
# PART 2: Exact Scalaron Perturbative Reheating & Self-Consistent N_* Calibration
# -----------------------------------------------------------------------------
def exact_boltzmann_reheating_factor(Gamma_over_H_end=1e-7):
    """
    Exact 2-fluid perturbative reheating ODE integration (in dimensionless time tau = Gamma_phi * t):
        d(rho_phi)/dtau + 3 h rho_phi = -rho_phi
        d(rho_r)/dtau   + 4 h rho_r   = +rho_phi
        h = sqrt((rho_phi + rho_r) / 3)
    Finds the exact ratio c_reh = H_reh / Gamma_phi at radiation-matter equality (rho_r = rho_phi)
    and exact asymptotic radiation entropy factor (rho_r a^4)_inf!
    This calibrates T_reh = (90 / (pi^2 g_*))^{1/4} * sqrt(c_reh * M_Pl * Gamma_phi) with ZERO guesswork.
    """
    # Scale-free variables: u = rho_phi / (3 Gamma^2 M_Pl^2), v = rho_r / (3 Gamma^2 M_Pl^2)
    # Then h = H / Gamma = sqrt(u + v). Start at u0 = (1/Gamma_over_H_end)^2 >> 1 (early MD).
    u = 1.0 / (Gamma_over_H_end ** 2)
    v = 0.0
    N = 0.0
    h_eq = None
    # Integrate in e-fold time N = ln(a / a_end):
    #   du/dN = -3 u - u / h
    #   dv/dN = -4 v + u / h
    dN = 0.002
    N_max = 45.0
    steps = int(N_max / dN)
    for _ in range(steps):
        h = math.sqrt(u + v)
        if h_eq is None and v >= u:
            h_eq = h
        if u < 1e-12 * v and v > 0.0:
            break
        # RK4
        def f(uu, vv):
            hh = math.sqrt(max(uu + vv, 1e-300))
            return -3.0 * uu - uu / hh, -4.0 * vv + uu / hh

        k1u, k1v = f(u, v)
        k2u, k2v = f(u + 0.5 * dN * k1u, v + 0.5 * dN * k1v)
        k3u, k3v = f(u + 0.5 * dN * k2u, v + 0.5 * dN * k2v)
        k4u, k4v = f(u + dN * k3u, v + dN * k3v)
        u += (dN / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        v += (dN / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        u = max(u, 0.0)
        N += dN

    # Exact effective reheating density from asymptotic radiation entropy:
    # In pure MD -> instantaneous RD transition at rho_reh_eff:
    #   a_end^3 rho_end * (a_reh / a_end) = a_inf^4 rho_r_inf
    #   => (rho_r * a^4)_inf = rho_end * (rho_end / rho_reh_eff)^{1/3}
    #   => rho_reh_eff / rho_end = [ rho_end / (rho_r * a^4)_inf ]^3
    u0 = 1.0 / (Gamma_over_H_end ** 2)
    rad_a4 = v * math.exp(4.0 * N)
    # In units of 3 Gamma^2 M_Pl^2, rho_reh_eff = (u0^4 / rad_a4^3)
    rho_reh_eff_in_units = (u0 ** 4) / (rad_a4 ** 3)
    c_eff = math.sqrt(rho_reh_eff_in_units)  # H_reh_eff / Gamma_phi
    return float(h_eq), float(c_eff)


def solve_reheating_calibrated_pivot(
    eps, N_dec, w_reh=0.0, g_reh=G_STAR_SM, k_star_GeV=K_STAR_005_GEV, c_reh=None
):
    """
    Self-consistently solves for (N_*, M_phi, Gamma_phi, T_reh, N_reh, n_s, r, alpha_s)
    using exact first-principles Liddle-Leach / Planck 2018 pivot matching:
        N_* = -ln(k_* / (a_0 T_0)) + (1/3) ln(g_{*s,0} / g_{*s,reh})
              + (1/4) ln(pi^2 g_{*,reh} / 30) + ln(H_* / rho_end^{1/4})
              + [(1 - 3 w_reh) / (12 (1 + w_reh))] ln(rho_reh / rho_end)
    where Gamma_phi = N_dec M_phi^3 / (192 pi M_Pl^2) and rho_reh = 3 M_Pl^2 (c_reh Gamma_phi)^2.
    """
    if c_reh is None:
        c_reh = 1.0  # Standard H_reh = Gamma_phi (Boltzmann exact c_eff reported alongside!)

    N_cur = 54.0
    for _ in range(30):
        sr = exact_slow_roll_state(eps, N_cur)
        M_phi_GeV = sr["M_phi_GeV"]
        H_star_GeV = sr["H_star_GeV"]
        rho_end_GeV4 = sr["rho_end_MPl4"] * (M_PL_GEV ** 4)

        Gamma_GeV = (N_dec * (M_phi_GeV ** 3)) / (192.0 * math.pi * (M_PL_GEV ** 2))
        H_reh_GeV = c_reh * Gamma_GeV
        rho_reh_GeV4 = 3.0 * (M_PL_GEV ** 2) * (H_reh_GeV ** 2)
        # Physical cap: rho_reh cannot exceed rho_end (instantaneous reheating)
        rho_reh_GeV4 = min(rho_reh_GeV4, rho_end_GeV4)
        T_reh_GeV = ((30.0 * rho_reh_GeV4) / ((math.pi ** 2) * g_reh)) ** 0.25

        # Reheating e-folds N_reh = [1 / (3 (1 + w_reh))] ln(rho_end / rho_reh)
        N_reh = (1.0 / (3.0 * (1.0 + w_reh))) * math.log(rho_end_GeV4 / rho_reh_GeV4)

        # Exact first-principles Liddle-Leach pivot formula
        N_new = (
            -math.log(k_star_GeV / T0_GEV)
            + (1.0 / 3.0) * math.log(G_STAR_S0 / g_reh)
            + 0.25 * math.log((math.pi ** 2) * g_reh / 30.0)
            + math.log(H_star_GeV / (rho_end_GeV4 ** 0.25))
            + ((1.0 - 3.0 * w_reh) / (12.0 * (1.0 + w_reh))) * math.log(rho_reh_GeV4 / rho_end_GeV4)
        )
        if abs(N_new - N_cur) < 1e-12:
            N_cur = N_new
            break
        N_cur = 0.5 * N_cur + 0.5 * N_new

    sr = exact_slow_roll_state(eps, N_cur)
    M_phi_GeV = sr["M_phi_GeV"]
    rho_end_GeV4 = sr["rho_end_MPl4"] * (M_PL_GEV ** 4)
    Gamma_GeV = (N_dec * (M_phi_GeV ** 3)) / (192.0 * math.pi * (M_PL_GEV ** 2))
    rho_reh_GeV4 = min(3.0 * (M_PL_GEV ** 2) * ((c_reh * Gamma_GeV) ** 2), rho_end_GeV4)
    T_reh_GeV = ((30.0 * rho_reh_GeV4) / ((math.pi ** 2) * g_reh)) ** 0.25
    N_reh = (1.0 / (3.0 * (1.0 + w_reh))) * math.log(rho_end_GeV4 / rho_reh_GeV4)

    # Also compute exact canonical Liddle-Leach decomposition
    V_star_q = sr["V_star_quarter_GeV"]
    z_ns_act = (sr["n_s"] - NS_ACT) / NS_ACT_SIG
    snr_r_nextgen = sr["r"] / SIGMA_R_NEXTGEN

    return {
        "eps": eps,
        "N_dec": N_dec,
        "w_reh": w_reh,
        "g_reh": g_reh,
        "c_reh": c_reh,
        "k_star_Mpc_inv": k_star_GeV / MPC_INV_TO_GEV,
        "M_phi_GeV": M_phi_GeV,
        "Gamma_phi_GeV": Gamma_GeV,
        "T_reh_GeV": T_reh_GeV,
        "rho_reh_quarter_GeV": rho_reh_GeV4 ** 0.25,
        "rho_end_quarter_GeV": rho_end_GeV4 ** 0.25,
        "V_star_quarter_GeV": V_star_q,
        "H_star_GeV": sr["H_star_GeV"],
        "N_reh": N_reh,
        "N_star": N_cur,
        "n_s": sr["n_s"],
        "r": sr["r"],
        "alpha_s": sr["alpha_s"],
        "z_score_P_ACT_LB_ns": z_ns_act,
        "r_within_BK18_95CL": bool(sr["r"] < R_BK18_95),
        "LiteBIRD_CMBS4_sigma_r": snr_r_nextgen,
    }


def main():
    print("=" * 82)
    print("TRACK 43: Trans-Planckian UV Fixed Point -> Starobinsky Attractor & Reheating")
    print("=" * 82)

    # Exact Boltzmann reheating calibration factor
    h_eq_boltz, c_eff_boltz = exact_boltzmann_reheating_factor(1e-6)
    print(f"\n[EXACT 2-FLUID BOLTZMANN REHEATING CALIBRATION]")
    print(f"  Radiation-matter equality: H_eq / Gamma_phi       = {h_eq_boltz:.6f}")
    print(f"  Exact entropy-matched:     H_reh_eff / Gamma_phi  = {c_eff_boltz:.6f}")
    print(f"  => T_reh = (90/(pi^2 g_*))^(1/4) * sqrt({c_eff_boltz:.4f} * M_Pl * Gamma_phi)")

    print(f"\n[REFERENCE CALIBRATED SCALARON MASS AT N_* = 55 (A_s = 2.10e-9)]")
    print(f"  Pure Starobinsky (eps = 0.0000): M_phi = {REF_PURE_55['M_phi_GeV']:.4e} GeV, "
          f"H_* = {REF_PURE_55['H_star_GeV']:.4e} GeV, n_s = {REF_PURE_55['n_s']:.5f}, r = {REF_PURE_55['r']:.5f}")
    print(f"  UV-AS Starobinsky (eps = +0.0168): M_phi = {REF_AS_55['M_phi_GeV']:.4e} GeV, "
          f"H_* = {REF_AS_55['H_star_GeV']:.4e} GeV, n_s = {REF_AS_55['n_s']:.5f}, r = {REF_AS_55['r']:.5f}")

    # Part 1: Attractor Basin
    phi_grid, phidot_grid, res_1A, res_1B, h2h, traces_plot = run_attractor_study()

    print("\n" + "-" * 82)
    print("[PART 1A: 25-Point Pure Scalaron Basin (rho_UV = 0, phi_in in [4.5,10], phidot_in in [-0.5,+0.5])]")
    for label in ["SM_U1D", "Pure_GR", "Classical_GR"]:
        d = res_1A[label]
        print(f"  {label:12s} (g_*={str(d['g_star']):>5s}): success(N>=60) = {d['n_success_60']:2d}/{d['n_total']} "
              f"({100*d['success_fraction']:5.1f}%), phidot>=0 success = {100*d['nonneg_phidot_success_fraction']:5.1f}%, "
              f"mean dN_settle = {d['mean_N_settle_kinetic']:.2f}, med(K/V collapse) = {d['median_KV_collapse']:.2e}, "
              f"min(dS/dN) = {d['min_dS_dN_global']:.2e}")

    print("\n[PART 1B: 25-Point Trans-Planckian UV Fixed-Point Bath Basin (H_in = 1.0 M_Pl)]")
    for label in ["SM_U1D", "Pure_GR", "Classical_GR"]:
        d = res_1B[label]
        print(f"  {label:12s} (g_*={str(d['g_star']):>5s}): success(N>=60) = {d['n_success_60']:2d}/{d['n_total']} "
              f"({100*d['success_fraction']:5.1f}%), plateau(phi>=5.8) = {100*d['plateau_phi_ge_5p8_success_fraction']:5.1f}%, "
              f"dN_settle = [{d['min_N_settle']:.2f}, {d['max_N_settle']:.2f}] (mean {d['mean_N_settle']:.2f}), "
              f"med(K/V collapse) = {d['median_KV_collapse']:.2e}, min(dS/dN) = {d['min_dS_dN_global']:.2e}")

    print("\n[PART 1C: Head-to-Head Trans-Planckian Kinetic Damping (RG H^4 vs Classical GR)]")
    for regime_name, reg_dict in h2h.items():
        print(f"  Regime {regime_name}:")
        for label in ["SM_U1D", "Pure_GR", "Classical_GR"]:
            d = reg_dict[label]
            print(f"    {label:12s}: H_in={d['H_in']:.4f} M_Pl, eps_H(0)={d['eps_H_in']:.4f} (UV->1.5 vs GR=3.0), "
                  f"dN_settle={d['N_settle']:.3f}, phi_settle={d['phi_at_settle']:.2f} M_Pl, "
                  f"K/V collapse={d['KV_collapse_factor']:.2e}")

    # Part 2: Exact Reheating & Pivot Calibration
    print("\n" + "-" * 82)
    print("[PART 2: Exact Scalaron Perturbative Reheating & Self-Consistent N_* Calibration]")

    benchmarks = {}
    configs = [
        ("Pure_R2_SM_Higgs_Boltz_k005", 0.0, 4, 0.0, G_STAR_SM, K_STAR_005_GEV, c_eff_boltz),
        ("Pure_R2_SM_Higgs_Std_k005", 0.0, 4, 0.0, G_STAR_SM, K_STAR_005_GEV, 1.0),
        ("UVAS_SM_Higgs_Boltz_k005", EPS_AS, 4, 0.0, G_STAR_SM, K_STAR_005_GEV, c_eff_boltz),
        ("UVAS_SM_Higgs_Std_k005", EPS_AS, 4, 0.0, G_STAR_SM, K_STAR_005_GEV, 1.0),
        ("UVAS_SM_Higgs_Boltz_k0002", EPS_AS, 4, 0.0, G_STAR_SM, K_STAR_0002_GEV, c_eff_boltz),
        ("UVAS_SM_U1D_Ndec12_w0_k005", EPS_AS, 12, 0.0, G_STAR_SM_U1D, K_STAR_005_GEV, c_eff_boltz),
        ("UVAS_SM_U1D_Ndec24_w0_k005", EPS_AS, 24, 0.0, G_STAR_SM_U1D, K_STAR_005_GEV, c_eff_boltz),
        ("UVAS_SM_U1D_Ndec12_w16_k005", EPS_AS, 12, 1.0 / 6.0, G_STAR_SM_U1D, K_STAR_005_GEV, c_eff_boltz),
        ("UVAS_SM_U1D_Ndec24_w13_k005", EPS_AS, 24, 1.0 / 3.0, G_STAR_SM_U1D, K_STAR_005_GEV, c_eff_boltz),
        ("UVAS_SM_U1D_Ndec12_w16_k0002", EPS_AS, 12, 1.0 / 6.0, G_STAR_SM_U1D, K_STAR_0002_GEV, c_eff_boltz),
    ]
    for name, eps_v, nd, wr, gr, ks, cr in configs:
        b = solve_reheating_calibrated_pivot(eps_v, nd, wr, gr, ks, cr)
        benchmarks[name] = b
        print(f"  {name:30s}: M_phi={b['M_phi_GeV']:.2e} GeV, T_reh={b['T_reh_GeV']:.2e} GeV, "
              f"N_reh={b['N_reh']:5.2f}, N_*={b['N_star']:5.2f} -> "
              f"n_s={b['n_s']:.5f} ({b['z_score_P_ACT_LB_ns']:+.2f} sig), "
              f"r={b['r']:.5f} ({b['LiteBIRD_CMBS4_sigma_r']:.1f} sig LB), a_s={b['alpha_s']:+.5f}")

    # Full 2D scan over N_dec in [4, 24] and w_reh in [0, 1/3] for eps = +0.0168 (k_* = 0.05 Mpc^-1)
    N_dec_scan = [4, 6, 8, 12, 16, 20, 24]
    w_reh_scan = [0.0, 1.0 / 12.0, 1.0 / 6.0, 0.25, 1.0 / 3.0]
    scan_grid = []
    for nd in N_dec_scan:
        for wr in w_reh_scan:
            g_r = G_STAR_SM if nd == 4 else G_STAR_SM_U1D
            b = solve_reheating_calibrated_pivot(EPS_AS, nd, wr, g_r, K_STAR_005_GEV, c_eff_boltz)
            scan_grid.append(b)

    # Also compute exact reheating-calibrated optimal eps that hits n_s = 0.9743 at k_* = 0.05 Mpc^-1
    # for canonical SM Higgs (N_dec=4, w_reh=0) vs SM+U(1)_D (N_dec=12, w_reh=1/6)
    def find_eps_for_ns_target(target_ns, N_dec, w_reh, g_reh):
        e_lo, e_hi = 0.0, 0.04
        for _ in range(50):
            e_mid = 0.5 * (e_lo + e_hi)
            b = solve_reheating_calibrated_pivot(e_mid, N_dec, w_reh, g_reh, K_STAR_005_GEV, c_eff_boltz)
            if b["n_s"] < target_ns:
                e_lo = e_mid
            else:
                e_hi = e_mid
        return solve_reheating_calibrated_pivot(0.5 * (e_lo + e_hi), N_dec, w_reh, g_reh, K_STAR_005_GEV, c_eff_boltz)

    opt_reheat_SM = find_eps_for_ns_target(NS_ACT, 4, 0.0, G_STAR_SM)
    opt_reheat_U1D = find_eps_for_ns_target(NS_ACT, 12, 1.0 / 6.0, G_STAR_SM_U1D)
    print("\n[SELF-CONSISTENT EXACT REHEATING BULLSEYE FOR P-ACT-LB n_s = 0.9743 (k_* = 0.05 Mpc^-1)]")
    print(f"  SM Higgs (N_dec=4, w=0):          eps = +{opt_reheat_SM['eps']:.4f}, N_* = {opt_reheat_SM['N_star']:.2f}, "
          f"T_reh = {opt_reheat_SM['T_reh_GeV']:.2e} GeV, r = {opt_reheat_SM['r']:.5f}, alpha_s = {opt_reheat_SM['alpha_s']:+.5f}")
    print(f"  SM + U(1)_D (N_dec=12, w=1/6):    eps = +{opt_reheat_U1D['eps']:.4f}, N_* = {opt_reheat_U1D['N_star']:.2f}, "
          f"T_reh = {opt_reheat_U1D['T_reh_GeV']:.2e} GeV, r = {opt_reheat_U1D['r']:.5f}, alpha_s = {opt_reheat_U1D['alpha_s']:+.5f}")

    # Summarize ranges across full (N_dec in [4,24], w_reh in [0,1/3]) scan at fixed eps = +0.0168
    ns_vals = [b["n_s"] for b in scan_grid]
    r_vals = [b["r"] for b in scan_grid]
    Nstar_vals = [b["N_star"] for b in scan_grid]
    Treh_vals = [b["T_reh_GeV"] for b in scan_grid]
    z_vals = [b["z_score_P_ACT_LB_ns"] for b in scan_grid]

    print(f"\n[FIXED eps = +0.0168 SCAN SUMMARY (N_dec in [4,24], w_reh in [0,1/3], k_*=0.05 Mpc^-1)]")
    print(f"  N_*   range: [{min(Nstar_vals):.2f}, {max(Nstar_vals):.2f}]")
    print(f"  T_reh range: [{min(Treh_vals):.2e}, {max(Treh_vals):.2e}] GeV")
    print(f"  n_s   range: [{min(ns_vals):.5f}, {max(ns_vals):.5f}]  (z vs ACT: [{min(z_vals):+.2f}, {max(z_vals):+.2f}] sigma)")
    print(f"  r     range: [{min(r_vals):.5f}, {max(r_vals):.5f}]  (LiteBIRD/CMB-S4: {min(r_vals)/0.001:.1f}-{max(r_vals)/0.001:.1f} sigma)")

    # -------------------------------------------------------------------------
    # Save JSON Results
    # -------------------------------------------------------------------------
    out_json = {
        "track": 43,
        "title": "Trans-Planckian UV Fixed Point -> Starobinsky Plateau Attractor & Exact Scalaron Reheating Calibration",
        "conventions": {
            "M_Pl_red_GeV": M_PL_GEV,
            "eps_AS": EPS_AS,
            "p_AS": P_AS,
            "delta_AS": DELTA_AS,
            "g_star_SM_U1D": G_STAR_UV_SMU1D,
            "g_star_Pure_GR": G_STAR_UV_PUREGR,
            "A_s_Planck": A_S_PLANCK,
            "boltzmann_H_eq_over_Gamma": h_eq_boltz,
            "boltzmann_H_reh_eff_over_Gamma": c_eff_boltz,
        },
        "reference_N55": {
            "pure_starobinsky": REF_PURE_55,
            "uv_as_starobinsky": REF_AS_55,
        },
        "part1_attractor_basin": {
            "phi_grid_MPl": phi_grid.tolist(),
            "phidot_grid_MPl2": phidot_grid.tolist(),
            "grid_1A_pure_scalaron_vacuum": {
                k: {kk: vv for kk, vv in v.items() if kk != "runs"} for k, v in res_1A.items()
            },
            "grid_1A_SM_U1D_runs": res_1A["SM_U1D"]["runs"],
            "grid_1B_transplanckian_UV_bath_H1": {
                k: {kk: vv for kk, vv in v.items() if kk != "runs"} for k, v in res_1B.items()
            },
            "grid_1B_SM_U1D_runs": res_1B["SM_U1D"]["runs"],
            "part1C_head_to_head_kinetic_H1": h2h,
        },
        "part2_reheating_calibration": {
            "benchmarks": benchmarks,
            "optimal_reheating_bullseye_SM_Higgs": opt_reheat_SM,
            "optimal_reheating_bullseye_SM_U1D": opt_reheat_U1D,
            "scan_summary_eps_0p0168_k005": {
                "N_dec_values": N_dec_scan,
                "w_reh_values": w_reh_scan,
                "N_star_min": min(Nstar_vals),
                "N_star_max": max(Nstar_vals),
                "T_reh_min_GeV": min(Treh_vals),
                "T_reh_max_GeV": max(Treh_vals),
                "n_s_min": min(ns_vals),
                "n_s_max": max(ns_vals),
                "r_min": min(r_vals),
                "r_max": max(r_vals),
                "z_act_min": min(z_vals),
                "z_act_max": max(z_vals),
            },
            "scan_grid": scan_grid,
        },
        "lean4_algebraic_inequalities": [
            "rg_friedmann_positive_root: For g_* > 0 and rho >= 0, H^2 = 4 pi g_* (sqrt(1 + rho/(6 pi g_*)) - 1) satisfies 3 H^2 + (3/(8 pi g_*)) H^4 = rho and H^2 <= rho/3.",
            "rg_kination_softening: eps_H = (phi_dot^2 / 2) / (H^2 (1 + H^2/(4 pi g_*))) satisfies 0 <= eps_H < 3 for all H > 0, and eps_H -> 3/2 in the trans-Planckian UV limit H^2 >> 4 pi g_*.",
            "rg_realtime_gsl: dS_dS/dN = (16 pi^2 / H^2) * eps_H >= 0 identically along every causal trajectory.",
            "liddle_leach_reheating_monotonicity: For 0 <= w_reh <= 1/3 and 0 < rho_reh <= rho_end, [(1 - 3 w_reh)/(12(1 + w_reh))] ln(rho_reh / rho_end) <= 0, strictly increasing with w_reh and with N_dec.",
        ],
    }

    json_path = os.path.join(OUT_DIR, "track43_results.json")
    with open(json_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved {json_path}")

    # -------------------------------------------------------------------------
    # Plot 3-Panel Publication Figure
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=180)

    # Panel (a): Trans-Planckian Attractor Funnel (H_in = 1 M_Pl -> Starobinsky Plateau)
    ax = axes[0]
    colors = ["#164480", "#0f766e", "#7c3aed", "#b45309", "#dc2626", "#475569"]
    labels = {
        "UV_bath_phi5p88_neg": r"UV bath: $\phi_{\rm in}=5.88, \dot\phi_{\rm in}=-0.5$",
        "UV_bath_phi5p88_pos": r"UV bath: $\phi_{\rm in}=5.88, \dot\phi_{\rm in}=+0.5$",
        "UV_bath_phi7p25_neg": r"UV bath: $\phi_{\rm in}=7.25, \dot\phi_{\rm in}=-0.5$",
        "UV_bath_phi10p0_neg": r"UV bath: $\phi_{\rm in}=10.0, \dot\phi_{\rm in}=-0.5$",
        "Pure_kin_phi5p88_pos": r"Pure kin: $\phi_{\rm in}=5.88, \dot\phi_{\rm in}=+0.5$",
        "Pure_kin_phi5p88_zero": r"Zero kin: $\phi_{\rm in}=5.88, \dot\phi_{\rm in}=0$",
    }
    for (name, tr), col in zip(traces_plot.items(), colors):
        t = tr["trace"]
        N_arr = np.array(t["N"])
        H_arr = np.array(t["H"])
        ax.semilogy(N_arr, H_arr, lw=1.9, color=col, label=labels[name])
    ax.axhline(REF_AS_55["H_star_MPl"], color="black", ls=":", lw=1.2, label=r"Inflation $H_* \approx 8.4\times 10^{-6}\,M_{\rm Pl}$")
    ax.set_xlim(0, 95)
    ax.set_ylim(1e-6, 2.0)
    ax.set_xlabel(r"Cosmic $e$-folds $N = \ln(a/a_{\rm in})$", fontsize=9.5)
    ax.set_ylabel(r"Hubble rate $H(N) / M_{\rm Pl}$", fontsize=9.5)
    ax.set_title(r"(a) Trans-Planckian Attractor ($g_* = 1.815$)", fontsize=10.0, fontweight="bold")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=6.5, loc="upper right", framealpha=0.92)

    # Panel (b): 25-Point Basin Heatmap (UV Bath H_in = 1.0 M_Pl vs Pure Scalaron)
    ax = axes[1]
    N_mat = np.zeros((len(phidot_grid), len(phi_grid)))
    for r in res_1B["SM_U1D"]["runs"]:
        i = int(np.argmin(np.abs(phidot_grid - r["phidot_in"])))
        j = int(np.argmin(np.abs(phi_grid - r["phi_in"])))
        N_mat[i, j] = min(r["N_inf"], 200.0)
    im = ax.imshow(
        N_mat, origin="lower", aspect="auto", cmap="viridis",
        extent=[phi_grid[0] - 0.6875, phi_grid[-1] + 0.6875, phidot_grid[0] - 0.125, phidot_grid[-1] + 0.125],
        vmin=0.0, vmax=200.0,
    )
    for i, pd0 in enumerate(phidot_grid):
        for j, phi0 in enumerate(phi_grid):
            val = N_mat[i, j]
            txt = f"{val:.0f}" if val < 199.5 else ">200"
            ax.text(phi0, pd0, txt, ha="center", va="center", fontsize=7.8,
                    color="white" if val < 110 else "black", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Inflationary $e$-folds $N_{\rm inf}$", fontsize=8.5)
    n_b_succ = res_1B["SM_U1D"]["n_success_60"]
    ax.set_xlabel(r"Initial field $\phi_{\rm in} / M_{\rm Pl}$", fontsize=9.5)
    ax.set_ylabel(r"Initial velocity $\dot\phi_{\rm in} / M_{\rm Pl}^2$", fontsize=9.5)
    ax.set_title(fr"(b) 25-Point Basin at $H_{{\rm in}}=M_{{\rm Pl}}$ ({n_b_succ}/25, $N_{{\rm inf}}\geq 60$)", fontsize=9.6, fontweight="bold")

    # Panel (c): Exact Reheating-Calibrated (n_s, r) vs 2025 P-ACT-LB-BK18
    ax = axes[2]
    ax.axvspan(NS_ACT - 2 * NS_ACT_SIG, NS_ACT + 2 * NS_ACT_SIG, color="#bfdbfe", alpha=0.35)
    ax.axvspan(NS_ACT - NS_ACT_SIG, NS_ACT + NS_ACT_SIG, color="#60a5fa", alpha=0.40, label=r"P-ACT-LB 2025 $1\sigma$")
    ax.axhline(0.005, color="#0f766e", ls=":", lw=1.5, label=r"LiteBIRD/CMB-S4 $5\sigma$ ($r=0.005$)")

    # Plot reheating trajectories across N_dec in [4, 24] for w_reh = 0, 1/6, 1/3
    for wr, col, ls, lbl in [
        (0.0, "#164480", "-", r"UV-AS ($\epsilon=0.0168$, $w_{\rm reh}=0$)"),
        (1.0 / 6.0, "#7c3aed", "--", r"UV-AS ($\epsilon=0.0168$, $w_{\rm reh}=1/6$)"),
        (1.0 / 3.0, "#0f766e", "-.", r"UV-AS ($\epsilon=0.0168$, $w_{\rm reh}=1/3$)"),
    ]:
        pts = [b for b in scan_grid if abs(b["w_reh"] - wr) < 1e-6]
        ax.plot([p["n_s"] for p in pts], [p["r"] for p in pts], marker="o", color=col, ls=ls, lw=2.0, ms=4.5, label=lbl)

    # Pure Starobinsky (eps = 0) reheating point
    b_p = benchmarks["Pure_R2_SM_Higgs_Boltz_k005"]
    ax.scatter([b_p["n_s"]], [b_p["r"]], color="#dc2626", ec="black", s=85, zorder=8,
               label=fr"Pure $R^2$ SM Higgs ($N_*={b_p['N_star']:.1f}$)")
    # Optimal reheating-calibrated SM Higgs & SM+U(1)_D bullseyes
    ax.scatter([opt_reheat_SM["n_s"]], [opt_reheat_SM["r"]], color="#facc15", ec="black", s=130, marker="*", zorder=9,
               label=fr"Reheat-calibrated ($\epsilon={opt_reheat_SM['eps']:.4f}$)")

    ax.set_xlim(0.958, 0.983)
    ax.set_ylim(0.002, 0.012)
    ax.set_xlabel(r"Scalar spectral index $n_s(N_*)$", fontsize=9.5)
    ax.set_ylabel(r"Tensor-to-scalar ratio $r(N_*)$", fontsize=9.5)
    ax.set_title(r"(c) Reheating-Calibrated $(n_s, r)$ ($k_*=0.05\,\mathrm{Mpc}^{-1}$)", fontsize=9.6, fontweight="bold")
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.92)

    plt.tight_layout()
    fig_path = str(PREVIEW_DIR / "track43_uv_to_starobinsky_reheating.png")
    plt.savefig(fig_path, dpi=180)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
