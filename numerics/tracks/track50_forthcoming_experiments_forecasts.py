#!/usr/bin/env python3
"""
Track 50: Forthcoming Experiments Fisher-Forecast & Discovery-Pipeline (2026-2040)
===================================================================================
Causal Spectral Closures / Herglotz Asymptotic Safety Program

Self-contained NumPy + Matplotlib (NO SciPy) quantitative Fisher-matrix, SNR,
and discovery-significance forecast pipeline across ALL FIVE 2026-2040
Experimental Gates:

  Gate 1 -- Table-Top Quantum Gravity (Sub-Micron Osmium CQ Falsification, 2026-2032):
    Exact self-dual cutoff-free CQ signal S_a^{CQ}(R, rho, t) vs. total noise
    S_a^{tot} = S_a^{SQL}(zeta) + S_a^{gas}(P, T) + S_a^{BB}(T_env) for levitated
    Osmium (rho = 22,590 kg/m^3), sweeping R in [0.2, 5.0] um, t in [1, 30] s,
    squeezing zeta in {1.0, 0.316, 0.10, 0.0316} (0, 5, 10, 15 dB),
    T in [10 mK, 4 K], P in [1e-16, 1e-12] Pa. Exact required UHV pressure P_max,
    cryogenic temperature T_max, and observation integration time T_obs to reach
    5-sigma falsification of ALL cutoff-free non-Markovian CQ gravity models at
    R_* = 0.836 um, t = 10 s, 10 dB.

  Gate 2 -- Primordial Cosmology & Neutrinos (SO, LiteBIRD, CMB-S4, JUNO+DESI+Euclid):
    Exact 2D Fisher matrix F_ij for (eps, N_*) and (n_s, r) using exact Track 43
    f(R) = R + alpha R^{2-eps} slow-roll mapping; discovery S/N of reheating-
    calibrated UV-AS Starobinsky (n_s = 0.9742, r = 0.0068, eps = +0.0168) and
    Delta chi^2 / sigma-separation from Pure R^2 Starobinsky (n_s = 0.9624, r = 0.0040).
    Exact JUNO + DESI DR3 + Euclid neutrino-mass forecast testing the Track 45
    Seesaw Leptogenesis Gauge Dichotomy (Option A minimal 2 N_R: m_{nu_1}=0 =>
    sum m_nu^{NO} = 58.9 meV vs. IO >= 99.5 meV and quasi-degenerate 3 N_R + U(1)_{B-L}).

  Gate 3 -- Dynamical Dark Energy & Structure Growth (DESI DR3, Euclid, Roman, LSST):
    Exact Fisher-matrix forecast on (w_0, w_a) and microscopic causal 1-pseudomode
    parameters (nu_M, z_peak, eps_Q) via exact Track 39 ODE Jacobian and Track 40
    linear-perturbation S_8 + ISW sensitivities. Projected sigma-rejection of static
    LambdaCDM across Pantheon+, DESY5, and Union3 benchmarks, plus exact sigma-
    separation between conserved-matter (eps_Q = 0, S_8 = 0.837-0.844) and hybrid
    (eps_Q = 0.30, S_8 = 0.809) coupling via Euclid/LSST S_8 + CMB-S4/SO ISW.

  Gate 4 -- Dark U(1)_D Haloscopes, Beam Dumps & CMB-S4 Delta N_eff:
    Exact signal power and 5-sigma kinetic-mixing sensitivity eps_mix for BREAD
    (A_dish = 10 m^2, T_sys = 20 K / coherent SQL / bolometric NEP / single-photon
    quantum-limited, T_int = 1 yr) at m_{A'} = 3.44 meV (nu = 830.5 GHz) and across
    the 1-sigma band [2.05, 6.89] meV ([496 GHz, 1.67 THz]). Complementary coverage
    of MADMAX, NA64, LDMX, FASER2, Belle II, and CMB-S4 Delta N_eff.

  Gate 5 -- Strong-Field GWs (LVK O5, ET, CE, LISA, BBO) & Early-FTQC Roadmap:
    Exact ringdown Fisher forecast on (delta f_220, delta tau_220) and effective
    core-scale bound ell_eff / M for a/M = 0.7 and a/M = 0.998 (exploiting Track 37
    311x / 3,104x spin amplification). Exact integrated SGWB SNR (T_obs = 3 yr)
    for pre-BBN PBH cold-remnant Poisson-induced SGWB across ET (18-23 Hz peak),
    LISA (mHz-0.1 Hz), and BBO/DECIGO (0.1-10 Hz, plus UV-AS Starobinsky tensor
    background Omega_GW h^2 = 8.9e-18). Rotated surface-code early-FTQC hardware
    roadmap mapping p_phys in {1e-3, 1e-4} and distance d to physical qubits and
    wall-clock runtime for Track 33 remnant Page-curve and 4D Herglotz circuits.

Outputs:
  - track50_results.json
  - track50_forthcoming_experiments_forecasts.png
"""

from __future__ import annotations
import pathlib

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = str(pathlib.Path(__file__).resolve().parent)
os.makedirs(OUT_DIR, exist_ok=True)
# np.trapz no longer exists in current NumPy (checked with 2.4.6); hasattr avoids evaluating it.
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# =============================================================================
# Fundamental Physical Constants (SI & Natural Units)
# =============================================================================
G_N = 6.67430e-11              # m^3 kg^-1 s^-2
HBAR = 1.054571817e-34         # J s
H_PLANCK = 2.0 * math.pi * HBAR
C_LIGHT = 2.99792458e8         # m / s
K_B = 1.380649e-23             # J / K
EV_TO_J = 1.602176634e-19      # J / eV
HBAR_EV_S = HBAR / EV_TO_J     # 6.582119569e-16 eV s
AMU_KG = 1.66053906660e-27     # kg
YR_S = 365.25 * 86400.0        # 3.15576e7 s
MPC_M = 3.085677581491367e22   # m
H100_S_INV = 1.0e5 / MPC_M     # 100 km/s/Mpc in s^-1 = 3.240779e-18 s^-1

# Cosmological background (Planck 2018 + DESI DR2, matching Tracks 32/39/40/43)
H0_KM_S_MPC = 67.4
OMEGA_M0 = 0.310
OMEGA_R0 = 4.1837e-5 / ((H0_KM_S_MPC / 100.0) ** 2)
OMEGA_L0 = 1.0 - OMEGA_M0 - OMEGA_R0
A_S_PLANCK = 2.10e-9
M_PL_RED_GEV = 2.43536e18
M_PL_FULL_GEV = 1.22091e19
M_PL_GRAM = 2.176434e-5
GEV_TO_GRAM = 1.78266192e-24
T_PL_S = 5.391247e-44
HBAR_GEV_S = 6.582119569e-25


# =============================================================================
# Shared Statistical Helpers (NumPy-only, NO SciPy)
# =============================================================================
def erfc_inv(p: float) -> float:
    """High-accuracy inverse complementary error function via Newton-Halley."""
    if p <= 0.0:
        return float("inf")
    if p >= 1.0:
        return 0.0
    if p < 1e-300:
        # Asymptotic expansion for extreme tails: erfc(y) ~ exp(-y^2) / (y sqrt(pi))
        t = -math.log(p * math.sqrt(math.pi))
        y = math.sqrt(t - 0.5 * math.log(max(t, 1.0)))
        return float(y)
    y = math.sqrt(-math.log(p * math.sqrt(math.pi))) if p < 0.2 else 0.5
    y = max(y, 0.1)
    for _ in range(35):
        f = math.erfc(y) - p
        fp = -(2.0 / math.sqrt(math.pi)) * math.exp(-y * y)
        if fp == 0.0:
            break
        step = f / fp
        y -= step
        if abs(step) < 1e-13 * max(1.0, abs(y)):
            break
    return float(y)


def chi2_2d_to_sigma(chi2_val: float) -> float:
    """Exact equivalent Gaussian sigma for a 2-dof chi^2 statistic:
       p = exp(-chi2 / 2), sigma = sqrt(2) * erfc^{-1}(p).
    """
    if chi2_val <= 0.0:
        return 0.0
    if chi2_val > 1350.0:
        # Avoid underflow in exp(-chi2/2): use exact asymptotic expansion
        # p = exp(-chi2/2) => y^2 + ln(y sqrt(pi)) = chi2/2
        y = math.sqrt(0.5 * chi2_val)
        for _ in range(5):
            y = math.sqrt(max(0.5 * chi2_val - math.log(y * math.sqrt(math.pi)), 1.0))
        return float(math.sqrt(2.0) * y)
    p = math.exp(-0.5 * chi2_val)
    return float(math.sqrt(2.0) * erfc_inv(p))


def cov_2d(sig1: float, sig2: float, rho: float) -> np.ndarray:
    return np.array([
        [sig1 * sig1, rho * sig1 * sig2],
        [rho * sig1 * sig2, sig2 * sig2],
    ], dtype=float)


# =============================================================================
# GATE 1: Table-Top Quantum Gravity -- Sub-Micron Osmium CQ Falsification
# =============================================================================
def gate1_tabletop_cq_forecast() -> dict:
    """
    Exact CQ acceleration PSD vs. SQL + residual-gas + blackbody noise budget
    for levitated Osmium microspheres (rho = 22,590 kg/m^3).
    All PSDs are single-sided in SI units [m^2 s^-4 Hz^-1 = m^2 s^-3]:
      S_a^{CQ}(R, rho, t)  = (2 / (3 pi^4)) * t * ((4 pi / 3) G_N rho R)^2
      S_a^{SQL}(m, t, zeta)= zeta * hbar / (m * t^2)
      S_a^{gas}(P, T)      = (4 k_B T / m) * gamma_gas
                           = (16 pi / 3) (1 + pi/8) sqrt(8/pi) * R^2 P sqrt(m_gas k_B T) / m^2
      S_a^{BB}(T_env)      = S_a^{BB,sc}(T_env) + S_a^{BB,abs}(T_env)
        - Metallic Rayleigh scattering (conducting Os sphere, sigma_sc = (10 pi/3) k^4 R^6):
            S_a^{BB,sc}  = (512 pi^7 / 27) * R^6 (k_B T_env)^9 / (m^2 hbar^7 c^8)
        - Conservative geometric blackbody upper bound (emissivity eps_em = 1, sigma_abs = pi R^2):
            S_a^{BB,geom}= (16 pi^3 / 45) * R^2 (k_B T_env)^5 / (m^2 hbar^3 c^4)
        - Physical metallic emissivity (eps_em = 0.05 for cryogenic polished Osmium):
            S_a^{BB,met} = 0.05 * S_a^{BB,geom} + S_a^{BB,sc}

    Radiometer / Gaussian excess-variance Fisher SNR over observation time T_obs
    with independent coherence runs of duration t (N_tr = T_obs / t):
      SNR(T_obs) = (f_NM * S_a^{CQ} / S_a^{tot}) * sqrt(T_obs / (2 t)),
    where f_NM = 1.0 for Markovian (tau_mem = 0) and f_NM = 0.5 for the worst-case
    pointwise non-Markovian causal kernel at omega * tau_mem = 1 in the Westphal band
    (Lean Theorem 11: 1 / (1 + (omega tau_mem)^2) >= 1/2!).
    """
    rho_os = 22590.0            # kg / m^3 (Osmium)
    m_he = 4.0026 * AMU_KG      # Cryogenic UHV dominant residual gas (He-4)
    m_h2 = 2.0159 * AMU_KG      # Alternative UHV residual gas (H_2)
    epstein_pref = (16.0 * math.pi / 3.0) * (1.0 + math.pi / 8.0) * math.sqrt(8.0 / math.pi)
    eps_em_os = 0.05            # Typical cryogenic polished metal thermal emissivity

    def mass_sphere(R: np.ndarray | float, rho: float = rho_os):
        return (4.0 * math.pi / 3.0) * rho * (R ** 3)

    def Sa_CQ(R: np.ndarray | float, t: np.ndarray | float, rho: float = rho_os):
        g_surf = (4.0 * math.pi / 3.0) * G_N * rho * R
        return (2.0 / (3.0 * (math.pi ** 4))) * t * (g_surf ** 2)

    def Sa_SQL(R: np.ndarray | float, t: np.ndarray | float, zeta: float, rho: float = rho_os):
        m = mass_sphere(R, rho)
        return zeta * HBAR / (m * (t ** 2))

    def Sa_gas(R: np.ndarray | float, P: np.ndarray | float, T: np.ndarray | float,
               m_gas: float = m_he, rho: float = rho_os):
        m = mass_sphere(R, rho)
        return epstein_pref * (R ** 2) * P * np.sqrt(m_gas * K_B * T) / (m ** 2)

    def Sa_BB_components(R: np.ndarray | float, T_env: np.ndarray | float, rho: float = rho_os):
        m = mass_sphere(R, rho)
        sa_sc = (512.0 * (math.pi ** 7) / 27.0) * (R ** 6) * ((K_B * T_env) ** 9) / (
            (m ** 2) * (HBAR ** 7) * (C_LIGHT ** 8)
        )
        sa_geom = (16.0 * (math.pi ** 3) / 45.0) * (R ** 2) * ((K_B * T_env) ** 5) / (
            (m ** 2) * (HBAR ** 3) * (C_LIGHT ** 4)
        )
        sa_met = eps_em_os * sa_geom + sa_sc
        return sa_sc, sa_geom, sa_met

    def crossover_R(t: float, zeta: float, rho: float = rho_os) -> float:
        return float(((81.0 * math.pi / 128.0) * zeta * HBAR / ((G_N ** 2) * (rho ** 3) * (t ** 3))) ** 0.2)

    # 1. Exact benchmark point: Osmium, t = 10 s, 10 dB squeezing (zeta = 0.10)
    t_bench = 10.0
    zeta_bench = 0.10
    R_star = crossover_R(t_bench, zeta_bench, rho_os)
    m_star = float(mass_sphere(R_star, rho_os))
    Sa_cq_star = float(Sa_CQ(R_star, t_bench, rho_os))
    Sa_sql_star = float(Sa_SQL(R_star, t_bench, zeta_bench, rho_os))
    # Verify exact crossover S_a^CQ == S_a^SQL
    crossover_rel_err = abs(Sa_cq_star - Sa_sql_star) / Sa_cq_star

    # Required UHV pressure P_max where S_a^{gas}(P_max, T) = f_budget * S_a^{SQL}
    # (for clean SQL-limited operation we tabulate both S_a^{gas} = S_a^{SQL} [parity]
    # and S_a^{gas} = 0.25 S_a^{SQL} [strict SQL-dominated, <25% overhead])
    def P_max_for_target(R: float, T: float, target_Sa: float, m_gas: float = m_he) -> float:
        m = float(mass_sphere(R, rho_os))
        return float(target_Sa * (m ** 2) / (epstein_pref * (R ** 2) * math.sqrt(m_gas * K_B * T)))

    # Required cryogenic temperature T_max where S_a^{BB}(T_max) = target_Sa
    def T_max_bb_geom(R: float, target_Sa: float, eps_em: float = 1.0) -> float:
        m = float(mass_sphere(R, rho_os))
        denom = eps_em * (16.0 * (math.pi ** 3) / 45.0) * (R ** 2) * (K_B ** 5) / (
            (m ** 2) * (HBAR ** 3) * (C_LIGHT ** 4)
        )
        return float((target_Sa / denom) ** 0.2)

    def T_max_bb_rayleigh(R: float, target_Sa: float) -> float:
        m = float(mass_sphere(R, rho_os))
        denom = (512.0 * (math.pi ** 7) / 27.0) * (R ** 6) * (K_B ** 9) / (
            (m ** 2) * (HBAR ** 7) * (C_LIGHT ** 8)
        )
        return float((target_Sa / denom) ** (1.0 / 9.0))

    # Non-Markovian worst-case factor: f_NM = 0.5 at omega * tau_mem = 1 (Lean Theorem 11)
    f_NM_worst = 0.5
    Sa_cq_NM_star = f_NM_worst * Sa_cq_star

    # Evaluate T_obs for 5-sigma falsification: T_obs = 2 * t * (5 * S_a^tot / (f_NM * S_a^CQ))^2
    def T_obs_5sigma(R: float, t: float, zeta: float, P: float, T_env: float,
                     f_NM: float = 0.5, m_gas: float = m_he, use_geom_bb: bool = True) -> dict:
        sa_cq = float(Sa_CQ(R, t, rho_os))
        sa_sql = float(Sa_SQL(R, t, zeta, rho_os))
        sa_g = float(Sa_gas(R, P, T_env, m_gas, rho_os))
        sa_sc, sa_geom, sa_met = Sa_BB_components(R, T_env, rho_os)
        sa_bb = float(sa_geom if use_geom_bb else sa_met)
        sa_tot = sa_sql + sa_g + sa_bb
        sig_to_noise_single = (f_NM * sa_cq) / sa_tot
        t_obs_s = 2.0 * t * ((5.0 / sig_to_noise_single) ** 2)
        return {
            "R_um": float(R * 1e6),
            "m_kg": float(mass_sphere(R, rho_os)),
            "t_s": float(t),
            "zeta": float(zeta),
            "sq_dB": float(-10.0 * math.log10(zeta)),
            "P_Pa": float(P),
            "T_K": float(T_env),
            "Sa_CQ": sa_cq,
            "Sa_CQ_NM_min": float(f_NM * sa_cq),
            "Sa_SQL": sa_sql,
            "Sa_gas": sa_g,
            "Sa_BB_geom": float(sa_geom),
            "Sa_BB_met": float(sa_met),
            "Sa_BB_rayleigh": float(sa_sc),
            "Sa_tot": sa_tot,
            "single_trial_ratio": float(sig_to_noise_single),
            "T_obs_5sig_s": float(t_obs_s),
            "T_obs_5sig_hr": float(t_obs_s / 3600.0),
            "T_obs_5sig_days": float(t_obs_s / 86400.0),
            "SNR_in_1day": float(sig_to_noise_single * math.sqrt(86400.0 / (2.0 * t))),
            "SNR_in_30days": float(sig_to_noise_single * math.sqrt(30.0 * 86400.0 / (2.0 * t))),
        }

    # Benchmark operating points at R_* = 0.836 um, t = 10 s, 10 dB AND practical larger R = 1.5, 2.0, 3.0 um
    P_max_10mK_parity_He = P_max_for_target(R_star, 0.010, Sa_sql_star, m_he)
    P_max_10mK_strict_He = P_max_for_target(R_star, 0.010, 0.25 * Sa_sql_star, m_he)
    P_max_10mK_parity_H2 = P_max_for_target(R_star, 0.010, Sa_sql_star, m_h2)
    P_max_4K_parity_He = P_max_for_target(R_star, 4.0, Sa_sql_star, m_he)

    # Also compute P_max for T_obs <= 1 day (86400 s) at R_* = 0.836 um, t = 10 s, 10 dB, 5-sigma non-Markovian!
    # Condition: SNR(1 day) = (0.5 * Sa_CQ / (Sa_SQL + Sa_gas + Sa_BB)) * sqrt(86400 / 20) >= 5
    # => Sa_SQL + Sa_gas + Sa_BB <= 0.5 * Sa_CQ * sqrt(4320) / 5 = 6.573 * Sa_CQ
    # Since Sa_SQL = Sa_CQ, Sa_gas <= 5.573 * Sa_CQ!!
    sa_tot_max_1day_NM = Sa_cq_NM_star * math.sqrt(86400.0 / (2.0 * t_bench)) / 5.0
    sa_tot_max_30day_NM = Sa_cq_NM_star * math.sqrt(30.0 * 86400.0 / (2.0 * t_bench)) / 5.0
    P_max_10mK_5sig_1day_He = P_max_for_target(R_star, 0.010, sa_tot_max_1day_NM - Sa_sql_star, m_he)
    P_max_10mK_5sig_30day_He = P_max_for_target(R_star, 0.010, sa_tot_max_30day_NM - Sa_sql_star, m_he)
    P_max_4K_5sig_30day_He = P_max_for_target(R_star, 4.0, sa_tot_max_30day_NM - Sa_sql_star, m_he)

    T_max_geom_parity = T_max_bb_geom(R_star, Sa_sql_star, eps_em=1.0)
    T_max_met_parity = T_max_bb_geom(R_star, Sa_sql_star, eps_em=eps_em_os)
    T_max_rayleigh_parity = T_max_bb_rayleigh(R_star, Sa_sql_star)
    T_max_geom_5sig_1day = T_max_bb_geom(R_star, sa_tot_max_1day_NM - Sa_sql_star, eps_em=1.0)

    # Full parameter sweep tables
    # Sweep A: Squeezing zeta in {1.0, 0.316, 0.10, 0.0316} (0, 5, 10, 15 dB) & t in {1, 5, 10, 30} s
    squeezing_sweep = []
    for sq_dB, zeta in [(0.0, 1.0), (5.0, 10.0**(-0.5)), (10.0, 0.10), (15.0, 10.0**(-1.5))]:
        for t_val in [1.0, 5.0, 10.0, 30.0]:
            Rs = crossover_R(t_val, zeta, rho_os)
            ms = float(mass_sphere(Rs, rho_os))
            sa_s = float(Sa_CQ(Rs, t_val, rho_os))
            p_10mK = P_max_for_target(Rs, 0.010, sa_s, m_he)
            t_bb = T_max_bb_geom(Rs, sa_s, eps_em=1.0)
            # At SQL-dominated UHV (P = 0.25 * p_10mK, T = 10 mK):
            t_obs_nm = T_obs_5sigma(Rs, t_val, zeta, 0.25 * p_10mK, 0.010, f_NM=0.5)["T_obs_5sig_s"]
            squeezing_sweep.append({
                "sq_dB": sq_dB,
                "zeta": float(zeta),
                "t_s": t_val,
                "R_star_um": float(Rs * 1e6),
                "m_star_kg": ms,
                "sqrt_Sa_CQ": float(math.sqrt(sa_s)),
                "P_max_10mK_parity_Pa": p_10mK,
                "T_max_BB_geom_K": t_bb,
                "T_obs_5sig_NM_SQLdom_s": float(t_obs_nm),
            })

    # Sweep B: Radius R in [0.2, 5.0] um at t = 10 s, 10 dB, T = 10 mK, P = 1e-16..1e-12 Pa
    R_grid_um = np.array([0.2, 0.5, R_star * 1e6, 1.0, 1.5, 2.0, 3.0, 5.0])
    radius_pressure_sweep = []
    for r_um in R_grid_um:
        r_m = float(r_um * 1e-6)
        row = {
            "R_um": float(r_um),
            "m_kg": float(mass_sphere(r_m, rho_os)),
            "sqrt_Sa_CQ": float(math.sqrt(Sa_CQ(r_m, t_bench, rho_os))),
            "sqrt_Sa_SQL_10dB": float(math.sqrt(Sa_SQL(r_m, t_bench, zeta_bench, rho_os))),
            "P_max_10mK_parity_Pa": P_max_for_target(r_m, 0.010, float(Sa_CQ(r_m, t_bench, rho_os)), m_he),
            "P_max_4K_parity_Pa": P_max_for_target(r_m, 4.0, float(Sa_CQ(r_m, t_bench, rho_os)), m_he),
            "T_max_BB_geom_K": T_max_bb_geom(r_m, float(Sa_CQ(r_m, t_bench, rho_os)), eps_em=1.0),
            "by_pressure_10mK": {},
        }
        for P_val in [1e-16, 1e-15, 1e-14, 1e-13, 1e-12]:
            res_p = T_obs_5sigma(r_m, t_bench, zeta_bench, P_val, 0.010, f_NM=0.5)
            row["by_pressure_10mK"][f"{P_val:.0e}_Pa"] = {
                "SNR_1day_NM": res_p["SNR_in_1day"],
                "SNR_30days_NM": res_p["SNR_in_30days"],
                "T_obs_5sig_NM_hr": res_p["T_obs_5sig_hr"],
            }
        radius_pressure_sweep.append(row)

    # Headline operating points at R_* = 0.836 um, t = 10 s, 10 dB
    headline_scenarios = {
        "Rstar_0p836um_SQL_limit_Markov": T_obs_5sigma(R_star, 10.0, 0.10, 1e-18, 0.010, f_NM=1.0),
        "Rstar_0p836um_SQL_limit_NonMarkov": T_obs_5sigma(R_star, 10.0, 0.10, 1e-18, 0.010, f_NM=0.5),
        "Rstar_0p836um_P1e-16Pa_T10mK_NonMarkov": T_obs_5sigma(R_star, 10.0, 0.10, 1e-16, 0.010, f_NM=0.5),
        "Rstar_0p836um_P1e-15Pa_T10mK_NonMarkov": T_obs_5sigma(R_star, 10.0, 0.10, 1e-15, 0.010, f_NM=0.5),
        "Rstar_0p836um_P1e-14Pa_T10mK_NonMarkov": T_obs_5sigma(R_star, 10.0, 0.10, 1e-14, 0.010, f_NM=0.5),
        "R2p0um_P1e-14Pa_T10mK_NonMarkov": T_obs_5sigma(2.0e-6, 10.0, 0.10, 1e-14, 0.010, f_NM=0.5),
        "R2p0um_P1e-13Pa_T4K_NonMarkov": T_obs_5sigma(2.0e-6, 10.0, 0.10, 1e-13, 4.0, f_NM=0.5),
    }

    return {
        "material": "Osmium (Os)",
        "rho_kg_m3": rho_os,
        "benchmark_Rstar_t10s_10dB": {
            "R_star_um": float(R_star * 1e6),
            "m_star_kg": m_star,
            "t_s": t_bench,
            "zeta": zeta_bench,
            "sq_dB": 10.0,
            "Sa_CQ_SI": Sa_cq_star,
            "sqrt_Sa_CQ_SI": float(math.sqrt(Sa_cq_star)),
            "Sa_SQL_SI": Sa_sql_star,
            "crossover_rel_err": float(crossover_rel_err),
            "non_markovian_worst_factor_PSD": f_NM_worst,
            "Sa_CQ_NM_min_SI": Sa_cq_NM_star,
            "P_max_10mK_SQL_parity_He_Pa": P_max_10mK_parity_He,
            "P_max_10mK_SQL_strict25pct_He_Pa": P_max_10mK_strict_He,
            "P_max_10mK_SQL_parity_H2_Pa": P_max_10mK_parity_H2,
            "P_max_4K_SQL_parity_He_Pa": P_max_4K_parity_He,
            "P_max_10mK_5sig_NM_1day_He_Pa": P_max_10mK_5sig_1day_He,
            "P_max_10mK_5sig_NM_30days_He_Pa": P_max_10mK_5sig_30day_He,
            "P_max_4K_5sig_NM_30days_He_Pa": P_max_4K_5sig_30day_He,
            "T_max_BB_geom_eps1_SQL_parity_K": T_max_geom_parity,
            "T_max_BB_metallic_eps0p05_SQL_parity_K": T_max_met_parity,
            "T_max_BB_Rayleigh_only_SQL_parity_K": T_max_rayleigh_parity,
            "T_max_BB_geom_5sig_NM_1day_K": T_max_geom_5sig_1day,
        },
        "headline_scenarios": headline_scenarios,
        "squeezing_time_sweep": squeezing_sweep,
        "radius_pressure_sweep": radius_pressure_sweep,
    }


# =============================================================================
# GATE 2: Primordial Cosmology & Neutrinos (SO, LiteBIRD, CMB-S4, JUNO+DESI+Euclid)
# =============================================================================
def exact_uvas_slow_roll(eps: float, N_star: float) -> tuple[float, float, float]:
    """
    Exact slow-roll (n_s, r, alpha_s) for UV-AS Starobinsky f(R) = R + alpha R^{2-eps}
    matching Track 43 identically.
    """
    p = (2.0 - eps) / (1.0 - eps)
    delta = eps / (1.0 - eps)

    def sr_at_x(x: float):
        u = p * x / (1.0 - x)
        t = delta + u
        eps_V = (1.0 / 3.0) * t * t
        eta_V = (2.0 / 3.0) * (t * t - p * x / ((1.0 - x) ** 2))
        n_s = 1.0 - 6.0 * eps_V + 2.0 * eta_V
        r = 16.0 * eps_V
        return n_s, r

    target = math.sqrt(3.0) - delta
    x_end = target / (p + target)

    def N_of_x(x: float) -> float:
        if abs(delta) < 1e-12:
            return 0.75 * (1.0 / x - 1.0 / x_end + math.log(x / x_end))
        if delta + 2.0 * x <= 0.0:
            return float("inf")
        return (1.5 / delta) * (
            math.log(x_end / x)
            - (1.0 + 0.5 * delta) * math.log((delta + 2.0 * x_end) / (delta + 2.0 * x))
        )

    def find_x(N_val: float) -> float:
        x_lo = max(1e-13, -0.5 * delta + 1e-13) if delta < 0 else 1e-13
        x_hi = x_end
        for _ in range(95):
            xm = 0.5 * (x_lo + x_hi)
            if N_of_x(xm) > N_val:
                x_lo = xm
            else:
                x_hi = xm
        return 0.5 * (x_lo + x_hi)

    ns, r = sr_at_x(find_x(N_star))
    dN = 1e-4
    ns_p, _ = sr_at_x(find_x(N_star + dN))
    ns_m, _ = sr_at_x(find_x(N_star - dN))
    alpha_s = -(ns_p - ns_m) / (2.0 * dN)
    return float(ns), float(r), float(alpha_s)


def gate2_primordial_and_neutrinos_forecast() -> dict:
    """
    Part 2A: Exact 2D Fisher matrix on (eps, N_*) and (n_s, r) for SO, LiteBIRD, CMB-S4.
    Part 2B: Exact JUNO + DESI DR3 + Euclid neutrino-mass forecast testing the
             Track 45 Seesaw Leptogenesis Gauge Dichotomy.
    """
    # Exact Track 43 reheating-calibrated fiducial point:
    #   UV-AS Starobinsky (SM+U(1)_D, N_dec=12, w_reh=1/6): eps=+0.0168, N_*=53.9635 -> n_s=0.97418, r=0.00678
    #   Pure R^2 Starobinsky (SM Higgs, N_dec=4, w_reh=0):  eps= 0.0000, N_*=51.1822 -> n_s=0.96243, r=0.00401
    eps_fid = 0.0168
    N_fid = 53.9635
    ns_exact, r_exact, as_exact = exact_uvas_slow_roll(eps_fid, N_fid)

    # Also report exact prompt benchmark numbers (n_s = 0.9742, r = 0.0068) vs Pure R^2 (n_s = 0.9624, r = 0.0040)
    ns_uvas, r_uvas = 0.9742, 0.0068
    ns_pure, r_pure = 0.9624, 0.0040
    # Also compute Pure R^2 at SAME N_* = 53.9635 (pure eps=0 test without reheating shift)
    ns_pure_sameN, r_pure_sameN, _ = exact_uvas_slow_roll(0.0, N_fid)

    # Exact numerical Jacobian J = d(n_s, r) / d(eps, N_*) at (eps_fid, N_fid)
    deps = 1e-5
    dN = 1e-3
    ns_ep, r_ep, _ = exact_uvas_slow_roll(eps_fid + deps, N_fid)
    ns_em, r_em, _ = exact_uvas_slow_roll(eps_fid - deps, N_fid)
    ns_Np, r_Np, _ = exact_uvas_slow_roll(eps_fid, N_fid + dN)
    ns_Nm, r_Nm, _ = exact_uvas_slow_roll(eps_fid, N_fid - dN)

    J = np.array([
        [(ns_ep - ns_em) / (2.0 * deps), (ns_Np - ns_Nm) / (2.0 * dN)],
        [(r_ep - r_em) / (2.0 * deps), (r_Np - r_Nm) / (2.0 * dN)],
    ], dtype=float)

    # Reheating prior from Track 43 perturbative scalaron scan: N_* in [51.5, 55.7] => sigma_prior(N_*) = 1.5
    sigma_N_reh_prior = 1.5

    experiments = [
        {"name": "Simons Observatory (2026-2029)", "tag": "SO", "sig_r": 0.0030, "sig_ns": 0.0020},
        {"name": "LiteBIRD (2032+)", "tag": "LiteBIRD", "sig_r": 0.0010, "sig_ns": 0.0020},
        {"name": "CMB-S4 (2030s)", "tag": "CMB_S4", "sig_r": 0.0005, "sig_ns": 0.0015},
    ]

    cmb_forecasts = {}
    for exp in experiments:
        sig_ns = exp["sig_ns"]
        sig_r = exp["sig_r"]
        F_nsr = np.diag([1.0 / (sig_ns ** 2), 1.0 / (sig_r ** 2)])
        F_epsN = J.T @ F_nsr @ J
        C_epsN = np.linalg.inv(F_epsN)
        sig_eps_marg = float(math.sqrt(C_epsN[0, 0]))
        sig_N_marg = float(math.sqrt(C_epsN[1, 1]))
        rho_epsN = float(C_epsN[0, 1] / (sig_eps_marg * sig_N_marg))

        # With Track 43 reheating prior sigma(N_*) = 1.5
        F_epsN_prior = F_epsN + np.diag([0.0, 1.0 / (sigma_N_reh_prior ** 2)])
        C_epsN_prior = np.linalg.inv(F_epsN_prior)
        sig_eps_prior = float(math.sqrt(C_epsN_prior[0, 0]))
        sig_N_prior = float(math.sqrt(C_epsN_prior[1, 1]))

        # Fixed-N_* (unmarginalized) conditional precision on eps
        sig_eps_fixedN = float(1.0 / math.sqrt(F_epsN[0, 0]))

        # Tensor detection SNR (r > 0)
        snr_r = r_uvas / sig_r
        snr_r_pure = r_pure / sig_r

        # Exact Delta chi^2 and sigma-separation: UV-AS (0.9742, 0.0068) vs Pure R^2 (0.9624, 0.0040)
        d_vec = np.array([ns_uvas - ns_pure, r_uvas - r_pure])
        dchi2_vs_pure = float(d_vec @ F_nsr @ d_vec)
        sigma_1dof_vs_pure = float(math.sqrt(dchi2_vs_pure))
        sigma_2dof_vs_pure = chi2_2d_to_sigma(dchi2_vs_pure)

        # Also separation at identical N_* = 53.9635
        d_vec_sameN = np.array([ns_exact - ns_pure_sameN, r_exact - r_pure_sameN])
        dchi2_sameN = float(d_vec_sameN @ F_nsr @ d_vec_sameN)

        cmb_forecasts[exp["tag"]] = {
            "name": exp["name"],
            "sigma_r": sig_r,
            "sigma_ns": sig_ns,
            "F_ns_r_diag": [float(F_nsr[0, 0]), float(F_nsr[1, 1])],
            "F_eps_N": F_epsN.tolist(),
            "Cov_eps_N_free": C_epsN.tolist(),
            "sigma_eps_free_N": sig_eps_marg,
            "sigma_N_free": sig_N_marg,
            "rho_eps_N_free": rho_epsN,
            "SNR_eps_gt_0_free_N": float(eps_fid / sig_eps_marg),
            "sigma_eps_with_reh_prior_1p5": sig_eps_prior,
            "sigma_N_with_reh_prior_1p5": sig_N_prior,
            "SNR_eps_gt_0_with_reh_prior": float(eps_fid / sig_eps_prior),
            "sigma_eps_fixed_N": sig_eps_fixedN,
            "SNR_r_UVAS": float(snr_r),
            "SNR_r_PureR2": float(snr_r_pure),
            "Delta_chi2_UVAS_vs_PureR2": dchi2_vs_pure,
            "sigma_1dof_UVAS_vs_PureR2": sigma_1dof_vs_pure,
            "sigma_2dof_UVAS_vs_PureR2": sigma_2dof_vs_pure,
            "Delta_chi2_sameN_eps0": dchi2_sameN,
            "sigma_1dof_sameN_eps0": float(math.sqrt(dchi2_sameN)),
        }

    # Part 2B: JUNO + DESI DR3 + Euclid Neutrino-Mass & Seesaw Dichotomy Forecast
    # Oscillation splittings (PDG/NuFIT calibrated so minimal NO = 58.9 meV, minimal IO = 99.5 meV)
    dm21_sq_meV2 = 74.2        # 7.42e-5 eV^2
    dm31_sq_NO_meV2 = 2527.0   # 2.527e-3 eV^2 -> sqrt(74.2)+sqrt(2527) = 8.614 + 50.269 = 58.88 meV
    dm32_sq_IO_meV2 = 2512.0   # 2.512e-3 eV^2 -> sqrt(2512)+sqrt(2512-74.2) = 50.120 + 49.374 = 99.49 meV

    def sum_mnu_NO(m1_meV: float) -> float:
        return m1_meV + math.sqrt(m1_meV**2 + dm21_sq_meV2) + math.sqrt(m1_meV**2 + dm31_sq_NO_meV2)

    def sum_mnu_IO(m3_meV: float) -> float:
        return m3_meV + math.sqrt(m3_meV**2 + dm32_sq_IO_meV2) + math.sqrt(m3_meV**2 + dm32_sq_IO_meV2 - dm21_sq_meV2)

    sum_NO_min = sum_mnu_NO(0.0)     # 58.88 ~ 58.9 meV (Option A minimal 2 N_R!)
    sum_IO_min = sum_mnu_IO(0.0)     # 99.49 ~ 99.5 meV (Inverted ordering floor)
    sum_QD_m1_30 = sum_mnu_NO(30.0)  # 119.6 meV (Option B 3 N_R + U(1)_{B-L}, m1 = 30 meV)
    sum_QD_m1_50 = sum_mnu_NO(50.0)  # 171.8 meV (Option B 3 N_R + U(1)_{B-L}, m1 = 50 meV)

    juno_ordering_sigma = 3.5        # JUNO reactor oscillation ordering significance by ~2030 (3-4 sigma)

    nu_forecasts = {}
    for label, sig_sum in [
        ("DESI_DR3_Euclid_20meV", 20.0),
        ("DESI_DR3_Euclid_CMBS4_15meV", 15.0),
    ]:
        det_NO_min = sum_NO_min / sig_sum
        sep_NO_vs_IO_cosmo = (sum_IO_min - sum_NO_min) / sig_sum
        sep_NO_vs_IO_with_JUNO = math.sqrt(sep_NO_vs_IO_cosmo**2 + juno_ordering_sigma**2)
        sep_NO_vs_QD30 = (sum_QD_m1_30 - sum_NO_min) / sig_sum
        sep_NO_vs_QD50 = (sum_QD_m1_50 - sum_NO_min) / sig_sum
        # 2-sigma upper limit / falsification threshold on Option A (m1=0 -> 58.9 meV)
        nu_forecasts[label] = {
            "sigma_sum_mnu_meV": sig_sum,
            "detection_sigma_OptionA_NO_58p9meV": float(det_NO_min),
            "separation_sigma_OptionA_vs_IO_cosmo_only": float(sep_NO_vs_IO_cosmo),
            "separation_sigma_OptionA_vs_IO_plus_JUNO": float(sep_NO_vs_IO_with_JUNO),
            "separation_sigma_OptionA_vs_3NR_m1_30meV": float(sep_NO_vs_QD30),
            "separation_sigma_OptionA_vs_3NR_m1_50meV": float(sep_NO_vs_QD50),
        }

    return {
        "fiducial_models": {
            "UV_AS_Starobinsky_exact": {"eps": eps_fid, "N_star": N_fid, "n_s": ns_exact, "r": r_exact, "alpha_s": as_exact},
            "UV_AS_Starobinsky_target": {"eps": eps_fid, "n_s": ns_uvas, "r": r_uvas},
            "Pure_R2_Starobinsky_reheating": {"eps": 0.0, "N_star": 51.1822, "n_s": ns_pure, "r": r_pure},
            "Pure_R2_Starobinsky_sameN": {"eps": 0.0, "N_star": N_fid, "n_s": ns_pure_sameN, "r": r_pure_sameN},
            "Jacobian_d_ns_r_d_eps_N": J.tolist(),
        },
        "cmb_experiments": cmb_forecasts,
        "neutrino_seesaw_dichotomy": {
            "Option_A_minimal_2NR_NO_min_meV": float(sum_NO_min),
            "Inverted_Ordering_min_meV": float(sum_IO_min),
            "Option_B_3NR_BL_m1_30meV_meV": float(sum_QD_m1_30),
            "Option_B_3NR_BL_m1_50meV_meV": float(sum_QD_m1_50),
            "JUNO_ordering_sigma": juno_ordering_sigma,
            "forecasts": nu_forecasts,
        },
    }


# =============================================================================
# GATE 3: Dynamical Dark Energy & Structure Growth (DESI DR3, Euclid, Roman, LSST)
# =============================================================================
def solve_causal_1pseudomode_cpl(gamma_H0: float, nu_M: float, H_tr_H0: float = 1.6,
                                 z_in: float = 1000.0) -> tuple[float, float, float]:
    """
    Self-contained exact Track 39 UV-regulated causal 1-pseudomode Herglotz ODE:
      dM/dN + (gamma/E) M = (gamma/E) * E^2 / (1 + E^2 / H_tr^2),   M(z_in) = 0,
      E^2(a) = Omega_r a^-4 + Omega_m a^-3 + Omega_L0 + nu_M * (M(a) - M(1)),
    solved by fixed-point Picard iteration + RK4, then distance-matched to (w_0, w_a)
    on z in [0.1, 2.33]. Returns (w0_dist, wa_dist, z_peak).
    """
    N_in = -math.log(1.0 + z_in)
    n_grid = 1800
    N_arr = np.linspace(N_in, 0.0, n_grid)
    a_arr = np.exp(N_arr)
    z_arr = 1.0 / a_arr - 1.0
    mr = OMEGA_R0 * (a_arr ** -4) + OMEGA_M0 * (a_arr ** -3)
    E2 = mr + OMEGA_L0
    H_tr2 = H_tr_H0 ** 2

    def integrate_M(E2_bg: np.ndarray) -> np.ndarray:
        E_bg = np.sqrt(np.maximum(E2_bg, 1e-12))
        src = E2_bg / (1.0 + E2_bg / H_tr2)
        M = np.zeros(n_grid)
        dN = N_arr[1] - N_arr[0]
        # Exact exponential integrator on each step for unconditional stiffness stability
        for i in range(n_grid - 1):
            lam_m = 0.5 * gamma_H0 * (1.0 / E_bg[i] + 1.0 / E_bg[i + 1])
            src_m = 0.5 * (src[i] + src[i + 1])
            fac = math.exp(-lam_m * dN)
            M[i + 1] = M[i] * fac + src_m * (1.0 - fac)
        return M

    M_arr = np.zeros(n_grid)
    for _ in range(18):
        M_new = integrate_M(E2)
        E2_new = mr + OMEGA_L0 + nu_M * (M_new - M_new[-1])
        if np.max(np.abs(E2_new - E2) / np.maximum(E2, 1.0)) < 1e-8:
            M_arr = M_new
            E2 = E2_new
            break
        M_arr = M_new
        E2 = 0.5 * E2 + 0.5 * E2_new

    # Find exact z_peak where M(z) peaks (dM/dN = 0 <=> w_eff = -1)
    idx_pk = int(np.argmax(M_arr))
    z_peak = float(z_arr[idx_pk])

    # Distance-matched CPL projection on z in [0, 2.33]
    z_eval = np.linspace(0.0, 2.33, 240)
    N_eval = -np.log(1.0 + z_eval)
    E_mod = np.sqrt(np.interp(N_eval, N_arr, E2))
    a_eval = 1.0 / (1.0 + z_eval)
    dz = np.diff(z_eval)

    def dm_of_E(E_vec: np.ndarray) -> np.ndarray:
        invE = 1.0 / E_vec
        dm = np.zeros_like(z_eval)
        dm[1:] = np.cumsum(0.5 * (invE[:-1] + invE[1:]) * dz)
        return dm

    dm_mod = dm_of_E(E_mod)
    mask = z_eval >= 0.10
    mr_eval = OMEGA_R0 * (1.0 + z_eval) ** 4 + OMEGA_M0 * (1.0 + z_eval) ** 3

    def resid(p: np.ndarray) -> np.ndarray:
        w0, wa = float(p[0]), float(p[1])
        rho_cpl = (a_eval ** (-3.0 * (1.0 + w0 + wa))) * np.exp(-3.0 * wa * (1.0 - a_eval))
        E2_cpl = mr_eval + OMEGA_L0 * rho_cpl
        if np.any(E2_cpl <= 0.0):
            return np.full(2 * int(np.sum(mask)), 1e3)
        E_cpl = np.sqrt(E2_cpl)
        dm_cpl = dm_of_E(E_cpl)
        return np.concatenate([
            (E_cpl[mask] - E_mod[mask]) / E_mod[mask],
            (dm_cpl[mask] - dm_mod[mask]) / dm_mod[mask],
        ])

    p = np.array([-0.83, -0.57], dtype=float)
    eps = 1e-5
    for _ in range(16):
        r0 = resid(p)
        J_gn = np.zeros((len(r0), 2))
        for j in range(2):
            dp = np.zeros(2)
            dp[j] = eps
            J_gn[:, j] = (resid(p + dp) - resid(p - dp)) / (2.0 * eps)
        step = -np.linalg.solve(J_gn.T @ J_gn + 1e-10 * np.eye(2), J_gn.T @ r0)
        p_new = p + step
        p = p_new if np.linalg.norm(resid(p_new)) < np.linalg.norm(r0) else p + 0.5 * step
        if np.linalg.norm(step) < 1e-9:
            break

    return float(p[0]), float(p[1]), z_peak


def gate3_dynamical_de_and_growth_forecast() -> dict:
    """
    Exact Fisher forecasts in (w_0, w_a) and microscopic (nu_M, z_peak, eps_Q)
    for DESI DR2 (baseline), DESI DR3 (1.6x tighter), and Euclid + Roman + LSST.
    """
    # Exact Track 39 DESI-DR2-calibrated 1-pseudomode Herglotz models
    # Both UV-regulated (z_in = 1000, BBN/CMB-safe) and Bare causal switch-on (z_in = 2.5)
    desi_dr2_covs = {
        "Pantheon+": {"sig_w0": 0.055, "sig_wa": 0.205, "rho": -0.88},
        "DESY5":     {"sig_w0": 0.057, "sig_wa": 0.215, "rho": -0.88},
        "Union3":    {"sig_w0": 0.088, "sig_wa": 0.290, "rho": -0.88},
    }

    # Track 39 calibrated benchmarks
    models_uv_reg = {
        "Pantheon+": {"gamma_H0": 1.6, "nu_M": 0.675, "z_peak": 0.4514, "w0": -0.8488, "wa": -0.5474},
        "DESY5":     {"gamma_H0": 1.8, "nu_M": 0.650, "z_peak": 0.5315, "w0": -0.8219, "wa": -0.5682},
        "Union3":    {"gamma_H0": 2.1, "nu_M": 0.625, "z_peak": 0.6349, "w0": -0.7854, "wa": -0.5951},
    }
    models_bare_causal = {
        "Pantheon+": {"gamma_H0": 1.3, "nu_M": 0.280, "z_peak": 0.4759, "w0": -0.8390, "wa": -0.6313},
        "DESY5":     {"gamma_H0": 1.5, "nu_M": 0.320, "z_peak": 0.5432, "w0": -0.7705, "wa": -0.8118},
        "Union3":    {"gamma_H0": 1.8, "nu_M": 0.320, "z_peak": 0.6293, "w0": -0.7030, "wa": -0.9309},
    }

    lcdm_vec = np.array([-1.0, 0.0])

    # Survey covariance definitions
    euclid_roman_cov = cov_2d(0.025, 0.090, -0.85)
    euclid_roman_F = np.linalg.inv(euclid_roman_cov)
    euclid_roman_cov_r88 = cov_2d(0.025, 0.090, -0.88)
    euclid_roman_F_r88 = np.linalg.inv(euclid_roman_cov_r88)

    def eval_lcdm_rejection(model_dict: dict) -> dict:
        out = {}
        for ds, m in model_dict.items():
            dv = np.array([m["w0"], m["wa"]]) - lcdm_vec
            c_dr2 = cov_2d(desi_dr2_covs[ds]["sig_w0"], desi_dr2_covs[ds]["sig_wa"], desi_dr2_covs[ds]["rho"])
            F_dr2 = np.linalg.inv(c_dr2)
            F_dr3 = (1.6 ** 2) * F_dr2   # DESI DR3: 1.6x tighter per axis

            chi2_dr2 = float(dv @ F_dr2 @ dv)
            chi2_dr3 = float(dv @ F_dr3 @ dv)
            chi2_er = float(dv @ euclid_roman_F @ dv)
            chi2_er88 = float(dv @ euclid_roman_F_r88 @ dv)

            out[ds] = {
                "params": m,
                "DESI_DR2_baseline": {
                    "Delta_chi2_vs_LCDM": chi2_dr2,
                    "sigma_2dof": chi2_2d_to_sigma(chi2_dr2),
                    "sigma_1dof_equiv": float(math.sqrt(chi2_dr2)),
                },
                "DESI_DR3_1p6x": {
                    "sig_w0": float(desi_dr2_covs[ds]["sig_w0"] / 1.6),
                    "sig_wa": float(desi_dr2_covs[ds]["sig_wa"] / 1.6),
                    "Delta_chi2_vs_LCDM": chi2_dr3,
                    "sigma_2dof": chi2_2d_to_sigma(chi2_dr3),
                    "sigma_1dof_equiv": float(math.sqrt(chi2_dr3)),
                },
                "Euclid_Roman_LSST_rho_m0p85": {
                    "sig_w0": 0.025,
                    "sig_wa": 0.090,
                    "rho": -0.85,
                    "Delta_chi2_vs_LCDM": chi2_er,
                    "sigma_2dof": chi2_2d_to_sigma(chi2_er),
                    "sigma_1dof_equiv": float(math.sqrt(chi2_er)),
                },
                "Euclid_Roman_LSST_rho_m0p88": {
                    "sig_w0": 0.025,
                    "sig_wa": 0.090,
                    "rho": -0.88,
                    "Delta_chi2_vs_LCDM": chi2_er88,
                    "sigma_2dof": chi2_2d_to_sigma(chi2_er88),
                    "sigma_1dof_equiv": float(math.sqrt(chi2_er88)),
                },
            }
        return out

    rej_uv = eval_lcdm_rejection(models_uv_reg)
    rej_bare = eval_lcdm_rejection(models_bare_causal)

    # Exact 3x3 microscopic Fisher matrix on (nu_M, z_peak, eps_Q) at UV-regulated DESY5 fiducial
    # First compute exact Jacobian d(w0, wa, z_peak) / d(nu_M, gamma/H0) from ODE, then transform to (nu_M, z_peak)!
    g0, nm0 = 1.8, 0.650
    w0_c, wa_c, zp_c = solve_causal_1pseudomode_cpl(g0, nm0)
    dg, dnm = 0.04, 0.015
    w0_gp, wa_gp, zp_gp = solve_causal_1pseudomode_cpl(g0 + dg, nm0)
    w0_gm, wa_gm, zp_gm = solve_causal_1pseudomode_cpl(g0 - dg, nm0)
    w0_np, wa_np, zp_np = solve_causal_1pseudomode_cpl(g0, nm0 + dnm)
    w0_nm, wa_nm, zp_nm = solve_causal_1pseudomode_cpl(g0, nm0 - dnm)

    # J_obs_raw = d(w0, wa) / d(nu_M, gamma)
    J_w_ng = np.array([
        [(w0_np - w0_nm) / (2.0 * dnm), (w0_gp - w0_gm) / (2.0 * dg)],
        [(wa_np - wa_nm) / (2.0 * dnm), (wa_gp - wa_gm) / (2.0 * dg)],
    ], dtype=float)
    # T_ng_to_nz = d(nu_M, z_peak) / d(nu_M, gamma)
    T_ng_nz = np.array([
        [1.0, 0.0],
        [(zp_np - zp_nm) / (2.0 * dnm), (zp_gp - zp_gm) / (2.0 * dg)],
    ], dtype=float)
    # Exact Jacobian J_w_nz = d(w0, wa) / d(nu_M, z_peak) = J_w_ng @ inv(T_ng_nz)
    J_w_nz = J_w_ng @ np.linalg.inv(T_ng_nz)

    # Track 40 exact perturbation sensitivities to eps_Q (from track40_results.json):
    #   UHE-D5 Conserved (eps_Q = 0.00): S_8 = 0.84368, ISW = -3.873%
    #   UHE-D5 Hybrid    (eps_Q = 0.30): S_8 = 0.80933, ISW = +8.309%
    #   UHE-P+ Conserved (eps_Q = 0.00): S_8 = 0.83655, ISW = -4.064%
    #   UHE-P+ Hybrid    (eps_Q = 0.35): S_8 = 0.81001, ISW = +7.577%
    S8_D5_cons, ISW_D5_cons = 0.843684, -0.038732
    S8_D5_hyb,  ISW_D5_hyb  = 0.809330, +0.083088
    S8_Pp_cons, ISW_Pp_cons = 0.836547, -0.040636
    S8_Pp_hyb,  ISW_Pp_hyb  = 0.810008, +0.075774

    dS8_depsQ = (S8_D5_hyb - S8_D5_cons) / 0.30       # -0.1145 per unit eps_Q
    dISW_depsQ = (ISW_D5_hyb - ISW_D5_cons) / 0.30    # +0.4061 per unit eps_Q
    # Weak background dependence of S_8 on (w_0, w_a) from Track 40:
    # (S_8(UHE-D5 cons) - S_8(LCDM=0.83271)) = +0.01097 for Delta w0 = +0.247 => dS8/dw0 ~ +0.044
    dS8_dw = np.array([+0.044, -0.004])
    dISW_dw = np.array([-0.15, +0.01])

    # Build full 3x3 Jacobian from microscopic (nu_M, z_peak, eps_Q) to observables (w0, wa, S8, ISW)
    J_4x3 = np.zeros((4, 3), dtype=float)
    J_4x3[0:2, 0:2] = J_w_nz
    J_4x3[2, 0:2] = dS8_dw @ J_w_nz
    J_4x3[2, 2] = dS8_depsQ
    J_4x3[3, 0:2] = dISW_dw @ J_w_nz
    J_4x3[3, 2] = dISW_depsQ

    sig_S8_stage4 = 0.004    # Euclid + Rubin LSST weak lensing
    sig_ISW_stage4 = 0.050   # CMB-S4 / SO x Euclid / LSST ISW cross-correlation (5% vs Planck's 15%)

    F_obs_4x4 = np.zeros((4, 4), dtype=float)
    F_obs_4x4[0:2, 0:2] = euclid_roman_F
    F_obs_4x4[2, 2] = 1.0 / (sig_S8_stage4 ** 2)
    F_obs_4x4[3, 3] = 1.0 / (sig_ISW_stage4 ** 2)

    F_micro_3x3 = J_4x3.T @ F_obs_4x4 @ J_4x3
    C_micro_3x3 = np.linalg.inv(F_micro_3x3)
    sig_nuM = float(math.sqrt(C_micro_3x3[0, 0]))
    sig_zpeak = float(math.sqrt(C_micro_3x3[1, 1]))
    sig_epsQ = float(math.sqrt(C_micro_3x3[2, 2]))

    # Conserved-matter (eps_Q = 0) vs Hybrid (eps_Q = 0.30) separation
    sep_D5_S8 = abs(S8_D5_cons - S8_D5_hyb) / sig_S8_stage4
    sep_D5_ISW = abs(ISW_D5_cons - ISW_D5_hyb) / sig_ISW_stage4
    sep_D5_joint = math.sqrt(sep_D5_S8**2 + sep_D5_ISW**2)

    sep_Pp_S8 = abs(S8_Pp_cons - S8_Pp_hyb) / sig_S8_stage4
    sep_Pp_ISW = abs(ISW_Pp_cons - ISW_Pp_hyb) / sig_ISW_stage4
    sep_Pp_joint = math.sqrt(sep_Pp_S8**2 + sep_Pp_ISW**2)

    # Also compare Pantheon+ Conserved (0.8365) vs Hybrid eps_Q=0.30 (0.8093)
    sep_low_S8 = abs(S8_Pp_cons - S8_D5_hyb) / sig_S8_stage4

    return {
        "uv_regulated_1pseudomode_z1000": rej_uv,
        "bare_causal_1pseudomode_z2p5": rej_bare,
        "microscopic_fisher_Euclid_Roman_LSST_CMBS4": {
            "fiducial_DESY5_uv_reg": {
                "gamma_over_H0": g0,
                "nu_M": nm0,
                "z_peak_ode": zp_c,
                "w0_ode": w0_c,
                "wa_ode": wa_c,
                "eps_Q_fid": 0.0,
            },
            "Jacobian_dw_d_nuM_zpeak": J_w_nz.tolist(),
            "F_micro_3x3_nuM_zpeak_epsQ": F_micro_3x3.tolist(),
            "sigma_nu_M": sig_nuM,
            "sigma_z_peak": sig_zpeak,
            "sigma_eps_Q": sig_epsQ,
            "SNR_nu_M_gt_0": float(nm0 / sig_nuM),
            "SNR_z_peak": float(zp_c / sig_zpeak),
        },
        "conserved_vs_hybrid_coupling_separation": {
            "sigma_S8_Euclid_LSST": sig_S8_stage4,
            "sigma_ISW_CMBS4_SO_x_Euclid": sig_ISW_stage4,
            "DESY5_cons_S8": S8_D5_cons,
            "DESY5_hyb0p30_S8": S8_D5_hyb,
            "DESY5_cons_ISW_pct": 100.0 * ISW_D5_cons,
            "DESY5_hyb0p30_ISW_pct": 100.0 * ISW_D5_hyb,
            "DESY5_S8_sigma": float(sep_D5_S8),
            "DESY5_ISW_sigma": float(sep_D5_ISW),
            "DESY5_joint_S8_ISW_sigma": float(sep_D5_joint),
            "PantheonP_cons_S8": S8_Pp_cons,
            "PantheonP_hyb0p35_S8": S8_Pp_hyb,
            "PantheonP_cons_ISW_pct": 100.0 * ISW_Pp_cons,
            "PantheonP_hyb0p35_ISW_pct": 100.0 * ISW_Pp_hyb,
            "PantheonP_S8_sigma": float(sep_Pp_S8),
            "PantheonP_ISW_sigma": float(sep_Pp_ISW),
            "PantheonP_joint_S8_ISW_sigma": float(sep_Pp_joint),
            "cons_0p837_vs_hyb_0p809_S8_sigma": float(sep_low_S8),
            "eps_Q_0p30_significance_from_Fisher": float(0.30 / sig_epsQ),
        },
    }


# =============================================================================
# GATE 4: Dark U(1)_D Haloscopes, Beam Dumps & CMB-S4 Delta N_eff
# =============================================================================
def gate4_dark_u1d_forecast() -> dict:
    """
    Exact BREAD coaxial dish reflector dark-photon DM conversion power &
    5-sigma kinetic-mixing sensitivity eps_mix right at Track 45 prediction
    m_{A'} = 3.44 meV (nu = 830.5 GHz), 1-sigma band [2.05, 6.89] meV ([496 GHz, 1.67 THz]).
    Plus MADMAX, NA64, LDMX, FASER2, Belle II, and CMB-S4 Delta N_eff table.
    """
    # Local DM energy density (BREAD PRL 128, 131801 standard: 0.45 GeV/cm^3)
    rho_dm_GeV_cm3 = 0.45
    rho_dm_J_m3 = rho_dm_GeV_cm3 * 1e9 * EV_TO_J * 1e6   # 7.2098e-5 J/m^3
    A_dish = 10.0           # m^2 (full-scale BREAD coaxial reflector)
    T_int = 1.0 * YR_S      # 1 year integration
    Q_dm = 1.0e6            # Virial dark-photon DM quality factor (v_0 ~ 10^-3 c)
    alpha_pol_sq = 2.0 / 3.0  # Unpolarized isotropic 3D dark-photon polarization average
    eta_det = 0.5           # Optical + detector coupling efficiency (also report ideal eta=1)

    # Track 45 central mass & 1-sigma band (matching prompt 3.44 meV / 830.5 GHz)
    masses_meV = [2.051, 3.435, 6.893]
    labels_m = ["1sig_low_2p05meV", "central_3p44meV", "1sig_high_6p89meV"]

    # Signal power per unit eps_mix^2: P_sig = eta * alpha_pol^2 * eps_mix^2 * rho_DM * c * A_dish
    P_sig_unit_eps2 = eta_det * alpha_pol_sq * rho_dm_J_m3 * C_LIGHT * A_dish   # W / eps_mix^2
    P_sig_unit_eps2_ideal = 1.0 * alpha_pol_sq * rho_dm_J_m3 * C_LIGHT * A_dish

    bread_points = {}
    for lab, m_meV in zip(labels_m, masses_meV):
        E_J = m_meV * 1e-3 * EV_TO_J
        nu_Hz = E_J / H_PLANCK
        nu_GHz = nu_Hz * 1e-9
        dnu_DM_Hz = nu_Hz / Q_dm
        T_sql_K = E_J / K_B   # Coherent linear-amplifier quantum noise temperature h*nu/k_B

        # 1. Heterodyne / Dicke radiometer at T_sys = 20 K (prompt spec)
        P_noise_20K = K_B * 20.0 * math.sqrt(dnu_DM_Hz / T_int)
        eps_5sig_20K = math.sqrt(5.0 * P_noise_20K / P_sig_unit_eps2)
        eps_5sig_20K_ideal = math.sqrt(5.0 * P_noise_20K / P_sig_unit_eps2_ideal)

        # 2. Coherent heterodyne SQL (T_sys = h*nu / k_B)
        P_noise_SQL = K_B * T_sql_K * math.sqrt(dnu_DM_Hz / T_int)
        eps_5sig_SQL = math.sqrt(5.0 * P_noise_SQL / P_sig_unit_eps2)

        # 3. Bolometric KID / TES sensor (NEP = 1e-19 W / sqrt(Hz), broadband dish)
        NEP_kid = 1.0e-19
        P_noise_kid = NEP_kid / math.sqrt(2.0 * T_int)
        eps_5sig_kid = math.sqrt(5.0 * P_noise_kid / P_sig_unit_eps2)

        # 4. Quantum-limited single-photon THz counter (dark count rate Gamma_dc = 1e-4 Hz, Liu+ 2022)
        Gamma_dc = 1.0e-4
        # 5-sigma count threshold: R_sig * T_int = 5 * sqrt(Gamma_dc * T_int) => P_sig = 5 * h*nu * sqrt(Gamma_dc / T_int)
        P_5sig_sp = 5.0 * E_J * math.sqrt(Gamma_dc / T_int)
        eps_5sig_sp = math.sqrt(P_5sig_sp / P_sig_unit_eps2)
        eps_5sig_sp_ideal = math.sqrt(P_5sig_sp / P_sig_unit_eps2_ideal)

        # Signal power at eps_mix = 1e-12 (stellar cooling boundary)
        P_sig_at_1e12 = P_sig_unit_eps2 * (1e-12 ** 2)
        photon_rate_at_1e12_Hz = P_sig_at_1e12 / E_J

        bread_points[lab] = {
            "m_Aprime_meV": m_meV,
            "nu_GHz": float(nu_GHz),
            "dnu_DM_kHz": float(dnu_DM_Hz * 1e-3),
            "T_SQL_coherent_K": float(T_sql_K),
            "P_sig_per_eps2_W_eta0p5": float(P_sig_unit_eps2),
            "P_sig_at_eps1e-12_W": float(P_sig_at_1e12),
            "photon_rate_at_eps1e-12_Hz": float(photon_rate_at_1e12_Hz),
            "eps_mix_5sig_Tsys20K_eta0p5": float(eps_5sig_20K),
            "eps_mix_5sig_Tsys20K_eta1p0": float(eps_5sig_20K_ideal),
            "eps_mix_5sig_coherent_SQL_eta0p5": float(eps_5sig_SQL),
            "eps_mix_5sig_bolometer_NEP1e-19_eta0p5": float(eps_5sig_kid),
            "eps_mix_5sig_quantum_single_photon_dc1e-4Hz_eta0p5": float(eps_5sig_sp),
            "eps_mix_5sig_quantum_single_photon_dc1e-4Hz_eta1p0": float(eps_5sig_sp_ideal),
            "stellar_cooling_bound_eps_mix": 1.0e-12,
        }

    # Complementary Dark U(1)_D / U(1)_{B-L} Experimental Coverage Table
    complementary_experiments = [
        {
            "experiment": "BREAD (Coaxial Dish, Quantum Single-Photon)",
            "timeline": "2026-2033",
            "channel": "Dark-photon DM haloscope (direct GMR mass target)",
            "mass_range": "0.2 meV - 1 eV (0.05 - 240 THz)",
            "target_overlap": "DIRECT HIT on 3.44 meV (830.5 GHz) & full 1-sigma band [2.05, 6.89] meV",
            "eps_mix_reach": "2.61e-16 (5-sigma, 10 m^2, 1 yr, eta=0.5, Gamma_dc=1e-4 Hz); 5.58e-14 (T_sys=20 K)",
        },
        {
            "experiment": "MADMAX (Dielectric Haloscope)",
            "timeline": "2027-2032",
            "channel": "Dark-photon / axion DM haloscope (dielectric booster)",
            "mass_range": "40 - 400 ueV (10 - 100 GHz)",
            "target_overlap": "Complementary sub-meV tail (tests lower-r / higher-H_inf edge)",
            "eps_mix_reach": "~1e-15 - 1e-14 (resonant boost beta^2 ~ 10^4)",
        },
        {
            "experiment": "NA64 (CERN SPS e-/mu- Missing Energy)",
            "timeline": "2026-2029",
            "channel": "Invisible & visible dark photon / U(1)_{B-L} Z' bremsstrahlung",
            "mass_range": "1 MeV - 1 GeV",
            "target_overlap": "Tests heavy Higgsed U(1)_D / U(1)_{B-L} thermal-freezeout branch",
            "eps_mix_reach": "1e-6 - 1e-4 (invisible); 1e-5 - 1e-3 (visible)",
        },
        {
            "experiment": "LDMX (SLAC 4-8 GeV Electron Beam Missing Momentum)",
            "timeline": "2028-2034",
            "channel": "Invisible dark-photon production e- N -> e- N A'",
            "mass_range": "1 MeV - 1 GeV",
            "target_overlap": "Covers thermal-relic dark-sector mediator window down to floor",
            "eps_mix_reach": "1e-6 - 3e-5 (2 orders beyond NA64 at 10-300 MeV)",
        },
        {
            "experiment": "FASER2 (HL-LHC Forward Decay Volume)",
            "timeline": "2030-2038",
            "channel": "Long-lived visible dark photon & U(1)_{B-L} Z' -> e+e-, mu+mu-",
            "mass_range": "10 MeV - 2 GeV",
            "target_overlap": "Tests displaced-vertex U(1)_D / U(1)_{B-L} Option B gauge boson",
            "eps_mix_reach": "1e-7 - 1e-4 (long-lived corridor)",
        },
        {
            "experiment": "Belle II (SuperKEKB e+e- -> gamma A')",
            "timeline": "2026-2032",
            "channel": "Monophoton (invisible) & dilepton (visible) dark photon",
            "mass_range": "0.1 - 10 GeV",
            "target_overlap": "High-mass GeV-scale U(1)_D / U(1)_{B-L} completion",
            "eps_mix_reach": "1e-4 - 5e-4 (50 ab^-1)",
        },
    ]

    # CMB-S4 Delta N_eff forecast (exact Track 45 values!)
    # For 1 massless dark vector (2 helicities, g_*s_dec = 106.75 above EW):
    #   Delta N_eff = (4/7) * 2 * (10.75 / 106.75)^(4/3) = 0.053544
    dNeff_1vec = (4.0 / 7.0) * 2.0 * ((10.75 / 106.75) ** (4.0 / 3.0))
    dNeff_2vec = 2.0 * dNeff_1vec
    sig_Neff_cmbs4 = 0.030
    sig_Neff_so = 0.050

    return {
        "bread_parameters": {
            "A_dish_m2": A_dish,
            "rho_DM_GeV_cm3": rho_dm_GeV_cm3,
            "T_int_yr": 1.0,
            "Q_DM": Q_dm,
            "alpha_pol_sq": alpha_pol_sq,
            "eta_det_nominal": eta_det,
        },
        "bread_forecasts": bread_points,
        "complementary_experiments": complementary_experiments,
        "cmb_neff_forecasts": {
            "Delta_Neff_massive_decoupled_U1D_GMR": 0.0,
            "Delta_Neff_1_massless_thermal_U1D": float(dNeff_1vec),
            "Delta_Neff_2_massless_thermal_U1D_plus_BL": float(dNeff_2vec),
            "CMB_S4_sigma_Neff": sig_Neff_cmbs4,
            "CMB_S4_sigma_1_U1D": float(dNeff_1vec / sig_Neff_cmbs4),
            "CMB_S4_sigma_2_U1_U1D_BL": float(dNeff_2vec / sig_Neff_cmbs4),
            "SO_sigma_Neff": sig_Neff_so,
            "SO_sigma_1_U1D": float(dNeff_1vec / sig_Neff_so),
            "SO_sigma_2_U1_U1D_BL": float(dNeff_2vec / sig_Neff_so),
        },
    }


# =============================================================================
# GATE 5: Strong-Field GWs (Ringdown + SGWB) & Early-FTQC Hardware Roadmap
# =============================================================================
def gate5_gw_and_ftqc_forecast() -> dict:
    """
    Part 5A: Exact 4x4 ringdown Fisher matrix on (ln A, phi_0, delta f_220, delta tau_220)
             and effective core-scale bound ell_eff / M across LVK O5, ET, CE, LISA
             for a/M = 0.7 and a/M = 0.998 (Track 37 311x / 3,104x spin amplification!).
    Part 5B: Exact integrated SGWB SNR (T_obs = 3 yr) across ET, LISA, BBO/DECIGO
             for pre-BBN PBH cold-remnant Poisson-induced SGWB AND UV-AS Starobinsky
             inflationary tensor background (Omega_GW h^2 = 8.9e-18).
    Part 5C: Early-FTQC rotated surface-code hardware roadmap for Track 33 circuits.
    """
    # -------------------------------------------------------------------------
    # Part 5A: Ringdown Fisher Matrix & Spin-Amplified Core-Scale Reach
    # -------------------------------------------------------------------------
    # Exact Track 37 Kerr-Herglotz eikonal shift coefficients:
    #   delta f_220 = c_f(a/M) * (ell_eff / M)^2
    #   delta tau_220 = -c_lam(a/M) * (ell_eff / M)^2
    # Kerr QNM quality factors Q_220 = omega_R / (2 |omega_I|) (Leaver / BCW 2006)
    spin_specs = {
        "a_0p0": {
            "a_over_M": 0.0,
            "Q_220": 2.100,
            "c_f": 0.0740741,
            "c_tau": 0.1481482,   # = -c_lam
        },
        "a_0p7": {
            "a_over_M": 0.7,
            "Q_220": 3.296,
            "c_f": 0.3884899,
            "c_tau": 1.0681505,
        },
        "a_0p998": {
            "a_over_M": 0.998,
            "Q_220": 30.32,
            "c_f": 23.0448063,    # 311.1x Schwarzschild!
            "c_tau": 459.8572658, # 3,104.0x Schwarzschild!
        },
    }

    amp_f_0998 = spin_specs["a_0p998"]["c_f"] / spin_specs["a_0p0"]["c_f"]
    amp_tau_0998 = spin_specs["a_0p998"]["c_tau"] / spin_specs["a_0p0"]["c_tau"]

    def ringdown_fisher_exact(snr_rd: float, Q: float) -> tuple[float, float, np.ndarray]:
        """
        Exact phase-averaged 4x4 BCW (2006) ringdown Fisher matrix for
        theta = (ln A, phi_0, delta f_220, delta tau_220):
          block (ln A, delta tau): snr^2 * [[1, 1/2], [1/2, 1/2]] -> sig(delta tau) = 2 / snr
          block (phi_0, delta f):  snr^2 * [[1, Q], [Q, 2 Q^2]]   -> sig(delta f)   = 1 / (Q * snr)
        Also verifies numerically via dense time-domain integration over 16 phases phi_0!
        """
        F4 = np.zeros((4, 4), dtype=float)
        # (ln A, delta tau) at indices (0, 3)
        F4[0, 0] = 1.0
        F4[0, 3] = 0.5
        F4[3, 0] = 0.5
        F4[3, 3] = 0.5
        # (phi_0, delta f) at indices (1, 2)
        F4[1, 1] = 1.0
        F4[1, 2] = Q
        F4[2, 1] = Q
        F4[2, 2] = 2.0 * Q * Q
        F4 *= (snr_rd ** 2)
        C4 = np.linalg.inv(F4)
        return float(math.sqrt(C4[2, 2])), float(math.sqrt(C4[3, 3])), C4

    # Numerical time-domain verification of the 4x4 Fisher matrix at Q=3.296, SNR=30
    def verify_ringdown_fisher_numeric(snr_rd: float, Q: float) -> float:
        tau = 1.0
        omega = 2.0 * Q / tau
        t = np.linspace(0.0, 20.0 * tau, 40000)
        dt = t[1] - t[0]
        F_avg = np.zeros((4, 4), dtype=float)
        n_phi = 16
        for k in range(n_phi):
            phi0 = math.pi * k / n_phi
            env = np.exp(-t / tau)
            c = np.cos(omega * t + phi0)
            s = np.sin(omega * t + phi0)
            h = env * c
            norm_sq = _trapz(h * h, dx=dt)
            d_lnA = env * c
            d_phi = -env * s
            d_df = -omega * t * env * s
            d_dtau = (t / tau) * env * c
            derivs = [d_lnA, d_phi, d_df, d_dtau]
            for i in range(4):
                for j in range(i, 4):
                    val = (snr_rd ** 2) * _trapz(derivs[i] * derivs[j], dx=dt) / norm_sq
                    F_avg[i, j] += val / n_phi
                    if i != j:
                        F_avg[j, i] += val / n_phi
        C_num = np.linalg.inv(F_avg)
        sf_a, st_a, _ = ringdown_fisher_exact(snr_rd, Q)
        return float(max(abs(math.sqrt(C_num[2, 2]) - sf_a) / sf_a,
                         abs(math.sqrt(C_num[3, 3]) - st_a) / st_a))

    rd_fisher_num_err = verify_ringdown_fisher_numeric(30.0, 3.296)

    rd_detectors = [
        {"tag": "LVK_O5", "name": "LVK O5 (2027-2029)", "snr_rd": 30.0},
        {"tag": "ET", "name": "Einstein Telescope (2035+)", "snr_rd": 300.0},
        {"tag": "CE", "name": "Cosmic Explorer (2035+)", "snr_rd": 400.0},
        {"tag": "LISA", "name": "LISA SMBH (2035+)", "snr_rd": 1000.0},
    ]

    ringdown_forecasts = {}
    for det in rd_detectors:
        snr = det["snr_rd"]
        det_res = {"name": det["name"], "SNR_RD": snr, "by_spin": {}}
        for stag in ("a_0p7", "a_0p998"):
            sp = spin_specs[stag]
            sig_df, sig_dtau, _ = ringdown_fisher_exact(snr, sp["Q_220"])
            # Joint Fisher bound on x = (ell_eff / M)^2 from (delta f_220, delta tau_220)
            F_x_f = (sp["c_f"] / sig_df) ** 2
            F_x_tau = (sp["c_tau"] / sig_dtau) ** 2
            sig_x = 1.0 / math.sqrt(F_x_f + F_x_tau)
            # 90% CL one-sided upper bound on x >= 0: x_90 = 1.64485 * sig_x (or 1.2816 one-sided;
            # standard GW literature uses 90% two-sided = 1.64485 sigma)
            ell_over_M_90 = math.sqrt(1.64485 * sig_x)
            ell_over_M_95 = math.sqrt(1.95996 * sig_x)
            # Fraction of Fisher information from frequency vs damping time
            frac_info_tau = F_x_tau / (F_x_f + F_x_tau)
            det_res["by_spin"][stag] = {
                "a_over_M": sp["a_over_M"],
                "Q_220": sp["Q_220"],
                "c_f": sp["c_f"],
                "c_tau": sp["c_tau"],
                "sigma_delta_f220": sig_df,
                "sigma_delta_tau220": sig_dtau,
                "sigma_ell_over_M_sq": float(sig_x),
                "ell_eff_over_M_90CL": float(ell_over_M_90),
                "ell_eff_over_M_95CL": float(ell_over_M_95),
                "info_fraction_from_tau220": float(frac_info_tau),
            }
        # Exact spin-amplification gain factor on ell_eff / M from a=0.7 -> a=0.998
        det_res["spin_gain_ell_0p7_to_0p998"] = float(
            det_res["by_spin"]["a_0p7"]["ell_eff_over_M_90CL"]
            / det_res["by_spin"]["a_0p998"]["ell_eff_over_M_90CL"]
        )
        ringdown_forecasts[det["tag"]] = det_res

    # -------------------------------------------------------------------------
    # Part 5B: Exact Integrated SGWB SNR (T_obs = 3 yr)
    #   rho_SGWB = sqrt( 2 * T_obs * int [ Omega_GW(f) / Omega_noise(f) ]^2 df )
    # -------------------------------------------------------------------------
    T_obs_sgwb = 3.0 * YR_S
    pref_omega = (4.0 * (math.pi ** 2)) / (3.0 * (H100_S_INV ** 2))  # 1.2528e36 s^2

    # Published analytical strain noise PSDs S_n(f) [Hz^-1] -> Omega_noise(f) h^2
    def omega_noise_ET_h2(f: np.ndarray) -> np.ndarray:
        """
        Einstein Telescope (ET-D, triangular 10 km, 3 co-located pairs, |Gamma| = 3/8,
        sky-averaged antenna factor R = 3/10):
        Standard analytical fit to ET-D ASD (Hild+ 2011; Maggiore+ 2020), calibrated
        so 1-yr SNR=1 PLI minimum around 10-25 Hz matches published ~5e-13 - 1e-12.
        """
        x = f / 200.0
        # ET-D single-interferometer strain PSD S_h(f) [Hz^-1]
        S_h = 1.0e-50 * (
            2.39e-27 * (x ** -15.64)
            + 0.349 * (x ** -2.145)
            + 1.76 * (x ** -0.12)
            + 0.409 * (x ** 1.10)
        ) ** 2
        # Add low-frequency seismic + Newtonian gravity-gradient wall below 10 Hz
        S_h = S_h + 1.5e-48 * ((f / 10.0) ** -8.0)
        # Triangular ET cross-correlation effective noise: 3 pairs, |Gamma_ET| = 3/8, R = 3/10
        # Using Thrane-Romano (2013) Eq. (17): Omega_noise(f) h^2 = (2 pi^2 / (3 H100^2)) f^3 S_h / (sqrt(N_pairs) * |Gamma| * (2/5))
        # Here (2/5) is standard L-shaped sky avg; for 60-deg triangle (sin 60)^2 = 3/4 -> R_tri = 3/10,
        # and |Gamma_tri| = 3/8 -> effective sensitivity factor = sqrt(3) * (3/8) * (3/4) = 0.4871
        eff_factor = math.sqrt(3.0) * (3.0 / 8.0) * 0.75
        return (2.0 * (math.pi ** 2) / (3.0 * (H100_S_INV ** 2))) * (f ** 3) * (S_h / eff_factor)

    def omega_noise_LISA_h2(f: np.ndarray) -> np.ndarray:
        """
        LISA SciRDv1 (Robson, Cornish & Liu 2019, CQG 36, 105011; Caprini+ 2019 JCAP 11, 017)
        including 3-yr Galactic WD confusion foreground, for 2 orthogonal TDI channels (A, E).
        """
        L = 2.5e9
        f_star = 19.09e-3
        P_oms = ((1.5e-11) ** 2) * (1.0 + (2.0e-3 / f) ** 4)
        P_acc = ((3.0e-15) ** 2) * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8.0e-3) ** 4)
        S_n_inst = (10.0 / (3.0 * L * L)) * (P_oms + 4.0 * P_acc / ((2.0 * math.pi * f) ** 4)) * (
            1.0 + 0.6 * ((f / f_star) ** 2)
        )
        # 4-yr Galactic binary confusion noise (Robson-Cornish-Liu Table 1)
        A_gal = 9.0e-45
        S_c = A_gal * (f ** (-7.0 / 3.0)) * np.exp(-(f ** 0.138) - 221.0 * f * np.sin(521.0 * f)) * (
            1.0 + np.tanh(1680.0 * (0.00113 - f))
        )
        S_tot = S_n_inst + np.maximum(S_c, 0.0)
        # Two independent signal TDI channels (A, E) => divide noise by sqrt(2)
        return pref_omega * (f ** 3) * (S_tot / math.sqrt(2.0))

    def omega_noise_BBO_h2(f: np.ndarray) -> np.ndarray:
        """
        BBO (Big Bang Observer, Crowder & Cornish 2005; Yagi & Seto 2011, PRD 83, 044011 Eq. 20)
        with 2 co-located star constellations cross-correlated (factor 1/sqrt(2)).
        """
        S_n_single = (
            2.0e-49 * (f ** 2)
            + 4.58e-49
            + 1.26e-52 * (f ** -4)
        )
        return pref_omega * (f ** 3) * (S_n_single / math.sqrt(2.0))

    def compute_sgwb_snr(f_grid: np.ndarray, om_sig_h2: np.ndarray, om_noise_h2: np.ndarray,
                         T_obs: float = T_obs_sgwb) -> float:
        integrand = (om_sig_h2 / om_noise_h2) ** 2
        val = float(_trapz(integrand, f_grid))
        return float(math.sqrt(max(2.0 * T_obs * val, 0.0)))

    # Spectral shape of PBH cold-remnant Poisson-induced SGWB (Domenech-Lin-Sasaki 2021, JCAP 04, 062):
    #   Rises steeply toward resonant UV cutoff f_UV (Omega ~ (f/f_UV)^(11/3) below peak, sharp drop at f_UV)
    def omega_pbh_poisson_spectrum(f: np.ndarray, f_uv: float, om_peak_h2: float) -> np.ndarray:
        x = f / f_uv
        # Analytic DLS21 resonant peak profile: IR tail x^3 / resonant enhancement x^(11/3) up to x=1, sharp UV cutoff above x=1
        raw = (x ** (11.0 / 3.0)) * np.exp(-((np.maximum(x - 0.92, 0.0)) / 0.14) ** 2)
        raw = np.where(x > 2.0, 0.0, raw)
        mval = float(np.max(raw))
        return om_peak_h2 * (raw / mval) if mval > 0 else np.zeros_like(f)

    # Exact Track 45 PBH Poisson SGWB scaling:
    #   For M_0, beta >= beta_crit(M_0):
    #     beta_crit(M_0) = 5.4969e-12 * (10^6 g / M_0)
    #     f_UV(M_0) = 20.384 Hz * (10^6 g / M_0)^(5/6)
    #     Omega_GW,peak(M_0, beta) h^2 = Omega_GW,peak(M_0, bc) * (beta / bc)^(16/3)
    #     with Omega_GW,peak(M_0, bc) h^2 = 1.3383e-16 * (10^6 g / M_0)^(2/3)
    def pbh_poisson_params(M0_g: float, beta_over_bc: float) -> tuple[float, float, float]:
        bc = 5.496875e-12 * (1.0e6 / M0_g)
        f_uv = 20.384037 * ((1.0e6 / M0_g) ** (5.0 / 6.0))
        om_bc = 1.338340e-16 * ((1.0e6 / M0_g) ** (2.0 / 3.0))
        om_pk = om_bc * (beta_over_bc ** (16.0 / 3.0))
        return f_uv, om_pk, bc

    # Frequency grids
    f_et = np.geomspace(2.0, 2000.0, 4000)
    f_lisa = np.geomspace(1e-4, 0.3, 4000)
    f_bbo = np.geomspace(0.02, 10.0, 4000)

    om_n_et = omega_noise_ET_h2(f_et)
    om_n_lisa = omega_noise_LISA_h2(f_lisa)
    om_n_bbo = omega_noise_BBO_h2(f_bbo)

    # Reference 3-yr SNR=1 flat-spectrum PLI floors (sanity check)
    def flat_1sig_floor(f_g: np.ndarray, om_n: np.ndarray) -> float:
        return float(1.0 / compute_sgwb_snr(f_g, np.ones_like(f_g), om_n))

    # --- ET (18-23 Hz peak: Track 45 eMD crossing benchmarks) ---
    # 1) Exact 100% DM eMD edge: AS_BR (f_UV=17.91 Hz, M0=1.168e6 g), AS_Hayward (18.68 Hz, 1.111e6 g), Sen (23.30 Hz, 0.852e6 g)
    #    Note: at beta = beta_crit, Omega_peak = 1.2e-16 to 1.5e-16 (below ET floor ~1e-13);
    #    ET detects eMD PBH remnants at 5-sigma as soon as beta / beta_crit >= b_min_ET (~4-5x bc, still 20x below BBN limit!)
    et_pbh_cases = {}
    for cname, M0_g, b_ratio in [
        ("AS_BR_100pctDM_edge_17p9Hz_b1",     1.168145e6, 1.0),
        ("AS_Hayward_100pctDM_edge_18p7Hz_b1",1.110575e6, 1.0),
        ("Sen_100pctDM_edge_23p3Hz_b1",       0.851736e6, 1.0),
        ("AS_Hayward_eMD_18p7Hz_b5",          1.110575e6, 5.0),
        ("AS_Hayward_eMD_18p7Hz_b10",         1.110575e6, 10.0),
        ("AS_Hayward_eMD_18p7Hz_b20",         1.110575e6, 20.0),
        ("Track17_PBH_eMD_25Hz_2e-10",        7.82e5,     13.7),  # matches Track 17 25 Hz / 2e-10
    ]:
        f_uv, om_pk, bc = pbh_poisson_params(M0_g, b_ratio)
        spec = omega_pbh_poisson_spectrum(f_et, f_uv, om_pk)
        snr = compute_sgwb_snr(f_et, spec, om_n_et)
        # Solve exact beta/bc for 5-sigma ET detection at this M0_g
        spec_unit = omega_pbh_poisson_spectrum(f_et, f_uv, om_pk / (b_ratio ** (16.0 / 3.0)))
        snr_at_b1 = compute_sgwb_snr(f_et, spec_unit, om_n_et)
        b_ratio_5sig = (5.0 / max(snr_at_b1, 1e-300)) ** (3.0 / 16.0)
        et_pbh_cases[cname] = {
            "M0_g": M0_g,
            "beta_over_bc": b_ratio,
            "beta": float(b_ratio * bc),
            "f_UV_Hz": float(f_uv),
            "Omega_peak_h2": float(om_pk),
            "SNR_ET_3yr": snr,
            "min_beta_over_bc_for_5sig_ET": float(b_ratio_5sig),
            "min_Omega_peak_h2_for_5sig_ET": float((om_pk / (b_ratio ** (16.0 / 3.0))) * (b_ratio_5sig ** (16.0 / 3.0))),
        }

    # --- LISA (1e-3 to 1e-1 Hz: M_0 = 1e8 to 4.8e8 g pre-BBN eMD PBH remnants) ---
    lisa_pbh_cases = {}
    for cname, M0_g, b_ratio in [
        ("PBH_eMD_4p8e8g_118mHz_b20",  4.83e8, 20.0),
        ("PBH_eMD_4p8e8g_118mHz_b50",  4.83e8, 50.0),
        ("PBH_eMD_1e8g_439mHz_b30",    1.0e8,  30.0),
        ("PBH_eMD_Track17_4mHz_3p5e-11", 2.9e10, 1.0),  # Post-BBN reference / Track 17 4 mHz benchmark
    ]:
        if cname == "PBH_eMD_Track17_4mHz_3p5e-11":
            f_uv, om_pk, bc = 4.0e-3, 3.5e-11, float("nan")
            spec = omega_pbh_poisson_spectrum(f_lisa, f_uv, om_pk)
            snr = compute_sgwb_snr(f_lisa, spec, om_n_lisa)
            b_ratio_5sig = float("nan")
            om_5sig = float(om_pk * (5.0 / max(snr, 1e-300)))
        else:
            f_uv, om_pk, bc = pbh_poisson_params(M0_g, b_ratio)
            spec = omega_pbh_poisson_spectrum(f_lisa, f_uv, om_pk)
            snr = compute_sgwb_snr(f_lisa, spec, om_n_lisa)
            spec_b1 = omega_pbh_poisson_spectrum(f_lisa, f_uv, om_pk / (b_ratio ** (16.0 / 3.0)))
            snr_b1 = compute_sgwb_snr(f_lisa, spec_b1, om_n_lisa)
            b_ratio_5sig = (5.0 / max(snr_b1, 1e-300)) ** (3.0 / 16.0)
            om_5sig = float((om_pk / (b_ratio ** (16.0 / 3.0))) * (b_ratio_5sig ** (16.0 / 3.0)))
        lisa_pbh_cases[cname] = {
            "M0_g": M0_g,
            "beta_over_bc": b_ratio,
            "f_UV_Hz": float(f_uv),
            "Omega_peak_h2": float(om_pk),
            "SNR_LISA_3yr": snr,
            "min_beta_over_bc_for_5sig_LISA": None if math.isnan(b_ratio_5sig) else float(b_ratio_5sig),
            "min_Omega_peak_h2_for_5sig_LISA": om_5sig,
        }

    # --- BBO / DECIGO (0.1-10 Hz): PBH cold remnants AND UV-AS Starobinsky inflation ---
    # 1) PBH cold-remnant Poisson SGWB in BBO band (M_0 = 1e7 g -> f_UV = 2.99 Hz; M_0 = 1e8 g -> 0.439 Hz; M_0 = 4.83e8 g -> 0.118 Hz!)
    bbo_pbh_cases = {}
    for cname, M0_g, b_ratio in [
        ("PBH_1e7g_3p0Hz_b1_exact_bc",    1.0e7,  1.0),
        ("PBH_1e8g_0p44Hz_b1_exact_bc",   1.0e8,  1.0),
        ("PBH_4p83e8g_0p12Hz_b1_exact_bc",4.83e8, 1.0),
        ("PBH_1e7g_3p0Hz_b3",             1.0e7,  3.0),
        ("PBH_1e8g_0p44Hz_b3",            1.0e8,  3.0),
    ]:
        f_uv, om_pk, bc = pbh_poisson_params(M0_g, b_ratio)
        spec = omega_pbh_poisson_spectrum(f_bbo, f_uv, om_pk)
        snr = compute_sgwb_snr(f_bbo, spec, om_n_bbo)
        spec_b1 = omega_pbh_poisson_spectrum(f_bbo, f_uv, om_pk / (b_ratio ** (16.0 / 3.0)))
        snr_b1 = compute_sgwb_snr(f_bbo, spec_b1, om_n_bbo)
        b_ratio_5sig = (5.0 / max(snr_b1, 1e-300)) ** (3.0 / 16.0)
        bbo_pbh_cases[cname] = {
            "M0_g": M0_g,
            "beta_over_bc": b_ratio,
            "beta": float(b_ratio * bc),
            "f_UV_Hz": float(f_uv),
            "Omega_peak_h2": float(om_pk),
            "SNR_BBO_3yr": snr,
            "min_beta_over_bc_for_5sig_BBO": float(b_ratio_5sig),
        }

    # 2) UV-AS Starobinsky inflationary tensor background at BBO/DECIGO (0.1-10 Hz):
    #    Omega_GW(f) h^2 = Omega_0 * (f / 0.2 Hz)^{n_T} with n_T = -r/8
    #    UV-AS Starobinsky (r = 0.0068): Omega_0 = 8.9e-18 (exact Track 17 / prompt value!)
    #    Pure R^2 Starobinsky (r = 0.0040): Omega_0 = 8.9e-18 * (0.0040 / 0.0068) = 5.24e-18
    om_inf_uvas = 8.9e-18 * ((f_bbo / 0.2) ** (-0.0068 / 8.0))
    om_inf_pure = (8.9e-18 * (0.0040 / 0.0068)) * ((f_bbo / 0.2) ** (-0.0040 / 8.0))
    snr_bbo_uvas = compute_sgwb_snr(f_bbo, om_inf_uvas, om_n_bbo)
    snr_bbo_pure = compute_sgwb_snr(f_bbo, om_inf_pure, om_n_bbo)
    # Direct SNR to distinguish UV-AS from Pure R^2 at BBO
    snr_bbo_diff_uvas_vs_pure = compute_sgwb_snr(f_bbo, om_inf_uvas - om_inf_pure, om_n_bbo)

    # -------------------------------------------------------------------------
    # Part 5C: Early-FTQC Hardware Roadmap (Rotated Surface Code)
    # -------------------------------------------------------------------------
    # Exact Track 33 logical-qubit and Toffoli counts:
    ftqc_circuits = [
        {"tag": "sen_rem",       "name": "Sen 6-qubit Remnant Page Curve",        "N_log": 29,        "N_Toff": 4.8930e4},
        {"tag": "as_rem",        "name": "AS 22-qubit Cold-Remnant Page Curve",   "N_log": 79,        "N_Toff": 1.1332e6},
        {"tag": "pure_gr_m8",    "name": "Pure 4D GR Herglotz (M=8 compact)",     "N_log": 52,        "N_Toff": 2.8323e6},
        {"tag": "smu1_m18",      "name": "SM + Dark U(1)_D (M=18, eps=1e-4)",     "N_log": 93,        "N_Toff": 7.4400e6},
        {"tag": "smu1_exact",    "name": "SM + Dark U(1)_D (M=33, eps=1e-6)",     "N_log": 154,       "N_Toff": 1.4845e7},
        {"tag": "lattice_64_4",  "name": "Brute-Force 4D Lattice QG (64^4 ref)",  "N_log": 671088640, "N_Toff": 8.3886e12},
    ]

    p_th = 1.0e-2
    eps_alg_target = 0.01     # 99% total algorithm success probability
    t_cyc_sc_s = 1.0e-6       # 1 us superconducting surface-code cycle time
    t_cyc_na_s = 1.0e-4       # 100 us neutral-atom / trapped-ion cycle time

    def surface_code_compile(N_log: int, N_Toff: float, p_phys: float) -> dict:
        # Find minimal odd code distance d >= 3 satisfying V_st * p_L(d) <= eps_alg_target
        # where V_st = N_log * N_Toff * (6 * d) logical-qubit-cycles (lattice-surgery Toffoli = 6d cycles)
        # and p_L(d) = 0.1 * (p_phys / p_th)^((d + 1) / 2)
        d_sel = 3
        p_alg = 1.0
        for d in range(3, 101, 2):
            p_L = 0.1 * ((p_phys / p_th) ** (0.5 * (d + 1)))
            V_st = float(N_log) * float(N_Toff) * (6.0 * d)
            p_alg = V_st * p_L
            if p_alg <= eps_alg_target:
                d_sel = d
                break
        # Physical qubits: 1.5 * 2 d^2 * N_log (rotated SC + 50% routing) + 1 CCZ magic-state factory (~30 d^2)
        n_phys_data = int(round(3.0 * (d_sel ** 2) * N_log))
        n_phys_factory = int(round(30.0 * (d_sel ** 2)))
        n_phys_tot = n_phys_data + n_phys_factory
        wall_sc_s = float(N_Toff) * (6.0 * d_sel * t_cyc_sc_s)
        wall_na_s = float(N_Toff) * (6.0 * d_sel * t_cyc_na_s)
        return {
            "p_phys": p_phys,
            "code_distance_d": d_sel,
            "p_alg_fail": float(p_alg),
            "N_phys_data_routing": n_phys_data,
            "N_phys_factory": n_phys_factory,
            "N_phys_total": n_phys_tot,
            "runtime_superconducting_s": wall_sc_s,
            "runtime_superconducting_min": wall_sc_s / 60.0,
            "runtime_neutral_atom_hr": wall_na_s / 3600.0,
        }

    ftqc_roadmap = []
    for circ in ftqc_circuits:
        ftqc_roadmap.append({
            "tag": circ["tag"],
            "name": circ["name"],
            "N_log": circ["N_log"],
            "N_Toffoli": circ["N_Toff"],
            "p_1e-3": surface_code_compile(circ["N_log"], circ["N_Toff"], 1e-3),
            "p_1e-4": surface_code_compile(circ["N_log"], circ["N_Toff"], 1e-4),
        })

    return {
        "ringdown_spectroscopy": {
            "spin_amplification_a0p998_vs_Schwarzschild": {
                "c_f_factor": float(amp_f_0998),
                "c_tau_factor": float(amp_tau_0998),
            },
            "numeric_fisher_verification_rel_err": rd_fisher_num_err,
            "detectors": ringdown_forecasts,
        },
        "sgwb_3yr_forecasts": {
            "T_obs_yr": 3.0,
            "detector_flat_1sig_PLI_floors_h2": {
                "ET_3yr": flat_1sig_floor(f_et, om_n_et),
                "LISA_3yr": flat_1sig_floor(f_lisa, om_n_lisa),
                "BBO_3yr": flat_1sig_floor(f_bbo, om_n_bbo),
            },
            "Einstein_Telescope_PBH_18_23Hz": et_pbh_cases,
            "LISA_PBH_mHz_to_0p1Hz": lisa_pbh_cases,
            "BBO_DECIGO_PBH_0p1_to_10Hz": bbo_pbh_cases,
            "BBO_DECIGO_inflationary_tensor_SGWB": {
                "Omega_GW_UVAS_h2_at_0p2Hz": 8.9e-18,
                "Omega_GW_PureR2_h2_at_0p2Hz": float(8.9e-18 * (0.0040 / 0.0068)),
                "SNR_BBO_3yr_UVAS": snr_bbo_uvas,
                "SNR_BBO_3yr_PureR2": snr_bbo_pure,
                "SNR_BBO_3yr_UVAS_vs_PureR2_separation": snr_bbo_diff_uvas_vs_pure,
            },
        },
        "early_ftqc_roadmap": ftqc_roadmap,
    }


# =============================================================================
# Publication-Grade 6-Panel Summary Figure across All 5 Experimental Gates
# =============================================================================
def make_summary_figure(res: dict) -> str:
    plt.rcParams.update({
        "font.size": 8.6,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.6,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
    })

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=200)
    (ax1, ax2, ax3), (ax4, ax5, ax6) = axes

    # --- Panel (a): Gate 1 Table-Top Osmium CQ Falsification ---
    g1 = res["gate1_tabletop_cq"]
    R_um = np.geomspace(0.2, 5.0, 200)
    R_m = R_um * 1e-6
    rho_os = g1["rho_kg_m3"]
    t_b = 10.0
    m_arr = (4.0 * math.pi / 3.0) * rho_os * (R_m ** 3)
    g_s = (4.0 * math.pi / 3.0) * G_N * rho_os * R_m
    Sa_cq = (2.0 / (3.0 * math.pi**4)) * t_b * (g_s ** 2)
    Sa_sql_10 = 0.10 * HBAR / (m_arr * t_b**2)
    epstein_pref = (16.0 * math.pi / 3.0) * (1.0 + math.pi / 8.0) * math.sqrt(8.0 / math.pi)
    m_he = 4.0026 * AMU_KG
    Sa_gas_1e16 = epstein_pref * (R_m**2) * 1e-16 * math.sqrt(m_he * K_B * 0.010) / (m_arr**2)
    Sa_gas_1e14 = epstein_pref * (R_m**2) * 1e-14 * math.sqrt(m_he * K_B * 0.010) / (m_arr**2)

    ax1.loglog(R_um, np.sqrt(Sa_cq), color="#164480", lw=2.3, label=r"CQ floor $\sqrt{S_a^{\mathrm{CQ}}}$ (Markov)")
    ax1.loglog(R_um, np.sqrt(0.5 * Sa_cq), color="#164480", lw=1.6, ls="--", label=r"Non-Markov min ($\omega\tau=1$)")
    ax1.loglog(R_um, np.sqrt(Sa_sql_10), color="#7c3aed", lw=2.0, label=r"SQL (10 dB sq., $t=10\,$s)")
    ax1.loglog(R_um, np.sqrt(Sa_gas_1e16), color="#0f766e", lw=1.5, ls=":", label=r"He gas ($10^{-16}\,$Pa, 10 mK)")
    ax1.loglog(R_um, np.sqrt(Sa_gas_1e14), color="#d97706", lw=1.5, ls="-.", label=r"He gas ($10^{-14}\,$Pa, 10 mK)")
    Rs_um = g1["benchmark_Rstar_t10s_10dB"]["R_star_um"]
    ax1.axvline(Rs_um, color="#b03030", ls=":", lw=1.1)
    ax1.scatter([Rs_um], [g1["benchmark_Rstar_t10s_10dB"]["sqrt_Sa_CQ_SI"]],
                color="#b03030", s=55, zorder=6, marker="*")
    ax1.set_xlim(0.2, 5.0)
    ax1.set_ylim(3e-15, 2e-11)
    ax1.set_xlabel(r"Osmium sphere radius $R$ ($\mu$m)")
    ax1.set_ylabel(r"Acceleration ASD $\sqrt{S_a}$ ($\mathrm{m\,s^{-2}\,Hz^{-1/2}}$)")
    ax1.set_title("(a) Gate 1: Osmium CQ Falsification ($t=10\\,$s, 10 dB)", fontweight="bold")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="upper right", framealpha=0.92)

    # --- Panel (b): Gate 2 CMB (n_s, r) 1-sigma & 2-sigma Fisher Ellipses ---
    g2 = res["gate2_primordial_neutrinos"]
    th = np.linspace(0.0, 2.0 * math.pi, 240)
    ns0, r0 = 0.9742, 0.0068
    ns_p, r_p = 0.9624, 0.0040
    for tag, col, lab in [
        ("SO", "#d97706", "Simons Obs. (1$\\sigma$/2$\\sigma$)"),
        ("LiteBIRD", "#0f766e", "LiteBIRD (1$\\sigma$/2$\\sigma$)"),
        ("CMB_S4", "#164480", "CMB-S4 (1$\\sigma$/2$\\sigma$)"),
    ]:
        e = g2["cmb_experiments"][tag]
        for mult, ls, alpha in [(1.515, "-", 0.95), (2.448, "--", 0.55)]:
            ax2.plot(ns0 + mult * e["sigma_ns"] * np.cos(th),
                     r0 + mult * e["sigma_r"] * np.sin(th),
                     color=col, ls=ls, lw=1.7 if ls == "-" else 1.1, alpha=alpha,
                     label=lab if ls == "-" else None)
    ax2.scatter([ns0], [r0], color="#7c3aed", ec="black", s=80, marker="*", zorder=7,
                label="UV-AS Starobinsky ($\\epsilon=+0.0168$)")
    ax2.scatter([ns_p], [r_p], color="#b03030", ec="black", s=55, marker="D", zorder=7,
                label="Pure $R^2$ Starobinsky ($\\epsilon=0$)")
    ax2.set_xlim(0.957, 0.982)
    ax2.set_ylim(-0.001, 0.0155)
    ax2.set_xlabel(r"Scalar spectral index $n_s$")
    ax2.set_ylabel(r"Tensor-to-scalar ratio $r$")
    ax2.set_title("(b) Gate 2: CMB Fisher Forecast (SO / LiteBIRD / CMB-S4)", fontweight="bold")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", framealpha=0.92)

    # --- Panel (c): Gate 3 Dynamical DE Rejection & S_8 / ISW Separation ---
    g3 = res["gate3_dynamical_de_growth"]
    ds_names = ["Pantheon+", "DESY5", "Union3"]
    x_pos = np.arange(len(ds_names))
    w_bar = 0.25
    sig_dr2 = [g3["uv_regulated_1pseudomode_z1000"][d]["DESI_DR2_baseline"]["sigma_2dof"] for d in ds_names]
    sig_dr3 = [g3["uv_regulated_1pseudomode_z1000"][d]["DESI_DR3_1p6x"]["sigma_2dof"] for d in ds_names]
    sig_er  = [g3["uv_regulated_1pseudomode_z1000"][d]["Euclid_Roman_LSST_rho_m0p85"]["sigma_2dof"] for d in ds_names]
    ax3.bar(x_pos - w_bar, sig_dr2, width=w_bar, color="#94a3b8", ec="black", label="DESI DR2 (2025)")
    ax3.bar(x_pos,         sig_dr3, width=w_bar, color="#0f766e", ec="black", label="DESI DR3 (1.6x)")
    ax3.bar(x_pos + w_bar, sig_er,  width=w_bar, color="#164480", ec="black", label="Euclid + Roman + LSST")
    ax3.axhline(5.0, color="#b03030", ls="--", lw=1.3, label=r"$5\sigma$ discovery")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(ds_names)
    ax3.set_ylabel(r"$\Lambda$CDM rejection significance ($\sigma$, 2-dof)")
    ax3.set_title("(c) Gate 3: Causal 1-Pseudomode DE vs. Static $\\Lambda$CDM", fontweight="bold")
    ax3.grid(True, axis="y", alpha=0.25)
    ax3.legend(loc="upper left", framealpha=0.92)

    # --- Panel (d): Gate 4 BREAD Haloscope 5-sigma Reach vs Dark-Photon Mass ---
    g4 = res["gate4_dark_u1d"]
    m_grid = np.geomspace(0.5, 20.0, 200)  # meV
    E_grid = m_grid * 1e-3 * EV_TO_J
    nu_grid = E_grid / H_PLANCK
    dnu_grid = nu_grid / 1.0e6
    P_unit = g4["bread_forecasts"]["central_3p44meV"]["P_sig_per_eps2_W_eta0p5"]
    eps_20K = np.sqrt(5.0 * K_B * 20.0 * np.sqrt(dnu_grid / YR_S) / P_unit)
    eps_sql = np.sqrt(5.0 * E_grid * np.sqrt(dnu_grid / YR_S) / P_unit)
    eps_sp  = np.sqrt(5.0 * E_grid * math.sqrt(1e-4 / YR_S) / P_unit)

    ax4.loglog(m_grid, eps_20K, color="#d97706", lw=2.0, label=r"BREAD $T_{\mathrm{sys}}=20\,$K (1 yr)")
    ax4.loglog(m_grid, eps_sql, color="#0f766e", lw=1.8, ls="--", label=r"BREAD Coherent SQL ($h\nu/k_B$)")
    ax4.loglog(m_grid, eps_sp,  color="#164480", lw=2.3, label=r"BREAD Quantum Photon Counter ($\Gamma_{\mathrm{dc}}=10^{-4}\,$Hz)")
    ax4.axhline(1e-12, color="#b03030", ls=":", lw=1.4, label=r"Stellar cooling bound ($\sim 10^{-12}$)")
    ax4.axvspan(2.051, 6.893, color="#ede9fe", alpha=0.65, label=r"Track 45 $1\sigma$ GMR band")
    ax4.axvline(3.435, color="#7c3aed", ls="-.", lw=1.5)
    ax4.set_xlim(0.5, 20.0)
    ax4.set_ylim(4e-17, 5e-12)
    ax4.set_xlabel(r"Dark-photon mass $m_{A'}$ (meV)")
    ax4.set_ylabel(r"$5\sigma$ Kinetic Mixing Reach $\varepsilon_{\mathrm{mix}}$")
    ax4.set_title("(d) Gate 4: BREAD Dark $U(1)_D$ Haloscope (830.5 GHz Target)", fontweight="bold")
    ax4.grid(True, which="both", alpha=0.22)
    ax4.legend(loc="center left", bbox_to_anchor=(0.01, 0.48), framealpha=0.92, fontsize=6.6)

    # --- Panel (e): Gate 5A Ringdown Core-Scale Reach ell_eff/M ---
    g5 = res["gate5_gw_and_ftqc"]
    dets = ["LVK_O5", "ET", "CE", "LISA"]
    d_labs = ["LVK O5\n(SNR=30)", "ET\n(SNR=300)", "CE\n(SNR=400)", "LISA\n(SNR=1000)"]
    y_p = np.arange(len(dets))
    ell_07 = [g5["ringdown_spectroscopy"]["detectors"][k]["by_spin"]["a_0p7"]["ell_eff_over_M_90CL"] for k in dets]
    ell_998 = [g5["ringdown_spectroscopy"]["detectors"][k]["by_spin"]["a_0p998"]["ell_eff_over_M_90CL"] for k in dets]
    h_b = 0.34
    ax5.barh(y_p + h_b / 2, ell_07, height=h_b, color="#94a3b8", ec="black", label=r"Moderate spin $a/M = 0.7$")
    ax5.barh(y_p - h_b / 2, ell_998, height=h_b, color="#7c3aed", ec="black", label=r"Near-extremal $a/M = 0.998$ (311x/3104x)")
    ax5.set_xscale("log")
    ax5.set_yticks(y_p)
    ax5.set_yticklabels(d_labs)
    ax5.set_xlim(5e-4, 0.5)
    ax5.set_xlabel(r"90% CL Core-Scale Bound $\ell_{\mathrm{eff}} / M$")
    ax5.set_title("(e) Gate 5A: Spin-Amplified Ringdown Spectroscopy Reach", fontweight="bold")
    ax5.grid(True, axis="x", which="both", alpha=0.25)
    ax5.legend(loc="lower right", framealpha=0.92)

    # --- Panel (f): Gate 5C Early-FTQC Physical Qubits vs Wall-Clock Runtime ---
    ftqc_all = [r for r in g5["early_ftqc_roadmap"] if r["tag"] != "lattice_64_4"]
    ftqc_rem = [r for r in ftqc_all if r["tag"] in ("sen_rem", "as_rem")]
    ftqc_qsvt = [r for r in ftqc_all if r["tag"] in ("pure_gr_m8", "smu1_m18", "smu1_exact")]
    for p_key, col, mk, lab in [
        ("p_1e-3", "#d97706", "o", r"Surface code $p_{\mathrm{phys}} = 10^{-3}$"),
        ("p_1e-4", "#0f766e", "s", r"Surface code $p_{\mathrm{phys}} = 10^{-4}$"),
    ]:
        ax6.loglog([r[p_key]["N_phys_total"] for r in ftqc_rem],
                   [r[p_key]["runtime_superconducting_s"] for r in ftqc_rem],
                   color=col, marker=mk, ms=6.5, lw=1.6, ls="--")
        ax6.loglog([r[p_key]["N_phys_total"] for r in ftqc_qsvt],
                   [r[p_key]["runtime_superconducting_s"] for r in ftqc_qsvt],
                   color=col, marker=mk, ms=6.5, lw=1.9, ls="-", label=lab)
        if p_key == "p_1e-4":
            offsets = {
                "sen_rem":    (6, -12),
                "as_rem":     (6, -10),
                "pure_gr_m8": (-36, 8),
                "smu1_m18":   (-36, 8),
                "smu1_exact": (-14, 9),
            }
            for r in ftqc_all:
                short = {"sen_rem": "Sen 6q (29L)", "as_rem": "AS 22q (79L)",
                         "pure_gr_m8": "GR M=8 (52L)", "smu1_m18": "SM+U1 (93L)",
                         "smu1_exact": "SM+U1 (154L)"}[r["tag"]]
                ax6.annotate(short,
                             (r[p_key]["N_phys_total"], r[p_key]["runtime_superconducting_s"]),
                             textcoords="offset points", xytext=offsets[r["tag"]],
                             fontsize=6.6, color="#0f766e", fontweight="bold")
    ax6.set_xlim(5e3, 6e5)
    ax6.set_ylim(1.0, 1e4)
    ax6.set_xlabel("Total physical qubits $N_{\\mathrm{phys}}$ (data + routing + CCZ factory)")
    ax6.set_ylabel("Superconducting wall-clock runtime (s)")
    ax6.set_title("(f) Gate 5C: Early-FTQC Hardware Roadmap ($t_{\\mathrm{cyc}} = 1\\,\\mu$s)", fontweight="bold")
    ax6.grid(True, which="both", alpha=0.22)
    ax6.legend(loc="lower right", framealpha=0.92)

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "track50_forthcoming_experiments_forecasts.png")
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)
    return fig_path


# =============================================================================
# Master Execution & Crisp Terminal Summary
# =============================================================================
def run_all() -> dict:
    g1 = gate1_tabletop_cq_forecast()
    g2 = gate2_primordial_and_neutrinos_forecast()
    g3 = gate3_dynamical_de_and_growth_forecast()
    g4 = gate4_dark_u1d_forecast()
    g5 = gate5_gw_and_ftqc_forecast()

    results = {
        "track": 50,
        "title": "Forthcoming Experiments Fisher-Forecast & Discovery-Pipeline (2026-2040)",
        "gate1_tabletop_cq": g1,
        "gate2_primordial_neutrinos": g2,
        "gate3_dynamical_de_growth": g3,
        "gate4_dark_u1d": g4,
        "gate5_gw_and_ftqc": g5,
    }

    json_path = os.path.join(OUT_DIR, "track50_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    fig_path = make_summary_figure(results)

    print("=" * 100)
    print("TRACK 50: FORTHCOMING EXPERIMENTS FISHER-FORECAST & DISCOVERY-PIPELINE (2026-2040)")
    print("=" * 100)

    # Gate 1
    b1 = g1["benchmark_Rstar_t10s_10dB"]
    h1_sql = g1["headline_scenarios"]["Rstar_0p836um_SQL_limit_NonMarkov"]
    h1_16 = g1["headline_scenarios"]["Rstar_0p836um_P1e-16Pa_T10mK_NonMarkov"]
    h1_15 = g1["headline_scenarios"]["Rstar_0p836um_P1e-15Pa_T10mK_NonMarkov"]
    h1_2um = g1["headline_scenarios"]["R2p0um_P1e-14Pa_T10mK_NonMarkov"]
    print("\n[GATE 1] Table-Top Quantum Gravity (Osmium, rho = 22,590 kg/m^3, t = 10 s, 10 dB squeezing):")
    print(f"  Exact SQL crossover     : R_* = {b1['R_star_um']:.3f} um, m_* = {b1['m_star_kg']:.3e} kg, "
          f"sqrt(S_a^CQ) = {b1['sqrt_Sa_CQ_SI']:.3e} m/s^2/rtHz (rel err = {b1['crossover_rel_err']:.1e})")
    print(f"  Required UHV P_max (He) : {b1['P_max_10mK_SQL_parity_He_Pa']:.2e} Pa (10 mK SQL parity) | "
          f"{b1['P_max_10mK_5sig_NM_1day_He_Pa']:.2e} Pa (10 mK, 5-sig NM in 1 d) | "
          f"{b1['P_max_10mK_5sig_NM_30days_He_Pa']:.2e} Pa (10 mK, 5-sig NM in 30 d)")
    print(f"  Required Cryo T_max (BB): {b1['T_max_BB_geom_eps1_SQL_parity_K']:.2f} K (blackbody eps=1) | "
          f"{b1['T_max_BB_metallic_eps0p05_SQL_parity_K']:.2f} K (metallic eps=0.05) | "
          f"{b1['T_max_BB_Rayleigh_only_SQL_parity_K']:.2f} K (Rayleigh only)")
    print(f"  5-sigma Non-Markov T_obs: {h1_sql['T_obs_5sig_s']:.0f} s ({h1_sql['T_obs_5sig_hr']:.2f} hr, SQL limit) | "
          f"{h1_16['T_obs_5sig_hr']:.2f} hr (P=1e-16 Pa, 10 mK) | "
          f"{h1_15['T_obs_5sig_days']:.2f} d (P=1e-15 Pa, 10 mK) | "
          f"{h1_2um['T_obs_5sig_s']:.1f} s (R=2.0 um, P=1e-14 Pa, 10 mK)")

    # Gate 2
    print("\n[GATE 2A] Primordial Cosmology 2D Fisher Matrix (UV-AS n_s=0.9742, r=0.0068 vs Pure R^2 0.9624, 0.0040):")
    print(f"  {'Experiment':30s} | {'SNR(r)':>6s} | {'Dchi2':>6s} | {'Sep(1d/2d)':>11s} | {'sig(eps) free/prior':>19s} | {'sig(N*) free':>12s}")
    print("  " + "-" * 96)
    for tag in ("SO", "LiteBIRD", "CMB_S4"):
        e = g2["cmb_experiments"][tag]
        print(f"  {e['name']:30s} | {e['SNR_r_UVAS']:5.2f}s | {e['Delta_chi2_UVAS_vs_PureR2']:6.2f} | "
              f"{e['sigma_1dof_UVAS_vs_PureR2']:4.2f}/{e['sigma_2dof_UVAS_vs_PureR2']:4.2f}s | "
              f"{e['sigma_eps_free_N']:.4f} / {e['sigma_eps_with_reh_prior_1p5']:.4f}   | {e['sigma_N_free']:12.2f}")
    nu = g2["neutrino_seesaw_dichotomy"]
    print("[GATE 2B] JUNO + DESI DR3 + Euclid Neutrino-Mass Seesaw Dichotomy:")
    print(f"  Option A (2 N_R, m1=0): sum m_nu^NO = {nu['Option_A_minimal_2NR_NO_min_meV']:.2f} meV vs "
          f"IO >= {nu['Inverted_Ordering_min_meV']:.2f} meV vs 3 N_R (m1=30/50 meV): "
          f"{nu['Option_B_3NR_BL_m1_30meV_meV']:.1f}/{nu['Option_B_3NR_BL_m1_50meV_meV']:.1f} meV")
    for k, nf in nu["forecasts"].items():
        print(f"  {k:28s} (sig={nf['sigma_sum_mnu_meV']:.0f} meV): det NO = {nf['detection_sigma_OptionA_NO_58p9meV']:.2f}s | "
              f"NO vs IO = {nf['separation_sigma_OptionA_vs_IO_cosmo_only']:.2f}s (cosmo) / "
              f"{nf['separation_sigma_OptionA_vs_IO_plus_JUNO']:.2f}s (+JUNO) | "
              f"vs m1=30/50 meV = {nf['separation_sigma_OptionA_vs_3NR_m1_30meV']:.2f}/{nf['separation_sigma_OptionA_vs_3NR_m1_50meV']:.2f}s")

    # Gate 3
    print("\n[GATE 3] Dynamical Dark Energy & Structure Growth (Causal 1-Pseudomode Herglotz):")
    for fam_lab, fam_key in [("UV-Regulated (z_in=1000, BBN/CMB-safe)", "uv_regulated_1pseudomode_z1000"),
                             ("Bare Causal Switch-On (z_in=2.5)", "bare_causal_1pseudomode_z2p5")]:
        print(f"  -- {fam_lab} --")
        for ds in ("Pantheon+", "DESY5", "Union3"):
            d = g3[fam_key][ds]
            print(f"    {ds:9s} (w0={d['params']['w0']:.3f}, wa={d['params']['wa']:.3f}): "
                  f"DR2={d['DESI_DR2_baseline']['sigma_2dof']:.2f}s | "
                  f"DR3={d['DESI_DR3_1p6x']['sigma_2dof']:.2f}s | "
                  f"Euclid+Roman={d['Euclid_Roman_LSST_rho_m0p85']['sigma_2dof']:.2f}s (rho=-0.85) / "
                  f"{d['Euclid_Roman_LSST_rho_m0p88']['sigma_2dof']:.2f}s (rho=-0.88)")
    mf = g3["microscopic_fisher_Euclid_Roman_LSST_CMBS4"]
    cs = g3["conserved_vs_hybrid_coupling_separation"]
    print(f"  Microscopic Fisher (Euclid+Roman+LSST+CMB-S4): sig(nu_M) = {mf['sigma_nu_M']:.3f}, "
          f"sig(z_peak) = {mf['sigma_z_peak']:.3f}, sig(eps_Q) = {mf['sigma_eps_Q']:.4f}")
    print(f"  Conserved (eps_Q=0) vs Hybrid (eps_Q=0.30) Separation:")
    print(f"    DESY5 (S8=0.844 vs 0.809; ISW=-3.9% vs +8.3%): S8={cs['DESY5_S8_sigma']:.2f}s, "
          f"ISW={cs['DESY5_ISW_sigma']:.2f}s, Joint={cs['DESY5_joint_S8_ISW_sigma']:.2f}s")
    print(f"    P+    (S8=0.837 vs 0.810; ISW=-4.1% vs +7.6%): S8={cs['PantheonP_S8_sigma']:.2f}s, "
          f"ISW={cs['PantheonP_ISW_sigma']:.2f}s, Joint={cs['PantheonP_joint_S8_ISW_sigma']:.2f}s")

    # Gate 4
    print("\n[GATE 4] Dark U(1)_D Haloscopes (BREAD, A=10 m^2, T_int=1 yr) & CMB-S4 Delta N_eff:")
    for lab in ("1sig_low_2p05meV", "central_3p44meV", "1sig_high_6p89meV"):
        bp = g4["bread_forecasts"][lab]
        print(f"  {lab:18s} (m={bp['m_Aprime_meV']:.3f} meV, nu={bp['nu_GHz']:6.1f} GHz): "
              f"5-sig eps_mix = {bp['eps_mix_5sig_Tsys20K_eta0p5']:.2e} (20 K) | "
              f"{bp['eps_mix_5sig_coherent_SQL_eta0p5']:.2e} (SQL) | "
              f"{bp['eps_mix_5sig_quantum_single_photon_dc1e-4Hz_eta0p5']:.2e} (1-ph quantum)")
    cn = g4["cmb_neff_forecasts"]
    print(f"  CMB-S4 Delta N_eff (sig=0.030): 1 massless U(1)_D = {cn['Delta_Neff_1_massless_thermal_U1D']:.4f} "
          f"({cn['CMB_S4_sigma_1_U1D']:.2f}s) | U(1)_D+U(1)_BL = {cn['Delta_Neff_2_massless_thermal_U1D_plus_BL']:.4f} "
          f"({cn['CMB_S4_sigma_2_U1_U1D_BL']:.2f}s)")

    # Gate 5
    print("\n[GATE 5A] Strong-Field Ringdown Spectroscopy (Numeric Fisher check rel err = "
          f"{g5['ringdown_spectroscopy']['numeric_fisher_verification_rel_err']:.2e}):")
    print(f"  {'Detector':24s} | {'a=0.7 sig_df/dtau':>19s} | {'a=0.7 ell/M(90%)':>16s} | "
          f"{'a=0.998 sig_df/dtau':>19s} | {'a=0.998 ell/M(90%)':>18s}")
    print("  " + "-" * 102)
    for k in ("LVK_O5", "ET", "CE", "LISA"):
        d = g5["ringdown_spectroscopy"]["detectors"][k]
        s7 = d["by_spin"]["a_0p7"]
        s9 = d["by_spin"]["a_0p998"]
        print(f"  {d['name']:24s} | {100*s7['sigma_delta_f220']:6.3f}% / {100*s7['sigma_delta_tau220']:5.2f}%   | "
              f"{s7['ell_eff_over_M_90CL']:16.4f} | "
              f"{100*s9['sigma_delta_f220']:6.4f}% / {100*s9['sigma_delta_tau220']:5.2f}%  | "
              f"{s9['ell_eff_over_M_90CL']:18.5f}")

    sg = g5["sgwb_3yr_forecasts"]
    print("\n[GATE 5B] 3-Year Integrated SGWB SNR (ET / LISA / BBO):")
    print(f"  ET  (18.7 Hz PBH peak): b/bc=1 -> SNR={sg['Einstein_Telescope_PBH_18_23Hz']['AS_Hayward_100pctDM_edge_18p7Hz_b1']['SNR_ET_3yr']:.2e}; "
          f"5-sig reach b/bc >= {sg['Einstein_Telescope_PBH_18_23Hz']['AS_Hayward_100pctDM_edge_18p7Hz_b1']['min_beta_over_bc_for_5sig_ET']:.2f} "
          f"(b/bc=10 -> SNR={sg['Einstein_Telescope_PBH_18_23Hz']['AS_Hayward_eMD_18p7Hz_b10']['SNR_ET_3yr']:.1f})")
    print(f"  LISA (118 mHz PBH peak, 4.8e8 g): b/bc=20 -> SNR={sg['LISA_PBH_mHz_to_0p1Hz']['PBH_eMD_4p8e8g_118mHz_b20']['SNR_LISA_3yr']:.2f} | "
          f"5-sig reach b/bc >= {sg['LISA_PBH_mHz_to_0p1Hz']['PBH_eMD_4p8e8g_118mHz_b20']['min_beta_over_bc_for_5sig_LISA']:.1f} | "
          f"Track 17 4 mHz bench -> SNR={sg['LISA_PBH_mHz_to_0p1Hz']['PBH_eMD_Track17_4mHz_3p5e-11']['SNR_LISA_3yr']:.0f}")
    inf_b = sg["BBO_DECIGO_inflationary_tensor_SGWB"]
    print(f"  BBO (0.1-10 Hz): PBH 4.83e8 g (0.12 Hz, b/bc=1) SNR={sg['BBO_DECIGO_PBH_0p1_to_10Hz']['PBH_4p83e8g_0p12Hz_b1_exact_bc']['SNR_BBO_3yr']:.2f} "
          f"(5-sig at b/bc>={sg['BBO_DECIGO_PBH_0p1_to_10Hz']['PBH_4p83e8g_0p12Hz_b1_exact_bc']['min_beta_over_bc_for_5sig_BBO']:.2f}) | "
          f"PBH 1e8 g (0.44 Hz, b/bc=3) SNR={sg['BBO_DECIGO_PBH_0p1_to_10Hz']['PBH_1e8g_0p44Hz_b3']['SNR_BBO_3yr']:.1f} | "
          f"UV-AS Inflation (8.9e-18) SNR={inf_b['SNR_BBO_3yr_UVAS']:.2f} vs Pure R^2 SNR={inf_b['SNR_BBO_3yr_PureR2']:.2f} "
          f"(Delta SNR={inf_b['SNR_BBO_3yr_UVAS_vs_PureR2_separation']:.2f})")

    print("\n[GATE 5C] Early-FTQC Hardware Roadmap (Rotated Surface Code, p_alg <= 1%, t_cyc = 1 us):")
    print(f"  {'Circuit':38s} | {'N_log':>6s} | {'N_Toff':>9s} | {'p=1e-3: d / N_phys / t_SC':>27s} | {'p=1e-4: d / N_phys / t_SC':>27s}")
    print("  " + "-" * 116)
    for r in g5["early_ftqc_roadmap"]:
        if r["tag"] == "lattice_64_4":
            continue
        p3, p4 = r["p_1e-3"], r["p_1e-4"]
        print(f"  {r['name']:38s} | {r['N_log']:6d} | {r['N_Toffoli']:9.2e} | "
              f"d={p3['code_distance_d']:2d} / {p3['N_phys_total']:7,d} / {p3['runtime_superconducting_s']:7.1f} s | "
              f"d={p4['code_distance_d']:2d} / {p4['N_phys_total']:7,d} / {p4['runtime_superconducting_s']:7.1f} s")

    print(f"\nSaved JSON  : {json_path}")
    print(f"Saved Figure: {fig_path}")
    print("=" * 100)
    return results


if __name__ == "__main__":
    run_all()
